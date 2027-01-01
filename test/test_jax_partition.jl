using Test, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsCpp, ReactiveKernelsJAX
using DifferentiationInterface: AutoEnzyme
import Enzyme, Libdl
include("jax_python.jl")
include("partition_targets.jl")

function _partition_reference(f, u)
    h = 1e-5
    g = map(eachindex(u)) do i
        a, b = copy(u), copy(u)
        a[i] += h
        b[i] -= h
        (f(a) - f(b)) / (2h)
    end
    (f(u), g)
end

# The kernels of a partitioned model against the native queries of the same
# events, with the data as an input and bound. `values` are the native values.
function _test_partition_kernels(k, unit_values, global_value, values, u)
    unit = prepare(k.unit_log_density)
    bound_unit = prepare(k.unit_log_density; bound = (; k.data))
    for (label, value) in unit_values
        @test unit(u, label, k.data) ≈ value rtol = 1e-14 atol = 1e-13
        @test bound_unit(u, label) == unit(u, label, k.data)
    end
    @test_throws "unknown partition label" unit(u, 7, k.data)
    @test prepare(k.global_log_density)(u, k.data) ≈ global_value rtol = 1e-14 atol = 1e-13
    kernel = prepare(k.values)
    names = [v.name for v in outputs(kernel)]
    @test sort(names) == sort(first.(values))
    got = Dict(names .=> collect(Any, kernel(u, k.data)))
    @test all(got[name] ≈ value for (name, value) in values)
    names
end

# A kernel of the caller's own that reads one unit's density.
_tilted_unit(k) = KernelSpec(:(tilted(unconstrained::Vector{Float64}, label::Int, data) = begin
        score::Float64 = unit_log_density(unconstrained, label, data)
        tilted_log_density::Float64 = score + 0.5 * sum(unconstrained)
        return tilted_log_density
    end); mod = @__MODULE__, bindings = (; k.unit_log_density))

# The bucket of a unit's label, natively, in C++ and in JAX.
@kernel _unit_bucket_of(label::Int, labels::Vector{Int}) = begin
    bucket::Int = ReactiveKernelsPPL._unit_bucket(label, labels)
end

@testset "a unit's label is looked up in C++ and JAX as natively" begin
    labels = [-5, 10, 21, 42]
    bucket = prepare(_unit_bucket_of)
    @test [bucket(k, labels) for k in labels] == 2:5
    unknown = (-6, 0, 43)
    for k in unknown
        @test_throws "unknown partition label" bucket(k, labels)
    end
    @test_throws "unknown partition label" bucket(1, Int[])
    source = cpp_source(_unit_bucket_of; name = :unit_bucket, want = :bucket,
        types = (; label = Int, labels = Vector{Int}), runtime = :portable)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to run the lookup in C++"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "bucket.cpp"), joinpath(dir, "bucket." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                find(label, labels) = (out = Ref{Int64}(-1);
                    (ccall(Libdl.dlsym(handle, :unit_bucket), Cint,
                        (Int64, Ptr{Int64}, Int64, Ref{Int64}), label, labels, length(labels), out),
                     out[]))
                @test [find(k, labels) for k in labels] == [(0, i) for i in 2:5]
                @test all(first(find(k, labels)) != 0 for k in unknown)
                @test first(find(1, Int[])) != 0
            finally
                Libdl.dlclose(handle)
            end
        end
    end
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "model.py"),
                jax_source(_unit_bucket_of; name = :bucket, want = :bucket))
            write(joinpath(dir, "run.py"), """
                import jax
                import jax.numpy as jnp
                import numpy as np
                import model
                labels = np.array($(_rk_py(labels)))
                find = jax.jit(jax.vmap(model.bucket, (0, None)))
                np.testing.assert_array_equal(find(labels, labels), np.arange(2, 6))
                for unknown, known in [(k, labels) for k in $(_rk_py(collect(unknown)))] + [
                        (1, np.zeros(0, dtype=np.int64))]:
                    try:
                        jax.block_until_ready(jax.jit(model.bucket)(unknown, known))
                        jax.effects_barrier()
                    except Exception as error:
                        assert "unknown partition label" in str(error), error
                    else:
                        raise AssertionError(f"label {unknown} was accepted")
                """)
            @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "run.py"))`;
                stdout = stdout, stderr = stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON to run the lookup in JAX"
    end
end

@testset "partitioned JAX sampler and owned atomic events" begin
    model = @rkppl begin
        location ~ Normal(0.3, 1.7)
        z[1:K] .~ LogNormal.(location, 0.9)
        bounded[1:K] .~ Beta(2.0, 3.0)
        joint ~ Dirichlet(alpha)
        # The response reads `bounded` and `joint`, so each is a parameter
        # with events for a unit to own.
        y .~ Normal.(z[group] .+ bounded[group] .+ joint[1], 0.7)
    end
    raw = (; K = 3, alpha = [1.2, 2.1, 1.5], group = [1, 2, 1], y = [0.4, -0.1, 0.7])
    labels = [10, 21, 10]
    binding(data) = model(; Base.structdiff(data, (; y = nothing))...) | (; data.y)
    plan = binding(raw)
    bound = binding(merge(raw, (; station = labels)))
    original, built = build_kernel(plan), build_kernel(bound)
    catalogue = density_factors(original, plan)
    shared = select_factors(catalogue; site = :location)
    function owned(catalogue)
        units = Dict(i => select_factors(catalogue,
                [f for f in catalogue if f.site in (:z, :bounded) && f.entry == j])
            for (j, i) in enumerate([10, 21, 42]))
        units[-5] = select_factors(catalogue; site = :joint)
        units[99] = select_factors(catalogue, [])
        units
    end
    units = owned(catalogue)
    @test length(units[-5]) == 2  # one joint prior and one whole simplex Jacobian
    kwargs = (; by = :station, global_factors = shared, unit_factors = units,
        expected_layout = original.layout)
    out = jax_source(built, bound, :y; kwargs...)
    @test "station" ∉ first.(only(f for f in out.source.functions if f.name == "prepare_data").inputs)
    @test out.partition_data.labels == [-5, 10, 21, 42, 99]
    @test_throws ContractValidationError jax_source(built, bound, :y;
        kwargs..., global_factors = units[10])
    changed = binding(merge(raw, (; y = reverse(raw.y), station = labels)))
    @test_throws ContractValidationError jax_source(build_kernel(changed), changed, :y; kwargs...)

    more = merge(raw, (; K = 19, group = repeat(raw.group, 4), y = repeat(raw.y, 4)))
    more_plan = binding(more)
    more_original = build_kernel(more_plan)
    more_catalogue = density_factors(more_original, more_plan)
    more_bound = binding(merge(more, (; station = repeat(labels, 4))))
    more_source = jax_source(build_kernel(more_bound), more_bound, :y; by = :station,
        global_factors = select_factors(more_catalogue; site = :location),
        unit_factors = Dict(10 => select_factors(more_catalogue; site = :z, entries = 1)),
        expected_layout = more_original.layout).source
    @test more_source.text == out.source.text

    obs = prepare_partition(built, bound, :y; by = :station)
    global_query = prepare_query(original, plan, shared)
    local_queries = Dict(k => prepare_query(original, plan, s) for (k, s) in units)
    unit_value(u, k) = local_queries[k](u) + (k in labels ? obs(u, k) : 0.0)
    u0 = collect(range(-0.2, 0.3; length = original.layout.total))
    kernels = partition_kernels(built, bound, :y; kwargs...)
    natural = constrain(original.layout, u0)
    _test_partition_kernels(kernels, [k => unit_value(u0, k) for k in keys(units)],
        global_query(u0), [n => natural[n] for n in (:location, :z, :bounded, :joint)], u0)
    @test_throws ContractValidationError partition_kernels(built, bound, :y; kwargs..., label = :z)
    @test_throws ContractValidationError partition_kernels(built, bound, :y; kwargs...,
        record = :group)
    @test_throws ContractValidationError partition_kernels(built, bound, :y; kwargs...,
        values = (:absent,))

    # In C++ and in JAX one program per kernel serves data sets of any size
    # whose units own events of the same sites.
    larger = partition_kernels(build_kernel(more_bound), more_bound, :y; by = :station,
        global_factors = select_factors(more_catalogue; site = :location),
        unit_factors = owned(more_catalogue), expected_layout = more_original.layout)
    two_points(n) = [collect(range(-0.2, 0.3; length = n)), [0.1 * (-1)^i * mod1(i, 7) for i in 1:n]]
    cases = map((kernels => original, larger => more_original)) do (k, built)
        (; k.data, labels = [-5, 10, 21, 42, 99], points = two_points(built.layout.total))
    end
    native = _native_partition(kernels)
    _test_partition_cpp(kernels, native, cases, 7)
    _test_partition_jax(kernels, native, cases, 7)

    if rk_jax_available()
        sampler = prepare_query(original, plan, :sampler)
        batch_labels = [99, 21, 42, -5, 10, 21]
        points = [collect(range(-0.2, 0.3; length = original.layout.total)) .+ j / 20
            for j in eachindex(batch_labels)]
        expected = [_partition_reference(u -> unit_value(u, k), p)
            for (p, k) in zip(points, batch_labels)]
        # The derivative kernel, of the density and through a caller's kernel.
        gradient(spec, want) = ReactiveKernels.ad_value_and_gradient_kernel(
            spec, AutoEnzyme(); active = :unconstrained, want)
        unit_gradient = native.gradient
        tilted = gradient(_tilted_unit(kernels), :tilted_log_density)
        by_kernel = [unit_gradient(p, k, kernels.data) for (p, k) in zip(points, batch_labels)]
        for (p, k, (value, slope)) in zip(points, batch_labels, by_kernel)
            v, g = tilted(p, k, kernels.data)
            @test v ≈ value + sum(p) / 2 rtol = 1e-14 atol = 1e-13
            @test g ≈ slope .+ 0.5 rtol = 1e-13 atol = 1e-13
        end
        mktempdir() do dir
            write(joinpath(dir, "model.py"), out.source)
            write(joinpath(dir, "inputs.py"), """
                import numpy as np
                raw = $(_rk_py_input(merge(raw, (; station = labels))))
                ownership = $(_rk_py_input(out.partition_data))
                points = np.array($(_rk_py(points)))
                labels = np.array($(_rk_py(batch_labels)))
                expected = $(_rk_py_input(Tuple(expected)))
                by_kernel = $(_rk_py_input(Tuple(by_kernel)))
                global_kernel = $(prepare(kernels.global_log_density)(first(points), kernels.data))
                global_reference = $(_rk_py_input(_partition_reference(global_query, first(points))))
                full_reference = $(_rk_py_input(_partition_reference(sampler, first(points))))
                """)
            # The runtime check every emitted module uses, for hand-written events,
            # with the imports an emitted module gives it: Python before 3.14
            # evaluates its `ArrayLike` annotation when it is defined (todo 0glndfx).
            write(joinpath(dir, "checks.py"), "import jax\nimport jax.numpy as jnp\n" *
                "from jax.typing import ArrayLike\n" * ReactiveKernelsJAX.CHECK)
            cp(joinpath(@__DIR__, "jax_partition.py"), joinpath(dir, "run.py"))
            @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "run.py"))`;
                stdout = stdout, stderr = stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON to run partition parity"
    end
end

module PartitionFieldTest
using ReactiveKernels, ReactiveKernelsPPL

# The joint prior has no JAX translation. Its geometry does.
struct Field{T}
    baseline::T
end
@kernel positive(u, shape, baseline) = begin
    return exp.(u)
end
@kernel inverse(x, shape, baseline) = begin
    return log.(x)
end
@kernel jacobian(u, shape, baseline) = begin
    return sum(u)
end
ReactiveKernelsPPL.sampling_geometry(::Type{Field}, args, shape) =
    ParameterGeometry(shape, :(length($(args[1]))); support = :lower_bounded,
        constrain = positive, unconstrain = inverse, logjac = jacobian)
function ReactiveKernelsPPL.sampling_logdensity(d::Field, x)
    score = 0.0
    previous = 0.0
    for i in eachindex(x)
        delta = log(x[i]) - d.baseline[i]
        score -= (delta - previous)^2 / 2 + log(x[i])
        previous = delta
    end
    score
end

const model = @rkppl begin
    field[1:length(baseline)] ~ Field(baseline)
    location ~ Normal(0.3, 1.7)
    z[1:length(baseline)] .~ Normal.(location, 0.9)
    mu = field[group] .+ z[group]
    y .~ Normal.(mu, 0.7)
end

function fixture(n)
    raw = (; baseline = collect(range(-0.2, 0.2; length = n)),
        group = repeat([1, 2, 1], n), y = repeat([0.4, -0.1, 0.7], n))
    plan = model(; raw.baseline, raw.group) | (; raw.y)
    built = build_kernel(plan)
    catalogue = density_factors(built, plan)
    shared = select_factors(catalogue, [f for f in catalogue
        if f.site == :location || (f.site == :field && f.kind == :log_jacobian)])
    units = Dict(k => select_factors(catalogue; site = :z, entries = i)
        for (i, k) in enumerate([10, 21]))
    empty = select_factors(catalogue, [])
    units[99] = empty
    kwargs = (; by = :y => repeat([10, 21, 10], n), global_factors = shared,
        unit_factors = units, expected_layout = built.layout)
    (; raw, plan, built, catalogue, shared, units, empty, kwargs)
end
end

@testset "partition-only JAX export keeps a field without its joint prior" begin
    fx = PartitionFieldTest.fixture(3)
    (; built, plan, catalogue, kwargs, empty) = fx
    only_options = (; kwargs..., partition_only = true)
    out = jax_source(built, plan, :y; only_options...)
    @test out.partition_data.labels == [10, 21, 99]
    @test [2, 3, 0] in out.partition_data.owners
    @test all(v -> any(!iszero, v), out.partition_data.owners)
    scores = ["log_density", "log_likelihood", "log_prior", "log_jacobian"]
    @test isdisjoint([f.name for f in out.source.functions], [scores; "constrain"])
    named = jax_source(built, plan, :y; only_options..., values = (:mu,))
    @test "constrain" in [f.name for f in named.source.functions]
    @test isdisjoint([f.name for f in named.source.functions], scores)

    prior = select_factors(catalogue; site = :field, kind = :prior)
    @test length(prior) == 1
    @test_throws ReactiveKernels.JAXEmissionError jax_source(built, plan, :y; kwargs...)
    @test_throws ReactiveKernels.JAXEmissionError jax_source(built, plan, :y;
        only_options..., global_factors = prior)
    @test_throws ReactiveKernels.JAXEmissionError jax_source(built, plan, :y;
        only_options..., unit_factors = Dict(10 => prior))
    @test_throws ContractValidationError jax_source(built, plan, :y;
        only_options..., global_factors = fx.units[10])
    more = PartitionFieldTest.fixture(17)
    @test_throws ContractValidationError jax_source(built, plan, :y;
        only_options..., expected_layout = more.built.layout)
    larger = jax_source(more.built, more.plan, :y; more.kwargs..., partition_only = true)
    @test larger.source.text == out.source.text
    blank = jax_source(built, plan, (); by = (), global_factors = empty,
        unit_factors = Dict(99 => empty), expected_layout = built.layout, partition_only = true)
    @test isempty(blank.partition_data.owners)

    # The kernels take the events the module refuses: the joint prior is native.
    p = collect(range(-0.2, 0.3; length = built.layout.total))
    obs = prepare_partition(built, plan, :y; by = kwargs.by)
    unit_value(u, k) = prepare_query(built, plan, fx.units[k])(u) + (k == 99 ? 0.0 : obs(u, k))
    kernels = partition_kernels(built, plan, :y; kwargs..., values = (:mu,))
    natural = constrain(built.layout, p)
    returned = _test_partition_kernels(kernels, [k => unit_value(p, k) for k in (10, 21, 99)],
        prepare_query(built, plan, fx.shared)(p),
        [[n => natural[n] for n in (:field, :location, :z)];
         :mu => natural.field[fx.raw.group] .+ natural.z[fx.raw.group]], p)
    @test last(returned) === :mu
    with_prior = partition_kernels(built, plan, :y; kwargs...,
        unit_factors = merge(fx.units, Dict(99 => prior)))
    @test prepare(with_prior.unit_log_density)(p, 99, with_prior.data) ≈
        prepare_query(built, plan, prior)(p)
    # One program: the kernels of one binding take another binding's data.
    larger_kernels = partition_kernels(more.built, more.plan, :y; more.kwargs...)
    q = collect(range(-0.2, 0.3; length = more.built.layout.total))
    @test prepare(kernels.unit_log_density)(q, 21, larger_kernels.data) ==
        prepare(larger_kernels.unit_log_density)(q, 21, larger_kernels.data)
    none = partition_kernels(built, plan, (); by = (), global_factors = empty,
        unit_factors = Dict(99 => empty), expected_layout = built.layout)
    @test prepare(none.unit_log_density)(p, 99, none.data) == 0.0
    @test prepare(none.global_log_density)(p, none.data) == 0.0

    if rk_jax_available()
        @test isfinite(prepare_query(built, plan, :sampler)(p))
        shared = prepare_query(built, plan, fx.shared)
        labels = [21, 99, 10, 21]
        expected = [_partition_reference(u -> unit_value(u, k), p) for k in labels]
        mktempdir() do dir
            write(joinpath(dir, "selected.py"), out.source)
            write(joinpath(dir, "named.py"), named.source)
            write(joinpath(dir, "blank.py"), blank.source)
            write(joinpath(dir, "inputs.py"), """
                import numpy as np
                raw = $(_rk_py_input(fx.raw))
                ownership = $(_rk_py_input(out.partition_data))
                more = $(_rk_py_input(more.raw))
                larger = $(_rk_py_input(larger.partition_data))
                blank = $(_rk_py_input(blank.partition_data))
                point = $(_rk_py_input(p))
                labels = $(_rk_py_input(labels))
                expected = $(_rk_py_input(Tuple(expected)))
                shared = $(_rk_py_input(_partition_reference(shared, p)))
                """)
            cp(joinpath(@__DIR__, "jax_partition_only.py"), joinpath(dir, "run.py"))
            @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "run.py"))`;
                stdout = stdout, stderr = stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON to run partition-only parity"
    end
end

module PartitionRuntimeChecksTest
using ReactiveKernels, ReactiveKernelsPPL

@traceable function checked_shift(x)
    x < 2.0 || throw(ArgumentError("location must be below two"))
    return x
end

@traceable function guarded_term(a, b, s)
    if b > 0.0
        a > -10.0 || throw(ArgumentError("guarded parameter below -10"))
        return log(abs(a) + s)
    end
    return s * b
end

const model = @rkppl begin
    location ~ Normal(0.3, 1.7)
    gate ~ Normal(0.0, 1.0)
    shift = checked_shift(location)
    anchor ~ Normal(shift, 1.0)
    z[1:K] .~ Normal.(shift, 0.9)
    mu = z[group] .+ guarded_term.(location, gate, scale)
    y .~ Normal.(mu, 0.7)
end

function fixture(n)
    raw = (; K = 3,
        group = repeat([1, 2, 1], n),
        scale = repeat([1.0, 2.0, 3.0], n),
        y = repeat([0.4, -0.1, 0.7], n))
    plan = model(; raw.K, raw.group, raw.scale) | (; raw.y)
    built = build_kernel(plan)
    catalogue = density_factors(built, plan)
    shared = select_factors(catalogue, [f for f in catalogue if f.site in (:location, :gate, :anchor)])
    units = Dict(k => select_factors(catalogue; site = :z, entries = i)
        for (i, k) in enumerate([10, 21, 42]))
    empty = select_factors(catalogue, [])
    units[99] = empty
    kwargs = (; by = :y => repeat([10, 21, 10], n), global_factors = shared,
        unit_factors = units, expected_layout = built.layout)
    (; raw, plan, built, catalogue, shared, units, empty, kwargs)
end
end

@testset "partitioned JAX export supports runtime_checks modes" begin
    fx = PartitionRuntimeChecksTest.fixture(1)
    more = PartitionRuntimeChecksTest.fixture(4)
    (; built, plan, kwargs, empty) = fx

    default_out = jax_source(built, plan, :y; kwargs...)
    raise_out = jax_source(built, plan, :y; kwargs..., runtime_checks = :raise)
    @test default_out.source.text == raise_out.source.text
    @test_throws ArgumentError jax_source(built, plan, :y; kwargs..., runtime_checks = :nan)
    @test_throws ArgumentError jax_source(built, plan, :y; kwargs..., runtime_checks = :quiet)

    checkify_out = jax_source(built, plan, :y; kwargs..., runtime_checks = :checkify)
    checkify_more = jax_source(more.built, more.plan, :y; more.kwargs..., runtime_checks = :checkify)
    @test checkify_more.source.text == checkify_out.source.text
    @test !occursin("jax.debug.callback", checkify_out.source.text)
    @test occursin("checkify.check(", checkify_out.source.text)

    checkify_only = jax_source(built, plan, :y; kwargs...,
        partition_only = true, values = (:mu,), runtime_checks = :checkify)
    @test !occursin("jax.debug.callback", checkify_only.source.text)
    @test "constrain" in [f.name for f in checkify_only.source.functions]

    checkify_f32 = jax_source(built, plan, :y; kwargs...,
        partition_only = true, float_type = Float32, runtime_checks = :checkify)
    @test !occursin("jax.debug.callback", checkify_f32.source.text)

    blank_checkify = jax_source(built, plan, (); by = (), global_factors = empty,
        unit_factors = Dict(99 => empty), expected_layout = built.layout,
        partition_only = true, runtime_checks = :checkify)
    @test occursin("from jax.experimental import checkify", blank_checkify.source.text)
    @test !occursin("jax.debug.callback", blank_checkify.source.text)

    debug_out = jax_source(built, plan, :y; kwargs..., runtime_checks = :debug_check)
    debug_more = jax_source(more.built, more.plan, :y; more.kwargs..., runtime_checks = :debug_check)
    @test debug_more.source.text == debug_out.source.text
    @test !occursin("has_error", debug_out.source.text)
    @test !occursin("jax.debug.callback", debug_out.source.text)
    @test occursin("checkify.debug_check(", debug_out.source.text)

    blank_debug = jax_source(built, plan, (); by = (), global_factors = empty,
        unit_factors = Dict(99 => empty), expected_layout = built.layout,
        partition_only = true, runtime_checks = :debug_check)
    @test occursin("from jax.experimental import checkify", blank_debug.source.text)
    @test !occursin("has_error", blank_debug.source.text)

    jax_ext = Base.get_extension(ReactiveKernelsPPL, :ReactiveKernelsPPLJAXExt)
    @test occursin("def _rk_strict_batch(", jax_ext._jax_partition_checks("", :checkify, "def _rk_strict_batch(fn): pass"))
    @test !occursin("def _rk_strict_batch(", jax_ext._jax_partition_checks("", :checkify, "def _rk_checks(c): pass"))
    @test occursin("def _rk_checked_unit(", jax_ext._jax_partition_checks("", :checkify, "def _rk_checks(c): pass"))

    if rk_jax_available()
        u_base = collect(range(-0.2, 0.3; length = built.layout.total))
        mktempdir() do dir
            write(joinpath(dir, "ref_mod.py"), default_out.source)
            write(joinpath(dir, "chk_mod.py"), checkify_out.source)
            write(joinpath(dir, "chk_only.py"), checkify_only.source)
            write(joinpath(dir, "chk_f32.py"), checkify_f32.source)
            write(joinpath(dir, "chk_blank.py"), blank_checkify.source)
            write(joinpath(dir, "dbg_mod.py"), debug_out.source)
            write(joinpath(dir, "dbg_blank.py"), blank_debug.source)
            write(joinpath(dir, "inputs.py"), """
                import numpy as np
                raw = $(_rk_py_input(fx.raw))
                ownership = $(_rk_py_input(checkify_out.partition_data))
                ownership_only = $(_rk_py_input(checkify_only.partition_data))
                ownership_f32 = $(_rk_py_input(checkify_f32.partition_data))
                ownership_blank = $(_rk_py_input(blank_checkify.partition_data))
                u_base = np.array($(_rk_py(u_base)))
                """)
            cp(joinpath(@__DIR__, "jax_partition_runtime_checks.py"), joinpath(dir, "run.py"))
            @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "run.py"))`;
                stdout = stdout, stderr = stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON to run partitioned runtime_checks parity"
    end
end
