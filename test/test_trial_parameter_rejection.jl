module TrialParameterRejectionTests
# A distribution argument computed from the trial point that the computer
# cannot evaluate (NaN, negative infinity, or zero where positivity is strict)
# rejects the trial; every other failed check still throws. Decision
# ReactiveKernels:snag.evaluate-the-pub-0812f0b1 2026-12-21T17-21-35-222-10lkpsv,
# "reject nonfinite failures and forbidden zeros" (`src/trial_parameters.jl`).
using Test, Libdl, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernels: DistributionParameterFailure
import Distributions as D, Enzyme
using DifferentiationInterface: AutoEnzyme
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

const PPL = ReactiveKernelsPPL
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const TRIAL = PPL._TRIAL_PARAMETER_CHECK
const FIXED = PPL._PARAMETER_CHECK

# The reported synthetic model: a beta-binomial shape `w / (1 + w)` with
# `w = exp(a)` is strictly inside (0, 1) for every finite `a`, but evaluates to
# `Inf / Inf = NaN` at `a = 800` and underflows to zero at `a = -800`. The other
# shape is bound data. The reported fit's first failing trial reached
# coordinates of +1148.0 and -2521.6944277551856 (co-report
# d391b788-a3d7-47b3-a1a8-62942ed47bfd).
const REJECTED = ([800.0], [-800.0], [1148.0], [-2521.6944277551856])
const PROBE = @rkppl begin
    a ~ Normal(0, 1)
    w = exp(a)
    alpha = w / (1.0 + w)
    y ~ D.BetaBinomial(5, alpha, b)
end
# The same law with a literal fixed shape and a trial-dependent one that can be
# a finite negative.
const LINEAR = @rkppl begin
    a ~ Normal(0, 1)
    y ~ D.BetaBinomial(n, a, 2.0)
end
# A nonnegative mapping: zero is a valid Poisson rate. With `c = 1` the rate is
# zero at `a = 0`, a finite negative for `a > 0` and negative infinity at
# `a = 800`.
const RATE = @rkppl begin
    a ~ Normal(0, 1)
    rate = c - exp(a)
    y ~ D.Poisson(rate)
end
# Repeated observations in one plate: a computed shape per observation beside
# bound shapes.
const REPEATED = @rkppl begin
    a[1:J] .~ Normal.(0, 1)
    w = exp.(a)
    alpha = w ./ (1.0 .+ w)
    y .~ D.BetaBinomial.(n, alpha, b)
end
# A cell local of an authored plate.
const PLATED = @rkppl begin
    a ~ Normal(0, 1)
    @plate for i in eachindex(y)
        w = exp(a + x[i])
        alpha = w / (1.0 + w)
        y[i] ~ D.BetaBinomial(n[i], alpha, b[i])
    end
end
# No argument depends on the trial point.
const FIXED_ONLY = @rkppl begin
    a ~ Normal(0, 1)
    z ~ Normal(exp(a), 1)
    y ~ D.BetaBinomial(5, s, b)
end
# An unrelated exception in a program that keeps the handler.
unrelated(a) = a > 100 ? throw(ArgumentError("unrelated failure")) : exp(a) / (1 + exp(a))
const UNRELATED = @rkppl begin
    a ~ Normal(0, 1)
    alpha = unrelated(a)
    y ~ D.BetaBinomial(5, alpha, 2.0)
end

# The checks of a program, as `(check, argument)` pairs in program order.
function checks(ex, out = Tuple{Any,Any}[])
    ex isa Expr || return out
    if Meta.isexpr(ex, :call, 3) && ex.args[1] in (TRIAL, FIXED)
        push!(out, (ex.args[1], ex.args[2]))
    end
    foreach(a -> checks(a, out), ex.args)
    return out
end
program(plan, built) = kernel_expr(plan, built.layout)

# Bytes a warmed call allocates. The arguments are passed, not captured: a
# testset local reassigned later is boxed in a closure.
_measure(f::F, args::Vararg{Any,N}) where {F,N} =
    (f(args...); f(args...); @allocated f(args...))

@testset "only arguments computed from the trial point use the trial check" begin
    plan = PROBE(; b = 2.0) | (; y = 2)
    found = checks(program(plan, build_kernel(plan)))
    @test found == [(TRIAL, :alpha), (FIXED, :b)]
    plan = LINEAR(; n = 5) | (; y = 2)
    found = checks(program(plan, build_kernel(plan)))
    @test length(found) == 2 && found[1] == (TRIAL, :a) && first(found[2]) === FIXED
    plan = FIXED_ONLY(; s = 0.5, b = 2.0) | (; y = 2, z = 0.3)
    @test all(c -> first(c) === FIXED, checks(program(plan, build_kernel(plan))))
    # Inside the observation plate, the cell argument read from `alpha` is a
    # trial, the one read from the bound `b` is not.
    plan = REPEATED(; J = 3, n = [5, 4, 6], b = [2.0, 1.5, 3.0]) | (; y = [2, 1, 3])
    found = checks(program(plan, build_kernel(plan)))
    @test count(c -> first(c) === TRIAL, found) == 1
    @test count(c -> first(c) === FIXED, found) == 1
    plan = PLATED(; x = [0.1, -0.3], n = [5, 4], b = [2.0, 1.5]) | (; y = [2, 1])
    found = checks(program(plan, build_kernel(plan)))
    @test count(c -> first(c) === TRIAL, found) == 1
    @test count(c -> first(c) === FIXED, found) == 1
    # A direct graph call keeps the constructor's own checks.
    direct = sampling_distribution_graph(D.BetaBinomial, (:n, :alpha, :b))
    @test [first(c) for c in checks(direct)] == [FIXED, FIXED]
end

@testset "a trial whose shape is NaN or underflows is rejected and the query recovers" begin
    plan = PROBE(; b = 2.0) | (; y = 2)
    built = build_kernel(plan)
    good = [0.2]
    q = prepare_sampler(built, plan, good; backend = BACKEND)
    @test q isa PPL._FallibleSampler
    @test q.kernel isa NonAllocatingKernel && q.ad.kernel isa NonAllocatingKernel
    g = zeros(1)
    value, returned = sampler_value_and_gradient!(q, g, good)
    @test returned === g
    @test value === -2.929518222099612 && g == [0.10628344403966605]
    for x in REJECTED
        @test_throws DistributionParameterFailure q.kernel(x)
        @test q(x) == -Inf
        fill!(g, 1.0)
        v, result = sampler_value_and_gradient!(q, g, x)
        @test v == -Inf && result === g && all(isnan, g)
        # The same query and buffer at a valid point.
        v, result = sampler_value_and_gradient!(q, g, good)
        @test result === g && v === -2.929518222099612 && g == [0.10628344403966605]
        @test q(good) === -2.929518222099612
    end
    @test _measure(q, good) == 0
    @test _measure(sampler_value_and_gradient!, q, g, good) == 0
    # The ordinary program and the density query.
    q = prepare_sampler(built, plan, good; backend = BACKEND, nonallocating = false)
    @test q isa PPL._FallibleSampler
    for x in REJECTED
        @test q(x) == -Inf
        v, result = sampler_value_and_gradient!(q, g, x)
        @test v == -Inf && result === g && all(isnan, g)
        @test sampler_value_and_gradient!(q, g, good) ==
              (-2.929518222099612, [0.10628344403966605])
    end
    # The density query, with no reverse pass, raises the typed failure; the
    # sampler target above is where it becomes -Inf. The same query then
    # evaluates the valid point exactly.
    density = prepare_query(built, plan, :sampler)
    @test density(good) === -2.929518222099612
    for x in REJECTED
        @test_throws DistributionParameterFailure density(x)
        @test density(good) === -2.929518222099612
    end
end

@testset "invalid fixed inputs still throw" begin
    for bad in (NaN, -1.0, 0.0)
        plan = PROBE(; b = bad) | (; y = 2)
        built = build_kernel(plan)
        @test_throws DomainError prepare_query(built, plan, :sampler)([0.2])
        @test_throws DomainError begin
            q = prepare_sampler(built, plan, [0.2]; backend = BACKEND)
            q([0.2])
        end
        @test_throws DomainError begin
            q = prepare_sampler(built, plan, [0.2]; backend = BACKEND)
            sampler_value_and_gradient!(q, zeros(1), [0.2])
        end
    end
    # An invalid trial count.
    @test_throws DomainError begin
        plan = LINEAR(; n = -1) | (; y = 2)
        prepare_query(build_kernel(plan), plan, :sampler)([0.3])
    end
end

@testset "zero follows the mapping and finite negatives still throw" begin
    plan = LINEAR(; n = 5) | (; y = 2)
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, [0.3]; backend = BACKEND)
    @test q isa PPL._FallibleSampler
    g = zeros(1)
    # A strictly positive shape: zero rejects, a finite negative is an error.
    @test q([0.0]) == -Inf
    @test sampler_value_and_gradient!(q, g, [0.0])[1] == -Inf && all(isnan, g)
    @test_throws DomainError q([-0.5])
    @test_throws DomainError sampler_value_and_gradient!(q, g, [-0.5])
    @test isfinite(q([0.3]))
    # A nonnegative rate: zero is valid, a finite negative is an error, and
    # negative infinity or NaN reject.
    plan = RATE(; c = 1.0) | (; y = 0)
    built = build_kernel(plan)
    good = [-1.0]
    q = prepare_sampler(built, plan, good; backend = BACKEND)
    @test q isa PPL._FallibleSampler
    expected = sampler_value_and_gradient!(q, g, good)
    expected = (expected[1], copy(expected[2]))
    @test isfinite(expected[1]) && all(isfinite, expected[2])
    @test q([0.0]) ≈ D.logpdf(D.Normal(), 0.0)
    @test isfinite(sampler_value_and_gradient!(q, g, [0.0])[1])
    @test_throws DomainError q([0.5])
    @test_throws DomainError sampler_value_and_gradient!(q, g, [0.5])
    density = prepare_query(built, plan, :sampler)
    for x in ([800.0], [NaN])
        @test_throws DistributionParameterFailure density(x)
        @test q(x) == -Inf
        fill!(g, 1.0)
        @test sampler_value_and_gradient!(q, g, x)[1] == -Inf && all(isnan, g)
        @test sampler_value_and_gradient!(q, g, good) == expected
    end
end

@testset "repeated observations reject only their computed shapes" begin
    plan = REPEATED(; J = 3, n = [5, 4, 6], b = [2.0, 1.5, 3.0]) | (; y = [2, 1, 3])
    built = build_kernel(plan)
    good = [0.2, -0.1, 0.4]
    q = prepare_sampler(built, plan, good; backend = BACKEND)
    @test q isa PPL._FallibleSampler
    g = zeros(3)
    expected = sampler_value_and_gradient!(q, g, good)
    expected = (expected[1], copy(expected[2]))
    @test isfinite(expected[1]) && all(isfinite, expected[2])
    for x in ([0.2, 800.0, 0.4], [-800.0, -0.1, 0.4])
        @test q(x) == -Inf
        v, result = sampler_value_and_gradient!(q, g, x)
        @test v == -Inf && result === g && all(isnan, g)
        @test sampler_value_and_gradient!(q, g, good) == expected
    end
    @test _measure(sampler_value_and_gradient!, q, g, good) == 0
    bad = REPEATED(; J = 3, n = [5, 4, 6], b = [2.0, NaN, 3.0]) | (; y = [2, 1, 3])
    @test_throws DomainError prepare_query(build_kernel(bad), bad, :sampler)(good)
    # An authored plate's cell local.
    plan = PLATED(; x = [0.1, -0.3], n = [5, 4], b = [2.0, 1.5]) | (; y = [2, 1])
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, [0.2]; backend = BACKEND)
    @test q isa PPL._FallibleSampler
    g = zeros(1)
    expected = sampler_value_and_gradient!(q, g, [0.2])
    expected = (expected[1], copy(expected[2]))
    @test isfinite(expected[1]) && all(isfinite, expected[2])
    for x in ([800.0], [-800.0])
        @test q(x) == -Inf
        v, result = sampler_value_and_gradient!(q, g, x)
        @test v == -Inf && result === g && all(isnan, g)
        @test sampler_value_and_gradient!(q, g, [0.2]) == expected
    end
    bad = PLATED(; x = [0.1, -0.3], n = [5, 4], b = [2.0, -1.0]) | (; y = [2, 1])
    @test_throws DomainError prepare_query(build_kernel(bad), bad, :sampler)([0.2])
end

@testset "programs without a trial check keep no handler" begin
    plan = FIXED_ONLY(; s = 0.5, b = 2.0) | (; y = 2, z = 0.3)
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, [0.2]; backend = BACKEND)
    @test q isa PPL._InfallibleSampler
    @test isfinite(q([0.2])) && isfinite(q([-3.0]))
end

@testset "unrelated errors propagate through the handler" begin
    plan = UNRELATED() | (; y = 2)
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, [0.2]; backend = BACKEND)
    @test q isa PPL._FallibleSampler
    @test_throws ArgumentError q([200.0])
    @test_throws ArgumentError sampler_value_and_gradient!(q, zeros(1), [200.0])
    @test isfinite(q([0.2]))
end

# The emitted densities: JAX rejects the trial (-inf), C++ reports status 12,
# JavaScript names the failure.
function jax_density_of(model, data, observed)
    plan = model(; data...) | observed
    built = build_kernel(plan)
    source = jax_source(built, plan)
    inputs = merge(data, observed)
    names = first.(only(f for f in source.functions if f.name == "prepare_data").inputs)
    raw = Tuple(getproperty(inputs, Symbol(name)) for name in names)
    density(u) = rk_jax_evaluate(source, "log_density", (u, raw...); prepare = :arguments).value
    return density, prepare_query(built, plan, :sampler)
end

@testset "JAX rejects the failed trial" begin
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        # The probe's density, with its trial count as a one-entry vector.
        for (model, data, observed, good, failing) in (
                (REPEATED, (; J = 1, n = [5], b = [2.0]), (; y = [2]), [0.2], REJECTED),
                (REPEATED, (; J = 3, n = [5, 4, 6], b = [2.0, 1.5, 3.0]), (; y = [2, 1, 3]),
                 [0.2, -0.1, 0.4], ([0.2, 800.0, 0.4], [-800.0, -0.1, 0.4])))
            jax_density, native = jax_density_of(model, data, observed)
            @test jax_density(good) ≈ native(good) rtol = 1e-12
            for u in failing
                @test jax_density(u) == -Inf
            end
        end
        @test jax_density_of(REPEATED, (; J = 1, n = [5], b = [2.0]), (; y = [2]))[2]([0.2]) ===
              -2.929518222099612
        # Unsupported in RK 0.2.200: a static integer count beside a shape
        # computed from the trial point fails in the emitted `_logrising_value`
        # (snag ReactiveKernels `jax-logrising-co-bb43c92a`).
        jax_density, _ = jax_density_of(PROBE, (; b = 2.0), (; y = 2))
        @test_broken jax_density([0.2]) ≈ -2.929518222099612 rtol = 1e-12
    end
end

@testset "JavaScript names the failed trial" begin
    plan = PROBE(; b = 2.0) | (; y = 2)
    density = prepare_query(build_kernel(plan), plan, :sampler)
    source = ReactiveKernels.js_source(density; types = (; unconstrained = Vector{Float64}),
                                       name = :density)
    @test occursin("DistributionParameterFailure", source)
    if ReactiveKernels._js_default_node() === nothing
        @test_skip "no node on the PATH"
    else
        good, rejected... = ReactiveKernels.js_run(source, :density, [([0.2],), map(tuple, REJECTED)...])
        @test good.error === nothing && good.value ≈ density([0.2])
        for r in rejected
            @test r.julia_error && r.error == "DistributionParameterFailure"
        end
    end
end

# A `cpp_source` entry's C arguments (docs `cpp-rkppl`, "Inputs"): the point
# and its length, the data in sorted name order and then the values the data
# entry computes (a Float64 a double, an integer an `int64_t`, a vector its
# pointer and length), and the value last.
c_args(x::AbstractFloat) = ((Cdouble,), (Float64(x),))
c_args(x::Integer) = ((Int64,), (Int64(x),))
c_args(x::Vector{Float64}) = ((Ptr{Cdouble}, Int64), (x, length(x)))
function entry_inputs(plan)
    raw, full = entry_data(plan; derived = false), entry_data(plan)
    (values(raw)..., (full[k] for k in keys(full) if !haskey(raw, k))...)
end
function cpp_status(entry, u, inputs)
    parts = map(c_args, (u, inputs...))
    types = foldl((a, p) -> (a..., p[1]...), parts; init = ())
    args = foldl((a, p) -> (a..., p[2]...), parts; init = ())
    names = [Symbol(:arg, i) for i in 1:length(types) + 1]
    call = @eval ($(names...),) -> ccall($entry, Cint, ($(types...), Ref{Cdouble}), $(names...))
    value = Ref(7.0)
    s = Base.invokelatest(call, args..., value)
    return s, value[]
end
const COMPILER = Sys.which("c++")
const BOOST = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
boost_flags() = isempty(BOOST) ? String[] : ["-isystem", BOOST]
function has_boost(dir)
    COMPILER === nothing && return false
    probe = joinpath(dir, "boost.cpp")
    write(probe, "#include <boost/math/special_functions/gamma.hpp>\n")
    success(pipeline(`$COMPILER -std=c++17 -fsyntax-only $(boost_flags()) $probe`; stderr = devnull))
end

@testset "C++ reports the failed trial as status 12" begin
    plans = [PROBE(; b = 2.0) | (; y = 2), PROBE(; b = NaN) | (; y = 2)]
    builts = map(build_kernel, plans)
    sources = [cpp_source(built, plan; name = :probe_lp) for (built, plan) in zip(builts, plans)]
    @test allequal(sources)
    mktempdir() do dir
        needs_boost = occursin("boost/", first(sources))
        COMPILER !== nothing && (!needs_boost || has_boost(dir)) ||
            (@test_skip "a C++17 compiler$(needs_boost ? " and Boost.Math" : "") is needed"; return)
        file, library = joinpath(dir, "probe.cpp"), joinpath(dir, "probe." * Libdl.dlext)
        write(file, first(sources))
        run(`$COMPILER -std=c++17 -O1 -fPIC -shared -fno-exceptions $(boost_flags()) $file -o $library`)
        handle = Libdl.dlopen(library)
        try
            entry = Libdl.dlsym(handle, :probe_lp)
            good, fixed = plans
            @test keys(entry_data(good; derived = false)) == (:b, :y)
            status(plan, u) = cpp_status(entry, u, entry_inputs(plan))
            s, value = status(good, [0.2])
            @test s == 0 && isapprox(value, -2.929518222099612; rtol = 1e-12)
            for x in REJECTED
                @test status(good, x) == (12, 7.0)
            end
            # A NaN fixed shape is the ordinary domain error.
            @test first(status(fixed, [0.2])) == 4
        finally
            Libdl.dlclose(handle)
        end
    end
end

end
