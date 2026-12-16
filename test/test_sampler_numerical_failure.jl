module SamplerNumericalFailureTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme, LinearAlgebra
using DifferentiationInterface: AutoEnzyme
import LogDensityProblems
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

# A point where a numerical method cannot evaluate the model, such as an ODE
# its solver cannot integrate there (`ReactiveKernels.NumericalFailure`), is
# outside the support of RKPPL's density targets: they answer -Inf, as Stan
# rejects a proposal whose ODE solve fails, and every other exception still
# propagates (snag rk-ode-solve-fai-3c664466). WarmupHMC and Pathfinder take
# -Inf as a divergent leaf or a rejected line-search point.

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# Stands in for an ODE solve: the solver's typed failure above `limit`, and an
# ordinary error, which is not a numerical failure, below `-limit`.
function _nf_location(m, limit)
    m > limit && throw(ReactiveKernels.ODESolveFailure("test solver", :Unstable, m))
    m < -limit && throw(ArgumentError("not a numerical failure"))
    return 2m
end

const MODEL = @rkppl begin
    mu ~ Normal(0, 1)
    y .~ Normal.(_nf_location(mu, limit), 1.0)
end

const Y = [0.3, -0.1, 0.5, 0.2]

@testset "density targets answer -Inf for a numerical failure only" begin
    plan = MODEL(; limit = 1.5) | (; y = Y)
    built = build_kernel(plan)
    @test built.layout.total == 1
    good, failing, buggy = [0.4], [2.0], [-2.0]
    for nonallocating in (:auto, false)
        q = prepare_sampler(built, plan, good; backend = BACKEND, nonallocating)
        g = zeros(1)
        expected = sampler_value_and_gradient!(q, g, good)
        expected = (expected[1], copy(expected[2]))
        @test isfinite(expected[1]) && all(isfinite, expected[2])
        @test q(good) == expected[1]

        @test q(failing) == -Inf
        value, returned = sampler_value_and_gradient!(q, g, failing)
        @test value == -Inf
        @test returned === g && all(isnan, g)
        @test LogDensityProblems.logdensity(q, failing) == -Inf
        value, gradient = LogDensityProblems.logdensity_and_gradient(q, failing)
        @test value == -Inf && length(gradient) == 1

        # Anything else is not outside the support: it propagates.
        @test_throws ArgumentError q(buggy)
        @test_throws ArgumentError sampler_value_and_gradient!(q, g, buggy)
        @test_throws ArgumentError LogDensityProblems.logdensity_and_gradient(q, buggy)
        # The query evaluates the next point as before.
        @test sampler_value_and_gradient!(q, g, good) == expected
        @test q(good) == expected[1]
    end
    # The retained presets have no value there: that call throws the failure.
    q = prepare_sampler(built, plan, good; backend = BACKEND, retain = (:pointwise,))
    @test_throws ReactiveKernels.ODESolveFailure sampler_value_gradient_and_retained!(q, zeros(1), failing)
    @test first(sampler_value_gradient_and_retained!(q, zeros(1), good)) == q(good)
end

# A covariance, scale matrix or Cholesky factor computed from parameters can be
# valid in exact arithmetic and still not factor in floating point at a point a
# sampler proposes: scales many orders of magnitude apart lose the small part
# to rounding, and an overflowing scale makes entries `Inf`. That point is
# outside the support too (`ReactiveKernels.FactorizationFailure`, decision
# 1xy7nz7, snag mvnormal-paramet-e521c2fe): density targets answer -Inf, as
# Stan rejects it, and a plain query raises.
const CELL_COVARIANCE = @rkppl begin
    mu ~ Normal(0, 1)
    log_sigma ~ Normal(0, 1)
    log_tau ~ Normal(0, 1)
    @plate for i in eachindex(y)
        y[i] ~ MvNormal(fill(mu, length(y[i])), exp(2log_sigma) .* A[i] .+ exp(2log_tau) .* J[i])
    end
end
const ROWS_COVARIANCE = @rkppl begin
    log_sigma ~ Normal(0, 1)
    log_tau ~ Normal(0, 1)
    Sigma = exp(2log_sigma) .* I3 .+ exp(2log_tau) .* J3
    eachrow(b[1:2, 1:3]) .~ MvNormal(zeros(3), Sigma)
    y ~ MvNormal(zeros(3), Sigma)
    seen ~ Normal(sum(b), 1.0)
end
# `seen` reads `b`, so the rows are parameters and their law is in the
# density, and with them the scale matrix of that law and `log_tau`, which
# only that matrix reads in `ROWS_STUDENT`.
const ROWS_STUDENT = @rkppl begin
    log_sigma ~ Normal(0, 1)
    log_tau ~ Normal(0, 1)
    Sigma = exp(2log_sigma) .* I3 .+ exp(2log_tau) .* J3
    eachrow(b[1:2, 1:3]) .~ MvTDist(5, zeros(3), Sigma)
    y ~ Normal(log_sigma, 1)
    seen ~ Normal(sum(b), 1.0)
end
const SHARED_COVARIANCE = @rkppl begin
    log_sigma ~ Normal(0, 1)
    log_tau ~ Normal(0, 1)
    Sigma = exp(2log_sigma) .* I3 .+ exp(2log_tau) .* J3
    eachrow(Y) .~ MvNormal.(eachrow(M), Ref(Sigma))
end
const FACTOR = @rkppl begin
    log_sigma ~ Normal(0, 1)
    log_tau ~ Normal(0, 1)
    y ~ MvNormalCholesky(zeros(3), exp(log_sigma) .* L3 .+ exp(log_tau) .* L3)
end
# A plate cell's matrix computed from per-cell matrices of different sizes is
# held packed in a JAX module (todo 06xoazm): a covariance (CELL_COVARIANCE)
# and a factor.
const CELL_FACTOR = @rkppl begin
    log_sigma ~ Normal(0, 1)
    log_tau ~ Normal(0, 1)
    @plate for i in eachindex(y)
        y[i] ~ MvNormalCholesky(zeros(length(y[i])), exp(log_sigma) .* L[i] .+ exp(log_tau) .* L[i])
    end
end

const CELL_DATA = (; A = [Matrix(1.0I, n, n) for n in (3, 2, 4)],
                   J = [ones(n, n) for n in (3, 2, 4)],
                   y = [[0.3, -0.2, 0.5], [0.1, 0.4], [-0.3, 0.2, 0.6, 0.1]])
const I3, J3 = Matrix(1.0I, 3, 3), ones(3, 3)

# Scales far apart, an overflowing scale, an underflowing one, `NaN`.
const COVARIANCE_POINTS = ((:log_tau => 20.0,), (:log_tau => 400.0,), (:log_sigma => -400.0,),
                           (:log_sigma => NaN,))
# A factor scaled as a whole fails where it overflows, vanishes or is `NaN`.
const FACTOR_POINTS = ((:log_tau => 800.0,), (:log_sigma => -800.0, :log_tau => -800.0),
                       (:log_sigma => NaN,))
# Each model with its data, its observations and the points where it fails.
const FAILURE_CASES = (
    (CELL_COVARIANCE, (; A = CELL_DATA.A, J = CELL_DATA.J), (; y = CELL_DATA.y), COVARIANCE_POINTS),
    (ROWS_COVARIANCE, (; I3, J3), (; y = [0.2, -0.4, 0.1], seen = 0.5), COVARIANCE_POINTS),
    (ROWS_STUDENT, (; I3, J3), (; y = 0.3, seen = 0.5), COVARIANCE_POINTS),
    (SHARED_COVARIANCE, (; I3, J3, M = [0.1 0.0 -0.1; 0.2 0.1 0.0]),
        (; Y = [0.3 -0.2 0.5; 0.1 0.4 0.0]), COVARIANCE_POINTS),
    (FACTOR, (; L3 = [1.0 0.0 0.0; 0.5 1.0 0.0; 0.2 0.3 1.0]), (; y = [0.2, -0.4, 0.1]),
        FACTOR_POINTS),
    (CELL_FACTOR, (; L = [[1.0 0.0 0.0; 0.5 1.0 0.0; 0.2 0.3 1.0], [1.0 0.0; -0.4 1.0]]),
        (; y = [[0.2, -0.4, 0.1], [0.3, 0.5]]), FACTOR_POINTS))

# The origin of the unconstrained coordinates, and each failing point beside it.
function _failure_points(built, points)
    names = coordinate_names(built.layout)
    good = zeros(built.layout.total)
    failing = map(points) do point
        u = copy(good)
        for (name, value) in point
            u[findfirst(==(name), names)] = value
        end
        u
    end
    return good, failing
end

@testset "a covariance that cannot be factored is a numerical failure" begin
    for (model, data, observed, points) in FAILURE_CASES
        plan = model(; data...) | observed
        built = build_kernel(plan)
        good, failing = _failure_points(built, points)
        for nonallocating in (:auto, false)
            q = prepare_sampler(built, plan, good; backend = BACKEND, nonallocating)
            @test q isa ReactiveKernelsPPL._FallibleSampler
            g = zeros(length(good))
            expected = sampler_value_and_gradient!(q, g, good)
            expected = (expected[1], copy(expected[2]))
            @test isfinite(expected[1]) && all(isfinite, expected[2])
            for u in failing
                @test q(u) == -Inf
                value, returned = sampler_value_and_gradient!(q, g, u)
                @test value == -Inf && returned === g && all(isnan, g)
                @test LogDensityProblems.logdensity(q, u) == -Inf
            end
            # The query evaluates the next point as before.
            @test sampler_value_and_gradient!(q, g, good) == expected
            @test q(good) == expected[1]
        end
        # Outside a sampler target the failure is raised.
        density = prepare_query(built, plan, :sampler)
        @test isfinite(Base.invokelatest(density, good))
        for u in failing
            @test_throws ReactiveKernels.FactorizationFailure Base.invokelatest(density, u)
        end
    end
end

# The density functions `jax_source` emits reject such a point too: they answer
# -inf, as the native sampler targets answer -Inf.
@testset "a JAX density answers -inf where a covariance cannot be factored" begin
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        for (model, data, observed, points) in FAILURE_CASES
            plan = model(; data...) | observed
            built = build_kernel(plan)
            good, failing = _failure_points(built, points)
            source = jax_source(built, plan)
            inputs = merge(data, observed)
            names = first.(only(f for f in source.functions if f.name == "prepare_data").inputs)
            raw = Tuple(getproperty(inputs, Symbol(name)) for name in names)
            jax_density(u) = rk_jax_evaluate(source, "log_density", (u, raw...);
                                             prepare = :arguments).value
            native = Base.invokelatest(prepare_query(built, plan, :sampler), good)
            @test jax_density(good) ≈ native rtol = 1e-10
            for u in failing
                @test jax_density(u) == -Inf
            end
        end
    end
end

# The check reads what a program holds (`numerical_failure.jl`). Elements
# whose type says everything, such as a non-allocating kernel's per-cell
# buffers, are judged by that type alone; an element type that can hold
# anything is still read element by element.
@testset "plain-data buffers are judged by their element type" begin
    PPL = ReactiveKernelsPPL
    cells = [zeros(3) for _ in 1:2048]
    s = PPL._FailureScan(PPL._numerical_failure_free_roots())
    @test PPL._failure_free(s, cells)
    # The outer vector alone: no cell was read.
    @test length(s.seen) == 1
    @test !PPL._numerical_failure_possible(Any[cells, [Int[] for _ in 1:3], fill(1.0, 2, 2)])
    for f in PPL._ODE_FUNCTIONS
        @test PPL._numerical_failure_possible([Any[f]])
        @test PPL._numerical_failure_possible(Any[cells, Any[f]])
    end
end

# Every preparation of a shared build holds the same compiled bodies and model
# functions, so the check keeps each one's answer for the world it read it in.
# A method added to what one calls moves the world, and it is read again. What
# reads a mutable value (a constant container of functions) is read on every
# check: its contents can change in the same world.
@testset "the program check reads a compiled body again in a new world" begin
    PPL = ReactiveKernelsPPL
    caller = Core.eval(@__MODULE__, :(module SamplerWorldCaller
        _world_caller_helper(x) = x + 1
        const _world_table = Any[exp]
    end))
    RGFs = ReactiveKernels.RuntimeGeneratedFunctions
    RGFs.init(caller)
    name = gensym(:world_helper)
    Core.eval(PPL.PPLGeneratedModels, :($name(x) = 2x))
    helper = getglobal(PPL.PPLGeneratedModels, name)
    body = RGFs.RuntimeGeneratedFunction(caller, caller,
        :(x -> $(GlobalRef(PPL.PPLGeneratedModels, name))(x)))
    wrapped = Tuple{typeof(body)}
    @test PPL._numerical_failure_witness(wrapped) === nothing
    # Kept for this world: the enclosing type, body and model function it calls.
    @test haskey(PPL._TYPE_ANSWERS, wrapped)
    @test haskey(PPL._TYPE_ANSWERS, typeof(body))
    @test haskey(PPL._TYPE_ANSWERS, typeof(helper))
    @test PPL._numerical_failure_witness(body) === nothing
    Core.eval(PPL.PPLGeneratedModels,
        :($name(x::Int) = $(GlobalRef(caller, :_world_caller_helper))(x)))
    witness = PPL._numerical_failure_witness(wrapped)
    @test occursin("_world_caller_helper", repr(witness))
    @test PPL._numerical_failure_witness(wrapped) === witness
    @test PPL._numerical_failure_witness(body) === witness
    @test PPL._numerical_failure_possible(body)
    @test PPL._numerical_failure_possible((helper,))
    # A body that reads a constant container makes its enclosing type volatile too.
    reader = RGFs.RuntimeGeneratedFunction(caller, caller, :(x -> _world_table[1](x)))
    readers = Tuple{typeof(reader)}
    @test PPL._numerical_failure_witness(readers) === nothing
    @test !haskey(PPL._TYPE_ANSWERS, typeof(reader))
    @test !haskey(PPL._TYPE_ANSWERS, readers)
    caller._world_table[1] = caller._world_caller_helper
    @test occursin("_world_caller_helper", repr(PPL._numerical_failure_witness(readers)))
    @test occursin("_world_caller_helper", repr(PPL._numerical_failure_witness(reader)))
end

@testset "type answers depend on the scan's roots and fallible entries" begin
    PPL = ReactiveKernelsPPL
    roots = PPL._current_failure_free_roots()
    entries = PPL._fallible_entries()
    T = Tuple{typeof(exp)}
    @test PPL._failure_free_type(PPL._FailureScan(roots, entries), T)
    # Tuple itself is in Core, but its parameter is in Base.
    core_only = Base.IdSet{Module}((Core,))
    @test !PPL._failure_free_type(PPL._FailureScan(core_only, entries), T)
    @test PPL._failure_free_type(PPL._FailureScan(roots, entries), T)
    other = PPL._FallibleEntries(Base.IdSet{Any}((typeof(exp),)), Set{Symbol}())
    @test !PPL._failure_free_type(PPL._FailureScan(roots, other), T)
    @test PPL._failure_free_type(PPL._FailureScan(roots, entries), T)
end

@testset "a recursive method cannot publish a partial type answer" begin
    PPL = ReactiveKernelsPPL
    # f calls through a tuple containing f before it reaches a fallible entry.
    # The tuple must not remember a successful check of the unfinished f.
    name, table = gensym(:recursive_helper), gensym(:recursive_table)
    Core.eval(PPL.PPLGeneratedModels, quote
        function $name(x)
            x > 0 && return $table[1](x - 1)
            return $(GlobalRef(ReactiveKernels, first(PPL._ODE_NAMES)))(x)
        end
        const $table = ($name,)
    end)
    helper = getglobal(PPL.PPLGeneratedModels, name)
    wrapped = Tuple{typeof(helper)}
    witness = PPL._numerical_failure_witness(helper)
    @test witness === GlobalRef(ReactiveKernels, first(PPL._ODE_NAMES))
    @test !haskey(PPL._TYPE_ANSWERS, wrapped)
    @test PPL._numerical_failure_witness(wrapped) === witness
end

end
