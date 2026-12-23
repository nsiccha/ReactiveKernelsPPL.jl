module SamplerDirectCallTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme

# Density and gradient run in the caller's Julia world. A numerical failure
# still yields -Inf and a NaN gradient.
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const PPL = ReactiveKernelsPPL

const RATE = @rkppl begin
    theta ~ Uniform(0, 1)
    k ~ Binomial(n, theta)
end

const NONCENTRED = @rkppl begin
    mu ~ Normal(0, 5)
    tau ~ HalfCauchy(5)
    z[1:J] .~ Normal.(0, 1)
    theta = mu .+ tau .* z
    y .~ Normal.(theta, sigma)
end

const GROUPS = @rkppl begin
    mu ~ Normal(0, 5)
    tau ~ HalfCauchy(5)
    @plate for j in eachindex(y)
        theta[j] ~ Normal(mu, tau)
        y[j] ~ Normal(theta[j], sigma[j])
    end
end

_measure(f::F) where {F} = (f(); f(); @allocated f())
_density_allocations(q, u) = _measure(() -> q(u))
_kernel_allocations(q, u) = _measure(() -> q.kernel(u))
_gradient_allocations(q, g, u) = _measure(() -> sampler_value_and_gradient!(q, g, u))
_ad_allocations(q, g, u) = _measure(() -> ad_value_and_gradient!(q.ad, g, u))

@testset "sampler calls allocate nothing of their own" begin
    cases = (
        RATE(; n = 12) | (; k = 5),
        NONCENTRED(; J = 4, sigma = [1.5, 0.8, 2.0, 1.1]) | (; y = [0.4, -1.2, 2.3, 0.1]),
        GROUPS(; sigma = [1.5, 0.8, 2.0]) | (; y = [0.4, -1.2, 2.3]),
    )
    for plan in cases
        built = build_kernel(plan)
        n = built.layout.total
        u = [0.1 * sin(k) for k in 1:n]
        q = prepare_sampler(built, plan, u; backend = BACKEND, warm = true)
        g = zeros(n)
        value, returned = sampler_value_and_gradient!(q, g, u)
        @test returned === g
        @test (value, g) == ad_value_and_gradient!(q.ad, zeros(n), u)
        @test q(u) == value == q.kernel(u)
        @test _density_allocations(q, u) == 0
        @test _kernel_allocations(q, u) == 0
        @test _gradient_allocations(q, g, u) == 0
        @test _ad_allocations(q, g, u) == 0
    end
end

# A helper evaluated by the caller is newer than the caller's compiled code,
# so the query must be called through the latest world there.
function _caller_evaluated(u, failing)
    mod = Module(gensym(:CallerEvaluated))
    Core.eval(mod, :(using ReactiveKernels, ReactiveKernelsPPL))
    Core.eval(mod, :(location(m) = m > 1.5 ?
        throw(ReactiveKernels.ODESolveFailure("test solver", :Unstable, m)) : 2m))
    model = Core.eval(mod, :(@rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(location(mu), 1.0)
    end))
    plan = model() | (; y = [0.3, -0.1, 0.5])
    built = build_kernel(plan)
    @test PPL._caller_world() < Base.get_world_counter()
    return Base.invokelatest(_exercise_fresh, built, plan, u, failing)
end

function _exercise_fresh(built, plan, u, failing)
    q = prepare_sampler(built, plan, u; backend = BACKEND)
    g = zeros(1)
    value, _ = sampler_value_and_gradient!(q, g, u)
    gradient = copy(g)
    failed_value, _ = sampler_value_and_gradient!(q, g, failing)
    failed_gradient = copy(g)
    @test _density_allocations(q, u) <= _kernel_allocations(q, u)
    @test _gradient_allocations(q, g, u) <= _ad_allocations(q, g, u)
    return (; density = q(u), value, gradient, failed_density = q(failing),
            failed_value, failed_gradient)
end

@testset "a caller that installed a helper enters once before preparation" begin
    u, failing = [0.4], [2.0]
    r = _caller_evaluated(u, failing)
    y = [0.3, -0.1, 0.5]
    mu = u[1]
    expected = -mu^2 / 2 - log(2pi) / 2 + sum(-(y .- 2mu) .^ 2 ./ 2 .- log(2pi) / 2)
    @test r.density ≈ expected
    @test r.value ≈ expected
    @test r.gradient ≈ [-mu + sum(2 .* (y .- 2mu))]
    @test r.failed_density == -Inf
    @test r.failed_value == -Inf && all(isnan, r.failed_gradient)
end

# A kernel and gradient whose value type inference cannot see: the public calls
# still return a `Float64` value.
struct HiddenValueGradient end
function ReactiveKernels.ad_value_and_gradient!(::HiddenValueGradient, g, u)
    g[1] = 2u[1]
    return (Base.inferencebarrier(u[1]^2), g)
end
_hidden_value_density(u) = Base.inferencebarrier(u[1]^2)

@testset "an uninferred value still returns a Float64" begin
    q = SamplerQuery(_hidden_value_density, HiddenValueGradient(), (; total = 1))
    u, g = [0.4], zeros(1)
    @test Base.return_types(q, (Vector{Float64},)) == [Float64]
    @test Base.return_types(sampler_value_and_gradient!,
        (typeof(q), Vector{Float64}, Vector{Float64})) == [Tuple{Float64,Vector{Float64}}]
    @test q(u) == 0.4^2
    @test sampler_value_and_gradient!(q, g, u) == (0.4^2, [0.8])
    @test _gradient_allocations(q, g, u) <=
          _ad_allocations(q, g, u)
end

# Hiding the whole pair also hides the layout of its unboxed Float64 field.
# Extracting it through dynamically dispatched `first` would add another box.
struct HiddenPairGradient end
Base.@noinline function ReactiveKernels.ad_value_and_gradient!(::HiddenPairGradient, g, u)
    g[1] = 2u[1]
    return Base.inferencebarrier((u[1]^2, g))
end

@testset "an uninferred pair adds no value box" begin
    q = SamplerQuery(_hidden_value_density, HiddenPairGradient(), (; total = 1))
    u, g = [0.4], zeros(1)
    value, returned = sampler_value_and_gradient!(q, g, u)
    @test value === 0.4^2
    @test returned === g
    @test g == [0.8]
    @test _gradient_allocations(q, g, u) <=
          _ad_allocations(q, g, u)
end

# The value field on the old barrier path converted other real types. Keep
# that behavior on the direct path, including an uninferred return value.
struct Float32ValueGradient end
function ReactiveKernels.ad_value_and_gradient!(::Float32ValueGradient, g, u)
    g[1] = 2u[1]
    return (Base.inferencebarrier(Float32(u[1]^2)), g)
end

@testset "the direct gradient preserves value conversion" begin
    q = SamplerQuery(_hidden_value_density, Float32ValueGradient(), (; total = 1))
    u, g = [0.4], zeros(1)
    value, returned = sampler_value_and_gradient!(q, g, u)
    @test value === Float64(Float32(u[1]^2))
    @test returned === g
    @test g == [0.8]
end

# Redefining a helper does not change the world of the running function.
_changed_in_caller(u) = u[1]^2
struct ChangedInCallerGradient end
function ReactiveKernels.ad_value_and_gradient!(::ChangedInCallerGradient, g, u)
    g[1] = 2u[1]
    return (_changed_in_caller(u), g)
end
function ReactiveKernels.ad_value_gradient_and_retained!(::ChangedInCallerGradient, g, u)
    g[1] = 2u[1]
    return (_changed_in_caller(u), g, (; prior = u[1]))
end
function _call_both(q, u)
    g = zeros(length(u))
    value, _ = sampler_value_and_gradient!(q, g, u)
    return (; density = q(u), value, g)
end
function _redefine_and_call(q, u)
    @eval _changed_in_caller(u) = throw(
        ReactiveKernels.ODESolveFailure("test solver", :Unstable, u[1]))
    current = _call_both(q, u)
    @test sampler_value_gradient_and_retained!(q, zeros(1), u) ==
        (u[1]^2, 2 .* u, (; prior = u[1]))
    later = Base.invokelatest() do
        # A retained result cannot be returned for a failed point.
        @test_throws ReactiveKernels.ODESolveFailure sampler_value_gradient_and_retained!(q, zeros(1), u)
        _call_both(q, u)
    end
    return current, later
end

@testset "method redefinition takes effect when the caller enters its world" begin
    q = SamplerQuery(_changed_in_caller, ChangedInCallerGradient(), (; total = 1))
    u = [0.4]
    @test q(u) == u[1]^2
    @test sampler_value_gradient_and_retained!(q, zeros(1), u) ==
        (u[1]^2, 2 .* u, (; prior = u[1]))
    current, later = _redefine_and_call(q, u)
    @test current.density == current.value == u[1]^2
    @test current.g == 2 .* u
    @test later.density == later.value == -Inf
    @test all(isnan, later.g)
end

# Exercise generators both with and without an unrelated definition that
# advances the world between entering the function and building the model.
const GENERATOR_CELL = @rkppl begin
    b ~ Normal(0, 1)
    @plate for j in eachindex(y)
        m = sum(b * x[t, j] for t in 2:H)
        y[j] ~ Normal(m, 1)
    end
end

const GENERATOR_STEP = @rkppl begin
    r ~ LogNormal(0, 0.3)
    @scan begin
        p[1] = 1.0
        for t in 2:T
            p[t] = r * sum(p[s] * w[t - s] for s in 1:(t - 1))
        end
    end
    y .~ Normal.(p, 1.0)
end

function _built_and_called(plan, u, define)
    define && Core.eval(Module(gensym(:DefinedFirst)), :(defined_first() = nothing))
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, u; backend = BACKEND)
    define && @test PPL._caller_world() < Base.get_world_counter()
    g = zeros(length(u))
    value, _ = sampler_value_and_gradient!(q, g, u)
    return (; q, density = q(u), value, gradient = copy(g))
end

@testset "generator folds built, prepared and called in one function" begin
    x = [0.1 * i + 0.05 * j for i in 1:5, j in 1:3]
    ycell = [0.3, -0.2, 0.6]
    cell = GENERATOR_CELL(; x, H = 5) | (; y = ycell)
    w = [0.5, 0.3, 0.2, 0.1, 0.05]
    ystep = [1.0, 0.6, 0.5, 0.4, 0.3, 0.3]
    step = GENERATOR_STEP(; T = 6, w) | (; y = ystep)
    for (plan, u, expected) in (
            (cell, [0.7], function (u)
                b = u[1]
                -b^2 / 2 - log(2pi) / 2 + sum(1:3) do j
                    m = sum(b * x[t, j] for t in 2:5)
                    -(ycell[j] - m)^2 / 2 - log(2pi) / 2
                end
            end),
            (step, [0.2], function (u)
                r = exp(u[1])
                p = ones(6)
                for t in 2:6
                    p[t] = r * sum(p[s] * w[t - s] for s in 1:(t - 1))
                end
                lp = -log(r) - log(0.3) - log(2pi) / 2 - (u[1] / 0.3)^2 / 2 + u[1]  # LogNormal(0, 0.3) at r = exp(u), with its Jacobian u
                lp + sum(-(ystep .- p) .^ 2 ./ 2 .- log(2pi) / 2)
            end)), define in (false, true)
        r = _built_and_called(plan, u, define)
        @test r.density ≈ expected(u)
        @test r.value ≈ expected(u)
        step_size = 1e-6
        finite = (expected(u .+ step_size) - expected(u .- step_size)) / 2step_size
        @test r.gradient[1] ≈ finite rtol = 1e-5
        @test r.q(u) == r.density
    end
end

# A method the program calls, redefined after preparation: a caller in the
# new world runs the new method, as `Base.invokelatest` would, and its
# numerical failure is still a point outside the support.
_redefined_location(m) = 2m
const REDEFINED = @rkppl begin
    mu ~ Normal(0, 1)
    y .~ Normal.(_redefined_location(mu), 1.0)
end

@testset "a redefinition after preparation is seen by later callers" begin
    plan = REDEFINED() | (; y = [0.3, -0.1, 0.5])
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, [0.4]; backend = BACKEND)
    @test isfinite(q([2.0]))
    @eval _redefined_location(m) = m > 1.5 ?
        throw(ReactiveKernels.ODESolveFailure("test solver", :Unstable, m)) : 2m
    Base.invokelatest() do
        result = _call_both(q, [2.0])
        @test result.density == result.value == -Inf
        @test all(isnan, result.g)
        @test isfinite(q([0.4]))
    end
end


# A comment line between a docstring and its method makes Julia parse the
# docstring apart from it; the API page links both calls.
@testset "the public calls keep their docstrings" begin
    meta = Base.Docs.meta(ReactiveKernelsPPL)
    @test haskey(meta, Base.Docs.Binding(ReactiveKernelsPPL, :sampler_value_and_gradient!))
    calls = meta[Base.Docs.Binding(ReactiveKernelsPPL, :SamplerQuery)].docs
    @test any(sig -> sig <: Tuple{Vector{Float64}}, keys(calls))
end

# Only a program that can throw a `ReactiveKernels.NumericalFailure` enters an
# exception handler on every call (decision `0xyo6ia`). Package code alone
# cannot throw one; a helper or law of the caller's can, and keeps the handler
# with its -Inf / NaN answer, as the tests above show.
_law_shift(y, a) = -(y - a)^2 / 2 - log(2pi) / 2
const REGRESSION = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    s ~ Exponential(1)
    y .~ Normal.(a .+ b .* x, s)
end
const COVARIANCE = @rkppl begin
    s ~ Normal(0, 1)
    t ~ Normal(0, 1)
    @plate for i in eachindex(y)
        y[i] ~ MvNormal(zeros(2), exp(2s) .* [1.0 0.0; 0.0 1.0] .+ exp(2t) .* J)
    end
end
const LAW = @rkppl begin
    a ~ Normal(0, 1)
    y .~ LogDensity.(_law_shift, a)
end

function _prepared(plan)
    built = build_kernel(plan)
    return prepare_sampler(built, plan, zeros(built.layout.total); backend = BACKEND)
end

@testset "only a program that can fail numerically enters a handler" begin
    for plan in (RATE(; n = 12) | (; k = 5),
                 NONCENTRED(; J = 4, sigma = [1.5, 0.8, 2.0, 1.1]) | (; y = [0.4, -1.2, 2.3, 0.1]),
                 GROUPS(; sigma = [1.5, 0.8, 2.0]) | (; y = [0.4, -1.2, 2.3]),
                 # Its gradient reads bound statistics from RKPPL's Enzyme extension.
                 REGRESSION(; x = [0.1, 0.5, 0.9, 1.3]) | (; y = [0.2, 0.4, 1.1, 1.0]))
        q = _prepared(plan)
        @test q isa PPL._InfallibleSampler
        @test PPL._numerical_failure_witness(q.kernel) === nothing
    end
    # A covariance computed from parameters may not factor at a proposed point.
    q = _prepared(COVARIANCE(; J = ones(2, 2)) | (; y = [[0.3, -0.1], [0.5, 0.2]]))
    @test q isa PPL._FallibleSampler
    @test occursin("mvnormal", lowercase(repr(PPL._numerical_failure_witness(q.kernel))))
    y = [0.3, -0.1, 0.5]
    for (plan, helper) in ((REDEFINED() | (; y), "_redefined_location"),
                           (LAW() | (; y), "_law_shift"))
        q = _prepared(plan)
        @test q isa PPL._FallibleSampler
        # What keeps the handler is the caller's function.
        @test occursin(helper, repr(PPL._numerical_failure_witness(q.kernel)))
    end
    # The ODE entries throw `ODESolveFailure`, however a program names them.
    for f in PPL._ODE_FUNCTIONS
        @test PPL._numerical_failure_possible((f,))
        @test PPL._numerical_failure_possible(Tuple{typeof(f)})
        @test PPL._numerical_failure_possible(GlobalRef(ReactiveKernels, nameof(f)))
        @test PPL._numerical_failure_possible(Expr(:call, nameof(f), :x))
    end
    @test !PPL._numerical_failure_possible(:(Base.exp(x) + y), (1.0, [2.0]))
    # What the build defines for a model, in `PPLGeneratedModels`, is the
    # model's code: its methods are read, also where it travels as a type.
    calls_helper = Core.eval(PPL.PPLGeneratedModels,
                             :(x -> $(GlobalRef(@__MODULE__, :_law_shift))(x, 0.0)))
    plain = Core.eval(PPL.PPLGeneratedModels, :(x -> 2x))
    @test PPL._numerical_failure_possible(calls_helper)
    @test PPL._numerical_failure_possible((calls_helper,))
    @test PPL._numerical_failure_possible(Tuple{typeof(calls_helper)})
    @test !PPL._numerical_failure_possible((plain,))
    # A body compiled in a caller's module (as RK compiles every prepared body
    # while a package image that prepares models precompiles) carries that
    # module in its type's two tags. The tags run nothing: only the body, with
    # its names resolved in that module, decides.
    caller = Core.eval(@__MODULE__, :(module SamplerDirectCallsCaller
        _caller_helper(x) = x + 1
    end))
    RGFs = ReactiveKernels.RuntimeGeneratedFunctions
    RGFs.init(caller)
    base_only = RGFs.RuntimeGeneratedFunction(caller, caller,
        :(x -> 2 * x + $(GlobalRef(Base, :exp))(x)))
    calls_caller = RGFs.RuntimeGeneratedFunction(caller, caller, :(x -> _caller_helper(x)))
    @test PPL._numerical_failure_witness(base_only) === nothing
    @test !PPL._numerical_failure_possible(Tuple{typeof(base_only)})
    @test PPL._numerical_failure_possible(calls_caller)
    @test PPL._numerical_failure_possible(Tuple{typeof(calls_caller)})
    @test occursin("_caller_helper", repr(PPL._numerical_failure_witness(calls_caller)))
    # A query built from its parts keeps the handler.
    @test SamplerQuery(_hidden_value_density, HiddenValueGradient(), (; total = 1)) isa
          PPL._FallibleSampler
end

# A program's values have types as large as the program (a scan filter's
# sampler kernel prints as megabytes). The check reads them without compiling
# anything per type: `all` over each value's fields had specialized on its
# tuple of field types, and preparing a sampler for a large program spent
# minutes compiling (todo `0yrjjhn`).
@testset "the program check compiles nothing per value type" begin
    nest(tag, depth) = foldl((acc, i) -> (acc, Val((tag, i)), :leaf), 1:depth; init = ())
    scan_functions = (all, any, ntuple, PPL._failure_free, PPL._failure_free_value,
                      PPL._failure_free_type, PPL._cached_type_answer, PPL._read_type,
                      PPL._failure_free_fields, PPL._latest_failure_witness)
    instances() = sum(f -> sum(m -> count(_ -> true, Base.specializations(m)), methods(f);
                               init = 0), scan_functions)
    @test PPL._numerical_failure_witness(nest(:first, 3)) === nothing
    before = instances()
    # Forty levels of values whose types the check has not read yet: the code
    # that read the first ones reads these.
    @test PPL._numerical_failure_witness(nest(:second, 40)) === nothing
    @test instances() == before
end

# The check's premise: in ReactiveKernels, ReactiveKernelsPPL and
# ReactiveKernelsDistributionKernels three kinds of code throw a
# `NumericalFailure`: the ODE entries in `_ODE_FUNCTIONS` (`ODESolveFailure`),
# the trial check in `_TRIAL_CHECK_FUNCTIONS` (`DistributionParameterFailure`,
# decision ReactiveKernels:snag.evaluate-the-pub-0812f0b1
# 2026-12-21T17-21-35-222-10lkpsv), and this package's multivariate laws
# (`FactorizationFailure`, built in `mv_slices.jl`), whose functions
# `_fallible_entries` reads from their code. A new failure type, a new place
# that throws one or a new ODE entry fails here, until the check knows it.
_jl_files(dir) = isdir(dir) ? [joinpath(root, f) for (root, _, files) in walkdir(dir)
                                for f in files if endswith(f, ".jl")] : String[]

@testset "only the ODE entries, the trial check and the multivariate laws throw a numerical failure" begin
    @test Set(ReactiveKernels.InteractiveUtils.subtypes(ReactiveKernels.NumericalFailure)) ==
          Set([ReactiveKernels.ODESolveFailure, ReactiveKernels.FactorizationFailure,
               ReactiveKernels.DistributionParameterFailure])
    rk = pkgdir(ReactiveKernels)
    ppl_files = vcat(_jl_files(joinpath(pkgdir(ReactiveKernelsPPL), "src")),
                     _jl_files(joinpath(pkgdir(ReactiveKernelsPPL), "ext")),
                     _jl_files(joinpath(pkgdir(ReactiveKernelsPPL.DistributionKernelSources), "src")))
    files = vcat(_jl_files(joinpath(rk, "src")), _jl_files(joinpath(rk, "ext")), ppl_files)
    # This package builds a `FactorizationFailure` only in its multivariate laws:
    # the slices and the keyed rows of `MvNormalCholesky`/`MvTDistCholesky`.
    @test basename.(filter(f -> occursin(r"FactorizationFailure\(", read(f, String)), ppl_files)) ==
          ["keyed_generation.jl", "mv_slices.jl"]
    throwing = filter(f -> occursin(r"throw\(\s*(ReactiveKernels\.)?ODESolveFailure\(", read(f, String)),
                      files)
    @test basename.(throwing) == ["ReactiveKernelsSciMLODEExt.jl"]
    # The functions of ReactiveKernels that file implements (defines a method
    # of at top level) are ODE entries. A function it imports only to call,
    # such as `_require_loaded_enzyme_repairs`, it does not implement.
    source = read(only(throwing), String)
    imported = Symbol.(split(only(match(r"import ReactiveKernels:([^\n]*(?:\n\s+[^\n]*)*)",
                                        source).captures), r"[\s,]+"; keepempty = false))
    implements(name) = occursin(Regex("^(?:function\\s+" * String(name) * "\\(|" * String(name) *
                                      "\\(.*\\)\\s*(?:where\\b.*)?=[^=])", "m"), source)
    implemented = filter(name -> getglobal(ReactiveKernels, name) isa Function && implements(name),
                         imported)
    @test :_native_ode_tol in implemented
    @test all(in(PPL._ODE_NAMES), implemented)
    stubs = Symbol.(m.captures[1] for m in eachmatch(r"^function (\w+) end$"m,
                                                     read(joinpath(rk, "src", "native_ode.jl"), String)))
    @test Set(stubs) == Set(PPL._ODE_NAMES)
    # The extensions that implement them are the ones the check does not trust.
    ode_files = filter(files) do f
        source = read(f, String)
        any(name -> occursin(Regex("\\b" * String(name) * "\\b"), source), PPL._ODE_NAMES)
    end
    @test Set(Symbol.(first.(splitext.(basename.(filter(f -> occursin("/ext/", f), ode_files)))))) ==
          Set(PPL._ODE_EXTENSIONS)
    # One function throws a `DistributionParameterFailure`: the trial check.
    trial = r"throw\(\s*(ReactiveKernels\.)?DistributionParameterFailure\("
    throwing = filter(f -> occursin(trial, read(f, String)), files)
    @test basename.(throwing) == ["distribution_kernel_sources.jl"]
    source = read(only(throwing), String)
    sites = [m.offset for m in eachmatch(trial, source)]
    definitions = [(m.offset, Symbol(m.captures[1])) for m in
                   eachmatch(r"^(?:@traceable\s+)?function\s+(\w+)\("m, source)]
    enclosing = [last(definitions[findlast(d -> first(d) < site, definitions)]) for site in sites]
    @test Set(enclosing) == Set(nameof.(PPL._TRIAL_CHECK_FUNCTIONS))
    for f in PPL._TRIAL_CHECK_FUNCTIONS
        @test PPL._numerical_failure_possible((f,))
        @test PPL._numerical_failure_possible(Tuple{typeof(f)})
        @test PPL._numerical_failure_possible(GlobalRef(parentmodule(f), nameof(f)))
    end
    @test !PPL._numerical_failure_possible(PPL._PARAMETER_CHECK)
end

# What reaches a factorization check is read from this package's code: the
# checks themselves, the laws that call them, and (to a fixed point) their
# callers. The functions every program calls stay outside, so a program that
# factors no covariance keeps no handler.
@testset "the multivariate laws are fallible entries" begin
    entries = PPL._fallible_entries()
    @test entries === PPL._fallible_entries()
    for f in (PPL._check_covariance, PPL._covariance_cholesky, PPL._covariance_cholesky!,
              PPL._cholesky_factor_logdet, PPL._prepare_mvnormal_factor,
              PPL._prepare_mvnormal_cholesky_factor, PPL._ppl_mvnormal_logdensity,
              PPL._ppl_mvnormal_cholesky_logdensity, PPL._mvnormal_slices_logpdf,
              PPL._mvt_slices_logpdf, PPL._mvnormal_cholesky_slices_logpdf,
              PPL._mvt_cholesky_slices_logpdf, PPL._mvnormal_varying_slices_logpdf)
        @test typeof(f) in entries.types
        @test nameof(f) in entries.names
        @test PPL._numerical_failure_possible((f,))
        @test PPL._numerical_failure_possible(Tuple{typeof(f)})
        @test PPL._numerical_failure_possible(GlobalRef(PPL, nameof(f)))
        @test PPL._numerical_failure_possible(Expr(:call, nameof(f), :x))
    end
    for f in (sampling_logdensity, PPL._ppl_preconstructed_logdensity, PPL._numerical_failure_possible)
        @test !(typeof(f) in entries.types)
    end
    # A program that holds or names a failure type may throw it.
    @test PPL._numerical_failure_possible(ReactiveKernels.FactorizationFailure("x"))
    @test PPL._numerical_failure_possible(Expr(:call, GlobalRef(ReactiveKernels, :FactorizationFailure), "x"))
    @test !PPL._numerical_failure_possible(ArgumentError("x"))
end

# An immutable query: its kernel travels with it, and what it changes lives in
# a cell its copies share.
@testset "an immutable query with a shared cell" begin
    plan = NONCENTRED(; J = 4, sigma = [1.5, 0.8, 2.0, 1.1]) | (; y = [0.4, -1.2, 2.3, 0.1])
    q = _prepared(plan)
    @test !ismutable(q)
    @test q.discrete === nothing
    @test :discrete in propertynames(q) && !(:cell in propertynames(q))
    u, g = [0.1 * sin(k) for k in 1:q.layout.total], zeros(q.layout.total)
    copied = deepcopy(q)
    @test copied.cell !== q.cell
    @test copied(u) == q(u)
    @test sampler_value_and_gradient!(copied, zeros(length(u)), u) ==
          sampler_value_and_gradient!(q, g, u)
    # The same program with the handler allocates nothing of its own either.
    fallible = PPL._sampler_query(q.kernel, q.ad, q.layout, nothing, true)
    @test fallible isa PPL._FallibleSampler
    @test fallible(u) == q(u)
    @test _density_allocations(fallible, u) == 0
    @test _gradient_allocations(fallible, g, u) == 0
    # Keep the existing allocation limits after an unrelated definition.
    function _older_calls(q, u, g)
        @eval _older_world_marker() = nothing
        @test PPL._caller_world() < Base.get_world_counter()
        return (; density = q(u), gradient = sampler_value_and_gradient!(q, g, u)[1],
                density_bytes = @allocated(q(u)),
                gradient_bytes = @allocated(sampler_value_and_gradient!(q, g, u)))
    end
    r = _older_calls(q, u, g)
    @test r.density == q(u) && r.gradient == q(u)
    @test r.density_bytes <= 16
    @test r.gradient_bytes <= _ad_allocations(q, g, u)
end

# A sampler's kernel and gradient hold the program's tables as fields, so their
# types are as large as the program. `prepare_sampler` allocates the query and
# its cell without compiling a constructor for those types: for a model with
# 3,100 caches that constructor was 27,000 instructions and 7 s of machine
# code, compiled to run once (todo `1na19cb`).
# A program this file prepares nowhere else, so its types are new below.
const UNSEEN = @rkppl begin
    intercept ~ Normal(0, 2)
    slope ~ Normal(intercept, 1)
    y .~ Normal.(intercept .+ slope .* x, 0.5)
end

@testset "prepare_sampler compiles no constructor per program" begin
    any_query = SamplerQuery{Nothing,Nothing,Nothing,Nothing,true}
    constructors = Method[methods(PPL._sampler_query)..., methods(SamplerQuery)...,
                          methods(any_query)..., methods(PPL._SamplerCell)...,
                          methods(PPL._SamplerCell{Nothing})...]
    @test any(m -> m.sig <: Tuple{Type{<:SamplerQuery},Any,Any,Any,PPL._SamplerCell}, constructors)
    instances() = sum(m -> count(!isnothing, Base.specializations(m)), constructors)
    _prepared(RATE(; n = 12) | (; k = 5))
    before = instances()
    q = _prepared(UNSEEN(; x = [0.5, 1.5, 2.5]) | (; y = [0.4, -1.2, 2.3]))
    @test instances() == before
    # The allocated query is the value its constructor builds.
    @test q === typeof(q)(q.kernel, q.ad, q.layout, q.cell)
    @test q.cell isa PPL._SamplerCell{Nothing}
    @test instances() > before
end

end
