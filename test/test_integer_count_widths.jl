# Counts and trials of any integer type. An owned law reads them at `Int`
# ports (`n::Int`, `observed::Int`), as a Distributions law converts its
# integer arguments. Bound columns of other integer types (`Int32`, `Int16`,
# `UInt8`, `UInt64`, `Bool`) bind, build and evaluate like `Int` columns
# holding the same values: native density, pointwise rows and Enzyme reverse
# gradients match Distributions oracles, and every bound column keeps its own
# type. Self-contained: runs standalone.
using DifferentiationInterface
using Distributions
using Enzyme
using ReactiveKernels
using ReactiveKernelsPPL
using Test

const _ICW_X = [-0.1, 0.0, 0.3]
const _ICW_N = [5, 6, 8]
const _ICW_Y = [0, 3, 5]
const _ICW_Q = [(a = 1.5, b = 1.0), (a = -0.3, b = 2.0)]

_icw_logistic(x) = 1 / (1 + exp(-x))

_icw_ast(rhs) = quote
    a ~ Normal(0, 1)
    b ~ Normal(0, 2)
    eta = a .+ b .* x
    y .~ $rhs
end

_icw_bind(rhs, data) =
    bind_data(lower_rkppl(_icw_ast(rhs), data; conditioned = data), data)

function _icw_oracle(law, data, q)
    rows = [logpdf(law(q.a + q.b * data[:x][i], data, i), Int(data[:y][i]))
        for i in eachindex(data[:y])]
    return rows, logpdf(Normal(0, 1), q.a) + logpdf(Normal(0, 2), q.b) + sum(rows)
end

function _icw_findiff(law, data, q; h = 1e-6)
    total(a, b) = last(_icw_oracle(law, data, (; a, b)))
    return [(total(q.a + h, q.b) - total(q.a - h, q.b)) / 2h,
        (total(q.a, q.b + h) - total(q.a, q.b - h)) / 2h]
end

# Binds `data`, then checks the bound types, the sampler density, the
# pointwise rows and the Enzyme reverse value and gradient at every point.
function _icw_check(rhs, law, data)
    before = deepcopy(data)
    bound = _icw_bind(rhs, data)
    @test data == before
    for (name, value) in data
        @test typeof(bound.columns[name]) === typeof(value)
    end
    built = build_kernel(bound)
    density = prepare_query(built, bound, :sampler)
    pointwise = prepare_query(built, bound, :pointwise)
    u0 = unconstrain(built.layout, first(_ICW_Q))
    sampler = prepare_sampler(built, bound, u0;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    for q in _ICW_Q
        rows, total = _icw_oracle(law, data, q)
        u = unconstrain(built.layout, q)
        @test Base.invokelatest(density, u) ≈ total atol = 1e-10 rtol = 1e-10
        @test collect(Base.invokelatest(pointwise, u).y) ≈ rows atol = 1e-10 rtol = 1e-10
        gradient = fill(NaN, length(u))
        value = first(Base.invokelatest(sampler_value_and_gradient!,
            sampler, gradient, copy(u)))
        @test value ≈ total atol = 1e-10 rtol = 1e-10
        @test gradient ≈ _icw_findiff(law, data, q) atol = 1e-6 rtol = 1e-6
    end
end

_icw_binomial(eta, d, i) =
    Binomial(Int(d[:n] isa Number ? d[:n] : d[:n][i]), _icw_logistic(eta))

@testset "Binomial trials and counts of any integer type" begin
    for (Tn, Ty) in ((Int, Int), (Int32, Int16), (UInt8, UInt8), (UInt64, UInt64),
            (Int32, Bool), (UInt8, Int))
        @testset "n::$Tn y::$Ty" begin
            y = Ty === Bool ? Bool[1, 0, 1] : Ty.(_ICW_Y)
            _icw_check(:(Binomial.(n, logistic.(eta))), _icw_binomial,
                Dict{Symbol,Any}(:x => copy(_ICW_X), :n => Tn.(_ICW_N), :y => y))
        end
    end
    @testset "a number of trials" begin
        _icw_check(:(Binomial.(n, logistic.(eta))), _icw_binomial,
            Dict{Symbol,Any}(:x => copy(_ICW_X), :n => Int32(8), :y => Int16.(_ICW_Y)))
    end
end

@testset "other count laws read integer columns of any type" begin
    @testset "BetaBinomial2" begin
        _icw_check(:(BetaBinomial2.(n, logistic.(eta), 4.0)),
            (eta, d, i) -> BetaBinomial(Int(d[:n][i]), 4 * _icw_logistic(eta),
                4 * (1 - _icw_logistic(eta))),
            Dict{Symbol,Any}(:x => copy(_ICW_X), :n => Int32.(_ICW_N), :y => Int16.(_ICW_Y)))
    end
    @testset "ZeroInflatedBinomial" begin
        _icw_check(:(ZeroInflatedBinomial.(n, logistic.(eta), 0.3)),
            (eta, d, i) -> MixtureModel([Dirac(0),
                Binomial(Int(d[:n][i]), _icw_logistic(eta))], [0.3, 0.7]),
            Dict{Symbol,Any}(:x => copy(_ICW_X), :n => UInt8.(_ICW_N), :y => UInt8.(_ICW_Y)))
    end
    @testset "Binomial mixture with trials per component" begin
        _icw_check(:(MixtureModel.(vcat.(Binomial.(n, logistic.(eta)),
                Binomial.(m, logistic.(eta))))),
            (eta, d, i) -> MixtureModel([Binomial(Int(d[:n][i]), _icw_logistic(eta)),
                Binomial(Int(d[:m][i]), _icw_logistic(eta))]),
            Dict{Symbol,Any}(:x => copy(_ICW_X), :n => Int32.(_ICW_N),
                :m => UInt8.(_ICW_N .+ 2), :y => Int16.(_ICW_Y)))
    end
    for (T, y) in ((Int32, Int32.(_ICW_Y)), (Bool, Bool[1, 0, 1]))
        @testset "NegativeBinomial y::$T" begin
            _icw_check(:(NegativeBinomial.(exp.(eta), 0.4)),
                (eta, d, i) -> NegativeBinomial(exp(eta), 0.4),
                Dict{Symbol,Any}(:x => copy(_ICW_X), :y => y))
        end
    end
    @testset "ZeroInflatedPoisson y::UInt8" begin
        _icw_check(:(ZeroInflatedPoisson.(exp.(eta), 0.2)),
            (eta, d, i) -> MixtureModel([Dirac(0), Poisson(exp(eta))], [0.2, 0.8]),
            Dict{Symbol,Any}(:x => copy(_ICW_X), :y => UInt8.(_ICW_Y)))
    end
end

@testset "counts an Int cannot hold" begin
    big = typemax(UInt64)
    binomial = :(Binomial.(n, logistic.(eta)))
    data(; kw...) = Dict{Symbol,Any}(:x => copy(_ICW_X), kw...)
    # refused: the law reads trials and counts as `Int`, so lowering converts
    # them exactly; the reporter asked that large unsigned counts never wrap or
    # narrow silently, so a value above `typemax(Int)` fails `bind_data`.
    @test_throws "trials n must fit in Int" _icw_bind(binomial,
        data(n = UInt64[5, big, 8], y = UInt64.(_ICW_Y)))
    @test_throws "Binomial response must fit in Int" _icw_bind(binomial,
        data(n = fill(big, 3), y = UInt64[1, big, 2]))
    @test_throws "NB1 response must fit in Int" _icw_bind(
        :(NegativeBinomial.(exp.(eta), 0.4)), data(y = UInt64[1, big, 2]))
    @test_throws "ZIP response must fit in Int" _icw_bind(
        :(ZeroInflatedPoisson.(exp.(eta), 0.2)), data(y = UInt64[1, big, 2]))
    @test_throws ContractValidationError _icw_bind(binomial,
        data(n = UInt64[5, big, 8], y = UInt64.(_ICW_Y)))
    # The largest Int is a valid count.
    bound = _icw_bind(binomial, data(n = UInt64[5, typemax(Int), 8], y = UInt64.(_ICW_Y)))
    @test eltype(bound.columns[:n]) === UInt64
    # A Poisson observation port is `Real`: it reads the count as it is.
    _icw_check(:(Poisson.(exp.(eta))), (eta, d, i) -> Poisson(exp(eta)),
        Dict{Symbol,Any}(:x => copy(_ICW_X), :y => UInt64.(_ICW_Y)))
end

@testset "censored counts of any integer type" begin
    censored_ast(rhs) = quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 2)
        eta = a .+ b .* x
        y .~ censored.($rhs, 1, 4)
    end
    function evaluate(rhs, data)
        bound = bind_data(lower_rkppl(censored_ast(rhs), data; conditioned = (:y,)), data)
        built = build_kernel(bound)
        u = unconstrain(built.layout, first(_ICW_Q))
        sampler = prepare_sampler(built, bound, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        gradient = fill(NaN, length(u))
        value = first(Base.invokelatest(sampler_value_and_gradient!,
            sampler, gradient, copy(u)))
        return Base.invokelatest(prepare_query(built, bound, :sampler), u), value, gradient
    end
    for (rhs, trials) in ((:(Binomial.(n, logistic.(eta))), true),
            (:(NegativeBinomial.(exp.(eta), 0.4)), false))
        data(Tn, Ty) = Dict{Symbol,Any}(:x => copy(_ICW_X), :y => Ty[1, 3, 4],
            (trials ? (:n => Tn.(_ICW_N),) : ())...)
        # The `Int` columns are the oracle: their censored densities are
        # checked against Distributions in test_evidence_families.jl.
        expected = evaluate(rhs, data(Int, Int))
        for (Tn, Ty) in ((Int32, Int16), (UInt8, UInt64))
            got = evaluate(rhs, data(Tn, Ty))
            @test got[1] ≈ expected[1] atol = 1e-12 rtol = 1e-12
            @test got[2] ≈ expected[2] atol = 1e-12 rtol = 1e-12
            @test got[3] ≈ expected[3] atol = 1e-12 rtol = 1e-12
        end
    end
    # refused: censored counts reach the same `Int` ports, so the same exact
    # conversion requires every value to fit in an `Int`.
    huge = Dict{Symbol,Any}(:x => copy(_ICW_X), :y => UInt64[1, typemax(UInt64), 4])
    @test_throws "evidence observations must fit in Int" bind_data(
        lower_rkppl(censored_ast(:(NegativeBinomial.(exp.(eta), 0.4))), huge;
            conditioned = (:y,)), huge)
end
