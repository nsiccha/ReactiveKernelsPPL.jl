# A value of a model may have the name of a distribution that its kernel uses:
# coefficients `beta` under a Beta observation, or a rate `gamma` beside a Gamma
# one. As in Julia, the bare name then means the value, so a kernel that wrote
# `beta(a, b).logpdf(y)` would call the coefficients. Every distribution is
# written with its module instead (`_law_ref`; todo `057rtis`). Each model is
# compared with the same model whose value has a neutral name.
module DistributionNames
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions
import DifferentiationInterface as DI
import Enzyme

const PPL = ReactiveKernelsPPL
const DATA = (; x = [-1.0, 0.0, 1.0, 0.5], X = [1.0 -0.5; 0.2 0.3; -0.4 1.0; 0.7 0.1],
    n = [4, 4, 4, 4], p = [0.2, 0.5, 0.7, 0.4], k = [1, 0, 3, 2], o = [1, 2, 3, 2],
    b = [1, 0, 1, 1])

rename(ex, from, to) = ex === from ? to :
    ex isa Expr ? Expr(ex.head, Any[rename(a, from, to) for a in ex.args]...) : ex

# The distributions that a generated kernel calls by a bare name.
function bare(ex, found = Set{Symbol}())
    ex isa Expr || return found
    if ex.head === :call && ex.args[1] isa Symbol &&
            isdefined(PPL.PPLGeneratedModels, ex.args[1])
        object = getglobal(PPL.PPLGeneratedModels, ex.args[1])
        applicable(ReactiveKernels.kernel_endpoint_names, object) &&
            :logpdf in ReactiveKernels.kernel_endpoint_names(object) &&
            push!(found, ex.args[1])
    end
    foreach(a -> bare(a, found), ex.args)
    return found
end

function density(program, response)
    data = NamedTuple(name => DATA[name] for name in keys(DATA)
        if name === response || !(name in (:p, :k, :o, :b)))
    plan = lower_rkppl(program, Tuple(keys(data)); conditioned = (response,), mod = @__MODULE__)
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    u = collect(range(0.1, 0.3; length = length(coordinate_names(built.layout))))
    return (; bound, u, code = kernel_expr(bound, assign_layout(bound)),
        query = prepare_query(built, bound, :sampler))
end

# (the distribution's name, the response, the model with the value `coef`)
const MODELS = (
    (:normal, :p, quote
        coef ~ Normal(0, 1); s ~ Exponential(1.0)
        p .~ Normal.(coef .* x, s)
    end),
    (:normal, :p, quote
        coef ~ Normal(0, 1); s ~ Exponential(1.0)
        p .~ truncated.(Normal.(coef .* x, s), 0.1, 0.9)
    end),
    (:normal, :o, quote
        coef ~ Normal(0, 1); eta = coef .* x; cuts[1:2] .~ Normal.(0, 1)
        o .~ Ordinal.(StoppingRatio(), ProbitLink(), eta, Ref(cuts))
    end),
    (:student_t, :p, quote
        coef ~ Normal(0, 1); s ~ Exponential(1.0)
        p .~ LocationScale.(coef .* x, s, TDist.(4.0))
    end),
    (:beta, :p, quote
        a ~ Normal(0, 1); coef[1:2] .~ Normal.(0, 1); kappa ~ Gamma(2.0, 10.0)
        mu = a .+ X * coef
        p .~ Beta.(logistic.(mu) .* kappa, (1 .- logistic.(mu)) .* kappa)
    end),
    (:beta, :p, quote
        a ~ Normal(0, 1); coef[1:2] .~ Normal.(0, 1); kappa ~ Gamma(2.0, 10.0)
        mu = a .+ X * coef
        p .~ truncated.(Beta.(logistic.(mu) .* kappa, (1 .- logistic.(mu)) .* kappa), 0.1, 0.9)
    end),
    (:beta, :p, quote
        a ~ Normal(0, 1); coef[1:2] .~ Normal.(0, 1); kappa ~ Gamma(2.0, 10.0)
        mu = a .+ X * coef
        p .~ censored.(Beta.(logistic.(mu) .* kappa, (1 .- logistic.(mu)) .* kappa), 0.2, 0.7)
    end),
    (:beta, :p, quote
        a ~ Normal(0, 1); coef ~ Gamma(2.0, 10.0)
        p .~ truncated.(Beta.(logistic.(a .* x) .* coef, (1 .- logistic.(a .* x)) .* coef), 0.1, 0.9)
    end),
    (:gamma, :p, quote
        a ~ Normal(0, 1); coef ~ Normal(0, 1); shape ~ Exponential(1.0)
        mu = a .+ coef .* x
        p .~ Gamma.(shape, exp.(mu) ./ shape)
    end),
    (:poisson, :k, quote
        a ~ Normal(0, 1); coef ~ Normal(0, 1)
        k .~ Poisson.(exp.(a .+ coef .* x))
    end),
    (:negative_binomial2, :k, quote
        a ~ Normal(0, 1); coef ~ Normal(0, 1); phi ~ Exponential(1.0)
        k .~ NegativeBinomial2.(exp.(a .+ coef .* x), phi)
    end),
    (:binomial, :k, quote
        a ~ Normal(0, 1); coef ~ Normal(0, 1)
        k .~ Binomial.(n, logistic.(a .+ coef .* x))
    end),
    (:binomial, :k, quote
        coef ~ Beta(2.0, 2.0)
        @plate for i in eachindex(k)
            q = coef * exp(-0.1 * x[i]^2)
            k[i] ~ Binomial(n[i], q)
        end
    end),
    (:bernoulli, :b, quote
        a ~ Normal(0, 1); coef ~ Normal(0, 1)
        b .~ Bernoulli.(logistic.(a .+ coef .* x))
    end),
    (:exponential, :k, quote
        coef[1:3] .~ Exponential.(1.0)
        k .~ Poisson.(coef[1] .+ coef[2] .* exp.(x) .+ coef[3])
    end))

@testset "a value with the name of the kernel's distribution" begin
    for (index, (name, response, program)) in enumerate(MODELS)
        @testset "model $index, `$name`" begin
            neutral = density(program, response)
            clash = density(rename(program, :coef, name), response)
            @test isempty(bare(neutral.code))
            @test isempty(bare(clash.code))
            value = neutral.query(neutral.u)
            @test isfinite(value)
            @test clash.query(clash.u) == value
        end
    end
end

@testset "the gradient with such a name" begin
    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse)
    for index in (5, 6, 9)
        name, response, program = MODELS[index]
        slopes = map((program, rename(program, :coef, name))) do ex
            fixture = density(ex, response)
            ad = prepare_ad(fixture.query, backend, fixture.u; active = :unconstrained)
            copy(last(ad_value_and_gradient(ad, fixture.u)))
        end
        @test all(isfinite, first(slopes))
        @test last(slopes) == first(slopes)
    end
end
end
