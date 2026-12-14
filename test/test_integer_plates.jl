module IntegerPlateTests
# Integer parameters written as `@plate` loop cells (`z[i] ~ Categorical(w)`
# with `mu[z[i]]` in the same cell) mean the same model as the declared-array
# spelling (`z[axes(y, 1)] .~ Categorical(w)`, `mu[z]`). A data array is
# indexed by an integer as in Julia (`centers[z]`). Values, priors, joint
# densities and native Enzyme reverse gradients are compared between the
# spellings, with closed forms and with central differences; Gibbs draws of
# the two spellings are compared draw for draw.
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme, Random
using WarmupHMC, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
const BACKEND = AutoEnzyme(; mode=Enzyme.Reverse)

const Y = [-2.1, -1.9, 2.0, 2.2, 1.8]
const MU, W, Z = [-2.0, 2.0], [0.4, 0.6], [1, 1, 2, 2, 2]

fdgrad(f, u; h=1e-6) = [(e = zeros(length(u)); e[j] = h; (f(u .+ e) - f(u .- e)) / 2h)
    for j in eachindex(u)]

const LOOP = @rkppl begin
    w ~ Dirichlet(ones(2))
    mu[1:2] .~ Normal.(0, 5)
    @plate for i in eachindex(y)
        z[i] ~ Categorical(w)
        y[i] ~ Normal(mu[z[i]], 1.0)
    end
end
const ARRAY = @rkppl begin
    w ~ Dirichlet(ones(2))
    mu[1:2] .~ Normal.(0, 5)
    z[axes(y, 1)] .~ Categorical(w)
    y .~ Normal.(mu[z], 1.0)
end

# Queries, gradient and constrained values of one model at `values`.
function evaluate(model, data, values, discrete, y=Y)
    plan = model(; data...) | (; y)
    built = build_kernel(plan)
    u = unconstrain(built.layout, merge(values, discrete))
    q(preset) = prepare_query(built, plan, preset)(u, discrete)
    sampler = prepare_sampler(built, plan, u; backend=BACKEND, discrete)
    g = similar(u)
    value, _ = sampler_value_and_gradient!(sampler, g, u)
    joint = prepare_query(built, plan, :sampler)
    return (; u, prior=q(:prior), likelihood=q(:likelihood), joint=q(:sampler), value, g,
        fd=fdgrad(x -> joint(x, discrete), u), constrained=constrain(built.layout, u, discrete))
end

@testset "an integer loop cell means the declared integer array" begin
    for z in (Z, [2, 1, 1, 2, 1])
        d = (; z)
        loop = evaluate(LOOP, (;), (; w=W, mu=MU), d)
        array = evaluate(ARRAY, (;), (; w=W, mu=MU), d)
        likelihood = sum(logpdf(Normal(MU[z[i]], 1.0), Y[i]) for i in eachindex(Y))
        prior = logpdf(Dirichlet(ones(2)), W) + sum(logpdf.(Normal(0, 5), MU)) +
            sum(log(W[zi]) for zi in z)
        @test loop.likelihood ≈ likelihood rtol=1e-12
        @test loop.prior ≈ prior rtol=1e-12
        for field in (:u, :prior, :likelihood, :joint, :value, :g)
            @test getfield(loop, field) ≈ getfield(array, field) rtol=1e-12
        end
        @test loop.g ≈ loop.fd rtol=1e-5 atol=1e-7
        @test loop.constrained.z == z
        @test eltype(loop.constrained.z) == Int
    end
end

@testset "a loop cell's Categorical may read data probabilities whole" begin
    model = @rkppl begin
        mu[1:2] .~ Normal.(0, 5)
        @plate for i in eachindex(y)
            z[i] ~ Categorical(p)
            y[i] ~ Normal(mu[z[i]], 1.0)
        end
    end
    r = evaluate(model, (; p=W), (; mu=MU), (; z=Z))
    @test r.prior ≈ sum(logpdf.(Normal(0, 5), MU)) + sum(log(W[zi]) for zi in Z) rtol=1e-12
    @test r.likelihood ≈ sum(logpdf(Normal(MU[Z[i]], 1.0), Y[i]) for i in eachindex(Y)) rtol=1e-12
    @test r.g ≈ r.fd rtol=1e-5 atol=1e-7
end

@testset "a data array is indexed by an integer as in Julia" begin
    centers = [-2.0, 2.0]
    gathered = @rkppl begin
        w ~ Dirichlet(ones(2))
        s ~ Exponential(1)
        z[axes(y, 1)] .~ Categorical(w)
        y .~ Normal.(centers[z], s)
    end
    named = @rkppl begin
        w ~ Dirichlet(ones(2))
        s ~ Exponential(1)
        z[axes(y, 1)] .~ Categorical(w)
        m = centers[z]
        y .~ Normal.(m, s)
    end
    for model in (gathered, named)
        r = evaluate(model, (; centers), (; w=W, s=0.8), (; z=Z))
        @test r.likelihood ≈ sum(logpdf(Normal(centers[Z[i]], 0.8), Y[i]) for i in eachindex(Y)) rtol=1e-12
        @test r.g ≈ r.fd rtol=1e-5 atol=1e-7
    end
    # Beside another summand, and scaled.
    shifted = @rkppl begin
        w ~ Dirichlet(ones(2))
        s ~ Exponential(1)
        z[axes(y, 1)] .~ Categorical(w)
        y .~ Normal.(s .* centers[z] .+ centers[z] .- s, s)
    end
    r = evaluate(shifted, (; centers), (; w=W, s=0.8), (; z=Z))
    @test r.likelihood ≈ sum(logpdf(Normal(1.8centers[Z[i]] - 0.8, 0.8), Y[i]) for i in eachindex(Y)) rtol=1e-12
    @test r.g ≈ r.fd rtol=1e-5 atol=1e-7
    scalar = @rkppl begin
        s ~ Exponential(1)
        k ~ Categorical(p)
        y .~ Normal.(centers[k], s)
    end
    for k in (1, 2)
        r = evaluate(scalar, (; centers, p=W), (; s=0.8), (; k))
        @test r.likelihood ≈ sum(logpdf.(Normal(centers[k], 0.8), Y)) rtol=1e-12
        @test r.prior ≈ logpdf(Exponential(1), 0.8) + log(W[k]) rtol=1e-12
    end
    # refused: `centers[0.5]` throws in Julia, so a real parameter is no index.
    @test_throws ReactiveKernelsPPL.ContractValidationError let
        model = @rkppl begin
            k ~ Normal(0, 1)
            y .~ Normal.(centers[k], 1.0)
        end
        build_kernel(model(; centers) | (; y=Y))
    end
end

@testset "an observed integer indexes a data array as in Julia" begin
    # `k` observed binds the caller's number, which reads one entry, as
    # `centers[k]` does in Julia.
    centers = [-2.0, 2.0]
    inline = @rkppl begin
        m ~ Normal(0, 1)
        k ~ Categorical(p)
        y .~ Normal.(centers[k] .+ m, 0.8)
    end
    named = @rkppl begin
        m ~ Normal(0, 1)
        k ~ Categorical(p)
        r = centers[k]
        y .~ Normal.(r .+ m, 0.8)
    end
    julia(k, m, y) = logpdf(Normal(0, 1), m) + log(W[k]) +
        sum(logpdf.(Normal(centers[k] + m, 0.8), y))
    for model in (inline, named), k in (1, 2), y in (Y, Float64[])
        plan = model(; centers, p=W) | (; y, k)
        built = build_kernel(plan)
        joint = prepare_query(built, plan, :sampler)
        sampler = prepare_sampler(built, plan, [0.3]; backend=BACKEND)
        value, g = sampler_value_and_gradient!(sampler, zeros(1), [0.3])
        @test joint([0.3]) ≈ julia(k, 0.3, y) rtol=1e-12
        @test value ≈ julia(k, 0.3, y) rtol=1e-12
        @test g ≈ fdgrad(u -> julia(k, only(u), y), [0.3]) rtol=1e-5 atol=1e-7
    end
    # The data's lengths are inputs of one program.
    bodies = map(((centers, y),) -> begin
            plan = inline(; centers, p=fill(1 / length(centers), length(centers))) | (; y, k=2)
            Base.remove_linenums!(deepcopy(kernel_expr(plan, build_kernel(plan).layout)))
        end, ((centers, Y), ([-2.0, 2.0, 0.5, 1.0], Y), (centers, repeat(Y, 4))))
    @test all(==(first(bodies)), bodies)
    # A declared array is read the same way.
    sampled = @rkppl begin
        mu[1:2] .~ Normal.(0, 5)
        k ~ Categorical(p)
        y .~ Normal.(mu[k], 1.0)
    end
    plan = sampled(; p=W) | (; y=Y, k=2)
    built = build_kernel(plan)
    joint = prepare_query(built, plan, :sampler)
    sampler = prepare_sampler(built, plan, MU; backend=BACKEND)
    julia_mu(mu) = sum(logpdf.(Normal(0, 5), mu)) + log(W[2]) + sum(logpdf.(Normal(mu[2], 1.0), Y))
    value, g = sampler_value_and_gradient!(sampler, zeros(2), MU)
    @test joint(MU) ≈ julia_mu(MU) rtol=1e-12
    @test value ≈ julia_mu(MU) rtol=1e-12
    @test g ≈ fdgrad(julia_mu, MU) rtol=1e-5 atol=1e-7
    # The law observing `k` does not decide what it holds: an integer
    # observed under a real law indexes as well.
    real_law = @rkppl begin
        m ~ Normal(0, 1)
        k ~ Normal(0, 1)
        y .~ Normal.(centers[k] .+ m, 0.8)
    end
    plan = real_law(; centers) | (; y=Y, k=2)
    built = build_kernel(plan)
    @test prepare_query(built, plan, :likelihood)([0.3]) ≈
        logpdf(Normal(0, 1), 2) + sum(logpdf.(Normal(centers[2] + 0.3, 0.8), Y)) rtol=1e-12
    # refused: Julia's `centers[2.0]` and `centers[true]` throw, so an
    # observed `Float64` or `Bool` is no index; a rebinding checks again.
    @test_throws ReactiveKernelsPPL.ContractValidationError real_law(; centers) | (; y=Y, k=2.0)
    @test_throws ReactiveKernelsPPL.ContractValidationError inline(; centers, p=W) | (; y=Y, k=2.0)
    coin = @rkppl begin
        m ~ Normal(0, 1)
        k ~ Bernoulli(0.5)
        y .~ Normal.(centers[k] .+ m, 0.8)
    end
    @test_throws ReactiveKernelsPPL.ContractValidationError coin(; centers) | (; y=Y, k=true)
end

@testset "Gibbs draws a loop cell's integers like the declared array" begin
    rng = Xoshiro(20261117)
    n = 200
    y = [-2.0, 2.0][rand(rng, 1:2, n)] .+ randn(rng, n)
    z0 = [yi < 0 ? 1 : 2 for yi in y]
    function draws(model)
        plan = model() | (; y)
        built = build_kernel(plan)
        u0 = unconstrain(built.layout, (; w=[0.5, 0.5], mu=[-1.0, 1.0], z=z0))
        problem = prepare_gibbs(built, plan, u0; discrete=(; z=z0), backend=BACKEND)
        state = initialize_gibbs(Xoshiro(1), problem, u0; discrete=(; z=z0), warmup=200)
        return last(problem.integers).elementwise, gibbs_draws(state, 300)
    end
    loop_elementwise, loop = draws(LOOP)
    array_elementwise, array = draws(ARRAY)
    # Each cell reads its own element, so all elements are drawn at once.
    @test loop_elementwise && array_elementwise
    @test loop.discrete == array.discrete
    @test loop.positions ≈ array.positions rtol=1e-10
    @test count(loop.divergent) == 0
end
end
