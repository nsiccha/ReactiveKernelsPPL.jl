# `marginalize(plan, :z)` on a bound plan, the result of `|` or of
# `from_wren`: a finite integer sums out as it would in the model before
# observing it. Lowering records integer marginals by name, so the plan needs
# no source rewrite; a recurrence does, and stays refused.
module MarginalizeBoundPlanTests

using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme
using DifferentiationInterface: AutoEnzyme
using Random: Xoshiro
using LogExpFunctions: logistic, logsumexp
using ReactiveKernelsPPL: from_wren, to_wren, TranslationError
using WrenCore: WrenCore, @wren
using WrenDists: WrenDists
const WD = WrenDists
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

const MIXTURE = @rkppl begin
    w ~ Dirichlet(ones(K))
    mu[1:K] .~ Normal.(0, 5)
    z[axes(y, 1)] .~ Categorical(w)
    y .~ Normal.(mu[z], 1.0)
end
const WEIGHTED = @rkppl begin
    mu[1:K] .~ Normal.(0, 5)
    z[axes(y, 1)] .~ Categorical(w)
    y .~ Normal.(mu[z], 1.0)
end
const Y = [-2.1, -1.9, 2.0, 2.2, 1.8]
const POINT = (; w = [0.2, 0.3, 0.5], mu = [-2.0, 0.1, 2.0])

# Density, gradient, layout and recovered assignments of two plans agree.
function same_marginal(plan, reference, point)
    built, reference_built = build_kernel(plan), build_kernel(reference)
    @test coordinate_names(built.layout) == coordinate_names(reference_built.layout)
    u = unconstrain(built.layout, point)
    for query in (:sampler, :likelihood, :prior)
        @test prepare_query(built, plan, query)(u) ≈
            prepare_query(reference_built, reference, query)(u)
    end
    @test prepare_query(built, plan, :pointwise)(u) ==
        prepare_query(reference_built, reference, :pointwise)(u)
    n = length(u)
    value, gradient = sampler_value_and_gradient!(
        prepare_sampler(built, plan, u; backend = BACKEND), zeros(n), u)
    expected = sampler_value_and_gradient!(
        prepare_sampler(reference_built, reference, u; backend = BACKEND), zeros(n), u)
    @test value ≈ expected[1]
    @test gradient ≈ expected[2]
    latents = prepare_discrete_latents(built, plan)
    reference_latents = prepare_discrete_latents(reference_built, reference)
    @test latents(u).parameters == reference_latents(u).parameters
    @test discrete_latent_draws(latents, u, Xoshiro(3)) ==
        discrete_latent_draws(reference_latents, u, Xoshiro(3))
    return built
end

@testset "an observed plan sums out an integer array as its binding does" begin
    plan = marginalize(MIXTURE(; K = 3) | (; y = Y), :z)
    reference = marginalize(MIXTURE(; K = 3), :z) | (; y = Y)
    @test plan.marginalized_integers == [:z]
    # Nothing that binding held for the state of `z` stays.
    @test keys(bound_inputs(plan)) == keys(bound_inputs(reference))
    @test build_kernel(plan).program == build_kernel(reference).program
    built = same_marginal(plan, reference, POINT)
    @test coordinate_names(built.layout) ==
        [Symbol("w.1"), Symbol("w.2"), Symbol("mu.1"), Symbol("mu.2"), Symbol("mu.3")]
    # Observing other data keeps the marginal.
    rebound = plan | (; y = reverse(Y))
    @test rebound.marginalized_integers == [:z]
    same_marginal(rebound, marginalize(MIXTURE(; K = 3), :z) | (; y = reverse(Y)), POINT)
end

@testset "elements shared through a data index sum out as in the binding" begin
    # Several observations read one element (`mu[z[g]]`): the build sums each
    # element over the cells that read it, from the names lowering records.
    grouped = @rkppl begin
        w ~ Dirichlet(ones(K))
        mu[1:K] .~ Normal.(0, 5)
        z[1:G] .~ Categorical(w)
        y .~ Normal.(mu[z[g]], 1.0)
    end
    g = [1, 2, 1, 3, 2]
    plan = marginalize(grouped(; G = 3, K = 3, g) | (; y = Y), :z)
    same_marginal(plan, marginalize(grouped(; G = 3, K = 3, g), :z) | (; y = Y), POINT)
end

@testset "scalar integers, together and one call after another" begin
    model = @rkppl begin
        p ~ Beta(2, 3)
        k ~ Binomial(n, p)
        flag ~ Bernoulli(0.4)
        y .~ Normal.(k + flag, 1.0)
    end
    observed = model(; n = 5) | (; y = [1.2, 2.1])
    reference = marginalize(model(; n = 5), :k, :flag) | (; y = [1.2, 2.1])
    same_marginal(marginalize(observed, :k, :flag), reference, (; p = 0.4))
    same_marginal(marginalize(marginalize(observed, :k), :flag), reference, (; p = 0.4))
end

# The Wren translation is an observed plan: `from_wren(model)` then
# `marginalize`, with no round trip through the program's source.
@wren function wren_counts(n, y)
    p ~ WD.Beta(2.0, 3.0)
    k ~ WD.Binomial(n, p)
    flag ~ WD.BernoulliLogit(0.4)
    @observe @iid y ~ WD.Normal(k + flag, 1.0)
end

# The program `rkppl_source(wren_counts(…))` reads (`test_wren_translation.jl`).
const COUNTS = @rkppl begin
    p ~ Beta(2.0, 3.0)
    k ~ Binomial(n, p)
    flag ~ Bernoulli(logistic(0.4))
    y .~ Normal(k + flag, 1.0)
end

@testset "marginalize the plan from_wren translates" begin
    wren = wren_counts(5, [1.2, 2.1])
    plan = from_wren(wren)
    @test plan isa ReactiveKernelsPPL.StructuralPlan
    reference = marginalize(COUNTS(; n = 5), :k, :flag) | (; y = [1.2, 2.1])
    same_marginal(marginalize(plan, :k, :flag), reference, (; p = 0.4))
    # A mixture written in @rkppl, translated to Wren and back. Its weights
    # are data: `from_wren` has no `Dirichlet` law to read back.
    translated = from_wren(to_wren(WEIGHTED(; K = 3, w = POINT.w) | (; y = Y)))
    same_marginal(marginalize(translated, :z),
        marginalize(WEIGHTED(; K = 3, w = POINT.w), :z) | (; y = Y), (; mu = POINT.mu))
end

@testset "to_wren refuses a plan that integrates an array out, as it refuses the model" begin
    binding = WEIGHTED(; K = 3, w = POINT.w)
    walk = @rkppl begin
        s ~ HalfNormal(1)
        T = length(y)
        @scan begin
            x[1] ~ Normal(0, 1)
            for t in 2:T
                x[t] ~ Normal(x[t - 1], s)
            end
        end
        y .~ Normal.(x, 0.5)
    end
    for refused in (marginalize(binding, :z), marginalize(binding | (; y = Y), :z),
            marginalize(binding, :z) | (; y = Y), marginalize(walk, :x) | (; y = Y))
        @test_throws TranslationError to_wren(refused)
    end
    # The same programs without `marginalize` translate.
    @test to_wren(binding | (; y = Y)) !== nothing
    @test to_wren(walk() | (; y = Y)) !== nothing
end

# One statement that binds two names, both of which read the integer.
two_moments(k, s) = (k + s, exp(s) + k / 10)

@testset "names bound by one statement follow the integer they read" begin
    model = @rkppl begin
        k ~ Binomial(n, 0.4)
        s ~ Normal(0, 1)
        (m, sd) = two_moments(k, s)
        y .~ Normal.(m, sd)
    end
    y, s = [1.2, 2.1], 0.3
    plan = marginalize(model(; n = 3), :k) | (; y)
    built = build_kernel(plan)
    states = [logpdf(Binomial(3, 0.4), k) + sum(logpdf.(Normal(two_moments(k, s)...), y))
        for k in 0:3]
    @test prepare_query(built, plan, :likelihood)([s]) ≈ logsumexp(states)
    @test prepare_query(built, plan, :prior)([s]) ≈ logpdf(Normal(0, 1), s)
end

@testset "what a bound plan cannot marginalize is refused by name" begin
    plan = MIXTURE(; K = 3) | (; y = Y)
    @test_throws ArgumentError marginalize(plan)
    # Already summed out.
    @test_throws SurfaceLoweringError marginalize(marginalize(plan, :z), :z)
    # A real parameter, and a name the plan does not have.
    for name in (:mu, :nothing_here)
        err = try marginalize(plan, name); nothing catch e; e end
        @test err isa SurfaceLoweringError
        @test occursin("not a finite integer parameter", sprint(showerror, err))
    end
    # An observed integer has no state to sum out.
    err = try marginalize(COUNTS(; n = 5) | (; y = [1.2, 2.1], k = 3), :k); nothing catch e; e end
    @test err isa ArgumentError
    @test occursin("observed", sprint(showerror, err))
    # A recurrence is rewritten before lowering: it needs the model.
    walk = @rkppl begin
        s ~ HalfNormal(1)
        T = length(y)
        @scan begin
            x[1] ~ Normal(0, 1)
            for t in 2:T
                x[t] ~ Normal(x[t - 1], s)
            end
        end
        y .~ Normal.(x, 0.5)
    end
    walk_plan = walk() | (; y = [0.1, 0.3, -0.2])
    err = try marginalize(walk_plan, :x); nothing catch e; e end
    @test err isa SurfaceLoweringError
    @test occursin("before observing it", sprint(showerror, err))
    @test_throws SurfaceLoweringError marginalize(plan, :z; predictive = (location = :m,))
end

end
