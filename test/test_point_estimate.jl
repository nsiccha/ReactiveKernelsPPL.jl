module PointEstimateTests

using Test, ReactiveKernelsPPL, ReactiveKernels
using DifferentiationInterface: AutoEnzyme
import Distributions, Enzyme, Optim, Treebars
import ReactiveKernelsPPL: point_estimate

const backend = AutoEnzyme(; mode = Enzyme.Reverse)

@testset "model-scale scores with log-rate steps" begin
    model = @rkppl begin
        rate ~ Gamma(shape, scale)
        count ~ Poisson(rate)
    end
    plan = model(; shape = 2.0, scale = 1.0) | (; count = 3)
    built = build_kernel(plan)
    initial = (; rate = 1.5)
    u = unconstrain(built.layout, initial)
    solver = Optim.LBFGS()
    weighted = (likelihood = 2, prior = 1)
    for (a, b, mode, result) in (
            (1, 1, 2.0, point_estimate(plan, solver; initial)),
            (0, 1, 3.0, point_estimate(plan, solver; initial, objective = :mle)),
            (1, 2, 7/3, point_estimate(plan, solver; initial, objective = weighted, backend)))
        x = result.estimate.rate
        @test Optim.converged(result.solution)
        @test x ≈ mode atol=1e-6
        @test only(Optim.minimizer(result.solution)) ≈ log(x)
        @test result.logobjective == -Optim.minimum(result.solution)
        @test result.logobjective ≈ a * Distributions.logpdf(Distributions.Gamma(2, 1), x) +
            b * Distributions.logpdf(Distributions.Poisson(x), 3)
        weights = (; prior = a, likelihood = b)
        q = prepare_query(built, plan, weights)
        derivative = prepare_query_ad(prepare_ad, built, plan, weights, backend, u)
        value, gradient = ad_value_and_gradient(derivative, u)
        @test value ≈ q(u)
        @test only(gradient) ≈ a * (1 - initial.rate) + b * (3 - initial.rate)
        @test q(Optim.minimizer(result.solution)) ≈ result.logobjective
    end
    sampler = prepare_query(built, plan, :sampler)
    peak = log(2.5)
    @test sampler([peak-0.01]) < sampler([peak]) > sampler([peak+0.01])
    @test sampler(u) ≈ prepare_query(built, plan, (prior = 1, likelihood = 1))(u) + only(u)
    target = prepare_query_ad(prepare_ad, built, plan, :sampler, backend, u)
    @test only(ad_gradient(target, u)) ≈ 5 - 2 * initial.rate
    @test only(ad_gradient(target, [peak])) ≈ 0 atol=1e-12
    @test_throws ArgumentError point_estimate(plan, solver; initial, objective = :sampler)

    calls = Ref(0)
    options = Optim.Options(iterations = 0, callback = _ -> (calls[] += 1; false))
    result, node = Treebars.with_progress(:state; description = "fit") do progress
        point_estimate(plan, solver; initial, options, progress), progress
    end
    @test occursin("prepare the objective", Treebars.render_text(node))
    @test calls[] > 0
    @test Optim.iterations(result.solution) == 0
    @test Optim.iteration_limit_reached(result.solution)
    @test !Optim.converged(result.solution)
    @test result.estimate.rate ≈ initial.rate
    @test result.logobjective ≈ 4log(initial.rate) - 2 * initial.rate - log(6)
end

@testset "fixed integers and a parameter named joint" begin
    model = @rkppl begin
        joint ~ Beta(2, 3)
        k ~ Binomial(n, joint)
        y ~ Normal(k + joint, 1.0)
    end
    plan = model(; n = 5) | (; y = 2.375)
    built = build_kernel(plan)
    initial = (; joint = 0.6, k = 2)
    u = unconstrain(built.layout, initial)
    result = point_estimate(plan, Optim.LBFGS(); initial)
    @test Optim.converged(result.solution)
    @test result.estimate.k === 2
    @test result.estimate.joint ≈ 3/8 atol=1e-6
    @test prepare_query(built, plan, (:joint,))(u, (; k = 2)) ≈ initial.joint
    # k outside the binomial support gives a log prior of -Inf.
    invalid = (; k = 6)
    @test prepare_query(built, plan, :prior)(u, invalid) == -Inf
    weights = (prior = 0, likelihood = 1)
    q = prepare_query(built, plan, weights)
    @test q(u, invalid) ≈ Distributions.logpdf(Distributions.Normal(6.6, 1), 2.375)
    derivative = prepare_query_ad(prepare_ad, built, plan, weights, backend, u;
        discrete = invalid)
    @test only(ad_gradient(derivative, u)) ≈ (2.375 - 6.6) * 0.6 * 0.4

    summed = marginalize(model, :k)(; n = 5) | (; y = 2.375)
    graph = build_kernel(summed)
    score = prepare_query(graph, summed, (prior = 1, likelihood = 2))
    @test score(u) ≈ prepare_query(graph, summed, :prior)(u) +
        2 * prepare_query(graph, summed, :likelihood)(u)
end

end
