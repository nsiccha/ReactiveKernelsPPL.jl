module WarmupFitTests

using Test, ReactiveKernelsPPL, Random
import Distributions, Enzyme, WarmupHMC
using DifferentiationInterface: AutoEnzyme

# Exercise the calls together inside a function. The graph created here
# must be usable before the function returns.
function fit_and_read(plan)
    f = ReactiveKernelsPPL.fit(Xoshiro(42), plan; chains = 4, n_draws = 100)
    values = restore_draws(f, (:mu, :sigma, :doubled, :location))
    predictions = predictive_draws(f, Xoshiro(103))
    return f, values, predictions
end

function check_draws(results, values, predictions, built, plan, x)
    q = prepare_predictive(built, plan)
    rng = Xoshiro(103)
    indices = getproperty.(results, :chain_index)
    @test getproperty.(values, :chain_index) == indices
    @test getproperty.(predictions, :chain_index) == indices
    for (r, v, p) in zip(results, values, predictions)
        U = r.posterior_position
        @test size(U, 2) == r.n_samples
        params = restore_draws(built.layout, U)
        @test v.values.mu == params.mu
        @test v.values.sigma ≈ params.sigma
        @test all(>(0), v.values.sigma)
        @test v.values.doubled == 2 .* params.mu
        @test v.values.location == x .+ params.mu'
        @test size(p.values.y) == (length(x), r.n_samples)
        @test p.values.y == stack(u -> q(u, rng).y, eachcol(U))
    end
end

@testset "WarmupHMC fit preserves model values and original chains" begin
    model = @rkppl begin
        mu ~ Normal(0, 1)
        sigma ~ Exponential(1)
        doubled = 2 * mu
        location = x .+ mu
        y .~ Normal.(location, sigma)
    end
    x = [-0.5, 0.0, 1.0]
    plan = model(; x) | (; y = [-0.8, 0.4, 0.7])
    built = build_kernel(plan)
    f, values, predictions = fit_and_read(plan)
    @test f.completion.completed_chain_indices == [1, 2, 3, 4]
    @test f.completion.n_samples == sum(r.n_samples for r in f.results)
    @test all(r -> r.n_samples >= 100, f.results)
    @test f.completion.n_divergent_samples == sum(r.n_divergent_samples for r in f.results)
    @test getproperty.(f.results, :chain_index) == f.completion.completed_chain_indices
    check_draws(f.results, values, predictions, built, plan, x)
    saved = [copy(r.posterior_position) for r in f.results]
    single = restore_draws(f, (:doubled,))
    @test single == [(; v.chain_index, values = (; v.values.doubled)) for v in values]
    @test predictive_draws(f, Xoshiro(103)) == predictions
    @test all(saved[i] == r.posterior_position for (i, r) in enumerate(f.results))

    # A quorum can skip a slot and retained lengths can differ. Replay
    # prefixes so the test is independent of task scheduling.
    parts = [merge(f.results[i], (; posterior_position = saved[i][:, 1:n], n_samples = n))
             for (i, n) in ((1, 7), (3, 13))]
    partial = ReactiveKernelsPPL.WarmupFit(plan, built, parts,
        (; n_requested = 4, n_samples = 20, completed_chain_indices = [1, 3]))
    check_draws(parts, restore_draws(partial, (:mu, :sigma, :doubled, :location)),
        predictive_draws(partial, Xoshiro(103)), built, plan, x)

    # Invalid requests cannot identify a chain, key the result or match
    # the sampler dimension. WarmupHMC itself validates the quorum.
    @test_throws ArgumentError ReactiveKernelsPPL.fit(Xoshiro(1), plan; chains = 0)
    @test_throws ArgumentError restore_draws(f, (:mu, :mu))
    @test_throws ContractValidationError restore_draws(f, ())
    @test_throws ContractValidationError ReactiveKernelsPPL.fit(Xoshiro(1), plan;
        initial = [0.0])
    @test_throws ArgumentError ReactiveKernelsPPL.fit(Xoshiro(1), plan;
        initial = (; mu = 0.2, sigma = 0.3), backend = AutoEnzyme(; mode = Enzyme.Reverse),
        chains = 1, min_completed = 2)
end

end
