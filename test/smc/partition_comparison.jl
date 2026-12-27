# Run separately with julia --project=<SMC test environment> test/smc/partition_comparison.jl.
# This fits four NUTS chains as well as both partition samplers on benchmark dataset B.
module PartitionComparison

using ReactiveKernelsPPL, Distributions, Random, Enzyme, Test
using SequentialMonteCarlo, WarmupHMC, LogDensityProblems
using DifferentiationInterface: AutoEnzyme
using Statistics: mean
using Treebars: @progress

include(joinpath(@__DIR__, "..", "..", "benchmark", "dpmm", "crp_particles.jl"))

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const PRIOR = (; alpha = 1.0, s0 = 5.0, scale = 2.0)

function dataset_b()
    # report() consumes draws for A before generating B.
    rng = Xoshiro(2026)
    a = [-4.1, -3.6, 0.2, 4.4, 3.9, 0.7, -4.3, 4.8]
    CRPParticles.collapsed_gibbs(rng, CRPParticles.Prior(1.0, 0.0, 5.0, 1.0), a;
        sweeps = 20000)
    labels = rand(rng, Categorical([0.4, 0.25, 0.35]), 30)
    return [-3.0, 0.5, 4.0][labels] .+ randn(rng, 30)
end

const PARTITION = @rkppl begin
    z ~ ChineseRestaurantProcess(alpha, length(y))
    mu[1:nclusters(z)] .~ Normal(0, s0)
    sigma[1:nclusters(z)] .~ HalfNormal(scale)
    y .~ Normal.(mu[z], sigma[z])
end

const TRUNCATED = @rkppl begin
    v[1:(K - 1)] .~ Beta(1, alpha)
    @scan begin
        rest[1] = 1.0
        for k in 2:K
            rest[k] = rest[k - 1] * (1 - v[k - 1])
        end
    end
    w = vcat(v, 1.0) .* rest
    mu[1:K] .~ Normal(0, s0)
    sigma[1:K] .~ HalfNormal(scale)
    z[axes(y, 1)] .~ Categorical(w)
    y .~ Normal.(mu[z], sigma[z])
end

function reference(y, progress)
    plan = marginalize(TRUNCATED(; K = 20, PRIOR...), :z) | (; y)
    built = build_kernel(plan)
    target = prepare_sampler(built, plan, zeros(built.layout.total); backend = BACKEND)
    fit = completion_warmup_mcmc(Xoshiro.(1:4), target; min_completed = 4,
        n_draws = 1000, target_acceptance_rate = 0.9, progress)
    latents = prepare_discrete_latents(built, plan)
    weights = prepare_query(built, plan, (:w,))
    rng = Xoshiro(7)
    chains = map(fit.results) do result
        draws = result.posterior_position
        partitions = [discrete_latent_draws(latents, draws[:, j], rng).parameters.z
            for j in axes(draws, 2)]
        parameters = [constrain(built.layout, draws[:, j]) for j in axes(draws, 2)]
        last_weight = maximum(j -> last(weights(draws[:, j])), axes(draws, 2))
        (; partitions, parameters, last_weight)
    end
    return (; chains, divergent = fit.completion.n_divergent_samples)
end

# Use label-invariant summaries. A stick's label need not match a CRP label
# or even denote the same cluster on the next draw of the same chain.
function summarize(runs, masses = [length(r.partitions) for r in runs])
    n = length(first(first(runs).partitions))
    occupied, mu, sigma, together = zeros(n), zeros(n), zeros(n), zeros(n - 1)
    for (run, mass) in zip(runs, masses ./ sum(masses))
        for (j, z) in enumerate(run.partitions)
            w = mass * (hasproperty(run, :weights) ? run.weights[j] : 1 / length(run.partitions))
            p = run.parameters[j]
            occupied[length(unique(z))] += w
            mu .+= w .* p.mu[z]
            sigma .+= w .* p.sigma[z]
            for i in eachindex(together)
                together[i] += w * (z[i] == z[i + 1])
            end
        end
    end
    return (; occupied, mu, sigma, together)
end

rms(x) = sqrt(mean(abs2, x))

function compare(y, progress = nothing)
    ref = reference(y, progress)
    binding = PARTITION(; PRIOR...)
    clouds = NamedTuple[]
    @progress progress "Partition SMC" for seed in 11:14
        push!(clouds, partition_smc(Xoshiro(seed), binding, (; y);
            particles = 2000, backend = BACKEND))
    end
    # Each cloud normalizes its own weights. Combine on the original scale.
    logz = [r.logevidence for r in clouds]
    masses = exp.(logz .- maximum(logz))
    chains = NamedTuple[]
    @progress progress "Particle Gibbs" for seed in 21:24
        push!(chains, partition_gibbs(Xoshiro(seed), binding, (; y);
            particles = 32, warmup = 250, sweeps = 1000, backend = BACKEND))
    end
    expected = summarize(ref.chains)
    smc = summarize(clouds, masses)
    gibbs = summarize(chains)
    @testset "Unknown means and scales against marginalized stick-breaking" begin
        @test length(ref.chains) == 4
        @test maximum(r -> r.last_weight, ref.chains) < 0.01
        for actual in (smc, gibbs)
            @test sum(actual.occupied) ≈ 1
            @test maximum(abs, actual.occupied - expected.occupied) < 0.08
            @test rms(actual.together - expected.together) < 0.06
            @test rms(actual.mu - expected.mu) < 0.15
            @test rms(actual.sigma - expected.sigma) < 0.15
        end
    end
    return (; ref, chains, expected, smc, gibbs)
end

abspath(PROGRAM_FILE) == @__FILE__() && compare(dataset_b())

end
