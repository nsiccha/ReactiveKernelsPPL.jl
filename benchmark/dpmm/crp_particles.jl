# Untruncated Dirichlet process mixture of normals with known noise: particle
# samplers over the observations, each particle one partition (Chinese
# restaurant process), on SequentialMonteCarlo.jl. This is the plain-Julia
# reference of the 12 December 2026 study (ReactiveKernelsPPL:smc brief
# `1i0l45e`, decision `062y759`) that the RKPPL partition-law samplers of todo
# `0n8jqfr` are checked against. It is not package code.
#
#   z ~ CRP(alpha, n),  mu[k] ~ Normal(m0, s0),  y[i] ~ Normal(mu[z[i]], s)
#
# - `exact_logevidence`: log p(y) by enumerating every partition (n <= 9).
# - `collapsed_gibbs`: Neal (2000) algorithm 3, cluster means integrated out.
# - `crp_smc(...; proposal = :optimal)`: each particle integrates the cluster
#   means out (sufficient statistics per cluster) and assigns observation p
#   from its exact conditional given the particle's partition of 1:p-1; the
#   incremental weight is the predictive density of y[p]. `:prior` assigns
#   from the CRP prior and weights by the chosen cluster's predictive (the
#   naive bootstrap version the study compared against).
# - `particle_gibbs`: conditional SMC (`csmc!`) with the optimal proposal.
#
# Run: julia --project=benchmark/dpmm -e 'using Pkg; Pkg.instantiate()' once, then
# julia --project=benchmark/dpmm benchmark/dpmm/crp_particles.jl
#
# Output on 14 December 2026 (Julia 1.13.1, SequentialMonteCarlo 0.7.0, one CPU,
# 17 s): for the 8 observations of `report`, the exact log evidence is -23.0918;
# SMC with the optimal proposal (2000 particles) gives mean -23.0922, sd 0.0079
# over 20 runs, smallest relative ESS 0.95; with the prior proposal, mean
# -23.0988, sd 0.1138, smallest ESS 0.25. P(K = 1..5): exact
# [0.0, 0.004, 0.458, 0.389, 0.127], particle Gibbs (4000 sweeps)
# [0.0, 0.004, 0.454, 0.404, 0.113], collapsed Gibbs (20000 sweeps)
# [0.0, 0.004, 0.453, 0.39, 0.13]. On 30 and 150 simulated observations
# (three clusters), collapsed Gibbs, particle Gibbs and optimal-proposal SMC
# agree on P(K = 2..6) to within about 0.02; the prior proposal's smallest
# ESS is 0.1 against 0.4-0.5.
module CRPParticles

using Distributions, LogExpFunctions, Random, SpecialFunctions
using Statistics: std
import SequentialMonteCarlo as SMC

struct Prior
    alpha::Float64
    m0::Float64
    s0::Float64
    s::Float64
end

# The predictive law of a new observation in a cluster holding `count`
# observations that sum to `total`.
function predictive(prior::Prior, count, total)
    precision = 1 / prior.s0^2 + count / prior.s^2
    mean = (prior.m0 / prior.s0^2 + total / prior.s^2) / precision
    return Normal(mean, sqrt(1 / precision + prior.s^2))
end

# log p(partition) of the Chinese restaurant process: the Ewens formula.
log_crp(alpha, sizes) = length(sizes) * log(alpha) + loggamma(alpha) -
    loggamma(alpha + sum(sizes)) + sum(loggamma, sizes)

# log p(y[members]) with the cluster mean integrated out, by sequential
# predictives.
function log_cluster(prior::Prior, y, members)
    value, count, total = 0.0, 0, 0.0
    for i in members
        value += logpdf(predictive(prior, count, total), y[i])
        count += 1
        total += y[i]
    end
    return value
end

# Every set partition of 1:n as label vectors in order of first appearance.
function partitions(n)
    out = Vector{Vector{Int}}()
    labels = zeros(Int, n)
    function visit(i, k)
        if i > n
            push!(out, copy(labels))
            return
        end
        for label in 1:(k + 1)
            labels[i] = label
            visit(i + 1, max(k, label))
        end
    end
    visit(1, 0)
    return out
end

function exact_logevidence(prior::Prior, y)
    length(y) <= 9 || throw(ArgumentError("enumeration is for n <= 9"))
    terms = map(partitions(length(y))) do z
        K = maximum(z)
        members = [findall(==(k), z) for k in 1:K]
        log_crp(prior.alpha, length.(members)) +
            sum(m -> log_cluster(prior, y, m), members)
    end
    return logsumexp(terms)
end

# Posterior probability of each number of occupied clusters by enumeration.
function exact_cluster_counts(prior::Prior, y)
    n = length(y)
    logp = fill(-Inf, n)
    for z in partitions(n)
        K = maximum(z)
        members = [findall(==(k), z) for k in 1:K]
        term = log_crp(prior.alpha, length.(members)) +
            sum(m -> log_cluster(prior, y, m), members)
        logp[K] = logaddexp(logp[K], term)
    end
    return exp.(logp .- logsumexp(logp))
end

# ── Collapsed Gibbs (Neal 2000, algorithm 3) ─────────────────────────────────

function collapsed_gibbs(rng, prior::Prior, y; sweeps = 2000, burnin = 200)
    n = length(y)
    z = ones(Int, n)
    counts, totals = zeros(Int, n), zeros(n)
    counts[1], totals[1] = n, sum(y)
    K = 1
    occupied = Int[]
    logw = zeros(n + 1)
    for sweep in 1:(sweeps + burnin)
        for i in 1:n
            k = z[i]
            counts[k] -= 1
            totals[k] -= y[i]
            if counts[k] == 0  # close the gap: move the last cluster into k
                counts[k], totals[k] = counts[K], totals[K]
                z[z .== K] .= k
                counts[K], totals[K] = 0, 0.0
                K -= 1
            end
            for j in 1:K
                logw[j] = log(counts[j]) + logpdf(predictive(prior, counts[j], totals[j]), y[i])
            end
            logw[K + 1] = log(prior.alpha) + logpdf(predictive(prior, 0, 0.0), y[i])
            w = exp.(logw[1:(K + 1)] .- logsumexp(logw[1:(K + 1)]))
            k = rand(rng, Categorical(w))
            k == K + 1 && (K += 1)
            z[i] = k
            counts[k] += 1
            totals[k] += y[i]
        end
        sweep > burnin && push!(occupied, K)
    end
    return occupied
end

# ── Particle samplers on SequentialMonteCarlo.jl ─────────────────────────────

# A particle: the partition of the first `p` observations, as per-cluster
# counts and sums (capacity `n` clusters), and its last incremental weight.
mutable struct Table
    K::Int
    counts::Vector{Int}
    totals::Vector{Float64}
    labels::Vector{Int}
    logweight::Float64
end
const CAPACITY = Ref(0)
Table() = Table(0, zeros(Int, CAPACITY[]), zeros(CAPACITY[]), zeros(Int, CAPACITY[]), 0.0)
struct Scratch
    logw::Vector{Float64}
end
Scratch() = Scratch(zeros(CAPACITY[] + 1))

function model(prior::Prior, y; proposal = :optimal)
    n = length(y)
    CAPACITY[] = n
    function mutate!(new::Table, rng, p, old::Table, scratch::Scratch)
        if p == 1
            new.K = 0
            fill!(new.counts, 0)
            fill!(new.totals, 0.0)
        else
            SMC.particleCopy!(new, old)
        end
        K, yp = new.K, y[p]
        logw = scratch.logw
        normalizer = log(p - 1 + prior.alpha)
        for k in 1:K
            logw[k] = log(new.counts[k]) - normalizer
        end
        logw[K + 1] = log(prior.alpha) - normalizer
        predictives = (k -> logpdf(predictive(prior, new.counts[k], new.totals[k]), yp))
        if proposal === :optimal
            for k in 1:(K + 1)
                logw[k] += predictives(k)
            end
            total = logsumexp(view(logw, 1:(K + 1)))
            k = rand(rng, Categorical(exp.(view(logw, 1:(K + 1)) .- total)))
            new.logweight = total
        else
            k = rand(rng, Categorical(exp.(view(logw, 1:(K + 1)))))
            new.logweight = predictives(k)
        end
        k == K + 1 && (new.K = K + 1)
        new.counts[k] += 1
        new.totals[k] += yp
        new.labels[p] = k
        return nothing
    end
    weight(p, particle::Table, scratch::Scratch) = particle.logweight
    return SMC.SMCModel(mutate!, weight, n, Table, Scratch)
end

"""
    crp_smc(prior, y; particles, proposal = :optimal, seed)

One SMC pass over the observations. Returns the log evidence estimate, the
smallest effective sample size over the steps, and the final particles'
cluster counts with their normalized weights.
"""
function crp_smc(prior::Prior, y; particles = 2000, proposal = :optimal, seed = 1)
    smc_model = model(prior, y; proposal)
    io = SMC.SMCIO{Table,Scratch}(particles, length(y), 1, false, 0.5)
    Random.seed!(seed)  # SequentialMonteCarlo draws from the task's default RNG
    SMC.smc!(smc_model, io)
    K = [particle.K for particle in io.zetas]
    return (; logevidence = io.logZhats[end], min_ess = minimum(io.esses),
        K, weights = io.ws ./ sum(io.ws))
end

"""
    particle_gibbs(prior, y; particles = 32, sweeps = 1000, seed)

Conditional SMC sweeps with the optimal proposal, each keeping the previous
sweep's drawn path as reference. Returns the number of occupied clusters per
sweep.
"""
function particle_gibbs(prior::Prior, y; particles = 32, sweeps = 1000, seed = 1)
    n = length(y)
    smc_model = model(prior, y)
    io = SMC.SMCIO{Table,Scratch}(particles, n, 1, true, 0.5)
    Random.seed!(seed)
    SMC.smc!(smc_model, io)
    path = [Table() for _ in 1:n]
    SMC.pickParticle!(path, io)
    occupied = Int[]
    for _ in 1:sweeps
        SMC.csmc!(smc_model, io, path, path)
        push!(occupied, path[end].K)
    end
    return occupied
end

frequencies(K, n) = [count(==(k), K) for k in 1:n] ./ length(K)
weighted_frequencies(K, w, n) = [sum(w[K .== k]; init = 0.0) for k in 1:n]

function report(io::IO = stdout)
    rng = Xoshiro(2026)
    prior = Prior(1.0, 0.0, 5.0, 1.0)
    small = [-4.1, -3.6, 0.2, 4.4, 3.9, 0.7, -4.3, 4.8]
    exact = exact_logevidence(prior, small)
    exact_K = exact_cluster_counts(prior, small)
    println(io, "n = 8: exact log evidence ", round(exact; digits = 4))
    for proposal in (:optimal, :prior)
        runs = [crp_smc(prior, small; particles = 2000, proposal, seed) for seed in 1:20]
        z = [r.logevidence for r in runs]
        println(io, "  SMC ($proposal, 2000 particles, 20 runs): log evidence mean ",
            round(sum(z) / 20; digits = 4), " sd ", round(std(z); digits = 4),
            ", smallest ESS ", minimum(r.min_ess for r in runs))
    end
    pg = particle_gibbs(prior, small; sweeps = 4000)
    println(io, "  P(K) exact ", round.(exact_K[1:5]; digits = 3))
    println(io, "  P(K) particle Gibbs ", round.(frequencies(pg, 5); digits = 3))
    gibbs = collapsed_gibbs(rng, prior, small; sweeps = 20000)
    println(io, "  P(K) collapsed Gibbs ", round.(frequencies(gibbs, 5); digits = 3))
    for (n, label) in ((30, "B"), (150, "C"))
        labels = rand(rng, Categorical([0.4, 0.25, 0.35]), n)
        y = [-3.0, 0.5, 4.0][labels] .+ randn(rng, n)
        gibbs = collapsed_gibbs(rng, prior, y; sweeps = 4000)
        runs = [crp_smc(prior, y; particles = 2000, proposal, seed = 1)
            for proposal in (:optimal, :prior)]
        pg = particle_gibbs(prior, y; sweeps = 1000)
        println(io, "dataset $label (n = $n): P(K = 2..6)")
        println(io, "  collapsed Gibbs ", round.(frequencies(gibbs, 6)[2:6]; digits = 3))
        println(io, "  particle Gibbs  ", round.(frequencies(pg, 6)[2:6]; digits = 3))
        println(io, "  SMC optimal     ", round.(weighted_frequencies(
            runs[1].K, runs[1].weights, 6)[2:6]; digits = 3),
            "  log evidence ", round(runs[1].logevidence; digits = 3),
            "  smallest ESS ", round(runs[1].min_ess; digits = 1))
        println(io, "  SMC prior       log evidence ", round(runs[2].logevidence; digits = 3),
            "  smallest ESS ", round(runs[2].min_ess; digits = 1))
    end
end

end

abspath(PROGRAM_FILE) == @__FILE__() && CRPParticles.report()
