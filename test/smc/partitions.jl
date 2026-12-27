# Particle SMC and Particle Gibbs over a Chinese restaurant process partition
# (`partition_smc`, `partition_gibbs`): every estimate against exact
# enumeration of the partitions (n <= 8), with each cluster's parameters
# integrated out by closed form or quadrature, against collapsed Gibbs (n = 30),
# or against the CRP prior (n = 120). Seeds are fixed. Tolerances are about
# four Monte Carlo standard errors of the runs. Needs Distributions beside
# the suite's environment.
module PartitionSamplerTests

using ReactiveKernels, ReactiveKernelsPPL, Distributions, SequentialMonteCarlo, WarmupHMC,
    LogDensityProblems, Random, Enzyme, Test
using DifferentiationInterface: AutoEnzyme
using LinearAlgebra: I
using LogExpFunctions: logsumexp
using SpecialFunctions: loggamma
using Statistics: mean

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# Every partition of 1:n as labels in order of first appearance.
function partitions(n)
    out = Vector{Vector{Int}}()
    labels = zeros(Int, n)
    function visit(i, K)
        i > n && return push!(out, copy(labels))
        for k in 1:(K + 1)
            labels[i] = k
            visit(i + 1, max(K, k))
        end
    end
    visit(1, 0)
    return out
end

ewens(alpha, z) = (K = maximum(z); K * log(alpha) + loggamma(alpha) -
    loggamma(alpha + length(z)) + sum(k -> loggamma(count(==(k), z)), 1:K))

# The posterior over the partitions of 1:n with log prior `logprior(z)` and
# cluster marginals `log_cluster(members)` (memoized per member set).
function exact(logprior, log_cluster, n)
    zs = partitions(n)
    cache = Dict{Vector{Int},Float64}()
    marginal(members) = get!(() -> log_cluster(members), cache, members)
    lp = [logprior(z) + sum(k -> marginal(findall(==(k), z)), 1:maximum(z)) for z in zs]
    logZ = logsumexp(lp)
    w = exp.(lp .- logZ)
    PK = [sum(w[i] for i in eachindex(zs) if maximum(zs[i]) == k; init = 0.0) for k in 1:n]
    return (; zs, w, logZ, PK)
end
expectation(e, f) = sum(e.w .* f.(e.zs))

# log ∫ base(c) Π_i obs(c, i) dc by the midpoint rule on `grid`.
quadrature(grid, base, obs, members) = logsumexp([base(c) + sum(i -> obs(c, i), members)
    for c in grid]) + log(step(grid))

# Estimates from weighted particles (SMC) or retained sweeps (Particle Gibbs).
weighted(r, f) = sum(r.weights .* f.(r.partitions))
cluster_counts(r::NamedTuple, n) = haskey(r, :weights) ?
    [weighted(r, z -> maximum(z) == k) for k in 1:n] :
    [mean(maximum(z) == k for z in r.partitions) for k in 1:n]
together(z, i, j) = z[i] == z[j]

canonical(z) = z[1] == 1 && all(i -> z[i] <= maximum(z[1:(i - 1)]) + 1, 2:length(z))

const NORMAL = @rkppl begin
    z ~ ChineseRestaurantProcess(alpha, length(y))
    mu[1:nclusters(z)] .~ Normal(m0, s0)
    y .~ Normal.(mu[z], s)
end

# The plain-Julia reference's data (benchmark/dpmm/crp_particles.jl).
const SMALL = [-4.1, -3.6, 0.2, 4.4, 3.9, 0.7, -4.3, 4.8]

normal_marginal(y, m0, s0, s) = members -> (m = length(members);
    logpdf(MvNormal(fill(m0, m), s^2 * I(m) + s0^2 * ones(m, m)), y[members]))

@testset "partition_smc: conjugate Normal means at a fixed concentration" begin
    e = exact(z -> ewens(1.0, z), normal_marginal(SMALL, 0.0, 5.0, 1.0), 8)
    @test e.logZ ≈ -23.0918 atol = 1e-4  # the reference's enumeration
    binding = NORMAL(; alpha = 1.0, m0 = 0.0, s0 = 5.0, s = 1.0)
    # The means are integrated out and nothing else is sampled, so no moves
    # and no gradient backend.
    r = partition_smc(Xoshiro(1), binding, (; y = SMALL); particles = 4000)
    @test r.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(r, 8) .- e.PK) < 0.04
    @test weighted(r, z -> together(z, 1, 2)) ≈ expectation(e, z -> together(z, 1, 2)) atol = 0.04
    @test weighted(r, z -> together(z, 1, 4)) ≈ expectation(e, z -> together(z, 1, 4)) atol = 0.04
    @test sum(r.weights) ≈ 1
    @test length(r.ess) == 8 && length(r.resampled) == 7
    @test all(z -> length(z) == 8 && canonical(z), r.partitions)
    @test all(((p, z),) -> keys(p) == (:mu,) && length(p.mu) == nclusters(z),
        zip(r.parameters, r.partitions))
    # The means are drawn from their exact conditional at each partition.
    posterior_mean(z) = (members = findall(==(z[1]), z);
        sum(SMALL[members]) / (1 / 25 + length(members)))
    @test sum(r.weights .* [p.mu[z[1]] for (p, z) in zip(r.parameters, r.partitions)]) ≈
        expectation(e, posterior_mean) atol = 0.1

    # One seed is one run, and the caller's task RNG is left as it was.
    before = copy(Random.default_rng())
    a = partition_smc(Xoshiro(11), binding, (; y = SMALL); particles = 200)
    b = partition_smc(Xoshiro(11), binding, (; y = SMALL); particles = 200)
    @test a.partitions == b.partitions && a.logevidence == b.logevidence
    @test rand(copy(Random.default_rng()), UInt64, 4) == rand(before, UInt64, 4)
end

const SHARED = @rkppl begin
    alpha ~ Gamma(2, 1)
    z ~ ChineseRestaurantProcess(alpha, length(y))
    mu[1:nclusters(z)] .~ Normal(0, s0)
    y .~ Normal.(mu[z], s)
end
const SIX = [-2.1, -1.7, 0.2, 2.4, 2.0, -1.9]

@testset "a shared concentration moved by NUTS: SMC and Particle Gibbs" begin
    # The concentration integrated out by quadrature, per partition.
    grid = range(1e-4, 40; length = 20001)
    prior = logpdf.(Gamma(2, 1), grid)
    alpha_weights(z) = prior .+ ewens.(grid, Ref(z))
    marginal = normal_marginal(SIX, 0.0, 3.0, 1.0)
    e = exact(z -> logsumexp(alpha_weights(z)) + log(step(grid)), marginal, 6)
    alpha_mean(z) = (w = alpha_weights(z); sum(exp.(w .- logsumexp(w)) .* grid))
    binding = SHARED(; s0 = 3.0, s = 1.0)

    r = partition_smc(Xoshiro(3), binding, (; y = SIX); particles = 2000, moves = 2,
        backend = BACKEND)
    @test r.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(r, 6) .- e.PK) < 0.04
    @test weighted(r, z -> together(z, 1, 2)) ≈ expectation(e, z -> together(z, 1, 2)) atol = 0.05
    @test sum(r.weights .* [p.alpha for p in r.parameters]) ≈ expectation(e, alpha_mean) atol = 0.15
    @test r.stepsize > 0 && any(r.resampled)

    g = partition_gibbs(Xoshiro(4), binding, (; y = SIX); sweeps = 3000, warmup = 300,
        particles = 16, backend = BACKEND)
    @test length(g.partitions) == length(g.parameters) == 3000
    @test maximum(abs, cluster_counts(g, 6) .- e.PK) < 0.04
    @test mean(together(z, 1, 2) for z in g.partitions) ≈ expectation(e, z -> together(z, 1, 2)) atol = 0.05
    @test mean(p.alpha for p in g.parameters) ≈ expectation(e, alpha_mean) atol = 0.15
    @test all(((p, z),) -> length(p.mu) == nclusters(z), zip(g.parameters, g.partitions))
    @test 0.5 < g.acceptance < 1
end

const LAPLACE = @rkppl begin
    z ~ ChineseRestaurantProcess(alpha, length(y))
    mu[1:nclusters(z)] .~ Normal(0, s0)
    y .~ Laplace.(mu[z], s)
end
const FIVE = [-2.1, -1.7, 0.2, 2.4, 2.0]

@testset "cluster parameters carried by the particles (non-conjugate)" begin
    grid = range(-20, 20; length = 40001)
    marginal(members) = quadrature(grid, c -> logpdf(Normal(0, 3), c),
        (c, i) -> logpdf(Laplace(c, 1), FIVE[i]), members)
    e = exact(z -> ewens(1.0, z), marginal, 5)
    binding = LAPLACE(; alpha = 1.0, s0 = 3.0, s = 1.0)

    r = partition_smc(Xoshiro(5), binding, (; y = FIVE); particles = 4000, moves = 1,
        backend = BACKEND)
    @test r.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(r, 5) .- e.PK) < 0.05
    @test weighted(r, z -> together(z, 1, 2)) ≈ expectation(e, z -> together(z, 1, 2)) atol = 0.05
    @test all(((p, z),) -> length(p.mu) == nclusters(z), zip(r.parameters, r.partitions))
    # Without moves the particles keep each cluster's parameters as opened.
    frozen = partition_smc(Xoshiro(2), binding, (; y = FIVE); particles = 2000, moves = 0)
    @test frozen.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(frozen, 5) .- e.PK) < 0.05

    g = partition_gibbs(Xoshiro(7), binding, (; y = FIVE); sweeps = 3000, warmup = 300,
        particles = 16, backend = BACKEND)
    @test maximum(abs, cluster_counts(g, 5) .- e.PK) < 0.04
    @test mean(together(z, 1, 2) for z in g.partitions) ≈ expectation(e, z -> together(z, 1, 2)) atol = 0.05
end

const LOCATION_SCALE = @rkppl begin
    z ~ ChineseRestaurantProcess(alpha, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 3)
    sigma[1:nclusters(z)] .~ Gamma(4, 0.25)
    y .~ Normal.(mu[z], sigma[z])
end

@testset "two cluster arrays carried together" begin
    mus = range(-15, 15; length = 601)
    sigmas = range(0.005, 5; length = 500)
    marginal(members) = logsumexp([logpdf(Normal(0, 3), m) + logpdf(Gamma(4, 0.25), v) +
        sum(logpdf(Normal(m, v), FIVE[i]) for i in members) for m in mus, v in sigmas]) +
        log(step(mus)) + log(step(sigmas))
    e = exact(z -> ewens(1.0, z), marginal, 5)
    binding = LOCATION_SCALE(; alpha = 1.0)
    r = partition_smc(Xoshiro(41), binding, (; y = FIVE); particles = 2000, moves = 1,
        backend = BACKEND)
    @test r.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(r, 5) .- e.PK) < 0.05
    @test all(((p, z),) -> keys(p) == (:mu, :sigma) && length(p.mu) == length(p.sigma) == nclusters(z),
        zip(r.parameters, r.partitions))
    g = partition_gibbs(Xoshiro(42), binding, (; y = FIVE); sweeps = 2000, warmup = 200,
        particles = 16, backend = BACKEND)
    @test maximum(abs, cluster_counts(g, 5) .- e.PK) < 0.04
end

const BERNOULLI = @rkppl begin
    z ~ ChineseRestaurantProcess(alpha, length(y))
    p[1:nclusters(z)] .~ Beta(a, b)
    y .~ Bernoulli.(p[z])
end
const BINOMIAL = @rkppl begin
    z ~ ChineseRestaurantProcess(alpha, length(y))
    p[1:nclusters(z)] .~ Beta(a, b)
    y .~ Binomial.(N, p[z])
end
const POISSON = @rkppl begin
    z ~ ChineseRestaurantProcess(alpha, length(y))
    lambda[1:nclusters(z)] .~ Gamma(a, theta)
    y .~ Poisson.(lambda[z])
end

@testset "Beta–Bernoulli, Beta–Binomial and Gamma–Poisson clusters" begin
    # Each conjugate pair is integrated out in closed form by the sampler and
    # by quadrature here; a pair the sampler did not recognize would need a
    # gradient backend for its moves, which these runs do not pass.
    unit = range(0.5e-4, 1 - 0.5e-4; length = 10000)
    bernoulli = [1, 1, 0, 1, 0, 0, 1]
    e = exact(z -> ewens(1.5, z), members -> quadrature(unit, c -> logpdf(Beta(2, 1), c),
        (c, i) -> logpdf(Bernoulli(c), bernoulli[i]), members), 7)
    r = partition_smc(Xoshiro(21), BERNOULLI(; alpha = 1.5, a = 2.0, b = 1.0),
        (; y = bernoulli); particles = 4000)
    @test r.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(r, 7) .- e.PK) < 0.04

    # The trials are per observation: each prefix of the observations takes
    # the same prefix of `N`.
    N = [5, 3, 8, 5, 6, 4, 7]
    successes = [4, 3, 1, 4, 1, 0, 6]
    e = exact(z -> ewens(1.0, z), members -> quadrature(unit, c -> logpdf(Beta(1, 1), c),
        (c, i) -> logpdf(Binomial(N[i], c), successes[i]), members), 7)
    r = partition_smc(Xoshiro(22), BINOMIAL(; alpha = 1.0, a = 1.0, b = 1.0, N),
        (; y = successes); particles = 4000)
    @test r.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(r, 7) .- e.PK) < 0.04
    @test weighted(r, z -> together(z, 1, 7)) ≈ expectation(e, z -> together(z, 1, 7)) atol = 0.04

    counts = [0, 1, 7, 9, 2, 8, 0]
    positive = range(0.5e-3, 40 - 0.5e-3; length = 40000)
    e = exact(z -> ewens(1.0, z), members -> quadrature(positive, c -> logpdf(Gamma(2, 2), c),
        (c, i) -> logpdf(Poisson(c), counts[i]), members), 7)
    r = partition_smc(Xoshiro(23), POISSON(; alpha = 1.0, a = 2.0, theta = 2.0),
        (; y = counts); particles = 4000)
    @test r.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(r, 7) .- e.PK) < 0.04
    # The rates are drawn from their exact Gamma conditional.
    rate(z) = (members = findall(==(z[3]), z);
        (2 + sum(counts[members])) / (1 / 2 + length(members)))
    @test sum(r.weights .* [p.lambda[z[3]] for (p, z) in zip(r.parameters, r.partitions)]) ≈
        expectation(e, rate) atol = 0.2
end

const NIG = @rkppl begin
    z ~ ChineseRestaurantProcess(alpha, length(y))
    s2[1:nclusters(z)] .~ InverseGamma(a0, b0)
    mu[1:nclusters(z)] .~ Normal.(m0, sqrt.(s2 ./ kappa0))
    y .~ Normal.(mu[z], sqrt.(s2[z]))
end
const NIG_SHARED = @rkppl begin
    alpha ~ Gamma(2, 1)
    z ~ ChineseRestaurantProcess(alpha, length(y))
    s2[1:nclusters(z)] .~ InverseGamma(a0, b0)
    mu[1:nclusters(z)] .~ Normal.(m0, sqrt.(s2 ./ kappa0))
    y .~ Normal.(mu[z], sqrt.(s2[z]))
end

function nig_marginal(y, m0, kappa0, a0, b0)
    return function (members)
        m = length(members)
        d = y[members] .- m0
        kn = kappa0 + m
        an = a0 + m / 2
        bn = b0 + (sum(abs2, d) - abs2(sum(d)) / kn) / 2
        return loggamma(an) - loggamma(a0) + a0 * log(b0) - an * log(bn) +
            log(kappa0 / kn) / 2 - m * log(2π) / 2
    end
end

_expr_nodes(x) = 1
_expr_nodes(x::Expr) = 1 + sum(_expr_nodes, x.args; init = 0)

@testset "Normal–inverse-gamma clusters (conjugate mean and variance)" begin
    y_nig = [-3.1, -2.9, -3.0, 2.5, 4.1, 1.2]
    m0, kappa0, a0, b0 = 0.0, 0.5, 2.5, 1.5
    marginal = nig_marginal(y_nig, m0, kappa0, a0, b0)
    # Cross-check the closed-form cluster marginal against 2D midpoint quadrature
    # on a two-point cluster before enumerating all partitions.
    mus = range(-12, 12; length = 301)
    log_s2s = range(log(1e-3), log(200.0); length = 301)
    q_pair = logsumexp([logpdf(InverseGamma(a0, b0), exp(ls)) + ls +
        logpdf(Normal(m0, sqrt(exp(ls) / kappa0)), m) +
        logpdf(Normal(m, sqrt(exp(ls))), y_nig[1]) +
        logpdf(Normal(m, sqrt(exp(ls))), y_nig[4]) for m in mus, ls in log_s2s]) +
        log(step(mus)) + log(step(log_s2s))
    @test marginal([1, 4]) ≈ q_pair atol = 1e-3

    e = exact(z -> ewens(1.0, z), marginal, 6)
    binding = NIG(; alpha = 1.0, m0, kappa0, a0, b0)
    # Conjugate: needs no gradient backend.
    r = partition_smc(Xoshiro(51), binding, (; y = y_nig); particles = 4000)
    @test r.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(r, 6) .- e.PK) < 0.04
    @test weighted(r, z -> together(z, 1, 2)) ≈ expectation(e, z -> together(z, 1, 2)) atol = 0.04
    @test weighted(r, z -> together(z, 1, 4)) ≈ expectation(e, z -> together(z, 1, 4)) atol = 0.04
    @test all(((p, z),) -> Set(keys(p)) == Set((:mu, :s2)) &&
        length(p.mu) == length(p.s2) == nclusters(z) && all(>(0), p.s2),
        zip(r.parameters, r.partitions))
    function cond_mu1(z)
        members = findall(==(z[1]), z)
        return (kappa0 * m0 + sum(y_nig[members])) / (kappa0 + length(members))
    end
    function cond_s21(z)
        members = findall(==(z[1]), z)
        d = y_nig[members] .- m0
        kn = kappa0 + length(members)
        an = a0 + length(members) / 2
        bn = b0 + (sum(abs2, d) - abs2(sum(d)) / kn) / 2
        return bn / (an - 1)
    end
    @test sum(r.weights .* [p.mu[z[1]] for (p, z) in zip(r.parameters, r.partitions)]) ≈
        expectation(e, cond_mu1) atol = 0.12
    @test sum(r.weights .* [p.s2[z[1]] for (p, z) in zip(r.parameters, r.partitions)]) ≈
        expectation(e, cond_s21) atol = 0.15

    g = partition_gibbs(Xoshiro(52), binding, (; y = y_nig); sweeps = 3000, warmup = 300,
        particles = 16)
    @test maximum(abs, cluster_counts(g, 6) .- e.PK) < 0.04
    @test mean(together(z, 1, 2) for z in g.partitions) ≈
        expectation(e, z -> together(z, 1, 2)) atol = 0.04
    @test mean(p.mu[z[1]] for (p, z) in zip(g.parameters, g.partitions)) ≈
        expectation(e, cond_mu1) atol = 0.12
    @test mean(p.s2[z[1]] for (p, z) in zip(g.parameters, g.partitions)) ≈
        expectation(e, cond_s21) atol = 0.15

    # Shared concentration moved by NUTS alongside the NIG cluster arrays.
    grid = range(1e-4, 40; length = 20001)
    prior = logpdf.(Gamma(2, 1), grid)
    alpha_weights(z) = prior .+ ewens.(grid, Ref(z))
    e_shared = exact(z -> logsumexp(alpha_weights(z)) + log(step(grid)), marginal, 6)
    alpha_mean(z) = (w = alpha_weights(z); sum(exp.(w .- logsumexp(w)) .* grid))
    gs = partition_gibbs(Xoshiro(53), NIG_SHARED(; m0, kappa0, a0, b0), (; y = y_nig);
        sweeps = 2000, warmup = 200, particles = 16, backend = BACKEND)
    @test maximum(abs, cluster_counts(gs, 6) .- e_shared.PK) < 0.05
    @test mean(p.alpha for p in gs.parameters) ≈ expectation(e_shared, alpha_mean) atol = 0.2

    # Runtime extents: more observations and clusters do not grow generated code.
    sizes = map(((6, 2), (24, 7))) do (n, K)
        y = [3 * sin(1.1i) for i in 1:n]
        z = [min(i, K) for i in 1:n]
        plan = NIG_SHARED(; m0, kappa0, a0, b0) | (; y, z)
        _expr_nodes(code_expr(prepare_query(build_kernel(plan), plan, :sampler)))
    end
    @test allequal(sizes)
end

const DIRICHLET_ROWS = @rkppl begin
    z ~ ChineseRestaurantProcess(alpha, length(y))
    eachrow(P[1:nclusters(z), 1:length(a)]) .~ Dirichlet(a)
    @plate for i in eachindex(y)
        y[i] ~ Categorical(P[z[i], :])
    end
end
const DIRICHLET_COLS = @rkppl begin
    z ~ ChineseRestaurantProcess(alpha, length(y))
    eachcol(P[1:length(a), 1:nclusters(z)]) .~ Dirichlet(a)
    @plate for i in eachindex(y)
        y[i] ~ Categorical(P[:, z[i]])
    end
end
const DIRICHLET_SHARED = @rkppl begin
    alpha ~ Gamma(2, 1)
    z ~ ChineseRestaurantProcess(alpha, length(y))
    eachrow(P[1:nclusters(z), 1:length(a)]) .~ Dirichlet(a)
    @plate for i in eachindex(y)
        y[i] ~ Categorical(P[z[i], :])
    end
end

function dirichlet_categorical_marginal(y, a)
    A0 = sum(a)
    return function (members)
        m = length(members)
        counts = [count(==(ell), y[members]) for ell in eachindex(a)]
        return loggamma(A0) - loggamma(A0 + m) +
            sum(loggamma(a[ell] + counts[ell]) - loggamma(a[ell]) for ell in eachindex(a))
    end
end

@testset "Dirichlet–Categorical clusters (conjugate simplex rows and columns)" begin
    y_cat = [1, 1, 1, 4, 4, 2]
    a = [0.6, 0.8, 0.5, 0.7]
    marginal = dirichlet_categorical_marginal(y_cat, a)
    e = exact(z -> ewens(1.0, z), marginal, 6)
    function cond_p11(z)
        members = findall(==(z[1]), z)
        return (a[1] + count(==(1), y_cat[members])) / (sum(a) + length(members))
    end

    # Both row-oriented and column-oriented simplex matrices integrate out
    # without a gradient backend.
    r_rows = partition_smc(Xoshiro(61), DIRICHLET_ROWS(; alpha = 1.0, a), (; y = y_cat);
        particles = 4000)
    @test r_rows.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(r_rows, 6) .- e.PK) < 0.04
    @test weighted(r_rows, z -> together(z, 1, 2)) ≈
        expectation(e, z -> together(z, 1, 2)) atol = 0.04
    @test weighted(r_rows, z -> together(z, 1, 4)) ≈
        expectation(e, z -> together(z, 1, 4)) atol = 0.04
    @test all(((p, z),) -> size(p.P) == (nclusters(z), 4) &&
        all(k -> sum(p.P[k, :]) ≈ 1 && all(>(0), p.P[k, :]), 1:nclusters(z)),
        zip(r_rows.parameters, r_rows.partitions))
    @test sum(r_rows.weights .* [p.P[z[1], 1] for (p, z) in zip(r_rows.parameters, r_rows.partitions)]) ≈
        expectation(e, cond_p11) atol = 0.04

    r_cols = partition_smc(Xoshiro(62), DIRICHLET_COLS(; alpha = 1.0, a), (; y = y_cat);
        particles = 4000)
    @test r_cols.logevidence ≈ e.logZ atol = 0.1
    @test maximum(abs, cluster_counts(r_cols, 6) .- e.PK) < 0.04
    @test all(((p, z),) -> size(p.P) == (4, nclusters(z)) &&
        all(k -> sum(p.P[:, k]) ≈ 1 && all(>(0), p.P[:, k]), 1:nclusters(z)),
        zip(r_cols.parameters, r_cols.partitions))
    @test sum(r_cols.weights .* [p.P[1, z[1]] for (p, z) in zip(r_cols.parameters, r_cols.partitions)]) ≈
        expectation(e, cond_p11) atol = 0.04

    g_rows = partition_gibbs(Xoshiro(63), DIRICHLET_ROWS(; alpha = 1.0, a), (; y = y_cat);
        sweeps = 3000, warmup = 300, particles = 16)
    @test maximum(abs, cluster_counts(g_rows, 6) .- e.PK) < 0.04
    @test mean(together(z, 1, 2) for z in g_rows.partitions) ≈
        expectation(e, z -> together(z, 1, 2)) atol = 0.04
    @test mean(p.P[z[1], 1] for (p, z) in zip(g_rows.parameters, g_rows.partitions)) ≈
        expectation(e, cond_p11) atol = 0.04

    # Shared concentration moved by NUTS over simplex-matrix clusters.
    grid = range(1e-4, 40; length = 20001)
    prior = logpdf.(Gamma(2, 1), grid)
    alpha_weights(z) = prior .+ ewens.(grid, Ref(z))
    e_shared = exact(z -> logsumexp(alpha_weights(z)) + log(step(grid)), marginal, 6)
    alpha_mean(z) = (w = alpha_weights(z); sum(exp.(w .- logsumexp(w)) .* grid))
    gs = partition_gibbs(Xoshiro(64), DIRICHLET_SHARED(; a), (; y = y_cat);
        sweeps = 2000, warmup = 200, particles = 16, backend = BACKEND)
    @test maximum(abs, cluster_counts(gs, 6) .- e_shared.PK) < 0.05
    @test mean(p.alpha for p in gs.parameters) ≈ expectation(e_shared, alpha_mean) atol = 0.2

    # Runtime extents: observation count, cluster count and category count
    # stay runtime sizes.
    sizes = map(((6, 2, 3), (20, 6, 7))) do (n, K, L)
        y = [mod1(i, L) for i in 1:n]
        z = [min(i, K) for i in 1:n]
        plan = DIRICHLET_SHARED(; a = fill(0.7, L)) | (; y, z)
        _expr_nodes(code_expr(prepare_query(build_kernel(plan), plan, :sampler)))
    end
    @test allequal(sizes)
end

@testset "Particle Gibbs updates early labels in a long partition" begin
    # Zero trials give every partition likelihood one. The second observation
    # joins the first with probability 1 / (1 + alpha), even after 118 more
    # observations. Excessive resampling can freeze this pair at its initial value.
    n = 120
    binding = BINOMIAL(; alpha = 1.0, a = 1.0, b = 1.0, N = zeros(Int, n))
    g = partition_gibbs(Xoshiro(32), binding, (; y = zeros(Int, n));
        particles = 8, warmup = 20, sweeps = 512, init = (; partition = ones(Int, n)))
    @test mean(together(z, 1, 2) for z in g.partitions) ≈ 0.5 atol = 0.12
end

# Collapsed Gibbs (Neal 2000, algorithm 3) for Normal means with known scale:
# the cluster count of each retained sweep.
function collapsed_gibbs(rng, y, alpha, s0, s; sweeps, burnin)
    n = length(y)
    predictive(c, t) = (precision = 1 / s0^2 + c / s^2;
        Normal(t / s^2 / precision, sqrt(1 / precision + s^2)))
    z, counts, totals = ones(Int, n), [n; zeros(Int, n - 1)], [sum(y); zeros(n - 1)]
    K, occupied, logw = 1, Int[], zeros(n + 1)
    for sweep in 1:(sweeps + burnin)
        for i in 1:n
            k = z[i]
            counts[k] -= 1
            totals[k] -= y[i]
            if counts[k] == 0
                counts[k], totals[k] = counts[K], totals[K]
                z[z .== K] .= k
                counts[K], totals[K] = 0, 0.0
                K -= 1
            end
            for j in 1:K
                logw[j] = log(counts[j]) + logpdf(predictive(counts[j], totals[j]), y[i])
            end
            logw[K + 1] = log(alpha) + logpdf(predictive(0, 0.0), y[i])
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

@testset "thirty observations against collapsed Gibbs" begin
    rng = Xoshiro(2026)
    labels = rand(rng, Categorical([0.4, 0.25, 0.35]), 30)
    y = [-3.0, 0.5, 4.0][labels] .+ randn(rng, 30)
    occupied = collapsed_gibbs(rng, y, 1.0, 5.0, 1.0; sweeps = 20000, burnin = 1000)
    reference = [mean(occupied .== k) for k in 1:8]
    binding = NORMAL(; alpha = 1.0, m0 = 0.0, s0 = 5.0, s = 1.0)
    # The reference has Monte Carlo error of its own.
    r = partition_smc(Xoshiro(30), binding, (; y); particles = 2000)
    @test maximum(abs, cluster_counts(r, 8) .- reference) < 0.06
    g = partition_gibbs(Xoshiro(31), binding, (; y); sweeps = 2000, warmup = 100,
        particles = 16, init = (; partition = ones(Int, 30)))
    @test maximum(abs, cluster_counts(g, 8) .- reference) < 0.06
end

@testset "refusals" begin
    # Moving parameters differentiates the model's density, and which gradient
    # backend does that is the caller's choice, as for `prepare_sampler`.
    @test_throws "backend" partition_smc(Xoshiro(1), LAPLACE(; alpha = 1.0, s0 = 3.0, s = 1.0),
        (; y = FIVE))
    @test_throws "backend" partition_gibbs(Xoshiro(1), SHARED(; s0 = 3.0, s = 1.0), (; y = SIX))
    # Each observation is one label's: the samplers add them one at a time.
    @test_throws DimensionMismatch partition_smc(Xoshiro(1),
        NORMAL(; alpha = 1.0, m0 = 0.0, s0 = 5.0, s = 1.0), (; y = SIX, w = SIX[1:3]))
    # Without a partition there is nothing to sample sequentially.
    plain = @rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
    end
    @test_throws "declares none" partition_smc(Xoshiro(1), plain(), (; y = SIX))
    # Shared parameters are drawn before any observation is assigned, so their
    # laws cannot read the partition.
    reads_partition = @rkppl begin
        z ~ ChineseRestaurantProcess(1.0, length(y))
        tau ~ Gamma(nclusters(z), 1)
        mu[1:nclusters(z)] .~ Normal(0, tau)
        y .~ Normal.(mu[z], 1)
    end
    @test_throws "parameter `tau` reads the partition" partition_smc(Xoshiro(1),
        reads_partition(), (; y = SIX); backend = BACKEND)
    # Observation `p`'s weight given a particle reads only its own cluster's
    # parameters; a definition across clusters couples them.
    couples_clusters = @rkppl begin
        z ~ ChineseRestaurantProcess(1.0, length(y))
        mu[1:nclusters(z)] .~ Normal(0, 3)
        center = sum(mu)
        y .~ Normal.(mu[z] .- center, 1)
    end
    @test_throws "definition `center` reads a cluster array" partition_smc(Xoshiro(1),
        couples_clusters(), (; y = SIX); backend = BACKEND)
end

end
