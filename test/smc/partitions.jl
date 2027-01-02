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

# ── Laws that read the partition beside their cluster's parameters ─────────

const EXT = Base.get_extension(ReactiveKernelsPPL, :ReactiveKernelsPPLSMCExt)
const NONE = (;)

problem_for(model, y; proposal = :sequential, backend = nothing, moves = 0, candidates = 3) =
    EXT._partition_problem(model, (; y); proposal, candidates, moves, stepsize = 0.25,
        max_tree_depth = 8, backend)

# The log weight the sampler gives the partition `z`, one observation after
# another: the prior and predictive of each label's option at its step. Each
# reference weight is the total of the options the particle had at that step.
function sequential_weight(problem, z, theta = NONE)
    particle = EXT._set_shared!(EXT._CRPParticle(), problem, theta)
    scratch = EXT._CRPScratch()
    total = 0.0
    for p in eachindex(z)
        logw = copy(EXT._options!(scratch.logw, scratch, problem, particle, Xoshiro(1), p))
        total += logw[z[p]]
        K = length(particle.counts)
        if z[p] == K + 1
            push!(particle.counts, 0)
            append!(particle.stats, zeros(problem.nstats))
        end
        particle.counts[z[p]] += 1
        EXT._add_observation!(particle, problem, z[p], p, 1)
        push!(particle.z, z[p])
        particle.p = p
        @test EXT._reference_logweight(problem, particle, p, scratch) ≈ logsumexp(logw)
    end
    return total
end
joint_weight(problem, z, theta = NONE) = EXT._weigh_partition!(
    EXT._set_shared!(EXT._CRPParticle(), problem, theta), problem, Xoshiro(1), z).logweight

# log p(y | z) with Normal(0, s0) means integrated out and scale `s[i]` at row i.
normal_given(y, s0, z, s) = logpdf(MvNormal(zeros(length(y)),
    [s0^2 * (z[i] == z[j]) + s[i]^2 * (i == j) for i in eachindex(y), j in eachindex(y)]), y)
enumerate_partitions(loglik, alpha, n) = (zs = partitions(n);
    lp = [ewens(alpha, z) + loglik(z) for z in zs]; logZ = logsumexp(lp);
    (; zs, w = exp.(lp .- logZ), logZ))
splits(r::NamedTuple) = haskey(r, :weights) ? weighted(r, z -> maximum(z) == 2) :
    mean(maximum(z) == 2 for z in r.partitions)

module Qualified
    using ReactiveKernelsPPL, Distributions
    const RK = ReactiveKernelsPPL
    const LABELED = @rkppl begin
        z ~ ReactiveKernelsPPL.ChineseRestaurantProcess(1.0, length(y))
        mu[1:nclusters(z)] .~ Normal(0, 1)
        y .~ Normal.(mu[z], sd[z])
    end
    const ALIASED = @rkppl begin
        z ~ RK.ChineseRestaurantProcess(1.0, length(y))
        mu[1:nclusters(z)] .~ Normal(0, 1)
        y .~ Normal.(mu[z], sd[z])
    end
end

const LABELED = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    y .~ Normal.(mu[z], sd[z])
end
const LABELED_PLATE = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    @plate for i in eachindex(y)
        y[i] ~ Normal(mu[z[i]], sd[z[i]])
    end
end
const LABELED_ROWS = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    y .~ Normal.(mu[z], sd[z] .* w)
end
const LABELED_POSITIONS = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    @plate for i in eachindex(y)
        y[i] ~ Normal(mu[z[i]], sd[position[z[i]]])
    end
end
const COUNT_CUBED = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    y .~ Normal.(mu[z], 1.0 * nclusters(z)^3)
end
const COUNT_DEFINITION = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    K = nclusters(z)
    mu[1:K] .~ Normal(0, 1)
    scale = sqrt(K)
    @plate for i in eachindex(y)
        y[i] ~ Normal(mu[z[i]], scale)
    end
end
const COUNT_LABELED = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    y .~ Normal.(mu[z], sd[z] .* nclusters(z))
end
const COUNT_ROWS = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    y .~ Normal.(mu[z], w .* nclusters(z))
end
const LABEL_SUM = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    y .~ Normal.(mu[z], 0.25 * sum(z))
end

const READ_Y = [0.3, -1.1, 2.0, 0.4, -0.7]
const READ_SD = [1.0, 2.5, 0.5, 3.0, 1.7]
const READ_W = [0.5, 1.0, 2.0, 1.5, 0.8]

@testset "every partition's weight is its exact density" begin
    sd, w, position = READ_SD, READ_W, [3, 1, 5, 2, 4]
    for (name, model, scale, sequential) in (
            (:labeled, LABELED(; sd), z -> sd[z], true),
            (:plate, LABELED_PLATE(; sd), z -> sd[z], true),
            (:rows, LABELED_ROWS(; sd, w), z -> sd[z] .* w, true),
            (:positions, LABELED_POSITIONS(; sd, position), z -> sd[position[z]], true),
            (:count, COUNT_CUBED(), z -> fill(maximum(z)^3, 5), true),
            (:count_definition, COUNT_DEFINITION(), z -> fill(sqrt(maximum(z)), 5), true),
            (:count_labeled, COUNT_LABELED(; sd), z -> sd[z] .* maximum(z), true),
            (:count_rows, COUNT_ROWS(; w), z -> w .* maximum(z), false),
            (:label_sum, LABEL_SUM(), z -> fill(0.25 * sum(z), 5), false))
        @testset "$name" begin
            exact_weight(z) = normal_given(READ_Y, 1.0, z, scale(z))
            joint = problem_for(model, READ_Y; proposal = :joint)
            @test joint.pairs !== nothing
            @test all(z -> joint_weight(joint, z) ≈ exact_weight(z), partitions(5))
            sequential || continue
            problem = problem_for(model, READ_Y)
            @test all(z -> sequential_weight(problem, z) ≈ ewens(1.0, z) + exact_weight(z),
                partitions(5))
        end
    end
end

const LABELED_TRIALS = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    p[1:nclusters(z)] .~ Beta(a, b)
    @plate for i in eachindex(y)
        y[i] ~ Binomial(N[z[i]], p[z[i]])
    end
end

@testset "trials read by label" begin
    y, N, (a, b) = [3, 1, 0, 2], [4, 6, 3, 5], (1.5, 2.0)
    logbeta(a, b) = loggamma(a) + loggamma(b) - loggamma(a + b)
    marginal(z) = sum(1:maximum(z)) do k
        members = findall(==(k), z)
        hits = sum(y[members])
        sum(i -> log(binomial(N[k], y[i])), members) - logbeta(a, b) +
            logbeta(a + hits, b + N[k] * length(members) - hits)
    end
    model = LABELED_TRIALS(; a, b, N)
    sequential, joint = problem_for(model, y), problem_for(model, y; proposal = :joint)
    for z in partitions(4)
        # Three trials of the third cluster cannot give more successes.
        expected = all(i -> y[i] <= N[z[i]], eachindex(y)) ? marginal(z) : -Inf
        @test sequential_weight(sequential, z) ≈ ewens(1.0, z) + expected
        @test joint_weight(joint, z) ≈ expected
    end
end

const LABELED_CAUCHY = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Cauchy(0, 1)
    y .~ Normal.(mu[z], sd[z])
end
const CENTERED = @rkppl begin
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    center = sum(mu)
    y .~ Normal.(mu[z] .- center, 1.0)
end

@testset "carried clusters are scored at their own label" begin
    problem = problem_for(LABELED_CAUCHY(; sd = READ_SD), READ_Y)
    @test problem.pairs === nothing && problem.labeled
    for k in 1:5
        terms = EXT._cluster_terms(problem, NONE, (; mu = 0.7), k)
        # Label k first occurs at row k or later.
        @test terms[k:5] ≈ logpdf.(Normal(0.7, READ_SD[k]), READ_Y[k:5])
    end
    # Without another read of the label one binding serves every cluster.
    plain = problem_for(LAPLACE(; alpha = 1.0, s0 = 3.0, s = 1.0), FIVE)
    EXT._cluster_terms(plain, NONE, (; mu = 0.1), 3)
    @test !plain.labeled && collect(keys(plain.queries)) == [ones(Int, 5)]
end

# Two observations at zero, as in the report: joined or split.
@testset "reported models: both samplers against integration" begin
    y, sd = [0.0, 0.0], [1.0, 100.0]
    grid = range(-400, 400; length = 400001)
    cauchy(ks) = logsumexp([logpdf(Cauchy(0, 1), m) + sum(k -> logpdf(Normal(m, sd[k]), 0.0), ks)
        for m in grid]) + log(step(grid))
    conjugate(scale) = enumerate_partitions(z -> normal_given(y, 1.0, z, scale(z)), 1.0, 2)
    for (name, model, e, known) in (
            (:labeled, LABELED(; sd), conjugate(z -> sd[z]), (-3.068158, 0.012099)),
            (:plate, LABELED_PLATE(; sd), conjugate(z -> sd[z]), (-3.068158, 0.012099)),
            (:qualified, Qualified.LABELED(; sd), conjugate(z -> sd[z]), (-3.068158, 0.012099)),
            (:aliased, Qualified.ALIASED(; sd), conjugate(z -> sd[z]), (-3.068158, 0.012099)),
            (:count, COUNT_CUBED(), conjugate(z -> fill(maximum(z)^3, 2)), (-3.054032, 0.025955)),
            (:cauchy, LABELED_CAUCHY(; sd), enumerate_partitions(z -> z == [1, 1] ?
                cauchy([1, 1]) : cauchy([1]) + cauchy([2]), 1.0, 2), (-3.368565, 0.011993)))
        @testset "$name, $proposal" for proposal in (:sequential, :joint)
            split = e.w[findfirst(==([1, 2]), e.zs)]
            @test e.logZ ≈ known[1] atol = 1e-3
            @test split ≈ known[2] atol = 1e-4
            r = partition_smc(Xoshiro(1), model, (; y); proposal, particles = 4000, moves = 0)
            @test r.logevidence ≈ e.logZ atol = 0.08
            @test splits(r) ≈ split atol = 0.01
            g = partition_gibbs(Xoshiro(2), model, (; y); proposal, sweeps = 3000, warmup = 0,
                particles = 8, moves = 0)
            @test splits(g) ≈ split atol = 0.01
        end
    end
end

@testset "a law that combines the clusters needs complete partitions" begin
    # `y` given the partition is Normal with mean zero: the means enter as
    # A * mu, with the sum of all of them taken off every row.
    y = [0.6, -0.9, 1.4]
    function given(z)
        A = [(z[i] == k) - 1.0 for i in 1:3, k in 1:maximum(z)]
        return logpdf(MvNormal(zeros(3), A * A' + I(3)), y)
    end
    e = enumerate_partitions(given, 1.0, 3)
    r = partition_smc(Xoshiro(3), CENTERED(), (; y); proposal = :joint, particles = 4000)
    @test r.logevidence ≈ e.logZ atol = 0.08
    @test maximum(abs, [weighted(r, ==(z)) for z in e.zs] .- e.w) < 0.04
    @test length(r.ess) == 1 && isempty(r.resampled) && sum(r.weights) ≈ 1
    g = partition_gibbs(Xoshiro(4), CENTERED(), (; y); proposal = :joint, sweeps = 3000,
        warmup = 200, particles = 8, backend = BACKEND)
    @test maximum(abs, [mean(==(z), g.partitions) for z in e.zs] .- e.w) < 0.04
    @test all(((p, z),) -> length(p.mu) == nclusters(z), zip(g.parameters, g.partitions))
end

const SHARED_SCALE = @rkppl begin
    tau ~ Gamma(3, 0.5)
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    y .~ Normal.(mu[z], tau .* sd[z])
end
const SHARED_COUNT = @rkppl begin
    tau ~ Gamma(3, 0.5)
    z ~ ChineseRestaurantProcess(1.0, length(y))
    mu[1:nclusters(z)] .~ Normal(0, 1)
    y .~ Normal.(mu[z], tau * sqrt(nclusters(z)))
end

@testset "moves and weights share one density" begin
    sd = READ_SD
    taus = range(0.005, 12; length = 2400)
    for (name, model, scale) in (
            (:labeled, SHARED_SCALE(; sd), z -> sd[z]),
            (:count, SHARED_COUNT(), z -> fill(sqrt(maximum(z)), 5)))
        @testset "$name" begin
            e = enumerate_partitions(1.0, 5) do z
                logsumexp([logpdf(Gamma(3, 0.5), t) + normal_given(READ_Y, 1.0, z, t .* scale(z))
                    for t in taus]) + log(step(taus))
            end
            PK(f) = [f(z -> maximum(z) == k) for k in 1:5]
            # Resampling at every step runs the moves on every prefix.
            r = partition_smc(Xoshiro(5), model, (; y = READ_Y); particles = 2000, moves = 2,
                ess_threshold = 1.0, backend = BACKEND)
            @test all(r.resampled)
            @test r.logevidence ≈ e.logZ atol = 0.1
            @test maximum(abs, PK(f -> weighted(r, f)) .- PK(f -> sum(e.w .* f.(e.zs)))) < 0.05
            for proposal in (:sequential, :joint)
                g = partition_gibbs(Xoshiro(6), model, (; y = READ_Y); proposal, sweeps = 3000,
                    warmup = 300, particles = 16, backend = BACKEND)
                @test maximum(abs, PK(f -> mean(f, g.partitions)) .-
                    PK(f -> sum(e.w .* f.(e.zs)))) < 0.05
            end
        end
    end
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
    # A later label would change the density of earlier observations.
    for sampler in (partition_smc, partition_gibbs)
        @test_throws "reads `sum(z)`" sampler(Xoshiro(1), LABEL_SUM(), (; y = READ_Y))
        @test_throws "proposal = :joint" sampler(Xoshiro(1), COUNT_ROWS(; w = READ_W), (; y = READ_Y))
        @test_throws "proposal is `:sequential` or `:joint`" sampler(Xoshiro(1), LABEL_SUM(),
            (; y = READ_Y); proposal = :prior)
    end
    # Clusters are drawn one at a time, so none's law reads the others.
    pooled = @rkppl begin
        z ~ ChineseRestaurantProcess(1.0, length(y))
        tau[1:nclusters(z)] .~ Gamma(2, 1)
        mu[1:nclusters(z)] .~ Normal(0, sum(tau))
        y .~ Normal.(mu[z], 1)
    end
    for proposal in (:sequential, :joint)
        @test_throws "reads other clusters in `sum(tau)`" partition_smc(Xoshiro(1), pooled(),
            (; y = SIX); proposal, backend = BACKEND)
    end
    # Data read by label needs an entry for every cluster that opens.
    @test_throws "up to 5 clusters" partition_smc(Xoshiro(1), LABELED(; sd = [1.0, 2.0]),
        (; y = [-40.0, 0.0, 40.0, 80.0, 120.0]))
end

end
