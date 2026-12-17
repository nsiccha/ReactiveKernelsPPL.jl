module IntegerSharedMarginalTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme
using DifferentiationInterface: AutoEnzyme
using Random: Xoshiro
using LogExpFunctions: logsumexp
const PPL = ReactiveKernelsPPL
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

function _fd_grad(f, u; h = 1e-6)
    return [(e = zeros(length(u)); e[j] = h; (f(u .+ e) - f(u .- e)) / 2h) for j in eachindex(u)]
end

# Independent brute-force marginalization over all joint states of `z`.
# `prior_z(z)` returns log p(z) + log p(other latents | z);
# `lik_cells(z)` returns a NamedTuple of arrays matching `:pointwise`.
function _brute_force_ref(z_ranges, log_other_prior, log_jac, prior_z, lik_cells)
    z_dims = size(z_ranges)
    states = collect(Iterators.product(z_ranges...))
    ns = length(states)
    priors = Vector{Float64}(undef, ns)
    liks = Vector{Float64}(undef, ns)
    pws = Vector{Any}(undef, ns)
    for (i, st) in enumerate(states)
        z = reshape(collect(Int, st), z_dims)
        priors[i] = log_other_prior + prior_z(z)
        pw = lik_cells(z)
        pws[i] = pw
        liks[i] = isempty(pw) ? 0.0 : sum(sum(getproperty(pw, nm)) for nm in keys(pw))
    end
    prior = logsumexp(priors)
    joint_nojac = logsumexp(priors .+ liks)
    likelihood = prior == -Inf ? -Inf : joint_nojac - prior
    sampler = joint_nojac + log_jac

    vals = sort(unique(vcat(collect.(vec(z_ranges))...)))
    probs = zeros(Float64, z_dims..., length(vals))
    w = exp.((priors .+ liks) .- joint_nojac)
    for (i, st) in enumerate(states)
        z = reshape(collect(Int, st), z_dims)
        for I in CartesianIndices(z_dims)
            probs[I, findfirst(==(z[I]), vals)] += w[i]
        end
    end

    running = copy(priors)
    prev = logsumexp(running)
    pwnames = keys(pws[1])
    pointwise = NamedTuple{pwnames}(map(pwnames) do nm
        res = similar(getproperty(pws[1], nm), Float64)
        for c in eachindex(res)
            for i in 1:ns
                running[i] += getproperty(pws[i], nm)[c]
            end
            mass = logsumexp(running)
            res[c] = prev == -Inf ? -Inf : mass - prev
            prev = mass
        end
        res
    end)
    return (; sampler, prior, likelihood, values = vals, probabilities = probs, pointwise)
end

function _check_shared(binding, obs, z_ranges, u, ref_fn; check_ad::Bool = true)
    plan = marginalize(binding, :z) | obs
    built = build_kernel(plan)
    @test built.layout.total == length(u)
    qs = prepare_query(built, plan, :sampler)
    lj = prepare_query(built, plan, :log_jacobian)(u)
    c = constrain(built.layout, u)
    ref = ref_fn(c, lj)
    @test qs(u) ≈ ref.sampler atol = 1e-11 rtol = 1e-11
    @test prepare_query(built, plan, :prior)(u) ≈ ref.prior atol = 1e-11 rtol = 1e-11
    @test prepare_query(built, plan, :likelihood)(u) ≈ ref.likelihood atol = 1e-11 rtol = 1e-11
    pw = prepare_query(built, plan, :pointwise)(u)
    for nm in keys(ref.pointwise)
        @test getproperty(pw, nm) ≈ getproperty(ref.pointwise, nm) atol = 1e-11 rtol = 1e-11
    end
    if !isempty(pw)
        @test sum(sum(getproperty(pw, nm)) for nm in keys(pw)) ≈ ref.likelihood atol = 1e-11 rtol = 1e-11
    end
    lat = prepare_discrete_latents(built, plan)(u).parameters.elements.z
    @test lat.values == ref.values
    @test lat.probabilities ≈ ref.probabilities atol = 1e-11 rtol = 1e-11
    if check_ad && !isempty(u)
        sampler = prepare_sampler(built, plan, u; backend = BACKEND)
        grad = zeros(length(u))
        val, _ = sampler_value_and_gradient!(sampler, grad, u)
        @test val ≈ ref.sampler atol = 1e-11 rtol = 1e-11
        @test grad ≈ _fd_grad(qs, u) atol = 1e-5 rtol = 1e-5
    end
    return built, plan
end

const Ym = [0.1 -0.2 0.3; 1.1 0.8 1.2; -0.4 0.2 0.0]
const Yv = [0.2, 0.9, 1.3, 0.7]
const G_IDX = [1, 1, 2, 2, 1, 3]
const Yg = [-1.1, -0.8, 0.2, 0.4, -0.9, 1.7]

@testset "Pointwise cells retain all axes after the candidate axis" begin
    dims = (2, 3, 4)
    cells = [(reshape(1:24, dims) .+ 100j,) for j in 1:2]
    packed = PPL._integer_pw_stack(cells, (dims,))
    @test size(only(packed)) == (2, dims...)
    for j in eachindex(cells)
        @test selectdim(only(packed), 1, j) == only(cells[j])
    end
    # One shared element with only the second candidate possible.
    scores = reshape([-Inf, 0.0], 2, 1)
    pw = PPL._integer_shared_pointwise(scores, nothing, 1, packed, (1,))
    @test only(pw) == only(cells[2])
    @test size(only(PPL._integer_pw_stack(empty(cells), (dims,)))) == (0, dims...)
end

@testset "Case 1: broadcast matrix rows, columns, Categorical and per-element supports" begin
    rows = @rkppl begin
        p ~ Beta(2.0, 2.0)
        z[axes(y, 1)] .~ Bernoulli(p)
        y .~ Normal.(z, 1.0)
    end
    _check_shared(rows(), (; y = Ym), fill(0:1, 3), [0.3], (c, lj) -> _brute_force_ref(
        fill(0:1, 3), logpdf(Beta(2, 2), c.p), lj,
        z -> sum(logpdf.(Bernoulli(c.p), z)),
        z -> (; y = [logpdf(Normal(z[r], 1.0), Ym[r, k]) for r in 1:3, k in 1:3]));
        check_ad = false)

    cols = @rkppl begin
        p ~ Beta(2.0, 2.0)
        z[1:1, axes(y, 2)] .~ Bernoulli(p)
        y .~ Normal.(z, 1.0)
    end
    _check_shared(cols(), (; y = Ym), fill(0:1, 1, 3), [-0.2], (c, lj) -> _brute_force_ref(
        fill(0:1, 1, 3), logpdf(Beta(2, 2), c.p), lj,
        z -> sum(logpdf.(Bernoulli(c.p), z)),
        z -> (; y = [logpdf(Normal(z[1, k], 1.0), Ym[r, k]) for r in 1:3, k in 1:3]));
        check_ad = false)

    rows_r1 = @rkppl begin
        p ~ Beta(2.0, 2.0)
        z[axes(y, 1), 1:1] .~ Bernoulli(p)
        y .~ Normal.(z, 1.0)
    end
    _check_shared(rows_r1(), (; y = Ym), fill(0:1, 3, 1), [0.1], (c, lj) -> _brute_force_ref(
        fill(0:1, 3, 1), logpdf(Beta(2, 2), c.p), lj,
        z -> sum(logpdf.(Bernoulli(c.p), z)),
        z -> (; y = [logpdf(Normal(z[r, 1], 1.0), Ym[r, k]) for r in 1:3, k in 1:3]));
        check_ad = false)

    rows_cat = @rkppl begin
        w ~ Dirichlet(ones(3))
        mu[1:3] .~ Normal.(0.0, 5.0)
        z[axes(y, 1)] .~ Categorical(w)
        y .~ Normal.(mu[z], 1.0)
    end
    _check_shared(rows_cat(), (; y = Ym), fill(1:3, 3), [0.2, -0.3, -1.0, 0.5, 1.5],
        (c, lj) -> _brute_force_ref(
            fill(1:3, 3), logpdf(Dirichlet(ones(3)), c.w) + sum(logpdf.(Normal(0, 5), c.mu)), lj,
            z -> sum(log(c.w[zi]) for zi in z),
            z -> (; y = [logpdf(Normal(c.mu[z[r]], 1.0), Ym[r, k]) for r in 1:3, k in 1:3]));
        check_ad = false)

    rows_binom = @rkppl begin
        p ~ Beta(2.0, 2.0)
        z[axes(y, 1)] .~ Binomial.(trials, p)
        y .~ Normal.(z, 1.0)
    end
    trials = [1, 3, 2]
    _check_shared(rows_binom(; trials), (; y = Ym), [0:t for t in trials], [0.4],
        (c, lj) -> _brute_force_ref(
            [0:t for t in trials], logpdf(Beta(2, 2), c.p), lj,
            z -> sum(logpdf(Binomial(trials[r], c.p), z[r]) for r in 1:3),
            z -> (; y = [logpdf(Normal(z[r], 1.0), Ym[r, k]) for r in 1:3, k in 1:3])))
end

@testset "Case 2: single-entry array z[1:1] and z[1:J]" begin
    one_z = @rkppl begin
        p ~ Beta(2.0, 2.0)
        z[1:1] .~ Bernoulli(p)
        y .~ Normal.(z, 1.0)
    end
    _check_shared(one_z(), (; y = Yv), fill(0:1, 1), [0.25], (c, lj) -> _brute_force_ref(
        fill(0:1, 1), logpdf(Beta(2, 2), c.p), lj,
        z -> logpdf(Bernoulli(c.p), z[1]),
        z -> (; y = [logpdf(Normal(z[1], 1.0), v) for v in Yv]));
        check_ad = false)

    sized = @rkppl begin
        p ~ Beta(2.0, 2.0)
        z[1:J] .~ Bernoulli(p)
        y .~ Normal.(z, 1.0)
    end
    _check_shared(sized(; J = 1), (; y = Yv), fill(0:1, 1), [-0.4], (c, lj) -> _brute_force_ref(
        fill(0:1, 1), logpdf(Beta(2, 2), c.p), lj,
        z -> logpdf(Bernoulli(c.p), z[1]),
        z -> (; y = [logpdf(Normal(z[1], 1.0), v) for v in Yv])))
    _check_shared(sized(; J = 4), (; y = Yv), fill(0:1, 4), [-0.4], (c, lj) -> _brute_force_ref(
        fill(0:1, 4), logpdf(Beta(2, 2), c.p), lj,
        z -> sum(logpdf.(Bernoulli(c.p), z)),
        z -> (; y = [logpdf(Normal(z[i], 1.0), Yv[i]) for i in 1:4]));
        check_ad = false)
end

@testset "Case 3: data-indexed groups (mu[z[g]], named, loop, levels, matrix, two responses)" begin
    grouped = @rkppl begin
        w ~ Dirichlet(ones(K))
        mu[1:K] .~ Normal.(0.0, 5.0)
        s ~ Exponential(1.0)
        z[1:G] .~ Categorical(w)
        y .~ Normal.(mu[z[g]], s)
    end
    b_grp, _ = _check_shared(grouped(; G = 3, K = 3, g = G_IDX), (; y = Yg),
        fill(1:3, 3), [0.1, -0.2, -1.0, 0.3, 1.4, -0.2],
        (c, lj) -> _brute_force_ref(
            fill(1:3, 3),
            logpdf(Dirichlet(ones(3)), c.w) + sum(logpdf.(Normal(0, 5), c.mu)) + logpdf(Exponential(1.0), c.s), lj,
            z -> sum(log(c.w[zi]) for zi in z),
            z -> (; y = [logpdf(Normal(c.mu[z[G_IDX[i]]], c.s), Yg[i]) for i in eachindex(Yg)])))

    # Unobserved group (group 4 has no observations) keeps its prior distribution.
    g_unobs = [1, 1, 2, 3, 2, 1]
    _check_shared(grouped(; G = 4, K = 2, g = g_unobs), (; y = Yg),
        fill(1:2, 4), [0.3, -1.0, 1.2, -0.1],
        (c, lj) -> _brute_force_ref(
            fill(1:2, 4),
            logpdf(Dirichlet(ones(2)), c.w) + sum(logpdf.(Normal(0, 5), c.mu)) + logpdf(Exponential(1.0), c.s), lj,
            z -> sum(log(c.w[zi]) for zi in z),
            z -> (; y = [logpdf(Normal(c.mu[z[g_unobs[i]]], c.s), Yg[i]) for i in eachindex(Yg)]));
        check_ad = false)

    grouped_named = @rkppl begin
        w ~ Dirichlet(ones(K))
        mu[1:K] .~ Normal.(0.0, 5.0)
        z[1:G] .~ Categorical(w)
        zg = z[g]
        y .~ Normal.(mu[zg], 1.0)
    end
    _check_shared(grouped_named(; G = 3, K = 3, g = G_IDX), (; y = Yg),
        fill(1:3, 3), [0.1, -0.2, -1.0, 0.3, 1.4],
        (c, lj) -> _brute_force_ref(
            fill(1:3, 3), logpdf(Dirichlet(ones(3)), c.w) + sum(logpdf.(Normal(0, 5), c.mu)), lj,
            z -> sum(log(c.w[zi]) for zi in z),
            z -> (; y = [logpdf(Normal(c.mu[z[G_IDX[i]]], 1.0), Yg[i]) for i in eachindex(Yg)]));
        check_ad = false)

    grouped_both = @rkppl begin
        w ~ Dirichlet(ones(K))
        mu[1:K] .~ Normal.(0.0, 5.0)
        sigma[1:K] .~ Exponential.(1.0)
        z[1:G] .~ Categorical(w)
        y .~ Normal.(mu[z[g]], sigma[z[g]])
    end
    _check_shared(grouped_both(; G = 3, K = 2, g = G_IDX), (; y = Yg),
        fill(1:2, 3), [0.2, -0.8, 1.1, -0.3, 0.2],
        (c, lj) -> _brute_force_ref(
            fill(1:2, 3),
            logpdf(Dirichlet(ones(2)), c.w) + sum(logpdf.(Normal(0, 5), c.mu)) + sum(logpdf.(Exponential(1.0), c.sigma)), lj,
            z -> sum(log(c.w[zi]) for zi in z),
            z -> (; y = [logpdf(Normal(c.mu[z[G_IDX[i]]], c.sigma[z[G_IDX[i]]]), Yg[i]) for i in eachindex(Yg)]));
        check_ad = false)

    grouped_loop = @rkppl begin
        w ~ Dirichlet(ones(K))
        mu[1:K] .~ Normal.(0.0, 5.0)
        z[1:G] .~ Categorical(w)
        @plate for i in eachindex(y)
            y[i] ~ Normal(mu[z[g[i]]], 1.0)
        end
    end
    _check_shared(grouped_loop(; G = 3, K = 3, g = G_IDX), (; y = Yg),
        fill(1:3, 3), [0.1, -0.2, -1.0, 0.3, 1.4],
        (c, lj) -> _brute_force_ref(
            fill(1:3, 3), logpdf(Dirichlet(ones(3)), c.w) + sum(logpdf.(Normal(0, 5), c.mu)), lj,
            z -> sum(log(c.w[zi]) for zi in z),
            z -> (; y = [logpdf(Normal(c.mu[z[G_IDX[i]]], 1.0), Yg[i]) for i in eachindex(Yg)]));
        check_ad = false)

    grouped_levels = @rkppl begin
        w ~ Dirichlet(ones(2))
        mu[1:2] .~ Normal.(0.0, 5.0)
        z[levels(grp)] .~ Categorical(w)
        y .~ Normal.(mu[z[grp]], 1.0)
    end
    grp = ["a", "a", "b", "b", "a", "c"]
    _check_shared(grouped_levels(; grp), (; y = Yg),
        fill(1:2, 3), [0.1, -0.8, 1.2],
        (c, lj) -> _brute_force_ref(
            fill(1:2, 3), logpdf(Dirichlet(ones(2)), c.w) + sum(logpdf.(Normal(0, 5), c.mu)), lj,
            z -> sum(log(c.w[zi]) for zi in z),
            z -> (; y = [logpdf(Normal(c.mu[z[G_IDX[i]]], 1.0), Yg[i]) for i in eachindex(Yg)]));
        check_ad = false)

    grouped_mat = @rkppl begin
        w ~ Dirichlet(ones(2))
        mu[1:2] .~ Normal.(0.0, 5.0)
        z[1:2] .~ Categorical(w)
        y .~ Normal.(mu[z[g]], 1.0)
    end
    gm = [1, 2, 1]
    _check_shared(grouped_mat(; g = gm), (; y = Ym),
        fill(1:2, 2), [0.1, -0.7, 1.2],
        (c, lj) -> _brute_force_ref(
            fill(1:2, 2), logpdf(Dirichlet(ones(2)), c.w) + sum(logpdf.(Normal(0, 5), c.mu)), lj,
            z -> sum(log(c.w[zi]) for zi in z),
            z -> (; y = [logpdf(Normal(c.mu[z[gm[r]]], 1.0), Ym[r, k]) for r in 1:3, k in 1:3]));
        check_ad = false)

    two_resp = @rkppl begin
        w ~ Dirichlet(ones(2))
        mu[1:2] .~ Normal.(0.0, 5.0)
        z[1:3] .~ Categorical(w)
        a .~ Normal.(mu[z[g1]], 1.0)
        b .~ Normal.(mu[z[g2]], 1.0)
    end
    g1, g2 = [1, 1, 2, 3], [2, 3, 3, 1]
    av, bv = [-0.8, -0.5, 0.7, 1.2], [0.9, 1.1, 0.8, -0.7]
    _check_shared(two_resp(; g1, g2), (; a = av, b = bv),
        fill(1:2, 3), [0.1, -1.0, 1.0],
        (c, lj) -> _brute_force_ref(
            fill(1:2, 3), logpdf(Dirichlet(ones(2)), c.w) + sum(logpdf.(Normal(0, 5), c.mu)), lj,
            z -> sum(log(c.w[zi]) for zi in z),
            z -> (; a = [logpdf(Normal(c.mu[z[g1[i]]], 1.0), av[i]) for i in eachindex(av)],
                    b = [logpdf(Normal(c.mu[z[g2[i]]], 1.0), bv[i]) for i in eachindex(bv)]));
        check_ad = false)

    # Empty axes, runtime-sized non-unrolling, bounds check, and O(N * V) runtime scaling.
    p_empty_obs = marginalize(grouped(; G = 3, K = 2, g = Int[]), :z) | (; y = Float64[])
    p_empty_all = marginalize(grouped(; G = 0, K = 2, g = Int[]), :z) | (; y = Float64[])
    @test build_kernel(p_empty_obs).program == b_grp.program
    @test build_kernel(p_empty_all).program == b_grp.program
    @test prepare_query(b_grp, p_empty_obs, :likelihood)([0.2, -1.0, 1.0, 0.0]) ≈ 0.0 atol = 1e-12
    @test size(prepare_discrete_latents(b_grp, p_empty_all)([0.2, -1.0, 1.0, 0.0]).parameters.elements.z.probabilities) == (0, 2)
    @test_throws Exception build_kernel(
        marginalize(grouped(; G = 2, K = 2, g = [1, 3]), :z) | (; y = [0.1, 0.2]))
    p_big = marginalize(grouped(; G = 50, K = 4, g = mod1.(1:2000, 50)), :z) | (; y = sin.(1:2000))
    @test build_kernel(p_big).program == b_grp.program
    @test isfinite(prepare_query(b_grp, p_big, :sampler)([0.1, -0.2, 0.3, -1.0, 0.0, 1.0, 2.0, 0.0]))
end

@testset "Case 4: latent-array priors reading z (broadcast, matrix, group, and combined)" begin
    prior_one = @rkppl begin
        p ~ Beta(2.0, 2.0)
        z[1:1] .~ Bernoulli(p)
        t[1:4] .~ Normal.(z, 1.0)
        y .~ Normal.(t, 1.0)
    end
    _check_shared(prior_one(), (; y = Yv), fill(0:1, 1), [0.2, -0.3, 0.4, 1.1, 0.7],
        (c, lj) -> _brute_force_ref(
            fill(0:1, 1), logpdf(Beta(2, 2), c.p), lj,
            z -> logpdf(Bernoulli(c.p), z[1]) + sum(logpdf.(Normal(z[1], 1.0), c.t)),
            z -> (; y = [logpdf(Normal(c.t[i], 1.0), Yv[i]) for i in 1:4]));
        check_ad = false)

    prior_mat = @rkppl begin
        p ~ Beta(2.0, 2.0)
        z[1:3] .~ Bernoulli(p)
        t[1:3, 1:2] .~ Normal.(z, 1.0)
        y .~ Normal.(t, 1.0)
    end
    Ym2 = Ym[:, 1:2]
    _check_shared(prior_mat(), (; y = Ym2), fill(0:1, 3), [0.1, 0.2, -0.4, 0.8, 0.5, -0.1, 1.0],
        (c, lj) -> _brute_force_ref(
            fill(0:1, 3), logpdf(Beta(2, 2), c.p), lj,
            z -> sum(logpdf.(Bernoulli(c.p), z)) + sum(logpdf(Normal(z[r], 1.0), c.t[r, k]) for r in 1:3, k in 1:2),
            z -> (; y = [logpdf(Normal(c.t[r, k], 1.0), Ym2[r, k]) for r in 1:3, k in 1:2]));
        check_ad = false)

    prior_group = @rkppl begin
        w ~ Dirichlet(ones(K))
        mu[1:K] .~ Normal.(0.0, 5.0)
        z[1:G] .~ Categorical(w)
        t[1:6] .~ Normal.(mu[z[g]], 1.0)
        y .~ Normal.(t, 1.0)
    end
    _check_shared(prior_group(; G = 3, K = 2, g = G_IDX), (; y = Yg),
        fill(1:2, 3), [0.2, -0.9, 1.1, -0.5, -0.4, 0.3, 0.2, -0.6, 1.3],
        (c, lj) -> _brute_force_ref(
            fill(1:2, 3), logpdf(Dirichlet(ones(2)), c.w) + sum(logpdf.(Normal(0, 5), c.mu)), lj,
            z -> sum(log(c.w[zi]) for zi in z) + sum(logpdf(Normal(c.mu[z[G_IDX[i]]], 1.0), c.t[i]) for i in 1:6),
            z -> (; y = [logpdf(Normal(c.t[i], 1.0), Yg[i]) for i in 1:6])))

    prior_and_lik = @rkppl begin
        p ~ Beta(2.0, 2.0)
        z[1:3] .~ Bernoulli(p)
        t[1:3, 1:2] .~ Normal.(z, 1.0)
        y .~ Normal.(t .+ z, 1.0)
    end
    _check_shared(prior_and_lik(), (; y = Ym2), fill(0:1, 3), [0.1, 0.2, -0.4, 0.8, 0.5, -0.1, 1.0],
        (c, lj) -> _brute_force_ref(
            fill(0:1, 3), logpdf(Beta(2, 2), c.p), lj,
            z -> sum(logpdf.(Bernoulli(c.p), z)) + sum(logpdf(Normal(z[r], 1.0), c.t[r, k]) for r in 1:3, k in 1:2),
            z -> (; y = [logpdf(Normal(c.t[r, k] + z[r], 1.0), Ym2[r, k]) for r in 1:3, k in 1:2]));
        check_ad = false)
end

@testset "Scalar beside shared array, predictive sharing, empty matrix and coupled refusals" begin
    scalar_and_rows = @rkppl begin
        p ~ Beta(2.0, 2.0)
        a ~ Bernoulli(p)
        z[axes(y, 1)] .~ Bernoulli(0.3)
        y .~ Normal.(a .+ z, 1.0)
    end
    p_sr = marginalize(scalar_and_rows(), :a, :z) | (; y = Ym)
    b_sr = build_kernel(p_sr)
    u_sr = [0.3]
    p_prob = 1 / (1 + exp(-0.3))
    given_a(a) = logpdf(Bernoulli(p_prob), a) + sum(logsumexp([logpdf(Bernoulli(0.3), s) +
        sum(logpdf(Normal(a + s, 1.0), Ym[r, k]) for k in axes(Ym, 2)) for s in 0:1]) for r in axes(Ym, 1))
    @test prepare_query(b_sr, p_sr, :likelihood)(u_sr) ≈ logsumexp(given_a.(0:1)) atol = 1e-11
    sr_grad = zeros(1)
    sampler_value_and_gradient!(prepare_sampler(b_sr, p_sr, u_sr; backend = BACKEND), sr_grad, u_sr)
    @test sr_grad ≈ _fd_grad(prepare_query(b_sr, p_sr, :sampler), u_sr) atol = 1e-5

    # Predictive draws share one drawn element per row / per group (including vectorized cuts).
    rows_pred = @rkppl begin
        z[axes(y, 1)] .~ Bernoulli(0.5)
        y .~ Normal.(z, 0.01)
    end
    p_rp = marginalize(rows_pred(), :z) | (; y = fill(0.5, 20, 4))
    b_rp = build_kernel(p_rp)
    q_rp = prepare_predictive(b_rp, p_rp)
    d_rp = q_rp(Float64[], Xoshiro(7))
    @test all(r -> all(x -> (x > 0.5) == (d_rp.y[r, 1] > 0.5), d_rp.y[r, :]), 1:20)
    @test 0 < count(>(0.5), d_rp.y[:, 1]) < 20
    # Empty matrix axes share the same program and return empty predictions cleanly.
    p_empty = marginalize(rows_pred(), :z) | (; y = zeros(0, 4))
    @test build_kernel(p_empty).program == b_rp.program
    @test prepare_query(b_rp, p_empty, :likelihood)(Float64[]) == 0.0
    @test size(prepare_predictive(b_rp, p_empty)(Float64[], Xoshiro(1)).y) == (0, 4)

    grp_pred = @rkppl begin
        mu[1:2] .~ Normal.(0.0, 5.0)
        z[1:G] .~ Categorical(p)
        y .~ Normal.(mu[z[g]], 0.01)
    end
    g15 = repeat(1:15, inner = 3)
    p_gp = marginalize(grp_pred(; G = 15, p = [0.5, 0.5], g = g15), :z) | (; y = fill(0.0, 45))
    b_gp = build_kernel(p_gp)
    q_gp = prepare_predictive(b_gp, p_gp)
    u_gp = [-1.0, 1.0]
    laws_gp = predictive_laws(q_gp, u_gp).y
    lat_gp = prepare_discrete_latents(b_gp, p_gp)(u_gp).parameters.elements.z.probabilities
    @test pdf(laws_gp[1], -1.0) ≈ pdf(MixtureModel(Normal.(u_gp, 0.01), lat_gp[1, :]), -1.0) atol = 1e-11
    d_gp = q_gp(u_gp, Xoshiro(19))
    @test all(grp -> let idxs = findall(==(grp), g15)
        all(x -> (x > 0.0) == (d_gp.y[idxs[1]] > 0.0), d_gp.y[idxs])
    end, 1:15)
    @test 0 < count(>(0.0), d_gp.y[1:3:end]) < 15
    # Vectorized predictive cut keeps element owners intact across draws.
    U_gp = hcat(u_gp, [-2.0, 2.0])
    ports_gp = PPL._query_columns(p_gp)
    data_gp = Tuple(p_gp.columns[k] for k in ports_gp)
    cut_gp = Base.invokelatest(ReactiveKernels.prepare, b_gp.spec;
        have = (:unconstrained, ports_gp...), want = predictive_node(b_gp))
    batch_gp = Base.invokelatest(ReactiveKernels.vectorize, cut_gp; batched = :unconstrained)
    vec_gp = Base.invokelatest(batch_gp, U_gp, data_gp...)
    @test predictive_draws(vec_gp, predictive_targets(b_gp, p_gp), Xoshiro(19); position = 1).y ≈ d_gp.y

    # Coupled reads (two distinct indices into `z` in one cell) remain refused.
    coupled1 = @rkppl begin
        z[1:3] .~ Bernoulli(0.3)
        y .~ Normal.(z[g1] .+ z[g2], 1.0)
    end
    @test_throws ArgumentError build_kernel(
        marginalize(coupled1(; g1 = [1, 2], g2 = [2, 3]), :z) | (; y = [0.1, 0.2]))
    coupled2 = @rkppl begin
        z[1:3] .~ Bernoulli(0.3)
        y .~ Normal.(z .+ z[g], 1.0)
    end
    @test_throws ArgumentError build_kernel(
        marginalize(coupled2(; g = [2, 3, 1]), :z) | (; y = [0.1, 0.2, 0.3]))
end
end
