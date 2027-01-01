using Distributions, Random, ReactiveKernels, ReactiveKernelsPPL, Statistics, Test

# Posterior-predictive draws (snag predictive-rng-f-f51c6561; user pick on
# design decision `05ameuz`: law arguments in the graph, `rand(rng, law)` with
# Distributions.jl at the query boundary). The graph computes each
# observation's law; the extension builds it as a Distributions.jl law. Each
# law is checked against the model's own density: its `logpdf` at the
# observed value is the response's `:pointwise` entry, at more than one
# parameter point. Draws are then checked to come from those laws.

_pd_x = [0.1, 0.5, 1.0, 2.0]
_pd_n = [3, 3, 4, 5]
_pd_lloq = 0.5
_pd_u(built, shift) = shift .+ 0.1 .* (1:built.layout.total) .- 0.05
_pd_addprop(m, a, p) = sqrt(a^2 + (m * p)^2)
_pd_nl(v, mu) = -0.5 * (v - mu)^2

# Two censored Normal laws with the same parameters, to rounding.
_pd_same(l, mu, sd, lower) = l isa Distributions.Censored && l.lower == lower && l.upper === nothing &&
    l.uncensored.μ ≈ mu && l.uncensored.σ ≈ sd

# Every entry's law has the model's density at the observed value.
function _pd_laws_match(model, data, y; points = (0.0, 0.13))
    fit = model(; data...) | (; y)
    built = build_kernel(fit)
    q = prepare_predictive(built, fit)
    pointwise = prepare_query(built, fit, :pointwise)
    return all(points) do shift
        u = _pd_u(built, shift)
        laws = predictive_laws(q, u).y
        pw = Base.invokelatest(pointwise, u).y
        size(laws) == size(y) && all(isapprox(logpdf(laws[I], y[I]), pw[I];
            rtol = 1e-10, atol = 1e-12) for I in CartesianIndices(y))
    end
end

function _pd_draws(model, data, y, rng)
    fit = model(; data...) | (; y)
    built = build_kernel(fit)
    return prepare_predictive(built, fit)(_pd_u(built, 0.0), rng)
end

@testset "predictive draws: each entry's law is the model's own" begin
    x, n, lloq = _pd_x, _pd_n, _pd_lloq
    yc = [1.2, 0.5, 2.5, 4.0]
    yk = [0, 2, 1, 3]
    cases = [
        (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1); y .~ Normal.(a .+ x, s) end), (; x), yc),
        (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1); y .~ LogNormal.(a .+ x, s) end), (; x), yc),
        (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1); y .~ StudentT.(4.0, a .+ x, s) end), (; x), yc),
        (@rkppl(begin a ~ Normal(0, 1); y .~ Poisson.(exp.(a .+ x)) end), (; x), yk),
        (@rkppl(begin a ~ Normal(0, 1); y .~ Bernoulli.(logistic.(a .+ x)) end), (; x), [0, 1, 1, 0]),
        (@rkppl(begin a ~ Normal(0, 1); y .~ Bernoulli.(normcdf.(a .+ x)) end), (; x), [0, 1, 1, 0]),
        (@rkppl(begin a ~ Normal(0, 1); y .~ Binomial.(n, logistic.(a .+ x)) end), (; x, n), yk),
        (@rkppl(begin p ~ Beta(2, 2); y .~ Binomial.(n, p) end), (; n), yk),
        (@rkppl(begin a ~ Normal(0, 1); phi ~ Exponential(1)
            y .~ NegativeBinomial2.(exp.(a .+ x), phi) end), (; x), yk),
        (@rkppl(begin r ~ Exponential(1); p ~ Beta(2, 2); y .~ NegativeBinomial.(r, p) end),
            NamedTuple(), yk),
        (@rkppl(begin a ~ Normal(0, 1); k ~ Exponential(1)
            y .~ Gamma.(k, exp.(a .+ x) ./ k) end), (; x), yc),
        (@rkppl(begin k ~ Exponential(1); t ~ Exponential(1); y .~ Gamma.(k, t .* (1 .+ x)) end),
            (; x), yc),
        (@rkppl(begin a ~ Normal(0, 1); k ~ Exponential(1); y .~ Weibull.(k, exp.(a .+ x)) end),
            (; x), yc),
        (@rkppl(begin a ~ Normal(0, 1); k ~ Exponential(1); y .~ InverseGaussian.(exp.(a .+ x), k) end),
            (; x), yc),
        (@rkppl(begin a ~ Normal(0, 1); y .~ Exponential.(exp.(a .+ x)) end), (; x), yc),
        (@rkppl(begin a ~ Normal(0, 1); z ~ Beta(2, 2)
            y .~ ZeroInflatedPoisson.(exp.(a .+ x), z) end), (; x), yk),
        (@rkppl(begin a ~ Normal(0, 1); z ~ Beta(2, 2)
            y .~ ZeroInflatedBinomial.(n, logistic.(a .+ x), z) end), (; x, n), yk),
        (@rkppl(begin m ~ Beta(2, 2); phi ~ Exponential(1); y .~ BetaBinomial2.(n, m, phi) end),
            (; n), yk),
        # Evidence: the clamp law and the renormalized law, continuous and discrete.
        (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1)
            y .~ censored.(Normal.(a .+ x, s), lloq, Inf) end), (; x, lloq), yc),
        (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1)
            y .~ censored.(Normal.(a .+ x, s), -Inf, 3.0) end), (; x), [1.2, 0.5, 2.5, 3.0]),
        (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1)
            y .~ truncated.(Normal.(a .+ x, s), 0.0, 5.0) end), (; x), yc),
        (@rkppl(begin a ~ Normal(0, 1); y .~ censored.(Poisson.(exp.(a .+ x)), 0, 2) end),
            (; x), [0, 2, 1, 2]),
        (@rkppl(begin a ~ Normal(0, 1); k ~ Exponential(1)
            y .~ truncated.(Gamma.(k, exp.(a .+ x) ./ k), 0.1, 10.0) end), (; x), yc),
        # The reporter's shape: an additive-proportional scale reading its location.
        (@rkppl(begin a ~ Normal(0, 1); b ~ Normal(0, 1); add ~ Exponential(1); prop ~ Exponential(1)
            mu = exp.(a .+ b .* x); sd = hypot.(add, mu .* prop)
            y .~ censored.(Normal.(mu, sd), lloq, Inf) end), (; x, lloq), yc),
        # A shared location: each entry's law, broadcast over the response.
        (@rkppl(begin mu ~ Normal(0, 1); s ~ Exponential(1); y .~ Normal.(mu, s) end),
            NamedTuple(), yc),
    ]
    for (model, data, y) in cases
        @test _pd_laws_match(model, data, y)
    end
    # A matrix response keeps its shape.
    X = [0.0 1.0; 2.0 3.0; 4.0 5.0]
    @test _pd_laws_match(@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1)
        y .~ Normal.(a .+ X, s) end), (; X), X .+ 0.1)
end

@testset "predictive draws: draws come from those laws" begin
    x, lloq = _pd_x, _pd_lloq
    y = [1.2, 0.5, 2.5, 4.0]
    m = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); add ~ Exponential(1); prop ~ Exponential(1)
        mu = exp.(a .+ b .* x); sd = hypot.(add, mu .* prop)
        y .~ censored.(Normal.(mu, sd), lloq, Inf)
    end
    fit = m(; x, lloq) | (; y)
    built = build_kernel(fit)
    q = prepare_predictive(built, fit)
    u = _pd_u(built, 0.0)
    laws = predictive_laws(q, u).y
    # Draws are `rand(rng, law)` in entry order, so a seed reproduces them.
    rng = Xoshiro(11)
    expected = [rand(rng, laws[i]) for i in eachindex(laws)]
    @test q(u, Xoshiro(11)).y == expected
    @test q(u, Xoshiro(11)).y == q(u, Xoshiro(11)).y
    @test q(u, Xoshiro(11)).y != q(u, Xoshiro(12)).y
    out = q(u, Xoshiro(3))
    fill!(out.y, NaN)
    @test predictive_draws!(out, q, u, Xoshiro(11)) === out
    @test out.y == expected
    # The clamp law's atom at the lower limit has the base law's mass below it.
    rng = Xoshiro(5)
    draws = reduce(hcat, (q(u, rng).y for _ in 1:20_000))
    for i in eachindex(laws)
        p = cdf(laws[i].uncensored, lloq)
        @test all(>=(lloq), draws[i, :])
        @test abs(mean(draws[i, :] .== lloq) - p) < 5 * sqrt(p * (1 - p) / 20_000)
    end
    # Changed parameters give other laws, and other draws.
    u2 = _pd_u(built, 0.3)
    @test predictive_laws(q, u2).y[1] != laws[1]
    # Truncation keeps draws inside the bounds; counts keep their mean.
    mt = @rkppl begin
        a ~ Normal(0, 1); s ~ Exponential(1)
        y .~ truncated.(Normal.(a .+ x, s), 0.0, 5.0)
    end
    fitt = mt(; x) | (; y)
    builtt = build_kernel(fitt)
    qt, ut = prepare_predictive(builtt, fitt), _pd_u(builtt, 0.0)
    rng = Xoshiro(4)
    dt = reduce(hcat, (qt(ut, rng).y for _ in 1:2000))
    @test all(d -> 0.0 <= d <= 5.0, dt)
    mp = @rkppl begin a ~ Normal(0, 1); y .~ Poisson.(exp.(a .+ x)) end
    fitp = mp(; x) | (; y = [0, 2, 1, 3])
    builtp = build_kernel(fitp)
    qp = prepare_predictive(builtp, fitp)
    up = _pd_u(builtp, 0.0)
    rng = Xoshiro(9)
    dp = reduce(hcat, (qp(up, rng).y for _ in 1:20_000))
    @test eltype(dp) <: Integer
    for i in 1:4
        rate = exp(up[1] + x[i])
        @test abs(mean(dp[i, :]) - rate) < 5 * sqrt(rate / 20_000)
    end
end

@testset "predictive draws: prediction designs without the response" begin
    x, lloq = _pd_x, _pd_lloq
    # A flat response: draws take the design's rows.
    m = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); add ~ Exponential(1); prop ~ Exponential(1)
        mu = exp.(a .+ b .* x); sd = hypot.(add, mu .* prop)
        y .~ censored.(Normal.(mu, sd), lloq, Inf)
    end
    fit = m(; x, lloq) | (; y = [1.2, 0.5, 2.5, 4.0])
    built = build_kernel(fit)
    u = _pd_u(built, 0.0)
    xnew = [0.0, 3.0, 5.0]
    design = bind_data(fit, (; x = xnew, lloq))
    qd = prepare_predictive(built, design)
    laws = predictive_laws(qd, u).y
    @test size(laws) == (3,)
    for i in 1:3
        mu = exp(u[1] + u[2] * xnew[i])
        @test _pd_same(laws[i], mu, hypot(exp(u[3]), mu * exp(u[4])), lloq)
    end
    @test length(qd(u, Xoshiro(1)).y) == 3
    # A scalar cell over data, its scale from a helper function.
    mc = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); add ~ Exponential(1); prop ~ Exponential(1)
        @plate for i in eachindex(x)
            loc = exp(a + b * x[i])
            y[i] ~ censored(Normal(loc, _pd_addprop(loc, add, prop)), lloq, Inf)
        end
    end
    fitc = mc(; x, lloq) | (; y = [1.2, 0.5, 2.5, 4.0])
    builtc = build_kernel(fitc)
    @test _pd_laws_match(mc, (; x, lloq), [1.2, 0.5, 2.5, 4.0])
    qc = prepare_predictive(builtc, bind_data(fitc, (; x = xnew, lloq)))
    lc = predictive_laws(qc, u).y
    @test size(lc) == (3,)
    mu2 = exp(u[1] + 3u[2])
    @test _pd_same(lc[2], mu2, _pd_addprop(mu2, exp(u[3]), exp(u[4])), lloq)
    # One array per index, an empty index included: each index's draws take
    # that index's operands' shape.
    mg = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); add ~ Exponential(1); prop ~ Exponential(1)
        @plate for i in eachindex(x)
            mi = exp.(a .+ b .* x[i])
            si = hypot.(add, mi .* prop)
            y[i] .~ censored.(Normal.(mi, si), lloq, Inf)
        end
    end
    xg = [[0.1, 0.5], [1.0, 2.0, 3.0], Float64[]]
    yg = [[1.2, 0.5], [2.5, 4.0, 0.5], Float64[]]
    fitg = mg(; x = xg, lloq) | (; y = yg)
    builtg = build_kernel(fitg)
    qg = prepare_predictive(builtg, fitg)
    lg = predictive_laws(qg, u).y
    pwg = Base.invokelatest(prepare_query(builtg, fitg, :pointwise), u).y
    @test length.(lg) == length.(yg)
    @test all(all(logpdf(lg[g][j], yg[g][j]) ≈ pwg[g][j] for j in eachindex(yg[g]))
        for g in eachindex(yg))
    xd = [[0.0], Float64[], [3.0, 4.0, 5.0, 6.0]]
    designg = bind_data(fitg, (; x = xd, lloq))
    draws = prepare_predictive(builtg, designg)(u, Xoshiro(2)).y
    @test length.(draws) == length.(xd)
    @test all(d -> all(>=(lloq), d), draws)
    # The same plumbing lifts `:observations` on such a design.
    obs = Base.invokelatest(prepare_query(builtg, designg, :observations), u).y
    @test length.(obs.location) == length.(xd)
    @test obs.location[3] ≈ exp.(u[1] .+ u[2] .* xd[3])
    # The density still needs the response.
    @test_throws ContractValidationError prepare_query(builtg, designg, :pointwise)
end

@testset "predictive draws: sampler, layout and data unchanged" begin
    x = copy(_pd_x)
    y = [1.2, 0.5, 2.5, 4.0]
    xs, ys = copy(x), copy(y)
    m = @rkppl begin a ~ Normal(0, 1); s ~ Exponential(1); y .~ Normal.(a .+ x, s) end
    fit = m(; x) | (; y)
    built = build_kernel(fit)
    @test coordinate_names(built.layout) == [:a, :s]
    sampler = prepare_query(built, fit, :sampler)
    q = prepare_predictive(built, fit)
    for u in ([0.1, -0.2], [-0.4, 0.3])
        a, s = u[1], exp(u[2])
        oracle = logpdf(Normal(0, 1), a) + logpdf(Exponential(1), s) + u[2] +
            sum(logpdf.(Normal.(a .+ x, s), y))
        @test Base.invokelatest(sampler, u) ≈ oracle
        q(u, Xoshiro(1))
        @test Base.invokelatest(sampler, u) ≈ oracle
    end
    @test x == xs && y == ys
    # A number bound to a response is one observation, as in `:pointwise`.
    fitn = m(; x = 0.4) | (; y = 0.3)
    builtn = build_kernel(fitn)
    qn = prepare_predictive(builtn, fitn)
    @test predictive_laws(qn, [0.1, -0.2]).y == [Normal(0.5, exp(-0.2))]
    @test qn([0.1, -0.2], Xoshiro(1)).y isa Vector{Float64}
    @test length(Base.invokelatest(prepare_query(builtn, fitn, :pointwise), [0.1, -0.2]).y) == 1
    # An empty response draws nothing.
    mr = @rkppl begin a ~ Normal(0, 1); s ~ Exponential(1); y .~ Normal.(a .+ x, s) end
    fite = mr(; x = Float64[]) | (; y = Float64[])
    builte = build_kernel(fite)
    @test prepare_predictive(builte, fite)([0.1, -0.2], Xoshiro(1)).y == Float64[]
end

@testset "predictive draws: printed source replays" begin
    x, lloq = _pd_x, _pd_lloq
    m = @rkppl begin
        a ~ Normal(0, 1); s ~ Exponential(1)
        y .~ censored.(Normal.(a .+ x, s), lloq, Inf)
    end
    fit = m(; x, lloq) | (; y = [1.2, 0.5, 2.5, 4.0])
    built = build_kernel(fit)
    source = kernel_expr(fit, built.layout)
    replayed = ReactiveKernelsPPL._eval_kernel_def(source)
    q = prepare_predictive((; spec = replayed, layout = built.layout), fit)
    u = [0.1, -0.2]
    @test q(u, Xoshiro(2)).y == prepare_predictive(built, fit)(u, Xoshiro(2)).y
end

# The law node in a caller's own cut (snag prepare-predicti-ab9db01a): a
# simulator WANTs it beside its summaries, with a random-effect block as a
# runtime input, and vectorizes the cut over draws.
_pd_ports(plan) = ReactiveKernelsPPL._query_columns(plan)
_pd_data(plan) = Tuple(plan.columns[k] for k in _pd_ports(plan))
_pd_summary = @kernel _pd_summary_kernel(mu) = begin
    mu_mean = sum(mu) / length(mu)
    return mu_mean
end

@testset "predictive draws: the law node in a caller's vectorized cut" begin
    x, lloq = [0.1, 0.5, 1.0, 2.0, 0.3], _pd_lloq
    g = [1, 1, 2, 2, 3]
    y = [1.2, 0.5, 2.5, 4.0, 0.9]
    m = @rkppl begin
        a ~ Normal(0, 1); s ~ Exponential(1); tau ~ Exponential(1)
        z[levels(g)] .~ Normal.(0, 1)
        b = tau .* z
        mu = a .+ b[g] .+ x
        y .~ censored.(Normal.(mu, s), lloq, Inf)
    end
    fit = m(; x, g, lloq) | (; y)
    built = build_kernel(fit)
    node = predictive_node(built)
    targets = predictive_targets(built, fit)
    @test predictive_targets(built, m(; x, g, lloq) | (; y)) == targets
    graph = ReactiveKernels.compose(built.spec, _pd_summary)
    have = (:unconstrained, :b, _pd_ports(fit)...)
    cut = Base.invokelatest(ReactiveKernels.prepare, graph; have, want = (node, :mu_mean))
    D = 4
    U = 0.2 .* randn(Xoshiro(1), built.layout.total, D)
    B = randn(Xoshiro(2), 3, D)
    one = Base.invokelatest(ReactiveKernels.prepare, graph; have, want = node)
    for schedule in ((;), (; schedule = ReactiveKernels.NativeScheduling(; chunk_size = 2)))
        reader = Base.invokelatest(ReactiveKernels.vectorize, cut;
            batched = (:unconstrained, :b), reuse = true, schedule...)
        value, mu_mean = Base.invokelatest(reader, U, B, _pd_data(fit)...)
        for k in 1:D
            c = constrain(built.layout, U[:, k])
            mu = c.a .+ B[g, k] .+ x
            @test mu_mean[k] ≈ sum(mu) / length(mu)
            laws = predictive_laws(value, targets; position = k).y
            @test size(laws) == size(y)
            @test all(_pd_same(laws[i], mu[i], c.s, lloq) for i in eachindex(y))
            # The batched value's position k is the unbatched cut's value.
            single = Base.invokelatest(one, U[:, k], B[:, k], _pd_data(fit)...)
            @test collect(predictive_laws(single, targets).y) == collect(laws)
            rng = Xoshiro(k)
            expected = [rand(rng, laws[i]) for i in eachindex(laws)]
            @test predictive_draws(value, targets, Xoshiro(k); position = k).y == expected
            out = (y = fill(NaN, size(y)),)
            @test predictive_draws!(out, value, targets, Xoshiro(k); position = k) === out
            @test out.y == expected
        end
        # A vectorized value needs its draw.
        @test_throws DimensionMismatch predictive_laws(value, targets)
        @test_throws BoundsError predictive_laws(value, targets; position = D + 1)
    end
    # Without extra inputs the cut evaluates what `prepare_predictive` does.
    q = prepare_predictive(built, fit)
    plain = Base.invokelatest(ReactiveKernels.prepare, built.spec;
        have = (:unconstrained, _pd_ports(fit)...), want = node)
    for k in 1:2
        u = U[:, k]
        @test q(u, Xoshiro(7)) == predictive_draws(
            Base.invokelatest(plain, u, _pd_data(fit)...), targets, Xoshiro(7))
    end
    @test_throws ArgumentError predictive_node((; spec = _pd_summary))
    @test_throws ArgumentError predictive_laws(
        Base.invokelatest(plain, U[:, 1], _pd_data(fit)...), (z = targets.y,))
end

@testset "predictive draws: ranged and per-index laws in a vectorized cut" begin
    x, lloq = _pd_x, _pd_lloq
    D = 3
    # A scalar cell observes the response entry by entry.
    mc = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); add ~ Exponential(1); prop ~ Exponential(1)
        @plate for i in eachindex(x)
            loc = exp(a + b * x[i])
            y[i] ~ censored(Normal(loc, _pd_addprop(loc, add, prop)), lloq, Inf)
        end
    end
    fitc = mc(; x, lloq) | (; y = [1.2, 0.5, 2.5, 4.0])
    builtc = build_kernel(fitc)
    xnew = [0.0, 3.0, 5.0]
    design = bind_data(fitc, (; x = xnew, lloq))
    reader = Base.invokelatest(ReactiveKernels.vectorize,
        Base.invokelatest(ReactiveKernels.prepare, builtc.spec;
            have = (:unconstrained, _pd_ports(design)...), want = predictive_node(builtc));
        batched = :unconstrained)
    U = 0.2 .* randn(Xoshiro(3), builtc.layout.total, D)
    value = Base.invokelatest(reader, U, _pd_data(design)...)
    targets = predictive_targets(builtc, design)
    for k in 1:D
        u = U[:, k]
        laws = predictive_laws(value, targets; position = k).y
        @test size(laws) == (3,)
        for i in 1:3
            mu = exp(u[1] + u[2] * xnew[i])
            @test _pd_same(laws[i], mu, _pd_addprop(mu, exp(u[3]), exp(u[4])), lloq)
        end
    end
    # One array per index, on a design without the response: each index's
    # laws take that index's operands' shape.
    mg = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); add ~ Exponential(1); prop ~ Exponential(1)
        @plate for i in eachindex(x)
            mi = exp.(a .+ b .* x[i])
            si = hypot.(add, mi .* prop)
            y[i] .~ censored.(Normal.(mi, si), lloq, Inf)
        end
    end
    xg = [[0.1, 0.5], [1.0, 2.0, 3.0], Float64[]]
    yg = [[1.2, 0.5], [2.5, 4.0, 0.5], Float64[]]
    fitg = mg(; x = xg, lloq) | (; y = yg)
    builtg = build_kernel(fitg)
    for plan in (fitg, bind_data(fitg, (; x = [[0.0], Float64[], [3.0, 4.0, 5.0, 6.0]], lloq)))
        xs = plan.columns[:x]
        reader = Base.invokelatest(ReactiveKernels.vectorize,
            Base.invokelatest(ReactiveKernels.prepare, builtg.spec;
                have = (:unconstrained, _pd_ports(plan)...), want = predictive_node(builtg));
            batched = :unconstrained)
        Ug = 0.2 .* randn(Xoshiro(4), builtg.layout.total, D)
        value = Base.invokelatest(reader, Ug, _pd_data(plan)...)
        targets = predictive_targets(builtg, plan)
        for k in 1:D
            u = Ug[:, k]
            laws = predictive_laws(value, targets; position = k).y
            @test length.(laws) == length.(xs)
            for (lg, xi) in zip(laws, xs), j in eachindex(xi)
                mu = exp(u[1] + u[2] * xi[j])
                @test _pd_same(lg[j], mu, hypot(exp(u[3]), mu * exp(u[4])), lloq)
            end
            draws = predictive_draws(value, targets, Xoshiro(k); position = k).y
            @test length.(draws) == length.(xs)
            @test draws == prepare_predictive(builtg, plan)(u, Xoshiro(k)).y
        end
    end
end

@testset "predictive draws: what is refused, and what is not built yet" begin
    x = _pd_x
    y = [1.2, 0.5, 2.5, 4.0]
    w = [1.0, 2.0, 1.0, 0.5]
    # refused: a weighted likelihood and an interval event define no single
    # draw (design decision `05ameuz`).
    for (model, data, yy) in (
            (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1)
                y .~ weighted.(Normal.(a .+ x, s), w) end), (; x, w), y),
            (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1)
                y .~ interval_censored.(Normal.(a .+ x, s), y .+ 1.0) end), (; x), y))
        fit = model(; data...) | (; y = yy)
        built = build_kernel(fit)
        @test_throws ContractValidationError prepare_predictive(built, fit)
    end
    # Not built yet (capability gaps; follow-ups of the landing decision):
    # laws that are not one RK distribution object's density, caller-owned
    # sampling laws, and scalar `~` observations.
    yk = [0, 2, 1, 3]
    gaps = [
        (@rkppl(begin a ~ Normal(0, 1); b ~ Exponential(1); y .~ Beta.(exp.(a .+ x), b) end),
            (; x), [0.2, 0.5, 0.7, 0.9]),
        (@rkppl(begin a ~ Normal(0, 1); z ~ Beta(2, 2); y .~ HurdlePoisson.(exp.(a .+ x), z) end),
            (; x), yk),
        (@rkppl(begin s ~ Exponential(1)
            y .~ MixtureModel.(vcat.(Normal.(x, s), Normal.(0, s)), Ref([0.4, 0.6])) end), (; x), y),
        (@rkppl(begin a ~ Normal(0, 1); y .~ LogDensity.(_pd_nl, a) end), NamedTuple(), y),
        (@rkppl(begin a ~ Normal(0, 1); y ~ Normal(a, 1.0) end), NamedTuple(), 0.3),
    ]
    for (model, data, yy) in gaps
        @test_broken _pd_draws(model, data, yy, Xoshiro(1)) isa NamedTuple
    end
end

# The location's cell lengths depend on the current parameter draw.
_pd_cell_matrices(subject, a) = [fill(a + g, g, a > 0 ? 2 : 1) for g in subject]

@testset "first predictive binding with a declared cell rank" begin
    # Scaling by 1/8 is exact, so Normal's muladd gives the same seeded
    # draw even if only one of the two calls fuses the multiply and add.
    source = quote
        a ~ Normal(0, 1)
        loc = _pd_cell_matrices(subject, a)
        @plate for i in eachindex(subject)
            y[i] .~ Normal.(loc[i], 0.125)
        end
    end
    data = (; subject = [2, 0, 1])
    plan = lower_rkppl(source, data; conditioned = (:y,), mod = @__MODULE__)
    first = bind_data(plan, data; response_cell_ranks = (y = 2,))
    built = build_kernel(first)
    @test_throws ContractValidationError prepare_query(built, first, :likelihood)
    for d in (data, (; subject = [1, 3]), (; subject = Int[]))
        bound = bind_data(first, d)
        target = predictive_targets(built, bound).y
        @test target.kind === :cells && target.dims === nothing
        @test target.rank == 2
        q = prepare_predictive(built, bound)
        for a in (-1.0, 1.0)
            loc = _pd_cell_matrices(d.subject, a)
            rng = Xoshiro(17)
            ref_rng = copy(rng)
            expected = [map(m -> rand(ref_rng, Normal(m, 0.125)), ms) for ms in loc]
            draws = q([a], rng).y
            @test size.(draws) == size.(loc)
            @test draws == expected
            @test rng == ref_rng
        end
    end
    supplied = (; data..., y = _pd_cell_matrices(data.subject, 1.0))
    fit = bind_data(first, supplied)
    @test predictive_targets(built, fit).y.dims == size.(supplied.y)
    @test_throws "rank-2 array" bind_data(fit, (; data..., y = vec.(supplied.y)))
    @test_throws "positive integer" bind_data(plan, data; response_cell_ranks = (y = -1,))
    @test_throws "dotted plate" bind_data(plan, data; response_cell_ranks = (z = 1,))
    wrong = bind_data(plan, data; response_cell_ranks = Dict(:y => 1))
    @test_throws "declared cell rank" predictive_targets(built, wrong)
    @test_throws "binding declared 1" prepare_predictive(build_kernel(wrong), wrong)(
        [0.2], Xoshiro(17))
end

# ── Observed recurrences ───────────────────────────────────────────────
# A step's law depends on the entries drawn before it, so a new series is
# drawn entry by entry. The oracle is that loop written by hand on the same
# random stream.

_pd_ar = @rkppl begin
    a ~ Normal(0, 1)
    @scan begin
        z[1] ~ Normal(a, 1.0)
        for t in 2:n
            z[t] ~ Normal(a + 0.5 * (z[t - 1] - a), 1.0)
        end
    end
end
_pd_ar_cells = @rkppl begin
    a ~ Normal(0, 1)
    @plate for p in eachindex(ns)
        @scan begin
            z[p][1] ~ Normal(a, 1.0)
            for t in 2:ns[p]
                z[p][t] ~ Normal(a + 0.5 * (z[p][t - 1] - a), 1.0)
            end
        end
    end
end
function _pd_ar_series(rng, a, n)
    z = [rand(rng, Normal(a, 1.0))]
    for t in 2:n
        push!(z, rand(rng, Normal(a + 0.5 * (z[t - 1] - a), 1.0)))
    end
    return z
end
_pd_query(fit) = (built = build_kernel(fit); (built, prepare_predictive(built, fit)))

@testset "a predictive draw of an observed recurrence is a new series" begin
    for n in (1, 2, 40)
        # Far from the model's own values: a draw given the observed entries
        # would follow them.
        fit = _pd_ar(; n) | (; z = fill(1000.0, n))
        built, q = _pd_query(fit)
        rng, oracle = Xoshiro(3), Xoshiro(3)
        for a in (0.4, -1.1)
            draw = q([a], rng)
            @test keys(draw) == (:z,)
            @test draw.z ≈ _pd_ar_series(oracle, a, n) rtol = 1e-12
        end
        # Both streams have advanced by the same amount.
        @test rand(rng) == rand(oracle)
        # The same model without the series generates it by the same law.
        generated = prepare_generated(bind_data(_pd_ar(; n)))
        generated = prepare_generated(bind_data(_pd_ar(; n)))
        @test q([0.4], Xoshiro(8)).z == generated((; a = 0.4), Xoshiro(8)).z
        # The data's own array is not written.
        @test fit.columns[:z] == fill(1000.0, n)
        out = (; z = zeros(n))
        @test predictive_draws!(out, q, [0.4], Xoshiro(8)) === out
        @test out.z == q([0.4], Xoshiro(8)).z
        @test_throws DimensionMismatch predictive_draws!((; z = zeros(n + 1)), q, [0.4], Xoshiro(8))
        @test predictive_targets(built, fit).z.kind === :series
        err = try predictive_laws(q, [0.4]); nothing catch e; e end
        @test err isa ArgumentError && occursin("`z` is a recurrence", sprint(showerror, err))
    end
end

@testset "predictive draws of a recurrence per plate cell" begin
    for ns in ([3, 1, 2], [4], Int[])
        z = [fill(1000.0, n) for n in ns]
        fit = _pd_ar_cells(; ns) | (; z)
        built, q = _pd_query(fit)
        draw = q([0.4], Xoshiro(5)).z
        oracle = Xoshiro(5)
        @test length.(draw) == ns
        @test all(splat(≈), zip(draw, [_pd_ar_series(oracle, 0.4, n) for n in ns]))
        out = (; z = [zeros(n) for n in ns])
        predictive_draws!(out, q, [0.4], Xoshiro(5))
        @test out.z == draw
    end
    # The data give the lengths and the cells where the model says so.
    lengths = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(z)
            @scan begin
                z[p][1] ~ Normal(a, 1.0)
                for t in 2:length(z[p])
                    z[p][t] ~ Normal(a + 0.5 * (z[p][t - 1] - a), 1.0)
                end
            end
        end
    end
    z = [[0.1, 0.2, 0.3], [0.4, 0.5]]
    fit = lengths() | (; z)
    _, q = _pd_query(fit)
    oracle = Xoshiro(5)
    @test q([0.4], Xoshiro(5)).z ≈ [_pd_ar_series(oracle, 0.4, n) for n in (3, 2)]
end

@rkppl _pd_ar_errors(mu, phi, s) = begin
    @scan begin
        y[1] ~ Normal(mu[1], s)
        for t in 2:length(mu)
            y[t] ~ Normal(mu[t] + phi * (y[t - 1] - mu[t - 1]), s)
        end
    end
    return y
end

@testset "a predictive recurrence of a submodel keeps its own name" begin
    function series(rng, mu)
        y = [rand(rng, Normal(mu[1], 0.7))]
        for t in 2:length(mu)
            push!(y, rand(rng, Normal(mu[t] + 0.5 * (y[t - 1] - mu[t - 1]), 0.7)))
        end
        return y
    end
    x = [0.1, 0.5, 1.0, 2.0]
    top = @rkppl begin
        a ~ Normal(0, 1)
        mu = a .+ x
        z ~ _pd_ar_errors(mu, 0.5, 0.7)
    end
    fit = top(; x) | (; z = fill(9.0, 4))
    _, q = _pd_query(fit)
    @test only(q([0.4], Xoshiro(6))) ≈ series(Xoshiro(6), 0.4 .+ x)
    cells = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(xs)
            mu = a .+ xs[p]
            z[p] ~ _pd_ar_errors(mu, 0.5, 0.7)
        end
    end
    xs = [[0.1, 0.5, 1.0], [2.0]]
    fit = cells(; xs) | (; z = [fill(9.0, 3), [9.0]])
    _, q = _pd_query(fit)
    oracle = Xoshiro(6)
    @test only(q([0.4], Xoshiro(6))) ≈ [series(oracle, 0.4 .+ x) for x in xs]
end

@testset "a recurrence's latent arrays keep their values in a predictive draw" begin
    # A state-space model: `x` is fitted, `y` drawn at it. The array carried
    # first names the fitted values in the layout.
    latent_first = @rkppl begin
        a ~ Normal(0, 1)
        @scan begin
            x[1] ~ Normal(a, 1.0)
            y[1] ~ Normal(x[1], 0.5)
            for t in 2:n
                x[t] ~ Normal(0.5 * x[t - 1], 1.0)
                y[t] ~ Normal(x[t] + 0.1 * y[t - 1], 0.5)
            end
        end
    end
    observed_first = @rkppl begin
        a ~ Normal(0, 1)
        @scan begin
            y[1] ~ Normal(a, 0.5)
            x[1] ~ Normal(a, 1.0)
            for t in 2:n
                x[t] ~ Normal(0.5 * x[t - 1], 1.0)
                y[t] ~ Normal(x[t] + 0.1 * y[t - 1], 0.5)
            end
        end
    end
    for (ssm, start) in ((latent_first, (a, x) -> x[1]), (observed_first, (a, x) -> a))
        fit = ssm(; n = 4) | (; y = fill(50.0, 4))
        built, q = _pd_query(fit)
        u = _pd_u(built, 0.3)
        a, x = Base.invokelatest(prepare_query(built, fit, (:a, :x)), u)
        rng = Xoshiro(7)
        y = [rand(rng, Normal(start(a, x), 0.5))]
        for t in 2:4
            push!(y, rand(rng, Normal(x[t] + 0.1 * y[t - 1], 0.5)))
        end
        @test q(u, Xoshiro(7)).y ≈ y
    end
    # Per cell, with the latent array as a local of the cell or as `x[p]`.
    local_first = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(y)
            @scan begin
                h[1] ~ Normal(a, 1.0)
                y[p][1] ~ Normal(h[1], 0.5)
                for t in 2:length(y[p])
                    h[t] ~ Normal(0.5 * h[t - 1], 1.0)
                    y[p][t] ~ Normal(h[t], 0.5)
                end
            end
        end
    end
    local_second = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(y)
            @scan begin
                y[p][1] ~ Normal(a, 0.5)
                h[1] ~ Normal(a, 1.0)
                for t in 2:length(y[p])
                    h[t] ~ Normal(0.5 * h[t - 1], 1.0)
                    y[p][t] ~ Normal(h[t], 0.5)
                end
            end
        end
    end
    indexed_first = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(y)
            @scan begin
                x[p][1] ~ Normal(a, 1.0)
                y[p][1] ~ Normal(x[p][1], 0.5)
                for t in 2:length(y[p])
                    x[p][t] ~ Normal(0.5 * x[p][t - 1], 1.0)
                    y[p][t] ~ Normal(x[p][t], 0.5)
                end
            end
        end
    end
    indexed_second = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(y)
            @scan begin
                y[p][1] ~ Normal(a, 0.5)
                x[p][1] ~ Normal(a, 1.0)
                for t in 2:length(y[p])
                    x[p][t] ~ Normal(0.5 * x[p][t - 1], 1.0)
                    y[p][t] ~ Normal(x[p][t], 0.5)
                end
            end
        end
    end
    ns = [3, 1, 2]
    for (cells, start) in ((local_first, (a, h) -> h), (local_second, (a, h) -> a),
            (indexed_first, (a, h) -> h), (indexed_second, (a, h) -> a))
        fit = cells() | (; y = [fill(50.0, n) for n in ns])
        built, q = _pd_query(fit)
        u = _pd_u(built, 0.3)
        entry(part) = only(e for e in built.layout.entries if occursin(part, string(e.name)))
        seeds, steps = entry("_seed_"), entry("_draw_")
        rng, at = Xoshiro(7), steps.offset - 1
        y = map(enumerate(ns)) do (p, n)
            h = [u[seeds.offset + p - 1]; u[at .+ (1:n-1)]]
            at += n - 1
            [rand(rng, Normal(t == 1 ? start(u[1], h[1]) : h[t], 0.5)) for t in 1:n]
        end
        @test q(u, Xoshiro(7)).y ≈ y
    end
end

@testset "carried definitions, lags and history follow the drawn series" begin
    # ARMA(1,1): the residuals are those of the new series.
    arma = @rkppl begin
        a ~ Normal(0, 1)
        @scan begin
            y[1] ~ Normal(a, 1.0)
            err[1] = y[1] - a
            for t in 2:n
                nu = a + 0.5 * y[t - 1] + 0.3 * err[t - 1]
                y[t] ~ Normal(nu, 1.0)
                err[t] = y[t] - nu
            end
        end
    end
    fit = arma(; n = 6) | (; y = fill(50.0, 6))
    _, q = _pd_query(fit)
    rng = Xoshiro(9)
    y = [rand(rng, Normal(0.4, 1.0))]
    err = y[1] - 0.4
    for t in 2:6
        nu = 0.4 + 0.5 * y[t - 1] + 0.3 * err
        push!(y, rand(rng, Normal(nu, 1.0)))
        err = y[t] - nu
    end
    @test q([0.4], Xoshiro(9)).y ≈ y
    counts = @rkppl begin
        a ~ Normal(0, 1)
        @scan begin
            y[1] ~ Poisson(exp(a))
            y[2] ~ Poisson(exp(a))
            for t in 3:length(y)
                y[t] ~ Poisson(exp(a) + 0.2 * y[t - 1] + 0.1 * y[t - 2])
            end
        end
    end
    fit = counts() | (; y = fill(50, 6))
    _, q = _pd_query(fit)
    rng = Xoshiro(9)
    k = [rand(rng, Poisson(exp(0.4))) for _ in 1:2]
    for t in 3:6
        push!(k, rand(rng, Poisson(exp(0.4) + 0.2 * k[t - 1] + 0.1 * k[t - 2])))
    end
    draw = q([0.4], Xoshiro(9)).y
    @test draw == k && eltype(draw) <: Integer
end

@testset "a predictive recurrence beside other observations" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        @scan begin
            z[1] ~ Normal(a, 1.0)
            for t in 2:length(z)
                z[t] ~ Normal(a + 0.5 * (z[t - 1] - a), 1.0)
            end
        end
        y .~ Normal.(a .+ x, 0.3)
        w .~ Normal.(z, 0.1)
    end
    x, z = [0.1, 0.5], [5.0, 6.0, 7.0]
    fit = m(; x) | (; z, y = [0.2, 0.3], w = [1.0, 1.0, 1.0])
    _, q = _pd_query(fit)
    draw = q([0.4], Xoshiro(4))
    @test Set(keys(draw)) == Set((:y, :w, :z))
    oracle = Xoshiro(4)
    # The observations with laws first, in the kernel's order.
    laws = Dict(:y => Normal.(0.4 .+ x, 0.3), :w => Normal.(z, 0.1))
    for name in keys(q.targets)
        name === :z || @test draw[name] ≈ [rand(oracle, l) for l in laws[name]]
    end
    @test draw.z ≈ _pd_ar_series(oracle, 0.4, 3)
end

@testset "a predictive design draws the series its loop states" begin
    fit = _pd_ar(; n = 3) | (; z = [0.1, 0.2, 0.3])
    built = build_kernel(fit)
    design = bind_data(fit, (; n = 5))
    q = prepare_predictive(built, design)
    @test q([0.4], Xoshiro(2)).z ≈ _pd_ar_series(Xoshiro(2), 0.4, 5)
end

@testset "a predictive recurrence reads the data only outside its entries" begin
    refusal(fit) = try
        prepare_predictive(build_kernel(fit), fit); ""
    catch err
        err isa ContractValidationError || rethrow()
        sprint(showerror, err)
    end
    # A definition of `z` is of the data, at model level and in a cell.
    centered = @rkppl begin
        a ~ Normal(0, 1)
        m = sum(z) / length(z)
        @scan begin
            z[1] ~ Normal(m + a, 1.0)
            for t in 2:length(z)
                z[t] ~ Normal(m + 0.5 * z[t - 1], 1.0)
            end
        end
    end
    fit = centered() | (; z = [10.0, 20.0, 30.0])
    rng = Xoshiro(3)
    z = [rand(rng, Normal(20.4, 1.0))]
    for t in 2:3
        push!(z, rand(rng, Normal(20 + 0.5 * z[t - 1], 1.0)))
    end
    @test last(_pd_query(fit))([0.4], Xoshiro(3)).z ≈ z
    # A step that reads the whole cell, or another one, would be drawn given
    # observed entries.
    history = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(ns)
            @scan begin
                z[p][1] ~ Normal(a, 1.0)
                for t in 2:ns[p]
                    z[p][t] ~ Normal(sum(view(z[p], 1:(t - 1))), 1.0)
                end
            end
        end
    end
    other = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(ns)
            @scan begin
                z[p][1] ~ Normal(a + z[1][1], 1.0)
                for t in 2:ns[p]
                    z[p][t] ~ Normal(z[p][t - 1], 1.0)
                end
            end
        end
    end
    for m in (history, other)
        message = refusal(m(; ns = [2, 1]) | (; z = [[1.0, 2.0], [3.0]]))
        @test occursin("recurrence `z`: a seed or step reads `z`", message)
    end
    # The entries' history is the new series' own.
    slices = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(ns)
            @scan begin
                z[p][1] ~ Normal(a, 1.0)
                for t in 2:ns[p]
                    z[p][t] ~ Normal(sum(z[p][1:(t - 1)]) / length(z[p]), 1.0)
                end
            end
        end
    end
    ns = [3, 2]
    fit = slices(; ns) | (; z = [fill(1000.0, n) for n in ns])
    rng = Xoshiro(3)
    @test last(_pd_query(fit))([0.4], Xoshiro(3)).z ≈ map(ns) do n
        z = [rand(rng, Normal(0.4, 1.0))]
        foreach(_ -> push!(z, rand(rng, Normal(sum(z) / n, 1.0))), 2:n)
        z
    end
    # An entry with a vector of margins is not drawn yet, nor is an improper law.
    margins = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(ns)
            @scan begin
                z[p][1] .~ Normal.(m, 1.0)
                for t in 2:ns[p]
                    z[p][t] .~ Normal.(a .+ z[p][t - 1], 1.0)
                end
            end
        end
    end
    fit = margins(; ns = [2, 1], m = [0.0, 1.0]) | (; z = [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0]]])
    @test occursin("`z`: each of its seeds and steps must be one scalar `~`", refusal(fit))
    # Nor is a model-level series stated with dots, whose entries are numbers.
    dotted = @rkppl begin
        a ~ Normal(0, 1)
        @scan begin
            z[1] .~ Normal.(a, 1.0)
            for t in 2:n
                z[t] .~ Normal.(a .+ z[t - 1], 1.0)
            end
        end
    end
    @test occursin("`z`: each of its seeds and steps must be one scalar `~`",
        refusal(dotted(; n = 3) | (; z = [0.1, 0.2, 0.3])))
    flat = @rkppl begin
        a ~ Normal(0, 1)
        @scan begin
            z[1] ~ Flat()
            for t in 2:n
                z[t] ~ Normal(a + z[t - 1], 1.0)
            end
        end
    end
    @test occursin("recurrence `z`: draw at `z`: an improper flat density",
        refusal(flat(; n = 3) | (; z = [0.1, 0.2, 0.3])))
end

@testset "a predictive recurrence reads integer parameters it is given" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        k ~ DiscreteUniform(1, 3)
        @scan begin
            z[1] ~ Normal(a + 10.0 * k, 1.0)
            for t in 2:n
                z[t] ~ Normal(a + 0.5 * z[t - 1], 1.0)
            end
        end
    end
    data = (; z = fill(1000.0, 2))
    _, q = _pd_query(m(; n = 2) | data)
    rng = Xoshiro(3)
    first_entry = rand(rng, Normal(20.4, 1.0))
    z = [first_entry, rand(rng, Normal(0.4 + 0.5 * first_entry, 1.0))]
    @test q([0.4], (; k = 2), Xoshiro(3)).z ≈ z
    out = (; z = zeros(2))
    @test predictive_draws!(out, q, [0.4], (; k = 2), Xoshiro(3)).z ≈ z
    # A summed-out integer has no value at `u` to draw the series at.
    summed = marginalize(m, :k)(; n = 2) | data
    err = try prepare_predictive(build_kernel(summed), summed); nothing catch e; e end
    @test err isa ContractValidationError &&
        occursin("recurrence `z`: it reads `k`", sprint(showerror, err))
end

@testset "predictive draws of a fit draw its recurrences per retained draw" begin
    fit = _pd_ar_cells(; ns = [3, 1]) | (; z = [fill(1000.0, 3), [1000.0]])
    built, q = _pd_query(fit)
    results = [(; chain_index = i, posterior_position = U, n_samples = size(U, 2))
        for (i, U) in ((1, [0.1 0.2 0.3]), (3, [-0.4 0.5]))]
    warmup = ReactiveKernelsPPL.WarmupFit(fit, built, results,
        (; n_requested = 4, n_samples = 5, completed_chain_indices = [1, 3]))
    drawn = predictive_draws(warmup, Xoshiro(12))
    rng = Xoshiro(12)
    @test getproperty.(drawn, :chain_index) == [1, 3]
    for (r, d) in zip(results, drawn)
        @test d.values.z == stack(u -> q(u, rng).z, eachcol(r.posterior_position))
        @test size(d.values.z) == (2, r.n_samples)
    end
end

@testset "nested-plate predictive draws, empty containers, absent designs and vectorization" begin
    nested_model = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        s ~ Exponential(1)
        nu ~ Exponential(0.25)
        @plate for m in eachindex(loc)
            @plate for i in eachindex(loc[m])
                y_norm[m][i] .~ Normal.(a .+ b .* loc[m][i], s)
                y_t[m][i] .~ StudentT.(nu + 2.0, a .+ loc[m][i], s)
            end
        end
    end

    # Member 1 has an empty subject; member 2 has one subject; member 3 has zero subjects.
    loc = [
        [[0.1, 0.4], [-0.2], Float64[]],
        [[0.3, -0.5]],
        Vector{Float64}[],
    ]
    y_norm = [
        [[0.2, 0.8], [-0.1], Float64[]],
        [[0.4, -0.3]],
        Vector{Float64}[],
    ]
    y_t = [
        [[0.0, 0.6], [-0.4], Float64[]],
        [[0.1, -0.6]],
        Vector{Float64}[],
    ]

    fit = nested_model(; loc) | (; y_norm, y_t)
    built = build_kernel(fit)
    targets = predictive_targets(built, fit)
    @test keys(targets) == (:y_norm, :y_t)
    @test targets.y_norm.kind === :cells
    @test targets.y_norm.eltype === Float64
    @test targets.y_norm.dims == [
        Tuple{Vararg{Int}}[(2,), (1,), (0,)],
        Tuple{Vararg{Int}}[(2,)],
        Tuple{Vararg{Int}}[],
    ]
    @test targets.y_t == targets.y_norm

    q = prepare_predictive(built, fit)
    pw_q = prepare_query(built, fit, :pointwise)
    u = _pd_u(built, 0.15)
    laws = predictive_laws(q, u)
    pw = Base.invokelatest(pw_q, u)
    for (name, obs) in ((:y_norm, y_norm), (:y_t, y_t))
        L = laws[name]
        P = pw[name]
        @test length(L) == 3
        @test length.(L) == [3, 1, 0]
        @test length.(L[1]) == [2, 1, 0]
        @test length.(L[2]) == [2]
        for m in eachindex(obs), i in eachindex(obs[m]), k in eachindex(obs[m][i])
            @test logpdf(L[m][i][k], obs[m][i][k]) ≈ P[m][i][k] rtol = 1e-10 atol = 1e-12
        end
    end

    draw1 = q(u, Xoshiro(31))
    draw2 = q(u, Xoshiro(31))
    @test draw1 == draw2
    @test draw1.y_norm isa Vector{Vector{Vector{Float64}}}
    @test draw1.y_t isa Vector{Vector{Vector{Float64}}}
    @test [length.(m) for m in draw1.y_norm] == [[2, 1, 0], [2], Int[]]
    @test [length.(m) for m in draw1.y_t] == [[2, 1, 0], [2], Int[]]

    # In-place draws reuse nested containers and reject mismatched outer/inner lengths.
    out = deepcopy(draw1)
    predictive_draws!(out, q, u, Xoshiro(31))
    @test out == draw1
    bad_out = (; y_norm = out.y_norm[1:2], y_t = out.y_t)
    @test_throws DimensionMismatch predictive_draws!(bad_out, q, u, Xoshiro(31))

    # Absent nested responses: rebinding and matching the same build without StackOverflowError.
    design = bind_data(fit, (; loc))
    @test program_matches(built, design)
    dtargets = predictive_targets(built, design)
    @test dtargets.y_norm.kind === :cells && dtargets.y_norm.dims === nothing
    @test dtargets.y_norm.eltype === Float64
    q_design = prepare_predictive(built, design)
    @test q_design(u, Xoshiro(31)) == draw1

    # Fresh lowering and binding without responses works without StackOverflowError too.
    nested_src = quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        s ~ Exponential(1)
        nu ~ Exponential(0.25)
        @plate for m in eachindex(loc)
            @plate for i in eachindex(loc[m])
                y_norm[m][i] .~ Normal.(a .+ b .* loc[m][i], s)
                y_t[m][i] .~ StudentT.(nu + 2.0, a .+ loc[m][i], s)
            end
        end
    end
    fresh_plan = lower_rkppl(nested_src, (; loc);
        conditioned = (:y_norm, :y_t), mod = @__MODULE__)
    fresh_design = bind_data(fresh_plan, (; loc))
    fresh_built = build_kernel(fresh_design)
    @test program_matches(fresh_built, fresh_design)
    @test prepare_predictive(fresh_built, fresh_design)(u, Xoshiro(31)) == draw1

    # Changing member/subject counts keeps the generated program AST identical (no unrolling).
    bigger_loc = [
        [[0.1], [0.2, 0.3], Float64[]],
        [[0.4, 0.5, 0.6]],
        [[0.7]],
        Vector{Float64}[],
    ]
    bigger_design = bind_data(fit, (; loc = bigger_loc))
    @test program_matches(built, bigger_design)
    @test build_kernel(bigger_design).program == built.program
    bigger_draw = prepare_predictive(built, bigger_design)(u, Xoshiro(7))
    @test [length.(m) for m in bigger_draw.y_norm] == [[1, 2, 0], [3], [1], Int[]]

    # All-empty members and zero members preserve concrete nested array types.
    all_empty = bind_data(fit, (;
        loc = [Vector{Float64}[], Vector{Float64}[]],
        y_norm = [Vector{Float64}[], Vector{Float64}[]],
        y_t = [Vector{Float64}[], Vector{Float64}[]],
    ))
    @test program_matches(built, all_empty)
    ae_draw = prepare_predictive(built, all_empty)(u, Xoshiro(5))
    @test ae_draw.y_norm isa Vector{Vector{Vector{Float64}}}
    @test ae_draw.y_norm == [Vector{Float64}[], Vector{Float64}[]]

    zero_members = bind_data(fit, (;
        loc = Vector{Vector{Float64}}[],
        y_norm = Vector{Vector{Float64}}[],
        y_t = Vector{Vector{Float64}}[],
    ))
    @test program_matches(built, zero_members)
    zm_draw = prepare_predictive(built, zero_members)(u, Xoshiro(5))
    @test zm_draw.y_norm isa Vector{Vector{Vector{Float64}}}
    @test isempty(zm_draw.y_norm)

    # Vectorized predictive_node cut and WarmupFit predictive_draws over nested plates.
    U = hcat(_pd_u(built, -0.1), _pd_u(built, 0.15), _pd_u(built, 0.35))
    bi = bound_inputs(fit)
    cut = Base.invokelatest(ReactiveKernels.prepare, built.spec;
        have = (:unconstrained, keys(bi)...), want = predictive_node(built), bound = bi)
    reader = Base.invokelatest(ReactiveKernels.vectorize, cut;
        batched = :unconstrained, reuse = true,
        schedule = ReactiveKernels.NativeScheduling(; chunk_size = 2))
    batch = Base.invokelatest(reader, U)
    @test_throws DimensionMismatch predictive_laws(batch, targets)
    for k in axes(U, 2)
        @test predictive_draws(batch, targets, Xoshiro(10 + k); position = k) ==
            q(U[:, k], Xoshiro(10 + k))
    end

    warmup = ReactiveKernelsPPL.WarmupFit(fit, built,
        [(; chain_index = 1, posterior_position = U, n_samples = size(U, 2))],
        (; n_requested = 1, n_samples = size(U, 2), completed_chain_indices = [1]))
    fit_draws = predictive_draws(warmup, Xoshiro(42))
    rng = Xoshiro(42)
    @test size(fit_draws[1].values.y_norm) == (3, 3)
    for k in 1:3
        ref = q(U[:, k], rng)
        @test fit_draws[1].values.y_norm[:, k] == ref.y_norm
        @test fit_draws[1].values.y_t[:, k] == ref.y_t
    end

    # Censored nested-plate response clamps draws and matches pointwise logpdf.
    lloq = 0.0
    cens_model = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for m in eachindex(loc)
            @plate for i in eachindex(loc[m])
                y[m][i] .~ censored.(Normal.(a .+ loc[m][i], s), lloq, Inf)
            end
        end
    end
    yc = [
        [[0.0, 0.7], [0.2], Float64[]],
        [[0.0, 0.9]],
        Vector{Float64}[],
    ]
    cfit = cens_model(; loc, lloq) | (; y = yc)
    cbuilt = build_kernel(cfit)
    cq = prepare_predictive(cbuilt, cfit)
    cu = _pd_u(cbuilt, 0.05)
    claws = predictive_laws(cq, cu).y
    cpw = Base.invokelatest(prepare_query(cbuilt, cfit, :pointwise), cu).y
    for m in eachindex(yc), i in eachindex(yc[m]), k in eachindex(yc[m][i])
        @test logpdf(claws[m][i][k], yc[m][i][k]) ≈ cpw[m][i][k] rtol = 1e-10 atol = 1e-12
    end
    cdraw = cq(cu, Xoshiro(9)).y
    @test all(all(all(>=(lloq), subj) for subj in mem) for mem in cdraw)

    # Scalar per-subject location broadcasting over nested reading vectors.
    scalar_loc_model = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for m in eachindex(mu)
            @plate for i in eachindex(mu[m])
                y[m][i] .~ Normal.(a + mu[m][i], s)
            end
        end
    end
    mu_s = [[0.2, -0.5, 0.8], [0.1]]
    y_s = [[[0.1, 0.3], [0.0], Float64[]], [[0.2, -0.1, 0.4]]]
    sfit = scalar_loc_model(; mu = mu_s) | (; y = y_s)
    sbuilt = build_kernel(sfit)
    sq = prepare_predictive(sbuilt, sfit)
    su = _pd_u(sbuilt, 0.1)
    slaws = predictive_laws(sq, su).y
    spw = Base.invokelatest(prepare_query(sbuilt, sfit, :pointwise), su).y
    for m in eachindex(y_s), i in eachindex(y_s[m]), k in eachindex(y_s[m][i])
        @test logpdf(slaws[m][i][k], y_s[m][i][k]) ≈ spw[m][i][k] rtol = 1e-10 atol = 1e-12
    end
    @test [length.(m) for m in sq(su, Xoshiro(3)).y] == [[2, 1, 0], [3]]

    # Direct column-packing checks for 3-level nesting, matrix leaves, and invalid leaves.
    mkcell(m, s) = (law = Val{:normal}(), _1 = m, _2 = s)
    deep = [
        [[[mkcell(0.1, 0.5), mkcell(0.2, 0.5)], typeof(mkcell(0.0, 1.0))[]], Vector{typeof(mkcell(0.0, 1.0))}[]],
        [[[mkcell(-0.3, 0.8)]]],
    ]
    deep_cols = ReactiveKernelsPPL._ppl_law_columns(deep, :deep)
    @test deep_cols.counts == ([2, 1], [2, 0, 1])
    @test deep_cols.sizes == [2 0 1]
    deep_target = (kind = :cells, dims = [[[(2,), (0,)], Tuple{Vararg{Int}}[]], [[(1,)]]], eltype = Float64)
    deep_laws = predictive_laws(deep_cols, deep_target)
    @test length(deep_laws) == 2 && length.(deep_laws) == [2, 1]
    @test mean(deep_laws[1][1][1][2]) ≈ 0.2
    @test isempty(deep_laws[1][1][2]) && isempty(deep_laws[1][2])
    deep_draw = predictive_draws(deep_cols, deep_target, Xoshiro(11))
    @test deep_draw isa Vector{Vector{Vector{Vector{Float64}}}}
    @test length(deep_draw[1][1][1]) == 2 && isempty(deep_draw[1][1][2]) && isempty(deep_draw[1][2])
    @test length(deep_draw[2][1][1]) == 1

    mat_leaf = Matrix{typeof(mkcell(0.0, 1.0))}[
        [mkcell(1.0, 0.5) mkcell(2.0, 0.5); mkcell(3.0, 0.5) mkcell(4.0, 0.5)],
        Matrix{typeof(mkcell(0.0, 1.0))}(undef, 0, 2),
    ]
    mat_nested = [mat_leaf, Matrix{typeof(mkcell(0.0, 1.0))}[]]
    mat_cols = ReactiveKernelsPPL._ppl_law_columns(mat_nested, :mat)
    @test mat_cols.counts == ([2, 0],)
    @test mat_cols.sizes == [2 0; 2 2]
    mat_target = (kind = :cells, dims = nothing, eltype = Float64)
    mat_draw = predictive_draws(mat_cols, mat_target, Xoshiro(12))
    @test mat_draw isa Vector{Vector{Matrix{Float64}}}
    @test size.(mat_draw[1]) == [(2, 2), (0, 2)] && isempty(mat_draw[2])

    @test_throws ContractValidationError ReactiveKernelsPPL._ppl_law_columns([[[1.0]]], :bad)
end

@testset "selective predictive draws and per-response predictive_node on mixed models" begin
    mixed = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        s ~ Exponential(1)
        conc .~ Normal.(a .+ x, s)
        @plate for m in eachindex(loc)
            @plate for i in eachindex(loc[m])
                resp[m][i] .~ StudentT.(4.0, b .+ loc[m][i], s)
            end
        end
        custom_obs .~ LogDensity.(_pd_nl, a .+ x)
    end

    x = [0.2, 0.5, 1.0, 1.5]
    conc = [0.3, 0.7, 1.1, 1.4]
    loc = [[[0.1, -0.2], Float64[]], [[0.4]]]
    resp = [[[0.2, -0.1], Float64[]], [[0.5]]]
    custom_obs = [0.1, 0.6, 0.9, 1.6]
    fit = mixed(; x, loc) | (; conc, resp, custom_obs)
    built = build_kernel(fit)

    # 2-arg predictive_targets lists only draw-capable responses; whole-model refuses loudly.
    avail = predictive_targets(built, fit)
    @test keys(avail) == (:conc, :resp)
    err_all = try
        prepare_predictive(built, fit); nothing
    catch e
        e
    end
    @test err_all isa ContractValidationError && occursin("custom_obs", sprint(showerror, err_all))

    # Selective preparation works for single Symbol, Tuple, and Vector of Symbols in caller order.
    q_conc = prepare_predictive(built, fit, :conc)
    q_both = prepare_predictive(built, fit, (:conc, :resp))
    q_rev = prepare_predictive(built, fit, [:resp, :conc])
    @test keys(predictive_targets(built, fit, :conc)) == (:conc,)
    @test keys(predictive_targets(built, fit, (:resp, :conc))) == (:resp, :conc)

    u = _pd_u(built, 0.1)
    pw = Base.invokelatest(prepare_query(built, fit, :pointwise), u)
    laws_both = predictive_laws(q_both, u)
    @test keys(laws_both) == (:conc, :resp)
    @test logpdf.(laws_both.conc, conc) ≈ pw.conc rtol = 1e-10 atol = 1e-12
    @test logpdf(laws_both.resp[1][1][2], resp[1][1][2]) ≈ pw.resp[1][1][2] rtol = 1e-10 atol = 1e-12
    @test isempty(laws_both.resp[1][2])

    d_conc = q_conc(u, Xoshiro(7))
    d_both = q_both(u, Xoshiro(7))
    d_rev = q_rev(u, Xoshiro(7))
    @test keys(d_conc) == (:conc,)
    @test keys(d_both) == (:conc, :resp)
    @test keys(d_rev) == (:resp, :conc)
    @test d_conc.conc == d_both.conc
    @test d_both.resp isa Vector{Vector{Vector{Float64}}}

    out_both = deepcopy(d_both)
    predictive_draws!(out_both, q_both, u, Xoshiro(7))
    @test out_both == d_both

    # Absent prediction design works with selective prepare_predictive too.
    design = bind_data(fit, (; x, loc))
    @test program_matches(built, design)
    @test prepare_predictive(built, design, (:conc, :resp))(u, Xoshiro(7)) == d_both

    # Requesting unsupported, unknown, empty, or duplicate names fails loudly.
    err_unsup = try prepare_predictive(built, fit, :custom_obs); nothing catch e; e end
    @test err_unsup isa ContractValidationError && occursin("custom_obs", sprint(showerror, err_unsup))
    err_unsup2 = try predictive_targets(built, fit, (:conc, :custom_obs)); nothing catch e; e end
    @test err_unsup2 isa ContractValidationError && occursin("custom_obs", sprint(showerror, err_unsup2))
    @test_throws ArgumentError prepare_predictive(built, fit, :nonexistent)
    @test_throws ArgumentError predictive_targets(built, fit, (:conc, :nonexistent))
    @test_throws ArgumentError prepare_predictive(built, fit, ())
    @test_throws ArgumentError prepare_predictive(built, fit, (:conc, :conc))

    # Direct per-response predictive_node cuts: single target and tuple target, vectorized.
    n_conc = predictive_node(built, :conc)
    n_pair = predictive_node(built, (:conc, :resp))
    @test n_conc isa Symbol && n_pair == (n_conc, predictive_node(built, :resp))
    @test_throws ContractValidationError predictive_node(built, :custom_obs)
    @test_throws ArgumentError predictive_node(built, :nonexistent)
    @test_throws ArgumentError predictive_node(built, ())
    @test_throws ArgumentError predictive_node(built, (:conc, :conc))

    U = hcat(_pd_u(built, -0.1), _pd_u(built, 0.1), _pd_u(built, 0.3))
    bi = bound_inputs(fit)
    cut1 = Base.invokelatest(ReactiveKernels.prepare, built.spec;
        have = (:unconstrained, keys(bi)...), want = n_conc, bound = bi)
    val1 = Base.invokelatest(cut1, u)
    @test predictive_laws(val1, avail.conc) == predictive_laws(q_conc, u).conc
    @test predictive_draws(val1, avail.conc, Xoshiro(7)) == d_conc.conc
    buf1 = similar(conc)
    @test predictive_draws!(buf1, val1, avail.conc, Xoshiro(7)) == d_conc.conc

    vec1 = Base.invokelatest(ReactiveKernels.vectorize, cut1; batched = :unconstrained)
    batch1 = Base.invokelatest(vec1, U)
    for k in axes(U, 2)
        @test predictive_draws(batch1, avail.conc, Xoshiro(20 + k); position = k) ==
            q_conc(U[:, k], Xoshiro(20 + k)).conc
    end

    cut2 = Base.invokelatest(ReactiveKernels.prepare, built.spec;
        have = (:unconstrained, keys(bi)...), want = n_pair, bound = bi)
    val2 = Base.invokelatest(cut2, u)
    t_pair = predictive_targets(built, fit, (:conc, :resp))
    @test predictive_draws(val2, t_pair, Xoshiro(7)) == d_both
    buf2 = deepcopy(d_both)
    @test predictive_draws!(buf2, val2, t_pair, Xoshiro(7)) == d_both

    vec2 = Base.invokelatest(ReactiveKernels.vectorize, cut2; batched = :unconstrained)
    batch2 = Base.invokelatest(vec2, U)
    for k in axes(U, 2)
        @test predictive_draws(batch2, t_pair, Xoshiro(30 + k); position = k) ==
            q_both(U[:, k], Xoshiro(30 + k))
    end

    # WarmupFit selective predictive_draws (single and multiple names).
    warmup = ReactiveKernelsPPL.WarmupFit(fit, built,
        [(; chain_index = 2, posterior_position = U, n_samples = size(U, 2))],
        (; n_requested = 1, n_samples = size(U, 2), completed_chain_indices = [2]))
    fd_conc = predictive_draws(warmup, Xoshiro(55), :conc)
    rng = Xoshiro(55)
    @test keys(fd_conc[1].values) == (:conc,)
    @test fd_conc[1].values.conc == stack(u_k -> q_conc(u_k, rng).conc, eachcol(U))
    fd_both = predictive_draws(warmup, Xoshiro(56), (:conc, :resp))
    rng2 = Xoshiro(56)
    @test keys(fd_both[1].values) == (:conc, :resp)
    for k in 1:3
        ref = q_both(U[:, k], rng2)
        @test fd_both[1].values.conc[:, k] == ref.conc
        @test fd_both[1].values.resp[:, k] == ref.resp
    end

    # Refused built-in responses (weighted, interval_censored, MixtureModel) do not block sibling responses.
    w = [1.0, 2.0, 0.5, 1.5]
    for (bad_model, extra_data, bad_name) in (
            (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1)
                y_ok .~ Normal.(a .+ x, s)
                y_w .~ weighted.(Normal.(a .+ x, s), w) end), (; x, w), :y_w),
            (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1)
                y_ok .~ Normal.(a .+ x, s)
                y_ic .~ interval_censored.(Normal.(a .+ x, s), y_ic .+ 1.0) end), (; x), :y_ic),
            (@rkppl(begin a ~ Normal(0, 1); s ~ Exponential(1)
                y_ok .~ Normal.(a .+ x, s)
                y_mix .~ MixtureModel.(vcat.(Normal.(a .+ x, s), Normal.(a .- x, s)),
                    Ref([0.4, 0.6])) end), (; x), :y_mix))
        bfit = bad_model(; extra_data...) | NamedTuple{(:y_ok, bad_name)}((conc, conc))
        bbuilt = build_kernel(bfit)
        @test keys(predictive_targets(bbuilt, bfit)) == (:y_ok,)
        @test_throws ContractValidationError prepare_predictive(bbuilt, bfit)
        @test_throws ContractValidationError prepare_predictive(bbuilt, bfit, bad_name)
        q_ok = prepare_predictive(bbuilt, bfit, :y_ok)
        @test length(q_ok(_pd_u(bbuilt, 0.0), Xoshiro(3)).y_ok) == length(conc)
    end

    # Mixed model with an observed recurrence + law response + unsupported LogDensity.
    rec_mixed = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        y_ok .~ Normal.(a .+ x, s)
        @scan begin
            z[1] ~ Normal(a, 1.0)
            for t in 2:n
                z[t] ~ Normal(a + 0.5 * (z[t - 1] - a), 1.0)
            end
        end
        custom_obs .~ LogDensity.(_pd_nl, a .+ x)
    end
    rfit = rec_mixed(; x, n = 4) | (; y_ok = conc, z = fill(100.0, 4), custom_obs)
    rbuilt = build_kernel(rfit)
    @test keys(predictive_targets(rbuilt, rfit)) == (:y_ok, :z)
    @test_throws ContractValidationError prepare_predictive(rbuilt, rfit)
    @test_throws ContractValidationError predictive_node(rbuilt, :z)
    qz = prepare_predictive(rbuilt, rfit, :z)
    ru = _pd_u(rbuilt, 0.2)
    @test qz(ru, Xoshiro(11)).z ≈ _pd_ar_series(Xoshiro(11), ru[1], 4)
    @test_throws ArgumentError predictive_laws(qz, ru)
    out_z = (; z = zeros(4))
    @test predictive_draws!(out_z, qz, ru, Xoshiro(11)).z ≈ _pd_ar_series(Xoshiro(11), ru[1], 4)
    qzy = prepare_predictive(rbuilt, rfit, (:z, :y_ok))
    dzy = qzy(ru, Xoshiro(13))
    @test keys(dzy) == (:z, :y_ok) && length(dzy.z) == 4 && length(dzy.y_ok) == 4

    # Marginalized scalar discrete model: selected responses share ONE joint state draw.
    disc_mixed = @rkppl begin
        a ~ Normal(0, 1)
        k ~ Categorical(p)
        mu = 20.0 * k - 30.0
        y1 .~ Normal.(mu .+ 0.0 .* x, 0.1)
        y2 .~ Normal.(mu .+ 0.0 .* x, 0.1)
        y3 .~ Normal.(a .+ x, 0.5)
        custom_obs .~ LogDensity.(_pd_nl, a .+ x)
    end
    # Symmetric observations keep P(k=1 | y1, y2) = P(k=2 | y1, y2) = 0.5.
    dfit = marginalize(disc_mixed, :k)(; x, p = [0.5, 0.5]) |
        (; y1 = [0.0, 0.0, 0.0, 0.0], y2 = [0.0, 0.0, 0.0, 0.0], y3 = conc, custom_obs)
    dbuilt = build_kernel(dfit)
    @test keys(predictive_targets(dbuilt, dfit)) == (:y1, :y2, :y3)
    @test_throws ContractValidationError prepare_predictive(dbuilt, dfit)
    qd12 = prepare_predictive(dbuilt, dfit, (:y1, :y2))
    qd13 = prepare_predictive(dbuilt, dfit, (:y1, :y3))
    du = [0.1]
    seen_pos = false
    seen_neg = false
    rng = Xoshiro(77)
    for _ in 1:60
        d = qd12(du, rng)
        @test sign(d.y1[1]) == sign(d.y2[1])
        @test all(sign.(d.y1) .== sign(d.y1[1]))
        @test all(sign.(d.y2) .== sign(d.y1[1]))
        d.y1[1] > 0 ? (seen_pos = true) : (seen_neg = true)
    end
    @test seen_pos && seen_neg
    # Marginal laws for selected dependent + independent responses.
    dlaws = predictive_laws(qd13, du)
    @test dlaws.y1[1] isa MixtureModel
    @test dlaws.y3[1] isa Normal
    # Single-response cut on marginalized scalar discrete port works directly.
    dbi = bound_inputs(dfit)
    dcut1 = Base.invokelatest(ReactiveKernels.prepare, dbuilt.spec;
        have = (:unconstrained, keys(dbi)...), want = predictive_node(dbuilt, :y1), bound = dbi)
    dval1 = Base.invokelatest(dcut1, du)
    @test predictive_laws(dval1, predictive_targets(dbuilt, dfit).y1)[1] isa MixtureModel
    @test length(predictive_draws(dval1, predictive_targets(dbuilt, dfit).y1, Xoshiro(8))) == 4

    # Non-mixed marginalized scalar model: selective (:y1, :y2) matches whole-model bit-for-bit.
    disc_full = @rkppl begin
        k ~ Categorical(p)
        mu = 20.0 * k - 30.0
        y1 .~ Normal.(mu .+ 0.0 .* x, 0.1)
        y2 .~ Normal.(mu .+ 0.0 .* x, 0.1)
    end
    dffit = marginalize(disc_full, :k)(; x, p = [0.5, 0.5]) | (; y1 = zeros(4), y2 = zeros(4))
    dfbuilt = build_kernel(dffit)
    @test prepare_predictive(dfbuilt, dffit, (:y1, :y2))(Float64[], Xoshiro(99)) ==
        prepare_predictive(dfbuilt, dffit)(Float64[], Xoshiro(99))

    # Marginalized integer array model: selected responses share element draws even beside LogDensity.
    arr_mixed = @rkppl begin
        a ~ Normal(0, 1)
        z[1:4] .~ Bernoulli(0.5)
        mu = 20.0 .* z .- 10.0
        y1 .~ Normal.(mu, 0.1)
        y2 .~ Normal.(mu, 0.1)
        custom_obs .~ LogDensity.(_pd_nl, a .+ x)
    end
    afit = marginalize(arr_mixed, :z)(; x) |
        (; y1 = zeros(4), y2 = zeros(4), custom_obs)
    abuilt = build_kernel(afit)
    @test keys(predictive_targets(abuilt, afit)) == (:y1, :y2)
    @test_throws ContractValidationError prepare_predictive(abuilt, afit)
    qa12 = prepare_predictive(abuilt, afit, (:y1, :y2))
    qa1 = prepare_predictive(abuilt, afit, :y1)
    rng_a = Xoshiro(88)
    arr_pos = false
    arr_neg = false
    for _ in 1:25
        d = qa12([0.1], rng_a)
        @test sign.(d.y1) == sign.(d.y2)
        any(>(0), d.y1) && (arr_pos = true)
        any(<(0), d.y1) && (arr_neg = true)
    end
    @test arr_pos && arr_neg
    @test qa1([0.1], Xoshiro(88)).y1 == qa12([0.1], Xoshiro(88)).y1
end
