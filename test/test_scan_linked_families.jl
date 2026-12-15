# Bare `@scan` carried arrays, `@plate` latents, and data columns in linked
# response families (`Poisson`, `Bernoulli`, `Binomial`, and the rest of
# `_VALUE_LINK_FAMILIES`): an unwrapped argument is always read on its own
# rate/probability/mean scale (`IdentityLink`), matching its copy and alias
# twins, while explicit inverse-link wrappers and fused heads keep their link
# scale.
using Distributions: Bernoulli, Beta, BetaBinomial, Binomial, Exponential,
    Gamma, InverseGaussian, LocationScale, LogNormal, NegativeBinomial, Normal,
    Poisson, TDist, Weibull, logpdf
using DifferentiationInterface: AutoEnzyme
using Enzyme
using LogExpFunctions: cexpexp, logistic
using ReactiveKernels
using ReactiveKernelsPPL
using ReactiveKernelsPPL: IdentityLink, LogLink, LogitLink, ProbitLink,
    CloglogLink
using StatsFuns: normcdf
using Test

function _slf_eval(ast, data, obs, u; check_ad::Bool = true)
    saved_data = deepcopy(data)
    saved_obs = deepcopy(obs)
    plan = bind_data(
        lower_rkppl(ast, Tuple(union(keys(data), keys(obs)));
            mod = @__MODULE__, conditioned = Tuple(keys(obs))),
        merge(data, obs))
    built = build_kernel(plan)
    if check_ad
        sampler = @test_logs min_level = Base.CoreLogging.Warn prepare_sampler(
            built, plan, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        grad = similar(u)
        val, _ = sampler_value_and_gradient!(sampler, grad, u)
        grad_out = copy(grad)
    else
        sampler = nothing
        val = Base.invokelatest(prepare_query(built, plan, :sampler), u)
        grad_out = nothing
    end
    @test data == saved_data
    @test obs == saved_obs
    return (; plan, built, sampler, val, grad = grad_out)
end

function _slf_fd(oracle, u; h = cbrt(eps(Float64)))
    return map(eachindex(u)) do i
        up, dn = copy(u), copy(u)
        up[i] += h
        dn[i] -= h
        (oracle(up) - oracle(dn)) / (2h)
    end
end

function _slf_check(res, oracle, u)
    @test res.val ≈ oracle(u) rtol = 1e-11 atol = 1e-12
    if res.grad !== nothing
        @test isapprox(res.grad, _slf_fd(oracle, u); rtol = 1e-5, atol = 1e-7)
    end
end

function _slf_rec_rate(a)
    m = exp.(a)
    s = similar(m)
    s[1] = m[1]
    for t in 2:length(m)
        s[t] = 0.8 * s[t - 1] + m[t]
    end
    return s
end

function _slf_rec_prob(a)
    p = logistic.(a)
    s = similar(p)
    s[1] = p[1]
    for t in 2:length(p)
        s[t] = 0.5 * s[t - 1] + 0.5 * p[t]
    end
    return s
end

_slf_zip_lp(y, r, zi) = y == 0 ? log(zi + (1 - zi) * exp(-r)) :
    log(1 - zi) + logpdf(Poisson(r), y)
_slf_hurdle_lp(y, r, p0) = y == 0 ? log(p0) :
    log(1 - p0) + logpdf(Poisson(r), y) - log(-expm1(-r))
_slf_zib_lp(y, m, p, zi) = y == 0 ? log(zi + (1 - zi) * (1 - p)^m) :
    log(1 - zi) + logpdf(Binomial(m, p), y)
_slf_nb2_lp(y, m, phi) = logpdf(NegativeBinomial(phi, phi / (phi + m)), y)
_slf_bb2_lp(y, m, p, phi) = logpdf(BetaBinomial(m, p * phi, (1 - p) * phi), y)

function _slf_scan_rate_ast(tail)
    body = Expr(:block,
        :(a[1:n] .~ Normal.(0.0, 1.0)),
        :(mu = exp.(a)),
        :(@scan begin
            stock[1] = mu[1]
            for t in 2:n
                stock[t] = 0.8 * stock[t - 1] + mu[t]
            end
        end))
    append!(body.args, tail.head === :block ? tail.args : Any[tail])
    return body
end

function _slf_scan_prob_ast(tail)
    body = Expr(:block,
        :(a[1:n] .~ Normal.(0.0, 1.0)),
        :(p = logistic.(a)),
        :(@scan begin
            q[1] = p[1]
            for t in 2:n
                q[t] = 0.5 * q[t - 1] + 0.5 * p[t]
            end
        end))
    append!(body.args, tail.head === :block ? tail.args : Any[tail])
    return body
end

@testset "linked families over bare model-scope @scan carried arrays match copy and oracle" begin
    for n in (4, 8)
        u = collect(range(-0.4, 0.4; length = n))
        y_cnt = [mod(2t + 1, 5) for t in 1:n]
        y_bin = [mod(t, 2) for t in 1:n]
        y_pos = [0.6 + 0.25t for t in 1:n]
        y_unit = [0.15 + 0.08t for t in 1:n]
        trials = fill(6, n)

        rate_specs = [
            ("Poisson", s -> :(y .~ Poisson.($s)), (; n), (; y = y_cnt),
                s -> sum(logpdf.(Poisson.(s), y_cnt))),
            ("NegativeBinomial2", s -> :(y .~ NegativeBinomial2.($s, 2.0)), (; n), (; y = y_cnt),
                s -> sum(_slf_nb2_lp.(y_cnt, s, 2.0))),
            ("NegativeBinomial", s -> :(y .~ NegativeBinomial.($s, 0.4)), (; n), (; y = y_cnt),
                s -> sum(logpdf.(NegativeBinomial.(s, 0.4), y_cnt))),
            ("HurdlePoisson", s -> :(y .~ HurdlePoisson.($s, 0.2)), (; n), (; y = y_cnt),
                s -> sum(_slf_hurdle_lp.(y_cnt, s, 0.2))),
            ("ZeroInflatedPoisson", s -> :(y .~ ZeroInflatedPoisson.($s, 0.2)), (; n), (; y = y_cnt),
                s -> sum(_slf_zip_lp.(y_cnt, s, 0.2))),
            ("InverseGaussian", s -> :(y .~ InverseGaussian.($s, 2.0)), (; n), (; y = y_pos),
                s -> sum(logpdf.(InverseGaussian.(s, 2.0), y_pos))),
            ("Exponential", s -> :(y .~ Exponential.($s)), (; n), (; y = y_pos),
                s -> sum(logpdf.(Exponential.(s), y_pos))),
            ("Gamma scale", s -> :(y .~ Gamma.(2.0, $s)), (; n), (; y = y_pos),
                s -> sum(logpdf.(Gamma.(2.0, s), y_pos))),
            ("Gamma mean/shape", s -> :(y .~ Gamma.(2.0, $s ./ 2.0)), (; n), (; y = y_pos),
                s -> sum(logpdf.(Gamma.(2.0, s ./ 2.0), y_pos))),
            ("Weibull scale", s -> :(y .~ Weibull.(2.0, $s)), (; n), (; y = y_pos),
                s -> sum(logpdf.(Weibull.(2.0, s), y_pos))),
            ("Normal", s -> :(y .~ Normal.($s, 1.0)), (; n), (; y = y_pos),
                s -> sum(logpdf.(Normal.(s, 1.0), y_pos))),
            ("LogNormal", s -> :(y .~ LogNormal.($s, 1.0)), (; n), (; y = y_pos),
                s -> sum(logpdf.(LogNormal.(s, 1.0), y_pos))),
            ("StudentT", s -> :(y .~ StudentT.(4.0, $s, 1.0)), (; n), (; y = y_pos),
                s -> sum(logpdf.(LocationScale.(s, 1.0, TDist(4.0)), y_pos))),
        ]

        prob_specs = [
            ("Bernoulli", q -> :(b .~ Bernoulli.($q)), (; n), (; b = y_bin),
                q -> sum(logpdf.(Bernoulli.(q), y_bin))),
            ("Binomial", q -> :(k .~ Binomial.(trials, $q)), (; n, trials), (; k = y_cnt),
                q -> sum(logpdf.(Binomial.(trials, q), y_cnt))),
            ("ZeroInflatedBinomial", q -> :(k .~ ZeroInflatedBinomial.(trials, $q, 0.2)), (; n, trials), (; k = y_cnt),
                q -> sum(_slf_zib_lp.(y_cnt, trials, q, 0.2))),
            ("Beta mean", q -> :(y .~ Beta.($q .* 5.0, (1 .- $q) .* 5.0)), (; n), (; y = y_unit),
                q -> sum(logpdf.(Beta.(q .* 5.0, (1 .- q) .* 5.0), y_unit))),
            ("Beta swapped", q -> :(y .~ Beta.((1 .- $q) .* 5.0, $q .* 5.0)), (; n), (; y = y_unit),
                q -> sum(logpdf.(Beta.((1 .- q) .* 5.0, q .* 5.0), y_unit))),
            ("BetaBinomial2", q -> :(k .~ BetaBinomial2.(trials, $q, 5.0)), (; n, trials), (; k = y_cnt),
                q -> sum(_slf_bb2_lp.(y_cnt, trials, q, 5.0))),
        ]

        bare_slot_fams = ("Poisson", "Bernoulli", "Binomial", "ZeroInflatedBinomial")
        for (name, mkresp, data, obs, ll) in rate_specs
            @testset "$name (n=$n)" begin
                oracle(v) = sum(logpdf.(Normal(0.0, 1.0), v)) + ll(_slf_rec_rate(v))
                do_ad = (name in bare_slot_fams) && (n == 4 || name == "Poisson")
                bare = _slf_eval(_slf_scan_rate_ast(mkresp(:stock)), data, obs, u; check_ad = do_ad)
                @test only(bare.plan.responses).link === IdentityLink
                _slf_check(bare, oracle, u)
                if n == 4
                    copy_res = _slf_eval(_slf_scan_rate_ast(Expr(:block, :(rate = stock .+ 0.0), mkresp(:rate))), data, obs, u; check_ad = name == "Poisson")
                    alias_res = _slf_eval(_slf_scan_rate_ast(Expr(:block, :(s2 = stock), mkresp(:s2))), data, obs, u; check_ad = false)
                    @test bare.val ≈ copy_res.val rtol = 1e-13 atol = 1e-14
                    @test bare.val ≈ alias_res.val rtol = 1e-13 atol = 1e-14
                    if copy_res.grad !== nothing
                        @test bare.grad ≈ copy_res.grad rtol = 1e-12 atol = 1e-12
                    end
                end
            end
        end

        for (name, mkresp, data, obs, ll) in prob_specs
            @testset "$name (n=$n)" begin
                oracle(v) = sum(logpdf.(Normal(0.0, 1.0), v)) + ll(_slf_rec_prob(v))
                do_ad = (name in bare_slot_fams) && (n == 4 || name == "Bernoulli")
                bare = _slf_eval(_slf_scan_prob_ast(mkresp(:q)), data, obs, u; check_ad = do_ad)
                @test only(bare.plan.responses).link === IdentityLink
                _slf_check(bare, oracle, u)
                if n == 4
                    copy_res = _slf_eval(_slf_scan_prob_ast(Expr(:block, :(prob = q .+ 0.0), mkresp(:prob))), data, obs, u; check_ad = name == "Bernoulli")
                    alias_res = _slf_eval(_slf_scan_prob_ast(Expr(:block, :(q2 = q), mkresp(:q2))), data, obs, u; check_ad = false)
                    @test bare.val ≈ copy_res.val rtol = 1e-13 atol = 1e-14
                    @test bare.val ≈ alias_res.val rtol = 1e-13 atol = 1e-14
                    if copy_res.grad !== nothing
                        @test bare.grad ≈ copy_res.grad rtol = 1e-12 atol = 1e-12
                    end
                end
            end
        end
    end

    # Retained iteration: increasing n keeps the same emitted scan and plate structure.
    res4 = _slf_eval(_slf_scan_rate_ast(:(y .~ Poisson.(stock))), (; n = 4), (; y = [1, 0, 2, 3]), zeros(4); check_ad = false)
    expr4 = string(Base.remove_linenums!(kernel_expr(res4.plan, res4.built.layout)))
    res12 = _slf_eval(_slf_scan_rate_ast(:(y .~ Poisson.(stock))), (; n = 12), (; y = [mod(t, 4) for t in 1:12]), zeros(12); check_ad = false)
    expr12 = string(Base.remove_linenums!(kernel_expr(res12.plan, res12.built.layout)))
    @test occursin("scan", expr4) && occursin("plate", expr4)
    @test length(split(expr12, '\n')) == length(split(expr4, '\n'))

    # Observation parameter queries report the carried array directly (not exp/logistic of it).
    u6 = collect(range(-0.4, 0.4; length = 6))
    pr = _slf_eval(_slf_scan_rate_ast(:(y .~ Poisson.(stock))), (; n = 6), (; y = [1, 0, 2, 3, 1, 4]), u6; check_ad = false)
    @test Base.invokelatest(prepare_query(pr.built, pr.plan, :observations), u6).y.rate ≈ _slf_rec_rate(u6)
    br = _slf_eval(_slf_scan_prob_ast(:(b .~ Bernoulli.(q))), (; n = 6), (; b = [1, 0, 1, 1, 0, 1]), u6; check_ad = false)
    @test Base.invokelatest(prepare_query(br.built, br.plan, :observations), u6).b.probability ≈ _slf_rec_prob(u6)
    kr = _slf_eval(_slf_scan_prob_ast(:(k .~ Binomial.(trials, q))), (; n = 6, trials = fill(6, 6)), (; k = [1, 0, 2, 3, 1, 4]), u6; check_ad = false)
    @test Base.invokelatest(prepare_query(kr.built, kr.plan, :observations), u6).k.probability ≈ _slf_rec_prob(u6)
end

@testset "explicit links, fused heads, stochastic scans, and out-of-support carried arrays" begin
    n = 5
    u = collect(range(-0.3, 0.3; length = n))
    y_cnt = [1, 0, 2, 3, 1]
    y_bin = [1, 0, 1, 0, 1]
    trials = fill(5, n)

    linked_cases = [
        ("Poisson.(exp.(stock))", _slf_scan_rate_ast(:(y .~ Poisson.(exp.(stock)))),
            (; n), (; y = y_cnt), LogLink, true,
            v -> sum(logpdf.(Normal(0, 1), v)) + sum(logpdf.(Poisson.(exp.(_slf_rec_rate(v))), y_cnt))),
        ("PoissonLog.(stock)", _slf_scan_rate_ast(:(y .~ PoissonLog.(stock))),
            (; n), (; y = y_cnt), LogLink, false,
            v -> sum(logpdf.(Normal(0, 1), v)) + sum(logpdf.(Poisson.(exp.(_slf_rec_rate(v))), y_cnt))),
        ("Bernoulli.(logistic.(q))", _slf_scan_prob_ast(:(b .~ Bernoulli.(logistic.(q)))),
            (; n), (; b = y_bin), LogitLink, true,
            v -> sum(logpdf.(Normal(0, 1), v)) + sum(logpdf.(Bernoulli.(logistic.(_slf_rec_prob(v))), y_bin))),
        ("BernoulliLogit.(q)", _slf_scan_prob_ast(:(b .~ BernoulliLogit.(q))),
            (; n), (; b = y_bin), LogitLink, false,
            v -> sum(logpdf.(Normal(0, 1), v)) + sum(logpdf.(Bernoulli.(logistic.(_slf_rec_prob(v))), y_bin))),
        ("Bernoulli.(normcdf.(q))", _slf_scan_prob_ast(:(b .~ Bernoulli.(normcdf.(q)))),
            (; n), (; b = y_bin), ProbitLink, false,
            v -> sum(logpdf.(Normal(0, 1), v)) + sum(logpdf.(Bernoulli.(normcdf.(_slf_rec_prob(v))), y_bin))),
        ("Bernoulli.(cexpexp.(q))", _slf_scan_prob_ast(:(b .~ Bernoulli.(cexpexp.(q)))),
            (; n), (; b = y_bin), CloglogLink, false,
            v -> sum(logpdf.(Normal(0, 1), v)) + sum(logpdf.(Bernoulli.(cexpexp.(_slf_rec_prob(v))), y_bin))),
        ("Binomial.(trials, logistic.(q))", _slf_scan_prob_ast(:(k .~ Binomial.(trials, logistic.(q)))),
            (; n, trials), (; k = y_cnt), LogitLink, false,
            v -> sum(logpdf.(Normal(0, 1), v)) + sum(logpdf.(Binomial.(trials, logistic.(_slf_rec_prob(v))), y_cnt))),
        ("BinomialLogit.(trials, q)", _slf_scan_prob_ast(:(k .~ BinomialLogit.(trials, q))),
            (; n, trials), (; k = y_cnt), LogitLink, true,
            v -> sum(logpdf.(Normal(0, 1), v)) + sum(logpdf.(Binomial.(trials, logistic.(_slf_rec_prob(v))), y_cnt))),
    ]
    for (name, ast, data, obs, want_link, do_ad, oracle) in linked_cases
        @testset "$name" begin
            res = _slf_eval(ast, data, obs, u; check_ad = do_ad)
            @test only(res.plan.responses).link === want_link
            _slf_check(res, oracle, u)
        end
    end

    # Stochastic scan carried arrays observed directly on rate/probability scale.
    stoch_poisson = quote
        @scan begin
            h[1] ~ Exponential(1.0)
            for t in 2:n
                h[t] ~ LogNormal(log(h[t - 1]), 0.3)
            end
        end
        y .~ Poisson.(h)
    end
    res_sp = _slf_eval(stoch_poisson, (; n), (; y = y_cnt), u)
    @test only(res_sp.plan.responses).link === IdentityLink
    _slf_check(res_sp, function (v)
        h = exp.(v)
        lp = logpdf(Exponential(1.0), h[1]) + sum(v)
        for t in 2:n
            lp += logpdf(LogNormal(log(h[t - 1]), 0.3), h[t])
        end
        return lp + sum(logpdf.(Poisson.(h), y_cnt))
    end, u)

    stoch_bern = quote
        @scan begin
            q[1] ~ Beta(2.0, 2.0)
            for t in 2:n
                z ~ Beta(2.0, 2.0)
                q[t] = 0.5 * q[t - 1] + 0.5 * z
            end
        end
        b .~ Bernoulli.(q)
    end
    res_sb = _slf_eval(stoch_bern, (; n), (; b = y_bin), u)
    @test only(res_sb.plan.responses).link === IdentityLink
    _slf_check(res_sb, function (v)
        z = logistic.(v)
        jac = sum(log.(z) .+ log.(1 .- z))
        lp = sum(logpdf.(Beta(2.0, 2.0), z)) + jac
        q = similar(z)
        q[1] = z[1]
        for t in 2:n
            q[t] = 0.5 * q[t - 1] + 0.5 * z[t]
        end
        return lp + sum(logpdf.(Bernoulli.(q), y_bin))
    end, u)

    # Out-of-support carried values score -Inf instead of silently applying exp/logistic.
    neg_rate = quote
        a ~ Normal(0.0, 1.0)
        @scan begin
            s[1] = a
            for t in 2:n
                s[t] = 0.5 * s[t - 1] + a
            end
        end
        y .~ Poisson.(s)
    end
    plan_nr = bind_data(lower_rkppl(neg_rate, (:n, :y); mod = @__MODULE__, conditioned = (:y,)), (; n = 3, y = [1, 2, 0]))
    @test Base.invokelatest(prepare_query(build_kernel(plan_nr), plan_nr, :sampler), [-0.5]) == -Inf

    bad_prob = quote
        a ~ Normal(0.0, 1.0)
        @scan begin
            q[1] = a
            for t in 2:n
                q[t] = q[t - 1] + a
            end
        end
        b .~ Bernoulli.(q)
    end
    plan_bp = bind_data(lower_rkppl(bad_prob, (:n, :b); mod = @__MODULE__, conditioned = (:b,)), (; n = 3, b = [1, 0, 1]))
    @test Base.invokelatest(prepare_query(build_kernel(plan_bp), plan_bp, :sampler), [0.6]) == -Inf
end

@testset "bare @plate latents and bound data columns in Poisson, Bernoulli, Binomial" begin
    n = 5
    u = collect(range(-0.3, 0.3; length = n))
    y_cnt = [1, 0, 2, 3, 1]
    y_bin = [1, 0, 1, 0, 1]
    trials = fill(6, n)

    # @plate latents read bare outside and inside the @plate.
    for (name, ast) in (
        ("outer Poisson.(lam)", quote
            @plate for i in 1:n
                lam[i] ~ Exponential(1.0)
            end
            y .~ Poisson.(lam)
        end),
        ("in-cell y[i] ~ Poisson(lam[i])", quote
            @plate for i in eachindex(y)
                lam[i] ~ Exponential(1.0)
                y[i] ~ Poisson(lam[i])
            end
        end),
    )
        @testset "plate latent: $name" begin
            data = name == "outer Poisson.(lam)" ? (; n) : NamedTuple()
            res = _slf_eval(ast, data, (; y = y_cnt), u)
            @test only(res.plan.responses).link === IdentityLink
            _slf_check(res, v -> sum(logpdf.(Exponential(1.0), exp.(v)) .+ v) +
                sum(logpdf.(Poisson.(exp.(v)), y_cnt)), u)
        end
    end

    for (name, ast) in (
        ("outer Bernoulli.(q)", quote
            @plate for i in 1:n
                q[i] ~ Beta(2.0, 2.0)
            end
            b .~ Bernoulli.(q)
        end),
        ("in-cell b[i] ~ Bernoulli(q[i])", quote
            @plate for i in eachindex(b)
                q[i] ~ Beta(2.0, 2.0)
                b[i] ~ Bernoulli(q[i])
            end
        end),
    )
        @testset "plate latent: $name" begin
            data = name == "outer Bernoulli.(q)" ? (; n) : NamedTuple()
            res = _slf_eval(ast, data, (; b = y_bin), u)
            @test only(res.plan.responses).link === IdentityLink
            _slf_check(res, function (v)
                q = logistic.(v)
                sum(logpdf.(Beta(2.0, 2.0), q) .+ log.(q) .+ log.(1 .- q)) +
                    sum(logpdf.(Bernoulli.(q), y_bin))
            end, u)
        end
    end

    for (name, ast) in (
        ("outer Binomial.(trials, q)", quote
            @plate for i in 1:n
                q[i] ~ Beta(2.0, 2.0)
            end
            k .~ Binomial.(trials, q)
        end),
        ("in-cell k[i] ~ Binomial(trials[i], q[i])", quote
            @plate for i in eachindex(k)
                q[i] ~ Beta(2.0, 2.0)
                k[i] ~ Binomial(trials[i], q[i])
            end
        end),
    )
        @testset "plate latent: $name" begin
            data = name == "outer Binomial.(trials, q)" ? (; n, trials) : (; trials)
            res = _slf_eval(ast, data, (; k = y_cnt), u)
            @test only(res.plan.responses).link === IdentityLink
            _slf_check(res, function (v)
                q = logistic.(v)
                sum(logpdf.(Beta(2.0, 2.0), q) .+ log.(q) .+ log.(1 .- q)) +
                    sum(logpdf.(Binomial.(trials, q), y_cnt))
            end, u)
        end
    end

    # Bare bound data columns match their named twins and Distributions oracles.
    # The response reads only data; the scalar observation `seen` reads `a`, so
    # `a` is the one parameter, with its prior.
    r_data = [0.8, 1.5, 2.2, 1.1, 3.0]
    p_data = [0.2, 0.7, 0.4, 0.85, 0.5]
    u1 = [0.25]
    for (name, bare_ast, named_ast, data, obs, ll) in (
        ("Poisson data",
            :(begin a ~ Normal(0, 1); y .~ Poisson.(r_data); seen ~ Normal(a, 1.0) end),
            :(begin a ~ Normal(0, 1); r = r_data; y .~ Poisson.(r); seen ~ Normal(a, 1.0) end),
            (; r_data), (; y = y_cnt, seen = 0.5), sum(logpdf.(Poisson.(r_data), y_cnt))),
        ("Bernoulli data",
            :(begin a ~ Normal(0, 1); b .~ Bernoulli.(p_data); seen ~ Normal(a, 1.0) end),
            :(begin a ~ Normal(0, 1); p = p_data; b .~ Bernoulli.(p); seen ~ Normal(a, 1.0) end),
            (; p_data), (; b = y_bin, seen = 0.5), sum(logpdf.(Bernoulli.(p_data), y_bin))),
        ("Binomial data",
            :(begin a ~ Normal(0, 1); k .~ Binomial.(trials, p_data); seen ~ Normal(a, 1.0) end),
            :(begin a ~ Normal(0, 1); p = p_data; k .~ Binomial.(trials, p); seen ~ Normal(a, 1.0) end),
            (; trials, p_data), (; k = y_cnt, seen = 0.5), sum(logpdf.(Binomial.(trials, p_data), y_cnt))),
    )
        @testset "data column: $name" begin
            bare = _slf_eval(bare_ast, data, obs, u1)
            named = _slf_eval(named_ast, data, obs, u1; check_ad = false)
            @test only(bare.plan.responses).link === IdentityLink
            oracle(v) = logpdf(Normal(0, 1), only(v)) + ll +
                logpdf(Normal(only(v), 1.0), 0.5)
            _slf_check(bare, oracle, u1)
            @test bare.val ≈ named.val rtol = 1e-13 atol = 1e-14
        end
    end
end
