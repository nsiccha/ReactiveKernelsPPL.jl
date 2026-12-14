# Per-row / plate cell inverse-link folding and `_ppl_logistic` lazy cell
# broadcast composition (snag `per-row-logit-li-5719e8c2`). Self-contained:
# runs standalone as well as under runtests.jl.
using DifferentiationInterface: AutoEnzyme
using Distributions: Exponential, Normal, logpdf
using Enzyme
using ReactiveKernels
using ReactiveKernelsPPL
using ReactiveKernelsPPL: BetaBinomial2Fam, BetaLogitFam, GammaLogFam,
    LogLink, LogitLink, PPLGeneratedModels, ScalePredictorRef
using SpecialFunctions: loggamma
using Test

function _plf_sampler(model, data, obs, u)
    plan = model(; data...) | obs
    built = build_kernel(plan)
    sampler = prepare_sampler(built, plan, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    return (; plan, built, sampler)
end

function _plf_valgrad(s, u)
    g = similar(u)
    v, _ = sampler_value_and_gradient!(s.sampler, g, u)
    return v, g
end

_plf_structure(program) = [(e.kind, e.depth) for e in recipe_inventory(program)
    if e.kind !== :ordinary]

# Independent BigFloat oracles + central differences for extreme tails where
# Float64 probability-space evaluations overflow or underflow.
function _plf_bf_grad(f, u::Vector{Float64})
    h = BigFloat(1e-20)
    ub = BigFloat.(u)
    return [begin
        up, dn = copy(ub), copy(ub)
        up[k] += h
        dn[k] -= h
        Float64((f(up) - f(dn)) / (2h))
    end for k in eachindex(ub)]
end

function _plf_bf_normal_prior(x::BigFloat, mu::Real, sd::Real)
    s = BigFloat(sd)
    return -BigFloat(0.5) * log(2 * BigFloat(pi)) - log(s) -
        BigFloat(0.5) * ((x - BigFloat(mu)) / s)^2
end

# Unconstrained u = log(x) for x ~ Exponential(1): logpdf(Exp(1), exp(u)) + u = -exp(u) + u.
_plf_bf_exp1_unconstrained(u::BigFloat) = -exp(u) + u

function _plf_bf_bb_logit(y::Integer, n::Integer, eta::BigFloat, phi::BigFloat)
    p = inv(one(BigFloat) + exp(-eta))
    q = inv(one(BigFloat) + exp(eta))
    a, b = p * phi, q * phi
    yn, ny = BigFloat(y), BigFloat(n - y)
    nb = BigFloat(n)
    return loggamma(nb + 1) - loggamma(yn + 1) - loggamma(ny + 1) +
        loggamma(yn + a) + loggamma(ny + b) - loggamma(nb + a + b) -
        (loggamma(a) + loggamma(b) - loggamma(a + b))
end

function _plf_bf_normal_logsd(y::Real, mu::BigFloat, ls::BigFloat)
    r = (BigFloat(y) - mu) * exp(-ls)
    return -BigFloat(0.5) * log(2 * BigFloat(pi)) - ls - BigFloat(0.5) * r * r
end

function _plf_bf_gamma_logmu(y::Real, alpha::BigFloat, lmu::BigFloat)
    yb = BigFloat(y)
    return alpha * (log(alpha) - lmu) - loggamma(alpha) +
        (alpha - 1) * log(yb) - yb * alpha * exp(-lmu)
end

function _plf_bf_beta_logit(y::Real, eta::BigFloat, phi::BigFloat)
    p = inv(one(BigFloat) + exp(-eta))
    q = inv(one(BigFloat) + exp(eta))
    a, b = p * phi, q * phi
    yb = BigFloat(y)
    return (a - 1) * log(yb) + (b - 1) * log(one(BigFloat) - yb) -
        (loggamma(a) + loggamma(b) - loggamma(a + b))
end

@testset "per-row BetaBinomial2 logit-link folding matches flat across extreme tails" begin
    d = [[0.0, 0.1, 0.2, 0.3], [0.0, 0.2, 0.4, 0.6], [-0.1, 0.1, 0.3, 0.5]]
    trials = [[10, 12, 8, 15], [9, 11, 13, 7], [6, 14, 10, 12]]
    counts = [[5, 6, 4, 9], [4, 7, 8, 3], [3, 8, 6, 7]]
    alld = reduce(vcat, d)
    alltrials = reduce(vcat, trials)
    allcounts = reduce(vcat, counts)

    row_model = @rkppl begin
        b ~ Normal(0.0, 10.0)
        @plate for i in eachindex(d)
            argeta[i] = b .+ d[i]
        end
        @plate for i in eachindex(counts)
            counts[i] .~ BetaBinomial2.(trials[i], logistic.(argeta[i]), 5.0)
        end
    end

    flat_model = @rkppl begin
        b ~ Normal(0.0, 10.0)
        eta = b .+ alld
        allcounts .~ BetaBinomial2.(alltrials, logistic.(eta), 5.0)
    end

    saved_d, saved_trials, saved_counts = deepcopy(d), deepcopy(trials), deepcopy(counts)
    s_row = _plf_sampler(row_model, (; d, trials), (; counts), [0.0])
    s_flat = _plf_sampler(flat_model, (; alld, alltrials), (; allcounts), [0.0])

    r = only(s_row.plan.responses)
    @test r.family === BetaBinomial2Fam
    @test r.link === LogitLink
    ksrc = sprint(show, kernel_expr(s_row.plan, s_row.built.layout))
    @test !occursin("_ppl_logistic", ksrc)
    @test !occursin("_ppl_complement", ksrc)

    for bval in (-45.0, -38.0, -30.0, 0.0, 1.5, 30.0, 36.0, 38.0, 45.0)
        vr, gr = _plf_valgrad(s_row, [bval])
        vf, gf = _plf_valgrad(s_flat, [bval])
        @test isfinite(vr) && all(isfinite, gr)
        @test isapprox(vr, vf; atol = 1e-12, rtol = 1e-12)
        @test isapprox(gr, gf; atol = 1e-12, rtol = 1e-12)
    end

    # Posterior queries remain finite and match flat at b = 45.0.
    for qname in (:likelihood, :pointwise, :observations)
        qr = Base.invokelatest(prepare_query(s_row.built, s_row.plan, qname), [45.0])
        qf = Base.invokelatest(prepare_query(s_flat.built, s_flat.plan, qname), [45.0])
        if qname === :likelihood
            @test isfinite(qr) && isapprox(qr, qf; atol = 1e-12, rtol = 1e-12)
        elseif qname === :pointwise
            @test all(isfinite, reduce(vcat, qr.counts))
            @test reduce(vcat, qr.counts) ≈ qf.allcounts atol = 1e-12 rtol = 1e-12
        else
            @test reduce(vcat, qr.counts.trials) == qf.allcounts.trials
            @test all(isfinite, reduce(vcat, qr.counts.alpha))
            @test all(isfinite, reduce(vcat, qr.counts.beta))
            @test reduce(vcat, qr.counts.alpha) ≈ qf.allcounts.alpha atol = 1e-12 rtol = 1e-12
            @test reduce(vcat, qr.counts.beta) ≈ qf.allcounts.beta atol = 1e-12 rtol = 1e-12
        end
    end

    @test isequal(d, saved_d) && isequal(trials, saved_trials) && isequal(counts, saved_counts)
end

@testset "dotted plate link folding shapes: aliases, same-plate, empty rows, shared/per-group scalars" begin
    d = [[0.0, 0.1], Float64[], [0.2, -0.1, 0.3]]
    trials = [[10, 12], Int[], [8, 9, 11]]
    counts = [[5, 7], Int[], [4, 5, 6]]

    oracle_rows(u) = _plf_bf_normal_prior(u[1], 0, 10) +
        sum(_plf_bf_bb_logit(counts[i][j], trials[i][j], u[1] + BigFloat(d[i][j]), BigFloat(5))
            for i in eachindex(counts) for j in eachindex(counts[i]))
    v45 = Float64(oracle_rows([BigFloat(45.0)]))
    g45 = _plf_bf_grad(oracle_rows, [45.0])

    # Cell local alias + multi-step alias + same-plate definition + empty rows.
    for model in (
        (@rkppl begin
            b ~ Normal(0.0, 10.0)
            @plate for i in eachindex(d)
                argeta[i] = b .+ d[i]
            end
            @plate for i in eachindex(counts)
                p = logistic.(argeta[i])
                q = p
                counts[i] .~ BetaBinomial2.(trials[i], q, 5.0)
            end
        end),
        (@rkppl begin
            b ~ Normal(0.0, 10.0)
            @plate for i in eachindex(counts)
                argeta[i] = b .+ d[i]
                counts[i] .~ BetaBinomial2.(trials[i], logistic.(argeta[i]), 5.0)
            end
        end),
        (@rkppl begin
            b ~ Normal(0.0, 10.0)
            @plate for i in eachindex(counts)
                p[i] = logistic.(b .+ d[i])
                counts[i] .~ BetaBinomial2.(trials[i], p[i], 5.0)
            end
        end),
    )
        s = _plf_sampler(model, (; d, trials), (; counts), [0.0])
        @test only(s.plan.responses).link === LogitLink
        v, g = _plf_valgrad(s, [45.0])
        @test isfinite(v) && all(isfinite, g)
        @test isapprox(v, v45; atol = 1e-11, rtol = 1e-11)
        @test isapprox(g, g45; atol = 1e-11, rtol = 1e-11)
    end

    # Shared scalar under dotted and undotted logistic.
    oracle_scalar(u) = _plf_bf_normal_prior(u[1], 0, 10) +
        sum(_plf_bf_bb_logit(counts[i][j], trials[i][j], u[1], BigFloat(5))
            for i in eachindex(counts) for j in eachindex(counts[i]))
    vs45 = Float64(oracle_scalar([BigFloat(45.0)]))
    gs45 = _plf_bf_grad(oracle_scalar, [45.0])
    for model in (
        (@rkppl begin
            b ~ Normal(0.0, 10.0)
            @plate for i in eachindex(counts)
                counts[i] .~ BetaBinomial2.(trials[i], logistic.(b), 5.0)
            end
        end),
        (@rkppl begin
            b ~ Normal(0.0, 10.0)
            @plate for i in eachindex(counts)
                counts[i] .~ BetaBinomial2.(trials[i], logistic(b), 5.0)
            end
        end),
    )
        s = _plf_sampler(model, (; trials), (; counts), [0.0])
        @test only(s.plan.responses).link === LogitLink
        v, g = _plf_valgrad(s, [45.0])
        @test isfinite(v) && all(isfinite, g)
        @test isapprox(v, vs45; atol = 1e-11, rtol = 1e-11)
        @test isapprox(g, gs45; atol = 1e-11, rtol = 1e-11)
    end

    # Per-group scalar under undotted logistic.
    dose = [0.1, 0.2, 0.3]
    oracle_grp(u) = _plf_bf_normal_prior(u[1], 0, 10) +
        sum(_plf_bf_bb_logit(counts[i][j], trials[i][j], u[1] + BigFloat(dose[i]), BigFloat(5))
            for i in eachindex(counts) for j in eachindex(counts[i]))
    row_grp = @rkppl begin
        b ~ Normal(0.0, 10.0)
        @plate for i in eachindex(counts)
            counts[i] .~ BetaBinomial2.(trials[i], logistic(b + dose[i]), 5.0)
        end
    end
    s_rg = _plf_sampler(row_grp, (; trials, dose), (; counts), [0.0])
    @test only(s_rg.plan.responses).link === LogitLink
    vrg, grg = _plf_valgrad(s_rg, [45.0])
    @test isfinite(vrg) && all(isfinite, grg)
    @test isapprox(vrg, Float64(oracle_grp([BigFloat(45.0)])); atol = 1e-11, rtol = 1e-11)
    @test isapprox(grg, _plf_bf_grad(oracle_grp, [45.0]); atol = 1e-11, rtol = 1e-11)

    # Structure invariance as outer and inner sizes grow (runtime plates retained).
    row_model = @rkppl begin
        b ~ Normal(0.0, 10.0)
        @plate for i in eachindex(d)
            argeta[i] = b .+ d[i]
        end
        @plate for i in eachindex(counts)
            counts[i] .~ BetaBinomial2.(trials[i], logistic.(argeta[i]), 5.0)
        end
    end
    mk(sizes) = (
        d = [Float64[0.1 * j for j in 1:k] for k in sizes],
        trials = [Int[8 + j for j in 1:k] for k in sizes],
        counts = [Int[4 for _ in 1:k] for k in sizes],
    )
    small = mk((3, 0, 2, 1))
    large = mk((0, 4, 2, 5, 1, 3, 0, 2, 6, 1, 2, 3))
    plan_s = row_model(; d = small.d, trials = small.trials) | (; counts = small.counts)
    plan_l = row_model(; d = large.d, trials = large.trials) | (; counts = large.counts)
    built_s = build_kernel(plan_s)
    built_l = build_kernel(plan_l)
    @test (:plate, 1) in _plf_structure(built_s.spec)
    @test _plf_structure(built_s.spec) == _plf_structure(built_l.spec)
    @test _plf_structure(prepare_query(built_s, plan_s, :likelihood)) ==
        _plf_structure(prepare_query(built_l, plan_l, :likelihood))
end

@testset "auxiliary links and compound Gamma/Beta folding in plate cells" begin
    # Modeled precision under exp. over partial range 2:3.
    d = [[0.0, 0.1], [0.2, 0.3], [-0.1, 0.4], [0.5, 0.6]]
    z = [[0.1, -0.2], [0.3, 0.0], [-0.4, 0.2], [0.5, -0.1]]
    trials = [[10, 12], [9, 11], [8, 13], [7, 10]]
    counts = [[5, 6], [4, 7], [3, 8], [2, 5]]
    row_aux = @rkppl begin
        b ~ Normal(0.0, 10.0)
        c ~ Normal(0.0, 2.0)
        @plate for i in 2:3
            counts[i] .~ BetaBinomial2.(trials[i], logistic.(b .+ d[i]), exp.(c .+ z[i]))
        end
    end
    oracle_aux(u) = _plf_bf_normal_prior(u[1], 0, 10) + _plf_bf_normal_prior(u[2], 0, 2) +
        sum(_plf_bf_bb_logit(counts[i][j], trials[i][j], u[1] + BigFloat(d[i][j]),
                exp(u[2] + BigFloat(z[i][j])))
            for i in 2:3 for j in eachindex(counts[i]))
    s_ra = _plf_sampler(row_aux, (; d, z, trials), (; counts), [0.0, 0.0])
    r = only(s_ra.plan.responses)
    @test r.link === LogitLink
    @test r.scale isa ScalePredictorRef && r.scale.link === LogLink
    vra, gra = _plf_valgrad(s_ra, [45.0, 1.2])
    @test isfinite(vra) && all(isfinite, gra)
    @test isapprox(vra, Float64(oracle_aux([BigFloat(45.0), BigFloat(1.2)])); atol = 1e-11, rtol = 1e-11)
    @test isapprox(gra, _plf_bf_grad(oracle_aux, [45.0, 1.2]); atol = 1e-11, rtol = 1e-11)

    # Normal log-scale under extreme tail (log_sd = +800 overflows exp(800) == Inf
    # without folding into log_scale, while the log-scale density stays finite).
    x = [[0.1, 0.2], [0.3, -0.1, 0.4]]
    y = [[0.15, 0.25], [0.35, -0.05, 0.45]]
    row_norm = @rkppl begin
        a ~ Normal(0.0, 10.0)
        ls ~ Normal(0.0, 1000.0)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(a .+ x[i], exp.(ls .+ 0.0 .* x[i]))
        end
    end
    oracle_norm(u) = _plf_bf_normal_prior(u[1], 0, 10) + _plf_bf_normal_prior(u[2], 0, 1000) +
        sum(_plf_bf_normal_logsd(y[i][j], u[1] + BigFloat(x[i][j]), u[2])
            for i in eachindex(y) for j in eachindex(y[i]))
    s_rn = _plf_sampler(row_norm, (; x), (; y), [0.0, 0.0])
    @test only(s_rn.plan.responses).scale isa ScalePredictorRef
    @test only(s_rn.plan.responses).scale.link === LogLink
    vrn, grn = _plf_valgrad(s_rn, [0.1, 800.0])
    @test isfinite(vrn) && all(isfinite, grn)
    @test isapprox(vrn, Float64(oracle_norm([BigFloat(0.1), BigFloat(800.0)])); atol = 1e-10, rtol = 1e-10)
    @test isapprox(grn, _plf_bf_grad(oracle_norm, [0.1, 800.0]); atol = 1e-10, rtol = 1e-10)

    # Data-only per-row scale under exp. stays in the cell plate.
    sd_log = [[0.1, -0.2], [0.3, 0.0, -0.1]]
    row_dscale = @rkppl begin
        a ~ Normal(0.0, 2.0)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(a .+ x[i], exp.(sd_log[i]))
        end
    end
    oracle_dscale(u) = _plf_bf_normal_prior(u[1], 0, 2) +
        sum(_plf_bf_normal_logsd(y[i][j], u[1] + BigFloat(x[i][j]), BigFloat(sd_log[i][j]))
            for i in eachindex(y) for j in eachindex(y[i]))
    s_rd = _plf_sampler(row_dscale, (; x, sd_log), (; y), [0.2])
    @test only(s_rd.plan.responses).scale isa ScalePredictorRef
    vrd, grd = _plf_valgrad(s_rd, [0.2])
    @test isapprox(vrd, Float64(oracle_dscale([BigFloat(0.2)])); atol = 1e-12, rtol = 1e-12)
    @test isapprox(grd, _plf_bf_grad(oracle_dscale, [0.2]); atol = 1e-12, rtol = 1e-12)

    # Compound Gamma mean-shape at a = 800 (exp(800) overflows without folding).
    pos = [[1.2, 2.5], [0.8, 1.9, 3.1]]
    row_gamma = @rkppl begin
        a ~ Normal(0.0, 1000.0)
        alpha ~ Exponential(1.0)
        @plate for i in eachindex(pos)
            pos[i] .~ Gamma.(alpha, exp.(a .+ x[i]) ./ alpha)
        end
    end
    oracle_gamma(u) = _plf_bf_normal_prior(u[1], 0, 1000) + _plf_bf_exp1_unconstrained(u[2]) +
        sum(_plf_bf_gamma_logmu(pos[i][j], exp(u[2]), u[1] + BigFloat(x[i][j]))
            for i in eachindex(pos) for j in eachindex(pos[i]))
    s_rg = _plf_sampler(row_gamma, (; x), (; pos), [0.0, 0.0])
    @test only(s_rg.plan.responses).family === GammaLogFam
    @test only(s_rg.plan.responses).link === LogLink
    vrg, grg = _plf_valgrad(s_rg, [800.0, 0.5])
    @test isfinite(vrg) && all(isfinite, grg)
    @test isapprox(vrg, Float64(oracle_gamma([BigFloat(800.0), BigFloat(0.5)])); atol = 1e-10, rtol = 1e-10)
    @test isapprox(grg, _plf_bf_grad(oracle_gamma, [800.0, 0.5]); atol = 1e-10, rtol = 1e-10)

    # Compound Beta mean-precision (inline and aliased) at a = 45.
    unit = [[0.2, 0.7], [0.4, 0.6, 0.8]]
    oracle_beta(u) = _plf_bf_normal_prior(u[1], 0, 10) + _plf_bf_exp1_unconstrained(u[2]) +
        sum(_plf_bf_beta_logit(unit[i][j], u[1] + BigFloat(x[i][j]), exp(u[2]))
            for i in eachindex(unit) for j in eachindex(unit[i]))
    vfb = Float64(oracle_beta([BigFloat(45.0), BigFloat(0.7)]))
    gfb = _plf_bf_grad(oracle_beta, [45.0, 0.7])
    for row_beta in (
        (@rkppl begin
            a ~ Normal(0.0, 10.0)
            phi ~ Exponential(1.0)
            @plate for i in eachindex(unit)
                unit[i] .~ Beta.(logistic.(a .+ x[i]) .* phi, (1 .- logistic.(a .+ x[i])) .* phi)
            end
        end),
        (@rkppl begin
            a ~ Normal(0.0, 10.0)
            phi ~ Exponential(1.0)
            @plate for i in eachindex(unit)
                p = logistic.(a .+ x[i])
                unit[i] .~ Beta.(p .* phi, (1 .- p) .* phi)
            end
        end),
    )
        s_rb = _plf_sampler(row_beta, (; x), (; unit), [0.0, 0.0])
        rb = only(s_rb.plan.responses)
        @test rb.family === BetaLogitFam && rb.link === LogitLink
        vrb, grb = _plf_valgrad(s_rb, [45.0, 0.7])
        @test isfinite(vrb) && all(isfinite, grb)
        @test isapprox(vrb, vfb; atol = 1e-10, rtol = 1e-10)
        @test isapprox(grb, gfb; atol = 1e-10, rtol = 1e-10)
    end
end

@testset "Julia semantics: undotted scalar-only links refused, matrix exp preserved" begin
    d = [[0.0, 0.1], [0.2, 0.3]]
    trials = [[10, 12], [8, 9]]
    counts = [[5, 6], [4, 5]]
    # refused: undotted `logistic` on a vector inside a dotted cell takes a number in Julia.
    bad_undotted = @rkppl begin
        b ~ Normal(0.0, 1.0)
        @plate for i in eachindex(counts)
            counts[i] .~ BetaBinomial2.(trials[i], logistic(b .+ d[i]), 5.0)
        end
    end
    @test_throws "logistic(::Vector{Float64})" bad_undotted(; d, trials) | (; counts)

    # Undotted `exp(M[i])` on square matrices is matrix exponential, not elementwise log link.
    Mp = [[0.1 0.3; 0.2 0.1], [0.2 0.1; 0.4 0.3]]
    Yp = [exp(m) .+ 0.05 for m in Mp]
    mat_model = @rkppl begin
        s ~ Exponential(1.0)
        @plate for i in eachindex(Y)
            Y[i] .~ Normal.(0.0, exp(M[i]))
        end
    end
    plan_mp = mat_model(; M = Mp) | (; Y = Yp)
    @test !(only(plan_mp.responses).scale isa ScalePredictorRef)
    built_mp = build_kernel(plan_mp)
    lik_mp = Base.invokelatest(prepare_query(built_mp, plan_mp, :likelihood), [0.0])
    expected_mp = sum(sum(logpdf.(Normal.(0.0, exp(Mp[i])), Yp[i])) for i in eachindex(Mp))
    wrong_ew = sum(sum(logpdf.(Normal.(0.0, exp.(Mp[i])), Yp[i])) for i in eachindex(Mp))
    @test isapprox(lik_mp, expected_mp; rtol = 1e-12)
    @test !isapprox(lik_mp, wrong_ew; rtol = 1e-3)
end

@testset "_ppl_logistic purity, Enzyme tail gradients, and O(1) per-row allocations" begin
    eff = Base.infer_effects(PPLGeneratedModels._ppl_logistic, (Float64,))
    @test Core.Compiler.is_foldable(eff)
    @test Core.Compiler.is_nothrow(eff)
    bc = Base.Broadcast.broadcasted(PPLGeneratedModels._ppl_logistic, Float64[1.0, 2.0])
    @test ReactiveKernels._cell_broadcast_composable(bc)
    @test_throws MethodError PPLGeneratedModels._ppl_logistic([1.0, 2.0])

    # Primal and Enzyme Reverse gradient exact and finite across extreme tails.
    for x in (-800.0, -45.0, -36.0, -1.5, 0.0, 1.5, 36.0, 45.0, 800.0)
        p = PPLGeneratedModels._ppl_logistic(x)
        g = first(Enzyme.autodiff(Enzyme.Reverse, PPLGeneratedModels._ppl_logistic, Active, Active(x))[1])
        @test isfinite(p) && isfinite(g)
        @test isapprox(g, p * (1.0 - p); atol = 1e-15, rtol = 1e-12)
    end
    @test PPLGeneratedModels._ppl_logistic(Inf) == 1.0
    @test PPLGeneratedModels._ppl_logistic(-Inf) == 0.0
    @test isnan(PPLGeneratedModels._ppl_logistic(NaN))

    # Constant O(1) allocation as outer row count scales from 20 to 163 for both
    # folded BetaBinomial2 and materialized Normal.(logistic.(argeta[i]), 1.0).
    bb_model = @rkppl begin
        b ~ Normal(0.0, 10.0)
        @plate for i in eachindex(d)
            argeta[i] = b .+ d[i]
        end
        @plate for i in eachindex(counts)
            counts[i] .~ BetaBinomial2.(trials[i], logistic.(argeta[i]), 5.0)
        end
    end
    norm_model = @rkppl begin
        b ~ Normal(0.0, 10.0)
        @plate for i in eachindex(d)
            argeta[i] = b .+ d[i]
        end
        @plate for i in eachindex(y)
            y[i] .~ Normal.(logistic.(argeta[i]), 1.0)
        end
    end
    function alloc_bytes(model, data, obs, u)
        s = _plf_sampler(model, data, obs, u)
        g = similar(u)
        sampler_value_and_gradient!(s.sampler, g, u)
        sampler_value_and_gradient!(s.sampler, g, u)
        return @allocated sampler_value_and_gradient!(s.sampler, g, u)
    end
    bb_bytes = Int[]
    norm_bytes = Int[]
    for nrows in (20, 163)
        d = [Float64[0.01 * i + 0.1 * j for j in 1:7] for i in 1:nrows]
        trials = [fill(10, 7) for _ in 1:nrows]
        counts = [Int[mod(i + j, 10) for j in 1:7] for i in 1:nrows]
        y = [Float64[0.5 + 0.01 * j for j in 1:7] for _ in 1:nrows]
        push!(bb_bytes, alloc_bytes(bb_model, (; d, trials), (; counts), [1.5]))
        push!(norm_bytes, alloc_bytes(norm_model, (; d), (; y), [1.5]))
    end
    @test allequal(bb_bytes)
    @test allequal(norm_bytes)
end
