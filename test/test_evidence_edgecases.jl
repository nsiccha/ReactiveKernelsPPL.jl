using Test, ReactiveKernelsPPL, DifferentiationInterface, Enzyme
@isdefined(_EVIDENCE_FAMILY_CASES) || include("evidence_fixtures.jl")

@testset "coincident evidence bounds preserve Distributions semantics" begin
    for (ctor,make_dist,y,kind) in (
        (:(Normal.(a,1.)),a->EvidenceD.Normal(a,1.),.7,:censored),
        (:(Poisson.(exp.(a))),a->EvidenceD.Poisson(exp(a)),3,:truncated),
        (:(Bernoulli.(logistic.(a))),a->EvidenceD.Bernoulli(_evidence_invlogit(a)),1,:truncated))
        wrap=Expr(:.,kind,Expr(:tuple,ctor,y,y))
        expr=quote a ~ Normal(0,1);y .~ $wrap end
        bound,built,k,u=_evidence_query(expr,Dict(:y=>[y]),(a=.2,))
        d=kind===:censored ? EvidenceD.censored(make_dist(.2),y,y) : EvidenceD.truncated(make_dist(.2),y,y)
        @test Base.invokelatest(k,u)≈EvidenceD.logpdf(EvidenceD.Normal(),.2)+EvidenceD.logpdf(d,y) atol=2e-12
    end
end

@testset "circular VonMises evidence measures the authored window" begin
    for a in (.2,3.4),kind in (:truncated,:censored,:interval_censored)
        lo,hi=-1.,1.;ys=kind===:censored ? [lo,.4,hi] : [.1,.5]
        ctor=:(CircularVonMises.(eta,2.,-pi,pi))
        wrap=kind===:interval_censored ? Expr(:.,kind,Expr(:tuple,ctor,hi)) : Expr(:.,kind,Expr(:tuple,ctor,lo,hi))
        expr=quote a ~ Normal(0,1);eta=a .+ 0*x;y .~ $wrap end
        bound,built,k,u=_evidence_query(expr,Dict(:y=>ys,:x=>zeros(length(ys))),(a=a,))
        d=EvidenceD.VonMises(a,2.)
        # Sum the disjoint original-law intervals that wrap into [-pi,x].
        F(x)=sum(EvidenceD.cdf(d,x+2pi*j)-EvidenceD.cdf(d,-pi+2pi*j) for j in -2:2)
        density(y)=EvidenceD.logpdf(d,mod(y-a+pi,2pi)-pi+a)
        ll=sum(kind===:interval_censored ? log(F(hi)-F(y)) :
            kind===:truncated ? density(y)-log(F(hi)-F(lo)) :
            y==lo ? log(F(lo)) : y==hi ? log(1-F(hi)) : density(y) for y in ys)
        Base.invokelatest() do
            @test k(u)≈EvidenceD.logpdf(EvidenceD.Normal(),a)+ll atol=2e-12
            sampler=prepare_sampler(built,bound,u;backend=AutoEnzyme(;mode=Enzyme.Reverse))
            value,g=sampler_value_and_gradient!(sampler,similar(u),u)
            @test only(g)≈(k(u .+ 1e-5)-k(u .- 1e-5))/2e-5 atol=1e-7 rtol=1e-6
        end
    end
end

# rkppl-use §9: "`-Inf`/`Inf` removes a bound", also per row of bound data
# (snag rkppl-censored-v-43aaa6f9: one response vector with a per-row
# detection limit, `-Inf` on its measured rows).
const _INF_BOUND_LO = [-Inf, 0.0, -Inf, 0.2, -Inf, 0.0]
const _INF_BOUND_HI = [Inf, Inf, 2.0, 2.0, Inf, 1.5]

@testset "infinite bound data removes its side's bound on its rows" begin
    normal(q) = EvidenceD.Normal(q.a, q.s)
    poisson(q) = EvidenceD.Poisson(exp(q.a))
    # The sampler density includes the log-Jacobian `log(s)` of `s = exp(u)`.
    prior(q) = hasproperty(q, :s) ?
        EvidenceD.logpdf(EvidenceD.Normal(0, 2), q.a) +
            EvidenceD.logpdf(EvidenceD.Exponential(1.0), q.s) + log(q.s) :
        EvidenceD.logpdf(EvidenceD.Normal(0, 1), q.a)
    nq, pq = (a = 0.7, s = 0.6), (a = 0.4,)
    np = (:(a ~ Normal(0, 2)), :(s ~ Exponential(1.0)))
    pp = (:(a ~ Normal(0, 1)),)
    cases = (
        # The reporter's law: a lower detection limit on some rows only.
        (np, :(censored.(Normal.(a, s), lo, Inf)), Dict(:y => [1.2, 0.9, 0.5, 1.4, 0.5, 1.1],
            :lo => [-Inf, -Inf, 0.5, -Inf, 0.5, -Inf]), nq, normal,
            (d, y, i, D) -> EvidenceD.logpdf(EvidenceD.censored(d, D[:lo][i], Inf), y)),
        (np, :(censored.(Normal.(a, s), lo, hi)), Dict(:y => [1.2, 0.9, 0.5, 1.4, -0.5, 1.5],
            :lo => _INF_BOUND_LO, :hi => _INF_BOUND_HI), nq, normal,
            (d, y, i, D) -> EvidenceD.logpdf(EvidenceD.censored(d, D[:lo][i], D[:hi][i]), y)),
        # The truncation normalizer of a row without a bound is that of the open side.
        (np, :(truncated.(Normal.(a, s), lo, hi)), Dict(:y => [1.2, 0.9, 0.5, 1.4, -0.5, 1.1],
            :lo => _INF_BOUND_LO, :hi => _INF_BOUND_HI), nq, normal,
            (d, y, i, D) -> EvidenceD.logpdf(EvidenceD.truncated(d, D[:lo][i], D[:hi][i]), y)),
        # A scalar datum removes the bound for every row. Ordinary Enzyme Reverse
        # returned a NaN scale gradient for the two truncated cases through
        # dogfood 4ff5e0e4; dogfood 9770912c (libEnzyme 078431a8, repair
        # `compared_operand_adjoints`, Enzyme snag `reverse-nan-hois-9f3292ff`)
        # returns the gradient (`benchmark/repro_enzyme_open_bound_gradient.jl`).
        (np, :(truncated.(Normal.(a, s), lo, 2.0)), Dict(:y => [1.2, 0.9, -0.5], :lo => -Inf), nq, normal,
            (d, y, i, D) -> EvidenceD.logpdf(EvidenceD.truncated(d, -Inf, 2.0), y)),
        (np, :(truncated.(Normal.(a, s), 0.0, hi)), Dict(:y => [1.2, 0.9, 0.5], :hi => Inf), nq, normal,
            (d, y, i, D) -> EvidenceD.logpdf(EvidenceD.truncated(d, 0.0, Inf), y)),
        # Include an observation at the remaining clamp as well as interior densities.
        (np, :(censored.(Normal.(a, s), lo, 2.0)), Dict(:y => [2.0, 0.9, -0.5], :lo => -Inf), nq, normal,
            (d, y, i, D) -> EvidenceD.logpdf(EvidenceD.censored(d, -Inf, 2.0), y)),
        (np, :(censored.(Normal.(a, s), 0.0, hi)), Dict(:y => [1.2, 0.9, 0.0], :hi => Inf), nq, normal,
            (d, y, i, D) -> EvidenceD.logpdf(EvidenceD.censored(d, 0.0, Inf), y)),
        # An `Inf` interval upper end is the right-censored event (y, Inf).
        (np, :(interval_censored.(Normal.(a, s), hi)), Dict(:y => [1.2, 0.9, 0.5, 1.4, 0.5, 1.1],
            :hi => [2.0, Inf, 1.0, Inf, 0.9, Inf]), nq, normal,
            (d, y, i, D) -> log(EvidenceD.cdf(d, D[:hi][i]) - EvidenceD.cdf(d, y))),
        # Discrete endpoints never convert an infinity to an integer.
        (pp, :(truncated.(Poisson.(exp.(a .+ 0 .* x)), lo, hi)), Dict(:y => [0, 3, 2, 5, 1, 4],
            :lo => [-Inf, 1.0, -Inf, 2.0, -Inf, 1.0], :hi => [Inf, Inf, 4.0, Inf, 3.0, Inf],
            :x => zeros(6)), pq, poisson,
            (d, y, i, D) -> EvidenceD.logpdf(EvidenceD.truncated(d, D[:lo][i], D[:hi][i]), y)),
        (pp, :(censored.(Poisson.(exp.(a .+ 0 .* x)), lo, hi)), Dict(:y => [0, 1, 2, 5, 3, 4],
            :lo => [-Inf, 1.0, -Inf, 2.0, -Inf, 1.0], :hi => [Inf, Inf, 4.0, Inf, 3.0, Inf],
            :x => zeros(6)), pq, poisson,
            (d, y, i, D) -> EvidenceD.logpdf(EvidenceD.censored(d, D[:lo][i], D[:hi][i]), y)),
        (pp, :(interval_censored.(Poisson.(exp.(a .+ 0 .* x)), hi)), Dict(:y => [0, 1, 2, 3, 1, 0],
            :hi => [2.0, Inf, 4.0, Inf, 3.0, Inf], :x => zeros(6)), pq, poisson,
            (d, y, i, D) -> log(EvidenceD.cdf(d, D[:hi][i]) - EvidenceD.cdf(d, y))),
    )
    @testset "$law" for (priors, law, data, q, dist, reference) in cases
        expr = Expr(:block, priors..., :(y .~ $law))
        bound, built, k, u = _evidence_query(expr, data, q)
        ll = sum(reference(dist(q), y, i, data) for (i, y) in enumerate(data[:y]))
        Base.invokelatest() do
            @test k(u) ≈ prior(q) + ll atol = 1e-10
            sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
            value, g = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ prior(q) + ll atol = 1e-10
            fd = [(k(u .+ 1e-6 .* (1:length(u) .== j)) - k(u .- 1e-6 .* (1:length(u) .== j))) / 2e-6
                  for j in eachindex(u)]
            @test all(isfinite, g)
            @test g ≈ fd rtol = 1e-5 atol = 1e-6
        end
    end
    # refused: NaN and the opposite infinity bound nothing (rkppl-use §9)
    expr = quote a ~ Normal(0, 1); y .~ censored.(Normal.(a, 1.0), lo, hi) end
    for (lo, hi) in (([NaN, -Inf], [Inf, Inf]), ([Inf, -Inf], [Inf, Inf]),
                     ([-Inf, -Inf], [Inf, -Inf]), ([-Inf, -Inf], [Inf, NaN]))
        data = Dict(:y => [0.1, 0.2], :lo => lo, :hi => hi)
        @test_throws "finite numerics" bind_data(lower_rkppl(expr, data; conditioned = (:y,)), data)
    end
    expr = quote a ~ Normal(0, 1); y .~ truncated.(Normal.(a, 1.0), lo, 2.0) end
    data = Dict(:y => [0.1, 0.2], :lo => Inf)
    @test_throws "must be finite or -Inf" bind_data(lower_rkppl(expr, data; conditioned = (:y,)), data)
end

# An interval response of `-Inf` is the event `(-Inf, hi]`, open below: its
# mass is the CDF at `hi`, and with an `Inf` upper end as well the row is
# certain (snag rkppl-interval-c-ba649f70: a classed response whose lowest
# class is open below, beside closed classes and a top class open above).
@testset "a -Inf interval response is open below" begin
    open_below(d, y, hi) = y == -Inf ? (hi == Inf ? 0.0 : EvidenceD.logcdf(d, hi)) :
        log(EvidenceD.cdf(d, hi) - EvidenceD.cdf(d, y))
    normal(q) = EvidenceD.Normal(q.a, q.s)
    poisson(q) = EvidenceD.Poisson(exp(q.a))
    mixture(q) = EvidenceD.MixtureModel([EvidenceD.Normal(q.a, q.s), EvidenceD.Normal(-1.0, 0.7)], [0.3, 0.7])
    # The sampler density includes the log-Jacobian `log(s)` of `s = exp(u)`.
    prior(q) = hasproperty(q, :s) ?
        EvidenceD.logpdf(EvidenceD.Normal(0, 2), q.a) +
            EvidenceD.logpdf(EvidenceD.Exponential(1.0), q.s) + log(q.s) :
        EvidenceD.logpdf(EvidenceD.Normal(0, 1), q.a)
    nq, pq = (a = 0.7, s = 0.6), (a = 0.4,)
    np = (:(a ~ Normal(0, 2)), :(s ~ Exponential(1.0)))
    pp = (:(a ~ Normal(0, 1)),)
    his = [0.5, 2.0, Inf, Inf, 1.0, 0.8]
    cases = (
        # Rows open below, closed rows, an open-above row and a certain row.
        (np, :(interval_censored.(Normal.(a, s), hi)),
            Dict(:y => [-Inf, 0.9, -Inf, 1.4, -Inf, 0.2], :hi => his), nq, normal, his),
        # A literal upper end.
        (np, :(interval_censored.(Normal.(a, s), 1.5)),
            Dict(:y => [-Inf, 0.9, -Inf]), nq, normal, fill(1.5, 3)),
        # A discrete endpoint never converts the infinity to an integer.
        (pp, :(interval_censored.(Poisson.(exp.(a .+ 0 .* x)), hi)),
            Dict(:y => [-Inf, 1.0, -Inf, 3.0, -Inf, 0.0], :hi => [2.0, Inf, Inf, 4.0, 0.0, 3.0],
                :x => zeros(6)), pq, poisson, [2.0, Inf, Inf, 4.0, 0.0, 3.0]),
        # Mixture components take the same mass.
        (np, :(interval_censored.(MixtureModel.(vcat.(Normal.(a, s), Normal.(-1.0, 0.7)), Ref([0.3, 0.7])), hi)),
            Dict(:y => [-Inf, 0.9, -Inf, 1.4, -Inf, 0.2], :hi => his), nq, mixture, his),
    )
    @testset "$law" for (priors, law, data, q, dist, uppers) in cases
        expr = Expr(:block, priors..., :(y .~ $law))
        bound, built, k, u = _evidence_query(expr, data, q)
        ll = sum(open_below(dist(q), y, uppers[i]) for (i, y) in enumerate(data[:y]))
        @test isfinite(ll)
        Base.invokelatest() do
            @test k(u) ≈ prior(q) + ll atol = 1e-10
            sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
            value, g = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ prior(q) + ll atol = 1e-10
            fd = [(k(u .+ 1e-6 .* (1:length(u) .== j)) - k(u .- 1e-6 .* (1:length(u) .== j))) / 2e-6
                  for j in eachindex(u)]
            @test all(isfinite, g)
            @test g ≈ fd rtol = 1e-5 atol = 1e-6
        end
    end
    # The reporter's model, as written.
    plan = lower_rkppl(quote
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        y .~ interval_censored.(Normal.(a, s), hi)
    end, (:y, :hi); conditioned = (:y, :hi))
    bound = bind_data(plan, Dict{Symbol,AbstractVector}(:y => [-Inf, 1.0], :hi => [0.5, 2.0]))
    built = build_kernel(bound)
    u = unconstrain(built.layout, (a = 0.3, s = 0.8))
    d = EvidenceD.Normal(0.3, 0.8)
    @test Base.invokelatest(prepare_query(built, bound, :sampler), u) ≈
        EvidenceD.logpdf(EvidenceD.Normal(), 0.3) + EvidenceD.logpdf(EvidenceD.Exponential(1), 0.8) +
        log(0.8) + EvidenceD.logcdf(d, 0.5) + log(EvidenceD.cdf(d, 2.0) - EvidenceD.cdf(d, 1.0)) atol = 1e-10
    # refused: `-Inf` is the only infinity an interval response takes (its open
    # lower end); `Inf` and NaN are no lower end, and `-Inf` is no clamp atom or
    # truncated count.
    expr = quote a ~ Normal(0, 1); y .~ interval_censored.(Normal.(a, 1.0), hi) end
    for y in ([Inf, 0.1], [NaN, 0.1])
        data = Dict(:y => y, :hi => [2.0, 2.0])
        @test_throws "finite numerics or -Inf" bind_data(lower_rkppl(expr, data; conditioned = (:y,)), data)
    end
    for (law, data) in ((:(censored.(Normal.(a, 1.0), -1.0, 2.0)), Dict(:y => [-Inf, 1.0])),
            (:(censored.(Normal.(a, 1.0), lo, 2.0)), Dict(:y => [-Inf, 1.0], :lo => [-Inf, -1.0])),
            (:(truncated.(Poisson.(exp.(a)), 0, 5)), Dict(:y => [-Inf, 1.0])))
        expr = Expr(:block, :(a ~ Normal(0, 1)), :(y .~ $law))
        @test_throws "evidence observations must be finite numerics" bind_data(
            lower_rkppl(expr, data; conditioned = (:y,)), data)
    end
end
