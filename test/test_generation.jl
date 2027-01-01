using Test, Random, Distributions, ReactiveKernels, ReactiveKernelsPPL
using Statistics
using LinearAlgebra: istril, cholesky, Symmetric

module DrawFixtures
using ReactiveKernelsPPL
using Random
using Distributions: Normal
mean(x) = first(x)
shift_location(a) = a + 1
make_basis(x) = hcat(x, x .^ 2)
draw_geometry(x) = (; width=Int(x[1]), location=x[2])

@rkppl weights(geometry, groups) = begin
    z[1:length(groups), 1:geometry.width] .~ Normal.(geometry.location, 1)
    return z
end

struct Shift{T}
    lower::T
end
ReactiveKernelsPPL.sampling_draw(rng, d::Shift) = d.lower + randexp(rng)
ReactiveKernelsPPL.sampling_logdensity(d::Shift, x) = x > d.lower ? d.lower - x : -Inf
struct DrawOnly end
ReactiveKernelsPPL.sampling_draw(rng::AbstractRNG, ::DrawOnly) = rand(rng)
ReactiveKernelsPPL.sampling_geometry(::Type{Shift}, args, shape) =
    ParameterGeometry(shape, 1; support=:lower_bounded,
        constrain=(u, shape, lo) -> lo + exp(only(u)),
        unconstrain=(v, shape, lo) -> [log(v-lo)],
        logjac=(u, shape, lo) -> only(u))


foreign(mu) = error("fragment must expand structurally")
const fragment = RKPPLSubmodel(:foreign, [:mu], quote
    b ~ Shift(mu)
    return b
end, @__MODULE__)
ReactiveKernelsPPL.sampling_fragment(::typeof(foreign)) = fragment
@rkppl wrapped(mu) = begin
    inner ~ foreign(mu)
    return inner
end

@rkppl effect(mu) = begin
    z .~ Normal.(mu, 1)
    return z
end
@rkppl member(mu) = begin
    group ~ effect(mu)
    return group
end

@rkppl shifted(x, b) = begin
    moved = x .+ b
    return 2 .* moved
end
@rkppl scaled(x) = begin
    z ~ Normal(0, 1)
    loc = z .* x
    return sum(loc)
end
@rkppl station(x) = begin
    offset ~ Normal(0, 1)
    plain ~ shifted(x, offset)
    w ~ scaled(x)
    total = sum(plain) + w
    return total
end
@rkppl located(x, b) = begin
    loc = x .+ b
    return x
end

end

@testset "score only the choices made in this generated draw" begin
    model = @rkppl begin
        flag ~ Bernoulli(0.25)
        offset ~ Uniform(0, 4)
        total = 2*flag + offset
    end
    plain = prepare_generated(model())
    scored = prepare_generated(model(); with_logdensity=true)
    selected = prepare_generated(model(), (:total,); with_logdensity=true)
    @test !occursin("_ScoredDraw", string(code_expr(plain)))
    @test count("_ScoredDraw", string(code_expr(scored))) == 1
    for seed in (3, 7)
        rng = Xoshiro(seed)
        x = plain((;), rng)
        r = scored((;), rng)
        @test r.values == x
        @test x.total == 2*x.flag + x.offset
        @test r.logdensity ≈ logpdf(Bernoulli(0.25), x.flag) + logpdf(Uniform(0, 4), x.offset)
        @test selected(Float64[], rng) == (; values=(; x.total), r.logdensity)
        @test scored((; x.flag), rng).logdensity ≈ -log(4)
        @test scored((; x.offset), rng).logdensity ≈ logpdf(Bernoulli(0.25), x.flag)
        @test scored((; x.flag, x.offset), rng) == (; values=x, logdensity=0.0)
        @test scored((;), rng) == r
        @test rng == Xoshiro(seed)
        # A separate likelihood uses the two drawn choices as observations.
        observed = model() | (; x.flag, x.offset)
        likelihood = prepare_query(build_kernel(observed), observed, :likelihood)
        @test Base.invokelatest(likelihood, Float64[]) ≈ r.logdensity
    end
    empty = prepare_generated(model(), (); with_logdensity=true)
    @test empty((;), Xoshiro(1)) == (; values=(;), logdensity=0.0)
end

@testset "a dotted scan draws each entry in its plate cell" begin
    model = @rkppl begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(shift)
            @scan begin
                z[i][1] .~ Normal.(mu .+ shift[i], 1)
                for t in 2:steps[i]
                    z[i][t] .~ Normal.(mu .+ 0.2 .* z[i][t - 1], 1)
                end
            end
        end
        ya ~ Normal(mu, 1)
    end
    # One stream in cell, time, margin order. Each step reads the entry
    # just drawn, including when cells have different numbers of margins.
    mu = 0.35
    for (shift, steps) in (([0.2, 0.3], [3, 3]),
            ([[0.2, -0.1], [0.3, 0.6]], [3, 3]),
            ([[0.2], [0.3, 0.6], Float64[]], [1, 4, 2]))
        p = model(; shift, steps) | (; ya = 0.4)
        @test authored_roles(p) == (; observed = [:ya], fitted = [:mu],
            generated = [:z], unreached = Symbol[])
        rng = Xoshiro(1)
        expected = map(shift, steps) do x, n
            series = [rand.(Ref(rng), Normal.(mu .+ x, 1))]
            for t in 2:n
                push!(series, rand.(Ref(rng), Normal.(mu .+ 0.2 .* last(series), 1)))
            end
            series
        end
        q = prepare_generated(p)
        draw = q([mu], Xoshiro(1))
        @test draw.z == expected
        @test q(merge((; mu), draw), Xoshiro(2)).z == expected
        scored = prepare_generated(p, (:z,); with_logdensity = true)([mu], Xoshiro(1))
        @test scored.values == (; z = expected)
        @test scored.logdensity ≈ sum(logpdf(Normal(mu + offset, 1), value)
            for (x, series) in zip(shift, expected) for t in eachindex(series)
            for (offset, value) in zip(t == 1 ? x : 0.2 .* series[t - 1], series[t]))
        observed = model(; shift, steps) | (; ya = 0.4, z = expected)
        @test authored_roles(observed).observed == [:z, :ya]
    end
end

# Outside a `@scan` as inside one, the index of `z[i][k]` locates an entry and
# is no size. The cell holds that entry, in the shape of its laws, as it does
# when the entry is observed (`test_cell_entry_observations.jl`).
@testset "a plate cell draws the one entry its statement names" begin
    mu = 0.35
    first_entry = @rkppl begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(shift)
            z[i][1] .~ Normal.(mu .+ shift[i], 1)
        end
        ya ~ Normal(mu, 1)
    end
    loop = @rkppl begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(shift)
            @plate for t in 1:1
                z[i][t] .~ Normal.(mu .+ shift[i], 1)
            end
        end
        ya ~ Normal(mu, 1)
    end
    for shift in ([0.2, 0.3], [[0.2, -0.1], [0.3, 0.6]], [[0.2], [0.3, 0.6], Float64[]])
        rng = Xoshiro(1)
        expected = [[rand.(Ref(rng), Normal.(mu .+ x, 1))] for x in shift]
        p = first_entry(; shift) | (; ya = 0.4)
        @test authored_roles(p).generated == [:z]
        q = prepare_generated(p)
        draw = q([mu], Xoshiro(1))
        @test draw == (; z = expected)
        @test typeof(draw.z) == typeof(expected)
        @test q(merge((; mu), draw), Xoshiro(2)) == draw
        # The statement is the one-iteration loop.
        @test prepare_generated(loop(; shift) | (; ya = 0.4))([mu], Xoshiro(1)) == draw
        scored = prepare_generated(p, (:z,); with_logdensity = true)([mu], Xoshiro(1))
        @test scored.values == draw
        @test scored.logdensity ≈ sum(logpdf(Normal(mu + offset, 1), value)
            for (x, z) in zip(shift, expected) for (offset, value) in zip(x, only(z)))
        # The drawn value has the shape the same statement observes.
        observed = first_entry(; shift) | (; ya = 0.4, z = draw.z)
        likelihood = prepare_query(build_kernel(observed), observed, :likelihood)
        @test Base.invokelatest(likelihood, [mu]) ≈ scored.logdensity + logpdf(Normal(mu, 1), 0.4)
    end
    # Any index names one entry, whatever its number, dotted or not.
    shift, k = [0.2, -0.1, 0.3], [3, 1, 2]
    rng = Xoshiro(1)
    expected = [[rand(rng, Normal(mu + x, 1))] for x in shift]
    for m in ((@rkppl begin
            mu ~ Normal(0, 1)
            @plate for i in eachindex(shift)
                z[i][k[i]] .~ Normal.(mu .+ shift[i], 1)
            end
            ya ~ Normal(mu, 1)
        end), (@rkppl begin
            mu ~ Normal(0, 1)
            @plate for i in eachindex(shift)
                z[i][k[i]] ~ Normal(mu + shift[i], 1)
            end
            ya ~ Normal(mu, 1)
        end))
        @test prepare_generated(m(; shift, k) | (; ya = 0.4))([mu], Xoshiro(1)).z == expected
    end
    # The model reads the entry at its own index, in the cell and outside it.
    read = @rkppl begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(shift)
            j = k[i]
            z[i][j] .~ Normal.(mu .+ shift[i], 1)
            w[i] = sum(z[i][j])
        end
        @plate for i in eachindex(shift)
            u[i] = 2 * sum(z[i][k[i]])
        end
        v = z[2][at]
        ya ~ Normal(mu, 1)
    end
    vectors = [[0.2, -0.1], [0.3, 0.6]]
    p = read(; shift = vectors, k = [3, 1], at = 1) | (; ya = 0.4)
    draw = prepare_generated(p)([mu], Xoshiro(1))
    rng = Xoshiro(1)
    entries = [rand.(Ref(rng), Normal.(mu .+ x, 1)) for x in vectors]
    @test draw == (; z = [[e] for e in entries], w = sum.(entries), u = 2 .* sum.(entries), v = entries[2])
    given = prepare_generated(p)((; mu, z = [[[1.0, 2.0]], [[3.0, 4.0]]]), Xoshiro(1))
    @test (given.w, given.u, given.v) == ([3.0, 7.0], [6.0, 14.0], [3.0, 4.0])
    # The cell drew no entry 2: Julia's loop would not have filled it either.
    @test_throws "BoundsError" prepare_generated(read(; shift = vectors, k = [3, 1], at = 2) |
        (; ya = 0.4))([mu], Xoshiro(1))
    # A range still declares the cell's axis.
    sized = @rkppl begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(shift)
            z[i][1:K] .~ Normal.(mu .+ shift[i], 1)
        end
        ya ~ Normal(mu, 1)
    end
    rng = Xoshiro(1)
    expected = [[rand(rng, Normal(mu + x, 1)) for _ in 1:2] for x in shift]
    @test prepare_generated(sized(; shift, K = 2) | (; ya = 0.4))([mu], Xoshiro(1)).z == expected
end

@testset "a dotted scan counts each sampled seed and innovation once" begin
    model = @rkppl begin
        @scan begin
            z[1] .~ Normal.(0, 1)
            for t in 2:T
                noise .~ Normal.(0, 1)
                z[t] = z[t - 1] + noise
            end
        end
    end
    p = model(; T = 4)
    q = prepare_generated(p)
    rng = Xoshiro(5)
    values = [rand(rng, Normal(0, 1)) for _ in 1:4]
    draw = q(Float64[], Xoshiro(5))
    @test draw.z ≈ cumsum(values)
    @test draw._ppl_scan_z_z == values
    @test q(draw, Xoshiro(6)).z == draw.z
    @test prepare_prior(p)(Xoshiro(5))._ppl_scan_z_z == values
end

# A submodel call whose recurrence is not a one-line series: its sampled values
# have no name of the author's.
module SeriesCalls
using ReactiveKernelsPPL, Distributions
@rkppl one_line(rate, at) = begin
    @scan begin
        y[1] ~ Normal(0, 1)
        for t in 2:length(at)
            y[t] ~ Normal(rate * y[t - 1], 1)
        end
    end
    return y
end
@rkppl with_local(rate, at) = begin
    @scan begin
        y[1] ~ Normal(0, 1)
        for t in 2:length(at)
            gap = at[t] - at[t - 1]
            y[t] ~ Normal(rate^gap * y[t - 1], 1)
        end
    end
    return y
end
@rkppl with_noise(rate, at) = begin
    @scan begin
        y[1] ~ Normal(0, 1)
        for t in 2:length(at)
            e ~ Normal(0, 1)
            y[t] = rate * y[t - 1] + e
        end
    end
    return y
end
end

@testset "a draw of a submodel's recurrence packs into the fitted layout" begin
    fitted = (
        (@rkppl begin
            rate ~ Uniform(-1, 1)
            z ~ SeriesCalls.one_line(rate, at)
            w ~ Normal(sum(z), 1)
        end),
        (@rkppl begin
            rate ~ Uniform(-1, 1)
            z ~ SeriesCalls.with_local(rate, at)
            w ~ Normal(sum(z), 1)
        end),
        (@rkppl begin
            rate ~ Uniform(-1, 1)
            z ~ SeriesCalls.with_noise(rate, at)
            w ~ Normal(sum(z), 1)
        end))
    generated = (
        (@rkppl begin
            rate ~ Uniform(-1, 1)
            z ~ SeriesCalls.one_line(rate, at)
            w ~ Normal(rate, 1)
        end),
        (@rkppl begin
            rate ~ Uniform(-1, 1)
            z ~ SeriesCalls.with_local(rate, at)
            w ~ Normal(rate, 1)
        end),
        (@rkppl begin
            rate ~ Uniform(-1, 1)
            z ~ SeriesCalls.with_noise(rate, at)
            w ~ Normal(rate, 1)
        end))
    at = [1, 2, 4]
    plan(b) = b isa ReactiveKernelsPPL.StructuralPlan ? b : bind_data(b)
    rng = Xoshiro(4)
    rate, values = rand(rng, Uniform(-1, 1)), [rand(rng, Normal(0, 1)) for _ in at]
    @testset "$name" for (name, m, g) in zip((:one_line, :with_local, :with_noise), fitted, generated)
        layout = assign_layout(plan(m(; at) | (; w = 0.5)))
        # Both queries draw `rate` first and then one normal per entry.
        prior = prepare_prior(m(; at))(Xoshiro(4))
        u = unconstrain(layout, prior)
        back = constrain(layout, u)
        @test back.rate ≈ rate
        name === :with_noise && @test only(Base.values(back.z)) == values
        # `constrain` gives the drawn values back, and packs again itself.
        drawn = haskey(prior, :z) ? only(Base.values(prior.z)) : prior[Symbol("_ppl_scan_z_z.y")]
        @test only(Base.values(back.z)) == drawn
        @test unconstrain(layout, back) ≈ u
        # A generated call's name holds the series it returns.
        q = prepare_generated(g(; at) | (; w = 0.5))
        draw = q((; rate), Xoshiro(4))
        drawn = draw.z isa NamedTuple ? only(Base.values(draw.z)) : draw[Symbol("_ppl_scan_z_z.y")]
        @test only(Base.values(constrain(layout, unconstrain(layout, merge((; rate), draw))).z)) == drawn
        # The query reads supplied values under either name, and draws nothing.
        @test q(merge((; rate), draw), Xoshiro(5)) == draw
        @test q(constrain(layout, unconstrain(layout, merge((; rate), draw))), Xoshiro(5)) == draw
    end
    # Values that neither place holds are still missing.
    layout = assign_layout(plan(last(fitted)(; at) | (; w = 0.5)))
    @test_throws "missing scan state" unconstrain(layout, (; rate = 0.1, z = [1.0, 2.0, 3.0]))
end

@testset "generated log density respects the selected law and caller's names" begin
    model = @rkppl begin
        values ~ DrawFixtures.DrawOnly()
        logdensity ~ DrawFixtures.Shift(lower)
        other ~ Normal(0, -1)
    end
    m = model(; lower=2.0)
    rng = Xoshiro(10)
    @test prepare_generated(m, (:values,))((;), rng).values == rand(copy(rng))
    both = prepare_generated(m, (:values, :logdensity); with_logdensity=true)
    @test_throws "draw at `values`" both((;), rng)
    @test_throws "no sampling_logdensity" both((;), rng)
    r = both((; values=1.5), rng)
    @test r.values.values == 1.5
    @test r.values.logdensity == 2.0 + randexp(copy(rng))
    @test r.logdensity == 2.0 - r.values.logdensity
    @test prepare_generated(m, (:logdensity,); with_logdensity=true)((;), rng).logdensity == r.logdensity
    choose = @rkppl begin
        x ~ (good ? Normal(1, 2) : Normal(0, -1))
    end
    ok = prepare_generated(choose(; good=true); with_logdensity=true)((;), rng)
    @test ok.logdensity ≈ logpdf(Normal(1, 2), ok.values.x)
end

@testset "whole events, broadcasts and factor matrices keep their own measures" begin
    m = @rkppl begin
        x[1:n] .~ Normal.(0, 1)
        p ~ Dirichlet(alpha)
        L ~ LKJCholesky(3, 1.5)
        ordered ~ Ordered(Normal(0, 1), 3)
    end
    alpha = [2.0, 1.0, 4.0]
    for n in (0, 1, 37)
        bound = m(; n, alpha)
        q = prepare_generated(bound; with_logdensity=true)
        r = q((;), Xoshiro(3))
        @test r.values == prepare_generated(bound)((;), Xoshiro(3))
        x = r.values
        @test r.logdensity ≈ sum(logpdf.(Normal(), x.x)) + logpdf(Dirichlet(alpha), x.p) +
            lkj_corr_cholesky_logpdf(x.L, 1.5) + sum(logpdf.(Normal(), x.ordered)) + log(6)
        @test count("_draw_elements", string(code_expr(q))) == 1
    end
end

@testset "bound plan copies resolve draw code in the model module and own their data" begin
    data = (; y=[2., 3.])
    source = quote
        a ~ Normal(0, 1)
        b ~ Normal(shift_location(a), 1)
        y .~ Normal.(b, 1)
    end
    plan = bind_data(lower_rkppl(source, data; mod=DrawFixtures, conditioned=(:y,)), data)
    # Each chain also holds a reference to the same observations as its plan.
    original = (; plan, y=plan.columns[:y])
    left, right = deepcopy(original), deepcopy(original)
    @test left.plan.draw_source.model !== plan.draw_source.model
    left.y[1] = 5.
    right.y[2] = 7.

    for (chain, expected_y) in ((original, [2., 3.]), (left, [5., 3.]), (right, [2., 7.]))
        @test chain.y === chain.plan.columns[:y]
        @test chain.y == expected_y
        @test chain.plan.draw_source.mod === DrawFixtures
        draw = prepare_prior(chain.plan)(Xoshiro(7))
        oracle = Xoshiro(7)
        a = rand(oracle, Normal(0, 1))
        @test draw == (; a, b = rand(oracle, Normal(a + 1, 1)))
        density = prepare_query(build_kernel(chain.plan), chain.plan, :sampler)
        @test Base.invokelatest(density, [draw.a, draw.b]) ≈
            logpdf(Normal(), draw.a) + logpdf(Normal(draw.a + 1, 1), draw.b) +
            sum(logpdf.(Normal(draw.b, 1), expected_y))
    end
end

@testset "a transform follows the definition of its lower bound" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        h = a + 1
        b ~ DrawFixtures.Shift(h)
        seen ~ Normal(b, 1)
    end
    # The observation reads `b`, so `a` and `b` are the sampler's parameters.
    plan = m() | (; seen = 0.5)
    layout = assign_layout(plan)
    @test [e.name for e in layout.entries] == [:a, :b]
    emitted = ReactiveKernelsPPL._assigned_name.(kernel_expr(plan, layout).args[2].args)
    @test findfirst(==(:a), emitted) < findfirst(==(:h), emitted) < findfirst(==(:b), emitted)
    cache = KernelBuildCache()
    for built in (build_kernel(plan), build_kernel(plan; cache), build_kernel(plan; cache))
        value = prepare_query(built, plan, (:b,))
        density = prepare_query(built, plan, :sampler)
        for u in ([-0.25, 0.3], [0.7, -1.0])
            expected = u[1] + 1 + exp(u[2])
            @test constrain(built.layout, u).b ≈ expected
            @test Base.invokelatest(value, u) ≈ expected
            @test Base.invokelatest(density, u) ≈ logpdf(Normal(), u[1]) - exp(u[2]) + u[2] +
                logpdf(Normal(expected, 1), 0.5)
        end
    end
end

@testset "joint prior uses a single realization of each ancestral site" begin
    # Declare the parent before its dependent site (decision 1c6l3c5).
    m = @rkppl begin
        a ~ Normal(mu, 1)
        b ~ DrawFixtures.Shift(a)
        v[1:k] .~ Normal.(b, 0.5)
        s ~ Dirichlet(alpha)
        L ~ LKJCholesky(3, 1.5)
        readout = design .* b
        seen ~ Normal(b + sum(v) + sum(s) + sum(L), 1)
    end
    fixed = (; mu=0.4, k=3, alpha=[1.0,2.0,3.0])
    # The observation reads every site, so each is a coordinate of the target.
    target(x) = m(; fixed..., design=x) | (; seen = 0.5)
    plan = target([1.,2.])
    layout = assign_layout(plan)
    @test [e.name for e in layout.entries[1:2]] == [:a, :b]
    emitted = ReactiveKernelsPPL._assigned_name.(kernel_expr(plan, layout).args[2].args)
    @test findfirst(==(:a), emitted) < findfirst(==(:b), emitted)
    q = prepare_prior(plan)
    rng = Xoshiro(29)
    draws = q(rng, 3)
    @test draws == q(rng, 3)
    @test draws[1] == q(rng)
    @test draws != q(Xoshiro(30), 3)
    @test isempty(q(rng, 0))
    @test rand(copy(rng)) == rand(Xoshiro(29))
    r = Xoshiro(29)
    a = rand(r, Normal(fixed.mu,1))
    @test draws[1].a == a
    @test draws[1].b == a + randexp(r)
    @test draws[1].v == [rand(r, Normal(draws[1].b,0.5)) for _ in 1:3]
    @test all(d -> sum(d.s) ≈ 1 && all(>(0),d.s) && istril(d.L), draws)
    function replay(d, x)
        p = target(x)
        built = build_kernel(p)
        u = unconstrain(built.layout, d)
        @test constrain(built.layout, u).b ≈ d.b
        return Base.invokelatest(prepare_query(built, p, (:readout,)), u)
    end
    d = first(draws)
    designs = [[-1.,0.5], [4.,3.,2.]]
    forward = [replay(d,x) for x in designs]
    @test forward == reverse([replay(d,x) for x in reverse(designs)])
    @test all(forward .≈ [x .* d.b for x in designs])
    @test fixed.alpha == [1.,2.,3.]

    nested = @rkppl begin
        branch ~ DrawFixtures.wrapped(location)
    end
    scoped = prepare_prior(nested(; location=2.0))(rng)
    @test scoped.branch.inner.b == 2.0 + randexp(copy(rng))
    generated = prepare_generated(nested(; location=2.0); with_logdensity=true)((;), rng)
    @test generated.values.branch.inner.b == scoped.branch.inner.b
    @test generated.logdensity == 2.0 - scoped.branch.inner.b
end

@testset "structured and conditioned draws" begin
    constrained = @rkppl begin
        cuts ~ Ordered(Normal(0, 1), 3)
        bounded ~ truncated(Normal(0, 1), -1, 2)
    end
    draw = prepare_prior(constrained())(Xoshiro(8))
    @test length(draw.cuts) == 3 && issorted(draw.cuts)
    @test -1 <= draw.bounded <= 2
    m = @rkppl begin
        L ~ LKJCholesky(2, 1.5)
        scales[1:2] .~ HalfNormal.(scale)
        F = scales .* L
        eachrow(B[levels(group), 1:2]) .~ MvNormalCholesky(zeros(2), F)
        seen ~ Normal(sum(B), 1)
    end
    for groups in ([2,1,1,3], [4,4])
        # The observation reads `B`, so `L`, `scales` and `B` are coordinates.
        fit = m(; group=groups, scale=0.7) | (; seen = 0.5)
        q = prepare_prior(fit)
        d = q(Xoshiro(9))
        @test size(d.B) == (length(unique(groups)),2)
        @test all(>(0), d.scales)
        @test constrain(assign_layout(fit), unconstrain(assign_layout(fit), d)).B ≈ d.B
        source = Meta.parse(string(code_expr(q)))
        replay = Core.eval(@__MODULE__, source)
        @test Base.invokelatest(replay, Xoshiro(9), q.inputs) == d
    end
    empty_model = @rkppl begin
        x[1:n] .~ Normal.(0, 1)
    end
    @test size(prepare_prior(empty_model(; n=0))(Xoshiro(9)).x) == (0,)
    m = @rkppl begin
        fixed ~ Normal(0,1)
        child ~ DrawFixtures.Shift(fixed)
    end
    fit = m() | (; fixed=1.8)
    seed = Xoshiro(2)
    d = prepare_prior(fit)(seed)
    @test keys(d) == (:child,)
    @test d.child == 1.8 + randexp(copy(seed))
end

@testset "generated and prior draws resolve whole-column reductions" begin
    training = (; x=[1., 3., 8.], n=3)
    changed = (; x=[2., 4., 7., 13.], n=5)
    here = @__MODULE__
    for (expr, reduction, mod) in ((:(mean(x)), mean, here), (:(std(x)), std, here),
            (:(var(x)), var, here), (:(sum(x)), sum, here),
            (:(Statistics.mean(x)), mean, here),
            (:(std(x; corrected=false)), x -> std(x; corrected=false), here),
            (:(mean(x)), DrawFixtures.mean, DrawFixtures))
        source = quote
            s = $expr
            z[1:n] .~ Normal.(0, s)
        end
        fit = bind_data(lower_rkppl(source, training; mod, conditioned=()), training)
        saved = frozen_values(fit, :s)
        for (plan, scale, n) in ((fit, reduction(training.x), training.n),
                (bind_data(fit, changed), reduction(changed.x), changed.n),
                (bind_data(fit, changed; frozen=saved), reduction(training.x), changed.n))
            rng = Xoshiro(7)
            expected = [rand(rng, Normal(0, scale)) for _ in 1:n]
            q = prepare_generated(plan, (:z,))
            @test q((;), Xoshiro(7)).z ≈ expected
            @test prepare_prior(plan)(Xoshiro(7)).z ≈ expected
            @test count("_draw_elements", string(code_expr(q))) == 1
        end
    end

    # Plate cells compile separately. Both reductions are inside the law.
    model = @rkppl begin
        @plate for i in eachindex(rows)
            z[i] ~ Normal(mean(rows[i]), std(rows[i]))
        end
    end
    rows = [training.x, changed.x]
    q = prepare_generated(model(; rows), (:z,))
    rng = Xoshiro(85)
    @test q((;), Xoshiro(85)).z ≈ [rand(rng, Normal(mean(x), std(x))) for x in rows]
end

@testset "generated and prior draws reuse frozen definitions" begin
    function bound(source, data; frozen=nothing)
        plan = lower_rkppl(source, data; mod=DrawFixtures, conditioned=(), frozen)
        bind_data(plan, data)
    end
    # A selected site's only read of the saved basis is in its declaration.
    source = quote
        basis = make_basis(x_fit)
        z[1:length(groups), 1:size(basis, 2)] .~ Normal.(0, 1)
    end
    x_fit = [3., 1.5, 2.]
    fit = bound(source, (; x_fit, groups=[1, 2]))
    frozen = frozen_values(fit, :basis)
    for n in (0, 1, 37)
        groups = collect(1:n)
        design = bound(source, (; groups); frozen)
        q = prepare_generated(design, (:z,))
        @test size(q((;), Xoshiro(2)).z) == (n, 2)
        @test !haskey(q.inputs, :x_fit)
        @test count("_draw_elements", string(code_expr(q))) == 1
    end

    # A whole value outside columns supplies both an axis and a law in a
    # submodel. Supplying new raw data must not recompute the frozen value.
    nested = quote
        geometry = draw_geometry(x_fit)
        block ~ weights(geometry, groups)
    end
    groups = [4, 5]
    live = bound(nested, (; x_fit, groups))
    frozen = frozen_values(live, :geometry)
    site = Symbol("block.z")
    rng = Xoshiro(3)
    expected = [rand(rng, Normal(1.5, 1)) for i in groups, j in 1:3]
    for design in (bound(nested, (; groups); frozen),
                   bind_data(live, (; groups, x_fit=[1., -7.]); frozen))
        @test !haskey(design.columns, :geometry)
        @test prepare_generated(design, (site,))((;), Xoshiro(3)).block.z == expected
        scored = prepare_generated(design, (site,); with_logdensity=true)((;), Xoshiro(3))
        @test scored.values.block.z == expected
        @test scored.logdensity ≈ sum(logpdf.(Normal(1.5, 1), expected))
        @test prepare_generated(design)((;), Xoshiro(3)).block.z == expected
        @test prepare_prior(design)(Xoshiro(3)).block.z == expected
    end

    # Binding checks broadcast axes against the same frozen width as the
    # draw. An independent use of the identical expression reads current data.
    axes_source = quote
        width = x_fit[1]
        saved[1:width] .~ Normal.(mu, 1)
        direct[1:x_fit[1]] .~ Normal.(nu, 1)
    end
    mu = [0.1, 0.2, 0.3]
    fit = bound(axes_source, (; x_fit=[3], mu, nu=mu))
    widths = frozen_values(fit, :width)
    changed = bind_data(fit, (; x_fit=[2], mu, nu=mu[1:2]); frozen=widths)
    draw = prepare_generated(changed)((;), Xoshiro(3))
    @test length(draw.saved) == 3
    @test length(draw.direct) == 2

    # The frozen_values contract permits omission only for inputs used
    # exclusively through frozen definitions in the requested draw.
    shared = quote
        geometry = draw_geometry(x_fit)
        saved ~ Normal(geometry.location, 1)
        direct ~ Normal(x_fit[2], 1)
    end
    design = bound(shared, (;); frozen)
    @test prepare_generated(design, (:saved,))((;), Xoshiro(3)).saved == first(expected)
    @test_throws "absent input `x_fit`" prepare_generated(design, (:direct,))
    both = bound(shared, (; x_fit=[1., -7.]); frozen)
    @test prepare_generated(both, (:direct,))((;), Xoshiro(3)).direct ==
        rand(Xoshiro(3), Normal(-7., 1))
end

@testset "conditional draws of physical rows" begin
    retain = ReactiveKernelsPPL.RetainedRows
    normal = @rkppl begin
        eachrow(B[1:n, 1:length(mu)]) .~ MvNormalCholesky(mu, F)
    end
    student = @rkppl begin
        eachrow(B[1:n, 1:length(mu)]) .~ MvTDistCholesky(nu, mu, F)
    end
    mu = [0.2, -0.5]
    F = [2.0 0.0; -0.9 1.2]
    S = F * F'
    fitted = [1.25 -2.0; 0.7 1.5; 101.0 102.0]
    rows = [2, missing, 1]
    weights = [0.25, 4.0, 9.0]
    original = deepcopy((fitted, rows, weights))
    for (model, law, w) in ((normal(; n=3, mu, F), MvNormal(mu, S), nothing),
            (student(; n=3, mu, F, nu=5.0), MvTDist(5.0, mu, S), weights))
        q = prepare_generated(model)
        scored = prepare_generated(model; with_logdensity=true)
        for (k, j) in ((1, 2), (2, 1))
            B = retain(fitted, rows, [k]; weights=w)
            rng = Xoshiro(42)
            actual = q((; B), rng).B
            native = @inferred ReactiveKernelsPPL._draw_retained_rows(copy(rng), law, (3, 2), B)
            @test actual == native
            @test actual == q((; B), rng).B
            @test rand(copy(rng)) == rand(Xoshiro(42))
            oracle = copy(rng)
            expected = 0.0
            for (i, old) in enumerate(rows)
                if ismissing(old)
                    @test actual[i, :] == rand(oracle, law)
                    expected += logpdf(law, actual[i, :])
                else
                    @test actual[i, k] === fitted[old, k]
                    m = mu[j] + S[j,k] / S[k,k] * (fitted[old,k] - mu[k])
                    v = S[j,j] - S[j,k]^2 / S[k,k]
                    expected += logpdf(Normal(m, sqrt(v * (w === nothing ? 1 : w[old]))), actual[i,j])
                    @test actual[i, j] ≈ m + sqrt(v * (w === nothing ? 1 : w[old])) * randn(oracle)
                end
            end
            joint = scored((; B), rng)
            @test joint.values.B == actual
            @test joint.logdensity ≈ expected
        end
        # All maps and both column selections use a single draw program.
        full = retain(fitted, [3, 1, missing], [2, 1])
        r = scored((; B=full), Xoshiro(2))
        @test r.logdensity ≈ logpdf(law, r.values.B[3, :])
        @test q((; B=full), Xoshiro(2)).B == vcat(fitted[[3, 1], :], rand(Xoshiro(2), law)')
        @test q((; B=retain(fitted, rows, Int[])), Xoshiro(3)) == q((;), Xoshiro(3))
        @test length(q.variants) == 1
        @test q((; B=fitted), Xoshiro(3)).B === fitted
        @test length(q.variants) == 2
    end
    @test isequal(original, (fitted, rows, weights))

    # Neither the row count nor the map determines the number of draw calls
    # in the emitted program. The law also handles a joint residual block.
    factor = [1. 0 0 0; 0.5 2 0 0; 0.3 -0.8 1 0; 0.2 0.4 0.9 1]
    covariance = factor * factor'
    keep, free = [4, 2], [1, 3]
    old = [0.1 2.0 1.2 0.3]
    beta = covariance[free, keep] / covariance[keep, keep]
    C = covariance[free, free] - beta * covariance[keep, free]
    for n in (0, 1, 37)
        q = prepare_generated(normal(; n, mu=zeros(4), F=factor))
        B = retain(old, ones(Int, n), keep)
        result = q((; B), Xoshiro(4)).B
        scored = prepare_generated(normal(; n, mu=zeros(4), F=factor); with_logdensity=true)
        r = scored((; B), Xoshiro(4))
        @test r.values.B == result
        @test r.logdensity ≈ sum(i -> logpdf(MvNormal(beta * old[1, keep], Symmetric(C)),
            result[i, free]), 1:n; init=0.0)
        @test size(result) == (n, 4)
        @test count("_draw_retained_rows", string(code_expr(only(values(q.variants))))) == 1
        oracle = Xoshiro(4)
        for i in 1:n
            @test result[i, keep] == old[1, keep]
            @test result[i, free] ≈ beta * old[1, keep] + cholesky(Symmetric(C)).L * randn(oracle, 2)
        end
    end

    # A broadcast law has one location per design row.
    varying = @rkppl begin
        eachrow(B[1:n, 1:2]) .~ MvNormalCholesky.(eachrow(M), Ref(F))
    end
    M = [0.2 -1.0; 0.1 2.0]
    q = prepare_generated(varying(; n=2, M, F))
    values_in = retain(fitted, [1, 1], [1])
    out = q((; B=values_in), Xoshiro(7)).B
    rng = Xoshiro(7)
    @test out[:, 2] ≈ [M[i,2] - 0.45 * (fitted[1,1] - M[i,1]) + 1.2 * randn(rng) for i in 1:2]
    # A generated draw names the site and preserves the underlying shape error.
    shape_error(msg) = ArgumentError("draw at `B`: " * sprint(showerror, DimensionMismatch(msg)))
    bad_rows = shape_error("RetainedRows needs 2 row indices and a matrix with 2 columns")
    @test_throws bad_rows q((; B=retain(fitted, rows, [1])), rng)
    @test_throws ArgumentError q((; B=retain(fitted, [1, 4], [1])), rng)
    @test_throws ArgumentError q((; B=retain(fitted, [1, 2], [1, 1])), rng)
    @test_throws ArgumentError q((; B=retain(fitted, [1, 2], [3])), rng)
    @test_throws ArgumentError q((; B=retain(fitted, [1, 2], [1]; weights)), rng)
    t = prepare_generated(student(; n=2, mu, F, nu=5.0))
    @test_throws ArgumentError t((; B=values_in), rng)
    bad_weights = shape_error("RetainedRows needs one weight per fitted row")
    @test_throws bad_weights t((; B=retain(fitted, [2, 1], [2]; weights=[1.])), rng)
    @test_throws ArgumentError t((; B=retain(fitted, [2, 1], [2]; weights=[1., 0., 1.])), rng)
end

@testset "generation eligibility" begin
    flat = @rkppl begin x ~ Flat() end
    @test_throws "normalized conditional" prepare_prior(flat())
end

@testset "selecting a coefficient upstream of a joint response" begin
    model = quote
        a ~ Normal(0, 1)
        mu = a .+ x
        eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu, x)), Ref(F))
        residual = y2 .- x
    end
    data = (; x = [0.5, 1.0], F = [1.0 0.0; 0.2 1.0])
    bound = bind_data(lower_rkppl(model, data; conditioned=()), data)
    expected = rand(Xoshiro(11), Normal())
    @test prepare_generated(bound, (:a,))((;), Xoshiro(11)) == (; a=expected)
    q = prepare_generated(bound, (:mu,); with_logdensity=true)
    draw = q((;), Xoshiro(11))
    @test draw.values == (; mu=expected .+ data.x)
    @test draw.logdensity ≈ logpdf(Normal(), expected)

    # Neither column has an individual draw law. A request that reaches one
    # must report it as a sampled site, even when only a definition reads it.
    @test_throws "site `y1` needs an explicit sampling declaration" prepare_generated(bound, (:y1,))
    @test_throws "site `y2` needs an explicit sampling declaration" prepare_generated(bound, (:residual,))
    @test_throws "with a generation law" prepare_generated(bound)
    @test_throws "with a generation law" prepare_prior(bound)
end

# A value a fitted `@plate` defines is the model's array, one entry per cell
# in the range's order. A prior draw that reads it runs the plate's cell,
# computing its definitions from the draws above them.
@testset "prior draws read the values of a fitted plate" begin
    prior = @rkppl begin
        s ~ Exponential(1)
        @plate for i in eachindex(x)
            mu[i] = s * x[i]
        end
        w[1:n] .~ Normal.(mu, 1)
    end
    for x in (Float64[], [0.5, 1.5, 4.0])
        q = prepare_prior(prior(; x, n = length(x)))
        draw = q(Xoshiro(5))
        oracle = Xoshiro(5)
        s = rand(oracle, Exponential(1))
        @test draw == (; s, w = [rand(oracle, Normal(s * xi, 1)) for xi in x])
    end
end

# A sampled plate column is a parameter: a prior draw draws it in the cell,
# beside the values that cell computes for its law.
@testset "prior draws read the sampled values of a fitted plate" begin
    model = @rkppl begin
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            m[i] = s * x[i]
            z[i] ~ Normal(m[i], 1)
            mu[i] = 2 * z[i]
            y[i] ~ Normal(mu[i], 1)
        end
    end
    for x in (Float64[], [0.5, -1.0, 2.0])
        p = model(; x) | (; y = x .- 0.5)
        layout = assign_layout(p)
        prior = prepare_prior(p)(Xoshiro(12))
        oracle = Xoshiro(12)
        s = rand(oracle, Exponential(1))
        @test prior == (; s, z = [rand(oracle, Normal(s * xi, 1)) for xi in x])
        @test constrain(layout, unconstrain(layout, prior)).z ≈ prior.z
    end
end

# Values computed from other values of the same cell, of an earlier plate and
# of a definition between them, each from the one cell that defines it.
@testset "prior draws read chained values of fitted plates" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            eta[i] = a + b * x[i]
            rate[i] = exp(eta[i])
            y[i] ~ Normal(rate[i], 1)
        end
        total = sum(rate)
        @plate for i in eachindex(y)
            share[i] = rate[i] / total
            y2[i] ~ Normal(share[i], 1)
        end
        w[1:n] .~ Normal.(share, 1)
    end
    x = [0.1, -0.4, 0.8]
    q = prepare_prior(model(; x, n = 3) | (; y = [1.0, 0.0, 3.0], y2 = [0.2, 0.3, 0.5]))
    for seed in (9, 10)
        draw = q(Xoshiro(seed))
        oracle = Xoshiro(seed)
        a = rand(oracle, Normal(0, 1))
        b = rand(oracle, Normal(0, 1))
        rate = exp.(a .+ b .* x)
        @test keys(draw) == (:a, :b, :w)
        @test (draw.a, draw.b) == (a, b)
        @test draw.w ≈ [rand(oracle, Normal(r, 1)) for r in rate ./ sum(rate)]
    end
end

@testset "one stream per generated plate site and member" begin
    model = @rkppl begin
        @plate for i in eachindex(mu)
            z[i] .~ Normal.(mu[i], 1)
        end
    end
    query(mu) = prepare_generated(model(; mu), (:z,))
    rng = Xoshiro(17)
    streams = [Xoshiro(11), Xoshiro(23)]
    calls = Tuple{Symbol,Int}[]
    function choose(site, i)
        push!(calls, (site, i))
        return streams[i]
    end
    for n in (4, 1, 0)
        mu = [zeros(n), zeros(3)]
        q = query(mu)
        oracle = copy(rng)
        @test q((;), rng).z == [[rand(oracle, Normal(m, 1)) for m in row] for row in mu]
        empty!(calls)
        draw = q((;), rng; member_rng = choose)
        @test calls == [(:z, 1), (:z, 2)]
        @test draw.z == map(mu, [11, 23]) do row, seed
            r = Xoshiro(seed)
            [rand(r, Normal(m, 1)) for m in row]
        end
        @test draw.z isa Vector{Vector{Float64}}
        scored = prepare_generated(model(; mu), (:z,); with_logdensity=true)
        empty!(calls)
        r = scored((;), rng; member_rng = choose)
        @test r.values == draw
        @test calls == [(:z, 1), (:z, 2)]
        @test r.logdensity ≈ sum(sum(logpdf.(Normal(), row)) for row in draw.z)
        @test rng == Xoshiro(17) && streams == [Xoshiro(11), Xoshiro(23)]
    end
    empty!(calls)
    none = query(Vector{Float64}[])(Float64[], rng; member_rng = choose)
    @test isempty(calls) && isempty(none.z) && eltype(none.z) == Vector{Float64}
    missing_stream = (site, i) -> error("no stream for member $i")
    @test_throws "draw at `z`: no stream for member 1" query([zeros(1)])((;), rng; member_rng = missing_stream)
end

@testset "generated dependencies, supplied sites and sequential fallback" begin
    model = @rkppl begin
        @plate for i in eachindex(x)
            z[i] ~ Normal(x[i], 1)
            w[i] ~ Normal(z[i], 1)
            total[i] = w[i] + z[i]
            unused[i] ~ Normal(0, 1)
        end
        extra ~ Normal(0, 1)
    end
    x = [0.5, 1.0]
    q = prepare_generated(model(; x), (:total, :extra))
    calls = Tuple{Symbol,Int}[]
    function choose(site, i)
        push!(calls, (site, i))
        return site === :z ? Xoshiro(i) : nothing
    end
    z = [rand(Xoshiro(i), Normal(x[i], 1)) for i in eachindex(x)]
    oracle = Xoshiro(9)
    total = [v + rand(oracle, Normal(v, 1)) for v in z]
    extra = rand(oracle, Normal(0, 1))
    @test q(Float64[], Xoshiro(9); member_rng = choose) == (; total, extra)
    @test calls == [(:z, 1), (:w, 1), (:z, 2), (:w, 2)]
    empty!(calls)
    @test q((; z), Xoshiro(9); member_rng = choose) == (; total, extra)
    @test calls == [(:w, 1), (:w, 2)]
    # A cached variant also takes the lookup from the current invocation.
    seeded = q((; z), Xoshiro(9); member_rng = (site, i) -> Xoshiro(10 + i))
    @test seeded.total == [z[i] + rand(Xoshiro(10 + i), Normal(z[i], 1)) for i in eachindex(z)]
    @test seeded.extra == rand(Xoshiro(9), Normal(0, 1))

    scored = prepare_generated(model(; x), (:total, :extra); with_logdensity=true)
    r = scored(Float64[], Xoshiro(9); member_rng = choose)
    @test r.values == (; total, extra)
    fresh = sum(logpdf.(Normal.(z, 1), total .- z)) + logpdf(Normal(), extra)
    @test r.logdensity ≈ sum(logpdf.(Normal.(x, 1), z)) + fresh
    empty!(calls)
    supplied = scored((; z), Xoshiro(9); member_rng = choose)
    @test calls == [(:w, 1), (:w, 2)]
    @test supplied.values == r.values
    @test supplied.logdensity ≈ fresh
end

@testset "a repeated submodel identifies its site by authored path" begin
    model = @rkppl begin
        @plate for i in eachindex(mu)
            sensors[i] ~ DrawFixtures.member(mu[i])
        end
    end
    path = Symbol("sensors.group.z")
    function effects(mu, ids, position)
        bound = model(; mu)
        @test path in authored_roles(bound).generated
        q = prepare_generated(bound, (path,))
        streams = Dict(path => [Xoshiro(100id + position) for id in ids])
        draw = q((;), Xoshiro(9); member_rng = (site, i) -> streams[site][i])
        return draw.sensors.group.z
    end
    first_draw = effects([zeros(4), ones(3)], [1, 2], 7)
    @test effects([ones(3), zeros(0)], [2, 1], 7)[1] == first_draw[2]
    @test effects([zeros(1), ones(3)], [1, 2], 8)[2] != first_draw[2]
end

# A value that a generated call computes has a name `authored_roles` lists, so a
# selection returns it, in the call's record. It was accepted and left out
# without a message (snag `ReactiveKernelsPPL/snags/prepare-generate-9f8d58d8`).
@testset "a selection returns the values a submodel call computes" begin
    x = [1.0, 2.0]
    model = @rkppl begin
        s ~ DrawFixtures.station(x)
        top = 2 .* s.plain.moved
    end
    bound = model(; x)
    draw(names...; given = (;)) = prepare_generated(bound, names)(given, Xoshiro(1))
    offset, z = let oracle = Xoshiro(1)
        rand(oracle, Normal(0, 1)), rand(oracle, Normal(0, 1))
    end
    moved, loc = x .+ offset, z .* x
    total = sum(2 .* moved) + sum(loc)
    whole = prepare_generated(bound)(Float64[], Xoshiro(1))
    @test whole == (; s = (; offset, w = (; z)), top = 2 .* moved)
    @test draw(:s) == (; whole.s)
    @test draw(Symbol("s.plain.moved")) == (; s = (; plain = (; moved)))
    @test draw(:s, Symbol("s.plain.moved"), Symbol("s.total")) ==
        (; s = (; offset, plain = (; moved), w = (; z), total))
    # A nested call's name is its record if it samples, else what it returns.
    given = (; s = (; offset, w = (; z)))
    @test draw(Symbol("s.w"); given) == (; s = (; w = (; z)))
    @test draw(Symbol("s.w"), Symbol("s.w.loc"); given) == (; s = (; w = (; z, loc)))
    @test draw(Symbol("s.plain"); given) == (; s = (; plain = 2 .* moved))
    # Every listed name selects something, and the result holds its value.
    for name in authored_roles(bound).generated
        path = Symbol.(split(String(name), '.'))
        value = foldl((v, k) -> v[k], path; init = draw(name; given))
        @test value isa Union{Number,AbstractArray,NamedTuple}
    end
    scored = prepare_generated(bound, (Symbol("s.plain.moved"),); with_logdensity = true)
    r = scored(Float64[], Xoshiro(1))
    @test r.values == (; s = (; plain = (; moved)))
    @test r.logdensity ≈ logpdf(Normal(0, 1), offset)

    # A returned value and a local of its call do not fit under one name.
    @test_throws "`s.plain` is the value its submodel call returns and `s.plain.moved`" draw(
        Symbol("s.plain"), Symbol("s.plain.moved"))
    # A name that holds nothing in a draw is refused, here the call itself.
    unread = @rkppl begin
        b ~ Normal(0, 1)
        c ~ DrawFixtures.located(x, b)
    end
    b = offset
    @test prepare_generated(unread(; x), (Symbol("c.loc"),))((;), Xoshiro(1)) == (; c = (; loc = x .+ b))
    @test_throws "`c` is not a generated quantity of this model; it has `b`, `c.loc`" prepare_generated(
        unread(; x), (:c,))

    # One entry per cell of a plate, ragged and empty ones included.
    cells = @rkppl begin
        @plate for i in eachindex(xs)
            k[i] ~ DrawFixtures.station(xs[i])
        end
    end
    xs = [[1.0, 2.0], Float64[], [3.0]]
    name = Symbol("k.plain.moved")
    got = prepare_generated(cells(; xs), (:k, name))((;), Xoshiro(3)).k
    @test got.plain.moved == [xs[i] .+ got.offset[i] for i in eachindex(xs)]
    @test prepare_generated(cells(; xs = xs[2:2]), (name,))((;), Xoshiro(3)).k.plain.moved == [Float64[]]
end

# `@generate` was removed: generated quantities are what activity analysis
# finds, never an author's marking (decision 00ksn5f). A model that still
# uses it is refused when it lowers.
@testset "a model with `@generate` is refused" begin
    source = quote
        a ~ Normal(0, 1)
        @generate b ~ Normal(a, 1)
    end
    @test_throws "`@generate` was removed" lower_rkppl(source, (;); mod = @__MODULE__)
end

# A cell reads its own column as Julia's loop does: an earlier cell's entry is
# there. The column read without an index is not complete yet, and is refused.
@testset "a generated cell reads an earlier entry of its own column" begin
    x = [1.0, 3.0]
    earlier = @rkppl begin
        theta ~ Normal(0, 1)
        y ~ Normal(theta, 1)
        shift ~ Normal(theta, 1)
        @plate for i in eachindex(x)
            v[i] = x[i] + shift
            u[i] = v[1]
        end
    end
    p = earlier(; x) | (; y = 0.7)
    @test authored_roles(p).generated == [:shift, :v, :u]
    draw = prepare_generated(p)((; theta = 1.25), Xoshiro(1))
    @test draw.shift == rand(Xoshiro(1), Normal(1.25, 1))
    @test draw.v == x .+ draw.shift
    @test draw.u == fill(first(draw.v), length(x))
    function refusal(cell)
        source = quote
            theta ~ Normal(0, 1)
            y ~ Normal(theta, 1)
            shift ~ Normal(theta, 1)
            @plate for i in eachindex(groups)
                $(cell.args...)
            end
        end
        data = (; groups = [1.0, 3.0], y = 0.7)
        try
            plan = lower_rkppl(source, data; mod = @__MODULE__, conditioned = (:y,))
            prepare_generated(bind_data(plan, data))
        catch e
            e isa ReactiveKernelsPPL.SurfaceLoweringError || rethrow()
            return sprint(showerror, e)
        end
        return "prepared"
    end
    @test occursin("reads `x` without an index", refusal(quote
        x[i] = groups[i] + shift
        u[i] = sum(x)
    end))
end

# `q(draw, rng)` takes the values a caller supplies. One value for four rows
# broadcast over all of them, and a quantity that only reads the array took
# whatever length it had. The layout states the size, as for `unconstrain`.
@testset "a supplied array parameter must have its size" begin
    x, y = [0.0, 10.0, 20.0, 30.0], [5.0, 6.0, 7.0, 8.0]
    observed = @rkppl begin
        lam ~ Gamma(2, 2)
        c[axes(y, 1)] .~ Poisson.(lam)
        y .~ Normal.(c, 1.0)
        yrep .~ Normal.(c .+ x, 1e-9)
    end
    bound = @rkppl begin
        lam ~ Gamma(2, 2)
        c[axes(x, 1)] .~ Poisson.(lam)
        y .~ Normal.(c, 1.0)
        yrep .~ Normal.(c .+ x, 1e-9)
    end
    looped = @rkppl begin
        lam ~ Gamma(2, 2)
        @plate for i in eachindex(y)
            c[i] ~ Poisson(lam)
            y[i] ~ Normal(c[i], 1.0)
        end
        yrep .~ Normal.(c .+ x, 1e-9)
    end
    for model in (observed, bound, looped)
        q = prepare_generated(model(; x) | (; y))
        @test q((; lam = 6.0, c = [1, 2, 3, 4]), Xoshiro(1)).yrep ≈ [1, 12, 23, 34]
        for c in (Int[], [5], [1, 2, 3], [1, 2, 3, 4, 5], [1 2; 3 4])
            @test_throws "integer parameter `(:c,)` requires an integer array of size (4,)" q(
                (; lam = 6.0, c), Xoshiro(1))
        end
    end
    declared = @rkppl begin
        c[axes(x, 1)] .~ Normal.(0.0, 1.0)
        y .~ Normal.(c, 1.0)
        yrep .~ Normal.(c, 1e-9)
    end
    celled = @rkppl begin
        @plate for i in eachindex(y)
            c[i] ~ Normal(0.0, 1.0)
            y[i] ~ Normal(c[i], 1.0)
        end
        yrep .~ Normal.(c, 1e-9)
    end
    for (model, data) in ((declared, (; x)), (celled, (;)))
        q = prepare_generated(model(; data...) | (; y))
        @test q((; c = [1.0, 2.0, 3.0, 4.0]), Xoshiro(1)).yrep ≈ 1:4
        for c in (Float64[], [5.0], [1.0, 2.0, 3.0], collect(1.0:5.0))
            @test_throws "parameter c has size ($(length(c)),), want (4,)" q((; c), Xoshiro(1))
        end
    end
    matrix = @rkppl begin
        B[1:2, axes(x, 1)] .~ Normal.(0.0, 1.0)
        y .~ Normal.(B[1, :], 1.0)
        total = sum(B)
        yrep ~ Normal(total, 1e-9)
    end
    q = prepare_generated(matrix(; x) | (; y))
    @test q((; B = ones(2, 4)), Xoshiro(1)).yrep ≈ 8
    @test_throws "array parameter B has size (4, 2), want (2, 4)" q((; B = ones(4, 2)), Xoshiro(1))
end

# A draw of a fit may hold arrays of another size, or lack them, on a design
# where the requested quantities do not read them.
@testset "a supplied array parameter nothing reads may have any size" begin
    model = @rkppl begin
        a[1:J] .~ Normal.(0.0, 1.0)
        e[axes(x, 1)] .~ Normal.(0.0, 1.0)
        y .~ Normal.(a[g] .+ e, 1.0)
        yrep .~ Normal.(a[g] .+ e, 1e-9)
        ynew .~ Normal.(a[g], 1e-9)
    end
    plan = model(; x = zeros(4), g = [1, 2, 2, 1], J = 2) | (; y = ones(4))
    a = [1.0, 2.0]
    q = prepare_generated(plan, (:ynew,))
    for draw in ((; a, e = [7.0]), (; a, e = zeros(9)), (; a))
        @test q(draw, Xoshiro(1)).ynew ≈ [1, 2, 2, 1]
    end
    @test_throws "array parameter a has size (3,), want (2,)" q((; a = [1.0, 2.0, 3.0]), Xoshiro(1))
    @test_throws "array parameter e has size (1,), want (4,)" prepare_generated(plan)(
        (; a, e = [7.0]), Xoshiro(1))
end

# Without `y` the binding has no number of rows for `c`: the layout's one row
# stands in for it and is no size to check.
@testset "a supplied array parameter only an absent observation sizes" begin
    counted = @rkppl begin
        c[axes(y, 1)] .~ Poisson.(2.0)
        y .~ Normal.(c, 1.0)
        yrep ~ Normal(sum(c), 1e-9)
    end
    declared = @rkppl begin
        c[axes(y, 1)] .~ Normal.(0.0, 1.0)
        y .~ Normal.(c, 1.0)
        yrep ~ Normal(sum(c), 1e-9)
    end
    looped = @rkppl begin
        @plate for i in eachindex(y)
            c[i] ~ Normal(0.0, 1.0)
            y[i] ~ Normal(c[i], 1.0)
        end
        yrep ~ Normal(sum(c), 1e-9)
    end
    for (model, one) in ((counted, 1), (declared, 1.0), (looped, 1.0))
        fitted = model() | (; y = ones(4))
        q = prepare_generated(bind_data(fitted, (;)), (:yrep,))
        for n in (1, 4, 6)
            @test q((; c = fill(one, n)), Xoshiro(1)).yrep ≈ n
        end
        @test_throws Exception prepare_generated(fitted, (:yrep,))((; c = [one]), Xoshiro(1))
    end
end

module _SizedSubmodels
using ReactiveKernelsPPL, Distributions
@rkppl effects(n) = begin
    c[1:n] .~ Normal.(0.0, 1.0)
    return c
end
outer = @rkppl begin
    s ~ effects(4)
    y .~ Normal.(s, 1.0)
    yrep .~ Normal.(s .+ x, 1e-9)
end
end
@testset "a supplied submodel array names its author path" begin
    plan = _SizedSubmodels.outer(; x = zeros(4)) | (; y = ones(4))
    q = prepare_generated(plan)
    draw = constrain(assign_layout(plan), [1.0, 2.0, 3.0, 4.0])
    @test q(draw, Xoshiro(1)).yrep ≈ 1:4
    short = draw.s isa NamedTuple ? (; s = (; c = [5.0])) : (; s = [5.0])
    @test_throws r"array parameter s(\.c)? has size \(1,\), want \(4,\)" q(short, Xoshiro(1))
end
