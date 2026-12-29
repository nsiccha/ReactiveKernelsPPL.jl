module ActivityRoleTests
using Test, Random, Distributions, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme
using LogExpFunctions: logistic

# Which unobserved sampled sites the sampler fits follows from the program
# (decision 00ksn5f; todo 0djb1l0): a site whose value reaches a likelihood
# term is a parameter, and one that reaches none is a generated quantity. A
# generated quantity has no coordinate and no density, the density and its
# gradient compute nothing of it, and `prepare_generated` draws it at a
# parameter draw. No annotation marks it.

const PPL = ReactiveKernelsPPL
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

module Fixtures
using ReactiveKernelsPPL
using Random
struct Shift{T}
    lower::T
end
ReactiveKernelsPPL.sampling_draw(rng, d::Shift) = d.lower + randexp(rng)
ReactiveKernelsPPL.sampling_logdensity(d::Shift, x) = x > d.lower ? d.lower - x : -Inf
ReactiveKernelsPPL.sampling_geometry(::Type{Shift}, args, shape) =
    ParameterGeometry(shape, 1; support = :lower_bounded,
        constrain = (u, shape, lo) -> lo + exp(only(u)),
        unconstrain = (v, shape, lo) -> [log(v - lo)],
        logjac = (u, shape, lo) -> only(u))
# A density above `lower` whose mass, `1 / rate`, moves with `rate`. It has a
# geometry and no draw.
struct Decay{T,R}
    lower::T
    rate::R
end
ReactiveKernelsPPL.sampling_logdensity(d::Decay, x) = x > d.lower ? -d.rate * (x - d.lower) : -Inf
ReactiveKernelsPPL.sampling_geometry(::Type{Decay}, args, shape) =
    ParameterGeometry(shape, 1; support = :lower_bounded,
        constrain = (u, shape, lo, rate) -> lo + exp(only(u)),
        unconstrain = (v, shape, lo, rate) -> [log(v - lo)],
        logjac = (u, shape, lo, rate) -> only(u))
# A score for a value someone else supplies: neither a geometry nor a draw.
struct Score{T}
    mu::T
end
ReactiveKernelsPPL.sampling_logdensity(d::Score, y) = -(y - d.mu)^2 / 2
inner(mu) = error("the fragment expands structurally")
const fragment = RKPPLSubmodel(:inner, [:mu], quote
    b ~ Shift(mu)
    return b
end, @__MODULE__)
ReactiveKernelsPPL.sampling_fragment(::typeof(inner)) = fragment
pair(mu) = error("the fragment expands structurally")
const pair_fragment = RKPPLSubmodel(:pair, [:mu], quote
    scale ~ Shift(0.0)
    z ~ Shift(mu)
    return scale * z
end, @__MODULE__)
ReactiveKernelsPPL.sampling_fragment(::typeof(pair)) = pair_fragment
# The same density-only law under a name the fragment's module binds.
const bound_law = Decay
decaying(rate) = error("the fragment expands structurally")
const decay_fragment = RKPPLSubmodel(:decaying, [:rate], quote
    x ~ bound_law(0.0, rate)
    return x
end, @__MODULE__)
ReactiveKernelsPPL.sampling_fragment(::typeof(decaying)) = decay_fragment
end

coordinates(plan) = [e.name for e in assign_layout(plan).entries]
# This module binds a function under a name a model below samples.
shadowed(x) = exp(x)

generated(plan) = plan.draw_source.generated
plan_of(bound) = bound isa StructuralPlan ? bound : bind_data(bound)

function density_and_gradient(plan, u)
    built = build_kernel(plan)
    q = prepare_sampler(built, plan, u; backend = BACKEND)
    g = zeros(length(u))
    value, _ = Base.invokelatest(sampler_value_and_gradient!, q, g, u)
    return value, g
end

const x = [0.5, 1.5, 4.0]
const y = x .+ 0.25

@testset "an unread draw in a plate is a generated quantity" begin
    # Use a distinct power-of-two scale for exact seeded comparisons. Normal
    # uses muladd, which may fuse in only one of the two draw paths.
    with = @rkppl begin
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            mu[i] = s * x[i]
            y[i] ~ Normal(mu[i], 1)
            yrep[i] ~ Normal(mu[i], 32.0)
        end
        total = sum(yrep)
    end
    without = @rkppl begin
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            mu[i] = s * x[i]
            y[i] ~ Normal(mu[i], 1)
        end
    end
    p = plan_of(with(; x) | (; y))
    reference = plan_of(without(; x) | (; y))
    @test coordinates(p) == coordinates(reference) == [:s]
    @test generated(p) == [:yrep, :total]
    @test p.draw_source.generated_sites == [:yrep]
    @test isempty(generated(reference))
    scored = prepare_generated(p, (:total,); with_logdensity=true)
    # The density and its gradient are those of the model without the draw.
    for u in ([0.3], [-1.2])
        @test density_and_gradient(p, u) == density_and_gradient(reference, u)
    end
    # The prepared density program holds nothing of the generated law.
    built = build_kernel(p)
    program = string(ReactiveKernels.code_expr(prepare_query(built, p, :sampler)))
    @test !occursin("32.0", program)
    @test !haskey(built.spec.ports, :yrep)
    @test !haskey(built.spec.ports, :total)
    @test_throws "`yrep` is a generated quantity" prepare_query(
        built, p, indexed_value(:yrep); base = [0.0], coordinates = [1])
    # A generated draw runs each cell once, from the parameter draw.
    q = prepare_generated(p)
    for (seed, s) in ((3, 0.7), (4, 2.5))
        draw = q((; s), Xoshiro(seed))
        oracle = Xoshiro(seed)
        yrep = [rand(oracle, Normal(s * xi, 32.0)) for xi in x]
        @test keys(draw) == (:yrep, :total)
        @test draw.yrep == yrep
        @test draw.total == sum(yrep)
        u = [log(s)]
        @test q(u, Xoshiro(seed)) == q(constrain(assign_layout(p), u), Xoshiro(seed))
        r = scored(u, Xoshiro(seed))
        @test r.values == (; total=q(u, Xoshiro(seed)).total)
        @test r.logdensity ≈ sum(logpdf.(Normal.(s .* x, 32.0), yrep))
        @test scored((; s, yrep), Xoshiro(seed)).logdensity == 0
    end
    # The caller's stream is not advanced.
    stream = Xoshiro(11)
    q((; s = 1.0), stream)
    @test stream == Xoshiro(11)
    # The joint prior draws the parameter and the generated site.
    prior = prepare_prior(p)(Xoshiro(5))
    oracle = Xoshiro(5)
    s = rand(oracle, Exponential(1))
    @test prior == (; s, yrep = [rand(oracle, Normal(s * xi, 32.0)) for xi in x])
    # An empty plate has empty draws.
    none = prepare_generated(with(; x = Float64[]) | (; y = Float64[]))((; s = 1.0), Xoshiro(1))
    @test none.yrep == Float64[] && none.total == 0
    for n in (0, 1, 41)
        data = with(; x=ones(n)) | (; y=zeros(n))
        query = prepare_generated(data, (:total,); with_logdensity=true)
        @test count("_draw_records", string(code_expr(query))) == 1
        @test length(query.inputs.cells) == 1
        cell = only(query.inputs.cells)
        @test count("_draw_event", string(ReactiveKernels._program_expression(cell.native))) == 1
        r = query((; s=1.0), Xoshiro(1))
        oracle = Xoshiro(1)
        law = Normal(1.0, 32.0)
        draws = Float64[rand(oracle, law) for _ in 1:n]
        @test r.values == (; total=sum(draws))
        @test r.logdensity ≈ sum(logpdf.(law, draws))
    end
end

@testset "the density computes no definition that no likelihood reads" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        extra = exp(a) + 17.25
        y .~ Normal.(a .* x, 1)
    end
    p = plan_of(m(; x) | (; y))
    @test coordinates(p) == [:a]
    @test isempty(generated(p))
    built = build_kernel(p)
    @test !occursin("17.25", string(ReactiveKernels.code_expr(prepare_query(built, p, :sampler))))
    # The definition is a value of the model, computed when a query asks.
    @test Base.invokelatest(prepare_query(built, p, (:extra,)), [0.3]) == exp(0.3) + 17.25
end

@testset "with nothing observed every site is drawn" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        h = a + 1
        b ~ Fixtures.Shift(h)
    end
    p = plan_of(m())
    @test assign_layout(p).total == 0
    @test generated(p) == [:a, :h, :b]
    @test p.draw_source.generated_sites == [:a, :b]
    built = build_kernel(p)
    @test Base.invokelatest(prepare_query(built, p, :sampler), Float64[]) == 0
    for seed in (1, 2)
        oracle = Xoshiro(seed)
        a = rand(oracle, Normal(0, 1))
        b = a + 1 + randexp(oracle)
        @test prepare_generated(p)(Float64[], Xoshiro(seed)) == (; a, h = a + 1, b)
        @test prepare_generated(p)((;), Xoshiro(seed)) == (; a, h = a + 1, b)
        @test prepare_prior(p)(Xoshiro(seed)) == (; a, b)
    end
end

@testset "a response the call omits is drawn, and one it conditions on is fitted" begin
    m = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        sigma ~ Exponential(1.0)
        mu = a .+ b .* x
        y .~ Normal.(mu, sigma)
    end
    fitted = plan_of(m(; x) | (; y))
    @test coordinates(fitted) == [:a, :b, :sigma]
    @test isempty(generated(fitted))
    @test prepare_generated(fitted)([0.1, 0.2, 0.3], Xoshiro(1)) == (;)
    prior = plan_of(m(; x))
    @test assign_layout(prior).total == 0
    @test generated(prior) == [:a, :b, :sigma, :mu, :y]
    # Without the observation, mu reads generated draws. Sampler coordinates
    # alone cannot supply them. A misspelling has no such role.
    built = build_kernel(prior)
    err = try
        prepare_query(built, prior, (:mu,))
    catch e
        e
    end
    @test err isa ContractValidationError
    @test occursin("`mu` is a generated quantity", sprint(showerror, err))
    @test occursin("prepare_generated(plan, (:mu,))(draw, rng)", sprint(showerror, err))
    @test_throws KeyError prepare_query(built, prior, (:muu,))
    @test_throws KeyError prepare_query(built, prior, (:muu, :mu))
    @test Base.invokelatest(prepare_query(build_kernel(fitted), fitted, (:mu,)),
        [0.1, 0.2, 0.3]) ≈ 0.1 .+ 0.2 .* x
    draw = prepare_generated(prior)(Float64[], Xoshiro(6))
    # The call the refusal names recomputes mu from a draw's a and b.
    @test prepare_generated(prior, (:mu,))((; draw.a, draw.b), Xoshiro(0)) ==
        (; mu = draw.mu)
    oracle = Xoshiro(6)
    a = rand(oracle, Normal(0, 5))
    b = rand(oracle, Normal(0, 2))
    sigma = rand(oracle, Exponential(1.0))
    mu = a .+ b .* x
    @test draw == (; a, b, sigma, mu, y = [rand(oracle, Normal(m, sigma)) for m in mu])
end

@testset "a site that reaches an observation through other sites is fitted" begin
    m = @rkppl begin
        mu0 ~ Normal(0, 1)
        tau ~ Exponential(1)
        theta[1:J] .~ Normal.(mu0, tau)
        y .~ Normal.(theta[g], 1)
        ynew[1:J] .~ Normal.(theta, 1)
    end
    p = plan_of(m(; J = 2, g = [1, 1, 2]) | (; y))
    @test coordinates(p) == [:mu0, :tau, :theta]
    @test generated(p) == [:ynew]
    theta = [0.4, -0.6]
    draw = prepare_generated(p)((; mu0 = 0.1, tau = 0.8, theta), Xoshiro(7))
    oracle = Xoshiro(7)
    @test draw == (; ynew = [rand(oracle, Normal(t, 1)) for t in theta])
end

@testset "a site's role does not depend on where its statement stands" begin
    before = @rkppl begin
        a ~ Normal(0, 1)
        z ~ Normal(a, 1)
        w[1:n] .~ Normal.(z, 1)
        y ~ Normal(a, 1)
    end
    after = @rkppl begin
        a ~ Normal(0, 1)
        y ~ Normal(a, 1)
        z ~ Normal(a, 1)
        w[1:n] .~ Normal.(z, 1)
    end
    for m in (before, after)
        p = plan_of(m(; n = 2) | (; y = 0.3))
        @test coordinates(p) == [:a]
        @test generated(p) == [:z, :w]
        draw = prepare_generated(p)((; a = 0.2), Xoshiro(8))
        oracle = Xoshiro(8)
        z = rand(oracle, Normal(0.2, 1))
        @test draw == (; z, w = [rand(oracle, Normal(z, 1)) for _ in 1:2])
        value, gradient = density_and_gradient(p, [0.2])
        @test value ≈ logpdf(Normal(0, 1), 0.2) + logpdf(Normal(0.2, 1), 0.3)
        @test gradient ≈ [-0.2 + (0.3 - 0.2)]
    end
end

@testset "a definition is generated only when it reads a draw" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        h = 2 * a
        z ~ Normal(h, 1)
        w = z + h
        y ~ Normal(a, 1)
    end
    p = plan_of(m() | (; y = 0.3))
    @test coordinates(p) == [:a]
    @test generated(p) == [:z, :w]
    built = build_kernel(p)
    @test Base.invokelatest(prepare_query(built, p, (:h,)), [0.4]) == 0.8
    @test_throws "`z` is a generated quantity" prepare_query(built, p, (:h, :z))
    draw = prepare_generated(p)([0.4], Xoshiro(9))
    z = rand(Xoshiro(9), Normal(0.8, 1))
    @test draw == (; z, w = z + 0.8)
end

@testset "a density factor keeps what it reads" begin
    # A law on a value another statement gives is a term of the density.
    m = @rkppl begin
        a ~ Normal(0, 1)
        h = a + 1
        h ~ Normal(0, 2)
    end
    p = plan_of(m())
    @test coordinates(p) == [:a]
    @test isempty(generated(p))
    value, gradient = density_and_gradient(p, [0.3])
    @test value ≈ logpdf(Normal(0, 1), 0.3) + logpdf(Normal(0, 2), 1.3)
    @test gradient ≈ [-0.3 - 1.3 / 4]
end

@testset "a caller-owned law without a draw is a density, and its site a parameter" begin
    # `Decay`'s mass, `1 / r`, moves with `r`: `x` is evidence about `r` though
    # nothing reads `x`. The law has a geometry and no draw, so it is a
    # density only and `x` stays fitted with what its law reads, as before
    # 0.2.20. `b`, under a built-in law, is drawn.
    density = @rkppl begin
        r ~ Exponential(1)
        x ~ Fixtures.Decay(0.0, r)
        b ~ Normal(0, 1)
    end
    p = plan_of(density())
    @test coordinates(p) == [:r, :x]
    @test generated(p) == [:b]
    u = [0.3, -0.2]
    r, x = exp.(u)
    value, gradient = density_and_gradient(p, u)
    @test value ≈ -r + u[1] - r * x + u[2]
    @test gradient ≈ [-r + 1 - r * x, -r * x + 1]
    # The same holds in a `@plate` cell.
    cells = @rkppl begin
        r ~ Exponential(1)
        @plate for i in 1:2
            x[i] ~ Fixtures.Decay(0.0, r)
        end
    end
    @test generated(plan_of(cells())) == Symbol[]
    # In a submodel body the law is the one the body's module binds.
    nested = @rkppl begin
        r ~ Exponential(1)
        branch ~ Fixtures.decaying(r)
    end
    p = plan_of(nested())
    @test assign_layout(p).total == 2
    @test isempty(generated(p))

    # A law that supplies its draw is a distribution: its unread site is drawn.
    drawn = @rkppl begin
        r ~ Exponential(1)
        x ~ Fixtures.Shift(r)
    end
    p = plan_of(drawn())
    @test isempty(coordinates(p))
    @test generated(p) == [:r, :x]

    # A law without a geometry is no latent's law. A response the caller
    # leaves out under it is generated: nothing is fitted, the other draws
    # are those of the model, and only a draw that asks for the response
    # says what the law lacks.
    scored = @rkppl begin
        a ~ Normal(0, 1)
        y ~ Fixtures.Score(a)
    end
    p = plan_of(scored())
    @test isempty(coordinates(p))
    @test generated(p) == [:a, :y]
    @test prepare_generated(p, (:a,))(Float64[], Xoshiro(2)) == (; a = rand(Xoshiro(2), Normal(0, 1)))
    @test_throws "needs a sampling_draw method" prepare_generated(p)(Float64[], Xoshiro(2))
    @test coordinates(plan_of(scored() | (; y = 0.4))) == [:a]

    # A law the model module does not bind is refused when the model is
    # lowered, also at a site nothing reads.
    @test_throws SurfaceLoweringError lower_rkppl(quote
        a ~ Normal(0, 1)
        q ~ Nowhere(1)
        y ~ Normal(a, 1)
    end, (; y = 0.1); conditioned = (:y,), mod = @__MODULE__)
end

@testset "a submodel's sites follow the same rule" begin
    m = @rkppl begin
        location ~ Normal(0, 1)
        branch ~ Fixtures.inner(location)
        y ~ Normal(location, 1)
    end
    p = plan_of(m() | (; y = 0.5))
    @test assign_layout(p).total == 1
    draw = prepare_generated(p)([0.25], Xoshiro(10))
    @test draw.branch.b == 0.25 + randexp(Xoshiro(10))
    @test_throws "`branch.b` is a generated quantity" prepare_query(
        build_kernel(p), p, (Symbol("branch.b"),))
    # Read by the observation, the same site is a parameter.
    read = @rkppl begin
        location ~ Normal(0, 1)
        branch ~ Fixtures.inner(location)
        y ~ Normal(branch, 1)
    end
    q = plan_of(read() | (; y = 0.5))
    @test assign_layout(q).total == 2
    @test isempty(generated(q))
end

@testset "a call on a model value is refused though no value reads it" begin
    # `shadowed` is a model value, and a call on it is refused. No value reads
    # it; were it cut from the fitted program, the call would name this
    # module's function instead, and the model would lower and fit.
    refused = "which is a model value, not a function"
    called = quote
        shadowed ~ Normal(0, 1)
        f = shadowed(0.1)
        y ~ Normal(f, 1)
    end
    @test_throws refused lower_rkppl(called, (; y = 0.5); mod = @__MODULE__, conditioned = (:y,))
    dotted = quote
        shadowed ~ Normal(0, 1)
        f = shadowed.(x)
        y .~ Normal.(f, 1)
    end
    @test_throws refused lower_rkppl(dotted, (; x = [0.1, 0.2], y = [0.5, 0.4]);
        mod = @__MODULE__, conditioned = (:y,))
    # The same for a model value taken as a law.
    law = quote
        shadowed ~ Normal(0, 1)
        y ~ shadowed(0.1)
    end
    @test_throws refused lower_rkppl(law, (; y = 0.5); mod = @__MODULE__, conditioned = (:y,))
    # Without the sampled value the name is the module's function.
    plain = quote
        f = shadowed(0.1)
        y ~ Normal(f, 1)
    end
    p = bind_data(lower_rkppl(plain, (; y = 0.5); mod = @__MODULE__, conditioned = (:y,)), (; y = 0.5))
    @test assign_layout(p).total == 0
end

# Julia calls the value there, a `MethodError`. These models computed with the
# function that the name means outside the model.
twice(x) = 2x
@testset "a call on a name that a statement or a loop defines is refused" begin
    refused = "which is a model value, not a function"
    flat = (; x = [-1.0, 1.0], y = [0.1, 0.2])
    ragged = (; x = [-1.0, 1.0], y = [[0.1, 0.2], [0.3]])
    lower(source, data) = bind_data(lower_rkppl(source, data; mod = @__MODULE__,
        conditioned = (:y,)), data)
    for head in (:twice, :exp)
        @test_throws refused lower(quote
            a ~ Normal(0, 1)
            $head = 2a
            y .~ Normal.($head(0.5), 1)
        end, flat)
        @test_throws "in a `@plate` cell, the statement at line" lower(quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                $head = a * x[i]
                m = $head(0.5)
                y[i] ~ Normal(m, 1)
            end
        end, flat)
        # The enclosing cell's value, and a call per element.
        @test_throws refused lower(quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                $head = a * x[i]
                @plate for j in eachindex(y[i])
                    y[i][j] ~ Normal($head(0.5), 1)
                end
            end
        end, ragged)
        @test_throws refused lower(quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                $head = a * x[i]
                y[i] .~ Normal.($head.(0.5), 1)
            end
        end, ragged)
        @test_throws "in a `@scan`, the statement at line" lower(quote
            a ~ Normal(0, 1)
            @scan begin
                s[1] = a
                for t in 2:length(y)
                    $head = a * x[t]
                    s[t] = s[t - 1] + $head(0.5)
                end
            end
            y .~ Normal.(s, 1)
        end, flat)
    end
    # A name that a function binds is its own, and a cell's name ends with the cell.
    kept = lower(quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            twice = a * x[i]
            m = sum(v -> v * twice, x)
            y[i] ~ Normal(m + twice, 1)
        end
        z = twice(a)
    end, flat)
    @test prepare_query(build_kernel(kept), kept, (:z,))([0.7]) ≈ 1.4
end

@testset "a cell local read outside its plate is refused by name" begin
    # Nothing but the misplaced read reaches the plate. Cut, the read would
    # be of a name nothing defines; kept, lowering names the cell local.
    outside = quote
        a ~ Normal(0, 1)
        s ~ Exponential(1.0)
        @plate for i in eachindex(x)
            m = a + x[i]
            c[i] = 2 * m
        end
        y .~ Normal.(m, s)
    end
    data = (; x = [0.1, 0.2], y = [0.3, 0.4])
    @test_throws "`m` is a cell local of the `@plate`" lower_rkppl(outside, data;
        conditioned = (:y,), mod = @__MODULE__)
end

@testset "the analysis is one pass, linear in the program" begin
    function chain(n)
        body = Expr(:block, :(a0 ~ Normal(0, 1)))
        for k in 1:n
            push!(body.args, :($(Symbol(:d, k)) = $(Symbol(:a, k - 1)) + 1))
            push!(body.args, :($(Symbol(:a, k)) ~ Normal($(Symbol(:d, k)), 1)))
        end
        push!(body.args, :(y ~ Normal($(Symbol(:a, n ÷ 2)), 1)))
        return body
    end
    cost(n) = minimum(@elapsed(PPL._activity_roles(chain(n), Set([:y]), Set([:y]))) for _ in 1:5)
    roles = PPL._activity_roles(chain(400), Set([:y]), Set([:y]))
    @test length(roles.statements) == 802
    # The 200 sites after the observed one's ancestors are drawn, and so are
    # the 199 definitions that read one of them.
    @test count(roles.generated) == 399
    @test count(roles.fitted) == 402
    cost(100)
    small, large = cost(500), cost(4000)
    @test large < 40 * small
    @test large < 1.0
    # Many statements on one name: each name is followed once.
    function shared(n)
        body = Expr(:block)
        for k in 1:n
            push!(body.args, :(v[$k] ~ Normal(0, 1)))
        end
        push!(body.args, :(y ~ Normal(sum(v), 1)))
        return body
    end
    @test all(PPL._activity_roles(shared(50), Set([:y]), Set([:y])).fitted)
    one(n) = minimum(@elapsed(PPL._activity_roles(shared(n), Set([:y]), Set([:y]))) for _ in 1:5)
    one(100)
    @test one(4000) < 40 * one(500)
    # A program of draws only: nothing is observed.
    drawn(n) = minimum(@elapsed(PPL._draw_source(chain(n), @__MODULE__, Set{Symbol}(),
        Set{Symbol}(), PPL.SubmodelScope[])) for _ in 1:5)
    fit, source, _ = PPL._draw_source(chain(50), @__MODULE__, Set{Symbol}(), Set{Symbol}(),
        PPL.SubmodelScope[])
    @test isempty(fit.args) && length(source.generated) == 102 && length(source.generated_sites) == 52
    drawn(100)
    @test drawn(4000) < 40 * drawn(500)
end

@testset "a generated submodel call is the record of its sampled locals" begin
    m = @rkppl begin
        location ~ Normal(0, 1)
        effect ~ Fixtures.pair(location)
        shifted = effect + 1
        y ~ Normal(location, 1)
    end
    p = plan_of(m() | (; y = 0.5))
    @test coordinates(p) == [:location]
    q = prepare_generated(p)
    draw = q([0.25], Xoshiro(10))
    oracle = Xoshiro(10)
    scale = randexp(oracle)
    z = 0.25 + randexp(oracle)
    # The form a prior draw and the sampler's constrained draw give a call.
    @test draw.effect == (; scale, z)
    @test draw.shifted == scale * z + 1
    prior = prepare_prior(p)(Xoshiro(10))
    @test keys(prior.effect) == (:scale, :z)
    # The record supplies the call's sites again; its definitions follow.
    again = q((; location = 0.25, effect = (; scale = 2.0, z = 3.0)), Xoshiro(1))
    @test again.effect == (; scale = 2.0, z = 3.0)
    @test again.shifted == 7.0
end

@testset "a restriction whose mass is constant is drawn from the truncated law" begin
    m = @rkppl begin
        a ~ restricted(Normal(0.2, 0.7), 0.0, 2.0)
        b ~ restricted(Flat(), 0.5, 2.5)
        scale ~ Exponential(1)
        half ~ restricted(Normal(0, scale), 0, Inf)
        y ~ Normal(0, 1)
    end
    p = plan_of(m() | (; y = 0.1))
    @test isempty(coordinates(p))
    @test generated(p) == [:a, :b, :scale, :half]
    draw = prepare_generated(p)(Float64[], Xoshiro(3))
    oracle = Xoshiro(3)
    @test draw.a == rand(oracle, truncated(Normal(0.2, 0.7), 0.0, 2.0))
    @test draw.b == rand(oracle, Uniform(0.5, 2.5))
    @test draw.scale == rand(oracle, Exponential(1))
    @test draw.half == rand(oracle, truncated(Normal(0, draw.scale), 0, Inf))
    @test prepare_prior(p)(Xoshiro(3)) == draw

    # A restriction whose mass moves with a sampled value is a term of the
    # density on that value: both sites are parameters, and no conditional
    # law draws the site.
    moving = @rkppl begin
        center ~ Normal(0, 1)
        a ~ restricted(Normal(center, 1), 0, Inf)
        y ~ Normal(0, 1)
    end
    q = plan_of(moving() | (; y = 0.1))
    @test coordinates(q) == [:center, :a]
    @test isempty(generated(q))
    value, gradient = density_and_gradient(q, [0.3, log(0.8)])
    @test value ≈ logpdf(Normal(0, 1), 0.3) + logpdf(Normal(0.3, 1), 0.8) + log(0.8) +
        logpdf(Normal(0, 1), 0.1)
    @test_throws SurfaceLoweringError prepare_prior(q)

    # A bound computed from the model's inputs alone is a constant. One
    # computed from a sampled value moves with it.
    bounded = @rkppl begin
        lo = minimum(x)
        hi = lo + 2
        a ~ restricted(Normal(0, 1), lo, hi)
        y ~ Normal(0, 1)
    end
    constant = plan_of(bounded(; x) | (; y = 0.1))
    @test isempty(coordinates(constant))
    @test generated(constant) == [:a]
    oracle = Xoshiro(4)
    @test prepare_generated(constant)(Float64[], Xoshiro(4)).a ==
        rand(oracle, truncated(Normal(0, 1), 0.5, 2.5))
    derived = @rkppl begin
        center ~ Normal(0, 1)
        lo = center - 1
        a ~ restricted(Normal(0, 1), lo, Inf)
        y ~ Normal(0, 1)
    end
    @test coordinates(plan_of(derived() | (; y = 0.1))) == [:center, :a]

    # An improper flat density has no draw. The model lowers, and the draw of
    # that site says so. A draw that supplies the site's value does not ask;
    # a prior draw supplies none, and refuses when it is prepared.
    flat = @rkppl begin
        a ~ Flat()
        b ~ Normal(a, 1)
        y ~ Normal(0, 1)
    end
    r = plan_of(flat() | (; y = 0.1))
    @test isempty(coordinates(r))
    flat_query = prepare_generated(r)
    @test_throws "draw at `a`: an improper flat density" flat_query(Float64[], Xoshiro(1))
    seed = Xoshiro(4)
    supplied = flat_query((; a = 2.0), seed)
    @test supplied.a == 2.0
    @test supplied.b == rand(copy(seed), Normal(2.0, 1))
    @test_throws SurfaceLoweringError prepare_prior(r)

    # A query for some of the generated quantities draws only what they
    # read, so a site without a draw that they do not read is never asked.
    apart = @rkppl begin
        a ~ Flat()
        tau ~ Exponential(1)
        b ~ Normal(0, tau)
        twice = 2 * b
        y ~ Normal(0, 1)
    end
    r = plan_of(apart() | (; y = 0.1))
    @test generated(r) == [:a, :tau, :b, :twice]
    @test_throws "draw at `a`" prepare_generated(r)(Float64[], Xoshiro(1))
    seed = Xoshiro(6)
    oracle = copy(seed)
    part = prepare_generated(r, (:twice,))(Float64[], seed)
    @test keys(part) == (:twice,)
    @test part.twice == 2 * rand(oracle, Normal(0, rand(oracle, Exponential(1))))
    # A supplied site is read, as in the whole query.
    @test prepare_generated(r, [:b, :twice])((; tau = 0.5, b = 1.5), Xoshiro(1)) == (; b = 1.5, twice = 3.0)
    @test_throws "draw at `a`" prepare_generated(r, (:a, :twice))(Float64[], Xoshiro(1))
    @test_throws "`y` is not a generated quantity of this model; it has `a`, `tau`, `b`, `twice`" prepare_generated(r, (:y,))
    unbounded = @rkppl begin
        a ~ restricted(Flat(), 0, Inf)
        y ~ Normal(0, 1)
    end
    @test_throws ArgumentError prepare_generated(plan_of(unbounded() | (; y = 0.1)))(Float64[], Xoshiro(1))
end

@rkppl joint_effects(g, K, eta) = begin
    tau[1:K] .~ Exponential.(1)
    L ~ LKJCholesky(K, eta)
    eachrow(b[1:length(levels(g)), 1:K]) .~ MvNormalCholesky(zeros(K), tau .* L)
    return b
end

@testset "retain physical effects when a design replaces one level" begin
    fit_model = @rkppl begin
        tau[1:2] .~ Exponential.(1)
        L ~ LKJCholesky(2, 2.0)
        z[1:n, 1:2] .~ Normal.(0, 1)
        b = z * transpose(tau .* L)
        y ~ Normal(sum(b), 1)
    end
    fit = plan_of(fit_model(; n=3) | (; y=0.1))
    built = build_kernel(fit)
    u = fill(0.13, built.layout.total)
    point = constrain(built.layout, u)
    bfit = Base.invokelatest(prepare_query(built, fit, (:b,)), u)
    @test bfit ≈ point.z * transpose(point.tau .* point.L)
    before = density_and_gradient(fit, u)
    original = deepcopy((u, point, bfit))
    @test isempty(authored_roles(fit).generated)

    # Fitted levels A,B,D. Prediction uses A,B,C. Only the second margin
    # is redrawn at matches, and both occurrences of C read the same row.
    model = @rkppl begin
        block ~ joint_effects(g, 2, 2.0)
        a = block[ia, 1]
        b = block[ib, 2]
        alpha ~ Normal(0, 1)
        mu = alpha .+ b
        y .~ Normal.(mu, 1)
    end
    design = model(; g=["A","B","C"], ia=[1,1,2,2], ib=[2,3,3])
    q = prepare_generated(design, (:block, :a, :b, :mu))
    b = PPL.RetainedRows(bfit, [1, 2, missing], [1])
    hyper = (; point.tau, point.L)
    supplied = (; block=(; hyper..., b), alpha=3.0)
    draw = q(supplied, Xoshiro(311))
    @test draw.block.tau == point.tau && draw.block.L == point.L
    @test draw.a == bfit[[1,1,2,2], 1]
    @test draw.b == draw.block.b[[2,3,3], 2]
    @test draw.mu == 3.0 .+ draw.b
    @test draw.b[2] == draw.b[3]
    @test prepare_generated(design, (:block,))(supplied, Xoshiro(311)).block == draw.block
    # Omitting the site redraws every row, even the matched ones.
    fresh = q((; block=hyper, alpha=3.0), Xoshiro(311))
    F = point.tau .* point.L
    rng = Xoshiro(311)
    @test fresh.block.b == stack([rand(rng, MvNormal(zeros(2), F * F')) for _ in 1:3]; dims=1)
    @test_throws ArgumentError q((; block=hyper, alpha=b), rng)
    @test_throws ArgumentError q((; block=hyper, alpha=2.0, mu=b), rng)
    @test_throws ArgumentError prepare_generated(fit)((; point..., b), rng)
    @test (u, point, bfit) == original
    @test density_and_gradient(fit, u) == before
end

@testset "a draw that names a generated site supplies its value" begin
    m = @rkppl begin
        tau ~ Exponential(1)
        effect ~ Normal(0, tau)
        mu = 2 * effect
        ynew ~ Normal(mu, 1)
        y ~ Normal(tau, 1)
    end
    p = plan_of(m() | (; y = 0.5))
    @test coordinates(p) == [:tau]
    q = prepare_generated(p)
    oracle = Xoshiro(4)
    effect = rand(oracle, Normal(0, 0.8))
    @test q((; tau = 0.8), Xoshiro(4)) ==
        (; effect, mu = 2 * effect, ynew = rand(oracle, Normal(2 * effect, 1)))
    # The supplied site is read, the definition recomputed, the rest drawn.
    @test q((; tau = 0.8, effect = 1.5), Xoshiro(4)) ==
        (; effect = 1.5, mu = 3.0, ynew = rand(Xoshiro(4), Normal(3.0, 1)))
    @test q((; tau = 0.8, effect = 1.5, ynew = -2.0), Xoshiro(4)) ==
        (; effect = 1.5, mu = 3.0, ynew = -2.0)
    # A supplied definition is not a site: it is recomputed.
    @test q((; tau = 0.8, effect = 1.5, mu = 99.0), Xoshiro(4)).mu == 3.0

    # With nothing observed there are no coordinates. A draw made on one
    # design is carried to another by naming its sites.
    regression = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu = a .+ b .* x
        y .~ Normal.(mu, 0.5)
    end
    first_design = prepare_generated(plan_of(regression(; x = [0.0, 1.0])))
    draw = first_design(Float64[], Xoshiro(8))
    second_design = prepare_generated(plan_of(regression(; x = [2.0, 3.0, 4.0])))
    moved = second_design((; a = draw.a, b = draw.b), Xoshiro(9))
    @test (moved.a, moved.b) == (draw.a, draw.b)
    @test moved.mu == draw.a .+ draw.b .* [2.0, 3.0, 4.0]
    oracle = Xoshiro(9)
    @test moved.y == [rand(oracle, Normal(location, 0.5)) for location in moved.mu]
end

@testset "authored_roles reads each name's role without building" begin
    m = @rkppl begin
        tau ~ Exponential(1)
        effect ~ Normal(0, tau)
        mu = 2 * effect
        ynew ~ Normal(mu, 1)
        spread = 3 * tau
        loc = tau + 1
        y ~ Normal(loc, 1)
    end
    @test authored_roles(m() | (; y = 0.5)) == (; observed = [:y], fitted = [:tau, :loc],
        generated = [:effect, :mu, :ynew], unreached = [:spread])
    # Nothing observed: every site is generated, and so is what reads one.
    @test authored_roles(m()) == (; observed = Symbol[], fitted = Symbol[],
        generated = [:tau, :effect, :mu, :ynew, :spread, :loc, :y], unreached = Symbol[])
    scoped = @rkppl begin
        location ~ Normal(0, 1)
        effect ~ Fixtures.pair(location)
        y ~ Normal(location, 1)
    end
    roles = authored_roles(scoped() | (; y = 0.5))
    @test roles.fitted == [:location]
    @test Set(roles.generated) == Set([Symbol("effect.scale"), Symbol("effect.z"), :effect])
end

# In the recurrence tests, too, multiplying a standard Normal draw by 1/4
# is exact whether or not its addition to the current mean fuses.
@testset "a recurrence follows the same rule and is drawn as the loop it states" begin
    T = 5
    ydata = [0.1, -0.2, 0.3, 0.0, 0.5]
    # Its sampled seed and innovations reach the observation through the
    # carried array: they are parameters, held as the layout holds them.
    m = @rkppl begin
        phi ~ Normal(0, 0.5)
        sigma ~ Exponential(1)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                innovation ~ Normal(0, 1)
                h[t] = phi * h[t - 1] + sigma * innovation
            end
        end
        y .~ Normal.(h, 0.3)
        yrep .~ Normal.(h, 0.25)
    end
    without = @rkppl begin
        phi ~ Normal(0, 0.5)
        sigma ~ Exponential(1)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                innovation ~ Normal(0, 1)
                h[t] = phi * h[t - 1] + sigma * innovation
            end
        end
        y .~ Normal.(h, 0.3)
    end
    p = plan_of(m(; T) | (; y = ydata))
    @test coordinates(p) == [:phi, :sigma, :_ppl_scan_z_h]
    @test generated(p) == [:yrep]
    @test authored_roles(p) == (; observed = [:y], fitted = [:phi, :sigma, :h],
        generated = [:yrep], unreached = Symbol[])
    layout = assign_layout(p)
    u = collect(range(-0.4, 0.6; length = layout.total))
    density = prepare_query(build_kernel(p), p, :sampler)
    reference = plan_of(without(; T) | (; y = ydata))
    @test Base.invokelatest(density, u) ==
        Base.invokelatest(prepare_query(build_kernel(reference), reference, :sampler), u)
    # The generated quantity reads the trajectory the density computes.
    draw = constrain(layout, u)
    values = draw._ppl_scan_z_h
    h = [values[1]]
    for t in 2:T
        push!(h, draw.phi * h[end] + draw.sigma * values[t])
    end
    @test Base.invokelatest(prepare_query(build_kernel(p), p, (:h,)), u) ≈ h
    oracle = Xoshiro(1)
    @test prepare_generated(p)(u, Xoshiro(1)).yrep == [rand(oracle, Normal(mean, 0.25)) for mean in h]

    # With nothing observed the recurrence is drawn with everything else.
    nothing_observed = plan_of(m(; T))
    @test isempty(coordinates(nothing_observed))
    @test generated(nothing_observed) == [:phi, :sigma, :h, :_ppl_scan_z_h, :y, :yrep]
    @test authored_roles(nothing_observed).generated == [:phi, :sigma, :h, :y, :yrep]
    q = prepare_generated(nothing_observed)
    all_drawn = q(Float64[], Xoshiro(3))
    oracle = Xoshiro(3)
    phi, sigma = rand(oracle, Normal(0, 0.5)), rand(oracle, Exponential(1))
    h = [rand(oracle, Normal(0, 1))]
    values = copy(h)
    for t in 2:T
        push!(values, rand(oracle, Normal(0, 1)))
        push!(h, phi * h[end] + sigma * values[end])
    end
    @test (all_drawn.phi, all_drawn.sigma) == (phi, sigma)
    @test all_drawn.h == h
    # The sampled values under the name the fitted layout gives them, so the
    # draw packs into the layout of the model with its response observed.
    @test all_drawn._ppl_scan_z_h == values
    @test unconstrain(layout, all_drawn) ≈ [phi, log(sigma), values...]
    again = q((; phi, sigma, _ppl_scan_z_h = values), Xoshiro(9))
    @test again.h == h
    @test again.y != all_drawn.y
    # A prior draw of the fitted model draws the recurrence too.
    prior = prepare_prior(p)(Xoshiro(3))
    @test (prior.phi, prior.sigma, prior._ppl_scan_z_h) == (phi, sigma, values)

    # A recurrence that samples its carried array at every step is held as
    # that array.
    centered = @rkppl begin
        phi ~ Normal(0, 0.5)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                h[t] ~ Normal(phi * h[t - 1], 0.25)
            end
        end
        y .~ Normal.(h, 0.3)
    end
    fitted = plan_of(centered(; T) | (; y = ydata))
    @test coordinates(fitted) == [:phi, :h]
    drawn = plan_of(centered(; T))
    @test isempty(coordinates(drawn))
    @test plan_of(centered(; T)).draw_source.generated_sites == [:phi, :h, :y]
    value = prepare_generated(drawn)(Float64[], Xoshiro(5))
    oracle = Xoshiro(5)
    phi = rand(oracle, Normal(0, 0.5))
    h = [rand(oracle, Normal(0, 1))]
    for t in 2:T
        push!(h, rand(oracle, Normal(phi * h[end], 0.25)))
    end
    @test (value.phi, value.h) == (phi, h)
    @test prepare_prior(fitted)(Xoshiro(5)) == (; phi, h)
    @test prepare_generated(drawn)((; phi, h = fill(2.0, T)), Xoshiro(5)).h == fill(2.0, T)

    # A recurrence that samples nothing is a definition: fitted when an
    # observation reads it, and recomputed for a generated quantity.
    decay = @rkppl begin
        rate ~ Exponential(1)
        @scan begin
            level[1] = 1.0
            for t in 2:T
                level[t] = level[t - 1] * exp(-rate)
            end
        end
        y .~ Normal.(level, 0.3)
        yrep .~ Normal.(level, 0.25)
    end
    observed = plan_of(decay(; T) | (; y = ydata))
    @test coordinates(observed) == [:rate]
    @test generated(observed) == [:yrep]
    level = accumulate((value, _) -> value * exp(-0.5), 1:T-1; init = 1.0)
    level = [1.0; level]
    oracle = Xoshiro(6)
    @test prepare_generated(observed)((; rate = 0.5), Xoshiro(6)).yrep ==
        [rand(oracle, Normal(mean, 0.25)) for mean in level]
    unobserved = plan_of(decay(; T))
    @test generated(unobserved) == [:rate, :level, :y, :yrep]
    @test unobserved.draw_source.generated_sites == [:rate, :y, :yrep]
    @test prepare_generated(unobserved)((; rate = 0.5), Xoshiro(6)).level == level

    # A recurrence no observation reads is drawn while the rest is fitted.
    side = @rkppl begin
        mu ~ Normal(0, 1)
        @scan begin
            walk[1] ~ Normal(mu, 1)
            for t in 2:T
                step ~ restricted(Normal(0, 1), 0, Inf)
                walk[t] = walk[t - 1] + step
            end
        end
        y .~ Normal.(mu, 0.3)
    end
    s = plan_of(side(; T) | (; y = ydata))
    @test coordinates(s) == [:mu]
    @test generated(s) == [:walk, :_ppl_scan_z_walk]
    value = prepare_generated(s)((; mu = 0.25), Xoshiro(7))
    oracle = Xoshiro(7)
    walk = [rand(oracle, Normal(0.25, 1))]
    for t in 2:T
        push!(walk, walk[end] + rand(oracle, truncated(Normal(0, 1), 0, Inf)))
    end
    @test value.walk == walk
    @test issorted(value.walk)
end

@rkppl _roles_cell_ar1(mu, sigma, phi) = begin
    @scan begin
        y[1] ~ Normal(mu[1], sigma)
        for t in 2:length(mu)
            y[t] ~ Normal(mu[t] + phi * (y[t - 1] - mu[t - 1]), sigma)
        end
    end
    return y
end

@testset "a series per cell without a value is generated" begin
    x = [[0.1, 0.2, 0.3], [0.4, 0.5]]
    # The number of steps reads `mu`, whose entries are drawn. Only the data
    # decide its length.
    entries = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(x)
            mu = a .+ x[p]
            @scan begin
                z[p][1] ~ Normal(mu[1], 1.0)
                for t in 2:length(mu)
                    z[p][t] ~ Normal(mu[t] + 0.5 * (z[p][t - 1] - mu[t - 1]), 1.0)
                end
            end
        end
    end
    call = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(x)
            mu = a .+ x[p]
            z[p] ~ _roles_cell_ar1(mu, 1.0, 0.5)
        end
    end
    conditional(mu, z, t) = t == 1 ? Normal(mu[1], 1) :
        Normal(mu[t] + 0.5 * (z[t - 1] - mu[t - 1]), 1)
    zdata = [[0.3, -0.2, 0.6], [1.1, 0.7]]
    # A call's series is named by the submodel's own array, as at model level.
    @testset "$form" for (form, m, series, name) in (
            ("entries", entries, d -> d.z, :z), ("submodel", call, d -> d.z.y, Symbol("z.y")))
        p = plan_of(m(; x))
        @test isempty(coordinates(p))
        roles = authored_roles(p)
        @test isempty(roles.fitted) && isempty(roles.observed)
        @test roles.generated == [:a, name]
        drawn = prepare_generated(p)(Float64[], Xoshiro(5))
        @test length.(series(drawn)) == [3, 2]
        # The same stream, drawn by hand: `a`, then each cell entry by entry.
        oracle = Xoshiro(5)
        a = rand(oracle, Normal(0, 1))
        @test drawn.a == a
        @test series(drawn) ≈ map(x) do xs
            mu, z = a .+ xs, Float64[]
            for t in eachindex(mu)
                push!(z, rand(oracle, conditional(mu, z, t)))
            end
            z
        end
        # The list names the series, and its value supplies the recurrence. The
        # draw also returns the entries as the layout of a fit holds them.
        @test generated_sampled_sites(p) == [:a, name]
        @test generated_dependents(p, :a) == [name]
        @test isempty(generated_dependents(p, name))
        q = prepare_generated(p)
        seeds, steps = (only(filter(contains(part) ∘ string, keys(drawn))) for part in ("_seed_", "_draw_"))
        given = form == "entries" ? (; z = zdata) : (; z = (; y = zdata))
        for draw in (given, merge(drawn, given))
            again = q(draw, Xoshiro(6))
            @test series(again) === zdata
            @test again[seeds] == [0.3, 1.1] && again[steps] == [-0.2, 0.6, 0.7]
        end
        # Drawn on its own and passed on, the draw comes back unchanged.
        listed = prepare_generated(p, generated_sampled_sites(p))(Float64[], Xoshiro(5))
        @test series(listed) == series(drawn)
        @test q(listed, Xoshiro(8)) == drawn
        prior = prepare_prior(p)(Xoshiro(5))
        @test prior.a == drawn.a && series(prior) == series(drawn)
        # With its value given the series is an observation, as before.
        bound = plan_of(m(; x) | (; z = zdata))
        @test coordinates(bound) == [:a]
        @test first(density_and_gradient(bound, [0.4])) ≈ logpdf(Normal(0, 1), 0.4) +
            sum(logpdf(conditional(0.4 .+ xs, z, t), z[t])
                for (xs, z) in zip(x, zdata) for t in eachindex(z))
    end
    # A series that a likelihood reads stays a parameter.
    latent = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(x)
            @scan begin
                z[p][1] ~ Normal(a, 1.0)
                for t in 2:length(x[p])
                    z[p][t] ~ Normal(0.5 * z[p][t - 1], 1.0)
                end
            end
            y[p] .~ Normal.(z[p], 0.3)
        end
    end
    p = plan_of(latent(; x) | (; y = zdata))
    @test isempty(generated(p))
    @test assign_layout(p).total == 6
    @test (:a in authored_roles(p).fitted) && (:z in authored_roles(p).fitted)
end

@testset "a supplied series per cell is read by its cell and by later statements" begin
    n = [9, 3, 1, 2]
    model = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in 2:4
            @scan begin
                z[p][1] ~ Normal(a, 1.0)
                for t in 2:n[p]
                    z[p][t] ~ Normal(0.5 * z[p][t - 1], 1.0)
                end
            end
            total[p] = sum(z[p])
            zrep[p] .~ Normal.(z[p], 0.25)
        end
        third = 2 * total[4]
    end
    p = plan_of(model(; n))
    @test generated_sampled_sites(p) == [:a, :z, :zrep]
    @test generated_dependents(p, :z) == [:total, :zrep, :third]
    q = prepare_generated(p)
    drawn = q(Float64[], Xoshiro(3))
    @test length.(drawn.z) == [3, 1, 2]
    # The entries alone, under the names the draw returns, supply it too.
    parts = NamedTuple{Tuple(filter(contains("_scan_") ∘ string, keys(drawn)))}(drawn)
    @test length(parts) == 2
    again = q(parts, Xoshiro(4))
    @test again.z == drawn.z && again.total == drawn.total
    z = [[0.1, 0.2, 0.3], [1.0], [-2.0, 0.5]]
    given = q((; z), Xoshiro(4))
    @test given.z === z
    @test given.total ≈ sum.(z) && given.third ≈ -3.0
    oracle = Xoshiro(4)
    @test given.a == rand(oracle, Normal(0, 1))
    @test given.zrep ≈ [[rand(oracle, Normal(v, 0.25)) for v in c] for c in z]
    # Asked for alone, a quantity still reads the value given.
    @test prepare_generated(p, (:total,))((; z), Xoshiro(4)).total ≈ sum.(z)
end

# An AR(1) at the times `at`, with its step on one line and with the time
# difference named first.
@rkppl _roles_timed_ar1_one_line(rate, at) = begin
    @scan begin
        y[1] ~ Normal(0, 1)
        for t in 2:length(at)
            y[t] ~ Normal(rate^(at[t] - at[t - 1]) * y[t - 1], 1)
        end
    end
    return y
end
@rkppl _roles_timed_ar1(rate, at) = begin
    @scan begin
        y[1] ~ Normal(0, 1)
        for t in 2:length(at)
            gap = at[t] - at[t - 1]
            y[t] ~ Normal(rate^gap * y[t - 1], 1)
        end
    end
    return y
end

# A series is the array its recurrence samples, whether or not a step names a
# value first (snag `cell-series-with-7623c89e`).
@testset "a series whose step computes a local is listed and supplied as the array" begin
    at = [1, 2, 4]
    times = [at, [1, 3]]
    one_line = @rkppl begin
        rate ~ Uniform(-1, 1)
        @scan begin
            z[1] ~ Normal(0, 1)
            for t in 2:length(at)
                z[t] ~ Normal(rate^(at[t] - at[t - 1]) * z[t - 1], 1)
            end
        end
        total = sum(z)
    end
    with_local = @rkppl begin
        rate ~ Uniform(-1, 1)
        @scan begin
            z[1] ~ Normal(0, 1)
            for t in 2:length(at)
                gap = at[t] - at[t - 1]
                z[t] ~ Normal(rate^gap * z[t - 1], 1)
            end
        end
        total = sum(z)
    end
    call_one_line = @rkppl begin
        rate ~ Uniform(-1, 1)
        z ~ _roles_timed_ar1_one_line(rate, at)
        total = sum(z)
    end
    call = @rkppl begin
        rate ~ Uniform(-1, 1)
        z ~ _roles_timed_ar1(rate, at)
        total = sum(z)
    end
    cells_one_line = @rkppl begin
        rate ~ Uniform(-1, 1)
        @plate for p in eachindex(times)
            @scan begin
                z[p][1] ~ Normal(0, 1)
                for t in 2:length(times[p])
                    z[p][t] ~ Normal(rate^(times[p][t] - times[p][t - 1]) * z[p][t - 1], 1)
                end
            end
        end
        total = sum.(z)
    end
    cells_with_local = @rkppl begin
        rate ~ Uniform(-1, 1)
        @plate for p in eachindex(times)
            @scan begin
                z[p][1] ~ Normal(0, 1)
                for t in 2:length(times[p])
                    gap = times[p][t] - times[p][t - 1]
                    z[p][t] ~ Normal(rate^gap * z[p][t - 1], 1)
                end
            end
        end
        total = sum.(z)
    end
    cells_call_one_line = @rkppl begin
        rate ~ Uniform(-1, 1)
        @plate for p in eachindex(times)
            z[p] ~ _roles_timed_ar1_one_line(rate, times[p])
        end
        total = sum.(z)
    end
    cells_call = @rkppl begin
        rate ~ Uniform(-1, 1)
        @plate for p in eachindex(times)
            z[p] ~ _roles_timed_ar1(rate, times[p])
        end
        total = sum.(z)
    end
    whole, parts = [1.0, 2.0, 3.0], [[1.0, 2.0, 3.0], [4.0, 5.0]]
    own, called = (d -> d.z), (d -> d.z.y)
    @testset "$form" for (form, m, control, data, series, name, value) in (
            ("model", with_local, one_line, (; at), own, :z, whole),
            ("model call", call, call_one_line, (; at), called, Symbol("z.y"), whole),
            ("cells", cells_with_local, cells_one_line, (; times), own, :z, parts),
            ("cell calls", cells_call, cells_call_one_line, (; times), called, Symbol("z.y"), parts))
        p, plain = plan_of(m(; data...)), plan_of(control(; data...))
        # The one-line step gives the same answers.
        @test generated_sampled_sites(p) == generated_sampled_sites(plain) == [:rate, name]
        @test generated_dependents(p, :rate) == generated_dependents(plain, :rate)
        @test generated_dependents(p, name) == generated_dependents(plain, name)
        @test :total in generated_dependents(p, name)
        q = prepare_generated(p)
        drawn = q((; rate = 0.5), Xoshiro(1))
        expected = prepare_generated(plain)((; rate = 0.5), Xoshiro(1))
        # `z` has the control's form too: a call's `z` is the record of its locals.
        @test drawn.z == expected.z && drawn.total == expected.total
        prior = prepare_prior(p)(Xoshiro(2))
        @test prior.z == prepare_prior(plain)(Xoshiro(2)).z
        # A value given for the series is read, beside a draw's own values too.
        given = name === :z ? (; z = value) : (; z = (; y = value))
        for draw in ((; rate = 0.5, given...), merge(drawn, given))
            again = q(draw, Xoshiro(3))
            @test series(again) === value
            @test again.total == (value === whole ? 6.0 : [6.0, 9.0])
        end
        @test prepare_generated(p, (:total,))((; rate = 0.5, given...), Xoshiro(3)).total ==
            (value === whole ? 6.0 : [6.0, 9.0])
        # The listed draws alone give the whole draw back.
        listed = prepare_generated(p, generated_sampled_sites(p))(Float64[], Xoshiro(5))
        @test q(listed, Xoshiro(6)) == q(Float64[], Xoshiro(5))
        # A series given adds nothing to the log density of the draw.
        scored = prepare_generated(p; with_logdensity = true)
        @test scored((; rate = 0.5, given...), Xoshiro(3)).logdensity == 0
    end

    # The draw still holds the sampled values under the name the fitted layout
    # gives them, equal to the series, and they still supply it.
    q = prepare_generated(plan_of(with_local(; at)))
    drawn = q((; rate = 0.5), Xoshiro(1))
    @test drawn._ppl_scan_z_z == drawn.z
    @test q((; rate = 0.5, _ppl_scan_z_z = whole), Xoshiro(1)).z == whole
    @test q((; rate = 0.5, z = whole), Xoshiro(1))._ppl_scan_z_z == whole

    # A draw packs into the layout of the model with its response observed,
    # and holds the values the layout gives back.
    read = @rkppl begin
        rate ~ Uniform(-1, 1)
        @scan begin
            z[1] ~ Normal(0, 1)
            for t in 2:length(at)
                gap = at[t] - at[t - 1]
                z[t] ~ Normal(rate^gap * z[t - 1], 1)
            end
        end
        w ~ Normal(sum(z), 1)
    end
    read_cells = @rkppl begin
        rate ~ Uniform(-1, 1)
        @plate for p in eachindex(times)
            z[p] ~ _roles_timed_ar1(rate, times[p])
        end
        w ~ Normal(sum(sum.(z)), 1)
    end
    for (m, data) in ((read, (; at)), (read_cells, (; times)))
        drawn = prepare_prior(plan_of(m(; data...)))(Xoshiro(4))
        layout = assign_layout(plan_of(m(; data...) | (; w = 0.5)))
        back = constrain(layout, unconstrain(layout, drawn))
        @test back.rate ≈ drawn.rate
        for name in filter(n -> occursin("scan", String(n)), keys(drawn))
            @test back[name] ≈ drawn[name]
        end
    end

    # The array of a step that adds drawn noise is not sampled itself.
    noise = @rkppl begin
        @scan begin
            z[1] ~ Normal(0, 1)
            for t in 2:length(at)
                e ~ Normal(0, 1)
                z[t] = z[t - 1] + e
            end
        end
    end
    @test generated_sampled_sites(plan_of(noise(; at))) == [:_ppl_scan_z_z]
end

@testset "a recurrence in a @plate cell follows the same rule" begin
    lengths = [3, 2]
    ydata = [[0.1, 0.2, 0.3], [0.5, -0.5]]
    m = @rkppl begin
        phi ~ Normal(0, 0.7)
        sigma ~ Exponential(1)
        @plate for g in eachindex(n)
            @scan begin
                h[1] ~ Normal(0, 1)
                for t in 2:n[g]
                    innovation ~ Normal(0, 1)
                    h[t] = phi * h[t - 1] + sigma * innovation
                end
            end
            loc[g] = h
            y[g] .~ Normal.(loc[g], 1)
            yrep[g] .~ Normal.(loc[g], 0.25)
        end
    end
    # One trajectory per cell, from a parameter draw's seeds and innovations.
    function trajectories(phi, sigma, seeds, innovations)
        offset = 0
        return map(eachindex(lengths)) do g
            h = [seeds[g]]
            for t in 2:lengths[g]
                push!(h, phi * h[end] + sigma * innovations[offset + t - 1])
            end
            offset += lengths[g] - 1
            h
        end
    end
    seed_site, step_site = :_rkppl_scan_h_seed_h_1, :_rkppl_scan_h_draw_innovation

    # Observed, the cells' seeds and innovations are parameters, and the
    # generated quantity reads the trajectories the density computes.
    p = plan_of(m(; n = lengths) | (; y = ydata))
    @test coordinates(p) == [:phi, :sigma, seed_site, step_site]
    @test generated(p) == [:yrep]
    @test authored_roles(p) == (; observed = [:y], fitted = [:phi, :sigma, :loc],
        generated = [:yrep], unreached = Symbol[])
    layout = assign_layout(p)
    u = collect(range(-0.4, 0.6; length = layout.total))
    draw = constrain(layout, u)
    loc = trajectories(draw.phi, draw.sigma, draw[seed_site], draw[step_site])
    @test Base.invokelatest(prepare_query(build_kernel(p), p, (:loc,)), u) ≈ loc
    oracle = Xoshiro(1)
    @test prepare_generated(p)(u, Xoshiro(1)).yrep ==
        [[rand(oracle, Normal(mean, 0.25)) for mean in h] for h in loc]

    # With nothing observed each cell draws its recurrence, and the draw
    # holds the sampled values as the fitted layout names them.
    drawn = plan_of(m(; n = lengths))
    @test isempty(coordinates(drawn))
    @test generated(drawn) == [:phi, :sigma, seed_site, step_site, :loc, :y, :yrep]
    @test authored_roles(drawn).generated == [:phi, :sigma, :loc, :y, :yrep]
    q = prepare_generated(drawn)
    value = q(Float64[], Xoshiro(2))
    oracle = Xoshiro(2)
    phi, sigma = rand(oracle, Normal(0, 0.7)), rand(oracle, Exponential(1))
    seeds, innovations, expected_y, expected_yrep = Float64[], Float64[], Vector{Float64}[], Vector{Float64}[]
    for g in eachindex(lengths)
        push!(seeds, rand(oracle, Normal(0, 1)))
        h = [seeds[end]]
        for t in 2:lengths[g]
            push!(innovations, rand(oracle, Normal(0, 1)))
            push!(h, phi * h[end] + sigma * innovations[end])
        end
        push!(expected_y, [rand(oracle, Normal(mean, 1)) for mean in h])
        push!(expected_yrep, [rand(oracle, Normal(mean, 0.25)) for mean in h])
    end
    @test (value.phi, value.sigma) == (phi, sigma)
    @test value[seed_site] == seeds
    @test value[step_site] == innovations
    @test value.loc == trajectories(phi, sigma, seeds, innovations)
    @test value.y == expected_y
    @test value.yrep == expected_yrep
    r = prepare_generated(drawn; with_logdensity=true)(Float64[], Xoshiro(2))
    @test r.values == value
    expected = logpdf(Normal(0, 0.7), phi) + logpdf(Exponential(1), sigma) +
        sum(logpdf.(Normal(), seeds)) + sum(logpdf.(Normal(), innovations))
    for g in eachindex(lengths)
        expected += sum(logpdf.(Normal.(value.loc[g], 1), expected_y[g]))
        expected += sum(logpdf.(Normal.(value.loc[g], 0.25), expected_yrep[g]))
    end
    @test r.logdensity ≈ expected
    @test unconstrain(layout, value) ≈ [phi, log(sigma), seeds..., innovations...]
    # The draw's sampled values supply the recurrences again. No authored name
    # holds the innovations, so the list gives the names the draw returns.
    @test generated_sampled_sites(drawn) == [:phi, :sigma, :y, :yrep, seed_site, step_site]
    @test generated_dependents(drawn, step_site) == [:loc, :y, :yrep]
    again = q((; phi, sigma, seed_site => seeds, step_site => innovations), Xoshiro(7))
    @test again.loc == value.loc
    @test again.y != value.y
    @test_throws SurfaceLoweringError q((; phi, sigma, seed_site => seeds), Xoshiro(7))
    # A prior draw of the fitted model draws them too.
    prior = prepare_prior(p)(Xoshiro(2))
    @test (prior.phi, prior.sigma) == (phi, sigma)
    @test length(prior[seed_site]) == 2 && length(prior[step_site]) == 3

    # A cell recurrence that samples nothing is recomputed for a generated
    # quantity.
    decay = @rkppl begin
        rate ~ Exponential(1)
        @plate for g in eachindex(n)
            @scan begin
                level[1] = start[g]
                for t in 2:n[g]
                    level[t] = level[t - 1] * exp(-rate)
                end
            end
            mean[g] = level
            y[g] .~ Normal.(mean[g], 1)
            yrep[g] .~ Normal.(mean[g], 0.3)
        end
    end
    d = plan_of(decay(; n = lengths, start = [1.0, 4.0]) | (; y = ydata))
    @test coordinates(d) == [:rate]
    @test generated(d) == [:yrep]
    levels = [[1.0, exp(-0.5), exp(-0.5)^2], [4.0, 4.0 * exp(-0.5)]]
    oracle = Xoshiro(3)
    @test prepare_generated(d)((; rate = 0.5), Xoshiro(3)).yrep ≈
        [[rand(oracle, Normal(mean, 0.3)) for mean in level] for level in levels]
end

# The layout holds the latent values of a state-space recurrence, not the
# entries of the array it observes beside them.
@testset "a generated quantity reads the latent series beside an observed one" begin
    ydata = fill(50.0, 4)
    latent_first = @rkppl begin
        a ~ Normal(0, 1)
        @scan begin
            x[1] ~ Normal(a, 1.0)
            y[1] ~ Normal(x[1], 0.5)
            for t in 2:n
                x[t] ~ Normal(0.5 * x[t - 1], 1.0)
                y[t] ~ Normal(x[t], 0.5)
            end
        end
        xrep .~ Normal.(x, 0.25)
    end
    observed_first = @rkppl begin
        a ~ Normal(0, 1)
        @scan begin
            y[1] ~ Normal(a, 0.5)
            x[1] ~ Normal(a, 1.0)
            for t in 2:n
                y[t] ~ Normal(x[t - 1], 0.5)
                x[t] ~ Normal(0.5 * x[t - 1], 1.0)
            end
        end
        xrep .~ Normal.(x, 0.25)
    end
    # Two latent arrays around the observed one, and a step that reads it.
    between = @rkppl begin
        a ~ Normal(0, 1)
        @scan begin
            w[1] ~ Normal(a, 1.0)
            y[1] ~ Normal(w[1], 0.5)
            x[1] = a
            for t in 2:n
                w[t] ~ Normal(0.5 * w[t - 1], 1.0)
                y[t] ~ Normal(w[t], 0.5)
                e ~ Normal(0, 1)
                x[t] = 0.5 * x[t - 1] + e + w[t] + 0.125 * y[t - 1]
            end
        end
        xrep .~ Normal.(x, 0.25)
    end
    for model in (latent_first, observed_first, between)
        p = plan_of(model(; n = 4) | (; y = ydata))
        built = build_kernel(p)
        @test generated(p) == [:xrep]
        u = collect(range(-0.4, 0.6; length = built.layout.total))
        x = Base.invokelatest(prepare_query(built, p, (:x,)), u)
        oracle = Xoshiro(1)
        @test prepare_generated(p)(u, Xoshiro(1)).xrep ≈ [rand(oracle, Normal(v, 0.25)) for v in x]
        # A prior draw names the values as the layout does, so it packs into it.
        prior = prepare_prior(p)(Xoshiro(2))
        @test Tuple(keys(prior)) == (coordinates(p)..., :xrep)
        @test length(unconstrain(built.layout, prior)) == built.layout.total
    end
    # Seeds first, then each step statement's values.
    p = plan_of(observed_first(; n = 4) | (; y = ydata))
    held = only(n for n in coordinates(p) if n !== :a)
    oracle = Xoshiro(2)
    a = rand(oracle, Normal(0, 1))
    x = [rand(oracle, Normal(a, 1.0))]
    foreach(_ -> push!(x, rand(oracle, Normal(0.5 * x[end], 1.0))), 2:4)
    @test prepare_prior(p)(Xoshiro(2))[held] == x
end

@testset "a generated quantity reads the latent series of an observed one per @plate cell" begin
    lengths = [3, 2]
    ydata = [fill(50.0, 3), fill(50.0, 2)]
    latent_first = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(n)
            @scan begin
                x[1] ~ Normal(a, 1.0)
                y[p][1] ~ Normal(x[1], 0.5)
                for t in 2:n[p]
                    x[t] ~ Normal(0.5 * x[t - 1], 1.0)
                    y[p][t] ~ Normal(x[t], 0.5)
                end
            end
            loc[p] = x
            xrep[p] .~ Normal.(loc[p], 0.25)
        end
    end
    observed_first = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(n)
            @scan begin
                y[p][1] ~ Normal(a, 0.5)
                x[1] ~ Normal(a, 1.0)
                for t in 2:n[p]
                    y[p][t] ~ Normal(x[t - 1], 0.5)
                    x[t] ~ Normal(0.5 * x[t - 1] + 0.125 * y[p][t - 1], 1.0)
                end
            end
            loc[p] = x
            xrep[p] .~ Normal.(loc[p], 0.25)
        end
    end
    for model in (latent_first, observed_first)
        p = plan_of(model(; n = lengths) | (; y = ydata))
        built = build_kernel(p)
        @test generated(p) == [:xrep]
        u = collect(range(-0.4, 0.6; length = built.layout.total))
        loc = Base.invokelatest(prepare_query(built, p, (:loc,)), u)
        oracle = Xoshiro(1)
        @test prepare_generated(p)(u, Xoshiro(1)).xrep ≈
            [[rand(oracle, Normal(v, 0.25)) for v in x] for x in loc]
        prior = prepare_prior(p)(Xoshiro(2))
        @test Tuple(keys(prior)) == (coordinates(p)..., :xrep)
        @test length(unconstrain(built.layout, prior)) == built.layout.total
    end
end

@testset "a generated quantity reads the latent series `x[p]` written beside `y[p]`" begin
    ns = [3, 1, 2]
    ydata = [[0.4, -0.3, 0.9], [1.2], [0.1, 0.6]]
    latent_first = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(ns)
            @scan begin
                x[p][1] ~ Normal(a, 1.0)
                y[p][1] ~ Normal(x[p][1], 0.5)
                for t in 2:ns[p]
                    x[p][t] ~ Normal(0.5 * x[p][t - 1], 1.0)
                    y[p][t] ~ Normal(x[p][t], 0.5)
                end
            end
        end
    end
    latent_first_read = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(ns)
            @scan begin
                x[p][1] ~ Normal(a, 1.0)
                y[p][1] ~ Normal(x[p][1], 0.5)
                for t in 2:ns[p]
                    x[p][t] ~ Normal(0.5 * x[p][t - 1], 1.0)
                    y[p][t] ~ Normal(x[p][t], 0.5)
                end
            end
            g[p] .~ Normal.(x[p], 0.25)
        end
    end
    observed_first = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(ns)
            @scan begin
                y[p][1] ~ Normal(a, 0.5)
                x[p][1] ~ Normal(a, 1.0)
                for t in 2:ns[p]
                    y[p][t] ~ Normal(x[p][t - 1], 0.5)
                    x[p][t] ~ Normal(0.5 * x[p][t - 1] + 0.125 * y[p][t - 1], 1.0)
                end
            end
        end
    end
    observed_first_read = @rkppl begin
        a ~ Normal(0, 1)
        @plate for p in eachindex(ns)
            @scan begin
                y[p][1] ~ Normal(a, 0.5)
                x[p][1] ~ Normal(a, 1.0)
                for t in 2:ns[p]
                    y[p][t] ~ Normal(x[p][t - 1], 0.5)
                    x[p][t] ~ Normal(0.5 * x[p][t - 1] + 0.125 * y[p][t - 1], 1.0)
                end
            end
            g[p] .~ Normal.(x[p], 0.25)
        end
    end
    function terms(a, x, y, first_observed)
        n = length(y)
        if first_observed
            return logpdf(Normal(a, 0.5), y[1]) + logpdf(Normal(a, 1.0), x[1]) +
                sum(logpdf(Normal(x[t - 1], 0.5), y[t]) for t in 2:n; init = 0.0) +
                sum(logpdf(Normal(0.5 * x[t - 1] + 0.125 * y[t - 1], 1.0), x[t]) for t in 2:n; init = 0.0)
        end
        return logpdf(Normal(a, 1.0), x[1]) + sum(logpdf.(Normal.(x, 0.5), y)) +
            sum(logpdf(Normal(0.5 * x[t - 1], 1.0), x[t]) for t in 2:n; init = 0.0)
    end
    for (model, read, first_observed) in ((latent_first, latent_first_read, false),
            (observed_first, observed_first_read, true))
        alone = plan_of(model(; ns) | (; y = ydata))
        p = plan_of(read(; ns) | (; y = ydata))
        @test authored_roles(alone).fitted == authored_roles(p).fitted == [:a, :x]
        @test authored_roles(p).generated == generated(p) == [:g]
        @test isempty(authored_roles(p).unreached)
        # The quantity changes neither the coordinates nor the density.
        built = build_kernel(p)
        @test coordinates(p) == coordinates(alone)
        u = collect(range(-0.4, 0.6; length = built.layout.total))
        value, gradient = density_and_gradient(p, u)
        @test (value, gradient) == density_and_gradient(alone, u)
        x = Base.invokelatest(prepare_query(built, p, (:x,)), u)
        @test length.(x) == ns
        @test value ≈ logpdf(Normal(0, 1), u[1]) +
            sum(terms(u[1], x[k], ydata[k], first_observed) for k in eachindex(ns))
        oracle = Xoshiro(1)
        @test prepare_generated(p)(u, Xoshiro(1)).g ≈
            [[rand(oracle, Normal(v, 0.25)) for v in c] for c in x]
        @test length(unconstrain(built.layout, prepare_prior(p)(Xoshiro(2)))) == built.layout.total
    end
    # With nothing observed, both series are generated. They are one
    # recurrence, so the list names its values as the draw does.
    p = plan_of(latent_first(; ns))
    @test isempty(coordinates(p))
    @test authored_roles(p).generated == [:a, :x, :y]
    sites = generated_sampled_sites(p)
    @test first(sites) == :a && length(sites) == 5
    q = prepare_generated(p)
    drawn = q(Float64[], Xoshiro(3))
    @test q(NamedTuple{Tuple(sites)}(drawn), Xoshiro(4)) == drawn
end

# A submodel written with `@rkppl`, whose value is an array.
@rkppl effects(design, ncoef, loc, scale) = begin
    beta[1:ncoef] .~ Normal.(loc, scale)
    return design * beta
end

# An expression lowered by name has no value to read a shape from. A `.~`
# whose law reads a submodel call's value keeps its broadcast until the call
# is expanded, so its draw is one value per element (BRM's prior-only models).
@testset "a response that reads a submodel call's value is drawn elementwise" begin
    main = quote
        design = hcat(ones(length(x)), x)
        population ~ effects(design, 2, 0.0, 1.0)
        mu = population
        sigma ~ Exponential(1.0)
        y .~ Normal.(mu, sigma)
    end
    cols = Dict{Symbol,Any}(:x => x)
    p = bind_data(lower_rkppl(main, cols; mod = @__MODULE__, conditioned = ()), cols)
    @test assign_layout(p).total == 0
    draw = prepare_generated(p)(Float64[], Xoshiro(1))
    oracle = Xoshiro(1)
    beta = [rand(oracle, Normal(0.0, 1.0)) for _ in 1:2]
    mu = hcat(ones(length(x)), x) * beta
    sigma = rand(oracle, Exponential(1.0))
    @test draw.population == (; beta)
    @test draw.mu ≈ mu
    @test draw.sigma == sigma
    @test draw.y ≈ [rand(oracle, Normal(m, sigma)) for m in mu]
    # Observed, the same expression fits the call's coefficients and `sigma`.
    observed = merge(cols, Dict{Symbol,Any}(:y => y))
    fit = bind_data(lower_rkppl(main, observed; mod = @__MODULE__, conditioned = (:y,)), observed)
    @test coordinates(fit) == [:sigma, Symbol("population.beta")]
    @test isempty(generated(fit))
end

# A program that reads no input binds without any column. A site conditioned
# without a value is then an observation without a value, and what it reads is
# fitted (BRM's second conditioning of a prior-only model).
@testset "a valueless observation binds a program that has no input" begin
    broadcast = @rkppl begin
        a ~ Normal(0.0, 1.0)
        y .~ Normal.(a, 1)
    end
    scalar = @rkppl begin
        a ~ Normal(0.0, 1.0)
        y ~ Normal(a, 1)
    end
    for m in (broadcast, scalar), cols in (Dict{Symbol,Any}(), (;))
        p = bind_data(lower_rkppl(m, cols; conditioned = (:y,)), cols)
        @test coordinates(p) == [:a]
        @test PPL._absent_observations(p) == [:y]
        roles = authored_roles(p)
        @test roles.observed == [:y] && roles.fitted == [:a] && isempty(roles.generated)
        built = build_kernel(p)
        @test Base.invokelatest(prepare_query(built, p, :prior), [0.3]) ≈ logpdf(Normal(0.0, 1.0), 0.3)
        # Not conditioned, the same program observes nothing.
        prior = bind_data(lower_rkppl(m, cols; conditioned = ()), cols)
        @test assign_layout(prior).total == 0
        @test generated(prior) == [:a, :y]
    end
    # An input the program reads is still required, and named.
    reads = @rkppl begin
        a ~ Normal(0.0, 1.0)
        y .~ Normal.(a .* x, 1)
    end
    err = try
        bind_data(lower_rkppl(reads, (;); conditioned = (:y,)), (;))
        nothing
    catch e
        e
    end
    @test err isa Exception && occursin("x", sprint(showerror, err))
end

# A submodel with one site its caller reads and one that only its value reads.
@rkppl partial(design) = begin
    scale ~ Exponential(1)
    z ~ Normal(0, 1)
    return z .* design
end

# Lowering reads a law on a name as a density factor on the value the
# program's statement for that name gives, wherever that statement stands.
# The analysis reads it the same way, so what the factor reads is fitted.
@testset "a law above the statement that gives its value is a density factor" begin
    above = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        d .~ Normal.(0, s)
        @plate for i in eachindex(x)
            d[i] = a * x[i]
        end
    end
    below = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(x)
            d[i] = a * x[i]
        end
        d .~ Normal.(0, s)
    end
    u = [0.3, -0.2]
    expected = logpdf(Normal(0, 1), 0.3) + logpdf(Exponential(1), exp(-0.2)) - 0.2 +
        sum(logpdf.(Normal(0, exp(-0.2)), 0.3 .* x))
    for m in (above, below)
        p = plan_of(m(; x))
        @test coordinates(p) == [:a, :s]
        @test isempty(generated(p))
        @test first(density_and_gradient(p, u)) ≈ expected
    end
    @test density_and_gradient(plan_of(above(; x)), u) == density_and_gradient(plan_of(below(; x)), u)
    # A read of a name above its definition outside a plate is no program.
    forward = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        d .~ Normal.(0, s)
        d = a .* x
    end
    @test_throws "reads `d` before" plan_of(forward(; x))
    bound = @rkppl begin
        z ~ restricted(Normal(mu, 1), 0, Inf)
        mu ~ Normal(0, 1)
        seen ~ Normal(z, 1)
    end
    @test_throws "reads `mu` before" plan_of(bound() | (; seen = 0.5))
end

# A bare name a cell samples is the cell's own value, one per cell, unless
# the model holds a value of that name: then the law scores the model's
# value, which a cell cannot state, whatever reads it.
@testset "a bare law in a @plate cell" begin
    observed = @rkppl begin
        s ~ Exponential(1)
        @plate for i in eachindex(x)
            y ~ Normal(s * x[i], 1)
        end
    end
    @test_throws "bare per-cell sample `y ~ ...` does not lower" plan_of(observed(; x) | (; y = 0.3))
    defined = @rkppl begin
        a ~ Normal(0, 1)
        h = a + 1
        @plate for i in eachindex(x)
            h ~ Normal(x[i], 1)
        end
    end
    @test_throws "bare per-cell sample `h ~ ...` does not lower" plan_of(defined(; x))
    # A cell's own draw that no likelihood term reads is drawn once per cell.
    noisy = @rkppl begin
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(s * x[i], 1)
            e ~ Normal(0, 1)
            yrep[i] = s * x[i] + e
        end
    end
    p = plan_of(noisy(; x) | (; y))
    @test coordinates(p) == [:s]
    @test generated(p) == [:yrep]
    oracle = Xoshiro(2)
    @test prepare_generated(p)((; s = 0.5), Xoshiro(2)).yrep ==
        [0.5 * xi + rand(oracle, Normal(0, 1)) for xi in x]
end

# A name the caller supplies or conditions on is data. A definition of it
# stays in the fitted program, where lowering refuses it.
@testset "a definition of a conditioned name is refused" begin
    src = quote
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        mu = a .+ x
        y .~ Normal.(mu, s)
    end
    @test_throws "mu is bound data and cannot be redefined" lower_rkppl(src, (:x, :mu);
        conditioned = (:mu,), mod = @__MODULE__)
    @test_throws "mu is bound data and cannot be redefined" lower_rkppl(src, (:x, :mu, :y);
        conditioned = (:mu, :y), mod = @__MODULE__)
end

# A submodel call whose value no likelihood term reads is generated. A site
# of the call that a term reads is still fitted, under the call's name.
@testset "a generated call keeps the names of its fitted sites" begin
    m = @rkppl begin
        effect ~ partial(x)
        y .~ Normal.(0, effect.scale)
    end
    p = plan_of(m(; x) | (; y))
    @test coordinates(p) == [Symbol("effect.scale")]
    @test generated(p) == [Symbol("effect.z"), :effect]
    @test p.draw_source.generated_sites == [Symbol("effect.z")]
    u = [log(0.7)]
    @test first(density_and_gradient(p, u)) ≈
        logpdf(Exponential(1), 0.7) + log(0.7) + sum(logpdf.(Normal(0, 0.7), y))
    fitted = constrain(assign_layout(p), u)
    @test fitted.effect.scale ≈ 0.7
    oracle = Xoshiro(3)
    @test prepare_generated(p)(fitted, Xoshiro(3)) == (; effect = (; z = rand(oracle, Normal(0, 1))))
end

# A recurrence binds its own names. Where the model holds a value of one of
# them too, the recurrence still reads the model's value: the site stays
# fitted, and a cell's recurrence on an observation's name stays in the
# fitted program, where lowering refuses it.
@testset "a recurrence's own names do not hide the model's" begin
    T = 4
    ydata = [0.1, 0.2, 0.3, 0.4]
    shadow = @rkppl begin
        e ~ Normal(0, 1)
        @scan begin
            walk[1] = e
            for t in 2:T
                e ~ Normal(0, 1)
                walk[t] = walk[t - 1] + e
            end
        end
        y .~ Normal.(walk, 0.3)
    end
    p = plan_of(shadow(; T) | (; y = ydata))
    @test coordinates(p) == [:e, :_ppl_scan_z_walk]
    @test isempty(generated(p))
    u = [0.2, -0.1, 0.4, 0.3]
    walk = cumsum(u)
    @test first(density_and_gradient(p, u)) ≈
        sum(logpdf.(Normal(0, 1), u)) + sum(logpdf.(Normal.(walk, 0.3), ydata))
    carried = @rkppl begin
        phi ~ Normal(0, 0.7)
        @plate for g in eachindex(n)
            @scan begin
                y[1] ~ Normal(0, 1)
                for t in 2:n[g]
                    y[t] ~ Normal(phi * y[t - 1], 1)
                end
            end
        end
    end
    @test_throws "redefines bound data" plan_of(
        carried(; n = [3, 2]) | (; y = [[0.1, 0.2, 0.3], [0.5, -0.5]]))
end

@testset "an omitted response is drawn from the law its density states" begin
    xs = [0.2, -0.4]
    n = [5, 7]
    w = [0.5, 2.0]
    a0 = 0.3
    eta = a0 .+ xs
    p = logistic.(eta)
    rate = exp.(eta)
    inflated(count, zi) = MixtureModel([Dirac(0), count], [zi, 1 - zi])
    hurdle(rate, zero) = MixtureModel([Dirac(0), truncated(Poisson(rate); lower = 1)], [zero, 1 - zero])
    # The law as the model writes it, the law of each response at `a = a0`,
    # and a response the density is read at.
    cases = Any[
        (:(Poisson.(exp.(a .+ x))), Poisson.(rate), [1, 3]),
        (:(PoissonLog.(a .+ x)), Poisson.(rate), [1, 3]),
        (:(Bernoulli.(logistic.(a .+ x))), Bernoulli.(p), [1, 0]),
        (:(BernoulliLogit.(a .+ x)), Bernoulli.(p), [1, 0]),
        (:(Binomial.(n, logistic.(a .+ x))), Binomial.(n, p), [2, 6]),
        (:(BinomialLogit.(n, a .+ x)), Binomial.(n, p), [2, 6]),
        (:(NegativeBinomial2.(exp.(a .+ x), 2.5)), NegativeBinomial.(2.5, 2.5 ./ (2.5 .+ rate)), [0, 4]),
        (:(NegativeBinomial2Log.(a .+ x, 2.5)), NegativeBinomial.(2.5, 2.5 ./ (2.5 .+ rate)), [0, 4]),
        (:(NegativeBinomial.(exp.(a .+ x), 0.4)), NegativeBinomial.(rate, 0.4), [0, 4]),
        (:(GammaLog.(2.0, a .+ x)), Gamma.(2.0, rate ./ 2.0), [0.7, 1.9]),
        (:(BetaLogit.(a .+ x, 6.0)), Beta.(p .* 6, (1 .- p) .* 6), [0.3, 0.8]),
        (:(BetaBinomial2.(n, logistic.(a .+ x), 3.0)), BetaBinomial.(n, p .* 3, (1 .- p) .* 3), [2, 6]),
        (:(InverseGaussian.(exp.(a .+ x), 1.7)), InverseGaussian.(rate, 1.7), [0.7, 1.9]),
        (:(ZeroInflatedPoisson.(exp.(a .+ x), 0.2)), inflated.(Poisson.(rate), 0.2), [0, 3]),
        (:(ZeroInflatedBinomial.(n, logistic.(a .+ x), 0.2)), inflated.(Binomial.(n, p), 0.2), [0, 6]),
        (:(HurdlePoisson.(exp.(a .+ x), 0.2)), hurdle.(rate, 0.2), [0, 3]),
        (:(VonMises.(a .+ x, 1.5)), VonMises.(eta, 1.5), [0.1, 0.4]),
        (:(censored.(Normal.(a .+ x, 1.0), -1.0, 1.0)), censored.(Normal.(eta, 1.0), -1.0, 1.0), [0.1, 1.0]),
    ]
    inputs = (; x = xs, n)
    for (k, (law, expected, ydata)) in enumerate(cases)
        ast = quote
            a ~ Normal(0, 1)
            y .~ $law
        end
        # Unconditioned, the response is generated: the fit's `a` supplies
        # its law, and each element is one draw from it.
        free = bind_data(lower_rkppl(ast, inputs; mod = @__MODULE__, conditioned = ()), inputs)
        @test generated(free) == [:a, :y]
        seed = Xoshiro(k)
        drawn = prepare_generated(free)((; a = a0), seed)
        oracle = copy(seed)
        @test drawn.y == map(d -> rand(oracle, d), expected)
        # Conditioned on, its density is that law's.
        data = (; inputs..., y = ydata)
        fit = bind_data(lower_rkppl(ast, data; mod = @__MODULE__, conditioned = (:y,)), data)
        @test first(density_and_gradient(fit, [a0])) ≈
            logpdf(Normal(0, 1), a0) + sum(logpdf.(expected, ydata))
    end

    # A weight scales the density and changes no draw.
    weighted_ast = quote
        a ~ Normal(0, 1)
        y .~ weighted.(Normal.(a .+ x, 1.0), w)
    end
    weighted_inputs = (; x = xs, w)
    free = bind_data(lower_rkppl(weighted_ast, weighted_inputs; mod = @__MODULE__, conditioned = ()),
        weighted_inputs)
    seed = Xoshiro(31)
    oracle = copy(seed)
    @test prepare_generated(free)((; a = a0), seed).y == map(d -> rand(oracle, d), Normal.(eta, 1.0))
    r = prepare_generated(free; with_logdensity=true)((; a=a0), seed)
    @test r.logdensity ≈ sum(logpdf.(Normal.(eta, 1.0), r.values.y))

    # An angle on a circle is drawn on the circle.
    circular_ast = quote
        a ~ Normal(0, 1)
        y .~ CircularVonMises.(a .+ x, 1.5, 0.0, $(2pi))
    end
    free = bind_data(lower_rkppl(circular_ast, (; x = xs); mod = @__MODULE__, conditioned = ()), (; x = xs))
    seed = Xoshiro(32)
    oracle = copy(seed)
    angles = prepare_generated(free)((; a = a0), seed).y
    @test angles == map(d -> mod(rand(oracle, d), 2pi), VonMises.(eta, 1.5))
    @test all(angle -> 0 <= angle < 2pi, angles)
    r = prepare_generated(free; with_logdensity=true)((; a=a0), seed)
    @test r.values.y == angles
    oracle = copy(seed)
    @test r.logdensity ≈ sum(d -> logpdf(d, rand(oracle, d)), VonMises.(eta, 1.5))

    # A law with no draw refuses at its own site, when that site is drawn.
    interval_ast = quote
        a ~ Normal(0, 1)
        y .~ interval_censored.(Normal.(a .+ x, 1.0), hi)
    end
    interval_inputs = (; x = xs, hi = [1.0, 2.0])
    free = bind_data(lower_rkppl(interval_ast, interval_inputs; mod = @__MODULE__, conditioned = ()),
        interval_inputs)
    query = prepare_generated(free)
    @test_throws "draw at `y`: no native draw constructor for `interval_censored`" query((; a = a0), Xoshiro(1))
    @test query((; a = a0, y = [0.5, 0.6]), Xoshiro(1)).y == [0.5, 0.6]
end

# An omitted ordinal or categorical response is a generated quantity like any
# other (snag `unconditioned-or-922e9bc8`): the structure and link tags of
# `Ordinal` are spelling, read by name as the fitted surface reads them, and
# the draw is a class from the probabilities the response's density states.
@testset "an omitted ordinal or categorical response is drawn from its class probabilities" begin
    xs = [0.1, 0.5, -0.3]
    cuts = [-0.8, 0.2, 1.1]
    effects = [0.1 -0.2 0.3; 0.0 0.4 -0.1; -0.3 0.2 0.0]
    E = [0.3 -0.5; -1.0 0.2; 0.7 0.1]
    b0 = 0.6
    eta = b0 .* xs
    # The class probabilities of each law, written out: a cumulative level
    # is the mass between two cutpoints, a stopping-ratio level stops at its
    # stage after surviving the stages before it.
    F = (logit = logistic, probit = z -> cdf(Normal(), z), cloglog = z -> 1 - exp(-exp(z)))
    cumulative(F, eta, c, d = 1.0) = diff([0.0; F.(d .* (c .- eta)); 1.0])
    function stopping(F, eta, c, d = 1.0, e = zeros(length(c)))
        stop = F.(d .* (c .- eta .- e))
        return [[stop[k] * prod(1 .- stop[1:k-1]) for k in eachindex(c)]; prod(1 .- stop)]
    end
    softmax0(l) = exp.([0.0; l]) ./ sum(exp.([0.0; l]))
    rows = collect(eachrow(effects))
    cases = Any[
        (:(Ordinal.(Cumulative(), LogitLink(), b .* x, Ref(c))), cumulative.(Ref(F.logit), eta, Ref(cuts)), [1, 2, 4]),
        (:(Ordinal.(Cumulative(), ProbitLink(), b .* x, Ref(c), 1.5)),
            cumulative.(Ref(F.probit), eta, Ref(cuts), 1.5), [4, 3, 1]),
        (:(Ordinal.(Cumulative(), CloglogLink(), b .* x, Ref(c))), cumulative.(Ref(F.cloglog), eta, Ref(cuts)), [2, 2, 3]),
        (:(Ordinal.(StoppingRatio(), LogitLink(), b .* x, Ref(c), 0.7)),
            stopping.(Ref(F.logit), eta, Ref(cuts), 0.7), [1, 3, 4]),
        (:(Ordinal.(StoppingRatio(), ProbitLink(), b .* x, Ref(c), 1.0, eachrow(effects))),
            stopping.(Ref(F.probit), eta, Ref(cuts), 1.0, rows), [2, 4, 1]),
        (:(OrderedLogistic.(b .* x, Ref(c))), cumulative.(Ref(F.logit), eta, Ref(cuts)), [3, 1, 2]),
        (:(CategoricalLogit.(b .* x, 0.5 .- b .* x)), softmax0.(collect.(zip(eta, 0.5 .- eta))), [1, 3, 2]),
        (:(CategoricalLogit.(eachrow(b .* E))), softmax0.(eachrow(b0 .* E)), [2, 1, 3]),
    ]
    inputs = (; x = xs, c = cuts, effects, E)
    for (k, (law, probabilities, ydata)) in enumerate(cases)
        ast = quote
            b ~ Normal(0, 1)
            y .~ $law
        end
        expected = Categorical.(probabilities)
        # Unconditioned, the response is generated, and each element is one
        # class drawn from its law at the fit's `b`.
        free = bind_data(lower_rkppl(ast, inputs; mod = @__MODULE__, conditioned = ()), inputs)
        @test generated(free) == [:b, :y]
        seed = Xoshiro(100 + k)
        drawn = prepare_generated(free)((; b = b0), seed)
        oracle = copy(seed)
        @test drawn.y == map(d -> rand(oracle, d), expected)
        @test drawn.y isa Vector{Int}
        scored = prepare_generated(free; with_logdensity = true)((; b = b0), seed)
        @test scored.logdensity ≈ sum(logpdf.(expected, scored.values.y))
        # Conditioned on, the response's density is the log of the same
        # class probabilities.
        data = (; inputs..., y = ydata)
        fit = bind_data(lower_rkppl(ast, data; mod = @__MODULE__, conditioned = (:y,)), data)
        @test first(density_and_gradient(fit, [b0])) ≈
            logpdf(Normal(0, 1), b0) + sum(logpdf.(expected, ydata))
    end

    # The reporter's program: sampled cutpoints, an omitted response, and a
    # joint prior draw of every site.
    ast = quote
        b ~ Normal(0, 2)
        c ~ Ordered(Normal(0, 1), 3)
        y .~ Ordinal.(Cumulative(), LogitLink(), b .* x, Ref(c))
    end
    prior = prepare_prior(bind_data(lower_rkppl(ast, (; x = xs); mod = @__MODULE__), (; x = xs)))
    draws = prior(Xoshiro(3), 200)
    @test all(d -> d.y isa Vector{Int} && length(d.y) == 3 && all(in(1:4), d.y), draws)
    @test all(d -> issorted(d.c), draws)
    @test sort!(unique(reduce(vcat, [d.y for d in draws]))) == 1:4
    # The same law in a `@plate` cell, undotted, draws one level per cell.
    cell = quote
        b ~ Normal(0, 2)
        c ~ Ordered(Normal(0, 1), 3)
        @plate for i in eachindex(x)
            lo[i] ~ Ordinal(StoppingRatio(), CloglogLink(), b * x[i], c, 1.3)
        end
    end
    cfree = bind_data(lower_rkppl(cell, (; x = xs); mod = @__MODULE__), (; x = xs))
    @test all(d -> d.lo isa Vector{Int} && all(in(1:4), d.lo), prepare_prior(cfree)(Xoshiro(6), 20))
    scored = prepare_generated(cfree; with_logdensity = true)((; b = b0, c = cuts), Xoshiro(7))
    @test scored.logdensity ≈
        sum(logpdf.(Categorical.(stopping.(Ref(F.cloglog), eta, Ref(cuts), 1.3)), scored.values.lo))
    # In a `@plate` cell, an omitted interval-censored ordinal response
    # lowers too. `interval_censored` itself still has no draw: the prior
    # refuses it by site, and the other sites draw.
    plate = quote
        b ~ Normal(0, 2)
        c ~ Ordered(Normal(0, 1), 3)
        @plate for i in eachindex(x)
            lo[i] ~ interval_censored(Ordinal(Cumulative(), ProbitLink(), b * x[i], c), upper[i])
        end
    end
    pdata = (; x = xs, upper = [2, 3, 4])
    pfree = bind_data(lower_rkppl(plate, pdata; mod = @__MODULE__), pdata)
    @test generated(pfree) == [:b, :c, :lo]
    @test_throws "no native draw constructor for `interval_censored`" prepare_prior(pfree)
    @test prepare_generated(pfree, (:c,))((; b = b0), Xoshiro(4)).c isa Vector{Float64}

    # The tags are read by name in their own positions only. A misspelled
    # tag reads a name nothing defines, as in Julia.
    @test_throws "reads `Cumulativ` and `LogitLink`, which neither the model, its inputs nor module" lower_rkppl(quote
        b ~ Normal(0, 1)
        y .~ Ordinal.(Cumulativ(), LogitLink(), b .* x, Ref(c))
    end, (; x = xs, c = cuts); mod = @__MODULE__, conditioned = ())
    # Arguments for which the density is -Inf have no law to draw from.
    unordered = (; x = xs, c = [0.5, -0.5, 1.0])
    bad = bind_data(lower_rkppl(:(begin
        b ~ Normal(0, 1)
        y .~ Ordinal.(Cumulative(), LogitLink(), b .* x, Ref(c))
    end), unordered; mod = @__MODULE__, conditioned = ()), unordered)
    @test_throws "draw at `y`: DomainError" prepare_generated(bad)((; b = b0), Xoshiro(5))
    @test_throws "cumulative cutpoints must increase" prepare_generated(bad)((; b = b0), Xoshiro(5))
    # Refused: matrix threshold effects on a cumulative law, as the fitted
    # surface refuses them (todo `1evqqsq`).
    effected = bind_data(lower_rkppl(:(begin
        b ~ Normal(0, 1)
        y .~ Ordinal.(Cumulative(), LogitLink(), b .* x, Ref(c), 1.0, eachrow(effects))
    end), inputs; mod = @__MODULE__, conditioned = ()), inputs)
    @test_throws "draw at `y`: matrix threshold effects for cumulative responses are not built yet" prepare_generated(effected)((; b = b0), Xoshiro(8))
end

# Generated statements leave the program before fitted lowering validates
# them. A required read with no binding would fail on every draw (strict
# declarations, decision `05oe96l`, and todo `1p2a0mh`).
@testset "a generated statement that reads a name nothing defines is refused when the model lowers" begin
    data = (; y = [0.1, 0.2], v = [0.5, 1.5])
    lower(ast) = lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__)
    undefined = "which neither the model, its inputs nor module `ActivityRoleTests` defines: " *
        "in Julia this is an `UndefVarError`"
    # Refused: a law argument that names nothing (todo `1p2a0mh`, decision `1fb7jyt`).
    law = quote
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1)
        q ~ Normal(nowhere, 1)
    end
    @test_throws SurfaceLoweringError lower(law)
    @test_throws "generated quantity `q`: `q ~ Normal(nowhere, 1)` reads `nowhere`, $undefined" lower(law)
    # Refused: a generated definition that reads such a name (todo `1p2a0mh`,
    # decision `1fb7jyt`).
    definition = quote
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1)
        z[1:2] .~ Normal.(a, 1)
        w = let t = sum(z)
            t + off1 * off2
        end
    end
    @test_throws "generated quantity `w`: `w = ((t->t + off1 * off2))(sum(z))` reads" lower(definition)
    @test_throws "reads `off1` and `off2`, which neither the model, its inputs nor module " *
        "`ActivityRoleTests` define: in Julia this is an `UndefVarError`" lower(definition)
    # Refused: a statement of a `@plate` cell, named by the array the cell
    # draws (todo `1p2a0mh`, decision `1fb7jyt`).
    cell = quote
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1)
        @plate for i in eachindex(v)
            m = a + v[i]
            zz[i] ~ Normal(m, spread)
        end
    end
    @test_throws "generated quantity `zz`: `zz[i] ~ Normal(m, spread)` reads `spread`, $undefined" lower(cell)
    # A missing callee and the domain that a plate needs to draw its
    # columns are required reads too.
    @test_throws "reads `unknown_fun`" lower(quote
        q ~ Normal(unknown_fun(v), 1)
    end)
    @test_throws "generated quantity `zz`: `eachindex(no_data)` reads `no_data`" lower(quote
        @plate for i in eachindex(no_data)
            zz[i] ~ Normal(0, 1)
        end
    end)
    @test_throws "generated quantity `zz`: `indices` reads `indices`" lower(quote
        @plate for i in indices
            zz[i] ~ Normal(0, 1)
        end
    end)
    # Refused: a model call lowers the same way (todo `1p2a0mh`, decision
    # `1fb7jyt`).
    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1)
        q ~ Normal(nowhere, 1)
    end
    @test_throws "generated quantity `q`: `q ~ Normal(nowhere, 1)` reads `nowhere`" m() | (; y = [0.1, 0.2])
    # As a parameter, the same read lowers and binding refuses it, as before.
    fitted = quote
        a ~ Normal(0, 1)
        q ~ Normal(nowhere, 1)
        y .~ Normal.(a + q, 1)
    end
    plan = lower(fitted)
    @test isempty(generated(plan))
    @test_throws "references unknown name nowhere" bind_data(plan, data)
    # Module bindings do not require individual Julia lowering.
    function chain(n)
        body = Expr(:block, :(a0 ~ Normal(0, 1)))
        for k in 1:n
            push!(body.args, :($(Symbol(:d, k)) = $(Symbol(:a, k - 1)) + pi))
            push!(body.args, :($(Symbol(:a, k)) ~ Normal($(Symbol(:d, k)), 1)))
        end
        push!(body.args, :(y ~ Normal($(Symbol(:a, n ÷ 2)), 1)))
        return body
    end
    roles(n) = PPL._activity_roles(chain(n), Set([:y]), Set([:y]); mod = @__MODULE__)
    @test count(roles(400).generated) == 399 && isempty(roles(400).unknown)
end

# Each name a generated statement binds for itself, or reads from the model,
# its inputs or the model module, is no name nothing defines: these programs
# lower and draw as they did before the check (todo `1p2a0mh`, decision
# `1fb7jyt`).
module GeneratedScopes
using ReactiveKernelsPPL, Distributions, Random, Statistics
using LinearAlgebra: dot
double(t) = 2t
@rkppl local_values(mu) = begin
    b ~ Normal(mu, 1)
    c = let t = 2b
        t + 1
    end
    d = map(v -> v + b, [1.0, 2.0])
    return c
end
const X = [0.5, 1.5, 4.0]
const Y = X .+ 0.25
const CASES = Pair{String,Any}[]
push!(CASES, "comprehension" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    z[1:3] .~ Normal.(a, 1)
    w = [zi^2 for zi in z]
end)
push!(CASES, "generator" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    z[1:3] .~ Normal.(a, 1)
    w = sum(zi^2 for zi in z)
end)
push!(CASES, "let" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    z[1:3] .~ Normal.(a, 1)
    w = let t = 2 * sum(z)
        t + 1
    end
end)
push!(CASES, "do block" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    z[1:3] .~ Normal.(a, 1)
    w = map(z) do zi
        zi + 1
    end
end)
push!(CASES, "lambda" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    z[1:3] .~ Normal.(a, 1)
    w = map(zi -> zi + a, z)
end)
push!(CASES, "inner function" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    z[1:3] .~ Normal.(a, 1)
    w = map(function (t)
            u = 2t
            u + a
        end, z)
end)
push!(CASES, "block locals and a loop" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    z[1:3] .~ Normal.(a, 1)
    w = begin
        s = 0.0
        for zi in z
            s += zi
        end
        s
    end
end)
push!(CASES, "keyword, field and property names, quoted symbols" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    z[1:3] .~ Normal.(a, 1)
    w = (; total = round(sum(z); digits = 2), first = z[1]).total +
        getfield((; last = z[end]), :last) - z[begin]
end)
push!(CASES, "interpolated values" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    z[1:3] .~ Normal.(a, 1)
    w = $(abs)(sum(z)) * $(3.0)
end)
push!(CASES, "module, Base and package names" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    z[1:3] .~ Normal.(a, 1)
    w = double(sum(z)) + pi + Statistics.mean(z) + dot(z, z) +
        sum(map(double, z)) + sum(map(logistic, z))
end)
push!(CASES, "@plate index and cell locals" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    @plate for i in eachindex(x)
        m = a + x[i] * i
        zz[i] ~ Normal(m, 1)
    end
    w = sum(zz)
end)
push!(CASES, "@scan index and locals" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    @scan begin
        h[1] ~ Normal(0, 1)
        for t in 2:3
            step ~ Normal(0, 1)
            half = 0.5 * h[t - 1]
            h[t] = half + step
        end
    end
    w = sum(h)
end)
push!(CASES, "submodel body" => @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a, 1)
    k ~ local_values(a)
    w = k + 1
end)
# A response the call omits is no input, and a definition may read it.
const OMITTED = @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a .+ x, 1)
    total = sum(y)
end
end

@testset "a generated statement's own names and the module's are no undefined names" begin
    @testset "$label" for (label, m) in GeneratedScopes.CASES
        p = plan_of(m(; x = GeneratedScopes.X) | (; y = GeneratedScopes.Y))
        @test :w in authored_roles(p).generated
        draw = prepare_generated(p)([0.3], Xoshiro(1))
        @test haskey(draw, :w)
    end
    p = plan_of(GeneratedScopes.OMITTED(; x = GeneratedScopes.X))
    @test authored_roles(p).generated == [:a, :y, :total]
    draw = prepare_generated(p)(Float64[], Xoshiro(1))
    @test draw.total == sum(draw.y)
end

@testset "a generated `.~` wider than its declared left side is refused when the data is bound" begin
    v = [0.5, 1.5, 2.5]
    data = (; v, y = [0.1, 0.2])
    bound(ast) = bind_data(lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__), data)
    drawn(site) = quote
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1)
        $site
    end
    fitted(site) = quote
        a ~ Normal(0, 1)
        $site
        y .~ Normal.(a + sum(z), 1)
    end
    # Refused: laws broadcast to more entries than the left side declares,
    # as for a parameter (todo `1p2a0mh`, decision `1fb7jyt`;
    # decision `0ydpxx9` for a parameter).
    wide = :(z[1:4] .~ Normal.(v', 1))
    refusal = "`z[1:4] .~ Normal.(v', 1)`: its laws broadcast to size (4, 3), " *
        "larger than its left side, of size (4,)"
    @test_throws ContractValidationError bound(drawn(wide))
    @test_throws refusal bound(drawn(wide))
    @test_throws refusal bound(fitted(wide))
    # Refused: laws of another length, as for a parameter (todo `1p2a0mh`,
    # decision `1fb7jyt`).
    short = :(z[1:2] .~ Normal.(v, 1))
    refusal = "`z[1:2] .~ Normal.(v, 1)`: its laws, of size (3,), do not broadcast " *
        "with its left side, of size (2,) (Julia's `DimensionMismatch`)"
    @test_throws refusal bound(drawn(short))
    @test_throws refusal bound(fitted(short))
    # Data-derived bounds, fused broadcasts and a previously declared
    # array have fixed axes too (one law per entry, decision `0ydpxx9`).
    @test_throws "larger than its left side" bound(quote
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1)
        n = length(v)
        z[1:n] .~ Normal.(v', 1)
    end)
    @test_throws "do not broadcast" bound(drawn(:(z[1:2] .~ Normal.(exp.(v .+ a), 1))))
    @test_throws "do not broadcast" bound(quote
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1)
        w[1:4] .~ Normal.(a, 1)
        z[1:3] .~ Normal.(w, 1)
    end)
    # Neither a trial parameter value nor an unselected branch determines
    # the size of a draw. Exercise both branches on the same binding.
    for site in (:(z[1:(a > 0 ? 2 : 3)] .~ Normal.(v, 1)),
                 :(z[1:3] .~ Normal.(a > 0 ? [1.0, 2.0] : v, 1)))
        q = prepare_generated(bound(drawn(site)))
        @test length(q([-0.5], Xoshiro(1)).z) == 3
        @test_throws "draw at `z`: DimensionMismatch" q([0.5], Xoshiro(1))
    end
    @test isempty(prepare_generated(bound(drawn(:(z[1:0] .~ Normal.(a, 1)))))(
        [0.3], Xoshiro(1)).z)
    # Laws that fit the declared axes, or that read a drawn value, bind and draw.
    draw = prepare_generated(bound(drawn(:(z[1:3, 1:2] .~ Normal.(v, 1)))))([0.3], Xoshiro(1))
    @test size(draw.z) == (3, 2)
    p = bound(quote
        a ~ Normal(0, 1)
        y .~ Normal.(a, 1)
        w[1:3] .~ Normal.(0, 1)
        z[1:3] .~ Normal.(w, 1)
    end)
    @test length(prepare_generated(p)([0.3], Xoshiro(1)).z) == 3
end

@testset "an error drawing a generated quantity names it" begin
    v = [0.5, 1.5]
    data = (; v, y = [0.1, 0.2])
    function query(body)
        ast = Expr(:block, :(a ~ Normal(0, 1)), :(y .~ Normal.(a, 1)),
            (Meta.isexpr(body, :block) ? body.args : Any[body])...)
        return prepare_generated(bind_data(lower_rkppl(ast, data; conditioned = (:y,),
            mod = @__MODULE__), data))
    end
    # A law argument outside its domain is an error of the draw that reads
    # it. It names the quantity and keeps Julia's message (todo `1p2a0mh`,
    # decision `1fb7jyt`).
    scale = query(:(q ~ Normal(0, -1)))
    @test_throws ArgumentError scale([0.3], Xoshiro(1))
    @test_throws "draw at `q`: DomainError" scale([0.3], Xoshiro(1))
    # A lazy branch reads a name only on draws that select that branch.
    guarded = query(:(q ~ Normal(a > 0 ? no_val : 1.0, 1)))
    @test guarded([-0.5], Xoshiro(1)).q == rand(Xoshiro(1), Normal(1.0, 1))
    @test_throws "draw at `q`: UndefVarError" guarded([0.5], Xoshiro(1))
    # Julia scopes a name assigned in the branches over the enclosing
    # block. An unentered catch and an empty map need no global value.
    scoped = query(quote
        z ~ Normal(a, 1)
        w = begin
            if a > 0
                scale_local = 2.0
            else
                scale_local = 3.0
            end
            scale_local * z
        end
        kept = try
            w
        catch err
            fallback_value
        end
        items = map(t -> t + missing_offset, a > 0 ? v : Float64[]) .+ z
    end)
    result = scoped([-0.5], Xoshiro(1))
    @test result.kept == 3 * result.z
    @test isempty(result.items)
    @test_throws "draw at `items`: UndefVarError" scoped([0.5], Xoshiro(1))
    # A drawn value Julia does not convert to an integer support.
    support = query(quote
        n ~ Normal(3, 1)
        k ~ Binomial(n, 0.4)
    end)
    @test_throws "draw at `k`: InexactError" support([0.3], Xoshiro(1))
    # A supplied value is read, and a value that converts draws.
    @test support((; a = 0.3, n = 4.0), Xoshiro(1)).n == 4.0
    # A generated definition.
    root = query(quote
        z[1:2] .~ Normal.(a, 1)
        w = sqrt(-sum(abs, z) - 1)
    end)
    @test_throws "draw at `w`: DomainError with " root([0.3], Xoshiro(1))
    # A `@plate`'s cells are drawn at once, and the error names the arrays
    # they draw.
    plate = query(quote
        @plate for i in eachindex(v)
            zz[i] ~ Normal(a, -v[i])
        end
    end)
    @test_throws "draw at `zz`: DomainError with -0.5" plate([0.3], Xoshiro(1))
    # A recurrence names the array it carries.
    scan = query(quote
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:3
                step ~ Normal(0, -1)
                h[t] = h[t - 1] + step
            end
        end
    end)
    @test_throws "draw at `h`: DomainError with -1.0" scan([0.3], Xoshiro(1))
    # A site whose law has no draw names itself once.
    flat = query(:(f ~ Flat()))
    @test_throws "draw at `f`: an improper flat density has no normalized conditional generator" flat([0.3], Xoshiro(1))
end

@testset "a model with nothing generated is lowered as before" begin
    # The checks of generated statements find none, and the fitted program,
    # its density and the parameter's refusals are those of the program
    # without the checks (todo `1p2a0mh`: they apply to generated statements
    # only).
    data = (; v = [0.5, 1.5, 2.5], y = [0.1, 0.2])
    ast = quote
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        z[1:3] .~ Normal.(a, s)
        y .~ Normal.(a + sum(z), 1)
    end
    roles = PPL._activity_roles(ast, Set([:y, :v]), Set([:y]); mod = @__MODULE__)
    @test !any(roles.generated) && isempty(roles.unknown)
    # The program lowering continues with is the authored one itself.
    fit, source, _ = PPL._draw_source(ast, @__MODULE__, Set([:y, :v]), Set([:y]), PPL.SubmodelScope[])
    @test fit === ast && isempty(source.generated)
    plan = bind_data(lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__), data)
    @test isempty(authored_roles(plan).generated)
    @test coordinates(plan) == [:a, :s, :z]
end

end
