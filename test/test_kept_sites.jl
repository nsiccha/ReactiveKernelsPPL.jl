# `lower_rkppl(…; keep)`: generated sites held in the graph for reading values
# at given draws.
module KeptSitesTests
using Test, Random, Distributions, Serialization, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsPPL: ContractValidationError

const DATA = (; x = [1.0, 2.0, 3.0], y = [0.5, 1.0, 1.4])

# The plan that keeps `names`, its binding, its build and the same binding
# without `keep`.
function kept(m, names; data = DATA, conditioned = (:y,))
    plan = lower_rkppl(m, data; conditioned, keep = names)
    bound = bind_data(plan, data)
    plain = bind_data(lower_rkppl(m, data; conditioned), data)
    return (; plan, bound, built = build_kernel(bound), plain)
end
coordinates(r) = coordinate_names(r.built.layout)
value(r, name, state...) = prepare_query(r.built, r.bound, (name,))(state...)

curve_model = @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a .* x, 1)
    b ~ Normal(a, 1)
    curve = b .* x
end

@testset "a kept parameter is a coordinate with its prior" begin
    r = kept(curve_model, (:b,))
    @test coordinates(r) == [:a, :b]
    @test authored_roles(r.bound) == (; observed = [:y], fitted = [:a, :b],
        generated = Symbol[], unreached = [:curve])
    @test isempty(generated_sampled_sites(r.bound))
    u = [0.3, 2.0]
    @test value(r, :curve, u) == 2.0 .* DATA.x
    @test value(r, :b, u) == 2.0
    # The density gains the kept site's prior and nothing else.
    fitted = prepare_query(build_kernel(r.plain), r.plain, :sampler)([0.3])
    @test prepare_query(r.built, r.bound, :sampler)(u) ≈ fitted + logpdf(Normal(0.3, 1), 2.0)
    @test prepare_query(r.built, r.bound, :likelihood)(u) ==
        prepare_query(build_kernel(r.plain), r.plain, :likelihood)([0.3])
    # One name, a collection or the keys of a table.
    for keep in (:b, [:b], [:b, :b], (; b = nothing), Dict(:b => 1))
        @test coordinates(kept(curve_model, keep)) == [:a, :b]
    end
end

@testset "without keep nothing changes" begin
    r = kept(curve_model, ())
    @test coordinates(r) == [:a]
    @test authored_roles(r.bound) == authored_roles(r.plain) == (; observed = [:y],
        fitted = [:a], generated = [:b, :curve], unreached = Symbol[])
    @test prepare_generated(r.bound)([0.3], Xoshiro(1)) ==
        prepare_generated(r.plain)([0.3], Xoshiro(1))
end

@testset "what a kept site is drawn from stays, and what reads it is still drawn" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .* x, 1)
        mu ~ Normal(0, 1)
        centre = 2 * mu
        b ~ Normal(centre, 1)
        c ~ Normal(100 * b, 1)
        other = c .+ x
        apart ~ Normal(0, 1)
    end
    r = kept(m, (:b,))
    @test coordinates(r) == [:a, :mu, :b]
    @test authored_roles(r.bound) == (; observed = [:y], fitted = [:a, :mu, :centre, :b],
        generated = [:c, :other, :apart], unreached = Symbol[])
    draw = prepare_generated(r.bound)([0.3, 0.1, 2.0], Xoshiro(1))
    @test keys(draw) == (:c, :other, :apart)
    @test abs(draw.c - 200) < 10
    @test draw.other == draw.c .+ DATA.x
    # Keeping the parent alone leaves its child a draw.
    @test coordinates(kept(m, (:mu,))) == [:a, :mu]
    # The values a fit draws pack into the graph that keeps them.
    fit = prepare_generated(r.plain)([0.3], Xoshiro(2))
    u = unconstrain(r.built.layout, (; a = 0.3, fit.mu, fit.b))
    @test u == [0.3, fit.mu, fit.b]
end

@rkppl station(x) = begin
    offset ~ Normal(0, 1)
    shifted = x .+ offset
    return shifted
end

@testset "a submodel's site is named by its author path" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .* x, 1)
        s ~ station(x)
        t ~ station(x)
        total = s .* a
    end
    offset = Symbol("s.offset")
    @test offset in generated_sampled_sites(kept(m, ()).plain)
    r = kept(m, offset)
    @test coordinates(r) == [:a, offset]
    @test authored_roles(r.bound).generated == [Symbol("t.offset"), Symbol("t.shifted"), :t]
    @test value(r, :total, [0.5, 2.0]) == 0.5 .* (DATA.x .+ 2.0)
    @test value(r, Symbol("s.shifted"), [0.5, 2.0]) == DATA.x .+ 2.0
end

@testset "arrays, constrained values, plates and recurrences" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .* x, 1)
        sd ~ Exponential(1)
        eff[1:3] .~ Normal.(0, sd)
        curve = eff .* x
    end
    r = kept(m, (:eff,))
    @test coordinates(r) == [:a, :sd, Symbol("eff.1"), Symbol("eff.2"), Symbol("eff.3")]
    u = unconstrain(r.built.layout, (; a = 0.5, sd = 1.5, eff = [1.0, 2.0, 3.0]))
    @test u[2] ≈ log(1.5)
    @test value(r, :curve, u) == [1.0, 4.0, 9.0]

    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .* x, 1)
        @plate for i in eachindex(x)
            z[i] ~ Normal(a * x[i], 1)
            w[i] = z[i] + x[i]
        end
    end
    r = kept(m, (:z,))
    @test coordinates(r) == [:a, Symbol("z.1"), Symbol("z.2"), Symbol("z.3")]
    @test value(r, :w, [0.5, 1.0, 2.0, 3.0]) == [2.0, 4.0, 6.0]

    # Several statements give one array its entries.
    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .* x, 1)
        @scan begin
            z[1] ~ Normal(a, 1)
            for t in 2:n
                z[t] ~ Normal(0.5 * z[t - 1], 1)
            end
        end
        doubled = 2 .* z
    end
    r = kept(m, (:z,); data = (; DATA..., n = 3))
    @test coordinates(r) == [:a, Symbol("z.1"), Symbol("z.2"), Symbol("z.3")]
    @test value(r, :doubled, [0.5, 1.0, 2.0, 3.0]) == [2.0, 4.0, 6.0]

    # No authored name holds this recurrence's draws: it is kept by the name
    # `generated_sampled_sites` lists.
    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .* x, 1)
        @scan begin
            h[1] = a
            for t in 2:n
                e ~ Normal(0, 1)
                h[t] = 0.5 * h[t - 1] + e
            end
        end
        doubled = 2 .* h
    end
    data = (; DATA..., n = 3)
    site = only(generated_sampled_sites(kept(m, (); data).plain))
    r = kept(m, site; data)
    @test length(coordinates(r)) == 3
    @test value(r, :doubled, [0.5, 1.0, 2.0]) == 2 .* [0.5, 1.25, 2.625]
end

@testset "a whole-number site is integer state, as a fitted one is" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .* x, 1)
        count ~ Poisson(3)
        scaled = count .* x
    end
    r = kept(m, (:count,))
    @test coordinates(r) == [:a]
    @test authored_roles(r.bound).fitted == [:a, :count]
    @test value(r, :scaled, [0.5], (; count = 2)) == [2.0, 4.0, 6.0]
    lp(k) = prepare_query(r.built, r.bound, :sampler)([0.5], (; count = k))
    @test lp(2) - lp(4) ≈ logpdf(Poisson(3), 2) - logpdf(Poisson(3), 4)
end

@testset "a latent named by marginalize is held at its value" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .* x, 1)
        k ~ Bernoulli(0.25)
        scaled = k .* x
    end
    r = kept(marginalize(m, :k), (:k,))
    @test authored_roles(r.bound).fitted == [:a, :k]
    @test value(r, :scaled, [0.5], (; k = 1)) == DATA.x
end

grouped = @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a .* x, 1)
    sd ~ Exponential(1)
    @plate for i in eachindex(x)
        z[i] ~ Normal(a * x[i], sd)
        w[i] = z[i] + x[i]
    end
end

@testset "a stored plan binds new groups for one batched reader" begin
    io = IOBuffer()
    serialize(io, lower_rkppl(grouped, DATA; conditioned = (:y,), keep = (:z,)))
    seekstart(io)
    plan = deserialize(io)
    new = (; x = [5.0, 6.0, 7.0, 8.0])
    bound = bind_data(plan, new)
    built = build_kernel(bound)
    @test built.layout.total == 2 + 4
    z = reshape(collect(1.0:12.0), 4, 3)
    U = reduce(hcat, [unconstrain(built.layout, (; a = 0.1d, sd = 0.5d, z = z[:, d]))
        for d in 1:3])
    columns = bound_inputs(bound)
    reader = ReactiveKernels.vectorize(ReactiveKernels.prepare(built.spec;
        have = (:unconstrained, keys(columns)...), want = :w, bound = columns);
        batched = (:unconstrained,))
    out = reader(U)
    @test (out isa AbstractMatrix ? out : reduce(hcat, out)) ≈ z .+ new.x
    @test deepcopy(plan).draw_source.kept == plan.draw_source.kept == [:z]
end

@testset "a lowering cache keeps the two programs apart" begin
    ast = curve_model.ast
    cache = LoweringCache()
    for _ in 1:2, (keep, names) in (() => [:a], (:b,) => [:a, :b])
        plan = lower_rkppl(ast, DATA; conditioned = (:y,), keep, cache)
        @test coordinate_names(assign_layout(bind_data(plan, DATA))) == names
        model = lower_rkppl(curve_model, DATA; conditioned = (:y,), keep, cache)
        @test coordinate_names(assign_layout(bind_data(model, DATA))) == names
    end
    named = lower_rkppl(ast, keys(DATA); conditioned = (:y,), keep = :b)
    @test coordinate_names(assign_layout(bind_data(named, DATA))) == [:a, :b]
end

@testset "a keyed query lowers the same program again" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .* x, 1)
        b ~ Normal(a, 1)
        c ~ Normal(b, 1)
        d = 2 * c
    end
    for source in (m, m.ast)
        plan = bind_data(lower_rkppl(source, DATA; conditioned = (:y,), keep = (:b,)), DATA)
        q = prepare_generated(plan, (:c, :d); keyed = true)
        at(b) = q([0.3, b], (; c = 7), 0)
        @test at(2.0).c - at(0.0).c ≈ 2
        @test at(2.0).d == 2 * at(2.0).c
    end
end

@testset "refusals" begin
    lower(m, keep; kwargs...) = lower_rkppl(m, DATA; conditioned = (:y,), keep, kwargs...)
    # Fitted, observed, computed and unknown names, for a model and its program.
    for name in (:a, :y, :curve, :nosuch), source in (curve_model, curve_model.ast)
        @test_throws "`keep` names `$name`, which is not a generated sampled site" lower(source, (name,))
    end
    @test_throws "its sites are `b`" lower(curve_model, (:curve,))
    @test_throws "must be Symbols" lower(curve_model, ("b",))
    # Nothing gives an omitted response its size: `conditioned` holds it.
    m = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .* x, 1)
        later .~ Normal.(a .* x, 1)
        total = sum(later)
    end
    @test_throws "a response the data omit" lower(m, (:later,))
end

# The user's rule `cv-prediction-only` (brief 1yl7d97): what only an
# unobserved value reads is never a sampler coordinate under its prior.
@testset "a graph that keeps a site is never sampled" begin
    r = kept(curve_model, (:b,))
    refusal = "keeps `b` for reading"
    @test_throws refusal prepare_sampler(r.bound, [0.3, 2.0]; backend = nothing)
    @test_throws refusal prepare_sampler(r.built, r.bound, [0.3, 2.0]; backend = nothing)
    # Its samplers by observation and by block would move the same coordinates.
    u = [0.3, 2.0]
    @test_throws refusal prepare_cell_sampler(r.built, r.bound, :y, u; backend = nothing)
    @test_throws refusal prepare_compact_cell_sampler(r.built, r.bound, :y, u, [1]; backend = nothing)
    @test_throws refusal prepare_partition_sampler(r.built, r.bound, :y, u; by = :x, backend = nothing)
    @test_throws refusal prepare_gibbs(r.built, r.bound, u; discrete = (;))
    @test_throws refusal prepare_slices(r.built, r.bound, :y, u; by = :x, backend = nothing)
    @test_throws refusal prepare_coordinate_conditional(r.built, r.bound, u)
    err = try
        prepare_sampler(r.bound, [0.3, 2.0]; backend = nothing)
    catch e
        e
    end
    @test err isa ContractValidationError
    @test occursin("prepare_generated", sprint(showerror, err))
    # Observing the site makes it data, and the rest is sampled as usual.
    observed = r.bound | (; b = 2.0)
    q = prepare_sampler(observed, [0.3]; backend = nothing)
    @test q([0.3]) ≈ prepare_query(r.built, r.bound, :sampler)([0.3, 2.0])
end

end # module
