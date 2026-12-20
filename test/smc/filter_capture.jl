module FilterCaptureSeen
using ReactiveKernels, ReactiveKernelsPPL, Distributions
@kernel provider(x, gain) = begin
    values = scan(x; init=0.0) do carry, value
        next = 0.7carry + gain * value
        (next, next)
    end
    return values
end
@kernel bad_provider(x) = begin
    values = scan(x; init=0.0) do carry, value
        next = carry + value
        (next, next)
    end
    return sum(values)
end
@kernel event_density(y, loc) = begin
    return -0.5 * (y - loc)^2 - 0.5log(2pi)
end
scale(x) = 2x
const offset = 0.25
module Inner
twice(x) = 2x
end
part = RKPPLSubmodel(:(part(T) = begin
    a ~ Normal()
    @scan begin
        h[1] = a
        for t in 2:T
            h[t] = 0.5h[t-1] + a
        end
    end
    return h
end); mod=@__MODULE__)
end

module FilterCaptureBare
end

module FilterCaptureConflict
helper(x) = 3x
module Tools
scale(x) = 5x
const offset = 99.0
module Inner
twice(x) = 99x
end
end
end

_capture_times(k) = x -> k * x
_capture_kw(x; shift=0.0) = x + shift

@testset "Captured kernel provider and frozen preprocessing" begin
    ast = quote
        gain ~ Normal(0.0, 1.0)
        loc = provider(x, gain)
        y .~ Normal.(loc, 1.0)
    end
    seen = RKPPLModel(ast; mod=FilterCaptureSeen)
    captured = RKPPLModel(ast; mod=FilterCaptureBare, bindings=(; provider=FilterCaptureSeen.provider))
    qualified = RKPPLModel(quote
        gain ~ Normal(0.0, 1.0)
        loc = Tools.provider(x, gain)
        y .~ Normal.(loc, 1.0)
    end; mod=FilterCaptureConflict, bindings=(; Tools=FilterCaptureSeen))

    before = Base.get_world_counter()
    t_seen = prepare_filter(seen; model_id="cap-kernel", parameters=(; gain=0.6), inputs=(:x,))
    t_cap = prepare_filter(captured; model_id="cap-kernel", parameters=(; gain=0.6), inputs=(:x,))
    t_cap2 = prepare_filter(captured; model_id="cap-kernel", parameters=(; gain=0.6), inputs=(:x,))
    t_qual = prepare_filter(qualified; model_id="cap-kernel", parameters=(; gain=0.6), inputs=(:x,))
    @test Base.get_world_counter() == before
    @test t_cap.signature == t_cap2.signature
    @test isempty(t_cap.data)
    @test inferred_filter_transition(t_cap, t_cap.prototype, (; x=0.5), (; y=0.4)) isa Tuple
    @test inferred_filter_transition(t_qual, t_qual.prototype, (; x=0.5), (; y=0.4)) isa Tuple

    xs = [0.5, -0.3, 0.8, 0.2]
    ys = [0.4, 0.1, -0.2, 0.6]
    s_seen = initialize_filter(t_seen; rng=Xoshiro(1), particles=4, history_limit=2)
    s_cap = initialize_filter(t_cap; rng=Xoshiro(1), particles=4, history_limit=2)
    s_qual = initialize_filter(t_qual; rng=Xoshiro(1), particles=4, history_limit=2)
    for (x, y) in zip(xs, ys)
        s_seen = filter_step(s_seen, (; y); inputs=(; x))
        s_cap = filter_step(s_cap, (; y); inputs=(; x))
        s_qual = filter_step(s_qual, (; y); inputs=(; x))
        @test s_cap.predictive_logscore ≈ s_seen.predictive_logscore
        @test s_qual.predictive_logscore ≈ s_seen.predictive_logscore
        @test s_cap.log_normalizer ≈ s_seen.log_normalizer
        @test s_qual.log_normalizer ≈ s_seen.log_normalizer
    end
    plan = captured(; x=xs, gain=0.6) | (; y=ys)
    built = build_kernel(plan)
    @test s_cap.log_normalizer ≈ Base.invokelatest(prepare_query(built, plan, :likelihood), Float64[])

    cp = roundtrip_filter(filter_checkpoint(s_cap))
    @test bytes_filter(cp) < 16_384
    @test filter_checkpoint(filter_step(resume_filter(t_cap2, cp), (; y=0.3); inputs=(; x=0.1))) ==
          filter_checkpoint(filter_step(s_cap, (; y=0.3); inputs=(; x=0.1)))

    # Bound plan + frozen preprocessing with a captured kernel provider.
    frozen_model = RKPPLModel(quote
        gain ~ Normal()
        center = mean_fn(x_fit)
        scaled = x .- center
        unused = sum(y)
        loc = provider(scaled, gain)
        y .~ Normal.(loc, obs_scale)
    end; mod=FilterCaptureBare, bindings=(; provider=FilterCaptureSeen.provider, mean_fn=mean))
    bound = frozen_model(; gain=0.6, x=[0.1, 0.2], x_fit=[0.1, 0.2], obs_scale=0.5) | (; y=[0.0, 0.0])
    frozen = frozen_values(bound, (:center,))
    t_direct = prepare_filter(frozen_model; model_id="cap-frozen", parameters=(; gain=0.6),
        inputs=(:x,), frozen, data=(; obs_scale=0.5))
    t_bound = prepare_filter(frozen_model, bound; model_id="cap-frozen", parameters=(; gain=0.6),
        inputs=(:x,), frozen)
    @test t_bound.data == t_direct.data
    @test Set(keys(t_bound.data)) == Set((:center, :obs_scale))
    @test t_bound.data.center ≈ 0.15
    large = frozen_model(; gain=0.6, x=zeros(2000), x_fit=fill(0.15, 2000), obs_scale=0.5) | (; y=zeros(2000))
    t_large = prepare_filter(frozen_model, large; model_id="cap-frozen", parameters=(; gain=0.6),
        inputs=(:x,), frozen)
    @test t_large.signature == t_bound.signature
    @test Base.summarysize(t_large) == Base.summarysize(t_bound)

    bad = RKPPLModel(quote
        loc = provider(x)
        y .~ Normal.(loc, 1.0)
    end; mod=FilterCaptureBare, bindings=(; provider=FilterCaptureSeen.bad_provider))
    @test_throws ArgumentError prepare_filter(bad; model_id="cap-bad", inputs=(:x,))
end

@testset "Captured traceable helpers and whole-event helpers" begin
    dispatch_model = RKPPLModel(quote
        loc = helper(x)
        y .~ Normal.(loc, 0.5)
    end; mod=FilterCaptureBare, bindings=(; helper=filter_dispatch_recurrence))
    values = [0.2, 0.3]
    for x in (values, view(values, :))
        y = [0.1, 0.4]
        bound = dispatch_model(; x) | (; y)
        target = prepare_filter(dispatch_model, bound; model_id="cap-dispatch", inputs=(:x,))
        state = initialize_filter(target; rng=Xoshiro(4), particles=2)
        path = filter_dispatch_recurrence(x)
        for t in eachindex(x)
            state = filter_step(state, (; y=y[t]); inputs=(; x=x[t]))
            @test state.predictive_logscore ≈ logpdf(Normal(path[t], 0.5), y[t])
        end
    end

    grouped = RKPPLModel(quote
        gain ~ Normal()
        offset ~ Normal()
        @plate for g in eachindex(y)
            path = rec(x[g], gain)
            loc[g] = offset .+ path[index[g]]
            y[g] .~ Normal.(loc[g], 0.5)
        end
    end; mod=FilterCaptureBare, bindings=(; rec=filter_source_recurrence))
    x = [[0.1, 0.3, -0.2], [-0.2, 0.4, 0.5]]
    y = [[0.2, 0.1, -0.1], [0.1, -0.2, 0.1]]
    index = [collect(eachindex(v)) for v in x]
    pars = (; gain=0.4, offset=0.2)
    t_small = prepare_filter(grouped, grouped(; x, index, pars...) | (; y);
        model_id="cap-grouped", parameters=pars, inputs=(:x, :index), groups=(; g=1:2))
    longx = [repeat(v, 10) for v in x]
    longy = [repeat(v, 10) for v in y]
    longindex = [collect(eachindex(v)) for v in longx]
    t_long = prepare_filter(grouped, grouped(; x=longx, index=longindex, pars...) | (; y=longy);
        model_id="cap-grouped-long", parameters=pars, inputs=(:x, :index), groups=(; g=1:2))
    nodes(ex) = ex isa Expr ? 1 + sum(nodes, ex.args; init=0) : 1
    @test nodes(t_small.program) == nodes(t_long.program)
    paths = [filter_source_recurrence(v, pars.gain) for v in x]
    s = initialize_filter(t_small; rng=Xoshiro(6), particles=4)
    for t in 1:3
        s = filter_step(s, (; y=[v[t] for v in y]); inputs=(; x=[v[t] for v in x], index=[t, t]))
        @test s.predictive_logscore ≈ sum(logpdf(Normal(pars.offset + paths[g][t], 0.5), y[g][t]) for g in 1:2)
    end

    # Whole-event multivariate observation calling a captured helper.
    covariance = [1.0 0.0 0.0 0.0; 0.0 1.0 0.0 0.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0]
    event = RKPPLModel(quote
        loc = branch(x)
        y ~ MvNormal(loc, covariance)
    end; mod=FilterCaptureBare, bindings=(; branch=filter_source_branch))
    ex = [0.2, -0.4, 0.0, 1.2]
    ey = [0.1, 0.2, 0.3, 0.4]
    t_ev = prepare_filter(event; model_id="cap-event", inputs=(:x,), data=(; covariance))
    @test isempty(t_ev.prototype)
    s_ev = initialize_filter(t_ev; rng=Xoshiro(9), particles=2)
    @test filter_step(s_ev, (; y=ey); inputs=(; x=ex)).predictive_logscore ≈
          logpdf(MvNormal(filter_source_branch(ex), covariance), ey)
end

@testset "Captured ordinary functions, closures, broadcasts and module paths" begin
    ast = quote
        gain ~ Normal()
        scaled_gain = helper(gain)
        shifted_gain = kwh(scaled_gain; shift=bias)
        @scan begin
            h[1] = shifted_gain
            for t in 2:T
                h[t] = 0.5h[t-1] + helper(x[t])
            end
        end
        loc = pw.(h)
        y .~ Normal.(loc, 0.5)
    end
    make(k) = RKPPLModel(ast; mod=FilterCaptureConflict,
        bindings=(; helper=_capture_times(k), kwh=_capture_kw, pw=_capture_times(0.5), bias=0.3))
    t4 = prepare_filter(make(4.0); model_id="cap-fn-4", parameters=(; gain=0.2), inputs=(:x,))
    t5 = prepare_filter(make(5.0); model_id="cap-fn-5", parameters=(; gain=0.2), inputs=(:x,))
    @test t4.program == t5.program
    @test typeof(t4.advance) === typeof(t5.advance)
    @test inferred_filter_transition(t4, t4.prototype, (; x=0.4), (; y=0.5)) isa Tuple
    for (k, t) in ((4.0, t4), (5.0, t5))
        s = initialize_filter(t; rng=Xoshiro(1), particles=4)
        h = k * 0.2 + 0.3
        s = filter_step(s, (; y=0.5); inputs=(; x=0.4))
        @test s.predictive_logscore ≈ logpdf(Normal(0.5h, 0.5), 0.5)
        cp_fn = roundtrip_filter(filter_checkpoint(s))
        t_rebuilt = prepare_filter(make(k); model_id=t.signature.model_id, parameters=(; gain=0.2), inputs=(:x,))
        h = 0.5h + k * (-0.2)
        s_next = filter_step(s, (; y=0.1); inputs=(; x=-0.2))
        @test s_next.predictive_logscore ≈ logpdf(Normal(0.5h, 0.5), 0.1)
        @test filter_checkpoint(filter_step(resume_filter(t_rebuilt, cp_fn), (; y=0.1); inputs=(; x=-0.2))) ==
              filter_checkpoint(s_next)
    end

    # Captured module hides FilterCaptureConflict.Tools.
    mod_path = RKPPLModel(quote
        gain ~ Normal()
        c = Tools.Inner.twice(gain) + Tools.offset
        loc = Tools.scale.(x) .+ c
        y .~ Normal.(loc, 0.5)
    end; mod=FilterCaptureConflict, bindings=(; Tools=FilterCaptureSeen))
    t_mod = prepare_filter(mod_path; model_id="cap-mod", parameters=(; gain=0.3), inputs=(:x,))
    @test inferred_filter_transition(t_mod, t_mod.prototype, (; x=0.5), (; y=0.7)) isa Tuple
    s_mod = initialize_filter(t_mod; rng=Xoshiro(2), particles=4)
    s_mod = filter_step(s_mod, (; y=0.7); inputs=(; x=0.5))
    @test s_mod.predictive_logscore ≈ logpdf(Normal(2 * 0.5 + (2 * 0.3 + 0.25), 0.5), 0.7)
    cp_mod = roundtrip_filter(filter_checkpoint(s_mod))
    t_mod2 = prepare_filter(mod_path; model_id="cap-mod", parameters=(; gain=0.3), inputs=(:x,))
    @test filter_checkpoint(filter_step(resume_filter(t_mod2, cp_mod), (; y=0.3); inputs=(; x=0.2))) ==
          filter_checkpoint(filter_step(s_mod, (; y=0.3); inputs=(; x=0.2)))

    # Unbroadcast whole-trajectory call of a captured ordinary function still refuses cleanly.
    bad_fn = RKPPLModel(quote
        loc = helper(x)
        y .~ Normal.(loc, 1.0)
    end; mod=FilterCaptureBare, bindings=(; helper=_capture_times(2.0)))
    err = try
        prepare_filter(bad_fn; model_id="cap-bad-fn", inputs=(:x,))
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("whole-trajectory call helper", sprint(showerror, err))
end

@testset "Captured submodels, filter_parameters, lexical scope and merge rewrites" begin
    child = RKPPLSubmodel(:(child(T) = begin
        phi_raw ~ Normal()
        phi = helper(phi_raw) + shift
        @scan begin
            state[1] = phi
            for t in 2:T
                state[t] = 0.5state[t-1] + phi
            end
        end
        return state
    end); mod=FilterCaptureConflict, bindings=(; helper=_capture_times(2.0), shift=0.3))
    outer = RKPPLSubmodel(:(outer(T) = begin
        inner ~ child(T)
        return inner
    end); mod=FilterCaptureBare, bindings=(; child))
    doc_call = Expr(:macrocall, GlobalRef(Core, Symbol("@doc")),
        LineNumberNode(1, :test), "Captured submodel call.", :(q ~ outer(T)))
    model = RKPPLModel(Expr(:block, doc_call,
        :(loc = helper.(q) .+ Tools.offset),
        :(y .~ Normal.(loc, 0.5)));
        mod=FilterCaptureConflict,
        bindings=(; outer, helper=_capture_times(4.0), Tools=FilterCaptureSeen))
    @test filter_parameter_names(model) == (Symbol("q.inner.phi_raw"),)
    draw = (; q=(; inner=(; phi_raw=0.2, state=zeros(100))))
    pars = filter_parameters(model, draw)
    @test pars == NamedTuple{(Symbol("q.inner.phi_raw"),)}((0.2,))
    target = prepare_filter(model; model_id="cap-sub", parameters=pars)
    s = initialize_filter(target; rng=Xoshiro(3), particles=4)
    ys = [0.5, 0.8, 0.2]
    for y in ys
        s = filter_step(s, (; y))
    end
    plan = model(; T=length(ys)) | (; y=ys)
    built = build_kernel(plan)
    @test s.log_normalizer ≈ Base.invokelatest(prepare_query(built, plan, :likelihood), [0.2])

    # Scoped merge rewrite reads parent's `bindings.helper` (4x), not child's (2x) or mod's (3x).
    edited = merge(model, :(q.inner.phi = helper(q.inner.phi_raw)))
    @test filter_parameter_names(edited) == (Symbol("q.inner.phi_raw"),)
    t_ed = prepare_filter(edited; model_id="cap-sub-edit", parameters=pars)
    s_ed = initialize_filter(t_ed; rng=Xoshiro(3), particles=4)
    for y in ys
        s_ed = filter_step(s_ed, (; y))
    end
    plan_ed = edited(; T=length(ys)) | (; y=ys)
    built_ed = build_kernel(plan_ed)
    @test s_ed.log_normalizer ≈ Base.invokelatest(prepare_query(built_ed, plan_ed, :likelihood), [0.2])

    # Submodel via captured module path `Tools.part`.
    mod_sub = RKPPLModel(quote
        q ~ Tools.part(T)
        y .~ Normal.(q, 0.5)
    end; mod=FilterCaptureConflict, bindings=(; Tools=FilterCaptureSeen))
    @test filter_parameter_names(mod_sub) == (Symbol("q.a"),)
    pars_m = filter_parameters(mod_sub, (; q=(; a=0.4)))
    t_ms = prepare_filter(mod_sub; model_id="cap-mod-sub", parameters=pars_m)
    s_ms = filter_step(initialize_filter(t_ms; rng=Xoshiro(1), particles=4), (; y=0.5))
    @test s_ms.predictive_logscore ≈ logpdf(Normal(0.4, 0.5), 0.5)
end

@testset "Captured ColumnData, shadowing, read-only ownership and checkpointing" begin
    offset = [0.1, 0.4]
    ast = quote
        a ~ Normal()
        @plate for g in 1:G
            @scan begin
                h[1] = a + shift + offset[g]
                for t in 2:T
                    h[t] = h[t-1] + 0.1
                end
            end
            y[g] .~ Normal.(h, 0.5)
        end
    end
    m1 = RKPPLModel(ast; mod=FilterCaptureBare, bindings=(; shift=0.3, offset, G=2, T=4))
    t1 = prepare_filter(m1; model_id="cap-data", parameters=(; a=0.2), groups=(; g=1:2))
    @test isempty(t1.data)
    # Mutating caller's array after prepare_filter cannot alter the target.
    offset[1] = 99.0
    s1 = filter_step(initialize_filter(t1; rng=Xoshiro(1), particles=4), (; y=[0.5, 0.9]))
    @test s1.predictive_logscore ≈ logpdf(Normal(0.6, 0.5), 0.5) + logpdf(Normal(0.9, 0.5), 0.9)

    # Binding via prepare_filter(model, bound) does not leak capture port names into target.data.
    m_fresh = RKPPLModel(ast; mod=FilterCaptureBare, bindings=(; shift=0.3, offset=[0.1, 0.4], G=2, T=4))
    bound = m_fresh(; a=0.2) | (; y=[[0.5, 0.6, 0.7, 0.8], [0.9, 1.0, 1.1, 1.2]])
    t_bound = prepare_filter(m_fresh, bound; model_id="cap-data", parameters=(; a=0.2), groups=(; g=1:2))
    @test isempty(t_bound.data)
    @test t_bound.signature == t1.signature
    cp = roundtrip_filter(filter_checkpoint(s1))
    @test filter_checkpoint(filter_step(resume_filter(t_bound, cp), (; y=[0.6, 1.0]))) ==
          filter_checkpoint(filter_step(s1, (; y=[0.6, 1.0])))

    # Changing captured ColumnData with the same model_id is refused on resume.
    m2 = RKPPLModel(ast; mod=FilterCaptureBare, bindings=(; shift=0.5, offset=[0.1, 0.4], G=2, T=4))
    t2 = prepare_filter(m2; model_id="cap-data", parameters=(; a=0.2), groups=(; g=1:2))
    @test_throws ArgumentError resume_filter(t2, cp)

    # Data, fixed pins, and declarations shadow bindings.
    t_shadow = prepare_filter(m_fresh; model_id="cap-shadow", parameters=(; a=0.2),
        data=(; shift=1.0), groups=(; g=1:2))
    s_shadow = filter_step(initialize_filter(t_shadow; rng=Xoshiro(1), particles=4), (; y=[0.5, 0.9]))
    @test s_shadow.predictive_logscore ≈ logpdf(Normal(1.3, 0.5), 0.5) + logpdf(Normal(1.6, 0.5), 0.9)

    m_decl = RKPPLModel(quote
        a ~ Normal()
        y ~ Normal(a, 0.5)
    end; mod=FilterCaptureBare, bindings=(; a=99.0))
    @test filter_parameter_names(m_decl) == (:a,)
    t_decl = prepare_filter(m_decl; model_id="cap-decl", parameters=(; a=0.2))
    s_decl = filter_step(initialize_filter(t_decl; rng=Xoshiro(1), particles=4), (; y=0.2))
    @test s_decl.predictive_logscore ≈ logpdf(Normal(0.2, 0.5), 0.2)
end

@testset "Captured LogDensity, custom law heads and built-in law spellings" begin
    # Broadcast LogDensity with both LogDensity and kernel captured in a bare module.
    m_ld = RKPPLModel(quote
        y .~ LogDensity.(dens, x)
    end; mod=FilterCaptureBare,
        bindings=(; LogDensity=ReactiveKernelsPPL.LogDensity, dens=FilterCaptureSeen.event_density))
    t_ld = prepare_filter(m_ld; model_id="cap-ld", inputs=(:x,))
    s_ld = initialize_filter(t_ld; rng=Xoshiro(3), particles=2)
    @test filter_step(s_ld, (; y=0.4); inputs=(; x=0.2)).predictive_logscore ≈ logpdf(Normal(0.2), 0.4)
    @test filter_step(s_ld, (; y=[0.4, 0.3]); inputs=(; x=[0.2, -0.1])).predictive_logscore ≈
          sum(logpdf.(Normal.([0.2, -0.1]), [0.4, 0.3]))

    # Captured custom distribution head in a bare module.
    m_custom = RKPPLModel(quote
        y .~ MyNormal.(x, 0.5)
    end; mod=FilterCaptureBare, bindings=(; MyNormal=Normal))
    t_custom = prepare_filter(m_custom; model_id="cap-custom-law", inputs=(:x,))
    s_custom = initialize_filter(t_custom; rng=Xoshiro(3), particles=2)
    @test filter_step(s_custom, (; y=0.4); inputs=(; x=0.2)).predictive_logscore ≈ logpdf(Normal(0.2, 0.5), 0.4)

    # Built-in law spellings ignore a captured binding of the same name.
    m_builtin = RKPPLModel(quote
        gain ~ Normal(0.0, 1.0)
        loc = provider(x, gain)
        y .~ Normal.(loc, 1.0)
    end; mod=FilterCaptureBare,
        bindings=(; provider=FilterCaptureSeen.provider,
            Normal=(m, s) -> error("built-in Normal must not consult binding")))
    t_builtin = prepare_filter(m_builtin; model_id="cap-builtin-law", parameters=(; gain=0.6), inputs=(:x,))
    s_builtin = filter_step(initialize_filter(t_builtin; rng=Xoshiro(1), particles=4),
        (; y=0.4); inputs=(; x=0.5))
    @test s_builtin.log_normalizer ≈ logpdf(Normal(0.3, 1.0), 0.4)
end
