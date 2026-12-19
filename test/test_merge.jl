# Merge tests: `Base.merge` splices override statements into a copy of a base
# `RKPPLModel` (StanBlocks-style program composition over shared blocks).
# Every merge is transparency-checked the submodel way: the merged model
# lowers to the identical `StructuralPlan` as the hand-written variant.
# Helpers (_plans_equal, _gen_columns, _query, _check_gradient) come from the
# earlier includes; this file defines its own hand-shared blocks.

@rkppl merge_latent_normal(s) = begin
    r ~ Normal(0, s)
    r
end

@rkppl merge_normal_stream(eta, sigma) = begin
    slot .~ Normal.(eta, sigma)
    slot
end

@rkppl merge_normal_stream_tight(eta) = begin
    u ~ Exponential(2.0)
    slot .~ Normal.(eta, u)
    slot
end

# Kulprit_m0-shaped gaussian GLM on the hand-shared blocks.
merge_base = @rkppl begin
    a ~ Normal(0, 5)
    b ~ Normal(0, 2)
    s ~ merge_latent_normal(1.0)
    mu = a .+ b .* x
    y ~ merge_normal_stream(mu, s)
end

# Same shape with an explicit scale (family-swap target).
merge_scale_base = @rkppl begin
    a ~ Normal(0, 5)
    b ~ Normal(0, 2)
    s ~ Exponential(1)
    mu = a .+ b .* x
    y .~ Normal.(mu, s)
end

_merge_lower(m) = lower_rkppl(m.ast, (:y, :x); mod = @__MODULE__, conditioned = (:y, :x))
_merge_s_family(params) = first(p.family for p in params if p.name === :s)

@testset "merge prior-swap transparency" begin
    got = _merge_lower(Base.merge(merge_base, :(a ~ Normal(0, 10))))
    hand = @rkppl begin
        a ~ Normal(0, 10)
        b ~ Normal(0, 2)
        s ~ merge_latent_normal(1.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    @test _plans_equal(got, _merge_lower(hand))
    # The declared scalar owns its density and coordinates even as a coefficient.
    row = only(p for p in got.parameters if p.name === :a)
    @test (row.args.arg1, row.args.arg2) == (0, 10)
end

@testset "merge family-swap transparency" begin
    got = _merge_lower(Base.merge(merge_scale_base, :(s ~ HalfNormal(1.0))))
    hand = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        s ~ HalfNormal(1.0)
        mu = a .+ b .* x
        y .~ Normal.(mu, s)
    end
    @test _plans_equal(got, _merge_lower(hand))
    # The swap is observable on the sampled scale's family.
    @test _merge_s_family(got.parameters) !==
        _merge_s_family(_merge_lower(merge_scale_base).parameters)
end

@testset "merge use-site swap transparency" begin
    got = _merge_lower(Base.merge(merge_base,
        :(y ~ merge_normal_stream_tight(mu))))
    hand = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        s ~ merge_latent_normal(1.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream_tight(mu)
    end
    @test _plans_equal(got, _merge_lower(hand))
    # The swap is observable: the tight stream brings its namespaced scale.
    @test !_plans_equal(got, _merge_lower(merge_base))
    @test any(p -> _test_scope_name(got, p.name) === :y_u, got.parameters)
    @test length(got.responses) == 1 && got.responses[1].response === :y
end

@testset "merge base unchanged" begin
    before_ast = deepcopy(merge_base.ast)
    before_fixed = deepcopy(merge_base.fixed)
    merged = Base.merge(merge_base, :(a ~ Normal(0, 10)))
    @test merged !== merge_base
    @test merge_base.ast == before_ast
    @test merged.ast != merge_base.ast
    @test merge_base.fixed == before_fixed
    @test merged.fixed == before_fixed
    fixed = Base.merge(merge_base, (; s = fill(2.0, 6)))
    @test fixed.fixed[:s] == fill(2.0, 6)
    @test fixed.fixed !== merge_base.fixed
    @test merge_base.fixed == before_fixed
end

@testset "merge completion places an input before its first read" begin
    stripped = @rkppl begin
        a ~ Normal(0, 5)
        s ~ merge_latent_normal(1.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    got = _merge_lower(Base.merge(stripped, :(b ~ Normal(0, 2))))
    hand = @rkppl begin
        a ~ Normal(0, 5)
        s ~ merge_latent_normal(1.0)
        b ~ Normal(0, 2)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    @test _plans_equal(got, _merge_lower(hand))
    # Inserting b can require another fresh input in the same edit.
    chain = Base.merge(stripped, quote
        scale ~ Exponential(1)
        b ~ Normal(0, scale)
    end)
    @test _plans_equal(_merge_lower(chain), _merge_lower(@rkppl begin
        a ~ Normal(0, 5)
        s ~ merge_latent_normal(1.0)
        scale ~ Exponential(1)
        b ~ Normal(0, scale)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end))
end

# A statement that declares a fresh name appends whatever its shape, exactly as
# the hand-written model would carry it (snag rkppl-merge-cann-31516008).
@testset "merge appends fresh sized declarations and blocks" begin
    base = @rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
    end
    before = deepcopy(base.ast)
    _lower_y(m) = lower_rkppl(m.ast, (:y,); mod = @__MODULE__, conditioned = (:y,))
    Y = [0.3, -0.8, 1.1, 0.2]
    # A fresh sized vector, alone and with a definition reading it.
    sized = Base.merge(base, :(z[1:3] .~ Normal.(0, 1)))
    @test _plans_equal(_lower_y(sized), _lower_y(@rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
        z[1:3] .~ Normal.(0, 1)
    end))
    used = Base.merge(base, quote
        z[1:3] .~ Normal.(0, 1)
        y .~ Normal.(mu .+ sum(z), 1)
    end)
    hand_used = @rkppl begin
        mu ~ Normal(0, 1)
        z[1:3] .~ Normal.(0, 1)
        y .~ Normal.(mu .+ sum(z), 1)
    end
    @test _plans_equal(_lower_y(used), _lower_y(hand_used))
    # Decision 1c6l3c5 applies to the author of the edit, too.
    backward = Base.merge(base, quote
        y .~ Normal.(mu .+ sum(z), 1)
        z[1:3] .~ Normal.(0, 1)
    end)
    @test_throws "reads `z` before" _lower_y(backward)
    siblings = Base.merge(base, quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 2)
        y .~ Normal.(mu + b + a, 1)
    end)
    @test _plans_equal(_lower_y(siblings), _lower_y(@rkppl begin
        mu ~ Normal(0, 1)
        a ~ Normal(0, 1)
        b ~ Normal(0, 2)
        y .~ Normal.(mu + b + a, 1)
    end))
    bu, bh = used() | (; y = Y), hand_used() | (; y = Y)
    u = [0.1, -0.2, 0.4, 0.3]
    @test _query(build_kernel(bu).spec, bu, :posterior, u) ==
        _query(build_kernel(bh).spec, bh, :posterior, u)
    # A fresh indexed `~` and a fresh slice declaration append the same way.
    for decl in (:(b[1:2] ~ MvNormal([0.0, 0.0], [1.0 0.0; 0.0 1.0])),
                 :(eachrow(B[1:2, 1:2]) .~ MvNormal(zeros(2), [1.0 0.0; 0.0 1.0])))
        @test Base.merge(base, decl).ast.args[end] == decl
    end
    # The new scan declares a carried array used by the replacement.
    scanned = Base.merge(base, quote
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:3
                h[t] ~ Normal(0.5 * h[t - 1], 1)
            end
        end
        y .~ Normal.(mu .+ h[3], 1)
    end)
    hand_scanned = @rkppl begin
        mu ~ Normal(0, 1)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:3
                h[t] ~ Normal(0.5 * h[t - 1], 1)
            end
        end
        y .~ Normal.(mu .+ h[3], 1)
    end
    @test _plans_equal(_lower_y(scanned), _lower_y(hand_scanned))
    bs, bhs = scanned() | (; y = Y), hand_scanned() | (; y = Y)
    @test _query(build_kernel(bs).spec, bs, :posterior, u) ==
        _query(build_kernel(bhs).spec, bhs, :posterior, u)
    # A top-level `@plate` appends too.
    plated = Base.merge(base, quote
        @plate for i in eachindex(y)
            e[i] ~ Normal(0, 1)
        end
    end)
    @test plated.ast.args[end].args[1] === Symbol("@plate")
    @test _plans_equal(_lower_y(plated), _lower_y(@rkppl begin
        mu ~ Normal(0, 1)
        y .~ Normal.(mu, 1)
        @plate for i in eachindex(y)
            e[i] ~ Normal(0, 1)
        end
    end))
    # The base is unchanged.
    @test base.ast == before
    # refused: an indexed assignment writes an element of an undeclared name (merge docstring; single assignment, §9).
    @test_throws SurfaceLoweringError Base.merge(base, :(c[1] = 2))
    # refused: an appended block rebinding a base name fails at lowering, as hand-written (single assignment, §9).
    clash = Base.merge(base, :(@scan begin
        mu[1] ~ Normal(0, 1)
        for t in 2:3
            mu[t] ~ Normal(mu[t - 1], 1)
        end
    end))
    @test_throws SurfaceLoweringError _lower_y(clash)
end

# Replacing a plate's output rebuilds every plate of the program, those the
# same edit added included. An added plate is still placed above its first read
# (todo 1tt2hog). The programs are compared without their line numbers, which a
# plan quotes in its refusals.
_merge_no_lines(x) = x isa Expr ? Expr(x.head, Any[_merge_no_lines(a)
    for a in x.args if !(a isa LineNumberNode)]...) : x
_merge_same_program(a, b) = _merge_no_lines(a.ast) == _merge_no_lines(b.ast)
@testset "merge places a new plate above a replaced plate output that reads it" begin
    base = @rkppl begin
        s ~ Exponential(1)
        @plate for j in 1:3
            c[j] ~ Normal(0, s)
        end
        @plate for i in eachindex(y)
            y[i] ~ Normal(c[g[i]], 1)
        end
    end
    before = deepcopy(base.ast)
    _lower_g(m) = lower_rkppl(m.ast, (:y, :g); mod = @__MODULE__, conditioned = (:y,))
    hand = @rkppl begin
        s ~ Exponential(1)
        @plate for j in 1:3
            w[j] = s * j
        end
        c[1:3] .~ Normal.(0, w)
        @plate for i in eachindex(y)
            y[i] ~ Normal(c[g[i]], 1)
        end
    end
    # The replacement is a plain statement, or a plate.
    plain = Base.merge(base, quote
        @plate for j in 1:3
            w[j] = s * j
        end
        c[1:3] .~ Normal.(0, w)
    end)
    @test _merge_same_program(plain, hand)
    plated = Base.merge(base, quote
        @plate for j in 1:3
            w[j] = s * j
        end
        @plate for j in 1:3
            c[j] ~ Normal(0, w[j])
        end
    end)
    @test _merge_same_program(plated, @rkppl begin
        s ~ Exponential(1)
        @plate for j in 1:3
            w[j] = s * j
        end
        @plate for j in 1:3
            c[j] ~ Normal(0, w[j])
        end
        @plate for i in eachindex(y)
            y[i] ~ Normal(c[g[i]], 1)
        end
    end)
    # A later statement of the edit may replace one output of the added plate.
    partly = Base.merge(base, quote
        @plate for j in 1:3
            w[j] = s * j
            c[j] ~ Normal(0, 5)
        end
        c[1:3] .~ Normal.(0, w)
    end)
    @test _merge_same_program(partly, hand)
    # refused: the edit reads `w` above the plate that defines it (decision 1c6l3c5).
    backward = Base.merge(base, quote
        @plate for j in 1:3
            v[j] = 2 * w[j]
        end
        w[1:3] .~ Normal.(0, 1)
        c[1:3] .~ Normal.(v, 1)
    end)
    @test_throws "reads `w` before" _lower_g(backward)
    @test base.ast == before
    G, Y = [1, 2, 3, 3], [0.3, -0.8, 1.1, 0.2]
    u = [0.1, -0.2, 0.4, 0.3]
    s = exp(u[1])
    bound = plated(; g = G) | (; y = Y)
    @test _query(build_kernel(bound).spec, bound, :posterior, u) ≈
        logpdf(Exponential(1), s) + u[1] + sum(logpdf.(Normal.(0, s .* (1:3)), u[2:4])) +
        sum(logpdf.(Normal.(u[2:4][G], 1), Y))
end

# An added observation of data may read a value defined by an earlier base
# statement that itself passed that data name (e.g. a submodel call reading `w`,
# followed by `w .~ Normal.(v.gw, 1.0)`). `_place_merge_inputs!` must keep the
# added statement after the statements whose names it reads, instead of moving
# it above its own prerequisite (snag `merge-moves-a-da-85237b8f`).
@rkppl merge_obs_call(n, w) = begin
    z[1:n] .~ Normal.(0, 1)
    gw = 2.0 .* z
    return z
end

@testset "merge keeps an added data observation after the definitions it reads" begin
    base = @rkppl begin
        v ~ merge_obs_call(n, w)
    end
    hand = @rkppl begin
        v ~ merge_obs_call(n, w)
        w .~ Normal.(v.gw, 1.0)
    end
    before = deepcopy(base.ast)
    merged = Base.merge(base, quote
        w .~ Normal.(v.gw, 1.0)
    end)
    @test base.ast == before
    @test _merge_same_program(merged, hand)
    for n in (0, 3, 5)
        W = [0.1 * k for k in 1:n]
        pm = merged(; n) | (; w = W)
        ph = hand(; n) | (; w = W)
        @test _plans_equal(lower_rkppl(merged, (; n, w = W); conditioned = (:w,)),
            lower_rkppl(hand, (; n, w = W); conditioned = (:w,)))
        bm, bh = build_kernel(pm), build_kernel(ph)
        @test coordinate_names(bm.layout) == coordinate_names(bh.layout)
        u = [0.2 * cos(k) for k in 1:n]
        @test _query(bm.spec, pm, :posterior, u) == _query(bh.spec, ph, :posterior, u)
        @test _query(bm.spec, pm, :posterior, u) ≈
            sum(logpdf.(Normal(0, 1), u)) + sum(logpdf.(Normal.(2.0 .* u, 1.0), W))
        n > 0 && @test _check_gradient(bm.spec, pm, u) ≈ _check_gradient(bh.spec, ph, u)
    end

    # Combined scoped + model-scope overlay: re-spell a call's local while
    # appending an observation of the data argument the call passes.
    scoped_overlay = quote
        v.r[1:n] .~ Normal.(0, 1)
        v.z = 0.5 .* v.r
        w .~ Normal.(v.gw, 1.0)
    end
    scoped_merged = Base.merge(base, scoped_overlay)
    scoped_hand = Base.merge(hand, quote
        v.r[1:n] .~ Normal.(0, 1)
        v.z = 0.5 .* v.r
    end)
    W = [0.1, -0.2, 0.4]
    ps, psh = scoped_merged(; n = 3) | (; w = W), scoped_hand(; n = 3) | (; w = W)
    bs, bsh = build_kernel(ps), build_kernel(psh)
    @test coordinate_names(bs.layout) == coordinate_names(bsh.layout) ==
        Symbol.(["v.r.1", "v.r.2", "v.r.3"])
    u3 = [0.3, -0.1, 0.5]
    @test _query(bs.spec, ps, :posterior, u3) == _query(bsh.spec, psh, :posterior, u3)
    @test _check_gradient(bs.spec, ps, u3) ≈ _check_gradient(bsh.spec, psh, u3)

    # Indirect dependency chain through an intermediate base definition.
    base_ind = @rkppl begin
        v ~ merge_obs_call(n, w)
        mu = v.gw .+ 1.0
    end
    hand_ind = @rkppl begin
        v ~ merge_obs_call(n, w)
        mu = v.gw .+ 1.0
        w .~ Normal.(mu, 1.0)
    end
    merged_ind = Base.merge(base_ind, :(w .~ Normal.(mu, 1.0)))
    @test _merge_same_program(merged_ind, hand_ind)
    p_ind, p_hind = merged_ind(; n = 3) | (; w = W), hand_ind(; n = 3) | (; w = W)
    b_ind, b_hind = build_kernel(p_ind), build_kernel(p_hind)
    @test _query(b_ind.spec, p_ind, :posterior, u3) == _query(b_hind.spec, p_hind, :posterior, u3)

    # Non-cycle: base reads data `w` early, defines an unrelated latent `mu`
    # later, and the edit observes `w` using `mu` and `z`.
    base_nc = @rkppl begin
        n = length(w)
        mu ~ Normal(0, 1)
        z[1:n] .~ Normal.(0, 1)
    end
    hand_nc = @rkppl begin
        n = length(w)
        mu ~ Normal(0, 1)
        z[1:n] .~ Normal.(0, 1)
        w .~ Normal.(mu .+ z, 1.0)
    end
    merged_nc = Base.merge(base_nc, :(w .~ Normal.(mu .+ z, 1.0)))
    @test _merge_same_program(merged_nc, hand_nc)
    p_nc, p_hnc = merged_nc() | (; w = W), hand_nc() | (; w = W)
    b_nc, b_hnc = build_kernel(p_nc), build_kernel(p_hnc)
    u4 = [0.2, 0.3, -0.1, 0.5]
    @test _query(b_nc.spec, p_nc, :posterior, u4) == _query(b_hnc.spec, p_hnc, :posterior, u4)

    # Added `@plate` and `@scan` observations of data stay after their prerequisites.
    base_plate = @rkppl begin
        @plate for i in eachindex(w)
            mu[i] ~ Normal(0, 1)
        end
    end
    hand_plate = @rkppl begin
        @plate for i in eachindex(w)
            mu[i] ~ Normal(0, 1)
        end
        @plate for i in eachindex(w)
            w[i] ~ Normal(mu[i], 1.0)
        end
    end
    merged_plate = Base.merge(base_plate, quote
        @plate for i in eachindex(w)
            w[i] ~ Normal(mu[i], 1.0)
        end
    end)
    @test _merge_same_program(merged_plate, hand_plate)
    bp, bhp = build_kernel(merged_plate() | (; w = W)), build_kernel(hand_plate() | (; w = W))
    @test _query(bp.spec, merged_plate() | (; w = W), :posterior, u3) ==
        _query(bhp.spec, hand_plate() | (; w = W), :posterior, u3)

    base_scan = @rkppl begin
        T = length(w)
        mu ~ Normal(0, 1)
    end
    hand_scan = @rkppl begin
        T = length(w)
        mu ~ Normal(0, 1)
        @scan begin
            w[1] ~ Normal(mu, 1.0)
            for t in 2:T
                w[t] ~ Normal(0.5 * w[t - 1] + mu, 1.0)
            end
        end
    end
    merged_scan = Base.merge(base_scan, quote
        @scan begin
            w[1] ~ Normal(mu, 1.0)
            for t in 2:T
                w[t] ~ Normal(0.5 * w[t - 1] + mu, 1.0)
            end
        end
    end)
    @test _merge_same_program(merged_scan, hand_scan)
    bsc, bhsc = build_kernel(merged_scan() | (; w = W)), build_kernel(hand_scan() | (; w = W))
    @test _query(bsc.spec, merged_scan() | (; w = W), :posterior, [0.2]) ==
        _query(bhsc.spec, hand_scan() | (; w = W), :posterior, [0.2])

    # Mixed edit: a new input moves above the call while the data observation stays below it.
    mixed = Base.merge(base, quote
        n = 3
        w .~ Normal.(v.gw, 1.0)
    end)
    hand_mixed = @rkppl begin
        n = 3
        v ~ merge_obs_call(n, w)
        w .~ Normal.(v.gw, 1.0)
    end
    @test _merge_same_program(mixed, hand_mixed)

    # Transitive added chain ending in a data observation stays below the call it reads.
    chained = Base.merge(base, quote
        mu = v.gw .+ 0.5
        w .~ Normal.(mu, 1.0)
    end)
    hand_chained = @rkppl begin
        v ~ merge_obs_call(n, w)
        mu = v.gw .+ 0.5
        w .~ Normal.(mu, 1.0)
    end
    @test _merge_same_program(chained, hand_chained)

    # Pre-conditioned data name stays appended even without base reads on the RHS.
    base_cond = @rkppl begin
        s = length(w)
        a ~ Normal(0, s)
    end
    merged_cond = Base.merge(base_cond | (; w = W), :(w .~ Normal.(0, 1.0)))
    @test _merge_same_program(merged_cond, @rkppl begin
        s = length(w)
        a ~ Normal(0, s)
        w .~ Normal.(0, 1.0)
    end)

    # A fixed observation of data after an earlier read of that data does not
    # block placing a new declaration that reads it above its consumer.
    base_prior_obs = @rkppl begin
        mu = a .+ b .* x
        x .~ Normal.(0, 1.0)
        y .~ Normal.(mu, 1.0)
    end
    merged_prior_obs = Base.merge(base_prior_obs, :(b ~ Normal(0, length(x))))
    @test _merge_same_program(merged_prior_obs, @rkppl begin
        b ~ Normal(0, length(x))
        mu = a .+ b .* x
        x .~ Normal.(0, 1.0)
        y .~ Normal.(mu, 1.0)
    end)
    bpo = build_kernel(merged_prior_obs(; a = 0.0) | (; x = [1.0, 2.0], y = [0.5, 1.5]))
    @test collect(coordinate_names(bpo.layout)) == [:b]

    # Negative control: when the LHS is NOT data, a true cycle is still refused
    # by definition-before-use (decision 1c6l3c5).
    base_cycle = @rkppl begin
        a = b + 1
        c ~ Normal(0, 1)
    end
    merged_cycle = Base.merge(base_cycle, :(b ~ Normal(c, 1)))
    @test_throws "reads `b` before" lower_rkppl(merged_cycle, (;))
    # Conditioned on `b`, the same merged model is valid.
    @test collect(coordinate_names(build_kernel(merged_cycle() | (; b = 2.0)).layout)) == [:c]
end

# A model text states a law (`c[levels(g)] .~ Normal.(0, sg)`), and an overlay
# passed to `merge` re-spells it non-centred without editing that text: the
# overlay's definition of `c` takes the declaration's place and its fresh
# innovation array precedes it (decisions `1uqqq2o` and `1c6l3c5`). The result is the
# hand-written non-centred model. Its density is the centred model's at the
# mapped point plus the log-Jacobian of the map, one `log(scale)` per element.
# `scale` reads that scale off a constrained draw.
function _merge_respelled_checks(centred, overlay, hand, name::Symbol, scale, g, y)
    lower(m) = lower_rkppl(m.ast, (:y, :g); mod = @__MODULE__, conditioned = (:y,))
    value(q, u) = Base.invokelatest(q, u)
    before = deepcopy(centred.ast)
    respelled = Base.merge(centred, overlay)
    @test _plans_equal(lower(respelled), lower(hand))
    @test centred.ast == before
    pc, pn = centred(; g) | (; y), respelled(; g) | (; y)
    bc, bn = build_kernel(pc), build_kernel(pn)
    # The centred model samples the declared array. The re-spelled model
    # samples the innovations `z`, and the array is a value read by name.
    template = constrain(bc.layout, zeros(bc.layout.total))
    @test haskey(template, name)
    un = collect(range(-0.4, 0.5; length = bn.layout.total))
    drawn = constrain(bn.layout, un)
    @test haskey(drawn, :z) && !haskey(drawn, name)
    mapped = value(prepare_query(bn, pn, (name,)), un)
    @test length(mapped) == length(drawn.z) == length(template[name])
    shared = (; (k => drawn[k] for k in keys(drawn) if k !== :z && haskey(template, k))...)
    uc = unconstrain(bc.layout, merge(template, shared,
        NamedTuple{(name,)}((collect(Float64, mapped),))))
    @test value(prepare_query(bn, pn, :likelihood), un) ≈
        value(prepare_query(bc, pc, :likelihood), uc)
    @test value(prepare_query(bn, pn, :sampler), un) ≈
        value(prepare_query(bc, pc, :sampler), uc) + length(mapped) * log(scale(drawn))
end

@testset "merge re-spells a centred declaration as non-centred" begin
    g = ["a", "b", "b", "c", "a", "c", "b"]
    y = [0.3, -0.8, 1.1, 0.2, -0.4, 0.9, 0.5]
    @testset "a real-valued effect per level" begin
        centred = @rkppl begin
            a ~ Normal(0, 5)
            sg ~ HalfNormal(1)
            c[levels(g)] .~ Normal.(0, sg)
            sigma ~ Exponential(1)
            mu = a .+ c[g]
            y .~ Normal.(mu, sigma)
        end
        overlay = quote
            z[levels(g)] .~ Normal.(0, 1)
            c = sg .* z
        end
        hand = @rkppl begin
            a ~ Normal(0, 5)
            sg ~ HalfNormal(1)
            sigma ~ Exponential(1)
            z[levels(g)] .~ Normal.(0, 1)
            c = sg .* z
            mu = a .+ c[g]
            y .~ Normal.(mu, sigma)
        end
        _merge_respelled_checks(centred, overlay, hand, :c, d -> d.sg, g, y)
    end
    @testset "a location and a scale" begin
        centred = @rkppl begin
            mu_alpha ~ Normal(0, 10)
            sigma_alpha ~ Exponential(1)
            s ~ Exponential(1)
            c[levels(g)] .~ Normal.(mu_alpha, sigma_alpha)
            mu = c[g]
            y .~ Normal.(mu, s)
        end
        overlay = quote
            z[levels(g)] .~ Normal.(0, 1)
            c = mu_alpha .+ sigma_alpha .* z
        end
        hand = @rkppl begin
            mu_alpha ~ Normal(0, 10)
            sigma_alpha ~ Exponential(1)
            s ~ Exponential(1)
            z[levels(g)] .~ Normal.(0, 1)
            c = mu_alpha .+ sigma_alpha .* z
            mu = c[g]
            y .~ Normal.(mu, s)
        end
        _merge_respelled_checks(centred, overlay, hand, :c, d -> d.sigma_alpha, g, y)
    end
    # A positive effect, which adaptive centring does not take: its support
    # transform is not the identity.
    @testset "a positive effect per level" begin
        centred = @rkppl begin
            m ~ Normal(0, 1)
            t ~ Exponential(1)
            s ~ Exponential(1)
            r[levels(g)] .~ LogNormal.(m, t)
            mu = r[g]
            y .~ Normal.(mu, s)
        end
        overlay = quote
            z[levels(g)] .~ Normal.(0, 1)
            r = exp.(m .+ t .* z)
        end
        hand = @rkppl begin
            m ~ Normal(0, 1)
            t ~ Exponential(1)
            s ~ Exponential(1)
            z[levels(g)] .~ Normal.(0, 1)
            r = exp.(m .+ t .* z)
            mu = r[g]
            y .~ Normal.(mu, s)
        end
        _merge_respelled_checks(centred, overlay, hand, :r, d -> d.t, g, y)
    end
end

# The law may sit inside a submodel. A scoped statement whose path names no
# local of its call declares one there, as a fresh name does at model scope,
# so one overlay on the calling model re-spells the law (snag
# `rkppl-scoped-mer-ad54cf14`). The statement joins the call's body where
# `merge(submodel, …)` places it, and it is written in the calling program's
# names: the call's locals as `e.z`, its arguments as the expressions passed.
# Each law below has a hand-written non-centred twin, whose body holds the
# statements in the order the overlay leaves them.
@rkppl merge_scoped_effects(g) = begin
    tau[1:1] .~ LogNormal.(0, 1)
    b[1:length(levels(g)), 1:1] .~ Normal.(0, tau[1])
    return b
end

@rkppl merge_scoped_effects_noncentred(g) = begin
    tau[1:1] .~ LogNormal.(0, 1)
    z[1:length(levels(g)), 1:1] .~ Normal.(0, 1)
    b = z .* tau[1]
    return b
end

const merge_scoped_effects_variant = Base.merge(merge_scoped_effects, quote
    z[1:length(levels(g)), 1:1] .~ Normal.(0, 1)
    b = z .* tau[1]
end)

# `mu_x`, `sigma_x` and `missing_rows` are names of the calling program.
@rkppl merge_scoped_missing(rows) = begin
    filled[axes(rows, 1)] .~ Normal.(mu_x[missing_rows], sigma_x)
    return filled
end

@rkppl merge_scoped_missing_noncentred(rows) = begin
    centre = mu_x[missing_rows]
    z[axes(rows, 1)] .~ Normal.(0, 1)
    filled = centre .+ sigma_x .* z
    return filled
end

@rkppl merge_scoped_scale() = begin
    t ~ LogNormal(0, 1)
    t
end

@rkppl merge_scoped_scale_noncentred() = begin
    w ~ Normal(0, 1)
    t = exp(w)
    t
end

@rkppl merge_scoped_nested() = begin
    s ~ merge_scoped_scale()
    s
end

@rkppl merge_scoped_nested_noncentred() = begin
    s ~ merge_scoped_scale_noncentred()
    s
end

# A variant's relative path reaches the nested call the same way.
const merge_scoped_nested_variant = Base.merge(merge_scoped_nested, quote
    s.w ~ Normal(0, 1)
    s.t = exp(s.w)
end)

# A plate cell's unnamed values are named by `_kernel_gensym`, whose names
# carry the fingerprint of their model's source, so two models that lower to
# the same plan name them differently: a selected argument
# (`_rkppl_selected`), a private cell local's column (`_rkppl_local`, RKPPL
# 0.1.329, 40918c062) and an observed data-only local's column
# (`_rkppl_selected_local`, 0.1.370, d0498fbf3). Plans compare after
# numbering those names in order of appearance, each keeping its kind.
function _selected_names!(found, x)
    if x isa Symbol
        for m in eachmatch(r"##_rkppl_(?:selected|local|selected_local)#\d+", String(x))
            Symbol(m.match) in found || push!(found, Symbol(m.match))
        end
    elseif x isa Expr
        foreach(a -> _selected_names!(found, a), x.args)
    elseif x isa QuoteNode
        _selected_names!(found, x.value)
    elseif x isa NamedTuple || x isa Tuple || (x isa AbstractArray && !(x isa AbstractRange))
        foreach(v -> _selected_names!(found, v), x)
    elseif x isa AbstractDict
        foreach(kv -> (_selected_names!(found, kv[1]); _selected_names!(found, kv[2])), x)
    elseif parentmodule(typeof(x)) === ReactiveKernelsPPL &&
            isstructtype(typeof(x)) && fieldcount(typeof(x)) > 0
        foreach(f -> _selected_names!(found, getfield(x, f)), fieldnames(typeof(x)))
    end
    return found
end
_selected_canon(plan) = _test_scope_alpha(plan, Dict(
    s => Symbol(replace(String(s), r"^##_rkppl_(\w+)#\d+$" => s"##\1#"), k)
    for (k, s) in enumerate(_selected_names!(Symbol[], plan))))
_merge_plans_equal(a, b) = _plans_equal(_selected_canon(a), _selected_canon(b))

# The overlaid model has the plan, the coordinates and the density of each
# twin, and the law it was derived from is unchanged.
function _merge_scoped_checks(law, overlay, twins, data, observed)
    lower(m) = lower_rkppl(m, data; conditioned = observed)
    observations = NamedTuple{observed}(data)
    bound(m) = m(; Base.structdiff(data, observations)...) | observations
    before = deepcopy(law.ast)
    merged = Base.merge(law, overlay)
    @test law.ast == before && isempty(law.rewrites)
    pm = bound(merged)
    bm = build_kernel(pm)
    u = [0.3 * sin(k) for k in 1:bm.layout.total]
    value(built, plan) = Base.invokelatest(prepare_query(built, plan, :sampler), u)
    for twin in twins
        @test _merge_plans_equal(lower(merged), lower(twin))
        pt = bound(twin)
        bt = build_kernel(pt)
        @test coordinate_names(bt.layout) == coordinate_names(bm.layout)
        @test value(bm, pm) == value(bt, pt)
    end
    coordinates(m) = collect(coordinate_names(build_kernel(bound(m)).layout))
    return (; merged, names = collect(coordinate_names(bm.layout)),
        centred = coordinates(law), lower, coordinates)
end

@testset "merge places a fresh local in a call's scope" begin
    @testset "an effect per level, declared in a submodel" begin
        model(effects) = RKPPLModel(quote
            a ~ Normal(0, 5)
            e ~ $effects(grp)
            sigma ~ Exponential(1)
            mu = a .+ e[level, 1]
            y .~ Normal.(mu, sigma)
        end, @__MODULE__)
        law = model(:merge_scoped_effects)
        twins = model.((:merge_scoped_effects_noncentred, :merge_scoped_effects_variant))
        data = (; grp = ["a", "b", "b", "c", "a", "c", "b"], level = [1, 2, 2, 3, 1, 3, 2],
            y = [0.3, -0.8, 1.1, 0.2, -0.4, 0.9, 0.5])
        got = _merge_scoped_checks(law, quote
            e.z[1:length(levels(grp)), 1:1] .~ Normal.(0, 1)
            e.b = e.z .* e.tau[1]
        end, twins, data, (:y,))
        # The law samples `e.b`; the overlaid model samples the innovations.
        @test Symbol("e.b.1.1") in got.centred && Symbol("e.z.1.1") ∉ got.centred
        @test Symbol("e.z.1.1") in got.names && Symbol("e.b.1.1") ∉ got.names
        # Decision 1c6l3c5. A scoped edit must also declare z first.
        backward = Base.merge(law, quote
            e.b = e.z .* e.tau[1]
            e.z[1:length(levels(grp)), 1:1] .~ Normal.(0, 1)
        end)
        @test_throws "reads `e.z` before" got.lower(backward)
        # refused: a path's scope must name a call of the model (rkppl-use §12, scoped targets use author paths).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(nosuch.z ~ Normal(0, 1))))
        # refused: an indexed assignment writes an element and never declares a name (merge docstring; single assignment, §9).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(e.c[1] = 2)))
        # refused: an argument is the call's input and no local of it, as in a body that binds one (rkppl-use §12).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(e.g = 1.0)))
        # refused: a pin removes a statement, so it must name one (merge docstring).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, (; var"e.absent" = 1.0)))
    end
    @testset "a definition and a draw beside names of the calling program" begin
        model(covariate) = RKPPLModel(quote
            m ~ Normal(0, 1)
            sigma_x ~ Exponential(1)
            mu_x = m .+ offset
            x ~ $covariate(missing_rows)
            sigma ~ Exponential(1)
            y .~ Normal.(x, sigma)
        end, @__MODULE__)
        law = model(:merge_scoped_missing)
        twins = (model(:merge_scoped_missing_noncentred),)
        data = (; offset = [0.1, -0.3, 0.2, 0.0, 0.4, -0.2], missing_rows = [2, 5, 6],
            y = [0.3, -0.8, 1.1])
        got = _merge_scoped_checks(law, quote
            x.centre = mu_x[missing_rows]
            x.z[axes(missing_rows, 1)] .~ Normal.(0, 1)
            x.filled = x.centre .+ sigma_x .* x.z
        end, twins, data, (:y,))
        @test Symbol("x.z.1") in got.names && Symbol("x.filled.1") ∉ got.names
    end
    @testset "a nested call's local" begin
        model(nested) = RKPPLModel(quote
            scale ~ $nested()
            y .~ Normal.(0, scale)
        end, @__MODULE__)
        law = model(:merge_scoped_nested)
        twins = model.((:merge_scoped_nested_noncentred, :merge_scoped_nested_variant))
        got = _merge_scoped_checks(law, quote
            scale.s.w ~ Normal(0, 1)
            scale.s.t = exp(scale.s.w)
        end, twins, (; y = [0.2, -0.1, 0.4]), (:y,))
        @test got.names == [Symbol("scale.s.w")]
    end
end

# A call made in a plate cell is reached by the same overlay, written as the
# cell reads the call: its locals as `v[i].z`, its arguments as the cell passes
# them (`n[i]`). The index name binds the cell index. The overlaid plate
# equals the plate whose cell calls the hand-written non-centred law, or the
# variant `merge(law, …)` (snag `rkppl-scoped-mer-92c31bf9`). The new local
# has to precede its reader in all three (decision `1c6l3c5`).
@rkppl merge_cell_levels(n) = begin
    tau ~ Exponential(1)
    b[1:n] .~ Normal.(0, tau)
    return sum(b)
end

@rkppl merge_cell_levels_noncentred(n) = begin
    tau ~ Exponential(1)
    z[1:n] .~ Normal.(0, 1)
    b = z .* tau
    return sum(b)
end

const merge_cell_levels_variant = Base.merge(merge_cell_levels, quote
    z[1:n] .~ Normal.(0, 1)
    b = z .* tau
end)

# A variant that pins a nested call's local, called per cell, and the
# definition it equals.
const merge_cell_pinned_nested = Base.merge(merge_scoped_nested, (; var"s.t" = 0.7))
const merge_cell_defined_nested = Base.merge(merge_scoped_nested, :(s.t = 0.7))

_merge_cell_model(call) = RKPPLModel(Expr(:block,
    Expr(:macrocall, Symbol("@plate"), LineNumberNode(1), :(for i in eachindex(y)
        v[i] ~ $call
        y[i] ~ Normal(v[i], 1)
    end))), @__MODULE__)

@testset "merge reaches a call made in a plate cell" begin
    data = (; n = [2, 3], y = [0.4, -0.2])
    @testset "an effect per level, declared in a per-cell submodel" begin
        model(law) = _merge_cell_model(:($law(n[i])))
        law = model(:merge_cell_levels)
        twins = model.((:merge_cell_levels_noncentred, :merge_cell_levels_variant))
        got = _merge_scoped_checks(law, quote
            v[i].z[1:n[i]] .~ Normal.(0, 1)
            v[i].b = v[i].z .* v[i].tau
        end, twins, data, (:y,))
        @test got.names == Symbol.(["v.tau.1", "v.tau.2", "v.z.1.1", "v.z.1.2",
            "v.z.2.1", "v.z.2.2", "v.z.2.3"])
        @test Symbol("v.b.1.1") in got.centred
        # Any index name binds the cell index.
        renamed = Base.merge(law, quote
            v[j].z[1:n[j]] .~ Normal.(0, 1)
            v[j].b = v[j].z .* v[j].tau
        end)
        @test _merge_plans_equal(got.lower(renamed), got.lower(got.merged))
        # refused: a per-cell call's local is read as the cell reads it, `v[i].z` (rkppl-use §12, per-cell calls); the column path names no declaration.
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(v.b = v.z .* v.tau)))
        # refused: an index other than the cell's reads the plate's loop variable `i` as something else (the index binds the cell index, rkppl-use §12).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(v[j].b = v[j].tau .* i)))
        # refused: an argument is the call's input and no local of it, as in a body that binds one (rkppl-use §12).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(v[i].n = 2)))
        # refused: an indexed assignment writes an element and never declares a name (merge docstring; single assignment, §9).
        @test_throws SurfaceLoweringError got.lower(Base.merge(law, :(v[i].c[1] = 2.0)))
        # refused: a pin of a per-cell call's local is its column, one entry per cell (decision 1dmzw88); a number is no column.
        @test_throws "merge(model, :(v[i].tau = value))" got.lower(Base.merge(law, (; var"v.tau" = 0.3)))
        # The definition that refusal names replaces the declaration in every cell.
        @test got.coordinates(Base.merge(law, :(v[i].tau = 0.3))) ==
            Symbol.(["v.b.1.1", "v.b.1.2", "v.b.2.1", "v.b.2.2", "v.b.2.3"])
    end
    @testset "a nested call's local, and a variant's relative edit" begin
        model(nested) = _merge_cell_model(:($nested()))
        law = model(:merge_scoped_nested)
        twins = model.((:merge_scoped_nested_noncentred, :merge_scoped_nested_variant))
        got = _merge_scoped_checks(law, quote
            v[i].s.w ~ Normal(0, 1)
            v[i].s.t = exp(v[i].s.w)
        end, twins, (; y = data.y), (:y,))
        @test got.names == Symbol.(["v.s.w.1", "v.s.w.2"])
        # A variant's pin of a nested local is the value of each call, so it
        # leaves no parameter in any cell, as the definition does.
        @test got.centred == Symbol.(["v.s.t.1", "v.s.t.2"])
        @test isempty(got.coordinates(model(:merge_cell_pinned_nested)))
        @test isempty(got.coordinates(model(:merge_cell_defined_nested)))
    end
end

# A pin of a per-cell call's local written for the model gives the local's
# column `v.tau`, one entry per cell, as draws hold it; each entry replaces
# that cell's declaration whole (decision `1dmzw88`). A variant's pin is the
# value of each of its calls, the same in every cell (rkppl-use §12,
# variants). Each equals the plate whose cells receive the value as an
# argument, and an independent density.
@rkppl merge_cell_levels_given(n, tau) = begin
    b[1:n] .~ Normal.(0, tau)
    return sum(b)
end
@rkppl merge_cell_shifted(n) = begin
    tau ~ Exponential(1)
    b[1:n] .~ Normal.(0, tau)
    return tau + sum(b)
end
@rkppl merge_cell_shifted_given(b) = begin
    tau ~ Exponential(1)
    return tau + sum(b)
end
@rkppl merge_cell_scale_given(t) = begin
    return t
end
const merge_cell_levels_pinned = Base.merge(merge_cell_levels, (; tau = 0.3))

# Coordinates, sampler density and ordinary reverse gradient of each model,
# bound to its own inputs and observed at `y`.
function _merge_cell_pin_values(models_and_inputs, y)
    map(models_and_inputs) do (m, inputs)
        plan = m(; inputs...) | (; y)
        built = build_kernel(plan)
        u = [0.3 * sin(k) for k in 1:built.layout.total]
        (; names = collect(coordinate_names(built.layout)),
            density = _query(built.spec, plan, :posterior, u),
            gradient = isempty(u) ? u : _check_gradient(built.spec, plan, u),
            u, plan, built)
    end
end

@testset "merge pins a local of a call made in a plate cell" begin
    n, y = [2, 3], [0.4, -0.2]
    law = _merge_cell_model(:(merge_cell_levels(n[i])))
    before = deepcopy(law.ast)
    @testset "a scale per cell, one entry per cell" begin
        taus = [0.3, 0.5]
        got = _merge_cell_pin_values((
            (Base.merge(law, (; var"v.tau" = taus)), (; n)),
            (law, (; n, var"v.tau" = taus)),
            (Base.merge(law, :(v[i].tau = taus[i])), (; n, taus)),
            (_merge_cell_model(:(merge_cell_levels_given(n[i], taus[i]))), (; n, taus))), y)
        for other in got[2:end]
            @test other.names == got[1].names
            @test other.density ≈ got[1].density
            @test other.gradient ≈ got[1].gradient
        end
        @test got[1].names == Symbol.(["v.b.1.1", "v.b.1.2", "v.b.2.1", "v.b.2.2", "v.b.2.3"])
        cells = (view(got[1].u, 1:2), view(got[1].u, 3:5))
        @test got[1].density ≈ sum(sum(logpdf.(Normal(0, taus[k]), cells[k])) +
            logpdf(Normal(sum(cells[k]), 1), y[k]) for k in 1:2)
        @test got[1].gradient ≈ vcat([y[k] - sum(cells[k]) .- cells[k] ./ taus[k]^2
            for k in 1:2]...)
        # The pinned column is the local `v.tau`, read as the cell reads it.
        @test _query(got[1].built.spec, got[1].plan, Symbol("v.tau"), got[1].u) == taus
    end
    @testset "a ragged local, one array per cell" begin
        bs = [[0.1, -0.2], [0.3, 0.0, 0.5]]
        # Pinning b removes the only use of tau in the original law. Activity
        # analysis therefore excludes tau from the posterior as well.
        inactive = only(_merge_cell_pin_values(((Base.merge(law, (; var"v.b" = bs)), (; n)),), y))
        @test isempty(inactive.names)
        @test inactive.density ≈ sum(logpdf.(Normal.(sum.(bs), 1), y))
        # Here tau still affects the likelihood through the return value.
        shifted = _merge_cell_model(:(merge_cell_shifted(n[i])))
        got = _merge_cell_pin_values((
            (Base.merge(shifted, (; var"v.b" = bs)), (; n)),
            (_merge_cell_model(:(merge_cell_shifted_given(bs[i]))), (; bs,))), y)
        @test got[2].names == got[1].names == Symbol.(["v.tau.1", "v.tau.2"])
        @test got[2].density ≈ got[1].density
        @test got[2].gradient ≈ got[1].gradient
        u = got[1].u
        @test got[1].density ≈ sum(logpdf(Exponential(1), exp(u[k])) + u[k] +
            logpdf(Normal(exp(u[k]) + sum(bs[k]), 1), y[k]) for k in 1:2)
    end
    @testset "no cells" begin
        got = _merge_cell_pin_values((
            (Base.merge(law, (; var"v.tau" = Float64[])), (; n = Int[])),
            (_merge_cell_model(:(merge_cell_levels_given(n[i], taus[i]))),
                (; n = Int[], taus = Float64[]))), Float64[])
        @test isempty(got[1].names) && isempty(got[2].names)
        @test got[1].density == got[2].density == 0
    end
    @testset "the cell count stays data" begin
        # Two and five cells lower to the same program text.
        text(k) = (plan = Base.merge(law, (; var"v.tau" = fill(0.4, k)))(;
            n = fill(2, k)) | (; y = zeros(k)); string(kernel_expr(plan, build_kernel(plan).layout)))
        @test text(2) == text(5)
    end
    @testset "a nested call's local" begin
        nested = _merge_cell_model(:(merge_scoped_nested()))
        ts = [0.7, 0.9]
        got = _merge_cell_pin_values((
            (Base.merge(nested, (; var"v.s.t" = ts)), (;)),
            (Base.merge(nested, :(v[i].s.t = ts[i])), (; ts)),
            (_merge_cell_model(:(merge_cell_scale_given(ts[i]))), (; ts))), y)
        @test all(g -> isempty(g.names), got)
        @test got[1].density ≈ got[2].density ≈ got[3].density ≈
            sum(logpdf.(Normal.(ts, 1), y))
        # The model's column wins over a variant's pin of the same local.
        pinned = _merge_cell_model(:(merge_cell_pinned_nested()))
        both = _merge_cell_pin_values(((Base.merge(pinned, (; var"v.s.t" = ts)), (;)),), y)
        @test only(both).density ≈ got[1].density
    end
    @testset "a variant's pin, the same in every cell" begin
        got = _merge_cell_pin_values((
            (_merge_cell_model(:(merge_cell_levels_pinned(n[i]))), (; n)),
            (Base.merge(law, :(v[i].tau = 0.3)), (; n)),
            (law, (; n, var"v.tau" = [0.3, 0.3]))), y)
        for other in got[2:end]
            @test other.names == got[1].names
            @test other.density ≈ got[1].density
            @test other.gradient ≈ got[1].gradient
        end
        nested = _merge_cell_pin_values((
            (_merge_cell_model(:(merge_cell_pinned_nested())), (;)),
            (_merge_cell_model(:(merge_cell_defined_nested())), (;))), y)
        @test nested[1].density ≈ nested[2].density ≈ sum(logpdf.(Normal(0.7, 1), y))
    end
    lower(m, inputs) = lower_rkppl(m, Base.merge(inputs, (; y)); conditioned = (:y,))
    # refused: the value is the column, one entry per cell (decision 1dmzw88); a matrix is no vector of entries.
    @test_throws "one entry per cell" lower(Base.merge(law, (; var"v.tau" = [0.3 0.5])), (; n))
    # refused: a pin removes a statement, so it must name a local of the call (merge docstring).
    @test_throws "matches no scoped statement" lower(Base.merge(law, (; var"v.absent" = [0.3, 0.5])), (; n))
    # refused: binding reads one entry per cell (decision 1dmzw88); these columns have one and three entries for two cells.
    bound(taus) = build_kernel(Base.merge(law, (; var"v.tau" = taus))(; n) | (; y))
    @test_throws "has 1 entry for the 2 cells" bound([0.3])
    @test_throws "has 3 entries for the 2 cells" bound([0.3, 0.5, 0.7])
    @test law.ast == before && isempty(law.fixed)
end

# A one-column effect matrix per cell, the law BRM states for a collection
# cell. The scoped overlay and reusable variant must match the handwritten
# law to the last bit of the gradient (snag `rkppl-indexed-ce-4e92674f`).
@rkppl merge_cell_column(n) = begin
    tau ~ HalfNormal(1)
    b[1:n, 1:1] .~ Normal.(0, tau)
    return sum(b)
end

@rkppl merge_cell_column_declared_first(n) = begin
    tau ~ HalfNormal(1)
    z[1:n, 1:1] .~ Normal.(0, 1)
    b = z .* tau
    return sum(b)
end

@rkppl merge_cell_column_declared_last(n) = begin
    tau ~ HalfNormal(1)
    b = z .* tau
    z[1:n, 1:1] .~ Normal.(0, 1)
    return sum(b)
end

const merge_cell_column_variant = Base.merge(merge_cell_column, quote
    z[1:n, 1:1] .~ Normal.(0, 1)
    b = z .* tau
end)

@testset "a cell declares the innovation before its first read" begin
    data = (; n = [2, 3], y = [0.1, -0.2])
    model(law) = _merge_cell_model(:($law(n[i])))
    law = model(:merge_cell_column)
    twins = model.((:merge_cell_column_declared_first, :merge_cell_column_variant))
    got = _merge_scoped_checks(law, quote
        v[i].z[1:n[i], 1:1] .~ Normal.(0, 1)
        v[i].b = v[i].z .* v[i].tau
    end, twins, data, (:y,))
    # Decision 1c6l3c5. Check both the source body and a reversed cell edit.
    @test_throws "reads `z` before" got.lower(model(:merge_cell_column_declared_last))
    backward = Base.merge(law, quote
        v[i].b = v[i].z .* v[i].tau
        v[i].z[1:n[i], 1:1] .~ Normal.(0, 1)
    end)
    @test_throws "reads `v.z` before" got.lower(backward)
    @test got.names == Symbol.(["v.tau.1", "v.tau.2", "v.z.1.1.1", "v.z.1.2.1",
        "v.z.2.1.1", "v.z.2.2.1", "v.z.2.3.1"])
    samplers = map((got.merged, twins...)) do m
        plan = m(; n = data.n) | (; y = data.y)
        built = build_kernel(plan)
        prepare_sampler(built, plan, zeros(built.layout.total); backend = _GEN_BACKEND)
    end
    rng = Random.Xoshiro(7)
    for _ in 1:5
        u = 0.4 .* randn(rng, length(got.names))
        results = map(s -> sampler_value_and_gradient!(s, similar(u), u), samplers)
        @test all(r -> isequal(r, first(results)), results)
    end
end

@testset "merge NamedTuple fix transparency" begin
    n = 6
    fixed = Base.merge(merge_base, (; s = fill(2.0, n)))
    hand = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    cols, _ = _gen_columns()
    @test length(cols[:y]) == n
    # The fixed value travels: no `s` kwarg needed at the call.
    bf = (fixed(; x = cols[:x]) | (; y = cols[:y]))
    @test bf.columns[:s] == fill(2.0, n)
    bh = (hand(; x = cols[:x], s = fill(2.0, n)) | (; y = cols[:y]))
    # A pin is a whole model-level array; the handwritten input is a row column.
    # Both spellings retain the same mathematics and free coordinates.
    u = [0.2, -0.1]
    @test build_kernel(bf).layout.total == build_kernel(bh).layout.total
    @test _query(build_kernel(bf).spec, bf, :posterior, u) ≈
        _query(build_kernel(bh).spec, bh, :posterior, u)
    # Explicit kwargs win over fixed (SB easily-rebound data).
    rebound = (fixed(; x = cols[:x], s = ones(n)) | (; y = cols[:y]))
    @test rebound.columns[:s] == ones(n)
    # Fix-wins over a splice naming the same LHS in one call.
    both = Base.merge(merge_base, :(s ~ merge_latent_normal(2.0)),
        (; s = fill(2.0, n)))
    @test both.fixed[:s] == fill(2.0, n)
    bb = (both(; x = cols[:x]) | (; y = cols[:y]))
    @test _query(build_kernel(bb).spec, bb, :posterior, u) ≈
        _query(build_kernel(bh).spec, bh, :posterior, u)
end

@testset "merge chaining" begin
    chained = Base.merge(
        Base.merge(Base.merge(merge_base, :(a ~ Normal(0, 10))),
            :(b ~ Normal(0, 3))),
        :(s ~ merge_latent_normal(2.0)))
    single = Base.merge(merge_base, quote
        a ~ Normal(0, 10)
        b ~ Normal(0, 3)
        s ~ merge_latent_normal(2.0)
    end)
    hand = @rkppl begin
        a ~ Normal(0, 10)
        b ~ Normal(0, 3)
        s ~ merge_latent_normal(2.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    @test _plans_equal(_merge_lower(chained), _merge_lower(hand))
    @test _plans_equal(_merge_lower(single), _merge_lower(hand))
end

@testset "merge loud failures" begin
    # Not a statement.
    # refused: merge override is not a statement (P9, 18h1h54: merge replaces a statement)
    @test_throws SurfaceLoweringError Base.merge(merge_base, :(x + 1))
    # refused: bare symbol is not a statement (P9, 18h1h54)
    @test_throws SurfaceLoweringError Base.merge(merge_base, :b)
    # A partial element write names no complete declaration.
    @test_throws SurfaceLoweringError Base.merge(merge_base, :(c[1] = 2))
    # refused: a ranged observation override double-observes y (10gzbm9 merge-partial)
    @test_throws SurfaceLoweringError Base.merge(merge_base,
        Expr(:call, :.~, :(y[1:3]), :(Normal.(mu, s))))
    # Julia blocks are transparent during statement splicing.
    @test _plans_equal(_merge_lower(Base.merge(merge_base,
        quote
            begin
                a ~ Normal(0, 10)
            end
        end)), _merge_lower(Base.merge(merge_base, :(a ~ Normal(0, 10)))))
    # A broken base (duplicate LHS) fails closed, naming the name.
    dup = RKPPLModel(quote
        a ~ Normal(0, 1)
        a ~ Normal(0, 2)
        y .~ Normal.(a, 1.0)
    end, @__MODULE__)
    # refused: single assignment: base binds a twice
    @test_throws SurfaceLoweringError Base.merge(dup, :(a ~ Normal(0, 1)))
    # A bare stem replaces the complete indexed declaration.
    lev = @rkppl begin
        a ~ Normal(0, 1)
        c[levels(g)[2:end]] .~ Normal.(0, 2)
        mu = a .+ c[g]
        y .~ Normal.(mu, 1.5)
    end
    err = try
        Base.merge(lev, :(c ~ Normal(0, 1)))
        nothing
    catch e
        e
    end
    # capability: replace an indexed declaration with a scalar statement; check uses at bind (P9 18h1h54; todo `1qlbn5b`).
    @test err === nothing

    # refused: a fix must name a statement to remove (merge docstring).
    # refused: pin names no model statement (unknown name)
    @test_throws SurfaceLoweringError Base.merge(merge_base, (; nosuch = ones(6)))
    fixed_array = Base.merge(lev, (; c = ones(6)))
    @test fixed_array.fixed[:c] == ones(6)
    @test !occursin("c[levels", sprint(Base.show_unquoted, fixed_array.ast))
    # A plate-cell local has its own scope; appending a top-level definition
    # of the same name preserves the cell's authored value.
    plated = RKPPLModel(Expr(:block,
            :(a ~ Normal(0, 1)), :(b ~ Normal(0, 2)), :(s ~ Exponential(1)),
            Expr(:macrocall, Symbol("@plate"), LineNumberNode(4),
                Expr(:for, Expr(:(=), :i, :(eachindex(y))),
                    Expr(:block, LineNumberNode(5),
                        :(t = a .+ b .* x[i]),
                        :(y[i] ~ Normal.(t, s)))))), @__MODULE__)
    shadowed = Base.merge(plated, :(t = a .+ b .* x))
    cols = Dict(:y => [-0.1, 0.8, 0.2], :x => [0.3, 0.5, -0.2])
    bound = bind_data(lower_rkppl(shadowed.ast, cols; conditioned = keys(cols)), cols)
    built = build_kernel(bound)
    u = unconstrain(built.layout, (; a = 0.2, b = -0.3, s = 1.1))
    oracle = v -> begin
        q = constrain(built.layout, v)
        logpdf(Normal(), q.a) + logpdf(Normal(0, 2), q.b) +
            logpdf(Exponential(), q.s) + log(q.s) +
            sum(logpdf.(Normal.(q.a .+ q.b .* cols[:x], q.s), cols[:y]))
    end
    _check_model_math(built, bound, u, oracle)
end

@testset "merge joint session over shared defs" begin
    m1 = @rkppl begin
        b ~ Normal(0, 1)
        a ~ Normal(0, 1)
        s ~ merge_latent_normal(1.0)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    m2 = @rkppl begin
        b ~ Normal(0, 1)
        a ~ Normal(0, 3)
        t ~ merge_latent_normal(2.0)
        nu = a .+ b .* x
        y ~ merge_normal_stream(nu, t)
    end
    p1 = _merge_lower(m1)
    p2 = _merge_lower(m2)
    @test any(p -> _test_scope_name(p1, p.name) === :s_r, p1.parameters)
    @test !any(p -> _test_scope_name(p1, p.name) === :t_r, p1.parameters)
    @test any(p -> _test_scope_name(p2, p.name) === :t_r, p2.parameters)
    @test !any(p -> _test_scope_name(p2, p.name) === :s_r, p2.parameters)
end

@testset "merge demo end to end" begin
    cols, _ = _gen_columns()
    merged = Base.merge(merge_scale_base, :(s ~ HalfNormal(1.0)))
    hand = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        s ~ HalfNormal(1.0)
        mu = a .+ b .* x
        y .~ Normal.(mu, s)
    end
    bm = (merged(; x = cols[:x]) | (; y = cols[:y]))
    bh = (hand(; x = cols[:x]) | (; y = cols[:y]))
    @test _plans_equal(bm, bh)
    u = [0.5, -0.25, 0.1]
    @test _query(build_kernel(bm).spec, bm, :posterior, u) ==
          _query(build_kernel(bh).spec, bh, :posterior, u)
    _check_gradient(build_kernel(bm).spec, bm, u)
    # The fix path queries identically to explicit data.
    n = length(cols[:y])
    fixed = Base.merge(merge_base, (; s = fill(2.0, n)))
    handf = @rkppl begin
        a ~ Normal(0, 5)
        b ~ Normal(0, 2)
        mu = a .+ b .* x
        y ~ merge_normal_stream(mu, s)
    end
    bf = (fixed(; x = cols[:x]) | (; y = cols[:y]))
    bhf = (handf(; x = cols[:x], s = fill(2.0, n)) | (; y = cols[:y]))
    @test build_kernel(bf).layout.total == build_kernel(bhf).layout.total
    uf = [0.5, -0.25]
    @test _query(build_kernel(bf).spec, bf, :posterior, uf) ==
          _query(build_kernel(bhf).spec, bhf, :posterior, uf)
end

@testset "merge pins a number" begin
    # A pinned number reads as the definition it replaces (decisions
    # 18h1h54, 0dejlw1): `s` drops its submodel prior and scales the stream.
    X = [0.5, -1.0, 1.5, 0.0]
    Y = [0.3, -0.8, 1.9, 0.2]
    bound = Base.merge(merge_base, (; s = 2.0))(; x = X) | (; y = Y)
    built = build_kernel(bound)
    u = [0.2, -0.4]
    values = ReactiveKernelsPPL.constrain(built.layout, u)
    a, b = values.a, values.b
    @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈
        sum(logpdf.(Normal.(a .+ b .* X, 2.0), Y))
end

# A definition and a density factor can share a name without declaring it
# twice (snag rkppl-merge-cann-543a7774). Handwritten twins check the resulting
# probability law, including ordinary reverse gradients, rather than only ASTs.
@rkppl merge_factor_law(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    t ~ Normal(0, width)
    return t
end
@rkppl merge_factor_broad(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    t ~ Normal(0, 2 * width)
    return t
end
@rkppl merge_factor_doubled(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = 2 * sum(x)
    t ~ Normal(0, width)
    return t
end
@rkppl merge_factor_removed(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    return t
end
@rkppl merge_factor_nested(n, width) = begin
    inner ~ merge_factor_law(n, width)
    return inner
end
@rkppl merge_factor_nested_removed(n, width) = begin
    inner ~ merge_factor_removed(n, width)
    return inner
end
const merge_factor_variant = Base.merge(merge_factor_law, :(@remove_factor t))
const merge_factor_nested_variant = Base.merge(merge_factor_nested,
    :(@remove_factor inner.t))

# Every model compared below states the observation `seen` of the field's sum,
# so the field is a parameter whether or not a factor remains.
function _merge_factor_compare(model, hand, data; output, oracle, same_plan = true)
    bound, twin = model(; data...) | (; seen = 0.5), hand(; data...) | (; seen = 0.5)
    built, other = build_kernel(bound), build_kernel(twin)
    same_plan && @test _plans_equal(bound, twin)
    @test coordinate_names(built.layout) == coordinate_names(other.layout)
    u = [0.2 * cos(k) for k in 1:built.layout.total]
    actual = _query(built.spec, bound, :posterior, u)
    @test actual ≈ _query(other.spec, twin, :posterior, u)
    @test actual ≈ oracle(u)
    @test _query(built.spec, bound, output, u) ≈
        _query(other.spec, twin, output, u)
    @test _check_gradient(built.spec, bound, u) ≈
        _check_gradient(other.spec, twin, u)
    return bound, built
end

# The field's density and the term of the observation `seen = 0.5` of its sum.
function _merge_field_logdensity(u)
    s, x = exp(u[1]), view(u, 2:length(u))
    return logpdf(Exponential(1), s) + u[1] + sum(logpdf.(Normal(0, s), x)) +
        logpdf(Normal(sum(x), 1.0), 0.5)
end

@testset "merge distinguishes a definition from its scalar factor" begin
    base = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t = sum(x)
        t ~ Normal(0, width)
        seen ~ Normal(sum(x), 1.0)
    end
    broad = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t = sum(x)
        t ~ Normal(0, 2 * width)
        seen ~ Normal(sum(x), 1.0)
    end
    doubled = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t = 2 * sum(x)
        t ~ Normal(0, width)
        seen ~ Normal(sum(x), 1.0)
    end
    removed = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t = sum(x)
        seen ~ Normal(sum(x), 1.0)
    end
    before = deepcopy(base.ast)
    for n in (0, 3, 8)
        data = (; n, width = 0.4)
        for (edit, hand, mult, scale) in
            ((:(t ~ Normal(0, 2 * width)), broad, 1, 2),
             (:(t = 2 * sum(x)), doubled, 2, 1),
             (:(@remove_factor t), removed, 1, 0))
            oracle = u -> _merge_field_logdensity(u) + (scale == 0 ? 0.0 :
                logpdf(Normal(0, scale * data.width), mult * sum(view(u, 2:length(u)))))
            _merge_factor_compare(Base.merge(base, edit), hand, data; output = :t, oracle)
        end
    end
    @test base.ast == before
    # A factor may be removed before the final model is checked for order.
    reversed = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t ~ Normal(0, width)
        t = sum(x)
        seen ~ Normal(sum(x), 1.0)
    end
    # Decision 1c6l3c5. The unedited program still has a forward read.
    @test_throws "reads `t` before" lower_rkppl(reversed, (; n = 3, width = 0.4))
    _merge_factor_compare(Base.merge(reversed, :(@remove_factor t)), removed,
        (; n = 3, width = 0.4); output = :t, oracle = _merge_field_logdensity)

    pinned_hand = @rkppl begin
        s ~ Exponential(1)
        x[1:n] .~ Normal.(0, s)
        t = 0.25
        seen ~ Normal(sum(x), 1.0)
    end
    # A supplied pin and a literal have different data ports but the same law.
    _merge_factor_compare(Base.merge(base, (; t = 0.25)), pinned_hand,
        (; n = 3, width = 0.4); output = :t, oracle = _merge_field_logdensity,
        same_plan = false)
end

@testset "merge edits scoped factors and reusable variants" begin
    base = @rkppl begin f ~ merge_factor_law(n, width); seen ~ Normal(sum(f.x), 1.0) end
    broad = @rkppl begin f ~ merge_factor_broad(n, width); seen ~ Normal(sum(f.x), 1.0) end
    doubled = @rkppl begin f ~ merge_factor_doubled(n, width); seen ~ Normal(sum(f.x), 1.0) end
    removed = @rkppl begin f ~ merge_factor_removed(n, width); seen ~ Normal(sum(f.x), 1.0) end
    variant = @rkppl begin f ~ merge_factor_variant(n, width); seen ~ Normal(sum(f.x), 1.0) end
    before = deepcopy(merge_factor_law.body)
    for (edit, hand, mult, scale) in
        ((:(f.t ~ Normal(0, 2 * width)), broad, 1, 2),
         (:(f.t = 2 * sum(f.x)), doubled, 2, 1),
         (:(@remove_factor f.t), removed, 1, 0))
        oracle = u -> _merge_field_logdensity(u) + (scale == 0 ? 0.0 :
            logpdf(Normal(0, scale * 0.4), mult * sum(view(u, 2:length(u)))))
        _merge_factor_compare(Base.merge(base, edit), hand, (; n = 3, width = 0.4);
            output = :f, oracle)
    end
    _merge_factor_compare(variant, removed, (; n = 5, width = 0.4);
        output = :f, oracle = _merge_field_logdensity)
    nested = @rkppl begin
        f ~ merge_factor_nested(n, width)
        seen ~ Normal(sum(f.inner.x), 1.0)
    end
    nested_hand = @rkppl begin
        f ~ merge_factor_nested_removed(n, width)
        seen ~ Normal(sum(f.inner.x), 1.0)
    end
    nested_variant = @rkppl begin
        f ~ merge_factor_nested_variant(n, width)
        seen ~ Normal(sum(f.inner.x), 1.0)
    end
    for model in (Base.merge(nested, :(@remove_factor f.inner.t)), nested_variant)
        _merge_factor_compare(model, nested_hand, (; n = 3, width = 0.4);
            output = :f, oracle = _merge_field_logdensity)
    end
    # Removing a statement before appending a local must keep the return last.
    # The observation `near` reads the call's value, so the appended local
    # `f.z` that the value reads is a parameter.
    with_local = Base.merge(base, quote
        @remove_factor f.t
        f.z ~ Normal(0, 1)
        f.t = sum(f.x) + f.z
        near ~ Normal(f, 1.0)
    end)
    @test build_kernel(with_local(; n = 3, width = 0.4) | (; seen = 0.5, near = 0.5)).layout.total == 5
    pinned = Base.merge(base, (; var"f.t" = 0.25))
    p = pinned(; n = 3, width = 0.4) | (; seen = 0.5)
    b = build_kernel(p)
    u = fill(0.1, b.layout.total)
    @test _query(b.spec, p, :f, u) == 0.25
    @test _query(b.spec, p, :posterior, u) ≈ _merge_field_logdensity(u)
    @test merge_factor_law.body == before
    @test isempty(base.rewrites)
end

# A call made in a plate cell takes the removal as the cell reads the call
# (`v[i].t`, any index name), and a variant's removal applies in every cell.
# Each equals the plate whose cell calls the handwritten law without the factor.
# The call's value reads the field through `t`, so the cell's observation
# reads the field and it is a parameter with the factor removed too.
@rkppl merge_cell_factor_law(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    t ~ Normal(0, width)
    return s + t
end
@rkppl merge_cell_factor_removed(n, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    t = sum(x)
    return s + t
end
const merge_cell_factor_variant = Base.merge(merge_cell_factor_law, :(@remove_factor t))

@testset "factor removal reaches a call made in a plate cell" begin
    inputs, observed = (; n = [2, 3], width = 0.4), (; y = [0.4, -0.2])
    lower(m) = lower_rkppl(m, Base.merge(inputs, observed); conditioned = (:y,))
    function evaluate(m)
        plan = m(; inputs...) | observed
        built = build_kernel(plan)
        u = [0.3 * sin(k) for k in 1:built.layout.total]
        return collect(coordinate_names(built.layout)),
            _query(built.spec, plan, :posterior, u), u
    end
    model(law) = _merge_cell_model(:($law(n[i], width)))
    law, hand = model(:merge_cell_factor_law), model(:merge_cell_factor_removed)
    before = deepcopy(law.ast)
    names, expected, u = evaluate(hand)
    @test names == Symbol.(["v.s.1", "v.s.2", "v.x.1.1", "v.x.1.2",
        "v.x.2.1", "v.x.2.2", "v.x.2.3"])
    # Independent density: each cell's scale and field, then its observation.
    cells = (view(u, 3:4), view(u, 5:7))
    @test expected ≈ sum(logpdf(Exponential(1), exp(u[k])) + u[k] +
        sum(logpdf.(Normal(0, exp(u[k])), cells[k])) +
        logpdf(Normal(exp(u[k]) + sum(cells[k]), 1), observed.y[k]) for k in 1:2)
    for edited in (Base.merge(law, :(@remove_factor v[i].t)),
                   Base.merge(law, :(@remove_factor v[j].t)),
                   model(:merge_cell_factor_variant))
        @test _merge_plans_equal(lower(edited), lower(hand))
        got_names, got, _ = evaluate(edited)
        @test got_names == names
        @test got == expected
    end
    @test law.ast == before && isempty(law.rewrites)
    # refused: a per-cell call's local is named as the cell reads it, `v[i].t` (rkppl-use §12, per-cell calls); the column path names no statement.
    @test_throws "v[i]" lower(Base.merge(law, :(@remove_factor v.t)))
    # refused: the directive must name an existing factor on a defined value (merge docstring); this law has none.
    @test_throws SurfaceLoweringError lower(Base.merge(hand, :(@remove_factor v[i].t)))
end

@rkppl merge_factor_groups(n, starts, sizes, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    cs = vcat(0.0, cumsum(x))
    totals = cs[starts .+ sizes] .- cs[starts]
    totals .~ Normal.(0, width .* sizes)
    return totals
end
@rkppl merge_factor_groups_removed(n, starts, sizes, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    cs = vcat(0.0, cumsum(x))
    totals = cs[starts .+ sizes] .- cs[starts]
    return totals
end
@rkppl merge_factor_groups_broad(n, starts, sizes, width) = begin
    s ~ Exponential(1)
    x[1:n] .~ Normal.(0, s)
    cs = vcat(0.0, cumsum(x))
    totals = cs[starts .+ sizes] .- cs[starts]
    totals .~ Normal.(0, 2 * width .* sizes)
    return totals
end
const merge_factor_groups_variant = Base.merge(merge_factor_groups,
    :(@remove_factor totals))

@testset "merge removes dotted factors on ragged component sums" begin
    law = @rkppl begin
        f ~ merge_factor_groups(n, starts, sizes, width)
        seen ~ Normal(sum(f.x), 1.0)
    end
    hand = @rkppl begin
        f ~ merge_factor_groups_removed(n, starts, sizes, width)
        seen ~ Normal(sum(f.x), 1.0)
    end
    variant = @rkppl begin
        f ~ merge_factor_groups_variant(n, starts, sizes, width)
        seen ~ Normal(sum(f.x), 1.0)
    end
    broad = @rkppl begin
        f ~ merge_factor_groups_broad(n, starts, sizes, width)
        seen ~ Normal(sum(f.x), 1.0)
    end
    for sizes in (Int[], [1, 3, 2], [2, 3, 4])
        starts = cumsum(vcat(1, sizes))[1:end-1]
        data = (; n = sum(sizes), starts, sizes, width = 0.4)
        # Returning a computed vector does not create an observation stream,
        # even when that vector carries a dotted factor.
        bound = law(; data...) | (; seen = 0.5)
        built = build_kernel(bound)
        @test built.layout.total == data.n + 1
        u = fill(0.1, built.layout.total)
        totals = [sum(view(u, (start + 1):(start + size)))
            for (start, size) in zip(starts, sizes)]
        @test _query(built.spec, bound, :f, u) ≈ totals
        @test _query(built.spec, bound, :posterior, u) ≈
            _merge_field_logdensity(u) + sum(logpdf.(Normal.(0, data.width .* sizes), totals))
        _merge_factor_compare(Base.merge(law, :(@remove_factor f.totals)), hand, data;
            output = :f, oracle = _merge_field_logdensity)
        _merge_factor_compare(variant, hand, data;
            output = :f, oracle = _merge_field_logdensity)
        oracle = u -> _merge_field_logdensity(u) + sum((
            logpdf(Normal(0, 2 * data.width * size),
                sum(view(u, (start + 1):(start + size))))
            for (start, size) in zip(starts, sizes)); init = 0.0)
        _merge_factor_compare(Base.merge(law,
            :(f.totals .~ Normal.(0, 2 * width .* sizes))), broad, data;
            output = :f, oracle)
    end
end

@testset "factor removal diagnoses absent or ambiguous statements" begin
    base = @rkppl begin x ~ Normal(0, 1); t = 2 * x; t ~ Normal(0, 1) end
    for edit in (:(@remove_factor), :(@remove_factor t x), :(@remove_factor missing),
                 :(@remove_factor x), :(@remove_factor t[1]), :(@remove_factor 1))
        @test_throws SurfaceLoweringError Base.merge(base, edit)
    end
    @test_throws SurfaceLoweringError Base.merge(Base.merge(base, :(@remove_factor t)),
        :(@remove_factor t))
    for dup in (@rkppl(begin x ~ Normal(0, 1); t = x; t = 2 * x; t ~ Normal(0, 1) end),
                @rkppl(begin x ~ Normal(0, 1); t = x; t ~ Normal(0, 1); t ~ Normal(0, 2) end))
        @test_throws SurfaceLoweringError Base.merge(dup, :(t = x))
        @test_throws SurfaceLoweringError Base.merge(dup, :(t ~ Normal(0, 3)))
        @test_throws SurfaceLoweringError Base.merge(dup, :(@remove_factor t))
        @test_throws SurfaceLoweringError Base.merge(dup, (; t = 0.0))
    end
end
