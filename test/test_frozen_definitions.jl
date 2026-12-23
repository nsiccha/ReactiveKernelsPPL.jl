using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Serialization, Statistics, Test
using ReactiveKernelsCpp, ReactiveKernelsJAX

# Data-only definitions frozen by value (snag rkppl-bind-froze-da223711; user
# no-preference pick on design decision `07xnou7`: a `frozen` keyword on
# `bind_data` plus `frozen_values`, and the training binding's program).
# A model fits its preprocessing in the graph from a fit-role copy of a
# covariate; a design takes the fitted values from the fit's binding and
# binds without the training data, exactly as if it had evaluated them.

const _FZ_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
_fz_fit_mean(v) = mean(v)
_fz_fit_sd(v) = std(v)
_fz_interval(v) = [minimum(v), maximum(v)]
_fz_bounds(v) = (lo = minimum(v), hi = maximum(v))
_fz_shifted(x, b, iv) = b .* (x .- iv[1]) ./ (iv[2] - iv[1])
_fz_scaled(x, b, r) = b .* (x .- r.lo) ./ (r.hi - r.lo)
_fz_lo_share(g) = mean(g .== "lo")
_fz_eval(q, u) = Base.invokelatest(q, u)
_fz_refused(f, pattern) = try
    f()
    false
catch e
    e isa ContractValidationError && occursin(pattern, sprint(showerror, e))
end

const _FZ_X = collect(1.0:12.0)
const _FZ_Y = 0.3 .* _FZ_X .+ 1 .+ 0.1 .* sin.(1:12)
const _FZ_XNEW = [2.5, 7.0, 13.0]
const _FZ_YNEW = [1.6, 3.0, 5.2]

# Use the public spec and the data a consumer can publish from the binding,
# including absent columns. No filtering of aliases or absent inputs here.
function _fz_direct(built, b, u, want)
    inputs = merge((; b.columns...), b.frozen.values)
    q = ReactiveKernels.prepare(built.spec;
        have = (:unconstrained, keys(inputs)...), want = (want,), bound = inputs)
    _fz_eval(q, u)
end
function _fz_check_three(u)
    length(u) == 3 || throw(ArgumentError("expected three coordinates"))
    nothing
end

@testset "frozen definitions: a saved alias and its live source" begin
    src = quote
        prior_x = copy(x_fit)
        m = prior_x
        z[1:3] .~ Normal.(m, 0.8)
        y .~ Normal.(z .+ prior_x, 0.7)
    end
    x, y = [0.6, 0.2, 0.9], [-0.1, 0.3, 1.0]
    train = (; x_fit = x, y)
    u = [0.17, 0.26, -0.41]
    fit = bind_data(lower_rkppl(src, train; mod = @__MODULE__, conditioned = (:y,)), train)
    cache = KernelBuildCache()
    built = build_kernel(fit; cache)
    state = frozen_values(fit, :m)
    # The likelihood still reads the source, independently of m.
    @test _fz_refused(() -> bind_data(fit, (; y); frozen = state), "x_fit")
    design = bind_data(fit, train; frozen = state)
    own = build_kernel(design; cache)
    @test own.program == built.program
    prior = sum(logpdf.(Normal.(x, 0.8), u))
    weights = (prior = 1, likelihood = 2)
    revision = ReactiveKernels.kernel_revision(built.spec)
    for current in (x, -x, x)
        b = bind_data(design, (; x_fit = current, y))
        likelihood = sum(logpdf.(Normal.(u .+ current, 0.7), y))
        score = prior + likelihood
        for graph in (built, own)
            @test _fz_eval(prepare_query(graph, b, (:prior_x, :m)), u) == (current, x)
            @test _fz_eval(prepare_query(graph, b, :sampler), u) ≈ score atol = 1e-12
            weighted = _fz_eval(prepare_query(graph, b, weights), u)
            @test weighted ≈ prior + 2likelihood atol = 1e-12
            derivative = prepare_query_ad(prepare_ad, graph, b, weights, _FZ_BACKEND, u)
            value, gradient = ad_value_and_gradient(derivative, u)
            @test value ≈ weighted atol = 1e-12
            @test gradient ≈ (x .- u) ./ 0.8^2 .+ 2 .* (y .- u .- current) ./ 0.7^2 atol = 1e-12
        end
        @test _fz_direct(own, b, u, :posterior) ≈ score atol = 1e-12
        @test frozen_values(b, :m).values.m == x
        g = similar(u)
        sampler = prepare_sampler(built, b, u; backend = _FZ_BACKEND)
        value, _ = sampler_value_and_gradient!(sampler, g, u)
        @test value ≈ score atol = 1e-12
        @test g ≈ (x .- u) ./ 0.8^2 .+ (y .- u .- current) ./ 0.7^2 atol = 1e-12
        @test entry_data(built, b; derived = false).m == x
        entry = prepare(entry_kernel(built, b))
        @test Base.invokelatest(entry, u, entry_data(built, b)) ≈ score atol = 1e-12
    end
    @test ReactiveKernels.kernel_revision(built.spec) == revision
    changed = (; x_fit = -x, y)
    b = bind_data(design, changed)
    runtime = prepare_query(built, b, (:prior_x, :m); inputs = (:x_fit,))
    @test Base.invokelatest(runtime, u, 2x) == (2x, x)
    weighted_runtime = prepare_query(built, b, weights; inputs = (:x_fit,))
    @test Base.invokelatest(weighted_runtime, u, 2x) ≈
        prior + 2sum(logpdf.(Normal.(u .+ 2x, 0.7), y)) atol = 1e-12
    selected = select_factors(density_factors(built, b); kind = :prior)
    @test _fz_eval(prepare_query(built, b, selected; u0 = u), u) ≈ prior atol = 1e-12
    @test "m" in first.(jax_source(built, b).functions[1].inputs)
    cleared = bind_data(design, changed; frozen = nothing)
    @test _fz_eval(prepare_query(own, cleared, (:prior_x, :m)), u) == (-x, -x)
    source = bind_data(fit, changed; frozen = frozen_values(fit, :prior_x))
    @test _fz_eval(prepare_query(own, source, (:prior_x, :m)), u) == (x, x)
    # Switching graphs cannot carry caller edits across the change of ports.
    ReactiveKernels.input_check!(built.spec, :unconstrained, _fz_check_three, :unconstrained)
    @test _fz_eval(prepare_query(built, fit, (:m,)), u) == x
    @test _fz_refused(() -> prepare_query(built, design, :sampler), "discard edits")
    @test _fz_refused(() -> prepare_query(built, design, weights), "discard edits")
end

@testset "frozen definitions: aliases downstream of the saved name" begin
    src = quote
        prior_x = copy(x_fit)
        m = prior_x
        nested = m
        z[1:3] .~ Normal.(nested, 0.8)
        y .~ Normal.(z, 0.7)
    end
    x = [0.6, 0.2, 0.9]
    train = (; x_fit = x, y = zeros(3))
    u = [0.17, 0.26, -0.41]
    fit = bind_data(lower_rkppl(src, train; mod = @__MODULE__, conditioned = (:y,)), train)
    built = build_kernel(fit)
    prior = sum(logpdf.(Normal.(x, 0.8), u))
    for name in (:prior_x, :m, :nested)
        state = frozen_values(fit, name)
        own = build_kernel(bind_data(fit, train; frozen = state))
        for data in ((;), (; x_fit = x), (; x_fit = -x))
            b = bind_data(fit, data; frozen = state)
            @test _fz_direct(own, b, u, :prior) ≈ prior atol = 1e-12
            @test _fz_eval(prepare_query(built, b, :prior), u) ≈ prior atol = 1e-12
            @test _fz_eval(prepare_query(built, b, (:nested,)), u) == x
            @test frozen_values(b, name).values[name] == x
        end
    end
end

# Bind-time fits (`bind_data` evaluates them and binds them as data).
const _FZ_STANDARDIZED = quote
    x_mean = _fz_fit_mean(x_fit)
    x_sd = _fz_fit_sd(x_fit)
    z = (x .- x_mean) ./ x_sd
    a ~ Normal(0, 5)
    b ~ Normal(0, 2)
    sigma ~ Exponential(1.0)
    mu = a .+ b .* z
    y .~ Normal.(mu, sigma)
end
# A whole value a parameter-dependent call reads (RK preparation folds it).
const _FZ_INTERVAL = quote
    iv = _fz_interval(x_fit)
    a ~ Normal(0, 5)
    b ~ Normal(0, 2)
    sigma ~ Exponential(1.0)
    mu = a .+ _fz_shifted(x, b, iv)
    y .~ Normal.(mu, sigma)
end
# The same whole value inside an affine location (lowering keeps it named
# beside the fused location) and passed to an effect submodel.
const _FZ_AFFINE = quote
    iv = _fz_interval(x_fit)
    a ~ Normal(0, 5)
    b ~ Normal(0, 2)
    sigma ~ Exponential(1.0)
    mu = a .+ b .* x .+ _fz_shifted(x, b, iv)
    y .~ Normal.(mu, sigma)
end
@rkppl _fz_effect(x, iv) = begin
    b ~ Normal(0, 2)
    f = _fz_shifted(x, b, iv)
    f
end
const _FZ_SUBMODEL = quote
    iv = _fz_interval(x_fit)
    a ~ Normal(0, 5)
    sigma ~ Exponential(1.0)
    e ~ _fz_effect(x, iv)
    mu = a .+ e
    y .~ Normal.(mu, sigma)
end
# Both, a non-vector whole value, and a definition reading a frozen one.
const _FZ_MIXED = quote
    x_mean = _fz_fit_mean(x_fit)
    x_sd2 = 2 * _fz_fit_sd(x_fit)
    r = _fz_bounds(x_fit)
    z = (x .- x_mean) ./ x_sd2
    a ~ Normal(0, 5)
    b ~ Normal(0, 2)
    c ~ Normal(0, 2)
    sigma ~ Exponential(1.0)
    mu = a .+ b .* z .+ _fz_scaled(x, c, r)
    y .~ Normal.(mu, sigma)
end

function _fz_fit(src; x = _FZ_X)
    data = (; x, x_fit = x, y = _FZ_Y)
    bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
end

# The frozen design against the design that evaluates from the training
# column: same program, and every value, density and gradient equal.
function _fz_check_equivalent(fit, state, points; x_fit = _FZ_X)
    # Each structural-cache hit of these binds is recomputed and compared.
    ReactiveKernelsPPL._STRUCTURAL_CACHE_CHECK[] = true
    reference, design = try
        (bind_data(fit, (; x = _FZ_XNEW, x_fit, y = _FZ_YNEW)),
            bind_data(fit, (; x = _FZ_XNEW, y = _FZ_YNEW); frozen = state))
    finally
        ReactiveKernelsPPL._STRUCTURAL_CACHE_CHECK[] = false
    end
    @test design.frozen == state
    @test !ReactiveKernelsPPL._supplied(design.columns[:x_fit])
    @test sort!(collect(keys(design.columns))) == sort!(collect(keys(reference.columns)))
    for (k, v) in reference.columns
        # The input and what only frozen definitions read are absent.
        ReactiveKernelsPPL._supplied(design.columns[k]) || continue
        @test isequal(design.columns[k], v)
    end
    built = build_kernel(reference)
    @test build_kernel(design).program == built.program
    sampler = prepare_sampler(built, design, points[1]; backend = _FZ_BACKEND)
    sampler_ref = prepare_sampler(built, reference, points[1]; backend = _FZ_BACKEND)
    for u in points
        for preset in (:observations, :sampler, :pointwise, :prior)
            @test isequal(_fz_eval(prepare_query(built, design, preset), u),
                _fz_eval(prepare_query(built, reference, preset), u))
        end
        g, g_ref = similar(u), similar(u)
        v, _ = sampler_value_and_gradient!(sampler, g, u)
        v_ref, _ = sampler_value_and_gradient!(sampler_ref, g_ref, u)
        @test isequal(v, v_ref)
        @test isequal(g, g_ref)
    end
    return design, reference
end

@testset "frozen definitions: bind-time fits" begin
    fit = _fz_fit(_FZ_STANDARDIZED)
    state = frozen_values(fit, (:x_sd, :x_mean))
    @test state.values == (x_mean = mean(_FZ_X), x_sd = std(_FZ_X))
    # The record types the training input; it holds none of its values.
    @test state.inputs == (x_fit = (type = Vector{Float64}, size = (12,)),)
    @test frozen_values(fit, :x_mean).values == (x_mean = mean(_FZ_X),)
    layout = build_kernel(fit).layout
    points = [unconstrain(layout, (; a = 0.3, b = -0.7, sigma = 0.8)),
        unconstrain(layout, (; a = -1.1, b = 0.4, sigma = 2.5))]
    design, _ = _fz_check_equivalent(fit, state, points)

    # A rebinding keeps the frozen values; the fitted anchors stay the
    # training ones, whatever the design's rows.
    other = bind_data(design, (; x = [0.5, 1.5]))
    @test other.frozen == state
    @test other.columns[:x_mean] == mean(_FZ_X)
    a, b = -0.3, 0.6
    u = unconstrain(layout, (; a, b, sigma = 1.0))
    obs = _fz_eval(prepare_query(build_kernel(fit), other, :observations), u)
    @test obs.y.location ≈ a .+ b .* ([0.5, 1.5] .- mean(_FZ_X)) ./ std(_FZ_X) rtol = 1e-14
    # Its record is the same: a frozen definition keeps its frozen value.
    @test frozen_values(other, (:x_mean, :x_sd)) == state

    # `frozen = nothing` evaluates again, so the training input is required.
    # refused: an unfrozen definition reads its input (bind_data contract)
    @test _fz_refused(() -> bind_data(design, (; x = [0.5]); frozen = nothing), "x_fit")
    @test bind_data(design, (; x = [0.5], x_fit = [1.0, 3.0]); frozen = nothing).columns[:x_mean] == 2.0

    # Supplying the input anyway binds it; the frozen values still apply.
    both = bind_data(fit, (; x = _FZ_XNEW, x_fit = [0.0, 1.0]); frozen = state)
    @test both.columns[:x_fit] == [0.0, 1.0]
    @test both.columns[:x_mean] == mean(_FZ_X)

    # The record survives Serialization (a fitted-model bundle).
    io = IOBuffer()
    serialize(io, state)
    seekstart(io)
    @test deserialize(io) == state
end

@testset "frozen definitions: preparation-folded whole values" begin
    fit = _fz_fit(_FZ_INTERVAL)
    @test !haskey(fit.columns, :iv)                  # preparation folds it
    state = frozen_values(fit, :iv)
    @test state.values == (iv = [1.0, 12.0],)
    @test state.inputs == (x_fit = (type = Vector{Float64}, size = (12,)),)
    layout = build_kernel(fit).layout
    points = [unconstrain(layout, (; a = 0.3, b = -0.7, sigma = 0.8)),
        unconstrain(layout, (; a = -1.1, b = 0.4, sigma = 2.5))]
    design, _ = _fz_check_equivalent(fit, state, points)
    @test !haskey(design.columns, :iv)
    @test ReactiveKernelsPPL._query_have(design)[end] === :iv
    for src in (_FZ_AFFINE, _FZ_SUBMODEL)
        fit = _fz_fit(src)
        @test any(d -> d.name === :iv, fit.assignments)   # one named value
        state = frozen_values(fit, :iv)
        @test state.values == (iv = [1.0, 12.0],)
        n = build_kernel(fit).layout.total
        _fz_check_equivalent(fit, state, [0.2 .* (1:n) .- 0.3, 0.5 .- 0.3 .* (1:n)])
    end
end

@testset "frozen definitions: both classes, any value, dependent definitions" begin
    fit = _fz_fit(_FZ_MIXED)
    state = frozen_values(fit, (:x_mean, :x_sd2, :r))
    @test state.values == (r = (lo = 1.0, hi = 12.0), x_mean = mean(_FZ_X),
        x_sd2 = 2 * std(_FZ_X))
    layout = build_kernel(fit).layout
    points = [unconstrain(layout, (; a = 0.3, b = -0.7, c = 0.2, sigma = 0.8)),
        unconstrain(layout, (; a = -1.1, b = 0.4, c = -0.9, sigma = 2.5))]
    _fz_check_equivalent(fit, state, points)
end

# Between the omitted input and the frozen values lie definitions nothing else
# reads, on expressions Julia rejects at one, the stand-in for an absent value,
# though they accept every fitted value (snag bind-a-data-free-d29ed636).
_fz_log(v) = log(v)
_fz_log_above(v) = log.(v .- 1.2)
_fz_guarded(v) = (all(>(1.2), v) || error("needs values above 1.2"); sum(v))
_fz_opaque(v) = Base.inferencebarrier(_fz_log_above)(v)
const _FZ_REJECTING = [
    "a broadcast" => (:(_fz_log.(x_fit .- 1.2)), :lx),
    "nested broadcasts" => (:(sqrt.(_fz_log.(x_fit .- 1.2) .+ 5)), :lx),
    "a function's array" => (:(_fz_log_above(x_fit)), :lx),
    "one array per row" => (:(map(v -> _fz_log_above([v, 2v]), x_fit)), :lx),
    "a comprehension" => (:([log(v - 1.2) for v in x_fit]), :lx),
    "a type inference cannot tell" => (:(_fz_opaque(x_fit)), :lx),
    "a number" => (:(sqrt(minimum(x_fit) - 1.2)), :lx),
    "a function's number" => (:(_fz_guarded(x_fit)), :lx),
    "an integer" => (:(Int(minimum(x_fit) / 2)), :lx),
]
@testset "frozen definitions: an unread definition undefined at the stand-in" begin
    x_fit = _FZ_X .+ 1
    for (label, (rhs, name)) in _FZ_REJECTING
        @testset "$label" begin
            src = quote
                $name = $rhs
                x_mean = _fz_fit_mean(reduce(vcat, $name))
                z = log.(x .- 1.2) .- x_mean
                a ~ Normal(0, 5)
                b ~ Normal(0, 2)
                sigma ~ Exponential(1.0)
                y .~ Normal.(a .+ b .* z, sigma)
            end
            fit = _fz_fit(src; x = x_fit)
            state = frozen_values(fit, :x_mean)
            built = build_kernel(fit)
            points = [unconstrain(built.layout, (; a = 0.3, b = -0.7, sigma = 0.8)),
                unconstrain(built.layout, (; a = -1.1, b = 0.4, sigma = 2.5))]
            design, reference = _fz_check_equivalent(fit, state, points; x_fit)
            @test !ReactiveKernelsPPL._supplied(design.columns[name])
            # refused: an absent value has no value to query
            @test _fz_refused(() -> prepare_query(built, design, (name,)), "x_fit")
            # A bundle lowers and binds without a fitted binding to read
            # types from. One that inference cannot tell is then unknown, so
            # that program needs its own build.
            lowered = lower_rkppl(src, (; x = _FZ_XNEW); conditioned = (:y,),
                mod = @__MODULE__, frozen = state)
            fresh = bind_data(lowered, (; x = _FZ_XNEW, y = _FZ_YNEW))
            graph = startswith(label, "a type") ? build_kernel(fresh) : built
            for u in points
                @test isequal(_fz_eval(prepare_query(graph, fresh, :sampler), u),
                    _fz_eval(prepare_query(built, reference, :sampler), u))
            end
        end
    end
end

@testset "frozen definitions: a design lowered without the training data" begin
    # A data-free bundle lowers its program fresh from a design and binds it
    # with the exported record: the fit's program, on the fit's kernel.
    fit = _fz_fit(_FZ_MIXED)
    state = frozen_values(fit, (:x_mean, :x_sd2, :r))
    plan = lower_rkppl(_FZ_MIXED, (; x = _FZ_XNEW); conditioned = (:y,),
        mod = @__MODULE__, frozen = state)
    @test plan.frozen == state
    design = bind_data(plan, (; x = _FZ_XNEW, y = _FZ_YNEW))   # binds `plan.frozen`
    reference = bind_data(fit, (; x = _FZ_XNEW, x_fit = _FZ_X, y = _FZ_YNEW))
    built = build_kernel(fit)
    u = unconstrain(built.layout, (; a = 0.3, b = -0.7, c = 0.2, sigma = 0.8))
    for preset in (:observations, :sampler)
        @test isequal(_fz_eval(prepare_query(built, design, preset), u),
            _fz_eval(prepare_query(built, reference, preset), u))
    end
    # Lowered from names, the record names the frozen inputs too.
    named = lower_rkppl(_FZ_MIXED, (:x, :y); conditioned = (:y,),
        mod = @__MODULE__, frozen = state)
    design = bind_data(named, (; x = _FZ_XNEW, y = _FZ_YNEW))
    @test isequal(_fz_eval(prepare_query(built, design, :sampler), u),
        _fz_eval(prepare_query(built, reference, :sampler), u))
    # A lowering without the record cannot tell that the omitted name is
    # data, so it plans another (equally valid) program, with its own build.
    other = bind_data(lower_rkppl(_FZ_MIXED, (; x = _FZ_XNEW); conditioned = (:y,),
        mod = @__MODULE__), (; x = _FZ_XNEW, y = _FZ_YNEW); frozen = state)
    @test _fz_refused(() -> prepare_query(built, other, :sampler), "different program")
    own = build_kernel(other)
    @test _fz_eval(prepare_query(own, other, :sampler), u) ≈
        _fz_eval(prepare_query(built, reference, :sampler), u) rtol = 1e-12
end

@testset "frozen definitions: an omitted input of non-numeric elements" begin
    # A level share fitted on a fit-role `String` column. Its absent
    # stand-in has no elements to read, so lowering from values decides
    # from the recorded element type alone (BRM co-report on the snag).
    src = quote
        g_share = _fz_lo_share(g_fit)
        a ~ Normal(0, 5)
        sigma ~ Exponential(1.0)
        mu = a .+ g_share .* x
        y .~ Normal.(mu, sigma)
    end
    g = repeat(["lo", "hi", "mid"], 4)
    data = (; x = _FZ_X, g_fit = g, y = _FZ_Y)
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    state = frozen_values(fit, :g_share)
    @test state.values == (g_share = mean(g .== "lo"),)
    @test state.inputs == (g_fit = (type = Vector{String}, size = (12,)),)
    reference = bind_data(fit, (; x = _FZ_XNEW, g_fit = g, y = _FZ_YNEW))
    built = build_kernel(fit)
    u = unconstrain(built.layout, (; a = 0.3, sigma = 0.8))
    lowered = lower_rkppl(src, (; x = _FZ_XNEW); conditioned = (:y,),
        mod = @__MODULE__, frozen = state)
    for plan in (fit, lowered)
        design = bind_data(plan, (; x = _FZ_XNEW, y = _FZ_YNEW); frozen = state)
        @test !ReactiveKernelsPPL._supplied(design.columns[:g_fit])
        for preset in (:observations, :sampler)
            @test isequal(_fz_eval(prepare_query(built, design, preset), u),
                _fz_eval(prepare_query(built, reference, preset), u))
        end
    end
end

# A gather's positions are checked at binding. An index column that only frozen
# definitions read has none to check once it is omitted, whichever array it
# reads (snag bind-a-data-free-bf6cce0f).
const _FZ_GATHERS = [
    "an array call" => (:(cw_fit = cumsum(w_fit)), :(cw_fit[r_fit]),
        :(cw = cumsum(w)), :(cw[r])),
    "inside an expression" => (:(cw_fit = cumsum(w_fit)), :(log.(1 .+ cw_fit[r_fit])),
        :(cw = cumsum(w)), :(log.(1 .+ cw[r]))),
    "a computed index" => (:(cw_fit = cumsum(w_fit); q_fit = 7 .- r_fit), :(cw_fit[q_fit]),
        :(cw = cumsum(w); q = 7 .- r), :(cw[q])),
    "a matrix column" => (:(cw_fit = hcat(w_fit, 2 .* w_fit)), :(cw_fit[r_fit, 2]),
        :(cw = hcat(w, 2 .* w)), :(cw[r, 2])),
    "an elementwise base" => (:(cw_fit = 2 .* w_fit), :(cw_fit[r_fit]),
        :(cw = 2 .* w), :(cw[r])),
]
@testset "frozen definitions: an omitted index column" begin
    w_fit, r_fit = [0.3, 0.9, 1.4, 0.8, 1.9, 0.6], [3, 2, 1, 4, 6, 5]
    y = [0.1, 0.2, 0.5, 0.9, 0.3, 0.4]
    fitted = (; w = w_fit, r = r_fit, w_fit, r_fit, y)
    new = (; w = [1.3, 0.2, 0.4, 1.8, 0.7, 2.6], r = [1, 2, 3, 4, 6, 5], y)
    for (label, (defs_fit, read_fit, defs, read)) in _FZ_GATHERS
        @testset "$label" begin
            src = quote
                $defs_fit
                e_fit = $read_fit
                m = _fz_fit_mean(e_fit)
                s = _fz_fit_sd(e_fit)
                $defs
                z = ($read .- m) ./ s
                a ~ Normal(0, 5)
                b ~ Normal(0, 2)
                y .~ Normal.(a .+ b .* z, 1.0)
            end
            src = Expr(:block, (st for part in src.args for st in
                (Meta.isexpr(part, :block) ? part.args : Any[part]))...)
            fit = bind_data(lower_rkppl(src, fitted; conditioned = (:y,),
                mod = @__MODULE__), fitted)
            state = frozen_values(fit, (:m, :s))
            @test state.inputs.r_fit == (type = Vector{Int}, size = (6,))
            reference = bind_data(fit, merge(new, (; w_fit, r_fit)))
            built = build_kernel(reference)
            u = unconstrain(built.layout, (; a = 0.3, b = -0.7))
            # On the fit's plan, and on one lowered without the training data.
            lowered = lower_rkppl(src, (; new.w, new.r); conditioned = (:y,),
                mod = @__MODULE__, frozen = state)
            for plan in (fit, lowered)
                design = bind_data(plan, new; frozen = state)
                @test !ReactiveKernelsPPL._supplied(design.columns[:r_fit])
                @test build_kernel(design).program == built.program
                for preset in (:observations, :sampler)
                    @test isequal(_fz_eval(prepare_query(built, design, preset), u),
                        _fz_eval(prepare_query(built, reference, preset), u))
                end
            end
            # refused: Julia has no entry 0 to read; the supplied index is
            # checked beside the omitted one
            label == "an array call" && @test _fz_refused("holds indices outside") do
                bind_data(fit, merge(new, (; r = [1, 2, 3, 4, 6, 0])); frozen = state)
            end
        end
    end
end

@testset "frozen definitions: arithmetic over a gather by an omitted column" begin
    # The frozen summaries read `1 .* g_fit`, whose gather reads the omitted
    # integers. Their stand-in has the fit's program, whatever stored them
    # (todo `0g5m5a2`).
    src = quote
        cw_fit = cumsum(w_fit)
        @plate for i in eachindex(r_fit)
            g_fit[i] = cw_fit[r_fit[i]]
        end
        e_fit = 1 .* g_fit
        m = _fz_fit_mean(e_fit)
        s = _fz_fit_sd(e_fit)
        a ~ Normal(0, 5)
        b ~ Normal(0, 1)
        mu = a .+ b .* (x .- m) ./ s
        y .~ Normal.(mu, 1.0)
    end
    w, r = [0.3, 0.9, 1.4, 0.8, 1.9, 0.6], [3, 2, 1, 4, 6, 5]
    x, y = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0], [0.1, 0.2, 0.5, 0.9, 0.3, 0.4]
    new = (; x = 2 .* x, y = y .+ 0.1)
    for (label, r_fit) in (("a vector", r), ("a range", 1:6), ("a view", view([9; r], 2:7)))
        @testset "$label" begin
            data = (; x, y, w_fit = w, r_fit)
            fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
            state = frozen_values(fit, (:m, :s))
            built = build_kernel(fit)
            u = unconstrain(built.layout, (; a = 0.3, b = -0.7))
            design = bind_data(fit, new; frozen = state)
            @test !ReactiveKernelsPPL._supplied(design.columns[:r_fit])
            reference = bind_data(fit, merge(new, (; w_fit = w, r_fit)))
            @test isequal(_fz_eval(prepare_query(built, design, :sampler), u),
                _fz_eval(prepare_query(built, reference, :sampler), u))
        end
    end
end

@testset "frozen definitions: an input another value reads stays required" begin
    # `x` is read by the frozen fit and by the per-row transform.
    src = quote
        x_mean = _fz_fit_mean(x)
        z = x .- x_mean
        a ~ Normal(0, 5)
        sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ z, sigma)
    end
    fit = bind_data(lower_rkppl(src, (; x = _FZ_X, y = _FZ_Y); conditioned = (:y,),
        mod = @__MODULE__), (; x = _FZ_X, y = _FZ_Y))
    state = frozen_values(fit, :x_mean)
    @test state.inputs == (x = (type = Vector{Float64}, size = (12,)),)
    design = bind_data(fit, (; x = _FZ_XNEW); frozen = state)
    @test design.columns[:x] == _FZ_XNEW
    @test design.columns[:x_mean] == mean(_FZ_X)   # not the design's mean
    # refused: data the program reads is required (bind_data contract)
    @test_throws ContractValidationError bind_data(fit, (; y = _FZ_YNEW); frozen = state)
end

@testset "frozen definitions: refusals" begin
    fit = _fz_fit(_FZ_STANDARDIZED)
    state = frozen_values(fit, (:x_mean, :x_sd))
    # refused: a computed definition supplied as plain data could be a stale
    # override; freezing is the explicit route (snag rkppl-bind-froze-da223711)
    @test _fz_refused(() -> bind_data(fit, (; x = _FZ_XNEW, x_mean = 6.5, x_sd = 3.6)),
        "collide with raw columns")
    # refused: frozen and supplied at once leaves two values for one name
    @test _fz_refused(() -> bind_data(fit, (; x = _FZ_XNEW, x_mean = 6.5); frozen = state),
        "frozen and also supplied as data")
    # refused: a definition reading a parameter has no value apart from it
    interval = _fz_fit(_FZ_INTERVAL)
    @test any(d -> d.name === :mu, interval.assignments)
    @test _fz_refused(() -> frozen_values(interval, :mu), "reads a parameter")
    @test _fz_refused(() -> bind_data(interval, (; x = _FZ_XNEW);
        frozen = FrozenValues((; mu = [1.0]), (;))), "reads a parameter")
    # refused: nothing to freeze
    @test _fz_refused(() -> frozen_values(fit, :nope), "defines no `nope`")
    @test _fz_refused(() -> bind_data(fit, (; x = _FZ_XNEW);
        frozen = FrozenValues((; nope = 1.0), (;))), "defines no `nope`")
    unbound = lower_rkppl(_FZ_STANDARDIZED, (:x, :x_fit, :y); conditioned = (:y,),
        mod = @__MODULE__)
    @test _fz_refused(() -> frozen_values(unbound, :x_mean), "bound plan")
end

# A frozen whole value the graph keeps (a NamedTuple of fitted geometry, not
# a column) sizes the program: array extents, an external law's dimension and
# its host-side arguments, and a Dirichlet concentration read the frozen
# value, never its omitted fit-role input. Snag frozen-value-com-ce8957be: an
# indexed read (`x_fit[1]`) of the absent input failed, and an unindexed one
# replayed only because the absent stand-in answers its recorded shape.
struct _FzIdentityVector{N}
    n::N
end
@kernel _fz_identity_coordinates(u, shape, n) = begin
    return u
end
@kernel _fz_zero_jacobian(u, shape, n) = begin
    return 0.0
end
ReactiveKernelsPPL.sampling_geometry(::Type{_FzIdentityVector}, args, shape) =
    ParameterGeometry(isempty(shape) ? (args[1],) : shape, args[1]; support = :real,
        constrain = _fz_identity_coordinates, unconstrain = _fz_identity_coordinates,
        logjac = _fz_zero_jacobian)
ReactiveKernelsPPL.sampling_logdensity(::_FzIdentityVector, w) = -sum(abs2, w) / 2
_fz_support(v) = (; geometry = (; n = length(v)))
_fz_value_support(v) = (; n = round(Int, maximum(v)))
_fz_concentration(v) = (; alpha = fill(1.5, length(v)))
@rkppl _fz_field(geometry, picks) = begin
    z[1:geometry.n] ~ _FzIdentityVector(geometry.n)
    return z[picks]
end
const _FZ_SIZED = [
    # An external law sized through a submodel, from an indexed fit input.
    (quote
        support = _fz_support(x_fit[1])
        field ~ _fz_field(support.geometry, picks)
        y .~ Normal.(field, 0.2)
    end, [[0.1, 0.2, 0.3]], :support),
    # An ordinary declared array, same value.
    (quote
        support = _fz_support(x_fit[1])
        z[1:support.geometry.n] .~ Normal(0, 1)
        y .~ Normal.(z[picks], 0.2)
    end, [[0.1, 0.2, 0.3]], :support),
    # An unindexed read whose extent depends on the input's values.
    (quote
        support = _fz_value_support(x_fit)
        z[1:support.n] .~ Normal(0, 1)
        y .~ Normal.(z[picks], 0.2)
    end, [1.0, 2.0, 3.0], :support),
    # A Dirichlet concentration (its length and its values).
    (quote
        conc = _fz_concentration(x_fit[1])
        w ~ Dirichlet(conc.alpha)
        y .~ Normal.(w[picks], 0.2)
    end, [[0.1, 0.2, 0.3]], :conc),
]

@testset "frozen definitions: a frozen whole value sizes the program" begin
    for (src, x_fit, name) in _FZ_SIZED
        data = (; x_fit, picks = [1, 3], y = [0.2, 0.4])
        fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
        state = frozen_values(fit, name)
        design = (; picks = [3], y = [0.4])
        reference = bind_data(fit, (; design..., x_fit))
        built = build_kernel(reference)
        u = 0.3 .* sin.(1:built.layout.total) .- 0.1
        lowered = lower_rkppl(src, design; conditioned = (:y,), mod = @__MODULE__,
            frozen = state)
        ReactiveKernelsPPL._STRUCTURAL_CACHE_CHECK[] = true
        replays = try
            # Lowered without the training data, and the fit rebound.
            (bind_data(lowered, design), bind_data(fit, design; frozen = state))
        finally
            ReactiveKernelsPPL._STRUCTURAL_CACHE_CHECK[] = false
        end
        for replay in replays
            @test ReactiveKernelsPPL._frozen_graph_names(replay) == [name]
            @test !ReactiveKernelsPPL._supplied(replay.columns[:x_fit])
            own = build_kernel(replay)
            @test own.program == built.program
            for preset in (:sampler, :prior)
                @test isequal(_fz_eval(prepare_query(own, replay, preset), u),
                    _fz_eval(prepare_query(built, reference, preset), u))
            end
            @test isequal(constrain(own.layout, u), constrain(built.layout, u))
            @test unconstrain(own.layout, constrain(own.layout, u)) ≈ u
        end
    end
end

@testset "frozen definitions: column-bound frozen values stay inputs in C++ and JAX" begin
    fit = _fz_fit(_FZ_STANDARDIZED)
    state = frozen_values(fit, (:x_mean, :x_sd))
    design = bind_data(fit, (; x = _FZ_XNEW, y = _FZ_YNEW); frozen = state)
    built = build_kernel(design)
    # Raw and full entry_data keep frozen columns as inputs and never ask for absent x_fit.
    raw = entry_data(built, design; derived = false)
    @test keys(raw) == (:x, :x_mean, :x_sd, :y)
    @test raw.x_mean == mean(_FZ_X) && raw.x_sd == std(_FZ_X)
    # The full record adds what the data entry prepares, here the standardized `x`.
    full = entry_data(built, design; derived = true)
    @test keys(full) == (keys(raw)..., :z)
    @test NamedTuple{keys(raw)}(full) == raw
    @test full.z ≈ (_FZ_XNEW .- mean(_FZ_X)) ./ std(_FZ_X)
    # C++ sampler entry emits cleanly with frozen columns as inputs and without absent x_fit.
    cpp_lp = ReactiveKernels.cpp_source(built, design; want = :sampler, name = :fz_lp)
    @test occursin("rk_x_mean", cpp_lp) && occursin("rk_x_sd", cpp_lp)
    @test !occursin("rk_x_fit", cpp_lp)
    @test !occursin("x_fit", ReactiveKernels.cpp_header(cpp_lp))
    # JAX prepare_data takes the frozen columns as inputs and never asks for absent x_fit.
    src = jax_source(built, design)
    prepare = only(f for f in src.functions if f.name == "prepare_data")
    prepare_inputs = first.(prepare.inputs)
    @test "x_mean" in prepare_inputs && "x_sd" in prepare_inputs
    @test !("x_fit" in prepare_inputs)
    @test occursin("UNTRANSLATED = {}", string(src))
    # Freezing only x_mean while keeping an unfrozen bind-time definition (x_sd2 from x)
    # keeps x_mean as a raw input and leaves the unfrozen definition derived.
    partial_src = quote
        x_mean = _fz_fit_mean(x_fit)
        x_scale = _fz_fit_sd(x)
        a ~ Normal(0, 5)
        sigma ~ Exponential(1.0)
        y .~ Normal.(a .+ (x .- x_mean) ./ x_scale, sigma)
    end
    pfit = _fz_fit(partial_src)
    pstate = frozen_values(pfit, :x_mean)
    pdesign = bind_data(pfit, (; x = _FZ_XNEW, y = _FZ_YNEW); frozen = pstate)
    pbuilt = build_kernel(pdesign)
    praw = entry_data(pbuilt, pdesign; derived = false)
    pfull = entry_data(pbuilt, pdesign; derived = true)
    @test keys(praw) == (:x, :x_mean, :y)
    # Last, the unnamed standardized `x` the split prepares for the likelihood.
    @test keys(pfull)[1:(end - 1)] == (:x, :x_mean, :y, :x_scale)
    @test last(pfull) ≈ (_FZ_XNEW .- mean(_FZ_X)) ./ std(_FZ_XNEW)
    @test pfull.x_scale ≈ std(_FZ_XNEW)
    psrc = jax_source(pbuilt, pdesign)
    pprep = only(f for f in psrc.functions if f.name == "prepare_data")
    @test "x_mean" in first.(pprep.inputs) && !("x_fit" in first.(pprep.inputs))
    @test !("x_scale" in first.(pprep.inputs))
end
