using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Statistics, Test
using Random: Xoshiro

# Absent observations (snag rkppl-bind-a-des-e6cfca75; user pick on design
# decision `1spnf7v`: omit the value). A binding that supplies no value for
# an observation binds the same program, leaving that value out of every
# query's inputs: values that do not read it evaluate on the graph built
# from a binding that supplied it, and queries reading it are refused,
# naming it. A prediction design binds without placeholder responses.

const _AO_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
_ao_x(n) = collect(range(-1.2, 1.5; length = n))
_ao_prepare(built, plan, want) = ReactiveKernelsPPL._prepare_wants(built, plan, want)
_ao_eval(q, u) = Base.invokelatest(q, u)
_ao_refused(f, name) = try
    f()
    false
catch e
    msg = sprint(showerror, e)
    e isa ContractValidationError && occursin(Regex("leaves .*`$name`.* absent"), msg)
end

const _AO_REPORTER = quote
    a ~ Normal(0, 1); b ~ Normal(0, 1); s ~ Exponential(1)
    xc = Statistics.mean(x_fit); xs = Statistics.std(x_fit)
    z = (x .- xc) ./ xs
    mu = a .+ b .* z
    y .~ Normal.(mu, s)
end

@testset "absent observations: a prediction design on the retained graph" begin
    X = _ao_x(9)
    Y = 0.4 .+ 0.9 .* X .+ 0.05 .* sin.(1:9)
    data = Dict{Symbol,Any}(:x => X, :x_fit => X, :y => Y)
    fit = bind_data(lower_rkppl(_AO_REPORTER, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    for (rows, label) in ((2:5, "design rows"), (3:3, "one row"), (1:9, "every row"))
        design = Dict{Symbol,Any}(:x => X[rows], :x_fit => X)
        before = deepcopy(design)
        d = bind_data(fit, design)
        @test design == before                       # caller data untouched
        @test ReactiveKernelsPPL._absent_observations(d) == [:y]
        for (a, b, s) in ((0.3, -0.7, 0.8), (-1.1, 0.4, 2.5))
            u = unconstrain(built.layout, (; a, b, s))
            mu = a .+ b .* (X[rows] .- mean(X)) ./ std(X)
            @test _ao_eval(_ao_prepare(built, d, (:mu,)), u) ≈ mu rtol = 1e-12
            obs = _ao_eval(prepare_query(built, d, :observations), u)
            @test obs.y.location ≈ mu rtol = 1e-12
            @test obs.y.scale ≈ s rtol = 1e-12
            @test _ao_eval(prepare_query(built, d, :prior), u) ≈
                logpdf(Normal(0, 1), a) + logpdf(Normal(0, 1), b) +
                logpdf(Exponential(1), s) rtol = 1e-12
            @test _ao_eval(prepare_query(built, d, :log_jacobian), u) ≈ log(s) rtol = 1e-12
        end
        for preset in (:sampler, :likelihood, :pointwise)
            @test _ao_refused(() -> prepare_query(built, d, preset), :y)
        end
        u0 = unconstrain(built.layout, (; a = 0.1, b = 0.2, s = 1.0))
        @test _ao_refused(() -> prepare_sampler(built, d, u0; backend = _AO_BACKEND), :y)
        @test _ao_refused(() -> prepare_cell_query(built, d, :y), :y)
        @test _ao_refused(() -> prepare_cell_sampler(built, d, :y, u0; backend = _AO_BACKEND), :y)
    end
end

@testset "absent observations: every spelling binds the same program" begin
    X = _ao_x(7)
    Y = sin.(X)
    data = Dict{Symbol,Any}(:x => X, :x_fit => X, :y => Y)
    fit = bind_data(lower_rkppl(_AO_REPORTER, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    design = Dict{Symbol,Any}(:x => X[1:4], :x_fit => X)
    m = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1); s ~ Exponential(1)
        xc = Statistics.mean(x_fit); xs = Statistics.std(x_fit)
        z = (x .- xc) ./ xs
        mu = a .+ b .* z
        y .~ Normal.(mu, s)
    end
    spellings = (
        "rebinding the fit" => bind_data(fit, design),
        "names-only lowering" => bind_data(lower_rkppl(_AO_REPORTER, (:x, :x_fit);
            conditioned = (:y,), mod = @__MODULE__), design),
        "value lowering" => bind_data(lower_rkppl(_AO_REPORTER, design;
            conditioned = (:y,), mod = @__MODULE__), design),
        "model lowering with the response conditioned" => bind_data(
            lower_rkppl(m, design; conditioned = (:y,)), design),
    )
    u = unconstrain(built.layout, (; a = 0.2, b = -0.5, s = 1.3))
    expected = 0.2 .+ -0.5 .* (X[1:4] .- mean(X)) ./ std(X)
    for (label, d) in spellings
        @testset "$label" begin
            @test _ao_eval(prepare_query(built, d, :observations), u).y.location ≈ expected rtol = 1e-12
            @test _ao_refused(() -> prepare_query(built, d, :sampler), :y)
        end
    end
    # The model call observes once the response is supplied, as before.
    @test _ao_eval(prepare_query(built, m(; x = X, x_fit = X) | (; y = Y), :sampler), u) ≈
        _ao_eval(prepare_query(built, fit, :sampler), u) rtol = 1e-12
    # A model call that omits the response does not condition on it. That is
    # another program: nothing is observed, so no site reaches a likelihood
    # term and none is a coordinate (roles from the activity analysis).
    unobserved = bind_data(m(; x = X[1:4], x_fit = X))
    @test isempty(ReactiveKernelsPPL._absent_observations(unobserved))
    @test assign_layout(unobserved).total == 0
    roles = authored_roles(unobserved)
    @test isempty(roles.observed) && isempty(roles.fitted)
    @test roles.generated == [:a, :b, :s, :mu, :y]
    # Its predictor at given parameter values is a generated definition.
    @test prepare_generated(unobserved)((; a = 0.2, b = -0.5, s = 1.3), Xoshiro(1)).mu ≈
        expected rtol = 1e-12
end

# The scalar `s` was filled over the rows of `q` first, so this location read
# `q` and a design without it was refused (snag rkppl-scalar-sum-d30ec8ab).
@testset "absent observations: a scalar beside a vector does not read them" begin
    model = quote
        b ~ Normal(0, 1); s = exp(b)
        w[axes(X, 2)] .~ Normal.(b, 1)
        q .~ Normal.(X * w .+ s, 0.5)
    end
    design(n) = [cos(i * j) for i in 1:n, j in 1:2]
    data = Dict{Symbol,Any}(:X => design(4), :q => [0.1, 0.2, 0.3, 0.4])
    fit = bind_data(lower_rkppl(model, data; conditioned = (:q,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    identity_of(plan) =
        ReactiveKernelsPPL._program_identity(kernel_expr(plan, assign_layout(plan)))
    b, w = 0.1, [-0.3, 0.4]
    u = unconstrain(built.layout, (; b, w))
    for n in (0, 1, 4, 7)
        d = bind_data(fit, Dict{Symbol,Any}(:X => design(n)))
        @test ReactiveKernelsPPL._absent_observations(d) == [:q]
        @test ReactiveKernelsPPL._same_program(identity_of(fit), identity_of(d))
        location = _ao_eval(prepare_query(built, d, :observations), u).q.location
        @test length(location) == n
        @test location ≈ design(n) * w .+ exp(b) rtol = 1e-12
        @test _ao_refused(() -> prepare_query(built, d, :sampler), :q)
    end
end

@testset "absent observations: building from a binding without its response" begin
    X = _ao_x(6)
    Y = 0.2 .- X
    data = Dict{Symbol,Any}(:x => X, :x_fit => X, :y => Y)
    fit = bind_data(lower_rkppl(_AO_REPORTER, data; conditioned = (:y,), mod = @__MODULE__), data)
    design = bind_data(fit, Dict{Symbol,Any}(:x => X[2:3], :x_fit => X))
    absent_built = build_kernel(design)
    own = build_kernel(fit)
    @test coordinate_names(absent_built.layout) == coordinate_names(own.layout)
    u = unconstrain(own.layout, (; a = -0.4, b = 0.9, s = 0.7))
    # The fit binding is the same program: its posterior on the graph built
    # without the response equals its own build's.
    @test _ao_eval(prepare_query(absent_built, fit, :sampler), u) ≈
        _ao_eval(prepare_query(own, fit, :sampler), u) rtol = 1e-12
    # Supplying the response again rebinds it as an observation.
    rebound = bind_data(design, data)
    @test isempty(ReactiveKernelsPPL._absent_observations(rebound))
    @test _ao_eval(prepare_query(own, rebound, :sampler), u) ≈
        _ao_eval(prepare_query(own, fit, :sampler), u) rtol = 1e-12
end

@testset "absent observations: ordinary Reverse gradients of the available values" begin
    X = _ao_x(8)
    data = Dict{Symbol,Any}(:x => X, :x_fit => X, :y => cos.(X))
    fit = bind_data(lower_rkppl(_AO_REPORTER, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    d = bind_data(fit, Dict{Symbol,Any}(:x => X[1:3], :x_fit => X))
    u = unconstrain(built.layout, (; a = 0.6, b = -0.3, s = 1.7))
    ad = prepare_query_ad(prepare_ad, built, d, :prior, _AO_BACKEND, u)
    value, g = ad_value_and_gradient!(ad, zeros(length(u)), u)
    nt = constrain(built.layout, u)
    @test value ≈ logpdf(Normal(0, 1), nt.a) + logpdf(Normal(0, 1), nt.b) +
        logpdf(Exponential(1), nt.s) rtol = 1e-12
    # d/du of log p(a) + log p(b) + log p(exp(u3)) (Exponential(1): -s).
    names = string.(coordinate_names(built.layout))
    @test g[findfirst(==("a"), names)] ≈ -nt.a rtol = 1e-12
    @test g[findfirst(==("b"), names)] ≈ -nt.b rtol = 1e-12
    @test g[findfirst(==("s"), names)] ≈ -nt.s rtol = 1e-12
end

@testset "absent observations: response families and shapes" begin
    X = _ao_x(8)
    cases = (
        (name = "Poisson counts", src = quote
            a ~ Normal(0, 1); b ~ Normal(0, 1)
            eta = a .+ b .* x
            y .~ Poisson.(exp.(eta))
        end, fit = Dict{Symbol,Any}(:x => X, :y => [0, 2, 1, 4, 0, 3, 1, 2]),
            design = Dict{Symbol,Any}(:x => X[1:3]), value = :eta,
            oracle = (nt, d) -> nt.a .+ nt.b .* d[:x]),
        (name = "Bernoulli Bool", src = quote
            a ~ Normal(0, 1); b ~ Normal(0, 1)
            eta = a .+ b .* x
            y .~ Bernoulli.(logistic.(eta))
        end, fit = Dict{Symbol,Any}(:x => X, :y => Bool[1, 0, 1, 1, 0, 0, 1, 0]),
            design = Dict{Symbol,Any}(:x => X[2:6]), value = :eta,
            oracle = (nt, d) -> nt.a .+ nt.b .* d[:x]),
        (name = "Binomial with trials", src = quote
            a ~ Normal(0, 1)
            eta = a .+ x
            y .~ Binomial.(n, logistic.(eta))
        end, fit = Dict{Symbol,Any}(:x => X, :n => fill(5, 8), :y => [0, 5, 2, 3, 1, 4, 2, 2]),
            design = Dict{Symbol,Any}(:x => X[1:2], :n => [4, 6]), value = :eta,
            oracle = (nt, d) -> nt.a .+ d[:x]),
        (name = "factor gather", src = quote
            a ~ Normal(0, 1); s ~ Exponential(1)
            c[levels(g)] .~ Normal.(0, 1)
            mu = a .+ c[g]
            y .~ Normal.(mu, s)
        end, fit = Dict{Symbol,Any}(:g => repeat(1:3, 3)[1:8], :y => X),
            design = Dict{Symbol,Any}(:g => [3, 1, 3, 2]), value = :mu,
            oracle = (nt, d) -> nt.a .+ nt.c[d[:g]]),
        (name = "ordered logistic", src = quote
            b ~ Normal(0, 1)
            cuts ~ Ordered(Normal(0, 1), 2)
            eta = b .* x
            y .~ OrderedLogistic.(eta, Ref(cuts))
        end, fit = Dict{Symbol,Any}(:x => X, :y => [1, 3, 2, 2, 1, 3, 3, 2]),
            design = Dict{Symbol,Any}(:x => X[4:5]), value = :eta,
            oracle = (nt, d) -> nt.b .* d[:x]),
        (name = "@plate cell over the response", src = quote
            a ~ Normal(0, 1); s ~ Exponential(1)
            @plate for i in eachindex(y)
                y[i] ~ Normal(a + sqrt(abs(x[i])), s)
            end
        end, fit = Dict{Symbol,Any}(:x => X, :y => X .^ 2),
            design = Dict{Symbol,Any}(:x => X[1:5]), value = nothing, oracle = nothing),
        (name = "@plate cell over another array", src = quote
            a ~ Normal(0, 1); s ~ Exponential(1)
            @plate for i in eachindex(x)
                r[i] = a + x[i]
                y[i] ~ Normal(r[i], s)
            end
        end, fit = Dict{Symbol,Any}(:x => X, :y => X .+ 0.1),
            design = Dict{Symbol,Any}(:x => X[2:4]), value = :r,
            oracle = (nt, d) -> nt.a .+ d[:x]),
        (name = "joint outcomes", src = quote
            a1 ~ Normal(0, 1); a2 ~ Normal(0, 1)
            sd[1:2] .~ Exponential.(1)
            C ~ LKJCholesky(2, 2)
            L = sd .* C
            mu1 = a1 .+ x
            mu2 = a2 .- x
            eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))
        end, fit = Dict{Symbol,Any}(:x => X, :y1 => sin.(X), :y2 => cos.(X)),
            design = Dict{Symbol,Any}(:x => X[1:3]), value = :mu2,
            oracle = (nt, d) -> nt.a2 .- d[:x]),
    )
    for c in cases
        @testset "$(c.name)" begin
            observed = Tuple(k for k in (:y, :y1, :y2) if haskey(c.fit, k))
            fit = bind_data(lower_rkppl(c.src, c.fit; conditioned = observed,
                mod = @__MODULE__), c.fit)
            built = build_kernel(fit)
            d = bind_data(fit, c.design)
            @test ReactiveKernelsPPL._absent_observations(d) == collect(observed)
            u = [0.1 * i - 0.35 for i in 1:built.layout.total]
            @test _ao_eval(prepare_query(built, d, :prior), u) ≈
                _ao_eval(prepare_query(built, fit, :prior), u) rtol = 1e-12
            @test _ao_eval(prepare_query(built, d, :log_jacobian), u) ≈
                _ao_eval(prepare_query(built, fit, :log_jacobian), u) rtol = 1e-12
            @test _ao_refused(() -> prepare_query(built, d, :likelihood), first(observed))
            if c.value !== nothing
                nt = constrain(built.layout, u)
                @test _ao_eval(_ao_prepare(built, d, (c.value,)), u) ≈ c.oracle(nt, c.design) rtol = 1e-12
            end
        end
    end
end

# Censoring, truncation and interval evidence (snag rkppl-absent-cen-9af487f3):
# an absent response has no values to check against its bounds, which still
# validate, so a prediction design with an LLOQ binds like any other.
@testset "absent observations: censored, truncated and interval evidence" begin
    X = _ao_x(8)
    Y = [0.3, 0.5, -0.2, 1.1, 0.9, 0.0, 0.4, 0.8]
    rows = 2:5
    design_mu = (nt, d) -> hcat(ones(length(d[:x])), d[:x]) * nt.b
    affine_mu = (nt, d) -> nt.a .+ nt.c .* d[:x]
    cases = (
        (name = "censored below, a design matrix", src = quote
            X_mu = hcat(ones(length(x)), x)
            b[axes(X_mu, 2)] .~ Normal.(0, 1)
            mu = X_mu * b
            y .~ censored.(Normal.(mu, 1.0), lo, Inf)
        end, y = Y, bounds = Dict{Symbol,Any}(:lo => fill(-0.5, 8)), oracle = design_mu),
        (name = "censored on both sides, literal bounds", src = quote
            a ~ Normal(0, 1); c ~ Normal(0, 1)
            mu = a .+ c .* x
            y .~ censored.(Normal.(mu, 1.0), -0.5, 1.5)
        end, y = Y, bounds = Dict{Symbol,Any}(), oracle = affine_mu),
        (name = "censored below a sampled bound", src = quote
            a ~ Normal(0, 1); c ~ Normal(0, 1); l ~ Normal(-1, 0.3)
            mu = a .+ c .* x
            y .~ censored.(Normal.(mu, 1.0), l, Inf)
        end, y = Y, bounds = Dict{Symbol,Any}(), oracle = affine_mu),
        (name = "truncated", src = quote
            a ~ Normal(0, 1); c ~ Normal(0, 1)
            mu = a .+ c .* x
            y .~ truncated.(Normal.(mu, 1.0), lo, Inf)
        end, y = Y, bounds = Dict{Symbol,Any}(:lo => fill(-0.5, 8)), oracle = affine_mu),
        (name = "interval censored", src = quote
            a ~ Normal(0, 1); c ~ Normal(0, 1)
            mu = a .+ c .* x
            y .~ interval_censored.(Normal.(mu, 1.0), hi)
        end, y = Y, bounds = Dict{Symbol,Any}(:hi => Y .+ 1.0), oracle = affine_mu),
        (name = "censored counts", src = quote
            a ~ Normal(0, 1); c ~ Normal(0, 1)
            mu = a .+ c .* x
            y .~ censored.(Poisson.(exp.(mu)), 0, hi)
        end, y = [0, 1, 2, 3, 1, 0, 2, 3], bounds = Dict{Symbol,Any}(:hi => fill(3, 8)),
            oracle = affine_mu),
    )
    for k in cases
        @testset "$(k.name)" begin
            data = Dict{Symbol,Any}(:x => X, :y => k.y, k.bounds...)
            fit = bind_data(lower_rkppl(k.src, data; conditioned = (:y,), mod = @__MODULE__), data)
            built = build_kernel(fit)
            design = Dict{Symbol,Any}(:x => X[rows], (b => v[rows] for (b, v) in k.bounds)...)
            before = deepcopy(design)
            d = bind_data(fit, design)
            @test design == before
            @test ReactiveKernelsPPL._absent_observations(d) == [:y]
            supplied = bind_data(fit, merge(design, Dict{Symbol,Any}(:y => k.y[rows])))
            u = [0.1 * i - 0.35 for i in 1:built.layout.total]
            mu = _ao_eval(_ao_prepare(built, d, (:mu,)), u)
            @test mu == _ao_eval(_ao_prepare(built, supplied, (:mu,)), u)
            @test mu ≈ k.oracle(constrain(built.layout, u), design) rtol = 1e-12
            for preset in (:prior, :log_jacobian)
                @test _ao_eval(prepare_query(built, d, preset), u) ==
                    _ao_eval(prepare_query(built, supplied, preset), u)
            end
            for preset in (:sampler, :likelihood, :pointwise)
                @test _ao_refused(() -> prepare_query(built, d, preset), :y)
            end
            # Lowered from names alone, the design builds the fit's program.
            names = (:y, keys(design)...)
            alone = bind_data(lower_rkppl(k.src, names; conditioned = (:y,), mod = @__MODULE__), design)
            @test _ao_eval(prepare_query(build_kernel(alone), fit, :sampler), u) ≈
                _ao_eval(prepare_query(built, fit, :sampler), u) rtol = 1e-12
        end
    end
    # A censored design-product response and a censored response holding one array per index.
    others = (
        (quote
            a ~ Normal(0, 1); b[axes(Xd, 2)] .~ Normal.(0, 1); s ~ Exponential(1)
            y .~ censored.(Normal.(a .+ Xd * b, s), lo, Inf)
        end, Dict{Symbol,Any}(:Xd => hcat(X, X .^ 2), :y => Y, :lo => fill(-0.5, 8)),
            Dict{Symbol,Any}(:Xd => hcat(X, X .^ 2)[rows, :], :lo => fill(-0.5, 4))),
        (quote
            a ~ Normal(0, 1); s ~ Exponential(1)
            @plate for i in eachindex(y)
                y[i] .~ censored.(Normal.(a .+ x[i], s), lo[i], Inf)
            end
        end, Dict{Symbol,Any}(:x => [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]],
                :y => [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]], :lo => [[-1.0, -1.0], [-1.0], fill(-1.0, 3)]),
            Dict{Symbol,Any}(:x => [[0.1], [0.2, 0.3]], :lo => [[-1.0], [-1.0, -1.0]])),
    )
    for (src, data, design) in others
        fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
        built = build_kernel(fit)
        d = bind_data(fit, design)
        @test ReactiveKernelsPPL._absent_observations(d) == [:y]
        u = [0.1 * i - 0.35 for i in 1:built.layout.total]
        @test _ao_eval(prepare_query(built, d, :prior), u) ==
            _ao_eval(prepare_query(built, fit, :prior), u)
        @test _ao_refused(() -> prepare_query(built, d, :likelihood), :y)
    end
    # The bounds of an absent response still validate.
    src = quote
        a ~ Normal(0, 1)
        y .~ censored.(Normal.(a .+ x, 1.0), lo, hi)
    end
    plan = lower_rkppl(src, (:x, :lo, :hi, :y); conditioned = (:y,), mod = @__MODULE__)
    @test_throws "lower ≤ upper" bind_data(plan,
        Dict{Symbol,Any}(:x => X, :lo => fill(1.0, 8), :hi => fill(0.0, 8)))
    @test_throws "finite numerics" bind_data(plan,
        Dict{Symbol,Any}(:x => X, :lo => fill(NaN, 8), :hi => fill(2.0, 8)))
    src = quote
        a ~ Normal(0, 1)
        y .~ interval_censored.(Normal.(a .+ x, 1.0), hi)
    end
    plan = lower_rkppl(src, (:x, :hi, :y); conditioned = (:y,), mod = @__MODULE__)
    # refused: a NaN upper end bounds nothing (rkppl-use §9: only `Inf` removes it)
    @test_throws "finite numerics" bind_data(plan, Dict{Symbol,Any}(:x => X, :hi => fill(NaN, 8)))
    # An `Inf` upper end removes the bound (right censoring).
    @test bind_data(plan, Dict{Symbol,Any}(:x => X, :hi => fill(Inf, 8))).columns[:y] isa
        ReactiveKernelsPPL._Absent
end

_ao_shift_cells(t, a) = [a .+ ti for ti in t]

@testset "absent observations: one array per index" begin
    X = [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]]
    Y = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]
    # Data read per index (`x[i]`) give each index's cell its shape.
    src = quote
        a ~ Normal(0, 1); s ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(a .+ x[i], s)
        end
    end
    fit = bind_data(lower_rkppl(src, Dict{Symbol,Any}(:x => X, :y => Y);
        conditioned = (:y,), mod = @__MODULE__), Dict{Symbol,Any}(:x => X, :y => Y))
    built = build_kernel(fit)
    d = bind_data(fit, Dict{Symbol,Any}(:x => [[0.1], [0.2, 0.3]]))
    @test length(d.columns[:y]) == 2
    @test size(d.columns[:y][2]) == (2,)
    u = [0.3, -0.2]
    @test _ao_eval(prepare_query(built, d, :prior), u) ≈
        _ao_eval(prepare_query(built, fit, :prior), u) rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :sampler), :y)
    # This program computes each cell's observation arguments inside the
    # plate over the response's entries, so `:observations` reads it.
    @test _ao_refused(() -> prepare_query(built, d, :observations), :y)

    # A per-index location computed by a function: the built graph says the
    # response holds one array per index.
    src = quote
        a ~ Normal(0, 1); s ~ Exponential(1)
        loc = _ao_shift_cells(t, a)
        @plate for i in eachindex(t)
            y[i] .~ Normal.(loc[i], s)
        end
    end
    data = Dict{Symbol,Any}(:t => X, :y => Y)
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    T = [[0.5], [0.7, 0.9]]
    d = bind_data(fit, Dict{Symbol,Any}(:t => T))
    a = constrain(built.layout, u).a
    @test _ao_eval(_ao_prepare(built, d, (:loc,)), u) ≈ [a .+ ti for ti in T] rtol = 1e-12
    @test _ao_eval(prepare_query(built, d, :prior), u) ≈
        _ao_eval(prepare_query(built, fit, :prior), u) rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :likelihood), :y)
    # With no per-index data or built graph to say so, the binding it rebinds
    # says that the absent response holds one array per index, so a graph
    # built from the design is the fit's program.
    design_built = build_kernel(d)
    @test _ao_eval(prepare_query(design_built, fit, :prior), u) ≈
        _ao_eval(prepare_query(built, fit, :prior), u) rtol = 1e-12
    @test _ao_eval(prepare_query(design_built, fit, :sampler), u) ≈
        _ao_eval(prepare_query(built, fit, :sampler), u) rtol = 1e-12
    @test _ao_eval(_ao_prepare(design_built, d, (:loc,)), u) ≈ [a .+ ti for ti in T] rtol = 1e-12
end

@testset "absent observations: a conditioned declaration without its value" begin
    src = quote
        theta ~ Beta(2, 2)
        k ~ Binomial(n, theta)
    end
    fit = bind_data(lower_rkppl(src, (; n = 5, k = 2); conditioned = (:k,), mod = @__MODULE__),
        (; n = 5, k = 2))
    built = build_kernel(fit)
    d = bind_data(lower_rkppl(src, (; n = 5); conditioned = (:k,), mod = @__MODULE__), (; n = 5))
    @test ReactiveKernelsPPL._absent_observations(d) == [:k]
    u = [0.4]
    theta = constrain(built.layout, u).theta
    @test _ao_eval(prepare_query(built, d, :prior), u) ≈ logpdf(Beta(2, 2), theta) rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :likelihood), :k)
    @test _ao_refused(() -> prepare_query(built, d, :sampler), :k)
end

# Binding checks the positions an index column holds. An absent observation
# used as an index has none to check (snag bind-a-data-free-bf6cce0f).
@testset "absent observations: an index into another array" begin
    x, y = _ao_x(5), [1, 3, 2, 4, 2]
    k = [0.1, 0.2, 0.3, 0.4]
    for (label, defs) in ("a data array" => :(w = cumsum(k)),
            "a plate output" => :(@plate for j in 1:4; w[j] = a * k[j]; end))
        @testset "$label" begin
            src = quote
                a ~ Normal(0, 1); b ~ Normal(0, 1)
                y .~ Poisson.(exp.(a .+ b .* x))
                $defs
                q = sum(w[y])
            end
            plan = lower_rkppl(src, (; x, k, y); conditioned = (:y,), mod = @__MODULE__)
            fit = bind_data(plan, (; x, k, y))
            d = bind_data(plan, (; x, k))
            @test ReactiveKernelsPPL._absent_observations(d) == [:y]
            built, alone = build_kernel(fit), build_kernel(d)
            @test alone.program == built.program
            u = unconstrain(built.layout, (; a = 0.7, b = -0.4))
            @test _ao_eval(prepare_query(built, d, :prior), u) ≈
                logpdf(Normal(0, 1), 0.7) + logpdf(Normal(0, 1), -0.4) rtol = 1e-12
            @test _ao_refused(() -> prepare_query(built, d, (:q,)), :y)
            w = label == "a data array" ? cumsum(k) : 0.7 .* k
            @test only(_ao_eval(prepare_query(alone, fit, (:q,)), u)) ≈ sum(w[y]) rtol = 1e-12
        end
    end
    # refused: a supplied index outside the plate's range, as Julia refuses it
    outside = quote
        a ~ Normal(0, 1)
        y .~ Poisson.(exp.(a .+ x))
        @plate for j in 1:4; w[j] = a * j; end
        q = sum(w[y])
    end
    plan = lower_rkppl(outside, (; x, y); conditioned = (:y,), mod = @__MODULE__)
    @test_throws "`y` holds indices outside `1:4`" bind_data(plan, (; x, y = [1, 9, 2, 4, 2]))
end

@testset "absent observations: slices have the axes inferred from the law" begin
    function check_slice(stmts...; n = 7, rows = nothing)
        body = Expr(:block, :(a ~ Normal(0, 1)), :(c ~ Normal(0, 1)),
            :(y .~ Normal.(a .+ c .* x, 1.0)), stmts...)
        x = _ao_x(n)
        design = rows === nothing ? (; x) : (; x, t = cos.(1:rows))
        data = (; design..., y = sin.(x))
        conditioned = rows === nothing ? (:y,) : (:y, :t)
        plan = lower_rkppl(body, data; conditioned)
        missing_y = bind_data(plan, design)
        fit = bind_data(plan, data)
        built = build_kernel(missing_y)
        program = Base.remove_linenums!(kernel_expr(missing_y, built.layout))
        @test program == Base.remove_linenums!(kernel_expr(fit, build_kernel(fit).layout))
        @test size(missing_y.columns[:y]) == (n,)
        return (; program, built, missing_y, fit, data)
    end
    for read in (:(y[2:end]), :(y[1:6]), :(y[6:-1:1]))
        check_slice(:(t .~ Normal.(a .+ c .* $read, 1.0)); rows = 6)
    end
    check_slice(:(t .~ Normal.(a .+ y[2:end], 1.0)); rows = 6)
    check_slice(:(t .~ Normal.(a .+ y[1:3], 1.0)); rows = 3)
    check_slice(:(t .~ Normal.(a, exp.(c .* y[1:3]))); rows = 3)
    check_slice(:(w = y[1:6]), :(t .~ Normal.(a .+ c .* w, 1.0)); rows = 6)
    check_slice(:(q = sum(y[1:3])))
    check_slice(:(q = c .* y[1:3]), :(r = sum(q)))

    # The program does not specialize on the slice length. It can score
    # real observations again, but the omitted values are never query inputs.
    named(n) = check_slice(:(w = y[2:end]), :(t .~ Normal.(a .+ c .* w, 1.0));
        n, rows = n - 1)
    m = named(7)
    @test m.program == named(70).program
    @test _ao_refused(() -> prepare_query(m.built, m.missing_y, :sampler), :y)
    a, c = 0.3, -0.4
    u = unconstrain(m.built.layout, (; a, c))
    prior = logpdf(Normal(), a) + logpdf(Normal(), c)
    @test _ao_eval(prepare_query(m.built, m.missing_y, :prior), u) ≈ prior
    ad = prepare_query_ad(prepare_ad, m.built, m.fit, :sampler, _AO_BACKEND, u)
    value, g = ad_value_and_gradient!(ad, zeros(length(u)), u)
    locations = [m.data.x; m.data.y[2:end]]
    residuals = [m.data.y; m.data.t] .- (a .+ c .* locations)
    @test value ≈ prior + sum(logpdf.(Normal(), residuals))
    expected = (; a = sum(residuals) - a, c = sum(residuals .* locations) - c)
    @test g ≈ [expected[name] for name in coordinate_names(m.built.layout)]
end

_ao_log_above(v) = log.(v[v .> 0] .- 1.2)
@testset "absent observations: values computed from an absent observation" begin
    X = _ao_x(6)
    Y = 1.0 .+ X
    src = quote
        ybar = Statistics.mean(y)
        a ~ Normal(ybar, 1); s ~ Exponential(1)
        mu = a .+ x
        y .~ Normal.(mu, s)
    end
    data = Dict{Symbol,Any}(:x => X, :y => Y)
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    d = bind_data(fit, Dict{Symbol,Any}(:x => X[1:2]))
    # The private check of Normal's argument also reads ybar. Only y and
    # ybar are absent among authored inputs, and both trace back to y.
    inputs = ReactiveKernelsPPL._absent_inputs(d)
    @test filter(!ReactiveKernelsPPL._generated_value_name, inputs) == [:y, :ybar]
    @test ReactiveKernelsPPL._absent_observations(d) == [:y]
    u = unconstrain(built.layout, (; a = 0.7, s = 1.1))
    @test _ao_eval(_ao_prepare(built, d, (:mu,)), u) ≈ 0.7 .+ X[1:2] rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :prior), :y)
    # Its type and shape come from the definition: a graph built without `y`
    # is the fit's program.
    @test _ao_eval(prepare_query(build_kernel(d), fit, :sampler), u) ≈
        _ao_eval(prepare_query(built, fit, :sampler), u) rtol = 1e-12

    # So do those of a definition Julia rejects at one, the stand-in for the
    # absent values: a broadcast has its operands' axes and a number none
    # (snag bind-a-data-free-d29ed636).
    for (rhs, read) in ((:(log.(y .- 1.2)), :(Statistics.mean(q))),
            (:(sqrt(minimum(y) - 1.2)), :q),
            (:(map(v -> log(v - 1.2), y)), :(q[1])),
            (:(Int.(y ./ 2)), :(Statistics.mean(q))))
        rejecting = quote
            q = $rhs
            m = $read
            a ~ Normal(m, 1); s ~ Exponential(1)
            mu = a .+ x
            y .~ Normal.(mu, s)
        end
        data = Dict{Symbol,Any}(:x => X, :y => 2.0 .* (1:6))
        fit = bind_data(lower_rkppl(rejecting, data; conditioned = (:y,), mod = @__MODULE__), data)
        built = build_kernel(fit)
        d = bind_data(fit, Dict{Symbol,Any}(:x => X[1:2]))
        @test ReactiveKernelsPPL._absent_observations(d) == [:y]
        u = unconstrain(built.layout, (; a = 0.7, s = 1.1))
        @test _ao_eval(_ao_prepare(built, d, (:mu,)), u) ≈ 0.7 .+ X[1:2] rtol = 1e-12
        @test _ao_refused(() -> prepare_query(built, d, :prior), :y)
        @test _ao_eval(prepare_query(build_kernel(d), fit, :sampler), u) ≈
            _ao_eval(prepare_query(built, fit, :sampler), u) rtol = 1e-12
    end
    # refused: only the values of `y` tell how many it selects, and the
    # program reads that size (the shape of an absent value, above)
    opaque = quote
        q = _ao_log_above(y)
        a ~ Normal(0, 1)
        z .~ Normal.(a .+ q, 1.0)
        y .~ Normal.(a .+ x, 1.0)
    end
    data = Dict{Symbol,Any}(:x => X, :y => 2.0 .* (1:6), :z => X)
    fit = bind_data(lower_rkppl(opaque, data; conditioned = (:y, :z), mod = @__MODULE__), data)
    @test_throws "Supply `y`" bind_data(fit, Dict{Symbol,Any}(:x => X, :z => X))

    # A program shape read from an absent observation cannot be known.
    ordinal = quote
        b ~ Normal(0, 1)
        cuts ~ Ordered(Normal(0, 1), length(levels(y)) - 1)
        y .~ OrderedLogistic.(b .* x, Ref(cuts))
    end
    plan = lower_rkppl(ordinal, (:x, :y); conditioned = (:y,), mod = @__MODULE__)
    err = try
        bind_data(plan, Dict{Symbol,Any}(:x => X))
        nothing
    catch e
        e
    end
    @test err !== nothing && occursin("`y` is absent", sprint(showerror, err))
    # Rebinding a binding that sized it keeps that size: the same program.
    data = Dict{Symbol,Any}(:x => X, :y => [1, 2, 3, 1, 2, 3])
    sized = bind_data(plan, data)
    d = bind_data(sized, Dict{Symbol,Any}(:x => X[1:3]))
    @test only(d.vector_parameters).size == 2
    built = build_kernel(sized)
    u = [0.3, -0.2, 0.4]
    @test _ao_eval(prepare_query(built, d, :prior), u) ≈
        _ao_eval(prepare_query(built, sized, :prior), u) rtol = 1e-12
end

_ao_part(groups, cells) = [findall(==(c), groups) for c in cells]
_ao_gather(values, rows) = [values[r] for r in rows]
_ao_code(values, levels) = [findfirst(isequal(v), levels) for v in values]

# A derived response's raw data (snag rkppl-derived-re-79a3a684): a response
# the graph gathers from data only it reads is absent when a design omits
# that data, exactly as a response bound as data is.
@testset "absent observations: the raw data of a derived response" begin
    src = quote
        a ~ Normal(0, 1); s ~ Exponential(1)
        rows = _ao_part(g, cells)
        @plate for i in eachindex(cells)
            loc[i] = a .* x[rows[i]]
        end
        y = _ao_gather(yraw, rows)
        @plate for i in eachindex(y)
            y[i] .~ Normal.(loc[i], s)
        end
    end
    data = Dict{Symbol,Any}(:g => ["a", "b", "b", "a", "a"], :cells => ["b", "empty", "a"],
        :x => [0.2, 0.1, 0.7, 0.8, 1.3], :yraw => [0.2, -0.1, 0.1, 0.3, -0.2])
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    density(a, s, d, yraw) = logpdf(Normal(0, 1), a) + logpdf(Exponential(1), s) + log(s) +
        sum(sum(logpdf.(Normal.(a .* d[:x][r], s), yraw[r]); init = 0.0)
            for r in _ao_part(d[:g], d[:cells]))
    u = unconstrain(built.layout, (; a = 0.4, s = 1.3))
    @test _ao_eval(prepare_query(built, fit, :sampler), u) ≈
        density(0.4, 1.3, data, data[:yraw]) rtol = 1e-12
    for design in (Dict{Symbol,Any}(:g => ["a", "a", "b"], :cells => ["a", "b"],
                :x => [0.3, 0.4, 0.9]),
            Dict{Symbol,Any}(:g => ["c", "b", "c", "b", "b", "a"], :cells => ["a", "b", "c", "d"],
                :x => collect(0.1:0.1:0.6)))
        before = deepcopy(design)
        d = bind_data(fit, design)
        @test design == before                       # caller data untouched
        @test ReactiveKernelsPPL._absent_observations(d) == [:y]
        rows = _ao_part(design[:g], design[:cells])
        for (a, s) in ((0.4, 1.3), (-1.2, 0.6))
            v = unconstrain(built.layout, (; a, s))
            loc = [a .* design[:x][r] for r in rows]
            @test _ao_eval(_ao_prepare(built, d, (:loc,)), v) ≈ loc rtol = 1e-12
            obs = _ao_eval(prepare_query(built, d, :observations), v)
            @test obs.y.location ≈ loc rtol = 1e-12
            @test obs.y.scale ≈ s rtol = 1e-12
            @test _ao_eval(prepare_query(built, d, :prior), v) ≈
                logpdf(Normal(0, 1), a) + logpdf(Exponential(1), s) rtol = 1e-12
        end
        for preset in (:sampler, :likelihood, :pointwise)
            @test _ao_refused(() -> prepare_query(built, d, preset), :y)
        end
        @test _ao_refused(() -> prepare_sampler(built, d, u; backend = _AO_BACKEND), :y)
        # The refusal names the data to supply: the model computes `y`.
        @test_throws "Supply `yraw`" prepare_query(built, d, :likelihood)
        # Supplying the raw data again observes the response.
        yraw = collect(range(-0.5, 0.5; length = length(design[:x])))
        rebound = bind_data(d, merge(design, Dict{Symbol,Any}(:yraw => yraw)))
        @test isempty(ReactiveKernelsPPL._absent_observations(rebound))
        @test _ao_eval(prepare_query(built, rebound, :sampler), u) ≈
            density(0.4, 1.3, design, yraw) rtol = 1e-12
    end

    # A flat response computed from its raw data through another definition,
    # also one Julia rejects at one, the stand-in for the absent raw data
    # (snag bind-a-data-free-d29ed636).
    X = _ao_x(6)
    for (rhs, lowest) in ((:(log.(ypos)), 0.0), (:(log.(ypos .- 2.5)), 2.5),
            (:(_ao_log_above(ypos .- 1.3)), 2.5))
        src = quote
            a ~ Normal(0, 1); b ~ Normal(0, 1); s ~ Exponential(1)
            mu = a .+ b .* x
            ylog = $rhs
            y = ylog .- 1.0
            y .~ Normal.(mu, s)
        end
        data = Dict{Symbol,Any}(:x => X, :ypos => lowest .+ exp.(1 .+ 0.3 .* X))
        fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
        built = build_kernel(fit)
        d = bind_data(fit, Dict{Symbol,Any}(:x => X[2:4]))
        @test ReactiveKernelsPPL._absent_observations(d) == [:y]
        v = unconstrain(built.layout, (; a = 0.2, b = -0.7, s = 0.9))
        obs = _ao_eval(prepare_query(built, d, :observations), v)
        @test obs.y.location ≈ 0.2 .- 0.7 .* X[2:4] rtol = 1e-12
        @test _ao_refused(() -> prepare_query(built, d, :likelihood), :y)
        @test _ao_eval(prepare_query(built, fit, :likelihood), v) ≈
            sum(logpdf.(Normal.(0.2 .- 0.7 .* X, 0.9), 0.3 .* X)) rtol = 1e-12
    end

    # Categories coded in the graph (an ordinal response's levels): the
    # absent response keeps the integer type the program declares.
    src = quote
        b ~ Normal(0, 1)
        eta = b .* x
        k = _ao_code(k_raw, [1, 2, 3])
        c ~ Ordered(Normal(0, 1), 2)
        k .~ OrderedLogistic.(eta, Ref(c))
    end
    direct = quote
        b ~ Normal(0, 1)
        eta = b .* x
        c ~ Ordered(Normal(0, 1), 2)
        k .~ OrderedLogistic.(eta, Ref(c))
    end
    X = _ao_x(8)
    data = Dict{Symbol,Any}(:x => X, :k_raw => [1, 2, 3, 1, 2, 3, 1, 2])
    fit = bind_data(lower_rkppl(src, data; conditioned = (:k,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    d = bind_data(fit, Dict{Symbol,Any}(:x => X[1:3]))
    @test ReactiveKernelsPPL._absent_observations(d) == [:k]
    v = [0.7, 0.1, 0.4]
    @test _ao_eval(_ao_prepare(built, d, (:eta,)), v) ≈
        constrain(built.layout, v).b .* X[1:3] rtol = 1e-12
    @test _ao_eval(prepare_query(built, d, :prior), v) ≈
        _ao_eval(prepare_query(built, fit, :prior), v) rtol = 1e-12
    @test _ao_refused(() -> prepare_query(built, d, :sampler), :k)
    @test_throws "Supply `k_raw`" prepare_query(built, d, :sampler)
    rebound = bind_data(d, Dict{Symbol,Any}(:x => X[1:3], :k_raw => [3, 1, 2]))
    own = bind_data(lower_rkppl(direct, (:x, :k); conditioned = (:k,), mod = @__MODULE__),
        Dict{Symbol,Any}(:x => X[1:3], :k => [3, 1, 2]))
    @test _ao_eval(prepare_query(built, rebound, :sampler), v) ≈
        _ao_eval(prepare_query(build_kernel(own), own, :sampler), v) rtol = 1e-12

    # Raw data another value reads stays required: only observation data
    # may be absent.
    src = quote
        ybar = Statistics.mean(yraw)
        a ~ Normal(ybar, 1); s ~ Exponential(1)
        y = yraw .- 0.0
        y .~ Normal.(a .+ x, s)
    end
    data = Dict{Symbol,Any}(:x => X, :yraw => 1.0 .+ X)
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    @test_throws "yraw" bind_data(fit, Dict{Symbol,Any}(:x => X[1:2]))
end

# A location whose every per-row summand the graph computes, here from a
# top-level `@scan` (`m = level .+ state`), has its rows from that summand. Its
# authored name evaluates on a design without the response, and the absent
# response takes the scan's length (snag rkppl-response-a-0d9dd693: the
# location took its rows from `y`, so the query read the absent `y`, and the
# stand-in kept one entry, so predictive laws did not fit it).
_ao_scan_source(location...) = Expr(:block,
    :(rho ~ LogNormal(0.0, 1.0)), :(level ~ Normal(0.0, 1.0)), :(b ~ Normal(0.0, 1.0)),
    :(@scan begin
        state[1] = x[1]
        for t in 2:n
            state[t] = exp(-rho) * state[t - 1] + x[t]
        end
    end),
    location..., :(y .~ Normal.(m, 1.0)))

function _ao_scan_state(rho, x)
    state = similar(x)
    state[1] = x[1]
    for t in 2:length(x)
        state[t] = exp(-rho) * state[t - 1] + x[t]
    end
    return state
end

# A location that reads a value computed from the absent observation, or the
# observation itself, has the form it has in the fit (snag
# bind-a-predictio-7a62ecde): a number computed from `y` broadcast over a
# column (`m .* x`), a vector (`b .* yc`), and another response's covariate.
@testset "absent observations: a location reading the absent observation" begin
    X = _ao_x(6)
    Y = [0.4, 1.9, 1.1, 2.6, 0.7, 3.2]
    # Whether a model reads `name`. `b` is declared only where it is read: a
    # site that reaches no likelihood is generated and has no prior density.
    reads(ex, name) = ex === name || ex isa Expr && any(a -> reads(a, name), ex.args)
    model(law, body) = Expr(:block, :(a ~ Normal(0, 1)), :(s ~ Exponential(1)),
        (any(ex -> reads(ex, :b), body) ? (:(b ~ Normal(0, 1)),) : ())..., body..., law)
    normal(body...) = model(:(y .~ Normal.(mu, s)), body)
    counts(body...) = model(:(y .~ Poisson.(exp.(mu ./ s))), body)
    m = :(m = Statistics.mean(y))
    cases = (
        ("a mean times a column", normal(m, :(mu = a .+ m .* x)), Y),
        ("a mean of a transform", normal(:(q = log.(y .+ 1.2)), :(m = Statistics.mean(q)),
            :(mu = a .+ m .* x)), Y),
        ("a mean in a nonlinear column", normal(m, :(mu = a .* exp.(-m .* x))), Y),
        ("a mean beside a sampled slope", normal(m, :(mu = a .+ b .* x .+ m .* x)), Y),
        ("an integer statistic", counts(:(m = maximum(y)), :(mu = a .+ m .* x)),
            [0, 2, 1, 4, 0, 3]),
        ("a centred vector", normal(:(yc = y .- Statistics.mean(y)), :(mu = a .+ b .* yc)), Y),
        ("a centred vector beside a column",
            normal(:(yc = y .- Statistics.mean(y)), :(mu = a .+ b .* yc .+ s .* x)), Y),
        ("a centred vector times a parameter",
            normal(:(yc = y .- Statistics.mean(y)), :(mu = a .+ b .* (yc .* s))), Y),
        ("a lagged vector", normal(:(y0 = [0.0; y[1:end-1]]), :(mu = a .+ b .* y0)), Y),
        # The stand-in counts as the storage the fit held.
        ("a vector itself", normal(:(mu = a .+ b .* y)), Y),
        ("a range itself", normal(:(mu = a .+ b .* y)), 0.5:0.5:3.0),
        ("a view itself", normal(:(mu = a .+ b .* y)), view([Y; Y], 1:6)),
    )
    for (label, src, y) in cases
        @testset "$label" begin
            data = Dict{Symbol,Any}(:y => y)
            reads(src, :x) && (data[:x] = X)
            fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
            built = build_kernel(fit)
            values = reads(src, :b) ? (; a = 0.3, s = 0.8, b = -0.7) : (; a = 0.3, s = 0.8)
            u = unconstrain(built.layout, values)
            prior = logpdf(Normal(0, 1), 0.3) + logpdf(Exponential(1), 0.8) +
                (reads(src, :b) ? logpdf(Normal(0, 1), -0.7) : 0.0)
            for rows in (1:6, 2:4)
                design = Dict{Symbol,Any}(k => v[rows] for (k, v) in data if k !== :y)
                d = bind_data(fit, design)
                @test _ao_eval(prepare_query(built, d, :prior), u) ≈ prior rtol = 1e-12
                @test _ao_refused(() -> _ao_prepare(built, d, (:mu,)), :y)
                @test _ao_refused(() -> prepare_query(built, d, :sampler), :y)
            end
            # A graph built without the response serves the fit.
            d = bind_data(fit, Dict{Symbol,Any}(k => v for (k, v) in data if k !== :y))
            @test _ao_eval(prepare_query(build_kernel(d), fit, :sampler), u) ≈
                _ao_eval(prepare_query(built, fit, :sampler), u) rtol = 1e-12
        end
    end
end

# Arithmetic over a gather by the absent observation (`a .* e[y]`) has the form
# it has in the fit, whatever stores the fit's integers (todo `0g5m5a2`). The
# program declares `y` as an `AbstractVector`, so its storage decides nothing.
@testset "absent observations: a gather by the absent observation" begin
    X = _ao_x(6)
    K = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    Y = [1, 3, 2, 4, 2, 5]
    # The likelihood reads `e` too: a declared vector it never read would be a
    # generated quantity, without coordinates or prior.
    model(body...) = Expr(:block, :(a ~ Normal(0, 1)), body...,
        :(y .~ Poisson.(exp.(a .+ e[1] .* x))), :(q = a .* e[y]), :(qs = sum(q)))
    sources = (
        ("a computed vector", model(:(e = 2 .* k)), (; a = 0.3), 0.0),
        ("a declared vector", model(:(e[1:6] .~ Normal.(0, 1))), (; a = 0.3, e = K),
            sum(logpdf.(Normal(0, 1), K))),
    )
    stored = (("a vector", Y), ("32-bit integers", Int32.(Y)), ("a range", 1:6),
        ("a view", view([9; Y], 2:7)))
    for (kind, src, values, e_prior) in sources, (label, y) in stored
        @testset "$kind, $label" begin
            given(; more...) = Dict{Symbol,Any}(:x => X, more...,
                (kind == "a computed vector" ? (:k => K,) : ())...)
            low = lower_rkppl(src, given(; y); conditioned = (:y,), mod = @__MODULE__)
            fit = bind_data(low, given(; y))
            built = build_kernel(fit)
            u = unconstrain(built.layout, values)
            prior = logpdf(Normal(0, 1), 0.3) + e_prior
            e = kind == "a computed vector" ? 2 .* K : K
            @test _ao_eval(_ao_prepare(built, fit, (:q,)), u) ≈ 0.3 .* e[y] rtol = 1e-12
            for from in (low, fit)
                d = bind_data(from, given())
                @test _ao_eval(prepare_query(built, d, :prior), u) ≈ prior rtol = 1e-12
                @test _ao_refused(() -> _ao_prepare(built, d, (:q,)), :y)
                @test _ao_refused(() -> prepare_query(built, d, :sampler), :y)
            end
            # A graph built on a vector serves the integers in other storage.
            for other in (label == "a vector" ? (6:-1:1, view([9; Y], 2:7)) : ())
                rebound = bind_data(fit, given(; y = other))
                @test _ao_eval(_ao_prepare(built, rebound, (:q,)), u) ≈
                    0.3 .* e[other] rtol = 1e-12
            end
        end
    end
end

@testset "absent observations: a second response's location reads the absent one" begin
    X = _ao_x(6)
    Y, Z = 0.3 .+ X, cos.(X)
    src = quote
        a ~ Normal(0, 1); b ~ Normal(0, 1); s ~ Exponential(1)
        mu = a .+ b .* x
        y .~ Normal.(mu, s)
        mz = b .+ a .* y
        z .~ Normal.(mz, s)
    end
    data = Dict{Symbol,Any}(:x => X, :y => Y, :z => Z)
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y, :z), mod = @__MODULE__), data)
    built = build_kernel(fit)
    u = unconstrain(built.layout, (; a = 0.3, b = -0.7, s = 0.8))
    for rows in (1:6, 2:4)
        d = bind_data(fit, Dict{Symbol,Any}(:x => X[rows]))
        @test ReactiveKernelsPPL._absent_observations(d) == [:y, :z]
        @test _ao_eval(_ao_prepare(built, d, (:mu,)), u) ≈ 0.3 .- 0.7 .* X[rows] rtol = 1e-12
        @test _ao_refused(() -> _ao_prepare(built, d, (:mz,)), :y)
    end
end

@testset "absent observations: a location computed from a scan's carried array" begin
    T = 9
    X = collect(range(0.1, 1.3; length = T))
    Y = 0.3 .+ sin.(1:T)
    cases = (
        "intercept plus the carried array" =>
            ((:(m = level .+ state),), (p, s) -> p.level .+ s),
        "scaled carried array plus a number" =>
            ((:(m = b .* state .+ 0.5),), (p, s) -> p.b .* s .+ 0.5),
        "intercept plus a call over it" =>
            ((:(m = level .+ exp.(state)),), (p, s) -> p.level .+ exp.(s)),
        "a definition over it plus a number" =>
            ((:(background = level .+ state), :(m = background .+ 0.0)),
                (p, s) -> p.level .+ s),
    )
    for (label, (location, expected)) in cases
        @testset "$label" begin
            src = _ao_scan_source(location...)
            data = Dict{Symbol,Any}(:n => T, :x => X, :y => Y)
            fit = bind_data(lower_rkppl(src, data; conditioned = (:y,),
                mod = @__MODULE__), data)
            design = bind_data(fit, Dict{Symbol,Any}(:n => T, :x => X))
            @test ReactiveKernelsPPL._absent_observations(design) == [:y]
            @test size(design.columns[:y]) == (T,)
            built = build_kernel(fit)
            for p in ((rho = 0.4, level = -0.3, b = 1.7), (rho = 2.1, level = 0.8, b = -0.6))
                u = unconstrain(built.layout, p)
                m = expected(p, _ao_scan_state(p.rho, X))
                for graph in (built, build_kernel(design))
                    @test _ao_eval(prepare_query(graph, design, (:m,)), u) ≈ m rtol = 1e-12
                    @test _ao_eval(prepare_query(graph, design, :observations), u).y.location ≈
                        m rtol = 1e-12
                    laws = predictive_laws(prepare_predictive(graph, design), u).y
                    @test size(laws) == (T,)
                    @test mean.(laws) ≈ m rtol = 1e-12
                end
                # The fit evaluates the same values and its posterior.
                @test _ao_eval(prepare_query(built, fit, (:m,)), u) ==
                    _ao_eval(prepare_query(built, design, (:m,)), u)
                @test _ao_eval(prepare_query(built, fit, :likelihood), u) ≈
                    sum(logpdf.(Normal.(m, 1.0), Y)) rtol = 1e-12
            end
            @test _ao_refused(() -> prepare_query(built, design, :sampler), :y)
            # Ordinary Reverse gradients of the fit's posterior.
            u = unconstrain(built.layout, (rho = 0.7, level = 0.2, b = 0.9))
            sampler = prepare_sampler(built, fit, u; backend = _AO_BACKEND)
            value, g = sampler_value_and_gradient!(sampler, zeros(length(u)), u)
            post = prepare_query(built, fit, :sampler)
            @test value ≈ _ao_eval(post, u) rtol = 1e-12
            h = 1e-6
            fd = [(_ao_eval(post, u .+ h .* (1:length(u) .== k)) -
                _ao_eval(post, u .- h .* (1:length(u) .== k))) / 2h for k in eachindex(u)]
            @test g ≈ fd rtol = 1e-6
        end
    end
    # The reporter's spelling: a model call that leaves the response out.
    model = @rkppl begin
        rho ~ LogNormal(0.0, 1.0)
        level ~ Normal(0.0, 1.0)
        @scan begin
            state[1] = x[1]
            for t in 2:n
                state[t] = exp(-rho) * state[t - 1] + x[t]
            end
        end
        m = level .+ state
        y .~ Normal.(m, 1.0)
    end
    # It observes nothing, so `rho` and `level` are generated quantities. The
    # location at given values of them is read from the generated draw.
    design = model(; n = T, x = X)
    @test assign_layout(bind_data(design)).total == 0
    @test prepare_generated(design)((rho = 0.5, level = 1.1), Xoshiro(1)).m ≈
        1.1 .+ _ao_scan_state(0.5, X) rtol = 1e-12
    # Conditioned without a value, the same model keeps its coordinates.
    inputs = (; n = T, x = X)
    held = bind_data(lower_rkppl(model, inputs; conditioned = (:y,)), inputs)
    built = build_kernel(held)
    u = unconstrain(built.layout, (rho = 0.5, level = 1.1))
    @test _ao_eval(prepare_query(built, held, (:m,)), u) ≈
        1.1 .+ _ao_scan_state(0.5, X) rtol = 1e-12
end

# A law argument over a design matrix (`X * b`) has `size(X, 1)` rows while
# no per-observation column carries them: the matrix is read whole by the
# product. An absent response takes those rows, so the design binds the fit's
# program and draws one value per design row (snag rkppl-absent-res-61909bf1).
@testset "absent observations: a law argument over a design-matrix product" begin
    B = [0.25, -0.4]
    fitX = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    cases = (
        "inline location" => (quote
            b[1:K] .~ Normal.(0, 1)
            y .~ Normal.(X * b, 1)
        end, [-1.0, 0.5, 2.0], X -> (mean = X * B, std = ones(size(X, 1)))),
        "assigned location" => (quote
            b[1:K] .~ Normal.(0, 1)
            eta = X * b
            y .~ Normal.(eta, 1)
        end, [-1.0, 0.5, 2.0], X -> (mean = X * B, std = ones(size(X, 1)))),
        "location plus a sampled intercept" => (quote
            b[1:K] .~ Normal.(0, 1)
            a ~ Normal(0, 1)
            y .~ Normal.(a .+ X * b, 1)
        end, [-1.0, 0.5, 2.0], X -> (mean = 0.5 .+ X * B, std = ones(size(X, 1)))),
        "log-link rate" => (quote
            b[1:K] .~ Normal.(0, 1)
            y .~ Poisson.(exp.(X * b))
        end, [1, 0, 3], X -> (mean = exp.(X * B), std = sqrt.(exp.(X * B)))),
        "scale" => (quote
            b[1:K] .~ Normal.(0, 1)
            y .~ Normal.(0, exp.(X * b))
        end, [-1.0, 0.5, 2.0], X -> (mean = zeros(size(X, 1)), std = exp.(X * B))),
    )
    for (label, (src, Y, oracle)) in cases
        @testset "$label" begin
            data = Dict{Symbol,Any}(:X => fitX, :K => 2, :y => Y)
            fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
            built = build_kernel(fit)
            u = unconstrain(built.layout, occursin("intercept", label) ?
                (; a = 0.5, b = B) : (; b = B))
            for X in ([2.0 -1.0; 0.5 3.0], [2.0 -1.0; 0.5 3.0; 1.0 1.0; -2.0 0.5; 0.0 1.0])
                n = size(X, 1)
                design = bind_data(fit, Dict{Symbol,Any}(:X => X, :K => 2))
                @test ReactiveKernelsPPL._absent_observations(design) == [:y]
                @test size(design.columns[:y]) == (n,)
                expected = oracle(X)
                for graph in (built, build_kernel(design))
                    pred = prepare_predictive(graph, design)
                    laws = predictive_laws(pred, u).y
                    @test size(laws) == (n,)
                    @test mean.(laws) ≈ expected.mean rtol = 1e-12
                    @test std.(laws) ≈ expected.std rtol = 1e-12
                    @test size(pred(u, Xoshiro(3)).y) == (n,)
                end
            end
        end
    end
    # Rows a per-observation column gives must agree with the matrix's.
    src = quote
        b[1:K] .~ Normal.(0, 1)
        y .~ Normal.(X * b .+ x, 1)
    end
    data = Dict{Symbol,Any}(:X => fitX, :x => [1.0, 2.0, 3.0], :K => 2, :y => [-1.0, 0.5, 2.0])
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    @test size(bind_data(fit, Dict{Symbol,Any}(:X => fitX[1:2, :], :x => [1.0, 2.0],
        :K => 2)).columns[:y]) == (2,)
    e = try
        bind_data(fit, Dict{Symbol,Any}(:X => fitX[1:2, :], :x => [1.0, 2.0, 3.0], :K => 2))
    catch err
        err
    end
    @test e isa ContractValidationError
    @test occursin("law argument of the absent response y has 2 rows", sprint(showerror, e))
end

# A declared array sized by a matrix computed from the absent observation
# (todo 2026-12-22T01-09-43-733-001h2nx). The program reads `size(M, 2)`. A
# design has no `M`, but the shapes of what `M` is computed from give its
# width, so the design supplies that number, and everything that does not read
# an entry of `M` evaluates on the fit's build.
@testset "absent observations: a parameter sized by a matrix computed from them" begin
    X = _ao_x(6)
    Y = 0.4 .+ 0.9 .* X .+ 0.05 .* sin.(1:6)
    model(M, declaration = quote be[axes(M, 2)] .~ Normal.(0, 1) end) = quote
        $(M.args...)
        a ~ Normal(0, 1); s ~ Exponential(1)
        $(declaration.args...)
        t ~ Normal(0, 2)
        mu = a .+ M * be .+ t
        y .~ Normal.(mu, s)
    end
    powers = quote M = [y y .^ 2] end
    cases = (
        "columns of y" => (model(powers), (; y = Y)),
        "a mean of y times data" => (model(quote m = mean(y); M = hcat(m .* x, x) end),
            (; x = X, y = Y)),
        "a range over the width" => (model(powers, quote be[1:size(M, 2)] .~ Normal.(0, 1) end),
            (; y = Y)),
        "selected columns" => (model(quote Z = [y y .^ 2 y .^ 3]; M = Z[:, 2:3] end), (; y = Y)),
        "a plate over the columns" => (quote
            M = [y y .^ 2]
            a ~ Normal(0, 1); s ~ Exponential(1)
            @plate for j in axes(M, 2)
                be[j] ~ Normal(0, 1)
            end
            t ~ Normal(0, 2)
            mu = a .+ sum(M) .* sum(be) .+ t
            y .~ Normal.(mu, s)
        end, (; y = Y)),
    )
    for (label, (src, values)) in cases
        @testset "$label" begin
            data = Dict{Symbol,Any}(pairs(values))
            fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
            built = build_kernel(fit)
            a, s, be, t = 0.3, 0.8, [0.7, -0.4], 1.1
            u = unconstrain(built.layout, (; a, s, be, t))
            prior = logpdf(Normal(0, 1), a) + logpdf(Exponential(1), s) +
                sum(logpdf.(Normal(0, 1), be)) + logpdf(Normal(0, 2), t)
            for rows in (1:6, 2:4)
                d = bind_data(fit, Dict{Symbol,Any}(k => v[rows] for (k, v) in data if k !== :y))
                @test ReactiveKernelsPPL._absent_observations(d) == [:y]
                @test _ao_eval(prepare_query(built, d, :prior), u) ≈ prior rtol = 1e-12
                got = _ao_eval(_ao_prepare(built, d, (:be, :t)), u)
                @test got[1] ≈ be && got[2] ≈ t
                @test _ao_eval(prepare_query(built, d, :log_jacobian), u) ≈ log(s) rtol = 1e-12
                @test _ao_refused(() -> _ao_prepare(built, d, (:mu,)), :y)
                @test _ao_refused(() -> prepare_query(built, d, :sampler), :y)
            end
            # The width stays a runtime input: the build serves other rows of `y`.
            more = bind_data(fit, Dict{Symbol,Any}(k => vcat(v, v) for (k, v) in data))
            @test _ao_eval(prepare_query(built, more, :prior), u) ≈ prior rtol = 1e-12
        end
    end
end

# The same width when the matrix joins the observation to other data by row, and
# when a number or a vector the model computes from that width sizes the
# parameter (todo 2026-12-22T01-58-42-994-0ndpfo5). While the design's rows are
# being worked out the observation has an unknown number of them, not one.
@testset "absent observations: sizes read through a matrix joined to data" begin
    X = _ao_x(6)
    Y = 0.4 .+ 0.9 .* X .+ 0.05 .* sin.(1:6)
    model(defs, declaration) = quote
        $(defs.args...)
        a ~ Normal(0, 1); s ~ Exponential(1)
        $(declaration.args...)
        mu = a .+ x .+ M * be
        y .~ Normal.(mu, s)
    end
    normal = quote be[axes(M, 2)] .~ Normal.(0, 1) end
    counted = quote be[1:K] .~ Normal.(0, 1) end
    simplex = quote be ~ Dirichlet(al) end
    std(be) = sum(logpdf.(Normal(0, 1), be))
    cases = (
        ("the observation beside data", quote M = hcat(y, x) end, normal, [0.7, -0.4], std),
        ("its columns beside data", quote Z = [y y .^ 2]; M = hcat(Z, x) end, normal,
            [0.7, -0.4, 0.2], std),
        ("its product with data beside data", quote M = hcat(y .* x, x) end, normal,
            [0.7, -0.4], std),
        ("a named width", quote M = [y y .^ 2]; K = size(M, 2) end, counted, [0.7, -0.4], std),
        ("a named width of joined columns", quote M = hcat(y, x); K = size(M, 2) end, counted,
            [0.7, -0.4], std),
        ("a number computed from the width", quote
            Z = [y y .^ 2]; J = size(Z, 2); K = J + 1; M = hcat(Z, x)
        end, counted, [0.7, -0.4, 0.2], std),
        ("concentrations of the width", quote M = [y y .^ 2]; al = ones(size(M, 2)) end,
            simplex, [0.3, 0.7], be -> logpdf(Dirichlet(ones(2)), be)),
        ("concentrations of a named width", quote
            M = [y y .^ 2]; K = size(M, 2); al = fill(2.0, K)
        end, simplex, [0.3, 0.7], be -> logpdf(Dirichlet([2.0, 2.0]), be)),
    )
    for (label, defs, declaration, be, law) in cases
        @testset "$label" begin
            data = Dict{Symbol,Any}(:x => X, :y => Y)
            fit = bind_data(lower_rkppl(model(defs, declaration), data;
                conditioned = (:y,), mod = @__MODULE__), data)
            built = build_kernel(fit)
            a, s = 0.3, 0.8
            u = unconstrain(built.layout, (; a, s, be))
            prior = logpdf(Normal(0, 1), a) + logpdf(Exponential(1), s) + law(be)
            for rows in (1:6, 2:4, 3:3)
                d = bind_data(fit, Dict{Symbol,Any}(:x => X[rows]))
                @test ReactiveKernelsPPL._absent_observations(d) == [:y]
                @test length(d.columns[:y]) == length(rows)
                @test _ao_eval(prepare_query(built, d, :prior), u) ≈ prior rtol = 1e-12
                @test _ao_eval(_ao_prepare(built, d, (:be,)), u) ≈ be
                @test _ao_refused(() -> _ao_prepare(built, d, (:mu,)), :y)
                @test _ao_refused(() -> prepare_query(built, d, :sampler), :y)
            end
            # With `y` back, the same build reads its values.
            again = bind_data(fit, Dict{Symbol,Any}(:x => X[2:5], :y => Y[2:5]))
            own = build_kernel(again)
            @test _ao_eval(prepare_query(built, again, :sampler), u) ≈
                _ao_eval(prepare_query(own, again, :sampler), u) rtol = 1e-12
        end
    end
end

# A size along the observation's own rows is known when other data give a design
# those rows, however the model writes it. The parameter then has the design's
# length, as it does when the design supplies the observation.
@testset "absent observations: a parameter sized by rows other data give" begin
    X = _ao_x(6)
    Y = 0.4 .+ 0.9 .* X .+ 0.05 .* sin.(1:6)
    powers, joined = quote M = [y y .^ 2] end, quote M = hcat(y, x) end
    for (label, defs, extent) in (
            ("axes of a computed matrix", powers, :(axes(M, 1))),
            ("axes of joined columns", joined, :(axes(M, 1))),
            ("a named size", quote $(powers.args...); K = size(M, 1) end, :(1:K)),
            ("a named size of joined columns", quote $(joined.args...); K = size(M, 1) end, :(1:K)),
            ("a named length", quote $(powers.args...); K = length(M) end, :(1:K)))
        @testset "$label" begin
            src = quote
                $(defs.args...)
                a ~ Normal(0, 1)
                be[$extent] .~ Normal.(0, 1)
                y .~ Normal.(a .+ x .+ sum(be), 1)
            end
            data = Dict{Symbol,Any}(:x => X, :y => Y)
            fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
            built = build_kernel(fit)
            for rows in (1:6, 2:4, 3:3)
                d = bind_data(fit, Dict{Symbol,Any}(:x => X[rows]))
                full = bind_data(fit, Dict{Symbol,Any}(:x => X[rows], :y => Y[rows]))
                n = 1 + length(rows) * (label == "a named length" ? 2 : 1)
                @test ReactiveKernelsPPL.assign_layout(d).total == n
                @test ReactiveKernelsPPL.assign_layout(full).total == n
                u = [0.1i for i in 1:n]
                @test _ao_eval(prepare_query(built, d, :prior), u) ≈
                    sum(logpdf.(Normal(0, 1), u)) rtol = 1e-12
                @test _ao_refused(() -> prepare_query(built, d, :sampler), :y)
            end
        end
    end
end

# A `@plate` over an array computed from the observation has that array's
# length: known when other data fix the rows, refused when nothing does.
@testset "absent observations: a plate over an array computed from them" begin
    X = _ao_x(6)
    Y = 0.4 .+ 0.9 .* X
    model(def, range, loc) = quote
        $def
        a ~ Normal(0, 1); s ~ Exponential(1)
        @plate for i in $range
            z[i] ~ Normal(0, 1)
        end
        mu = $loc
        y .~ Normal.(mu, s)
    end
    fitted(src, data) = bind_data(lower_rkppl(src, data; conditioned = (:y,),
        mod = @__MODULE__), data)
    for (def, range) in ((:(q = y .+ x), :(eachindex(q))), (:(M = hcat(y, x)), :(axes(M, 1))))
        data = Dict{Symbol,Any}(:x => X, :y => Y)
        fit = fitted(model(def, range, :(a .+ sum(z) .* x)), data)
        built = build_kernel(fit)
        for rows in (1:6, 2:4, 3:3)
            d = bind_data(fit, Dict{Symbol,Any}(:x => X[rows]))
            n = length(rows)
            u = unconstrain(ReactiveKernelsPPL.assign_layout(d),
                (; a = 0.3, s = 0.8, z = fill(0.2, n)))
            @test _ao_eval(prepare_query(built, d, :prior), u) ≈ logpdf(Normal(0, 1), 0.3) +
                logpdf(Exponential(1), 0.8) + n * logpdf(Normal(0, 1), 0.2) rtol = 1e-12
            @test _ao_refused(() -> prepare_query(built, d, :sampler), :y)
        end
    end
    fit = fitted(model(:(q = 2 .* y), :(eachindex(q)), :(a .+ sum(z))), Dict{Symbol,Any}(:y => Y))
    built = build_kernel(fit)
    d = bind_data(fit, Dict{Symbol,Any}())
    @test _ao_refused(() -> prepare_query(built, d, :prior), :y)
end

# A latent `@plate` over an observation has that observation's length. Without
# it nothing gives the plate its size, unless other data give the observation
# its rows: then the prior would pack one cell where the fit has one per row.
# A plate over this latent (`w`) has the same size.
@testset "absent observations: a latent plate over one" begin
    Y, T, X = [0.1, 0.2, 0.3, 0.4], [0.3, -0.6], [0.5, 1.0, 1.5, 2.0]
    cells(name, range) = :(@plate for i in $range
        $name[i] ~ Normal(0, 1)
    end)
    plates(range, more...; loc = :z) = quote
        $(cells(:z, range))
        y .~ Normal.($loc, 1)
        $(more...)
    end
    after(range) = (cells(:w, range), :(t .~ Normal.(sum(w), 1)))
    for (label, src, n) in (
            ("the plate alone", plates(:(eachindex(y))), 4),
            ("its axis", plates(:(axes(y, 1))), 4),
            ("a counted range", plates(:(1:length(y))), 4),
            ("another plate over it", plates(:(eachindex(y)), after(:(eachindex(z)))...), 8),
            ("another plate over its axis", plates(:(eachindex(y)), after(:(axes(z, 1)))...), 8))
        @testset "$label" begin
            data = n == 8 ? Dict{Symbol,Any}(:y => Y, :t => T) : Dict{Symbol,Any}(:y => Y)
            fit = bind_data(lower_rkppl(src, data; conditioned = Tuple(keys(data)),
                mod = @__MODULE__), data)
            built = build_kernel(fit)
            u = [0.1i for i in 1:n]
            prior = sum(logpdf.(Normal(0, 1), u))
            @test _ao_eval(prepare_query(built, fit, :prior), u) ≈ prior rtol = 1e-12
            without = bind_data(fit, delete!(copy(data), :y))
            for want in (:prior, :sampler)
                @test _ao_refused(() -> prepare_query(built, without, want), :y)
            end
            # Leaving out the other observation takes no size away.
            n == 8 || continue
            other = bind_data(fit, Dict{Symbol,Any}(:y => Y))
            @test _ao_eval(prepare_query(built, other, :prior), u) ≈ prior rtol = 1e-12
            @test _ao_refused(() -> prepare_query(built, other, :sampler), :t)
        end
    end
    # A size that no row of `y` decides stays known without it.
    for (setup, range) in (((:(M = [y y .^ 2]), :(K = size(M, 2))), :(1:K)),
            ((:(M = [y y .^ 2]),), :(1:size(M, 2))))
        src = quote
            $(setup...)
            $(cells(:z, range))
            y .~ Normal.(sum(z), 1)
        end
        data = Dict{Symbol,Any}(:y => Y)
        fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
        without = bind_data(fit, Dict{Symbol,Any}())
        @test _ao_eval(prepare_query(build_kernel(fit), without, :prior), [0.1, 0.2]) ≈
            sum(logpdf.(Normal(0, 1), [0.1, 0.2])) rtol = 1e-12
    end
    # A matrix observation keeps its width without its rows: a value over its
    # columns is served, the prior of a latent over its rows is not.
    for range in (:(1:size(Y, 2)), :(axes(Y, 2)))
        src = quote
            $(cells(:be, range))
            sb = sum(be)
            $(cells(:z, :(axes(Y, 1))))
            L ~ LKJCholesky(2, 2.0)
            m1 = z .+ sb
            m2 = z .- sb
            eachrow(Y) .~ MvNormalCholesky.(eachrow(hcat(m1, m2)), Ref(L))
        end
        data = Dict{Symbol,Any}(:Y => [0.1 0.2; 0.3 0.4; 0.5 0.6])
        fit = bind_data(lower_rkppl(src, data; conditioned = (:Y,), mod = @__MODULE__), data)
        built = build_kernel(fit)
        without = bind_data(fit, Dict{Symbol,Any}())
        u = [0.1i for i in 1:built.layout.total]
        @test _ao_eval(prepare_query(built, without, (:sb,)), u) ≈
            sum(constrain(built.layout, u).be) rtol = 1e-12
        @test _ao_refused(() -> prepare_query(built, without, :prior), :Y)
    end
    # Two values that share one length: either gives it, and without both it is
    # not known, wherever the model observes them.
    y1, y2 = :(y1[i] ~ Normal(0, 1)), :(y2[i] ~ Normal(0, 1))
    loop(range, statements...) = :(@plate for i in $range
        $(statements...)
    end)
    names = (:y1, :y2)
    for shared in ((loop(:(eachindex(y1)), y1, y2),), (loop(:(eachindex(y1)), y2, y1),),
            (loop(:(1:length(y1)), y1, y2),),
            (cells(:y2, :(eachindex(y1))), :(y1 .~ Normal.(y2, 1)))) # a latent, itself observed
        src = quote
            $(shared...)
            $(after(:(eachindex(y2)))...)
        end
        data = Dict{Symbol,Any}(:y1 => Y, :y2 => X, :t => T)
        fit = bind_data(lower_rkppl(src, data; conditioned = (names..., :t),
            mod = @__MODULE__), data)
        built = build_kernel(fit)
        u = [0.1, 0.2, 0.3, 0.4]
        for name in names
            one = bind_data(fit, delete!(copy(data), name))
            @test _ao_eval(prepare_query(built, one, :prior), u) ≈
                sum(logpdf.(Normal(0, 1), u)) rtol = 1e-12
        end
        neither = bind_data(fit, Dict{Symbol,Any}(:t => T))
        refused = any(name -> _ao_refused(() -> prepare_query(built, neither, :prior), name), names)
        @test refused
    end
    # `x` gives `y1` its rows, and `y1` gives them to `y2`, in either order.
    for statements in ((:(y1[i] ~ Normal(x[i], 1)), y2), (y2, :(y1[i] ~ Normal(x[i], 1))))
        src = quote
            $(loop(:(eachindex(y1)), statements...))
            $(after(:(eachindex(y2)))...)
        end
        data = Dict{Symbol,Any}(:y1 => Y, :y2 => X, :x => X, :t => T)
        fit = bind_data(lower_rkppl(src, data; conditioned = (:y1, :y2, :t),
            mod = @__MODULE__), data)
        without = bind_data(fit, Dict{Symbol,Any}(:x => X[1:3], :t => T))
        @test _ao_eval(prepare_query(build_kernel(fit), without, :prior), [0.1, 0.2, 0.3]) ≈
            sum(logpdf.(Normal(0, 1), [0.1, 0.2, 0.3])) rtol = 1e-12
    end
    # An observation of one array per index, whose count nothing else gives,
    # and one that reads as many arrays `x[i]`.
    for loc in (:(z[i]), :(z[i] .+ x[i]))
        cell(rows) = loc == :(z[i]) ? Dict{Symbol,Any}() :
            Dict{Symbol,Any}(:x => [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]][rows])
        src = quote
            @plate for i in eachindex(y)
                z[i] ~ Normal(0, 1)
                y[i] .~ Normal.($loc, 1)
            end
        end
        data = merge!(cell(1:2), Dict{Symbol,Any}(:y => [[0.1, 0.2], [0.3]]))
        fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
        built = build_kernel(fit)
        without = bind_data(fit, cell(1:3))
        if loc == :(z[i])
            @test _ao_refused(() -> prepare_query(built, without, :prior), :y)
        else
            @test _ao_eval(prepare_query(built, without, :prior), [0.1, 0.2, 0.3]) ≈
                sum(logpdf.(Normal(0, 1), [0.1, 0.2, 0.3])) rtol = 1e-12
        end
    end
    # `x` gives the absent `y` its rows, and so both plates their size.
    data = Dict{Symbol,Any}(:x => X, :y => Y, :t => T)
    fit = bind_data(lower_rkppl(plates(:(eachindex(y)), after(:(eachindex(z)))...;
        loc = :(z .+ x)), data; conditioned = (:y, :t), mod = @__MODULE__), data)
    built = build_kernel(fit)
    for rows in (1:4, 2:3, 1:1)
        d = bind_data(fit, Dict{Symbol,Any}(:x => X[rows]))
        u = [0.1i for i in 1:2length(rows)]
        @test ReactiveKernelsPPL.assign_layout(d).total == length(u)
        @test _ao_eval(prepare_query(built, d, :prior), u) ≈
            sum(logpdf.(Normal(0, 1), u)) rtol = 1e-12
    end
end

# A size the observation's rows or values decide has no value without it. The
# stand-in for such a matrix has some size, and serving that number would pack
# another parameter than the fit's.
@testset "absent observations: a size only the observation decides" begin
    Y = [0.5, 1.5, 0.5, 2.5]
    design(def, axis) = begin
        src = quote
            $(def.args...)
            s ~ Exponential(1)
            be[axes(M, $axis)] .~ Normal.(0, 1)
            y .~ Normal.(sum(M) .+ sum(be), s)
        end
        data = Dict{Symbol,Any}(:y => Y)
        fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
        prepare_query(build_kernel(fit), bind_data(fit, Dict{Symbol,Any}()), :prior)
    end
    @test _ao_refused(() -> design(quote M = [y y .^ 2] end, 1), :y)
    # A number or a vector read from such a size is no better known. Binding
    # evaluates it, so binding refuses, naming the observation.
    names_y(f) = try
        f()
        false
    catch e
        e isa ContractValidationError &&
            occursin("`y` is absent in this binding", sprint(showerror, e))
    end
    named(defs, declaration; mod = @__MODULE__) = begin
        src = quote
            $(defs.args...)
            s ~ Exponential(1)
            $(declaration.args...)
            y .~ Normal.(sum(M) .+ sum(be), s)
        end
        data = Dict{Symbol,Any}(:y => Y)
        fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod), data)
        prepare_query(build_kernel(fit), bind_data(fit, Dict{Symbol,Any}()), :prior)
    end
    @test names_y(() -> named(quote M = [y y .^ 2]; K = size(M, 1) end,
        quote be[1:K] .~ Normal.(0, 1) end))
    @test names_y(() -> named(quote M = hcat(y, y); K = size(M, 1) end,
        quote be[1:K] .~ Normal.(0, 1) end))
    @test names_y(() -> named(quote M = [y y .^ 2]; al = ones(size(M, 1)) end,
        quote be ~ Dirichlet(al) end))
    @test names_y(() -> named(quote M = [y y .^ 2]; K = count(>(1), y) end,
        quote be[1:K] .~ Normal.(0, 1) end))
    # A function of the model's own is no size, whatever its name.
    own = Module(:_AoOwnSize)
    Core.eval(own, :(using Distributions; size(M, d) = Base.size(M, d) + round(Int, maximum(M)) - 6))
    @test names_y(() -> named(quote M = [y y .^ 2]; K = size(M, 2) end,
        quote be[1:K] .~ Normal.(0, 1) end; mod = own))
    # Positions only `y`'s values give.
    @test _ao_refused(() -> design(quote
        Z = [y y .^ 2]; M = Z[:, findall(vec(sum(Z; dims = 1)) .> 6)]
    end, 2), :y)
    # One column per distinct value.
    @test _ao_refused(() -> design(quote
        M = reduce(hcat, [Float64.(y .== l) for l in unique(y)])
    end, 2), :y)
end

# One build of a model whose parameter has the observation's length serves
# other data sizes: the length is a runtime input.
@testset "absent observations: a parameter of the observation's length" begin
    src = quote
        n = length(y)
        s ~ Exponential(1)
        u[1:n] .~ Normal.(0, 1)
        y .~ Normal.(u .+ x, s)
    end
    bound(n) = (; x = _ao_x(n), y = sin.(_ao_x(n)))
    data(n) = Dict{Symbol,Any}(pairs(bound(n)))
    fit = bind_data(lower_rkppl(src, data(6); conditioned = (:y,), mod = @__MODULE__), data(6))
    built = build_kernel(fit)
    for n in (6, 3, 12)
        d = bind_data(fit, data(n))
        u = fill(0.1, n + 1)
        @test _ao_eval(prepare_query(built, d, :prior), u) ≈
            logpdf(Exponential(1), exp(0.1)) + n * logpdf(Normal(0, 1), 0.1) rtol = 1e-12
    end
end

@testset "absent observations: what stays refused" begin
    X = _ao_x(6)
    data = Dict{Symbol,Any}(:x => X, :x_fit => X, :y => X)
    fit = bind_data(lower_rkppl(_AO_REPORTER, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    # Only observations may be absent: other data stay required.
    @test_throws ContractValidationError bind_data(fit, Dict{Symbol,Any}(:x_fit => X))
    # Other factor levels are the same program, on the same build.
    src = quote
        a ~ Normal(0, 1); s ~ Exponential(1)
        c[levels(g)] .~ Normal.(0, 1)
        y .~ Normal.(a .+ c[g], s)
    end
    gfit = bind_data(lower_rkppl(src, Dict{Symbol,Any}(:g => [1, 2, 1, 2], :y => X[1:4]);
        conditioned = (:y,), mod = @__MODULE__), Dict{Symbol,Any}(:g => [1, 2, 1, 2], :y => X[1:4]))
    gbuilt = build_kernel(gfit)
    d = bind_data(gfit, Dict{Symbol,Any}(:g => [1, 2, 3]))
    u = [0.2, -0.1, 0.3, -0.4, 0.1]
    @test Base.invokelatest(prepare_query(gbuilt, d, :prior), u) ≈
        Base.invokelatest(prepare_query(build_kernel(d), d, :prior), u)
    # The documented raw cut reads the binding's columns: available values
    # evaluate, and reading the absent response names it.
    d = bind_data(fit, Dict{Symbol,Any}(:x => X[1:2], :x_fit => X))
    ks = Tuple(sort!(collect(keys(d.columns))))
    bound = NamedTuple{ks}(Tuple(d.columns[k] for k in ks))
    u = unconstrain(built.layout, (; a = 0.5, b = 1.5, s = 1.0))
    mu = Base.invokelatest(ReactiveKernels.prepare(built.spec; have = (:unconstrained, ks...),
        want = (:mu,), bound), u)
    @test mu ≈ 0.5 .+ 1.5 .* (X[1:2] .- mean(X)) ./ std(X) rtol = 1e-12
    @test_throws ReactiveKernelsPPL.AbsentObservationError Base.invokelatest(
        ReactiveKernels.prepare(built.spec; have = (:unconstrained, ks...),
            want = (:likelihood,), bound), u)
end
