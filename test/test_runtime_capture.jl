module RuntimeCaptureTests
using Test, ReactiveKernels, ReactiveKernelsPPL, DifferentiationInterface, Enzyme
using ReactiveKernelsJAX
using Distributions: Normal, LogNormal, logpdf
using Random: Xoshiro

# Deliberate collision. A helper supplied as a value must win without
# rebinding this name or installing the user's submodels in this module.
module Provider
using ReactiveKernels
helper(x) = 3x
shifted(x) = x + 1
# A module path under a name the definitions also bind.
module Tools
scale(x) = 5x
const offset = 2.0
end
@kernel gain(x::Float64) = begin
    doubled = 2x
    value() = doubled
end
end
# What the definitions bind as `Tools`.
module Supplied
using ReactiveKernelsPPL
scale(x) = 2x
const offset = 0.5
module Inner
twice(x) = 2x
end
part = RKPPLSubmodel(:(part(v) = begin
    return scale(v)
end); mod=@__MODULE__)
end
const backend = AutoEnzyme(; mode=Enzyme.Reverse)
times(k) = x -> k*x
const main = quote
    a ~ Normal(0, 1)
    mu = helper(a)
    y ~ Normal(mu, 1)
end

function check(builder, data, slope; intercept=0.0, cache=LoweringCache(),
        builds=KernelBuildCache())
    # All stages, including the first call, execute inside this builder.
    m = builder()
    plan = bind_data(lower_rkppl(m, data; conditioned=(:y,), cache), data)
    built = build_kernel(plan; cache=builds)
    target = prepare_query(built, plan, :sampler)
    sampler = prepare_sampler(built, plan, [0.2]; backend)
    for x in (0.2, -0.5)
        u = [x]
        mu = slope*x .+ intercept
        expected = logpdf(Normal(), x) + sum(logpdf.(Normal.(mu, 1), data.y))
        gradient = -x + sum((data.y .- mu) .* slope)
        @test target(u) ≈ expected
        v, g = sampler_value_and_gradient!(sampler, similar(u), u)
        @test v ≈ expected
        @test only(g) ≈ gradient
    end
    return (; plan, built, target)
end

@testset "same names and closure types, independent values" begin
    initial = names(Provider; all=true)
    cache, builds = LoweringCache(), KernelBuildCache()
    model(k) = RKPPLModel(main; mod=Provider, bindings=(; helper=times(k)))
    data = (; y=0.7)
    a = check(() -> model(4.0), data, 4.0; cache, builds)
    b = check(() -> model(5.0), data, 5.0; cache, builds)
    @test length(cache.entries) == 1
    @test a.built.program == b.built.program
    @test a.target([0.2]) != b.target([0.2])
    @test prepare_query(a.built, b.plan, :sampler)([0.2]) ≈ b.target([0.2])
    @test prepare_query(a.built, a.plan, :sampler)([0.2]) ≈ a.target([0.2])
    check(() -> RKPPLModel(main; mod=Provider), data, 3.0; cache, builds)
    @test Provider.helper(2) == 6
    @test names(Provider; all=true) == initial
    @test_throws SurfaceLoweringError RKPPLModel(main; mod=Provider, bindings=Dict("helper"=>sin))
    @test_throws SurfaceLoweringError RKPPLSubmodel(:(f(x,x) = begin x end); mod=Provider)
end

@testset "lexical capture, scoped merge and rebinding" begin
    def = :(piece(x; b=shift) = begin
        v = helper(x)
        return v + b
    end)
    piece = RKPPLSubmodel(def; mod=Provider, bindings=(; helper=times(2.0), shift=0.3))
    outer = RKPPLSubmodel(:(outer(x) = begin
        z ~ piece(x)
        return z
    end); mod=Provider, bindings=(; piece))
    table = Dict{Symbol,Any}(:outer => outer, :helper => times(4.0), :shift => 100.0)
    ast = quote
        a ~ Normal(0,1)
        q ~ outer(a)
        mu = helper(q) + shift
        y .~ Normal.(mu,1)
    end
    m = RKPPLModel(ast; mod=Provider, bindings=table)
    # Mutating the builder's table after capture cannot change either model.
    empty!(table)
    edited = merge(m, :(q.z.v = helper(a)))
    @test m.ast == ast
    @test isempty(m.rewrites)
    @test !isdefined(Provider, :piece)
    cache, builds = LoweringCache(), KernelBuildCache()
    sizes = Int[]
    for n in (1, 7)
        data = (; y=collect(range(0.1; step=0.1, length=n)), shift=0.5)
        original = check(() -> m, data, 8.0; intercept=1.7, cache, builds)
        push!(sizes, length(recipe_inventory(original.built.spec)))
        check(() -> edited, data, 16.0; intercept=1.7, cache, builds)
        again = m(; shift=data.shift) | (; y=data.y)
        @test prepare_query(original.built, again, :sampler)([0.2]) ≈ original.target([0.2])
    end
    @test all(==(first(sizes)), sizes)
    @test !isdefined(Provider, :outer)
    # Both functions can have the same type and even the same value.
    # Replacing one must leave the other's input independent.
    same = RKPPLModel(ast; mod=Provider, bindings=(; outer, helper=times(2.0)))
    c = check(() -> same, (; y=[0.1], shift=0.5), 4.0; intercept=1.1, cache, builds)
    d = check(() -> m, (; y=[0.1], shift=0.5), 8.0; intercept=1.7, cache, builds)
    @test c.built.program == d.built.program
end

# The AST entry point and the literal macro also accept an existing
# submodel whose definition owns a helper and a numerical input.
const from_module = RKPPLSubmodel(:(from_module(x) = begin
    v = helper(x)
    return v + shift
end); mod=Provider, bindings=(; helper=times(2.0), shift=0.25))

@testset "a runtime submodel in an ordinary block" begin
    ast = quote
        a ~ Normal(0,1)
        q ~ from_module(a)
        y ~ Normal(q,1)
    end
    data = Dict(:y=>0.7)
    cache = LoweringCache()
    for inputs in (data, keys(data))
        plan = lower_rkppl(ast, inputs; conditioned=(:y,), mod=@__MODULE__(), cache)
        bound = bind_data(plan, data)
        target = prepare_query(build_kernel(bound), bound, :sampler)
        @test target([0.2]) ≈ logpdf(Normal(), 0.2) + logpdf(Normal(0.65,1), 0.7)
        @test data == Dict(:y=>0.7)
    end
    model = @rkppl begin
        a ~ Normal(0,1)
        q ~ from_module(a)
        y ~ Normal(q,1)
    end
    check(() -> model, (; y=0.7), 2.0; intercept=0.25)
end

@testset "documentation on the full runtime definition" begin
    doc(text, line, st) = Expr(:macrocall, GlobalRef(Core, Symbol("@doc")),
        LineNumberNode(line, :authored_component), text, st)
    prior = doc("Component prior.", 11, :(theta ~ Normal(0,1)))
    def = doc("Reusable component.", 9, :(piece() = begin $prior; return theta; end))
    piece = RKPPLSubmodel(def; mod=Provider)
    m = RKPPLModel(:(begin q ~ piece(); y .~ Normal.(q,1); end);
        mod=Provider, bindings=[:piece=>piece])
    plan = m() | (; y=[0.1, 0.3])
    for (path, line, origin, text) in (((:q,), 9, (), "Reusable component."),
            ((:q, :theta), 11, (:theta,), "Component prior."))
        d = only(rkppl_documentation(plan; path))
        @test (d.definition, d.origin, d.file, d.line, d.markdown) ==
            (:piece, origin, :authored_component, line, text)
    end
end

@kernel twice(x::Float64) = begin
    y = x + x
    return y
end
@kernel thrice(x::Float64) = begin
    y = x + x + x
    return y
end
@testset "local child kernels and revision checks" begin
    cache, builds = LoweringCache(), KernelBuildCache()
    child = deepcopy(twice)
    model(f) = RKPPLModel(main; mod=Provider, bindings=(; helper=f))
    a = check(() -> model(child), (; y=0.7), 2.0; cache, builds)
    entry = builds.entry
    @test entry !== nothing && haskey(entry, :definition)
    b = check(() -> model(thrice), (; y=0.7), 3.0; cache, builds)
    @test builds.entry === entry
    @test a.built.spec.graph !== b.built.spec.graph
    @test a.target([0.2]) != b.target([0.2])
    # While the child is unedited, its binding is checked against the build
    # once: the check records the child's revision and does not generate the
    # program again (snag `ReactiveKernelsPPL/snags?sig=authored-values-0303ca11`:
    # 1.6 to 1.9 s per query of an 838-coordinate BRM program, once per value
    # in `authored_values`).
    recheck() = @allocated ReactiveKernelsPPL._check_built_program(a.built, a.plan)
    recheck()
    generate = @allocated ReactiveKernelsPPL._binding_program(a.plan, a.built.program)
    @test 20 * recheck() < generate
    # An edit changes the revision, so the binding is checked again and refused.
    ReactiveKernels.input_check!(child, :x, isfinite, :x)
    @test_throws ContractValidationError prepare_query(a.built, a.plan, :sampler)
    check(() -> model(child), (; y=0.7), 2.0; cache, builds)
    @test builds.entry === entry
end

@testset "a nested bound kernel keeps its anonymous result" begin
    model = RKPPLModel(quote
        a ~ Normal(0, 1)
        mu = 2 * helper(a + 1)
        y ~ Normal(mu, 1)
    end; mod=Provider, bindings=(; helper=twice))
    data = (; y=0.7)
    plan = bind_data(lower_rkppl(model, data; conditioned=(:y,)), data)
    names_of(built) = filter(n -> !startswith(String(n), "##"), built.spec.port_order)
    @test names_of(build_kernel(plan; cache=KernelBuildCache())) == names_of(build_kernel(plan))
end

@kernel doubled(x::Float64) = begin
    part = 1.5x
    y = part + 0.5x
    return y
end
# A build that finds no stored instructions constructs the whole graph again,
# with the same values and densities, so each case asserts the replay itself.
@testset "nested calls to bound kernels replay ($name)" for (name, ast, slope, intercept) in (
        # A plate cell: a whole statement, a call inside one and the cell's value.
        ("plate cell", quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(w)
                v = helper(a)
                r = 0.5 * helper(v + w[i])
                mu[i] = helper(r)
            end
            y .~ Normal.(mu, 1)
        end, c -> c^3 / 2, (c, w) -> c^2 / 2 .* w),
        ("inside an expression", quote
            a ~ Normal(0, 1)
            mu = w .+ (1 + 2 * helper(helper(a) + 1))
            y .~ Normal.(mu, 1)
        end, c -> 2c^2, (c, w) -> w .+ (1 + 2c)))
    cache, builds = LoweringCache(), KernelBuildCache()
    model(f) = RKPPLModel(ast; mod=Provider, bindings=(; helper=f))
    data(n) = (; w=collect(range(0.1; step=0.2, length=n)), y=collect(range(-0.3; step=0.1, length=n)))
    names_of(built) = filter(n -> !startswith(String(n), "##"), built.spec.port_order)
    child = deepcopy(doubled)
    entry = nothing
    for (f, c, n) in ((child, 2.0, 3), (thrice, 3.0, 7))
        d = data(n)
        r = check(() -> model(f), d, slope(c); intercept=intercept(c, d.w), cache, builds)
        entry === nothing && (entry = builds.entry)
        @test haskey(entry, :definition)
        @test builds.entry === entry
        @test ReactiveKernelsPPL._replayed_build(r.built.spec.graph) !== nothing
        # It is the program an uncached build makes, with the same names.
        uncached = build_kernel(r.plan)
        @test names_of(r.built) == names_of(uncached)
        @test jax_source(r.built, r.plan).text == jax_source(uncached, r.plan).text
    end
    # The next replay reads an edited child's current graph, here `1.5x`.
    child.ports[:y] = child.ports[:part]
    d = data(3)
    check(() -> model(child), d, slope(1.5); intercept=intercept(1.5, d.w), cache, builds)
    @test builds.entry === entry
end

# A helper built at run time has a type that spells its argument names, its
# defaults and a hash of its source; a record's type spells its field names.
@testset "values with structured types replay ($name)" for (name, ast, bind, other) in (
        ("a function from compile_helper", quote
            a ~ Normal(0, 1)
            b = helper(a)
            @plate for i in eachindex(w)
                mu[i] = 0.5 * (b + helper(a; shift=0.0)) + w[i]
            end
            y .~ Normal.(mu, 1)
        end, c -> compile_helper(:(scaled(x; shift=none) = scale * x + shift);
            mod=Provider, bindings=(; scale=c, none=0.0)),
        c -> compile_helper(:(scaled(x; shift=none) = x * scale + shift);
            mod=Provider, bindings=(; scale=c, none=0.0))),
        ("a function that reads a module", quote
            a ~ Normal(0, 1)
            mu = helper(a) .+ w
            y .~ Normal.(mu, 1)
        end, c -> compile_helper(:(scaled(x) = scale * Tools.scale(x) / 5);
            mod=Provider, bindings=(; scale=c, Tools=Provider.Tools)),
        c -> compile_helper(:(scaled(x) = Tools.scale(x) * scale / 5);
            mod=Provider, bindings=(; scale=c, Tools=Provider.Tools))),
        ("a named tuple", quote
            a ~ Normal(0, 1)
            mu = helper.scale * a .+ w
            y .~ Normal.(mu, 1)
        end, c -> (; scale=c), c -> (; scale=c, unused=(1, true))))
    cache, builds = LoweringCache(), KernelBuildCache()
    data(n) = (; w=collect(range(0.1; step=0.2, length=n)), y=collect(range(-0.3; step=0.1, length=n)))
    names_of(built) = filter(n -> !startswith(String(n), "##"), built.spec.port_order)
    open_model(value, c, n) = check(() -> RKPPLModel(ast; mod=Provider, bindings=(; helper=value())),
        data(n), c; intercept=data(n).w, cache, builds)
    entry = nothing
    for (c, n) in ((2.0, 3), (3.0, 7))
        r = open_model(() -> bind(c), c, n)
        entry === nothing && (entry = builds.entry)
        @test haskey(entry, :definition)
        @test builds.entry === entry
        @test ReactiveKernelsPPL._replayed_build(r.built.spec.graph) !== nothing
        # It is the program an uncached build makes, with the same names.
        @test names_of(r.built) == names_of(build_kernel(r.plan))
    end
    # Another type is another program.
    open_model(() -> other(4.0), 4.0, 3)
    @test haskey(builds.entry, :definition) && builds.entry !== entry
end

@kernel twofold(x::Float64) = begin
    lo = 2x
    hi = 5x
    return lo, hi
end
@kernel threefold(x::Float64) = begin
    lo = 3x
    hi = 5x
    return lo, hi
end

# Neither call can wait for its child: each build expands the current program.
@testset "$name reuses the assembly instructions" for (name, ast, children) in (
        ("a bound kernel in a lazy branch", quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(w)
                mu[i] = w[i] > 0 ? helper(a) : w[i]
            end
            y .~ Normal.(mu, 1)
        end, (twice, thrice)),
        ("an element of a bound kernel's several results", quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(w)
                mu[i] = helper(a * w[i])[1] / w[i]
            end
            y .~ Normal.(mu, 1)
        end, (twofold, threefold)))
    cache, builds = LoweringCache(), KernelBuildCache()
    constructor = nothing
    for (f, c) in zip(children, (2.0, 3.0))
        r = check(() -> RKPPLModel(ast; mod=Provider, bindings=(; helper=f)),
            (; w=[0.1, 0.2], y=[0.7, -0.4]), c; cache, builds)
        constructor === nothing && (constructor = builds.entry.constructor)
        @test haskey(builds.entry, :form)
        @test builds.entry.constructor === constructor
        @test filter(n -> !startswith(String(n), "##"), r.built.spec.port_order) ==
            filter(n -> !startswith(String(n), "##"), build_kernel(r.plan).spec.port_order)
    end
end

# Kernels a model reads either from its module or as captured bindings.
module Arrays
using ReactiveKernels
@kernel filled(values) = begin
    out = Float64.(coalesce.(values, 0.0))
    return out
end
@kernel scaled(X, a) = begin
    out = X * a
    return out
end
# Two kernels with the same value. The plate's cells share `X`, so there it
# does not decide the output's axes.
@kernel weighted(X, a) = begin
    out = sum(X) .* a
    return out
end
@kernel totals(X, a) = begin
    out = plate(a) do ai
        sum(X) * ai
    end
    return out
end
end

# Snag `a-captured-kerne-4c937329`: a captured kernel's array operands stayed
# unbound until preparation, and its output had no known axes.
@testset "a captured kernel binds and shapes what a visible one does" begin
    columns(plan) = Set(Symbol.(keys(plan.columns)))
    axes_of(plan) = ReactiveKernels.OutputSignatures.value_axes(
        ReactiveKernelsPPL._value_metadata(plan, :f, Set{Symbol}(); data_axes=true))
    source(fill, scale, operand) = quote
        x = $fill(x_raw)
        a ~ Normal(0,1)
        f = $scale($operand, a)
        y .~ Normal.(f,1)
    end
    bare = (:filled, :scaled)
    path = (:(Tools.filled), :(Tools.scaled))
    kernels = (; Arrays.filled, Arrays.scaled)
    # The `bindings` hide `Provider.Tools`, which defines neither kernel.
    forms = ((bare, Arrays, (;)), (bare, Provider, kernels),
        (path, Provider, (; Tools=Arrays)))
    for operand in (:x, :(x .+ 0.0)), (heads, mod, bindings) in forms
        model = RKPPLModel(source(heads..., operand); mod, bindings)
        programs = Expr[]
        for n in (0, 3, 40)
            x_raw = Union{Missing,Float64}[isodd(i) ? 0.1i : missing for i in 1:n]
            data = (; x_raw, y=fill(0.3, n))
            saved = deepcopy(data)
            c = check(() -> model, data, coalesce.(x_raw, 0.0))
            @test columns(c.plan) == Set([:x, :x_raw, :y])
            @test axes_of(c.plan) == (Base.OneTo(n),)
            @test isequal(data, saved)
            push!(programs, c.built.program)
        end
        # Julia 1.13 compares a value inside an Expr by identity.
        @test all(p -> ReactiveKernelsPPL._same_program(p, first(programs)), programs)
    end
    # What binds follows the kernel bound to the name, also where models that
    # differ only in it share a lowering cache: `totals` leaves `x` to
    # preparation, whichever way the model gets it.
    shared = quote
        x = filled(x_raw)
        a[1:2] .~ Normal.(0,1)
        f = reduced(x, a)
        y ~ Normal(sum(f),1)
    end
    data = (; x_raw=[1.0, 2.0], y=0.3)
    cache = LoweringCache()
    bound(kernel) = columns(bind_data(lower_rkppl(RKPPLModel(shared; mod=Provider,
        bindings=(; Arrays.filled, reduced=kernel)), data; conditioned=(:y,), cache), data))
    for _ in 1:2
        @test :x in bound(Arrays.weighted)
        @test :x ∉ bound(Arrays.totals)
    end
    # With the operands' shapes known, a call Julia does not define is refused
    # at binding in both forms: here `X * a` of two vectors.
    for (mod, bindings) in ((Arrays, (;)), (Provider, (; Arrays.filled, Arrays.scaled)))
        model = RKPPLModel(:(begin
            x = filled(x_raw)
            a[1:2] .~ Normal.(0,1)
            f = scaled(x, a)
            y ~ Normal(sum(f),1)
        end); mod, bindings)
        err = @test_throws ContractValidationError bind_data(
            lower_rkppl(model, data; conditioned=(:y,)), data)
        @test occursin("which Julia does not define", sprint(showerror, err.value))
    end
end

@testset "captured arrays, local declarations and lazy calls" begin
    # The helper is defined only for the selected branch. A speculative
    # evaluation at a negative parameter would throw.
    ast = quote
        a ~ Normal(0,1)
        bias = sum(xs)
        mu = (a > 0 ? positive(a) : a) + bias
        y ~ Normal(mu,1)
    end
    positive(x) = x > 0 ? x : error("inactive branch evaluated")
    cache, builds = LoweringCache(), KernelBuildCache()
    programs = Expr[]
    for xs in (Float64[], [0.2], collect(0.01:0.01:0.2))
        m = RKPPLModel(ast; mod=Provider, bindings=(; a=10, bias=10, xs, positive))
        c = check(() -> m, (; y=0.3), 1.0; intercept=sum(xs), cache, builds)
        push!(programs, c.built.program)
    end
    @test allequal(programs)
end

@testset "data-only and generated calls" begin
    table = (; helper=times(4.0))
    m = RKPPLModel(quote
        a ~ Normal(0,1)
        offset = helper(x)
        y ~ Normal(a + offset,1)
    end; mod=Provider, bindings=table)
    check(() -> m, (; x=0.5, y=0.7), 1.0; intercept=2.0)
    generated = RKPPLModel(quote
        a ~ Normal(0,1)
        mu = helper(a)
    end; mod=Provider, bindings=table)
    draw = prepare_generated(generated())(Float64[], Xoshiro(1))
    @test draw.mu == 4 * draw.a
end

@testset "broadcasted captured helpers over declared arrays and plates" begin
    ast = quote
        a[1:n] .~ Normal.(0, 1)
        mu = helper.(a)
        y .~ Normal.(mu, 1)
    end
    plate_ast = quote
        a[1:n] .~ Normal.(0, 1)
        @plate for i in 1:n
            mu[i] = helper(a[i])
            y[i] ~ Normal(mu[i], 1)
        end
    end
    for expr in (ast, plate_ast)
        m = RKPPLModel(expr; mod=Provider, bindings=(; helper=times(4.0)))
        data = (; n=3, y=[0.2, -0.3, 0.5])
        plan = m(; n=data.n) | (; y=data.y)
        built = build_kernel(plan)
        target = prepare_query(built, plan, :sampler)
        sampler = prepare_sampler(built, plan, [0.1, -0.2, 0.3]; backend)
        u = [0.1, -0.2, 0.3]
        expected = sum(logpdf.(Normal(), u)) + sum(logpdf.(Normal.(4.0 .* u, 1), data.y))
        grad = -u .+ (data.y .- 4.0 .* u) .* 4.0
        @test target(u) ≈ expected
        v, g = sampler_value_and_gradient!(sampler, similar(u), u)
        @test v ≈ expected
        @test g ≈ grad
    end
end

# Binding builds some plate columns as kernels of their own: to infer the rank
# of an absent response's cells, and to evaluate a data-only plate that holds
# another plate or has no cells (snag bind-data-builds-8bf0335d).
module PlateColumns
using ReactiveKernels
curve(rate, t) = exp.(-rate .* t)
# Several recipes, so that the graph is large beside the cell's own source.
@kernel spread(loc, s) = begin
    second = loc .* loc
    third = second .* loc
    fourth = second .* second
    even = 1.0 .+ second .+ fourth
    odd = loc .+ third
    ratio = odd ./ even
    bounded = ratio .* ratio
    inflated = even .+ bounded
    sd = s .* sqrt.(inflated)
    return sd
end
twice(x) = 2x
@kernel double(x) = begin
    y = 2x
    return y
end
end
@testset "captured callees in a plate column built while binding" begin
    cells = quote
        a ~ Normal(0, 1); s ~ LogNormal(0, 1)
        @plate for i in eachindex(t)
            loc = curve(a, t[i])
            y[i] .~ Normal.(loc, spread(loc, s))
        end
    end
    data = (; t=[[0.5, 1.0], [2.0], [0.1, 0.3, 0.9]])
    visible, captured = map((RKPPLModel(cells; mod=PlateColumns),
            RKPPLModel(cells; mod=Provider,
                bindings=(; PlateColumns.curve, PlateColumns.spread)))) do model
        lowered = lower_rkppl(model, data; conditioned=(:y,))
        plan = bind_data(lowered, data)
        y = prepare_predictive(build_kernel(plan), plan)([0.3, 0.2], Xoshiro(3)).y
        # The least of three calls: one of them can still compile something.
        (; y, absent=typeof(plan.columns[:y]),
            bytes=minimum(@allocated(bind_data(lowered, data)) for _ in 1:3))
    end
    @test length.(captured.y) == length.(data.t)
    @test captured.y == visible.y
    @test captured.absent === visible.absent
    # An opaque callee put its whole graph into the source of each recipe, and
    # every bind compiled that source again. On Julia 1.13 that is 1.49 times
    # the bytes of the visible form, against 1.04 with the callee resolved.
    @test captured.bytes < 1.25 * visible.bytes

    plain = quote
        @plate for i in eachindex(x)
            z[i] = f(x[i])
        end
        a ~ Normal(0, 1); y ~ Normal(a + sum(z), 1)
    end
    nested = quote
        @plate for i in eachindex(x)
            @plate for j in eachindex(x)
                z[i][j] = f(x[i]) + x[j]
            end
        end
        a ~ Normal(0, 1); y ~ Normal(a + sum(sum.(z)), 1)
    end
    for f in (PlateColumns.twice, PlateColumns.double), x in ([1.0, 2.0, 3.0], Float64[]),
            (ast, z) in ((plain, 2 .* x), (nested, [2xi .+ x for xi in x]))
        d = (; x, y=0.5)
        plan = bind_data(lower_rkppl(RKPPLModel(ast; mod=Provider, bindings=(; f)), d;
            conditioned=(:y,)), d)
        value = frozen_values(plan, (:z,)).values.z
        @test value == z && typeof(value) === typeof(z)
        @test prepare_query(build_kernel(plan), plan, :sampler)([0.3]) ≈
            logpdf(Normal(), 0.3) + logpdf(Normal(0.3 + sum(sum.(z)), 1), 0.5)
    end
end

@testset "captured helpers inside comprehensions" begin
    # A comprehension reaches the program as written. Its body must read a
    # capture through the same input as an ordinary call, at every size.
    total = RKPPLSubmodel(:(total(v) = begin
        w = [helper(v) for i in 1:2]
        return sum(w)
    end); mod=Provider, bindings=(; helper=times(1.5)))
    M = [0.1 0.4; 0.2 0.3]
    cases = (
        (:(begin
            a ~ Normal(0,1)
            mu = [helper(a) for i in 1:n]
            y .~ Normal.(mu,1)
        end), (:n,), k -> k, (k,x) -> 0.0),
        (:(begin
            a ~ Normal(0,1)
            mu = Float64[helper(a) for i in 1:n]
            y .~ Normal.(mu,1)
        end), (:n,), k -> k, (k,x) -> 0.0),
        (:(begin
            a ~ Normal(0,1)
            y .~ Normal.([helper(a) for i in 1:n],1)
        end), (:n,), k -> k, (k,x) -> 0.0),
        (:(begin
            a ~ Normal(0,1)
            w = [helper(x[i]) for i in 1:n]
            y .~ Normal.(a .+ w,1)
        end), (:n, :x), k -> 1.0, (k,x) -> k .* x),
        (:(begin
            a ~ Normal(0,1)
            q ~ total(a)
            y .~ Normal.(q,1)
        end), (), k -> 3.0, (k,x) -> 0.0),
        (:(begin
            a ~ Normal(0,1)
            y .~ Normal.(M[1, end] .+ a,1)
        end), (), k -> 1.0, (k,x) -> 0.4))
    for (ast, inputs, slope, intercept) in cases
        cache, builds = LoweringCache(), KernelBuildCache()
        programs = Expr[]
        for k in (4.0, 5.0), n in (3, 7)
            x = collect(range(-0.2; step=0.1, length=n))
            all = (; n, x, y=reverse(x) .+ 0.3)
            data = all[(inputs..., :y)]
            m = RKPPLModel(ast; mod=Provider, bindings=(; helper=times(k), total, M))
            c = check(() -> m, data, slope(k); intercept=intercept(k, x), cache, builds)
            push!(programs, c.built.program)
        end
        @test allequal(programs)
    end
end

@testset "captured names and the retired plate do form" begin
    # The refusal reads a name as the definition does: a captured helper
    # called `plate` is the caller's function, and ReactiveKernels' own
    # `plate` is refused under any captured name.
    own(f, xs) = map(f, xs)
    walk(head) = :(w = $(Expr(:do, Expr(:call, head, :rows),
        Expr(:->, Expr(:tuple, :r), Expr(:block, :(a * r))))))
    inline(head, bindings) = RKPPLModel(Expr(:block, :(a ~ Normal(0,1)), walk(head),
        :(y .~ Normal.(w,1))); mod=Provider, bindings)
    function nested(head, bindings)
        piece = RKPPLSubmodel(Expr(:(=), :(piece(a, rows)), Expr(:block, walk(head), :(return w)));
            mod=Provider, bindings)
        RKPPLModel(:(begin a ~ Normal(0,1); q ~ piece(a, rows); y .~ Normal.(q,1); end);
            mod=Provider, bindings=(; piece))
    end
    data = (; rows=[0.5, 2.0], y=[0.1, 0.4])
    for (model, where) in ((inline, "the model"), (nested, "submodel `piece`"))
        check(() -> model(:plate, (; plate=own)), data, data.rows)
        for (head, bindings) in ((:tile, (; tile=ReactiveKernels.plate)),
                (:(RK.plate), (; RK=ReactiveKernels)))
            m = model(head, bindings)
            err = try
                m(; rows=data.rows) | (; y=data.y)
                nothing
            catch error
                error
            end
            @test err isa SurfaceLoweringError
            @test occursin("$where writes `$head(...) do`, which is retired",
                sprint(showerror, err))
        end
    end
end

@testset "a captured module hides the module's own path" begin
    # `bindings` shadow `mod`. `Provider.Tools` has other values under the
    # same names, so a path read from `mod` gives a wrong number, not an error.
    x = [0.5, 2.0]
    data = (; x, y=[0.1, 0.4])
    definitions = (
        (:(w = fill(Tools.scale(a), 2)), [2.0, 2.0], 0.0),
        (:(w = fill(Tools.Inner.twice(a) + Tools.offset, 2)), [2.0, 2.0], 0.5),
        # A bare path constant as a summand is refused with or without
        # capture (todo 09swzp5), so this one sits inside the call.
        (:(w = Tools.scale.(a .* x .+ Tools.offset)), 2x, 1.0),
        (:(w = [Tools.scale(a) * x[i] for i in 1:2]), 2x, 0.0),
        (:(w = Tools.scale.(x) .+ a), [1.0, 1.0], 2x))
    for (definition, slope, intercept) in definitions
        main = RKPPLModel(Expr(:block, :(a ~ Normal(0,1)), definition,
            :(y .~ Normal.(w,1))); mod=Provider, bindings=(; Tools=Supplied))
        check(() -> main, data, slope; intercept)
        # The submodel's `Tools` is its own: its caller reads `Provider.Tools`.
        piece = RKPPLSubmodel(Expr(:(=), :(piece(a, x)), Expr(:block, definition, :(return w)));
            mod=Provider, bindings=(; Tools=Supplied))
        outer = RKPPLModel(:(begin
            a ~ Normal(0,1)
            q ~ piece(a, x)
            y .~ Normal.(q .+ Tools.scale(a),1)
        end); mod=Provider, bindings=(; piece))
        check(() -> outer, data, slope .+ 5; intercept)
    end
    called = RKPPLModel(:(begin
        a ~ Normal(0,1)
        q ~ Tools.part(a)
        y .~ Normal.(q,1)
    end); mod=Provider, bindings=(; Tools=Supplied))
    check(() -> called, (; y=data.y), 2.0)
end

@kernel triple(x::Float64) = begin
    tripled = 3x
    value() = tripled
end

@testset "captured endpoint owners" begin
    endpoint(bindings) = RKPPLModel(:(begin
        a ~ Normal(0,1)
        w = gain(a).value()
        y .~ Normal.(w,1)
    end); mod=Provider, bindings)
    data = (; y=[0.1, 0.4])
    function at_point(bindings)
        u = [0.2]
        sampler = prepare_sampler(endpoint(bindings)() | data, u; backend)
        sampler_value_and_gradient!(sampler, similar(u), u)
    end
    @test at_point((; gain=Provider.gain)) == at_point((;))

    cache, builds = LoweringCache(), KernelBuildCache()
    captured = check(() -> endpoint((; gain=Provider.gain)), data, 2.0; cache, builds)
    @test length(cache.entries) == 1
    # The same syntax can be lowered again with a different endpoint graph.
    # A previous build would silently give the wrong slope on this binding.
    other = endpoint((; gain=triple))
    changed = check(() -> other, data, 3.0; cache, builds)
    @test_throws ContractValidationError prepare_query(captured.built, changed.plan, :sampler)
    @test captured.target([0.2]) != changed.target([0.2])
    for n in (0, 17)
        again = check(() -> other, (; y=fill(0.3, n)), 3.0; cache, builds)
        @test ReactiveKernelsPPL._same_program(changed.built.program, again.built.program)
        @test length(recipe_inventory(changed.built.spec)) == length(recipe_inventory(again.built.spec))
    end

    piece = RKPPLSubmodel(:(piece(x) = begin
        w = gain(x).value()
        return w
    end); mod=Provider, bindings=(; gain=triple))
    parent = RKPPLModel(quote
        a ~ Normal(0,1)
        q ~ piece(a)
        y .~ Normal.(q,1)
    end; mod=Provider, bindings=(; piece, gain=Provider.gain))
    check(() -> parent, data, 3.0; cache, builds)
    check(() -> merge(parent, :(q.w = gain(a).value())), data, 2.0; cache, builds)

    # A function of a captured law also calls its endpoint. The difference
    # of the two Normal log densities below is 2a.
    law = ReactiveKernelsPPL.DistributionKernelSources.normal
    @test_throws SurfaceLoweringError endpoint((; gain=law))() | data
    density = RKPPLModel(quote
        a ~ Normal(0,1)
        w = logpdf(law(a, 1.0), 1.0) - law(a, 1.0).logpdf(-1.0)
        y .~ Normal.(w,1)
    end; mod=@__MODULE__, bindings=(; law))
    check(() -> density, data, 2.0)

    generated = RKPPLModel(quote
        a ~ Normal(0,1)
        w = gain(a).value()
    end; mod=Provider, bindings=(; gain=triple))
    draw = prepare_generated(generated())(Float64[], Xoshiro(1))
    @test draw.w ≈ 3draw.a
end

@testset "retained models reuse no other model's captured values" begin
    # One source and one data shape. Only the captured values differ, and
    # each model prepares repeatedly through its own retained build.
    ast = quote
        a ~ Normal(0,1)
        mu = helper(a) .+ shift .* xs
        y .~ Normal.(mu,1)
    end
    y, u = [0.3, -0.2], [0.4]
    cases = ((2.0, 0.5, [1.0, 2.0]), (3.0, 0.5, [1.0, 2.0]),
        (2.0, 0.7, [1.0, 2.0]), (2.0, 0.5, [4.0, 2.0]))
    models = [RKPPLModel(ast; mod=Provider, bindings=(; helper=times(k), shift, xs))
        for (k, shift, xs) in cases]
    for _ in 1:2, (m, (k, shift, xs)) in zip(models, cases)
        sampler = prepare_sampler(m() | (; y), u; backend)
        mu = k*u[1] .+ shift .* xs
        v, g = sampler_value_and_gradient!(sampler, similar(u), u)
        @test v ≈ logpdf(Normal(), u[1]) + sum(logpdf.(Normal.(mu,1), y))
        @test only(g) ≈ -u[1] + k*sum(y .- mu)
    end
end

@testset "a definition with captured values serves no other binding" begin
    # Without captures, an equal binding takes the definition already generated.
    # The type of a captured helper is in the definition's signature, so the
    # same structure with another helper generates its own. Nothing is observed:
    # the generator reads bound columns undeclared, which ends reuse by itself.
    ppl = ReactiveKernelsPPL
    source = quote
        a ~ Normal(0,1)
        mu = helper(a)
        b ~ Normal(mu,1)
    end
    bound(bindings) = bind_data(lower_rkppl(RKPPLModel(source; mod=Provider, bindings), (;)), (;))
    definition(plan) = ppl._private_build_definitions(plan, ppl.assign_layout(plan)).def
    plain, captured = bound((;)), bound((; helper=times(4.0)))
    draws = captured.draw_source
    port = only(keys(draws.bindings))
    other = ppl._with(captured; draw_source=ppl._DrawSource(
        (f === :bindings ? Dict{Symbol,Any}(port => sin) : getfield(draws, f)
            for f in fieldnames(ppl._DrawSource))...))
    argument(def) = only(a for a in def.args[1].args
        if Meta.isexpr(a, :(::), 2) && a.args[1] === port)
    # One scope, so that every call reads the same recorded definitions: a
    # plan no binding registered keeps its analyses for the scope only.
    ppl._with_build_structural_cache() do
        @test ppl._structural_cache(other) === ppl._structural_cache(captured)
        @test definition(plain) === definition(plain)
        first_captured = definition(captured)
        @test argument(first_captured).args[2] === typeof(times(4.0))
        @test argument(definition(other)).args[2] === typeof(sin)
        @test definition(captured) !== first_captured
    end
end

@testset "a keyed generated query lowers the captured model again" begin
    # The keyed form lowers the model a second time (`_keyed_model`). That
    # lowering reads the same captured values: `helper` is the captured 4x,
    # never Provider's own `helper` (3x), and `xs` is the captured array.
    u = [0.4]
    stream(key, position, n) = random_normals(random_fold(key, position), 0, n)
    m = RKPPLModel(quote
        a ~ Normal(0,1)
        mu = helper(a) .+ xs
        y .~ Normal.(mu,1)
        ynew .~ Normal.(mu, 2.0)
    end; mod=Provider, bindings=(; helper=times(4.0), xs=[1.0, 2.0]))
    fit = m() | (; y=[0.3, -0.2])
    q = prepare_generated(fit, (:ynew,); keyed=true)
    @test keyed_sites(q) == [:ynew => :site]
    expected = (4.0 * u[1] .+ [1.0, 2.0]) .+ 2.0 .* stream(7, 3, 2)
    @test q(u, (; ynew=7), 3).ynew ≈ expected
    # A deep copy of the binding keeps the captured values in its recipe.
    @test prepare_generated(deepcopy(fit), (:ynew,); keyed=true)(u, (; ynew=7), 3).ynew ≈ expected
    # A captured helper alone: without its binding, the second lowering
    # would read Provider's `helper` under the same name.
    n = RKPPLModel(quote
        a ~ Normal(0,1)
        y ~ Normal(helper(a),1)
        ynew ~ Normal(helper(a),1)
    end; mod=Provider, bindings=(; helper=times(4.0)))
    r = prepare_generated(n() | (; y=0.7), (:ynew,); keyed=true)(u, (; ynew=5), 2)
    @test r.ynew ≈ 4.0 * u[1] + random_normal(random_fold(5, 2), 0)
end

@testset "captured law families keep their built-in lowerings" begin
    # A built-in law spelling is syntax: a module's own binding of the name
    # is not consulted (rkppl-use §2), and a captured binding is such a
    # binding (§1). Provider imports no Distributions, so only the spelling
    # makes `Normal` the built-in law here. Snag `rkppl-captured-b-6dc0de84`.
    check(() -> RKPPLModel(main; mod=Provider,
        bindings=(; helper=times(4.0), Normal)), (; y=0.7), 4.0)
    dotted = quote
        a ~ Normal(0, 1)
        mu = helper(a)
        y .~ Normal.(mu, 1)
    end
    for law in (Normal, x -> error("a law spelling consulted its binding"))
        check(() -> RKPPLModel(dotted; mod=Provider,
            bindings=(; helper=times(4.0), Normal=law)), (; y=[0.1, 0.4]), 4.0)
    end
    # The same values and gradients as the module-visible spellings, inside
    # a captured submodel, in a child whose caller holds the binding, and in
    # both arms of a law chosen by a condition.
    function same_target(captured, reference, data, observed, us)
        for u in us
            pc = prepare_sampler(captured(; data...) | observed, u; backend)
            pr = prepare_sampler(reference(; data...) | observed, u; backend)
            vc, gc = sampler_value_and_gradient!(pc, similar(u), u)
            vr, gr = sampler_value_and_gradient!(pr, similar(u), u)
            @test vc ≈ vr
            @test gc ≈ gr
        end
    end
    child = :(scale_of(x) = begin
        rho ~ LogNormal(0, 1)
        return rho * x
    end)
    parent = quote
        a ~ Normal(0, 1)
        q ~ scale_of(a)
        y .~ Normal.(q, 1)
    end
    laws = (; LogNormal, Normal)
    reference = RKPPLModel(parent; mod=Provider,
        bindings=(; scale_of=RKPPLSubmodel(child; mod=Provider)))
    own = RKPPLModel(parent; mod=Provider, bindings=(; Normal,
        scale_of=RKPPLSubmodel(child; mod=Provider, bindings=laws)))
    callers = RKPPLModel(parent; mod=Provider,
        bindings=merge(laws, (; scale_of=RKPPLSubmodel(child; mod=Provider))))
    us = ([0.3, -0.2], [-0.5, 0.4])
    same_target(own, reference, (;), (; y=[0.1, 0.4]), us)
    same_target(callers, reference, (;), (; y=[0.1, 0.4]), us)
    chosen = quote
        x ~ fam == 1 ? LogNormal(m0, 1) : restricted(Normal(m0, 1), 0, Inf)
        y .~ Normal.(x, 1.0)
    end
    for fam in (0, 1)
        same_target(RKPPLModel(chosen; mod=Provider, bindings=laws),
            RKPPLModel(chosen; mod=Provider), (; fam, m0=0.2), (; y=[1.2, 0.7]),
            ([0.1], [-0.3]))
    end
end
end

# An SMC coordinate is a record of programs: its bounds and its law. Julia 1.13
# compares an array literal inside an expression by object identity.
@testset "a record of programs compares by value" begin
    same = ReactiveKernelsPPL._same_program
    record(v) = (; hi = Expr(:call, :f, v), law = (:b => Expr(:call, :g, v), 1))
    @test same(record([0.1, 0.2]), record([0.1, 0.2]))
    @test !same(record([0.1, 0.2]), record([0.1, 0.3]))
    @test !same(record([1.0, 2.0]), record([1, 2]))
    @test !same((; hi = 1), (; lo = 1))
end
