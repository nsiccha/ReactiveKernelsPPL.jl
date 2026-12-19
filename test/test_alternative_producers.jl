# A generated kernel statement that defines a supplied name is declared an
# alternative producer, `@recipe name = …`: ReactiveKernels 0.2 reads a kernel
# body in order, as Julia reads a function body, and refuses a plain
# assignment to an argument or to a name assigned above (RK decision
# `ReactiveKernels:julia-syntax/decisions/2026-12-11T20-22-02-464-092l7a1`,
# RKPPL todo `2026-12-11T20-23-23-531-0ed8t03`). RK 0.1.674 accepts the
# declaration, so a model means the same on both.
module AlternativeProducersTests
using Test, ReactiveKernelsPPL
using Distributions: LogNormal, Normal, Uniform, logpdf
import ReactiveKernels as RK
const R = ReactiveKernelsPPL

statements(def) = filter(s -> !(s isa LineNumberNode), def.args[2].args)
declared(s) = Meta.isexpr(s, :macrocall) && s.args[1] === Symbol("@recipe")

@testset "a statement defining a supplied name is declared an alternative producer" begin
    def = :(f(T, x::Float64) = begin
        T = g(x)
        y = T + 1
        (a, b) = h(y)
        y = 2
        z[1] = 3
        b::Float64
        b = 4
    end)
    body = statements(R._declare_alternative_producers(def))
    # An argument, assigned.
    @test declared(body[1]) && body[1].args[end] == :(T = g(x))
    @test body[2] == :(y = T + 1)
    @test body[3] == :((a, b) = h(y))
    # A name an earlier statement assigns.
    @test declared(body[4]) && body[4].args[end] == :(y = 2)
    # An entry written is no definition of the name.
    @test body[5] == :(z[1] = 3)
    # A destructured name, assigned again.
    @test declared(body[7]) && body[7].args[end] == :(b = 4)
    # Nothing to declare: the definition itself.
    plain = :(f(x) = begin
        y = x
    end)
    @test R._declare_alternative_producers(plain) === plain
end

@testset "alternative producers replay with the current helpers" begin
    cache = KernelBuildCache()
    entry = graph = nothing
    for (delta, literal, reuse) in ((1.0, 2.0, false), (-2.0, 2.0, true), (-2.0, 5.0, false))
        mod = Module(gensym(:Helpers))
        Core.eval(mod, :(using ReactiveKernels))
        Core.eval(mod, quote
            adjust(x) = x + $delta
            @kernel scale_value(x::Float64) = x * $delta
        end)
        adjust, scale = GlobalRef(mod, :adjust), GlobalRef(mod, :scale_value)
        raw = :(f(x::Float64, y::Float64, z::Float64, bias::Float64) = begin
            y = $adjust(x)
            z = $scale(y)
            bias = $adjust($literal)
            out = z + bias
            return out
        end)
        def = R._declare_alternative_producers(raw)
        # Match build_kernel's latest world after Core.eval. Preparation
        # also inspects this iteration's helper bindings.
        spec, replay = Base.invokelatest(R._cached_build_spec, cache, def)
        @test replay !== nothing
        @test (cache.entry === entry) == reuse
        @test spec.graph !== graph
        entry, graph = cache.entry, spec.graph
        computed = Base.invokelatest(RK.prepare, spec; have=(:x,), want=:out)
        supplied = Base.invokelatest(RK.prepare, spec; have=(:x, :y), want=:out)
        @test Base.invokelatest(computed, 3.0) == (3.0 + delta) * delta + literal + delta
        @test Base.invokelatest(supplied, 3.0, 7.0) == 7.0 * delta + literal + delta
    end
end

@testset "only direct calls in recipe assignments get native call slots" begin
    mod = Module(gensym(:Helpers))
    Core.eval(mod, :(adjust(x) = x + 1))
    adjust = GlobalRef(mod, :adjust)
    raw = :(f(x, y) = begin
        a = $adjust(x)
        y = $adjust(a)
        b = $adjust(y)
        @other c = $adjust(b)
    end)
    # Declaring the alternative preserves both the wrapper and the call order.
    plain, calls = R._build_template(raw)
    template, wrapped = R._build_template(R._declare_alternative_producers(raw))
    @test template == R._declare_alternative_producers(plain)
    @test wrapped == calls
    @test length(wrapped) == 3

    # A computed argument still needs expansion with the current operands.
    def = R._declare_alternative_producers(:(f(x, y) = begin
        y = $adjust(x + 1)
    end))
    template, calls = R._build_template(def)
    @test isempty(calls)
    @test !R._stage_source!(Dict{Tuple{Module,Symbol},Any}(), template)
end

# The two statements RKPPL generates for a supplied name: a number bound to a
# data name, read in a definition (`T = _bound_value(_rkppl_value_T)` beside
# the data column `T`), and the checked values of an observed `@scan` array.
# Built and evaluated on whichever ReactiveKernels is loaded.
@testset "a model whose kernel defines supplied names" begin
    ast = quote
        mu ~ Normal(0, 1)
        h = mu + T
        @scan begin
            y[1] ~ Normal(h - T, s)
            for t in 2:T
                y[t] ~ Normal(y[t - 1], s)
            end
        end
    end
    data = (; y = [0.1, 0.3, -0.2, 0.4], T = 4, s = 0.7)
    bound = bind_data(lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__), data)
    # The seed plate closes over h. Check both the plan and the actual
    # kernel before RK expands it, even on versions allowing forward reads.
    seed = :_rkppl_scan_seed_1_y
    order = R.topological_order(bound)
    @test findfirst(==(:h), order) < findfirst(==(seed), order)
    def = kernel_expr(bound, assign_layout(bound))
    emitted = R._assigned_name.(statements(def))
    @test findfirst(==(:h), emitted) < findfirst(==(seed), emitted)
    @test any(declared, statements(def))
    @test R._declare_alternative_producers(def) === def
    program = R._program_identity(def)
    built = build_kernel(bound)
    cache = KernelBuildCache()
    for model in (built, build_kernel(bound; cache), build_kernel(bound; cache))
        @test R._same_program(model.program, program)
        q = prepare_query(model, bound, :sampler)
        for mu in (-0.4, 0.0, 1.3)
            y, s = data.y, data.s
            expected = logpdf(Normal(0, 1), mu) + logpdf(Normal(mu, s), y[1]) +
                sum(logpdf(Normal(y[t - 1], s), y[t]) for t in 2:length(y))
            @test Base.invokelatest(q, [mu]) ≈ expected
        end
    end
end

@testset "a scan follows its seed inputs and precedes its named and inline consumers" begin
    for inline in (false, true), n in (1, 4)
        scale = inline ? :(sqrt.(h)) : :sigma
        ast = quote
            a ~ Normal(0, 1)
            initial = exp(a)
            @scan begin
                h[1] = initial
                for t in 2:T
                    h[t] = initial + 0.5 * h[t - 1]
                end
            end
            y .~ Normal.(0, $scale)
        end
        inline || insert!(ast.args, length(ast.args), :(sigma = sqrt.(h)))
        data = (; T = n, y = [0.2 * i - 0.3 for i in 1:n])
        plan = bind_data(lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__), data)
        body = statements(kernel_expr(plan, assign_layout(plan)))
        names = R._assigned_name.(body)
        h = findfirst(==(:h), names)
        @test findfirst(==(:initial), names) < h
        if !inline
            @test h < findfirst(==(:sigma), names)
        end
        built = build_kernel(plan)
        q = prepare_query(built, plan, :likelihood)
        for a in (-0.4, 0.7)
            variance = exp(a)
            expected = 0.0
            for y in data.y
                expected += logpdf(Normal(0, sqrt(variance)), y)
                variance = exp(a) + 0.5 * variance
            end
            @test Base.invokelatest(q, [a]) ≈ expected
        end
    end
end

# The names a kernel's statements read above the statement that defines them,
# each with the statement reading it. ReactiveKernels 0.2 refuses these; this
# finds them in the definition, so on any ReactiveKernels. An argument is
# defined from the start, and a name with two producers from its first.
function forward_reads(def)
    body = statements(def)
    first_definition = Dict{Symbol,Int}()
    for (i, s) in enumerate(body), name in R._assigned_names(s)
        get!(first_definition, name, i)
    end
    for a in def.args[1].args[2:end], name in R._bound_target_names(a)
        delete!(first_definition, name)
    end
    return [name => s for (i, s) in enumerate(body) if Meta.isexpr(s, :(=), 2)
        for name in sort!(collect(R._statement_value_reads!(Set{Symbol}(), s.args[2])))
        if get(first_definition, name, 0) > i]
end

# A plate cell's bound computed from data is a column the program reads by
# name, while binding folds its numbers into the layout. The transform must
# follow the column (snag `rkppl-bounded-la-c0713d3a`).
mean_floor(x) = 0.1 * sum(x) / length(x)
@rkppl floored_scale(basis) = begin
    floor = mean_floor(basis)
    rho ~ restricted(LogNormal(0.0, 1.0), floor, Inf)
    return rho
end

@testset "a transform follows the data column its bound reads" begin
    # A forward read, and the same statements in order.
    @test only(forward_reads(:(f(x) = begin
        y = z + x
        z = 2x
    end))).first === :z
    @test isempty(forward_reads(:(f(x) = begin
        z = 2x
        y = z + x
    end)))

    data = (; bases = [[1.0, 2.0, 3.0], [4.0, 6.0]], y = [0.3, -0.2])
    lo = mean_floor.(data.bases)
    above(u) = (lo .+ exp.(u), sum(u))
    cell(law) = quote
        @plate for i in eachindex(bases)
            lo = mean_floor(bases[i])
            r[i] ~ $law
        end
        y .~ Normal.(r, 1.0)
    end
    models = [
        # One floor per member, from the submodel each cell calls.
        (quote
            @plate for i in eachindex(bases)
                m[i] ~ floored_scale(bases[i])
                r[i] = m[i]
            end
            y .~ Normal.(r, 1.0)
        end, LogNormal(0, 1), above),
        (cell(:(restricted(LogNormal(0.0, 1.0), lo, Inf))), LogNormal(0, 1), above),
        (cell(:(restricted(Normal(0.0, 1.0), -Inf, lo))), Normal(),
            u -> (lo .- exp.(u), sum(u))),
        (cell(:(Uniform(lo, lo + 2.0))), Uniform.(lo, lo .+ 2),
            u -> (p = @.(inv(1 + exp(-u))); (lo .+ 2 .* p, sum(@.(log(2 * p * (1 - p))))))),
    ]
    for (ast, prior, transform) in models
        plan = bind_data(lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__), data)
        @test isempty(forward_reads(kernel_expr(plan, assign_layout(plan))))
        cache = KernelBuildCache()
        for built in (build_kernel(plan), build_kernel(plan; cache), build_kernel(plan; cache))
            density = prepare_query(built, plan, :sampler)
            for u in ([0.4, -0.7], [-1.1, 0.2])
                r, logjac = transform(u)
                @test Base.invokelatest(density, u) ≈
                    sum(logpdf.(prior, r)) + sum(logpdf.(Normal.(r, 1), data.y)) + logjac
            end
        end
    end
end

# The plain assignments in each `plate(...) do` or `scan(...) do` cell of a
# kernel definition that rebind a name the cell already has: one of its
# arguments, a name it captures from an enclosing scope, or a name it
# assigned above. A Julia closure assigning a captured name would rebind it,
# and RK 0.2 refuses each of these in a cell (its `@recipe` declaration
# aside). Checked on the definition, so on any ReactiveKernels.
function cell_rebindings(def)
    scope = Set{Symbol}()
    for a in def.args[1].args[2:end]
        a isa Symbol ? push!(scope, a) :
            Meta.isexpr(a, :(::), 2) && a.args[1] isa Symbol && push!(scope, a.args[1])
    end
    for s in statements(def)
        nm = R._assigned_name(s)
        nm isa Symbol && push!(scope, nm)
    end
    return cell_rebindings!(Pair{Symbol,Any}[], def.args[2], scope)
end
function cell_rebindings!(found, ex, scope::Set{Symbol})
    ex isa Expr || return found
    if Meta.isexpr(ex, :do, 2) && Meta.isexpr(ex.args[1], :call) &&
            ex.args[1].args[1] in (:plate, :scan)
        lambda = ex.args[2]
        params = Meta.isexpr(lambda.args[1], :tuple) ? lambda.args[1].args : Any[lambda.args[1]]
        inner = union(scope, Set{Symbol}(p for p in params if p isa Symbol))
        foreach(a -> cell_rebindings!(found, a, scope), ex.args[1].args)
        for s in statements(lambda)
            nm = Meta.isexpr(s, :(=), 2) && s.args[1] isa Symbol ? s.args[1] : nothing
            nm !== nothing && nm in inner && push!(found, nm => s)
            cell_rebindings!(found, s, inner)
            nm === nothing || push!(inner, nm)
        end
        return found
    end
    foreach(a -> cell_rebindings!(found, a, scope), ex.args)
    return found
end

@testset "the cell check finds a cell rebinding a captured name or an argument" begin
    def = :(f(x) = begin
        h = g(x)
        v = plate(h, x) do a, b
            h = a
            b = 2a
            c = a + b
            c = 1
            @recipe a = b
            c
        end
    end)
    @test first.(cell_rebindings(def)) == [:h, :b, :c]
end

# An observed `@scan` per group holds each row's density in a column of the
# model, `_rkppl_scan_density_y`, which the cell that sums it reads by that
# name. The cell takes the column through an argument of the column's name,
# as a Julia closure argument shadows the name it captures, instead of
# assigning the captured name (`_name_held_lanes!`).
@testset "a plate cell reads the values it holds through arguments" begin
    ast = quote
        phi ~ Normal(0, 0.5)
        ls ~ Normal(0, 1)
        sigma = exp(ls)
        @plate for g in eachindex(y)
            @scan begin
                y[g][1] ~ Normal(mu[g][1], sigma)
                for t in 2:length(y[g])
                    y[g][t] ~ Normal(mu[g][t] + phi * (y[g][t - 1] - mu[g][t - 1]), sigma)
                end
            end
        end
    end
    for lengths in ([3, 1, 2], [1, 4])
        y = [[0.3sin(3g + t) for t in 1:n] for (g, n) in enumerate(lengths)]
        mu = [[0.1g - 0.05t for t in 1:n] for (g, n) in enumerate(lengths)]
        data = (; y, mu)
        bound = bind_data(lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__), data)
        def = kernel_expr(bound, assign_layout(bound))
        @test isempty(cell_rebindings(def))
        built = build_kernel(bound)
        @test coordinate_names(built.layout) == [:phi, :ls]
        q = prepare_query(built, bound, :likelihood)
        for (phi, ls) in ((0.3, -0.2), (-0.6, 0.4))
            sigma = exp(ls)
            expected = sum(zip(y, mu)) do (yg, m)
                logpdf(Normal(m[1], sigma), yg[1]) +
                    sum(logpdf(Normal(m[t] + phi * (yg[t - 1] - m[t - 1]), sigma), yg[t])
                        for t in 2:length(yg); init = 0.0)
            end
            @test Base.invokelatest(q, [phi, ls]) ≈ expected rtol = 1e-12
        end
    end
end

end # module
