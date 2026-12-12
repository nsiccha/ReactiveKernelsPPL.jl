# A generated kernel statement that defines a supplied name is declared an
# alternative producer, `@recipe name = …`: ReactiveKernels 0.2 reads a kernel
# body in order, as Julia reads a function body, and refuses a plain
# assignment to an argument or to a name assigned above (RK decision
# `ReactiveKernels:julia-syntax/decisions/2026-12-11T20-22-02-464-092l7a1`,
# RKPPL todo `2026-12-11T20-23-23-531-0ed8t03`). RK 0.1.674 accepts the
# declaration, so a model means the same on both.
module AlternativeProducersTests
using Test, ReactiveKernelsPPL
using Distributions: Normal, logpdf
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

end # module
