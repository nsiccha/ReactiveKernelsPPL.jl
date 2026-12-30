# The setup code of a model is compiled without optimization, and finished
# programs do not call it (src/setup_code.jl, setup_code_calls.jl).
module SetupCode
using ReactiveKernelsPPL, DifferentiationInterface, Distributions
using LinearAlgebra, Random, Test
import Enzyme
using ..SetupCodeCalls: Programs, compiled!, freed, interprets, level, matching, missing_marks,
    program_type, unoptimized
const PPL = ReactiveKernelsPPL

@testset "setup imports skip quoted names" begin
    names_in(ex) = PPL._names!(Set{Symbol}(), ex)
    found = names_in(:(ReactiveKernels.valtype(v) for v in inputs(f)))
    @test :ReactiveKernels in found && :inputs in found
    @test :valtype ∉ found
    @test PPL.Setup.inputs === PPL.inputs
    @test :valtype in names_in(:(valtype(v)))
    @test :name ∉ names_in(:(getfield(v, :name)))
end

function globals!(found, @nospecialize(x))
    if x isa GlobalRef
        push!(found, x)
    elseif x isa Expr
        foreach(a -> globals!(found, a), x.args)
    elseif x isa Core.ReturnNode && isdefined(x, :val)
        globals!(found, x.val)
    elseif x isa Core.GotoIfNot
        globals!(found, x.cond)
    elseif x isa Core.CodeInfo
        foreach(a -> globals!(found, a), x.code)
    end
    return found
end
setup_methods() = unique!(Method[m for name in names(PPL; all = true) if isdefined(PPL, name)
    for f in (getglobal(PPL, name),) if f isa Union{Function,Type}
    for m in methods(f) if m.module === PPL.Setup])

# Models for a run of this file alone: a gather, a covariance and native draws.
function own_programs()
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    g = repeat(1:4; inner = 5); x = range(-1, 1; length = 20) |> collect; y = 0.4 .* x
    for ast in (
            quote
                mu ~ Normal(0, 5); tau ~ Exponential(5)
                theta[levels(g)] .~ Normal.(mu, tau)
                y .~ Normal.(theta[g] .+ x, 1.0)
            end,
            quote
                s ~ Exponential(1.0)
                eachrow(B[levels(g), 1:2]) .~ MvNormal(zeros(2), s .* [1.0 0.5; 0.5 2.0])
                @plate for i in eachindex(y)
                    y[i] ~ Normal(B[g[i], 1] + B[g[i], 2] * x[i], 1.0)
                end
            end)
        data = (; g, x, y)
        bound = bind_data(lower_rkppl(ast, data; mod = @__MODULE__, conditioned = (:y,)), data)
        built = build_kernel(bound)
        u = collect(range(-0.4, 0.5; length = built.layout.total))
        query = prepare_sampler(built, bound, u; backend)
        value, _ = Base.invokelatest(sampler_value_and_gradient!, query, similar(u), u)
        @test isfinite(value)
        Base.invokelatest(constrain, built.layout, u)
        # Include the path through _flat_draw_values and _internal_name even
        # when this file runs without the generation and prediction tests.
        @test isfinite(Base.invokelatest(logjac, built.layout, u))
    end
end

@testset "finished programs call no setup code" begin
    @test level(PPL.Setup) == 0
    @test level(PPL) == level(PPL.PPLGeneratedModels) != 0
    own_programs()

    # Every name in them means what it means in the main module.
    setup = setup_methods()
    @test length(setup) > 1000
    wrong = [(m.name, g.name) for m in setup if isdefined(m, :source) && m.source !== nothing
        for g in globals!(Set{GlobalRef}(), Base.uncompressed_ast(m))
        if g.mod === PPL.Setup && !startswith(string(g.name), "#") &&
            !(isdefined(g.mod, g.name) && isdefined(PPL, g.name) &&
              getglobal(g.mod, g.name) === getglobal(PPL, g.name))]
    @test isempty(wrong)

    @test isempty(missing_marks())
    # `@inline` and `@traceable` keep a method optimized without `@optimized`.
    @test all(m -> m.module === PPL, [methods(PPL._ppl_rows)...,
        methods(PPL._ppl_categorical_logit_ref_tail)...])
end

# The search above finds a setup method behind an optimized one, whether Julia
# resolved the call, left it to run time, passes keywords, or generates the
# caller from its argument types. It does not look into a preparation, which runs
# once also where a call prepares for itself, or into `_eval_value_expr`.
Core.eval(PPL.Setup, :(@noinline _test_unmarked(x) = x + 1))
Core.eval(PPL, :(@noinline _test_caller(x) = 2 * Setup._test_unmarked(x)))
Core.eval(PPL, :(@noinline _test_late_caller(x) = Setup._test_unmarked(x[1])))
Core.eval(PPL, :(@noinline _test_keyword_caller(x; by) = by * Setup._test_unmarked(x)))
Core.eval(PPL, :(@noinline prepare_test_query(x; by) = by * Setup._test_unmarked(x)))
Core.eval(PPL, :(@noinline _prepare_test_part(x; by) = by * Setup._test_unmarked(x)))
Core.eval(PPL, :(@noinline _test_preparing_caller(x) =
    prepare_test_query(x; by = 3) + _prepare_test_part(x; by = 3)))
Core.eval(PPL, :(@generated _test_generated(x) = x <: Real ? :(2 * Setup._test_unmarked(x)) : :(x)))
# A program that holds its own source, as Wren's models do.
Programs.init(@__MODULE__)
@noinline _test_program(k) = Programs.RuntimeGeneratedFunction(@__MODULE__, @__MODULE__,
    :(_test_argument -> $k + $(GlobalRef(PPL, :_test_caller))(_test_argument)))
# In a function, or the test set would hold the program.
@noinline _use_and_drop_program(k) = (Base.invokelatest(_test_program(k), 1.0); nothing)
@testset "a missing mark is found" begin
    function found(sig)
        roots = Core.MethodInstance[]
        for m in matching(sig)
            compiled!(roots, m.method, m.spec_types)
        end
        @test !isempty(roots)
        methods, unread = unoptimized(roots)
        @test isempty(unread)
        return [m.name for m in keys(methods)]
    end
    @test PPL._test_caller(1.0) == 4
    @test found(Tuple{typeof(PPL._test_caller),Any}) == [:_test_unmarked]
    # `x[1]` of a `Vector{Any}` has no known type.
    @test PPL._test_late_caller(Any[1.0]) == 2
    @test found(Tuple{typeof(PPL._test_late_caller),Any}) == [:_test_unmarked]
    @test PPL._test_keyword_caller(1.0; by = 3) == 6
    @test found(Tuple{typeof(Core.kwcall),Any,typeof(PPL._test_keyword_caller),Any}) == [:_test_unmarked]
    @test PPL._test_preparing_caller(1.0) == 12
    @test isempty(found(Tuple{typeof(PPL._test_preparing_caller),Any}))
    # Julia has no code for `_test_generated(::Any)`, only for the call that ran.
    # `invokelatest`, or Julia 1.10 computes this call while compiling.
    @test Base.invokelatest(PPL._test_generated, 1.0) == 4
    abstract_call = Core.Compiler.specialize_method(only(matching(Tuple{typeof(PPL._test_generated),Any})))
    methods, unread = unoptimized([abstract_call])
    @test [m.name for m in keys(methods)] == [:_test_unmarked] && isempty(unread)
    # A program that holds its own source is followed while something can call it.
    # Julia frees the source with the last use.
    held = _test_program(1)
    @test Base.invokelatest(held, 1.0) == 5
    _use_and_drop_program(2)
    GC.gc()
    programs = Core.MethodInstance[]
    foreach(m -> compiled!(programs, m), Base.methods(Programs.generated_callfunc))
    filter!(mi -> first(program_type(mi).parameters) === (:_test_argument,), programs)
    @test sort!(map(freed, programs)) == [false, true]
    methods, unread = unoptimized(programs)
    @test [m.name for m in keys(methods)] == [:_test_unmarked] && isempty(unread)
    @test Base.invokelatest(held, 2.0) == 7
    # A function with keywords has its body in a method of another name.
    evaluators = filter(m -> m.name !== :_eval_value_expr, [
        m for name in names(PPL; all = true) if contains(string(name), "_eval_value_expr")
        for m in Base.methods(getglobal(PPL, name))])
    @test all(interprets, [evaluators; collect(Base.methods(PPL._eval_value_expr))])
end

# A run of the whole suite, or of this file's shard, searches once more after its
# last file (runtests.jl). It must not find the mark that is missing on purpose.
@testset "the missing mark above does not outlive its test" begin
    Base.delete_method(only(Base.methods(PPL.Setup._test_unmarked)))
    @test isempty(missing_marks())
end

# The site's API pages list the docstrings of the main module.
@testset "docstrings of setup code belong to the main module" begin
    documented = Base.Docs.meta(PPL)
    for name in (:bind_data, :build_kernel, :lower_rkppl, :kernel_expr, :validate_plan)
        docs = documented[Base.Docs.Binding(PPL, name)].docs
        @test !isempty(docs)
        for doc in values(docs)
            @test doc.data[:module] === PPL
            @test basename(doc.data[:path]) in ("contract.jl", "generator.jl", "surface.jl")
        end
    end
    @test isempty(Base.Docs.meta(PPL.Setup))
end
end
