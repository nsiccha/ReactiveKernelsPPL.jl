# The setup code of a model is compiled without optimization, and finished
# programs do not call it (src/setup_code.jl, setup_code_calls.jl).
module SetupCode
using ReactiveKernelsPPL, DifferentiationInterface, Distributions
using LinearAlgebra, Random, Test
import Enzyme
using ..SetupCodeCalls: compiled!, level, missing_marks, unoptimized
const PPL = ReactiveKernelsPPL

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

# The search above finds a setup method also behind an optimized one.
Core.eval(PPL.Setup, :(@noinline _test_unmarked(x) = x + 1))
Core.eval(PPL, :(@noinline _test_caller(x) = 2 * Setup._test_unmarked(x)))
@testset "a missing mark is found" begin
    root = PPL._test_caller
    root(1.0)
    roots = Core.MethodInstance[]
    foreach(m -> compiled!(roots, m), methods(root))
    @test [m.name for m in keys(unoptimized(roots))] == [:_test_unmarked]
end
end
