# Julia compiles the methods of three setup files without optimization
# (src/setup_code.jl). A helper of theirs that a finished program calls would
# give the right values many times slower, so this file follows the calls of
# every program this process has compiled and names each such method that lacks
# `@optimized`. It runs last: the more test files ran before it, the more
# programs it sees.
module SetupCode
using ReactiveKernelsPPL, ReactiveKernels, DifferentiationInterface, Distributions
using LinearAlgebra, Random, Test
import Enzyme
const PPL = ReactiveKernelsPPL
const Programs = ReactiveKernels.RuntimeGeneratedFunctions

# Functions a user or a sampler calls again and again, beside the programs.
const REPEATED = (:accumulate_cell!, :cell_pullback!, :cell_value_and_gradient!, :constrain,
    :unconstrain, :coordinate_logdensity, :coordinate_slice_step!, :coordinate_slice_sweep!,
    :set_coordinate!, :refresh_products!, :joined_value_and_gradient!, :joined_point,
    :partition_value_and_gradient!, :partition_batch_value_and_gradient!,
    :sampler_value_and_gradient!, :sampler_value_gradient_and_retained!,
    :slice_value_and_gradient!, :predictive_draws, :predictive_draws!, :predictive_laws,
    :discrete_latent_draws, :marginalized_latent_draws, :restore_draws)

function level(m::Module)
    own = Int(ccall(:jl_get_module_optlevel, Cint, (Any,), m))
    return own == -1 && parentmodule(m) !== m ? level(parentmodule(m)) : own
end
instance(x) = x isa Core.MethodInstance ? x :
    hasproperty(x, :def) && getfield(x, :def) isa Core.MethodInstance ? getfield(x, :def) : nothing
function callees!(found, @nospecialize(x))
    x isa Expr || return found
    if x.head === :invoke
        mi = instance(x.args[1])
        mi === nothing || push!(found, mi)
    end
    foreach(a -> callees!(found, a), x.args)
    return found
end
typed(mi) = try
    Base.code_typed_by_type(mi.specTypes; optimize = true)
catch
    Any[]
end

compiled!(roots, m::Method) = for mi in Base.specializations(m)
    mi === nothing || !isdefined(mi, :cache) || push!(roots, mi)
end
function finished_programs()
    roots = Core.MethodInstance[]
    foreach(m -> compiled!(roots, m), methods(Programs.generated_callfunc))
    for name in REPEATED
        foreach(m -> compiled!(roots, m), methods(getglobal(PPL, name)))
    end
    return roots
end

# The methods of setup code that `roots` reach, each with a
# caller. One that only throws is left out: it ends the run.
function unoptimized(roots)
    caller = Dict{Core.MethodInstance,Any}(mi => nothing for mi in roots)
    queue, found = collect(roots), Dict{Method,Any}()
    while !isempty(queue)
        mi = pop!(queue)
        mi.def isa Method || continue
        code = typed(mi)
        if Base.moduleroot(mi.def.module) === PPL && level(mi.def.module) == 0 &&
                !(!isempty(code) && all(c -> last(c) === Union{}, code))
            get!(found, mi.def, caller[mi])
        end
        for (ci, _) in code, statement in ci.code, callee in callees!(Core.MethodInstance[], statement)
            haskey(caller, callee) && continue
            caller[callee] = mi
            push!(queue, callee)
        end
    end
    return found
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

    found = Base.invokelatest(() -> unoptimized(finished_programs()))
    missing_marks = sort!([string(m.name, " at ", basename(string(m.file)), ":", m.line,
        " called by ", from === nothing ? "the user" : from.def)
        for (m, from) in found])
    foreach(line -> println("not marked `@optimized`: ", line), missing_marks)
    @test isempty(missing_marks)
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
