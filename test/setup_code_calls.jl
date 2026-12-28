# Julia compiles the methods of three setup files without optimization
# (src/setup_code.jl). A helper of theirs that a finished program calls would
# give the right values many times slower. `missing_marks` follows the calls of
# every program this process has compiled and names each such method that lacks
# `@optimized`. A run of the whole suite or of a shard asks after its last file
# (runtests.jl), so it sees the programs of all of them.
module SetupCodeCalls
using ReactiveKernelsPPL, ReactiveKernels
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

# The methods of setup code that `roots` reach, each with a caller. One that
# only throws is left out: it ends the run.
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

function missing_marks()
    found = Base.invokelatest(() -> unoptimized(finished_programs()))
    return sort!([string(m.name, " at ", basename(string(m.file)), ":", m.line, " called by ",
        from === nothing ? "the user" : from.def) for (m, from) in found])
end
end
