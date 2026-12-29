# Julia compiles the methods of three setup files without optimization
# (src/setup_code.jl). A helper of theirs that a finished program calls would
# give the right values, only slower: a loop over numbers many times.
# `missing_marks` starts from every program, query and sampler step this process
# has compiled, follows their calls and names each such method that lacks
# `@optimized`. A run of the whole suite or of a shard asks after its last file
# (runtests.jl), so it sees the programs of all of them.
#
# It follows the calls Julia resolved, and of those it left to run time the ones
# whose function is known and whose signature names the package: its function or
# one of its types. Two kinds escape it: a function that itself is unknown, and
# a function of Julia's (`getindex`) on a value of unknown type.
module SetupCodeCalls
using ReactiveKernelsPPL, ReactiveKernels
const PPL = ReactiveKernelsPPL
const Programs = ReactiveKernels.RuntimeGeneratedFunctions

# Functions a user or a sampler calls again and again, beside the programs and
# the queries that are called themselves.
const REPEATED = (:accumulate_cell!, :cell_pullback!, :cell_value_and_gradient!, :constrain,
    :unconstrain, :coordinate_logdensity, :coordinate_slice_step!, :coordinate_slice_sweep!,
    :set_coordinate!, :refresh_products!, :joined_value_and_gradient!, :joined_point,
    :partition_value_and_gradient!, :partition_batch_value_and_gradient!,
    :sampler_value_and_gradient!, :sampler_value_gradient_and_retained!,
    :slice_value_and_gradient!, :predictive_draws, :predictive_draws!, :predictive_laws,
    :discrete_latent_draws, :marginalized_latent_draws, :restore_draws, :gibbs_step!,
    :smc_step, :filter_step, :logjac)
# Callable values that lowering, binding or building use, unlike a query.
const PREPARING = (:RKPPLModel, :_KeyedRelower, :_NsRoot, :_ShapeLookup, :_ShapeCellLookup,
    :_WeakAnchorCollected)
# What evaluates an authored expression from its syntax: a bound that reads other
# values, once per draw, and a data definition over a query's runtime input, once
# per call. Each step is a call left to run time, so optimizing it gains little:
# measured, `constrain` and an input query took between 8% less and 6% more time
# than with optimized code.
const INTERPRETER = (:_eval_value_expr, :_value_symbols)
# The name in the source: the method with the body of a function with keywords
# is `#name#1`.
source_name(m::Method) = String(first(eachsplit(lstrip(String(m.name), '#'), '#')))
interprets(m::Method) = own(m.module) && Symbol(source_name(m)) in INTERPRETER
# A `prepare_…` or `_prepare_…` function works once per preparation, also where
# a call prepares for itself (`predictive_draws(fit, rng)`) or keeps what it
# prepared (`slice_value_and_gradient!`).
prepares(m::Method) = own(m.module) && startswith(lstrip(source_name(m), '_'), "prepare_")

function level(m::Module)
    own = Int(ccall(:jl_get_module_optlevel, Cint, (Any,), m))
    return own == -1 && parentmodule(m) !== m ? level(parentmodule(m)) : own
end
instance(x) = x isa Core.MethodInstance ? x :
    hasproperty(x, :def) && getfield(x, :def) isa Core.MethodInstance ? getfield(x, :def) : nothing
matching(@nospecialize(sig)) = something(Base._methods_by_ftype(sig, -1, Base.get_world_counter()), ())
compiled!(found, m::Method, @nospecialize(sig = Tuple)) = for mi in Base.specializations(m)
    mi === nothing || !isdefined(mi, :cache) || typeintersect(mi.specTypes, sig) === Union{} ||
        push!(found, mi)
end

# The package and its extensions, whose names start with the package's.
own(m::Module) = startswith(String(nameof(Base.moduleroot(m))), "ReactiveKernelsPPL")

# Whether a call can reach this package: it is one of its methods, or a type in
# the signature is the package's (a function's own type included). `sum` of a
# vector of numbers cannot.
own(mi::Core.MethodInstance) = own(mi.def.module) || own_type(mi.specTypes)
own_type(@nospecialize(T)) = T isa UnionAll ? own_type(T.var) || own_type(T.body) :
    T isa Union ? own_type(T.a) || own_type(T.b) :
    T isa TypeVar ? own_type(T.ub) :
    T isa Core.TypeofVararg ? isdefined(T, :T) && own_type(T.T) :
    T isa Module ? own(T) :
    T isa DataType && (own(T.name.module) || any(own_type, T.parameters))

function argument_type(ci, @nospecialize(x))
    T = x isa Core.SSAValue ? ci.ssavaluetypes[x.id] :
        x isa Core.SlotNumber ? ci.slottypes[x.id] :
        x isa Core.Argument ? ci.slottypes[x.n] :
        x isa GlobalRef ? (isdefined(x.mod, x.name) && isconst(x.mod, x.name) ?
            Core.Typeof(getglobal(x.mod, x.name)) : Any) :
        x isa QuoteNode ? Core.Typeof(x.value) : x isa Expr ? Any : Core.Typeof(x)
    return Core.Compiler.widenconst(T)
end
builtin(names...) = Any[typeof(getglobal(Core, n)) for n in names if isdefined(Core, n)]
const LATEST = builtin(:_call_latest, :invokelatest)
const IN_WORLD = builtin(:_call_in_world, :invoke_in_world)
# The signature of a call that Julia left to run time, or `nothing` when the
# function is not known.
function signature(ci, call::Expr)
    types = Any[argument_type(ci, a) for a in call.args]
    f = popfirst!(types)
    if f === typeof(Core._apply_iterate)
        f, types = types[2], Any[Vararg{Any}]
    elseif f in LATEST
        f = popfirst!(types)
    elseif f in IN_WORLD
        f = types[2]; types = types[3:end]
    elseif f === typeof(Core.invoke)
        f = types[1]; types = types[3:end]
    end
    known(@nospecialize(g)) = isconcretetype(g) || Base.isType(g)
    known(f) && !(f <: Core.Builtin) && !(Union{} in types) || return nothing
    # `f(args...; keywords...)`: the function is the third part.
    f === typeof(Core.kwcall) && !(length(types) > 1 && known(types[2])) && return nothing
    return Tuple{f,types...}
end
function callees!(found, ci, @nospecialize(x))
    x isa Expr || return found
    if x.head === :invoke
        mi = instance(x.args[1])
        mi === nothing || !(mi.def isa Method) || !own(mi) || push!(found, mi)
    elseif x.head === :call
        sig = signature(ci, x)
        sig === nothing || !own_type(sig) || for match in matching(sig)
            own(match.method.module) && compiled!(found, match.method, sig)
        end
    end
    foreach(a -> callees!(found, ci, a), x.args)
    return found
end

function finished_programs()
    roots = Core.MethodInstance[]
    foreach(m -> compiled!(roots, m), methods(Programs.generated_callfunc))
    for name in REPEATED
        f = getglobal(PPL, name)
        foreach(m -> compiled!(roots, m), methods(f))
        # A call with keywords compiles a method of its own.
        foreach(m -> compiled!(roots, m.method, m.spec_types),
            matching(Tuple{typeof(Core.kwcall),Any,typeof(f),Vararg{Any}}))
    end
    for name in names(PPL; all = true)
        isdefined(PPL, name) && !startswith(String(name), "#") && !(name in PREPARING) || continue
        T = getglobal(PPL, name)
        body = Base.unwrap_unionall(T)
        body isa DataType && !(T <: Function) && parentmodule(body) === PPL || continue
        for sig in (Tuple{T,Vararg{Any}}, Tuple{typeof(Core.kwcall),Any,T,Vararg{Any}}), m in matching(sig)
            own(m.method.module) && compiled!(roots, m.method, m.spec_types)
        end
    end
    return unique!(roots)
end

program_type(mi) = mi.def in methods(Programs.generated_callfunc) ?
    Base.unwrap_unionall(Base.unwrap_unionall(mi.specTypes).parameters[2]) : nothing
# Whether `mi` is a program that nothing can call any more: one that holds its
# own source, freed with it. The Wren models that tests compare with are such
# programs. ReactiveKernels leaves the source of its programs to the cache
# (`drop_expr`), which never frees it.
function freed(mi)
    program = program_type(mi)
    program isa DataType || return false
    _, cache_tag, _, id, source = program.parameters
    return source !== Nothing && Programs._lookup_body(cache_tag, id) === nothing
end

# The calls that lead from one of the roots to `mi`, the nearest caller first.
function path(caller, mi)
    callers = Core.MethodInstance[]
    while (mi = caller[mi]) !== nothing
        push!(callers, mi)
    end
    return callers
end

# The methods of setup code that `roots` reach, each with its callers, and the
# methods whose calls could not be read. One that only throws is left out: it
# ends the run. The search stops at a method it names: what that calls is setup
# code too.
function unoptimized(roots)
    caller = Dict{Core.MethodInstance,Any}(mi => nothing for mi in roots)
    queue, found, unread = collect(roots), Dict{Method,Any}(), Dict{Method,Any}()
    while !isempty(queue)
        mi = pop!(queue)
        interprets(mi.def) || prepares(mi.def) || push_callees!(caller, queue, found, unread, mi)
    end
    return found, unread
end
function push_callees!(caller, queue, found, unread, mi)
    callees = Core.MethodInstance[]
    if isdefined(mi.def, :generator) && !Base.may_invoke_generator(mi)
        # Julia generates no code for argument types that are not known, which
        # inference also remembers. What ran has known types.
        compiled!(callees, mi.def, mi.specTypes)
    else
        code = try
            Base.code_typed_by_type(mi.specTypes; optimize = true)
        catch err
            unread[mi.def] = err
            return nothing
        end
        if own(mi.def.module) && level(mi.def.module) == 0 &&
                !(!isempty(code) && all(c -> last(c) === Union{}, code))
            get!(() -> path(caller, mi), found, mi.def)
            return nothing
        end
        for (ci, _) in code
            ci isa Core.CodeInfo ? foreach(statement -> callees!(callees, ci, statement), ci.code) :
                freed(mi) || (unread[mi.def] = ErrorException("Julia has no code for $(mi.specTypes)"))
        end
    end
    for callee in callees
        haskey(caller, callee) && continue
        caller[callee] = mi
        push!(queue, callee)
    end
    return nothing
end

place(m::Method) = string(m.name, " at ", basename(string(m.file)), ":", m.line)
# A program has no name and no file: its arguments tell which one it is.
function place(mi::Core.MethodInstance)
    program = program_type(mi)
    program === nothing && return place(mi.def)
    return string("a program of ", program isa DataType ? first(program.parameters) : program)
end
function missing_marks()
    found, unread = Base.invokelatest(() -> unoptimized(finished_programs()))
    return sort!([
        [join([place(m); place.(callers)], ", called by ") for (m, callers) in found];
        [string(place(m), " could not be read: ", sprint(showerror, err)) for (m, err) in unread]])
end
end
