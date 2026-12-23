# The world the running task executes in: its compiled code sees the methods
# defined up to this world and no later ones.
@static if isdefined(Base, :tls_world_age)
    _caller_world() = Base.tls_world_age()
else
    _caller_world() = ccall(:jl_get_tls_world_age, UInt, ())
end

# The lowering cache sits after submodel expansion and all inspection of the current
# inputs. Its key describes the actual arguments to the structural pass.
# In particular a computed row partition is evaluated even on a hit.
struct _LoweringEntry
    plan::StructuralPlan
    # References to the caller's module or explicit bindings in the template.
    # The template names this file's sentinel module instead of retaining a
    # builder's otherwise unreachable namespace (and everything bound in it).
    caller_refs::Vector{Tuple{Expr,Int}}
    next_name::Int
end
module _LoweringCaller end

"""
    LoweringCache()

Own the reusable structural work of calls to `lower_rkppl(ast, data; cache)`.
A package may keep the cache in its own image. Every call supplies its current
data and optional frozen record. Input classifications, including the results
of computed index definitions, are evaluated at each call. A function that
`mod` itself defines, such as a helper generated into a builder's module, is
recognized by identity: calls from that module reuse the entry, and another
module's function of the same name lowers anew. Such an entry holds the
function, and with it its module, until the cache drops the entry, so keep
the cache with the builder's definitions. Unrecognized source or
dependencies take the ordinary lowering path. Each result owns its mutable
plan storage. Drop the cache to release its entries.
"""
struct LoweringCache
    lock::ReentrantLock
    entries::Dict{Any,_LoweringEntry}
end
LoweringCache() = LoweringCache(ReentrantLock(), Dict{Any,_LoweringEntry}())

# Only persist module references whose owner already has a durable binding.
# The caller itself may be a fresh, unbound Module: its references use slots.
function _lowering_named_module(m::Module)
    m in (Base, Core, Main) && return true
    # Builders can bind generated modules under their package during image
    # construction. Such a module still owns the builder's private globals.
    Base.isgensym(nameof(m)) && return false
    p = parentmodule(m)
    if p === m
        id = Base.PkgId(m)
        return Base.root_module_exists(id) && Base.root_module(id) === m
    end
    name = nameof(m)
    return ReactiveKernels._global_isconst(p, name) &&
        ReactiveKernels._global_value(p, name) === Some(m) &&
        _lowering_named_module(p)
end

# A kernel can hold numeric constants and preparations. Retain only its port
# identities and graph revision. Definitions constructed anew can miss.
function _lowering_binding(value::KernelSpec)
    # Default providers can close over private modules or fitted values.
    sig = value.call_signature
    sig === nothing || (sig isa ReactiveKernels._KernelCallSignature &&
        all(p -> p === ReactiveKernels._KERNEL_REQUIRED_ARGUMENT, sig.defaults)) || return nothing
    all(n -> haskey(value.ports, n), value.port_order) || return nothing
    return Some((; signature = typeof(sig), ports = [(n, value.ports[n].id)
        for n in value.port_order], have = copy(value.have_names),
        want = copy(value.want_names), version = value.graph.version))
end
function _lowering_binding(@nospecialize(value))
    value === Colon() && return Some(value)
    if value isa Function && Base.issingletontype(typeof(value)) &&
            isempty(typeof(value).parameters) && _lowering_named_module(parentmodule(typeof(value))) &&
            ReactiveKernels._global_value(parentmodule(typeof(value)), nameof(value)) === Some(value)
        return Some(value)
    elseif value isa Module && _lowering_named_module(value)
        return Some(value)
    elseif value isa Type && (value isa DataType || value isa UnionAll) &&
            isdefined(parentmodule(value), nameof(value)) &&
            getglobal(parentmodule(value), nameof(value)) === value &&
            _lowering_named_module(parentmodule(value))
        return Some(value)
    end
    return nothing
end

struct _UncacheableLowering end
const _UNCACHEABLE_LOWERING = _UncacheableLowering()

# A function that the module a name is read from defines itself, such as a
# helper a builder emits into its generated module, guards an entry by
# identity. Another module's function of the same name lowers anew, while a
# new method of the same function keeps the entry: a hit calls it through the
# current module, as fresh lowering does. The key holds the function, and so
# its module, while the cache holds the entry: keep the cache with the
# builder's module, as a package that retains its definitions does.
function _lowering_own_function(mod::Module, @nospecialize(value))
    value isa Function && Base.issingletontype(typeof(value)) &&
        isempty(typeof(value).parameters) && parentmodule(typeof(value)) === mod ||
        return nothing
    return Some(value)
end

# Read (including the absence of) the binding without forcing an import into
# the caller's namespace. Julia's lookup must still see later definitions.
function _lowering_global(mod::Module, name::Symbol)
    binding = ReactiveKernels._global_value(mod, name)
    binding === nothing && return nothing
    value = something(binding)
    if haskey(_BASE_NUMBERS, name) && ReactiveKernels._binding_owner(mod, name) in
            (Base, Base.MathConstants)
        return (GlobalRef, Base, name)
    end
    guard = _lowering_binding(value)
    guard === nothing && (guard = _lowering_own_function(mod, value))
    guard === nothing && return _UNCACHEABLE_LOWERING
    return (ReactiveKernels._global_isconst(mod, name), something(guard))
end

# Julia compares numeric literals of different types by value. Tag them in
# the key: a model helper may dispatch on the literal's actual type.
_lowering_syntax(x::Number, mod, bindings) = isprimitivetype(typeof(x)) &&
    parentmodule(typeof(x)) in (Base, Core) ?
    (typeof(x), x) : _UNCACHEABLE_LOWERING
_lowering_syntax(x::Union{LineNumberNode,String,Char,Nothing}, mod, bindings) = x
_lowering_syntax(x, mod, bindings) = _UNCACHEABLE_LOWERING
function _lowering_syntax(x::Symbol, mod, bindings)
    value = get!(bindings, x) do
        _lowering_global(mod, x)
    end
    return value === _UNCACHEABLE_LOWERING ? value : x
end
# The structural pass treats an ordinary closure as an opaque call. Its
# concrete type determines dispatch. Restore the current instance on replay
# instead of retaining a previous builder's fitted values. Graphs additionally
# depend on their ports and revision. Other objects need an explicit guard.
function _lowering_syntax(x::_CapturedRef, mod, bindings)
    value = x.value
    if value isa _KernelObject
        # Lowering checks endpoint names. Replay restores the current owner,
        # whose frozen graph is spliced only when building the program.
        return (_CapturedRef, x.name, typeof(value), ReactiveKernels.kernel_endpoint_names(value))
    elseif value isa Function
        return (_CapturedRef, x.name, typeof(value))
    end
    guard = _lowering_binding(value)
    guard === nothing && return _UNCACHEABLE_LOWERING
    return (_CapturedRef, x.name, something(guard))
end
function _lowering_syntax(x::GlobalRef, mod, bindings)
    x.mod === mod || _lowering_named_module(x.mod) || return _UNCACHEABLE_LOWERING
    value = _lowering_global(x.mod, x.name)
    value === _UNCACHEABLE_LOWERING && return value
    scope = x.mod === mod ? _LoweringCaller : x.mod
    bindings[(scope, x.name)] = value
    return (GlobalRef, scope, x.name)
end
function _lowering_syntax(x::QuoteNode, mod, bindings)
    # Expansion quotes values pinned inside submodels, including scalars.
    return x.value isa Symbol ? (QuoteNode, x.value) : _UNCACHEABLE_LOWERING
end
# Inspect a possibly qualified module path without binding an import. A name
# shadowed by a model local can conservatively add an extra dependency.
function _lowering_module_path(x, mod)
    if x isa Symbol
        binding = ReactiveKernels._global_value(mod, x)
    elseif Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        parent = _lowering_module_path(x.args[1], mod)
        parent === nothing && return nothing
        binding = ReactiveKernels._global_value(parent, x.args[2].value)
    else
        return nothing
    end
    binding === nothing && return nothing
    value = something(binding)
    return value isa Module ? value : nothing
end

function _lowering_syntax(x::Expr, mod, bindings)
    # Caller-defined sampling geometry can run arbitrary code during the
    # structural pass. Likewise a mixture can contain an external law.
    if (_is_sample(x) || _is_broadcast_sample(x)) &&
            (_external_rhs(x.args[3]) || _mentions_symbol(x.args[3], :MixtureModel))
        return _UNCACHEABLE_LOWERING
    end
    # Qualified reads of modules must check the terminal binding too. A
    # property of a model value is already described by the model's syntax.
    if Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        parent = _lowering_module_path(x.args[1], mod)
        if parent !== nothing
            _lowering_named_module(parent) || return _UNCACHEABLE_LOWERING
            name = x.args[2].value
            value = _lowering_global(parent, name)
            value === _UNCACHEABLE_LOWERING && return value
            bindings[(parent, name)] = value
        end
    end
    args = Any[]
    for arg in x.args
        item = _lowering_syntax(arg, mod, bindings)
        item === _UNCACHEABLE_LOWERING && return item
        push!(args, item)
    end
    return (Expr, x.head, args)
end

# Find the lexical call heads to relocate in a private copy of the plan.
# A reference outside an expression slot, or a descriptor supplied by a
# client, has no relocation here: leave that program to fresh lowering.
function _lowering_slots!(slots, x, mod, bindings)
    if x isa Expr
        for (i, arg) in pairs(x.args)
            if arg isa _CapturedRef
                push!(slots, (x, i))
            elseif arg isa GlobalRef && arg.mod === mod
                # A lexical dependency introduced by a rewrite needs its own
                # guard. Leave it to ordinary lowering until it has one.
                (haskey(bindings, arg.name) || haskey(bindings, (_LoweringCaller, arg.name))) ||
                    return false
                push!(slots, (x, i))
            else
                _lowering_slots!(slots, arg, mod, bindings) || return false
            end
        end
    elseif x isa _CapturedRef
        return false  # only expression slots can be relocated
    elseif x isa GlobalRef
        x.mod !== mod && _lowering_named_module(x.mod) || return false
        haskey(bindings, (x.mod, x.name)) && return true
        # Compiler-inserted references can also name the package's fixed
        # helpers. Mutable kernel graphs need a source guard for their revision.
        binding = ReactiveKernels._global_value(x.mod, x.name)
        return binding !== nothing && ReactiveKernels._global_isconst(x.mod, x.name) &&
            something(binding) isa Union{Function,Type} &&
            _lowering_binding(something(binding)) !== nothing
    elseif x isa Union{Nothing,Symbol,String,LineNumberNode,Char,Bool} ||
            (x isa Number && isprimitivetype(typeof(x)) && parentmodule(typeof(x)) in (Base, Core))
        return true
    elseif x isa Dict
        return all(p -> _lowering_slots!(slots, p, mod, bindings), x)
    elseif x isa Union{Array,Set,Tuple,NamedTuple}
        return all(a -> _lowering_slots!(slots, a, mod, bindings), x)
    elseif x isa Union{QuoteNode,Pair} || parentmodule(typeof(x)) === @__MODULE__
        return all(i -> _lowering_slots!(slots, getfield(x, i), mod, bindings), 1:nfields(x))
    else
        return false
    end
    return true
end

function _replay_lowering(entry::_LoweringEntry, mod, captures)
    plan, refs = deepcopy((entry.plan, entry.caller_refs))
    # Repeated reads of one slot stay identical. In particular, two
    # projections of the same call must still share a destructuring.
    current = isempty(captures) ? nothing : Dict{Symbol,_CapturedRef}()
    for (ex, i) in refs
        ref = ex.args[i]
        if ref isa _CapturedRef
            ex.args[i] = get!(current, ref.name) do
                _CapturedRef(ref.name, captures[ref.name])
            end
        else
            ex.args[i] = GlobalRef(mod, ref.name)
        end
    end
    return plan
end

function _lowering_key(ast, data, mod, conditioned, array_entries, observing)
    bindings = Dict{Union{Tuple{Module,Symbol},Symbol},Any}()
    syntax = _lowering_syntax(ast, mod, bindings)
    syntax === _UNCACHEABLE_LOWERING && return nothing
    names = task_local_storage(ReactiveKernels._KERNEL_EXPANSION_NAMES)
    key = (syntax, bindings, copy(data), copy(conditioned), copy(array_entries), copy(observing),
        names.fingerprint, names.count,
        _lowering_named_module(mod) ? Base.fullname(mod) : nothing)
    return (; key, names, bindings)
end

# A translated model can change while its owner stays the same. Compare the
# actual syntax (including literal types) and re-read even previously absent
# names. The snapshot also covers names introduced by the surface rewrites.
function _matches_source(entry::_BindingSource, key, source, mod)
    isequal(entry.key, key) && ReactiveKernels._exact_equal(entry.source, source) ||
        return false
    for (ref, guard) in entry.bindings
        scope, name = ref isa Symbol ? (mod, ref) : ref
        scope === _LoweringCaller && (scope = mod)
        isequal(_lowering_global(scope, name), guard) || return false
    end
    return true
end

# Do not skip a caller's sampling_fragment hook, even one that returned
# nothing last time. Dotted operators also consult their undotted binding
# in _module_own_heads, even when the resulting syntax stays dotted.
function _source_dependencies!(bindings, x, mod)
    x isa Expr || return true
    if _is_sample(x) || _is_broadcast_sample(x)
        parts = _constructor_parts(x.args[3])
        parts === nothing && return false
        binding = ReactiveKernels._global_value(mod, parts.head)
        if binding !== nothing
            which(sampling_fragment, Tuple{Core.Typeof(something(binding))}) ===
                which(sampling_fragment, Tuple{Any}) || return false
        end
    elseif x.head === :call && !isempty(x.args) && x.args[1] isa Symbol
        op = _undotted_operator(x.args[1])
        op === nothing || _lowering_syntax(op, mod, bindings) !== _UNCACHEABLE_LOWERING ||
            return false
    elseif x.head === :macrocall && !_is_block_macro(x)
        return false
    end
    return all(a -> _source_dependencies!(bindings, a, mod), x.args)
end

function _remember_source!(cache, key, source, fitted, draws, next_name)
    bindings = Dict{Union{Tuple{Module,Symbol},Symbol},Any}()
    for ex in (source, draws.model)
        _lowering_syntax(ex, draws.mod, bindings) === _UNCACHEABLE_LOWERING && return
        _source_dependencies!(bindings, ex, draws.mod) || return
    end
    # Neither the first result nor any subsequent public draw may edit the
    # template. Copy the programs together to preserve shared statements.
    saved, fit, draw = deepcopy((source, fitted, draws))
    entry = _BindingSource(key, saved, bindings, fit, draw, next_name)
    lock(() -> cache.source = entry, cache.lock)
    return nothing
end

function _cached_lowering(cache::LoweringCache, ast, data, mod;
        submodel_scopes, conditioned, array_entries, observing, captures)
    lower() = _lower_rkppl_once(ast, data, mod; submodel_scopes, conditioned,
        array_entries, observing)
    source = _lowering_key(ast, data, mod, conditioned, array_entries, observing)
    source === nothing && return lower()
    (; key, names, bindings) = source
    entry = lock(() -> get(cache.entries, key, nothing), cache.lock)
    if entry !== nothing
        names.count = entry.next_name
        return _with(_replay_lowering(entry, mod, captures); submodel_scopes)
    end

    plan = lower()
    # No lexical submodel record, documentation, frozen record or data store
    # belongs to this template. The calling lowering attaches its fresh ones.
    template = _with(plan; submodel_scopes = SubmodelScope[])
    slots = Tuple{Expr,Int}[]
    if _lowering_slots!(slots, template, mod, bindings)
        template, slots = deepcopy((template, slots))
        for (ex, i) in slots
            ref = ex.args[i]
            ex.args[i] = ref isa _CapturedRef ? _CapturedRef(ref.name, nothing) :
                GlobalRef(_LoweringCaller, ref.name)
        end
        lock(cache.lock) do
            get!(cache.entries, key, _LoweringEntry(template, slots, names.count))
        end
    end
    return plan
end

# Only binding and internal builds see the private plan. Unlike LoweringCache,
# which replays into a caller's module, a binding may reuse analyses of the
# original plan only in that module and method world. Keep lexical scopes, temporary
# namespaces and user labels in level maps out of long-lived entries.
function _binding_lowering(cache::_BindingCache, ast, data, mod;
        submodel_scopes, conditioned, array_entries, observing)
    lower() = _lower_rkppl_once(ast, data, mod; submodel_scopes, conditioned,
        array_entries, observing)
    isempty(submodel_scopes) && _lowering_named_module(mod) || return lower(), false
    source = _lowering_key(ast, data, mod, conditioned, array_entries, observing)
    source === nothing && return lower(), false
    key = (mod, _caller_world(), source.key)
    entry = lock(() -> cache.entry, cache.lock)
    if entry !== nothing && isequal(entry.key, key)
        source.names.count = entry.next_name
        return entry.plan, true
    end
    plan = lower()
    if isempty(plan.levelmaps) &&
            _lowering_slots!(Tuple{Expr,Int}[], plan, mod, source.bindings)
        # Detach from both the first public plan and its authored expressions.
        template = _BindingLowering(key, deepcopy(plan), source.names.count)
        lock(() -> cache.entry = template, cache.lock)
    end
    return plan, false
end

function _public_binding(bound::StructuralPlan, world, owner)
    # Copy the structural containers together, preserving their aliases without
    # copying the caller's data. Keep the original structure on the copy's weak
    # cache, never a link from the shared lowering back to a public binding.
    structure = _with(bound; columns = Dict{Symbol,ColumnData}(),
        data_values = nothing, draw_source = nothing)
    result = _with(deepcopy(structure); columns = bound.columns,
        data_values = bound.data_values, draw_source = bound.draw_source)
    cache = _structural_cache(result)
    cache.model_builds = owner
    cache.entries[:binding_structure] = (world, structure)
    return result
end

# Only compare the closed set of syntax and records admitted by
# _lowering_slots!. An edit, even to a nested literal's type, must take the
# ordinary path. Do not call equality methods on caller-supplied objects.
function _same_binding_field(a, b)::Bool
    a === b && return true
    typeof(a) === typeof(b) || return false
    if a isa Expr
        return a.head === b.head && _same_binding_field(a.args, b.args)
    elseif a isa Union{Array,Dict,Set}
        a isa Array && size(a) != size(b) && return false
        length(a) == length(b) || return false
        # Untyped: `a` and `b` are any two collections of one type (see the
        # comment on `_untyped`).
        for (x, y) in _untyped(zip)(a, b)
            _same_binding_field(x, y) || return false
        end
        return true
    elseif a isa Union{QuoteNode,Pair,Tuple,NamedTuple} || parentmodule(typeof(a)) === @__MODULE__
        for i in 1:nfields(a)
            _same_binding_field(getfield(a, i), getfield(b, i)) || return false
        end
        return true
    end
    return false
end

# Build against the original analysis keys only while the detached copy
# still describes that structure. Reattach the current binding for all
# column, size and data-fact checks. The public plan owns the layout.
function _build_analysis_plan(plan::StructuralPlan)
    cache = _structural_cache(plan)
    stored = lock(() -> get(cache.entries, :binding_structure, nothing), cache.lock)
    stored === nothing && return plan
    world, structure = stored
    world == _caller_world() || return plan
    _same_binding_field(plan.assignments, structure.assignments) &&
        _same_binding_field(_structure_fields(plan), _structure_fields(structure)) ||
        return plan
    return _with(structure; columns = plan.columns, n_obs = plan.n_obs,
        data_values = plan.data_values, draw_source = plan.draw_source,
        documentation = plan.documentation, plate_data_locals = plan.plate_data_locals)
end
