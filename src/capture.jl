# A resolved lexical reference. Keep the actual value available to the data
# interpreter, just as a GlobalRef gives it a module binding.
# Two definitions may bind the same value today and different values on
# replay. Keep the identity of the lexical slot independent of its value.
mutable struct _CapturedRef
    const name::Symbol
    const value::Any
end
const _SourceRef = Union{GlobalRef,_CapturedRef}
const _KernelObject = Union{KernelObjectSpec,ReactiveKernels._KernelObjectSkeleton}
# Copying syntax must never duplicate a function's state or a child graph.
Base.deepcopy_internal(ref::_CapturedRef, ::IdDict) = ref
Base.show(io::IO, ref::_CapturedRef) = print(io, ref.name)
_binding_value(ref::GlobalRef) = getglobal(ref.mod, ref.name)
_binding_value(ref::_CapturedRef) = ref.value
# ReactiveKernels reads a call's metadata, and the inputs a kernel's output axes
# follow, from the callee's value. A captured callee carries that value, as a
# `GlobalRef` names its module's.
ReactiveKernels._metadata_callable(ref::_CapturedRef, ::Module, shadowed) =
    _binding_value(ref)

# Snapshot the associations, not the objects they associate. A builder can
# reuse its table for another model without changing an earlier capture.
function _binding_table(bindings)
    result = Dict{Symbol,Any}()
    for (name, value) in (bindings isa NamedTuple ? pairs(bindings) : bindings)
        name isa Symbol || _sfail("model binding names must be Symbols, got $(repr(name))")
        result[name] = value
    end
    return result
end

# Resolve explicit bindings only. Julia's module lookup and the ordinary
# model vocabulary still resolve everything else. The same hygienic
# substitution as submodel expansion protects keywords, local parameters,
# comprehensions and let scopes. Do this after merge, when all declarations
# and data names that can shadow a binding are known.
function _capture_bindings(bindings, source, locals)
    isempty(bindings) && return bindings
    hidden = Set{Symbol}(locals)
    if source !== nothing
        for st in source.args
            if Meta.isexpr(st, :(=), 2)
                _collect_lhs_binders!(hidden, st.args[1])
            else
                union!(hidden, _statement_definitions(st, hidden))
            end
        end
    end
    return Dict{Symbol,Any}(k => _CapturedRef(k, v) for (k,v) in bindings if k ∉ hidden)
end

function _submodel_bindings(sm, source = nothing)
    isempty(sm.bindings) && return sm.bindings
    source === nothing && (source = first(_documentation_source(sm.body; definition=sm.name)))
    return _capture_bindings(sm.bindings, source, _submodel_args(sm))
end
_capture_names(ex, bindings) = isempty(bindings) ? ex : _hsubst(ex, bindings; shadow = true)
# The expression as its author wrote it, for a message.
_authored_names(x) = x isa _CapturedRef ? x.name :
    x isa Expr ? _map_expr_args(_authored_names, x) : x
_capture_edits(edits, bindings) = isempty(bindings) ? edits :
    Expr[_capture_names(edit, bindings) for edit in edits]

_has_submodel_bindings(scopes) =
    any(s -> s.source !== nothing && !isempty(s.source.definition.bindings), scopes)

# Expansion has selected the references that actually survive the edits.
# Give each its own private, deterministic input name. Names are chosen in
# source order, independent of the values, their sizes and dictionary order.
function _capture_inputs(ast, values, data)
    slots = IdDict{_CapturedRef,_CapturedRef}()
    inputs = Dict{Symbol,Any}()
    used = Set{Symbol}()
    function port(ref::_CapturedRef)
        get!(slots, ref) do
            if isempty(slots)
                union!(used, data)
                _all_symbols!(used, ast)
            end
            name = Symbol("##rkppl_capture_", length(slots)+1, "_", ref.name)
            while name in used
                name = Symbol(name, "_")
            end
            push!(used, name)
            inputs[name] = ref.value
            if ref.value isa ColumnData
                push!(data, name)
                values[name] = ref.value
            end
            _CapturedRef(name, ref.value)
        end
    end
    function visit(x)
        if x isa _CapturedRef
            # A module is a path to its bindings, never an input. It binds
            # its own name, so it reads as any module-visible binding does.
            m = x.value
            m isa Module && isdefined(m, nameof(m)) && getglobal(m, nameof(m)) === m &&
                return GlobalRef(m, nameof(m))
            slot = port(x)
            return slot.value isa ColumnData ? slot.name : slot
        end
        x isa Expr && x.head !== :quote || return x
        return _map_expr_args(visit, x)
    end
    program = visit(ast)
    return program, inputs
end

_splice_capture(value) = value isa Union{KernelSpec,_KernelObject,Type}

function _has_captures(plan)
    src = plan.draw_source
    return src !== nothing && !isempty(src.bindings)
end

function _capture_arguments(plan)
    _has_captures(plan) || return (;)
    src = plan.draw_source
    names = sort!(Symbol[name for (name,value) in src.bindings
        if !(value isa ColumnData) && !_splice_capture(value)])
    return NamedTuple{Tuple(names)}(Tuple(Any[src.bindings[n] for n in names]))
end

# Interpolate child kernels and endpoint owners so RK can splice their graphs.
# An ordinary callable is a port, so changing its captures can reuse the source.
function _capture_reads(x; draw = false, inputs = nothing)
    if x isa _CapturedRef
        if inputs !== nothing
            inputs[x.name] = x.value
        elseif !draw && _splice_capture(x.value)
            return x.value
        end
        return x.name
    end
    x isa Expr && x.head !== :quote || return x
    if draw && (x.head === :call || _is_dotted_call(x)) && !isempty(x.args) &&
            first(x.args) isa _CapturedRef
        # The draw dependency walk counts the operands of a computed
        # callee, but a bare function name denotes a module global.
        head = Expr(:call, GlobalRef(Base, :identity), first(x.args).name)
        return Expr(x.head, head, (_capture_reads(a; draw, inputs) for a in x.args[2:end])...)
    end
    return _map_expr_args(a -> _capture_reads(a; draw, inputs), x)
end
