# A model's statements are pure, as a kernel's are: a statement writes only into
# arrays it makes itself. Binding evaluates data-only definitions on the caller's
# own arrays, and a draw evaluates generated ones on the values it is given, both
# outside `@kernel`. So the rule of `@kernel` is applied here to the program as
# lowering expanded it, before any statement runs. ReactiveKernels decides what a
# write is, and which arrays it reaches (its `src/statement_writes.jl`).
using ReactiveKernels: _is_writing_name, _written_values

function _check_program_writes(ast::Expr, mod::Module, data)
    values = Set{Symbol}(data)
    foreach(st -> _collect_binders!(values, st), ast.args)
    _check_writes(ast, mod, values, Set{Symbol}())
end

# `counters` are the variables of the loops around `st`: `X[i]` is then an entry
# of `X`, not a new array.
function _check_writes(st, mod::Module, values::Set{Symbol}, counters::Set{Symbol})
    st isa Expr || return nothing
    if _is_block_macro(st)
        _check_writes(last(st.args), mod, values, counters)
    elseif st.head === :block
        foreach(a -> _check_writes(a, mod, values, counters), st.args)
    elseif Meta.isexpr(st, :for, 2)
        header, body = st.args
        inner = copy(counters)
        for range in (Meta.isexpr(header, :block) ? header.args : Any[header])
            Meta.isexpr(range, :(=), 2) || continue
            _refuse_writes(range.args[2], range, mod, values, inner)
            counter = range.args[1]
            counter isa Symbol && push!(inner, counter)
        end
        _check_writes(body, mod, values, inner)
    elseif _is_sample(st) || _is_broadcast_sample(st) || Meta.isexpr(st, :(=), 2)
        # The left side names what the statement makes; its indices are read.
        _refuse_writes(_stmt_lhs(st), st, mod, values, counters)
        _refuse_writes(last(st.args), st, mod, values, counters)
    else
        _refuse_writes(st, st, mod, values, counters)
    end
    return nothing
end

function _refuse_writes(ex, st, mod::Module, values::Set{Symbol}, counters::Set{Symbol})
    _may_write(ex) || return nothing
    written = _statement_writes(ex, mod, values, counters)
    isempty(written) && return nothing
    name = first(written)
    _sfail("`$(_authored_names(st))` writes into `$name`, an array it did not make. A " *
        "statement of a model writes only into arrays it makes itself, so that data and " *
        "other values keep the entries they were given. Write into a copy, as in " *
        "`f!(copy($name))`. A call `f!(a, …)` counts as a write into `a`. If yours writes " *
        "into a later argument only, call it in a function whose name has no `!`.")
end

# Whether an expression holds a form that can write into an array: the name of
# a function `f!`, called or passed on, or an assignment to an entry or a field.
function _may_write(ex)
    # Match both forms that _writer_names can pass to ReactiveKernels:
    # a binding named helper! or a function like sort! bound as scale.
    if ex isa _CapturedRef
        return _is_writing_name(ex.name) || _is_writing_name(ex.value)
    end
    ex isa QuoteNode && return _may_write(ex.value)
    ex isa Expr || return _is_writing_name(ex)
    writes = ex.head === :(=) ? Meta.isexpr(ex.args[1], (:ref, :.)) :
        endswith(String(ex.head), '=')
    return writes || any(_may_write, ex.args)
end

# In `map(f!, eachcol(X))` the name marks a writer, but ReactiveKernels also
# needs the function to tell which argument it writes into. Resolve the private
# names in the same scope as a kernel with bindings, without installing globals.
function _statement_writes(ex, mod, values, counters)
    inputs = Dict{Symbol,Any}()
    body = _writer_names(ex, inputs)
    check() = _untyped(_written_values)(body, mod, values, counters)::Vector{Symbol}
    isempty(inputs) && return check()
    return ReactiveKernels._with_kernel_names(check, body, mod, (; inputs...))
end

# Preserve a captured function's own name when its binding has no `!`.
_writer_names(ex, inputs) = ex
_writer_names(ref::_CapturedRef, inputs) =
    _is_writing_name(ref.name) ? _capture_reads(ref; inputs) : ref.value
_writer_names(ex::Expr, inputs) =
    ex.head === :quote ? ex : _map_expr_args(a -> _writer_names(a, inputs), ex)
