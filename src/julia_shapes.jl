# ── Julia's shapes at binding ────────────────────────────────────────────
#
# Binding runs the author's program once as Julia would, on the bound data
# and on a stand-in for every sampled value: the value `constrain` gives at a
# fixed generic unconstrained point, which has the site's own type and shape
# (the origin would make every sampled matrix singular, so `B \\ c` would
# stop at Julia's `SingularException` before its `DimensionMismatch`). Two kinds of
# statement are refused here, before anything is prepared:
#
# - a `.~` whose laws broadcast to more than its left side's shape (decision
#   `ReactiveKernels:julia-syntax/decisions/2026-12-11T16-24-31-780-0ydpxx9`,
#   "Refuse it"): `.~` scores each entry of the left side against one law, so
#   the right side may only broadcast to exactly the left side's shape, its
#   scalars and singleton axes expanding;
# - a definition that Julia rejects for its operands' types or shapes
#   (`MethodError`, `DimensionMismatch`, `UndefKeywordError`) on a sampled
#   operand, such as `a + x` for a number `a` and a vector `x`, which
#   otherwise failed at the first evaluation (todo `0hjhtt8` item 4, decision
#   `BayesianRegressionModels:snag.rkbrmi-data-matr-1e10eb6b/decisions/
#   2026-12-11T14-15-43-216-0qvzfus`).
#
# The walk never refuses what it cannot evaluate: a name it has no value for
# (a `@scan` state, a value only a query supplies, a discrete site) makes every
# statement reading it unknown, and so does a form the bind-time evaluator
# does not take. Only Julia's own errors on values of the real types and
# shapes are reported.

struct _ShapeUnknown end
const _SHAPE_UNKNOWN = _ShapeUnknown()

# Raised inside the walk with the refusal it reports.
struct _ShapeRefusal <: Exception
    msg::String
end

function _check_julia_shapes(bound::StructuralPlan)
    src = bound.draw_source
    src === nothing && return nothing
    standins = _shape_stand_ins(bound)
    standins === nothing && return nothing
    env = Dict{Symbol,Any}(pairs(standins))
    names = _collect_binders!(union(src.inputs, keys(env)), src.model)
    outer = _ShapeLookup(env, bound)
    try
        Base.invokelatest(_shape_walk!, env, src.model.args, outer, src.mod, names)
    catch e
        e isa _ShapeRefusal || rethrow()
        throw(ContractValidationError("[bind] " * e.msg))
    end
    return nothing
end

# Every sampled site's constrained value at `_shape_point`, by its flat
# name, or `nothing` where the layout cannot give one.
function _shape_stand_ins(bound::StructuralPlan)
    values = try
        layout = assign_layout(bound)
        _flat_draw_values(layout, constrain(layout, _shape_point(layout.total)))
    catch
        return nothing
    end
    # One factor per level (`L[k] ~ LKJCholesky(K, eta)` in a loop) is stored
    # as one array; the model reads `L[k]`, the factor of level `k`.
    stacks = [p.name for p in bound.array_parameters
        if p.family === :lkj_cholesky_stack && haskey(values, p.name)]
    return merge(values, NamedTuple{Tuple(stacks)}(Tuple(
        collect(eachslice(values[name]; dims = 3)) for name in stacks)))
end

# `n` fixed unconstrained coordinates in [0.05, 0.55), from a splitmix64
# stream: no two alike and no linear pattern, so a sampled matrix built from
# them is not singular, and positive, so `log(t)` or `t ^ B` of an
# unconstrained `t` evaluates. Only errors that depend on types and shapes
# are reported, so which point it is changes no refusal, only how many
# statements the walk can evaluate.
function _shape_point(n::Integer)
    # A data-only model still needs the broadcast check. Mapping over an
    # empty range can give Any[], which constrain cannot read.
    iszero(n) && return Float64[]
    x = 0x243f6a8885a308d3
    return map(1:n) do _
        x += 0x9e3779b97f4a7c15
        z = x
        z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
        z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
        z ⊻= z >> 31
        0.05 + 0.5 * ((z >> 11) / 2.0^53)
    end
end

# A bound input, as the native draw reads it, or unknown.
function _shape_input(plan::StructuralPlan, name::Symbol)
    for key in (_conditioned_input(name), _bound_value_input(name), name)
        haskey(plan.columns, key) || continue
        v = plan.columns[key]
        return _supplied(v) ? v : _SHAPE_UNKNOWN
    end
    return _SHAPE_UNKNOWN
end

_shape_known(v) = v !== _SHAPE_UNKNOWN

# Binding has already evaluated the data definitions it needs. Others
# belong to preparation, so their values are unknown here. Both assignments
# and distribution arguments can contain calls split out by lowering.
struct _ShapeLookup
    env::Dict{Symbol,Any}
    bound::StructuralPlan
    data::Set{Symbol}
    calls::Dict{Expr,Symbol}
    # The generated sampled sites, which have no stand-in
    # (`_shape_declared_target`).
    generated::Set{Symbol}
    # A broadcast may use these axes without treating a draw as known.
    domains::Dict{Symbol,CartesianIndices}
end

function _ShapeLookup(env, bound)
    generated = Set{Symbol}(bound.draw_source.generated_sites)
    domains = Dict{Symbol,CartesianIndices}()
    if !isempty(generated)
        for (n, v) in env
            v isa AbstractArray && (domains[n] = CartesianIndices(axes(v)))
        end
    end
    # Binding also materializes observed definitions, including the input
    # to a caller-owned whole-event law. Reuse this binding's response
    # instead of calling its producer again during the shape walk.
    data = union(_module_data_names(bound), _derived_response_names(bound))
    calls = Dict{Expr,Symbol}()
    for d in _definitions(bound)
        d.name in data || continue
        # _scalar_value_definitions routes a supplied input through an
        # identity call. Even when that call is deferred, _shape_input can
        # read the original column. An unknown here would hide its value.
        _is_bound_value_call(d.expr) && d.expr.args[2] === _bound_value_input(d.name) &&
            continue
        v = _holds_bound_value(bound, bound.columns, d.name) ?
            _bound_value(bound, bound.columns, d.name) : _SHAPE_UNKNOWN
        env[d.name] = _supplied(v) ? v : _SHAPE_UNKNOWN
        Meta.isexpr(d.expr, (:call, :ref, :.)) && (calls[d.expr] = d.name)
    end
    return _ShapeLookup(env, bound, data, calls, generated, domains)
end

(outer::_ShapeLookup)(n::Symbol) =
    haskey(outer.env, n) ? outer.env[n] : _shape_input(outer.bound, n)

_shape_fixed(lookup, n) = !haskey(lookup.env, n) || n in lookup.data

# Only substitute eager arguments in the same scope as the staged call.
# The body of a lambda or a cell may use the same names for other values.
function _shape_data_reads(ex, calls)
    ex isa Expr || return ex
    haskey(calls, ex) && return calls[ex]
    ex.head in (:call, :ref, :., :kw, :parameters, :tuple, :vect) || return ex
    return Expr(ex.head, (_shape_data_reads(a, calls) for a in ex.args)...)
end

function _shape_walk!(env::Dict{Symbol,Any}, stmts, lookup, mod, names, source = stmts)
    line = nothing
    for (st, authored) in zip(stmts, source)
        st isa LineNumberNode && (line = st; continue)
        _shape_statement!(env, st, authored, line, lookup, mod, names)
    end
    return env
end

function _shape_statement!(env, st, authored, line, lookup, mod, names)
    loop = _plate_loop(st)
    if loop !== nothing
        _shape_plate!(env, loop, line, lookup, mod, names)
    elseif st isa Expr && Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol
        name = st.args[1]
        lookup isa _ShapeLookup && name in lookup.data && return nothing
        env[name] = _shape_value(st.args[2], authored, line, lookup, mod, names)
        if lookup isa _ShapeLookup && !isempty(lookup.generated) && _shape_known(env[name]) &&
                all(n -> _shape_fixed(lookup, n), _expr_value_symbols(st.args[2]))
            push!(lookup.data, name)
        end
    elseif st isa Expr && _is_broadcast_sample(st)
        _shape_broadcast_sample(st, authored, line, lookup, mod, names)
    elseif st isa Expr
        _is_sample(st) && _shape_one_law(st.args[3], authored, line, lookup, mod, names)
        # A sample, a `@scan`, a submodel's remnant: its sampled sites already
        # hold their stand-ins; any other name it binds has no value here.
        for n in _collect_binders!(Set{Symbol}(), st)
            haskey(env, n) || _shape_known(_shape_read(lookup, n)) ||
                (env[n] = _SHAPE_UNKNOWN)
        end
    end
    return nothing
end

# The families a `~` constructs from numbers: Julia's `Normal(m, s)` has no
# method for an array `m`. `Categorical` takes its probability vector.
const _SHAPE_SCALAR_LAWS = setdiff(union(_SCALAR_PRIOR_HEADS,
    Set{Symbol}(_SCALAR_RESPONSE_HEADS), Set{Symbol}(_FUSED_RESPONSE_HEADS)), (:Categorical,))

# A single probability vector is one constructor argument. A whole matrix
# has no such Julia method. In a dotted call only a shared matrix (Ref)
# reaches the constructor intact. eachrow(P) instead supplies vectors.
_shape_probability_law(f, n) =
    (f === :Categorical && n == 1) || (f === :Multinomial && n == 2)

function _shape_matrix_probabilities(f, st, line)
    throw(_ShapeRefusal("$(_shape_where(st, line)) passes a matrix as the " *
        "probabilities of `$f`. Julia has no such method (`MethodError`). " *
        "Pass a probability vector, or use `eachrow(P)` in a dotted constructor " *
        "for one vector per row (decision `0qvzfus`)"))
end

function _shape_shared_probabilities(law, st, line, lookup, mod, names)
    Meta.isexpr(law, :call) && !isempty(law.args) || return
    f = first(law.args)
    _shape_probability_law(f, length(law.args) - 1) || return
    p = _shape_value(last(law.args), st, line, lookup, mod, names)
    p isa AbstractMatrix && _shape_matrix_probabilities(f, st, line)
    return nothing
end

# A `~` with one law constructs it from its arguments, as Julia does: each is
# evaluated, and a scalar family's argument is a number. A wrapper
# (`truncated(Normal(m, s), lo, hi)`) constructs the law it wraps.
function _shape_one_law(law, st, line, lookup, mod, names)
    Meta.isexpr(law, :call) && !isempty(law.args) && law.args[1] isa Symbol || return nothing
    f = law.args[1]
    args = Any[a for a in law.args[2:end] if !Meta.isexpr(a, (:parameters, :kw))]
    if _symbol_in(f, _DOT_WRAPPERS) || f === :restricted
        isempty(args) || _shape_one_law(first(args), st, line, lookup, mod, names)
        return nothing
    end
    _shape_probability_law(f, length(args)) &&
        return _shape_shared_probabilities(law, st, line, lookup, mod, names)
    f in _SHAPE_SCALAR_LAWS || return nothing
    for (position, a) in enumerate(args)
        v = _shape_value(a, st, line, lookup, mod, names)
        _shape_known(v) && !(v isa Number) || continue
        throw(_ShapeRefusal("$(_shape_where(st, line)) passes a $(summary(v)) " *
            "as argument $position of `$f`: Julia's `$f` takes numbers " *
            "(`MethodError`). " * (v isa AbstractArray ? "Score each entry against " *
            "its own law with `.~` and `$f.(…)`, or reduce the argument to a number" :
            "Pass the number it holds") * " (decision `0qvzfus`)"))
    end
    return nothing
end

# An indexed definition r[i] is local to this cell. Give its same-index
# reads the same local, as in a native draw. A read of r as a whole or at
# another index cannot use that value. Keep the source for diagnostics.
function _shape_plate!(env, loop, line, lookup, mod, names)
    index, domain = loop.args[1].args
    cells = _shape_value(_draw_axis_expr(domain), loop, line, lookup, mod, names)
    _shape_known(cells) && cells isa AbstractVector && !isempty(cells) || return nothing
    source = loop.args[2]
    columns = Dict{Symbol,Symbol}()
    for st in source.args
        Meta.isexpr(st, :(=), 2) || continue
        lhs = st.args[1]
        Meta.isexpr(lhs, :ref, 2) && lhs.args[2] === index && lhs.args[1] isa Symbol ||
            continue
        columns[lhs.args[1]] = gensym(lhs.args[1])
    end
    body = isempty(columns) ? source : _draw_cell_refs(source, index, columns)
    cellnames = union(names, (index,), values(columns))
    # The lengths of ragged inputs can differ in any interior cell.
    for i in cells
        locals = Dict{Symbol,Any}()
        cell(n::Symbol) = n === index ? i : haskey(locals, n) ? locals[n] : lookup(n)
        _shape_walk!(locals, body.args, cell, mod, cellnames, source.args)
    end
    return nothing
end

# A value as Julia computes it, `_SHAPE_UNKNOWN` where the walk has no value
# for a name it reads or no evaluation for its form.
function _shape_value(ex, st, line, lookup, mod, names)
    resolved = try
        _resolve_module_calls(ex, mod, names, :shape)
    catch
        return _SHAPE_UNKNOWN
    end
    if lookup isa _ShapeLookup && !isempty(lookup.calls)
        resolved = _shape_data_reads(resolved, lookup.calls)
    end
    # A lambda parameter in map(x -> x^2, z) is local. Only the free
    # names, here z, need a value in the model environment.
    all(n -> _shape_known(_shape_read(lookup, n)), _expr_value_symbols(resolved)) ||
        return _SHAPE_UNKNOWN
    try
        return _eval_value_expr(resolved, lookup, "shape")
    catch e
        # A floating literal cannot index a Julia Array, regardless of the
        # data or sampled point. Keep runtime bounds failures and custom
        # indexing methods out of this diagnostic.
        if e isa ArgumentError && Meta.isexpr(resolved, :ref, 2) &&
                resolved.args[1] isa Symbol && resolved.args[2] isa AbstractFloat &&
                _shape_read(lookup, resolved.args[1]) isa Array
            throw(_ShapeRefusal("$(_shape_where(st, line)) uses a floating-point " *
                "array index. Use an integer position such as `$(resolved.args[1])[1]` " *
                "(decision `0qvzfus`)"))
        end
        _shape_matrix_argument(e, resolved, lookup, st, line)
        _shape_rejected(e, st, line)
        return _SHAPE_UNKNOWN
    end
end

# Julia 1.10 rejects tr(vector) by dispatch, 1.13 while reading the
# second dimension. Only classify the failed matrix call on a known vector.
# An index into model data can instead fail at a particular runtime value.
function _shape_matrix_argument(e, ex, lookup, st, line)
    e isa Union{ArgumentError,BoundsError,MethodError} || return
    Meta.isexpr(ex, :call, 2) || return
    head, arg = ex.args
    arg isa Symbol || return
    head isa Symbol && (head = GlobalRef(PPLGeneratedModels, head))
    head isa GlobalRef && isdefined(head.mod, head.name) || return
    f = getglobal(head.mod, head.name)
    f === LinearAlgebra.tr || f === LinearAlgebra.diag || return
    _shape_read(lookup, arg) isa AbstractVector || return
    hint = f === LinearAlgebra.tr ? "use `sum($arg)` for the trace of its diagonal matrix" :
        "use `diagm($arg)` to construct a diagonal matrix"
    throw(_ShapeRefusal("$(_shape_where(st, line)) calls `$(nameof(f))` on a vector. " *
        "Pass a matrix, or $hint (decision `0qvzfus`)"))
end

_shape_read(lookup, n::Symbol) = try
    lookup(n)
catch
    _SHAPE_UNKNOWN
end

# Julia's own rejection of values of the real types and shapes is the
# author's error; anything else is the evaluator's limit.
function _shape_rejected(e, st, line)
    where = _shape_where(st, line)
    if e isa MethodError && _shape_standard(e.f) && _shape_julia_arguments(e.args)
        f, args = _shape_authored_call(e.f, e.args)
        types = join(("::" * _shape_type(a) for a in args), ", ")
        hint = _shape_call_hint(f, args)
        throw(_ShapeRefusal("$where calls `$(nameof(f))($types)`, which " *
            "Julia does not define (`MethodError`)$hint" *
            " (decision `0qvzfus`: RKPPL gives a form Julia's meaning or refuses it)"))
    elseif e isa UndefKeywordError
        throw(_ShapeRefusal("$where: Julia's call needs the keyword argument " *
            "`$(e.var)` for these operands (`UndefKeywordError`); pass it, as " *
            "`$(e.var) = 1` (decision `0qvzfus`: RKPPL gives a form Julia's " *
            "meaning or refuses it)"))
    elseif e isa DimensionMismatch
        throw(_ShapeRefusal("$where throws Julia's `DimensionMismatch`: " *
            "$(e.msg) (decision `0qvzfus`: RKPPL gives a form Julia's meaning " *
            "or refuses it)"))
    end
    return nothing
end

# What to change in a call Julia does not define, or "" where the types say it.
function _shape_call_hint(f, args)
    any(a -> a isa AbstractArray, args) &&
        return "; the elementwise spelling is `$(_shape_dotted(f))`"
    any(a -> a isa Union{AbstractString,AbstractChar}, args) &&
        return "; an argument is text, not a number"
    f === ifelse && !(first(args) isa Bool) &&
        return "; the condition must be `true` or `false`"
    arrays = Any[a isa Number ? [a] : a for a in args]
    applicable(f, arrays...) &&
        return "; `$(nameof(f))` takes an array here, and its argument is a number"
    return ""
end

# Julia's own values: a number or an array of numbers among them, and no
# expression the evaluator failed to take (`length(::Expr)`).
_shape_julia_arguments(args) =
    any(a -> a isa Number || a isa AbstractArray{<:Number}, args) &&
    !any(a -> a isa Union{Expr,Symbol,QuoteNode,LineNumberNode}, args)

# The call as authored: Julia reaches `floor(x)` as `round(x, RoundDown)`
# and `x ÷ y` (`÷` is `div`) as `div(x, y, RoundToZero)`.
function _shape_authored_call(f, args)
    f === PPLGeneratedModels._ppl_logistic && return LogExpFunctions.logistic, args
    (isempty(args) || !(last(args) isa RoundingMode)) && return f, args
    mode = last(args)
    f === round && mode === RoundDown && return floor, args[1:end-1]
    f === round && mode === RoundUp && return ceil, args[1:end-1]
    f === round && mode === RoundToZero && return trunc, args[1:end-1]
    return f, args[1:end-1]
end

_shape_standard(f) = f === PPLGeneratedModels._ppl_logistic || (f isa Function &&
    parentmodule(f) in (Core, Base, Base.Math, Base.Broadcast, LinearAlgebra, Statistics,
        SpecialFunctions, LogExpFunctions))

_shape_dotted(f) = Base.isoperator(nameof(f)) ? "." * string(nameof(f)) :
    string(nameof(f), ".(…)")


_shape_type(a::AbstractArray) = string(typeof(a))
_shape_type(a) = string(typeof(a))

_shape_where(st, line) = (line === nothing ? "" : "line $(line.line): ") *
    "`$(_shape_source(st))`"
_shape_source(st) = sprint(Base.show_unquoted, st)

# A `.~` keeps its left side's shape: the laws' arguments broadcast to it.
function _shape_broadcast_sample(sample, st, line, lookup, mod, names)
    lhs, rhs = sample.args[2], sample.args[3]
    target = _shape_value(lhs, st, line, lookup, mod, names)
    declared = !_shape_known(target)
    declared && (target = _shape_declared_target(lhs, st, line, lookup, mod, names))
    _shape_known(target) || return nothing
    # A packed mi() response stores only the rows selected by Jobs. The
    # laws broadcast on the full response axis before that selection.
    # _validate_mi_data checks the stored outcomes against Jobs separately.
    if lookup isa _ShapeLookup && lhs isa Symbol && target isa AbstractVector
        for r in lookup.bound.responses
            r.mi_jobs !== nothing && r.response === lhs || continue
            target = Base.OneTo(_response_rows(lookup.bound, r))
            break
        end
    end
    arguments = _shape_law_arguments(rhs, st, line, lookup, mod, names; declared)
    arguments === nothing && return nothing
    shape = try
        # Julia's broadcast reads each argument through `broadcastable`,
        # which refuses a NamedTuple or a Dict.
        arguments = Any[Base.Broadcast.broadcastable(a) for a in arguments]
        Base.Broadcast.combine_axes(target, arguments...)
    catch e
        e isa ArgumentError && throw(_ShapeRefusal("$(_shape_where(st, line)): " *
            "Julia's broadcast of its laws throws `ArgumentError`: " *
            "$(e.msg) (decision `0qvzfus`)"))
        e isa DimensionMismatch || return nothing
        laws = _shape_axes_text(_shape_combined(arguments))
        throw(_ShapeRefusal("$(_shape_where(st, line)): its laws, of size $laws, " *
            "do not broadcast with its left side, of size $(_shape_axes_text(axes(target))) " *
            "(Julia's `DimensionMismatch`)"))
    end
    shape == axes(target) && return nothing
    throw(_ShapeRefusal("$(_shape_where(st, line)): its laws broadcast to size " *
        "$(_shape_axes_text(shape)), larger than its left side, of size " *
        "$(_shape_axes_text(axes(target))). `.~` scores each entry of the left side " *
        "against one law, so the right side may broadcast only to the left side's " *
        "shape, its scalars and singleton axes expanding (decision `0ydpxx9`)"))
end

# A stand-in (or a definition computed from it) can select a different
# length from a real posterior draw. Evaluate only fixed operands here.
function _shape_fixed_value(ex, st, line, lookup, mod, names)
    all(n -> _shape_fixed(lookup, n), _expr_value_symbols(ex)) || return _SHAPE_UNKNOWN
    return _shape_value(ex, st, line, lookup, mod, names)
end

# A generated site has no stand-in, and its `.~` draws the entries its left
# side declares (`_draw_site`): its declared axes, or one entry per row or
# column of a slice declaration. The same check then applies to it as to a
# parameter, as when lowering refused it before generated statements were cut
# (todo `1p2a0mh`). Unknown for any other site and for a left side that
# declares no axes.
function _shape_declared_target(lhs, st, line, lookup, mod, names)
    lookup isa _ShapeLookup || return _SHAPE_UNKNOWN
    slice = Meta.isexpr(lhs, :call, 2) && lhs.args[1] in (:eachrow, :eachcol)
    target = slice ? lhs.args[2] : lhs
    Meta.isexpr(target, :ref) && target.args[1] isa Symbol &&
        target.args[1] in lookup.generated || return _SHAPE_UNKNOWN
    lengths = Int[]
    for a in target.args[2:end]
        v = _shape_fixed_value(_draw_axis_expr(a), st, line, lookup, mod, names)
        _shape_known(v) || return _SHAPE_UNKNOWN
        n = try
            _draw_axis(v)
        catch err
            err isa MethodError || rethrow()
            return _SHAPE_UNKNOWN
        end
        n isa Integer || return _SHAPE_UNKNOWN
        push!(lengths, n)
    end
    if slice
        length(lengths) == 2 || return _SHAPE_UNKNOWN
        return CartesianIndices((lengths[lhs.args[1] === :eachrow ? 1 : 2],))
    end
    domain = CartesianIndices(Tuple(lengths))
    lookup.domains[target.args[1]] = domain
    return domain
end

_shape_combined(arguments) = try
    Base.Broadcast.combine_axes(arguments...)
catch
    ()
end

_shape_axes_text(ax::Tuple) = isempty(ax) ? "() (a scalar)" :
    "(" * join((string(length(a)) for a in ax), ", ") * (length(ax) == 1 ? ",)" : ")")

# The axes of a fused broadcast come from its operands. Use declared
# domains for sampled arrays, without evaluating a function of a draw.
function _shape_draw_operands!(out, a, st, line, lookup, mod, names)
    if a isa Symbol && haskey(lookup.domains, a)
        push!(out, lookup.domains[a])
    elseif _is_dotted_call(a) || _is_dotted_operator_call(a)
        for arg in (_is_dotted_call(a) ? a.args[2].args : a.args[2:end])
            Meta.isexpr(arg, (:parameters, :kw)) && continue
            _shape_draw_operands!(out, arg, st, line, lookup, mod, names)
        end
    else
        # A draw-dependent operand cannot make a known, incompatible
        # axis fit the declaration. Check the remaining operands.
        v = _shape_fixed_value(a, st, line, lookup, mod, names)
        _shape_known(v) && push!(out, v)
    end
    return out
end

# The values a law broadcasts over: the arguments of a dotted law call and of
# the dotted laws it wraps (`truncated.(Normal.(m, s), lo, hi)`). A law
# written without a dot is one law for every entry. `nothing` when any
# argument has no value here.
function _shape_law_arguments(rhs, st, line, lookup, mod, names; declared = false)
    if !_is_dotted_call(rhs)
        law = _is_ref_call(rhs) ? rhs.args[2] : rhs
        _shape_shared_probabilities(law, st, line, lookup, mod, names)
        return Any[]
    end
    out = Any[]
    for (i, a) in enumerate(rhs.args[2].args)
        # In MixtureModel.(vcat.(C1, C2), Ref(w)), Julia fuses the dotted
        # calls. The vector constructed by vcat is one cell's components.
        # Its length is not an observation axis. As in _map_rhs_arguments,
        # descend into each component, including user-defined laws.
        components = first(rhs.args) === :MixtureModel && i == 1 &&
            _is_dotted_call(a) && first(a.args) === :vcat
        if components || (_is_dotted_call(a) &&
                (first(rhs.args) === :vcat || _builtin_rhs_head(first(a.args))))
            inner = _shape_law_arguments(a, st, line, lookup, mod, names; declared)
            inner === nothing && return nothing
            append!(out, inner)
        elseif declared
            _shape_draw_operands!(out, a, st, line, lookup, mod, names)
        else
            v = _shape_value(a, st, line, lookup, mod, names)
            _shape_known(v) || return nothing
            push!(out, v)
        end
    end
    f = first(rhs.args)
    if _shape_probability_law(f, length(out)) && last(out) isa Base.RefValue{<:AbstractMatrix}
        # A broadcast over zero trials constructs no laws.
        any(isempty, _shape_combined(out)) || _shape_matrix_probabilities(f, st, line)
    end
    return out
end
