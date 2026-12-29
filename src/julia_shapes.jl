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

struct _ShapeOOB end
const _SHAPE_OOB = _ShapeOOB()

struct _ShapeEvalFailed end
const _SHAPE_EVAL_FAILED = _ShapeEvalFailed()

# Raised inside the walk with the refusal it reports.
struct _ShapeRefusal <: Exception
    msg::String
end

function _check_julia_shapes(bound::StructuralPlan)
    src = bound.draw_source
    src === nothing && return nothing
    standins = _shape_stand_ins(bound)
    standins === nothing && return nothing
    env = _symbol_dict(Any, pairs(standins))
    names = _collect_binders!(union(src.inputs, keys(env)), src.model)
    outer = _ShapeLookup(env, bound)
    try
        _shape_walk!(env, src.model.args, outer, src.mod, names)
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
        # The transforms broadcast over values Julia cannot type, so their
        # cached code goes when a package adds a `broadcasted` method. Called
        # at run time here, that does not reach this check and, through it,
        # binding's entry.
        _flat_draw_values(layout, _untyped(constrain)(layout, _shape_point(layout.total)))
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
    x::UInt64 = 0x243f6a8885a308d3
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
    plate_locals::Dict{Expr,Dict{Symbol,Symbol}}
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
    # A value matrix was already built (or supplied frozen) at binding.
    # Its original operands can be absent or have different shapes now.
    for m in bound.matrices
        haskey(bound.columns, m.name) || continue
        push!(data, m.name)
        env[m.name] = _shape_input(bound, m.name)
    end
    calls = Dict{Expr,Symbol}()
    for d in _definitions(bound)
        if haskey(bound.frozen.values, d.name)
            # A frozen name is fixed even without a column. Don't cache its
            # expression in calls: an independent use still reads current data.
            push!(data, d.name)
            env[d.name] = bound.frozen.values[d.name]
            continue
        end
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
    return _ShapeLookup(env, bound, data, calls, Dict(bound.plate_data_locals), generated, domains)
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

function _shape_walk!(env::Dict{Symbol,Any}, stmts::Vector, lookup, mod, names, source = stmts)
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
        name = st.args[1]::Symbol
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

function _shape_check_scalar_arg(f, position, v, st, line)
    _shape_known(v) && !(v isa Number) || return nothing
    throw(_ShapeRefusal("$(_shape_where(st, line)) passes a $(_summary(v)) " *
        "as argument $position of `$f`: Julia's `$f` takes numbers " *
        "(`MethodError`). " * (v isa AbstractArray ? "Score each entry against " *
        "its own law with `.~` and `$f.(…)`, or reduce the argument to a number" :
        "Pass the number it holds") * " (decision `0qvzfus`)"))
end

# A `~` with one law constructs it from its arguments, as Julia does: each is
# evaluated, and a scalar family's argument is a number. A wrapper
# (`truncated(Normal(m, s), lo, hi)`) constructs the law it wraps.
function _shape_one_law(law, st, line, lookup, mod, names)
    Meta.isexpr(law, :call) && !isempty(law.args) || return nothing
    f = law.args[1]
    f isa Symbol || return nothing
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
        _shape_check_scalar_arg(f, position, v, st, line)
    end
    return nothing
end

# ── Plate preparation and cell-equivalence schedule ───────────────────────
#
# Resolve a `@plate` body once outside the cell loop, and walk only one cell
# per distinct input-shape class whenever the body's operations are proved
# shape-determined from their operands. Dense plates (`x[i]`,
# `probabilities[:, i]`, `z[group[i], 1]`) walk a single cell (O(1) in plate
# length); ragged plates (`mm[i]`, `x[starts[i]:ends[i]]`) walk one cell per
# distinct shape while catching a mismatch confined to any interior row;
# value-dependent bodies (index-varying branches, size-creating calls, module
# functions) walk every cell using the pre-resolved body.

struct _ShapeExpr
    resolved::Any
    symbols::Vector{Symbol}
    varies::Bool
end

struct _ShapeLawArgNode
    # Keep the call head intact, including GlobalRefs and qualified expressions.
    # Only a bare built-in spelling selects its probability argument checks.
    head::Any
    items::Vector{Any}
end

struct _ShapePreparedPlate
    loop::Expr
    line::Any
end

struct _ShapePreparedAssign
    name::Symbol
    rhs::_ShapeExpr
    authored::Any
    line::Any
end

struct _ShapeColumn
    name::Symbol
    values::AbstractVector
    present::Union{Nothing,AbstractVector}
end

# A retained data-only local has a named graph column. Read it through
# the binding's ordinary evaluator, so a value already needed for metadata
# is reused and one needed here first is available to query preparation.
# Keep the authored RHS for scheduling and diagnostics. In particular a
# uniform check must not turn a deferred column into a full binding pass.
function _shape_columns!(prepared, loop, cells, lookup, full)
    lookup isa _ShapeLookup || return
    columns = get(lookup.plate_locals, loop, nothing)
    columns === nothing && return
    plan = lookup.bound
    exprs, vectors = _definition_exprs(plan)
    read = _definition_lookup(plan, plan.columns, exprs, vectors)
    available(n) = _holds_bound_value(plan, plan.columns, n) &&
        _supplied(_bound_value(plan, plan.columns, n))
    for (j, st) in pairs(prepared)
        st isa _ShapePreparedAssign || continue
        name = get(columns, st.name, nothing)
        name === nothing && continue
        ex = get(exprs, name, nothing)
        _is_plate_column_expr(ex) || continue
        available(name) || (full && all(available, _plate_column_reads(ex))) || continue
        # A skipped arm's placeholder is not an operand of the author's
        # program. Propagate unknown for that row, without running the arm.
        try
            mask = _is_observation_argument(name, ex, plan) ?
                _observation_argument_presence(name, _selected_plate_indices(ex),
                    plan, plan.columns) : nothing
            present = mask === nothing ? nothing : _eval_value_expr(mask, read, name)
            values = read(name)
            values isa AbstractVector && length(values) == length(cells) || continue
            prepared[j] = _ShapeColumn(st.name, values, present)
        catch e
            _shape_rejected(e, st.authored, st.line)
            # A runtime error in one cell (e.g. BoundsError) cannot stop
            # the ordinary walk from checking the remaining cells.
        end
    end
end

struct _ShapePreparedBroadcast
    lhs::_ShapeExpr
    dotted::Bool
    shared_prob::Union{Nothing,Tuple{Symbol,_ShapeExpr}}
    law_args::Union{Nothing,_ShapeLawArgNode}
    authored::Any
    line::Any
end

struct _ShapePreparedSample
    kind::Symbol
    law_head::Symbol
    args::Vector{_ShapeExpr}
    binders::Vector{Symbol}
    authored::Any
    line::Any
end

struct _ShapePreparedBinders
    binders::Vector{Symbol}
end

mutable struct _ShapeCellLookup{L}
    index::Symbol
    value::Any
    locals::Dict{Symbol,Any}
    outer::L
end

@inline (c::_ShapeCellLookup)(n::Symbol) =
    n === c.index ? c.value : haskey(c.locals, n) ? c.locals[n] : c.outer(n)

abstract type _ShapeCellKey end

struct _ShapeDirectKey{A} <: _ShapeCellKey
    arr::A
end

struct _ShapeIndirectKey{A,I} <: _ShapeCellKey
    arr::A
    idx::I
end

struct _ShapeSliceRangeKey{AX,L,H} <: _ShapeCellKey
    ax::AX
    lo::L
    hi::H
end

_shape_same_key_spec(a::_ShapeDirectKey, b::_ShapeDirectKey) = a.arr === b.arr
_shape_same_key_spec(a::_ShapeIndirectKey, b::_ShapeIndirectKey) =
    a.arr === b.arr && a.idx === b.idx
_shape_same_key_spec(a::_ShapeSliceRangeKey, b::_ShapeSliceRangeKey) =
    a.ax == b.ax && a.lo === b.lo && a.hi === b.hi
_shape_same_key_spec(::_ShapeCellKey, ::_ShapeCellKey) = false

function _shape_push_key!(keys::Vector{_ShapeCellKey}, spec::_ShapeCellKey)
    any(k -> _shape_same_key_spec(k, spec), keys) || push!(keys, spec)
    return nothing
end

_shape_is_uniform_array(v) =
    v isa AbstractArray && isconcretetype(eltype(v)) && eltype(v) <: Number

_shape_is_concrete_int_type(T) = isconcretetype(T) && T <: Integer && T !== Bool

_shape_inbounds(arr::AbstractArray, i) = checkbounds(Bool, arr, i)
_shape_inbounds(t::Tuple, i::Integer) = 1 <= i <= length(t)
_shape_inbounds(_, _) = false

function _shape_value_key(v)
    v === _SHAPE_UNKNOWN && return _SHAPE_UNKNOWN
    if v isa Union{Number,Missing,Nothing,AbstractString,AbstractChar,Symbol}
        return typeof(v)
    elseif _shape_is_uniform_array(v)
        return (typeof(v), axes(v))
    elseif v isa Base.RefValue
        inner = _shape_value_key(v[])
        inner === nothing && return nothing
        return (typeof(v), inner)
    elseif v isa AbstractArray
        length(v) > 64 && return nothing
        elems = Vector{Any}(undef, length(v))
        for (k, x) in enumerate(v)
            ek = _shape_value_key(x)
            ek === nothing && return nothing
            elems[k] = ek
        end
        return (typeof(v), axes(v), elems)
    elseif v isa Union{Tuple,NamedTuple}
        elems = Vector{Any}(undef, length(v))
        for (k, x) in enumerate(values(v))
            ek = _shape_value_key(x)
            ek === nothing && return nothing
            elems[k] = ek
        end
        return (typeof(v), elems)
    end
    return nothing
end

_shape_key_eltype(::_ShapeCellKey) = Any
function _shape_key_eltype(::_ShapeDirectKey{<:AbstractArray{Array{T,N}}}) where {T<:Number,N}
    return isconcretetype(T) ? NTuple{N,Int} : Any
end
function _shape_key_eltype(::_ShapeIndirectKey{<:AbstractArray{Array{T,N}}}) where {T<:Number,N}
    return isconcretetype(T) ? NTuple{N,Int} : Any
end
_shape_key_eltype(::_ShapeSliceRangeKey) = Int

@inline function _shape_extract_key(k::_ShapeDirectKey{<:AbstractArray{Array{T,N}}}, i) where {T<:Number,N}
    isconcretetype(T) || return _shape_extract_key_general(k.arr, i)
    checkbounds(Bool, k.arr, i) || return ntuple(_ -> -1, Val(N))
    return size(k.arr[i])
end

@inline _shape_extract_key(k::_ShapeDirectKey, i) = _shape_extract_key_general(k.arr, i)

function _shape_extract_key_general(arr, i)
    _shape_inbounds(arr, i) || return _SHAPE_OOB
    return _shape_value_key(arr[i])
end

@inline function _shape_extract_key(k::_ShapeIndirectKey{<:AbstractArray{Array{T,N}}}, i) where {T<:Number,N}
    isconcretetype(T) || return _shape_extract_key_indirect_general(k.arr, k.idx, i)
    _shape_inbounds(k.idx, i) || return ntuple(_ -> -1, Val(N))
    j = k.idx[i]
    checkbounds(Bool, k.arr, j) || return ntuple(_ -> -1, Val(N))
    return size(k.arr[j])
end

@inline _shape_extract_key(k::_ShapeIndirectKey, i) =
    _shape_extract_key_indirect_general(k.arr, k.idx, i)

function _shape_extract_key_indirect_general(arr, idx, i)
    _shape_inbounds(idx, i) || return _SHAPE_OOB
    j = idx[i]
    _shape_inbounds(arr, j) || return _SHAPE_OOB
    return _shape_value_key(arr[j])
end

@inline _shape_slice_bound(x::Int, i) = x
@inline _shape_slice_bound(::Nothing, i) = Int(i)
@inline _shape_slice_bound(v::AbstractArray, i) =
    checkbounds(Bool, v, i) ? Int(v[i]) : nothing

function _shape_extract_key(k::_ShapeSliceRangeKey, i)
    lo = _shape_slice_bound(k.lo, i)
    hi = _shape_slice_bound(k.hi, i)
    (lo === nothing || hi === nothing) && return -1
    r = lo:hi
    (isempty(r) || (first(r) >= first(k.ax) && last(r) <= last(k.ax))) || return -1
    return length(r)
end

function _shape_module_funcs(mod::Module, names::Tuple)
    out = Any[]
    for n in names
        isdefined(mod, n) && push!(out, getglobal(mod, n))
    end
    return out
end

# Functions whose output type/shape and shape-refusal behavior depend strictly
# on the types and shapes (never numerical values) of their positional operands
# when keyword arguments are loop-invariant. Functions with value-dependent
# output shapes or types (zeros, ones, fill, reshape, repeat, :, range, findall,
# filter, unique, eigen/eigvals, map, user functions) are deliberately excluded.
# A function must qualify for every overload we accept here. Counts in
# first/last, the diagonal offset and the permutation in permutedims can all
# change axes. Selection and sorting can also change the shape of the chosen
# element (e.g. min of two different-length vectors). Keep these out of both
# tables, including when used as a mapping function or broadcast.
const _SHAPE_PURE_FUNCTIONS = Set{Any}(vcat(
    Any[
        +, -, *, /, \, div, rem, mod, fld, cld, fld1, mod1,
        hypot, copysign, flipsign, fma, muladd,
        ==, !=, <, <=, >, >=, isequal, isless, !, ~, &, |, xor,
        abs, abs2, sign, signbit, inv, sqrt, cbrt, exp, exp2, exp10, expm1,
        log, log2, log10, log1p, sin, cos, tan, csc, sec, cot,
        asin, acos, atan, acsc, asec, acot,
        sinh, cosh, tanh, csch, sech, coth,
        asinh, acosh, atanh, acsch, asech, acoth,
        sinpi, cospi, sincos, sinc, cosc, deg2rad, rad2deg,
        floor, ceil, round, trunc,
        isnan, isinf, isfinite, iszero, isone, iseven, isodd,
        zero, one, oneunit, float, real, imag, conj, angle, complex,
        Float64, Float32, Float16, Int, Int64, Int32, Int16, Int8, UInt, Bool,
        sum, prod, any, all, count,
        vec, vcat, hcat, cat, stack,
        length, size, ndims, eltype, only, copy,
        eachrow, eachcol, reverse, cumsum, cumprod, diff, Ref, identity, tuple,
    ],
    _shape_module_funcs(LinearAlgebra, (
        :dot, :norm, :normalize, :det, :logdet, :logabsdet, :tr,
        :adjoint, :transpose, :pinv, :cholesky, :svd, :qr, :lu, :kron, :cross,
        :triu, :tril, :Symmetric, :Hermitian, :LowerTriangular, :UpperTriangular,
        :UnitLowerTriangular, :UnitUpperTriangular, :Diagonal,
    )),
    _shape_module_funcs(Statistics, (:mean, :var, :std, :cor, :cov)),
    _shape_module_funcs(LogExpFunctions, (
        :logistic, :logit, :log1pexp, :log1mexp, :logexpm1, :logaddexp, :logsubexp,
        :softplus, :invsoftplus, :logsumexp, :softmax, :logsoftmax,
        :xlogx, :xlogy, :xlog1py, :log1pmx, :logmxp1, :cexpexp, :logcosh,
    )),
    _shape_module_funcs(SpecialFunctions, (
        :gamma, :loggamma, :lgamma, :logabsgamma, :digamma, :trigamma, :polygamma,
        :beta, :logbeta, :lbeta, :logabsbeta, :erf, :erfc, :erfinv, :erfcinv,
        :erfcx, :erfi, :dawson, :besselj, :bessely, :besseli, :besselk,
        :besselj0, :besselj1, :bessely0, :bessely1, :besselix, :besselkx,
        :logfactorial, :eta, :zeta,
    )),
    _shape_module_funcs(PPLGeneratedModels, (:_ppl_logistic, :_ppl_normcdf)),
    _shape_module_funcs(ReactiveKernels, (
        :rk_expm, :rk_cholesky_lower, :rk_symmetric_eigvals, :rk_symmetric_eigvecs,
    )),
))

# Reductions that accept an optional mapping function as their first argument.
const _SHAPE_REDUCTION_FUNCTIONS = Set{Any}(Any[
    sum, prod, any, all, count,
    Statistics.mean, Statistics.var, Statistics.std,
])

const _SHAPE_INT_ARITH_FUNCTIONS = Set{Any}(Any[
    +, -, *, div, fld, cld, rem, mod, fld1, mod1, min, max, clamp,
])

function _shape_try_callee(fn)
    fn isa _CapturedRef && return fn.value
    if fn isa GlobalRef
        return isdefined(fn.mod, fn.name) ? getglobal(fn.mod, fn.name) : nothing
    elseif fn isa Symbol
        s = string(fn)
        if startswith(s, ".") && length(s) > 1 && fn !== :.
            op = Symbol(s[2:end])
            return isdefined(PPLGeneratedModels, op) ? getglobal(PPLGeneratedModels, op) : nothing
        end
        fn === :logistic && return PPLGeneratedModels._ppl_logistic
        return isdefined(PPLGeneratedModels, fn) ? getglobal(PPLGeneratedModels, fn) : nothing
    end
    return nothing
end

function _shape_is_dotted_op(fn)
    fn isa Symbol || return false
    s = string(fn)
    return startswith(s, ".") && length(s) > 1 && fn !== :.
end

function _shape_prepare_expr(ex, mod, names, varying::Set{Symbol})
    resolved = try
        _resolve_module_calls(ex, mod, names, :shape)
    catch
        return _ShapeExpr(_SHAPE_UNKNOWN, Symbol[], false)
    end
    syms = collect(_expr_value_symbols(resolved))
    varies = any(s -> s in varying, syms)
    return _ShapeExpr(resolved, syms, varies)
end

function _shape_prepare_law_args(rhs, mod, names, varying::Set{Symbol})
    f = first(rhs.args)
    items = Any[]
    for (i, a) in enumerate(rhs.args[2].args)
        components = f === :MixtureModel && i == 1 &&
            _is_dotted_call(a) && first(a.args) === :vcat
        if components || (_is_dotted_call(a) &&
                (f === :vcat || _builtin_rhs_head(first(a.args))))
            push!(items, _shape_prepare_law_args(a, mod, names, varying))
        else
            push!(items, _shape_prepare_expr(a, mod, names, varying))
        end
    end
    return _ShapeLawArgNode(f, items)
end

function _shape_prepare_one_law(law, mod, names, varying::Set{Symbol})
    while true
        Meta.isexpr(law, :call) && !isempty(law.args) ||
            return (:none, :none, _ShapeExpr[])
        f = law.args[1]
        f isa Symbol || return (:none, :none, _ShapeExpr[])
        args = Any[a for a in law.args[2:end] if !Meta.isexpr(a, (:parameters, :kw))]
        if _symbol_in(f, _DOT_WRAPPERS) || f === :restricted
            isempty(args) && return (:none, :none, _ShapeExpr[])
            law = first(args)
            continue
        end
        if _shape_probability_law(f, length(args))
            if _shape_probability_law(f, length(law.args) - 1)
                return (:probability, f, _ShapeExpr[_shape_prepare_expr(last(law.args), mod, names, varying)])
            end
            return (:none, :none, _ShapeExpr[])
        end
        f in _SHAPE_SCALAR_LAWS || return (:none, :none, _ShapeExpr[])
        return (:scalar, f, _ShapeExpr[_shape_prepare_expr(a, mod, names, varying) for a in args])
    end
end

function _shape_prepare_stmts(stmts, source, mod, names, index::Symbol)
    varying = Set{Symbol}((index,))
    out = Any[]
    line = nothing
    for (st, authored) in _untyped(zip)(stmts, source)
        if st isa LineNumberNode
            line = st
            continue
        end
        loop = _plate_loop(st)
        if loop !== nothing
            push!(out, _ShapePreparedPlate(loop, line))
        elseif st isa Expr && Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol
            name = st.args[1]::Symbol
            rhs = _shape_prepare_expr(st.args[2], mod, names, varying)
            rhs.varies ? push!(varying, name) : delete!(varying, name)
            push!(out, _ShapePreparedAssign(name, rhs, authored, line))
        elseif st isa Expr && _is_broadcast_sample(st)
            lhs = _shape_prepare_expr(st.args[2], mod, names, varying)
            rhs = st.args[3]
            if _is_dotted_call(rhs)
                law_args = _shape_prepare_law_args(rhs, mod, names, varying)
                push!(out, _ShapePreparedBroadcast(lhs, true, nothing, law_args, authored, line))
            else
                law = _is_ref_call(rhs) ? rhs.args[2] : rhs
                shared_prob = if Meta.isexpr(law, :call) && !isempty(law.args) &&
                        _shape_probability_law(first(law.args), length(law.args) - 1)
                    (first(law.args), _shape_prepare_expr(last(law.args), mod, names, varying))
                else
                    nothing
                end
                push!(out, _ShapePreparedBroadcast(lhs, false, shared_prob, nothing, authored, line))
            end
        elseif st isa Expr
            binders = collect(_collect_binders!(Set{Symbol}(), st))
            if _is_sample(st)
                kind, head, args = _shape_prepare_one_law(st.args[3], mod, names, varying)
                if kind !== :none || !isempty(binders)
                    push!(out, _ShapePreparedSample(kind, head, args, binders, authored, line))
                end
            elseif !isempty(binders)
                push!(out, _ShapePreparedBinders(binders))
            end
        end
    end
    return out
end

function _shape_join_class(a::Symbol, b::Symbol)
    (a === :value_dependent || b === :value_dependent) && return :value_dependent
    (a === :keyed || b === :keyed) && return :keyed
    (a === :shape_fixed || b === :shape_fixed) && return :shape_fixed
    return :invariant
end

function _shape_eval_invariant(ex, outer_lookup)
    ex === _SHAPE_UNKNOWN && return _SHAPE_UNKNOWN
    for n in _expr_value_symbols(ex)
        _shape_known(_shape_read(outer_lookup, n)) || return _SHAPE_UNKNOWN
    end
    try
        return _eval_value_expr(ex, outer_lookup, "shape")
    catch
        return _SHAPE_EVAL_FAILED
    end
end

function _shape_is_scalar_int_expr(ex, index::Symbol, index_is_int::Bool,
        outer_lookup, local_class::Dict{Symbol,Symbol},
        int_locals::Set{Symbol}, extra_ints::Set{Symbol})
    ex isa Integer && !(ex isa Bool) && return true
    if ex isa Symbol
        ex === index && return index_is_int
        (ex in int_locals || ex in extra_ints) && return true
        haskey(local_class, ex) && return false
        v = _shape_read(outer_lookup, ex)
        return v isa Integer && !(v isa Bool)
    end
    if Meta.isexpr(ex, :ref) && length(ex.args) >= 2
        name = ex.args[1]
        name isa Symbol || return false
        (haskey(local_class, name) || name in extra_ints || name === index) && return false
        v = _shape_read(outer_lookup, name)
        v isa AbstractArray && _shape_is_concrete_int_type(eltype(v)) || return false
        return all(a -> _shape_is_scalar_int_expr(a, index, index_is_int,
            outer_lookup, local_class, int_locals, extra_ints), ex.args[2:end])
    end
    if Meta.isexpr(ex, :call) && length(ex.args) >= 2
        f = _shape_try_callee(ex.args[1])
        f in _SHAPE_INT_ARITH_FUNCTIONS || return false
        return all(a -> !Meta.isexpr(a, (:kw, :parameters)) &&
            _shape_is_scalar_int_expr(a, index, index_is_int,
                outer_lookup, local_class, int_locals, extra_ints), ex.args[2:end])
    end
    return false
end

function _shape_slice_endpoint_spec(ex, index::Symbol, index_is_int::Bool,
        outer_lookup, local_class::Dict{Symbol,Symbol}, ax::AbstractUnitRange)
    ex === :begin && return Int(first(ax))
    ex === :end && return Int(last(ax))
    ex isa Integer && !(ex isa Bool) && return Int(ex)
    ex === index && return index_is_int ? nothing : _SHAPE_EVAL_FAILED
    if Meta.isexpr(ex, :ref, 2) && ex.args[2] === index && index_is_int
        name = ex.args[1]
        if name isa Symbol && !haskey(local_class, name) && name !== index
            v = _shape_read(outer_lookup, name)
            v isa AbstractArray && _shape_is_concrete_int_type(eltype(v)) && return v
            return _SHAPE_EVAL_FAILED
        end
    end
    # Scheduling visits both arms of a lazy branch. An invariant call at
    # either endpoint must still wait for the cell to select that arm.
    if ex isa Symbol && ex !== index && !haskey(local_class, ex)
        v = _shape_read(outer_lookup, ex)
        v isa Integer && !(v isa Bool) && return Int(v)
    end
    return _SHAPE_EVAL_FAILED
end

function _shape_prepared_mentions_any(stmts, targets::AbstractSet{Symbol})
    isempty(targets) && return false
    check_expr(pe::_ShapeExpr) = any(s -> s in targets, pe.symbols)
    function check_law(node::_ShapeLawArgNode)
        return any(item -> item isa _ShapeLawArgNode ? check_law(item) : check_expr(item),
            node.items)
    end
    for st in stmts
        if st isa _ShapePreparedAssign
            check_expr(st.rhs) && return true
        elseif st isa _ShapePreparedBroadcast
            check_expr(st.lhs) && return true
            st.shared_prob !== nothing && check_expr(st.shared_prob[2]) && return true
            st.law_args !== nothing && check_law(st.law_args) && return true
        elseif st isa _ShapePreparedSample
            any(check_expr, st.args) && return true
        elseif st isa _ShapePreparedPlate
            return true
        end
    end
    return false
end

function _shape_plate_schedule(stmts, index::Symbol, cells::AbstractVector,
        outer_lookup, mod::Module, cellnames::Set{Symbol};
        extra_ints::Set{Symbol} = Set{Symbol}())
    index_is_int = _shape_is_concrete_int_type(eltype(cells))
    index_is_num = isconcretetype(eltype(cells)) && eltype(cells) <: Number
    local_class = Dict{Symbol,Symbol}()
    int_locals = Set{Symbol}()
    key_specs = _ShapeCellKey[]

    function analyze_expr(ex; endpoints::Bool = false)::Symbol
        ex === _SHAPE_UNKNOWN && return :invariant
        ex isa Union{Number,String,Char,AbstractArray,QuoteNode,_SourceRef} && return :invariant
        ex === :(:) && return :invariant
        if ex isa Symbol
            endpoints && (ex === :begin || ex === :end) && return :invariant
            ex === index && return index_is_num ? :shape_fixed : :value_dependent
            ex in extra_ints && return :shape_fixed
            haskey(local_class, ex) && return local_class[ex]
            return :invariant
        end
        ex isa Expr || return :value_dependent
        _is_plate_column_expr(ex) &&
            return all(s -> s !== index && !(s in extra_ints) && !haskey(local_class, s),
                _expr_value_symbols(ex)) ? :invariant : :value_dependent
        h = ex.head
        if h === :ref && !isempty(ex.args)
            base = ex.args[1]
            idxs = ex.args[2:end]
            c_base = analyze_expr(base; endpoints = false)
            c_base === :invariant || return :value_dependent
            idx_inv = all(a -> a === :(:) || analyze_expr(a; endpoints = true) === :invariant, idxs)
            idx_inv && return :invariant
            # Inspect an outer value without executing a computed base such
            # as f(x)[i]. The enclosing branch may never select that call.
            base isa Symbol && !haskey(local_class, base) || return :value_dependent
            val_base = _shape_read(outer_lookup, base)
            val_base === _SHAPE_UNKNOWN && return :invariant
            if _shape_is_uniform_array(val_base)
                cls = :shape_fixed
                nidx = length(idxs)
                for (d, idx) in enumerate(idxs)
                    idx === :(:) && continue
                    analyze_expr(idx; endpoints = true) === :invariant && continue
                    if _shape_is_scalar_int_expr(idx, index, index_is_int,
                            outer_lookup, local_class, int_locals, extra_ints)
                        continue
                    end
                    # Range slice `lo:hi` into a uniform numeric array.
                    if Meta.isexpr(idx, :call, 3) && _shape_try_callee(idx.args[1]) === Base.:(:) &&
                            isempty(extra_ints)
                        ax = nidx == 1 ? eachindex(IndexLinear(), val_base) :
                            (d <= ndims(val_base) ? axes(val_base, d) : nothing)
                        ax === nothing && return :value_dependent
                        lo = _shape_slice_endpoint_spec(idx.args[2], index, index_is_int,
                            outer_lookup, local_class, ax)
                        hi = _shape_slice_endpoint_spec(idx.args[3], index, index_is_int,
                            outer_lookup, local_class, ax)
                        (lo === _SHAPE_EVAL_FAILED || hi === _SHAPE_EVAL_FAILED) &&
                            return :value_dependent
                        _shape_push_key!(key_specs, _ShapeSliceRangeKey(ax, lo, hi))
                        cls = :keyed
                        continue
                    end
                    # Integer-vector gather `z[left[i]]` (never a Bool mask).
                    if Meta.isexpr(idx, :ref, 2) && idx.args[2] === index &&
                            index_is_int && isempty(extra_ints)
                        gname = idx.args[1]
                        if gname isa Symbol && !haskey(local_class, gname) && gname !== index
                            val_g = _shape_read(outer_lookup, gname)
                            if val_g isa AbstractArray &&
                                    eltype(val_g) <: AbstractArray &&
                                    _shape_is_concrete_int_type(eltype(eltype(val_g)))
                                _shape_push_key!(key_specs, _ShapeDirectKey(val_g))
                                cls = :keyed
                                continue
                            end
                        end
                    end
                    return :value_dependent
                end
                return cls
            elseif val_base isa Union{AbstractArray,Tuple} && length(idxs) == 1 &&
                    index_is_int && isempty(extra_ints)
                idx = idxs[1]
                if idx === index
                    _shape_push_key!(key_specs, _ShapeDirectKey(val_base))
                    return :keyed
                elseif Meta.isexpr(idx, :ref, 2) && idx.args[2] === index
                    gname = idx.args[1]
                    if gname isa Symbol && !haskey(local_class, gname) && gname !== index
                        val_g = _shape_read(outer_lookup, gname)
                        if val_g isa AbstractArray && _shape_is_concrete_int_type(eltype(val_g))
                            _shape_push_key!(key_specs, _ShapeIndirectKey(val_base, val_g))
                            return :keyed
                        end
                    end
                end
            end
            return :value_dependent
        elseif h === :call && !isempty(ex.args)
            callee = ex.args[1]
            pos = Any[]
            for a in ex.args[2:end]
                if Meta.isexpr(a, :parameters)
                    for p in a.args
                        v = Meta.isexpr(p, :kw, 2) ? p.args[2] : p isa Symbol ? p : nothing
                        (v !== nothing && analyze_expr(v; endpoints) === :invariant) ||
                            return :value_dependent
                    end
                elseif Meta.isexpr(a, :kw, 2)
                    analyze_expr(a.args[2]; endpoints) === :invariant ||
                        return :value_dependent
                else
                    push!(pos, a)
                end
            end
            cls = :invariant
            for a in pos
                cls = _shape_join_class(cls, analyze_expr(a; endpoints))
                cls === :value_dependent && return :value_dependent
            end
            cls === :invariant && return :invariant
            _literal_power(ex) && return cls
            f = _shape_try_callee(callee)
            f === nothing && return :value_dependent
            if !_shape_is_dotted_op(callee)
                if f === Base.getproperty
                    return length(pos) == 2 && pos[2] isa QuoteNode ? cls : :value_dependent
                elseif f === Base.:^
                    return length(pos) == 2 && analyze_expr(pos[2]; endpoints) === :invariant ?
                        cls : :value_dependent
                elseif f === Base.ifelse
                    return length(pos) == 3 && analyze_expr(pos[1]; endpoints) === :invariant ?
                        cls : :value_dependent
                elseif f === Base.hvcat
                    return length(pos) >= 1 && analyze_expr(pos[1]; endpoints) === :invariant ?
                        cls : :value_dependent
                elseif f === min || f === max || f === clamp
                    # Preserve the fast path for scalar integer index calculations.
                    return _shape_is_scalar_int_expr(ex, index, index_is_int, outer_lookup,
                        local_class, int_locals, extra_ints) ? cls : :value_dependent
                end
            else
                if f === Base.:^
                    return length(pos) == 2 && analyze_expr(pos[2]; endpoints) === :invariant ?
                        cls : :value_dependent
                end
            end
            if f in _SHAPE_REDUCTION_FUNCTIONS
                length(pos) == 1 && return cls
                return length(pos) >= 2 && _shape_try_callee(pos[1]) in _SHAPE_PURE_FUNCTIONS ?
                    cls : :value_dependent
            end
            return f in _SHAPE_PURE_FUNCTIONS ? cls : :value_dependent
        elseif h === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
            callee = ex.args[1]
            args = _broadcast_operands(ex)
            # A keyword's value goes whole to every call.
            all(a -> !(a isa Union{Symbol,Expr}) || analyze_expr(a; endpoints) === :invariant,
                _broadcast_keyword_values(ex)) || return :value_dependent
            cls = :invariant
            for a in args
                cls = _shape_join_class(cls, analyze_expr(a; endpoints))
                cls === :value_dependent && return :value_dependent
            end
            cls === :invariant && return :invariant
            f = _shape_try_callee(callee)
            f === nothing && return :value_dependent
            if f === Base.:^
                return length(args) == 2 && analyze_expr(args[2]; endpoints) === :invariant ?
                    cls : :value_dependent
            end
            if f in _SHAPE_REDUCTION_FUNCTIONS
                length(args) == 1 && return cls
                return length(args) >= 2 && _shape_try_callee(args[1]) in _SHAPE_PURE_FUNCTIONS ?
                    cls : :value_dependent
            end
            return f in _SHAPE_PURE_FUNCTIONS ? cls : :value_dependent
        elseif h === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
            return analyze_expr(ex.args[1]; endpoints)
        elseif h === Symbol("'") && length(ex.args) == 1
            return analyze_expr(ex.args[1]; endpoints)
        elseif h === :vect
            cls = :invariant
            for a in ex.args
                cls = _shape_join_class(cls, analyze_expr(a; endpoints))
                cls === :value_dependent && return :value_dependent
            end
            return cls
        elseif h === :tuple
            fields = _named_tuple_fields(ex)
            vals = fields !== nothing ? (last(f) for f in fields) : ex.args
            cls = :invariant
            for a in vals
                cls = _shape_join_class(cls, analyze_expr(a; endpoints))
                cls === :value_dependent && return :value_dependent
            end
            return cls
        elseif h === :if || h === :elseif || h === :&& || h === :||
            isempty(ex.args) && return :value_dependent
            analyze_expr(ex.args[1]; endpoints) === :invariant || return :value_dependent
            cls = :invariant
            for a in ex.args[2:end]
                cls = _shape_join_class(cls, analyze_expr(a; endpoints))
                # Extracting a key would read rows in the unselected arm.
                cls in (:keyed, :value_dependent) && return :value_dependent
            end
            return cls
        end
        return all(s -> s !== index && !(s in extra_ints) && !haskey(local_class, s),
            _expr_value_symbols(ex)) ? :invariant : :value_dependent
    end

    function analyze_law_node(node::_ShapeLawArgNode)::Symbol
        cls = :invariant
        for item in node.items
            c = item isa _ShapeLawArgNode ? analyze_law_node(item) : analyze_expr(item.resolved)
            cls = _shape_join_class(cls, c)
            cls === :value_dependent && return :value_dependent
        end
        return cls
    end

    for st in stmts
        if st isa _ShapePreparedAssign
            c = analyze_expr(st.rhs.resolved)
            c === :value_dependent && return (:full, key_specs)
            is_int = _shape_is_scalar_int_expr(st.rhs.resolved, index, index_is_int,
                outer_lookup, local_class, int_locals, extra_ints)
            local_class[st.name] = c
            is_int ? push!(int_locals, st.name) : delete!(int_locals, st.name)
        elseif st isa _ShapePreparedBroadcast
            analyze_expr(st.lhs.resolved) === :value_dependent && return (:full, key_specs)
            if st.shared_prob !== nothing
                analyze_expr(st.shared_prob[2].resolved) === :value_dependent &&
                    return (:full, key_specs)
            end
            if st.law_args !== nothing
                analyze_law_node(st.law_args) === :value_dependent && return (:full, key_specs)
            end
        elseif st isa _ShapePreparedSample
            for a in st.args
                analyze_expr(a.resolved) === :value_dependent && return (:full, key_specs)
            end
        elseif st isa _ShapePreparedPlate
            # A nested plate whose domain is invariant and whose body reads only
            # uniform arrays in the outer index keeps the outer plate uniform.
            isempty(extra_ints) || return (:full, key_specs)
            inner_index, inner_domain = st.loop.args[1].args
            inner_dom_ex = _shape_prepare_expr(_draw_axis_expr(inner_domain), mod, cellnames,
                Set{Symbol}((index,)))
            analyze_expr(inner_dom_ex.resolved) === :invariant || return (:full, key_specs)
            any(s -> haskey(local_class, s), inner_dom_ex.symbols) && return (:full, key_specs)
            inner_cells = _shape_eval_invariant(inner_dom_ex.resolved, outer_lookup)
            (inner_cells === _SHAPE_EVAL_FAILED || inner_cells === _SHAPE_UNKNOWN ||
                !(inner_cells isa AbstractVector)) && return (:full, key_specs)
            isempty(inner_cells) && continue
            _shape_is_concrete_int_type(eltype(inner_cells)) || return (:full, key_specs)
            inner_source = st.loop.args[2]
            inner_cols = _shape_plate_columns(inner_source, inner_index)
            inner_body = isempty(inner_cols) ? inner_source :
                _draw_cell_refs(inner_source, inner_index, inner_cols)
            inner_names = union(cellnames, (inner_index,), values(inner_cols))
            inner_stmts = _shape_prepare_stmts(inner_body.args, inner_source.args,
                mod, inner_names, inner_index)
            _shape_prepared_mentions_any(inner_stmts, keys(local_class)) &&
                return (:full, key_specs)
            inner_mode, _ = _shape_plate_schedule(inner_stmts, index, cells,
                outer_lookup, mod, inner_names;
                extra_ints = Set{Symbol}((inner_index,)))
            inner_mode === :uniform || return (:full, key_specs)
        end
    end
    return isempty(key_specs) ? (:uniform, key_specs) : (:keyed, key_specs)
end

function _shape_plate_columns(source, index::Symbol)
    columns = Dict{Symbol,Symbol}()
    for st in source.args
        Meta.isexpr(st, :(=), 2) || continue
        lhs = st.args[1]
        Meta.isexpr(lhs, :ref, 2) && lhs.args[2] === index || continue
        name = lhs.args[1]
        name isa Symbol || continue
        columns[name] = gensym(name)
    end
    return columns
end

function _shape_eval_prepared(pe::_ShapeExpr, st, line, lookup, complete::Ref{Bool})
    pe.resolved === _SHAPE_UNKNOWN && return _SHAPE_UNKNOWN
    return _shape_eval_resolved(pe.resolved, pe.symbols, st, line, lookup, complete, pe.varies)
end

function _shape_eval_law_args(node::_ShapeLawArgNode, st, line, lookup, complete::Ref{Bool})
    out = Any[]
    for item in node.items
        if item isa _ShapeLawArgNode
            inner = _shape_eval_law_args(item, st, line, lookup, complete)
            inner === nothing && return nothing
            append!(out, inner)
        else
            v = _shape_eval_prepared(item, st, line, lookup, complete)
            _shape_known(v) || return nothing
            push!(out, v)
        end
    end
    if _shape_probability_law(node.head, length(out)) &&
            last(out) isa Base.RefValue{<:AbstractMatrix}
        _shape_empty_broadcast(out) || _shape_matrix_probabilities(node.head, st, line)
    end
    return out
end

function _shape_walk_prepared!(env::Dict{Symbol,Any}, stmts, lookup, mod, names,
        complete::Ref{Bool}, position::Int)
    for st in stmts
        if st isa _ShapePreparedAssign
            env[st.name] = _shape_eval_prepared(st.rhs, st.authored, st.line, lookup, complete)
        elseif st isa _ShapeColumn
            if st.present === nothing || st.present[position]
                env[st.name] = st.values[position]
            else
                env[st.name] = _SHAPE_UNKNOWN
                complete[] = false
            end
        elseif st isa _ShapePreparedBroadcast
            target = _shape_eval_prepared(st.lhs, st.authored, st.line, lookup, complete)
            _shape_known(target) || continue
            arguments = if st.dotted
                _shape_eval_law_args(st.law_args, st.authored, st.line, lookup, complete)
            else
                if st.shared_prob !== nothing
                    f, arg = st.shared_prob
                    p = _shape_eval_prepared(arg, st.authored, st.line, lookup, complete)
                    p isa AbstractMatrix && _shape_matrix_probabilities(f, st.authored, st.line)
                end
                Any[]
            end
            arguments === nothing && continue
            _shape_check_broadcast_axes(target, arguments, st.authored, st.line)
        elseif st isa _ShapePreparedSample
            if st.kind === :probability
                p = _shape_eval_prepared(st.args[1], st.authored, st.line, lookup, complete)
                p isa AbstractMatrix &&
                    _shape_matrix_probabilities(st.law_head, st.authored, st.line)
            elseif st.kind === :scalar
                for (position, a) in enumerate(st.args)
                    v = _shape_eval_prepared(a, st.authored, st.line, lookup, complete)
                    _shape_check_scalar_arg(st.law_head, position, v, st.authored, st.line)
                end
            end
            for n in st.binders
                haskey(env, n) || _shape_known(_shape_read(lookup, n)) ||
                    (env[n] = _SHAPE_UNKNOWN)
            end
        elseif st isa _ShapePreparedBinders
            for n in st.binders
                haskey(env, n) || _shape_known(_shape_read(lookup, n)) ||
                    (env[n] = _SHAPE_UNKNOWN)
            end
        elseif st isa _ShapePreparedPlate
            _shape_plate!(env, st.loop, st.line, lookup, mod, names, complete)
        end
    end
    return env
end

const _SHAPE_UNION_SPLIT_LIMIT = 4

function _shape_key_union(type_of, specs, fallback)
    result = Union{}
    distinct = 0
    for spec in specs
        member = type_of(spec)
        member <: result && continue
        distinct += 1
        distinct > _SHAPE_UNION_SPLIT_LIMIT && return fallback
        result = Union{result, member}
    end
    return result
end

function _shape_key_buffers(specs::Vector{_ShapeCellKey})
    spec_type = _shape_key_union(typeof, specs, _ShapeCellKey)
    key_type = _shape_key_union(_shape_key_eltype, specs, Any)
    return convert(Vector{spec_type}, specs), Vector{key_type}(undef, length(specs))
end

@inline function _shape_set_key!(probe, spec, cursor)
    slot, index = cursor[]
    value = _shape_extract_key(spec, index)
    value === nothing && return false
    probe[slot] = value
    return true
end

function _shape_walk_keyed!(specs, probe, cells, locals, cell, prepared, mod, cellnames, complete)
    verified = Set{typeof(probe)}()
    cursor = Ref{Tuple{Int,eltype(cells)}}()
    all_complete = true
    for (position, index) in enumerate(cells)
        keyable = true
        for slot in eachindex(specs)
            cursor[] = (slot, index)
            if !_shape_set_key!(probe, specs[slot], cursor)
                keyable = false
                break
            end
        end
        if keyable && probe in verified
            continue
        end
        empty!(locals)
        cell.value = index
        cell_complete = Ref(true)
        _shape_walk_prepared!(locals, prepared, cell, mod, cellnames, cell_complete, position)
        if cell_complete[]
            keyable && push!(verified, copy(probe))
        else
            all_complete = false
        end
    end
    complete !== nothing && !all_complete && (complete[] = false)
    return nothing
end

# An indexed definition r[i] is local to this cell. Give its same-index
# reads the same local, as in a native draw. A read of r as a whole or at
# another index cannot use that value. Keep the source for diagnostics.
function _shape_plate!(env, loop, line, lookup, mod, names, complete = nothing)
    index, domain = loop.args[1].args
    cells = _shape_value(_draw_axis_expr(domain), loop, line, lookup, mod, names,
        complete, complete !== nothing)
    _shape_known(cells) && cells isa AbstractVector && !isempty(cells) || return nothing
    source = loop.args[2]
    columns = _shape_plate_columns(source, index)
    body = isempty(columns) ? source : _draw_cell_refs(source, index, columns)
    cellnames = union(names, (index,), values(columns))
    prepared = _shape_prepare_stmts(body.args, source.args, mod, cellnames, index)
    isempty(prepared) && return nothing
    locals = Dict{Symbol,Any}()
    cell = _ShapeCellLookup(index, first(cells), locals, lookup)
    if length(cells) == 1
        _shape_columns!(prepared, loop, cells, lookup, true)
        cell_complete = Ref(true)
        _shape_walk_prepared!(locals, prepared, cell, mod, cellnames, cell_complete, 1)
        complete !== nothing && !cell_complete[] && (complete[] = false)
        return nothing
    end
    mode, key_specs = _shape_plate_schedule(prepared, index, cells, lookup, mod, cellnames)
    _shape_columns!(prepared, loop, cells, lookup, mode === :full)
    if mode === :uniform
        any_complete = false
        for (position, i) in enumerate(cells)
            empty!(locals)
            cell.value = i
            cell_complete = Ref(true)
            _shape_walk_prepared!(locals, prepared, cell, mod, cellnames, cell_complete, position)
            if cell_complete[]
                any_complete = true
                break
            end
        end
        complete !== nothing && !any_complete && (complete[] = false)
    elseif mode === :keyed
        specs, probe = _shape_key_buffers(key_specs)
        _shape_walk_keyed!(specs, probe, cells, locals, cell, prepared, mod, cellnames, complete)
    else
        for (position, i) in enumerate(cells)
            empty!(locals)
            cell.value = i
            cell_complete = Ref(true)
            _shape_walk_prepared!(locals, prepared, cell, mod, cellnames, cell_complete, position)
            complete !== nothing && !cell_complete[] && (complete[] = false)
        end
    end
    return nothing
end

# A value as Julia computes it, `_SHAPE_UNKNOWN` where the walk has no value
# for a name it reads or no evaluation for its form.
function _shape_value(ex, st, line, lookup, mod, names,
        complete = nothing, varies::Bool = false)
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
    return _shape_eval_resolved(resolved, _expr_value_symbols(resolved),
        st, line, lookup, complete, varies)
end

# Only bind arguments known from the row and its bound columns. Values
# produced by the cell itself can depend on sampled stand-ins. They stay
# live, just as they do when invoking the original kernel positionally.
function _shape_child_call(ex, cell::_ShapeCellLookup{_ShapeLookup})
    # The type test stands alone: after `ex isa Expr && … || return nothing`
    # Julia 1.10 no longer knows `ex` is an `Expr`, so `args` and the mask
    # below would be untyped and `.!mask` would depend on every package that
    # adds a `broadcasted` method.
    ex isa Expr || return nothing
    ex.head === :call && length(ex.args) > 2 || return nothing
    spec = _sr_kernel_spec(first(ex.args))
    spec === nothing && return nothing
    args = ex.args[2:end]
    _positional_kernel_call(spec, args) || return nothing
    data = cell.outer.bound.data_values
    data === nothing && return nothing
    fixed(n) = n === cell.index ||
        (!haskey(cell.locals, n) && _shape_fixed(cell.outer, n))
    mask = Bool[all(fixed, _expr_value_symbols(a)) for a in args]
    any(mask) && !all(mask) || return nothing
    values = Any[_eval_value_expr(a, cell, "shape") for a in args]
    bound = NamedTuple{Tuple(spec.have_names[mask])}(Tuple(values[mask]))
    live = values[.!mask]
    child = try
        lock(data.lock) do
            data.child_cache === nothing && (data.child_cache = ReactiveKernels.BindingCache())
            prepare(spec; bound, binding_cache = data.child_cache)
        end
    catch e
        e isa ReactiveKernels.PlanningError || rethrow()
        # If this cut cannot be prepared, still check the author's call
        # with its original arguments and ordinary Julia diagnostics.
        return Some(spec(values...))
    end
    return Some(child(live...))
end

function _shape_eval_resolved(resolved, syms, st, line, lookup,
        complete, varies::Bool)
    for n in syms
        _shape_known(_shape_read(lookup, n)) || return _SHAPE_UNKNOWN
    end
    try
        if lookup isa _ShapeCellLookup{_ShapeLookup}
            result = _shape_child_call(resolved, lookup)
            result === nothing || return something(result)
        end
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
        if complete !== nothing && varies && !(e isa ContractValidationError)
            complete[] = false
        end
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
    (_untyped(parentmodule)(f)::Module) in (Core, Base, Base.Math, Base.Broadcast, LinearAlgebra, Statistics,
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
    return _shape_check_broadcast_axes(target, arguments, st, line)
end

function _shape_check_broadcast_axes(target, arguments, st, line)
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
        combined = _shape_combined(arguments)
        if combined === nothing
            sizes = join((_shape_axes_text(axes(a)) for a in arguments), ", ", " and ")
            throw(_ShapeRefusal("$(_shape_where(st, line)): the law's arguments, " *
                "of sizes $sizes, do not broadcast with each other (Julia's `DimensionMismatch`)"))
        end
        laws = _shape_axes_text(combined)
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
    slice = Meta.isexpr(lhs, :call, 2) && _symbol_in(lhs.args[1], (:eachrow, :eachcol))
    target = slice ? lhs.args[2] : lhs
    Meta.isexpr(target, :ref) || return _SHAPE_UNKNOWN
    name = target.args[1]
    name isa Symbol && name in lookup.generated || return _SHAPE_UNKNOWN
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
    lookup.domains[name] = domain
    return domain
end

_shape_combined(arguments) = try
    Base.Broadcast.combine_axes(arguments...)
catch
    nothing
end

function _shape_empty_broadcast(arguments)
    ax = _shape_combined(arguments)
    return ax !== nothing && any(isempty, ax)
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
        _shape_empty_broadcast(out) || _shape_matrix_probabilities(f, st, line)
    end
    return out
end
