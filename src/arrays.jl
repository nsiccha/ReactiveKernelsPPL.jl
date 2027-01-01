# Declared array-valued parameters ([`ArrayParameter`](@ref)): validation,
# bind-time sizing, the packed layout entries, and the in-graph value,
# gather and prior statements.
#
# An array parameter is a VALUE the model reads by name, with standard
# Julia semantics: `z` is an `AbstractVector{Float64}` (an
# `AbstractMatrix{Float64}` for a two-axis declaration; a real-support array
# is a read-only view of its packed coordinates), `L` is the lower-triangular
# `Matrix{Float64}` Cholesky factor. Expressions over them are ordinary Julia (`z[1]`,
# `L[2, 1]`, `sd .* z`, `B * w` with a bound data matrix
# `B`). The one non-positional read is the level lookup: an axis declared
# as `levels(g)` is indexed by the grouping column's VALUES, so `z[g]`
# reads, for every observation, the element of `z` on that observation's
# level (the established `c[levels(g)]` / `c[g]` meaning).

# ── names ────────────────────────────────────────────────────────────

_array_names(plan::StructuralPlan) = Symbol[p.name for p in plan.array_parameters]

_is_array_param(plan::StructuralPlan, name) =
    name isa Symbol && any(p -> p.name === name, plan.array_parameters)

function _array_param(plan::StructuralPlan, name::Symbol)
    i = findfirst(p -> p.name === name, plan.array_parameters)
    i === nothing && throw(ContractValidationError(
        "[arrays] $name is not an array parameter"))
    return plan.array_parameters[i]
end

# Multivariate slice families (`mv_slices.jl`): family → (stem,
# slices). `:rows` / `:cols` slice a two-axis array, `:vector` is a
# one-axis array drawn once (multivariate normals and Student-t's);
# simplex and ordered slices are two-axis only
# (their one-vector forms are `phi ~ Dirichlet(alpha)`,
# `c ~ Ordered(Normal(m, s), K)`). ICAR fields are one vector or the rows /
# columns of an array, independent fields over one shared graph.
const _MV_SLICE_FAMILIES = Dict{Symbol,Tuple{Symbol,Symbol}}(
    Symbol(stem, :_, sl) => (stem, sl)
    for (stem, sls) in ((:mvnormal_cholesky, (:rows, :cols, :vector)),
        (:mvnormal, (:rows, :cols, :vector)),
        (:mvt_cholesky, (:rows, :cols, :vector)), (:mvt, (:rows, :cols, :vector)),
        (:dirichlet, (:rows, :cols)),
        (:ordered_normal, (:rows, :cols)), (:icar, (:rows, :cols, :vector)))
    for sl in sls)

_is_slice_array(p::ArrayParameter) = haskey(_MV_SLICE_FAMILIES, p.family)
_slice_stem(p::ArrayParameter) = _MV_SLICE_FAMILIES[p.family][1]
_slice_kind(p::ArrayParameter) = _MV_SLICE_FAMILIES[p.family][2]

_is_structured_array(p::ArrayParameter) =
    p.family in (:lkj_cholesky, :lkj_cholesky_stack) || _is_slice_array(p)

# The flat (column-major) packed vector an elementwise array constrains
# into: the array's own name for one axis, a hygienic local reshaped into
# the matrix for two.
_array_flat_name(name::Symbol, ndims::Int) =
    ndims == 1 ? name : Symbol(:_ppl_arrflat_, name)
# The array whose flat block `name` is, or `nothing`.
_array_flat_source(name::Symbol) = startswith(String(name), "_ppl_arrflat_") ?
    Symbol(chopprefix(String(name), "_ppl_arrflat_")) : nothing

# ── dims: forms and bind-time sizes ──────────────────────────────────

_is_levels_dim(d) = d isa Expr && d.head === :call &&
    length(d.args) in (2, 3) && _symbol_in(d.args[1], (:levels, :unique, :_ppl_axis_values)) &&
    d.args[2] isa Symbol && (length(d.args) == 2 || d.args[3] isa QuoteNode)
_levels_subset(d) = length(d.args) == 2 ? Colon() : d.args[3].value
# The level source `g` an axis enumerates whole: a label axis
# (`levels(g)`, `unique(g)`, a data vector) or its positional twin
# `length(levels(g)) - k`; `nothing` for any other dim. Both read `g` as one
# pool of values, never one value per observation, so `g` may have any length.
function _level_pool_source(d)
    _is_levels_dim(d) && return d.args[2]
    cnt = _levels_count(d)
    return cnt === nothing ? nothing : first(cnt)
end
_is_axis_dim(d) = d isa Expr && d.head === :call && length(d.args) == 3 &&
    (d.args[1] === :axes || d.args[1] === :size) && d.args[2] isa Symbol &&
    (d.args[3] === 1 || d.args[3] === 2)
_is_bound_extent_dim(d) = d isa Symbol ||
    (d isa Expr && !_is_levels_dim(d) && !_is_axis_dim(d) &&
        _levels_count(d) === nothing)

function _validate_array_dim(p::ArrayParameter, d)
    d isa Int && d >= 0 && return nothing
    if _is_levels_dim(d)
        _validate_subset_shape(LevelMap(p.name, d.args[2], [], :levels,
            _levels_subset(d)))
        return nothing
    end
    (_is_levels_dim(d) || _is_axis_dim(d) || _levels_count(d) !== nothing ||
        _is_bound_extent_dim(d)) &&
        return nothing
    _fail(p.label, "array $(p.name) axis $(repr(d)) is not a size: axes " *
          "are `1:K` with a nonnegative bound-data extent, " *
          "`1:length(levels(g)) - k`, " *
          "`levels(g)`, or `axes(M, d)` / `size(M, d)` of a matrix `M` " *
          "(d = 1 or 2)")
end

# Distinct values of a `levels(g)` axis, in the `levels` order every other
# `c[levels(g)]` declaration uses. `g` is a bound column: raw data or a
# data definition `bind_data` evaluated (`gg = vcat(g1, g2)`). `name` /
# `label` name the array value the axis belongs to (messages only).
function _array_axis_levels(plan::StructuralPlan, name::Symbol, label,
        g::Symbol)
    haskey(plan.columns, g) || _fail(label, "array $name axis " *
        "`levels($g)` needs the bound grouping column $g")
    col = _vector_column(plan.columns, g, label, "`levels()` grouping column")
    return _grouping_levels(col)
end
_array_axis_levels(plan::StructuralPlan, p::ArrayParameter, g::Symbol) =
    _array_axis_levels(plan, p.name, p.label, g)

function _array_axis_levels(plan::StructuralPlan, name::Symbol, label, d::Expr)
    d.args[1] === :levels && return _array_axis_levels(plan, name, label, d.args[2])
    g = d.args[2]
    _symbol_haskey(plan.columns, g) || _fail(label, "array $name axis needs bound data $g")
    values = _vector_column(plan.columns, g, label, "array level values")
    return d.args[1] === :unique ? unique(values) : collect(values)
end

function _array_dim_size(plan::StructuralPlan, name::Symbol, label, d;
        active::Union{Set{Symbol},Nothing} = nothing)
    d isa Int && return d
    if _is_levels_dim(d)
        levels = _array_axis_levels(plan, name, label, d)
        return length(_apply_subset(levels,
            LevelMap(name, d.args[2], [], :levels, _levels_subset(d))))
    end
    cnt = _levels_count(d)
    if cnt !== nothing
        g, k = cnt
        n = length(_array_axis_levels(plan, name, label, g)) - k
        n >= 0 || _fail(label, "array $name axis `1:$(repr(d))` has " *
            "negative size $n on the bound data ($g has $(n + k) levels)")
        return n
    end
    _is_bound_extent_dim(d) && return _sampling_extent(plan, d, name;
        what = "array $name axis $(repr(d))")
    fn, M, k = d.args[1], d.args[2], d.args[3]
    if !_symbol_haskey(plan.columns, M)
        m = _find_matrix(plan, M)
        if m !== nothing
            return k == 2 ? _matrix_width(m, plan.columns) : _value_rows(plan, M)
        end
        # Sizing a declared axis needs the shape: a proved conflict in the
        # definition of M is Julia's dimension error, not a missing matrix.
        # The walk marks the names it is inside in a set of its own: `active`
        # may be one a recorded data fact holds across bindings.
        shape = _value_axes(plan, M, active === nothing ? Set{Symbol}() : copy(active);
            data_axes = true, throw_conflicts = true)
        # Julia supplies singleton dimensions beyond an array's rank.
        shape === nothing || return k <= length(shape) ? shape[k] : 1
    end
    _symbol_haskey(plan.columns, M) || _fail(label, "array $name axis " *
        "`$fn($M, $k)` needs a bound matrix $M" * _computed_size_hint(plan, M))
    col = plan.columns[M::Symbol]
    col isa AbstractArray || _fail(label, "array $name axis " *
        "`$fn($M, $k)` needs an array, got $(_summary(col))")
    return size(col, k)
end

# Why the model's own `M` has no size here, and what to do about it.
function _computed_size_hint(plan::StructuralPlan, M::Symbol)
    M in _defined_names(plan) || return ""
    source = get(_absent_definition_sources(plan, plan.columns), M, nothing)
    source === nothing || return ". The model computes $M from `$source`. This " *
        "binding leaves `$source` absent, and its shape does not decide the size " *
        "of $M. Supply `$source`"
    return ". The model computes $M, and the shapes of what it reads do not " *
        "decide its size, as with a mask, which selects by its values. Select " *
        "with `findall(mask)`, or compute $M before binding and bind it as data"
end

_array_dim_size(plan::StructuralPlan, p::ArrayParameter, d; kwargs...) =
    _array_dim_size(plan, p.name, p.label, d; kwargs...)

"""Concrete axis lengths of an array parameter on a bound plan."""
function _array_dims(plan::StructuralPlan, p::ArrayParameter)
    p.family === :external && return Int[_sampling_extent(plan, d, p.name) for d in p.dims]
    isbound(plan) || throw(ContractValidationError(
        "[arrays] array $(p.name) sizes resolve on a bound plan only"))
    dims = _data_fact(plan, (:declared_dims, p.name, p.dims)) do plan
        Int[_array_dim_size(plan, p, d) for d in p.dims]
    end
    return copy(dims::Vector{Int})
end

# ── structure validation ─────────────────────────────────────────────

# Julia's literal array syntax: a vector `[a, b]`, a matrix
# `[a b; c d]` (`vcat` of `row`s), a one-row `[a b]` (`hcat`) and its
# rows. Entries are values; the literal's shape is Julia's.
_is_array_literal(a) = a isa Expr && a.head in (:vect, :vcat, :hcat, :row)

# The statically known size of an array literal: a vector literal has one
# entry per element, whatever they hold; a concatenation's size is known
# when every entry is a number (`nothing` otherwise: entries that are
# arrays concatenate by their own shapes, and Julia checks them).
function _array_literal_size(a::Expr)
    a.head === :vect && return (length(a.args),)
    isrow(r) = r isa Expr && r.head === :row
    all(x -> x isa Real, _array_literal_entries(a)) || return nothing
    a.head in (:hcat, :row) && return (1, length(a.args))
    all(isrow, a.args) || return any(isrow, a.args) ? nothing : (length(a.args),)
    widths = unique!(Int[length(r.args) for r in a.args])
    return length(widths) == 1 ? (length(a.args), only(widths)) : nothing
end

# The entries of an array literal, row by row.
_array_literal_entries(a::Expr) = Any[x for r in a.args
    for x in (r isa Expr && r.head === :row ? r.args : (r,))]

# The same literal with `Float64` element type (`Float64[a b; c d]`), so
# integer entries promote at emission, as a literal vector's do.
function _float64_array_literal(a::Expr)
    a.head === :vect && return :(Float64[$(a.args...)])
    a.head === :hcat && return Expr(:typed_hcat, :Float64, a.args...)
    return Expr(:typed_vcat, :Float64, a.args...)
end

# Value-expression arguments of an elementwise prior (per element):
# literals, names, literal arrays, or expressions over values.
function _validate_array_arg(p::ArrayParameter, key::Symbol, a)
    if a isa Real
        isfinite(a) || _fail(p.label, "array $(p.name) prior $key must " *
            "be finite, got $(repr(a))")
        return nothing
    end
    a isa Symbol && return nothing
    if _is_array_literal(a)
        for x in a.args
            _validate_array_arg(p, key, x)
        end
        return nothing
    end
    a isa Expr && return nothing
    _fail(p.label, "array $(p.name) prior $key must be a literal, a " *
          "name, a literal vector or an expression, got $(repr(a))")
end

function _validate_array_parameters(plan::StructuralPlan)
    for p in plan.array_parameters
        _check_name_hygiene(p.name)
        if p.family === :external
            _validate_external_parameter(plan, p)
            continue
        end
        nd = length(p.dims)
        stack = p.family === :lkj_cholesky_stack
        (1 <= nd <= 2 || (stack && nd == 3)) || _fail(p.label,
            "array $(p.name) has $nd axes (arrays have one or two; a " *
            "per-level LKJ stack three)")
        for d in p.dims
            _validate_array_dim(p, d)
        end
        if stack
            p.dims[1] == p.dims[2] &&
                _is_levels_dim(p.dims[3]) || _fail(p.label,
                "per-level LKJCholesky factors $(p.name) have axes " *
                "[K, K, levels(g)], got " *
                "$(repr(p.dims))")
            _validate_lkj_args(p)
            eta = p.args.arg1
            _validate_lkj_eta(p, eta)
            p.support_override === nothing || _fail(p.label,
                "per-level LKJCholesky factors $(p.name) carry no support " *
                "override")
        elseif p.family === :lkj_cholesky
            nd == 2 && p.dims[1] == p.dims[2] || _fail(p.label,
                "LKJCholesky factor $(p.name) is square (K×K), got axes " *
                "$(repr(p.dims))")
            _validate_lkj_args(p)
            eta = p.args.arg1
            _validate_lkj_eta(p, eta)
            p.support_override === nothing || _fail(p.label,
                "LKJCholesky factor $(p.name) carries no support override")
        elseif _is_slice_array(p)
            _validate_array_slices(plan, p)
        else
            _validate_elementwise_array(p)
        end
    end
    return nothing
end

# An elementwise prior's family, positional keys, support and arguments.
function _validate_elementwise_array(p::ArrayParameter)
    haskey(SAMPLED_ARITY, p.family) || _fail(p.label,
        "array $(p.name) family $(p.family) unknown (admitted: " *
        "$(join(sort!(collect(keys(SAMPLED_ARITY))), ", ")), " *
        "lkj_cholesky)")
    want = ntuple(i -> Symbol(:arg, i), SAMPLED_ARITY[p.family])
    Tuple(keys(p.args)) === want || _fail(p.label,
        "array $(p.name) family $(p.family) takes positional keys " *
        "$want, got $(Tuple(keys(p.args)))")
    try
        support_of(p.family, p.support_override)
    catch err
        err isa ContractValidationError || rethrow()
        _fail(p.label, "array $(p.name): " * err.message)
    end
    for (k, a) in pairs(p.args)
        _validate_array_arg(p, k, a)
    end
    if p.family === :uniform
        lo, hi = p.args.arg1, p.args.arg2
        all(x -> !(x isa Real) || isfinite(x), (lo, hi)) ||
            _fail(p.label, "array $(p.name): Uniform bounds must be finite")
        if lo isa Real && hi isa Real
            lo < hi || _fail(p.label, "array $(p.name): " *
                "Uniform bounds need lo < hi")
        end
    end
    return nothing
end

# A density factor on a vector definition (`d .~ Normal.(m, s)`,
# `d ~ MvNormal(m, S)`, `d ~ MvTDist(nu, m, S)`): the arguments of a declared array's elementwise or
# one-vector multivariate prior, over the definition's value. The value
# fixes its extent, so a factor declares no axes.
const _JOINT_VECTOR_STEMS = (:mvnormal, :mvnormal_cholesky, :mvt, :mvt_cholesky)
function _validate_vector_factor(plan::StructuralPlan, p::ArrayParameter)
    isempty(p.dims) || _fail(p.label,
        "density factor $(p.name) on a definition declares no axes")
    _is_slice_array(p) || return _validate_elementwise_array(p)
    _slice_kind(p) === :vector &&
        _slice_stem(p) in _JOINT_VECTOR_STEMS || _fail(p.label,
        "density factor $(p.name): a joint law on a vector definition is " *
        "`MvNormal(mu, Sigma)`, `MvNormalCholesky(mu, F)`, " *
        "`MvTDist(nu, mu, Sigma)` or `MvTDistCholesky(nu, mu, F)`, got " *
        "$(p.family)")
    return _validate_array_slices(plan, p; check_axes = false)
end

_lkj_uplo(p::ArrayParameter) = get(p.args, :uplo, 'L')
_is_lkj_stack(t::Symbol) = t in (:lkj_stack, :lkj_stack_upper)
_is_upper_lkj(t::Symbol) = t in (:lkj_upper, :lkj_stack_upper)

function _validate_lkj_args(p::ArrayParameter)
    keys(p.args) in ((:arg1,), (:arg1, :uplo)) || _fail(p.label,
        "LKJCholesky factor $(p.name) takes eta and optional uplo")
    _lkj_uplo(p) in ('L', 'U') || _fail(p.label,
        "LKJCholesky factor $(p.name): uplo is 'L' or 'U'")
end

function _validate_lkj_eta(p::ArrayParameter, eta)
    eta isa Symbol && return nothing
    eta isa Real && !(eta isa Bool) && isfinite(eta) && eta > 0 &&
        return nothing
    _fail(p.label, "LKJCholesky factor $(p.name): `eta` must be a " *
        "positive scalar literal or a declared value, got $(repr(eta))")
end

# ── data validation ──────────────────────────────────────────────────

function _validate_array_parameters_data(plan::StructuralPlan)
    names = _all_name_set(plan)
    known(n) = n in names || haskey(plan.columns, n)
    # Whether every name the priors read is known: once per structure and
    # column names. When one is not, the loop below names it.
    reads_known = _structural(plan, (:array_prior_reads_known,)) do
        all(p -> all(known, (n for a in values(p.args) for n in _expr_value_symbols(a))),
            plan.array_parameters)
    end
    for p in plan.array_parameters
        dims = _array_dims(plan, p)
        p.family === :external && continue
        all(>=(0), dims) || _fail(p.label, "array $(p.name) has a negative " *
            "axis size (sizes $(repr(dims)))")
        _is_structured_array(p) && !all(>=(1), dims) && _fail(p.label,
            "structured array $(p.name) has an empty axis (sizes $(repr(dims)))")
        if p.family in (:lkj_cholesky, :lkj_cholesky_stack)
            dims[1] == dims[2] || _fail(p.label, "LKJCholesky factor " *
                "$(p.name) is not square: $(repr(dims))")
            eta = p.args.arg1
            if eta isa Symbol
                known(eta) || _fail(p.label, "LKJCholesky factor " *
                    "$(p.name) references unknown eta $eta")
                if haskey(plan.columns, eta)
                    v = plan.columns[eta]
                    v isa Real && !(v isa Bool) || _fail(p.label,
                        "LKJCholesky factor $(p.name): eta $eta must be a scalar")
                end
            end
            continue
        end
        if _is_slice_array(p)
            _validate_array_slices_data(plan, p, dims)
            continue
        end
        _is_structured_array(p) && continue
        if !reads_known
            for (key, arg) in pairs(p.args), name in _expr_value_symbols(arg)
                known(name) || _fail(p.label,
                    "array $(p.name) prior $key references unknown name $name")
            end
        end
        for (k, a) in pairs(p.args)
            n = _array_arg_size(plan, a)
            if p.family === :categorical && !_categorical_per_element(plan, a)
                # One categorical variate is scalar, but every event reads
                # the whole shared probability vector, not one probability.
                n === nothing || length(n) == 1 || _fail(p.label,
                    "array $(p.name): Categorical needs a probability vector, got size $n")
            else
                n === nothing || _array_arg_broadcasts_to(Tuple(dims), n) || _fail(p.label,
                    _array_arg_mismatch(p.name, k, Tuple(dims), n))
            end
        end
    end
    return nothing
end

# Julia's broadcasting permits singleton axes and missing trailing axes.
# Use Base's check instead of treating equal linear lengths as equal shapes:
# a 2-vector broadcasts over a 2×3 array, but a 6-vector does not.
function _array_arg_broadcasts_to(dims::Tuple, shape::Tuple)
    try
        Base.Broadcast.check_broadcast_shape(Base.OneTo.(dims), Base.OneTo.(shape))
        return true
    catch err
        err isa DimensionMismatch || rethrow()
        return false
    end
end

_array_arg_mismatch(name, k, dims::Tuple{Int}, n) = "array $name has " *
    "$(only(dims)) elements but its prior $k has " *
    (length(n) == 1 ? "$(only(n))" : "size $n") *
    " (the argument must broadcast to the declared array's axes)"
_array_arg_mismatch(name, k, dims::Tuple, n) = "array $name has size " *
    "$dims but its prior $k has size $n (the argument must broadcast " *
    "to the declared array's axes)"

# Statically known size of a per-element prior argument (`nothing` = a
# number, or only known at run time, where the prior checks it).
# `Categorical.(ws)` over bound data holding one probability vector per
# element reads, as in Julia, element `i`'s law from `ws[i]`; any other
# Categorical argument is one probability vector every element shares.
_categorical_per_element(plan::StructuralPlan, a) = _categorical_broadcast_argument(a) ||
    a isa Symbol && get(plan.columns, a, nothing) isa AbstractArray{<:AbstractVector}

function _array_arg_size(plan::StructuralPlan, a)
    _is_array_literal(a) && return _array_literal_size(a)
    a isa Symbol || return nothing
    _is_array_param(plan, a) &&
        return Tuple(_array_dims(plan, _array_param(plan, a)))
    if _is_derived(plan, a)
        # What the definition establishes: a plate's own range sizes its
        # output, not the observations (todo `0aks8d5`).
        axes = _value_axes(plan, a; data_axes = true)
        axes === nothing || isempty(axes) || !all(d -> d isa Int, axes) ||
            return Tuple{Vararg{Int}}(axes)
        return nothing
    end
    if haskey(plan.columns, a)
        col = plan.columns[a]
        col isa Real && return nothing
        col isa AbstractArray || _fail(:plan, "prior argument $a is " *
            "neither a number nor an array")
        return size(col)
    end
    return nothing
end

# ── multivariate slices ──────────────────────────────────────────────

# `zeros(K)` / `fill(a, K)`: a literal-length constant vector (`fill` is
# the symmetric `Dirichlet(K, a)` concentration).
_is_zeros_call(a) = a isa Expr && a.head === :call && length(a.args) == 2 &&
    a.args[1] === :zeros && a.args[2] isa Int && a.args[2] >= 1
_is_fill_call(a) = a isa Expr && a.head === :call && length(a.args) == 3 &&
    a.args[1] === :fill && a.args[3] isa Int && a.args[3] >= 1

# The family argument roles of each slice stem, in positional-key order:
# `:vector` (a K-vector, shared or per slice), `:matrix` (a shared K×K
# matrix), `:scalar` (a shared scalar), `:count` (the literal slice
# length), `:edges` (an integer node vector of a graph's edge list, one
# entry per edge, read whole).
_slice_roles(::Val{:mvnormal_cholesky}) = (arg1 = :vector, arg2 = :matrix)
_slice_roles(::Val{:mvnormal}) = (arg1 = :vector, arg2 = :matrix)
_slice_roles(::Val{:mvt_cholesky}) = (arg1 = :scalar, arg2 = :vector, arg3 = :matrix)
_slice_roles(::Val{:mvt}) = (arg1 = :scalar, arg2 = :vector, arg3 = :matrix)
_slice_roles(::Val{:dirichlet}) = (arg1 = :vector,)
_slice_roles(::Val{:ordered_normal}) =
    (arg1 = :scalar, arg2 = :scalar, arg3 = :count)
_slice_roles(::Val{:icar}) = (arg1 = :edges, arg2 = :edges)
_slice_roles(p::ArrayParameter) = _slice_roles(Val(_slice_stem(p)))

_slice_noun(p::ArrayParameter) = _slice_kind(p) === :rows ? "rows" :
    _slice_kind(p) === :cols ? "columns" : "draw"

# A slice array's arguments are model-level values — literal vectors,
# `zeros(K)` / `fill(a, K)`, array names or expressions over them, a
# per-slice `eachrow(M)` / `eachcol(M)` of one — never per-observation
# data or gathers.
function _validate_array_slices(plan::StructuralPlan, p::ArrayParameter;
        check_axes::Bool = true)
    want = _slice_kind(p) === :vector ? 1 : 2
    !check_axes || length(p.dims) == want || _fail(p.label, "array $(p.name) " *
        "$(_slice_noun(p)) need $want axes, got $(length(p.dims))")
    roles = _slice_roles(p)
    keys(p.args) == keys(roles) || _fail(p.label, "array $(p.name) " *
        "family $(p.family) takes keys $(keys(roles)), got " *
        "$(Tuple(keys(p.args)))")
    p.support_override === nothing || _fail(p.label, "array $(p.name) " *
        "carries no support override")
    for (k, a) in pairs(p.args)
        role = roles[k]
        if role === :count
            a isa Int && a >= 1 || _fail(p.label, "array $(p.name): the " *
                "slice length is a literal ≥ 1, got $(repr(a))")
            continue
        end
        if role === :edges
            # An edge list is data: a name or a data-only expression, or a
            # literal vector of node indices, shared by every field. Binding
            # checks its values.
            _is_slice_iterator(a) && _fail(p.label, "array $(p.name): " *
                "every `ICAR` field shares one edge list, got the per-field " *
                "$(repr(a))")
            if a isa Expr && a.head === :vect
                all(x -> x isa Integer && !(x isa Bool) && x >= 1, a.args) ||
                    _fail(p.label, "array $(p.name): an `ICAR` node vector " *
                        "holds positive integer node indices, got $(repr(a))")
                continue
            end
            a isa Symbol && a === p.name && _fail(p.label, "array " *
                "$(p.name) cannot index its own ICAR edge list")
            continue
        end
        if _is_slice_elements(a)
            a = a.args[2]
            _collect_array_value_refs!(Symbol[], a, plan, p.label, isbound(plan))
            continue
        elseif _is_slice_iterator(a)
            role === :vector && _slice_kind(p) !== :vector || _fail(p.label,
                "array $(p.name): argument $k is shared by every slice, " *
                "got the per-slice $(repr(a))")
            a = a.args[2]
        end
        if a isa Real || a isa Bool
            role === :scalar && !(a isa Bool) && isfinite(a) ||
                _fail(p.label, "array $(p.name): argument $k is a " *
                    "$role, got the scalar $(repr(a))")
            continue
        end
        if _is_zeros_call(a) || _is_fill_call(a)
            role === :vector || _fail(p.label, "array $(p.name): " *
                "argument $k is a $role, got the vector $(repr(a))")
            _is_fill_call(a) && !(a.args[2] isa Real) &&
                _collect_array_value_refs!(Symbol[], a.args[2], plan,
                    p.label, isbound(plan))
            continue
        end
        if a isa Expr && a.head === :vect
            role === :vector || _fail(p.label, "array $(p.name): argument " *
                "$k is a $role, got the vector $(repr(a))")
            all(x -> x isa Real && !(x isa Bool) && isfinite(x), a.args) ||
                _fail(p.label, "array $(p.name): a literal vector holds " *
                    "finite numbers, got $(repr(a))")
            continue
        end
        a isa Symbol && a === p.name && _fail(p.label, "array $(p.name) " *
            "cannot parameterize its own prior")
        _collect_array_value_refs!(Symbol[], a, plan, p.label,
            isbound(plan))
    end
    if _slice_stem(p) === :dirichlet
        alpha = p.args.arg1
        _is_slice_iterator(alpha) && (alpha = alpha.args[2])
        lits = _is_array_literal(alpha) ?
            filter(x -> x isa Real, _array_literal_entries(alpha)) :
            _is_fill_call(alpha) && alpha.args[2] isa Real ? [alpha.args[2]] :
            Any[]
        all(x -> x > 0, lits) || _fail(p.label, "array $(p.name): Dirichlet " *
            "concentrations are positive, got $(repr(p.args.arg1))")
    end
    if _slice_stem(p) === :ordered_normal
        sd = p.args.arg2
        sd isa Real && !(sd > 0) && _fail(p.label, "array $(p.name): the " *
            "`Normal` scale is positive, got $(repr(sd))")
    end
    if _slice_stem(p) in (:mvt, :mvt_cholesky)
        nu = p.args.arg1
        nu isa Real && !(nu > 0) && _fail(p.label, "array $(p.name): the " *
            "multivariate t's degrees of freedom are positive, got $(repr(nu))")
    end
    return nothing
end

# Statically known size of a slice argument (`nothing` when only known
# at run time): literal vectors, `zeros(K)` / `fill(a, K)`, declared
# arrays, bound data values.
function _slice_arg_size(plan::StructuralPlan, a)
    _is_array_literal(a) && return _array_literal_size(a)
    _is_zeros_call(a) && return (a.args[2],)
    _is_fill_call(a) && return (a.args[3],)
    _is_array_param(plan, a) &&
        return Tuple(_array_dims(plan, _array_param(plan, a)))
    a isa Symbol && haskey(plan.columns, a) && return size(plan.columns[a])
    return nothing
end

# Statically known shapes must agree with the slices: slice length K,
# slice count G (`eachrow`: dims = (G, K); `eachcol`: (K, G); a vector:
# (K,), G = 1). A shared vector argument has size (K,), a per-slice
# `eachrow(M)` (G, K) and `eachcol(M)` (K, G), a matrix (K, K), the
# `Ordered` length K. Computed values are checked when the density runs.
function _validate_array_slices_data(plan::StructuralPlan, p::ArrayParameter,
        dims::Vector{Int})
    kind = _slice_kind(p)
    G, K = kind === :rows ? (dims[1], dims[2]) :
        kind === :cols ? (dims[2], dims[1]) : (1, dims[1])
    roles = _slice_roles(p)
    _slice_stem(p) === :icar && return _validate_icar_edges(plan, p, K)
    for (k, a) in pairs(p.args)
        role = roles[k]
        if _is_slice_elements(a)
            # The constructor broadcasts over these elements; their vector
            # or matrix shapes are checked by the per-slice density.
            sz = _slice_arg_size(plan, a.args[2])
            sz === nothing || isempty(sz) ||
                (first(sz) in (1, G) && all(==(1), Base.tail(sz))) ||
                _fail(p.label, "array $(p.name) has $G slices, but its " *
                    "broadcast argument $(repr(a.args[2])) has size $sz")
            continue
        end
        if role === :count
            a == K || _fail(p.label, "array $(p.name) has $(_slice_noun(p)) " *
                "of length $K, but `Ordered` declares length $a")
            continue
        end
        role === :scalar && continue
        want, b = if _is_slice_iterator(a)
            (a.args[1] === :eachrow ? (G, K) : (K, G)), a.args[2]
        else
            (role === :vector ? (K,) : (K, K)), a
        end
        sz = _slice_arg_size(plan, b)
        singleton = _is_slice_iterator(a) &&
            sz == (a.args[1] === :eachrow ? (1, K) : (K, 1))
        sz === nothing || sz == want || singleton || _fail(p.label, "array $(p.name) " *
            "has $G slice(s) of length $K, so its argument $(repr(a)) has " *
            "size $(repr(want)), but $(repr(b)) has size $(repr(sz))")
    end
    return nothing
end

# The edge list of `phi[1:N] ~ ICAR(node1, node2)` is bound data: two
# integer vectors of one length whose entries are node indices of `phi`
# (`N`: the length of each field, also for rows or columns of fields).
# Data-only expressions evaluate here, as for any other data-only value.
function _validate_icar_edges(plan::StructuralPlan, p::ArrayParameter, N::Int)
    edges = map(values(p.args)) do a
        v = a isa Expr && a.head === :vect ? Int[a.args...] :
            _bound_data_value(plan, a, p.name, "the `ICAR` edge list")
        v isa AbstractVector{<:Integer} && !(eltype(v) <: Bool) ||
            _fail(p.label, "array $(p.name): an `ICAR` node vector is an " *
                "integer vector, got $(repr(a)) = $(_summary(v))")
        bad = findfirst(i -> !(1 <= i <= N), v)
        bad === nothing || _fail(p.label, "array $(p.name): `ICAR` node " *
            "index $(v[bad]) (entry $bad of $(repr(a))) is not a node of " *
            "$(p.name), which has $N")
        v
    end
    length(edges[1]) == length(edges[2]) || _fail(p.label, "array " *
        "$(p.name): the `ICAR` node vectors list one entry per edge, but " *
        "$(repr(p.args.arg1)) has $(length(edges[1])) and " *
        "$(repr(p.args.arg2)) has $(length(edges[2]))")
    return nothing
end

# ── value expressions over arrays ────────────────────────────────────

# True when `ex` constructs an array value or reads an array parameter,
# directly or through assignments.
# For indexed assignments, `opaque` also includes module results: a Julia
# call may produce an array without reading a declared one.
function _mentions_array(ex, plan::StructuralPlan; opaque::Bool = false)
    known = _settled_assignments(plan, (:mentions_array, opaque); columns = :none) do name, known
        _mentions_array(name, plan, known, opaque)
    end
    return Base.inferencebarrier(_mentions_array)(ex, plan, known, opaque)::Bool
end

function _mentions_array(ex, plan::StructuralPlan, known::Dict{Symbol,Bool}, opaque::Bool)
    _is_bound_array_value_call(ex) && return true
    opaque && _contains_module_call(ex) && !_is_bound_value_call(ex) && return true
    if ex isa Symbol
        _is_array_param(plan, ex) && return true
        haskey(known, ex) && return known[ex]
        i = findfirst(a -> a.name === ex, plan.assignments)
        i === nothing && return false
        return _definition_answer!(known, ex) do
            _mentions_array(plan.assignments[i].expr, plan, known, opaque)
        end
    end
    ex isa Expr || return false
    ex.head === :vect && return true
    _level_plate_axis(ex) === nothing || return true
    return any(a -> _mentions_array(ex.head === :tuple ?
        _tuple_field_value(a) : a, plan, known, opaque), ex.args)
end

# An assignment computed from array parameters or module calls is a
# Julia value too: readable by position, and per observation along an axis
# its expression carries (`b = z * (sd .* L)'` keeps `z`'s `levels(g)`
# rows, so `b[g, 1]` reads each observation's level).
_is_array_assignment(plan::StructuralPlan, name) = name isa Symbol &&
    _structural(plan, (:is_array_assignment, name); columns = :none) do
        any(a -> a.name === name && _mentions_array(a.expr, plan; opaque=true),
            plan.assignments)
    end

# ── axes of array values ─────────────────────────────────────────────

# The axes of an array-valued expression, in the dim forms declarations
# use (a literal `K`, `levels(g)`, `axes(M, d)`, ...). OutputSignatures owns
# the numerical rules (broadcasting, products, adjoints, indexing,
# reductions, concatenation), queried through RK's source adapter: a literal
# size enters as a known extent, any other declared dimension as a named
# `SymbolicAxis` that comes back in its declared form. PPL adds what its
# declarations mean (`_declared_broadcast`) and which reads are per-
# observation gathers. `Any[]` is a scalar; `nothing` means the shape is
# unavailable (for example, an opaque module call). With bound data,
# data_axes resolves declared dimensions to concrete lengths as well, without
# evaluating any sampled value. A proved shape conflict reads as unavailable,
# leaving Julia's own error to the evaluation, unless `throw_conflicts` asks
# for it now (`DimensionMismatch`). `symbolic_data` preserves bound columns'
# axes as runtime reads instead of current lengths, for portable preparation.
_value_axes(plan::StructuralPlan, ex, seen::Set{Symbol} = Set{Symbol}();
        data_axes::Bool = false, symbolic_data::Bool = false, throw_conflicts::Bool = false) =
    _declared_dims(_value_metadata(plan, ex, seen; data_axes, symbolic_data, throw_conflicts))
# A name's declared axes read the structure alone: once per structure. With
# bound data they also read facts of the data (the `_data_fact` leaves of
# `_value_metadata`): once per structure and per value of those facts.
function _value_axes(plan::StructuralPlan, ex::Symbol, seen::Set{Symbol} = Set{Symbol}();
        data_axes::Bool = false, symbolic_data::Bool = false, throw_conflicts::Bool = false)
    walk() = _declared_dims(_value_metadata(plan, ex, seen; data_axes, symbolic_data,
        throw_conflicts))
    (symbolic_data || !_structural_enabled()) && return walk()
    if data_axes
        # The names a walk is already inside decide where it stops.
        within = isempty(seen) ? () : _sorted_names(seen)
        dims = _data_facts(walk, plan, (:bound_value_axes, ex, throw_conflicts, within))
        # Bindings share the recorded axes; a caller owns its result.
        return dims === nothing ? nothing : copy(dims::Vector{Any})
    end
    isempty(seen) || return walk()
    return _structural(walk, plan, (:value_axes, ex, throw_conflicts); columns = :none)
end

# The length of `eachindex(v)` / `axes(v, d)` as a read of the data that shape
# `v`, or `nothing` when they do not. The layout, the JAX module and the C++
# data entry all read a plate's size over a value this way.
function _value_extent_read(plan::StructuralPlan, iterator::Expr)
    shape = _value_axes(plan, iterator.args[2]; symbolic_data = true)
    shape === nothing && return nothing
    sizes = map(_array_axis_read, shape)
    length(iterator.args) == 2 && return foldl(_read_mul, sizes; init = 1)
    return iterator.args[3] <= length(sizes) ? sizes[iterator.args[3]] : 1
end

# A latent plate's axis in the form a declaration gives the same axis, or
# `nothing` when no authored range gives it: a plate over `eachindex(x)` has
# `x`'s own axis and one over `1:N` that of `z[1:N]`, so a broadcast of the two
# keeps it.
function _symbolic_plate_dim(plan::StructuralPlan, p::PlateParameter, seen::Set{Symbol},
        walked)
    r = p.range
    r isa UnitRange && return length(r)
    _plate_count_range(r) &&
        return r.args[2] === 1 ? r.args[3] : _read_length(_property_read(r))
    iterator = r isa Symbol ? Expr(:call, :eachindex, r) : r
    Meta.isexpr(iterator, :call) && _symbol_in(iterator.args[1], (:eachindex, :axes)) ||
        return nothing
    dims = _declared_dims(_value_metadata(plan, iterator.args[2], seen;
        data_axes = false, symbolic_data = true, walked))
    dims === nothing && return nothing
    length(iterator.args) == 3 && return get(dims, iterator.args[3], 1)
    return length(dims) == 1 ? only(dims) : foldl(_read_mul, map(_array_axis_read, dims); init = 1)
end

# The facts of the bound data that `_value_metadata` reads: a column's type
# and axes, and the sizes the data decide. A fact's reader runs again on
# later bindings, so it takes its plan as its argument. `within` holds the
# names the walk is inside, which a size's own walk stops at: a set the
# reader alone holds and nothing changes. Each fact has a key, so a walk
# that meets one column or parameter many times reads it once.
_column_metadata(plan::StructuralPlan, name::Symbol) =
    _data_fact(plan -> _column_value_info(plan.columns[name]), plan, (:column, name))

_column_value_info(v) = _OS.value_info(v)
# An absent observation represents an ordinary one-based array. Describe
# that array, since the stand-in's custom indexing hides the axes of a slice
# from OutputSignatures and changes which predictors can add terms by row.
function _column_value_info(v::_AbsentArray{T,N}) where {T<:Real,N}
    N == 0 && return _OS.value_info(v)
    # Where sizes are worked out, rows nothing has given are not one row. The
    # observation's name stands for it: two reads of one unknown length agree,
    # and a size written with it needs the observation (`_known_size_read`).
    dims = v.rows === :unknown ?
        (_OS.SymbolicAxis(v.name), Base.tail(size(v))...) : size(v)
    return _OS.array_info(T, dims...; container_type = AbstractArray{T,N})
end
# An absent number represents a number of its type. The stand-in's own type
# has no broadcast rule in OutputSignatures, so a definition broadcasting it
# (`m .* x`, `m = mean(y)`) had no axes, and its location another program.
_column_value_info(::_AbsentNumber{T}) where {T} = _OS.scalar_info(T)

# The type of the number an observed scalar declaration binds (an absent one:
# the type it stands for), or `nothing` when it binds none.
_observed_number_type(plan::StructuralPlan, name::Symbol) =
    _data_fact(plan, (:observed_number_type, name)) do plan
        v = get(plan.columns, _conditioned_input(name), nothing)
        v isa Number ? _value_type(v) : nothing
    end
_bound_array_dims(plan::StructuralPlan, p::ArrayParameter, within::Set{Symbol}) =
    _data_fact(plan, (:array_dims, p.name, within)) do plan
        Any[_unknown_extent(plan, d) ? d :
            p.family === :external ? _sampling_extent(plan, d, p.name) :
            _array_dim_size(plan, p, d; active = within) for d in p.dims]
    end
_bound_vector_size(plan::StructuralPlan, p::VectorParameter) =
    _data_fact(plan, (:vector_size, p.name)) do plan
        _unknown_extent(plan, p.extent_expr) && return p.extent_expr
        n = _resolve_vector_extent(p, plan, plan.columns, plan.responses).size
        n === nothing && p.family === :simplex_dirichlet ?
            _dirichlet_size(plan, p.args.arg1, p.label) : n
    end
_bound_plate_rows(plan::StructuralPlan, p::PlateParameter, within::Set{Symbol}) =
    _data_fact(plan -> _plate_rows(plan, p; active = within), plan,
        (:plate_rows, p.name, within))
_bound_scan_length(plan::StructuralPlan, s::ScanSpec) =
    _data_fact(plan -> _scan_length(plan, s), plan, (:scan_length, first(s.states)))
# `nothing` when the data do not establish the iterator's extent.
_bound_iterator_length(plan::StructuralPlan, iterator, within::Set{Symbol}) =
    _data_fact(plan, (:iterator_length, iterator, within)) do plan
        _value_iterator_length(plan, :plate, iterator, within; required = false)
    end

# How many indices a plate runs over: `eachindex(v)`, `axes(v, d)`, or a range
# whose endpoints are literal or read bound data.
function _bound_plate_indices_length(plan::StructuralPlan, indices, seen::Set{Symbol})
    Meta.isexpr(indices, :call) || return nothing
    f, args = indices.args[1], indices.args[2:end]
    (f === :eachindex && length(args) == 1 ||
        f === :axes && length(args) == 2 && args[2] isa Int) &&
        return _bound_iterator_length(plan, indices, copy(seen))
    range = _bound_range(plan, indices)
    return range === nothing ? nothing : length(range)
end

# A range whose endpoints are literal or read bound data, or `nothing`. An
# endpoint that reads no data, such as an integer parameter, is known only when
# the density runs.
function _bound_range(plan::StructuralPlan, ex)
    Meta.isexpr(ex, :call) && length(ex.args) in (3, 4) &&
        _base_callee(ex.args[1]) === :(:) || return nothing
    ends = ex.args[2:end]
    all(a -> a isa Int, ends) && return (:)(ends...)
    return _data_fact(plan, (:range, ex)) do plan
        all(n -> _holds_bound_value(plan, plan.columns, n) ||
            _is_data_only_assignment(plan, n), _value_symbols(ex)) || return nothing
        value = _bound_data_value(plan, ex, :plan, "range `$ex`")
        return value isa AbstractRange{<:Integer} ? value : nothing
    end
end

# `plate(indices) do i; i end`: the plate's indices, as its cells read them.
function _plate_index_column(ex)
    cell = ex.args[2]
    names = Meta.isexpr(cell.args[1], :tuple) ? cell.args[1].args : Any[cell.args[1]]
    body = Any[a for a in cell.args[2].args if !(a isa LineNumberNode)]
    return length(names) == 1 && length(body) == 1 && only(body) === only(names)
end

_metadata_axis(d::Int) = d >= 0 ? d : _OS.SymbolicAxis(d)
_metadata_axis(::Nothing) = nothing
_metadata_axis(d) = _OS.SymbolicAxis(d)
_declared_dim(ax::Base.OneTo) = length(ax)
_declared_dim(ax::_OS.SymbolicAxis) = ax.name
_declared_dim(ax) = nothing
# An OutputSignatures axis as an `array_info` dimension.
_array_info_dim(ax::Base.OneTo) = length(ax)
_array_info_dim(ax) = ax

function _declared_dims(info::_OS.ValueInfo)
    axs = _OS.value_axes(info)
    axs === nothing && return nothing
    dims = Any[_declared_dim(a) for a in axs]
    return any(isnothing, dims) ? nothing : dims
end

# A sampled value of these dims: a Float64 scalar or a Base array view
# (packed parameters are read through views).
_sampled_metadata(dims) = isempty(dims) ? _OS.scalar_info(Float64) :
    _OS.array_info(Float64, (_metadata_axis(d) for d in dims)...;
        container_type = AbstractArray{Float64,length(dims)})
# An integer parameter's runtime state: an `Int`, or an `Int` array of its
# declared dims, so reads it indexes (`mu[k]`, `mu[z]`) have known shapes.
_integer_metadata(dims) = isempty(dims) ? _OS.scalar_info(Int) :
    _OS.array_info(Int, (_metadata_axis(d) for d in dims)...;
        container_type = AbstractArray{Int,length(dims)})
_parameter_metadata(p, dims) =
    _integer_parameter(p) ? _integer_metadata(dims) : _sampled_metadata(dims)

# A call's result facts. A proved conflict has none; an unsupported call may
# still know some (a broadcast's axes).
function _metadata_result(r::_OS.CallInfo, ex, throw_conflicts::Bool)
    r.status === :incompatible || return r.value
    throw_conflicts && throw(DimensionMismatch("$(repr(ex)): $(r.reason)"))
    return _OS.ValueInfo()
end

_source_call_metadata(ex::Expr, args; kwargs = Pair{Symbol,_OS.ValueInfo}[]) =
    ReactiveKernels._call_metadata(_vocabulary_call(ex), _OS.ValueInfo[args...],
        @__MODULE__, (); kwargs)

# A dotted call's shape comes from its operands alone. Its keywords can change
# the type each call returns, so with keywords the function counts as one
# without a rule: the result's axes stay known, its element type does not.
_broadcast_call_metadata(ex::Expr, args) =
    _source_call_metadata(_broadcast_shape_call(ex), args)
_broadcast_shape_call(ex::Expr) = any(_is_keyword_argument, ex.args[2].args) ?
    Expr(:., GlobalRef(@__MODULE__, :_keyworded_call),
        Expr(:tuple, _broadcast_operands(ex)...)) : ex
function _keyworded_call end

# The value vocabulary's `logistic` is `_ppl_logistic` (`_value_math_rewrite`,
# `_eval_callee`), which the generated scope holds, not this module.
_vocabulary_call(ex::Expr) =
    ex.head in (:call, :.) && !isempty(ex.args) && ex.args[1] === :logistic ?
        Expr(ex.head, GlobalRef(PPLGeneratedModels, :_ppl_logistic), ex.args[2:end]...) :
        ex

# `_ppl_logistic` is the inverse logit LogExpFunctions' `logistic` computes,
# formulated for finite derivatives at any argument (`generator.jl`). That
# function's rules describe its calls, so `logistic.(a)` over a scalar is a
# proven scalar: a location summand `b .* logistic.(a)` is then a scalar
# offset, as `b .* exp.(a)` is.
ReactiveKernels._metadata_function(::typeof(PPLGeneratedModels._ppl_logistic)) =
    LogExpFunctions.logistic

_position_metadata(i) = i === :(:) ? _OS.known_info(Colon()) :
    i isa Int ? _OS.known_info(i) : _OS.scalar_info(Int)

# A literal range reads a vector of positions (`_is_range_position`). Its
# length is known when its endpoints are literal integers or the axis `ax`
# it reads has a known length (`2:end` of a 4-vector reads 3 positions).
function _range_metadata(i::Expr, ax)
    n = ax isa Base.OneTo ? length(_range_value(i, 1, length(ax))) :
        all(a -> a isa Int, i.args[2:end]) ? length(_range_value(i, 0, 0)) :
        nothing
    return _OS.array_info(Int, n)
end
# The linear axis of an array with axes `axs`, where their lengths are known.
function _linear_extent(axs)
    all(a -> a isa Base.OneTo, axs) || return nothing
    return Base.OneTo(prod(length, axs::Tuple; init = 1))
end

# The rank of the arrays a dotted cell's response holds per index, inferred
# from the law arguments the cell reads per index (`plan.cell_broadcasts`):
# a collected location, scale or shape parameter, a cell local included
# (the surface collects it into a private plate). Each argument's native
# plate is inferred from the types at its input ports, so this also works
# when the iterator is empty, and a gather and a reduction of the same
# gather yield different ranks without executing a sampled value. The cell
# broadcasts over all of them, so its entries take the largest rank any is
# proven to have; `nothing` when none is proven to hold arrays.
function _computed_cell_rank(plan::StructuralPlan, r::LikelihoodSpec)
    _is_simplex_family(r.family) && return nothing  # probability vectors are whole law arguments
    return _computed_cell_rank(plan, r.response, _whole_cell_arguments(r))
end

# A caller-owned law's dotted cell (`y[i] .~ LogDensity.(f, loc[i], s)`)
# broadcasts its law over every argument it reads per index, as a family's
# cell does.
function _computed_cell_rank(plan::StructuralPlan, response::Symbol,
        whole::Set{Symbol} = Set{Symbol}())
    reads = get(plan.cell_broadcasts, response, nothing)
    reads === nothing && return nothing
    rank = nothing
    for name in reads
        (name === response || name in whole) && continue
        n = _cell_argument_rank(plan, name)
        n === nothing || (rank = max(something(rank, n), n))
    end
    return rank
end

# Per-index values a cell's law reads whole, not entry by entry: an ordinal
# response's thresholds and a mixture's weights.
function _whole_cell_arguments(r::LikelihoodSpec)
    whole = Set{Symbol}()
    r.thresholds === nothing || push!(whole, _threshold_name(r.thresholds))
    w = r.mixture_weights
    w isa Symbol && push!(whole, w)
    (w isa MixtureWeightRows || w isa MixtureWeightValue) && push!(whole, w.name)
    return whole
end

# The plate that computes a per-index law argument: its definition, or the
# one value the predictor a location became adds up: the offset column a
# cell local's private plate is kept as, a composed plate, or the named
# definition an identity location reads.
function _cell_argument_plate(plan::StructuralPlan, name::Symbol, seen = Set{Symbol}())
    name in seen && return nothing
    push!(seen, name)
    d = _find_definition(plan, name)
    d === nothing || return _is_plate_column_expr(d.expr) ? d.expr : nothing
    i = findfirst(p -> p.name === name, plan.predictors)
    i === nothing && return nothing
    pred = plan.predictors[i]
    length(pred.terms) == 1 || return nothing
    term = only(pred.terms)
    term.kind === OffsetTerm && length(term.columns) == 1 &&
        return _cell_argument_plate(plan, only(term.columns), seen)
    term.kind === ComposedTerm || return nothing
    tree = term.options.tree
    tree isa Symbol && return _cell_argument_plate(plan, tree, seen)
    return _is_plate_column_expr(tree) ? tree : nothing
end

# The array rank of each value a per-index argument's plate collects, or
# `nothing` when it is not proven to collect arrays.
function _cell_argument_rank(plan::StructuralPlan, name::Symbol)
    ex = _cell_argument_plate(plan, name)
    ex === nothing && return nothing
    T = _inferred_plate_type(plan, ex, name, Set{Symbol}([name]))
    T !== Union{} && T <: AbstractVector || return nothing
    return _array_type_rank(eltype(T))
end

# For a nested-plate broadcast response left absent on a fresh lowering, infer
# the nested cell array type from its per-index argument plate when it collects
# nested arrays (e.g. `Vector{Vector{Vector{Float64}}}` -> `Vector{Vector{Float64}}`).
function _computed_nested_cell_type(plan::StructuralPlan, r::LikelihoodSpec)
    _is_simplex_family(r.family) && return nothing
    reads = get(plan.cell_broadcasts, r.response, nothing)
    reads === nothing && return nothing
    whole = _whole_cell_arguments(r)
    for name in reads
        (name === r.response || name in whole) && continue
        ex = _cell_argument_plate(plan, name)
        ex === nothing && continue
        T = _inferred_plate_type(plan, ex, name, Set{Symbol}([name]))
        T !== Union{} && T <: AbstractVector && eltype(T) <: AbstractArray &&
            eltype(eltype(T)) <: AbstractArray && return eltype(T)
    end
    return nothing
end

# The type Julia infers for the column a native plate collects, from the
# types at its input ports.
function _inferred_plate_type(plan::StructuralPlan, ex, name::Symbol, seen::Set{Symbol})
    names = sort!(collect(_plate_column_reads(ex)))
    types = Any[_plate_input_type(plan, n, name, seen) for n in names]
    spec, captured = _plate_column_kernel(ex, names)
    append!(types, Any[typeof(f) for f in captured])
    p = ReactiveKernels.plan(spec)
    inferred = ReactiveKernels._cell_value_types(p; argument_types = types)
    return inferred[ReactiveKernels.canon_id(p.graph, only(p.want).id)]
end

# One input's type. A plate column the binding has no type for (a cell's
# shared plate, whose column holds one tuple of values per index that each
# value projects) is inferred from its own plate.
function _plate_input_type(plan::StructuralPlan, n::Symbol, name::Symbol, seen::Set{Symbol})
    T = _OS.type_bound(_value_metadata(plan, n, Set([name]);
        data_axes = false, symbolic_data = true))
    (isconcretetype(T) || n in seen) && return T
    d = _find_definition(plan, n)
    (d !== nothing && _is_plate_column_expr(d.expr)) || return T
    push!(seen, n)
    S = _inferred_plate_type(plan, d.expr, n, seen)
    return S !== Union{} && isconcretetype(S) ? S : T
end

_array_type_rank(T) = T !== Union{} && T <: AbstractArray ?
    ReactiveKernels._cell_static_ndims(T) : nothing

# Shape reads for a portable data preparation program: the binding supplies
# rank and element type, while every axis length remains a read of its input.
_symbolic_data_metadata(value, name) = _OS.ValueInfo(; type_bound = typeof(value), axes = ())
_symbolic_data_metadata(value::Number, name) = _OS.scalar_info(typeof(value))
_symbolic_data_metadata(value::AbstractArray, name) = _OS.array_info(eltype(value),
    (_OS.SymbolicAxis(:(axes($name, $d))) for d in 1:ndims(value))...;
    container_type = typeof(value))

_is_dotted_operator_call(ex) = Meta.isexpr(ex, :call) && !isempty(ex.args) &&
    ex.args[1] isa Symbol && ex.args[1] !== :. && startswith(String(ex.args[1]), ".")

function _value_metadata(plan::StructuralPlan, ex, seen::Set{Symbol};
        data_axes::Bool, symbolic_data::Bool = false, throw_conflicts::Bool = false,
        walked = _walked_definitions())
    # As with _canonical_expr, infer recursive expression analysis on its own.
    return Base.inferencebarrier(_value_metadata)(
        plan, ex, seen, data_axes, symbolic_data, throw_conflicts, walked)::_OS.ValueInfo
end

# The definitions one walk has walked: the metadata of each, by name and the
# walk's settings. A location that reads one definition through each of its
# terms (`b[g, 1] .+ b[g, 2] .* x1 .+ …`) walks it once, and so does a chain
# whose every step reads the one before twice, which has `2^n` read paths.
#
# A walk stops at a name it is already inside (`stops` counts how often), so
# metadata that met such a stop holds only from inside the same names, which
# it is kept with. Any other definition leads back to none of them, and its
# metadata holds wherever it is read (`nothing`). A declared size is data
# alone, so reading one leads back to no definition of the walk either.
mutable struct _WalkedDefinitions
    const definitions::Dict{Tuple{Symbol,Bool,Bool,Bool},
        Vector{Tuple{Union{Nothing,Set{Symbol}},_OS.ValueInfo}}}
    stops::Int
end
_WalkedDefinitions() = _WalkedDefinitions(
    Dict{Tuple{Symbol,Bool,Bool,Bool},
        Vector{Tuple{Union{Nothing,Set{Symbol}},_OS.ValueInfo}}}(), 0)

# One table for everything a recorded analysis walks, else one per walk.
function _walked_definitions()
    scratch = _data_facts_scratch()
    return scratch === nothing ? _WalkedDefinitions() :
        get!(_WalkedDefinitions, scratch, _untyped(:walked_definitions))::_WalkedDefinitions
end

function _walked_definition(walked::_WalkedDefinitions, key, seen::Set{Symbol})
    for (inside, info) in get(walked.definitions, key, ())
        inside === nothing && return info
        inside == seen || continue
        walked.stops += 1
        return info
    end
    return nothing
end

# Every read of bound data below (a column's value, `n_obs`, a size the data
# decide) is a `_data_fact`, so `_value_axes` keeps a name's axes with the
# facts they follow from.
function _value_metadata(plan::StructuralPlan, ex, seen::Set{Symbol},
        data_axes::Bool, symbolic_data::Bool, throw_conflicts::Bool,
        walked::_WalkedDefinitions)
    ex isa Number && return _OS.known_info(ex)
    if _is_bound_value_call(ex)
        # A caller's value: bound data supplies its type and shape.
        input = ex.args[2]
        symbolic_data && input isa Symbol && haskey(plan.columns, input) &&
            return _symbolic_data_metadata(plan.columns[input], input)
        data_axes && input isa Symbol && haskey(plan.columns, input) &&
            return _column_metadata(plan, input)
        return _is_bound_array_value_call(ex) ? _OS.ValueInfo() :
            _OS.ValueInfo(; axes = ())
    end
    if ex isa Symbol
        if ex in seen
            walked.stops += 1
            return _OS.ValueInfo()
        end
        symbolic_data && _has_column(plan, ex) &&
            return _symbolic_data_metadata(plan.columns[ex], ex)
        data_axes && _has_column(plan, ex) &&
            return _column_metadata(plan, ex)
        if _is_array_param(plan, ex)
            p = _array_param(plan, ex)
            (data_axes && _data_fact(isbound, plan, (:isbound,))) ||
                return _parameter_metadata(p, p.dims)
            return _parameter_metadata(p, _bound_array_dims(plan, p, push!(copy(seen), ex)))
        end
        i = findfirst(v -> v.name === ex, plan.vector_parameters)
        if i !== nothing
            p = plan.vector_parameters[i]
            return _sampled_metadata(Any[data_axes ? _bound_vector_size(plan, p) : p.size])
        end
        if data_axes
            i = findfirst(p -> p.name === ex, plan.plate_parameters)
            if i !== nothing
                n = _bound_plate_rows(plan, plan.plate_parameters[i], push!(copy(seen), ex))
                return _parameter_metadata(plan.plate_parameters[i], Any[n])
            end
            i = findfirst(s -> ex in s.states, plan.scans)
            if i !== nothing
                s = plan.scans[i]
                # A trajectory owns its authored bound, not the row count
                # of a response that happens to consume another value.
                (s.hi isa Int || haskey(plan.columns, s.hi)) ||
                    return _OS.ValueInfo()
                return _sampled_metadata(Any[_bound_scan_length(plan, s)])
            end
        elseif symbolic_data
            i = findfirst(p -> p.name === ex, plan.plate_parameters)
            if i !== nothing
                p = plan.plate_parameters[i]
                dim = _symbolic_plate_dim(plan, p, push!(copy(seen), ex), walked)
                return dim === nothing ? _OS.ValueInfo() : _parameter_metadata(p, Any[dim])
            end
            i = findfirst(s -> ex in s.states, plan.scans)
            if i !== nothing
                s = plan.scans[i]
                dim = s.hi isa Int ? _bound_scan_length(plan, s) :
                    get(plan.columns, s.hi, nothing) isa Integer ? s.hi : nothing
                return dim === nothing ? _OS.ValueInfo() : _sampled_metadata(Any[dim])
            end
        end
        i = findfirst(p -> p.name === ex, plan.parameters)
        if i !== nothing
            # An observed scalar is the caller's number as bound
            # (`_conditioned_value_statements`): `k = 2` reads `centers[k]`
            # as one entry.
            T = data_axes && _symbol_in(ex, plan.conditioned) ?
                _observed_number_type(plan, ex) : nothing
            T === nothing || return _OS.scalar_info(T)
            return _parameter_metadata(plan.parameters[i], Any[])
        end
        d = _find_definition(plan, ex; derived = data_axes || symbolic_data)
        d === nothing && return _OS.ValueInfo()
        key = (ex, data_axes, symbolic_data, throw_conflicts)
        known = _walked_definition(walked, key, seen)
        known === nothing || return known
        stops = walked.stops
        push!(seen, ex)
        r = _value_metadata(plan, d.expr, seen; data_axes, symbolic_data,
            throw_conflicts, walked)
        delete!(seen, ex)
        inside = walked.stops == stops ? nothing : copy(seen)
        push!(get!(() -> Tuple{Union{Nothing,Set{Symbol}},_OS.ValueInfo}[],
            walked.definitions, key), (inside, r))
        return r
    end
    ex isa Expr || return _OS.ValueInfo()
    levelaxis = _level_plate_axis(ex)
    levelaxis === nothing || return _sampled_metadata(Any[:(levels($levelaxis))])
    # A retained cell contributes one value per selected index, regardless
    # of what its body computes. Resolve only its iterator's bound extent;
    # neither the cell nor a sampled value is evaluated for shape discovery.
    if data_axes && !symbolic_data
        indices = _selected_plate_indices(ex)
        n = indices === nothing ? nothing :
            _bound_plate_indices_length(plan, _authored_spelling(indices), seen)
        # The column of the indices themselves holds integers: what a cell
        # computes from its index broadcasts over numbers.
        n === nothing || return _plate_index_column(ex) ? _integer_metadata(Any[n]) :
            _OS.ValueInfo(; type_bound = AbstractVector, axes = (Base.OneTo(n),))
    end
    # Metadata of a broadcast is unknown for an operand of a range type, and
    # known for an integer vector of the range's length.
    if data_axes && !symbolic_data
        range = _bound_range(plan, ex)
        range === nothing || return _integer_metadata(Any[length(range)])
    end
    meta(a) = _value_metadata(plan, a, seen; data_axes, symbolic_data, throw_conflicts, walked)
    # A row declaration keeps the plate's authored label axis. Its assembly
    # receives the declared width explicitly; no cell is run to discover it.
    # These are model declaration axes, just like `_level_plate_axis` above.
    if Meta.isexpr(ex, :call, 4) && ex.args[1] == GlobalRef(ReactiveKernels, :_stack_rows)
        rows = _declared_dims(meta(ex.args[2]))
        rows === nothing && return _OS.ValueInfo()
        width = ex.args[3]
        if Meta.isexpr(width, :call, 2) && width.args[1] == GlobalRef(Base, :length)
            axis = width.args[2]
            if Meta.isexpr(axis, :call, 3) && axis.args[1] === :(:) && axis.args[2] == 1
                width = axis.args[3]
            end
        end
        return _sampled_metadata(Any[first(rows), width])
    end
    anchor = _matrix_intercept_anchor(ex)
    if anchor !== nothing
        a = _declared_dims(meta(anchor))
        a === nothing && return _OS.ValueInfo()
        all(d -> d isa Int, a) && return _sampled_metadata(Any[prod(a; init = 1)])
        length(a) == 1 && return _sampled_metadata(a)
        return _OS.ValueInfo()
    end
    Meta.isexpr(ex, :tuple) && all(a -> a isa Int, ex.args) &&
        return _OS.known_info(Tuple(ex.args))
    # A vector literal keeps its outer axis even when its entries are live
    # scalars. Matrix products contract that axis rather than broadcasting
    # the matrix's columns into the observation domain.
    entries = ex.head === :vect ? ex.args :
        Meta.isexpr(ex, :call) && !isempty(ex.args) &&
            ex.args[1] === GlobalRef(Base, :vect) &&
            !any(a -> Meta.isexpr(a, :...), ex.args[2:end]) ? ex.args[2:end] :
        nothing
    entries === nothing ||
        return _vector_literal_metadata(ex, map(meta, entries), throw_conflicts)
    head = ex.head
    head === Symbol("'") && return _metadata_result(
        _OS.infer_call(adjoint, _OS.ValueInfo[meta(ex.args[1])]), ex, throw_conflicts)
    if head === :.
        _is_dotted_call(ex) || return _OS.ValueInfo()
        args = _OS.ValueInfo[meta(a) for a in _broadcast_operands(ex)]
        return _declared_broadcast(_broadcast_call_metadata(ex, args), args, ex,
            throw_conflicts; runtime_axes = symbolic_data)
    end
    head === :ref && return _ref_metadata(plan, ex, meta, throw_conflicts)
    head === :call && !isempty(ex.args) || return _OS.ValueInfo()
    args = _OS.ValueInfo[]
    kwargs = Pair{Symbol,_OS.ValueInfo}[]
    for a in ex.args[2:end], kw in (Meta.isexpr(a, :parameters) ? a.args : (a,))
        if Meta.isexpr(kw, :kw, 2) && kw.args[1] isa Symbol
            push!(kwargs, kw.args[1] => meta(kw.args[2]))
        elseif kw isa Symbol && a !== kw
            push!(kwargs, kw => meta(kw))  # `f(x; dims)` reads `dims`
        else
            push!(args, meta(kw))
        end
    end
    r = _source_call_metadata(ex, args; kwargs)
    return _is_dotted_operator_call(ex) ?
        _declared_broadcast(r, args, ex, throw_conflicts; runtime_axes = symbolic_data) :
        _metadata_result(r, ex, throw_conflicts)
end

# A vector literal of scalars is the vcat of its entries; entries that are
# arrays make a vector of arrays, with only its outer axis known.
function _vector_literal_metadata(ex, entries, throw_conflicts::Bool)
    all(e -> _OS.value_rank(e) == 0, entries) && return _metadata_result(
        _OS.infer_call(vcat, _OS.ValueInfo[entries...]), ex, throw_conflicts)
    return _OS.ValueInfo(; type_bound = AbstractVector,
        axes = (Base.OneTo(length(entries)),))
end

# `A[...]` reads positions (literal, or a bound number's) or `:` (one per
# axis), or gathers per observation (`a[g]`, `A[g, :]`, `A[:, g]`): the bound
# index column holds one position per row, whatever its values (a level
# gather reads labels), and a single index is linear. Any other index is a value
# whose own shape decides what it reads: lowering folds a number's definition
# into the expression reading it, so an entry at a computed position arrives
# here as `x[k[3]]` or `x[length(x) - 1]`. Two index columns (`A[g, g]`) are no
# supported read, so they have no shape.
function _ref_metadata(plan::StructuralPlan, ex::Expr, meta, throw_conflicts::Bool)
    base = meta(ex.args[1])
    idx = ex.args[2:end]
    if all(i -> _is_slice_index(plan, i), idx) || _array_index_kind(plan, ex) !== :gather
        axs = _OS.value_axes(base)
        position(k, i) = !_is_slice_index(plan, i) ||
                i isa Symbol && _is_integer_position(plan, i) ? meta(i) :
            _is_range_position(i) ? _range_metadata(i, axs === nothing ? nothing :
                length(idx) == 1 ? _linear_extent(axs) : get(axs, k, nothing)) :
            _position_metadata(i)
        indices = _OS.ValueInfo[position(k, i) for (k, i) in enumerate(idx)]
        (any(_may_be_mask, indices) || count(i -> _is_row_index(plan, i), idx) > 1) &&
            return _OS.ValueInfo()
        return _index_metadata(base, indices, ex, throw_conflicts)
    end
    k = _gather_index_axis(plan, ex)
    index = meta(idx[k])
    _is_mask(index) && return _OS.ValueInfo()
    rows = _OS.value_axes(index)
    # A data-only definition gathers by one label or position per entry
    # (`sg = s[indexin(levels(g), g)]` in `tau[sg, 1]`): the gathered axis is
    # the definition's own axis, as in Julia, even where the structure does
    # not know its extent, which only the bound data decide.
    rows === nothing && idx[k] isa Symbol && _is_data_only_assignment(plan, idx[k]) &&
        (rows = (_OS.SymbolicAxis(:(axes($(idx[k]), 1))),))
    rows === nothing && return _OS.ValueInfo()
    # A definition that binding evaluates to one number (`k[f(4)]`) reads one
    # position, as in Julia.
    positions = isempty(rows) ? index :
        _OS.array_info(Int, map(_array_info_dim, rows)...)
    return _index_metadata(base,
        _OS.ValueInfo[i == k ? positions : _position_metadata(idx[i]) for i in eachindex(idx)],
        ex, throw_conflicts)
end

# A mask (`y[y .> 1]`) selects the entries where it is `true`: its own length is
# not the selection's, which only its values decide. An array whose element type
# is not known may be one.
_is_mask(index::_OS.ValueInfo) = _OS.type_bound(index) <: AbstractArray{Bool}
function _may_be_mask(index::_OS.ValueInfo)
    _is_mask(index) && return true
    axs = _OS.value_axes(index)
    return axs !== nothing && !isempty(axs) && Bool <: _OS.element_type(index)
end

# `base[indices...]`. One index into an array of any rank is Julia's linear
# index: one position reads one element (`Z[end]` of a matrix is a scalar).
# Where the shape of `base` is unknown, several indices still give the result's
# axes, as in Julia: `X[g, :]` and `X[g, 1]` have one row per entry of `g`, and
# `:` reads a whole axis of `base`. A location `P[:, 1]` of `P = X[g, :]` is
# then known to hold one entry per row, whatever call computes `X`. An index
# of single positions reads an element, whose shape only `base` knows. One index
# may also read a tuple or a dictionary, so it says nothing about the result.
function _index_metadata(base::_OS.ValueInfo, indices::Vector{_OS.ValueInfo}, ex,
        throw_conflicts::Bool)
    axs = _OS.value_axes(base)
    axs === nothing || length(indices) in (1, length(axs)) || return _OS.ValueInfo()
    r = _OS.infer_call(getindex, _OS.ValueInfo[base, indices...])
    length(indices) > 1 && r.status === :unknown && _OS.value_axes(r.value) === nothing ||
        return _metadata_result(r, ex, throw_conflicts)
    out = Any[]
    for (k, i) in enumerate(indices)
        if _OS.type_bound(i) === Colon
            push!(out, axs !== nothing && length(axs) == length(indices) ? axs[k] : nothing)
        else
            read = _OS.value_axes(i)
            read === nothing && return _OS.ValueInfo()
            append!(out, read)
        end
    end
    return isempty(out) ? _OS.ValueInfo() : _OS.ValueInfo(; axes = Tuple(out))
end

# PPL reads each declared dimension as an axis of its own, never a singleton
# that a broadcast stretches. Where an operand carries one, the result keeps
# it — a level axis first, so a level gather on the result stays possible —
# even where lengths alone cannot prove which named (or literal) axis the
# broadcast has.
function _declared_broadcast(r::_OS.CallInfo, args, ex, throw_conflicts::Bool;
        runtime_axes::Bool = false)
    if runtime_axes
        axs = Union{Nothing,Tuple}[_OS.value_axes(a) for a in args]
        any(isnothing, axs) && return _OS.ValueInfo()
        for i in 1:_untyped(maximum)(length, axs; init = 0)
            dimensions = [a[i] for a in axs if i <= length(a) && a[i] != Base.OneTo(1)]
            # Distinct runtime axes may stretch a singleton or disagree.
            # The declaration fallback below cannot choose one as their size.
            any(a -> a isa _OS.SymbolicAxis, dimensions) &&
                length(unique(_declared_dim.(dimensions))) > 1 && return _OS.ValueInfo()
        end
    end
    result = _metadata_result(r, ex, throw_conflicts)
    rax = _OS.value_axes(result)
    rax === nothing && return result
    out = collect(Any, rax)
    for i in eachindex(out)
        named = _OS.SymbolicAxis[]
        for a in args
            axs = _OS.value_axes(a)
            axs !== nothing && i <= length(axs) && axs[i] isa _OS.SymbolicAxis &&
                push!(named, axs[i])
        end
        isempty(named) && continue
        j = findfirst(a -> _is_levels_dim(a.name), named)
        (j === nothing && out[i] !== nothing) && continue
        out[i] = named[j === nothing ? 1 : j]
    end
    out == collect(Any, rax) && return result
    r.status === :supported && return _OS.array_info(_OS.element_type(result),
        (_array_info_dim(a) for a in out)...; container_type = _OS.type_bound(result))
    return _OS.ValueInfo(; type_bound = _OS.type_bound(result),
        element_type = _OS.element_type(result), axes = Tuple(out))
end

# The axes a per-observation read `A[g, ...]` gathers along: a declared
# array's own, an array-valued definition's inferred ones (`nothing` when
# `A` is neither, or its axes are not known).
function _gather_axes(plan::StructuralPlan, base)
    base isa Symbol || return nothing
    _is_array_param(plan, base) && return Any[_array_param(plan, base).dims...]
    _is_array_assignment(plan, base) && return _value_axes(plan, base)
    return nothing
end

# Level lookup applies only to a read with one index per known axis.
# A single index on a matrix is linear, and an opaque call's result has
# no declared axis metadata: both use ordinary Julia positions.
function _gather_axis(plan::StructuralPlan, ex::Expr)
    axs = _gather_axes(plan, ex.args[1])
    return axs !== nothing && !isempty(axs) &&
        length(ex.args) - 1 == length(axs) ?
            axs[_gather_index_axis(plan, ex)] : nothing
end

# A per-observation gather over either axis of a declared array or an
# array-valued definition.
_is_gather_ref(plan::StructuralPlan, ex) =
    ex isa Expr && ex.head === :ref && ex.args[1] isa Symbol &&
    (_is_array_param(plan, ex.args[1]) ||
        _is_array_assignment(plan, ex.args[1])) &&
    _array_index_kind(plan, ex) === :gather

# `end` / `begin` in an index, alone or in integer arithmetic (`end - 1`),
# is one literal position of the indexed array, as in Julia. The parser
# produces these symbols only inside an index, so they are never names.
# RK lowers them to `lastindex` / `firstindex` of the array they index.
_is_endpoint(i) = i === :end || i === :begin

const _ENDPOINT_OPS = (:+, :-, :*, :÷)

function _is_endpoint_position(i)
    _is_endpoint(i) && return true
    Meta.isexpr(i, :call) && length(i.args) >= 2 &&
        _symbol_in(i.args[1], _ENDPOINT_OPS) || return false
    args = i.args[2:end]
    return all(a -> a isa Int || _is_endpoint_position(a), args) &&
        any(_is_endpoint_position, args)
end

# An index written as integer arithmetic of literals (`cs[4 + 1]`, or the
# `cs[S + 1]` a submodel call with a literal `S` gives) is the position it
# evaluates to, as in Julia, and folds the same way inside endpoint
# arithmetic (`z[end - (1 + 1)]` is `z[end - 2]`). Lowering folds every index
# before reading it (`_fold_literal_positions`), so each reader sees the
# literal.
_is_literal_arithmetic(i) = i isa Int || Meta.isexpr(i, :call) &&
    length(i.args) >= 2 && _symbol_in(i.args[1], _ENDPOINT_OPS) &&
    all(_is_literal_arithmetic, i.args[2:end])

function _fold_index(i)
    i isa Expr || return i
    _is_literal_arithmetic(i) && return _endpoint_value(i, 0, 0)
    return Expr(i.head, Any[_fold_index(a) for a in i.args]...)
end

function _fold_literal_positions(ex)
    ex isa Expr || return ex
    ex.head === :quote && return ex
    args = Any[_fold_literal_positions(a) for a in ex.args]
    if ex.head === :ref
        for k in 2:length(args)
            args[k] = _fold_index(args[k])
        end
    end
    return Expr(ex.head, args...)
end

# The position an endpoint index denotes on an axis `first:last`.
_endpoint_value(i::Int, first::Int, last::Int) = i
_endpoint_value(i::Symbol, first::Int, last::Int) =
    i === :end ? last : i === :begin ? first :
    throw(ArgumentError("not an index endpoint: $i"))
_endpoint_value(i::Expr, first::Int, last::Int) =
    getfield(Base, i.args[1])(
        (_endpoint_value(a, first, last) for a in i.args[2:end])...)

# A literal position of one element.
_is_scalar_position(i) = (i isa Int && i >= 1) || _is_endpoint_position(i)

# A literal position or a whole axis.
_is_position(i) = _is_scalar_position(i) || i === :(:)

# A literal range of positions (`2:3`, `2:end`, `1:2:5`) reads those
# positions of its axis, as in Julia: a slice, like `:`. Its endpoints are
# literal integers or endpoint arithmetic (`end - 1`) and its step a literal
# integer. A `:` spelled through a module binding of `Base.:(:)` (BRM's
# `Colon_(2, 3)`) reads the same. Binding checks it against the axis it
# reads (`_range_position_check`), as it checks a literal position.
function _is_range_position(i)
    Meta.isexpr(i, :call) && 3 <= length(i.args) <= 4 || return false
    fn = i.args[1]
    fn === :(:) || (fn isa GlobalRef && isdefined(fn.mod, fn.name) &&
        getfield(fn.mod, fn.name) === Base.:(:)) || return false
    endpoint(a) = a isa Int || _is_endpoint_position(a)
    endpoint(i.args[2]) && endpoint(i.args[end]) || return false
    return length(i.args) == 3 || (i.args[3] isa Int && i.args[3] != 0)
end

# The positions a literal range reads on an axis `first:last`.
_range_value(i::Expr, first::Int, last::Int) =
    (:)((_endpoint_value(a, first, last) for a in i.args[2:end])...)

# Binding checks a literal range as Julia indexing would: every position
# it reads lies inside the axis `1:last`.
function _range_position_check(label, ex, i, last::Int)
    _is_range_position(i) || return true
    r = _range_value(i, 1, last)
    isempty(r) || (1 <= minimum(r) && maximum(r) <= last) ||
        _fail(label, "`$(repr(ex))` is out of bounds: $(repr(i)) reads " *
            "positions $(repr(r)), outside 1:$last")
    return true
end

# One literal range read of a value: `z[4:10]`.
_is_range_read(ex) = Meta.isexpr(ex, :ref, 2) && _is_range_position(ex.args[2])

# A literal range of a bound array reads positions the array has. An absent
# observation has none to check.
function _check_data_range_ref(ex::Expr, plan::StructuralPlan, label)
    _is_range_read(ex) && ex.args[1] isa Symbol || return nothing
    col = get(plan.columns, ex.args[1], nothing)
    col isa AbstractArray && !(col isa _Absent) &&
        _range_position_check(label, ex, ex.args[2], length(col))
    return nothing
end

# A per-observation index: a column name (data or derived), including a
# definition computed from data only (`i = positions(g)`), which binding
# evaluates into a column, or an integer-array column/gather (`z`, `z[g]`,
# `zg = z[g]`). A bound number is a position instead.
_is_row_index(plan::StructuralPlan, i) =
    _is_integer_column(plan, i) ||
    (i isa Symbol && i !== :(:) && !_is_endpoint(i) &&
     _structural(plan, (:is_row_index, i); columns = :none) do
         !_is_array_param(plan, i) && !_is_value_position(plan, i) &&
             (!(i in _union_name_set(plan)) || _is_data_only_assignment(plan, i))
     end)
# An integer parameter is a runtime position, as in Julia: a scalar one reads
# one entry (`mu[k]`), an integer array or a gather of one reads one entry per
# observation (`mu[z]`, `mu[z[g]]`, `zg = z[g]; mu[zg]`). Its values are state,
# not data, so Julia checks their bounds when the program runs; binding checks
# only that the indexed axis is positional.
_integer_index_parameter(plan::StructuralPlan, i) = i isa Symbol &&
    any(p -> p.name === i, _integer_parameters(plan))
function _is_integer_position(plan::StructuralPlan, i)
    # A shift of a runtime position (`k + 1`) still reads one entry.
    # Keep it separate from positions evaluated by `_position_value` at bind.
    if Meta.isexpr(i, :call) && _symbol_in(i.args[1], (:+, :-))
        # A shift can be zero or negative even on a one-based axis.
        return all(a -> a isa Int || _is_one_position(plan, a) ||
            _is_integer_position(plan, a), i.args[2:end])
    end
    return _integer_index_parameter(plan, i) && !_is_array_param(plan, i) ||
        _is_observed_scalar(plan, i)
end
# A scalar declaration the caller observes (`k ~ Categorical(w)` conditioned
# on `k = 2`) binds one number, which reads one position as a bound number
# does; binding checks that it is an integer (`_observed_integer_index`).
_is_observed_scalar(plan::StructuralPlan, i) = i isa Symbol &&
    _symbol_in(i, plan.conditioned) && any(p -> p.name === i, plan.parameters)
function _integer_column_definition(plan::StructuralPlan, i::Symbol)
    for d in plan.derived
        d.name === i && return d.expr
    end
    for a in plan.assignments
        a.name === i && return a.expr
    end
    return nothing
end
function _is_integer_column(plan::StructuralPlan, i, seen::Set{Symbol} = Set{Symbol}())
    if i isa Symbol
        (_integer_index_parameter(plan, i) &&
            (_is_array_param(plan, i) || any(p -> p.name === i, plan.plate_parameters))) &&
            return true
        i in seen && return false
        defn = _integer_column_definition(plan, i)
        defn === nothing && return false
        return _is_integer_column(plan, defn, push!(copy(seen), i))
    elseif Meta.isexpr(i, :ref) && length(i.args) >= 2 && i.args[1] isa Symbol
        _is_integer_column(plan, i.args[1], seen) || return false
        kind = _array_index_kind(plan, i)
        return kind === :gather || kind === :slice
    end
    return false
end
_is_data_only_assignment(plan::StructuralPlan, i::Symbol) =
    any(a -> a.name === i, plan.assignments) &&
    _reads_data_only(plan, i, _all_name_set(plan), Set{Symbol}())
# In a model-level definition, a gather by a data or integer-column index is
# ordinary Julia indexing with a model-level result, so naming the definition
# never changes its legality.
_model_level_gather(plan::StructuralPlan, g) =
    _is_integer_column(plan, g) ||
    (g isa Symbol && _reads_data_only(plan, g, _all_name_set(plan), Set{Symbol}()))

# A number bound to a data name is one position, as in Julia: called with
# `T = 3`, `h[T]` and `z[T]` read one element, never one per observation.
# Lowering defines such a name as `T = _bound_value(_rkppl_value_T)`
# (`_scalar_value_definitions`). Integer arithmetic of bound numbers,
# literals and endpoints is the position it evaluates to (`h[T - 1]`,
# `z[end - T]`), and so is a definition of one (`k = T - 1`; `z[k]`), so
# naming a position never changes what it reads. Binding checks the value
# (`_value_position_check`), as it checks a literal position.
_is_value_position(plan::StructuralPlan, i) =
    !_is_scalar_position(i) && (i isa Symbol || Meta.isexpr(i, :call)) &&
    _structural(plan, (:is_value_position, i); columns = :none) do
        _is_position_term(plan, i, Dict{Symbol,Bool}())
    end

_is_position_term(plan::StructuralPlan, i, known::Dict{Symbol,Bool}) =
    _is_position_term(i, known) do name
        Any[a.expr for a in plan.assignments if a.name === name]
    end
# `definitions(name)`: the expressions that define `name`, none for a name
# that is no definition.
function _is_position_term(definitions::Function, i, known::Dict{Symbol,Bool})
    (i isa Int || _is_endpoint(i)) && return true
    _is_bound_value_call(i) && return !_is_bound_array_value_call(i)
    if i isa Symbol
        return _definition_answer!(known, i) do
            defs = definitions(i)
            !isempty(defs) && all(defs) do ex
                (ex isa Int || Meta.isexpr(ex, :call)) &&
                    _is_position_term(definitions, ex, known)
            end
        end
    end
    operands = _stepped_range_operands(i)
    operands === nothing ||
        return all(a -> _is_position_term(definitions, a, known), operands)
    return Meta.isexpr(i, :call) && length(i.args) >= 2 &&
        _symbol_in(i.args[1], _ENDPOINT_OPS) &&
        all(a -> _is_position_term(definitions, a, known), i.args[2:end])
end

# The head of a range `a:b` or `a:s:b`, as written or resolved to its binding.
_is_colon_head(f) = f === :(:) || (f isa GlobalRef &&
    getfield(f.mod, f.name) === getfield(Base, :(:)))

# Lowering writes an index `e` into a `@plate` output over a stepped range as
# `_ppl_range_position(lo:s:hi, e)`, and that range's last index as
# `last(lo:s:hi)`. Each is one position when the numbers it reads are: the
# range's three, then `e`. `nothing` for any other expression.
function _stepped_range_operands(i)
    Meta.isexpr(i, :call) && length(i.args) >= 2 || return nothing
    i.args[1] === GlobalRef(@__MODULE__, :_ppl_range_position) && length(i.args) == 3 ||
        i.args[1] === GlobalRef(Base, :last) && length(i.args) == 2 || return nothing
    range = i.args[2]
    Meta.isexpr(range, :call, 4) && _is_colon_head(range.args[1]) || return nothing
    return Any[range.args[2:end]; i.args[3:end]]
end

# An index of one element: a literal position or a bound number's.
_is_one_position(plan::StructuralPlan, i) =
    _is_scalar_position(i) || _is_value_position(plan, i)
# One element or a whole axis.
_is_index_position(plan::StructuralPlan, i) =
    _is_position(i) || _is_value_position(plan, i)
# An index of a slice read: one element, a whole axis, a literal range of
# positions, or a scalar integer parameter.
_is_slice_index(plan::StructuralPlan, i) = _is_index_position(plan, i) ||
    _is_range_position(i) || _is_integer_position(plan, i)

# The value of a position at bind, on an axis `first:last`: `missing` when a
# bound number it reads is not bound here, `nothing` when one is not an
# integer.
function _position_value(plan::StructuralPlan, i, first::Int, last::Int)
    i isa Int && return i
    _is_endpoint(i) && return _endpoint_value(i, first, last)
    if _is_bound_value_call(i)
        input = i.args[2]
        _holds_bound_value(plan, plan.columns, input) || return missing
        v = _bound_value(plan, plan.columns, input)
        return v isa Integer && !(v isa Bool) ? Int(v) : nothing
    end
    if i isa Symbol
        d = nothing
        for a in plan.assignments
            a.name === i && (d = a; break)
        end
        return _position_value(plan, d.expr, first, last)
    end
    operands = _stepped_range_operands(i)
    args = Any[_position_value(plan, a, first, last)
        for a in (operands === nothing ? i.args[2:end] : operands)]
    any(ismissing, args) && return missing
    any(isnothing, args) && return nothing
    operands === nothing && return getfield(Base, i.args[1])(args...)
    range = args[1]:args[2]:args[3]
    return length(args) == 3 ? Base.last(range) : _ppl_range_position(range, args[4])
end

# Binding checks a bound number's position as Julia indexing would: an
# integer, inside the axis `1:last` it reads.
function _value_position_check(plan::StructuralPlan, label, ex, i, last::Int)
    _is_value_position(plan, i) || return true
    v = _position_value(plan, i, 1, last)
    ismissing(v) && return true
    v === nothing && _fail(label, "`$(repr(ex))` reads the position " *
        "$(repr(i)), which must be an integer")
    1 <= v <= last || _fail(label, "`$(repr(ex))` is out of bounds: " *
        "$(repr(i)) is $v, outside 1:$last")
    return true
end

# Index forms of `A[...]` over an array parameter `A`:
# `:scalar` (every index one position: a literal Int or a bound number's),
# `:slice` (positions and `:`), `:gather` (one index a data column — one
# value per observation, the rest positions or `:`), or `:invalid`.
_gather_index_axis(plan::StructuralPlan, ex::Expr) =
    findfirst(i -> _is_row_index(plan, i), ex.args[2:end])

function _array_index_kind(plan::StructuralPlan, ex::Expr)
    idx = ex.args[2:end]
    isempty(idx) && return :invalid
    all(i -> _is_one_position(plan, i) || _is_integer_position(plan, i), idx) && return :scalar
    all(i -> _is_slice_index(plan, i), idx) && return :slice
    count(i -> _is_row_index(plan, i), idx) == 1 &&
        all(i -> _is_index_position(plan, i) || _is_row_index(plan, i), idx) &&
        return :gather
    return :invalid
end

# Validate one `A[...]` read and record its references. `allow_gather`:
# only per-observation (derived-column) expressions may gather.
function _collect_array_ref!(refs, ex::Expr, plan::StructuralPlan, label,
        bound::Bool; allow_gather::Bool)
    base = ex.args[1]
    if _is_array_assignment(plan, base)
        idx = ex.args[2:end]
        if !isempty(idx) && all(i -> _is_slice_index(plan, i), idx)
            bound && _data_check(plan -> _check_plate_range_ref!(ex, plan, label), plan)
            push!(refs, base)
            return true
        end
        _array_index_kind(plan, ex) === :gather || _fail(label,
            "`$(repr(ex))` reads the array value $base by positions, " *
            "literal ranges or `:` (`$base[1]`, `$base[:, 1]`, `$base[2:3]`, " *
            "`$base[N]` with a number `N` bound as data) or, in a " *
            "per-observation expression, by one data column (`$base[g]`, " *
            "`$base[g, 1]`)")
        g = ex.args[1 + _gather_index_axis(plan, ex)]
        allow_gather || _model_level_gather(plan, g) || _fail(label,
            "`$(repr(ex))` gathers per observation — write it in a vector " *
            "(per-observation) definition, not a scalar one")
        axs = _value_axes(plan, base)
        axs === nothing || length(idx) == 1 ||
            length(idx) == length(axs) || _fail(label, "`$(repr(ex))` " *
            "gathers from the $(length(axs))-axis array value $base with " *
            "$(length(idx)) indices. Give one index per axis or one " *
            "linear index")
        _is_integer_column(plan, g) ||
            _reads_data_only(plan, g, _all_name_set(plan), Set{Symbol}()) ||
            _fail(label, "`$(repr(ex))` gather index $g must be data")
        push!(refs, base)
        if _is_integer_column(plan, g)
            if bound
                d = _gather_axis(plan, ex)
                d !== nothing && _is_levels_dim(d) && _fail(label, "`$(repr(ex))` " *
                    "indexes the level axis of $base by the integer parameter $g; " *
                    "declare that axis by position (`1:K`) to index it by an integer")
            end
            _collect_integer_index_refs!(refs, g, plan, label, bound; allow_gather)
        elseif bound
            d = _gather_axis(plan, ex)
            _data_check(plan) do plan
                _check_plate_range_ref!(ex, plan, label)
                if d === nothing
                    # An opaque result can depend on parameter values; its
                    # size is checked by Julia indexing at evaluation time.
                    K = axs === nothing ? nothing : prod(
                        _array_dim_size(plan, base, label, a) for a in axs)
                    _validate_positional_gather(plan, base, label, g, K)
                else
                    _validate_gather_axis(plan, base, label, d, g)
                end
            end
        end
        return true
    end
    _is_array_param(plan, base) || return false
    p = _array_param(plan, base)
    kind = _array_index_kind(plan, ex)
    kind === :invalid && _fail(label, "indexing `$(repr(ex))` reads array " *
        "$(base) by positions (`$(base)[1]`, `$(base)[2, 1]`, " *
        "`$(base)[:, 1]`, `$(base)[2:3]`, `$(base)[N - 1]` with a number `N` " *
        "bound as data) " *
        "or, in a per-observation expression, by one data column (`$(base)[g]`)")
    kind === :gather && !allow_gather &&
        !_model_level_gather(plan, ex.args[1 + _gather_index_axis(plan, ex)]) &&
        _fail(label, "`$(repr(ex))` gathers per observation — write it in " *
            "a vector (per-observation) definition, not a scalar one")
    push!(refs, base)
    if kind === :gather
        length(ex.args) - 1 == length(p.dims) || _fail(label,
            "`$(repr(ex))` gathers from the $(length(p.dims))-axis array " *
            "$(base) with $(length(ex.args) - 1) indices (one per axis)")
        p.family === :lkj_cholesky && _fail(label,
            "`$(repr(ex))` gathers from the LKJCholesky factor $(base)")
        axis = _gather_index_axis(plan, ex)
        g = ex.args[1 + axis]
        if _is_integer_column(plan, g)
            bound && _is_levels_dim(p.dims[axis]) && _fail(label, "`$(repr(ex))` " *
                "indexes the level axis of $base by the integer parameter $g; " *
                "declare that axis by position (`1:K`) to index it by an integer")
            _collect_integer_index_refs!(refs, g, plan, label, bound; allow_gather)
        else
            _reads_data_only(plan, g, _all_name_set(plan), Set{Symbol}()) ||
                _fail(label, "`$(repr(ex))` gather index $g must be data")
            bound && _data_check(plan) do plan
                _validate_gather_axis(plan, p.name, label, p.dims[axis], g)
            end
        end
    elseif bound
        _data_check(plan) do plan
            dims = _array_dims(plan, p)
            idx = ex.args[2:end]
            inbounds(i, d) = _value_position_check(plan, label, ex, i, d) &&
                _range_position_check(label, ex, i, d) &&
                (!_is_scalar_position(i) || 1 <= _endpoint_value(i, 1, d) <= d)
            if length(idx) == length(dims)
                for (i, d) in zip(idx, dims)
                    inbounds(i, d) || _fail(label, "`$(repr(ex))` is out of " *
                        "bounds: $(base) has size $(repr(Tuple(dims)))")
                end
            elseif !(length(idx) == 1 && (_is_one_position(plan, idx[1]) ||
                        _is_range_position(idx[1])) &&
                    inbounds(idx[1], prod(dims)))
                _fail(label, "`$(repr(ex))` indexes $(length(idx)) axes of the " *
                    "$(length(dims))-axis array $(base)")
            end
        end
    end
    return true
end

# A gather at bind, along the indexed axis `d` of the array value
# `name`: a `levels(h)` axis needs every value of `g` on that axis; an
# integer axis (`1:K`, `axes(M, d)`) needs integer `g` in range — plain
# Julia indexing.
function _validate_gather_axis(plan::StructuralPlan, name::Symbol, label,
        d, g::Symbol)
    _is_levels_dim(d) || return _validate_positional_gather(plan, name,
        label, g, _array_dim_size(plan, name, label, d))
    col = _gather_index_column(plan, name, label, g)
    return _validate_level_gather(plan, name, label, d, g, col)
end

# A `levels(h)` / `unique(h)` / data-vector axis is keyed by its labels:
# a gather looks each index value up among them. Integer positions on a
# label axis are a different reading, so the refusal names the positional
# declaration of the same extent (`1:length(levels(h))`).
function _validate_level_gather(plan::StructuralPlan, name::Symbol, label,
        d, g::Symbol, col::AbstractVector)
    lv = _array_axis_levels(plan, name, label, d)
    _supplied(col) || return nothing
    codes = _declared_codes(col, lv)
    i = findfirst(==(0), codes)
    i === nothing && return nothing
    axis = d.args[1] === :_ppl_axis_values ? string(d.args[2]) :
        string(d.args[1], "(", d.args[2], ")")
    positions = d.args[1] === :levels && length(d.args) == 2 &&
        eltype(col) <: Integer && !(eltype(col) <: Bool) &&
        all(c -> 1 <= c <= length(lv), col)
    _fail(label, "gather index $g of $name looks its values up among " *
        "the labels of the axis `$axis` of $name, but $g holds " *
        "$(repr(col[i])), which is not a label on that axis" *
        (positions ? ". $g holds positions 1:$(length(lv)): to gather " *
            "by position, declare that axis `1:length($axis)` instead " *
            "of `$axis`" : ""))
end

function _gather_index_column(plan::StructuralPlan, name::Symbol, label,
        g::Symbol)
    haskey(plan.columns, g) || _fail(label, "array $name is read by " *
        "`$name[$g]`, but $g is not a bound column")
    # A number reads one position only where lowering saw it as one
    # (`_is_value_position`): a plan lowered from data names alone cannot.
    plan.columns[g] isa Number && _fail(label, "`$name[$g]` reads $name " *
        "per observation of $g, but $g is the number $(repr(plan.columns[g])). " *
        (_defines(plan, g) ?
            "A computed number reads one entry along an axis declared by " *
            "position (`1:K`), not along a `levels(…)` axis" :
            "This plan was lowered from data names alone. Lower it from the " *
            "values (the model call or `lower_rkppl(ast, data)`), so " *
            "`$name[$g]` reads one position"))
    return _vector_column(plan.columns, g, label, "gather index")
end

_defines(plan::StructuralPlan, name::Symbol) =
    any(d -> d.name === name, plan.derived) || any(a -> a.name === name, plan.assignments)

function _validate_positional_gather(plan::StructuralPlan, name::Symbol,
        label, g::Symbol, K::Union{Int,Nothing})
    # A definition that binding evaluates to one number (`c[f(4)]`) reads one
    # position, as in Julia.
    v = get(plan.columns, g, nothing)
    if v isa Number && _defines(plan, g)
        v isa Integer && !(v isa Bool) || _fail(label, "`$name[$g]` reads the " *
            "position $g, which is $(repr(v)) and must be an integer")
        1 <= v && (K === nothing || v <= K) || _fail(label, "`$name[$g]` is out of " *
            "bounds: $g is $v, outside " * (K === nothing ? "the positive integers" : "1:$K"))
        return nothing
    end
    col = _gather_index_column(plan, name, label, g)
    eltype(col) <: Bool && _fail(label, "`$name[$g]`: $g holds `Bool`s, a " *
        "mask, which in Julia selects the entries of $name where it is `true`; " *
        "write `$name[findall($g)]`, which gathers those positions " *
        "(decision `0qvzfus`)")
    _holds_integers(col) || _fail(label,
        "`$name[$g]` indexes $name by position, but $g does not hold " *
        "integers — declare an axis `levels($g)` to look values up by level")
    # An absent index has no positions to check: a value gathering by it is
    # evaluated only where the index is supplied.
    _supplied(col) || return nothing
    _within_positions(col, K) || _fail(label,
        "`$name[$g]`: $g holds indices outside " *
        (K === nothing ? "the positive integers" : "1:$K"))
    return nothing
end

# Authored colon ranges of `@plate` outputs (`@plate for j in R; w[j] = …; end`)
# and elementwise definitions over them, once per structure.
function _plate_output_ranges(plan::StructuralPlan)
    src = plan.draw_source
    src === nothing && return Dict{Symbol,Any}()
    return _structural(plan, (:plate_output_ranges,); columns = :none, fresh = false) do
        ranges = _RangeOutputs()
        scalars = _scalar_parameter_names(src.model.args)
        for st in src.model.args
            st isa Expr || continue
            loop = _plate_loop(st)
            if loop !== nothing
                range = _plate_colon_range(loop)
                range === nothing ||
                    foreach(name -> ranges[name] = range, _plate_columns(loop))
            elseif Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol
                range = _elementwise_range(st.args[2], ranges, scalars)
                range === nothing || (ranges[st.args[1]] = range)
            end
        end
        _linked_argument_ranges!(ranges, plan, src.model)
        ranges.ranges
    end
end

# Lowering may give the argument of a value's inverse link a name of its own
# (`logit_p` for `p`, `_split_linked_definitions`), and a law then reads
# `logit_p[g]` where the model reads `p[g]`. The same cells compute both, so
# the argument is read within the range of `p`.
function _linked_argument_ranges!(ranges, plan::StructuralPlan, program::Expr)
    isempty(ranges) && return ranges
    authored = _expr_names(program)
    defined = Dict{Symbol,Any}(d.name => d.expr for d in _definitions(plan))
    for (name, range) in collect(ranges.ranges)
        for argument in _value_symbols(get(defined, name, nothing))
            haskey(defined, argument) && !(argument in authored) || continue
            any(values(_LINK_ARGUMENT_PREFIXES)) do prefix
                stem, spelled = string(prefix, :_, name), string(argument)
                startswith(spelled, stem) && occursin(r"^(_\d+)?$", spelled[(ncodeunits(stem) + 1):end])
            end && (ranges[argument] = range)
        end
    end
    return ranges
end

# Bound concrete range `1:n` of a one-based colon-range `@plate` output, or `nothing`.
function _bound_plate_output_range(plan::StructuralPlan, name::Symbol)
    ranges = _plate_output_ranges(plan)
    haskey(ranges, name) || return nothing
    range = ranges[name]
    _range_from_one(range) || return nothing
    return _bound_range(plan, range)
end

# Check a positional or data-indexed read `w[…]` of a one-based colon-range
# `@plate` output against its bound range `1:n`.
function _check_plate_range_ref!(ex::Expr, plan::StructuralPlan, label)
    length(ex.args) == 2 && ex.args[1] isa Symbol || return nothing
    name, idx = ex.args[1]::Symbol, ex.args[2]
    idx === :(:) && return nothing
    r = _bound_plate_output_range(plan, name)
    r === nothing && return nothing
    lo, hi = first(r), last(r)
    if idx isa Int
        idx in r || _fail(label, "`$(repr(ex))` is out of bounds: `$name` has indices `$r`")
    elseif _is_endpoint_position(idx)
        v = _endpoint_value(idx, lo, hi)
        v in r || _fail(label, "`$(repr(ex))` is out of bounds: `$name` has indices `$r`")
    elseif _is_value_position(plan, idx)
        v = _position_value(plan, idx, lo, hi)
        if v === nothing
            _fail(label, "`$(repr(ex))` reads the position $(repr(idx)), which must be an integer")
        elseif !ismissing(v) && !(v in r)
            _fail(label, "`$(repr(ex))` is out of bounds: $(repr(idx)) is $v, outside `$r`")
        end
    elseif _is_range_position(idx)
        slice = _range_value(idx, lo, hi)
        isempty(slice) || (first(slice) in r && last(slice) in r) ||
            _fail(label, "`$(repr(ex))` is out of bounds: $(repr(idx)) reads positions " *
                "$(repr(slice)), outside `$r`")
    elseif idx isa Symbol && haskey(plan.columns, idx)
        col = plan.columns[idx]
        if col isa Integer && !(col isa Bool)
            col in r || _fail(label, "`$(repr(ex))` is out of bounds: `$idx` is $col, outside `$r`")
        elseif col isa AbstractArray && _supplied(col) && _holds_integers(col)
            all(in(r), col) ||
                _fail(label, "`$name[$idx]`: `$idx` holds indices outside `$r`")
        end
    else
        resolved = _own_ends(idx, Dict{Symbol,Any}(:begin => lo, :end => hi))
        syms = _value_symbols(resolved)
        all_names = _all_name_set(plan)
        if all(n -> _holds_bound_value(plan, plan.columns, n) ||
                _reads_data_only(plan, n, all_names, Set{Symbol}()), syms)
            val = try
                _bound_data_value(plan, resolved, label, "the index $(repr(idx)) of `$name`")
            catch
                nothing
            end
            if val isa Integer && !(val isa Bool)
                val in r || _fail(label, "`$(repr(ex))` is out of bounds: $(repr(idx)) is $val, outside `$r`")
            elseif val isa AbstractArray && _holds_integers(val)
                all(in(r), val) || _fail(label, "`$(repr(ex))` is out of bounds: $(repr(idx)) holds indices outside `$r`")
            end
        end
    end
    return nothing
end

# Check unconditional reads of one-based colon-range `@plate` outputs inside an
# expression (e.g., `@scan` setup/step), skipping lazy branch arms and scopes.
function _check_expr_plate_range_refs!(ex, plan::StructuralPlan, label)
    ex isa Expr || return nothing
    if _is_lazy_value(ex)
        return _check_expr_plate_range_refs!(ex.args[1], plan, label)
    elseif _is_scope_expr(ex) || ex.head in (:quote, :inert, :meta, :line)
        return nothing
    end
    ex.head === :ref && _check_plate_range_ref!(ex, plan, label)
    foreach(a -> _check_expr_plate_range_refs!(a, plan, label), ex.args)
    return nothing
end

# Check a cell index expression that depends on the loop index `ivar` (such as
# `i + 1` or `g[i] + 1`) against the bound range `r` at each active cell.
function _check_cell_plate_range_index!(plan::StructuralPlan, owner, name::Symbol,
        idx, ivar::Symbol, cell_locals::Dict{Symbol,Symbol}, active, r)
    lo, hi = first(r), last(r)
    resolved = _own_ends(idx, Dict{Symbol,Any}(:begin => lo, :end => hi))
    syms = _value_symbols(resolved)
    all(n -> n === ivar || haskey(cell_locals, n) ||
            _holds_bound_value(plan, plan.columns, n) ||
            _is_data_only_assignment(plan, n), syms) || return nothing
    linearized = Dict{Symbol,Any}(k => vec(plan.columns[v]) for (k, v) in cell_locals
        if haskey(plan.columns, v))
    for c in active
        lookup(n::Symbol) = n === ivar ? c :
            haskey(linearized, n) ? linearized[n] :
            _holds_bound_value(plan, plan.columns, n) ? _bound_value(plan, plan.columns, n) :
            _bound_data_value(plan, n, owner, "index of `$name`")
        val = try
            _eval_value_expr(resolved, lookup, owner)
        catch
            continue
        end
        if val isa Integer && !(val isa Bool)
            val in r || _fail(owner, "the read `$name[…]` reads index $val, outside `$r`")
        elseif val isa AbstractArray && _holds_integers(val)
            all(in(r), val) || _fail(owner, "the read `$name[…]` reads indices outside `$r`")
        end
    end
    return nothing
end

# Active cells (and optional observed-row mask) of a retained plate definition `d`
# at binding, excluding rows skipped by a missing-observation guard.
function _active_plate_cells(plan::StructuralPlan, d, it)
    cells = _bound_data_value(plan, it, d.label, "the cells of $(d.label)")
    guarded = _guard_missing_observation_argument(d.name, d.expr, plan, plan.columns)
    guarded === d.expr && return cells, nothing
    if length(guarded.args[1].args) == length(d.expr.args[1].args) + 1
        mask = _bound_data_value(plan, guarded.args[1].args[end], d.label,
            "the observed mask of $(d.label)")
        return [c for (c, ok) in _untyped(zip)(cells, mask) if ok], mask
    end
    filtered = _selected_plate_indices(guarded)
    return (filtered === nothing ? cells :
        _bound_data_value(plan, filtered, d.label, "the cells of $(d.label)")), nothing
end

# A latent prior's gathered argument (`scale[index[j]]` in a `@plate` cell)
# is lowered as a retained plate over the loop's cells, each reading
# `scale[vec(index)[i]]`. The index every selected cell reads must be a
# position of `scale` (Julia's bounds), checked at binding as the whole-column
# gather `scale[index]` is; entries no cell selects are never read. The same
# check covers reads of one-based colon-range `@plate` outputs (`w[g[i]]`,
# `w[i]`, `w[4]`, or a hoisted data-only index lane) so out-of-range indices
# fail at binding naming the range.
function _validate_cell_gathers(plan::StructuralPlan)
    range_outputs = _plate_output_ranges(plan)
    for d in _definitions(plan)
        it = _selected_plate_indices(d.expr)
        it === nothing && continue
        # Cells chosen by sampled values are not known at binding: Julia's
        # bounds check at evaluation applies to them.
        names = _all_name_set(plan)
        all(n -> _reads_data_only(plan, n, names, Set{Symbol}()),
            _expr_value_symbols(it)) || continue
        lambda = d.expr.args[2]
        Meta.isexpr(lambda, :->) && Meta.isexpr(lambda.args[1], :tuple) &&
            !isempty(lambda.args[1].args) || continue
        lvars = lambda.args[1].args
        ivar = first(lvars)
        inputs = d.expr.args[1].args[2:end]
        lane_inputs = Dict{Symbol,Any}()
        for k in 2:min(length(lvars), length(inputs))
            lvars[k] isa Symbol && (lane_inputs[lvars[k]] = inputs[k])
        end
        gathers = Tuple{Symbol,Symbol}[]
        range_reads = Tuple{Symbol,Any,Dict{Symbol,Symbol},Dict{Symbol,Any}}[]
        _cell_gathers!(gathers, Dict{Symbol,Symbol}(), lambda.args[2],
            ivar, plan; range_outputs, range_reads, lanes = copy(lane_inputs))
        cells_mask = nothing
        load_cells() = cells_mask === nothing ? (cells_mask = _active_plate_cells(plan, d, it)) : cells_mask
        for (name, g) in unique!(gathers)
            r = _bound_plate_output_range(plan, name)
            if r !== nothing
                col = plan.columns[g]
                _supplied(col) && _holds_integers(col) || continue
                active, _ = load_cells()
                isempty(active) && continue
                linear = vec(col)
                selected = [linear[c] for c in active if checkbounds(Bool, linear, c)]
                all(in(r), selected) || _fail(_cell_gather_owner(plan, d),
                    "the read `$name[$g[…]]` reads `$g` at the loop's cells, " *
                    "and `$g` holds indices outside `$r` there")
                continue
            end
            axs = _value_axes(plan, name)
            axs === nothing && continue
            col = plan.columns[g]
            _supplied(col) && _holds_integers(col) || continue
            K = prod(_array_dim_size(plan, name, d.label, a) for a in axs)
            active, _ = load_cells()
            linear = vec(col)
            selected = [linear[c] for c in active if checkbounds(Bool, linear, c)]
            _within_positions(selected, K) || _fail(_cell_gather_owner(plan, d),
                "the prior argument `$name[$g[…]]` reads $g at the loop's cells, " *
                "and $g holds indices outside 1:$K there")
        end
        for (name, idx, cell_locals, cell_lanes) in range_reads
            r = _bound_plate_output_range(plan, name)
            r === nothing && continue
            active, mask = load_cells()
            isempty(active) && continue
            owner = _cell_gather_owner(plan, d)
            if idx === ivar
                all(in(r), active) || _fail(owner,
                    "the read `$name[…]` reads indices outside `$r`")
            elseif idx isa Symbol && haskey(cell_lanes, idx)
                src = cell_lanes[idx]
                src_syms = _expr_value_symbols(src)
                if all(n -> _holds_bound_value(plan, plan.columns, n) ||
                        _reads_data_only(plan, n, names, Set{Symbol}()), src_syms)
                    vals = try
                        _bound_data_value(plan, src, owner, "the cell index of `$name`")
                    catch
                        nothing
                    end
                    if vals isa AbstractArray && _holds_integers(vals)
                        selected = mask !== nothing && length(vals) == length(mask) ?
                            [v for (v, ok) in zip(vals, mask) if ok] : vals
                        all(in(r), selected) || _fail(owner,
                            "the read `$name[…]` reads indices outside `$r`")
                    end
                end
            elseif _expr_has_sym(idx, ivar)
                _check_cell_plate_range_index!(plan, owner, name, idx, ivar,
                    cell_locals, active, r)
            else
                _check_plate_range_ref!(Expr(:ref, name, idx), plan, owner)
            end
        end
    end
    return nothing
end

# The latent whose prior reads the retained cell definition `d`, for messages.
function _cell_gather_owner(plan::StructuralPlan, d)
    for p in plan.plate_parameters
        any(a -> a === d.name, values(p.args)) && return p.label
    end
    return d.label
end

# `(array, column)` for each `array[column[i]]` the cell `i` reads, through a
# local that linearizes the column (`l = vec(column)`), and `(array, idx)` for
# direct reads of one-based colon-range `@plate` outputs.
function _cell_gathers!(gathers, locals, ex, i::Symbol, plan::StructuralPlan;
        range_outputs::Dict{Symbol,Any} = Dict{Symbol,Any}(),
        range_reads::Vector{Tuple{Symbol,Any,Dict{Symbol,Symbol},Dict{Symbol,Any}}} =
            Tuple{Symbol,Any,Dict{Symbol,Symbol},Dict{Symbol,Any}}[],
        lanes::Dict{Symbol,Any} = Dict{Symbol,Any}())
    ex isa Expr || return gathers
    # Only the condition of a lazy expression is guaranteed to run. Checking
    # either arm here would reject an invalid index that Julia never reads.
    # Conditional assignments also make earlier local aliases uncertain.
    if _is_lazy_value(ex)
        _cell_gathers!(gathers, locals, first(ex.args), i, plan;
            range_outputs, range_reads, lanes)
        empty!(locals)
        empty!(lanes)
        return gathers
    end
    # A nested scope may defer its body, run it zero times, or shadow `i`.
    # Its gathers retain Julia's runtime bounds checks.
    if Meta.isexpr(ex, (:->, :function, :quote, :for, :while, :try,
            :generator, :comprehension, :let))
        empty!(locals)
        empty!(lanes)
        return gathers
    end
    if Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol
        name = ex.args[1]::Symbol
        rhs = ex.args[2]
        source = rhs isa Symbol ? rhs : Meta.isexpr(rhs, :call, 2) &&
            _authored_spelling(rhs.args[1]) === :vec && rhs.args[2] isa Symbol ?
            rhs.args[2] : nothing
        if _symbol_haskey(plan.columns, source)
            locals[name] = source
        else
            delete!(locals, name)
        end
        if rhs isa Symbol && haskey(lanes, rhs)
            lanes[name] = lanes[rhs]
        else
            delete!(lanes, name)
        end
    end
    if Meta.isexpr(ex, :ref, 2) && ex.args[1] isa Symbol
        name = ex.args[1]::Symbol
        idx = ex.args[2]
        if Meta.isexpr(idx, :ref, 2) && idx.args[2] === i
            l = idx.args[1]
            g = l isa Symbol ? get(locals, l, haskey(plan.columns, l) ? l : nothing) : nothing
            g === nothing || push!(gathers, (name, g))
        elseif haskey(range_outputs, name) && _range_from_one(range_outputs[name])
            push!(range_reads, (name, idx, copy(locals), copy(lanes)))
        end
    end
    foreach(a -> _cell_gathers!(gathers, locals, a, i, plan;
        range_outputs, range_reads, lanes), ex.args)
    return gathers
end

# Function barriers: one dispatch on the column's type, not one per test.
_holds_integers(col::AbstractArray{T}) where {T} = T <: Integer && T !== Bool
_within_positions(col::AbstractArray, K::Union{Int,Nothing}) =
    _untyped(all)(i -> i >= 1 && (K === nothing || i <= K), col)

# Array-valued expressions (`sd .* z`, `L[:, 1]`, `phi[1] * 2`): every
# leaf is a literal, a scalar name or an array parameter (never a
# per-observation column); dotted and undotted arithmetic, the scalar
# math allowlist (dotted or not), reductions over an array, indexing and
# adjoints admitted. Records references.
function _collect_array_value_refs!(refs, ex, plan::StructuralPlan, label,
        bound::Bool)
    ex isa Number && return nothing
    ex isa LineNumberNode && return nothing
    ex isa _SourceRef && return nothing  # a module constant
    if ex isa Symbol
        (_is_array_param(plan, ex) || ex in _union_name_set(plan)) &&
            return push!(refs, ex)
        # Whole-value data have no observation axis. An array definition
        # retained by lowering reads these as bound operands, just like a
        # scalar assignment or an undotted module call.
        bound && haskey(plan.columns, ex) &&
            ex in _bound_model_level_input_set(plan) && return nothing
        _is_derived(plan, ex) && ex in last(_bound_model_level_inputs(plan)) &&
            return push!(refs, ex)
        _is_derived(plan, ex) && _fail(label, "derived column $ex is " *
            "per-observation — it does not combine with arrays here")
        bound && haskey(plan.columns, ex) && _fail(label, "column $ex is " *
            "per-observation — it does not combine with arrays here")
        return push!(refs, ex)
    end
    ex isa Expr || _fail(label, "unsupported literal $(repr(ex))")
    _is_lazy_value(ex) && return _collect_lazy_refs!(refs, ex, plan, label, bound)
    _is_comprehension(ex) && return _collect_opaque_refs!(refs, ex, plan, label, bound)
    _is_plate_column_expr(ex) &&
        return _collect_plate_column_refs!(refs, ex, plan, label, bound)
    head = ex.head
    if head === :tuple || _is_array_literal(ex)
        for a in ex.args
            head === :tuple && (a = _tuple_field_value(a))
            _collect_array_value_refs!(refs, a, plan, label, bound)
        end
        return nothing
    end
    if head === :ref
        return _collect_model_value_ref!(refs, ex, plan, label, bound)
    end
    if head === Symbol("'")
        for a in ex.args
            _collect_array_value_refs!(refs, a, plan, label, bound)
        end
        return nothing
    end
    if head === :call
        fn = ex.args[1]
        # A module call takes and returns whole values, just as it does
        # inside scalar and observation expressions (functions as values).
        (fn isa _SourceRef || _constructed_endpoint_head(fn)) &&
            return _collect_opaque_refs!(refs, ex, plan, label, bound)
        # A reduction over a data column inside an array expression is a
        # scalar subterm (`mean(x) .* z`).
        fn isa Symbol && fn in REDUCTION_FNS && length(ex.args) == 2 &&
            !_mentions_array(ex.args[2], plan) &&
            return _collect_assignment_refs!(refs, ex, plan, label, bound)
        fn isa Symbol && (fn in ASSIGNMENT_FNS || fn in ELEMENTWISE_OPS ||
            fn === :transpose) || _fail(label, "call `$fn` is not in the " *
            "array-value vocabulary (arithmetic, dotted arithmetic, the " *
            "scalar math functions, reductions, `transpose`)")
        for a in ex.args[2:end]
            _collect_array_value_refs!(refs, a, plan, label, bound)
        end
        return nothing
    end
    if head === :.
        length(ex.args) == 2 && ex.args[1] isa Union{Symbol,_SourceRef} &&
            ex.args[2] isa Expr && ex.args[2].head === :tuple || _fail(label,
            "field access does not lower in array expressions")
        (ex.args[1] isa _SourceRef || _symbol_in(ex.args[1], ELEMENTWISE_FNS) ||
            ex.args[1] === :ifelse) ||
            _fail(label, "`$(ex.args[1]).` " *
            "is not in the elementwise vocabulary")
        for a in _broadcast_operands(ex)
            _collect_array_value_refs!(refs, a, plan, label, bound)
        end
        return _collect_broadcast_keywords!(refs, ex, plan, label, bound)
    end
    _fail(label, "unsupported expression head $head in an array expression")
end

# `B * w`: a per-observation matrix — a bound data matrix `B` (supplied, or
# a data-only module value the model computes at bind), or the rows of an
# array gathered per observation (`z[g, :]`) — times an array-valued
# expression: one value or row per observation (standard Julia
# matrix-vector or matrix-matrix product).
function _is_data_matvec(ex, plan::StructuralPlan)
    ex isa Expr && ex.head === :call && length(ex.args) == 3 &&
        ex.args[1] === :* || return false
    B, w = ex.args[2], ex.args[3]
    rows = (B isa Symbol && !_is_array_param(plan, B) &&
            !(B in _union_name_set(plan)) &&
            (!_is_derived(plan, B) || _is_bind_data_derived(plan, B))) ||
        _is_row_gather(plan, B)
    return rows && _mentions_array(w, plan)
end

# `D * w`: a per-observation value the graph computes (`hidden =
# tanh.(x * W)`, named or inline) times a model-level value. Julia's
# product contracts `D`'s columns and keeps its rows, one per observation,
# as for a bound data matrix (`B * w` above); `w` is read whole. The
# dimensions are checked where Julia computes the product.
function _is_computed_row_product(ex, plan::StructuralPlan)
    ex isa Expr && ex.head === :call && length(ex.args) == 3 &&
        ex.args[1] === :* || return false
    D, w = ex.args[2], ex.args[3]
    computed = D isa Symbol ? _is_derived(plan, D) && !_is_bind_data_derived(plan, D) :
        _is_vector_valued(D, plan)
    return computed && (!_is_vector_valued(w, plan) || _whole_product_vector(w, plan))
end

# The vector of a product `D * w` that reads data whole: data and data-only
# values with no observation axis (quadrature weights `w`, `w ./ sum(w)`,
# `normalized(w)`), beside model-level values. Lowering read them whole
# (`_classify_reads!`); with data bound, the model-level input rule
# confirms it (`_bound_model_level_inputs`), so a per-observation column
# here stays a vector, and `D * x` the vector product Julia refuses.
function _whole_product_vector(w, plan::StructuralPlan)
    syms = _expr_value_symbols(w)
    isempty(syms) && return false
    names = _all_name_set(plan)
    bound = !isempty(plan.columns)
    inputs, wholedefs = bound ? _bound_model_level_inputs(plan) :
        (Set{Symbol}(), Set{Symbol}())
    for s in syms
        if !(s in names) && !_is_derived(plan, s)
            # Raw data: observation-free only when read whole.
            bound && !(s in inputs) && return false
        elseif _is_derived(plan, s)
            # A data-only definition read whole (`wn = normalized(w)`).
            _is_bind_data_derived(plan, s) || return false
            bound && !(s in wholedefs) && !(s in inputs) && return false
        else
            _is_vector_valued(s, plan) && return false
        end
    end
    return true
end

# With data bound, `D * w` over a vector of data `w` is Julia's
# matrix-vector product only when `D` can hold a matrix: a bound data
# matrix, a definition computed from one (`(c .* r) .* U`), a module value.
# A vector `D` (every column it reads a bound vector) times a vector is the
# product Julia refuses, reported here instead of at evaluation.
function _check_whole_product!(ex, plan::StructuralPlan, label)
    D, w = ex.args[2], ex.args[3]
    _is_vector_valued(w, plan) || return nothing
    any(s -> haskey(plan.columns, s) && plan.columns[s] isa AbstractArray,
        _expr_value_symbols(w)) || return nothing
    _may_hold_matrix(D, plan) && return nothing
    return _fail(label, "`$(repr(ex))` multiplies two vectors: as in Julia, " *
        "`*` over two vectors is not elementwise — write the interaction " *
        "dotted (`x .* z`); `D * w` with a data matrix `D` (or one computed " *
        "from it) contracts `w` with its columns")
end

# Can `ex` hold a matrix once data are bound? False only when every value it
# reads elementwise is a number, a scalar parameter or a bound vector.
function _may_hold_matrix(ex, plan::StructuralPlan,
        known::Dict{Symbol,Bool} = Dict{Symbol,Bool}())
    ex isa Number && return false
    if ex isa Symbol
        haskey(plan.columns, ex) && return !(plan.columns[ex] isa Union{Number,AbstractVector})
        return _definition_answer!(known, ex) do
            i = findfirst(d -> d.name === ex, plan.derived)
            j = findfirst(a -> a.name === ex, plan.assignments)
            rhs = i !== nothing ? plan.derived[i].expr :
                j !== nothing ? plan.assignments[j].expr : nothing
            # A parameter is a number; a plate latent or scan state a vector.
            rhs === nothing ? _is_array_param(plan, ex) :
                _may_hold_matrix(rhs, plan, known)
        end
    end
    ex isa Expr || return true
    if _is_dotted_call(ex)
        ex.args[1] isa _SourceRef && return true
        return any(a -> _may_hold_matrix(a, plan, known), _broadcast_operands(ex))
    elseif ex.head === :call && !isempty(ex.args) && ex.args[1] isa Symbol &&
            (_symbol_in(ex.args[1], ELEMENTWISE_OPS) || _symbol_in(ex.args[1], (:+, :-)))
        return any(a -> _may_hold_matrix(a, plan, known), ex.args[2:end])
    end
    return true
end

# A derived column the model computes at bind from data alone (a module
# call reading only raw columns or other such columns): bound data, so
# its value may be a matrix with one row per observation.
_is_bind_data_derived(plan::StructuralPlan, name::Symbol) =
    any(d -> d.name === name, plan.derived) &&
        name in _module_data_names(plan; unbound=true)

# `z[g, :]` or `z[:, g]'`: one row per observation. Adjoint preserves
# the author's Julia orientation, rather than changing the gather itself.
function _row_gather_ref(plan::StructuralPlan, ex)
    ex isa Expr || return nothing
    if ex.head === :ref && length(ex.args) == 3 &&
            ex.args[3] === :(:) && _is_gather_ref(plan, ex)
        return ex
    elseif ex.head === Symbol("'") && length(ex.args) == 1
        col = ex.args[1]
        col isa Expr && col.head === :ref && length(col.args) == 3 &&
            col.args[2] === :(:) && _is_gather_ref(plan, col) && return col
    end
    return nothing
end

_is_row_gather(plan::StructuralPlan, ex) =
    _row_gather_ref(plan, ex) !== nothing

# `M[g, :]` or `M[:, g]'` over a data matrix: an input, or a definition that
# reads only data (`M2 = M .* 2`).
function _is_data_row_gather(plan::StructuralPlan, ex)
    adjoint = Meta.isexpr(ex, Symbol("'"), 1)
    ref = adjoint ? ex.args[1] : ex
    Meta.isexpr(ref, :ref, 3) && ref.args[adjoint ? 2 : 3] === :(:) || return false
    M = ref.args[1]
    return M isa Symbol && !_is_array_param(plan, M) && !_is_array_assignment(plan, M) &&
        _reads_data_only(plan, M, _all_name_set(plan), Set{Symbol}()) &&
        _array_index_kind(plan, ref) === :gather
end

function _collect_data_matvec!(refs, ex::Expr, plan::StructuralPlan, label,
        bound::Bool)
    B, w = ex.args[2], ex.args[3]
    _collect_array_value_refs!(refs, w, plan, label, bound)
    if B isa Expr
        _collect_array_ref!(refs, _row_gather_ref(plan, B), plan, label,
            bound; allow_gather = true)
        return nothing
    end
    bound || return nothing
    _symbol_haskey(plan.columns, B) || _fail(label, "`$(repr(ex))`: $B is not a " *
        "bound column")
    _data_check(plan) do plan
        col = plan.columns[B::Symbol]
        col isa AbstractMatrix || _fail(label, "`$(repr(ex))` multiplies $B by " *
            "an array — $B must be a bound matrix (a vector times a vector is " *
            "not a product in Julia; write elementwise math dotted)")
        eltype(col) <: Real || _fail(label, "matrix $B is not numeric")
        if w isa Symbol && _is_array_param(plan, w)
            dims = _array_dims(plan, _array_param(plan, w))
            length(dims) in (1, 2) && dims[1] == size(col, 2) || _fail(label,
                "`$(repr(ex))`: $B has $(size(col, 2)) columns but $w has " *
                "size $(repr(Tuple(dims)))")
        end
    end
    return nothing
end

# ── layout ───────────────────────────────────────────────────────────

# Per-coordinate labels: `z.i` for one axis, Stan's `z.i.j` (row i,
# column j, column-major packing) for two. A layout entry holds the name and
# shape and builds them when first read (`_IndexedLabels`).
function _array_labels(name::Symbol, dims::Vector{Int})
    length(dims) == 1 && return [Symbol(name, ".", i) for i in 1:dims[1]]
    return [Symbol(name, ".", i, ".", j) for j in 1:dims[2] for i in 1:dims[1]]
end

# The bound labels of each declared array's label axes (`levels(g)`,
# `unique(g)`, a data vector), with their selection applied, in the order the
# array's positions follow, and of each positional twin `1:length(levels(g))`,
# whose positions are the levels of `g` in `levels(g)` order; `nothing` for any
# other axis, including `1:length(levels(g)) - k`, which does not say which
# levels it leaves out. Arrays without such an axis are omitted.
# `coordinate_identities` reads them; the program never does, so labels stay
# data of the binding.
function _array_axis_labels(plan::StructuralPlan)
    out = Dict{Symbol,Vector{Any}}()
    for p in plan.array_parameters
        (p.name in plan.conditioned || p.family === :external) && continue
        axes = Any[_array_axis_identity_labels(plan, p, d) for d in p.dims]
        any(!isnothing, axes) && (out[p.name] = axes)
    end
    out
end

function _array_axis_identity_labels(plan::StructuralPlan, p::ArrayParameter, d)
    _is_levels_dim(d) && return _apply_subset(
        collect(Any, _array_axis_levels(plan, p.name, p.label, d)),
        LevelMap(p.name, d.args[2], [], :levels, _levels_subset(d)))
    count = _levels_count(d)
    (count === nothing || last(count) != 0) && return nothing
    collect(Any, _array_axis_levels(plan, p.name, p.label, first(count)))
end

"""Append the packed layout entries of the plan's array parameters
starting at `offset`; returns the next free offset."""
function _array_layout_entries!(entries::Vector{LayoutEntry},
        plan::StructuralPlan, offset::Int)
    for p in plan.array_parameters
        p.name in plan.conditioned && continue
        p.name in plan.marginalized_integers && continue
        dims = _array_dims(plan, p)
        if _integer_parameter(p)
            push!(entries, LayoutEntry(:integer, nothing, p.name, Symbol[],
                offset, 0, :identity, NaN, NaN, dims))
        elseif p.family === :external
            entry = _external_layout_entry(plan, p, offset, dims)
            push!(entries, entry)
            offset += entry.size
        elseif p.family === :lkj_cholesky
            K = dims[1]
            packed = K * (K - 1) ÷ 2
            transform = _lkj_uplo(p) === 'U' ? :lkj_upper : :lkj
            push!(entries, LayoutEntry(:cholesky_corr, nothing, p.name,
                _IndexedLabels(p.name, [packed]), offset, packed, transform, NaN, NaN, dims))
            offset += packed
        elseif p.family === :lkj_cholesky_stack
            # Level k's K(K-1)/2 vine partials are contiguous (`L.p.k`,
            # P × S column-major). Each factor cell reads its own window;
            # neither K nor S expands the generated program.
            K, S = dims[1], dims[3]
            P = K * (K - 1) ÷ 2
            transform = _lkj_uplo(p) === 'U' ? :lkj_stack_upper : :lkj_stack
            push!(entries, LayoutEntry(:array, nothing, p.name, _IndexedLabels(p.name, [P, S]),
                offset, P * S, transform, NaN, NaN, dims))
            offset += P * S
        elseif _is_slice_array(p)
            # Multivariate normal slices are centered: the array's entries
            # are its coordinates. Simplex / ordered slices pack their
            # unconstrained coordinates (K − 1 / K per slice) in the
            # array's orientation.
            transform = _slice_transform(Val(_slice_stem(p)), _slice_kind(p))
            pd = _slice_packed_dims(transform, dims)
            n = prod(pd)
            push!(entries, LayoutEntry(:array, nothing, p.name,
                _IndexedLabels(p.name, pd), offset, n, transform, NaN, NaN,
                dims))
            offset += n
        else
            # A bound may hold one number per element, of the array's shape.
            ov = _bound_override(plan, p.support_override; elementwise = true)
            args = p.family === :uniform ?
                map(x -> _layout_bound(plan, x; elementwise = true), p.args) : p.args
            sides = _array_bound_sides(plan, p, ov, args, dims)
            transform, lo, hi = _entry_transform(p.family, ov, args; elementwise = sides)
            p.family === :uniform && _check_uniform_bounds(p, lo, hi)
            n = prod(dims)
            push!(entries, LayoutEntry(:array, nothing, p.name,
                _IndexedLabels(p.name, dims), offset, n, transform, lo, hi,
                dims, LayoutEntry[], nothing, nothing, nothing, (nothing, nothing),
                (sides[1] && !(lo isa Real), sides[2] && !(hi isa Real))))
            offset += n
        end
    end
    return offset
end

# Which bounds of an elementwise array hold one bound per element: an array
# of bound data or a data-only definition (folded to numbers here), or a graph
# value with axes. An array bound has the declared shape: Julia's broadcast of
# a lower-rank bound over a two-axis array (a vector per row) is not built.
function _array_bound_sides(plan::StructuralPlan, p::ArrayParameter, ov, args, dims)
    bounds = p.family === :uniform ? (args.arg1, args.arg2) :
        _has_interval_bounds(ov) ? (ov[2], ov[3]) : (nothing, nothing)
    return map(bounds) do b
        (b === nothing || b isa Real) && return false
        if b isa AbstractArray
            size(b) == Tuple(dims) || _fail(p.label, "array $(p.name): a " *
                "per-element bound has size $(size(b)); it needs the " *
                "declared size $(Tuple(dims)) (one bound per element)")
            return true
        end
        axes = _value_axes(plan, b; data_axes = true)
        axes === nothing && return false
        isempty(axes) && return false
        length(axes) == length(dims) || _fail(p.label, "array $(p.name): the " *
            "per-element bound `$(b)` has $(length(axes)) axes; it needs the " *
            "declared array's $(length(dims)) (one bound per element)")
        return true
    end
end

# Uniform bounds per element are finite and ordered, as for shared numbers.
function _check_uniform_bounds(p::ArrayParameter, lo, hi)
    (lo isa AbstractArray || hi isa AbstractArray) || return nothing
    _static_bound(lo) && _static_bound(hi) || return nothing
    all(isfinite, lo) && all(isfinite, hi) || _fail(p.label,
        "array $(p.name): Uniform bounds must be finite")
    all(lo .< hi) || _fail(p.label, "array $(p.name): Uniform bounds need lo < hi")
    return nothing
end

# Layout transform of a slice array: centered multivariate normals and
# Student-t's are the identity; simplex / ordered slices transform along each slice.
_slice_transform(::Val{:mvnormal_cholesky}, kind) = :identity
_slice_transform(::Val{:mvnormal}, kind) = :identity
_slice_transform(::Val{:mvt_cholesky}, kind) = :identity
_slice_transform(::Val{:mvt}, kind) = :identity
_slice_transform(::Val{:dirichlet}, kind) = Symbol(:simplex_, kind)
_slice_transform(::Val{:ordered_normal}, kind) = Symbol(:ordered_, kind)
_slice_transform(::Val{:icar}, kind) = :identity

const _SLICE_TRANSFORMS = (:simplex_rows, :simplex_cols, :ordered_rows,
    :ordered_cols)
_is_slice_transform(t::Symbol) = t in _SLICE_TRANSFORMS

# The orientation a slice transform runs along (an `mv_slices.jl` value,
# spliced as a constructor call in the graph).
_slice_transform_orientation(t::Symbol) =
    t in (:simplex_rows, :ordered_rows) ? _SliceRows() : _SliceCols()
_orientation_expr(::_SliceRows) = :(_SliceRows())
_orientation_expr(::_SliceCols) = :(_SliceCols())
_orientation_expr(::_SliceWhole) = :(_SliceWhole())

# Packed (unconstrained) axes of a slice transform over the constrained
# axes `dims`: a simplex slice of length K packs K − 1 coordinates.
_slice_packed_dims(t::Symbol, dims) =
    t === :simplex_rows ? [dims[1], dims[2] - 1] :
    t === :simplex_cols ? [dims[1] - 1, dims[2]] : collect(dims)

_slice_constrain(t::Symbol, o, U) = startswith(String(t), "simplex") ?
    _simplex_slices_constrain(o, U) : _ordered_slices_constrain(o, U)
_slice_unconstrain(t::Symbol, o, X) = startswith(String(t), "simplex") ?
    _simplex_slices_unconstrain(o, X) : _ordered_slices_unconstrain(o, X)
_slice_logjac(t::Symbol, o, U) = startswith(String(t), "simplex") ?
    _simplex_slices_logjac(o, U) : _ordered_slices_logjac(o, U)
_slice_function_names(t::Symbol) = startswith(String(t), "simplex") ?
    (:_simplex_slices_constrain, :_simplex_slices_logjac) :
    (:_ordered_slices_constrain, :_ordered_slices_logjac)

# Host edges of a slice-transformed array entry (the same functions the
# graph calls, so host and graph agree bit-for-bit).
function _array_slices_constrain(e::LayoutEntry, seg)
    U = reshape(Vector{_host_eltype(seg)}(seg), _slice_packed_dims(e.transform, e.dims)...)
    return _slice_constrain(e.transform,
        _slice_transform_orientation(e.transform), U)
end
_array_slices_unconstrain(e::LayoutEntry, X) =
    vec(_slice_unconstrain(e.transform,
        _slice_transform_orientation(e.transform), Matrix{_host_eltype(X)}(X)))
function _array_slices_logjac(e::LayoutEntry, seg)
    U = reshape(Vector{_host_eltype(seg)}(seg), _slice_packed_dims(e.transform, e.dims)...)
    return _slice_logjac(e.transform,
        _slice_transform_orientation(e.transform), U)
end

_array_slices_packed_name(name::Symbol) = Symbol(:_ppl_arru_, name)
_array_simplex_log(name::Symbol) = Symbol(:_ppl_simplex_log_, name)

# In-graph constrain edges of an elementwise array: the plate edges over
# its flat packed block, then (two axes) the column-major reshape. A
# slice-transformed array reshapes its packed block and transforms every
# slice in one call.
function _array_transform_statements(e::LayoutEntry)
    # There are no bijector cells in an empty elementwise array. Preserve its
    # value shape with an owned empty output, without evaluating a cell. A
    # data-sized array keeps one program for every extent, the empty one too.
    e.size == 0 && e.positions === nothing && !_is_slice_transform(e.transform) &&
        !_is_lkj_stack(e.transform) && return Expr[:($(e.name)::Array{Float64,$(length(e.dims))} =
        zeros(Float64, $(e.dims...)))]
    _is_lkj_stack(e.transform) && return _lkj_stack_transform_statements(e)
    if _is_slice_transform(e.transform)
        U = _array_slices_packed_name(e.name)
        flat = _array_flat_name(U, 2)
        cfn, _ = _slice_function_names(e.transform)
        o = _orientation_expr(_slice_transform_orientation(e.transform))
        # Selected priors and Jacobians gather one event from the packed view.
        # Going through vec(U) would request whole matrix rows, so a single
        # column would read every other column as well.
        stmts = Expr[
            :($flat = $(_entry_view(e))),
            :($U::Matrix{Float64} = Float64.(reshape($flat, $(_entry_axes(e)...)))),
        ]
        if e.transform in (:simplex_rows, :simplex_cols)
            L = _array_simplex_log(e.name)
            push!(stmts, :($L::Matrix{Float64} = _simplex_slices_log($o, $U)),
                :($(e.name)::Matrix{Float64} = _simplex_value_from_log($o, $L)))
        else
            push!(stmts, :($(e.name)::Matrix{Float64} = $cfn($o, $U)))
        end
        return stmts
    end
    flat = _array_flat_name(e.name, length(e.dims))
    stmts = _plate_transform_statements(_array_flat_entry(e, flat))
    length(e.dims) == 1 && return stmts
    # The column-major reshape shares the flat block's storage: the packed
    # coordinates themselves, or the transform's fresh output. A `Matrix`
    # declaration would copy the former on every evaluation.
    push!(stmts, :($(e.name)::AbstractMatrix{Float64} = reshape($flat, $(_entry_axes(e)...))))
    return stmts
end

# The flat `:plate` block of an elementwise array, read at the array's range.
# A per-element bound is read in the block's column-major order
# (`_elementwise_bound_read`).
function _array_flat_entry(e::LayoutEntry, flat::Symbol)
    flatten(b, elementwise) = elementwise ? _elementwise_bound_read(e, b) : b
    return LayoutEntry(:plate, nothing, flat, _held_labels(e), e.offset, e.size,
        e.transform, flatten(e.lo, e.elementwise[1]), flatten(e.hi, e.elementwise[2]),
        Int[], LayoutEntry[], nothing, e.positions, nothing, (nothing, nothing),
        e.elementwise)
end

# The shape an array's flat packed block has, as its program reads it.
_entry_axes(e::LayoutEntry) = something(e.axes, _is_slice_transform(e.transform) ?
    _slice_packed_dims(e.transform, e.dims) : e.dims)

function _array_jacobian_term(e::LayoutEntry)
    e.size == 0 && e.positions === nothing && return nothing
    _is_lkj_stack(e.transform) &&
        return _lkj_array_logjac(e.name)
    e.transform in (:simplex_rows, :simplex_cols) &&
        return :(_simplex_logjac_from_log($(_array_simplex_log(e.name))))
    if _is_slice_transform(e.transform)
        _, jfn = _slice_function_names(e.transform)
        o = _orientation_expr(_slice_transform_orientation(e.transform))
        return :($jfn($o, $(_array_slices_packed_name(e.name))))
    end
    flat = _array_flat_name(e.name, length(e.dims))
    return jacobian_term(_array_flat_entry(e, flat))
end

# A per-level LKJ stack retains both the factor-width and level loops.
# Its packed block holds one contiguous set of partials per factor.
_lkj_stack_cells(L::Symbol) = Symbol(:_ppl_lkj_cells_, L)
function _lkj_stack_transform_statements(e::LayoutEntry)
    L = e.name
    K, P, S = e.axes === nothing ?
        (e.dims[1], e.dims[1] * (e.dims[1] - 1) ÷ 2, e.dims[3]) : e.axes
    raw, z = _lkj_array_raw(L), _lkj_array_coordinates(L)
    diagonal, lj = _lkj_array_logdiagonal(L), _lkj_array_logjac(L)
    weights = Symbol(:_ppl_lkj_weights_, L)
    factor = GlobalRef(@__MODULE__, _is_upper_lkj(e.transform) ?
        :_ppl_lkj_upper : :_ppl_lkj_lower)
    windows, cells = Symbol(:_ppl_lkj_windows_, L), _lkj_stack_cells(L)
    at, packed, width, count = (_dovar(i) for i in 1:4)
    cell = _plate_closure(Any[windows, :(Ref($raw)), :(Ref($K)), :(Ref($P))],
        Expr[:(z = $packed[$at]),
            :(diagonal = $(GlobalRef(@__MODULE__, :_ppl_lkj_logdiagonal))(z, $width, $count)),
            :($factor(z, diagonal, $width, $count))])
    return Expr[
        :($raw::AbstractVector{Float64} = $(_entry_view(e))),
        :($z::AbstractMatrix{Float64} = reshape($raw, $P, $S)),
        :($diagonal::Matrix{Float64} =
            $(GlobalRef(@__MODULE__, :_ppl_lkj_stack_logdiagonal))($z, $K, $P, $S)),
        :($windows = [collect(((s - 1) * $P + 1):(s * $P)) for s in 1:$S]),
        :($cells::Vector{Matrix{Float64}} = $cell),
        :($L::Array{Float64,3} = Base.stack($cells)),
        :($weights::Vector{Float64} = $(GlobalRef(@__MODULE__, :_ppl_lkj_weights))($K, $P)),
        :($lj::Float64 = $(GlobalRef(@__MODULE__, :_ppl_lkj_stack_logjac))($z, $weights)),
    ]
end

@traceable function _ppl_lkj_stack_logdiagonal(u, K, P, S)
    out = zeros(Float64, K, S)
    for s in 1:S
        i, j, logd = 1, 2, 0.0
        for p in 1:P
            logd -= LogExpFunctions.logcosh(u[p, s])
            if i + 1 < j
                i += 1
            else
                out[j, s] = logd
                i, j, logd = 1, j + 1, 0.0
            end
        end
    end
    out
end

@traceable function _ppl_lkj_stack_jacobian_pointwise(u, weights)
    out = zeros(Float64, size(u, 2))
    for s in axes(u, 2)
        for p in eachindex(weights)
            out[s] += (-2 * weights[p]) * LogExpFunctions.logcosh(u[p, s])
        end
    end
    out
end

@traceable _ppl_lkj_stack_logjac(u, weights) =
    sum(_ppl_lkj_stack_jacobian_pointwise(u, weights))

@traceable function _ppl_lkj_stack_diagonal_values(L, K, S)
    out = Matrix{eltype(L)}(undef, K, S)
    for s in 1:S
        for i in 1:K
            out[i, s] = L[i, i, s]
        end
    end
    out
end

for (name, density) in ((:_ppl_lkj_stack_pointwise, :_ppl_lkj_diagonal_density),
        (:_ppl_lkj_stack_logpointwise, :_ppl_lkj_logdiagonal_density))
    @eval @traceable function $name(diagonal, K, eta, normalizer, S)
        out = Vector{Float64}(undef, S)
        for s in 1:S
            out[s] = $density(view(diagonal, :, s), K, eta, normalizer)
        end
        out
    end
end

@traceable function _ppl_lkj_logdiagonal_density(diagonal, K, eta, normalizer)
    total = normalizer
    if isfinite(eta) && eta > 0
        for i in 2:K
            ld = diagonal[i]
            total += (K - i) * ld + (2 * eta - 2) * ld
        end
    end
    total
end

# Observed factors have no unconstrained coordinates. Keep their logarithms
# inside the eta guard, including factors outside the selected law's support.
@traceable function _ppl_lkj_diagonal_density(diagonal, K, eta, normalizer)
    total = normalizer
    if isfinite(eta) && eta > 0
        for i in 2:K
            ld = log(diagonal[i])
            total += (K - i) * ld + (2 * eta - 2) * ld
        end
    end
    total
end

# Host edges of a per-level LKJ stack: level by level, the single-factor
# host functions (the same vine as the stacked graph edges).
function _lkj_stack_constrain(e::LayoutEntry, seg)
    K, S = e.dims[1], e.dims[3]
    P = K * (K - 1) ÷ 2
    T = _host_eltype(seg)
    U = reshape(Vector{T}(seg), P, S)
    out = Array{T,3}(undef, K, K, S)
    for k in 1:S
        L = lkj_chol_constrain(U[:, k], K)
        out[:, :, k] = _is_upper_lkj(e.transform) ? _untyped(permutedims)(L) : L
    end
    return out
end
function _lkj_stack_unconstrain(e::LayoutEntry, X)
    K, S = e.dims[1], e.dims[3]
    S == 0 && return Vector{_host_eltype(X)}()
    return reduce(vcat, [lkj_chol_unconstrain(
        _is_upper_lkj(e.transform) ? permutedims(X[:, :, k]) : X[:, :, k], K)
        for k in 1:S])
end
function _lkj_stack_logjac(e::LayoutEntry, seg)
    K, S = e.dims[1], e.dims[3]
    P = K * (K - 1) ÷ 2
    U = reshape(Vector{_host_eltype(seg)}(seg), P, S)
    return sum((lkj_chol_logjac(U[:, k], K) for k in 1:S); init = 0.0)
end

# ── generator ────────────────────────────────────────────────────────

# One triangular transform graph for every declared factor. Preparation fixes
# K and the packed slice; neither a literal nor a data-derived K replicates
# the body. The partials follow Stan's column-block order. Column block j
# carries the sum of -logcosh(u) over its j - 1 coordinates, starting at
# zero: entry i is tanh(u[i]) times the exponential of the sum so far,
# and the diagonal is the exponential of the final sum. This is the order of the host
# `lkj_chol_constrain`, so the two agree bit for bit. Each pass is one loop
# over the K(K-1)/2 packed partials, carrying the entry's position (i, j);
# the last partial of a column moves it to the next column. No iteration is
# spent on a masked-out entry. The trip count is fixed at preparation, so a
# compiled reverse pass keeps a statically sized tape, which a column loop
# with an inner `1:(j - 1)` range does not.
_lkj_array_coordinates(L::Symbol) = Symbol(:_ppl_lkj_coordinates_, L)
_lkj_array_raw(L::Symbol) = Symbol(:_ppl_lkj_raw_, L)
_lkj_array_logjac(L::Symbol) = Symbol(:_ppl_lkj_logjac_, L)
_lkj_array_logdiagonal(L::Symbol) = Symbol(:_ppl_lkj_logdiagonal_, L)

for (name, row, col) in ((:_ppl_lkj_lower, :j, :i), (:_ppl_lkj_upper, :i, :j))
    @eval @traceable function $name(u, logdiagonal, K, P)
        out = zeros(Float64, K, K)
        out[1, 1] = 1.0
        i, j, logw = 1, 2, 0.0
        for p in 1:P
            out[$row, $col] = tanh(u[p]) * exp(logw)
            logw = logw - LogExpFunctions.logcosh(u[p])
            if i + 1 < j
                i = i + 1
            else
                out[j, j] = exp(logdiagonal[j])
                i, j, logw = 1, j + 1, 0.0
            end
        end
        out
    end
end

# The factor's log diagonal by the same running sum, entry j the final
# sum of column block j. Its own helper, like the factor, so a
# non-allocating preparation keeps one buffer for it across calls.
@traceable function _ppl_lkj_logdiagonal(u, K, P)
    out = zeros(Float64, K)
    i, j, logd = 1, 2, 0.0
    for p in 1:P
        logd = logd - LogExpFunctions.logcosh(u[p])
        if i + 1 < j
            i = i + 1
        else
            out[j] = logd
            i, j, logd = 1, j + 1, 0.0
        end
    end
    out
end

# The Jacobian weights depend only on the number of margins. Emit them as
# a separate data recipe so that the packed weights are prepared once.
@traceable function _ppl_lkj_weights(K, P)
    weights = zeros(Float64, P)
    p = 0
    for j in 2:K
        for i in 1:(j - 1)
            p += 1
            weights[p] = (j - i + 1) / 2
        end
    end
    weights
end

@traceable function _ppl_lkj_logjac(u, weights)
    total = 0.0
    for p in eachindex(u)
        total += (-2 * weights[p]) * LogExpFunctions.logcosh(u[p])
    end
    total
end

# The rows of the factor at a cell's rows (`ReactiveKernels._cell_row_method`),
# by the same arithmetic in the same order: column block j holds the partials
# (j - 1)(j - 2)/2 + 1, ... and carries its running product over them from 1.
# Row r of the lower factor is block r; row r of the upper factor holds entry r
# of every later block.
_ppl_lkj_row_base(j) = (j - 1) * (j - 2) ÷ 2

function _ppl_lkj_lower_rows(rows, u, logdiagonal, K, P)
    out = zeros(Float64, length(rows), K)
    for (k, r) in enumerate(rows)
        base = _ppl_lkj_row_base(r)
        logw = 0.0
        for i in 1:(r - 1)
            out[k, i] = tanh(u[base + i]) * exp(logw)
            logw = logw - LogExpFunctions.logcosh(u[base + i])
        end
        out[k, r] = r == 1 ? 1.0 : exp(logdiagonal[r])
    end
    out
end

function _ppl_lkj_upper_rows(rows, u, logdiagonal, K, P)
    out = zeros(Float64, length(rows), K)
    for (k, r) in enumerate(rows)
        out[k, r] = r == 1 ? 1.0 : exp(logdiagonal[r])
        for j in (r + 1):K
            base = _ppl_lkj_row_base(j)
            logw = 0.0
            for i in 1:(r - 1)
                logw = logw - LogExpFunctions.logcosh(u[base + i])
            end
            out[k, j] = tanh(u[base + r]) * exp(logw)
        end
    end
    out
end

ReactiveKernels._cell_row_method(::typeof(_ppl_lkj_lower)) =
    (; at = _ppl_lkj_lower_rows, rows = (), dims = (3, 3))
ReactiveKernels._cell_row_method(::typeof(_ppl_lkj_upper)) =
    (; at = _ppl_lkj_upper_rows, rows = (), dims = (3, 3))

function _lkj_array_transform_statements(e::LayoutEntry)
    L = e.name
    # A dimension read from the data names it and its partials count
    # (`_lkj_axes_reads!`); a literal one spells both.
    K, P = e.axes === nothing ? (e.dims[1], e.dims[1] * (e.dims[1] - 1) ÷ 2) :
        (e.axes[1], e.axes[2])
    z, lj = _lkj_array_coordinates(L), _lkj_array_logjac(L)
    diagonal = _lkj_array_logdiagonal(L)
    raw = _lkj_array_raw(L)
    weights = Symbol(:_ppl_lkj_weights_, L)
    return Expr[
        # The block is read as a statement of its own, as every other block is:
        # a read inside a larger expression has no row form, so a cell or
        # partition reading the packed vector would count the whole vector as
        # read (RK `partition_footprint`).
        :($raw::AbstractVector{Float64} = $(_entry_view(e))),
        :($z::AbstractVector{Float64} = $raw),
        # The diagonal is part of constructing the factor. Publish it as a
        # graph value so a guarded prior need not share the whole matrix with
        # response products. Each diagonal entry is still computed once.
        :($diagonal::Vector{Float64} =
            $(GlobalRef(@__MODULE__, :_ppl_lkj_logdiagonal))($z, $K, $P)),
        :($L::Matrix{Float64} = $(GlobalRef(@__MODULE__,
            _is_upper_lkj(e.transform) ? :_ppl_lkj_upper : :_ppl_lkj_lower))($z, $diagonal, $K, $P)),
        :($weights::Vector{Float64} = $(GlobalRef(@__MODULE__, :_ppl_lkj_weights))($K, $P)),
        :($lj::Float64 = $(GlobalRef(@__MODULE__, :_ppl_lkj_logjac))($z, $weights)),
    ]
end

# The sum over a sampled factor's log diagonal at a literal shape, from `start`.
# FlatPPL translates the same helper to a reduction over entries 2:K.
_lkj_logdiagonal_density(diagonal::Symbol, K, eta::Float64, start::Float64) =
    :($(GlobalRef(@__MODULE__, :_ppl_lkj_logdiagonal_density))($diagonal, $K, $eta, $start))

# The normalization constant is preparation-only metadata. The diagonal sum
# remains a retained recipe loop even for a conditioned, caller-owned factor.
function _lkj_array_prior_terms(L::Symbol, K::Int, eta::Float64;
        diagonal::Union{Nothing,Symbol} = nothing)
    c = lkj_logconst(K, eta)
    diagonal === nothing || return _lkj_logdiagonal_density(diagonal, K, eta, c)
    term = _lkj_prior_diagonal(:(log($L[i, i])), K, :i, eta)
    return :(let
        total = $c
        for i in 2:$K
            total += $term
        end
        total
    end)
end

# Normalization depends only on eta and K, so keep it separate from the
# factor's diagonal. Preparation evaluates it once when eta is bound or
# constant; live shapes retain their own loop and ordinary generated
# derivatives. `K` is a literal or the name of a data read; a literal folds.
@traceable function _ppl_lkj_normalizer(K, eta)
    total = (K - 1) * DistributionKernelSources.loggamma(eta + 0.5 * (K - 1))
    for k in 1:(K - 1)
        total = total - 0.5 * k * log(pi) -
            DistributionKernelSources.loggamma(eta + 0.5 * (K - 1 - k))
    end
    total
end

_lkj_normalizer_loop(K::Union{Int,Symbol}, eta) =
    :($(GlobalRef(@__MODULE__, :_ppl_lkj_normalizer))($K, $eta))

function _lkj_array_normalizer_terms(K::Union{Int,Symbol}, eta::Symbol)
    return :(if isfinite($eta) && $eta > 0
        $(_lkj_normalizer_loop(K, eta))
    else
        -Inf
    end)
end

# A literal shape with a dimension read from the data: the normalizer is
# computed from that dimension (`lkj_logconst`'s general branch, the same value
# at `eta == 1`), and the diagonal keeps the literal prior's terms.
_lkj_array_normalizer_terms(K::Symbol, eta::Float64) = _lkj_normalizer_loop(K, eta)

function _lkj_array_logdiagonal_terms(L::Symbol, K::Symbol, eta::Float64;
        intrinsic_pair::Bool = false, diagonal::Union{Nothing,Symbol} = nothing)
    diagonal === nothing || return _lkj_logdiagonal_density(diagonal, K, eta, 0.0)
    term = _lkj_prior_diagonal(:(log($L[i, i])), K, :i, eta)
    return :(let
        total = 0.0
        for i in 2:$K
            total += $term
        end
        total
    end)
end

@traceable function _ppl_lkj_logdiagonal_logprior(diagonal, K, eta)
    total = 0.0
    for i in 2:K
        total += (K - i + 2 * eta - 2) * diagonal[i]
    end
    total
end

function _lkj_array_logdiagonal_terms(L::Symbol, K::Union{Int,Symbol}, eta::Symbol;
        intrinsic_pair::Bool = false, diagonal::Union{Nothing,Symbol} = nothing)
    entry = diagonal === nothing ? :($L[i, i]) : :($diagonal[i])
    # A declared literal 2 × 2 factor has one diagonal contribution. Its
    # scalar equation avoids a second retained loop reading the same factor
    # that downstream matrix products consume. A bound shape, even K = 2,
    # still uses the retained diagonal loop below.
    if intrinsic_pair
        pair_entry = diagonal === nothing ? :($L[2, 2]) : :($diagonal[2])
        pair_log = diagonal === nothing ? :(log($pair_entry)) : pair_entry
        return :(if isfinite($eta) && $eta > 0
            (2 * $eta - 2) * $pair_log
        else
            0.0
        end)
    end
    if diagonal !== nothing
        return :(if isfinite($eta) && $eta > 0
            $(GlobalRef(@__MODULE__, :_ppl_lkj_logdiagonal_logprior))($diagonal, $K, $eta)
        else
            0.0
        end)
    end
    return :(if isfinite($eta) && $eta > 0
        let
            total = 0.0
            for i in 2:$K
                total += ($K - i + 2 * $eta - 2) * log($entry)
            end
            total
        end
    else
        0.0
    end)
end

# Name of the level-code vector for gathers by column `g` on the
# `levels(h)` axis.
_array_level_index_name(g::Symbol, h::Symbol, axis::Int) =
    Symbol(:_ppl_lvx_, h, :_, g, :_axis_, axis)

# Rewrite every level gather `z[g]` (a `levels(h)` axis) to an integer
# gather over the level codes; integer axes stay plain Julia indexing.
# Records the (index column, array value, axis) code vectors it needs. The value
# identifies its declared axes, including a selected subset of levels.
function _array_gather_rewrite(ex, plan::StructuralPlan,
        needed::Set{Tuple{Symbol,Symbol,Int}})
    ex isa Expr || return ex
    # An array-cell plate column: its inputs carry the level codes; the
    # cell body indexes by those codes and is RK's to plan.
    _is_plate_column_expr(ex) && return _plate_column_gather_rewrite(ex, plan, needed)
    if ex.head === :call && length(ex.args) == 4 &&
            ex.args[1] === :_ppl_level_gather
        name, g, ld = ex.args[2:end]
        axs = _gather_axes(plan, name)
        d = axs[ld]
        # The codes of the cell axis's levels on the array's axis: a
        # data-only value over the two label vectors, which depends on the
        # bound labels alone, not on the number of cells in the graph (and
        # is no literal, however many levels). Omitted selected levels use
        # the usual zero row.
        codes = Expr(:call, :_declared_codes, _axis_labels_expr(:levels, g, Colon()),
            _axis_labels_expr(d))
        source = name
        if _levels_subset(d) !== Colon()
            source = length(axs) == 1 ? :(vcat(0.0, $name)) :
                ld == 1 ? :(vcat(zeros(1, size($name, 2)), $name)) :
                :(cat(zeros(size($name, 1), size($name, 2), 1), $name; dims = 3))
            codes = Expr(:call, :.+, codes, 1)
        end
        ix = codes
        length(axs) == 1 && return Expr(:ref, source, ix)
        if ld == 1
            aligned = Expr(:ref, source, ix, :(:))
            return :(eachcol(permutedims($aligned)))
        end
        aligned = Expr(:ref, source, :(:), :(:), ix)
        return :(eachcol(reshape($aligned, size($name, 1) * size($name, 2), :)))
    end
    if ex.head === :call && !isempty(ex.args) &&
            _symbol_in(ex.args[1], (:_ppl_level_indices, :_ppl_level_values))
        g = ex.args[2]
        if ex.args[1] === :_ppl_level_indices
            return :(collect(1:length($(_axis_labels_expr(:levels, g, Colon())))))
        elseif ex.args[1] === :_ppl_level_values
            return _axis_labels_expr(:levels, g, Colon())
        end
    end
    if ex.head === :call && length(ex.args) == 3 && ex.args[1] === :_ppl_codes
        g, h = ex.args[2], ex.args[3]
        push!(needed, (g, h, 0))
        return _array_level_index_name(g, h, 0)
    end
    if ex.head === :call && length(ex.args) == 4 && ex.args[1] === :_ppl_axis_codes
        g, name, axis = ex.args[2:end]
        push!(needed, (g, name, axis))
        return _array_level_index_name(g, name, axis)
    end
    if _is_gather_ref(plan, ex)
        d = _gather_axis(plan, ex)
        if _is_levels_dim(d)
            axis = _gather_index_axis(plan, ex)
            g, name = ex.args[1 + axis], ex.args[1]
            push!(needed, (g, name, axis))
            codes = _array_level_index_name(g, name, axis)
            idx = copy(ex.args[2:end])
            idx[axis] = codes
            if _levels_subset(d) !== Colon()
                zero = length(_gather_axes(plan, name)) == 1 ? 0.0 :
                    axis == 1 ? :(zeros(1, size($name, 2))) :
                        :(zeros(size($name, 1), 1))
                cat = axis == 1 ? :vcat : :hcat
                idx[axis] = Expr(:call, :.+, codes, 1)
                return Expr(:ref, Expr(:call, cat, zero, name), idx...)
            end
            return Expr(:ref, name, idx...)
        end
        return Expr(:ref, ex.args[1],
            (_array_gather_rewrite(a, plan, needed) for a in ex.args[2:end])...)
    end
    return Expr(ex.head,
        (_array_gather_rewrite(a, plan, needed) for a in ex.args)...)
end

function _collect_integer_index_refs!(refs, g, plan::StructuralPlan, label,
        bound::Bool; allow_gather::Bool)
    if g isa Symbol
        push!(refs, g)
    elseif g isa Expr && g.head === :ref
        if !_collect_array_ref!(refs, g, plan, label, bound; allow_gather)
            _check_gather_index(g, plan, label, bound)
            g.args[1] isa Symbol && push!(refs, g.args[1])
            for a in g.args[2:end]
                _collect_integer_index_refs!(refs, a, plan, label, bound; allow_gather)
            end
        end
    end
    return nothing
end

# The inputs of an array-cell plate column, `plate(inputs...) do lanes...`.
# A definition's lane `_ppl_axis_codes(g, X, j, n)` (a cell read of X with
# `n` indices, the label column `g` at index `j`) resolves on the axes the
# plan infers for X: the codes of `g` on a `levels` axis, as the model-level
# gather `X[g, :]` reads them; on any other axis, or with one linear index,
# `g` itself, the positions Julia indexes by. On a selected level subset the
# cell reads X behind one zero entry per omitted level, as the model-level
# gather does, so its codes count from 2.
function _plate_column_gather_rewrite(ex::Expr, plan::StructuralPlan,
        needed::Set{Tuple{Symbol,Symbol,Int}})
    call, lam = ex.args[1], ex.args[2]
    params = lam.args[1]
    lanes = Meta.isexpr(params, :tuple) ? params.args : Any[params]
    pads = Dict{Symbol,Tuple{Symbol,Int,Int}}()
    inputs = Any[]
    for (i, inp) in enumerate(call.args[2:end])
        if Meta.isexpr(inp, :call, 5) && inp.args[1] === :_ppl_axis_codes
            g, X, j, n = inp.args[2]::Symbol, inp.args[3]::Symbol,
                inp.args[4]::Int, inp.args[5]::Int
            axs = _gather_axes(plan, X)
            if axs === nothing || length(axs) != n || !_is_levels_dim(axs[j])
                push!(inputs, g)
                continue
            end
            push!(needed, (g, X, j))
            codes = _array_level_index_name(g, X, j)
            if _levels_subset(axs[j]) !== Colon()
                pads[lanes[i]::Symbol] = (X, j, length(axs))
                codes = Expr(:call, :.+, codes, 1)
            end
            push!(inputs, codes)
        else
            push!(inputs, _array_gather_rewrite(inp, plan, needed))
        end
    end
    body = isempty(pads) ? lam.args[2] : _pad_subset_reads(lam.args[2], pads)
    body = _lkj_stack_cell_reads(body, plan, Set(lanes))
    return Expr(:do, Expr(call.head, call.args[1], inputs...), Expr(:->, params, body))
end

# A declared per-level factor read at a plate's scalar level code is the
# corresponding factor cell. Keeping this draw boundary lets RK select its
# packed partials before running the vine; whole-array readers still use L.
function _lkj_stack_cell_reads(ex, plan, lanes)
    ex isa Expr || return ex
    if Meta.isexpr(ex, :ref, 4) && ex.args[1] isa Symbol &&
            ex.args[2] === :(:) && ex.args[3] === :(:) &&
            (ex.args[4] in lanes || ex.args[4] isa Integer)
        name = ex.args[1]
        p = findfirst(p -> p.name === name && p.family === :lkj_cholesky_stack,
            plan.array_parameters)
        if p !== nothing && !_symbol_in(name, plan.conditioned)
            return Expr(:ref, _lkj_stack_cells(name), ex.args[4])
        end
    end
    return Expr(ex.head, (_lkj_stack_cell_reads(a, plan, lanes) for a in ex.args)...)
end

# Reads `X[…, v, …]` of a lane `v` coding a selected level subset of X's
# axis `j`: X behind one leading zero entry along that axis.
function _pad_subset_reads(ex, pads::Dict{Symbol,Tuple{Symbol,Int,Int}})
    ex isa Expr || return ex
    args = Any[_pad_subset_reads(a, pads) for a in ex.args]
    if ex.head === :ref && args[1] isa Symbol
        for (j, a) in enumerate(args[2:end])
            _symbol_haskey(pads, a) || continue
            X, axis, nd = pads[a]
            (X === args[1] && axis == j) || continue
            args[1] = nd == 1 ? :(vcat(0.0, $X)) :
                axis == 1 ? :(vcat(zeros(1, size($X, 2)), $X)) :
                :(hcat(zeros(size($X, 1), 1), $X))
            break
        end
    end
    return Expr(ex.head, args...)
end

# The level-code vectors a plan's gathers read (data-only: `bound=` folds
# them), keyed by an array value or a plate cell's levels column. The axis's
# labels are a data-only value too (`_axis_labels_expr`), never a literal.
function _array_level_index_statements(plan::StructuralPlan,
        needed::Set{Tuple{Symbol,Symbol,Int}})
    stmts = Expr[]
    for (g, name, axis) in sort!(collect(needed))
        axes = _gather_axes(plan, name)
        d = axis == 0 ? Expr(:call, :levels, name) : axes[axis]
        push!(stmts, :($(_array_level_index_name(g, name, axis)) =
            _declared_codes($g, $(_axis_labels_expr(d)))))
    end
    return stmts
end

# The dimension an LKJ factor's prior reads: the one its packed block reads
# (`_lkj_axes_reads!`), or, for a conditioned factor, which packs nothing, its
# authored dimension read here by the same rule. A literal stays a literal.
function _lkj_prior_dim!(stmts::Vector{Expr}, layout, plan::StructuralPlan,
        p::ArrayParameter, K::Int)
    i = layout === nothing ? nothing :
        findfirst(e -> e.name === p.name &&
            (e.kind === :cholesky_corr || _is_lkj_stack(e.transform)), layout.entries)
    i === nothing || return something(layout.entries[i].axes, Any[K])[1]
    p.name in plan.conditioned || return K
    return _named_read!(stmts, _lkj_axis_name(p.name),
        _lkj_dim_read(plan, _read_tests(plan), p, K))
end

# Prior nodes `_ppl_prior_<name>` of the plan's array parameters.
function _array_prior_stmts!(stmts::Vector{Expr}, terms::Vector{Any},
        plan::StructuralPlan, needed::Set{Tuple{Symbol,Symbol,Int}};
        context = plan, pointwise = Pair{Symbol,Any}[], density_sites = nothing,
        layout = nothing)
    for p in plan.array_parameters
        dims = _array_dims(plan, p)
        node = Symbol(:_ppl_prior_, p.name)
        if p.family === :external
            append!(stmts, _external_density_statements(p))
            push!(terms, node)
            push!(pointwise, p.name => Symbol(p.args.broadcast ? :_ppl_pw_prior_ : :_ppl_prior_, p.name))
            _record_density!(density_sites, stmts, :prior, p.name, node;
                pointwise = p.args.broadcast ? Symbol(:_ppl_pw_prior_, p.name) : nothing,
                count = p.args.broadcast ? prod(dims) : 1,
                positions = p.args.broadcast ? _array_density_positions(layout, p, dims) : nothing)
            continue
        end
        # A data-sized array keeps one program for every extent: its density
        # plate is empty when it is.
        data_sized = !(p.name in plan.conditioned) &&
            p.family !== :lkj_cholesky && !all(d -> d isa Int, p.dims)
        if prod(dims) == 0 && !data_sized
            # An elementwise declaration over no elements has no density
            # cells. Scalar priors elsewhere in the model remain intact.
            push!(stmts, :($node::Float64 = 0.0))
            push!(terms, node)
            value = if _is_slice_array(p)
                kind = _slice_kind(p)
                kind === :vector ? node :
                    :(zeros($(kind === :rows ? dims[1] : dims[2])))
            elseif p.family === :lkj_cholesky_stack
                :(zeros($(dims[3])))
            else
                :(zeros($(dims...)))
            end
            push!(pointwise, p.name => value)
            _record_density!(density_sites, stmts, :prior, p.name, node; count = 0)
            continue
        end
        if p.family === :lkj_cholesky
            factor_diagonal = p.name in plan.conditioned ? nothing :
                _lkj_array_logdiagonal(p.name)
            eta = p.args.arg1
            K = _lkj_prior_dim!(stmts, layout, context, p, dims[1])
            if eta isa Symbol || !(K isa Int)
                normalizer, diagonal = Symbol(node, :_normalizer), Symbol(node, :_diagonal)
                push!(stmts, :($normalizer::Float64 = $(_lkj_array_normalizer_terms(K, eta))),
                    :($diagonal::Float64 = $(_lkj_array_logdiagonal_terms(p.name, K, eta;
                        intrinsic_pair = p.dims == Any[2, 2], diagonal = factor_diagonal))),
                    :($node::Float64 = $normalizer + $diagonal))
            else
                push!(stmts, :($node::Float64 =
                    $(_lkj_array_prior_terms(p.name, dims[1], eta;
                        diagonal = factor_diagonal))))
            end
            push!(terms, node)
            push!(pointwise, p.name => node)
            _record_density!(density_sites, stmts, :prior, p.name, node)
            continue
        end
        if p.family === :lkj_cholesky_stack
            eta = p.args.arg1
            K = _lkj_prior_dim!(stmts, layout, context, p, dims[1])
            S = _named_read!(stmts, Symbol(:_ppl_stack_count_, p.name),
                _array_dim_read(context, _read_tests(context), p.dims[3], dims[3]))
            diagonal = _lkj_array_logdiagonal(p.name)
            if p.name in plan.conditioned
                push!(stmts, :($diagonal = $(GlobalRef(@__MODULE__,
                    :_ppl_lkj_stack_diagonal_values))($(p.name), $K, $S)))
            end
            normalizer = Symbol(node, :_normalizer)
            constant = K isa Int && eta isa Float64 ? lkj_logconst(K, eta) :
                _lkj_array_normalizer_terms(K, eta)
            value = Symbol(:_ppl_pointwise_, p.name)
            density = GlobalRef(@__MODULE__, p.name in plan.conditioned ?
                :_ppl_lkj_stack_pointwise : :_ppl_lkj_stack_logpointwise)
            push!(stmts, :($normalizer::Float64 = $constant),
                :($value = $density($diagonal, $K, $eta, $normalizer, $S)),
                :($node::Float64 = sum($value)))
            push!(terms, node)
            # A stack is a broadcast of factor draws, one density per slice.
            if p.name in plan.conditioned || density_sites !== nothing
                push!(pointwise, p.name => value)
                selected = density_sites === nothing ? value :
                    _density_lkj_stack_plate!(stmts, plan, p, K, S, eta, normalizer)
                _record_density!(density_sites, stmts, :prior, p.name, node;
                    pointwise = selected, count = dims[3])
            end
            continue
        end
        if p.family === :flat
            push!(stmts, :($node::Float64 = 0.0))
            push!(terms, node)
            push!(pointwise, p.name => :(0.0 .* $(p.name)))
            haskey(context.cell_geometries, p.name) ||
                _record_density!(density_sites, stmts, :prior, p.name, node;
                    pointwise = :(zeros($(prod(dims)))), count = prod(dims))
            continue
        end
        if _is_slice_array(p)
            density = _slice_prior_call!(stmts, p)
            push!(stmts, :($node::Float64 =
                $density))
            push!(terms, node)
            if _slice_kind(p) === :vector
                push!(pointwise, p.name => node)
                _record_density!(density_sites, stmts, :prior, p.name, node)
            elseif density_sites !== nothing
                count = _slice_kind(p) === :rows ? dims[1] : dims[2]
                value = _density_slice_plate!(stmts, plan, p, density, dims)
                _record_density!(density_sites, stmts, :prior, p.name, node;
                    pointwise = value, count)
            elseif p.name in plan.conditioned
                value = Symbol(:_ppl_pointwise_, p.name)
                density = _slice_pointwise_call(p, density)
                push!(stmts, :($value = $density))
                push!(pointwise, p.name => value)
            end
            continue
        end
        arg_names = Symbol[]
        arg_values = Any[]
        float64_inputs = _float64_inputs(context, values(p.args))
        # A cell reads an argument value it generated by its role
        # (`normal(location, scale)`).
        cell_names = Dict{Symbol,Symbol}()
        # Keep the declared array and its arguments at their authored ranks.
        # The density plate then applies Julia broadcasting directly: a
        # vector varies along the first axis and a row along the second.
        # Flattening operands first loses that distinction and requires
        # allocating repeated arguments to recover it.
        per_element = p.family === :categorical &&
            any(a -> _categorical_per_element(context, a), values(p.args))
        shared_categorical = p.family === :categorical && !per_element
        for (i, (k, a)) in enumerate(pairs(p.args))
            push!(arg_names, k)
            if a isa Real || a isa Symbol
                push!(arg_values, a)
                continue
            end
            local_name = Symbol(:_ppl_parg_, p.name, :_, i)
            role = _family_role(p.family, i, length(p.args))
            role === nothing || (cell_names[local_name] = role)
            val = if a isa Symbol
                a in float64_inputs && push!(float64_inputs, local_name)
                a
            elseif _is_array_literal(a)
                push!(float64_inputs, local_name)
                _float64_array_literal(a)
            else
                _array_gather_rewrite(a, context, needed)
            end
            push!(stmts, :($local_name = $val))
            push!(arg_values, local_name)
        end
        support = p.support_override
        # A bound with axes holds one bound per element, which may be infinite.
        open_bounds = _has_interval_bounds(support) && any(b -> !(b isa Real) &&
            _value_axes(context, b; data_axes = true) != Any[], Base.tail(support))
        _vector_prior_stmts!(stmts, terms, p.name, p.family,
            NamedTuple{Tuple(arg_names)}(Tuple(arg_values)),
            support; conditioned = p.name in context.conditioned, open_bounds,
            float64_variate = p.name ∉ context.conditioned, label = p.name,
            float64_inputs, cell_names, shared_categorical)
        push!(pointwise, p.name => :(reshape($(Symbol(:_ppl_pw_prior_, p.name)), size($(p.name)))))
        _record_density!(density_sites, stmts, :prior, p.name, node;
            pointwise = Symbol(:_ppl_pw_prior_, p.name), count = prod(dims),
            positions = _array_density_positions(layout, p, dims))
    end
    return nothing
end

# The linear positions of a multi-axis array's density events, for their
# catalogue plate (`_record_density!`): `1:n`, `n` read from data as the
# program reads the array's axes (its packed block's, or a data array's own
# length), never one binding's numbers. A one-axis array's densities are their
# own plate domain (`nothing`).
function _array_density_positions(layout, p::ArrayParameter, dims)
    length(dims) > 1 || return nothing
    i = layout === nothing ? nothing :
        findfirst(e -> e.name === p.name && e.kind in (:array, :external), layout.entries)
    n = i === nothing ? _read_length(p.name) :
        foldl(_read_mul, _entry_axes(layout.entries[i]))
    :(1:$n)
end

# The slice density of a slice array (`mv_slices.jl`), its arguments bound
# to hygienic locals: a shared value as itself (literal vectors and
# `zeros(K)` / `fill(a, K)` as `Float64` vectors), a per-slice
# `eachrow(M)` / `eachcol(M)` as a `_PerSlice` of `M`. The literal
# `Ordered` length is structural and not passed.
_slice_density(::Val{:mvnormal_cholesky}) = :_mvnormal_cholesky_slices_logpdf
_slice_density(::Val{:mvnormal}) = :_mvnormal_slices_logpdf
_slice_density(::Val{:mvt_cholesky}) = :_mvt_cholesky_slices_logpdf
_slice_density(::Val{:mvt}) = :_mvt_slices_logpdf
_slice_density(::Val{:dirichlet}) = :_dirichlet_slices_logpdf
_slice_density(::Val{:ordered_normal}) = :_ordered_normal_slices_logpdf

function _slice_prior_call!(stmts::Vector{Expr}, p::ArrayParameter)
    _slice_stem(p) === :icar && return _icar_prior_call!(stmts, p)
    roles = _slice_roles(p)
    vals = Any[]
    for (i, (k, a)) in enumerate(pairs(p.args))
        roles[k] === :count && continue
        local_name = Symbol(:_ppl_parg_, p.name, :_, i)
        if _is_slice_elements(a)
            v = a.args[2]
            if !(v isa Symbol)
                # This is the collection of arguments, not one numeric
                # argument: its elements may themselves be arrays.
                push!(stmts, :($local_name = $v))
                v = local_name
            end
            push!(vals, Expr(:call, GlobalRef(@__MODULE__, :_SliceElements), v))
        elseif _is_slice_iterator(a)
            # The density call wraps the value itself: a data-only value
            # then reaches AD as an ordinary constant array operand, never
            # folded inside a wrapper whose fields AD cannot prove readonly.
            o = _orientation_expr(a.args[1] === :eachrow ? _SliceRows() :
                _SliceCols())
            v = a.args[2]
            if !(v isa Symbol)
                push!(stmts, :($local_name = $(_slice_value_expr(v))))
                v = local_name
            end
            push!(vals, :(_PerSlice($o, $v)))
        elseif a isa Symbol
            push!(vals, a)
        elseif a isa Real
            push!(vals, Float64(a))
        else
            push!(stmts, :($local_name = $(_slice_value_expr(a))))
            push!(vals, local_name)
        end
    end
    o = _orientation_expr(_slice_orientation(_slice_kind(p)))
    if any(_is_slice_elements, values(p.args))
        stem = _slice_stem(p)
        stem in (:mvnormal_cholesky, :mvnormal, :mvt_cholesky, :mvt, :dirichlet) ||
            _fail(p.label, "per-slice elements are not lowered for $stem")
        return Expr(:call, GlobalRef(@__MODULE__, Symbol(:_, stem, :_varying_slices_logpdf)),
            o, p.name, vals...)
    end
    return :($(_slice_density(Val(_slice_stem(p))))($o, $(p.name), $(vals...)))
end

# The per-slice densities of a slice array (one per row / column), from its
# summed density call: the family's `_pointwise` twin over the same
# arguments. ICAR fields evaluate each field's law (`_icar_slices_pointwise`).
function _slice_pointwise_call(p::ArrayParameter, density::Expr)
    if _slice_stem(p) === :icar
        o = _orientation_expr(_slice_orientation(_slice_kind(p)))
        return Expr(:call, :_icar_slices_pointwise, o, density.args[2:end]...)
    end
    density = copy(density)
    head = density.args[1]
    density.args[1] = head isa GlobalRef ?
        GlobalRef(head.mod, Symbol(replace(string(head.name), "_logpdf" => "_pointwise"))) :
        Symbol(replace(string(head), "_logpdf" => "_pointwise"))
    return density
end

# An ICAR field's density is RK's graph law, called directly so its edge
# plate composes into the model graph: `icar_logdensity` for one field,
# `icar_rows_logdensity` / `icar_cols_logdensity` for the rows / columns of
# an array, the sum of their independent fields' densities over the shared
# edge list. Its ports are names: the field(s), then the two node vectors.
_icar_law(::Val{:vector}) = :icar_logdensity
_icar_law(::Val{:rows}) = :icar_rows_logdensity
_icar_law(::Val{:cols}) = :icar_cols_logdensity
function _icar_prior_call!(stmts::Vector{Expr}, p::ArrayParameter)
    ports = Any[p.name]
    for (i, a) in enumerate(values(p.args))
        if a isa Symbol
            push!(ports, a)
        else
            local_name = Symbol(:_ppl_parg_, p.name, :_, i)
            push!(stmts, :($local_name = $a))
            push!(ports, local_name)
        end
    end
    return Expr(:call, GlobalRef(DistributionKernelSources,
        _icar_law(Val(_slice_kind(p)))), ports...)
end

_slice_value_expr(a) = _is_array_literal(a) ? _float64_array_literal(a) :
    _is_zeros_call(a) ? :(zeros(Float64, $(a.args[2]))) :
    _is_fill_call(a) ? :(fill($(a.args[2] isa Real ? Float64(a.args[2]) :
        a.args[2]), $(a.args[3]))) : a
