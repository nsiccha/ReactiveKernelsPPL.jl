# Generic data design and offset recipes for declared parameters and values.
using LinearAlgebra: Diagonal, Symmetric, eigen, norm, nullspace, rank

"""Design-matrix recipe name for a predictor (`mu` → `_ppl_design_mu`)."""
design_name(predictor::Symbol) = Symbol(:_ppl_design_, predictor)

"""Offset-vector recipe name for a predictor (`mu` → `_ppl_offset_mu`)."""
offset_name(predictor::Symbol) = Symbol(:_ppl_offset_, predictor)

"""
    _observation_rows(values...) -> Int

Rows of the broadcast of `values` along their first axis (a number has one
row). Generated programs read observation row counts through this call over
bound data, so a built graph takes them from the binding it is prepared with.
"""
_observation_rows(values...) =
    length(only(Base.Broadcast.broadcast_shape(map(v -> (axes(v, 1),), values)...)))

# First-axis lengths broadcast when each is one or a common length.
function _observation_rows_compatible(values)
    lengths = unique!(Int[size(v, 1) for v in values])
    return length(filter(!=(1), lengths)) <= 1
end

"""
    design_recipe(shape, n_rows; plates) -> Union{Nothing,Expr}

`_ppl_design_<pred> = Float64.(hcat(<blocks…>))`, or `nothing` for a
width-0 (offset-only) predictor or a predictor with no static (data-only) blocks. `n_rows` is the design row count
(obs-level: `n_obs`; subject-level: `n_sub`), as a number or as an expression
over bound data (`_predictor_rows_source`). Blocks: intercept → `ones(n)`, continuous
→ the bare column, factor → full-rank dummies over mapped levels,
matrix → one part per element (`ones(n)` at intercept positions, the
bare column otherwise — matrices hold data/derived columns only, so no
latent wrap).
`plates` names the per-cell latent vectors (a `ContinuousTerm` may scale
one — the SB `me` mirror): a latent part wraps as `Float64.(col)`, which
materializes the layout's packed-slice `view` to a dense vector so the
`hcat` stays homogeneous — a mixed `Vector`/`SubArray` `hcat` lowers
through a Union-typed path Enzyme cannot differentiate.
"""
function design_recipe(shape::DesignShape, n_rows;
        plates::AbstractSet{Symbol} = Set{Symbol}())
    shape.width == 0 && return nothing
    # Continuous blocks contribute their bare column (a bound port), not a
    # wrapped Expr — except latent columns, which materialize (above).
    parts = Any[]
    for b in shape.blocks
        if b.kind === InterceptTerm
            push!(parts, :(ones($n_rows)))
        elseif b.kind === ContinuousTerm
            push!(parts, b.column in plates ? :(Float64.($(b.column))) : b.column)
        elseif b.kind === FactorTerm
            push!(parts, _contrast_expr(b))
        elseif b.kind === MatrixTerm
            for e in b.elements
                push!(parts, e === nothing ? :(ones($n_rows)) : e)
            end
        end
    end
    isempty(parts) && return nothing
    matrix = Expr(:call, :hcat, parts...)
    name = design_name(shape.predictor)
    return :($name = Float64.($matrix))
end

"""
    offset_recipe(shape; scalars, n_rows, broadcast) -> Union{Nothing,Expr}

`_ppl_offset_<pred> = col1 .+ col2 .+ …` over offset-term columns, or
`nothing` when the predictor has no offset terms. A sum with a scalar
assignment from `scalars` gets `n_rows` rows (`_ppl_rows`; a number or an
expression over bound data) unless `broadcast` retains its scalar shape; the
sum is then a statement of its own, returned before it in a block, so a cell
computes it at its rows (`_ppl_rows_at`).
"""
function offset_recipe(shape::DesignShape; scalars = Set{Symbol}(), n_rows = 0,
        broadcast = false)
    cols = Any[b.column for b in shape.blocks if b.kind === OffsetTerm]
    isempty(cols) && return nothing
    total = foldl((a, c) -> :($a .+ $c), cols)
    name = offset_name(shape.predictor)
    !broadcast && any(c -> _symbol_in(c, scalars), cols) || return :($name = $total)
    rows(x) = :($name = $(Expr(:call, GlobalRef(@__MODULE__, :_ppl_rows), x, n_rows)))
    total isa Expr || return rows(total)
    summed = Symbol(:_ppl_summed_, name)
    return Expr(:block, :($summed = $total), rows(summed))
end

"""
    preprocessing_recipes(plan) -> Vector{Expr}

Data design and offset recipes in `plan.predictors` order. A predictor
with broadcast affine operands uses per-block expressions instead of a
fused design matrix; absent design and offset blocks emit no recipe.
"""
function preprocessing_recipes(plan::StructuralPlan)
    stmts = Expr[]
    plates = Set{Symbol}(p.name for p in plan.plate_parameters)
    for pred in plan.predictors
        shape = _bound_design_shape(plan, pred)
        if shape.width > 0 && !_broadcast_affine(plan, pred) &&
                !_scalar_column_plate_eligible(plan, pred, shape)
            rows = _predictor_rows_source(plan, pred.name)
            recipe = design_recipe(shape, rows; plates)
            recipe !== nothing && push!(stmts, recipe)
        end
        scalars = Set{Symbol}(only(t.columns) for t in pred.terms
            if _is_scalar_offset(t, plan))
        # A scalar summand does not make the complete offset scalar. Preserve
        # a sum whose inferred axes already match every located response, so
        # its arithmetic remains visible to the later plate-fusion pass.
        # A proven scalar offset also broadcasts directly beside a nonempty
        # design product; normalizing it through `_ppl_rows` would hide its
        # row demand from a strict partition. So it does beside a composed or
        # latent summand with one entry per row (`w .+ s`, `X * beta .+ s`):
        # rows of its own would be a new vector on every evaluation.
        offset_columns = Any[b.column for b in shape.blocks if b.kind === OffsetTerm]
        offset_sum = isempty(offset_columns) ? nothing :
            foldl((a, c) -> :($a .+ $c), offset_columns)
        retain_axes = _broadcast_affine(plan, pred) || _gathered_location(plan, pred) ||
            _has_located_axes(plan, pred, offset_sum) ||
            (_proven_scalar(plan, offset_sum) &&
                (shape.width > 0 || _summand_has_rows(plan, pred)))
        rows = isempty(scalars) || retain_axes ? 0 : _located_rows_source(plan, pred)
        off = offset_recipe(shape; scalars, n_rows = rows,
            broadcast = retain_axes)
        off === nothing || (Meta.isexpr(off, :block) ? append!(stmts, off.args) : push!(stmts, off))
    end
    return stmts
end

# An affine predictor can read its columns and vector offsets in the observation cell.
# Bound vectors and simple derived numeric maps over them have the observation
# extent and one-based axes. Keep
# wider designs on the matrix path: their BLAS product can beat a scalar
# reverse pass through a long plate cell. The coefficient block still owns
# every scalar coordinate and its prior.
const _FUSABLE_DOT_OPS = Dict(Symbol(".+") => :+, Symbol(".-") => :-,
    Symbol(".*") => :*, Symbol("./") => :/, Symbol(".^") => :^)

function _dotted_numeric_parts(ex)
    if Meta.isexpr(ex, :call, 3)
        op = _symbol_get(_FUSABLE_DOT_OPS, ex.args[1], nothing)
        op === nothing || return (op, ex.args[2:3])
    elseif Meta.isexpr(ex, :., 2) && any(op -> op === ex.args[1], values(_FUSABLE_DOT_OPS)) &&
            Meta.isexpr(ex.args[2], :tuple, 2)
        return (ex.args[1], ex.args[2].args)
    end
    return nothing
end

# A bound numeric `Vector` with one entry per row, which a plate cell reads at
# its row. An absent observation, or a definition computed from one, counts as
# the vector it stands for, so a location reading it has the form it has where
# the observation is supplied.
_is_row_vector(col, rows::Int) = col isa AbstractVector{<:Number} &&
    _is_array_storage(col) && axes(col) == (Base.OneTo(rows),)

function _fusable_derived_column(plan::StructuralPlan, name::Symbol, rows::Int)
    i = findfirst(d -> d.name === name, plan.derived)
    i === nothing && return false
    ex = plan.derived[i].expr
    parts = _dotted_numeric_parts(ex)
    parts === nothing && return false
    _, args = parts
    any(args) do arg
        arg isa Symbol || return false
        _is_row_vector(get(plan.columns, arg, nothing), rows)
    end || return false
    all(args) do arg
        _value_axes(plan, arg; data_axes = true) == Any[] && return true
        arg isa Symbol || return false
        _is_row_vector(get(plan.columns, arg, nothing), rows)
    end
end

# The rows a predictor's own operands line up with: those of the observation
# statements it locates, or `nothing` when they share no single row axis (an
# array response, tables of different lengths, or two statements that only
# the predictor joins, whose lengths are free of each other). A plan's
# `n_obs` is that count only while every statement observes as many rows;
# for tables of different lengths it is their total, which is no table's
# length. Comparing an operand with it made a location's form, and so the
# program, depend on whether two unrelated tables happened to be equally long
# (snag rebind-one-rkppl-9c1f0c7c). A predictor no statement reads (a graph
# law's keyword) is compared with every statement.
_predictor_table_rows(plan::StructuralPlan, pred::PredictorSpec) =
    _data_fact(plan -> _located_table_rows(plan, pred), plan)::Union{Nothing,Int}

function _located_table_rows(plan::StructuralPlan, pred::PredictorSpec)
    columns = _observation_columns(plan)
    # Without bound observations every value has the plan's rows.
    !isempty(plan.responses) && all(r -> r.response in columns, plan.responses) ||
        return plan.n_obs
    located = _located_responses(plan, pred.name)
    isempty(located) && (located = plan.responses)
    designs = _observation_design_columns(plan)
    rows = nothing
    for r in located
        domain = _response_domain(plan, r, _response_reads(plan, r, columns), columns, designs)
        length(domain) == 1 || return nothing
        n = length(only(domain))
        (rows === nothing || rows == n) || return nothing
        rows = n
    end
    return _one_table(plan, located) ? rows : nothing
end

# Whether statements observe the same rows whatever the data: each is joined
# to the others by a per-observation column they both read.
function _one_table(plan::StructuralPlan, located)
    length(located) > 1 || return true
    columns = _row_columns(plan)
    reads = [_response_reads(plan, r, columns) for r in located]
    joined, pending = first(reads), reads[2:end]
    while !isempty(pending)
        i = findfirst(rd -> !isdisjoint(rd, joined), pending)
        i === nothing && return false
        joined = union(joined, popat!(pending, i))
    end
    return true
end

function _scalar_column_plate_eligible(plan::StructuralPlan, pred::PredictorSpec,
        shape::DesignShape)
    _uses_structured_observation_axes(plan) && return false
    shape.width <= 3 || return false
    any(r -> _response_uses_predictor(r, pred.name), plan.responses) || return false
    all(t -> t.kind in (InterceptTerm, ContinuousTerm, OffsetTerm), pred.terms) || return false
    any(t -> t.kind === ContinuousTerm, pred.terms) || return false
    length(shape.blocks) == length(pred.terms) || return false
    rows = _predictor_table_rows(plan, pred)
    rows === nothing && return false
    return all(shape.blocks) do b
        b.kind === InterceptTerm && return true
        # A gathered or computed offset is already a graph value. Reading it
        # in the same plate keeps its producer available to ordinary fusion.
        # Unknown and non-vector shapes keep the existing affine paths.
        if b.kind === OffsetTerm
            haskey(plan.columns, b.column) &&
                return _is_row_vector(plan.columns[b.column], rows)
            return _value_axes(plan, b.column; data_axes = true) == Any[rows]
        end
        b.kind === ContinuousTerm || return false
        return _is_row_vector(get(plan.columns, b.column, nothing), rows) ||
            _fusable_derived_column(plan, b.column, rows)
    end
end

# A full label axis over its own column needs no extra zero coefficient.
# Otherwise the coefficient table starts with the off-axis effect, zero.
function _factor_axis_covers_rows(plan::StructuralPlan, pred::PredictorSpec,
        t::TermSpec)
    col = only(t.columns)
    m = _find_levelmap(plan.levelmaps, pred.name, col)
    m === nothing && return false
    m.subset === Colon() || return false
    m.source in (:unique, :values) && return true
    m.source === :levels || return false
    x = get(plan.columns, col, nothing)
    return x isa AbstractVector && !(Missing <: eltype(x))
end

_has_factor_terms(pred::PredictorSpec) = any(t -> t.kind === FactorTerm, pred.terms)

# Affine predictors with singleton, non-vector or live derived operands
# use per-block coefficient expressions. This retains
# Julia's broadcast axes and avoids mixing bound and active columns in a
# generated hcat. Data-only derived columns are already present in columns.
# A proven scalar location keeps its scalar shape too: the observation
# plate broadcasts it as a shared argument, with no row vector.
function _broadcast_affine(plan::StructuralPlan, pred::PredictorSpec)
    # Beside structured axes (a design matrix, a `@scan`, a latent `@plate`)
    # too, and so is a predictor whose rows only its computed summands carry,
    # except where a packed `mi` response gathers every plate input by job
    # index and so needs the rows.
    packed = any(r -> r.mi_jobs !== nothing, plan.responses)
    _scalar_valued_predictor(plan, pred) && !packed && return true
    _has_factor_terms(pred) && return true
    _uses_structured_observation_axes(plan) &&
        return !packed && _computed_rows_predictor(plan, pred)
    _scalar_valued_predictor(plan, pred) && return true
    # An intercept added to a vector expression remains a scalar broadcast.
    # Turning it into a ones-column matrix product creates a needless GEMV
    # and its reverse-mode tape, even when the other summand is already a
    # matrix product. Keep genuine multi-column designs on their usual path.
    any(t -> t.kind === InterceptTerm, pred.terms) &&
        !any(t -> t.kind in (ContinuousTerm, FactorTerm, MatrixTerm), pred.terms) &&
        return true
    return _data_fact(plan -> _operands_broadcast_affine(plan, pred), plan)::Bool
end

# The same question of the bound operands' axes and of the rows of the
# observation statements the predictor locates, never of another table's.
function _operands_broadcast_affine(plan::StructuralPlan, pred::PredictorSpec)
    rows = _located_table_rows(plan, pred)
    rows === nothing && return true
    for t in pred.terms
        t.kind in (ContinuousTerm, OffsetTerm, FactorTerm, ComposedTerm) || continue
        for c in t.columns
            t.kind === ContinuousTerm && !haskey(plan.columns, c) &&
                _is_derived(plan, c) && return true
            col = get(plan.columns, c, nothing)
            col isa AbstractArray || continue
            (ndims(col) != 1 || length(col) != rows) && return true
        end
    end
    return false
end

# Every summand is an intercept, a proven scalar or a value the graph
# computes (a `@scan` carried array, a definition reading sampled values, a
# call over one), and at least one is computed: no bound column gives the
# predictor its rows, so its computed summands carry them, as broadcasting
# retains. A ones-column design would take its rows from a response instead,
# and a binding may leave that response absent, so a query of the location by
# its authored name would read it (snag rkppl-response-a-0d9dd693).
function _computed_rows_predictor(plan::StructuralPlan, pred::PredictorSpec)
    computed = false
    for t in pred.terms
        t.kind === InterceptTerm && continue
        if t.kind === ScanSummandTerm
            computed = true
            continue
        end
        t.kind in (ContinuousTerm, OffsetTerm) || return false
        for c in t.columns
            if haskey(plan.columns, c)
                _proven_scalar(plan, c) || return false
            else
                computed = true
            end
        end
    end
    return computed
end

# Every summand is a proven scalar (`_value_axes` is `Any[]`): an intercept
# coefficient, a scalar offset or covariate, or a composition of sampled
# scalars, numbers and scalar definitions. A composition's value leaves
# (its columns) are proven scalars too: a scalar definition that another
# definition also reads stays a retained value, read by name (`la = a;
# l = exp(la)`). An opaque call result has an unknown shape and keeps the
# location's rows.
function _scalar_valued_predictor(plan::StructuralPlan, pred::PredictorSpec)
    isempty(pred.terms) && return false
    scalar(ex) = _proven_scalar(plan, ex)
    return all(pred.terms) do t
        t.kind === InterceptTerm && return true
        t.kind in (ContinuousTerm, OffsetTerm) && return all(scalar, t.columns)
        t.kind === ComposedTerm || return false
        isempty(t.options.subs) || return false
        return all(scalar, t.columns) && scalar(t.options.tree)
    end
end

# A value with no axes (`_value_axes` is `Any[]`) that reads no rank-0 array:
# a sampled scalar, a number, or a scalar definition or expression.
_proven_scalar(plan::StructuralPlan, ex) =
    _value_axes(plan, ex; data_axes = true) == Any[] && !_reads_rank0_data(plan, ex)

# A rank-0 array has no axes (`_value_axes` gives `Any[]`) yet stays an
# array (`fill(0.5)`), so a value reading one is not a proven `Number`.
function _reads_rank0_data(plan::StructuralPlan, ex,
        seen::Set{Symbol} = Set{Symbol}())
    if ex isa Symbol
        value = get(plan.columns, ex, nothing)
        value isa AbstractArray && return ndims(value) == 0
        ex in seen && return false
        push!(seen, ex)
        for defs in (plan.assignments, plan.derived)
            i = findfirst(a -> a.name === ex, defs)
            i === nothing || return _reads_rank0_data(plan, defs[i].expr, seen)
        end
        return false
    end
    ex isa Expr || return false
    return any(a -> _reads_rank0_data(plan, a, seen), ex.args)
end

"""Design row count of a predictor, resolved from its authored inputs."""
_predictor_rows(plan::StructuralPlan, pname::Symbol) = _value_rows(plan, pname)

function _contrast_expr(b::DesignBlock)
    @assert b.kind === FactorTerm
    # Compare labels with Julia's identity relation, including missing/NaN.
    # The labels are a data-only value of the graph (`b.axis`), not a
    # literal: a program holds no label in its compiled code.
    return :(Float64.(isequal.($(b.column), permutedims($(b.axis)))))
end

# One matrix block as an in-graph data expression:
# `Float64.(hcat(ones(n), col, …))` over bound columns (the
# `_contrast_expr` precedent — pure data, so the Enzyme reverse pass
# sees a constant). The generator applies the block's coefficient slice.
function _matrix_block_expr(b::DesignBlock, n_obs)
    @assert b.kind === MatrixTerm
    parts = Any[e === nothing ? :(ones($n_obs)) : e for e in b.elements]
    return :(Float64.($(Expr(:call, :hcat, parts...))))
end

"""
    _ppl_levels(col) -> Vector
    _ppl_unique(col) -> Vector
    _ppl_values(col) -> Vector

The labels of a declared level axis over the bound column `col`, as binding
enumerates them: `levels(col)` is `DataAPI.levels` (a categorical pool's
order, unobserved levels included), `unique(col)` first-occurrence order,
a data-vector axis the vector itself. The generator emits one such call
wherever a program reads an axis's labels, indexed by the axis's selection
(`_axis_labels_expr`): the level codes of a gather
(`_declared_codes(g, _ppl_levels(h))`), a factor contrast's
`permutedims(…)`, a level plate's values. Its input is bound data, so the
call folds under `bound=`, and no label reaches compiled code: before, every
label was spliced into the program as a literal, which LLVM compiled as one
store per label (two 10,950-label statements took 60 s and 45 s on a
downstream application program). So a binding with other labels, or another number
of them, generates the same program and evaluates on the same build
(`rkppl-use` §14).
"""
ReactiveKernels.@_record_source _ppl_levels(col::AbstractVector) = Vector(DataAPI.levels(col))
ReactiveKernels.@_record_source _ppl_unique(col::AbstractVector) = unique(col)
ReactiveKernels.@_record_source _ppl_values(col::AbstractVector) = collect(col)

# The labels of the level axis `d` (`levels(h)`, `unique(h)`, a data vector
# `_ppl_axis_values(h)`, each with an optional selection) as a data-only
# graph expression: the kind's call over the column, indexed by the
# selection as `_apply_subset` applies it.
const _LEVEL_LABEL_FUNCTIONS = (levels = :_ppl_levels, unique = :_ppl_unique,
    values = :_ppl_values)
_axis_labels_expr(d::Expr) = _axis_labels_expr(
    d.args[1] === :_ppl_axis_values ? :values : d.args[1], d.args[2], _levels_subset(d))
function _axis_labels_expr(kind::Symbol, h::Symbol, subset)
    labels = Expr(:call, _LEVEL_LABEL_FUNCTIONS[kind], h)
    subset === Colon() && return labels
    return Expr(:ref, labels, _subset_index_expr(subset))
end
_subset_index_expr(s::UnitRange{Int}) = :($(first(s)):$(last(s)))
_subset_index_expr(s::Vector{Int}) = Expr(:vect, s...)
_subset_index_expr(s::Tuple{Int,Symbol}) = Expr(:call, :(:), s[1], :end)
_subset_index_expr(s::Tuple{Int,Int,Symbol}) = Expr(:call, :(:), s[1], s[2], :end)

"""
    _declared_codes(x, levels[, offset]) -> Vector{Int}

In-model grouping encoder: the 1-based position of each element of raw
grouping column `x` in DECLARED `levels` order — no sorting (SB
numbering parity: SB numbers `CA.levels` order for categorical
groupings, sort order otherwise). The generator splices one call per
grouped column (`_ppl_lvx_<…> = _declared_codes(<group>,
_ppl_levels(<group>))`); both inputs are bound data, so the call folds
under `bound=` and the Enzyme reverse pass sees no new surface. Labels
match through a dictionary (`isequal` and `hash`, as `Dict` compares:
`missing`, `NaN`, `-0.0` and array labels keep their Julia meaning, and
a categorical value finds its unwrapped label), so a column of n rows over
K labels costs n lookups, not n × K comparisons: the 43,796-row region
columns of a downstream application program took 1.2 s per preparation with
the nested loop. A label outside the axis has code zero. An offset of one
indexes the coefficient table of a partially covered factor, whose first
entry is its zero effect.
"""
ReactiveKernels.@_record_source _declared_codes(x::AbstractVector, levels::AbstractVector) =
    _declared_codes(x, levels, 0)

ReactiveKernels.@_record_source function _declared_codes(x::AbstractVector, levels::AbstractVector,
        offset::Int)
    positions = Dict{eltype(levels),Int}()
    for (j, lv) in enumerate(levels)
        get!(positions, lv, j)
    end
    codes = zeros(Int, length(x))
    for (i, v) in enumerate(x)
        codes[i] = get(positions, v, 0) + offset
    end
    return codes
end

"""
    _ppl_key_cells(keys, indices) -> Vector{Int}
    _ppl_key_codes(keys, indices) -> Vector{Int}

Data-only encoders for a plate-cell value that reads its loop index only
through one integer data column `keys` (`theta[:, doc[i]]`). The value is
equal at every index sharing a key, so it is computed once per distinct
key: `_ppl_key_cells` names, in first-occurrence order over the selected
`indices`, the first index carrying each key. `_ppl_key_codes` maps every
selected index to the position of its key in that list (0 elsewhere).
Keys compare with `isequal`, as `Dict` does.
"""
ReactiveKernels.@_record_source function _ppl_key_cells(keys::AbstractArray, indices)
    v = vec(keys)
    seen = Dict{eltype(v),Int}()
    cells = Int[]
    for i in indices
        k = v[i]
        haskey(seen, k) && continue
        push!(cells, i)
        seen[k] = length(cells)
    end
    return cells
end
ReactiveKernels.@_record_source function _ppl_key_codes(keys::AbstractArray, indices)
    v = vec(keys)
    seen = Dict{eltype(v),Int}()
    codes = zeros(Int, length(v))
    for i in indices
        codes[i] = get!(seen, v[i], length(seen) + 1)
    end
    return codes
end

# The entries `x[index]` a dotted observation cell reads entry by entry
# (`_cell_index_vector_gather`): an integer index vector reads them in place,
# a bounds-checked read-only view that the cell never writes; any other index
# keeps Base's indexing.
@inline _ppl_cell_gather(x, index) = x[index]
@inline _ppl_cell_gather(x::AbstractVector, index::AbstractVector{<:Integer}) =
    ReactiveKernels._readonly_gather(x, index)
@inline _ppl_cell_gather(x::AbstractVector, index::AbstractVector{Bool}) = x[index]
# It reads `x` at `index` only, so a cell query computes `x` at the cell's rows
# (`ReactiveKernels._cell_gather_call`) and reads that window in place too.
@inline _ppl_cell_gather(x::ReactiveKernels._CellWindow, index) =
    ReactiveKernels._cell_gather_view(x, index)
ReactiveKernels._cell_gather_call(::typeof(_ppl_cell_gather)) = true

# Validate that a cross-cell read from an earlier stage of the same `@plate`
# indexes only entries already computed at or before the current iteration
# `cur` along `range`. Returns `idx` unchanged so range-offset passes compose
# without shifting twice. Error paths stay out of line so the hot integer check
# allocates nothing and remains inactive for Enzyme reverse mode.
@noinline _throw_plate_index_bounds(range, idx) = throw(BoundsError(range, idx))
@noinline _throw_plate_later_entry(name::Symbol, idx, cur) = throw(ArgumentError(
    "plate cell at index $cur reads `$name[$idx]`, a later entry that is not " *
    "computed yet (only entries up to $cur exist at this iteration)"))
@noinline _throw_plate_invalid_index(idx) = throw(ArgumentError(
    "invalid index: $(repr(idx)) of type $(typeof(idx))"))

@inline function _ppl_range_step(range::AbstractUnitRange{<:Integer}, i::Integer)
    pos = Int(i) - Int(first(range)) + 1
    (pos < 1 || pos > length(range)) && _throw_plate_index_bounds(range, i)
    return pos
end
@inline function _ppl_range_step(range::StepRange{<:Integer,<:Integer}, i::Integer)
    q, rem = divrem(Int(i) - Int(first(range)), Int(step(range)))
    pos = q + 1
    (rem != 0 || pos < 1 || pos > length(range)) && _throw_plate_index_bounds(range, i)
    return pos
end
function _ppl_range_step(range::AbstractVector, i)
    pos = findfirst(isequal(i), range)
    pos === nothing && _throw_plate_index_bounds(range, i)
    return pos
end

@inline function _ppl_earlier_index(idx::Integer, cur::Integer,
        range::AbstractRange{<:Integer}, name::Symbol)
    idx isa Bool && _throw_plate_index_bounds(range, idx)
    cur_pos = _ppl_range_step(range, cur)
    idx_pos = _ppl_range_step(range, idx)
    idx_pos > cur_pos && _throw_plate_later_entry(name, idx, cur)
    return idx
end
@inline function _ppl_earlier_index(idx::AbstractUnitRange{<:Integer}, cur::Integer,
        range::AbstractUnitRange{<:Integer}, name::Symbol)
    isempty(idx) && return idx
    cur_pos = _ppl_range_step(range, cur)
    _ppl_range_step(range, first(idx))
    hi_pos = _ppl_range_step(range, last(idx))
    hi_pos > cur_pos && _throw_plate_later_entry(name, last(idx), cur)
    return idx
end
function _ppl_earlier_index(idx::AbstractArray, cur, range, name::Symbol)
    eltype(idx) === Bool && _throw_plate_invalid_index(idx)
    cur_pos = _ppl_range_step(range, cur)
    for i in idx
        if range isa AbstractRange{<:Integer}
            (i isa Integer && !(i isa Bool)) || _throw_plate_invalid_index(i)
            idx_pos = _ppl_range_step(range, i)
            idx_pos > cur_pos && _throw_plate_later_entry(name, i, cur)
        else
            idx_pos = _ppl_range_step(range, i)
            idx_pos > cur_pos && _throw_plate_later_entry(name, i, cur)
        end
    end
    return idx
end
function _ppl_earlier_index(::Colon, cur, range, name::Symbol)
    cur_pos = _ppl_range_step(range, cur)
    cur_pos < length(range) && _throw_plate_later_entry(name, :(:), cur)
    return Colon()
end
function _ppl_earlier_index(idx, cur, range, name::Symbol)
    if range isa AbstractVector
        cur_pos = _ppl_range_step(range, cur)
        idx_pos = _ppl_range_step(range, idx)
        idx_pos > cur_pos && _throw_plate_later_entry(name, idx, cur)
        return idx
    end
    _throw_plate_invalid_index(idx)
end

# Level-plate twin: `cur_level` is the current level label in `lvls = levels(g)`
# while `idx` indexes the level output vector at 1-based positions `1:length(lvls)`.
function _ppl_earlier_level_index(idx, cur_level, lvls::AbstractVector, name::Symbol)
    cur_pos = _ppl_range_step(lvls, cur_level)
    return _ppl_earlier_index(idx, cur_pos, Base.OneTo(length(lvls)), name)
end

# Stage lanes of a stopping-ratio response (SB `brm_ordinal` structure 2):
# observation `i` with level `y[i]` passes stages `1..min(y[i], K-1)` —
# survives (logCC) below its level, stops (logF) at it. The per-observation
# stage count is data, so the stages flatten into one lane per
# (observation, stage) pair, built from the bound response: the lane's
# observation index and stage index. Data-only (folded under `bound=`).
ReactiveKernels.@_record_source function _ordinal_effects_matrix(effects, y, K)
    @inline
    return _ordinal_effects_matrix(effects, length(y), K)
end
ReactiveKernels.@_record_source function _ordinal_effects_matrix(effects, n::Integer, K)
    @inline
    ndims(effects) == 2 && size(effects) == (n, K - 1) ||
        throw(DimensionMismatch("ordinal threshold effects require an N × (K-1) matrix"))
    return effects
end

ReactiveKernels.@_record_source function _ordinal_stage_lanes(f, y::AbstractVector{<:Integer}, K)
    out = Int[]
    for (i, count) in enumerate(min.(y, K .- 1)), j in 1:count
        push!(out, f(i, j))
    end
    return out
end
_ordinal_stage_obs(y::AbstractVector{<:Integer}, K) =
    _ordinal_stage_lanes((i, j) -> i, y, K)
_ordinal_stage_idx(y::AbstractVector{<:Integer}, K) =
    _ordinal_stage_lanes((i, j) -> j, y, K)

# Elementwise transform bounds read the declared array's packed cells in
# column-major order. `dims` contains the runtime extent reads from the
# layout; numeric bounds stay shared. Density arguments retain their own
# shapes and broadcast directly in the density plate. The message is built
# out of line, so the reshape itself stays inlinable.
_array_prior_cells(a::Number, dims::Tuple{Vararg{Integer}}) = a
_array_prior_cells(a::Ref, dims::Tuple{Vararg{Integer}}) = a
@traceable function _array_prior_cells(a::AbstractArray, dims::Tuple{Vararg{Integer}})
    size(a) == dims || _array_prior_cells_mismatch(size(a), dims)
    return vec(a)
end
@noinline _array_prior_cells_mismatch(size, dims) = throw(DimensionMismatch(
    "a per-element prior argument of size $size does not match its array " *
    "of size $dims"))

# Gather observation values after ordinary scalar/singleton broadcasting.
# Stage tables may repeat rows; one-entry operands still supply every lane,
# including zero lanes for an empty response. This stays in the value graph.
# Both methods record their source, so `jax_source` dispatches as Julia does.
ReactiveKernels.@_record_source function _broadcast_gather(value::Number, rows)
    @inline
    fill(value, length(rows))
end
ReactiveKernels.@_record_source function _broadcast_gather(value, rows)
    @inline
    value[length(value) == 1 ? fill(1, length(rows)) : rows]
end
