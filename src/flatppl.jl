# FlatPPL: the same bound entry that `cpp_source` and `jax_source` translate,
# written as a core FlatPPL program. ReactiveKernels translates the entry's
# graph (`ReactiveKernels.flatppl_source(::Plan, inputs)`); this file selects
# the cut, supplies its data and assembles the program around it.

"""
    ReactiveKernels.flatppl_source(built, plan; want = :sampler, name = :model)

A core FlatPPL program for the entry `want` of a bound `plan`, as
[`cpp_source`](@ref ReactiveKernels.cpp_source) cuts it: the sampler's log
density over `unconstrained` by default, or another entry (`:prior`,
`:likelihood`, `:log_jacobian`, a named value) over the same point.
`built` is the [`build_kernel`](@ref) output for `plan`.

ReactiveKernels translates the entry's graph, with its transforms and
Jacobians in RKPPL's own coordinates. The program declares one free point,
`point.unconstrained`, of the sampler's [`coordinate_names`](@ref) length, and
binds what [`entry_data`](@ref) returns as the record `bound`, loaded from
`data.json`. Its `outputs` is the entry's value at `point`.

Returns `(; code, data, meta)`:

- `code`: the program text.
- `data`: the `data.json` record, one field per entry input. Field names are
  sanitized; `meta.inputs` maps each field to the entry input it holds.
- `meta`: `format = "RKPPL-FlatPPL-1"`, the RKPPL version, `want`, the
  `coordinates` map from each FlatPPL coordinate (`"unconstrained[j]"`) to
  RKPPL's coordinate name, `inputs`, `observations` (the fields holding
  observed values) and `correlation_factors` (none: transforms are
  RKPPL's arithmetic).

Inputs must be `Float64` or `Int` scalars, nonempty vectors or matrices of
them, or nonempty vectors of `Float64` vectors (bound as
`ReactiveKernels.flatppl_segments`). Anything else, and any operation the
translation does not support, is refused with the construct it names. `name`
and its underscore prefix are reserved in the program.
"""
ReactiveKernels.flatppl_source(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.flatppl_source(built, _bound_plan(m); kwargs...)
function ReactiveKernels.flatppl_source(built::NamedTuple, plan::StructuralPlan;
        want = :sampler, name = :model)
    built = _entry_build(built, plan, "flatppl_source")
    layout = built.layout::LayoutTable
    layout.total > 0 || throw(ContractValidationError(
        "[flatppl] the entry needs at least one sampler coordinate"))
    any(e -> e.kind === :integer, layout.entries) && throw(ContractValidationError(
        "[flatppl] integer parameters are no FlatPPL coordinate"))
    # RK runs the entry's checks on every input and lists in `src.inputs`
    # only those the entry reads: the sampler cut also takes data it does not
    # read (a factor's raw labels beside the positions prepared from them).
    entry, _, _ = _cpp_entry_plan(built, plan, want, (), ())
    data = entry_data(built, plan)
    src = ReactiveKernels.flatppl_source(entry,
        merge((; unconstrained = zeros(layout.total)), data); name)
    observed = plan.draw_source === nothing ? Set{Symbol}() :
        Set{Symbol}(plan.draw_source.observed)
    fields = Pair{String,String}[]
    record = Dict{String,Any}()
    inputs = Dict{String,String}()
    observations = String[]
    bindings = Dict{Symbol,String}(:unconstrained => "point.unconstrained")
    for input in src.inputs
        input === :unconstrained && continue
        haskey(data, input) || throw(ContractValidationError(
            "[flatppl] entry input $input has no data"))
        field = _flatppl_field(input, length(fields) + 1)
        domain, value = _flatppl_data(input, data[input])
        push!(fields, field => domain)
        record[field] = value
        inputs[field] = String(input)
        bindings[input] = "bound.$field"
        input in observed && push!(observations, field)
    end
    for (constant, value) in src.constants
        haskey(record, constant) && throw(ContractValidationError(
            "[flatppl] constant $constant reuses a data field name"))
        push!(fields, constant => "reals")
        record[constant] = value
    end
    declared = isempty(fields) ? "" :
        "bound = load_data(\"data.json\", cartprod($(_flatppl_record(fields))))\n"
    code = """
        flatppl_compat = "0.1"
        $(declared)
        $(src.text)

        point = elementof(cartprod(unconstrained = cartpow(reals, $(layout.total))))
        inputs = point
        outputs = $(src(bindings))
        """
    names = coordinate_names(layout)
    meta = (; format = "RKPPL-FlatPPL-1", program = "density",
        rkppl = string(pkgversion(@__MODULE__)), want = string(want),
        coordinates = Dict("unconstrained[$j]" => string(names[j]) for j in eachindex(names)),
        inputs, observations, correlation_factors = String[])
    return (; code, data = record, meta)
end

"""
    write_flatppl(built, plan, destination; program = :density, want = :sampler,
        name = :model, cli = nothing)

Write a FlatPPL program of `plan` as a bundle in the new directory
`destination`: the density program [`flatppl_source`](@ref
ReactiveKernels.flatppl_source)`(built, plan; want, name)`, or with
`program = :generative` the generative one [`flatppl_model`](@ref)`(built,
plan; name)`. The bundle holds `main.flatppl`,
`data.json`, `map.json` (the `meta` record) and `SHA256SUMS` over those three.
With `cli`, the path of the FlatPPL command line compiler, the program must
pass `cli infer` before the directory appears. Returns the directory's
absolute path. Requires the JSON package to be loaded.
"""
function write_flatppl end

_flatppl_record(fields) = join(("$k = $v" for (k, v) in fields), ", ")

# A FlatPPL identifier for an entry input: input names include generated
# ones (`##plate_argument#…`), and two can sanitize alike.
_flatppl_field(input::Symbol, i::Int) =
    "d$(i)_" * replace(String(input), r"[^A-Za-z0-9_]" => "_")

_flatppl_base(::Type{Int}) = "integers"
_flatppl_base(::Type{Float64}) = "reals"
_flatppl_base(::Type{Bool}) = "booleans"

function _flatppl_checked(input, x)
    all(isfinite, x) || throw(ContractValidationError(
        "[flatppl] input $input holds a value that is not finite"))
    x
end

_flatppl_data(input, x::Union{Float64,Int,Bool}) =
    (_flatppl_base(typeof(x)), _flatppl_checked(input, x))
function _flatppl_data(input, x::Union{AbstractVector{Float64},AbstractVector{Int},AbstractVector{Bool}})
    isempty(x) && throw(ContractValidationError("[flatppl] input $input is empty"))
    ("cartpow($(_flatppl_base(eltype(x))), $(length(x)))", collect(_flatppl_checked(input, x)))
end
function _flatppl_data(input, x::Union{AbstractMatrix{Float64},AbstractMatrix{Int}})
    isempty(x) && throw(ContractValidationError("[flatppl] input $input is empty"))
    _flatppl_checked(input, x)
    # JSON nests by row; Julia's matrices are column-major.
    ("cartpow($(_flatppl_base(eltype(x))), [$(size(x, 1)), $(size(x, 2))])",
        [collect(row) for row in eachrow(x)])
end
function _flatppl_data(input, x::AbstractVector{<:AbstractVector{Float64}})
    s = ReactiveKernels.flatppl_segments(Vector{Float64}[collect(v) for v in x])
    _flatppl_checked(input, s.values)
    m, n = length(s.values), length(s.ends)
    ("cartprod(values = cartpow(reals, $m), starts = cartpow(integers, $m), " *
        "ends = cartpow(integers, $n))",
        Dict("values" => s.values, "starts" => s.starts, "ends" => s.ends))
end
# An index column of nonempty integer cells (a cell latent's positions in
# its block) is ReactiveKernels' segment record, with each entry's cell.
function _flatppl_data(input, x::AbstractVector{<:AbstractVector{Int}})
    any(isempty, x) && throw(ContractValidationError(
        "[flatppl] input $input has an empty index cell"))
    s = ReactiveKernels.flatppl_segments(Vector{Int}[collect(v) for v in x])
    m, n = length(s.values), length(s.ends)
    ("cartprod(values = cartpow(integers, $m), starts = cartpow(integers, $m), " *
        "ends = cartpow(integers, $n), cells = cartpow(integers, $m))",
        Dict("values" => s.values, "starts" => s.starts, "ends" => s.ends,
            "cells" => s.cells))
end
# A cell latent's one-dimensional shape per index is its width.
_flatppl_data(input, x::AbstractVector{Tuple{Int}}) = _flatppl_data(input, first.(x))
# A scalar cell latent's shapes are their ranks, zeros: ReactiveKernels selects
# one value from each block (`_FlatPPL.cell_block`).
function _flatppl_data(input, x::AbstractVector{Tuple{}})
    isempty(x) && throw(ContractValidationError("[flatppl] input $input is empty"))
    ("cartpow(nonnegintegers, $(length(x)))", length.(x))
end
_flatppl_data(input, x) = throw(ContractValidationError(
    "[flatppl] input $input is a `$(typeof(x))`; FlatPPL data are Float64, Int or " *
    "Bool scalars or vectors, Float64 or Int matrices, vectors of Float64 vectors or of nonempty Int " *
    "vectors, or cell shapes of rank zero or one"))

# Every index's block of a cell latent's packed vector (`_ppl_cell_blocks`)
# and a latent's value at an index from its block (`_ppl_cell_latent_block`)
# are ReactiveKernels' cell operations: the block ranges from bound offsets,
# and the block's one value for a scalar shape or the block itself for a
# one-dimensional one.
ReactiveKernels._flatppl_function_call(ctx, ::typeof(_ppl_cell_blocks), args) =
    ReactiveKernels._FlatPPL.block_ranges(ctx, only(args))
ReactiveKernels._flatppl_function_call(ctx, ::typeof(_ppl_cell_latent_block), args) =
    ReactiveKernels._FlatPPL.cell_block(args...)
# A cell latent's packed total (`_ppl_cell_latent_size`) is its last offset:
# the offsets read at their length, as ReactiveKernels translates `length` and
# a checked index. Binding counts the offsets up from zero by the cells' sizes
# (`_ppl_cell_latent_offsets`), so the last is the largest, the upper bound
# ReactiveKernels reads from the data: the total is that number, which sizes
# the latent's packed slice. Offsets in any other form keep the translation
# of the call.
function ReactiveKernels._flatppl_function_call(ctx, ::typeof(_ppl_cell_latent_size), args)
    F = ReactiveKernels._FlatPPL
    x = only(args)
    x isa F.Term && x.element === Int && !x.mapped && x.n !== nothing && x.n >= 1 &&
        x.bounds !== nothing && first(x.bounds) == 0 || return nothing
    last_offset = F.gather(x, F.Term("lengthof($x)", Int, nothing, (x.n, x.n)))
    total = last(x.bounds)
    return F.Term(last_offset.code, Int, nothing, (total, total))
end
# A response's rows of a value (`_ppl_range_values`): a number has no rows and
# is shared, and ReactiveKernels reads a cell value or a vector per cell at
# the positions. Any other value keeps the translation of the gather itself.
function ReactiveKernels._flatppl_function_call(ctx, ::typeof(_ppl_range_values), args)
    F = ReactiveKernels._FlatPPL
    x, i = args
    (x isa Number || x isa F.Term && x.n === nothing) && return x
    (x isa F.CellOperand || i isa F.CellOperand ||
        x isa F.Term && x.element === Vector{Float64}) || return nothing
    F.read_index(ctx, x, i)
end

# RKPPL's `logistic` (`_ppl_logistic`), which picks a stable form by the
# sign of its argument, is FlatPPL's `invlogit` of a real number. Any other
# argument keeps the translation of the call.
function ReactiveKernels._flatppl_function_call(ctx,
        ::typeof(PPLGeneratedModels._ppl_logistic), args)
    F = ReactiveKernels._FlatPPL
    x = only(args)
    x isa F.Term && x.element === Float64 && x.n === nothing || return nothing
    return F.Term("invlogit($x)", Float64)
end

# An undotted constructor's argument, or the value an undotted univariate
# factor scores, is a number (`_one_distribution_argument`): the term passes
# unchanged, and an array is refused by the message lowering wrote.
function ReactiveKernels._flatppl_function_call(ctx, ::typeof(_one_distribution_argument),
        args)
    v = first(args)
    v isa ReactiveKernels._FlatPPL.Term && v.element in (Int, Float64) &&
        (v.n === nothing || v.mapped) && return v
    refusal = length(args) == 2 && args[2] isa Symbol ? args[2] : nothing
    shown = v isa ReactiveKernels._FlatPPL.Term ?
        (v.n === nothing ? "a `$(v.element)`" : "$(v.n) values") : "not a number"
    refusal === nothing || throw(ContractValidationError("$refusal (it is $shown)"))
    throw(ContractValidationError(
        "an undotted distribution constructor is one distribution for every " *
        "element, and its arguments are numbers; this one is $shown. " *
        "Broadcast the constructor (`D.(args...)`) to read it per element"))
end
