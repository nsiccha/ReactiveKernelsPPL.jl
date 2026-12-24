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
Jacobians in RKPPL's own coordinates. The program is two files. The model binds
what [`entry_data`](@ref) returns as the record `bound`, loaded from
`data.json`. The main program loads the model and declares one free point,
`point.unconstrained`, of the sampler's [`coordinate_names`](@ref) length. Its
`outputs` is the entry's value at `point`.

Returns `(; code, main, data, meta)`:

- `code`: the text of `model.flatppl`. Its array sizes are declared inputs
  (`n_d1_x = external(integers)`), because FlatPPL needs them when it compiles,
  before it reads data. Data of another size with the same structure give the
  same text.
- `main`: the text of `main.flatppl`, which loads the model with this data set's
  sizes (`load_module("model.flatppl", n_d1_x = 3)`).
- `data`: the `data.json` record, one field per entry input except the scalar
  integers; a record is a field with one entry per part. Field names are
  sanitized; `meta.inputs` maps each field to the entry input it holds. A scalar
  integer that is not observed, such as a number of groups, is a size as above.
- `meta`: `format = "RKPPL-FlatPPL-2"`, the RKPPL version, `want`, the
  `coordinates` map from each FlatPPL coordinate (`"unconstrained[j]"`) to
  RKPPL's coordinate name, `inputs`, `observations` (the fields holding
  observed values) and `correlation_factors` (none: transforms are
  RKPPL's arithmetic).

Inputs must be `Float64` or `Int` scalars, nonempty vectors or matrices of
them, or nonempty vectors of `Float64` vectors (bound as
`ReactiveKernels.flatppl_segments`). A definition computed from data alone may
also be a named tuple, an immutable struct, or a tuple or vector of structs: the
program holds its value as a record of such parts, with `v1`, `v2`, ... for the
entries of a tuple or vector, and does not repeat the call that makes it. A
scalar integer in a record is a size. A type of another package
can give the value that stands for it with `ReactiveKernels._flatppl_input`. A
part without such a form, such as a string, is refused only if the program reads
it. Anything else, and any operation the translation does not support, is
refused with the construct it names. `name` and its underscore prefix are
reserved in the model. A model with an `LKJCholesky` factor states the factor
entry by entry, so its text belongs to the factor's dimension.

FlatPPL has no exceptions. A check on bound data, such as a shape that must be
positive, is settled while translating and leaves no text, so the program
belongs to the values in `data` and does not check others: write it again for
other data. A distribution parameter computed from the point is checked in the
program, which gives NaN where Julia rejects the point.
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
    data, records = _flatppl_program_data(built, plan)
    entry, _, _ = _cpp_entry_plan(built, plan, want, (), records)
    src = ReactiveKernels.flatppl_source(entry,
        merge((; unconstrained = zeros(layout.total)), data);
        name, fixed = _flatppl_fixed(entry, data))
    observed = plan.draw_source === nothing ? Set{Symbol}() :
        Set{Symbol}(plan.draw_source.observed)
    fields = Pair{String,String}[]
    record = Dict{String,Any}()
    inputs = Dict{String,String}()
    observations = String[]
    bindings = Dict{Symbol,String}(:unconstrained => "u")
    sizes = _FlatPPLSizes()
    for (i, input) in enumerate(filter(!=(:unconstrained), src.inputs))
        haskey(data, input) || throw(ContractValidationError(
            "[flatppl] entry input $input has no data"))
        field = _flatppl_field(input, i)
        # FlatPPL fixes array sizes when it compiles and reads data later, so a
        # group count or a coefficient count is a value the model is loaded with.
        if data[input] isa Int && input ∉ observed
            bindings[input] = _flatppl_size!(sizes, field, data[input])
            continue
        end
        b = _flatppl_binding(input, data[input], "bound.$field", sizes)
        _flatppl_check_read(src, input, b)
        bindings[input] = b.text
        b.domain === nothing && continue
        push!(fields, field => b.domain)
        record[field] = b.value
        inputs[field] = String(input)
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
        $(_flatppl_declarations(sizes))$(declared)
        $(src.text)
        $(name)_logdensity(u) = $(src(bindings))
        """
    main = _flatppl_main(sizes, "unconstrained = cartpow(reals, $(layout.total))",
        "model.$(name)_logdensity(point.unconstrained)")
    names = coordinate_names(layout)
    meta = (; format = "RKPPL-FlatPPL-2", program = "density",
        rkppl = string(pkgversion(@__MODULE__)), want = string(want),
        coordinates = Dict("unconstrained[$j]" => string(names[j]) for j in eachindex(names)),
        inputs, observations, correlation_factors = String[])
    return (; code, main, data = record, meta)
end

# The numbers a FlatPPL model is loaded with, since FlatPPL needs them when it
# compiles: array lengths, scalar integers of the data and truncation bounds.
# The model declares each as an input, and only `main.flatppl` holds its value,
# so the model's text does not depend on the size of the data.
struct _FlatPPLSizes
    owners::Vector{String}
    values::Vector{Pair{String,Union{Int,Float64}}}
end
_FlatPPLSizes() = _FlatPPLSizes(String[], Pair{String,Union{Int,Float64}}[])
# The model's name for the number `value` of `owner`, a data field, a part of one
# (`d1_table.x`) or a site. Each owner has its own name, whatever its value.
function _flatppl_size!(sizes::_FlatPPLSizes, owner, value)
    owner = String(owner)
    i = findfirst(==(owner), sizes.owners)
    i === nothing || return first(sizes.values[i])
    name = (value isa Int ? "n_" : "x_") * replace(owner, r"[^A-Za-z0-9_]" => "_")
    while any(p -> first(p) == name, sizes.values)
        name *= "_"
    end
    push!(sizes.owners, owner)
    push!(sizes.values, name => value)
    return name
end
_flatppl_size!(::Nothing, owner, value) = _flatppl_number(value)
# A set of arrays of these dimensions, each named after `owner`; with `nothing`
# for `sizes` they are the numbers themselves.
_flatppl_dims(sizes, owner, dims) = length(dims) == 1 ?
    _flatppl_size!(sizes, owner, only(dims)) :
    "[" * join((_flatppl_size!(sizes, "$owner.$i", n) for (i, n) in enumerate(dims)), ", ") * "]"
_flatppl_cartpow(sizes, owner, base, dims) = "cartpow($base, $(_flatppl_dims(sizes, owner, dims)))"
_flatppl_declarations(sizes) = join("$name = external($(value isa Int ? "integers" : "reals"))\n"
    for (name, value) in sizes.values)
# The program that loads the model with this data set's numbers.
_flatppl_main(sizes, point, outputs) = """
    flatppl_compat = "0.1"
    model = load_module("model.flatppl"$(join(", $name = $(_flatppl_bound(value))"
        for (name, value) in sizes.values)))
    point = elementof(cartprod($point))
    inputs = point
    outputs = $outputs
    """

"""
    write_flatppl(built, plan, destination; program = :density, want = :sampler,
        name = :model, cli = nothing)

Write a FlatPPL program of `plan` as a bundle in the new directory
`destination`: the density program
`ReactiveKernels.flatppl_source(built, plan; want, name)`, or with
`program = :generative` the generative one [`flatppl_model`](@ref)`(built,
plan; name)`. The bundle holds

- `model.flatppl`, the model. It declares its array sizes as inputs, so data of
  another size with the same structure give the same file.
- `main.flatppl`, the program to load: the model with this data set's sizes,
  its point and its log density.
- `data.json`, `map.json` (the `meta` record) and `SHA256SUMS` over the four
  other files.

With `cli`, the path of the FlatPPL command line compiler, the program must
pass `cli infer` before the directory appears. Returns the directory's
absolute path. Requires the JSON package to be loaded.
"""
function write_flatppl end

_flatppl_record(fields) = join(("$k = $v" for (k, v) in fields), ", ")

# The data an entry reads, a range as the vector of its values:
# ReactiveKernels translates the arrays a program can bind.
_flatppl_entry_data(built, plan) =
    map(v -> v isa AbstractRange ? collect(v) : v, entry_data(built, plan))

# That data with the records the program computes from it, and their names. Such
# a record is a definition `d = design(x, n)` that only calls with parameters
# read. C++ computes such a
# value in the program, since it cannot take it. FlatPPL takes it as data, so
# the helper that makes it needs no translation.
function _flatppl_program_data(built, plan)
    data = _flatppl_entry_data(built, plan)
    ports = getfield(built.spec, :ports)
    names = sort!(Symbol[nm for nm in _module_data_names(plan)
        if haskey(ports, nm) && !haskey(plan.columns, nm) && !haskey(data, nm)])
    lookup = _definition_lookup(plan, plan.columns, _definition_exprs(plan)...)
    records = Pair{Symbol,Any}[]
    for nm in names
        v = lookup(nm)
        _flatppl_parts(ReactiveKernels._flatppl_input(v)) === nothing || push!(records, nm => v)
    end
    return merge(data, (; records...)), Tuple(first.(records))
end

# The inputs of `entry` that are real data. ReactiveKernels settles the checks
# that read them with their values; it needs no such statement for integers and
# flags, and takes none for a real matrix or ragged cells.
_flatppl_fixed(entry, data) = Tuple(v.name for v in entry.have
    if haskey(data, v.name) && _flatppl_fixes(ReactiveKernels._flatppl_input(data[v.name])))
_flatppl_fixes(y) = y isa Union{Float64,Vector{Float64}} || _flatppl_parts(y) !== nothing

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

# The FlatPPL domain and the JSON value of one data field. `owner` names its
# sizes in the model (`_flatppl_size!`); without one the domain states them.
_flatppl_data(input, x) = _flatppl_data(input, x, input, nothing)
_flatppl_data(input, x::Union{Float64,Int,Bool}, owner, sizes) =
    (_flatppl_base(typeof(x)), _flatppl_checked(input, x))
function _flatppl_data(input, x::Union{AbstractVector{Float64},AbstractVector{Int},AbstractVector{Bool}}, owner, sizes)
    isempty(x) && throw(ContractValidationError("[flatppl] input $input is empty"))
    (_flatppl_cartpow(sizes, owner, _flatppl_base(eltype(x)), size(x)), collect(_flatppl_checked(input, x)))
end
function _flatppl_data(input, x::Union{AbstractMatrix{Float64},AbstractMatrix{Int}}, owner, sizes)
    isempty(x) && throw(ContractValidationError("[flatppl] input $input is empty"))
    _flatppl_checked(input, x)
    # JSON nests by row; Julia's matrices are column-major.
    (_flatppl_cartpow(sizes, owner, _flatppl_base(eltype(x)), size(x)),
        [collect(row) for row in eachrow(x)])
end
function _flatppl_data(input, x::AbstractVector{<:AbstractVector{Float64}}, owner, sizes)
    s = ReactiveKernels.flatppl_segments(Vector{Float64}[collect(v) for v in x])
    _flatppl_checked(input, s.values)
    m = _flatppl_size!(sizes, "$owner.values", length(s.values))
    n = _flatppl_size!(sizes, "$owner.ends", length(s.ends))
    ("cartprod(values = cartpow(reals, $m), starts = cartpow(integers, $m), " *
        "ends = cartpow(integers, $n))",
        Dict("values" => s.values, "starts" => s.starts, "ends" => s.ends))
end
# An index column of nonempty integer cells (a cell latent's positions in
# its block) is ReactiveKernels' segment record, with each entry's cell.
function _flatppl_data(input, x::AbstractVector{<:AbstractVector{Int}}, owner, sizes)
    any(isempty, x) && throw(ContractValidationError(
        "[flatppl] input $input has an empty index cell"))
    s = ReactiveKernels.flatppl_segments(Vector{Int}[collect(v) for v in x])
    m = _flatppl_size!(sizes, "$owner.values", length(s.values))
    n = _flatppl_size!(sizes, "$owner.ends", length(s.ends))
    ("cartprod(values = cartpow(integers, $m), starts = cartpow(integers, $m), " *
        "ends = cartpow(integers, $n), cells = cartpow(integers, $m))",
        Dict("values" => s.values, "starts" => s.starts, "ends" => s.ends,
            "cells" => s.cells))
end
# A cell latent's one-dimensional shape per index is its width.
_flatppl_data(input, x::AbstractVector{Tuple{Int}}, owner, sizes) =
    _flatppl_data(input, first.(x), owner, sizes)
# A scalar cell latent's shapes are their ranks, zeros: ReactiveKernels selects
# one value from each block (`_FlatPPL.cell_block`).
function _flatppl_data(input, x::AbstractVector{Tuple{}}, owner, sizes)
    isempty(x) && throw(ContractValidationError("[flatppl] input $input is empty"))
    (_flatppl_cartpow(sizes, owner, "nonnegintegers", size(x)), length.(x))
end
_flatppl_data(input, x, owner, sizes) = throw(ContractValidationError(
    "[flatppl] input $input is a `$(typeof(x))`; FlatPPL data are Float64, Int or " *
    "Bool scalars or vectors, Float64 or Int matrices, vectors of Float64 vectors or of nonempty Int " *
    "vectors, or cell shapes of rank zero or one"))

# The parts of a value that the program holds as a record, as ReactiveKernels
# names them (`_FlatPPL.bind_input!`): the fields of a named tuple or an
# immutable struct, and `v1`, `v2`, ... for the entries of a tuple or of a
# vector of structs. `nothing` for a number or an array.
function _flatppl_parts(y)
    F = ReactiveKernels._FlatPPL
    F.is_structured(y) &&
        return Pair{Symbol,Any}[n => getfield(y, n) for n in fieldnames(typeof(y))]
    y isa Tuple && !F.is_constant(y) || y isa Vector && !isempty(y) &&
        !(eltype(y) <: Union{Real,AbstractArray,Tuple}) &&
        all(z -> F.is_structured(ReactiveKernels._flatppl_input(z)), y) || return nothing
    return Pair{Symbol,Any}[Symbol(:v, j) => z for (j, z) in enumerate(y)]
end

# How the program binds one input: the `domain` and `value` of its data field
# (`nothing` if its text needs no data), the `text` that stands for it in the
# entry's call, and the parts left `out` of a record, each with the reason.
struct _FlatPPLBinding
    domain::Union{Nothing,String}
    value::Any
    text::String
    out::Vector{Pair{String,String}}
end
# FlatPPL fixes array sizes when it compiles and reads data later, so a scalar
# integer in a record is a value the model is loaded with, beside the parts read
# from data: `record(x = bound.d1_table.x, rows = n_d1_table_rows)`.
function _flatppl_binding(input, x, path, sizes = nothing)
    y = ReactiveKernels._flatppl_input(x)
    parts = _flatppl_parts(y)
    if parts === nothing
        domain, value = _flatppl_data(input, y, chopprefix(path, "bound."), sizes)
        return _FlatPPLBinding(domain, value, path, Pair{String,String}[])
    end
    domains, texts, out = (Pair{String,String}[] for _ in 1:3)
    values = Dict{String,Any}()
    for (part, z) in parts
        name = String(part)
        if !ReactiveKernels._FlatPPL.has_field_name(part)
            push!(out, name => "FlatPPL cannot spell this name")
            continue
        end
        w = ReactiveKernels._flatppl_input(z)
        if w isa Int
            push!(texts, name => _flatppl_size!(sizes, chopprefix("$path.$name", "bound."), w))
            continue
        end
        b = try
            _flatppl_binding("$input.$name", z, "$path.$name", sizes)
        catch e
            e isa ContractValidationError || rethrow()
            push!(out, name => e.message)
            continue
        end
        push!(texts, name => b.text)
        append!(out, ("$name.$below" => why for (below, why) in b.out))
        b.domain === nothing && continue
        push!(domains, name => b.domain)
        values[name] = b.value
    end
    text = all(((name, t),) -> t == "$path.$name", texts) ? path : "record($(_flatppl_record(texts)))"
    isempty(domains) && return _FlatPPLBinding(nothing, nothing, text, out)
    return _FlatPPLBinding("cartprod($(_flatppl_record(domains)))", values, text, out)
end
# A part without a FlatPPL form is refused only where the program reads it.
function _flatppl_check_read(src, input, b::_FlatPPLBinding)
    port = "port$(findfirst(==(input), src.inputs))"
    for (part, why) in b.out
        occursin(Regex("\\b\\Q$port.$part\\E\\b"), src.text) && throw(ContractValidationError(
            "[flatppl] the program reads `$part` of input $input, which it cannot hold: " *
            chopprefix(why, "[flatppl] ")))
    end
end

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

# The row count of bound values (`_observation_rows`), read from the value that
# has the rows. A number has one row. Other values keep their own translation.
_flatppl_rows(x::ReactiveKernels._FlatPPL.MatrixTerm) = x.rows
_flatppl_rows(x::ReactiveKernels._FlatPPL.Term) = x.mapped ? nothing : something(x.n, 1)
_flatppl_rows(x) = nothing
function ReactiveKernels._flatppl_function_call(ctx, ::typeof(_observation_rows), args)
    F = ReactiveKernels._FlatPPL
    counts = map(_flatppl_rows, args)
    any(isnothing, counts) && return nothing
    n = maximum(counts; init = 1)
    all(c -> c == 1 || c == n, counts) || return nothing
    i = findfirst(j -> counts[j] == n && !(args[j] isa F.Term && args[j].n === nothing), eachindex(args))
    i === nothing && return F.Term("1", Int, nothing, (1, 1))
    x = args[i]
    return F.Term(x isa F.MatrixTerm ? "lengthof($x[:, 1])" : "lengthof($x)", Int, nothing, (n, n))
end

# A location with one real entry per row is that location (`_ppl_rows`). The
# program is written for these sizes, so the comparison is settled here. Any
# other location keeps the translation of the call.
function ReactiveKernels._flatppl_function_call(ctx, ::typeof(_ppl_rows), args)
    x, n = args
    rows = _flatppl_known_int(n)
    return rows !== nothing && _flatppl_real_vector(x, rows) ? x : nothing
end

# A reference-coded categorical observation (`_ppl_categorical_logit_logdensity`):
# its class's logit minus the log-sum-exp, over the logits after the zero
# reference. The classes are bound data, so the range check is settled here for
# every observation and no index is clamped; FlatPPL refuses an index beyond the
# vector if the data change. In a broadcast, FlatPPL's own
# `Categorical(softmax(logits))` gives -Inf once a probability underflows.
function ReactiveKernels._flatppl_function_call(ctx,
        ::typeof(_ppl_categorical_logit_logdensity), args)
    F = ReactiveKernels._FlatPPL
    y, x = args
    y isa F.Term && y.element === Int && y.n === nothing && y.bounds !== nothing &&
        x isa F.Term && x.n !== nothing && x.n > 0 && _flatppl_real_vector(x, x.n) ||
        return nothing
    lo, hi = y.bounds
    1 <= lo && hi <= x.n + 1 || throw(ContractValidationError(
        "[flatppl] a categorical response has classes from $lo to $hi, outside its " *
        "$(x.n + 1) classes: its density is zero at every point"))
    id = _flatppl_definition!(ctx, :categorical_logit, ("y", "x"),
        "cat([0.0], x)[y] - logsumexp(cat([0.0], x))")
    return F.Term("$id($y, $x)", Float64)
end

# A conditioned scalar's value (`_conditioned_scalar_value`) is the number bound
# to it.
ReactiveKernels._flatppl_function_call(ctx, ::typeof(_conditioned_scalar_value), args) =
    only(args)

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

# RKPPL's LKJ chart in FlatPPL (`_flatppl_lkj_entries`), for a factor whose
# size `K` is known at binding: its log diagonal (`_ppl_lkj_logdiagonal`), the
# factor (`_ppl_lkj_lower`, `_ppl_lkj_upper`), the chart's weights and
# log-Jacobian (`_ppl_lkj_weights`, `_ppl_lkj_logjac`) and the density on the
# log diagonal at a literal shape (`_ppl_lkj_logdiagonal_density`). Their
# Julia bodies are loops. A call of other sizes or a shape that is not a
# number keeps its own translation.
_flatppl_known_int(x) = x isa Integer ? Int(x) :
    x isa ReactiveKernels._FlatPPL.Term && x.element === Int && x.n === nothing &&
        x.bounds !== nothing && first(x.bounds) == last(x.bounds) ? first(x.bounds) : nothing
_flatppl_real_vector(x, n) = x isa ReactiveKernels._FlatPPL.Term && x.element === Float64 &&
    !x.mapped && x.n == n
# The size of a factor of `P` packed coordinates `u`, or `nothing`.
function _flatppl_lkj_size(u, K, P)
    k, p = _flatppl_known_int(K), _flatppl_known_int(P)
    (k === nothing || p === nothing || k < 1 || p != k * (k - 1) ÷ 2) && return nothing
    _flatppl_real_vector(u, p) || return nothing
    return k
end
function _flatppl_definition!(ctx, kind, formals, body)
    id = "$(ctx.name)_$(kind)$(length(ctx.definitions) + 1)"
    push!(ctx.definitions, "$id($(join(formals, ", "))) = $body")
    return id
end
function ReactiveKernels._flatppl_function_call(ctx, ::typeof(_ppl_lkj_logdiagonal), args)
    F = ReactiveKernels._FlatPPL
    u, K, P = args
    k = _flatppl_lkj_size(u, K, P)
    k === nothing && return nothing
    ld = _flatppl_lkj_logdiagonal(k, "u")
    id = _flatppl_definition!(ctx, :lkj_logdiagonal, ("u",), "[$(join(ld.(1:k), ", "))]")
    return F.Term("$id($u)", Float64, k)
end
for (f, lower) in ((_ppl_lkj_lower, true), (_ppl_lkj_upper, false))
    @eval function ReactiveKernels._flatppl_function_call(ctx, ::typeof($f), args)
        F = ReactiveKernels._FlatPPL
        u, ld, K, P = args
        k = _flatppl_lkj_size(u, K, P)
        k === nothing || _flatppl_real_vector(ld, k) || return nothing
        values = "[$(join(_flatppl_lkj_entries(k, $lower, "u", j -> "ld[$j]"), ", "))]"
        id = _flatppl_definition!(ctx, :lkj_factor, ("u", "ld"), values)
        # Column-major entries as a matrix, as ReactiveKernels stacks one.
        return F.stack_columns(F.Term("$id($u, $ld)", Float64, k * k),
            F.Term(string(k), Int, nothing, (k, k)), k, k, Matrix{Float64})
    end
end
function ReactiveKernels._flatppl_function_call(ctx, ::typeof(_ppl_lkj_weights), args)
    F = ReactiveKernels._FlatPPL
    k, p = _flatppl_known_int.(args)
    (k === nothing || p === nothing || k < 2 || p != k * (k - 1) ÷ 2) && return nothing
    w = [_flatppl_number((j - i + 1) / 2) for j in 2:k for i in 1:j - 1]
    return F.Term("[$(join(w, ", "))]", Float64, p)
end
function ReactiveKernels._flatppl_function_call(ctx, ::typeof(_ppl_lkj_logjac), args)
    F = ReactiveKernels._FlatPPL
    u, w = args
    u isa F.Term && u.n !== nothing && u.n > 0 && _flatppl_real_vector(u, u.n) &&
        _flatppl_real_vector(w, u.n) || return nothing
    terms = ("w[$p] * $(_flatppl_logcosh("u[$p]"))" for p in 1:u.n)
    id = _flatppl_definition!(ctx, :lkj_logjac, ("u", "w"), "(-2.0 * ($(join(terms, " + "))))")
    return F.Term("$id($u, $w)", Float64)
end
function ReactiveKernels._flatppl_function_call(ctx,
        ::typeof(_ppl_lkj_logdiagonal_density), args)
    F = ReactiveKernels._FlatPPL
    ld, K, eta, normalizer = args
    k = _flatppl_known_int(K)
    # ReactiveKernels names a real number of the program, `bound.model_c3`.
    e = eta isa Real ? eta : F.literal_value(ctx, eta)
    (k === nothing || e === nothing || !(isfinite(e) && e > 0)) && return nothing
    _flatppl_real_vector(ld, k) || return nothing
    c = normalizer isa Real ? _flatppl_number(normalizer) :
        normalizer isa F.Term && normalizer.element === Float64 && normalizer.n === nothing ?
        "c" : return nothing
    terms = ("$(_flatppl_number(Float64(k - i + 2e - 2))) * ld[$i]" for i in 2:k)
    id = _flatppl_definition!(ctx, :lkj_density, ("ld", "c"), "($c" * join(" + " * t for t in terms) * ")")
    return F.Term("$id($ld, $normalizer)", Float64)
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
