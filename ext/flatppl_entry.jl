# FlatPPL: the same bound entry that `cpp_source` and `jax_source` translate,
# written as a core FlatPPL program. ReactiveKernels translates the entry's
# graph (`ReactiveKernels.flatppl_source(::Plan, inputs)`); this file selects
# the cut, supplies its data and assembles the program around it.

function ReactiveKernels.Emission.emission(::ReactiveKernelsFlatPPL.FlatPPLTarget,
        ::typeof(ReactiveKernels.flatppl_source), built::NamedTuple, plan::StructuralPlan;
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
    entry, _ = _cpp_entry_plan(built, plan, want, (), records)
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
        rkppl = string(pkgversion(ReactiveKernelsPPL)), want = string(want),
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
        input_parts(translate_input(v)) === nothing || push!(records, nm => v)
    end
    append!(records, _flatppl_scalar_shapes(built, plan, data))
    return merge(data, (; records...)), Tuple(first.(records))
end

# The shapes of every cell latent that is one number per index, such as
# `z[i] .~ Normal.(loc[i], 1)` with a number `loc[i]`. Each shape is the empty
# tuple. It holds no number, so `ReactiveKernels.data_split` prepares no column
# of them, and the program would compute them from the arguments' axes. They
# are data here, like the widths of vector latents.
function _flatppl_scalar_shapes(built, plan, data)
    ports = getfield(built.spec, :ports)
    names = Symbol[]
    for r in getfield(built.spec, :graph).recipes
        src = r.source
        Meta.isexpr(src, :call) || continue
        f = src.args[1]
        f = f isa GlobalRef && isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : f
        f === _ppl_cell_latent_shapes || continue
        append!(names, (o.name for o in r.outputs
            if haskey(ports, o.name) && !haskey(data, o.name)))
    end
    unique!(names)
    return Pair{Symbol,Any}[nm => v for (nm, v) in zip(names, _folded_values(built, plan, names))
        if v isa AbstractVector{Tuple{}} && !isempty(v)]
end

# The inputs of `entry` that are real data. ReactiveKernels settles the checks
# that read them with their values; it needs no such statement for integers and
# flags, and takes none for a real matrix or ragged cells.
_flatppl_fixed(entry, data) = Tuple(v.name for v in entry.have
    if haskey(data, v.name) && _flatppl_fixes(translate_input(data[v.name])))
_flatppl_fixes(y) = y isa Union{Float64,Vector{Float64}} || input_parts(y) !== nothing

# A FlatPPL identifier for an entry input. Two names can give the same
# identifier, so each starts with the input's number.
_flatppl_field(input::Symbol, i::Int) = "d$(i)_" * _flatppl_identifier(input)
# A generated name such as `##plate_argument#123` ends in a number that is new
# in every session. It is left out, so that a model has the same text each time.
_flatppl_identifier(name::Symbol) =
    replace(replace(String(name), r"^##(.+)#\d+$" => s"\1"), r"[^A-Za-z0-9_]" => "_")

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
# Integer cells, such as counts per group or a cell latent's positions in its
# block, are ReactiveKernels' segment record, with each entry's cell. Counts can
# have empty cells. ReactiveKernels refuses an empty cell of positions.
function _flatppl_data(input, x::AbstractVector{<:AbstractVector{Int}}, owner, sizes)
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
# one value from each block (`cell_block`).
function _flatppl_data(input, x::AbstractVector{Tuple{}}, owner, sizes)
    isempty(x) && throw(ContractValidationError("[flatppl] input $input is empty"))
    (_flatppl_cartpow(sizes, owner, "nonnegintegers", size(x)), length.(x))
end
_flatppl_data(input, x, owner, sizes) = throw(ContractValidationError(
    "[flatppl] input $input is a `$(typeof(x))`; FlatPPL data are Float64, Int or " *
    "Bool scalars or vectors, Float64 or Int matrices, vectors of Float64 or Int " *
    "vectors, or cell shapes of rank zero or one"))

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
    y = translate_input(x)
    parts = input_parts(y)
    if parts === nothing
        domain, value = _flatppl_data(input, y, chopprefix(path, "bound."), sizes)
        return _FlatPPLBinding(domain, value, path, Pair{String,String}[])
    end
    domains, texts, out = (Pair{String,String}[] for _ in 1:3)
    values = Dict{String,Any}()
    for (part, z) in parts
        name = String(part)
        if !is_field_name(part)
            push!(out, name => "FlatPPL cannot spell this name")
            continue
        end
        w = translate_input(z)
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
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_cell_blocks), args) =
    ReactiveKernelsFlatPPL.block_ranges(ctx, only(args))
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_cell_latent_block), args) =
    ReactiveKernelsFlatPPL.cell_block(args...)
# Where a cell's observed `@scan` ends: at the length of the array it observes.
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_observed_scan_cell_end), args) = first(args)
# A cell latent's packed total (`_ppl_cell_latent_size`) is its last offset:
# the offsets read at their length, as ReactiveKernels translates `length` and
# a checked index. Binding counts the offsets up from zero by the cells' sizes
# (`_ppl_cell_latent_offsets`), so the last is the largest, the upper bound
# ReactiveKernels reads from the data: the total is that number, which sizes
# the latent's packed slice. Offsets in any other form keep the translation
# of the call.
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_cell_latent_size), args)
    F = ReactiveKernelsFlatPPL
    x = only(args)
    x isa F.Operand && x.element === Int && !x.mapped && x.n !== nothing && x.n >= 1 &&
        x.bounds !== nothing && first(x.bounds) == 0 || return nothing
    last_offset = F.gather(x, F.Operand("lengthof($x)", Int, nothing, (x.n, x.n)))
    total = last(x.bounds)
    return F.Operand(last_offset.code, Int, nothing, (total, total))
end
# A response's rows of a value (`_ppl_range_values`): a number has no rows and
# is shared, and ReactiveKernels reads a cell value or a vector per cell at
# the positions. Any other value keeps the translation of the gather itself.
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_range_values), args)
    F = ReactiveKernelsFlatPPL
    x, i = args
    (x isa Number || x isa F.Operand && x.n === nothing) && return x
    (x isa F.CellOperand || i isa F.CellOperand ||
        x isa F.Operand && x.element === Vector{Float64}) || return nothing
    F.read_index(ctx, x, i)
end

# The row count of bound values (`_observation_rows`), read from the value that
# has the rows. A number has one row. Other values keep their own translation.
_flatppl_rows(x::ReactiveKernelsFlatPPL.MatrixOperand) = x.rows
_flatppl_rows(x::ReactiveKernelsFlatPPL.Operand) = x.mapped ? nothing : something(x.n, 1)
_flatppl_rows(x) = nothing
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_observation_rows), args)
    F = ReactiveKernelsFlatPPL
    counts = map(_flatppl_rows, args)
    any(isnothing, counts) && return nothing
    n = maximum(counts; init = 1)
    all(c -> c == 1 || c == n, counts) || return nothing
    i = findfirst(j -> counts[j] == n && !(args[j] isa F.Operand && args[j].n === nothing), eachindex(args))
    i === nothing && return F.Operand("1", Int, nothing, (1, 1))
    x = args[i]
    return F.Operand(x isa F.MatrixOperand ? "lengthof($x[:, 1])" : "lengthof($x)", Int, nothing, (n, n))
end

# A location with one real entry per row is that location (`_ppl_rows`). The
# program is written for these sizes, so the comparison is settled here. Any
# other location keeps the translation of the call.
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_rows), args)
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
function ReactiveKernelsFlatPPL.translate_call(ctx,
        ::typeof(_ppl_categorical_logit_logdensity), args)
    F = ReactiveKernelsFlatPPL
    y, x = args
    y isa F.Operand && y.element === Int && y.n === nothing && y.bounds !== nothing &&
        x isa F.Operand && x.n !== nothing && x.n > 0 && _flatppl_real_vector(x, x.n) ||
        return nothing
    lo, hi = y.bounds
    1 <= lo && hi <= x.n + 1 || throw(ContractValidationError(
        "[flatppl] a categorical response has classes from $lo to $hi, outside its " *
        "$(x.n + 1) classes: its density is zero at every point"))
    id = _flatppl_definition!(ctx, :categorical_logit, ("y", "x"),
        "cat([0.0], x)[y] - logsumexp(cat([0.0], x))")
    return F.Operand("$id($y, $x)", Float64)
end

# An observed `MvNormal` or `MvNormalCholesky` is FlatPPL's own `MvNormal`, which
# factors the covariance itself. So the matrix stays as it is where Julia factors
# it, and the shapes that Julia compares before a plate are compared where the
# density is written, because a program is written for one size of each array.
const _FlatPPLFactored = Union{typeof(_ppl_factored_covariance),typeof(_ppl_factored_cholesky)}
ReactiveKernelsFlatPPL.translate_call(ctx, ::_FlatPPLFactored, args) = only(args)
ReactiveKernelsFlatPPL.translate_call(ctx,
        ::Union{typeof(_ppl_broadcast_shape_and_width),typeof(_ppl_shared_shape_and_width),
            typeof(_ppl_factor_mvnormal_shared),typeof(_ppl_factor_mvnormal_cholesky_shared)},
        args) = ()
ReactiveKernelsFlatPPL.translate_call(ctx,
        ::Union{typeof(_ppl_prepare_mvnormal_shared),typeof(_ppl_prepare_mvnormal_cholesky_shared)},
        args) = args[3]
# Whether a matrix is what the law takes. FlatPPL's `MvNormal` averages the two
# triangles of its covariance, and a product `L * transpose(L)` is a covariance
# for other factors too. Julia refuses those (`_is_covariance`,
# `_is_cholesky_factor`), so the program checks the same.
function _flatppl_mvnormal_matrix!(ctx, cholesky::Bool)
    helper! = ReactiveKernelsFlatPPL.helper!
    if !cholesky
        row = helper!(ctx, :mvnormal_symmetric_row) do id
            "$id(m, i) = lall(abs.(m[i, :] - m[:, i]) .<= 1.0e-8)"
        end
        return helper!(ctx, :mvnormal_covariance) do id
            "$id(m) = lall($row.([m], indicesof(m[:, 1]))) && " *
                "lall(0.0 .< diag(lower_cholesky(m), 0))"
        end
    end
    row = helper!(ctx, :mvnormal_lower_row) do id
        "$id(m, i) = lall(iszero.(m[i, :]) .|| (indicesof(m[i, :]) .<= i)) && (0.0 < m[i, i])"
    end
    return helper!(ctx, :mvnormal_factor) do id
        "$id(m) = lall($row.([m], indicesof(m[:, 1]))) && isfinite(sum(0.0 .* m))"
    end
end
# The density is `-inf` where Julia refuses the matrix. The law then gets an
# identity: FlatPPL evaluates both arms and stops at an invalid covariance.
function _flatppl_mvnormal(ctx, y, mu, S, cholesky::Bool)
    F = ReactiveKernelsFlatPPL
    family, matrix = cholesky ? ("MvNormalCholesky", "factor") : ("MvNormal", "covariance")
    S isa F.MatrixOperand && all(x -> x isa F.Operand && x.n !== nothing &&
        _flatppl_real_vector(x, x.n), (y, mu)) || F.refuse("`$family` of these operands")
    mu.n == y.n && S.rows == S.cols == y.n || throw(DimensionMismatch("$family observes a " *
        "vector of length $(y.n), but its mean has length $(mu.n) and its $matrix has size " *
        "$((S.rows, S.cols))"))
    valid = _flatppl_mvnormal_matrix!(ctx, cholesky)
    columns = F.helper!(id -> "$id(m) = rowstack([indicesof(m[1, :])])", ctx, :mvnormal_columns)
    checked = F.helper!(ctx, :mvnormal_checked) do id
        "$id(y, mean, cov, ok) = ifelse(ok, logdensityof(MvNormal(mean, ifelse.(ok, cov, " *
            "ifelse.(transpose($columns(cov)) .== $columns(cov), 1.0, 0.0))), y), -inf)"
    end
    law = F.helper!(ctx, cholesky ? :mvnormal_cholesky : :mvnormal) do id
        "$id(y, mean, m) = $checked(y, mean, $(cholesky ? "m * transpose(m)" : "m"), $valid(m))"
    end
    return F.Operand("$law($y, $mu, $S)", Float64)
end
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_mvnormal_logdensity), args) =
    _flatppl_mvnormal(ctx, args..., false)
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_mvnormal_cholesky_logdensity), args) =
    _flatppl_mvnormal(ctx, args..., true)
# One law for every observation is a record of its mean and its matrix, which a
# plate passes to each of its cells.
_flatppl_mvnormal_law(args, matrix) = ReactiveKernelsFlatPPL._FlatPPL.Record(
    NamedTuple{(:mean, matrix)}((args[1], args[2])), _PreparedMvNormalLaw)
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_mvnormal_observation), args) =
    _flatppl_mvnormal_law(args, :covariance)
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_mvnormal_cholesky_observation), args) =
    _flatppl_mvnormal_law(args, :factor)
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_preconstructed_logdensity), args)
    y, law = args
    law isa ReactiveKernelsFlatPPL._FlatPPL.Record && law.julia_type === _PreparedMvNormalLaw ||
        return nothing
    cholesky = haskey(law.fields, :factor)
    matrix = cholesky ? law.fields.factor : law.fields.covariance
    return _flatppl_mvnormal(ctx, y, law.fields.mean, matrix, cholesky)
end

# A conditioned scalar's value (`_conditioned_scalar_value`) is the number bound
# to it.
ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_conditioned_scalar_value), args) =
    only(args)

# RKPPL's `logistic` (`_ppl_logistic`), which picks a stable form by the
# sign of its argument, is FlatPPL's `invlogit` of a real number. Any other
# argument keeps the translation of the call.
function ReactiveKernelsFlatPPL.translate_call(ctx,
        ::typeof(PPLGeneratedModels._ppl_logistic), args)
    F = ReactiveKernelsFlatPPL
    x = only(args)
    x isa F.Operand && x.element === Float64 && x.n === nothing || return nothing
    return F.Operand("invlogit($x)", Float64)
end

# Check the bound shapes against the packed LKJ chart. Only the operands
# themselves supply sizes in the emitted program.
_flatppl_known_int(x) = x isa Integer ? Int(x) :
    x isa ReactiveKernelsFlatPPL.Operand && x.element === Int && x.n === nothing &&
        x.bounds !== nothing && first(x.bounds) == last(x.bounds) ? first(x.bounds) : nothing
_flatppl_real_vector(x, n) = x isa ReactiveKernelsFlatPPL.Operand && x.element === Float64 &&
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
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_lkj_logdiagonal), args)
    F = ReactiveKernelsFlatPPL
    u, K, P = args
    k = _flatppl_lkj_size(u, K, P)
    k === nothing && return nothing
    chart = _flatppl_lkj_chart!(ctx)
    diagonal = _flatppl_lkj_diagonal!(ctx)
    return F.Operand("$diagonal($chart($u).ld, indicesof(zeros($K)))", Float64, k)
end
for (f, lower) in ((_ppl_lkj_lower, true), (_ppl_lkj_upper, false))
    @eval function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof($f), args)
        F = ReactiveKernelsFlatPPL
        u, ld, K, P = args
        k = _flatppl_lkj_size(u, K, P)
        k !== nothing && _flatppl_real_vector(ld, k) || return nothing
        chart = _flatppl_lkj_chart!(ctx)
        factor = _flatppl_lkj_factor!(ctx)
        upper = "$factor($chart($u).v, $ld)"
        return F.MatrixOperand($lower ? "transpose($upper)" : upper, k, k, Matrix{Float64}, nothing)
    end
end
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_lkj_weights), args)
    F = ReactiveKernelsFlatPPL
    k, p = _flatppl_known_int.(args)
    (k === nothing || p === nothing || k < 2 || p != k * (k - 1) ÷ 2) && return nothing
    # The weights depend only on the block positions. The chart at the
    # origin gives them independently of the sampler input.
    chart = _flatppl_lkj_chart!(ctx)
    return F.Operand("$chart(zeros($(last(args)))).weight", Float64, p)
end
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_ppl_lkj_logjac), args)
    F = ReactiveKernelsFlatPPL
    u, w = args
    u isa F.Operand && u.n !== nothing && u.n > 0 && _flatppl_real_vector(u, u.n) &&
        _flatppl_real_vector(w, u.n) || return nothing
    id = _flatppl_lkj_logjac!(ctx)
    return F.Operand("$id($u, $w)", Float64)
end
function ReactiveKernelsFlatPPL.translate_call(ctx,
        ::typeof(_ppl_lkj_logdiagonal_density), args)
    F = ReactiveKernelsFlatPPL
    ld, K, eta, normalizer = args
    k = _flatppl_known_int(K)
    e = eta isa Real ? eta : F.literal(ctx, eta)
    (k === nothing || e === nothing || !(isfinite(e) && e > 0)) && return nothing
    _flatppl_real_vector(ld, k) || return nothing
    normalizer isa Real || (normalizer isa F.Operand && normalizer.element === Float64 &&
        normalizer.n === nothing) || return nothing
    # Only entries 2:K contribute. Keep both eta and the normalizer as
    # arguments, including when RK supplies them as fields of the data.
    id = _flatppl_definition!(ctx, :lkj_density, ("ld", "eta", "c", "i"),
        "c + sum(((lengthof(ld) .- i) .+ (2.0 * eta - 2.0)) .* ld[i])")
    return F.Operand("$id($ld, $eta, $normalizer, indicesof(zeros($K - 1)) .+ 1)", Float64)
end

# With a data shape the native caller guards this sum and adds its
# normalizer separately. RK passes ones for all operands in the inactive
# arm, including K. Iterate over the diagonal's fixed axis and select 2:K
# by value, so K = 1 gives a finite zero with zero derivatives.
ReactiveKernelsFlatPPL.valid_in_arm(ctx, ::typeof(_ppl_lkj_logdiagonal_logprior)) = true
function ReactiveKernelsFlatPPL.translate_call(ctx,
        ::typeof(_ppl_lkj_logdiagonal_logprior), args)
    F = ReactiveKernelsFlatPPL
    ld, K, eta = args
    ld isa F.Operand && ld.n !== nothing && _flatppl_real_vector(ld, ld.n) || return nothing
    K isa F.Operand && K.element === Int && K.n === nothing &&
        K.bounds !== nothing && last(K.bounds) <= ld.n || return nothing
    eta isa F.Operand && eta.element in (Float64, Int) && eta.n === nothing || return nothing
    id = _flatppl_definition!(ctx, :lkj_logprior, ("ld", "k", "eta", "i"),
        "sum(ifelse.((1 .< i) .&& (i .<= k), ((k .- i) .+ (2.0 * eta - 2.0)) .* ld, 0.0))")
    return F.Operand("$id($ld, $K, $eta, indicesof($ld))", Float64)
end

# An undotted constructor's argument, or the value an undotted univariate
# factor scores, is a number (`_one_distribution_argument`): the term passes
# unchanged, and an array is refused by the message lowering wrote.
function ReactiveKernelsFlatPPL.translate_call(ctx, ::typeof(_one_distribution_argument),
        args)
    v = first(args)
    v isa ReactiveKernelsFlatPPL.Operand && v.element in (Int, Float64) &&
        (v.n === nothing || v.mapped) && return v
    refusal = length(args) == 2 && args[2] isa Symbol ? args[2] : nothing
    shown = v isa ReactiveKernelsFlatPPL.Operand ?
        (v.n === nothing ? "a `$(v.element)`" : "$(v.n) values") : "not a number"
    refusal === nothing || throw(ContractValidationError("$refusal (it is $shown)"))
    throw(ContractValidationError(
        "an undotted distribution constructor is one distribution for every " *
        "element, and its arguments are numbers; this one is $shown. " *
        "Broadcast the constructor (`D.(args...)`) to read it per element"))
end
