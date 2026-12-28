# Portable C++ of built `@rkppl` programs (snag `rkppl-portable-c-480e6ade`,
# decision `0iahc5y`). As `jax_source(built, plan)` does for JAX, the program
# is translated over the sampler boundary (`_query_have`) and the data stay
# inputs, so one source serves every binding of the program. An entry takes the
# model's own data names. The split into a once-per-data-set preparation entry
# (`want = :data`) and parameter-dependent entries delegates to
# `ReactiveKernels.data_split` (snag `cpp-entry-gradie-35444b0c`, decision
# `07f4ibi`): binding-derived values (`keep`) plus data-only arrays and looped
# values across the graph (including submodels, called kernels, likelihood
# normalizer sums and Dirichlet prior terms) are prepared once per data set and
# taken as constant inputs by every other entry.

ReactiveKernels.Emission.emission(::ReactiveKernelsCpp.CppTarget, ::typeof(ReactiveKernels.cpp_source),
        built::NamedTuple, plan::StructuralPlan; want = :sampler,
        name = :kernel, runtime = :portable, gradient = (), have = ()) =
    # Translation can inspect bindings just installed by the caller.
    ReactiveKernels.Emission.in_latest_world(String) do
        _cpp_source_of(built, plan, want, name, runtime, gradient, have)
    end

ReactiveKernels.Emission.emission(::ReactiveKernelsCpp.CppTarget, ::typeof(ReactiveKernels.cpp_entry),
        built::NamedTuple, plan::StructuralPlan; want = :sampler,
        name = :kernel, gradient = (), have = ()) =
    ReactiveKernels.Emission.in_latest_world(ReactiveKernels.CppEntry) do
        ports = ReactiveKernelsCpp.gradient_ports(gradient)
        entry, types = _cpp_entry_plan(built, plan, want, ports, have)
        ReactiveKernels.cpp_entry(entry; types, name, gradient = ports)
    end

function _cpp_source_of(built, plan, want, name, runtime, gradient, have)
    ports = ReactiveKernelsCpp.gradient_ports(gradient)
    entry, types = _cpp_entry_plan(built, plan, want, ports, have)
    ReactiveKernels.cpp_source(entry; types, name, runtime, gradient = ports)
end

# A per-element bound whose size differs from its declared array's
# (`_array_prior_cells`): the dimension error, status 1
# (`std::invalid_argument` in the exception runtime), where native evaluation
# throws a `DimensionMismatch`. The message names no sizes, which the C++
# message does not format.
ReactiveKernelsCpp.translate_call(ctx, ::typeof(_array_prior_cells_mismatch), args) =
    ReactiveKernelsCpp.throw!(ctx, Any[ReactiveKernelsCpp.exception(ctx, DimensionMismatch,
        Any[ReactiveKernelsCpp.literal(ctx, "a per-element prior argument does not match " *
            "the size of its array")])])

# The length check of a multivariate slice prior's vector argument
# (`_check_slice_vector_arg`), such as a Dirichlet's concentration: a vector
# shared by every slice must have the slices' length, else the dimension error
# as above. An argument given per slice is not translated yet.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_check_slice_vector_arg), args)
    length(args) == 4 || ReactiveKernelsCpp.refuse(ctx, "`_check_slice_vector_arg` takes four operands")
    a = ReactiveKernelsCpp.value(ctx, args[2])
    a.T <: AbstractVector || ReactiveKernelsCpp.refuse(ctx, "a multivariate slice prior's ",
        "argument given per slice (", a.T, ") is not translated yet; a vector shared by every slice is")
    k = ReactiveKernelsCpp.value(ctx, args[4])
    message = ReactiveKernelsCpp.string_literal("a slice prior's vector argument does not " *
        "have the length of its slices")
    ReactiveKernelsCpp.guard!(ctx, "rk_cpp::length($(a.code)) != $(k.code)", 1,
        "std::invalid_argument($message)")
    ReactiveKernelsCpp.Operand("", Nothing)
end

# Plain helpers of this package, each translated from the method's own
# definition, as RK translates another package's plain helper
# (`_cpp_lowered_source`), so that definition stays the only one:
# - the inverse links a program computes as values (`p = normcdf.(eta)`);
# - of the multivariate slice densities (src/mv_slices.jl), the slices' number
#   and length, a vector as one row, and the `Float64` methods that hand a solve
#   and its margins to their recorded loops.
const _CppPlainHelper = Union{typeof(PPLGeneratedModels._ppl_logistic),
    typeof(PPLGeneratedModels._ppl_normcdf),
    typeof(_slice_count),typeof(_slice_length),typeof(_slice_rows),
    typeof(_arg_rows),typeof(_row_of),typeof(_lower_solve_rows),typeof(_solved_rows_logpdf),
    typeof(_solved_rows_mvt_logpdf)}
function ReactiveKernelsCpp.translate_call(ctx, f::_CppPlainHelper, args)
    types = ReactiveKernelsCpp.operand_types(args)
    source = all(T -> T isa Type, types) ? ReactiveKernels._lowered_source(f, types) : nothing
    source isa Tuple || ReactiveKernelsCpp.refuse(ctx, source === nothing ?
        "`$f` with operands of types $types is not translated yet" : source)
    return ReactiveKernelsCpp.lowered_call(ctx, f, args, types, source)
end

# The factor of an observed multivariate normal's covariance and whether it has
# one: ReactiveKernels' factorization that answers without an exception. The
# helpers around it (`_ppl_factored_covariance` and kin) are translated from
# their recorded source; the element type they compute in is known here.
ReactiveKernelsCpp.translate_call(ctx, ::typeof(_try_covariance_factor), args) =
    ReactiveKernelsCpp.call(ctx, ReactiveKernels.rk_try_cholesky_lower, args)
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_mv_acc_type), args)
    all(a -> a isa Type, args) ||
        ReactiveKernelsCpp.refuse(ctx, "`_mv_acc_type` takes element types")
    return _mv_acc_type(args...)
end

# A plain numeric C++ input has neither missing values nor a level pool.
# DataAPI.levels therefore sorts the distinct labels. The recorded body of
# _ppl_unique already gives first-occurrence order through RK's unique.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_levels), args)
    labels = ReactiveKernelsCpp.call(ctx, unique, args)
    ReactiveKernelsCpp.call(ctx, sort, Any[labels])
end

# A bound copy is its value (`_bound_value(_rkppl_value_s)` reads `s`).
ReactiveKernelsCpp.translate_call(ctx,
        ::Union{typeof(_bound_value),typeof(_bound_array_value)}, args) =
    ReactiveKernelsCpp.value(ctx, only(args))

# The program's check of its packed point (`_ppl_check_packed`): the length of
# `unconstrained` is the binding's packed total, else the length error
# (status 2; `std::length_error` in the exception runtime), where native
# evaluation throws a `ContractValidationError`.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_check_packed), args)
    point, total = (ReactiveKernelsCpp.value(ctx, a) for a in args)
    ReactiveKernelsCpp.guard!(ctx, "rk_cpp::length($(point.code)) != $(total.code)", 2,
        "std::length_error(\"[layout] packed length differs from the layout total\")")
    ReactiveKernelsCpp.Operand("", Nothing)
end

# The broadcast row count of bound values (`_observation_rows`), read when the
# entry runs, so one source serves every binding: a number has one row, an
# array the length of its first axis, and the rows of several values combine
# as `Base.Broadcast.broadcast_shape` combines their first axes. One row
# yields to the other count and equal counts agree; two different counts,
# neither one, are the dimension error (status 1; `std::invalid_argument` in
# the exception runtime), where native evaluation throws a `DimensionMismatch`.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_observation_rows), args)
    isempty(args) && ReactiveKernelsCpp.refuse(ctx, "`_observation_rows` of no values")
    rows = map(args) do a
        v = ReactiveKernelsCpp.value(ctx, ReactiveKernelsCpp.literal(ctx, a))
        v.T <: Union{Bool,Integer,AbstractFloat} && return "int64_t(1)"
        v.T <: AbstractVector && return "rk_cpp::length($(v.code))"
        v.T <: AbstractMatrix && return ReactiveKernelsCpp.call(ctx, size,
            Any[v, ReactiveKernelsCpp.literal(ctx, Int64(1))]).code
        ReactiveKernelsCpp.refuse(ctx, "the rows of a ", v.T, " are not translated yet; ",
            "of numbers, vectors and matrices they are")
    end
    length(rows) == 1 && return ReactiveKernelsCpp.Operand(only(rows), Int64)
    n = ReactiveKernelsCpp.name!(ctx, :observation_rows)
    ReactiveKernelsCpp.line!(ctx, "int64_t $n = $(first(rows));")
    for r in rows[2:end]
        m = ReactiveKernelsCpp.name!(ctx, :observation_rows_operand)
        ReactiveKernelsCpp.line!(ctx, "const int64_t $m = $r;")
        ReactiveKernelsCpp.guard!(ctx, "$n != $m && $n != 1 && $m != 1", 1,
            "std::invalid_argument(\"arrays could not be broadcast to a common size\")")
        ReactiveKernelsCpp.line!(ctx, "$n = ($n == 1 ? $m : $n);")
    end
    ReactiveKernelsCpp.Operand(n, Int64)
end

# An undotted constructor's argument, or the value an undotted univariate
# factor scores, is a number (`_one_distribution_argument`): a number passes
# unchanged. The emitter reads the value's type, so anything else is refused
# here with the message lowering wrote for the statement, as `jax_source`
# refuses it and native evaluation throws it.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_one_distribution_argument), args)
    value = ReactiveKernelsCpp.value(ctx, ReactiveKernelsCpp.literal(ctx, first(args)))
    value.T <: Number && return value
    refusal = length(args) == 2 ? args[2] : nothing
    refusal isa Symbol && throw(ContractValidationError(string(refusal, " (it is a `", value.T, "`)")))
    throw(ContractValidationError(
        "an undotted distribution constructor is one distribution for every " *
        "element, and its arguments are numbers; this one is a `$(value.T)`. " *
        "Broadcast the constructor (`D.(args...)`) to read it per element"))
end

# A conditioned scalar's value (`_conditioned_scalar_value`): the number its
# input holds. Only binding's absence marker throws there, and an entry's
# caller passes a number.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_conditioned_scalar_value), args)
    length(args) == 1 || ReactiveKernelsCpp.refuse(ctx, "`_conditioned_scalar_value` takes one operand")
    value = ReactiveKernelsCpp.value(ctx, ReactiveKernelsCpp.literal(ctx, only(args)))
    value.T <: Number || ReactiveKernelsCpp.refuse(ctx, "a conditioned scalar of type ",
        value.T, " is not translated; a number is")
    value
end

# A location of unknown shape over its `n` observation rows (`_ppl_rows`), as
# Julia's `ones(n) .* x` gives it: a fresh vector of `Float64`s. A number fills
# the rows; a vector of `n` entries gives its entries, and one of one entry
# fills the rows with it; a vector of another length is the dimension error
# (status 1; `std::invalid_argument` in the exception runtime), where native
# evaluation throws a `DimensionMismatch`.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_rows), args)
    length(args) == 2 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_rows` takes two operands")
    x, n = (ReactiveKernelsCpp.value(ctx, ReactiveKernelsCpp.literal(ctx, a)) for a in args)
    n.T === Int64 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_rows` of ", n.T, " rows is not translated")
    numerical = Union{Bool,Integer,AbstractFloat}
    if x.T <: numerical
        value = x.T === Float64 ? x : ReactiveKernelsCpp.call(ctx, Float64, Any[x])
        return ReactiveKernelsCpp.call(ctx, fill, Any[value, n])
    end
    x.T <: AbstractVector{<:numerical} || ReactiveKernelsCpp.refuse(ctx,
        "the rows of a ", x.T, " location are not translated yet; of a number or a numerical vector they are")
    name(s) = ReactiveKernelsCpp.name!(ctx, s)
    line(s) = ReactiveKernelsCpp.line!(ctx, s)
    v, m, k, r, i = name.((:rows_value, :rows, :rows_value_length, :rows_located, :rows_position))
    line("auto&& $v = $(x.code);")
    line("const int64_t $m = $(n.code);")
    line("const int64_t $k = rk_cpp::length($v);")
    ReactiveKernelsCpp.guard!(ctx, "$k != $m && $k != 1", 1,
        "std::invalid_argument(\"arrays could not be broadcast to a common size\")")
    line("auto $r = rk_cpp::filled<double>($m, 0.0);")
    line("for (int64_t $i = 1; $i <= $m; ++$i) {")
    ReactiveKernelsCpp.store!(ctx, r, i,
        "static_cast<double>(rk_cpp::at($v, $k == 1 ? int64_t(1) : $i))")
    line("}")
    ReactiveKernelsCpp.Operand(r, Vector{Float64}, true)
end

# --- The tables of a plate's cell latents ----------------------------------
#
# A cell latent's coordinates are one packed vector, read at each index of
# its plate through tables computed from the data once per data set
# (`_expand_cell_joint_latents`, src/cell_latent.jl): every index's shape and
# packed size, the offsets of the blocks, the blocks and the packed total.
# Each table is a run-time loop over the plate's indices with the checks
# native evaluation makes, so one source serves every number of indices and
# every shape; `jax_source` prepares the same tables on the host
# (src/jax.jl).

_cpp_cell_operand(ctx, a) = ReactiveKernelsCpp.value(ctx, ReactiveKernelsCpp.literal(ctx, a))
_cpp_cell_extent_type(T) = T in (Int64, Int32)

# Every index's shape of a joint latent (`_ppl_cell_joint_shapes`): its
# geometry's extents there, each a nonnegative integer, else the argument
# error (status 1; `std::invalid_argument` in the exception runtime), where
# native evaluation throws an `ArgumentError`.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_joint_shapes), args)
    length(args) == 3 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_joint_shapes` takes three operands")
    _cpp_cell_shapes(ctx, args[2], args[3])
end

# Every index's dimensions of a dotted or sliced cell latent
# (`_ppl_cell_latent_shapes`), from the column of each index's dimensions:
# with a declared rank, the cells must have it.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_latent_shapes), args)
    length(args) in (2, 3) || ReactiveKernelsCpp.refuse(ctx,
        "`_ppl_cell_latent_shapes` takes two or three operands")
    _cpp_cell_shapes(ctx, args[2], length(args) == 3 ? args[3] : nothing)
end

function _cpp_cell_shapes(ctx, operand, declared)
    cells = _cpp_cell_operand(ctx, operand)
    D = cells.T <: AbstractVector ? eltype(cells.T) : Any
    D isa DataType && D <: Tuple && isconcretetype(D) && all(_cpp_cell_extent_type, fieldtypes(D)) ||
        ReactiveKernelsCpp.refuse(ctx, "a cell latent's shapes from ", cells.T, " are not ",
            "translated; from a vector of tuples of Int64 or Int32 they are")
    N = fieldcount(D)
    if declared !== nothing
        rank = declared isa ReactiveKernelsCpp.Operand ? declared.literal : declared
        rank == N || ReactiveKernelsCpp.refuse(ctx, "a cell latent has ", N,
            " dimensions at every index, its declaration ", something(rank, "a rank read at run time"))
    end
    name(s) = ReactiveKernelsCpp.name!(ctx, s)
    line(s) = ReactiveKernelsCpp.line!(ctx, s)
    c, n, out, k, e = name.((:cell_extents, :cell_count, :cell_shapes, :cell_index, :cell_entry))
    shape = ReactiveKernelsCpp.type_name(NTuple{N,Int})
    line("auto&& $c = $(cells.code);")
    line("const int64_t $n = rk_cpp::length($c);")
    line("auto $out = rk_cpp::filled<$shape>($n, $shape{});")
    line("for (int64_t $k = 1; $k <= $n; ++$k) {")
    line("  const auto $e = rk_cpp::at($c, $k);")
    N == 0 || ReactiveKernelsCpp.guard!(ctx, join(("std::get<$(i - 1)>($e) < 0" for i in 1:N), " || "), 1,
        "std::invalid_argument(\"a cell latent's geometry has a negative extent\")")
    ReactiveKernelsCpp.store!(ctx, out, k, "std::make_tuple(" *
        join(("static_cast<int64_t>(std::get<$(i - 1)>($e))" for i in 1:N), ", ") * ")")
    line("}")
    ReactiveKernelsCpp.Operand(out, Vector{NTuple{N,Int}}, true)
end

# The offsets of a joint latent's blocks (`_ppl_cell_joint_offsets`):
# `[0; cumsum(sizes)]`, each size a nonnegative integer, else the argument
# error as above.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_joint_offsets), args)
    length(args) == 2 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_joint_offsets` takes two operands")
    sizes = _cpp_cell_operand(ctx, args[2])
    sizes.T <: AbstractVector && _cpp_cell_extent_type(eltype(sizes.T)) ||
        ReactiveKernelsCpp.refuse(ctx, "a cell latent's offsets from ", sizes.T, " are not ",
            "translated; from a vector of Int64 or Int32 they are")
    name(s) = ReactiveKernelsCpp.name!(ctx, s)
    line(s) = ReactiveKernelsCpp.line!(ctx, s)
    s, n, out, k, m = name.((:cell_sizes, :cell_count, :cell_offsets, :cell_index, :cell_size))
    line("auto&& $s = $(sizes.code);")
    line("const int64_t $n = rk_cpp::length($s);")
    line("auto $out = rk_cpp::filled<int64_t>($n + 1, int64_t(0));")
    line("for (int64_t $k = 1; $k <= $n; ++$k) {")
    line("  const int64_t $m = static_cast<int64_t>(rk_cpp::at($s, $k));")
    ReactiveKernelsCpp.guard!(ctx, "$m < 0", 1,
        "std::invalid_argument(\"a cell latent's geometry has a negative packed dimension\")")
    ReactiveKernelsCpp.store!(ctx, out, "$k + 1", "rk_cpp::at($out, $k) + $m")
    line("}")
    ReactiveKernelsCpp.Operand(out, Vector{Int64}, true)
end

# Every index's block of the packed vector (`_ppl_cell_blocks`):
# `(offsets[k] + 1):offsets[k + 1]`.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_blocks), args)
    length(args) == 1 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_blocks` takes one operand")
    offsets = _cpp_cell_operand(ctx, only(args))
    offsets.T <: AbstractVector{Int64} || ReactiveKernelsCpp.refuse(ctx, "a cell latent's ",
        "blocks from ", offsets.T, " are not translated; from a vector of Int64 they are")
    name(s) = ReactiveKernelsCpp.name!(ctx, s)
    line(s) = ReactiveKernelsCpp.line!(ctx, s)
    o, n, out, k = name.((:cell_offsets, :cell_count, :cell_blocks, :cell_index))
    line("auto&& $o = $(offsets.code);")
    line("const int64_t $n = std::max<int64_t>(rk_cpp::length($o) - 1, 0);")
    line("auto $out = rk_cpp::filled<rk_cpp::range>($n, rk_cpp::range{1, 0});")
    line("for (int64_t $k = 1; $k <= $n; ++$k) {")
    ReactiveKernelsCpp.store!(ctx, out, k,
        "rk_cpp::range{rk_cpp::at($o, $k) + 1, rk_cpp::at($o, $k + 1)}")
    line("}")
    ReactiveKernelsCpp.Operand(out, Vector{UnitRange{Int}}, true)
end

# Where a cell's observed `@scan` ends: at its checked bound.
ReactiveKernelsCpp.translate_call(ctx, ::typeof(_observed_scan_cell_end), args) =
    ReactiveKernelsCpp.value(ctx, last(args))

# An index's position in its plate's domain (`_ppl_cell_scan_position`), which
# picks its row of the tables: in a unit range, its offset from the first
# entry, plus one, as `jax_source` computes it. Another domain is refused.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_scan_position), args)
    length(args) == 2 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_scan_position` takes two operands")
    r, i = (ReactiveKernelsCpp.value(ctx, a) for a in args)
    r.T <: AbstractUnitRange{Int64} && i.T === Int64 || ReactiveKernelsCpp.refuse(ctx,
        "an index's position in a plate domain of type ", r.T, " is not translated; ",
        "in a unit range of Int64 it is")
    ReactiveKernelsCpp.Operand("($(i.code) - ($(r.code)).first + 1)", Int64)
end

# The packed total of a cell latent (`_ppl_cell_latent_size`), the last offset.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_latent_size), args)
    length(args) == 1 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_latent_size` takes one operand")
    offsets = _cpp_cell_operand(ctx, only(args))
    offsets.T <: AbstractVector{Int64} || ReactiveKernelsCpp.refuse(ctx, "a cell latent's ",
        "packed total from ", offsets.T, " is not translated; from a vector of Int64 it is")
    o = ReactiveKernelsCpp.name!(ctx, :cell_offsets)
    ReactiveKernelsCpp.line!(ctx, "auto&& $o = $(offsets.code);")
    ReactiveKernelsCpp.Operand("rk_cpp::at($o, rk_cpp::length($o))", Int64)
end

# A joint latent's value checked against its shape at its index
# (`_ppl_cell_joint_checked`): an array of that shape, else the argument error
# as above. The value is the result. A value whose type cannot have the shape
# is refused here: native evaluation throws for every index.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_joint_checked), args)
    length(args) == 3 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_joint_checked` takes three operands")
    value, shape = _cpp_cell_operand(ctx, args[1]), _cpp_cell_operand(ctx, args[2])
    shape.T <: Tuple && isconcretetype(shape.T) && all(==(Int64), fieldtypes(shape.T)) ||
        ReactiveKernelsCpp.refuse(ctx, "a cell latent's shape of type ", shape.T, " is not ",
            "translated; a tuple of Int64 is")
    N = fieldcount(shape.T)
    N == 0 ? value.T <: Number : value.T <: AbstractArray && ndims(value.T) == N ||
        ReactiveKernelsCpp.refuse(ctx, "a cell latent's geometry constrains its coordinates ",
            "to a ", value.T, ", which never has its shape of ", N, " dimensions")
    N == 0 && return value
    name(s) = ReactiveKernelsCpp.name!(ctx, s)
    v, s = name(:cell_value), name(:cell_shape)
    ReactiveKernelsCpp.line!(ctx, "auto&& $v = $(value.code);")
    ReactiveKernelsCpp.line!(ctx, "const auto $s = $(shape.code);")
    held = ReactiveKernelsCpp.Operand(v, value.T, value.owned)
    sizes = [ReactiveKernelsCpp.call(ctx, size, Any[held,
        ReactiveKernelsCpp.literal(ctx, Int64(d))]).code for d in 1:N]
    ReactiveKernelsCpp.guard!(ctx, join(("($(sizes[d])) != std::get<$(d - 1)>($s)" for d in 1:N), " || "), 1,
        "std::invalid_argument(\"a cell latent's geometry constrained an index to the wrong shape\")")
    held
end

# --- The tables of a dotted or sliced cell latent --------------------------
#
# A dotted cell latent `v[i] .~ D.(args…)` (or a multivariate slice of an
# array per index) packs one array per index, of the dimensions its arguments
# broadcast to there (`_expand_cell_array_latents`, `_expand_cell_slice_latents`,
# src/cell_latent.jl). Its tables are each index's dimensions, the offsets and
# blocks above, and each argument's entries at every index, flattened in plate
# order. As above, each is a run-time loop with native evaluation's checks.

# One index's dimensions (`_ppl_cell_latent_dims`): the lengths of its axes.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_latent_dims), args)
    length(args) == 1 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_latent_dims` takes one operand")
    axes = _cpp_cell_operand(ctx, only(args))
    A = axes.T
    A isa DataType && A <: Tuple && isconcretetype(A) && all(F -> F <: AbstractUnitRange, fieldtypes(A)) ||
        ReactiveKernelsCpp.refuse(ctx, "a cell latent's dimensions from axes of type ", A,
            " are not translated; from a tuple of unit ranges they are")
    N = fieldcount(A)
    t = ReactiveKernelsCpp.name!(ctx, :cell_axes)
    ReactiveKernelsCpp.line!(ctx, "const auto $t = $(axes.code);")
    ReactiveKernelsCpp.Operand("std::make_tuple(" *
        join(("rk_cpp::length(std::get<$(d - 1)>($t))" for d in 1:N), ", ") * ")", NTuple{N,Int})
end

# The rank of every index's dimensions, from the type of a table of them.
function _cpp_cell_rank(ctx, dims, what)
    D = dims.T <: AbstractVector ? eltype(dims.T) : dims.T
    D isa DataType && D <: Tuple && isconcretetype(D) && all(==(Int64), fieldtypes(D)) ||
        ReactiveKernelsCpp.refuse(ctx, what, " from ", dims.T, " are not translated; ",
            "from tuples of Int64 they are")
    fieldcount(D)
end

# The packed size of an index's dimensions, the product of its extents.
_cpp_cell_size(e, N) = N == 0 ? "int64_t(1)" :
    "(" * join(("std::get<$(d - 1)>($e)" for d in 1:N), " * ") * ")"

# The offsets of a dotted latent's blocks (`_ppl_cell_latent_offsets`):
# `[0; cumsum(prod.(dims))]`.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_latent_offsets), args)
    length(args) == 1 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_latent_offsets` takes one operand")
    dims = _cpp_cell_operand(ctx, only(args))
    dims.T <: AbstractVector || ReactiveKernelsCpp.refuse(ctx, "a cell latent's offsets from ",
        dims.T, " are not translated; from a vector of tuples of Int64 they are")
    N = _cpp_cell_rank(ctx, dims, "a cell latent's offsets")
    name(s) = ReactiveKernelsCpp.name!(ctx, s)
    line(s) = ReactiveKernelsCpp.line!(ctx, s)
    d, n, out, k, e = name.((:cell_dims, :cell_count, :cell_offsets, :cell_index, :cell_entry))
    line("auto&& $d = $(dims.code);")
    line("const int64_t $n = rk_cpp::length($d);")
    line("auto $out = rk_cpp::filled<int64_t>($n + 1, int64_t(0));")
    line("for (int64_t $k = 1; $k <= $n; ++$k) {")
    line("  const auto $e = rk_cpp::at($d, $k);")
    ReactiveKernelsCpp.store!(ctx, out, "$k + 1", "rk_cpp::at($out, $k) + " * _cpp_cell_size(e, N))
    line("}")
    ReactiveKernelsCpp.Operand(out, Vector{Int64}, true)
end

# The axes of an earlier array latent of the cell at its position
# (`_ppl_cell_latent_axes`): `map(Base.OneTo, dims[pos])`.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_latent_axes), args)
    length(args) == 2 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_latent_axes` takes two operands")
    dims, pos = (_cpp_cell_operand(ctx, a) for a in args)
    dims.T <: AbstractVector && pos.T === Int64 || ReactiveKernelsCpp.refuse(ctx,
        "the axes of a cell latent from ", dims.T, " at a ", pos.T, " are not translated; ",
        "from a vector of tuples of Int64 at an Int64 they are")
    N = _cpp_cell_rank(ctx, dims, "the axes of a cell latent")
    e = ReactiveKernelsCpp.name!(ctx, :cell_entry)
    ReactiveKernelsCpp.line!(ctx, "const auto $e = rk_cpp::at($(dims.code), $(pos.code));")
    ReactiveKernelsCpp.Operand("std::make_tuple(" *
        join(("rk_cpp::range{1, std::get<$(d - 1)>($e)}" for d in 1:N), ", ") * ")",
        NTuple{N,Base.OneTo{Int}})
end

# Axes from extents: `(1:n₁, 1:n₂, …)`.
_cpp_cell_axes_value(extents) = ReactiveKernelsCpp.Operand("std::make_tuple(" *
    join(("rk_cpp::range{1, $e}" for e in extents), ", ") * ")",
    NTuple{length(extents),Base.OneTo{Int}})

# The axes of a model array declared with `1:n` axes (`_ppl_cell_declared_axes`):
# each extent a nonnegative integer, else the argument error (status 1;
# `std::invalid_argument` in the exception runtime), where native evaluation
# throws an `ArgumentError`.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_declared_axes), args)
    extents = map(args) do a
        n = _cpp_cell_operand(ctx, a)
        _cpp_cell_extent_type(n.T) || ReactiveKernelsCpp.refuse(ctx,
            "a declared extent of type ", n.T, " is not translated; of Int64 or Int32 it is")
        e = ReactiveKernelsCpp.name!(ctx, :cell_extent)
        ReactiveKernelsCpp.line!(ctx, "const int64_t $e = static_cast<int64_t>($(n.code));")
        ReactiveKernelsCpp.guard!(ctx, "$e < 0", 1, "std::invalid_argument(\"a cell " *
            "latent's declared extent must be a nonnegative integer\")")
        e
    end
    _cpp_cell_axes_value(extents)
end

# One operand of a product or a concatenation in a cell latent's argument: the
# code of each extent (none for a number) and whether it is a row vector. A
# sampled operand is a tuple of axes; a data operand of a product is its value.
function _cpp_cell_shape_operand(ctx, a)
    v = _cpp_cell_operand(ctx, a)
    T = v.T
    (T <: Number || T === Tuple{}) && return String[], false
    name(s) = ReactiveKernelsCpp.name!(ctx, s)
    if T <: Tuple && isconcretetype(T) && all(F -> F <: AbstractUnitRange, fieldtypes(T))
        t = name(:cell_operand_axes)
        ReactiveKernelsCpp.line!(ctx, "const auto $t = $(v.code);")
        return ["rk_cpp::length(std::get<$(d - 1)>($t))" for d in 1:fieldcount(T)], false
    end
    if T <: AbstractVector && !(T <: LinearAlgebra.Adjoint || T <: LinearAlgebra.Transpose)
        x = name(:cell_operand)
        ReactiveKernelsCpp.line!(ctx, "auto&& $x = $(v.code);")
        return ["rk_cpp::length($x)"], false
    end
    if T <: AbstractMatrix && !(T <: LinearAlgebra.Adjoint || T <: LinearAlgebra.Transpose)
        x = name(:cell_operand)
        ReactiveKernelsCpp.line!(ctx, "auto&& $x = $(v.code);")
        val = ReactiveKernelsCpp.Operand(x, T)
        return [ReactiveKernelsCpp.call(ctx, size, Any[val, ReactiveKernelsCpp.literal(ctx, Int64(d))]).code
            for d in 1:2], false
    end
    ReactiveKernelsCpp.refuse(ctx, "the axes of a ", T, " operand of a cell latent's ",
        "argument are not translated; of numbers, vectors, matrices and axes they are")
end

# A guard that two extents agree, else the dimension error (status 1;
# `std::invalid_argument` in the exception runtime), where native evaluation
# throws a `DimensionMismatch`.
_cpp_cell_same_extent!(ctx, a, b, what) = ReactiveKernelsCpp.guard!(ctx, "($a) != ($b)", 1,
    "std::invalid_argument(\"a cell latent argument $what\")")

# The axes of a product in a cell latent's argument (`_ppl_cell_product_axes`):
# the native rule, left to right, on the operands' ranks, which their types
# give; the extents are checked when the entry runs.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_product_axes), args)
    acc = nothing
    for a in args
        lens, _ = _cpp_cell_shape_operand(ctx, a)
        isempty(lens) && continue
        acc === nothing && (acc = lens; continue)
        inner = "multiplies arrays whose inner extents differ"
        if length(acc) == 2 && length(lens) in (1, 2)
            _cpp_cell_same_extent!(ctx, acc[2], lens[1], inner)
            acc = length(lens) == 1 ? acc[1:1] : [acc[1], lens[2]]
        elseif length(acc) == 1 && length(lens) == 2
            _cpp_cell_same_extent!(ctx, "int64_t(1)", lens[1], inner)
            acc = [acc[1], lens[2]]
        else
            ReactiveKernelsCpp.refuse(ctx, "a cell latent argument multiplies arrays of ",
                length(acc), " and ", length(lens), " dimensions with `*`, which Julia does not")
        end
    end
    acc === nothing && return ReactiveKernelsCpp.Operand("std::make_tuple()", Tuple{})
    _cpp_cell_axes_value(acc)
end

# The axes of `vcat(…)` and `hcat(…)` in a cell latent's argument
# (`_ppl_cell_vcat_axes`, `_ppl_cell_hcat_axes`), by the native rule.
for (f, vertical) in ((:_ppl_cell_vcat_axes, true), (:_ppl_cell_hcat_axes, false))
    @eval function ReactiveKernelsCpp.translate_call(ctx, ::typeof($f), args)
        ops = [first(_cpp_cell_shape_operand(ctx, a)) for a in args]
        any(o -> length(o) > 2, ops) && ReactiveKernelsCpp.refuse(ctx, "a cell latent ",
            "argument concatenates an array of more than two dimensions, which is not built yet")
        rows = [isempty(o) ? "int64_t(1)" : o[1] for o in ops]
        cols = [length(o) == 2 ? o[2] : "int64_t(1)" for o in ops]
        total(xs) = "(" * join(xs, " + ") * ")"
        if $vertical
            any(o -> length(o) == 2, ops) || return _cpp_cell_axes_value([total(rows)])
            for c in cols[2:end]
                _cpp_cell_same_extent!(ctx, cols[1], c,
                    "concatenates vertically arrays with different numbers of columns")
            end
            return _cpp_cell_axes_value([total(rows), cols[1]])
        end
        for r in rows[2:end]
            _cpp_cell_same_extent!(ctx, rows[1], r,
                "concatenates horizontally arrays with different numbers of rows")
        end
        _cpp_cell_axes_value([rows[1], total(cols)])
    end
end

# One index's entries of an argument broadcast to its dimensions, in
# column-major order (`_ppl_cell_latent_entries`): a number fills the block;
# a vector or matrix is read at each entry's position, a singleton axis
# stretching, as broadcasting does. Axes that do not broadcast to the
# dimensions are the dimension error (status 1; `std::invalid_argument` in the
# exception runtime), where native evaluation throws a `DimensionMismatch`.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_latent_entries), args)
    RK = ReactiveKernels
    length(args) == 3 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_latent_entries` takes three operands")
    x, dims, block = (_cpp_cell_operand(ctx, a) for a in args)
    N = _cpp_cell_rank(ctx, dims, "a cell latent argument's dimensions")
    block.T <: AbstractUnitRange{Int64} || ReactiveKernelsCpp.refuse(ctx, "a cell latent's block of type ",
        block.T, " is not translated; a unit range of Int64 is")
    name(s) = ReactiveKernelsCpp.name!(ctx, s)
    line(s) = ReactiveKernelsCpp.line!(ctx, s)
    numerical = Union{Bool,Integer,AbstractFloat}
    if x.T <: numerical
        return ReactiveKernelsCpp.call(ctx, fill, Any[x, ReactiveKernelsCpp.Operand("rk_cpp::length($(block.code))", Int64)])
    end
    x.T <: Union{AbstractVector{<:numerical},AbstractMatrix{<:numerical}} || ReactiveKernelsCpp.refuse(ctx,
        "a cell latent argument of type ", x.T, " is not translated yet; a number, ",
        "a numerical vector or a numerical matrix is")
    M = ndims(x.T)
    E = eltype(x.T)
    v, s, out, n, k, r = name.((:cell_argument, :cell_shape, :cell_entries, :cell_length,
        :cell_position, :cell_rest))
    line("auto&& $v = $(x.code);")
    line("const auto $s = $(dims.code);")
    held = ReactiveKernelsCpp.Operand(v, x.T, x.owned)
    sizes = String[]
    for d in 1:M
        z = name(:cell_argument_size)
        line("const int64_t $z = $(ReactiveKernelsCpp.call(ctx, size, Any[held, ReactiveKernelsCpp.literal(ctx, Int64(d))]).code);")
        push!(sizes, z)
    end
    # Each of the argument's axes is a singleton or the dimension's own; an
    # axis past the dimensions is a singleton.
    mismatch = join((d <= N ? "($(sizes[d]) != 1 && $(sizes[d]) != std::get<$(d - 1)>($s))" :
                     "$(sizes[d]) != 1" for d in 1:M), " || ")
    ReactiveKernelsCpp.guard!(ctx, mismatch, 1,
        "std::invalid_argument(\"a cell latent argument does not broadcast to its index's dimensions\")")
    line("const int64_t $n = rk_cpp::length($(block.code));")
    line("auto $out = rk_cpp::filled<$(ReactiveKernelsCpp.type_name(E))>($n, $(ReactiveKernelsCpp.type_name(E))(0));")
    line("for (int64_t $k = 1; $k <= $n; ++$k) {")
    line("  int64_t $r = $k - 1;")
    positions = map(1:M) do d
        p = name(:cell_axis_position)
        if d <= N
            line("  const int64_t $p = $(sizes[d]) == 1 ? int64_t(1) : ($r % std::get<$(d - 1)>($s)) + 1;")
            d < N && line("  $r = $r / std::get<$(d - 1)>($s);")
        else
            line("  const int64_t $p = int64_t(1);")
        end
        ReactiveKernelsCpp.Operand(p, Int64)
    end
    entry = ReactiveKernelsCpp.call(ctx, getindex, Any[held, positions...])
    ReactiveKernelsCpp.store!(ctx, out, k, "static_cast<$(ReactiveKernelsCpp.type_name(E))>($(entry.code))")
    line("}")
    ReactiveKernelsCpp.Operand(out, Vector{E}, true)
end

# Every index's entries, in plate order, in one vector of `n` entries
# (`_ppl_cell_latent_flatten`).
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_latent_flatten), args)
    RK = ReactiveKernels
    length(args) == 2 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_latent_flatten` takes two operands")
    cells, count = (_cpp_cell_operand(ctx, a) for a in args)
    C = cells.T <: AbstractVector ? eltype(cells.T) : Any
    C isa Type && C <: AbstractVector && isconcretetype(eltype(C)) && count.T === Int64 ||
        ReactiveKernelsCpp.refuse(ctx, "a cell latent's entries from ", cells.T, " are not translated; ",
            "from a vector of vectors they are")
    E = eltype(C)
    name(s) = ReactiveKernelsCpp.name!(ctx, s)
    line(s) = ReactiveKernelsCpp.line!(ctx, s)
    c, n, out, k, j, p, cell = name.((:cell_entries, :cell_total, :cell_flat, :cell_index,
        :cell_entry, :cell_flat_position, :cell_entries_at))
    line("auto&& $c = $(cells.code);")
    line("const int64_t $n = $(count.code);")
    line("auto $out = rk_cpp::filled<$(ReactiveKernelsCpp.type_name(E))>($n, $(ReactiveKernelsCpp.type_name(E))(0));")
    line("int64_t $p = 0;")
    line("for (int64_t $k = 1; $k <= rk_cpp::length($c); ++$k) {")
    line("  auto&& $cell = rk_cpp::at($c, $k);")
    line("  for (int64_t $j = 1; $j <= rk_cpp::length($cell); ++$j) {")
    line("    ++$p;")
    ReactiveKernelsCpp.store!(ctx, out, p, "rk_cpp::at($cell, $j)")
    line("  }")
    line("}")
    ReactiveKernelsCpp.Operand(out, Vector{E}, true)
end

# `eachrow(Y) .~ MvNormal.(eachrow(M), Ref(S))`: how many vectors the observations
# and the means have, and how long they are, beside the matrix that all of them
# share. Native evaluation compares the axes of any broadcast (`_ppl_prepare_*`);
# an entry reads vectors that count from one.
@traceable _vector_count_and_length(x) = (length(x), isempty(x) ? 0 : length(x[1]))
@traceable _one_vector_and_length(mu) = (1, length(mu))
@traceable function _factor_shared_matrix(observed, S, cholesky::Val)
    observed[1] == 0 && return _empty_prepared_mvnormal_factor(eltype(S))
    return _try_prepare_mvnormal_factor(S, observed[2], cholesky)
end
@traceable function _check_shared_matrix(observed, mean, S, factor, cholesky::Val)
    (observed[1] == mean[1] || observed[1] == 1 || mean[1] == 1) || throw(DimensionMismatch(
        "a multivariate normal law has another number of means than observed vectors"))
    if observed[1] > 0 && mean[1] > 0
        observed[2] == mean[2] || throw(DimensionMismatch(
            "a multivariate normal law has a mean of another length than its observed vector"))
        size(S) == (observed[2], observed[2]) || throw(DimensionMismatch(
            "a multivariate normal law has a matrix of another size than its observed vector"))
        factor.ready || _throw_unprepared_mvnormal(S, observed[2], cholesky)
    end
    return factor
end
_refuse_missing_vectors(ctx) = ReactiveKernelsCpp.refuse(ctx, "`MvNormal` and ",
    "`MvNormalCholesky` over rows with missing entries are not translated yet")
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_broadcast_shape_and_width), args)
    length(args) == 1 || _refuse_missing_vectors(ctx)
    ReactiveKernelsCpp.call(ctx, _vector_count_and_length, args)
end
ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_shared_shape_and_width), args) =
    ReactiveKernelsCpp.call(ctx, _one_vector_and_length, args)
for (cholesky, factor, prepare) in (
        (false, :_ppl_factor_mvnormal_shared, :_ppl_prepare_mvnormal_shared),
        (true, :_ppl_factor_mvnormal_cholesky_shared, :_ppl_prepare_mvnormal_cholesky_shared))
    @eval ReactiveKernelsCpp.translate_call(ctx, ::typeof($factor), args) =
        length(args) == 2 ? ReactiveKernelsCpp.call(ctx, _factor_shared_matrix,
            Any[args..., $(Val(cholesky))]) : _refuse_missing_vectors(ctx)
    @eval ReactiveKernelsCpp.translate_call(ctx, ::typeof($prepare), args) =
        length(args) == 4 ? ReactiveKernelsCpp.call(ctx, _check_shared_matrix,
            Any[args..., $(Val(cholesky))]) : _refuse_missing_vectors(ctx)
end
ReactiveKernelsCpp.translate_call(ctx, ::Union{typeof(_ppl_factor_mvnormal_broadcast_cov),
        typeof(_ppl_factor_mvnormal_cholesky_broadcast_cov),
        typeof(_ppl_prepare_mvnormal_broadcast_cov),
        typeof(_ppl_prepare_mvnormal_cholesky_broadcast_cov)}, args) =
    ReactiveKernelsCpp.refuse(ctx, "`MvNormal` and `MvNormalCholesky` with a matrix per observed ",
        "vector are not translated yet; one matrix for all of them, `Ref(S)`, is")

# A dotted latent's value at an index, from its block (`_ppl_cell_latent_block`):
# its one entry, the block itself, or the block reshaped to its dimensions.
function ReactiveKernelsCpp.translate_call(ctx, ::typeof(_ppl_cell_latent_block), args)
    RK = ReactiveKernels
    length(args) == 2 || ReactiveKernelsCpp.refuse(ctx, "`_ppl_cell_latent_block` takes two operands")
    block, dims = (_cpp_cell_operand(ctx, a) for a in args)
    N = _cpp_cell_rank(ctx, dims, "a cell latent's value")
    N == 0 && return ReactiveKernelsCpp.call(ctx, getindex, Any[block, ReactiveKernelsCpp.literal(ctx, Int64(1))])
    N == 1 && return block
    N == 2 || ReactiveKernelsCpp.refuse(ctx, "a dotted cell latent holding a rank-", N,
        " array at each index is not translated yet; a number, a vector or a matrix is")
    ReactiveKernelsCpp.call(ctx, reshape, Any[block, dims])
end
