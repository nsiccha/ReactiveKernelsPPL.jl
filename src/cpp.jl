# Portable C++ of built `@rkppl` programs (snag `rkppl-portable-c-480e6ade`,
# decision `0iahc5y`). As `jax_source(built, plan)` does for JAX, the program
# is translated over the sampler boundary (`_query_have`) and the data stay
# inputs, so one source serves every binding of the program. An entry takes the
# model's own data names. The split into a once-per-data-set preparation entry
# (`want = :data`) and parameter-dependent entries delegates to
# `ReactiveKernels.cpp_data_split` (snag `cpp-entry-gradie-35444b0c`, decision
# `07f4ibi`): binding-derived values (`keep`) plus data-only arrays and looped
# values across the graph (including submodels, called kernels, likelihood
# normalizer sums and Dirichlet prior terms) are prepared once per data set and
# taken as constant inputs by every other entry.

"""
    cpp_source(built, plan; want = :sampler, name = :kernel, runtime = :portable,
               gradient = (), have = ()) -> String

C++17 source of one entry of the `build_kernel` output `built`, through
`ReactiveKernels.cpp_source`. `plan` is a binding of the same program, as for
[`prepare_query`](@ref); its values only type the inputs, and the data stay
run-time inputs, so one source serves every data set of the program.

`want` selects what the entry computes:

- a preset of [`WORKFLOW_WANTS`](@ref): `:sampler` (the log density a sampler
  targets: prior, likelihood and log Jacobian), `:prior`, `:likelihood`,
  `:log_jacobian`;
- any other value of the program by name: a parameter, or a definition such
  as a trajectory `traj = exp.(eta)`;
- a tuple of those, or a named tuple, whose names then name the fields of the
  output record;
- `:data`, the data entry (below).

The entry takes `unconstrained`, the packed unconstrained parameters in the
order of `coordinate_names(built.layout)`, then the model's data by the names
the model reads them, in sorted order; the declarations
`ReactiveKernels.cpp_header` returns name them. A function the model gets
through `bindings` is no input: its calls translate as a module's function
does. Lengths and extents stay
run-time values: a declared array `b[1:K]` reads `K` from its argument, and the
length of `unconstrained` must be the layout's total for that data, else the
entry returns status 2, the length error, as native evaluation throws.

What binding computes from the data (data-only definitions such as
`lnrm = log(sum(cases) / length(cases))`, presence masks, plate extents and
response ranges) and every data-only array or looped value that
`ReactiveKernels.cpp_data_split` prepares from the graph — including likelihood
normalizer sums, Dirichlet prior terms, and basis matrices or index arrays
computed inside submodels and called kernels — are computed once per data set by
the data entry (`want = :data`). Every other entry takes them as constant inputs
after the data, in the split's order. Call `want = :data` once per data set and
pass what it returns to the other entries, which then compute only what reads
the parameters. A model with nothing to prepare has no data entry.

`have` cuts the program: it names values of the program the entry takes as
given instead of computing them, such as a parameter, a definition or a
submodel's value by its path (`have = (:R, Symbol("delays.delay_params"))`).
The entry then computes `want` from them, the data and `unconstrained`, as
`ReactiveKernels.cpp_source(built.spec; have, want)` would, but it still takes
the data by the model's names: the given values follow the data entry's
values, in the order `have` names them, each under the name `have` gives it,
and with the type the program declares for it or else the type of its value at
the binding, an array dense. `unconstrained` stays the first input; a cut that
reads none of its coordinates leaves it unread, and its length is then not
checked.
`have` may not name `unconstrained`, a datum or a value the data entry
computes, and the data entry takes none.

`runtime = :portable` (the default) returns an integer status and writes its
result through caller-owned pointers; `runtime = :exceptions` returns the
value and throws. See `ReactiveKernels.cpp_source` for both C ABIs: one scalar
or vector output takes plain arguments, while several outputs, or a matrix,
use the input and output records `cpp_header` declares.

`gradient = :unconstrained` adds the entry's value-and-gradient function
`name_gradient`, as `ReactiveKernels.cpp_source`'s `gradient` does: it takes
the entry's inputs, writes the value, and writes the derivative of the value
with respect to `unconstrained`, a buffer of its length. Static Enzyme
computes it, so the source then compiles only with the Enzyme plugin. It
needs `runtime = :portable` and one scalar `want`, such as `:sampler`. The
derivative is with respect to the packed parameters only: naming a data input,
or asking a gradient of the data entry, is refused.

`cpp_entry(built, plan; ...)` returns the portable entry with its argument
layout, from which ReactiveKernels writes its R and WebAssembly bindings.

Not translated yet, each refused naming it: integer parameters, a response
with missing entries, and a definition whose
computation in the graph reads a function with no C++ translation.
"""
ReactiveKernels.cpp_source(built::NamedTuple, plan::StructuralPlan; want = :sampler,
                           name = :kernel, runtime = :portable, gradient = (), have = ()) =
    # Translation can inspect bindings just installed by the caller.
    ReactiveKernels._translate_in_latest_world(String) do
        _cpp_source_of(built, plan, want, name, runtime, gradient, have)
    end

"""
    cpp_header(built, plan; kwargs...) -> String

The C declarations of `cpp_source(built, plan; kwargs...)`.
"""
ReactiveKernels.cpp_header(built::NamedTuple, plan::StructuralPlan; kwargs...) =
    ReactiveKernels.cpp_header(ReactiveKernels.cpp_source(built, plan; kwargs...))

"""
    cpp_entry(built, plan; want = :sampler, name = :kernel, gradient = (), have = ()) -> CppEntry

The portable C++ entry `cpp_source(built, plan; want, name, gradient, have)` writes,
translated once and returned as a `ReactiveKernels.CppEntry`: its `source` is
that source, and `cpp_header(entry)`, `cpp_r_bindings`, `cpp_r_registration`
and `cpp_wasm_bindings` write its header and its R and WebAssembly bindings
from the argument layout the translation recorded, as for a kernel's entry.
`want`, `name`, `gradient` and `have` are `cpp_source`'s, with its refusals;
the runtime is the portable one. A cut's entry, `have = (…)`, takes the
model's data names and the given values' own names, so its R and WebAssembly
bindings take them too.

`cpp_r_bindings(built, plan; kwargs...)` and
`cpp_wasm_bindings(built, plan; kwargs...)` bind the one entry these keywords
select. To bind several entries of a program in one file, such as the data
entry and the density, pass their entries together.
"""
ReactiveKernels.cpp_entry(built::NamedTuple, plan::StructuralPlan; want = :sampler,
                          name = :kernel, gradient = (), have = ()) =
    ReactiveKernels._translate_in_latest_world(ReactiveKernels.CppEntry) do
        entry, types, ports = _cpp_entry_plan(built, plan, want, gradient, have)
        ReactiveKernels.cpp_entry(entry; types, name, gradient = ports)
    end

# A binding, or a model with nothing to bind, is the plan `bind_data` lowers it
# to, as for every other entry point that reads a bound plan (`_bound_plan`).
ReactiveKernels.cpp_source(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.cpp_source(built, _bound_plan(m); kwargs...)
ReactiveKernels.cpp_header(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.cpp_header(built, _bound_plan(m); kwargs...)
ReactiveKernels.cpp_entry(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.cpp_entry(built, _bound_plan(m); kwargs...)
ReactiveKernels.cpp_r_bindings(built::NamedTuple, plan::Union{StructuralPlan,_PlanSource}; kwargs...) =
    ReactiveKernels.cpp_r_bindings(ReactiveKernels.cpp_entry(built, plan; kwargs...))
ReactiveKernels.cpp_wasm_bindings(built::NamedTuple, plan::Union{StructuralPlan,_PlanSource}; kwargs...) =
    ReactiveKernels.cpp_wasm_bindings(ReactiveKernels.cpp_entry(built, plan; kwargs...))

"""
    entry_data(plan; derived = true) -> NamedTuple
    entry_data(built, plan; derived = true) -> NamedTuple

The data of the binding `plan` as one record, as the entries of
[`cpp_source`](@ref) and [`entry_kernel`](@ref) take them: a `NamedTuple` of
the model's data under the names the model reads them, in sorted order, then
what binding computed from them (data-only definitions, presence masks, plate
extents and response ranges), in sorted order, then any further data-only arrays
and looped values prepared by `ReactiveKernels.cpp_data_split` (such as
likelihood normalizer sums, Dirichlet prior terms, and basis matrices inside
submodels or called kernels), in the split's deterministic order. These are the
inputs `cpp_header` declares after `unconstrained`, in its order.

`derived = false` leaves out the prepared values and gives the data alone,
each value under the name the caller passed it by. Use it to list or describe
a binding's data, whether or not C++ is emitted: `keys` are the names.
An input the binding leaves without a value, such as the response when
predicting, is not in the record; [`bound_value_inputs`](@ref) helps list those
too.
`plan.columns` is not that list. It also holds what binding computed, it holds
a number `s` under an input of RKPPL's own (`_rkppl_value_s`), and it holds a
number in place of each `missing` observation, where this record has `missing`.
One observed number is a one-entry vector, as binding reads it. A definition
frozen from another binding ([`frozen_values`](@ref)) is an input too, under
its own name. This record is also what the data entry (`want = :data`) takes.

`derived = :binding` gives the data, then what binding computed from them, and
leaves out what `ReactiveKernels.cpp_data_split` prepares. Binding has stored
these values already, so this is as cheap as `derived = false`. The names it
adds are the computed inputs of the program. A definition that binding leaves
to the program, such as an elementwise transform of a column, is not one.

`plan` is a bound plan, a model bound to its data, or a model with nothing to
bind, as for `cpp_source`. Raw data and binding-derived values come from the
binding; values prepared by `ReactiveKernels.cpp_data_split` outside the
binding are evaluated on the split's data kernel from `built`, the
`build_kernel` output of the program. Without `built`, `derived = true` builds
the program (a retained `@rkppl` model reuses its last build); pass the build
you already have to skip that. The other two do not build. Values from
another binding of the same program form that binding's record, so one kernel
or C++ entry serves both. With `derived = true`, integer parameters are
refused, as `cpp_source` refuses them.
"""
entry_data(m::_PlanSource; kwargs...) = entry_data(_bound_plan(m); kwargs...)
entry_data(built::NamedTuple, m::_PlanSource; kwargs...) =
    entry_data(built, _bound_plan(m); kwargs...)
function entry_data(plan::StructuralPlan; derived::Union{Bool,Symbol} = true)
    isbound(plan) || throw(ContractValidationError(
        "[cpp] entry_data requires a bound plan (bind_data first)"))
    derived === true && return entry_data(_build_kernel_private(plan), plan; derived)
    _entry_bound_record(plan, derived)
end
function entry_data(built::NamedTuple, plan::StructuralPlan;
                    derived::Union{Bool,Symbol} = true)
    if derived !== true
        _entry_build(built, plan, "entry_data")
        return _entry_bound_record(plan, derived)
    end
    _, split, inputs = _entry_split(built, plan, "entry_data")
    _entry_split_record(split, plan, inputs)::NamedTuple
end

# What the binding holds: the data alone (`derived = false`), or also what
# binding computed from them (`:binding`). Integer parameters are state, not
# data, so a model with them lists its data like any other, although no entry
# of it is emitted yet.
function _entry_bound_record(plan::StructuralPlan, derived)
    derived === false || derived === :binding || throw(ArgumentError(
        "[cpp] `derived` is true, false or :binding; got $(repr(derived))"))
    inputs, computed = _cpp_boundary(plan, filter(!=(:_ppl_discrete), _cpp_base(plan)))
    derived === false && empty!(computed)
    raw = [p for p in inputs if first(p) !== :unconstrained]
    bound = _query_bound(plan)
    values = Any[_with_missing(plan, first(p), bound[first(p)]) for p in raw]
    NamedTuple{(last.(raw)..., computed...)}((values..., (bound[p] for p in computed)...))
end

# Binding stores an observation whose type admits `missing` as numbers beside a
# presence mask (`_own_present_entries!`). The caller's value has `missing`
# where the mask is false. No entry takes such a model yet (`_entry_split`).
function _with_missing(plan::StructuralPlan, name::Symbol, value)
    present = get(plan.columns, _observed_mask_name(name), nothing)
    present === nothing && return value
    restored = Array{Union{Missing,eltype(value)}}(value)
    restored[.!present] .= missing
    return restored
end

# The record of `inputs` and `split.prepared`: raw data and binding-derived
# values from the binding, and any further prepared values evaluated once on
# `split.data` (which covers graph-internal values such as submodel basis
# matrices that are not top-level ports of `built.spec`).
function _entry_split_record(split, plan::StructuralPlan, inputs)
    raw = [p for p in inputs if first(p) !== :unconstrained]
    bound = _query_bound(plan)
    prepared = split.prepared
    computed = Dict{Symbol,Any}()
    if split.data !== nothing && any(p -> !haskey(bound, p), prepared)
        raw_values = Tuple(bound[first(p)] for p in raw)
        df = ReactiveKernels.prepare(split.data)
        values = df(raw_values...)
        vals = length(prepared) == 1 ? (values,) : values
        for (p, v) in zip(prepared, vals)
            haskey(bound, p) || (computed[p] = v)
        end
    end
    ports = Symbol[first.(raw); prepared]
    names = Symbol[last.(raw); prepared]
    NamedTuple{Tuple(names)}(Tuple(haskey(bound, p) ? bound[p] : computed[p] for p in ports))
end

# The values preparation folds the `names` to, at the binding's data. Used for
# untyped caller-supplied `have` cuts to obtain their C-ABI types.
_folded_values(built, plan, names) = isempty(names) ? () : let
    q = prepare_query(built, plan, Tuple(names))
    value = q(zeros(built.layout.total))
    length(names) == 1 ? (value,) : value
end

"""
    export_spec(built, plan) -> KernelSpec

Return the full graph of a bound model. Captured helpers become part of the
code, as in `cpp_entry`. Compose the graph with other kernels before selecting
inputs and outputs. In this example the model computes `mu` from its packed
parameters and `x`.

    @kernel summarize(mu) = total = sum(mu)
    graph = ReactiveKernels.compose(export_spec(built, plan), summarize)
    cut = ReactiveKernels.extract(graph; have = (:unconstrained, :x), want = :total)

Data-only definitions remain in the graph. Supply their inputs to recompute
them, or name a definition in `have` to supply its value directly. Numerical
inputs keep their graph names, including captured numbers and arrays.
Use [`entry_kernel`](@ref) for a selected entry with a single data record.

Pass the result of [`build_kernel`](@ref) for the same program. Binding
helpers can rebuild the graph from `plan`, so compose after this call.
The native `built.spec` stays unchanged and may itself be returned when
there are no calls to bind.
"""
export_spec(built::NamedTuple, m::_PlanSource) = export_spec(built, _bound_plan(m))
function export_spec(built::NamedTuple, plan::StructuralPlan)
    checked = _entry_build(built, plan, "export_spec")
    _callee_model_spec(checked, plan, _capture_callees(plan))
end

"""
    entry_kernel(built, plan; want = :sampler, record = :data, have = ()) -> KernelSpec

The entry `cpp_entry(built, plan; want)` translates, as a kernel. Its inputs
are `unconstrained`, the packed unconstrained parameters in the order of
`coordinate_names(built.layout)`, and `data`, a record such as
[`entry_data`](@ref) returns. Its outputs are the selection `want`, read as
`cpp_source` reads it: a preset of [`WORKFLOW_WANTS`](@ref) such as `:sampler`,
a value of the program by name, or a tuple or named tuple of those. The
outputs are their ports, in that order (`workflow_wants(:sampler)` for
`:sampler`). `want = :data` is the data entry: its only input is the record of
the data alone (`entry_data(plan; derived = false)`), and it returns what the
data entry prepares (`ReactiveKernels.cpp_data_split`), in `entry_data`'s
order.

The kernel reads each datum from the record by its name, and the record is a
run-time input, so one kernel serves every data set of the program, as one
C++ source does. Prepare it, differentiate it with respect to `unconstrained`,
or call it from another kernel, whose `cpp_source` then translates it as
`cpp_entry` does:

    data = entry_data(bound)
    k = entry_kernel(built, bound)
    prepare(k)(u, data)       # the log density a sampler targets, at u
    ReactiveKernels.ad_value_and_gradient_kernel(k, AutoEnzyme();
        active = :unconstrained, want = workflow_wants(:sampler))

`have` is `cpp_entry`'s cut: the given values are inputs of their own after
the record, in the order `have` names them, and are not fields of it:

    k = entry_kernel(built, bound; have = (:k,), want = :traj)
    prepare(k)(u, data, k_value)

It is built with `ReactiveKernels.record_input` and evaluates no source.
`plan` is as for `cpp_entry`, and so are the refusals. `record` names the
record's input; a program value of that name is refused, naming the keyword.
"""
entry_kernel(built::NamedTuple, m::_PlanSource; kwargs...) =
    entry_kernel(built, _bound_plan(m); kwargs...)
function entry_kernel(built::NamedTuple, plan::StructuralPlan; want = :sampler,
                      record::Symbol = :data, have = ())
    _entry_kernel(built, plan, want, have, record)
end

# Keyed draws use the same cut, keeping each datum as a separate argument.
function _entry_kernel(built, plan, want, have, record)
    _, split, inputs = _entry_split(built, plan, "entry_kernel")
    record !== nothing && haskey(getfield(split.varying, :ports), record) &&
        throw(ContractValidationError(
            "[cpp] the program has a value `$record`, the name of the data record's input; " *
            "name the record another way with `record`"))
    given = _entry_given(split.varying, inputs, split.prepared, want, have)
    spec, entry_have, wants, _ = _entry_selection(plan, split, inputs, want, given)
    k = want === :data ? spec :
        ReactiveKernels.extract(spec; have = entry_have, want = Tuple(first.(wants)))
    record === nothing && return k
    ReactiveKernels.record_input(k, record => _entry_fields(inputs, entry_have, given))::ReactiveKernels.KernelSpec
end

# Map entry_data names to graph ports. Prepared values keep their own names.
function _entry_fields(inputs, entry_have, given)
    labels = Dict{Symbol,Symbol}(inputs)
    [get(labels, port, port) => port for port in entry_have
     if port !== :unconstrained && !(port in given)]
end

# The sampler boundary of the entries: the query's (`_query_have`) without the
# functions the model captured (`_capture_callees`), which no entry takes.
_cpp_base(plan, callees = _capture_callees(plan)) = isempty(callees) ? _query_have(plan) :
    filter(n -> !haskey(callees, n), _query_have(plan))

# The entries' boundary, from the sampler boundary `base`. `inputs` pairs each
# input port with the name the caller passes it by: a scalar datum `s` reaches
# the program as its bound copy `_rkppl_value_s` (`s = _bound_value(...)` is a
# definition the graph computes), and the observed value of a conditioned
# declaration `y` as `_rkppl_conditioned_y`. `derived` are the ports binding
# computes from the data: data-only definitions, presence masks, plate extents
# and response ranges (passed as `keep` to `ReactiveKernels.cpp_data_split`).
# Frozen values stay inputs by their own names: they come from another binding.
function _cpp_boundary(plan::StructuralPlan, base)
    b = _data_boundary(plan, base)
    :_ppl_discrete in b.parameters && throw(ContractValidationError(
        "[cpp] a model with integer parameters has no " *
        "C++ entry yet; its continuous parameters' queries do (`prepare_query`)"))
    inputs = Pair{Symbol,Symbol}[
        (nm => nm for nm in b.parameters)...,
        (nm => nm for nm in b.frozen_inputs)...,
        b.aliases...,
        (nm => nm for nm in b.raw)...,
    ]
    derived = Symbol[b.definitions...; b.internal...]
    # `unconstrained` first, then the data by the names the caller passes,
    # then what the data entry computes, each in sorted order.
    sort!(inputs; by = p -> (first(p) !== :unconstrained, last(p)))
    inputs, sort!(derived), b
end

# The program with a definition of each response's own indices that binding
# holds (`_bind_response_range_indices!`): a response observed in a plate over
# its own indices (`@plate for i in eachindex(y)`) reads them from a bound
# column, which the graph takes as an input. The data entry computes them from
# the response instead, `collect(eachindex(y))`, the indices binding holds, so the
# caller passes the response alone; `jax_source` computes them on the host
# (`_jax_data_definitions`).
function _cpp_range_spec(spec, plan::StructuralPlan, ranges)
    isempty(ranges) && return spec
    ports = getfield(spec, :ports)
    args = Dict{Symbol,Any}()
    stmts = Expr[]
    for (input, r) in ranges
        source = _response_range_source(r)
        haskey(ports, source) && haskey(ports, input) || continue
        args[source] = ReactiveKernels.valtype(ports[source])
        # The definition takes the input's declared type: composing turns an
        # input into a local of the same declaration (`ReactiveKernels.compose`).
        T = ReactiveKernels.valtype(ports[input])
        push!(stmts, :($input::$T = collect($(_range_index_expr(r)))))
    end
    isempty(stmts) && return spec
    push!(stmts, :(return $(first(first(ranges)))))
    def = Expr(:(=), Expr(:call, :_ppl_cpp_response_indices,
            (:($n::$(args[n])) for n in sort!(collect(keys(args))))...),
        Expr(:block, stmts...))
    ReactiveKernels.compose(spec, _eval_kernel_def(def))
end

# The program with a definition of each plate extent binding holds
# (`_bind_plate_extents!`): a retained plate over a value computed from the
# data (`@plate for i in eachindex(v)`) iterates `1:extent`, a bound column the
# graph takes as an input. The data entry computes it from the value, as
# binding does (`length(v)`, `size(v, d)`), so the caller passes the data alone.
function _cpp_extent_spec(spec, extents, plan, data_inputs)
    isempty(extents) && return spec
    ports = getfield(spec, :ports)
    args = Dict{Symbol,Any}()
    stmts = Expr[]
    defined = Symbol[]
    for (input, it) in extents
        source = it.args[2]
        haskey(ports, input) || continue
        T = ReactiveKernels.valtype(ports[input])
        n = if haskey(ports, source) && _cpp_plans(spec, data_inputs, source)
            args[source] = ReactiveKernels.valtype(ports[source])
            length(it.args) == 2 ? :(length($source)) : :(size($source, $(it.args[3])))
        else
            # A value that reads parameters has the shape its data give it,
            # as binding counts it (`_value_iterator_length`): count the cells
            # from those data, as the JAX data definitions do.
            n = _cpp_data_extent(plan, it)
            n === nothing && continue
            # The data the count reads are inputs or values the data compute
            # (a level column derived from a raw one).
            reads = _cpp_extent_reads(n)
            all(r -> haskey(ports, r) && (r in data_inputs || _cpp_plans(spec, data_inputs, r)),
                reads) || continue
            for r in reads
                args[r] = ReactiveKernels.valtype(ports[r])
            end
            n
        end
        push!(stmts, :($input::$T = $n))
        push!(defined, input)
    end
    isempty(stmts) && return spec
    push!(stmts, :(return $(first(defined))))
    def = Expr(:(=), Expr(:call, :_ppl_cpp_plate_extents,
            (:($n::$(args[n])) for n in sort!(collect(keys(args))))...),
        Expr(:block, stmts...))
    ReactiveKernels.compose(spec, _eval_kernel_def(def))
end

# The cell count of a plate over a value, read from the data that shape the
# value, or `nothing` when they do not.
function _cpp_data_extent(plan, it)
    shape = _value_axes(plan, it.args[2]; symbolic_data = true)
    shape === nothing && return nothing
    sizes = map(_array_axis_read, shape)
    length(it.args) == 2 && return foldl(_read_mul, sizes; init = 1)
    return it.args[3] <= length(sizes) ? sizes[it.args[3]] : 1
end

# The names an extent read takes as inputs (not the functions it calls).
_cpp_extent_reads(x) = x isa Symbol ? Symbol[x] : Symbol[]
_cpp_extent_reads(x::Expr) = x.head === :call ?
    unique!(reduce(vcat, map(_cpp_extent_reads, x.args[2:end]); init = Symbol[])) :
    unique!(reduce(vcat, map(_cpp_extent_reads, x.args); init = Symbol[]))

# A selection's value ports, with the name each takes in an output record.
_cpp_want(w::Symbol) = get(WORKFLOW_WANTS, w, w)
_cpp_wants(w::Symbol) = [_cpp_want(w) => w]
_cpp_wants(w::Tuple) = [_cpp_want(x) => x for x in w]
_cpp_wants(w::NamedTuple) = [_cpp_want(x) => k for (k, x) in pairs(w)]
_cpp_wants(w) = throw(ArgumentError("[cpp] `want` is a value's name, a preset, " *
    "`:data`, or a tuple or named tuple of names and presets; got $(repr(w))"))

_cpp_relabel(v::ReactiveKernels.Value{T}, labels) where {T} =
    ReactiveKernels.Value{T}(v.id, get(labels, v.name, v.name), v.declaration)

function _cpp_source_of(built, plan, want, name, runtime, gradient, have)
    entry, types, ports = _cpp_entry_plan(built, plan, want, gradient, have)
    ReactiveKernels.cpp_source(entry; types, name, runtime, gradient = ports)
end

# The one cut `cpp_source`, `cpp_entry` and `entry_kernel` take: RK's plan of
# the entry, its inputs and outputs named by the caller's names, the types of
# its inputs, and the gradient ports.
function _cpp_entry_plan(built, plan, want, gradient, have)
    built, split, inputs = _entry_split(built, plan, "cpp_source")
    prepared = split.prepared
    given = _entry_given(split.varying, inputs, prepared, want, have)
    # RK's own reading of `gradient`: a name or a tuple of names, none twice.
    ports = ReactiveKernels._cpp_gradient_ports(gradient)
    _cpp_check_gradient(ports, want, inputs, prepared)
    _, entry_have, wants, p = _entry_selection(plan, split, inputs, want, given)
    input_types = _entry_input_types(built, plan, split, entry_have, given, p)
    # The entry's C names are the caller's: the model's data names, the
    # prepared values' names, the given values' names, and the selection's
    # names for the output record. `plan` keeps one input per value asked for,
    # in order, under the value's own name: a given value reached through an
    # alias (`sigma`, a submodel's return `sigma.scale`) arrives under its
    # alias class's name and is relabeled back to `have`'s name.
    labels = Dict{Symbol,Symbol}(inputs)
    for (nm, v) in zip(entry_have, p.have)
        if (nm in prepared || nm in given) && v.name !== nm
            labels[v.name] = nm
        end
    end
    outputs = Dict{Symbol,Symbol}(wants)
    entry = ReactiveKernels.Plan(p.graph, [_cpp_relabel(v, labels) for v in p.have],
        [_cpp_relabel(v, outputs) for v in p.want], p.recipes, p.producer, p.cost,
        p.candidates, p.checks)
    _cpp_check_cell_callbacks(plan, entry)
    entry, input_types, ports
end

function _entry_input_types(built, plan, split, entry_have, given, p)
    length(p.have) == length(entry_have) || throw(ContractValidationError("[cpp] `have` " *
        "names a value the entry already takes as another input; name each value once"))
    # Input types come from `split.types` for data and prepared ports; a given
    # value's port takes its declared type when concrete, else the C-ABI type of
    # its value (`_entry_type`), which one native evaluation gives.
    stypes = split.types
    input_types = Any[
        haskey(stypes, nm) ? stypes[nm] :
        haskey(stypes, v.name) ? stypes[v.name] : _declared_type(v)
        for (nm, v) in zip(entry_have, p.have)]
    untyped = [i for (i, nm) in enumerate(entry_have)
               if nm in given && !isconcretetype(input_types[i])]
    for (i, value) in zip(untyped, _folded_values(built, plan, [entry_have[i] for i in untyped]))
        input_types[i] = _entry_type(value)
    end
    input_types
end

# A cell latent whose geometry has a Julia callback as an endpoint the entry
# calls: its cells read the endpoints through the value
# `_ppl_cell_joint_endpoints(constructor, (arguments…))` computes from the
# authored syntax, which C++ does not translate yet. `@kernel` endpoints are
# composed into the program instead (`ParameterGeometry`), and translate.
# `jax_source` translates callbacks.
function _cpp_check_cell_callbacks(plan, entry)
    geometries = Symbol[]
    for r in entry.recipes
        src = r.source
        Meta.isexpr(src, :call) || continue
        f = src.args[1]
        f = f isa GlobalRef && isdefined(f.mod, f.name) ? getglobal(f.mod, f.name) : f
        f === _ppl_cell_joint_endpoints || continue
        append!(geometries, (Symbol(rstrip(String(o.name), '_')) for o in r.outputs))
    end
    isempty(geometries) && return nothing
    names = sort!(unique!([c.name for c in values(plan.cell_geometries)
        if Symbol(:_rkppl_latent_, c.name, :_geometry) in geometries]))
    throw(ContractValidationError("[cpp] the geometry of cell latent " *
        join(("`$n`" for n in (isempty(names) ? [:unknown] : names)), ", ") *
        " has a Julia callback as its `constrain` or `logjac` endpoint, which has no C++ " *
        "translation yet; a `ParameterGeometry` whose endpoints are `@kernel` graphs is " *
        "composed into the program and translates (`jax_source` translates callbacks)"))
end

function _entry_build(built, plan, what)
    built = _binding_build(built, plan)
    isbound(plan) || throw(ContractValidationError(
        "[cpp] $what requires a bound plan (bind_data first)"))
    _check_built_program(built, plan)
    built
end

# The build of a bound `plan` and its model-wide data-versus-varying split
# (`ReactiveKernels.cpp_data_split`) around the sampler boundary, checked as
# every entry checks it; `what` names the caller in the refusal of an unbound
# plan. Deriving the split once against `:sampler` keeps `want = :data`,
# `entry_data`, `entry_kernel`, `:sampler`, `:prior`, `:likelihood`,
# `:log_jacobian` and auxiliary wants on one consistent data boundary.
function _entry_split(built, plan, what)
    built = _entry_build(built, plan, what)
    callees = _capture_callees(plan)
    split, inputs = _entry_data_split(plan, _callee_model_spec(built, plan, callees), callees,
        workflow_wants(:sampler))
    built, split, inputs
end

# `spec`, a graph of the bound program, split into what it computes from the
# data alone and the cut to `want` (a port or a tuple of them) that takes those
# values, with the inputs of both (`_cpp_boundary`). `varying` types the inputs
# that vary beside the packed point.
function _entry_data_split(plan, spec, callees, want; varying = (;))
    inputs, keep, b = _cpp_boundary(plan, _cpp_base(plan, callees))
    bound = _query_bound(plan)
    # A binding-derived value the C ABI does not carry (a dotted cell latent's
    # blocks, a vector of ranges) is no output of the data entry: the sampler
    # computes it from the prepared values it reads, as RK's split does for
    # every value it does not prepare (`cpp_data_split`).
    filter!(d -> _cpp_publishes(bound[d]), keep)
    # A function the model captured (`bindings`) is no input: every entry,
    # the data entry included, translates its calls with the function the
    # definition bound, as a module's function translates.
    data_inputs = Tuple(first(p) for p in inputs if first(p) !== :unconstrained)
    spec = _cpp_extent_spec(_cpp_range_spec(spec, plan, b.ranges), b.extents, plan,
        data_inputs)
    base_have = (Tuple(first(p) for p in inputs)..., keys(varying)...)
    # A binding-derived value the graph cannot compute from the data (the
    # presence mask of a response with missing entries) has no C++ entry yet,
    # also for the entries that read it.
    if !isempty(keep)
        try
            _absent_refusal(plan, spec, data_inputs, Tuple(keep)) do
                ReactiveKernels.plan(spec; have = data_inputs, want = Tuple(keep))
            end
        catch e
            e isa ReactiveKernels.PlanningError || rethrow()
            missing_ = [d for d in keep if !_cpp_plans(spec, data_inputs, d)]
            throw(ContractValidationError("[cpp] the program cannot compute " *
                join(("`$d`" for d in missing_), ", ") * " from the data in the graph, " *
                "so it has no C++ entry yet; binding computes it on the host"))
        end
    end
    base_types = NamedTuple{base_have}(Tuple(
        p === :unconstrained ? Vector{Float64} : haskey(varying, p) ? varying[p] :
        typeof(bound[p]) for p in base_have))
    split = if isempty(data_inputs)
        if isempty(keep)
            (; data = nothing, varying = spec, prepared = Symbol[], types = base_types)
        else
            kept = Tuple(keep)
            kept_types = NamedTuple{kept}(Tuple(_entry_type(bound[k]) for k in kept))
            (; data = ReactiveKernels.extract(spec; have = (), want = kept),
               varying = spec, prepared = copy(keep),
               types = merge(base_types, kept_types))
        end
    else
        _absent_refusal(plan, spec, base_have, want isa Tuple ? want : (want,)) do
            ReactiveKernels.cpp_data_split(spec;
                data = data_inputs,
                have = base_have,
                want,
                types = base_types,
                keep = Tuple(keep))
        end
    end
    split, inputs
end

_declared_type(::ReactiveKernels.Value{T}) where {T} = T

# Whether a data entry publishes a value binding computed: one the C ABI
# carries, or a unit range of integers, which it publishes as the vector of its
# elements (`cpp_data_split`'s `keep`).
_cpp_publishes(x) = x isa AbstractUnitRange{<:Integer} ||
    ReactiveKernels._cpp_crosses_abi(_entry_type(x))

# The type an entry's caller passes a given value as: an array dense, as the
# C ABI takes it (a value the program computes may be a view), a tuple
# elementwise, anything else as it is.
_entry_type(x) = typeof(x)
_entry_type(::AbstractArray{T,N}) where {T,N} = Array{T,N}
_entry_type(x::Tuple) = Tuple{map(_entry_type, x)...}

# The values a cut's caller gives (`have`), checked against the entries'
# boundary: the data, under their ports' names and the caller's, and what the
# data entry computes are inputs already, and the data entry takes nothing else.
function _entry_given(spec, inputs, derived, want, have)
    taken = Set{Symbol}(Iterators.flatten((first.(inputs), last.(inputs), derived)))
    given = _given_values("[cpp]", spec, taken, have)
    want === :data && !isempty(given) && throw(ContractValidationError("[cpp] the data " *
        "entry (`want = :data`) computes from the data alone, so it takes no given " *
        "values (`have`)"))
    given
end

# The values a cut's caller gives instead of the program computing them
# (`have`): values of the program by name, in the order named. `taken` names
# what the boundary takes already (the packed point, the data under every name,
# what binding computes from them); `what` prefixes a refusal.
function _given_values(what, spec, taken, have)
    given = have isa Symbol ? (have,) : Tuple(have)
    ports = getfield(spec, :ports)
    for nm in given
        nm isa Symbol || throw(ArgumentError("$what `have` names values of the " *
            "program by their names, Symbols; got $(repr(nm))"))
        nm === :unconstrained && throw(ContractValidationError("$what `have` names " *
            "`unconstrained`, which a query or an entry already takes first"))
        nm in taken && throw(ContractValidationError("$what `have` names `$nm`, which " *
            "comes from the data; give values the program computes, such as a " *
            "parameter or a definition"))
        haskey(ports, nm) || throw(ContractValidationError("$what `have` names `$nm`, " *
            "which is not a value of the program"))
    end
    allunique(given) || throw(ContractValidationError("$what `have` names `" *
        string(first(n for n in given if count(==(n), given) > 1)) * "` twice"))
    given
end

# An entry's spec, HAVE ports, WANT (port => name in an output record) and RK's
# plan of the cut, refused as every entry refuses it.
function _entry_selection(plan, split, inputs, want, given = ())
    data_inputs = Tuple(first(p) for p in inputs if first(p) !== :unconstrained)
    prepared = split.prepared
    if want === :data
        split.data === nothing && throw(ContractValidationError("[cpp] this model computes " *
            "nothing from its data before its entries: they take the data as given, " *
            "so it has no `want = :data` entry"))
        spec = split.data
        have, wants = data_inputs, [d => d for d in prepared]
    else
        spec = split.varying
        have, wants = (first.(inputs)..., prepared..., given...), _cpp_wants(want)
    end
    p = _absent_refusal(plan, spec, have, Tuple(first.(wants))) do
        ReactiveKernels.plan(spec; have, want = Tuple(first.(wants)))
    end
    spec, have, wants, p
end

# A gradient entry differentiates with respect to the packed parameters. The
# data, what the data entry computes from them, and frozen values (data-only
# definitions of another binding) stay constant, so naming one is refused
# here. RK checks every other name against the entry's inputs, which carry the
# caller's names (`labels` above), so an internal port is not an input, and
# refuses a runtime, WANT or port type its gradient entry does not support.
function _cpp_check_gradient(ports, want, inputs, derived)
    isempty(ports) && return nothing
    want === :data && throw(ContractValidationError("[cpp] the data entry " *
        "(`want = :data`) computes from the data alone, so it has no gradient entry; " *
        "ask `gradient = :unconstrained` of an entry that reads the parameters, " *
        "such as `want = :sampler`"))
    data = Set{Symbol}(last(p) for p in inputs if first(p) !== :unconstrained)
    union!(data, derived)
    for port in ports
        port in data && throw(ContractValidationError("[cpp] `gradient` names `$port`, " *
            "a data input: a gradient entry differentiates with respect to " *
            "`unconstrained`, the packed parameters, and keeps the data constant"))
    end
    nothing
end

_cpp_plans(spec, have, want) =
    try
        ReactiveKernels.plan(spec; have, want = (want,))
        true
    catch e
        e isa ReactiveKernels.PlanningError || rethrow()
        false
    end

# A per-element bound whose size differs from its declared array's
# (`_array_prior_cells`): the dimension error, status 1
# (`std::invalid_argument` in the exception runtime), where native evaluation
# throws a `DimensionMismatch`. The message names no sizes, which the C++
# message does not format.
ReactiveKernels._cpp_external_call(ctx, ::typeof(_array_prior_cells_mismatch), args) =
    ReactiveKernels._cpp_throw!(ctx, Any[ReactiveKernels._cpp_exception(ctx, DimensionMismatch,
        Any[ReactiveKernels._cpp_literal(ctx, "a per-element prior argument does not match " *
            "the size of its array")])])

# The length check of a multivariate slice prior's vector argument
# (`_check_slice_vector_arg`), such as a Dirichlet's concentration: a vector
# shared by every slice must have the slices' length, else the dimension error
# as above. An argument given per slice is not translated yet.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_check_slice_vector_arg), args)
    length(args) == 4 || ReactiveKernels._cpp_error(ctx, "`_check_slice_vector_arg` takes four operands")
    a = ReactiveKernels._cpp_value(ctx, args[2])
    a.T <: AbstractVector || ReactiveKernels._cpp_error(ctx, "a multivariate slice prior's ",
        "argument given per slice (", a.T, ") is not translated yet; a vector shared by every slice is")
    k = ReactiveKernels._cpp_value(ctx, args[4])
    message = ReactiveKernels._cpp_string_literal("a slice prior's vector argument does not " *
        "have the length of its slices")
    ReactiveKernels._cpp_guard!(ctx, "rk_cpp::length($(a.code)) != $(k.code)", 1,
        "std::invalid_argument($message)")
    ReactiveKernels._CppValue("", Nothing)
end

# Plain helpers of the multivariate slice densities (src/mv_slices.jl): the
# slices' number and length, a vector as one row, and the `Float64` methods that
# hand a solve and its margins to their recorded loops. Each is translated from
# the method's own definition, as RK translates another package's plain helper
# (`_cpp_lowered_source`), so that definition stays the only one.
const _CppSliceHelper = Union{typeof(_slice_count),typeof(_slice_length),typeof(_slice_rows),
    typeof(_arg_rows),typeof(_row_of),typeof(_lower_solve_rows),typeof(_solved_rows_logpdf),
    typeof(_solved_rows_mvt_logpdf)}
function ReactiveKernels._cpp_external_call(ctx, f::_CppSliceHelper, args)
    types = ReactiveKernels._cpp_argtypes(args)
    source = all(T -> T isa Type, types) ? ReactiveKernels._lowered_source(f, types) : nothing
    source isa Tuple || ReactiveKernels._cpp_error(ctx, source === nothing ?
        "`$f` with operands of types $types is not translated yet" : source)
    return ReactiveKernels._cpp_lowered_call(ctx, f, args, types, source)
end

# A plain numeric C++ input has neither missing values nor a level pool.
# DataAPI.levels therefore sorts the distinct labels. The recorded body of
# _ppl_unique already gives first-occurrence order through RK's unique.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_levels), args)
    labels = ReactiveKernels._cpp_call(ctx, unique, args)
    ReactiveKernels._cpp_call(ctx, sort, Any[labels])
end

# A bound copy is its value (`_bound_value(_rkppl_value_s)` reads `s`).
ReactiveKernels._cpp_external_call(ctx,
        ::Union{typeof(_bound_value),typeof(_bound_array_value)}, args) =
    ReactiveKernels._cpp_value(ctx, only(args))

# The program's check of its packed point (`_ppl_check_packed`): the length of
# `unconstrained` is the binding's packed total, else the length error
# (status 2; `std::length_error` in the exception runtime), where native
# evaluation throws a `ContractValidationError`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_check_packed), args)
    point, total = (ReactiveKernels._cpp_value(ctx, a) for a in args)
    ReactiveKernels._cpp_guard!(ctx, "rk_cpp::length($(point.code)) != $(total.code)", 2,
        "std::length_error(\"[layout] packed length differs from the layout total\")")
    ReactiveKernels._CppValue("", Nothing)
end

# The broadcast row count of bound values (`_observation_rows`), read when the
# entry runs, so one source serves every binding: a number has one row, an
# array the length of its first axis, and the rows of several values combine
# as `Base.Broadcast.broadcast_shape` combines their first axes. One row
# yields to the other count and equal counts agree; two different counts,
# neither one, are the dimension error (status 1; `std::invalid_argument` in
# the exception runtime), where native evaluation throws a `DimensionMismatch`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_observation_rows), args)
    isempty(args) && ReactiveKernels._cpp_error(ctx, "`_observation_rows` of no values")
    rows = map(args) do a
        v = ReactiveKernels._cpp_value(ctx, ReactiveKernels._cpp_literal(ctx, a))
        v.T <: Union{Bool,Integer,AbstractFloat} && return "int64_t(1)"
        v.T <: AbstractVector && return "rk_cpp::length($(v.code))"
        v.T <: AbstractMatrix && return ReactiveKernels._cpp_call(ctx, size,
            Any[v, ReactiveKernels._cpp_literal(ctx, Int64(1))]).code
        ReactiveKernels._cpp_error(ctx, "the rows of a ", v.T, " are not translated yet; ",
            "of numbers, vectors and matrices they are")
    end
    length(rows) == 1 && return ReactiveKernels._CppValue(only(rows), Int64)
    n = ReactiveKernels._cpp_name!(ctx, :observation_rows)
    ReactiveKernels._cpp_line!(ctx, "int64_t $n = $(first(rows));")
    for r in rows[2:end]
        m = ReactiveKernels._cpp_name!(ctx, :observation_rows_operand)
        ReactiveKernels._cpp_line!(ctx, "const int64_t $m = $r;")
        ReactiveKernels._cpp_guard!(ctx, "$n != $m && $n != 1 && $m != 1", 1,
            "std::invalid_argument(\"arrays could not be broadcast to a common size\")")
        ReactiveKernels._cpp_line!(ctx, "$n = ($n == 1 ? $m : $n);")
    end
    ReactiveKernels._CppValue(n, Int64)
end

# An undotted constructor's argument, or the value an undotted univariate
# factor scores, is a number (`_one_distribution_argument`): a number passes
# unchanged. The emitter reads the value's type, so anything else is refused
# here with the message lowering wrote for the statement, as `jax_source`
# refuses it and native evaluation throws it.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_one_distribution_argument), args)
    value = ReactiveKernels._cpp_value(ctx, ReactiveKernels._cpp_literal(ctx, first(args)))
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
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_conditioned_scalar_value), args)
    length(args) == 1 || ReactiveKernels._cpp_error(ctx, "`_conditioned_scalar_value` takes one operand")
    value = ReactiveKernels._cpp_value(ctx, ReactiveKernels._cpp_literal(ctx, only(args)))
    value.T <: Number || ReactiveKernels._cpp_error(ctx, "a conditioned scalar of type ",
        value.T, " is not translated; a number is")
    value
end

# A location of unknown shape over its `n` observation rows (`_ppl_rows`), as
# Julia's `ones(n) .* x` gives it: a fresh vector of `Float64`s. A number fills
# the rows; a vector of `n` entries gives its entries, and one of one entry
# fills the rows with it; a vector of another length is the dimension error
# (status 1; `std::invalid_argument` in the exception runtime), where native
# evaluation throws a `DimensionMismatch`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_rows), args)
    length(args) == 2 || ReactiveKernels._cpp_error(ctx, "`_ppl_rows` takes two operands")
    x, n = (ReactiveKernels._cpp_value(ctx, ReactiveKernels._cpp_literal(ctx, a)) for a in args)
    n.T === Int64 || ReactiveKernels._cpp_error(ctx, "`_ppl_rows` of ", n.T, " rows is not translated")
    numerical = Union{Bool,Integer,AbstractFloat}
    if x.T <: numerical
        value = x.T === Float64 ? x : ReactiveKernels._cpp_call(ctx, Float64, Any[x])
        return ReactiveKernels._cpp_call(ctx, fill, Any[value, n])
    end
    x.T <: AbstractVector{<:numerical} || ReactiveKernels._cpp_error(ctx,
        "the rows of a ", x.T, " location are not translated yet; of a number or a numerical vector they are")
    name(s) = ReactiveKernels._cpp_name!(ctx, s)
    line(s) = ReactiveKernels._cpp_line!(ctx, s)
    v, m, k, r, i = name.((:rows_value, :rows, :rows_value_length, :rows_located, :rows_position))
    line("auto&& $v = $(x.code);")
    line("const int64_t $m = $(n.code);")
    line("const int64_t $k = rk_cpp::length($v);")
    ReactiveKernels._cpp_guard!(ctx, "$k != $m && $k != 1", 1,
        "std::invalid_argument(\"arrays could not be broadcast to a common size\")")
    line("auto $r = rk_cpp::filled<double>($m, 0.0);")
    line("for (int64_t $i = 1; $i <= $m; ++$i) {")
    ReactiveKernels._cpp_store!(ctx, r, i,
        "static_cast<double>(rk_cpp::at($v, $k == 1 ? int64_t(1) : $i))")
    line("}")
    ReactiveKernels._CppValue(r, Vector{Float64}, true)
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

_cpp_cell_operand(ctx, a) = ReactiveKernels._cpp_value(ctx, ReactiveKernels._cpp_literal(ctx, a))
_cpp_cell_extent_type(T) = T in (Int64, Int32)

# Every index's shape of a joint latent (`_ppl_cell_joint_shapes`): its
# geometry's extents there, each a nonnegative integer, else the argument
# error (status 1; `std::invalid_argument` in the exception runtime), where
# native evaluation throws an `ArgumentError`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_joint_shapes), args)
    length(args) == 3 || ReactiveKernels._cpp_error(ctx, "`_ppl_cell_joint_shapes` takes three operands")
    _cpp_cell_shapes(ctx, args[2], args[3])
end

# Every index's dimensions of a dotted or sliced cell latent
# (`_ppl_cell_latent_shapes`), from the column of each index's dimensions:
# with a declared rank, the cells must have it.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_latent_shapes), args)
    length(args) in (2, 3) || ReactiveKernels._cpp_error(ctx,
        "`_ppl_cell_latent_shapes` takes two or three operands")
    _cpp_cell_shapes(ctx, args[2], length(args) == 3 ? args[3] : nothing)
end

function _cpp_cell_shapes(ctx, operand, declared)
    cells = _cpp_cell_operand(ctx, operand)
    D = cells.T <: AbstractVector ? eltype(cells.T) : Any
    D isa DataType && D <: Tuple && isconcretetype(D) && all(_cpp_cell_extent_type, fieldtypes(D)) ||
        ReactiveKernels._cpp_error(ctx, "a cell latent's shapes from ", cells.T, " are not ",
            "translated; from a vector of tuples of Int64 or Int32 they are")
    N = fieldcount(D)
    if declared !== nothing
        rank = declared isa ReactiveKernels._CppValue ? declared.literal : declared
        rank == N || ReactiveKernels._cpp_error(ctx, "a cell latent has ", N,
            " dimensions at every index, its declaration ", something(rank, "a rank read at run time"))
    end
    name(s) = ReactiveKernels._cpp_name!(ctx, s)
    line(s) = ReactiveKernels._cpp_line!(ctx, s)
    c, n, out, k, e = name.((:cell_extents, :cell_count, :cell_shapes, :cell_index, :cell_entry))
    shape = ReactiveKernels._cpp_type(NTuple{N,Int})
    line("auto&& $c = $(cells.code);")
    line("const int64_t $n = rk_cpp::length($c);")
    line("auto $out = rk_cpp::filled<$shape>($n, $shape{});")
    line("for (int64_t $k = 1; $k <= $n; ++$k) {")
    line("  const auto $e = rk_cpp::at($c, $k);")
    N == 0 || ReactiveKernels._cpp_guard!(ctx, join(("std::get<$(i - 1)>($e) < 0" for i in 1:N), " || "), 1,
        "std::invalid_argument(\"a cell latent's geometry has a negative extent\")")
    ReactiveKernels._cpp_store!(ctx, out, k, "std::make_tuple(" *
        join(("static_cast<int64_t>(std::get<$(i - 1)>($e))" for i in 1:N), ", ") * ")")
    line("}")
    ReactiveKernels._CppValue(out, Vector{NTuple{N,Int}}, true)
end

# The offsets of a joint latent's blocks (`_ppl_cell_joint_offsets`):
# `[0; cumsum(sizes)]`, each size a nonnegative integer, else the argument
# error as above.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_joint_offsets), args)
    length(args) == 2 || ReactiveKernels._cpp_error(ctx, "`_ppl_cell_joint_offsets` takes two operands")
    sizes = _cpp_cell_operand(ctx, args[2])
    sizes.T <: AbstractVector && _cpp_cell_extent_type(eltype(sizes.T)) ||
        ReactiveKernels._cpp_error(ctx, "a cell latent's offsets from ", sizes.T, " are not ",
            "translated; from a vector of Int64 or Int32 they are")
    name(s) = ReactiveKernels._cpp_name!(ctx, s)
    line(s) = ReactiveKernels._cpp_line!(ctx, s)
    s, n, out, k, m = name.((:cell_sizes, :cell_count, :cell_offsets, :cell_index, :cell_size))
    line("auto&& $s = $(sizes.code);")
    line("const int64_t $n = rk_cpp::length($s);")
    line("auto $out = rk_cpp::filled<int64_t>($n + 1, int64_t(0));")
    line("for (int64_t $k = 1; $k <= $n; ++$k) {")
    line("  const int64_t $m = static_cast<int64_t>(rk_cpp::at($s, $k));")
    ReactiveKernels._cpp_guard!(ctx, "$m < 0", 1,
        "std::invalid_argument(\"a cell latent's geometry has a negative packed dimension\")")
    ReactiveKernels._cpp_store!(ctx, out, "$k + 1", "rk_cpp::at($out, $k) + $m")
    line("}")
    ReactiveKernels._CppValue(out, Vector{Int64}, true)
end

# Every index's block of the packed vector (`_ppl_cell_blocks`):
# `(offsets[k] + 1):offsets[k + 1]`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_blocks), args)
    length(args) == 1 || ReactiveKernels._cpp_error(ctx, "`_ppl_cell_blocks` takes one operand")
    offsets = _cpp_cell_operand(ctx, only(args))
    offsets.T <: AbstractVector{Int64} || ReactiveKernels._cpp_error(ctx, "a cell latent's ",
        "blocks from ", offsets.T, " are not translated; from a vector of Int64 they are")
    name(s) = ReactiveKernels._cpp_name!(ctx, s)
    line(s) = ReactiveKernels._cpp_line!(ctx, s)
    o, n, out, k = name.((:cell_offsets, :cell_count, :cell_blocks, :cell_index))
    line("auto&& $o = $(offsets.code);")
    line("const int64_t $n = std::max<int64_t>(rk_cpp::length($o) - 1, 0);")
    line("auto $out = rk_cpp::filled<rk_cpp::range>($n, rk_cpp::range{1, 0});")
    line("for (int64_t $k = 1; $k <= $n; ++$k) {")
    ReactiveKernels._cpp_store!(ctx, out, k,
        "rk_cpp::range{rk_cpp::at($o, $k) + 1, rk_cpp::at($o, $k + 1)}")
    line("}")
    ReactiveKernels._CppValue(out, Vector{UnitRange{Int}}, true)
end

# An index's position in its plate's domain (`_ppl_cell_scan_position`), which
# picks its row of the tables: in a unit range, its offset from the first
# entry, plus one, as `jax_source` computes it. Another domain is refused.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_scan_position), args)
    length(args) == 2 || ReactiveKernels._cpp_error(ctx, "`_ppl_cell_scan_position` takes two operands")
    r, i = (ReactiveKernels._cpp_value(ctx, a) for a in args)
    r.T <: AbstractUnitRange{Int64} && i.T === Int64 || ReactiveKernels._cpp_error(ctx,
        "an index's position in a plate domain of type ", r.T, " is not translated; ",
        "in a unit range of Int64 it is")
    ReactiveKernels._CppValue("($(i.code) - ($(r.code)).first + 1)", Int64)
end

# The packed total of a cell latent (`_ppl_cell_latent_size`), the last offset.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_latent_size), args)
    length(args) == 1 || ReactiveKernels._cpp_error(ctx, "`_ppl_cell_latent_size` takes one operand")
    offsets = _cpp_cell_operand(ctx, only(args))
    offsets.T <: AbstractVector{Int64} || ReactiveKernels._cpp_error(ctx, "a cell latent's ",
        "packed total from ", offsets.T, " is not translated; from a vector of Int64 it is")
    o = ReactiveKernels._cpp_name!(ctx, :cell_offsets)
    ReactiveKernels._cpp_line!(ctx, "auto&& $o = $(offsets.code);")
    ReactiveKernels._CppValue("rk_cpp::at($o, rk_cpp::length($o))", Int64)
end

# A joint latent's value checked against its shape at its index
# (`_ppl_cell_joint_checked`): an array of that shape, else the argument error
# as above. The value is the result. A value whose type cannot have the shape
# is refused here: native evaluation throws for every index.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_joint_checked), args)
    length(args) == 3 || ReactiveKernels._cpp_error(ctx, "`_ppl_cell_joint_checked` takes three operands")
    value, shape = _cpp_cell_operand(ctx, args[1]), _cpp_cell_operand(ctx, args[2])
    shape.T <: Tuple && isconcretetype(shape.T) && all(==(Int64), fieldtypes(shape.T)) ||
        ReactiveKernels._cpp_error(ctx, "a cell latent's shape of type ", shape.T, " is not ",
            "translated; a tuple of Int64 is")
    N = fieldcount(shape.T)
    N == 0 ? value.T <: Number : value.T <: AbstractArray && ndims(value.T) == N ||
        ReactiveKernels._cpp_error(ctx, "a cell latent's geometry constrains its coordinates ",
            "to a ", value.T, ", which never has its shape of ", N, " dimensions")
    N == 0 && return value
    name(s) = ReactiveKernels._cpp_name!(ctx, s)
    v, s = name(:cell_value), name(:cell_shape)
    ReactiveKernels._cpp_line!(ctx, "auto&& $v = $(value.code);")
    ReactiveKernels._cpp_line!(ctx, "const auto $s = $(shape.code);")
    held = ReactiveKernels._CppValue(v, value.T, value.owned)
    sizes = [ReactiveKernels._cpp_call(ctx, size, Any[held,
        ReactiveKernels._cpp_literal(ctx, Int64(d))]).code for d in 1:N]
    ReactiveKernels._cpp_guard!(ctx, join(("($(sizes[d])) != std::get<$(d - 1)>($s)" for d in 1:N), " || "), 1,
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
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_latent_dims), args)
    length(args) == 1 || ReactiveKernels._cpp_error(ctx, "`_ppl_cell_latent_dims` takes one operand")
    axes = _cpp_cell_operand(ctx, only(args))
    A = axes.T
    A isa DataType && A <: Tuple && isconcretetype(A) && all(F -> F <: AbstractUnitRange, fieldtypes(A)) ||
        ReactiveKernels._cpp_error(ctx, "a cell latent's dimensions from axes of type ", A,
            " are not translated; from a tuple of unit ranges they are")
    N = fieldcount(A)
    t = ReactiveKernels._cpp_name!(ctx, :cell_axes)
    ReactiveKernels._cpp_line!(ctx, "const auto $t = $(axes.code);")
    ReactiveKernels._CppValue("std::make_tuple(" *
        join(("rk_cpp::length(std::get<$(d - 1)>($t))" for d in 1:N), ", ") * ")", NTuple{N,Int})
end

# The rank of every index's dimensions, from the type of a table of them.
function _cpp_cell_rank(ctx, dims, what)
    D = dims.T <: AbstractVector ? eltype(dims.T) : dims.T
    D isa DataType && D <: Tuple && isconcretetype(D) && all(==(Int64), fieldtypes(D)) ||
        ReactiveKernels._cpp_error(ctx, what, " from ", dims.T, " are not translated; ",
            "from tuples of Int64 they are")
    fieldcount(D)
end

# The packed size of an index's dimensions, the product of its extents.
_cpp_cell_size(e, N) = N == 0 ? "int64_t(1)" :
    "(" * join(("std::get<$(d - 1)>($e)" for d in 1:N), " * ") * ")"

# The offsets of a dotted latent's blocks (`_ppl_cell_latent_offsets`):
# `[0; cumsum(prod.(dims))]`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_latent_offsets), args)
    length(args) == 1 || ReactiveKernels._cpp_error(ctx, "`_ppl_cell_latent_offsets` takes one operand")
    dims = _cpp_cell_operand(ctx, only(args))
    dims.T <: AbstractVector || ReactiveKernels._cpp_error(ctx, "a cell latent's offsets from ",
        dims.T, " are not translated; from a vector of tuples of Int64 they are")
    N = _cpp_cell_rank(ctx, dims, "a cell latent's offsets")
    name(s) = ReactiveKernels._cpp_name!(ctx, s)
    line(s) = ReactiveKernels._cpp_line!(ctx, s)
    d, n, out, k, e = name.((:cell_dims, :cell_count, :cell_offsets, :cell_index, :cell_entry))
    line("auto&& $d = $(dims.code);")
    line("const int64_t $n = rk_cpp::length($d);")
    line("auto $out = rk_cpp::filled<int64_t>($n + 1, int64_t(0));")
    line("for (int64_t $k = 1; $k <= $n; ++$k) {")
    line("  const auto $e = rk_cpp::at($d, $k);")
    ReactiveKernels._cpp_store!(ctx, out, "$k + 1", "rk_cpp::at($out, $k) + " * _cpp_cell_size(e, N))
    line("}")
    ReactiveKernels._CppValue(out, Vector{Int64}, true)
end

# The axes of an earlier array latent of the cell at its position
# (`_ppl_cell_latent_axes`): `map(Base.OneTo, dims[pos])`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_latent_axes), args)
    length(args) == 2 || ReactiveKernels._cpp_error(ctx, "`_ppl_cell_latent_axes` takes two operands")
    dims, pos = (_cpp_cell_operand(ctx, a) for a in args)
    dims.T <: AbstractVector && pos.T === Int64 || ReactiveKernels._cpp_error(ctx,
        "the axes of a cell latent from ", dims.T, " at a ", pos.T, " are not translated; ",
        "from a vector of tuples of Int64 at an Int64 they are")
    N = _cpp_cell_rank(ctx, dims, "the axes of a cell latent")
    e = ReactiveKernels._cpp_name!(ctx, :cell_entry)
    ReactiveKernels._cpp_line!(ctx, "const auto $e = rk_cpp::at($(dims.code), $(pos.code));")
    ReactiveKernels._CppValue("std::make_tuple(" *
        join(("rk_cpp::range{1, std::get<$(d - 1)>($e)}" for d in 1:N), ", ") * ")",
        NTuple{N,Base.OneTo{Int}})
end

# Axes from extents: `(1:n₁, 1:n₂, …)`.
_cpp_cell_axes_value(extents) = ReactiveKernels._CppValue("std::make_tuple(" *
    join(("rk_cpp::range{1, $e}" for e in extents), ", ") * ")",
    NTuple{length(extents),Base.OneTo{Int}})

# The axes of a model array declared with `1:n` axes (`_ppl_cell_declared_axes`):
# each extent a nonnegative integer, else the argument error (status 1;
# `std::invalid_argument` in the exception runtime), where native evaluation
# throws an `ArgumentError`.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_declared_axes), args)
    extents = map(args) do a
        n = _cpp_cell_operand(ctx, a)
        _cpp_cell_extent_type(n.T) || ReactiveKernels._cpp_error(ctx,
            "a declared extent of type ", n.T, " is not translated; of Int64 or Int32 it is")
        e = ReactiveKernels._cpp_name!(ctx, :cell_extent)
        ReactiveKernels._cpp_line!(ctx, "const int64_t $e = static_cast<int64_t>($(n.code));")
        ReactiveKernels._cpp_guard!(ctx, "$e < 0", 1, "std::invalid_argument(\"a cell " *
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
    name(s) = ReactiveKernels._cpp_name!(ctx, s)
    if T <: Tuple && isconcretetype(T) && all(F -> F <: AbstractUnitRange, fieldtypes(T))
        t = name(:cell_operand_axes)
        ReactiveKernels._cpp_line!(ctx, "const auto $t = $(v.code);")
        return ["rk_cpp::length(std::get<$(d - 1)>($t))" for d in 1:fieldcount(T)], false
    end
    if T <: AbstractVector && !(T <: LinearAlgebra.Adjoint || T <: LinearAlgebra.Transpose)
        x = name(:cell_operand)
        ReactiveKernels._cpp_line!(ctx, "auto&& $x = $(v.code);")
        return ["rk_cpp::length($x)"], false
    end
    if T <: AbstractMatrix && !(T <: LinearAlgebra.Adjoint || T <: LinearAlgebra.Transpose)
        x = name(:cell_operand)
        ReactiveKernels._cpp_line!(ctx, "auto&& $x = $(v.code);")
        val = ReactiveKernels._CppValue(x, T)
        return [ReactiveKernels._cpp_call(ctx, size, Any[val, ReactiveKernels._cpp_literal(ctx, Int64(d))]).code
            for d in 1:2], false
    end
    ReactiveKernels._cpp_error(ctx, "the axes of a ", T, " operand of a cell latent's ",
        "argument are not translated; of numbers, vectors, matrices and axes they are")
end

# A guard that two extents agree, else the dimension error (status 1;
# `std::invalid_argument` in the exception runtime), where native evaluation
# throws a `DimensionMismatch`.
_cpp_cell_same_extent!(ctx, a, b, what) = ReactiveKernels._cpp_guard!(ctx, "($a) != ($b)", 1,
    "std::invalid_argument(\"a cell latent argument $what\")")

# The axes of a product in a cell latent's argument (`_ppl_cell_product_axes`):
# the native rule, left to right, on the operands' ranks, which their types
# give; the extents are checked when the entry runs.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_product_axes), args)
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
            ReactiveKernels._cpp_error(ctx, "a cell latent argument multiplies arrays of ",
                length(acc), " and ", length(lens), " dimensions with `*`, which Julia does not")
        end
    end
    acc === nothing && return ReactiveKernels._CppValue("std::make_tuple()", Tuple{})
    _cpp_cell_axes_value(acc)
end

# The axes of `vcat(…)` and `hcat(…)` in a cell latent's argument
# (`_ppl_cell_vcat_axes`, `_ppl_cell_hcat_axes`), by the native rule.
for (f, vertical) in ((:_ppl_cell_vcat_axes, true), (:_ppl_cell_hcat_axes, false))
    @eval function ReactiveKernels._cpp_external_call(ctx, ::typeof($f), args)
        ops = [first(_cpp_cell_shape_operand(ctx, a)) for a in args]
        any(o -> length(o) > 2, ops) && ReactiveKernels._cpp_error(ctx, "a cell latent ",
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
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_latent_entries), args)
    RK = ReactiveKernels
    length(args) == 3 || RK._cpp_error(ctx, "`_ppl_cell_latent_entries` takes three operands")
    x, dims, block = (_cpp_cell_operand(ctx, a) for a in args)
    N = _cpp_cell_rank(ctx, dims, "a cell latent argument's dimensions")
    block.T <: AbstractUnitRange{Int64} || RK._cpp_error(ctx, "a cell latent's block of type ",
        block.T, " is not translated; a unit range of Int64 is")
    name(s) = RK._cpp_name!(ctx, s)
    line(s) = RK._cpp_line!(ctx, s)
    numerical = Union{Bool,Integer,AbstractFloat}
    if x.T <: numerical
        return RK._cpp_call(ctx, fill, Any[x, RK._CppValue("rk_cpp::length($(block.code))", Int64)])
    end
    x.T <: Union{AbstractVector{<:numerical},AbstractMatrix{<:numerical}} || RK._cpp_error(ctx,
        "a cell latent argument of type ", x.T, " is not translated yet; a number, ",
        "a numerical vector or a numerical matrix is")
    M = ndims(x.T)
    E = eltype(x.T)
    v, s, out, n, k, r = name.((:cell_argument, :cell_shape, :cell_entries, :cell_length,
        :cell_position, :cell_rest))
    line("auto&& $v = $(x.code);")
    line("const auto $s = $(dims.code);")
    held = RK._CppValue(v, x.T, x.owned)
    sizes = String[]
    for d in 1:M
        z = name(:cell_argument_size)
        line("const int64_t $z = $(RK._cpp_call(ctx, size, Any[held, RK._cpp_literal(ctx, Int64(d))]).code);")
        push!(sizes, z)
    end
    # Each of the argument's axes is a singleton or the dimension's own; an
    # axis past the dimensions is a singleton.
    mismatch = join((d <= N ? "($(sizes[d]) != 1 && $(sizes[d]) != std::get<$(d - 1)>($s))" :
                     "$(sizes[d]) != 1" for d in 1:M), " || ")
    RK._cpp_guard!(ctx, mismatch, 1,
        "std::invalid_argument(\"a cell latent argument does not broadcast to its index's dimensions\")")
    line("const int64_t $n = rk_cpp::length($(block.code));")
    line("auto $out = rk_cpp::filled<$(RK._cpp_type(E))>($n, $(RK._cpp_type(E))(0));")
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
        RK._CppValue(p, Int64)
    end
    entry = RK._cpp_call(ctx, getindex, Any[held, positions...])
    RK._cpp_store!(ctx, out, k, "static_cast<$(RK._cpp_type(E))>($(entry.code))")
    line("}")
    RK._CppValue(out, Vector{E}, true)
end

# Every index's entries, in plate order, in one vector of `n` entries
# (`_ppl_cell_latent_flatten`).
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_latent_flatten), args)
    RK = ReactiveKernels
    length(args) == 2 || RK._cpp_error(ctx, "`_ppl_cell_latent_flatten` takes two operands")
    cells, count = (_cpp_cell_operand(ctx, a) for a in args)
    C = cells.T <: AbstractVector ? eltype(cells.T) : Any
    C isa Type && C <: AbstractVector && isconcretetype(eltype(C)) && count.T === Int64 ||
        RK._cpp_error(ctx, "a cell latent's entries from ", cells.T, " are not translated; ",
            "from a vector of vectors they are")
    E = eltype(C)
    name(s) = RK._cpp_name!(ctx, s)
    line(s) = RK._cpp_line!(ctx, s)
    c, n, out, k, j, p, cell = name.((:cell_entries, :cell_total, :cell_flat, :cell_index,
        :cell_entry, :cell_flat_position, :cell_entries_at))
    line("auto&& $c = $(cells.code);")
    line("const int64_t $n = $(count.code);")
    line("auto $out = rk_cpp::filled<$(RK._cpp_type(E))>($n, $(RK._cpp_type(E))(0));")
    line("int64_t $p = 0;")
    line("for (int64_t $k = 1; $k <= rk_cpp::length($c); ++$k) {")
    line("  auto&& $cell = rk_cpp::at($c, $k);")
    line("  for (int64_t $j = 1; $j <= rk_cpp::length($cell); ++$j) {")
    line("    ++$p;")
    RK._cpp_store!(ctx, out, p, "rk_cpp::at($cell, $j)")
    line("  }")
    line("}")
    RK._CppValue(out, Vector{E}, true)
end

# A dotted latent's value at an index, from its block (`_ppl_cell_latent_block`):
# its one entry, the block itself, or the block reshaped to its dimensions.
function ReactiveKernels._cpp_external_call(ctx, ::typeof(_ppl_cell_latent_block), args)
    RK = ReactiveKernels
    length(args) == 2 || RK._cpp_error(ctx, "`_ppl_cell_latent_block` takes two operands")
    block, dims = (_cpp_cell_operand(ctx, a) for a in args)
    N = _cpp_cell_rank(ctx, dims, "a cell latent's value")
    N == 0 && return RK._cpp_call(ctx, getindex, Any[block, RK._cpp_literal(ctx, Int64(1))])
    N == 1 && return block
    N == 2 || RK._cpp_error(ctx, "a dotted cell latent holding a rank-", N,
        " array at each index is not translated yet; a number, a vector or a matrix is")
    RK._cpp_call(ctx, reshape, Any[block, dims])
end
