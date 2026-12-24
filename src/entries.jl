# A built program as kernels of its own: the data entry, the entry over the
# prepared data, and what the C++ entries, the JAX modules and the partition
# kernels read of a program. Nothing here prints code: that is in the extensions
# that load with `ReactiveKernelsJAX` and `ReactiveKernelsCpp`.


# The values a program's `constrain` returns: every parameter the program has a
# value of, then `values`. An empty parameter whose size reads data
# (`b[axes(X, 2)]` with no columns) has one, so one program serves every
# binding; a structurally empty one (the thresholds of a two-category ordinal
# response) has none. A joint cell latent packs free coordinates under an
# internal name; the authored plate output holds its constrained values, one per
# cell. A name in `values` that is a parameter (`:mu`, `Symbol("lv.sigma")`) is
# returned once, as the parameter.
function _constrained_values(built, values)
    geometries = built.layout.cell_geometries
    parameters = [haskey(geometries, entry.name) ? geometries[entry.name].name : entry.name
                  for entry in built.layout.entries
                  if entry.size > 0 || haskey(built.spec.ports, entry.name)]
    unique!(Symbol[parameters; collect(Symbol, values)])
end

# Each data-only definition the program `spec` computes that the binding does
# not hold yet, evaluated from the binding's data as `frozen_values` evaluates
# it; the binding then holds its value. `bind_data` leaves a definition a
# parameter-dependent call reads to a query's preparation
# (`_preparation_data_names`; BRM's `calibration = opaque(x_fit)` read through
# `X_mu` by `pop_mu ~ brm_population_effects(X_mu, …)`), so without this it was
# one of `jax_source`'s definitions after a query but not before one: a recipe
# of it neither side translates then raised instead of becoming a
# `prepare_data` input (snag jax-source-raise-32cad379). A definition reading
# an input this binding leaves absent (a rebinding's frozen fit data) has no
# value here.
function _hold_data_definitions!(plan::StructuralPlan, spec, names; given = ())
    plan.data_values === nothing && return nothing
    exprs, vector_defs = _definition_exprs(plan)
    known = _all_name_set(plan)
    absent = _absent_definition_sources(plan, plan.columns;
        supplied = keys(plan.frozen.values))
    # A cut's given value (`have`) is no data, nor is what reads it.
    given_reads = Dict{Symbol,Bool}(nm => false for nm in given)
    pending = Symbol[nm for nm in sort!(collect(keys(exprs)))
        if _symbol_haskey(spec.ports, nm) && !(nm in names) && !haskey(absent, nm) &&
            !_is_bound_value_call(exprs[nm]) && !_holds_bound_value(plan, plan.columns, nm) &&
            _reads_data_only(plan, nm, known, Set{Symbol}(), given_reads)]
    isempty(pending) && return nothing
    lookup = _definition_lookup(plan, plan.columns, exprs, vector_defs)
    for nm in pending
        try
            lookup(nm)
        catch e
            e isa ContractValidationError && rethrow()
            throw(ContractValidationError("[jax] data definition $nm failed to " *
                "evaluate: " * sprint(showerror, e)))
        end
    end
    return nothing
end

# A response whose type admits `missing`, as `prepare_data` reads the raw
# value the caller passes (missing entries `None`): its presence, and its
# values with each missing entry `filler`, as binding stores them
# (`_prepare_missing_responses!`, which fills with `one(T)`).
_rkppl_presence(y::AbstractArray) = Array(.!ismissing.(y))
_rkppl_fill_missing(y::AbstractArray, filler) = map(x -> ismissing(x) ? filler : x, y)# The compact query binds integer parameters just as it binds index data.
# The model emitter takes them as a separate argument, so keep that same
# boundary when exporting the model and bind the state in prepare_data.
function _indexed_source_plan(q::_IndexedValueQuery)
    frozen = q.plan.frozen
    haskey(frozen.values, :_ppl_discrete) || return q.plan
    values = Base.structdiff(frozen.values, (; _ppl_discrete = nothing))
    _with(q.plan; frozen = FrozenValues(values, frozen.inputs))
end

# Resolve collisions with user columns before Python identifier conversion.
function _indexed_input_names(q)
    used = Set(String(n) for n in _all_name_set(q.plan))
    union!(used, (String(n) for n in keys(q.plan.columns)))
    fresh(n) = Symbol(ReactiveKernels.Emission.python_parameter(used, n))
    (fresh(:_ppl_cell_base), fresh(:_ppl_cell_coordinates))
end

"""
    entry_data(q)

For a prepared [`indexed_value`](@ref) query, return the model binding and
the query's saved base, positions and any fixed integer state. Pair the
values with the Python keys from `ReactiveKernels.jax_data_inputs(jax_source(q))`.
"""
function entry_data(q::_IndexedValueQuery)
    plan = _indexed_source_plan(q)
    # Opaque definitions may be raw inputs of prepare_data. Populate them
    # even when entry_data is called before the first export.
    _hold_data_definitions!(plan, q.built.spec, _query_bound_names(plan))
    held = plan.data_values
    extra = held === nothing ? (;) : lock(held.lock) do
        (; (k => held.values[k] for k in sort!(collect(keys(held.values))))...)
    end
    data = entry_data(plan; derived = :binding)
    state = get(q.plan.frozen.values, :_ppl_discrete, nothing)
    discrete = state === nothing ? (;) : (; _ppl_discrete = deepcopy(state))
    query = NamedTuple{_indexed_input_names(q)}((copy(q.base), copy(q.coordinates)))
    merge(extra, data, discrete, query)
end

"""
    entry_data(plan; derived = true) -> NamedTuple
    entry_data(built, plan; derived = true) -> NamedTuple

The data of the binding `plan` as one record, as the entries of
[`cpp_source`](@ref) and [`entry_kernel`](@ref) take them: a `NamedTuple` of
the model's data under the names the model reads them, in sorted order, then
what binding computed from them (data-only definitions, presence masks, plate
extents and response ranges), in sorted order, then any further data-only arrays
and looped values prepared by `ReactiveKernels.data_split` (such as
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
leaves out what `ReactiveKernels.data_split` prepares. Binding has stored
these values already, so this is as cheap as `derived = false`. The names it
adds are the computed inputs of the program. A definition that binding leaves
to the program, such as an elementwise transform of a column, is not one.

`plan` is a bound plan, a model bound to its data, or a model with nothing to
bind, as for `cpp_source`. Raw data and binding-derived values come from the
binding; values prepared by `ReactiveKernels.data_split` outside the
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
            # `split.types` has an array for a range computed from a range.
            haskey(bound, p) || (computed[p] = v isa AbstractRange ? collect(v) : v)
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

To translate the graph or a cut of it, load the back end first:
`using ReactiveKernelsCpp` or `using ReactiveKernelsJAX`.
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
data entry prepares (`ReactiveKernels.data_split`), in `entry_data`'s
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

It is built with `ReactiveKernels.record_input` and evaluates no source. Its
translation needs the back end, `using ReactiveKernelsCpp` or
`using ReactiveKernelsJAX`; everything else here works without one.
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
# and response ranges (passed as `keep` to `ReactiveKernels.data_split`).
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

# The one cut `cpp_source`, `cpp_entry` and `entry_kernel` take: RK's plan of
# the entry, its inputs and outputs named by the caller's names, and the types
# of its inputs. `ports` are the inputs a gradient entry differentiates.
function _cpp_entry_plan(built, plan, want, ports, have)
    built, split, inputs = _entry_split(built, plan, "cpp_source")
    prepared = split.prepared
    given = _entry_given(split.varying, inputs, prepared, want, have)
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
    entry, input_types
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
# (`ReactiveKernels.data_split`) around the sampler boundary, checked as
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
    # A binding-derived value that is no number and no array of numbers (a
    # dotted cell latent's blocks, a vector of ranges) is left to the split,
    # which prepares it or has the sampler compute it from what it prepares.
    filter!(d -> _publishes(bound[d]), keep)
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
        # A range is data by its values: what is prepared from it is what is
        # prepared from the vector of them. The input itself stays a range.
        found = _absent_refusal(plan, spec, base_have, want isa Tuple ? want : (want,)) do
            ReactiveKernels.data_split(spec;
                data = data_inputs,
                have = base_have,
                want,
                types = map(_range_as_vector, base_types),
                keep = Tuple(keep))
        end
        (; found.data, found.varying, found.prepared, types = merge(found.types, base_types))
    end
    split, inputs
end

_range_as_vector(T) = T
_range_as_vector(::Type{T}) where {T<:AbstractRange} = Vector{eltype(T)}

_declared_type(::ReactiveKernels.Value{T}) where {T} = T

# Whether a data entry publishes a value binding computed (`data_split`'s
# `keep`): every number and every array of numbers. A range is published as the
# vector of its elements.
_publishes(_) = false
_publishes(::Number) = true
_publishes(x::AbstractArray) = isconcretetype(eltype(x)) && eltype(x) <: Number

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
