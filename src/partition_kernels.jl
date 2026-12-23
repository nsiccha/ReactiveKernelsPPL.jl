# A partitioned model as kernels. The partitioned `jax_source` sums a model's
# density events per unit in Python written by hand (`jax_partition.py`); here
# the same sums are values of one graph, so every backend that takes a
# `KernelSpec` takes them, and a derivative kernel can be built through them.
#
# A unit is a partition of the event plates (`ReactiveKernels.plate_partition`):
# each event site has a key column with the bucket that owns each entry, as
# `_partition_events` numbers them, and one more plate has one empty cell per
# unit, so that a unit owning no event is a label too. A joint density has no
# cells. It is a call of its own kernel, which runs only for its owner.

const _UNIT_LABELS = :_ppl_unit_labels
const _UNIT_BUCKET = :_ppl_unit_bucket
const _GLOBAL_BUCKET = :_ppl_global_bucket
_unit_owners(i::Int) = Symbol(:_ppl_unit_owners_, i)

# The bucket of a unit's label: `labels` is sorted and has no duplicates. C++
# translates this body.
@traceable function _unit_bucket(label::Int, labels::Vector{Int})
    i = searchsortedfirst(labels, label)
    i <= length(labels) && labels[i] == label ||
        throw(ArgumentError("unknown partition label"))
    i + 1
end

# The same in JAX, where the label is an input of the program: a search of the
# sorted labels, whose length the program knows.
function ReactiveKernels._jax_function_call(ctx::ReactiveKernels._JaxContext,
        ::typeof(_unit_bucket), args::Vector{ReactiveKernels._PyVal})
    label, labels = [ReactiveKernels._jax_bind!(ctx, :unit, a) for a in args]
    ReactiveKernels._jax_call(ctx, ReactiveKernels._runtime_check,
        [ReactiveKernels._PyVal("jnp.any(" * labels.code * " == " * label.code * ")", Bool),
         ReactiveKernels._PyVal(repr("unknown partition label"), ArgumentError)])
    helper = ReactiveKernels._jax_helper!(ctx, "_rkppl_unit_bucket", """
def _rkppl_unit_bucket(label, labels):
    # Bucket 1 is the shared density's, so the first label has bucket 2.
    return jnp.searchsorted(labels, label) + 2
""")
    _jax_integer_call(ctx, helper, [label, labels], Int)
end

# `spec` with the two densities as ports and the columns their inputs hold:
# the sorted labels, and the owners of each event site that is not whole in one
# density. `label` names the unit's input.
function _partition_densities(spec, events, labels, label::Symbol)
    spec = ReactiveKernels._copy_cell_factor_spec(spec)
    columns = Dict{Symbol,Any}(_UNIT_LABELS => labels)
    declare!(name, T) = haskey(spec.ports, name) ||
        (spec.ports[name] = value!(spec.graph, name, T); push!(spec.port_order, name))
    # A site the global density owns whole is its total. Any other site is read
    # by entries, a joint density as a whole by its owner.
    whole = [e.total !== nothing && all(==(1), e.owners) for e in events]
    for (i, e) in enumerate(events)
        whole[i] && continue
        columns[_unit_owners(i)] = e.owners
        declare!(_unit_owners(i), Vector{Int})
    end
    declare!(_UNIT_BUCKET, Int)
    declare!(_GLOBAL_BUCKET, Int)
    joint = [(i, e) for (i, e) in enumerate(events) if !whole[i] && !e.plate]
    children = Dict(e.port => ReactiveKernels.extract(spec; want = e.port) for (_, e) in joint)

    units, cells = :_ppl_unit_buckets, :_ppl_unit_cells
    spec = ReactiveKernels.compose(spec, _eval_kernel_def(Expr(:(=),
        :(_ppl_partition_units($_UNIT_LABELS::Vector{Int})),
        Expr(:block, :($units::Vector{Int} = collect(2:(length($_UNIT_LABELS) + 1))),
            _plate_sum_stmts(cells, Symbol(cells, :_sum), Any[units], Expr(:block, :(empty::Float64 = 0.0), :empty))...,
            :(return $cells)))))
    sites(selected) = [(i, e) for (i, e) in enumerate(events) if !whole[i] && e.plate && selected(e)]
    # One partition sums its plates in one `+`, which Julia infers up to 32
    # terms. A label only some groups of plates have is a label of `extra`.
    function partition!(terms, read, extra, index, name)
        for (j, group) in enumerate(Iterators.partition([read; extra], 30 - length(extra)))
            pairs = unique!([group; extra])
            push!(terms, Symbol(name, :_, j))
            # Which rows a unit reads is checked where the ownership is, with
            # the bound argument types this graph does not have.
            spec = plate_partition(spec, first.(pairs); by = pairs, index, name = last(terms),
                locality = :ignore)
        end
        terms
    end
    entries(e, i) = e.port => _unit_owners(i)
    # An observation stays a term of the units also when a binding has no rows.
    unit_terms = partition!(Symbol[], [entries(e, i) for (i, e) in sites(
            e -> e.total === nothing || any(>(1), e.owners))],
        [cells => units], _UNIT_BUCKET, :_ppl_unit_partition)
    global_terms = partition!(Symbol[], [entries(e, i) for (i, e) in sites(e -> any(==(1), e.owners))],
        Pair{Symbol,Symbol}[], _GLOBAL_BUCKET, :_ppl_global_partition)
    append!(global_terms, (e.total for (i, e) in enumerate(events) if whole[i]))

    # The buckets, and each joint density a unit owns.
    body = Expr[:($_UNIT_BUCKET::Int = $(GlobalRef(@__MODULE__, :_unit_bucket))($label, $_UNIT_LABELS)),
        :($_GLOBAL_BUCKET::Int = 1)]
    arguments = Dict{Symbol,Any}(label => Int, _UNIT_LABELS => Vector{Int})
    callees = Dict{Symbol,Any}()
    for (i, e) in joint
        child, callee, term = children[e.port], Symbol(:_ppl_joint_density_, i), Symbol(:_ppl_unit_joint_, i)
        for name in child.have_names
            arguments[name] = ReactiveKernels.valtype(child.ports[name])
        end
        arguments[_unit_owners(i)] = Vector{Int}
        callees[callee] = child
        push!(body, :($term::Float64 = $(_unit_owners(i))[1] == $_UNIT_BUCKET ?
            $callee($(child.have_names...)) : 0.0))
        push!(unit_terms, term)
    end
    total(name, terms) = :($name::Float64 = $(isempty(terms) ? 0.0 :
        foldl((a, b) -> :($a + $b), terms)))
    push!(body, total(:unit_log_density, unit_terms), total(:global_log_density, global_terms),
        :(return unit_log_density))
    for term in Iterators.flatten((unit_terms, global_terms))
        haskey(spec.ports, term) &&
            (arguments[term] = ReactiveKernels.valtype(spec.ports[term]))
    end
    sums = Expr(:(=), Expr(:call, :_ppl_partition_densities,
        (:($n::$(arguments[n])) for n in sort!(collect(keys(arguments))))...), Expr(:block, body...))
    sums = isempty(callees) ? _eval_kernel_def(sums) :
        KernelSpec(sums; mod = PPLGeneratedModels, bindings = (; callees...))
    ReactiveKernels.compose(spec, sums), columns
end

"""
    partition_kernels(built, plan, observations; by, partitioned = (), global_factors,
                      unit_factors, expected_layout, values = (), label = :label, record = :data)
        -> (; unit_log_density, global_log_density, values, data)

A partitioned model as three `ReactiveKernels.KernelSpec`s: the density of one
unit with its label as an input, the density every unit shares, and the named
values. They take the arguments of the partitioned [`jax_source`](@ref) and
compute what its module computes:

- `unit_log_density(unconstrained, label, data)` sums the observations, prior
  events and log-Jacobian events the unit `label` owns, `unit_log_density` in
  the module. A label that names no unit throws an `ArgumentError`.
- `global_log_density(unconstrained, data)` sums the events of
  `global_factors`.
- `values(unconstrained, data)` returns every parameter and then the names in
  `values`, one output each, as the module's `constrain` does; `outputs` of the
  prepared kernel lists them.

`unconstrained` is the full packed point. `data` is a record of the model's
data, what the model computes from the data alone, and which unit owns which
event. It is a run-time input: pass the returned `data`, or bind it, which
computes what depends on the data alone once:

    k = partition_kernels(built, bound, :y; by = :station, global_factors, unit_factors,
        expected_layout = built.layout)
    station = prepare(k.unit_log_density; bound = (; data = k.data))
    station(u, 21)

To differentiate through a density, call it from a kernel of your own, or
build its derivative kernel:

    ReactiveKernels.ad_value_and_gradient_kernel(k.unit_log_density, AutoEnzyme();
        active = :unconstrained, want = :unit_log_density)

The kernels depend on which sites have an event of a unit and which are the
global density's, not on the labels, the sizes or which unit owns an event.
Data of another binding are valid while both stay the same. When one changes,
call this again and use the new kernels with the new data: data of another
such choice are not detected and can leave events out of a sum. Observations are checked as by
[`prepare_partition`](@ref), whose `partitioned` this takes: a unit reads only
its own rows. `label` and `record` name the inputs; each is refused if the
program has a value of that name. A model [`entry_kernel`](@ref) refuses is
refused here too.
"""
function partition_kernels(built::NamedTuple, plan::StructuralPlan, observations;
        by, partitioned = (), global_factors::FactorSelection, unit_factors,
        expected_layout::LayoutTable, values = (), label::Symbol = :label, record::Symbol = :data)
    ReactiveKernels._translate_in_latest_world(NamedTuple) do
        _partition_kernels(built, plan, observations; by, partitioned, global_factors,
            unit_factors, expected_layout, values, label, record)
    end
end
partition_kernels(built::NamedTuple, m::_PlanSource, observations; kwargs...) =
    partition_kernels(built, _bound_plan(m), observations; kwargs...)

function _partition_kernels(built, plan, observations; by, partitioned, global_factors,
        unit_factors, expected_layout, values, label, record)
    ownership = _jax_partition_ownership(built, plan, observations, by, partitioned,
        global_factors, unit_factors, expected_layout)
    plan = ownership.source_plan
    built = _binding_build(global_factors.catalogue.built, plan)
    spec, events = _partition_events(built, plan, ownership; selected = true)
    for (keyword, name) in (:label => label, :record => record)
        haskey(spec.ports, name) && throw(ContractValidationError(
            "[partition] the program has a value `$name`, the name of an input of its " *
            "partition kernels; name the input another way with `$keyword`"))
    end
    names = _constrained_values(built, values)
    for name in names
        haskey(spec.ports, name) || throw(ContractValidationError(
            "[partition] `values` names `$name`, which is not a value of the program"))
    end
    spec, columns = _partition_densities(spec, events, ownership.labels, label)
    plan = _with(plan; columns = merge(plan.columns, columns))
    wants = (:unit_log_density, :global_log_density, names...)
    split, inputs = _entry_data_split(plan, spec, _capture_callees(plan), wants;
        varying = NamedTuple{(label,)}((Int,)))
    data = [first.(inputs); split.prepared]
    filter!(!=(:unconstrained), data)
    fields = _entry_fields(inputs, data, ())
    kernel(want, given...) = ReactiveKernels.record_input(
        ReactiveKernels.extract(split.varying; have = (:unconstrained, given..., data...), want),
        record => fields)::ReactiveKernels.KernelSpec
    (; unit_log_density = kernel(:unit_log_density, label),
       global_log_density = kernel(:global_log_density),
       values = kernel(Tuple(names)),
       data = _entry_split_record(split, plan, inputs)::NamedTuple)
end
