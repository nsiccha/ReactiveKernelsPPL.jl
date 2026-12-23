# The observation query can add key columns to the factor catalogue's binding.
# Drop only those extra keys before checking the original program and its data.
function _jax_partition_binding(built, plan, catalogue, by, expected_layout)
    _check_factor_binding(catalogue.built, catalogue.plan, catalogue)
    coordinates = coordinate_identities(expected_layout)
    for layout in (built.layout, catalogue.built.layout)
        isequal(coordinate_identities(layout), coordinates) &&
            _same_layout(layout, expected_layout) &&
            all(e.kind === k.kind && e.transform === k.transform &&
                isequal(e.lo, k.lo) && isequal(e.hi, k.hi)
                for (e, k) in zip(layout.entries, expected_layout.entries)) || throw(ContractValidationError(
                "[jax] partition and factor selections must have the expected packed layout"))
    end
    extra = setdiff(keys(plan.columns), keys(catalogue.plan.columns))
    all(k -> k in values(by), extra) || throw(ContractValidationError(
        "[jax] the observation binding has extra columns other than partition keys"))
    projected = isempty(extra) ? plan : _with(plan; columns = filter(
        pair -> first(pair) ∉ extra, plan.columns))
    _check_factor_binding(catalogue.built, projected, catalogue)
    projected
end

# The same authored identity can occur in several recorded segments of one
# site. Entries are local to the segment in its plate, global to the site in
# the public catalogue. A whole joint event has exactly one owner.
function _jax_factor_owners(catalogue, selections)
    owners = Dict{DensityFactor,Int}()
    for (bucket, selection) in enumerate(selections)
        selection.catalogue === catalogue || throw(ContractValidationError(
            "[jax] global and unit selections must refer to the supplied factor catalogue"))
        for event in select_factors(catalogue, selection)
            haskey(owners, event) && throw(ContractValidationError(
                "[jax] density factor $event is assigned to more than one bucket"))
            owners[event] = bucket
        end
    end
    [[get(owners, DensityFactor(s.kind, s.site, s.offset + row), 0)
        for row in 1:s.count] for s in catalogue.sites]
end

function _jax_partition_ownership(built, plan, observations, by, partitioned,
        global_factors, unit_factors, expected_layout)
    built = _binding_build(built, plan)
    _check_built_program(built, plan)
    catalogue = global_factors.catalogue
    frozen = plan.frozen
    plan = _factor_integer_plan(built, plan, catalogue)
    names = _query_observations(built, plan, observations)
    _refuse_absent_cells(plan, names)
    built, plan, by = _partition_label_keys(built, plan, by)
    key_names = _partition_keys(plan, names, by)
    projected = _jax_partition_binding(built, plan, catalogue, key_names, expected_layout)
    observation_labels = _partition_labels(plan, names, key_names)
    labels = unique([collect(keys(unit_factors)); observation_labels])
    all(label -> label isa Integer, labels) || throw(ArgumentError(
        "the JAX partition label argument requires integer keys"))
    labels = sort!(collect(Int, labels))
    empty_selection = select_factors(catalogue, DensityFactor[])
    by_unit = [get(unit_factors, label, empty_selection) for label in labels]
    event_owners = _jax_factor_owners(catalogue, Iterators.flatten(((global_factors,), by_unit)))
    # The global bucket has position 1. Label values (which need not be
    # contiguous or positive) cross the public boundary without renumbering.
    bucket = Dict(label => i + 1 for (i, label) in enumerate(labels))
    observation_owners = [[bucket[label] for label in vec(plan.columns[key_names[name]])]
        for name in names]
    if !isempty(observation_labels)
        _prepare_partition(built, plan, key_names, names; locality = :error,
            on_error = nothing, partitioned, u0 = nothing)
    end
    source_plan = projected.frozen === frozen ? projected : _with(projected; frozen)
    (; names, labels, observation_owners, event_owners, source_plan)
end

# The program of a partitioned model, whose graph names every recorded density
# event, and those events: each requested observation's cells, then each prior
# and log-Jacobian site, with the bucket that owns each of its entries (0 for
# none, 1 for the global one, `i + 1` for the unit `ownership.labels[i]`). With
# `selected`, a site no bucket owns an entry of is left out. `port` holds a
# site's entries when it has a `plate`, else its one joint density; `total` is
# the sum of the entries (an observation, whose cells units own, has none).
# Keep a partial plate intact: its ownership vector indexes the original rows,
# including unassigned rows and rows owned by other units.
function _partition_events(built, plan, ownership; selected::Bool)
    sites = _DensitySite[]
    spec = ReactiveKernels._within_kernel_names(:ppl_model) do
        callees = _capture_callees(plan)
        isempty(callees) && return _density_factor_spec(plan, built.layout, sites)
        def = _density_kernel_expr(plan, built.layout, sites)
        _register_packed_check!(_callee_kernel_def(def, callees), built.layout)
    end
    obs = _observation_plates(built, plan, ownership.names)
    events = [(; port = obs[n], plate = true, total = nothing, owners)
        for (n, owners) in zip(ownership.names, ownership.observation_owners)]
    events = convert(Vector{NamedTuple{(:port, :plate, :total, :owners),
        Tuple{Symbol,Bool,Union{Nothing,Symbol},Vector{Int}}}}, events)
    for (site, owners) in zip(sites, ownership.event_owners)
        selected && all(iszero, owners) && continue
        push!(events, (; port = something(site.plate, site.total),
            plate = site.plate !== nothing, total = site.total, owners))
    end
    spec, events
end
