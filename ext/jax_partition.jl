function ReactiveKernels.Emission.emission(::ReactiveKernelsJAX.JAXTarget, ::typeof(ReactiveKernels.jax_source),
        built::NamedTuple, plan::StructuralPlan, observations;
        by, partitioned = (), global_factors::FactorSelection, unit_factors,
        expected_layout::LayoutTable, partition_only::Bool = false,
        values = (), doc = nothing, float_type = Float64)
    ReactiveKernels.Emission.in_latest_world(NamedTuple) do
        ReactiveKernelsJAX.with_float_type(float_type) do
            _jax_partition_module(built, plan, observations; by, partitioned,
                global_factors, unit_factors, expected_layout, partition_only, values, doc, float_type)
        end
    end
end

function _jax_partition_module(built, plan, observations; by, partitioned,
        global_factors, unit_factors, expected_layout, partition_only, values, doc, float_type)
    ownership = _jax_partition_ownership(built, plan, observations, by, partitioned,
        global_factors, unit_factors, expected_layout)
    plan = ownership.source_plan
    built = _binding_build(global_factors.catalogue.built, plan)
    spec, collected = _partition_events(built, plan, ownership; selected = partition_only)
    ports = Symbol[e.port for e in collected]
    owners = Vector{Int}[e.owners for e in collected]
    events = (; (Symbol(:rk_event_, i) => p for (i, p) in enumerate(ports))...)
    base = _jax_module_of(merge(built, (; spec)), plan;
        values, doc, float_type, events, partition_only)::ReactiveKernels.JAXSource
    event_tuple = "(" * join(string.(keys(events)), ", ") * (isempty(events) ? ")" : ",)")
    indices = Vector{Int}
    values_type = Vector{float_type}
    arguments = ["prepared" => Dict, "labels" => indices, "sites" => Tuple]
    plans = "read_plans" => Tuple
    point = "unconstrained" => values_type
    source = ReactiveKernels.JAXSource(base.text * "\n" * ReactiveKernelsJAX.INDEXED *
        "\n_RK_EVENTS = " * event_tuple * "\n_RK_DENSITY_TYPE = jnp." *
        ReactiveKernelsJAX.dtype_name(float_type) * "\n" * _JAX_PARTITION,
        [base.functions;
         ReactiveKernels.JAXFunction("prepare_partition",
            ["prepared" => Dict, "partition_data" => Dict], ["partition" => Dict]);
         ReactiveKernels.JAXFunction("global_log_density",
            [point; arguments; plans], ["score" => float_type]);
         ReactiveKernels.JAXFunction("unit_log_density",
            [point; "label" => Int; arguments; plans],
            ["score" => float_type]);
         ReactiveKernels.JAXFunction("prepare_unit_coordinates",
            ["partition" => Dict, "reference" => values_type, "shared_indices" => indices,
             "local_indices_by_label" => AbstractArray], ["binding" => Dict]);
         ReactiveKernels.JAXFunction("unit_log_density_parts",
            ["shared_values" => values_type; "local_values" => values_type; "label" => Int;
             arguments; "coordinates" => Tuple; plans],
            ["score" => float_type])], base.prepared)
    discrete = get(global_factors.catalogue.plan.frozen.values, :_ppl_discrete, nothing)
    state = discrete === nothing ? (;) : (; discrete)
    partition_data = (; ownership.labels, owners, state...)
    (; source, partition_data)
end

Base.include_dependency(joinpath(@__DIR__, "jax_partition.py"))
const _JAX_PARTITION = read(joinpath(@__DIR__, "jax_partition.py"), String)

# The same in JAX, where the label is an input of the program: a search of the
# sorted labels, whose length the program knows.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_unit_bucket), args::Vector{ReactiveKernelsJAX.Operand})
    label, labels = [ReactiveKernelsJAX.bind!(ctx, :unit, a) for a in args]
    ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check,
        [ReactiveKernelsJAX.Operand("jnp.any(" * labels.code * " == " * label.code * ")", Bool),
         ReactiveKernelsJAX.Operand(repr("unknown partition label"), ArgumentError)])
    helper = ReactiveKernelsJAX.helper!(ctx, "_rkppl_unit_bucket", """
def _rkppl_unit_bucket(label, labels):
    # Bucket 1 is the shared density's, so the first label has bucket 2.
    return jnp.searchsorted(labels, label) + 2
""")
    _jax_integer_call(ctx, helper, [label, labels], Int)
end
