function ReactiveKernels.Emission.emission(::ReactiveKernelsJAX.JAXTarget, ::typeof(ReactiveKernels.jax_source),
        built::NamedTuple, plan::StructuralPlan, observations;
        by, partitioned = (), global_factors::FactorSelection, unit_factors,
        expected_layout::LayoutTable, partition_only::Bool = false,
        values = (), doc = nothing, float_type = Float64, runtime_checks = :raise)
    ReactiveKernels.Emission.in_latest_world(NamedTuple) do
        ReactiveKernelsJAX.with_float_type(float_type) do
            _jax_partition_module(built, plan, observations; by, partitioned,
                global_factors, unit_factors, expected_layout, partition_only, values, doc,
                float_type, runtime_checks)
        end
    end
end

function _jax_partition_module(built, plan, observations; by, partitioned,
        global_factors, unit_factors, expected_layout, partition_only, values, doc, float_type,
        runtime_checks = :raise)
    runtime_checks in (:raise, :checkify, :debug_check) || throw(ArgumentError(
        "jax_source: partitioned `runtime_checks` is `:raise`, `:checkify` or `:debug_check`; got `$(repr(runtime_checks))`"))
    ownership = _jax_partition_ownership(built, plan, observations, by, partitioned,
        global_factors, unit_factors, expected_layout)
    plan = ownership.source_plan
    built = _binding_build(global_factors.catalogue.built, plan)
    spec, collected = _partition_events(built, plan, ownership; selected = partition_only)
    ports = Symbol[e.port for e in collected]
    owners = Vector{Int}[e.owners for e in collected]
    events = (; (Symbol(:rk_event_, i) => p for (i, p) in enumerate(ports))...)
    base = _jax_module_of(merge(built, (; spec)), plan;
        values, doc, float_type, events, partition_only, runtime_checks)::ReactiveKernels.JAXSource
    event_tuple = "(" * join(string.(keys(events)), ", ") * (isempty(events) ? ")" : ",)")
    indices = Vector{Int}
    values_type = Vector{float_type}
    arguments = ["prepared" => Dict, "labels" => indices, "sites" => Tuple]
    plans = "read_plans" => Tuple
    point = "unconstrained" => values_type
    source = ReactiveKernels.JAXSource(base.text * "\n" * ReactiveKernelsJAX.INDEXED *
        "\n_RK_EVENTS = " * event_tuple * "\n_RK_DENSITY_TYPE = jnp." *
        ReactiveKernelsJAX.dtype_name(float_type) * "\n" *
        _jax_partition_checks(base.text, runtime_checks) * _JAX_PARTITION,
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

function _jax_partition_checks(base_text::AbstractString, runtime_checks::Symbol,
        indexed::AbstractString = ReactiveKernelsJAX.INDEXED)
    runtime_checks === :raise && return _JAX_PARTITION_CHECKS_RAISE
    import_line = occursin("from jax.experimental import checkify", base_text) ? "" :
        "\nfrom jax.experimental import checkify\n"
    if runtime_checks === :checkify
        strict_fallback = occursin("def _rk_checks(", indexed) ? "" : _JAX_PARTITION_STRICT_BATCH_FALLBACK
        return import_line * strict_fallback * _JAX_PARTITION_CHECKS_CHECKIFY
    end
    import_line * _JAX_PARTITION_CHECKS_DEBUG
end

const _JAX_PARTITION_CHECKS_RAISE = """

@jax.custom_batching.custom_vmap
def _rk_valid_labels(valid):
    return valid


@_rk_valid_labels.def_vmap
def _rk_valid_label_batch(size, mapped, valid):
    # One invalid label rejects the batch. The shared predicate keeps the
    # numerical arm lazy under vmap, including when the labels are traced.
    return _rk_valid_labels(jnp.all(valid)), False


def _rk_checked_unit(valid, evaluate, message):
    def missing():
        def invalid():
            raise ValueError(message)
        jax.debug.callback(invalid)
        return jnp.zeros((), dtype=_RK_DENSITY_TYPE)
    return jax.lax.cond(_rk_valid_labels(valid), evaluate, missing)
"""

# Temporary compatibility for ReactiveKernelsJAX < 0.1.74, whose INDEXED
# `_rk_strict_batch` lacks `_rk_checks` (fixed upstream in ReactiveKernels
# snag rk-indexed-stric-08084022, commit 6566f0bbf208 / ReactiveKernelsJAX
# 0.1.74): JAX's `checkify` does not discharge `check` inside `sequential_vmap`'s
# `custom_vmap_call`. Functionalize inside and re-emit outside `custom_vjp`,
# flattening the Error pytree so `run` and `forward` match treedefs despite
# distinct call-site tracebacks. Skipped automatically when `INDEXED` carries
# `_rk_checks`; delete once ReactiveKernelsPPL raises its ReactiveKernelsJAX
# compat floor to 0.1.74.
const _JAX_PARTITION_STRICT_BATCH_FALLBACK = """

def _rk_strict_batch(fn):
    sequential = jax.custom_batching.sequential_vmap
    checked = checkify.checkify(fn)
    def batched(*args):
        others = len(args) - 1
        meta = []
        def flat(*a):
            err, val = checked(*a)
            leaves, tree = jax.tree.flatten(err)
            meta[:] = [tree]
            return leaves, val
        @jax.custom_vjp
        def run(*a):
            return sequential(flat)(*a)
        def forward(point, *rest):
            return jax.vjp(lambda p: flat(p, *rest), point)
        def backward(pullback, seeds):
            return (*pullback(seeds), *([None] * others))
        run.defvjp(sequential(forward), sequential(backward))
        leaves, val = run(*args)
        checkify.check_error(meta[0].unflatten(leaves))
        return val
    return batched
"""

const _JAX_PARTITION_CHECKS_CHECKIFY = """

def _rk_checked_unit(valid, evaluate, message):
    checkify.check(valid, message.replace("{", "{{").replace("}", "}}"))
    return jnp.where(valid, evaluate(), jnp.zeros((), dtype=_RK_DENSITY_TYPE))
"""

const _JAX_PARTITION_CHECKS_DEBUG = """

def _rk_checked_unit(valid, evaluate, message):
    checkify.debug_check(valid, message.replace("{", "{{").replace("}", "}}"))
    return jnp.where(valid, evaluate(), jnp.zeros((), dtype=_RK_DENSITY_TYPE))
"""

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
