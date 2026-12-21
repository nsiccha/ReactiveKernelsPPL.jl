# The compact query binds integer parameters just as it binds index data.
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
    fresh(n) = Symbol(ReactiveKernels._jax_param_name(used, n))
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
    jax_source(q; doc = nothing) -> JAXSource

Export a prepared [`indexed_value`](@ref) query. Write the module with
`write("query.py", src)`. For `data = entry_data(q)`, pass
`Dict(k => data[n] for (k, n) in ReactiveKernels.jax_data_inputs(src))`
as the keywords of `p = query.prepare_data(**raw)`.

`query.indexed_value(x, row, **p)` reads one row at a one-based integer
position. Differentiate with respect to the compact vector `x` in the
query's coordinate order. The selected positions and the other coordinates'
base values are data, so another binding of the same program can reuse the
source. A binding needs a common row shape for JAX compilation. Preparation
rejects parameter-dependent runtime checks that the indexed reader would
execute on unrequested rows.
"""
function ReactiveKernels.jax_source(q::_IndexedValueQuery; doc = nothing)
    ReactiveKernels._translate_in_latest_world(ReactiveKernels.JAXSource) do
        ReactiveKernels._jax_with_float_type(Float64) do
            _jax_indexed_module(q, doc)
        end
    end
end

# As for partitioned densities, RK traces just the requested output and
# propagates selected positions back to the inputs. A named result retains
# a vector member's logical length even when its storage is padded.
function _jax_indexed_module(q, doc)
    RK = ReactiveKernels
    entries = (functions = (rk_value_plate = (value = q.name,),),
        docs = _ -> (rk_value_plate = "Plate traced by indexed_value.",), constants = (;))
    base = _jax_module_of(q.built, _indexed_source_plan(q);
        values = (), doc, float_type = Float64, entries)
    prepare = only(f for f in base.functions if f.name == "prepare_data")
    plate = only(f for f in base.functions if f.name == "rk_value_plate")
    T = last(only(plate.outputs))
    T isa Type && T <: AbstractArray || throw(RK.JAXEmissionError(
        "indexed_value needs an array of plate values for `$(q.name)`"))
    symbols = collect(_indexed_input_names(q))
    types = Any[Vector{Float64}, Vector{Int}]
    if haskey(q.plan.frozen.values, :_ppl_discrete)
        push!(symbols, :_ppl_discrete)
        push!(types, Dict)
    end
    used = Set{String}(first.(prepare.inputs))
    inputs = [RK._jax_param_name(used, k) => t for (k, t) in zip(symbols, types)]
    raw = [prepare.inputs; inputs]
    keywords = join(first.(inputs), ", ")
    port = RK._jax_key_name(Set{String}(first.(prepare.outputs)), :_ppl_query)
    prepared = [prepare.outputs; port => Tuple]
    functions = [RK.JAXFunction("prepare_data", raw, prepared,
        [prepare.data_symbols; symbols]);
        RK.JAXFunction("indexed_value", ["x" => Vector{Float64}; "row" => Int; prepared],
            ["value" => eltype(T)]);
        filter(f -> f !== prepare && f !== plate, base.functions)]
    # Forward model data by name. Some legal data keys, such as "class",
    # cannot appear in a Python signature.
    check = occursin("def _rk_check(", base.text) ? "" : RK._JAX_CHECK
    metadata = [k => RK._jax_input_metadata(t) for (k, t) in inputs]
    source = base.text * "\n" * RK._JAX_INDEXED * "\n" * check * """

_RK_PLATE_RANK = $(ndims(T))
_RK_QUERY_PORT = $(repr(port))
DATA.update($(RK._jax_py_literal(metadata)))
PREPARED[_RK_QUERY_PORT] = $(RK._jax_py_literal(RK._jax_input_metadata(Tuple)))
INPUTS = ("x", "row", *PREPARED)

_rk_prepare_model = prepare_data


def prepare_data(*, $keywords, **raw):
    \"\"\"Bind the model data, saved base and one-based packed positions.\"\"\"
    return _rk_prepare_indexed(_rk_prepare_model(**raw), $keywords)
""" * _JAX_INDEXED_VALUE
    RK.JAXSource(source, functions, base.prepared)
end

Base.include_dependency(joinpath(@__DIR__, "jax_indexed_value.py"))
const _JAX_INDEXED_VALUE = read(joinpath(@__DIR__, "jax_indexed_value.py"), String)
