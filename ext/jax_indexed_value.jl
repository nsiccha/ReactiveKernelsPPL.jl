function ReactiveKernels.Emission.emission(::ReactiveKernelsJAX.JAXTarget, ::typeof(ReactiveKernels.jax_source),
        q::_IndexedValueQuery; doc = nothing)
    ReactiveKernels.Emission.in_latest_world(ReactiveKernels.JAXSource) do
        ReactiveKernelsJAX.with_float_type(Float64) do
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
    inputs = [ReactiveKernels.Emission.python_parameter(used, k) => t for (k, t) in zip(symbols, types)]
    raw = [prepare.inputs; inputs]
    keywords = join(first.(inputs), ", ")
    port = ReactiveKernelsJAX.key_name(Set{String}(first.(prepare.outputs)), :_ppl_query)
    prepared = [prepare.outputs; port => Tuple]
    functions = [RK.JAXFunction("prepare_data", raw, prepared,
        [prepare.data_symbols; symbols]);
        RK.JAXFunction("indexed_value", ["x" => Vector{Float64}; "row" => Int; prepared],
            ["value" => eltype(T)]);
        filter(f -> f !== prepare && f !== plate, base.functions)]
    # Forward model data by name. Some legal data keys, such as "class",
    # cannot appear in a Python signature.
    check = occursin("def _rk_check(", base.text) ? "" : ReactiveKernelsJAX.CHECK
    metadata = [k => ReactiveKernelsJAX.input_metadata(t) for (k, t) in inputs]
    source = base.text * "\n" * ReactiveKernelsJAX.INDEXED * "\n" * check * """

_RK_PLATE_RANK = $(ndims(T))
_RK_QUERY_PORT = $(repr(port))
DATA.update($(ReactiveKernelsJAX.python_literal(metadata)))
PREPARED[_RK_QUERY_PORT] = $(ReactiveKernelsJAX.python_literal(ReactiveKernelsJAX.input_metadata(Tuple)))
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
