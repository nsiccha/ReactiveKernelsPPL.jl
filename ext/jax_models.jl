# JAX modules of built `@rkppl` programs (todo `1l3nni7`). The program is
# translated over the sampler boundary, the packed unconstrained parameters
# followed by the bound data columns (`_query_have`), so the Python module's
# functions take the same inputs as the native queries. Data stay inputs:
# one module serves every binding of the same program.

ReactiveKernels.Emission.emission(::ReactiveKernelsJAX.JAXTarget, ::typeof(ReactiveKernels.jax_source),
        built::NamedTuple, plan::StructuralPlan; values = (), doc = nothing,
        float_type = Float64, plate_layout = nothing, cells = nothing,
        structure::Bool = false, runtime_checks = :raise, have = ()) =
    # Translation can inspect bindings just installed by the caller.
    ReactiveKernels.Emission.in_latest_world(ReactiveKernels.JAXSource) do
        ReactiveKernelsJAX.with_float_type(float_type) do
            _jax_module_of(built, plan; values, doc, float_type, plate_layout, cells, structure,
                           runtime_checks, cut = have)
        end
    end

function _jax_module_of(built, plan; values, doc, float_type, plate_layout = nothing, events = (;),
                        cells = nothing, structure::Bool = false, runtime_checks = :raise,
                        cut = (), entries = nothing, partition_only = false)
    # `cut` names the values a cut's caller gives (`jax_source`'s and
    # `cpp_source`'s `have`); `entries`, the functions, their docs and
    # constants of a module other than the density's (the keyed generated
    # query's, `jax_source(q)`).
    built = _binding_build(built, plan)
    isbound(plan) || throw(ContractValidationError(
        "[jax] jax_source requires a bound plan (bind_data first)"))
    _check_built_program(built, plan)
    _refuse_integer_conditional_values(plan, built.spec, values)
    callees = _capture_callees(plan)
    # A charted program (`chart.jl`): the packed coordinates of the selected
    # latents are chart coordinates, and the chart is a runtime argument.
    chart = cells === nothing ? nothing : _chart_program(built, plan, cells;
        make_model = def -> _callee_kernel_def(def, callees))
    isempty(events) || chart === nothing || throw(ContractValidationError(
        "[jax] a partitioned module has no charted form yet"))
    have = chart === nothing ? _query_have(plan) : chart.have
    isempty(callees) || (have = filter(n -> !haskey(callees, n), have))
    # A recipe whose outputs `prepare_data` supplies never runs in the density.
    spec = chart === nothing ? _callee_model_spec(built, plan, callees; supplied = have) : chart.spec
    # The structure read-out (`structure.jl`): read tables `prepare_data`
    # computes and keeps, and the role and curve values at a point.
    readout = structure ? _structure_readout(built, plan, spec) : nothing
    isempty(events) || readout === nothing || throw(ContractValidationError(
        "[jax] a partitioned module has no structure read-out yet"))
    readout === nothing || (spec = readout.spec)
    data = Base.structdiff(_query_bound(plan), callees)
    types = merge((; unconstrained = Vector{Float64}),
                  NamedTuple{keys(data)}(map(typeof, Tuple(data))))
    chart === nothing || (types = merge(types, (; _ppl_chart = chart.chart_type)))
    integers = filter(e -> e.kind === :integer, built.layout.entries)
    if !isempty(integers)
        tree = _scope_namedtuple(Any[(get(built.layout.name_paths, e.name, (e.name,)),
            isempty(e.dims) ? Int : Array{Int,length(e.dims)}) for e in integers])
        types = merge(types, (; _ppl_discrete = _integer_namedtuple_type(tree)))
    end
    returned = _constrained_values(built, values)
    # `constrain` returns what native `constrain(layout, u)` does: a value in
    # a submodel's scope (`lv.sigma`) nested under the submodel (`lv`), and
    # the call's own value under `return` there (`_jax_value_paths`).
    paths = _jax_value_paths([get(built.layout.name_paths, name, (name,)) for name in returned])
    constrained = _scope_namedtuple(Any[(p, n) for (p, n) in zip(paths, returned)])
    functions = if partition_only
        # RK needs at least one output even when both selections and the
        # observation list are empty. The packed input needs no model recipes.
        if !isempty(values)
            (; constrain = constrained, events...)
        elseif isempty(events)
            (; rk_packed = :unconstrained)
        else
            events
        end
    elseif chart === nothing
        (log_density = workflow_wants(:sampler),
         log_prior = workflow_wants(:prior),
         log_likelihood = workflow_wants(:likelihood),
         log_jacobian = workflow_wants(:log_jacobian),
         constrain = constrained, events...)
    else
        (log_density = chart.wants.log_density,
         log_prior = chart.wants.log_prior,
         log_likelihood = chart.wants.log_likelihood,
         log_jacobian = chart.wants.log_jacobian,
         constrain = constrained,
         to_model = chart.wants.to_model,
         (chart.wants.from_model === nothing ? (;) :
          (; from_model = chart.wants.from_model))...,
         endpoints = chart.wants.endpoints)
    end
    readout === nothing || (functions = merge(functions, (; structure_values = readout.want)))
    # The layout's data-derived positions and axis lengths (`_layout_reads`):
    # `prepare_data` returns them, and `dimension`/`parameters` read them, so
    # the module states no binding's sizes. A layout that reads no data is
    # also stated as the constants `DIMENSION` and `PARAMETERS`.
    sizes = _jax_layout_names(built.layout)
    data_meta = (DATA = [String(name) => (dtype = ReactiveKernelsJAX.dtype_name(typeof(value)),
                                          ndim = value isa AbstractArray ? ndims(value) : 0,
                                          ragged = ReactiveKernelsJAX.is_ragged(typeof(value)))
                         for (name, value) in pairs(data)],)
    # A sampler looks up the packed range of every CELLS entry by name.
    # Keep the existing keys for unselected sites and uncharted modules.
    aliases = Dict(site => name for (site, (name, _)) in built.layout.cell_latents
                   if cells !== nothing && haskey(cells, name))
    constants = !isempty(sizes) ? data_meta : (
        DIMENSION = built.layout.total,
        PARAMETERS = [String(get(aliases, entry.name, entry.name)) => (
            start = entry.offset - 1, stop = entry.offset - 1 + entry.size,
            transform = String(entry.transform), dims = Tuple(entry.dims))
            for entry in built.layout.entries],
        data_meta...)
    # The charted cells by level, then packed order: the name `chart` keys, the
    # authored target and the level. Packed positions are `PARAMETERS`' (or
    # `parameters(prepared)`'s when sizes read data).
    chart === nothing || (constants = merge(constants, (CELLS = [
        (name = String(c.name), target = c.target, level = c.level) for c in chart.cells],)))
    readout === nothing || (constants = merge(constants, (STRUCTURE = readout.constant,)))
    # The binding's values of the data-only definitions the program computes,
    # so the definitions below and the values typing them are this binding's,
    # whichever queries ran on it before. A given value (`cut`) is the
    # caller's, and so is a definition reading one, also one that reads no
    # parameter (a keyed query's member draws from the data and their keys):
    # neither is data, also when a query on the binding held it.
    cutnames = cut isa Symbol ? (cut,) : Tuple(cut)
    _hold_data_definitions!(plan, spec, keys(data); given = cutnames)
    definitions = _without_given(_jax_data_definitions(plan, keys(data), callees), cutnames)
    # The authored value behind a bound copy only the program reads
    # (`_rkppl_value_r => :r`): the caller passes it, and `jax_source` types
    # that parameter by this binding's value.
    for (nm, ex) in definitions
        ex isa Symbol && !haskey(data, ex) && haskey(data, nm) &&
            (data = merge(data, NamedTuple{(ex,)}((data[nm],))))
    end
    # A definition that is no data value of the program (`g = prep(labels)`,
    # read as `g.n`) and has no host translation is an input of `prepare_data`
    # in its place: the binding's own value types it.
    for (nm, _) in definitions
        haskey(data, nm) || !_holds_bound_value(plan, plan.columns, nm) ||
            (data = merge(data, NamedTuple{(nm,)}((_bound_value(plan, plan.columns, nm),))))
    end
    defined = Set{Symbol}(first.(definitions))
    # A cut's given values, as `cpp_source(built, plan; have)` takes them:
    # values the program computes, inputs after `unconstrained` (and the
    # integer state and chart) in the order `cut` names them, typed as the
    # program declares them or else as their values at the binding.
    given = _given_values("[jax]", spec,
        Set{Symbol}(Iterators.flatten((have, keys(data), defined))), cut)
    if !isempty(given)
        types = merge(types, _jax_given_types(built, plan, spec, given))
        have = (have..., given...)
    end
    # The model's own docstrings (`rkppl_documentation`), by author path.
    authored = rkppl_documentation(plan)
    documented(path) = join((d.markdown for d in authored if d.path == path), "\n")
    # A call's value under `return` is documented by the call's statement.
    entry(path) = (text = documented(last(path) === :return ? path[1:end-1] : path);
                   "- `" * join(String.(path), ".") * "`" *
                   (isempty(text) ? "" : ": " * replace(strip(text), "\n" => "\n  ")))
    model_docs = isempty(authored) ? "" : "Model documentation:\n\n" *
        join(("- `" * join(String.(d.path), ".") * "`: " * replace(strip(d.markdown), "\n" => "\n  ")
              for d in authored if !isempty(d.path)), "\n")
    # The caller's description of the model (`doc`) follows the generated
    # line; the data names and the statements' docstrings stay.
    module_doc = ReactiveKernelsJAX.module_docstring(
        "Generated by ReactiveKernelsPPL.jax_source from a built @rkppl program; do not edit.",
        doc,
        "Data: " * join((k for k in keys(data) if !(k in defined)), ", ") * ".",
        model_docs)
    call = "f(u, " * (isempty(integers) ? "" : "discrete, ") *
        (chart === nothing ? "" : "chart, ") * (isempty(given) ? "" : "given..., ") * "**prepared)"
    over = (chart === nothing ?
            " at `unconstrained`, the packed unconstrained parameters (length " *
            "`dimension(prepared)`), for the data `prepare_data` returned: `" * call * "`." :
            " at `unconstrained`, the packed chart coordinates (length " *
            "`dimension(prepared)`; the charted cells' coordinates are " *
            "`q = c·loc + exp(c·ls)·(m − t·loc)·exp(−t·ls)` of their model values `m`), " *
            "under `chart`, a dict of one chart value `c` per cell in `CELLS`, for the " *
            "data `prepare_data` returned: `" * call * "`. One compiled function serves " *
            "every chart value.") *
        (isempty(integers) ? "" :
         " The `discrete` argument is a nested dictionary of integer parameter values; " *
         "array values retain their declared shapes. Differentiate with respect to `u`.") *
        (isempty(given) ? "" : entries !== nothing ? entries.given :
         " `given` is the values the cut gives (`have`), in the order `have` names them: " *
         join(("`" * string(g) * "`" for g in given), ", ") * "; `INPUTS` names them in Python.")
    function_docs = merge((
        log_density = "The log density a sampler targets" * over *
            "\n\nThe sum of `log_prior`, `log_likelihood` and `log_jacobian`.",
        log_prior = "The log prior density of the constrained parameters" * over,
        log_likelihood = "The log likelihood of the observations" * over,
        log_jacobian = "The log Jacobian of the constraining transforms" * over,
        constrain = "The constrained value of each parameter, and of each requested value," *
            over * " Returns a dict, a submodel's values nested under its name (a " *
            "submodel call's own value under `return` there):\n\n" *
            join(map(entry, paths), "\n")),
        chart === nothing ? (;) :
        (to_model = "The packed model coordinates of the parameters" * over *
             " The same layout as the module without `cells` takes.",
         (chart.wants.from_model === nothing ? (;) : (; from_model =
             "The packed chart coordinates of the model coordinates " *
             "`unconstrained` (in the layout of the module without `cells`) under `chart`: " *
             "the inverse of `to_model`. Emitted when no cell's location or log-scale " *
             "reads another charted latent."))...,
         endpoints = "The location and log-scale of each charted cell at the model point" *
             over * " Returns a dict by cell name of dicts with `location` and `log_scale`, " *
             "scalars or arrays of the latent's shape as authored."),
        readout === nothing ? (;) :
        (structure_values = "The structure read-out's values" * over * " Returns a dict: " *
             "under `statements`, each observed statement's role values (its location, its " *
             "scale, ...) by role, as `STRUCTURE` lists them, constants excepted; under " *
             "`values`, each named value `STRUCTURE` lists as linear in some parameter.",))
    if entries !== nothing
        functions, function_docs = entries.functions, entries.docs(over)
        constants = merge(constants, entries.constants)
    end
    src = _absent_refusal(plan, spec, have, :posterior) do
        # The definitions' callees resolve as `bind_data` resolves them
        # (`_eval_callee`): in the generated scope, whatever the caller imported.
        # The density functions answer -inf where a numerical method fails,
        # as the native sampler targets answer -Inf; `constrain` raises. A
        # `:debug_check` module looks for no failure unless its caller asks, so
        # none of its functions can answer for one.
        jax_source(spec; have, functions, types, constants, module_docstring = module_doc, data,
                   definitions, definitions_module = PPLGeneratedModels,
                   keep = readout === nothing ? Tuple(sizes) : (sizes..., readout.tables...),
                   function_docs, float_type, plate_layout, runtime_checks,
                   source_regions = _jax_submodel_regions(built, plan),
                   rejecting = entries === nothing && !partition_only &&
                               runtime_checks !== :debug_check ?
                       (:log_density, :log_prior, :log_likelihood, :log_jacobian) : ())
    end
    src = _jax_with_layout(src, built.layout, aliases)
    readout === nothing ? src : _jax_with_structure(src, readout.reads)
end

# `definitions` (name => expression pairs) without the given values `given`
# and what reads one, directly or through another definition.
function _without_given(definitions, given)
    isempty(given) && return definitions
    dropped = Set{Symbol}(given)
    while true
        more = [nm for (nm, ex) in definitions
                if !(nm in dropped) && any(in(dropped), _expr_value_symbols(ex))]
        isempty(more) && break
        union!(dropped, more)
    end
    filter(d -> !(first(d) in dropped), definitions)
end

# The types a cut module's given values (`have`) take: the type the program
# declares for one, else the type of its value at the binding, an array dense.
function _jax_given_types(built, plan, spec, given)
    ports = getfield(spec, :ports)
    types = Any[_declared_type(ports[nm]) for nm in given]
    untyped = [i for (i, T) in enumerate(types) if !isconcretetype(T)]
    for (i, value) in zip(untyped, _folded_values(built, plan, [given[i] for i in untyped]))
        types[i] = _entry_type(value)
    end
    NamedTuple{Tuple(given)}(Tuple(types))
end

# A charted cell's chart value (`chart.jl`): the caller's dict by cell name,
# or RK's positional form of the chart's named tuple.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_chart_value), args::Vector{ReactiveKernelsJAX.Operand})
    chart, name = args
    key = ReactiveKernelsJAX.static_symbol(ctx, name)
    i = findfirst(==(key), fieldnames(chart.T))
    i === nothing && ReactiveKernelsJAX.refuse("the chart has no cell `", key, "`")
    positional = ReactiveKernelsJAX.call(ctx, getproperty,
        [chart, ReactiveKernelsJAX.literal(key)])
    code = "(" * chart.code * "[" * repr(String(key)) * "] if isinstance(" *
        chart.code * ", dict) else " * positional.code * ")"
    ReactiveKernelsJAX.bind!(ctx, :chart_value,
        ReactiveKernelsJAX.Operand(code, fieldtype(chart.T, i), chart.static))
end

# The multivariate normal and Student-t slice densities have a method for `Float64`
# storage that loops over single entries, the fast form in Julia. JAX takes the
# form that handles all slices at once, whichever method Julia would call
# (`src/mv_slices.jl`).
for (f, arrays) in ((:_lower_solve_rows, :_lower_solve_rows_arrays),
                    (:_solved_rows_logpdf, :_solved_rows_logpdf_arrays),
                    (:_solved_rows_mvt_logpdf, :_solved_rows_mvt_logpdf_arrays))
    @eval ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
            ::typeof($f), args::Vector{ReactiveKernelsJAX.Operand}) =
        ReactiveKernelsJAX.call(ctx, $arrays, args)
end

_integer_namedtuple_type(T::Type) = T
_integer_namedtuple_type(fields::NamedTuple) =
    NamedTuple{keys(fields),Tuple{map(_integer_namedtuple_type, Tuple(fields))...}}

# Shape reads remain static while tracing. An empty element axis skips every
# shared component, including components that would index an empty table.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_used_support), args::Vector{ReactiveKernelsJAX.Operand})
    s, sizes = args
    code = "(" * ReactiveKernelsJAX.atom(s.code) * "[:0] if 0 in " * sizes.code *
        " else " * s.code * ")"
    return ReactiveKernelsJAX.Operand(code, s.T, s.static)
end

# Julia broadcasts missing trailing axes. Preserve that order before the
# matrix (or higher-rank array) becomes a column-major vector of elements.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_flat_operand), args::Vector{ReactiveKernelsJAX.Operand})
    v, dims = args
    ReactiveKernelsJAX.is_array(v.T) || return v
    rank = fieldcount(dims.T)
    a = ReactiveKernelsJAX.bind!(ctx, :operand, v).code
    shape = "jnp.shape(" * a * ") + (1,) * " * string(max(0, rank - ndims(v.T)))
    code = "jnp.ravel(jnp.broadcast_to(jnp.reshape(" * a * ", " * shape * "), " *
        dims.code * "), order='F')"
    return ReactiveKernelsJAX.Operand(code, Vector{eltype(v.T)}, v.static)
end

# Both array overloads apply the scalar support rule to each set of bounds.
# Keep Julia's trailing singleton axes when broadcasting the bounds.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::Union{typeof(_binomial_support),typeof(_discrete_uniform_support)},
        args::Vector{ReactiveKernelsJAX.Operand})
    rank(a) = ReactiveKernelsJAX.is_array(a.T) ? ndims(a.T) : 0
    dims = maximum(rank, args)
    dims > 0 && ctx.host !== nothing ||
        return ReactiveKernelsJAX.source_call(ctx, f, args)
    items = [ReactiveKernelsJAX.fresh(ctx, :bound_at_element) for a in args]
    operands = map(args) do a
        code = ReactiveKernelsJAX.bind!(ctx, :bound, a).code
        0 < rank(a) < dims || return code
        return "np.reshape(" * code * ", np.shape(" * code * ") + (1,) * " *
            string(dims - rank(a)) * ")"
    end
    domain = "np.broadcast_arrays(" * join(operands, ", ") * ")"
    rows = ReactiveKernelsJAX.fresh(ctx, :supports)
    ReactiveKernelsJAX.emit!(ctx, rows * " = []")
    ReactiveKernelsJAX.emit!(ctx, "for (" * join(items, ", ") *
        ",) in zip(*(np.ravel(a, order='F') for a in " * domain * ")):")
    ctx.scope.indent += 1
    try
        cells = [ReactiveKernelsJAX.Operand(item, eltype(a.T), true) for (item, a) in zip(items, args)]
        row = ReactiveKernelsJAX.source_call(ctx, f, cells)
        ReactiveKernelsJAX.emit!(ctx, rows * ".append(" * row.code * ")")
    finally
        ctx.scope.indent -= 1
    end
    return ReactiveKernelsJAX.Operand(rows, Vector{UnitRange{Int}}, true)
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_categorical_support), args::Vector{ReactiveKernelsJAX.Operand})
    weights = only(args)
    ctx.host !== nothing && ReactiveKernelsJAX.is_ragged(weights.T) ||
        return ReactiveKernelsJAX.source_call(ctx, _categorical_support, args)
    code = "[np.arange(1, len(w) + 1, dtype=np.int64) for w in " * weights.code * "]"
    return ReactiveKernelsJAX.Operand(code, Vector{UnitRange{Int}}, true)
end

# A host plate holds rows. Transpose the fixed tuple schema, stacking each
# numeric column along its trailing state axis. The number of rows is data.
function _integer_host_stack(T, path, rows)
    if T <: Union{Tuple,NamedTuple}
        fields = [_integer_host_stack(fieldtype(T, k), path * "[" * string(k - 1) * "]", rows)
            for k in 1:fieldcount(T)]
        return "(" * join(fields, ", ") * (length(fields) == 1 ? "," : "") * ")"
    end
    return "np.stack([cell" * path * " for cell in " * rows * "], axis=-1)"
end

# Native conditional records append a joint-state axis to every numeric leaf.
# A host plate holds rows of records. vmap already stacked the leaves, with
# its mapped axis first. Both keep the authored record structure.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_conditional_columns), args::Vector{ReactiveKernelsJAX.Operand})
    cells = only(args)
    T = ReactiveKernelsJAX.return_type(_integer_conditional_columns, Any[cells.T])
    code = if ctx.host === nothing
        "jax.tree_util.tree_map(lambda a: jnp.moveaxis(a, 0, -1), " * cells.code * ")"
    else
        _integer_host_stack(eltype(cells.T), "", cells.code)
    end
    return ReactiveKernelsJAX.Operand(code, T, ctx.host !== nothing)
end

# The bound supports are host-side arrays of ranges in column-major order.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_checked_support), args::Vector{ReactiveKernelsJAX.Operand})
    support, dims = args
    support.T <: AbstractRange && return support
    ctx.host === nothing && ReactiveKernelsJAX.refuse(
        "per-element integer supports require host data preparation")
    rows = ReactiveKernelsJAX.bind!(ctx, :supports, support)
    ReactiveKernelsJAX.emit!(ctx, "if len(" * rows.code * ") != np.prod(" * dims.code *
        "): raise ValueError('integer array dimensions and number of element supports differ')")
    ReactiveKernelsJAX.emit!(ctx, "if any(len(r) == 0 for r in " * rows.code *
        ") and any(len(r) > 0 for r in " * rows.code *
        "): raise ValueError('an element of a marginalized integer array has an empty support')")
    return rows
end

# A shared support already is the candidate axis. For individual supports,
# prepare their sorted union on the host, preserving holes between ranges.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_array_values), args::Vector{ReactiveKernelsJAX.Operand})
    support = only(args)
    support.T <: AbstractRange && return support
    ctx.host === nothing && ReactiveKernelsJAX.refuse(
        "per-element integer support values require host data preparation")
    rows = ReactiveKernelsJAX.bind!(ctx, :supports, support).code
    code = "np.unique(np.concatenate([np.empty(0, dtype=np.int64), *" * rows * "]))"
    return ReactiveKernelsJAX.Operand(code, Vector{Int}, true)
end

# ── Shared-element integer array marginalization helpers ─────────────────

for (f, pick, fallback) in ((_integer_support_lo, "0", "1"),
                            (_integer_support_hi, "-1", "0"))
    @eval function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
            ::typeof($f), args::Vector{ReactiveKernelsJAX.Operand})
        supports, dims = args
        R = fieldcount(dims.T)
        if supports.T <: AbstractRange
            s = ReactiveKernelsJAX.bind!(ctx, :support, supports).code
            code = "jnp.full(" * dims.code * ", " * s * "[" * $pick * "] if len(" * s *
                ") > 0 else " * $fallback * ", dtype=jnp.int64)"
            return ReactiveKernelsJAX.Operand(code, Array{Int,R}, ctx.host !== nothing)
        end
        ctx.host === nothing && ReactiveKernelsJAX.refuse(
            "per-element integer supports require host data preparation")
        rows = ReactiveKernelsJAX.bind!(ctx, :supports, supports).code
        code = "np.array([int(r[" * $pick * "]) if len(r) > 0 else " * $fallback *
            " for r in " * rows * "], dtype=np.int64).reshape(" * dims.code * ", order='F')"
        return ReactiveKernelsJAX.Operand(code, Array{Int,R}, true)
    end
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_bounds_mask), args::Vector{ReactiveKernelsJAX.Operand})
    values, lo, hi = args
    v = ReactiveKernelsJAX.bind!(ctx, :values, values).code
    l = ReactiveKernelsJAX.bind!(ctx, :lo, lo).code
    h = ReactiveKernelsJAX.bind!(ctx, :hi, hi).code
    code = "((jnp.ravel(" * l * ", order='F')[None, :] <= jnp.asarray(" * v *
        ")[:, None]) & (jnp.asarray(" * v * ")[:, None] <= jnp.ravel(" * h *
        ", order='F')[None, :]))"
    return ReactiveKernelsJAX.Operand(code, Matrix{Bool}, ctx.host !== nothing)
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_candidate_from_bounds), args::Vector{ReactiveKernelsJAX.Operand})
    value, lo, hi = args
    s = ReactiveKernelsJAX.bind!(ctx, :cand, value).code
    l = ReactiveKernelsJAX.bind!(ctx, :lo, lo).code
    h = ReactiveKernelsJAX.bind!(ctx, :hi, hi).code
    code = "jnp.where((" * l * " <= " * s * ") & (" * s * " <= " * h * "), " *
        "jnp.asarray(" * s * ", dtype=jnp.int64), " * l * ")"
    return ReactiveKernelsJAX.Operand(code, lo.T, ctx.host !== nothing)
end

# The module-level helpers below are written once, in `jnp`: for
# `prepare_data`, RK derives a helper's NumPy twin from the same text
# (`_jax_helper!`) and returns the twin's name, so a helper calls another by
# the name its own `_jax_helper!` returned. Only an array written in place and
# a scan are spelled per target.
_jax_integer_result(ctx, code, T) = ReactiveKernelsJAX.Operand(code, T, ctx.host !== nothing)
_jax_integer_call(ctx, helper, args, T) =
    _jax_integer_result(ctx, helper * "(" * ReactiveKernelsJAX.arguments(args) * ")", T)
_jax_integer_logsumexp(ctx) = ReactiveKernelsJAX.helper!(ctx, "_rk_logsumexp",
    ReactiveKernelsJAX.PRELUDE["_rk_logsumexp"])

# Every entry of `index` lies in `1:n`, unless the Python condition `unread`
# says that none is read.
function _jax_integer_index_check!(ctx, index, n; unread = nothing)
    valid = "jnp.all((jnp.asarray(" * index * ") >= 1) & (jnp.asarray(" * index * ") <= " * n * "))"
    unread === nothing || (valid = "(" * unread * " or " * valid * ")")
    ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check,
        [ReactiveKernelsJAX.Operand(valid, Bool),
         ReactiveKernelsJAX.Operand(repr("integer array index out of bounds"), BoundsError)])
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_linear_index), args::Vector{ReactiveKernelsJAX.Operand})
    dims, idxs... = [ReactiveKernelsJAX.bind!(ctx, :idx, a) for a in args]
    for (d, a) in enumerate(idxs)
        _jax_integer_index_check!(ctx, a.code, dims.code * "[" * string(d - 1) * "]")
    end
    helper = ReactiveKernelsJAX.helper!(ctx, "_rkppl_linear_index", """
def _rkppl_linear_index(dims, *idxs):
    idxs = [jnp.asarray(i, dtype=jnp.int64) for i in idxs]
    rank = sum(i.ndim for i in idxs)
    out, stride, before = 1, 1, 0
    for d, i in enumerate(idxs):
        after = rank - before - i.ndim
        out = out + (jnp.reshape(i, (1,) * before + i.shape + (1,) * after) - 1) * stride
        stride *= int(dims[d])
        before += i.ndim
    return out
""")
    rank = sum(a -> ReactiveKernelsJAX.is_array(a.T) ? ndims(a.T) : 0, idxs; init = 0)
    return _jax_integer_call(ctx, helper, [dims; idxs], rank == 0 ? Int : Array{Int,rank})
end

_jax_integer_reduce_broadcast(ctx) = ReactiveKernelsJAX.helper!(ctx, "_rkppl_reduce_broadcast", """
def _rkppl_reduce_broadcast(cells, dims):
    cells = jnp.asarray(cells)
    dims = tuple(int(d) for d in dims)
    if cells.size == 0 or 0 in dims:
        return jnp.zeros((int(np.prod(dims)),), dtype=cells.dtype)
    shape = cells.shape + (1,) * (len(dims) - cells.ndim)
    if any(d != 1 and d != s for d, s in zip(dims, shape)):
        raise ValueError("marginalize: cells shape does not broadcast from element shape")
    axes = tuple(k for k, s in enumerate(shape) if s != 1 and (k >= len(dims) or dims[k] == 1))
    return jnp.ravel(jnp.sum(cells, axis=axes) if axes else cells, order="F")
""")
ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_reduce_broadcast), args::Vector{ReactiveKernelsJAX.Operand}) =
    _jax_integer_call(ctx, _jax_integer_reduce_broadcast(ctx), args, Vector{Float64})

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_reduce_indexed), args::Vector{ReactiveKernelsJAX.Operand})
    cells = ReactiveKernelsJAX.bind!(ctx, :cells, args[1])
    owner = ReactiveKernelsJAX.bind!(ctx, :owner, args[2])
    n = args[3]
    # As natively, one owner is checked whatever the cells, and an array of
    # owners where a cell reads it.
    _jax_integer_index_check!(ctx, owner.code, n.code;
        unread = ReactiveKernelsJAX.is_array(owner.T) ? "jnp.size(" * cells.code * ") == 0" : nothing)
    broadcast = _jax_integer_reduce_broadcast(ctx)
    add = ctx.host === nothing ? "return out.at[rows].add(values)" :
        "np.add.at(out, rows, values)\n    return out"
    helper = ReactiveKernelsJAX.helper!(ctx, "_rkppl_reduce_indexed", """
def _rkppl_reduce_indexed(cells, owner, n):
    cells = jnp.asarray(cells)
    owner = jnp.asarray(owner, dtype=jnp.int64)
    out = jnp.zeros((int(n),), dtype=cells.dtype)
    if cells.size == 0:
        return out
    rows = jnp.ravel(owner, order="F") - 1
    values = jnp.sum(cells) if owner.ndim == 0 else $broadcast(cells, owner.shape)
    $add
""")
    return _jax_integer_call(ctx, helper, [cells, owner, n], Vector{Float64})
end

# A host plate over the candidates holds a list of rows; `vmap` has stacked
# them, candidates first.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_score_matrix), args::Vector{ReactiveKernelsJAX.Operand})
    scores, n = args
    s = ReactiveKernelsJAX.bind!(ctx, :scores, scores).code
    ctx.host === nothing && return _jax_integer_result(ctx, s, Matrix{Float64})
    return _jax_integer_result(ctx, "(np.stack(" * s * ", axis=0) if len(" * s *
        ") > 0 else np.zeros((0, int(" * n.code * ")), dtype=" *
        ReactiveKernelsJAX.dtype(Float64) * "))", Matrix{Float64})
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_pw_stack), args::Vector{ReactiveKernelsJAX.Operand})
    pw_cells, shapes = args
    E = eltype(pw_cells.T)
    rows = ReactiveKernelsJAX.bind!(ctx, :pw_cells, pw_cells).code
    sh = ReactiveKernelsJAX.bind!(ctx, :pw_shapes, shapes).code
    fields = map(1:fieldcount(E)) do r
        at = "[" * string(r - 1) * "]"
        stacked, count = ctx.host === nothing ? (rows * at, rows * at * ".shape[0]") :
            ("np.stack([row" * at * " for row in " * rows * "], axis=0)", "len(" * rows * ")")
        "(" * stacked * " if " * count * " > 0 else jnp.zeros((0,) + tuple(int(d) for d in " *
            sh * at * "), dtype=" * ReactiveKernelsJAX.dtype(Float64) * ")),"
    end
    T = Tuple{(Array{Float64,ndims(fieldtype(E, r)) + 1} for r in 1:fieldcount(E))...}
    return _jax_integer_result(ctx, "(" * join(fields, " ") * ")", T)
end

# The scores with every value outside an element's own support at `-Inf`.
_jax_integer_masked(scores, mask) = mask.T === Nothing ? scores.code :
    "jnp.where(" * mask.code * ", " * scores.code * ", -jnp.inf)"

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_shared_logmass), args::Vector{ReactiveKernelsJAX.Operand})
    scores, mask, _ = args
    return _jax_integer_result(ctx, _jax_integer_logsumexp(ctx) * "(" *
        _jax_integer_masked(scores, mask) * ", axis=0)[0]", Vector{Float64})
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_shared_probabilities), args::Vector{ReactiveKernelsJAX.Operand})
    scores, mask, mass, dims = args
    helper = ReactiveKernelsJAX.helper!(ctx, "_rkppl_integer_shared_probabilities", """
def _rkppl_integer_shared_probabilities(scores, mass, dims):
    finite = jnp.isfinite(mass)
    logs = jnp.where(finite, scores - jnp.where(finite, mass, 0.0), -jnp.inf)
    return jnp.reshape(jnp.transpose(jnp.exp(logs)), tuple(dims) + scores.shape[:1], order="F")
""")
    return _jax_integer_result(ctx, helper * "(" * _jax_integer_masked(scores, mask) * ", " *
        mass.code * ", " * dims.code * ")", Array{Float64,fieldcount(dims.T) + 1})
end

# `jax.lax.scan` in `prepare_data`, over a carry the step writes in place.
const _HOST_SCAN = """
def _rkppl_scan(step, carry, xs):
    carry, out = tuple(np.array(c) for c in carry), []
    for x in zip(*xs):
        carry, y = step(carry, x)
        out.append(y)
    return carry, np.asarray(out)
"""
const _JAX_INTEGER_CELL_OWNERS = """
def _rkppl_cell_owners(owner, cell_dims):
    if isinstance(owner, tuple):
        dims = tuple(int(d) for d in owner)
        grid = jnp.reshape(jnp.arange(int(np.prod(dims)), dtype=jnp.int64), dims, order="F")
    else:
        grid = jnp.asarray(owner, dtype=jnp.int64) - 1
    shape = grid.shape + (1,) * (len(cell_dims) - grid.ndim)
    return jnp.ravel(jnp.broadcast_to(jnp.reshape(grid, shape[:len(cell_dims)]), cell_dims), order="F")
"""
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_shared_pointwise), args::Vector{ReactiveKernelsJAX.Operand})
    prior_scores, mask, n, pw_stack, owners = args
    stack = ReactiveKernelsJAX.bind!(ctx, :pw_stack, pw_stack)
    owner = ReactiveKernelsJAX.bind!(ctx, :owners, owners)
    for r in 1:fieldcount(owners.T)
        fieldtype(owners.T, r) <: Tuple && continue
        at = "[" * string(r - 1) * "]"
        _jax_integer_index_check!(ctx, owner.code * at, n.code;
            unread = "0 in " * stack.code * at * ".shape")
    end
    logsumexp = _jax_integer_logsumexp(ctx)
    cell_owners = ReactiveKernelsJAX.helper!(ctx, "_rkppl_cell_owners", _JAX_INTEGER_CELL_OWNERS)
    set_column, set_mass, scan = ctx.host === nothing ?
        ("scores = scores.at[:, e].set(column)", "prev = prev.at[e].set(mass)", "jax.lax.scan") :
        ("scores[:, e] = column", "prev[e] = mass",
         ReactiveKernelsJAX.helper!(ctx, "_rkppl_scan", _HOST_SCAN))
    helper = ReactiveKernelsJAX.helper!(ctx, "_rkppl_integer_shared_pointwise", """
def _rkppl_integer_shared_pointwise(scores, mask, pw_stack, owners):
    v, n = scores.shape
    prev = $logsumexp(scores, axis=0)[0]
    out = []
    for arr, owner in zip(pw_stack, owners):
        cell_dims = arr.shape[1:]
        if v == 0 or n == 0 or 0 in cell_dims:
            out.append(jnp.full(cell_dims, -jnp.inf if v == 0 else 0.0, dtype=arr.dtype))
            continue
        cells = (jnp.transpose(jnp.reshape(arr, (v, -1), order="F")), $cell_owners(owner, cell_dims))
        def step(carry, item):
            scores, prev = carry
            cell, e = item
            column = scores[:, e] + cell
            if mask is not None:
                column = jnp.where(mask[:, e], column, -jnp.inf)
            mass = $logsumexp(column)
            absent = prev[e] == -jnp.inf
            value = jnp.where(absent, -jnp.inf, mass - jnp.where(absent, 0.0, prev[e]))
            $set_column
            $set_mass
            return (scores, prev), value
        (scores, prev), values = $scan(step, (scores, prev), cells)
        out.append(jnp.reshape(values, cell_dims, order="F"))
    return tuple(out)
""")
    E = pw_stack.T
    T = Tuple{(Array{Float64,ndims(fieldtype(E, r)) - 1} for r in 1:fieldcount(E))...}
    return _jax_integer_result(ctx, helper * "(" * _jax_integer_masked(prior_scores, mask) * ", " *
        mask.code * ", " * stack.code * ", " * owner.code * ")", T)
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_integer_value), args::Vector{ReactiveKernelsJAX.Operand})
    values, name, dims = args
    path = if name.T === Symbol
        (ReactiveKernelsJAX.static_symbol(ctx, name),)
    else
        literal = Meta.parse(name.code)
        name.static && Meta.isexpr(literal, :tuple) && all(x -> x isa String, literal.args) ||
            ReactiveKernelsJAX.refuse("integer parameter paths must be structural names")
        Tuple(Symbol.(literal.args))
    end
    value = values
    for key in path
        i = findfirst(==(key), fieldnames(value.T))
        i === nothing && ReactiveKernelsJAX.refuse("missing integer parameter field ", key)
        # Public Python state may use named dictionaries. Also retain RK's
        # tuple representation for a state frozen into a prepared graph.
        positional = ReactiveKernelsJAX.call(ctx, getproperty,
            [value, ReactiveKernelsJAX.literal(key)])
        code = "(" * value.code * "[" * repr(String(key)) * "] if isinstance(" *
            value.code * ", dict) else " * positional.code * ")"
        value = ReactiveKernelsJAX.bind!(ctx, :integer_value,
            ReactiveKernelsJAX.Operand(code, fieldtype(value.T, i), value.static))
    end
    dtype = "jnp.asarray(" * value.code * ").dtype"
    ReactiveKernelsJAX.emit!(ctx, "if not (jnp.issubdtype(" * dtype *
        ", jnp.integer) or jnp.issubdtype(" * dtype *
        ", jnp.bool_)): raise TypeError('integer parameters require an integer dtype')")
    if ReactiveKernelsJAX.is_array(value.T) && dims.T <: Tuple &&
            any(T -> T <: _AbsentNumber, fieldtypes(dims.T))
        # An extent only an absent observation gives: the rank only.
        ReactiveKernelsJAX.emit!(ctx, "if jnp.ndim(" * value.code * ") != " *
            string(fieldcount(dims.T)) *
            ": raise ValueError('integer parameter has a different rank than its declaration')")
    elseif ReactiveKernelsJAX.is_array(value.T)
        shape = ReactiveKernelsJAX.call(ctx, size, [value])
        same = ReactiveKernelsJAX.call(ctx, ==, [shape, dims])
        message = ReactiveKernelsJAX.Operand(repr("integer parameter has a different shape than its declaration"),
            ArgumentError)
        ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check, [same, message])
    else
        ReactiveKernelsJAX.emit!(ctx, "if jnp.ndim(" * value.code *
            ") != 0: raise ValueError('scalar integer parameters require a scalar')")
    end
    return value
end

# Authored scope provenance, translated to RK's generic region boundary. The
# constrained coordinates stay outside a submodel's value/density function;
# the native graph, its layout and all ordinary queries remain transparent.
function _jax_submodel_regions(built, plan)
    regions = ReactiveKernelsJAX.SourceRegion[]
    ports = built.spec.ports
    for scope in plan.submodel_scopes
        scope.source === nothing && continue
        sm = scope.source.definition
        names = Dict{Symbol,Symbol}(v => k for (k, v) in scope.locals)
        names[scope.binding] = :value
        locals = copy(scope.locals)
        for child in plan.submodel_scopes
            length(child.path) > length(scope.path) && child.path[1:length(scope.path)] == scope.path || continue
            for (local_name, identifier) in child.locals
                relative = Symbol(join(String.((child.path[length(scope.path)+1:end]..., local_name)), "."))
                locals[relative] = identifier
                names[identifier] = relative
            end
        end
        inputs = Symbol[]
        for (formal, actual) in scope.source.arguments
            actual isa Symbol && (names[actual] = formal)
            append!(inputs, (s for s in _value_symbols(actual) if haskey(ports, s)))
        end
        for entry in built.layout.entries
            path = get(built.layout.name_paths, entry.name, (entry.name,))
            length(path) > length(scope.path) && path[1:length(scope.path)] == scope.path || continue
            push!(inputs, entry.name)
        end
        # Conditioned coordinates are data, but still own an authored local.
        append!(inputs, (n for n in values(locals) if n in plan.conditioned))
        outputs = Symbol[scope.binding; collect(values(locals))]
        for local_name in values(locals), prefix in
                (:_ppl_prior_, :_ppl_pw_prior_, :_ppl_lik_, :_ppl_pw_)
            density = Symbol(prefix, local_name)
            haskey(ports, density) && push!(outputs, density)
        end
        # Name generated intermediates by their relative authored local. This
        # is emission metadata, never a rewrite of a printed native program.
        substitutions = sort!(collect(locals); by = kv -> -length(String(last(kv))))
        for n in keys(ports)
            haskey(names, n) && continue
            label = String(n)
            for (local_name, identifier) in substitutions
                label = replace(label, String(identifier) => String(local_name))
            end
            label == String(n) || (names[n] = Symbol(label))
        end
        documentation = join((isempty(d.path) ? d.markdown :
            "`" * join(String.(d.path), ".") * "`: " * d.markdown for d in sm.documentation), "\n\n")
        isempty(documentation) && (documentation = "Values and density terms of `$(sm.name)`.")
        push!(regions, ReactiveKernelsJAX.SourceRegion(sm.name, unique(inputs),
            unique(filter(n -> haskey(ports, n), outputs)), names, documentation))
    end
    regions
end

# The author paths of `constrain`'s values, nested as native `constrain`
# nests them (`_scope_namedtuple`). A submodel call's value (`e` in
# `e ~ shared(…)`) whose path also holds other values (its parameters
# `e.spread`, `e.z`) goes under `return` in that namespace: `return` is a
# keyword, so no authored local, parameter or call takes that key. A call
# whose namespace holds nothing else keeps its own key.
_jax_value_paths(paths) = map(paths) do p
    any(q -> length(q) > length(p) && q[1:length(p)] == p, paths) ? (p..., :return) : p
end

# The names of the data values a layout reads its positions and axis lengths
# from (`LayoutEntry.positions`, `.axes`; literals need none).
function _jax_layout_names(layout::LayoutTable)
    names = Symbol[]
    for e in layout.entries
        e.positions === nothing || append!(names, (x for x in e.positions if x isa Symbol))
        e.axes === nothing || append!(names, (x for x in e.axes if x isa Symbol))
    end
    unique!(names)
end

# `dimension(prepared)` and `parameters(prepared)`: the length of
# `unconstrained` and each parameter's 0-based `start`/`stop`, transform and
# dimensions, for the data `prepare_data` returned.
function _jax_with_layout(src::ReactiveKernels.JAXSource, layout::LayoutTable, aliases)
    # A layout name in a submodel's scope (`_ppl_last_b_g.z`) has another key.
    function read(x)
        x isa Int && return string(x)
        haskey(src.prepared, x) || throw(ContractValidationError(
            "[jax] the layout reads `$x`, which `prepare_data` does not return"))
        "int(prepared[\"" * src.prepared[x] * "\"])"
    end
    start(e) = e.positions === nothing ? string(e.offset - 1) :
        e.positions[1] isa Int ? string(e.positions[1] - 1) : read(e.positions[1]) * " - 1"
    stop(e) = e.positions === nothing ? string(e.offset - 1 + e.size) : read(e.positions[2])
    tuple(xs) = isempty(xs) ? "()" : "(" * join(xs, ", ") * (length(xs) == 1 ? ",)" : ")")
    dims(e) = tuple(e.axes === nothing ? string.(e.dims) : read.(e.axes))
    entries = ["\"" * String(get(aliases, e.name, e.name)) * "\": {\"start\": " * start(e) * ", \"stop\": " * stop(e) *
               ", \"transform\": \"" * String(e.transform) * "\", \"dims\": " * dims(e) * "}"
               for e in layout.entries]
    total = isempty(layout.entries) ? "0" : stop(last(layout.entries))
    text = """


def dimension(prepared: dict) -> int:
    \"\"\"The length of `unconstrained` for the data `prepared` (what `prepare_data` returned).\"\"\"
    return $total


def parameters(prepared: dict) -> dict:
    \"\"\"Each parameter's 0-based `start`/`stop` in `unconstrained`, its transform and dimensions,
    for the data `prepared` (what `prepare_data` returned).\"\"\"
    return {$(join(entries, ", "))}
"""
    ReactiveKernels.JAXSource(src.text * text,
        [src.functions;
         ReactiveKernels.JAXFunction("dimension", ["prepared" => Dict], ["dimension" => Int]);
         ReactiveKernels.JAXFunction("parameters", ["prepared" => Dict], ["parameters" => Dict])],
        src.prepared)
end

# The data-only definitions `bind_data` evaluated, as `prepare_data`
# computes them on the host from the data the caller binds (decision of the
# downstream JAX handoff: a Python caller rebinds raw data without Julia). A scalar
# data value `s` reaches the program as the definition
# `s = _bound_value(_rkppl_value_s)`: the caller passes `s`, and
# `_rkppl_value_s` is that value; likewise the observed value of a
# conditioned declaration `y`, `_rkppl_conditioned_y`, is the `y` the caller
# passes. A response whose type admits `missing` is passed as the caller has
# it, its missing entries `None`: `prepare_data` computes its presence mask
# `_rkppl_present_<y>` from it and then the stored values, as binding does
# (`_prepare_missing_responses!`). A derived definition whose binding guards
# missing observations is computed as guarded, reading that mask.
# Frozen definitions (`frozen_values`) stay inputs, as their values come from
# another binding.
function _jax_data_definitions(plan::StructuralPlan, names, callees)
    b = _data_boundary(plan, names)
    exprs, derived = b.exprs, b.derived_exprs
    available = b.available
    found = Dict{Symbol,Any}()
    definition(nm) = _bound_extent_indices(nm, nm in derived ?
        _guard_missing_observation_argument(nm, exprs[nm], plan, plan.columns) : exprs[nm], plan)
    # The native binder supplies these cell counts without evaluating a
    # sampled value. Export the same shape calculation over the raw data so
    # Python callers do not have to supply an internal binding column.
    for (input, iterator) in b.extents
        read = _value_extent_read(plan, iterator)
        read === nothing || (found[input] = read)
    end
    # A latent over an observation axis also has a binding-time count, so
    # native replay can omit the observation. When the module already takes
    # that observation, its axes supply the count for the packed layout.
    for p in plan.plate_parameters
        input = _plate_extent_input(p.name)
        input in available && _plate_observation_extent(plan, p) || continue
        iterator = p.range isa Symbol ? Expr(:call, :eachindex, p.range) : p.range
        _plate_count_range(iterator) && continue
        iterator.args[2] in available || continue
        read = _value_extent_read(plan, iterator)
        read === nothing || (found[input] = read)
    end
    # So does an axis of an integer array that an observation gives
    # (`_bind_integer_extents!`): its authored extent over the raw data.
    given = Dict{Symbol,Bool}(last(alias) => true for alias in b.aliases)
    isgiven(nm) = nm in available || get!(given, nm) do
        given[nm] = false # a cyclic definition gives nothing
        haskey(exprs, nm) && all(isgiven, _value_symbols(exprs[nm]))
    end
    for p in plan.array_parameters, (d, dim) in enumerate(p.dims)
        input = _axis_extent_input(p.name, d)
        input in available || continue
        read = _array_axis_read(dim)
        all(isgiven, _value_symbols(read)) && (found[input] = read)
    end
    for p in plan.plate_parameters
        input = _plate_extent_input(p.name)
        input in available && _integer_plate_count(plan, p) || continue
        read = _plate_count_read(plan, p)
        read !== nothing && all(isgiven, _value_symbols(read)) && (found[input] = read)
    end
    # Binding holds a response's own indices so native queries can reuse the
    # selected range. A Python caller supplies the raw response; reconstruct
    # those indices on the host instead of exposing the internal column.
    for (input, r) in b.ranges
        found[input] = :(collect($(_range_index_expr(r))))
    end
    # Each response with a presence mask: its mask from the raw value, then
    # its stored values, ahead of every definition that reads them.
    missing_responses = Pair{Symbol,Any}[]
    missing_names = Set{Symbol}()
    for nm in sort!(collect(available))
        mask = _observed_mask_name(nm)
        haskey(plan.columns, mask) || continue
        push!(missing_names, nm)
        mask in available &&
            push!(missing_responses, mask => :($_rkppl_presence($nm)))
        push!(missing_responses,
              nm => :($_rkppl_fill_missing($nm, $(one(eltype(plan.columns[nm]))))))
    end
    for (nm, authored) in b.aliases
        found[nm] = authored
    end
    for nm in b.definitions
        found[nm] = definition(nm)
    end
    # The data-only values the program computes from a definition and the
    # binding holds no column of (`g = prep(labels)`, whose fields `g.n` and
    # `g.pos` the program reads): when the program's recipe of one has no
    # translation, `jax_source` takes the value from its definition instead
    # (and `prepare_data` drops one nothing reads). A frozen value is never
    # recomputed from its expression.
    held = plan.data_values === nothing ? Symbol[] :
        lock(() -> collect(Symbol, keys(plan.data_values.values)), plan.data_values.lock)
    for nm in held
        nm in available || haskey(found, nm) || nm in b.frozen ||
            !haskey(exprs, nm) || _is_bound_value_call(exprs[nm]) ||
            (found[nm] = definition(nm))
    end
    # The definitions those read that are not data values of the program
    # (`angle = x ./ period` read only by a definition `cos.(angle)`): host
    # locals of `prepare_data`, so a name never resolves to a global function.
    queue = collect(keys(found))
    while !isempty(queue)
        ex = found[pop!(queue)]
        ex isa ReactiveKernels.JAXEmissionError && continue
        for r in (ex isa Symbol ? (ex,) : _definition_reads(ex))
            (r in available || haskey(found, r) || r in b.frozen || !haskey(exprs, r)) && continue
            _is_bound_value_call(exprs[r]) && continue
            found[r] = definition(r)
            push!(queue, r)
        end
    end
    # Dependency order: a definition after the definitions it reads.
    order = Symbol[]
    state = Dict{Symbol,Int}()
    function visit(nm)
        get(state, nm, 0) == 2 && return
        get(state, nm, 0) == 1 && throw(ContractValidationError(
            "[jax] the data definitions of `$nm` read each other"))
        state[nm] = 1
        ex = found[nm]
        reads = ex isa Symbol ? Set{Symbol}([ex]) :
            ex isa ReactiveKernels.JAXEmissionError ? Set{Symbol}() : _definition_reads(ex)
        for r in sort!(collect(reads))
            haskey(found, r) && visit(r)
        end
        state[nm] = 2
        push!(order, nm)
    end
    foreach(visit, sort!(collect(keys(found))))
    # A definition reading a response only through its presence or its values
    # with absent entries filled (a marginalized recurrence's filter) reads
    # the raw value, as binding does: it goes ahead of the stored values.
    raw_read(ex) = _is_presence_read(ex) && ex.args[2] in missing_names &&
        all(a -> !(a isa Symbol || a isa Expr), ex.args[3:end])
    raw = [nm for nm in order if raw_read(found[nm])]
    # `jax_source` resolves their callees in the generated scope, as binding
    # does, where the value vocabulary's `logistic` is `_ppl_logistic`.
    # Resolve each lexical slot by value, even when two scopes used the
    # same spelling. Kernels and types were already spliced in the graph.
    resolve(x) = x isa _CapturedRef && (_splice_capture(x.value) || haskey(callees, x.name)) ?
        _binding_value(x) : x
    translate(nm) = nm => _argument_value_calls(found[nm], resolve)
    Pair{Symbol,Any}[[translate(nm) for nm in raw];
                     missing_responses;
                     [translate(nm) for nm in order if !(nm in raw)]]
end
const _JAX_PRESENCE = "np.vectorize(lambda v: v is not None, otypes=[bool])"
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_rkppl_presence), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing && ReactiveKernelsJAX.refuse(
        "a response's presence mask outside `prepare_data`", ReactiveKernelsJAX.location(ctx))
    ReactiveKernelsJAX.Operand(_JAX_PRESENCE * "(np.asarray(" * only(args).code * ", dtype=object))",
                           Any, true)
end
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_rkppl_fill_missing), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing && ReactiveKernelsJAX.refuse(
        "a response's stored values outside `prepare_data`", ReactiveKernelsJAX.location(ctx))
    y, filler = args
    raw = "np.asarray(" * y.code * ", dtype=object)"
    ReactiveKernelsJAX.Operand("np.where(" * _JAX_PRESENCE * "(" * raw * "), " * raw * ", " *
                           filler.code * ")", Any, true)
end

# The events of a marginalized recurrence observed through rows at their
# steps (`_rkppl_marginal_event_rows` and kin, marginalize.jl), as
# `prepare_data` computes them from the raw steps: 1-based, as in Julia.
function _jax_marginal_events(ctx, what, args)
    ctx.host === nothing && ReactiveKernelsJAX.refuse(
        "a marginalized recurrence's events outside `prepare_data`", ReactiveKernelsJAX.location(ctx))
    step, T = args
    s = "np.asarray(" * step.code * ", dtype=np.int64)"
    rank = "(np.argsort(np.argsort(" * s * ", kind=\"stable\"), kind=\"stable\") + 1)"
    row_events = "(" * s * " + " * rank * ")"
    n = "int(" * T.code * ")"
    event_rows = "np.bincount(" * row_events * ", weights=np.arange(1, len(" * s *
        ") + 1), minlength=" * n * " + len(" * s * ") + 1)[1:].astype(np.int64)"
    code = what === :row_events ? row_events :
        what === :event_rows ? event_rows :
        what === :event_steps ? "np.cumsum(" * event_rows * " == 0).astype(np.int64)" :
        "(np.arange(1, " * n * " + 1) + np.searchsorted(np.sort(" * s *
            "), np.arange(1, " * n * " + 1), side=\"right\")).astype(np.int64)"
    return ReactiveKernelsJAX.Operand(code, Vector{Int}, true)
end
for (f, what) in ((:_rkppl_marginal_event_rows, :event_rows),
        (:_rkppl_marginal_event_steps, :event_steps),
        (:_rkppl_marginal_row_events, :row_events), (:_rkppl_marginal_step_ends, :step_ends))
    @eval ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof($f), args::Vector{ReactiveKernelsJAX.Operand}) = _jax_marginal_events(ctx, $(QuoteNode(what)), args)
end

# The positions of a merge of observed data with other values
# (`_rkppl_merged_rows` and kin, merged_observations.jl), as `prepare_data`
# computes them from the raw index and the parts' lengths: 1-based, as in Julia.
function _jax_merged_positions(ctx, what, args)
    ctx.host === nothing && ReactiveKernelsJAX.refuse(
        "a merge's positions outside `prepare_data`", ReactiveKernelsJAX.location(ctx))
    lengths(a) = "np.asarray([" * join(("int(" * x.code * ")" for x in a), ", ") *
        "], dtype=np.int64)"
    what === :identity && return ReactiveKernelsJAX.Operand(
        "np.arange(1, int(np.sum(" * lengths(args) * ")) + 1, dtype=np.int64)", Vector{Int}, true)
    order, key, n = args[1], args[2], lengths(args[3:end])
    o = "(np.asarray(" * order.code * ", dtype=np.int64) - 1)"
    k = "int(" * key.code * ")"
    code = if what === :rows
        "(np.argsort(" * o * ", kind=\"stable\")[int(np.sum(" * n * "[:" * k * " - 1])):" *
            "int(np.sum(" * n * "[:" * k * "]))] + 1).astype(np.int64)"
    else
        part = "np.searchsorted(np.cumsum(" * n * "), " * o * " + 1, side=\"left\")"
        rest = "(((" * k * " >> " * part * ") & 1) == 0)"
        rows = "(np.nonzero(" * rest * ")[0] + 1).astype(np.int64)"
        what === :rest_rows ? rows : begin
            c = "(" * o * "[" * rest * "] + 1)"
            observed = "((" * k * " >> np.arange(len(" * n * "))) & 1)"
            starts = "(np.cumsum(" * n * ") - " * n * ")"
            "(" * c * " - np.sum(np.clip(" * c * "[:, None] - 1 - " * starts *
                "[None, :], 0, " * n * "[None, :]) * " * observed *
                "[None, :], axis=1)).astype(np.int64)"
        end
    end
    return ReactiveKernelsJAX.Operand(code, Vector{Int}, true)
end
for (f, what) in ((:_rkppl_merged_identity, :identity), (:_rkppl_merged_rows, :rows),
        (:_rkppl_merged_rest_rows, :rest_rows), (:_rkppl_merged_rest_parts, :rest_parts))
    @eval ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof($f), args::Vector{ReactiveKernelsJAX.Operand}) =
            _jax_merged_positions(ctx, $(QuoteNode(what)), args)
end

# --- translations of RKPPL's own functions ---------------------------------------

# A law constructed in a cell (`y[g] ~ MvNormal(mu, Sigma)` lowers to
# `sampling_logdensity(LogDensity(f, args...), y[g])`): a value whose only use
# is its log density, `f(y[g], args...)`, translated where it is read.
struct _JaxLogDensity
    f::Any
    args::Vector{ReactiveKernelsJAX.Operand}
end
ReactiveKernelsJAX.translate_positional(ctx::ReactiveKernelsJAX.Context, ::Type{LogDensity},
        args::Vector{ReactiveKernelsJAX.Operand}) =
    ReactiveKernelsJAX.Operand("None", _JaxLogDensity(ReactiveKernelsJAX.function_of(args[1]),
                                                  args[2:end]), true)
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(sampling_logdensity), args::Vector{ReactiveKernelsJAX.Operand})
    d = args[1].T
    d isa _JaxLogDensity && length(args) == 2 ||
        return ReactiveKernelsJAX.source_call(ctx, sampling_logdensity, args)
    ReactiveKernelsJAX.call(ctx, d.f, ReactiveKernelsJAX.Operand[args[2]; d.args])
end

# A preconstructed observation carries the same law marker as a cell law.
# Its Julia wrapper only reverses the arguments; that marker is not a Julia
# type that the ordinary lowered-code fallback can infer through.
ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_preconstructed_logdensity), args::Vector{ReactiveKernelsJAX.Operand}) =
    ReactiveKernelsJAX.call(ctx, sampling_logdensity, reverse(args))

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_mvnormal_observation), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing || ReactiveKernelsJAX.refuse(
        "`_ppl_mvnormal_observation` in host code", ReactiveKernelsJAX.location(ctx))
    length(args) == 2 && all(a -> ReactiveKernelsJAX.is_array(a.T), args) ||
        return ReactiveKernelsJAX.source_call(ctx, _ppl_mvnormal_observation, args)
    mu, S = args
    k = ReactiveKernelsJAX.call(ctx, length, [mu])
    F = ReactiveKernelsJAX.call(ctx, _covariance_cholesky, [S, k])
    ReactiveKernelsJAX.Operand("None", _JaxLogDensity(_ppl_mvnormal_cholesky_logdensity, [mu, F]), true)
end
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_mvnormal_cholesky_observation), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing || ReactiveKernelsJAX.refuse(
        "`_ppl_mvnormal_cholesky_observation` in host code", ReactiveKernelsJAX.location(ctx))
    length(args) == 2 && all(a -> ReactiveKernelsJAX.is_array(a.T), args) ||
        return ReactiveKernelsJAX.source_call(ctx, _ppl_mvnormal_cholesky_observation, args)
    mu, F = args
    k = ReactiveKernelsJAX.call(ctx, length, [mu])
    ReactiveKernelsJAX.call(ctx, _cholesky_factor_logdet, [F, k])
    ReactiveKernelsJAX.Operand("None", _JaxLogDensity(_ppl_mvnormal_cholesky_logdensity, [mu, F]), true)
end
# The module factors the matrix where it checks it, in the constructor above.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::Union{typeof(_ppl_factored_covariance),typeof(_ppl_factored_cholesky)},
        args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing || ReactiveKernelsJAX.refuse(
        "`", nameof(f), "` in host code", ReactiveKernelsJAX.location(ctx))
    only(args)
end
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::Union{typeof(_ppl_broadcast_shape_and_width),
                 typeof(_ppl_shared_shape_and_width),
                 typeof(_ppl_broadcast_present_info),
                 typeof(_ppl_factor_mvnormal_shared),
                 typeof(_ppl_factor_mvnormal_cholesky_shared),
                 typeof(_ppl_factor_mvnormal_broadcast_cov),
                 typeof(_ppl_factor_mvnormal_cholesky_broadcast_cov),
                 typeof(_ppl_prepare_mvnormal_broadcast_cov),
                 typeof(_ppl_prepare_mvnormal_cholesky_broadcast_cov)},
        args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing || ReactiveKernelsJAX.refuse(
        "`", nameof(f), "` in host code", ReactiveKernelsJAX.location(ctx))
    ReactiveKernelsJAX.Operand("None", Nothing, true)
end
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::Union{typeof(_ppl_prepare_mvnormal_shared),
                 typeof(_ppl_prepare_mvnormal_cholesky_shared)},
        args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing || ReactiveKernelsJAX.refuse(
        "`", nameof(f), "` in host code", ReactiveKernelsJAX.location(ctx))
    args[3]
end

# These helpers allocate in their inputs' dtype, so a float32 module
# (`float_type = Float32`) stays float32 where 64-bit mode is on.
#
# A multivariate normal log density through the lower Cholesky factor, with
# a validity flag the caller checks at run time, as native execution checks
# the covariance. `n` is the count of entries a padded (ragged) vector holds,
# or `None`: the padding then reads as an identity block with zero residual,
# which adds nothing to the density. A matrix that differs in size between
# plate cells, such as one computed from per-cell data matrices, is packed:
# `S` is its entries in column-major order and `shape` its two sizes, which
# the caller checked. It is read as the leading block of a k-by-k matrix.
const _JAX_MVNORMAL = """
def _rkppl_mvnormal_logpdf(x, mu, S, n, factor, shape=None):
    d = x - mu
    k = d.shape[0]
    if shape is not None:
        i = jnp.arange(k)[:, None]
        j = jnp.arange(k)[None, :]
        valid = (i < shape[0]) & (j < shape[1])
        S = (jnp.where(valid, S[jnp.where(valid, i + shape[0] * j, 0)], 0) if S.shape[0]
             else jnp.zeros((k, k), dtype=S.dtype))
    if n is not None:
        m = jnp.arange(k) < n
        d = jnp.where(m, d, 0.0)
        S = jnp.where(m[:, None] & m[None, :], S, jnp.eye(k, dtype=S.dtype))
    else:
        n = k
    L = jnp.tril(S) if factor else jnp.linalg.cholesky(S)
    diag = jnp.diagonal(L)
    ok = jnp.all(jnp.isfinite(L)) & jnp.all(diag > 0)
    safe = jnp.where(ok, L, jnp.eye(k, dtype=L.dtype))
    z = jax.scipy.linalg.solve_triangular(safe, d, lower=True)
    value = (-0.5 * jnp.dot(z, z) - jnp.sum(jnp.log(jnp.diagonal(safe)))
             - 0.5 * n * jnp.log(2 * jnp.pi))
    return value, ok
"""
# A matrix that does not factor fails the check as the native law throws:
# a `FactorizationFailure`, which a density function `jax_source` emits as
# rejecting answers with `-inf` (`FactorizationFailure`, `mv_slices.jl`).
function _jax_mvnormal(ctx::ReactiveKernelsJAX.Context, args, factor::Bool, what)
    if length(args) == 4 && args[4].T === Nothing
        args = args[1:3]
    end
    length(args) == 3 && all(a -> ReactiveKernelsJAX.is_array(a.T), args) ||
        return nothing
    x, mu, S = args
    ctx.host === nothing || ReactiveKernelsJAX.refuse("`", what, "` in host code",
                                                        ReactiveKernelsJAX.location(ctx))
    ReactiveKernelsJAX.helper!(ctx, "_rkppl_mvnormal_logpdf", _JAX_MVNORMAL)
    shape = ""
    if ReactiveKernelsJAX.is_packed_matrix(S)
        # Its sizes are checked here, as `_check_observed_mvnormal` checks them
        # natively; the helper reads its entries.
        k = ReactiveKernelsJAX.atom(ReactiveKernelsJAX.call(ctx, length, [x]).code)
        rows, cols = ReactiveKernelsJAX.length_pair(S.extent)
        ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check,
            [ReactiveKernelsJAX.Operand("((" * rows * " == " * k * ") & (" * cols * " == " * k * "))", Bool),
             ReactiveKernelsJAX.Operand(repr("DimensionMismatch: " * what *
                                         " observes a vector whose length differs from " *
                                         "the sizes of its " * (factor ? "factor" : "covariance")),
                                    DimensionMismatch)])
        shape = ", " * ReactiveKernelsJAX.atom(S.extent)
        S = ReactiveKernelsJAX.Operand(ReactiveKernelsJAX.row_array(ctx, ReactiveKernelsJAX.packed_vector(S)).code, S.T)
    end
    n = something(findfirst(!isempty, (x.extent, mu.extent, S.extent)), 0)
    count = n == 0 ? "None" : (x.extent, mu.extent, S.extent)[n]
    pair = ReactiveKernelsJAX.bind!(ctx, :mvnormal, ReactiveKernelsJAX.Operand(
        "_rkppl_mvnormal_logpdf(" * x.code * ", " * mu.code * ", " * S.code * ", " * count *
        ", " * (factor ? "True" : "False") * shape * ")", Tuple{Float64,Bool}))
    ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check,
        [ReactiveKernelsJAX.Operand(pair.code * "[1]", Bool),
         ReactiveKernelsJAX.Operand(repr(what * ": the " * (factor ? "factor" : "covariance") *
                                     " is not positive definite"), FactorizationFailure)])
    ReactiveKernelsJAX.Operand(pair.code * "[0]", Float64)
end
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_mvnormal_logdensity), args::Vector{ReactiveKernelsJAX.Operand})
    v = _jax_mvnormal(ctx, args, false, "MvNormal")
    v === nothing ? ReactiveKernelsJAX.source_call(ctx, _ppl_mvnormal_logdensity, args) : v
end
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_mvnormal_cholesky_logdensity), args::Vector{ReactiveKernelsJAX.Operand})
    v = _jax_mvnormal(ctx, args, true, "MvNormalCholesky")
    v === nothing ?
        ReactiveKernelsJAX.source_call(ctx, _ppl_mvnormal_cholesky_logdensity, args) : v
end

const _JAX_MVNORMAL_BROADCAST_SUM = """
def _rkppl_mvnormal_broadcast_sum(obs, mu, cov, present, lengths, factor):
    obs = jnp.asarray(obs)
    mu = jnp.asarray(mu)
    cov = jnp.asarray(cov)
    k = obs.shape[-1]
    b_obs, b_mu, b_cov = obs.shape[:-1], mu.shape[:-1], cov.shape[:-2]
    bs = [b_obs, b_mu, b_cov]
    if present is not None:
        present = jnp.asarray(present, dtype=bool)
        bs.append(present.shape)
    if lengths is not None:
        lengths = jnp.asarray(lengths)
        bs.append(lengths.shape)
    R = max((len(b) for b in bs), default=0)
    pad = lambda b: b + (1,) * (R - len(b))
    bshape = jnp.broadcast_shapes(*(pad(b) for b in bs))
    n = int(np.prod(bshape)) if bshape else 1
    if n == 0:
        return jnp.asarray(0.0, dtype=jnp.result_type(obs, mu, cov, 0.0)), jnp.asarray(True)
    obs_b = jnp.broadcast_to(obs.reshape(pad(b_obs) + (k,)), bshape + (k,)).reshape((n, k))
    mu_b = jnp.broadcast_to(mu.reshape(pad(b_mu) + (k,)), bshape + (k,)).reshape((n, k))
    cov_b = jnp.broadcast_to(cov.reshape(pad(b_cov) + (k, k)), bshape + (k, k)).reshape((n, k, k))
    if lengths is not None:
        len_b = jnp.broadcast_to(lengths.reshape(pad(lengths.shape)), bshape).reshape((n,))
        vals, oks = jax.vmap(lambda x, m, s, l: _rkppl_mvnormal_logpdf(x, m, s, l, factor))(obs_b, mu_b, cov_b, len_b)
    else:
        vals, oks = jax.vmap(lambda x, m, s: _rkppl_mvnormal_logpdf(x, m, s, None, factor))(obs_b, mu_b, cov_b)
    if present is not None:
        pres_b = jnp.broadcast_to(present.reshape(pad(present.shape)), bshape).reshape((n,))
        vals = jnp.where(pres_b, vals, 0.0)
        oks = jnp.where(pres_b, oks, True)
    return jnp.sum(vals), jnp.all(oks)
"""
function _jax_mvnormal_broadcast_sum(ctx::ReactiveKernelsJAX.Context, args, factor::Bool, what)
    length(args) in (4, 5) || return nothing
    obs, mu, cov = args[1], args[2], args[3]
    pres = length(args) == 5 ? args[5] : nothing
    all(a -> ReactiveKernelsJAX.is_array(ReactiveKernelsJAX.unwrapped_type(a.T)),
        pres === nothing ? (obs, mu, cov) : (obs, mu, cov, pres)) || return nothing
    pres === nothing || isempty(pres.extent) || return nothing
    ctx.host === nothing || ReactiveKernelsJAX.refuse("`", what, "` in host code",
                                                        ReactiveKernelsJAX.location(ctx))
    ReactiveKernelsJAX.helper!(ctx, "_rkppl_mvnormal_logpdf", _JAX_MVNORMAL)
    ReactiveKernelsJAX.helper!(ctx, "_rkppl_mvnormal_broadcast_sum", _JAX_MVNORMAL_BROADCAST_SUM)
    pres_code = pres === nothing ? "None" : pres.code
    n_idx = something(findfirst(!isempty, (obs.extent, mu.extent, cov.extent)), 0)
    len_code = n_idx == 0 ? "None" : (obs.extent, mu.extent, cov.extent)[n_idx]
    pair = ReactiveKernelsJAX.bind!(ctx, :mvnormal_sum, ReactiveKernelsJAX.Operand(
        "_rkppl_mvnormal_broadcast_sum(" * obs.code * ", " * mu.code * ", " * cov.code *
        ", " * pres_code * ", " * len_code * ", " * (factor ? "True" : "False") * ")",
        Tuple{Float64,Bool}))
    ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check,
        [ReactiveKernelsJAX.Operand(pair.code * "[1]", Bool),
         ReactiveKernelsJAX.Operand(repr(what * ": the " * (factor ? "factor" : "covariance") *
                                     " is not positive definite"), FactorizationFailure)])
    ReactiveKernelsJAX.Operand(pair.code * "[0]", Float64)
end
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_mvnormal_broadcast_sum), args::Vector{ReactiveKernelsJAX.Operand})
    v = _jax_mvnormal_broadcast_sum(ctx, args, false, "MvNormal")
    v === nothing ? ReactiveKernelsJAX.source_call(ctx, _ppl_mvnormal_broadcast_sum, args) : v
end
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_mvnormal_cholesky_broadcast_sum), args::Vector{ReactiveKernelsJAX.Operand})
    v = _jax_mvnormal_broadcast_sum(ctx, args, true, "MvNormalCholesky")
    v === nothing ?
        ReactiveKernelsJAX.source_call(ctx, _ppl_mvnormal_cholesky_broadcast_sum, args) : v
end

const _JAX_MVN_CHOLESKY_INV = """
def _rkppl_mvn_cholesky_inv(L):
    L = jnp.asarray(L)
    return jax.scipy.linalg.solve_triangular(L, jnp.eye(L.shape[0], dtype=L.dtype), lower=True)
"""
const _JAX_MVN_MATRIX_POINTWISE = """
def _rkppl_mvn_matrix_pointwise(Y, M, G, logdet):
    Y = jnp.asarray(Y)
    M = jnp.asarray(M)
    G = jnp.asarray(G)
    Z = (Y - M) @ G.T
    return (-0.5 * Y.shape[1] * jnp.log(2.0 * jnp.pi) - logdet) - 0.5 * jnp.sum(Z * Z, axis=1)
"""
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::Union{typeof(_ppl_mvn_cholesky_inv_row),typeof(_ppl_mvn_cholesky_inv_col),
                 typeof(_ppl_mvn_cholesky_inv_scalar),typeof(_ppl_mvn_cholesky_inv_unit)},
        args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing || ReactiveKernelsJAX.refuse("`", nameof(f), "` in host code",
                                                        ReactiveKernelsJAX.location(ctx))
    ReactiveKernelsJAX.helper!(ctx, "_rkppl_mvn_cholesky_inv", _JAX_MVN_CHOLESKY_INV)
    L_code = if f === _ppl_mvn_cholesky_inv_unit
        "jnp.asarray(" * args[1].code * ")"
    elseif f === _ppl_mvn_cholesky_inv_scalar
        "jnp.asarray(" * args[1].code * ") * jnp.asarray(" * args[2].code * ")"
    elseif f === _ppl_mvn_cholesky_inv_col
        "jnp.asarray(" * args[2].code * ") * jnp.asarray(" * args[1].code * ")[None, :]"
    else
        "jnp.asarray(" * args[1].code * ")[:, None] * jnp.asarray(" * args[2].code * ")"
    end
    return ReactiveKernelsJAX.Operand("_rkppl_mvn_cholesky_inv(" * L_code * ")", Matrix{Float64})
end
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::Union{typeof(_ppl_mvn_cholesky_logdet_vec),typeof(_ppl_mvn_cholesky_logdet_scalar),
                 typeof(_ppl_mvn_cholesky_logdet_unit)},
        args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing || ReactiveKernelsJAX.refuse("`", nameof(f), "` in host code",
                                                        ReactiveKernelsJAX.location(ctx))
    code = if f === _ppl_mvn_cholesky_logdet_unit
        "jnp.sum(jnp.log(jnp.diag(jnp.asarray(" * args[1].code * "))))"
    else
        "jnp.sum(jnp.log(jnp.asarray(" * args[1].code * ") * jnp.diag(jnp.asarray(" * args[2].code * "))))"
    end
    return ReactiveKernelsJAX.Operand(code, Float64)
end
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::Union{typeof(_ppl_mvn_matrix_pointwise),typeof(_ppl_mvn_matrix_sum)},
        args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing || ReactiveKernelsJAX.refuse("`", nameof(f), "` in host code",
                                                        ReactiveKernelsJAX.location(ctx))
    ReactiveKernelsJAX.helper!(ctx, "_rkppl_mvn_matrix_pointwise", _JAX_MVN_MATRIX_POINTWISE)
    pw = "_rkppl_mvn_matrix_pointwise(" * args[1].code * ", " * args[2].code * ", " *
         args[3].code * ", " * args[4].code * ")"
    return f === _ppl_mvn_matrix_sum ?
        ReactiveKernelsJAX.Operand("jnp.sum(" * pw * ")", Float64) :
        ReactiveKernelsJAX.Operand(pw, Vector{Float64})
end

ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::Union{typeof(_bound_value),typeof(_bound_array_value)},
        args::Vector{ReactiveKernelsJAX.Operand}) = only(args)

# An undotted constructor's argument, or the value an undotted univariate
# factor scores, is a number (`_one_distribution_argument`). The emitter reads
# the value's type, so an array is refused here, by the message lowering wrote
# for the statement.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_one_distribution_argument), args::Vector{ReactiveKernelsJAX.Operand})
    value = first(args)
    value.T isa Type && value.T <: Number && return value
    refusal = length(args) == 2 ? ReactiveKernelsJAX.known_symbols(args[2]) : nothing
    refusal !== nothing && refusal.value isa Symbol && throw(ContractValidationError(
        string(refusal.value, " (it is a `", value.T, "`)")))
    throw(ContractValidationError(
        "an undotted distribution constructor is one distribution for every " *
        "element, and its arguments are numbers; this one is a `$(value.T)`. " *
        "Broadcast the constructor (`D.(args...)`) to read it per element"))
end

ReactiveKernelsJAX.elementwise(::typeof(PPLGeneratedModels._ppl_logistic)) = "jax.nn.sigmoid"
ReactiveKernelsJAX.elementwise(::typeof(PPLGeneratedModels._ppl_normcdf)) = "jsp.ndtr"

# Row remainders are sums of log(sech(u)). Exponentiate only when building
# factor entries, keeping the prior and Jacobian in log space even when a
# representable coordinate's factor diagonal underflows. The triangular
# coordinates come from the shape; one cumulative sum handles every row.
function _jax_lkj_rows(ctx)
    RK = ReactiveKernels
    logcosh = ReactiveKernelsJAX.helper!(ctx, "_rk_logcosh", ReactiveKernelsJAX.PRELUDE["_rk_logcosh"])
    scatter = ctx.host === nothing ? "grid = grid.at[row, col].set(u)" : "grid[row, col] = u"
    ReactiveKernelsJAX.helper!(ctx, "_ppl_lkj_rows", """
def _ppl_lkj_rows(u, K):
    row, col = np.tril_indices(K, -1)
    grid = jnp.zeros((K, K - 1), dtype=u.dtype)
    $scatter
    remainders = jnp.cumsum(jnp.concatenate([jnp.zeros((K, 1), dtype=u.dtype),
                                             -$logcosh(grid)], axis=1), axis=1)
    return remainders[:, -1], jnp.pad(jnp.exp(remainders[:, :-1]) * jnp.tanh(grid), ((0, 0), (0, 1)))
""")
end

# A compact vector determines the matrix shape even when the caller passes
# K as a traced integer. Check the caller's K through RK so conditional calls
# keep their guards. Unlike a model, this call needs both row results at once.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::typeof(lkj_chol_constrain), args::Vector{ReactiveKernelsJAX.Operand})
    RK = ReactiveKernels
    length(args) == 2 && isempty(args[1].extent) &&
        args[1].T isa Type && args[1].T <: AbstractVector{<:Real} && args[2].T === Int ||
        return ReactiveKernelsJAX.source_call(ctx, f, args)
    u, K = args
    u = ReactiveKernelsJAX.bind!(ctx, :partials, u)
    n = ReactiveKernelsJAX.call(ctx, length, [u])
    dim = ReactiveKernelsJAX.helper!(ctx, "_ppl_lkj_dim", """
def _ppl_lkj_dim(n):
    from math import isqrt
    return (1 + isqrt(1 + 8 * n)) // 2
""")
    width = ReactiveKernelsJAX.bind!(ctx, :width, ReactiveKernelsJAX.Operand(dim * "(" * n.code * ")", Int, true))
    k = width.code
    valid = ReactiveKernelsJAX.Operand("((" * k * " == " * ReactiveKernelsJAX.atom(K.code) * ") & (" *
        k * " * (" * k * " - 1) // 2 == " * n.code * "))", Bool, K.static)
    msg = ReactiveKernelsJAX.Operand(repr("LKJ margin count must be positive and match the packed length"),
                    ContractValidationError)
    ReactiveKernelsJAX.call(ctx, RK._runtime_check, [valid, msg])
    rows = _jax_lkj_rows(ctx)
    dtype = ReactiveKernelsJAX.dtype(Float64)
    factor = ReactiveKernelsJAX.helper!(ctx, "_ppl_lkj_chol_constrain", """
def _ppl_lkj_chol_constrain(u, K):
    # An untaken branch may be traced with a non-triangular input. Only
    # scatter complete rows. The length check guards every active call.
    u = jnp.asarray(u, dtype=$dtype)[:K * (K - 1) // 2]
    diagonal, lower = $rows(u, K)
    return lower + jnp.diag(jnp.exp(diagonal))
""")
    ReactiveKernelsJAX.Operand(factor * "(" * u.code * ", " * k * ")", Matrix{Float64})
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::Union{typeof(_ppl_lkj_lower),typeof(_ppl_lkj_upper),typeof(_ppl_lkj_logdiagonal)},
        args::Vector{ReactiveKernelsJAX.Operand})
    K = args[end - 1]
    (ctx.host !== nothing || !K.static) &&
        return ReactiveKernelsJAX.source_call(ctx, f, args)
    rows = _jax_lkj_rows(ctx)
    if f === _ppl_lkj_logdiagonal
        expr = rows * "(" * args[1].code * ", " * K.code * ")[0]"
        return ReactiveKernelsJAX.Operand(expr, Vector{Float64})
    end
    name = string(nameof(f))
    body = "def " * name * "(z, diagonal, K, P):\n" *
           "    lower = " * rows * "(z, K)[1] + jnp.diag(jnp.exp(jnp.asarray(diagonal)).at[0].set(1.0))\n" *
           "    return " * (f === _ppl_lkj_upper ? "lower.T" : "lower")
    helper = ReactiveKernelsJAX.helper!(ctx, name, body)
    ReactiveKernelsJAX.Operand(helper * "(" * ReactiveKernelsJAX.arguments(args) * ")", Matrix{Float64})
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::typeof(_ppl_lkj_weights), args::Vector{ReactiveKernelsJAX.Operand})
    (ctx.host !== nothing || !all(a -> ReactiveKernelsJAX.is_known(ctx, a), args)) &&
        return ReactiveKernelsJAX.source_call(ctx, f, args)
    # A submodel can build the weights inside log_density. Both dimensions
    # are available to Python here, so run the authored recipe on the host
    # while tracing instead of recording its triangular loops on the device.
    weights = ReactiveKernelsJAX.host_call(ctx, f, args)
    ReactiveKernelsJAX.Operand("jnp.asarray(" * weights.code * ")", weights.T)
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::typeof(_ppl_lkj_logjac), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host !== nothing && return ReactiveKernelsJAX.source_call(ctx, f, args)
    u, weights = (ReactiveKernelsJAX.atom(v.code) for v in args)
    lc = ReactiveKernelsJAX.helper!(ctx, "_rk_logcosh", ReactiveKernelsJAX.PRELUDE["_rk_logcosh"])
    ReactiveKernelsJAX.Operand("jnp.sum(-2 * " * weights * " * " * lc * "(" * u * "))", Float64)
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::typeof(_ppl_lkj_logdiagonal_logprior), args::Vector{ReactiveKernelsJAX.Operand})
    diagonal, K, eta = args
    (ctx.host !== nothing || !K.static) &&
        return ReactiveKernelsJAX.source_call(ctx, f, args)
    terms = "(" * K.code * " - jnp.arange(2, " * K.code * " + 1) + 2 * " *
            ReactiveKernelsJAX.atom(eta.code) * " - 2) * " *
            ReactiveKernelsJAX.atom(diagonal.code) * "[1:" * K.code * "]"
    ReactiveKernelsJAX.Operand("jnp.sum(" * terms * ")", Float64)
end

ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_range_values), args::Vector{ReactiveKernelsJAX.Operand}) =
    ReactiveKernelsJAX.is_array(args[1].T) ?
    ReactiveKernelsJAX.index_values(ctx, args[1], args[2:end]) : args[1]

# The labels of a level axis (`_ppl_levels`, `_ppl_unique`, `_ppl_values`;
# `preprocessing.jl`), as host NumPy over a plain column: a `jax_source`
# module's `prepare_data` computes them from the column it is given, and a
# categorical pool's own order does not reach a JAX module. `_rk_levels` is
# `DataAPI.levels` of a plain vector: the distinct values in sorted order,
# missing (`None`) left out.
const _JAX_LEVELS = """
def _rk_levels(x):
    arr = np.asarray(x)
    values = sorted(set(v for v in arr.tolist() if v is not None))
    return np.array(values, dtype=object if arr.dtype == object else arr.dtype)
"""
const _JAX_UNIQUE = """
def _rk_unique(x):
    arr = np.asarray(x)
    return np.array(list(dict.fromkeys(arr.tolist())),
                    dtype=object if arr.dtype == object else arr.dtype)
"""
for (f, helper, code) in ((_ppl_levels, "_rk_levels", _JAX_LEVELS),
                          (_ppl_unique, "_rk_unique", _JAX_UNIQUE))
    @eval function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
            ::typeof($f), args::Vector{ReactiveKernelsJAX.Operand})
        name = ReactiveKernelsJAX.helper!(ctx, $helper, $code)
        ReactiveKernelsJAX.Operand(name * "(" * ReactiveKernelsJAX.arguments(args) * ")",
                               only(args).T, only(args).static)
    end
end
ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_values), args::Vector{ReactiveKernelsJAX.Operand}) =
    ReactiveKernelsJAX.Operand("np.array(" * only(args).code * ")", only(args).T,
                           only(args).static)

# `_ppl_rows(x, n)`: a number filled over `n` rows, or a vector broadcast
# against them, as Julia's `ones(n) .* x` (a vector of the rows' length is
# itself; a mismatched one fails the broadcast while JAX traces).
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_rows), args::Vector{ReactiveKernelsJAX.Operand})
    x, n = args
    # The module's float type (`float_type`): float64 unless it is float32.
    dtype = ReactiveKernelsJAX.dtype(Float64)
    ones = ReactiveKernelsJAX.float_type() === Float64 ? "" : ", dtype=" * dtype
    code = ReactiveKernelsJAX.is_array(x.T) ?
        "jnp.ones(" * n.code * ones * ") * " * ReactiveKernelsJAX.atom(x.code) :
        "jnp.full((" * n.code * ",), " * x.code * ", dtype=" * dtype * ")"
    ReactiveKernelsJAX.Operand(code, Vector{Float64}, false, x.extent)
end

# A cell scan's step count (`_ppl_cell_scan_nsteps`): the steps after its `m`
# seeds, none when the bound is below them. Its bound is an integer by type.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_scan_nsteps), args::Vector{ReactiveKernelsJAX.Operand})
    T, m = args
    T.T isa Type && T.T <: Integer || ReactiveKernelsJAX.refuse(
        "a cell scan's upper bound of type `", T.T, "` has no JAX translation",
        ReactiveKernelsJAX.location(ctx))
    steps = ReactiveKernelsJAX.infix("-", [T.code, m.code])
    ReactiveKernelsJAX.Operand((ctx.host === nothing ? "jnp.maximum(" : "max(") * steps * ", 0)",
                           Int, T.static && m.static)
end

# A cell's position in the plate's domain (`_ppl_cell_scan_position`): in a
# unit range, the index's offset from its first entry, plus one.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_scan_position), args::Vector{ReactiveKernelsJAX.Operand})
    r, i = args
    r.T isa Type && r.T <: AbstractUnitRange || ReactiveKernelsJAX.refuse(
        "a cell position in a domain of type `", r.T, "` has no JAX translation",
        ReactiveKernelsJAX.location(ctx))
    first_entry = ReactiveKernelsJAX.atom(r.code) * "[0]"
    ReactiveKernelsJAX.Operand(ReactiveKernelsJAX.infix("+",
        [ReactiveKernelsJAX.infix("-", [i.code, first_entry]), "1"]), Int, false)
end

# The bound of a cell's observed `@scan`: the cell's series must hold one
# entry per scan index, checked when the module runs (a `DimensionMismatch`
# natively, a raising runtime check here); the bound itself is `hi`.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_observed_scan_cell_bound), args::Vector{ReactiveKernelsJAX.Operand})
    name, _, value, hi = args
    value.T isa Type && value.T <: _Absent && return hi
    n = ReactiveKernelsJAX.call(ctx, length, [value])
    same = ReactiveKernelsJAX.call(ctx, ==, [n, hi])
    message = ReactiveKernelsJAX.Operand(repr("observed `@scan` array " * strip(name.code, ['"', '\'']) *
        " has a different number of entries than the scan writes"), DimensionMismatch)
    ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check, [same, message])
    hi
end
# Where that scan ends: at the checked bound.
ReactiveKernelsJAX.translate_call(::ReactiveKernelsJAX.Context,
    ::typeof(_observed_scan_cell_end), args::Vector{ReactiveKernelsJAX.Operand}) = last(args)

# A dotted seed or step of a cell's observed `@scan` (`_observed_scan_margins`).
# An entry that is a number, under a law whose arguments are numbers, has one
# density: the closure's body in line, the stated scalar density an undotted
# statement translates to. An entry holding one value per margin has no JAX
# translation yet.
function ReactiveKernelsJAX.translate_lambda_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_observed_scan_margins), positional)
    length(positional) >= 3 && Meta.isexpr(positional[1], :->) || return nothing
    lambda, what = positional[1], positional[2]
    params = lambda.args[1]
    names = Symbol[p for p in (Meta.isexpr(params, :tuple) ? params.args : Any[params])]
    values = ReactiveKernelsJAX.Operand[ReactiveKernelsJAX.expression(ctx, _observed_scan_margin_operand(a))
        for a in positional[3:end]]
    all(v -> v.T isa Type && v.T <: Real, values) || ReactiveKernelsJAX.refuse(
        "@scan: ", what isa QuoteNode ? what.value : what, " observes an entry holding ",
        "one value per margin, which has no JAX translation yet", ReactiveKernelsJAX.location(ctx))
    return ReactiveKernelsJAX.inline_lambda(ctx, names, lambda.args[2], values)
end
# A shared law's argument is `Ref(a)` for the broadcast: `a` itself here.
_observed_scan_margin_operand(a) =
    Meta.isexpr(a, :call, 2) && a.args[1] == GlobalRef(Base, :Ref) ? a.args[2] : a

# A top-level observed `@scan` array (`_observed_scan_values`): the scan reads
# it entry by entry, so its value passes through. With the scan's length, the
# array holds one entry per scan index, or one entry (an absent array's
# stand-in), checked when the module runs as the native check does.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_observed_scan_values), args::Vector{ReactiveKernelsJAX.Operand})
    name, value, len = args
    value.T isa Type && value.T <: _Absent && return value
    n = ReactiveKernelsJAX.call(ctx, length, [value])
    one = ReactiveKernelsJAX.Operand("1", Int, true)
    held = ReactiveKernelsJAX.call(ctx, |, [ReactiveKernelsJAX.call(ctx, ==, [n, len]),
        ReactiveKernelsJAX.call(ctx, ==, [n, one])])
    message = ReactiveKernelsJAX.Operand(repr("observed `@scan` array " * strip(name.code, ['"', '\'']) *
        " has a different number of entries than the scan writes"), DimensionMismatch)
    ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check, [held, message])
    value
end

# The program's check of its packed point (`_ppl_check_packed`): the
# `unconstrained` input holds the binding's packed total, checked when the
# module runs.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_check_packed), args::Vector{ReactiveKernelsJAX.Operand})
    point, total = args
    n = ReactiveKernelsJAX.call(ctx, length, [point])
    same = ReactiveKernelsJAX.call(ctx, ==, [n, total])
    message = ReactiveKernelsJAX.Operand(repr("[layout] packed length ≠ layout total: a " *
        "packed point holds the coordinates of the binding whose layout packed it"),
        ContractValidationError)
    ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check, [same, message])
end

# The broadcast row count of bound columns: their first-axis lengths are
# shapes, known while JAX traces, and compatible (one, or a common length).
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_observation_rows), args::Vector{ReactiveKernelsJAX.Operand})
    rows = [ReactiveKernelsJAX.is_array(a.T) ?
        ReactiveKernelsJAX.atom(a.code) * ".shape[0]" : "1" for a in args]
    ReactiveKernelsJAX.Operand(length(rows) == 1 ? only(rows) : "max(" * join(rows, ", ") * ")",
                           Int, true)
end

# --- dotted cell latents (`cell_latent.jl`) ----------------------------------------
#
# A dotted `@plate` cell latent, `v[i] .~ D.(args…)`, adds data-only values to
# the program: each index's dimensions, the packed offsets and block table,
# and any data-only argument entries in packed order. `prepare_data` computes them in
# host NumPy from the data (snag jax-source-of-a-30375424). The functions read
# a cell's block through the table, padded rows of packed positions, as a
# gather that reductions mask by the row's length.
#
# On the host a vector of dimension tuples is a list of its rows, one tuple of
# integers per index, as host code indexes a vector of numeric tuples; the
# functions take it as the tuple of its columns (`ReactiveKernels._jax_columns`,
# which `prepare_data`'s `_rk_columns_np` builds from the rows). With no
# dimensions (a number at every index) it is a `cells × 0` array. An axes
# tuple is a tuple of `range(1, n + 1)` (`ReactiveKernels._host_axes`).

_jax_cell_dims_rank(ctx, @nospecialize(D), what) =
    D isa Type && D <: Tuple && isconcretetype(D) && all(T -> T === Int, fieldtypes(D)) ?
    fieldcount(D) : ReactiveKernelsJAX.refuse(what, " of dimensions `", D,
        "` has no host translation", ReactiveKernelsJAX.location(ctx))

# sampling_geometry selects code from the constructor and its authored
# argument expressions. These are the same literals used for source replay.
# The singleton endpoints have no runtime state. Their types select the two
# calls in the cell, while its shape and packed coordinates remain inputs.
function ReactiveKernelsJAX.translate_structural_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_joint_endpoints), positional)
    length(positional) == 2 && Meta.isexpr(positional[2], :tuple) || return nothing
    constructor = ReactiveKernelsJAX.resolve(ctx, positional[1])
    arguments = _sampling_read_literal(positional[2], ctx.source_module)
    endpoints = _ppl_cell_joint_endpoints(constructor, arguments)
    all(f -> Base.issingletontype(typeof(f)), endpoints) || return nothing
    return ReactiveKernelsJAX.Operand("(None, None)", typeof(endpoints), true)
end

function ReactiveKernelsJAX.translate_keywords(ctx::ReactiveKernelsJAX.Context,
        f::Union{typeof(_ppl_cell_joint_constrain),typeof(_ppl_cell_joint_logjac)},
        args::Vector{ReactiveKernelsJAX.Operand}, kw)
    endpoints, block, shape, pos = args
    constrain = f === _ppl_cell_joint_constrain
    field = ReactiveKernelsJAX.literal(constrain ? 1 : 2)
    endpoint = ReactiveKernelsJAX.function_of(
        ReactiveKernelsJAX.tuple_element(ctx, endpoints, field))
    value = ReactiveKernelsJAX.call(ctx, endpoint, [block, shape, args[5:end]...], kw)
    return constrain ? ReactiveKernelsJAX.call(ctx, _ppl_cell_joint_checked,
        [value, shape, pos]) : value
end

const _JAX_JOINT_EXTENTS = """
def _rk_cell_extent(n, name, position):
    if (isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer))
            or not 0 <= int(n) <= np.iinfo(np.intp).max):
        raise ValueError(f"cell latent {name}: invalid geometry extent {n} at index {position}")
    return int(n)
"""

# Validate each authored extent while binding, before padding or converting
# the rows. A joint law declares its packed size separately from its shape.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        f::Union{typeof(_ppl_cell_joint_shapes),typeof(_ppl_cell_joint_offsets)},
        args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing && return ReactiveKernelsJAX.source_call(ctx, f, args)
    name, cells = args
    extent = ReactiveKernelsJAX.helper!(ctx, "_rk_cell_extent", _JAX_JOINT_EXTENTS)
    rows = " for k, row in enumerate(" * cells.code * ", 1)"
    if f === _ppl_cell_joint_offsets
        sizes = "[" * extent * "(row, " * name.code * ", k)" * rows * "]"
        code = "np.cumsum([0] + " * sizes * ", dtype=np.int64)"
        return ReactiveKernelsJAX.bind!(ctx, :offsets, ReactiveKernelsJAX.Operand(code, Vector{Int}, true))
    end
    D = ReactiveKernelsJAX.element_type(cells.T)
    D isa DataType && D <: Tuple && isconcretetype(D) ||
        return ReactiveKernelsJAX.source_call(ctx, f, args)
    rank = fieldcount(D)
    code = "[tuple(" * extent * "(n, " * name.code * ", k) for n in row)" * rows * "]"
    return ReactiveKernelsJAX.bind!(ctx, :shapes,
        ReactiveKernelsJAX.Operand(code, Vector{NTuple{rank,Int}}, true))
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_joint_checked), args::Vector{ReactiveKernelsJAX.Operand})
    value, shape, _ = args
    rank = _jax_cell_dims_rank(ctx, shape.T, "a joint cell latent")
    rank_matches = rank == 0 ? ReactiveKernelsJAX.is_scalar(value.T) :
        ReactiveKernelsJAX.is_array(value.T) && ndims(value.T) == rank
    matches = ReactiveKernelsJAX.literal(rank_matches)
    if rank_matches
        for axis in 1:rank
            d = ReactiveKernelsJAX.literal(axis)
            actual = ReactiveKernelsJAX.call(ctx, size, [value, d])
            expected = ReactiveKernelsJAX.tuple_element(ctx, shape, d)
            same = ReactiveKernelsJAX.call(ctx, ==, [actual, expected])
            matches = ReactiveKernelsJAX.call(ctx, &, [matches, same])
        end
    end
    message = ReactiveKernelsJAX.Operand(repr("cell latent geometry constrained a value to the wrong shape"), ArgumentError)
    ReactiveKernelsJAX.call(ctx, ReactiveKernels._runtime_check, [matches, message])
    return value
end

# One index's dimensions, `map(length, axes)`.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_latent_dims), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing &&
        return ReactiveKernelsJAX.source_call(ctx, _ppl_cell_latent_dims, args)
    a = only(args)
    a.T isa Type && a.T <: Tuple && isconcretetype(a.T) || ReactiveKernelsJAX.refuse(
        "the dimensions of axes `", a.T, "` have no host translation",
        ReactiveKernelsJAX.location(ctx))
    ReactiveKernelsJAX.Operand("tuple(len(a) for a in " * a.code * ")",
                           NTuple{fieldcount(a.T),Int}, true)
end

# Every index's dimensions, as rows.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_latent_shapes), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing &&
        return ReactiveKernelsJAX.source_call(ctx, _ppl_cell_latent_shapes, args)
    cells = args[2]
    # Different ranks at different indices (warned about natively) have no
    # common columns.
    N = _jax_cell_dims_rank(ctx, ReactiveKernelsJAX.element_type(cells.T),
                            "a cell latent whose indices hold arrays")
    code = N == 0 ? "np.zeros((len(" * cells.code * "), 0), dtype=np.int64)" :
        "[tuple(int(n) for n in d) for d in " * cells.code * "]"
    ReactiveKernelsJAX.bind!(ctx, :dims, ReactiveKernelsJAX.Operand(code, Vector{NTuple{N,Int}}, true))
end

# `[0; cumsum(prod.(dims))]`.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_latent_offsets), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing &&
        return ReactiveKernelsJAX.source_call(ctx, _ppl_cell_latent_offsets, args)
    dims = only(args)
    N = _jax_cell_dims_rank(ctx, ReactiveKernelsJAX.element_type(dims.T), "the offsets of cells")
    code = N == 0 ? "np.arange(len(" * dims.code * ") + 1, dtype=np.int64)" :
        "np.concatenate([np.zeros(1, dtype=np.int64), np.cumsum(np.asarray(" *
        "[int(np.prod(d, dtype=np.int64)) for d in " * dims.code * "], dtype=np.int64))])"
    ReactiveKernelsJAX.bind!(ctx, :offsets, ReactiveKernelsJAX.Operand(code, Vector{Int}, true))
end

# The block table: each index's packed positions, a ragged integer column the
# functions take padded.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_blocks), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing &&
        return ReactiveKernelsJAX.source_call(ctx, _ppl_cell_blocks, args)
    o = ReactiveKernelsJAX.bind!(ctx, :offsets, only(args)).code
    code = "[np.arange(" * o * "[k] + 1, " * o * "[k + 1] + 1, dtype=np.int64) " *
        "for k in range(len(" * o * ") - 1)]"
    ReactiveKernelsJAX.bind!(ctx, :blocks, ReactiveKernelsJAX.Operand(code, Vector{UnitRange{Int}}, true))
end

# The axes of an earlier array latent of the cell at its position.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_latent_axes), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing &&
        return ReactiveKernelsJAX.source_call(ctx, _ppl_cell_latent_axes, args)
    dims, pos = args
    N = _jax_cell_dims_rank(ctx, ReactiveKernelsJAX.element_type(dims.T), "the axes of cells")
    k = ReactiveKernelsJAX.minus_one(pos)
    code = N == 0 ? "()" :
        "tuple(range(1, int(n) + 1) for n in " * ReactiveKernelsJAX.atom(dims.code) * "[" * k * "])"
    ReactiveKernelsJAX.Operand(code, NTuple{N,Base.OneTo{Int}}, true)
end

# The axes of an array read at indices: the indices' axes in order.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_index_axes), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing &&
        return ReactiveKernelsJAX.source_call(ctx, _ppl_cell_index_axes, args)
    all(a -> a.T isa Type && a.T <: Tuple && isconcretetype(a.T), args) ||
        ReactiveKernelsJAX.refuse("index axes `", join((a.T for a in args), "`, `"),
            "` have no host translation", ReactiveKernelsJAX.location(ctx))
    T = Tuple{(fieldtype(a.T, k) for a in args for k in 1:fieldcount(a.T))...}
    ReactiveKernelsJAX.Operand("(" * join(("*" * a.code for a in args), ", ") * ",)", T, true)
end

# The shape of an undotted `+`, `-`, `*` or `/` with an array operand. Which
# operands are arrays is known from their types: one array beside numbers
# keeps its axes, and several are a sum (`*` and `/` of several arrays fail
# when the binding evaluates the shape, before any module is emitted).
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_latent_call_axes), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing &&
        return ReactiveKernelsJAX.source_call(ctx, _ppl_cell_latent_call_axes, args)
    axes = args[2:end]
    all(a -> a.T isa Type && a.T <: Tuple && isconcretetype(a.T), axes) ||
        ReactiveKernelsJAX.refuse("operand axes `", join((a.T for a in axes), "`, `"),
            "` have no host translation", ReactiveKernelsJAX.location(ctx))
    arrays = [a for a in axes if fieldcount(a.T) > 0]
    isempty(arrays) && return ReactiveKernelsJAX.Operand("()", Tuple{}, true)
    length(arrays) == 1 && return only(arrays)
    ReactiveKernelsJAX.translate_call(ctx, Base.Broadcast.broadcast_shape, arrays)
end

# The axes of a model array declared with `1:n` axes, from its extents.
const _JAX_CELL_DECLARED_AXES = """
def _rkppl_cell_declared_axes(*extents):
    out = []
    for n in extents:
        if int(n) != n or n < 0:
            raise ValueError("a cell latent's declared extent must be a nonnegative integer")
        out.append(range(1, int(n) + 1))
    return tuple(out)
"""
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_declared_axes), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing &&
        return ReactiveKernelsJAX.source_call(ctx, _ppl_cell_declared_axes, args)
    name = ReactiveKernelsJAX.helper!(ctx, "_rkppl_cell_declared_axes",
        _JAX_CELL_DECLARED_AXES)
    ReactiveKernelsJAX.Operand(name * "(" * ReactiveKernelsJAX.arguments(args) * ")",
        NTuple{length(args),Base.OneTo{Int}}, true)
end

# Julia's axes of a product or a concatenation in a cell latent's argument
# (`_ppl_cell_product_axes`, `_ppl_cell_vcat_axes`, `_ppl_cell_hcat_axes`),
# from each operand's extents: `None` for a number, otherwise the extents and,
# for a product, whether the operand is a row vector. The rules and their
# errors are the native ones. The number of axes follows from the operands'
# types, as it does natively, so the native rule applied to operands of
# extent one gives the result's type.
const _JAX_CELL_PRODUCT_AXES = """
def _rkppl_cell_product_axes(*ops):
    acc = None
    for op in ops:
        if op is None:
            continue
        if acc is None:
            acc = op
            continue
        (a, arow), (b, brow) = acc, op
        if arow and len(b) == 1 and not brow:
            inner, acc = (a[1], b[0]), None
        elif arow and len(b) == 2 and not brow:
            inner, acc = (a[1], b[0]), ((1, b[1]), True)
        elif not arow and len(a) == 2 and len(b) == 1:
            inner, acc = (a[1], b[0]), ((a[0],), False)
        elif not arow and len(a) == 2 and len(b) == 2:
            inner, acc = (a[1], b[0]), ((a[0], b[1]), False)
        elif not arow and len(a) == 1 and len(b) == 2:
            inner, acc = (1, b[0]), ((a[0], b[1]), False)
        else:
            raise ValueError("a cell latent argument multiplies arrays with `*` that Julia does not")
        if inner[0] != inner[1]:
            raise ValueError("a cell latent argument multiplies an array with %d columns by one with %d rows" % inner)
    return () if acc is None else tuple(range(1, int(n) + 1) for n in acc[0])
"""
const _JAX_CELL_CONCAT_AXES = """
def _rkppl_cell_concat_axes(vertical, *shapes):
    shapes = [() if s is None else s for s in shapes]
    if any(len(s) > 2 for s in shapes):
        raise ValueError("a cell latent argument concatenates an array of more than two dimensions, which is not built yet")
    rows = [s[0] if len(s) else 1 for s in shapes]
    cols = [s[1] if len(s) == 2 else 1 for s in shapes]
    if vertical and not any(len(s) == 2 for s in shapes):
        return (range(1, sum(rows) + 1),)
    if vertical:
        if any(c != cols[0] for c in cols):
            raise ValueError("a cell latent argument concatenates vertically arrays with different numbers of columns")
        return (range(1, sum(rows) + 1), range(1, cols[0] + 1))
    if any(r != rows[0] for r in rows):
        raise ValueError("a cell latent argument concatenates horizontally arrays with different numbers of rows")
    return (range(1, rows[0] + 1), range(1, sum(cols) + 1))
"""

_jax_cell_row_vector(T) = T <: Union{LinearAlgebra.Adjoint{<:Any,<:AbstractVector},
    LinearAlgebra.Transpose{<:Any,<:AbstractVector}}

# One operand of the rules above: the code of its extents (`nothing` for a
# number), whether it is a row vector, and a value of its type with extent one
# along every axis for the native rule.
function _jax_cell_shape_operand(ctx, a::ReactiveKernelsJAX.Operand, what)
    T = a.T
    T isa Type && (T <: Number || T === Tuple{}) && return nothing, false, ()
    if T isa Type && T <: Tuple && isconcretetype(T) &&
            all(F -> F <: AbstractUnitRange, fieldtypes(T))
        return "tuple(len(r) for r in " * a.code * ")", false,
            ntuple(_ -> Base.OneTo(1), fieldcount(T))
    end
    if T isa Type && T <: AbstractArray
        _jax_cell_row_vector(T) && return "(1, int(np.size(" * a.code * ")))", true,
            LinearAlgebra.adjoint(zeros(1))
        return "tuple(np.shape(" * a.code * "))", false, zeros(ntuple(_ -> 1, ndims(T)))
    end
    ReactiveKernelsJAX.refuse(what, " of an operand of type `", T,
        "` have no host translation", ReactiveKernelsJAX.location(ctx))
end

function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_product_axes), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing &&
        return ReactiveKernelsJAX.source_call(ctx, _ppl_cell_product_axes, args)
    ops = [_jax_cell_shape_operand(ctx, a, "the axes of a product") for a in args]
    N = length(_ppl_cell_product_axes(last.(ops)...))
    name = ReactiveKernelsJAX.helper!(ctx, "_rkppl_cell_product_axes",
        _JAX_CELL_PRODUCT_AXES)
    code = join((c === nothing ? "None" : "(" * c * ", " * (row ? "True" : "False") * ")"
        for (c, row, _) in ops), ", ")
    ReactiveKernelsJAX.Operand(name * "(" * code * ")", NTuple{N,Base.OneTo{Int}}, true)
end

for (f, vertical) in ((:_ppl_cell_vcat_axes, "True"), (:_ppl_cell_hcat_axes, "False"))
    @eval function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
            ::typeof($f), args::Vector{ReactiveKernelsJAX.Operand})
        ctx.host === nothing &&
            return ReactiveKernelsJAX.source_call(ctx, $f, args)
        ops = [_jax_cell_shape_operand(ctx, a, "the axes of a concatenation") for a in args]
        N = length($f(last.(ops)...))
        name = ReactiveKernelsJAX.helper!(ctx, "_rkppl_cell_concat_axes",
            _JAX_CELL_CONCAT_AXES)
        code = join((c === nothing ? "None" : c for (c, _, _) in ops), ", ")
        ReactiveKernelsJAX.Operand(name * "(" * $vertical * ", " * code * ")",
            NTuple{N,Base.OneTo{Int}}, true)
    end
end

# A model value read at an index holds numbers: the binding checks the data
# it reads (`_ppl_cell_number_entries`); its axes are the read's.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_number_entries), args::Vector{ReactiveKernelsJAX.Operand})
    ctx.host === nothing &&
        return ReactiveKernelsJAX.source_call(ctx, _ppl_cell_number_entries, args)
    last(args)
end

# A sampled argument stays in the plate. Read its column-major vector at
# the destinations of the broadcast, repeating each singleton axis. Only
# the rank is structural. Both sets of sizes can vary between members.
const _JAX_CELL_ENTRIES = """
def _rkppl_cell_entries(x, sizes, dims, width):
    x = jnp.asarray(x)
    if not x.size:
        return jnp.zeros((width,), dtype=x.dtype)
    pos = jnp.arange(width)
    if len(dims) == len(sizes) == 1:
        return x[jnp.where(pos < sizes[0], pos, 0)]
    index = jnp.zeros_like(pos)
    stride = 1
    for n, target in zip(sizes, dims):
        divisor = jnp.maximum(target, 1)
        index = index + stride * jnp.where(n == 1, 0, pos % divisor)
        stride = stride * n
        pos = pos // divisor
    return x[index]
"""

function _jax_cell_entries(ctx, x, dims, block, rank)
    RK = ReactiveKernels
    width = ReactiveKernelsJAX.atom(block.code) * ".shape[0]"
    n = ReactiveKernelsJAX.call(ctx, length, [block]).code
    if ReactiveKernelsJAX.is_scalar(x.T)
        return ReactiveKernelsJAX.Operand("jnp.full((" * width * ",), " * x.code * ")", Vector{x.T}, false, n)
    end
    ReactiveKernelsJAX.is_array(x.T) && eltype(x.T) <: Number && ndims(x.T) <= rank ||
        ReactiveKernelsJAX.refuse("a cell latent argument of type `", x.T, "` in a ", rank,
            "-dimensional value", ReactiveKernelsJAX.location(ctx))
    x = ReactiveKernelsJAX.bind!(ctx, :argument, x)
    sizes = ReactiveKernelsJAX.call(ctx, size, [x])
    message = ReactiveKernelsJAX.Operand(repr("DimensionMismatch: cell latent argument cannot broadcast to the draw"),
                        DimensionMismatch)
    for axis in 1:ndims(x.T)
        d = ReactiveKernelsJAX.literal(axis)
        actual = ReactiveKernelsJAX.tuple_element(ctx, sizes, d)
        expected = ReactiveKernelsJAX.tuple_element(ctx, dims, d)
        singleton = ReactiveKernelsJAX.call(ctx, ==, [actual, ReactiveKernelsJAX.literal(1)])
        matches = ReactiveKernelsJAX.call(ctx, ==, [actual, expected])
        ReactiveKernelsJAX.call(ctx, RK._runtime_check, [ReactiveKernelsJAX.call(ctx, |, [singleton, matches]), message])
    end
    entries = ReactiveKernelsJAX.row_array(ctx, ReactiveKernelsJAX.call(ctx, vec, [x]))
    f = ReactiveKernelsJAX.helper!(ctx, "_rkppl_cell_entries", _JAX_CELL_ENTRIES)
    code = f * "(" * join((entries.code, sizes.code, dims.code, width), ", ") * ")"
    ReactiveKernelsJAX.Operand(code, Vector{eltype(x.T)}, false, n)
end

# One index's entries of an argument, broadcast to its dimensions, in
# column-major order (NumPy broadcasts trailing dimensions, Julia leading
# ones, so the value takes trailing singleton dimensions first).
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_latent_entries), args::Vector{ReactiveKernelsJAX.Operand})
    x, dims, block = args
    N = _jax_cell_dims_rank(ctx, dims.T, "a cell latent argument")
    ctx.host === nothing && return _jax_cell_entries(ctx, x, dims, block, N)
    shape = N == 0 ? "()" : dims.code
    if ReactiveKernelsJAX.is_array(x.T) && !ReactiveKernelsJAX.is_ragged(x.T)
        E = eltype(x.T)
        k = N - ndims(x.T)
        k >= 0 || ReactiveKernelsJAX.refuse("a cell latent argument of rank ", ndims(x.T),
            " in a ", N, "-dimensional value", ReactiveKernelsJAX.location(ctx))
        v = ReactiveKernelsJAX.bind!(ctx, :argument, x).code
        code = "np.broadcast_to(np.reshape(np.asarray(" * v * "), np.shape(" * v * ")" *
            (k == 0 ? "" : " + (1,) * " * string(k)) * "), " * shape * ").ravel(order=\"F\")"
    elseif x.T isa Type && x.T <: Number
        E = x.T
        code = "np.full(int(np.prod(" * shape * ", dtype=np.int64)), " * x.code * ")"
    else
        ReactiveKernelsJAX.refuse("a cell latent argument of type `", x.T,
            "` has no host translation", ReactiveKernelsJAX.location(ctx))
    end
    ReactiveKernelsJAX.Operand(code, Vector{E}, true)
end

# Every index's entries, in plate order, in one vector.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_latent_flatten), args::Vector{ReactiveKernelsJAX.Operand})
    cells, count = args
    C = ReactiveKernelsJAX.element_type(cells.T)
    E = C isa Type && C <: AbstractArray && eltype(C) <: Number ? eltype(C) : Float64
    if ctx.host === nothing
        RK = ReactiveKernels
        rows = ReactiveKernelsJAX.bind!(ctx, :cells, cells)
        lengths = ReactiveKernelsJAX.row_lengths(rows)
        isempty(lengths) && return ReactiveKernelsJAX.Operand("jnp.ravel(" * rows.code * ")", Vector{E})
        total = count.code
        if ctx.mod.layout === :chains
            ReactiveKernelsJAX.helper!(ctx, "_RKChainRows", ReactiveKernelsJAX.CHAIN_ROWS)
            code = "_rk_join_rows(" * join((rows.code, lengths, total), ", ") * ")"
            return ReactiveKernelsJAX.Operand(code, Vector{E})
        end
        mask = "(jnp.arange(" * rows.code * ".shape[1])[None, :] < " * lengths * "[:, None])"
        return _jax_pack_entries(ctx, rows.code, mask, total, E)
    end
    dtype = ReactiveKernelsJAX.host_dtype(E)
    code = "np.concatenate([np.zeros(0, dtype=" * dtype * ")] + [np.ravel(np.asarray(c, dtype=" *
        dtype * ")) for c in " * cells.code * "])"
    ReactiveKernelsJAX.bind!(ctx, :entries, ReactiveKernelsJAX.Operand(code, Vector{E}, true))
end

# Each packed matrix occupies the prefix of one storage row, already in
# Julia column order. Skip the padding between members without building a
# mask over every padded entry. Empty members contribute no positions.
const _JAX_CHART_MATRIX_POSITIONS = """
def _rkppl_chart_matrix_positions(sizes, stride, total):
    starts = jnp.cumsum(sizes) - sizes
    skipped = jnp.arange(sizes.size) * stride - starts
    return jnp.arange(total) + jnp.repeat(skipped, sizes, total_repeat_length=total)
"""

# A chart endpoint can be computed inside the plate, e.g. fill(log(s), n).
# Its rows need not come from a ragged input with a known total. The selected
# latent supplies both the expected lengths and the exact packed size for the
# gather. Keep the lengths check even when a rebind preserves that total.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_chart_pack_cells), args::Vector{ReactiveKernelsJAX.Operand})
    RK = ReactiveKernels
    cells, dims, block = args
    rank = _jax_cell_dims_rank(ctx, ReactiveKernelsJAX.element_type(dims.T), "a charted plate latent")
    rank == 0 && return cells
    rank in (1, 2) || ReactiveKernelsJAX.refuse("a chart endpoint for a rank-", rank,
        " array per index has no JAX translation yet", ReactiveKernelsJAX.location(ctx))
    rows = ReactiveKernelsJAX.bind!(ctx, :endpoint, cells)
    expected = ReactiveKernelsJAX.atom(dims.code) * "[0]"
    lengths = ReactiveKernelsJAX.row_lengths(rows)
    height = rows.code * ".shape[1]"
    total = ReactiveKernelsJAX.call(ctx, length, [block]).code
    member_count = "(" * rows.code * ".shape[0] == " * expected * ".shape[0])"
    valid_shape(matches, count) = ReactiveKernelsJAX.Operand(
        member_count * " & " * matches * " & (" * count * " == " * total * ")", Bool)
    message = ReactiveKernelsJAX.Operand(repr("chart endpoint shapes differ from the plate latent's"), DimensionMismatch)
    if rank == 2 && rows.origin isa ReactiveKernelsJAX.MatrixCells && rows.origin.packed
        # RK carries a (rows, columns) pair for every member. Equal products
        # alone would accept a reshape, even for an empty matrix.
        matches = "jnp.array_equal(" * lengths * ", jnp.stack(" * dims.code * ", axis=1))"
        m, n = ReactiveKernelsJAX.length_pair(dims.code)
        sizes = ReactiveKernelsJAX.bind!(ctx, :cell_sizes, ReactiveKernelsJAX.Operand(m * " * " * n, Vector{Int})).code
        valid = valid_shape(matches, "jnp.sum(" * sizes * ")")
        ReactiveKernelsJAX.call(ctx, RK._runtime_check, [valid, message])
        helper = ReactiveKernelsJAX.helper!(ctx, "_rkppl_chart_matrix_positions", _JAX_CHART_MATRIX_POSITIONS)
        positions = helper * "(" * sizes * ", " * height * ", " * total * ")"
        E = ReactiveKernelsJAX.element_type(ReactiveKernelsJAX.element_type(rows.T))
        return ReactiveKernelsJAX.bind!(ctx, :packed, ReactiveKernelsJAX.Operand("jnp.ravel(" * rows.code * ")[" *
            positions * "]", Vector{E}))
    end

    actual = isempty(lengths) ? height : lengths
    matches = "jnp.all(" * actual * " == " * expected * ")"
    count = "jnp.sum(" * expected * ")"
    values = rows.code
    mask = "(jnp.arange(" * height * ")[None, :] < " * expected * "[:, None])"
    if rank == 2
        # Visit (member, column, row), repeating the valid-row mask for each
        # column. The padded height is never a stride in the packed block.
        width = rows.code * ".shape[2]"
        matches *= " & jnp.all(" * ReactiveKernelsJAX.atom(dims.code) * "[1] == " * width * ")"
        count *= " * " * width
        values = "jnp.swapaxes(" * rows.code * ", 1, 2)"
        mask = "jnp.broadcast_to(" * mask * "[:, None, :], " * values * ".shape)"
    end
    valid = valid_shape(matches, count)
    ReactiveKernelsJAX.call(ctx, RK._runtime_check, [valid, message])
    E = ReactiveKernelsJAX.element_type(ReactiveKernelsJAX.element_type(rows.T))
    _jax_pack_entries(ctx, values, mask, total, E)
end

# Gather valid entries in plate order, including empty members. The packed
# size comes from the prepared layout, so it remains static under jit.
function _jax_pack_entries(ctx, values, mask, total, E)
    RK = ReactiveKernels
    positions = "jnp.nonzero(jnp.ravel(" * mask * "), size=" * total * ")[0]"
    ReactiveKernelsJAX.bind!(ctx, :packed, ReactiveKernelsJAX.Operand("jnp.ravel(" * values * ")[" *
        positions * "]", Vector{E}))
end

# The valid prefix of the padded block is already in Julia column order.
# RK keeps both runtime dimensions with that prefix across plate boundaries.
function ReactiveKernelsJAX.translate_call(ctx::ReactiveKernelsJAX.Context,
        ::typeof(_ppl_cell_latent_block), args::Vector{ReactiveKernelsJAX.Operand})
    block, dims = args
    D = dims.T
    if ctx.host === nothing && !isempty(block.extent) && D isa Type && D <: Tuple &&
            fieldcount(D) >= 2
        fieldcount(D) == 2 || ReactiveKernelsJAX.refuse("a dotted cell latent holding a ",
            "rank-", fieldcount(D), " array at each index has no JAX translation yet",
            ReactiveKernelsJAX.location(ctx))
        return ReactiveKernelsJAX.translate_call(ctx, reshape, args)
    end
    ReactiveKernelsJAX.source_call(ctx, _ppl_cell_latent_block, args)
end
