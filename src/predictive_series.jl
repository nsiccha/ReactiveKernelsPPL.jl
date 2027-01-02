# ── Predictive draws of an observed recurrence ─────────────────────────
#
# An entry of `z[t] ~ Normal(a * z[t - 1], s)` has a law only once the entries
# before it are drawn. The graph therefore holds no law arguments for an
# observed recurrence, and `prepare_predictive` draws it at the query boundary
# like every other observation: it runs the authored `@scan` as the loop it
# states, with the code that draws an unobserved one (`_prepare_draw`), at the
# parameter values of `u`.
#
# Inside the `@scan`, an entry `z[t - 1]` is the one just drawn. A read of `z`
# elsewhere, such as a plate over `eachindex(z)` or a definition `mean(z)`, is
# of the data, and so is a read of another observation, as in the laws of
# `predictive.jl`. The series has the data's size, so `length(z)` is the
# data's. A seed or step that reads `z` in any other way is refused: it would
# be drawn given observed entries.

# Whether an observation is a carried array of a `@scan` (`observed_scan.jl`).
_observes_series(p) = _mentions_series_law(p.args.rhs)
_mentions_series_law(ex) = ex == _OBSERVED_SCAN_LAW || ex == _OBSERVED_SCAN_CHECKED_LAW ||
    ex isa Expr && any(_mentions_series_law, ex.args)

# The name a drawn program reads the data of `z` under, and `z` from it.
const _SERIES_DATA = "_ppl_series_data_"
_series_data_name(name::Symbol) = Symbol(_SERIES_DATA, name)
_series_data_source(name::Symbol) = startswith(string(name), _SERIES_DATA) ?
    Symbol(string(name)[ncodeunits(_SERIES_DATA)+1:end]) : name

# A seed or step whose reads of the size of an array in `data` are of the data.
# It reads a drawn array otherwise only by its own entries, `name[…]` of an
# array in `drawn`.
function _series_step(ex, data, drawn = Set{Symbol}(keys(data)))
    ex isa Symbol && haskey(data, ex) && _sfail("a seed or step reads `$ex` other than by " *
        "an earlier entry `[t - k]`, a slice `[1:t - 1]` of them or its length")
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    Meta.isexpr(ex, :call) && _symbol_in(ex.args[1], _SERIES_SIZES) &&
        return _hsubst(ex, data; shadow = true)
    entry = ex.head === :ref && _symbol_in(ex.args[1], drawn)
    return Expr(ex.head, Any[k == 1 && entry ? a : _series_step(a, data, drawn)
        for (k, a) in enumerate(ex.args)]...)
end
const _SERIES_SIZES = (:length, :size, :eachindex, :axes, :firstindex, :lastindex)

# A `@scan` block with these seeds and steps, and the data's loop bounds.
function _series_scan(st, data, drawn = Set{Symbol}(keys(data)))
    block = map(st.args[end].args) do s
        Meta.isexpr(s, :for, 2) || return _series_step(s, data, drawn)
        index, range = s.args[1].args
        return Expr(:for, Expr(:(=), index, _hsubst(range, data; shadow = true)),
            _series_step(s.args[2], data, drawn))
    end
    return Expr(:macrocall, st.args[1:end-1]..., Expr(:block, block...))
end

# A `@scan` this file draws samples each entry with a scalar `~`. The draw
# planner also reads `.~`, whose entries may hold a vector of margins.
function _series_scan_statement(st)
    scan = _scan_statement(st)
    return scan !== nothing && all(_is_sample, _scan_sampled(scan)) ? scan : nothing
end

# The statement `st` of the program with the recurrences of the observed
# `series` in it drawn, or `nothing` when it holds none. Also returns the
# series and the program names of their sampled values.
function _series_statement(st, series, taken)
    loop = _plate_loop(st)
    if loop === nothing
        scan = _series_scan_statement(st)
        scan === nothing && return nothing
        names = filter(in(series), scan.states)
        isempty(names) && return nothing
        drawn = _series_scan(st, Dict(n => _series_data_name(n) for n in names))
        scan = _scan_statement(drawn)
        # A latent array of the same recurrence, such as a log-variance, keeps
        # the values the parameter draw holds.
        latent(s) = !(_merge_stem(_stmt_lhs(s)) in names)
        held = _scan_held_name(scan, names)
        any(latent, _scan_sampled(scan)) && (drawn = _scan_read(drawn, scan, held, latent))
        return drawn, names, Symbol[_scan_values_name(scan); names]
    end
    index, domain = loop.args[1].args
    index isa Symbol || return nothing
    names, sites, cell = Symbol[], Symbol[], Any[]
    for s in loop.args[2].args
        held = _is_cell_scan_block(s) && s.args[end] isa Expr ?
            filter(in(series), _cell_series(s, index)) : Symbol[]
        written = isempty(held) ? nothing : _latent_cell_scan(s, index, (), taken)
        if written === nothing
            push!(cell, s)
            continue
        end
        # The layout names a cell's sampled values after its first carried
        # array, and lowering puts an observed array's density in its place
        # (`_observed_cell_scan`). The drawn array takes that name.
        lowered = Dict(o.args[2] => Symbol(:_rkppl_scan_logdensity_, o.args[1].args[1])
            for o in written[2:end] if o.args[1].args[1] in held)
        written = Any[_hsubst(s, lowered) for s in written]
        # The cell-local array each `z[p]` is returned from.
        locals = Dict(o.args[1].args[1] => o.args[2] for o in written[2:end])
        data = Dict(n => _series_data_name(n) for n in held)
        block = _series_scan(first(written), data, Set{Symbol}(Base.values(locals)))
        scan = _series_scan_statement(block)
        scan === nothing && return nothing
        push!(cell, block)
        append!(cell, written[2:end])
        append!(names, held)
        drawn = Set{Symbol}(locals[n] for n in held)
        for (seed, site) in zip(filter(_is_sample, scan.seeds), _cell_scan_seed_sites(scan))
            _merge_stem(_stmt_lhs(seed)) in drawn && push!(sites, site)
        end
        for (step, site) in zip(filter(_is_sample, scan.steps), _cell_scan_step_sites(scan))
            _merge_stem(_stmt_lhs(step)) in drawn && push!(sites, site)
        end
    end
    isempty(names) && return nothing
    data = Dict(n => _series_data_name(n) for n in names)
    # The other statements of the cell and the plate's indices read the data.
    # The outputs `z[p] = …` are the drawn series.
    body = Any[Meta.isexpr(s, :(=), 2) && Meta.isexpr(s.args[1], :ref, 2) &&
        s.args[1].args[1] in names ? s : _hsubst(s, data; shadow = true) for s in cell]
    return Expr(:macrocall, st.args[1:end-1]..., Expr(:for,
        Expr(:(=), index, _hsubst(domain, data; shadow = true)), Expr(:block, body...))),
        names, [sites; names]
end

# The draws of the observed recurrences one statement of the program holds.
struct _SeriesDraw{Q,N}
    query::Q
    # Their public names, in the order the query returns them.
    names::NTuple{N,Symbol}
end

# The arrays of `series` that the statement `st` carries.
_series_of(st, series) = [n for n in series if n in _expr_names(st)]
function _series_refused(prepare, names)
    try
        return prepare()
    catch err
        err isa SurfaceLoweringError || rethrow()
        throw(ContractValidationError("[query] no predictive draw of the recurrence " *
            "$names: " * err.message))
    end
end

function _prepare_series(plan::StructuralPlan, selected = nothing)
    observed = [p.name for p in plan.external_observations if _observes_series(p)]
    wanted = selected === nothing ? Set{Symbol}(observed) :
        Set{Symbol}(n for n in observed if _observation_name(plan, n) in selected)
    isempty(wanted) && return ()
    shown(names) = join(("`$(_observation_name(plan, n))`" for n in names), ", ")
    src = plan.draw_source
    src === nothing && throw(ContractValidationError("[query] predictive draws of the " *
        "recurrence $(shown(n for n in observed if n in wanted)) run the `@scan` of an " *
        "authored `@rkppl` program, and this plan has none"))
    draws = Any[]
    left = Set{Symbol}(observed)
    for (k, st) in enumerate(src.draws.args)
        st_series = _series_of(st, left)
        any(in(wanted), st_series) || continue
        taken = union(src.inputs, src.observed, _expr_names(src.draws))
        found = _series_refused(shown(st_series)) do
            _series_statement(st, left, taken)
        end
        found === nothing && continue
        drawn, names, sites = found
        setdiff!(left, names)
        # A definition the recurrence reads takes its series from the data.
        data = Dict(n => _series_data_name(n) for n in names)
        program = Expr(:block, Any[j == k ? drawn : _hsubst(s, data; shadow = true)
            for (j, s) in enumerate(src.draws.args)]...)
        source = _DrawSource(src.model, src.mod,
            union(src.inputs, (_series_data_name(n) for n in names)),
            setdiff(src.observed, names), src.scopes, names, unique(sites),
            src.generated_readers, program, src.fitted, src.unreached, src.scoped_edits,
            src.bindings, src.kept)
        query = _series_refused(shown(names)) do
            _prepare_draw(_with(plan; draw_source = source), Val(:generated); redraw = names)
        end
        push!(draws, _SeriesDraw(query, Tuple(_observation_name(plan, n) for n in names)))
    end
    missing = [n for n in observed if n in wanted && n in left]
    isempty(missing) || throw(ContractValidationError("[query] no predictive draw of the " *
        "recurrence $(shown(missing)): each of its seeds and steps " *
        "must be one scalar `~` statement of a `@scan`, at model level or directly in one `@plate`"))
    return Tuple(draws)
end

# New series at the parameter draw `values`, checked against the data's lengths.
function _draw_series(s::_SeriesDraw, targets, values, rng)
    drawn = Base.values(s.query.program(rng, s.query.inputs, values, nothing))
    out = Pair{Symbol,Any}[]
    foreach(s.names, drawn) do name, series
        haskey(targets, name) || return
        dims = targets[name].dims
        dims === nothing || _series_size(series) == dims || throw(DimensionMismatch(
            "[query] the recurrence of `$name` draws a series of size " *
            "$(_series_size(series)), the data has $dims"))
        push!(out, name => series)
    end
    return NamedTuple(out)
end
_series_size(x::AbstractArray) = size(x)
_series_size(x::AbstractVector{<:AbstractArray}) = Tuple{Vararg{Int}}[size(c) for c in x]

_series_names(targets::NamedTuple) =
    Tuple(k for k in keys(targets) if targets[k].kind === :series)
_law_targets(targets::NamedTuple) = Base.structdiff(targets, NamedTuple{_series_names(targets)})

_refuse_series_laws(names) = throw(ArgumentError("[query] " * _quoted_names(collect(names)) *
    (length(names) == 1 ? " is a recurrence" : " are recurrences") *
    ": an entry's law depends on the entries drawn before it, so the graph holds no laws " *
    "for it. `prepare_predictive(built, plan)(u, rng)` draws a new series step by step"))
