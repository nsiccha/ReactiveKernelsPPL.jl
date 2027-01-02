# Native forward sampling runs at a query boundary. Its program retains ordinary
# Julia broadcasts and calls the same author bindings that the density resolved.
# ── Roles by activity analysis ──────────────────────────────────────────
# Which unobserved sampled sites the sampler fits follows from the program, as
# in StanBlocks, never from an annotation. An observation is a sampled site the
# caller conditioned on. A likelihood term is an observation's law, a density
# factor, or a statement this analysis does not read. A site whose value
# reaches a likelihood term is a parameter. A site that reaches none is a
# generated quantity: it has no coordinate and no density, and a query draws
# it from the values it reads. A definition that reads a generated quantity is
# generated with it. With no likelihood term nothing is sampled.
#
# The analysis runs once per lowering, on the expanded authored program and
# before any other lowering step, in time linear in the program: one traversal
# lists what each statement writes and reads, each law's kind is decided once
# every statement is listed, one reachability from the likelihood terms marks
# the fitted statements, and one closure from the unreached sites marks the
# generated ones. The fitted program is the authored one without its
# generated statements, so the density and its gradient compute nothing of
# them.
#
# A statement's role does not depend on where it stands: a law on a name is a
# density factor whether the statement that defines the name is above it or
# below it, as lowering reads the two.

# One top-level statement or one statement of a `@plate` cell.
struct _ActivityStatement
    raw::Any                      # the statement, compared by identity
    kind::Symbol                  # :sample, :term or :define
    outputs::Vector{_ActivityKey}
    reads::Vector{_ActivityKey}   # includes the enclosing plates' domains
    _ActivityStatement(raw, kind, outputs, reads) =
        new(raw, kind, @_as_field(_ActivityStatement, outputs),
            @_as_field(_ActivityStatement, reads))
end

# A cell's loop variable and bare names belong to its plate. The arrays it
# writes by index are the model's.
struct _ActivityScope
    id::Int
    locals::Set{Symbol}
    domain::Vector{_ActivityKey}
    parent::Union{Nothing,_ActivityScope}
end

_activity_key(::Nothing, name::Symbol) = name
function _activity_key(scope::_ActivityScope, name::Symbol)
    while scope !== nothing
        name in scope.locals && return (scope.id, name)
        scope = scope.parent
    end
    return name
end

# `model` are the names the model itself holds (`_activity_model_names!`): a
# law or a recurrence in a cell on one of them scores or writes the model's
# value, not a value of the cell.
function _activity_cell_locals(index::Symbol, cell::Expr, model::Set{Symbol})
    locals = Set{Symbol}((index,))
    own = name -> name in model || push!(locals, name)
    for st in cell.args
        # The arrays a cell's recurrence carries are the cell's.
        scan = _scan_statement(st)
        scan === nothing || foreach(own, scan.states)
        st isa Expr && !_is_block_macro(st) || continue
        st = _unwrap_trivia(st)
        st isa Expr || continue
        if _is_sample(st) || _is_broadcast_sample(st)
            name = st.args[2]
            name isa Symbol && own(name)
        elseif Meta.isexpr(st, :(=), 2)
            lhs = st.args[1]
            Meta.isexpr(lhs, :(::), 2) && (lhs = lhs.args[1])
            lhs isa Symbol && push!(locals, lhs)
            Meta.isexpr(lhs, :tuple) && union!(locals, (a for a in lhs.args if a isa Symbol))
        end
    end
    return locals
end

# The names the model itself holds: those a statement outside every cell
# writes, and the arrays a cell writes by index. A cell's bare names are the
# cell's.
function _activity_model_names!(names::Set{Symbol}, st, cell::Bool)
    loop = _plate_loop(st)
    if loop !== nothing
        foreach(s -> _activity_model_names!(names, s, true), loop.args[2].args)
        return names
    end
    st isa Expr || return names
    scan = _scan_statement(st)
    scan === nothing || return cell ? names : union!(names, scan.states)
    body = _is_block_macro(st) ? st : _unwrap_trivia(st)
    body isa Expr || return names
    if _is_sample(body) || _is_broadcast_sample(body)
        lhs = body.args[2]
        cell && lhs isa Symbol || _sampled_lhs_names!(names, lhs)
    elseif Meta.isexpr(body, :(=), 2)
        lhs = body.args[1]
        Meta.isexpr(lhs, :(::), 2) && (lhs = lhs.args[1])
        cell && !Meta.isexpr(lhs, :ref) || _collect_lhs_binders!(names, lhs)
    elseif !cell
        _collect_binders!(names, body)
    end
    return names
end

# The caller can supply a model name, never a plate's local binding.
_activity_supplied(ctx, k) = k isa Symbol && (k in ctx.observed || k in ctx.inputs)

# Whether the caller or a statement other than the one that writes `outputs`
# gives `k` a value. `writers` counts the statements that write each name.
_activity_given(ctx, k, outputs) = _activity_supplied(ctx, k) ||
    get(ctx.writers, k, 0) > (k in outputs)
# Whether `k` is a value that moves with a draw (`_activity_live!`).
_activity_moves(ctx, k) = k in ctx.live

# The names whose values move with a draw: what a statement other than a
# definition writes and the caller does not supply, and what a definition
# that reads one of them writes. A definition of the model's inputs alone
# is a constant.
function _activity_live!(live::Set{_ActivityKey}, statements, ctx)
    undecided = Set{Int}(first.(ctx.deferred))
    readers = Dict{_ActivityKey,Vector{Int}}()
    queue = _ActivityKey[]
    for (k, s) in enumerate(statements)
        if s.kind === :define && !(k in undecided)
            foreach(r -> push!(get!(() -> Int[], readers, r), k), s.reads)
        else
            for o in s.outputs
                _activity_supplied(ctx, o) || o in live || (push!(live, o); push!(queue, o))
            end
        end
    end
    while !isempty(queue)
        for j in get(readers, pop!(queue), ()), o in statements[j].outputs
            o in live || (push!(live, o); push!(queue, o))
        end
    end
    return live
end

# `restricted(law, lower, upper)` or its broadcast: the law and its bounds.
function _restriction(rhs)
    rhs isa Expr || return nothing
    dotted = _is_dotted_call(rhs)
    (Meta.isexpr(rhs, :call) || dotted) && first(rhs.args) === :restricted || return nothing
    args = dotted ? rhs.args[2].args : rhs.args[2:end]
    length(args) == 3 && !any(a -> Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw), args) ||
        return nothing
    return (; dotted, law = args[1], lower = args[2], upper = args[3])
end

_restriction_number(b) = b isa Real ? Float64(b) : b === :Inf ? Inf :
    Meta.isexpr(b, :call, 2) && _symbol_in(b.args[1], (:-, :+)) ?
        (v = _restriction_number(b.args[2]); v === nothing ? nothing : b.args[1] === :- ? -v : v) :
    nothing

# One half of a symmetric law, cut at its literal location: half its mass,
# whatever its other arguments are.
function _symmetric_half(r)
    law = r.law
    dotted = _is_dotted_call(law)
    Meta.isexpr(law, :call) || dotted || return false
    head = first(law.args)
    base = _symbol_get(_TRUNCATED_BASES, head, nothing)
    base === nothing && return false
    args = dotted ? law.args[2].args : law.args[2:end]
    any(a -> a isa Expr && a.head in (:parameters, :kw, :...), args) && return false
    position = last(base)
    location = length(args) >= position ? _restriction_number(args[position]) : 0.0
    location isa Float64 && isfinite(location) || return false
    lower, upper = _restriction_number(r.lower), _restriction_number(r.upper)
    return (lower == location && upper == Inf) || (lower == -Inf && upper == location)
end

# The mass an unnormalized restriction keeps is a factor of the density on
# everything its law and bounds read. It is a constant when they read the
# model's inputs alone, and when the restriction keeps one half of a symmetric
# law. `moves(name)` says whether a name is a value the model samples or
# computes. Any other restriction's mass moves with what it reads.
function _moving_restriction(rhs, moves)
    rhs isa Expr || return false
    r = _restriction(rhs)
    if r === nothing
        rhs.head in (:quote, :inert) && return false
        return any(a -> _moving_restriction(a, moves), rhs.args)
    end
    any(moves, _statement_value_reads!(Set{Symbol}(), rhs)) || return false
    return !_symmetric_half(r)
end

_has_restriction(rhs) = rhs isa Expr && !(rhs.head in (:quote, :inert)) &&
    (_restriction(rhs) !== nothing || any(_has_restriction, rhs.args))

# A restriction whose mass is a constant is the truncated law, up to that
# constant: the law a draw of it uses.
function _normalized_restriction(rhs)
    rhs isa Expr && !(rhs.head in (:quote, :inert)) || return rhs
    r = _restriction(rhs)
    r === nothing && return Expr(rhs.head, map(_normalized_restriction, rhs.args)...)
    return r.dotted ? Expr(:., :truncated, Expr(:tuple, r.law, r.lower, r.upper)) :
        Expr(:call, :truncated, r.law, r.lower, r.upper)
end

# A caller-owned law states a density (`sampling_logdensity`), and nothing says
# that density keeps its mass when its arguments move. A law that supplies a
# geometry (`sampling_geometry`) is one a latent can have. If it also supplies
# its own draw (`sampling_draw`), it is a distribution by that method. If it
# supplies none, it is a density only: a site under it is a term, as a
# restriction whose mass moves is, and stays fitted with everything it reads.
# A law without a geometry scores a value someone else supplies and is no
# latent's law: an unread site under it is generated, and the draw that asks
# for it says what the law lacks. A site whose law this pass cannot find in
# the model module is a term too: lowering says what is wrong with it.
# `mod === nothing` reads no module and takes every law as a distribution.
function _density_only_law(rhs, mod, model)
    mod === nothing && return false
    if Meta.isexpr(rhs, :if)
        return any(a -> _density_only_law(a, mod, model), rhs.args[2:end])
    end
    dotted = _is_dotted_call(rhs)
    if Meta.isexpr(rhs, :call) || dotted
        head = first(rhs.args)
        args = dotted ? rhs.args[2].args : rhs.args[2:end]
        if head isa Symbol && _builtin_rhs_head(head)
            # A wrapper's first argument is the law it wraps.
            return head in (:truncated, :restricted, :Ordered, :censored, :weighted) &&
                !isempty(args) && _density_only_law(first(args), mod, model)
        end
        return _density_only_head(head, mod, model)
    end
    # A bare name is a law the module binds, or a model value that holds one
    # of the model's own laws.
    rhs isa Symbol && rhs in model && return false
    (rhs isa Union{Symbol,_SourceRef} || Meta.isexpr(rhs, :., 2)) || return false
    return _density_only_head(rhs, mod, model)
end

function _density_only_head(head, mod, model)
    resolved = try
        _resolve_call_head(head, mod, model, "a law")
    catch err
        err isa SurfaceLoweringError || rethrow()
        return true
    end
    _is_constructor_head(resolved) || return false
    law = _call_head_value(resolved)
    _supplies_geometry(law) || return false
    law isa Type && return !_supplies_draw(law)
    # What a function returns is not known here. Any other value is the law.
    return law isa Function || !_supplies_draw(typeof(law))
end

# Whether a method other than the refusing fallback gives the law this
# constructor builds a geometry.
function _supplies_geometry(constructor)
    fallback = which(sampling_geometry, Tuple{Any,Any,Any})
    return any(m -> m !== fallback,
        methods(sampling_geometry, Tuple{Core.Typeof(constructor),Tuple,Tuple}))
end

# Whether a method of `sampling_draw` other than its refusing fallback covers
# every law of type `law`.
function _supplies_draw(law::Type)
    fallback = which(sampling_draw, Tuple{Any,Any})
    return any(methods(sampling_draw)) do m
        m === fallback && return false
        sig = Base.unwrap_unionall(m.sig)
        length(sig.parameters) == 3 || return false
        return law <: Base.rewrap_unionall(sig.parameters[3], m.sig)
    end
end

# `raw` with its statement `body`, found below its documentation, replaced.
_with_statement(raw, body, new) = raw === body ? new :
    Expr(raw.head, raw.args[1:end-1]..., _with_statement(raw.args[end], body, new))

# ── Recurrences ─────────────────────────────────────────────────────────
# A top-level `@scan begin <seeds>; for t in lo:hi <steps> end end` whose
# statements are fills and writes this file reads: its seed and step
# statements, loop variable and bounds, and the arrays it carries. Any other
# statement, another `@scan` shape included, is `nothing`. Use the same
# syntax as an observed scan: both `~` and `.~` sample an entry.
function _scan_statement(st)
    Meta.isexpr(st, :macrocall) && length(st.args) >= 3 && st.args[1] === Symbol("@scan") ||
        return nothing
    block = st.args[end]
    Meta.isexpr(block, :block) || return nothing
    stmts = Any[a for a in block.args if !(a isa LineNumberNode)]
    isempty(stmts) && return nothing
    loop = last(stmts)
    Meta.isexpr(loop, :for, 2) && Meta.isexpr(loop.args[1], :(=), 2) &&
        Meta.isexpr(loop.args[2], :block) || return nothing
    index, range = loop.args[1].args
    index isa Symbol && Meta.isexpr(range, :call, 3) && range.args[1] === :(:) || return nothing
    seeds = stmts[1:end-1]
    steps = Any[a for a in loop.args[2].args if !(a isa LineNumberNode)]
    states = Symbol[]
    for s in seeds
        lhs = _observed_scan_lhs(s)
        Meta.isexpr(lhs, :ref, 2) || return nothing
        state = lhs.args[1]
        state isa Symbol || return nothing
        state in states || push!(states, state)
    end
    isempty(states) && return nothing
    for s in steps
        lhs = _observed_scan_lhs(s)
        lhs isa Symbol || (Meta.isexpr(lhs, :ref, 2) && lhs.args[1] isa Symbol) || return nothing
    end
    return (; seeds, index, lo = range.args[2], hi = range.args[3], steps, states)
end

_scan_sampled(scan) = Any[s for s in (scan.seeds..., scan.steps...) if _observed_scan_sample(s)]

# Whether a recurrence is a series: one step statement samples each entry of
# its one carried array, `z[t] ~ …`, and so does every seed. Its sampled values
# are then the array itself. Its other steps only compute locals of the loop.
function _scan_series(scan)
    length(scan.states) == 1 && all(_observed_scan_sample, scan.seeds) &&
        count(_observed_scan_sample, scan.steps) == 1 || return false
    return all(s -> Meta.isexpr(_stmt_lhs(s), :ref) == _observed_scan_sample(s), scan.steps)
end

# How the layout names a recurrence's sampled values. At model level, a series
# whose steps compute no local is held as its array (`_is_noncentered_scan`),
# and any other recurrence as one vector of its sampled seeds and step values.
# A draw names a series by its array either way, as the author does. In a
# `@plate` cell each sampled seed and each sampled step has its own array over
# the cells: one seed value per cell, and the cells' step values end to end
# (`_stochastic_cell_scan`).
_scan_centered(scan) = _scan_series(scan) && length(scan.steps) == 1
_scan_values_name(scan) = Symbol(:_ppl_scan_z_, first(scan.states))
function _scan_sites(scan)
    isempty(_scan_sampled(scan)) && return Symbol[]
    _scan_centered(scan) && return Symbol[only(scan.states)]
    return _scan_series(scan) ? Symbol[only(scan.states), _scan_values_name(scan)] :
        Symbol[_scan_values_name(scan)]
end
_cell_scan_prefix(scan) = Symbol(:_rkppl_scan_, first(scan.states))
_cell_scan_seed_sites(scan) = Symbol[
    Symbol(_cell_scan_prefix(scan), :_seed_, _stmt_lhs(s).args[1], :_, _stmt_lhs(s).args[2])
    for s in scan.seeds if _observed_scan_sample(s)]
_cell_scan_step_sites(scan) = Symbol[
    Symbol(_cell_scan_prefix(scan), :_draw_, _merge_stem(_stmt_lhs(s)))
    for s in scan.steps if _observed_scan_sample(s)]
_cell_scan_sites(scan) = vcat(_cell_scan_seed_sites(scan), _cell_scan_step_sites(scan))
_cell_scan_offsets_name(scan) = Symbol(_cell_scan_prefix(scan), :_offsets)

# The series the cells of a `@plate` loop sample entry by entry, `z[p][t] ~ …`:
# each recurrence whose one carried array `z[p] = …` returns
# (`_latent_cell_scans`), with the name `z`. Its value is the recurrence's
# sampled values, as at model level.
function _cell_series_scans(loop)
    returned = Dict{Symbol,Symbol}(s.args[2] => s.args[1].args[1] for s in loop.args[2].args
        if Meta.isexpr(s, :(=), 2) && s.args[2] isa Symbol && _internal_name(s.args[2]) &&
            Meta.isexpr(s.args[1], :ref, 2) && s.args[1].args[1] isa Symbol &&
            s.args[1].args[2] === loop.args[1].args[1])
    series = Pair{Any,Symbol}[]
    for s in loop.args[2].args
        scan = _scan_statement(s)
        scan !== nothing && _scan_series(scan) && haskey(returned, only(scan.states)) &&
            push!(series, s => returned[only(scan.states)])
    end
    return series
end

# `st` with the law of each sampled seed and step passed through `f`.
function _with_scan_laws(f, st)
    law(s) = _observed_scan_sample(s) ? Expr(s.head, s.args[1], s.args[2], f(s.args[3])) : s
    block = st.args[end]
    stmts = Any[Meta.isexpr(s, :for, 2) ?
        Expr(:for, s.args[1], Expr(:block, map(law, s.args[2].args)...)) : law(s)
        for s in block.args]
    return Expr(:macrocall, st.args[1:end-1]..., Expr(:block, stmts...))
end

# `st` with each sampled seed and step replaced by the definition of its
# value: `value(:seed, k)` for the `k`-th sampled seed and `value(:step, j)`
# for the `j`-th sampled step. The recurrence then reads its sampled values
# where a draw holds them. It still draws a value for which this is `nothing`.
function _scan_reading(value, st)
    seeds = steps = 0
    define(s, held) = held === nothing ? s : Expr(:(=), s.args[2], held)
    seed(s) = _observed_scan_sample(s) ? define(s, value(:seed, seeds += 1)) : s
    step(s) = _observed_scan_sample(s) ? define(s, value(:step, steps += 1)) : s
    block = st.args[end]
    stmts = Any[Meta.isexpr(s, :for, 2) ?
        Expr(:for, s.args[1], Expr(:block, Any[step(x) for x in s.args[2].args]...)) : seed(s)
        for s in block.args]
    return Expr(:macrocall, st.args[1:end-1]..., Expr(:block, stmts...))
end

# Where the layout vector holds step statement `j`'s value at loop index `t`:
# after the `seeds` seed values, one block of `hi - lo + 1` values per step.
_scan_position(seeds, j, lo, hi, t) = seeds + (j - 1) * (hi - lo + 1) + (t - lo + 1)
# `latent` tells the sampled values the layout holds from observed entries.
function _scan_read(st, scan, held = _scan_values_name(scan), latent = _ -> true)
    seeds = filter(_observed_scan_sample, scan.seeds)
    steps = filter(_observed_scan_sample, scan.steps)
    return _scan_reading(st) do kind, k
        stmts = kind === :seed ? seeds : steps
        latent(stmts[k]) || return nothing
        k = count(latent, stmts[1:k])
        Expr(:ref, held, kind === :seed ? k : Expr(:call,
            GlobalRef(@__MODULE__, :_scan_position), count(latent, seeds), k,
            scan.lo, scan.hi, scan.index))
    end
end
# The layout's name for the sampled values of a recurrence with `observed`
# carried arrays: lowering puts an observed array's density in its place.
function _scan_held_name(scan, observed)
    state = first(scan.states)
    return state in observed ? Symbol(:_ppl_scan_z_, :_rkppl_scan_logdensity_, state) :
        _scan_values_name(scan)
end

# A program whose recurrences carry no array of `observed`. Lowering writes an
# observed array's density at each entry into an array of its own, which takes
# the observed one's place among the carried arrays (`_observed_scan_rewrite`).
# With the same statements the names and positions above are the layout's, for
# either order of the arrays. An entry of the observed array is then read from
# the data. No draw reads the densities, so their entries here are zero.
function _draws_on_data(ast, observed)
    out = Any[]
    for st in ast.args
        loop = _plate_loop(st)
        if loop === nothing
            push!(out, _scan_on_data(st, observed, nothing))
            continue
        end
        index, cell = loop.args[1].args[1], loop.args[2].args
        written = Any[_scan_on_data(s, observed, index) for s in cell]
        push!(out, all(splat(===), zip(written, cell)) ? st : Expr(:macrocall, st.args[1:end-1]...,
            Expr(:for, loop.args[1], Expr(:block, written...))))
    end
    return out
end

# In a `@plate` cell over `index`, the observed array is `y[index]`.
function _scan_on_data(st, observed, index)
    Meta.isexpr(st, :macrocall) && length(st.args) >= 3 && st.args[1] === Symbol("@scan") &&
        Meta.isexpr(st.args[end], :block) || return st
    changed = false
    function write(s)
        s isa Expr && (_is_sample(s) || _is_broadcast_sample(s)) &&
            Meta.isexpr(_stmt_lhs(s), :ref, 2) || return s
        array, entry = _stmt_lhs(s).args
        if index !== nothing
            Meta.isexpr(array, :ref, 2) && array.args[2] === index || return s
            array = array.args[1]
        end
        array isa Symbol && array in observed || return s
        changed = true
        return Expr(:(=), Expr(:ref, Symbol(:_rkppl_scan_logdensity_, array), entry), 0.0)
    end
    block = Any[Meta.isexpr(s, :for, 2) && Meta.isexpr(s.args[2], :block) ?
        Expr(:for, s.args[1], Expr(:block, Any[write(x) for x in s.args[2].args]...)) : write(s)
        for s in st.args[end].args]
    return changed ? Expr(:macrocall, st.args[1:end-1]..., Expr(:block, block...)) : st
end

# A cell's seed value stands at the cell's place in the plate. Its step
# values follow those of the cells before it.
_cell_scan_step(offsets, cell, t, lo) = offsets[cell] + t - lo + 1
function _cell_scan_read(st, scan, index, domain, drawn = _ -> false)
    seeds, steps = _cell_scan_seed_sites(scan), _cell_scan_step_sites(scan)
    cell = Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_scan_position),
        _draw_axis_expr(domain), index)
    offsets = _cell_scan_offsets_name(scan)
    return _scan_reading(st) do kind, k
        drawn((kind === :seed ? seeds : steps)[k]) && return nothing
        kind === :seed ? Expr(:ref, seeds[k], cell) : Expr(:ref, steps[k], Expr(:call,
            GlobalRef(@__MODULE__, :_cell_scan_step), offsets, cell, scan.index, scan.lo))
    end
end
_cell_scan_offsets() = Int[0]
_cell_scan_offset!(offsets, hi, lo) =
    push!(offsets, last(offsets) + _ppl_cell_scan_nsteps(hi, lo - 1))

# A carried array grows by one entry per seed and step. Its element type is
# the entries' own.
_scan_first(x) = [x]
function _scan_push(v::Vector, x)
    T = promote_type(eltype(v), typeof(x))
    return push!(T === eltype(v) ? v : convert(Vector{T}, v), x)
end
_scan_empty() = Union{}[]
_scan_values(seeds::Tuple, steps::Tuple) = vcat(Union{}[], seeds..., steps...)
_scan_flatten(columns) = isempty(columns) ? Union{}[] : reduce(vcat, columns)
# The same values read from the series of the cells: the entries at the seed
# index `k`, and the entries from the first step on.
_supplied_series_name(z) = Symbol(:_ppl_scan_supplied_, z)
_series_seeds(series, k) = map(z -> z[k], series)
_series_steps(series, lo) = _scan_flatten(map(z -> z[lo:end], series))

# Fitted lowering needs bare unary reductions to recognize whole columns.
# Draws run as Julia in ReactiveKernels, where the model's Statistics names
# need explicit bindings just like the other forms of a reduction.
_resolve_draw_calls(ex, mod, names, where) =
    _resolve_module_calls(ex, mod, names, where; bind_reductions = true)

# The recurrence as the Julia loop it states. The expression returns its
# carried arrays, then the tuple of its drawn seeds and the tuple of each
# sampled step's drawn values, both in statement order. A statement on an
# observed name is the observation's term and computes nothing. The
# recurrence's own names are renamed, so the expression reads only the names
# outside it. Returns the carried arrays' names with it.
function _draw_scan(scan, mod, names, rng, observed)
    locals = Symbol[_stmt_lhs(s) for s in scan.steps if _stmt_lhs(s) isa Symbol]
    rename = Dict{Symbol,Symbol}(n => gensym(n)
        for n in union(scan.states, (scan.index,), locals) if !(n in observed))
    inner = union(names, Base.values(rename))
    where = first(scan.states)
    function valueof(s)
        _observed_scan_sample(s) ||
            return _resolve_draw_calls(_hsubst(s.args[2], rename), mod, inner, where)
        law = _generation_law(_hsubst(s.args[3], rename), mod, inner, where)
        return _draw_sample(s, rng, law, ())
    end
    lo, hi = gensym(:lo), gensym(:hi)
    lines = Any[Expr(:(=), lo, _resolve_draw_calls(scan.lo, mod, names, where)),
        Expr(:(=), hi, _resolve_draw_calls(scan.hi, mod, names, where))]
    seed_values, step_values = Symbol[], Symbol[]
    seeded = Set{Symbol}()
    for s in scan.seeds
        base = _stmt_lhs(s).args[1]
        base in observed && continue
        value = valueof(s)
        if _observed_scan_sample(s)
            push!(seed_values, gensym(:seed))
            push!(lines, Expr(:(=), last(seed_values), value))
            value = last(seed_values)
        end
        push!(lines, Expr(:(=), rename[base], base in seeded ?
            Expr(:call, GlobalRef(@__MODULE__, :_scan_push), rename[base], value) :
            Expr(:call, GlobalRef(@__MODULE__, :_scan_first), value)))
        push!(seeded, base)
    end
    body = Any[]
    for s in scan.steps
        lhs = _stmt_lhs(s)
        base = lhs isa Symbol ? lhs : lhs.args[1]
        base in observed && continue
        value = valueof(s)
        if _observed_scan_sample(s)
            push!(step_values, gensym(:steps))
            drawn = gensym(:step)
            push!(body, Expr(:(=), drawn, value), Expr(:(=), last(step_values),
                Expr(:call, GlobalRef(@__MODULE__, :_scan_push), last(step_values), drawn)))
            value = drawn
        end
        push!(body, Expr(:(=), rename[base], lhs isa Symbol ? value :
            Expr(:call, GlobalRef(@__MODULE__, :_scan_push), rename[base], value)))
    end
    append!(lines, (Expr(:(=), v, Expr(:call, GlobalRef(@__MODULE__, :_scan_empty)))
        for v in step_values))
    push!(lines, Expr(:for, Expr(:(=), rename[scan.index],
        Expr(:call, GlobalRef(Base, :(:)), lo, hi)), Expr(:block, body...)))
    carried = Symbol[n for n in scan.states if !(n in observed)]
    push!(lines, Expr(:tuple, (rename[n] for n in carried)...,
        Expr(:tuple, seed_values...), Expr(:tuple, step_values...)))
    return carried, Expr(:let, Expr(:block), Expr(:block, lines...))
end

# The value names `ex` reads, with the names the model holds that it calls or
# takes as a law. A model value is no function and no law: lowering refuses
# the call, as Julia would. Read, the statement that writes the name stays in
# the fitted program beside that call. Cut, the call would name the module's
# function of the same name instead, and lower.
function _activity_reads(ex, scope, ctx)
    # Keep unresolved calls too. Their heads have to resolve when preparing
    # the draw, even though a named function is not a value dependency.
    held = n -> n in ctx.model || _activity_key(scope, n) !== n ||
        (ctx.mod !== nothing && !isdefined(ctx.mod, n) && !isdefined(ReactiveKernels, n) &&
         !_builtin_value_head(n) && !_builtin_dotted_head(n) && !_builtin_rhs_head(n) &&
         n !== :levels)
    return _held_call_heads!(_statement_value_reads!(Set{Symbol}(), ex), ex, held)
end

_held_call_heads!(out::Set{Symbol}, ex, held) = out
function _held_call_heads!(out::Set{Symbol}, ex::Expr, held)
    dotted = ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
    if (ex.head === :call && !isempty(ex.args)) || dotted
        head = ex.args[1]
        head isa Symbol && held(head) && push!(out, head)
        # An ordinal law's structure and link tags are its spelling, as the
        # fitted surface reads them, and no call the draw makes.
        args = dotted ? ex.args[2].args : ex.args[2:end]
        if head === :Ordinal && _ordinal_spelled_tags(args)
            foreach(a -> _held_call_heads!(out, a, held), args[3:end])
            return out
        end
    end
    foreach(a -> _held_call_heads!(out, a, held), ex.args)
    return out
end

# Lists `st`, or the statements of its cells, in `out`. What a law or a
# recurrence is depends on every statement of the program, so its kind and
# its reads are decided once all are listed (`ctx.deferred`).
function _activity_statements!(out, st, scope, ctx)
    loop = _plate_loop(st)
    if loop !== nothing
        index, plate_domain = loop.args[1].args
        plate_reads = scope === nothing ? _ActivityKey[] : copy(scope.domain)
        for r in _activity_reads(plate_domain, scope, ctx)
            push!(plate_reads, _activity_key(scope, r))
        end
        id = (ctx.plates[] += 1)
        inner = _ActivityScope(id, _activity_cell_locals(index, loop.args[2], ctx.model), plate_reads, scope)
        for name in inner.locals
            push!(get!(() -> Tuple{Int,Symbol}[], ctx.cell_locals, name), (id, name))
        end
        start = length(out) + 1
        foreach(s -> _activity_statements!(out, s, inner, ctx), loop.args[2].args)
        # A cell reads its domain too, but its own syntax omits that read.
        push!(ctx.domains, (start:length(out), plate_domain))
        return out
    end
    st isa Expr || return out
    body = _is_block_macro(st) ? st : _unwrap_trivia(st)
    _refuse_retired_panel_sample(body)
    key = n -> _activity_key(scope, n)
    domain = scope === nothing ? () : scope.domain
    list = (kind::Symbol, outputs::Vector{_ActivityKey}, reads::Vector{_ActivityKey}, decide = nothing) -> begin
        for o in outputs
            ctx.writers[o] = get(ctx.writers, o, 0) + 1
        end
        push!(out, _ActivityStatement(st, kind, outputs, reads))
        decide === nothing || push!(ctx.deferred, length(out) => decide)
        return out
    end
    scan = _scan_statement(st)
    if scan !== nothing
        # A recurrence writes the arrays it carries and reads the names
        # outside it. It is a term when it scores a value it does not draw,
        # a restriction whose mass moves or a law that is a density only, a
        # draw when it samples, and a definition otherwise.
        own = _collect_binders!(Set{Symbol}(), st)
        sampled = _scan_sampled(scan)
        scan_outputs = _ActivityKey[key(n) for n in scan.states]
        read = _activity_reads(st.args[end], scope, ctx)
        return list(:define, scan_outputs, _ActivityKey[], () -> begin
            given = n -> _activity_given(ctx, key(n), scan_outputs)
            # A name the recurrence binds is its own. Where another statement
            # gives that name a value too, the recurrence may read that value.
            scan_reads = _ActivityKey[key(r) for r in read
                if !(r in own) || (!(r in scan.states) && given(r))]
            moves = n -> n in own || _activity_moves(ctx, key(n))
            moving = any(s -> _moving_restriction(s.args[3], moves), sampled)
            term = moving || any(s -> given(_merge_stem(_stmt_lhs(s))), sampled) ||
                any(given, scan.states) ||
                any(s -> _density_only_law(s.args[3], ctx.mod, ctx.model), sampled)
            term && append!(scan_reads, scan_outputs)
            append!(scan_reads, domain)
            moving || !any(s -> _has_restriction(s.args[3]), sampled) ||
                (ctx.normalized[st] = _with_scan_laws(_normalized_restriction, st))
            return (term ? :term : isempty(sampled) ? :define : :sample), scan_reads
        end)
    end
    if body isa Expr && (_is_sample(body) || _is_broadcast_sample(body))
        lhs = body.args[2]
        names = _sampled_lhs_names!(Set{Symbol}(), lhs)
        if !isempty(names)
            sample_outputs = _ActivityKey[key(n) for n in names]
            sample_reads = _ActivityKey[key(r) for r in _activity_reads(body, scope, ctx)]
            # A law on an observation, on an input, or on a value another
            # statement gives is a term of the density, and so are a
            # restriction whose mass moves and a law that is a density only
            # (`_density_only_law`). A term reads the value it scores.
            return list(:sample, sample_outputs, sample_reads, () -> begin
                moving = _moving_restriction(body.args[3], n -> _activity_moves(ctx, key(n)))
                term = moving || any(k -> _activity_given(ctx, k, sample_outputs), sample_outputs) ||
                    _density_only_law(body.args[3], ctx.mod, ctx.model)
                term || filter!(r -> !(r in sample_outputs), sample_reads)
                moving || !_has_restriction(body.args[3]) || (ctx.normalized[st] = _with_statement(st, body,
                    Expr(body.head, body.args[1], body.args[2], _normalized_restriction(body.args[3]))))
                append!(sample_reads, domain)
                return (term ? :term : :sample), sample_reads
            end)
        end
    elseif Meta.isexpr(body, :(=), 2)
        lhs = body.args[1]
        Meta.isexpr(lhs, :(::), 2) && (lhs = lhs.args[1])
        names = _collect_lhs_binders!(Set{Symbol}(), lhs)
        if !isempty(names)
            def_outputs = _ActivityKey[key(n) for n in names]
            def_reads = _ActivityKey[key(r) for r in _activity_reads(body.args[2], scope, ctx)]
            # An indexed write reads its index expressions.
            for r in _activity_reads(lhs, scope, ctx)
                k = key(r)
                k in def_outputs || push!(def_reads, k)
            end
            append!(def_reads, domain)
            # A definition of a name the caller supplies is no definition
            # this analysis reads: it stays, for lowering to refuse.
            supplied = any(k -> _activity_supplied(ctx, k), def_outputs)
            supplied && append!(def_reads, def_outputs)
            return list(supplied ? :term : :define, def_outputs, def_reads)
        end
    end
    # A statement this analysis does not read (a marginalized latent, a
    # recurrence of another shape, another macro) keeps everything it writes
    # and reads.
    outputs = _ActivityKey[key(n) for n in _collect_binders!(Set{Symbol}(), body)]
    reads = _ActivityKey[key(r) for r in _activity_reads(body, scope, ctx)]
    append!(reads, outputs)
    append!(reads, domain)
    return list(:term, outputs, reads)
end

# The statements of `ast` and, for each, whether it is generated. `inputs` are
# the names the caller supplies and `observed` those it conditions on.
# `returned` are the statements `z[p] = …` that return a trajectory the author
# samples as `z[p][t] ~ …` (`_latent_cell_scans`). `kept` are the indices of
# statements the fitted program holds although no likelihood term reads them
# (`_kept_statements`).
function _activity_roles(ast::Expr, inputs, observed; mod = nothing, returned = (), kept = ())
    model = union!(Set{Symbol}(inputs), observed)
    foreach(st -> _activity_model_names!(model, st, false), ast.args)
    ctx = (; inputs, observed, model, mod, writers = Dict{_ActivityKey,Int}(), plates = Ref(0),
        normalized = IdDict{Any,Any}(), deferred = Pair{Int,Any}[], live = Set{_ActivityKey}(),
        cell_locals = Dict{Symbol,Vector{Tuple{Int,Symbol}}}(), domains = Tuple{UnitRange{Int},Any}[])
    statements = _ActivityStatement[]
    foreach(st -> _activity_statements!(statements, st, nothing, ctx), ast.args)
    _activity_live!(ctx.live, statements, ctx)
    for (k, decide) in ctx.deferred
        kind, reads = decide()
        statements[k] = _ActivityStatement(statements[k].raw, kind, statements[k].outputs, reads)
    end
    # A name the model does not hold, read outside the cell that binds it, is
    # that cell's local: lowering refuses the read by name. Reading the local
    # keeps its cell in the fitted program, where that refusal is made.
    for s in statements
        for r in copy(s.reads)
            r isa Symbol && !(r in model) && haskey(ctx.cell_locals, r) &&
                append!(s.reads, ctx.cell_locals[r])
        end
    end
    writers = Dict{_ActivityKey,Vector{Int}}()
    readers = Dict{_ActivityKey,Vector{Int}}()
    for (k, s) in enumerate(statements)
        foreach(o -> push!(get!(() -> Int[], writers, o), k), s.outputs)
        foreach(r -> push!(get!(() -> Int[], readers, r), k), s.reads)
    end
    # Every statement a likelihood term or a kept statement reads, through any
    # chain of values. Each name is followed once.
    fitted = falses(length(statements))
    followed = Set{_ActivityKey}()
    queue = Int[k for (k, s) in enumerate(statements) if s.kind === :term || k in kept]
    while !isempty(queue)
        k = pop!(queue)
        fitted[k] && continue
        fitted[k] = true
        for r in statements[k].reads
            r in followed && continue
            push!(followed, r)
            for w in get(writers, r, ())
                fitted[w] || push!(queue, w)
            end
        end
    end
    # A trajectory is fitted with the recurrence that samples it, whether or
    # not a term reads it as `z[p]`.
    for (k, s) in enumerate(statements)
        s.raw in returned && any(w -> fitted[w], get(writers, first(s.reads), ())) &&
            (fitted[k] = true)
    end
    # The unreached sites are drawn. A definition that reads a draw, or that
    # writes a name a generated statement writes, is generated with it.
    generated = falses(length(statements))
    empty!(followed)
    queue = Int[k for (k, s) in enumerate(statements) if s.kind === :sample && !fitted[k]]
    while !isempty(queue)
        k = pop!(queue)
        generated[k] && continue
        generated[k] = true
        for o in statements[k].outputs
            o in followed && continue
            push!(followed, o)
            for users in (get(readers, o, ()), get(writers, o, ())), j in users
                fitted[j] || generated[j] || statements[j].kind !== :define || push!(queue, j)
            end
        end
    end
    # The names a generated statement reads that nothing gives a value: no
    # model name or input, no cell's local, and no binding of the model module
    # or of the module a draw program runs in (`ReactiveKernels.compile`).
    # Fitted lowering refuses such a read; a generated statement is cut before
    # it, so `_draw_source` refuses it instead (todo `1p2a0mh`).
    unknown = Tuple{Int,Any,Set{Symbol}}[]
    if mod !== nothing
        for (k, s) in enumerate(statements)
            generated[k] || continue
            names = nothing
            for r in s.reads
                r isa Symbol && !(r in model) && !isdefined(mod, r) &&
                    !isdefined(ReactiveKernels, r) || continue
                names === nothing && (names = Set{Symbol}())
                push!(names, r)
            end
            names === nothing || push!(unknown, (k, s.raw, names))
        end
        if !isempty(unknown) && !isempty(ctx.domains)
            # Confirm a domain once, at its first generated statement.
            candidates = Dict(k => names for (k, _, names) in unknown)
            for (indices, domain) in ctx.domains
                k = findfirst(i -> haskey(candidates, i), indices)
                k === nothing || push!(unknown, (indices[k], domain, candidates[indices[k]]))
            end
        end
    end
    return (; statements, readers, fitted, generated, normalized = ctx.normalized, unknown)
end

# The first generated statement that reads a name nothing defines, refused by
# that name and the quantity's. The listed reads over-approximate what a
# statement leaves free (a `let` or a loop of a definition binds its own
# names), so each one is confirmed by Julia's own scope resolution: lowered
# as Julia code in the model module, the statement reads it as a global.
function _refuse_undefined_reads(roles, mod::Module, scopes)
    paths = _scope_name_paths(scopes)
    for (k, raw, candidates) in roles.unknown
        s = roles.statements[k]
        st = raw isa Expr && !_is_block_macro(raw) ? _unwrap_trivia(raw) : raw
        free = _julia_global_reads(_is_block_macro(st) ? st.args[end] : st, mod, candidates)
        isempty(free) && continue
        output = first(s.outputs)
        site = output isa Symbol ? output : last(output)
        site = Symbol(join(get(paths, site, (site,)), '.'))
        read = join(("`$r`" for r in free), ", ", " and ")
        _sfail("generated quantity `$site`: `$(_shown_statement(st))` reads $read, " *
            "which neither the model, its inputs nor module `$(nameof(mod))` " *
            (length(free) == 1 ? "defines" : "define") * ": in Julia this is an " *
            "`UndefVarError`. Define " * (length(free) == 1 ? "it" : "them") *
            ", bind " * (length(free) == 1 ? "it" : "them") * " as data, or fix the name")
    end
    return nothing
end

# A statement as a message shows it.
_shown_statement(st) = sprint(Base.show_unquoted, st isa Expr ?
    Base.remove_linenums!(_applied_form(st)) : st)

# `ex` with each call `_julia_scope_form` made of a `let` or an applied
# anonymous function written as that function's call, for a message.
function _applied_form(ex)
    ex isa Expr || return ex
    args = Any[_applied_form(a) for a in ex.args]
    Meta.isexpr(ex, :call) && length(args) >= 2 &&
        args[1] == GlobalRef(@__MODULE__, :_apply_anonymous) && return Expr(:call, args[2:end]...)
    return Expr(ex.head, args...)
end

# A branch need not run, a loop can be empty, and a callback need never
# be invoked. A lowered `let`, on the other hand, calls its lambda directly.
# Collect possible eager reads without rewriting the code Julia scopes:
# a local assigned in a branch may be read after the branch.
function _required_reads!(out, ex)
    if ex isa Symbol
        push!(out, ex)
    elseif ex isa Expr
        if _is_lazy_value(ex) || ex.head in (:for, :while)
            _required_reads!(out, first(ex.args))
        elseif Meta.isexpr(ex, :call) && first(ex.args) == GlobalRef(@__MODULE__, :_apply_anonymous) &&
                Meta.isexpr(ex.args[2], :->, 2)
            _required_reads!(out, ex.args[2].args[2])
            foreach(a -> _required_reads!(out, a), ex.args[3:end])
        elseif !(ex.head in (:quote, :try, :->, :function))
            foreach(a -> _required_reads!(out, a), ex.args)
        end
    end
    return out
end

# Ask Julia to distinguish local slots from global reads. This is only
# needed when the activity pass found a possible unbound name.
function _julia_global_reads(ex, mod::Module, names)
    required = intersect!(_required_reads!(Set{Symbol}(), ex), names)
    isempty(required) && return Symbol[]
    lowered = Meta.lower(mod, Expr(:let, Expr(:block), Expr(:block, ex)))
    found = Symbol[]
    function walk(x)
        if x isa Symbol
            x in required && push!(found, x)
        elseif x isa GlobalRef && x.mod === mod
            walk(x.name)
        elseif x isa Core.ReturnNode && isdefined(x, :val)
            walk(x.val)
        elseif x isa Core.GotoIfNot
            walk(x.cond)
        elseif x isa Expr
            foreach(walk, x.args)
        elseif x isa Core.CodeInfo
            foreach(walk, x.code)
        end
    end
    walk(lowered)
    return unique!(found)
end

# The program with each statement, those of its plates' cells included, passed
# through `f`, which returns it, its replacement, or `nothing` to remove it.
# A plate whose cell keeps no statement is removed. An unchanged statement is
# returned as it is.
function _map_statements(f, st)
    loop = _plate_loop(st)
    loop === nothing && return f(st)
    body = Any[]
    changed = false
    for s in loop.args[2].args
        kept = _map_statements(f, s)
        kept === s || (changed = true)
        kept === nothing || push!(body, kept)
    end
    changed || return st
    all(s -> s isa LineNumberNode, body) && return nothing
    return Expr(:macrocall, st.args[1], st.args[2],
        Expr(:for, loop.args[1], Expr(:block, body...)))
end

function _map_program(f, ast::Expr)
    out = Expr(:block)
    for st in ast.args
        kept = _map_statements(f, st)
        kept === nothing || push!(out.args, kept)
    end
    return out
end

# What `_draw_source` records of `roles`: the statements to remove from the
# fitted program, the model's names by role, what reads each generated name,
# and the sampled sites, listed by statement in `held`.
function _role_record(ast::Expr, roles, inputs, observed, omitted)
    removed = Base.IdSet{Any}()
    # Each model name in statement order, under the first role a statement
    # gives it: one written by a fitted statement is fitted.
    role = Dict{Symbol,Symbol}()
    names = (; fitted = Symbol[], generated = Symbol[], unreached = Symbol[])
    readers = _GeneratedReaders()
    sites = Symbol[]
    site = Set{Symbol}()
    held_sites = Dict{Int,Vector{Symbol}}()
    series = IdDict{Any,Symbol}()
    for st in ast.args
        loop = _plate_loop(st)
        loop === nothing || foreach(p -> series[first(p)] = last(p), _cell_series_scans(loop))
    end
    for (k, s) in enumerate(roles.statements)
        kind = roles.generated[k] ? :generated : roles.fitted[k] ? :fitted : :unreached
        if kind === :generated
            push!(removed, s.raw)
            # Keep reads, not the co-writers followed for classification.
            # Several indexed writes can give the same name its value.
            for o in s.outputs
                haskey(readers, o) && continue
                users = get(roles.readers, o, nothing)
                users === nothing && continue
                readers[o] = [roles.statements[j].outputs for j in users if roles.generated[j]]
            end
        end
        scan = kind === :generated && s.kind === :sample ? _scan_statement(s.raw) : nothing
        held = scan === nothing ? () :
            all(out -> out isa Symbol, s.outputs) ? _scan_sites(scan) : _cell_scan_sites(scan)
        haskey(series, s.raw) && !isempty(held) && push!(held, series[s.raw])
        # What reads the recurrence reads its sampled values.
        for n in held
            n in s.outputs || haskey(series, s.raw) || (readers[n] = [s.outputs])
        end
        append!(sites, held)
        union!(site, held)
        kind === :generated && s.kind === :sample && (held_sites[k] =
            scan === nothing ? Symbol[o for o in s.outputs if o isa Symbol] : collect(Symbol, held))
        for out in (s.outputs..., held...)
            out isa Symbol || continue
            kind === :generated && s.kind === :sample && scan === nothing &&
                !(out in site) && (push!(site, out); push!(sites, out))
            out in omitted || !(out in observed || out in inputs) || continue
            haskey(role, out) && continue
            role[out] = kind
            push!(getfield(names, kind), out)
        end
    end
    return (; removed, names, readers, sites, site, held = held_sites)
end

# The sites `keep` names and the statements that give them their values, as
# indices into `roles.statements`. A name is one `generated_sampled_sites`
# lists, so a submodel's site is named by its author path. One statement can
# sample several sites (a recurrence) and several statements one array.
function _kept_statements(keep::Vector{Symbol}, ast::Expr, roles, record, scopes, omitted)
    listed = _generated_sampled_outputs(record.sites, ast, scopes, _authored_outputs(ast, scopes))
    lookup = Dict{Symbol,Symbol}(name => n for (n, name) in listed)
    sites = Symbol[]
    for name in keep
        haskey(lookup, name) || _sfail("`keep` names `$name`, which is not a generated " *
            "sampled site of this model; " * (isempty(listed) ? "it has none" :
            "its sites are " * join(("`$(last(p))`" for p in listed), ", ")))
        lookup[name] in omitted && _sfail("`keep` names `$name`, a response the data omit: " *
            "only its value gives its size. Name it in `conditioned` to hold it as an " *
            "input without a value")
        push!(sites, lookup[name])
    end
    written = Set{_ActivityKey}()
    for (k, held) in record.held
        any(in(sites), held) && union!(written, roles.statements[k].outputs)
    end
    return sites, Set{Int}(k for (k, s) in enumerate(roles.statements)
        if any(in(written), s.outputs))
end

# The authored program a draw reads, as lowering expanded it, and the program
# the sampler fits: the authored one without its generated quantities.
# `omitted` are the responses a model call leaves without a value. Such a
# response is no observation. One that is generated is neither an input nor
# an observation afterwards, and is removed from both sets. `keep` names
# generated sites that stay in the fitted program, with what they read.
function _draw_source(ast, mod, inputs, observed, scopes; omitted = Set{Symbol}(),
        response_args = (), scoped_edits = Union{Symbol,Expr}[],
        bindings = Dict{Symbol,Any}(), keep::Vector{Symbol} = Symbol[])
    _check_program_writes(ast, mod, union(inputs, observed))
    ast, returned = _latent_cell_scans(ast, union(inputs, observed))
    given, responses = setdiff(inputs, omitted), setdiff(observed, omitted)
    roles = _activity_roles(ast, given, responses; mod, returned)
    isempty(roles.unknown) || _refuse_undefined_reads(roles, mod, scopes)
    record = _role_record(ast, roles, inputs, observed, omitted)
    kept_sites = Symbol[]
    if !isempty(keep)
        kept_sites, kept = _kept_statements(keep, ast, roles, record, scopes, omitted)
        roles = _activity_roles(ast, given, responses; mod, returned, kept)
        record = _role_record(ast, roles, inputs, observed, omitted)
    end
    (; removed, names, readers, sites, site) = record
    # These responses were hidden inside calls when lowering first looked
    # for conditioned names without values. Otherwise only a generated site
    # can bind an omitted argument: a fitted parameter needs its own local.
    for (name, (callee, arg)) in response_args
        if name in observed
            push!(inputs, name)
        elseif name ∉ site
            _sfail("submodel `$callee`: `$arg` is both an argument and a local — " *
                "`$name` is not a generated response. Condition on it or declare a local parameter")
        end
    end
    if !isempty(removed)
        setdiff!(inputs, intersect(omitted, site))
        setdiff!(observed, intersect(omitted, site))
    end
    draws = isempty(roles.normalized) ? ast :
        _map_program(st -> get(roles.normalized, st, st), ast)
    # A plate over a range keeps its outputs at the range's indices, as a Julia
    # loop does, so a draw reads them there (`_range_output_reads`). So does a
    # cell that draws one entry of its array (`_cell_entry_reads`).
    scalars = _scalar_parameter_names(ast.args)
    reads(program) = _range_output_reads(_cell_entry_reads(program, site), _RangeOutputs(), scalars)
    source = _DrawSource(reads(ast), mod,
        copy(inputs), copy(observed), scopes, names.generated, sites, readers,
        reads(draws), names.fitted, names.unreached, scoped_edits, bindings, kept_sites)
    fitted = ast
    fitted_scopes = scopes
    # A keyed lowering keeps the generated quantities its query reads, with
    # their Normal draws in the graph (`_keyed_program`).
    request = _keyed_request()
    if request !== nothing
        fitted, generated = _keyed_program(request, roles, ast, source)
        dropped = setdiff(Set{Symbol}(names.generated), generated)
        kept = union(Set{Symbol}(names.fitted), generated)
        fitted_scopes = filter(s -> !(s.binding in dropped) || any(in(kept), values(s.locals)), scopes)
    elseif !isempty(removed)
        fitted = _map_program(st -> st in removed ? nothing : st, ast)
        # A call whose value is generated keeps its scope in the fit where
        # one of its sites is fitted.
        dropped, kept = Set{Symbol}(names.generated), Set{Symbol}(names.fitted)
        fitted_scopes = filter(s -> !(s.binding in dropped) || any(in(kept), values(s.locals)), scopes)
    end
    return fitted, source, fitted_scopes
end

"""
    sampling_draw(rng, rhs)

Draw one constrained event from the constructed sampling RHS. Implement this
method on a caller-owned law alongside `sampling_logdensity`. Only the supplied
random stream may be advanced. Conditional arguments belong to the RHS object.
Loading Distributions supplies this method for its distributions.
"""
sampling_draw(rng, rhs) = throw(ArgumentError("sampling RHS $(typeof(rhs)) needs a sampling_draw method"))

# The native constructor of a built-in law, or `nothing` where none draws it.
_generation_constructor(::Val) = nothing

# A site whose law has no draw refuses when it is drawn. A draw that supplies
# the site's value never asks, and a prior draw, which draws every site,
# refuses when it is prepared (`_prepare_draw`).
_refuse_draw(reason::String) = throw(ArgumentError(reason))
_draw_refusal(site, reason) = Expr(:call, GlobalRef(@__MODULE__, :_refuse_draw),
    "draw at `$site`: $reason")
# What a value of the drawn program throws, a law's argument outside its
# domain or a value Julia does not convert, depends on the drawn values, so it
# stays an error of the draw. Thrown while a generated quantity's statement is
# drawn, it names that quantity in the same form, `draw at `site`: …`, and
# keeps Julia's message; Julia's error is its cause (todo `1p2a0mh`). The try
# encloses one statement of the draw, or every cell of one `@plate` at once.
function _draw_named(line::Expr, labels)
    site = get(labels, first(line.args), nothing)
    site === nothing && return line
    err = gensym(:err)
    return Expr(:(=), first(line.args), Expr(:try, Expr(:block, last(line.args)), err,
        Expr(:block, Expr(:call, GlobalRef(@__MODULE__, :_draw_failed), site, err))))
end

# Labels the draw line `line` by the generated quantities among the `names`
# it draws, each by its author path, or leaves it unlabelled.
function _draw_label!(labels, line::Symbol, names, quantities, paths)
    shown = ["`" * join(get(paths, n, (n,)), '.') * "`" for n in names if n in quantities]
    isempty(shown) || (labels[line] = join(shown, ", "))
    return labels
end

@noinline function _draw_failed(site::String, err)
    # A site's own refusal already names it (`_refuse_draw`).
    err isa InterruptException && rethrow()
    err isa ArgumentError && startswith(err.msg, "draw at `") && rethrow()
    throw(ArgumentError("draw at $site: " * sprint(showerror, err)))
end

function _first_draw_refusal(ex)
    ex isa Expr || return nothing
    if Meta.isexpr(ex, :call, 2) && ex.args[1] isa GlobalRef &&
            ex.args[1].mod === @__MODULE__() && ex.args[1].name === :_refuse_draw
        return ex.args[2]
    end
    for a in ex.args
        found = _first_draw_refusal(a)
        found === nothing || return found
    end
    return nothing
end

# Substitute only the distribution constructor. Parameters, keywords and
# caller-owned constructors keep their Julia meaning in the defining module.
function _generation_law(rhs, mod, names, site)
    if Meta.isexpr(rhs, :if)
        # A law chosen by a condition draws from the law it selects.
        conditions, laws = _law_branches(rhs, "draw at `$site`")
        return _law_branch_expr(
            Any[_resolve_draw_calls(c, mod, names, site) for c in conditions],
            Any[_generation_law(law, mod, names, site) for law in laws])
    end
    dotted = _is_dotted_call(rhs)
    if Meta.isexpr(rhs, :call) || dotted
        head = first(rhs.args)
        if head isa Symbol && _builtin_rhs_head(head)
            head in (:flat, :Flat) && return _draw_refusal(site,
                "an improper flat density has no normalized conditional generator")
            head === :restricted && return _draw_refusal(site, "the mass of this restricted density " *
                "depends on values the model samples, so the site has no conditional draw; it needs a normalized joint generation law")
            args = dotted ? rhs.args[2].args : rhs.args[2:end]
            # A fused head draws from the law it abbreviates.
            fused = _desugar_fused_base(site, head, args)
            fused === nothing || return _generation_law(fused, mod, names, site)
            missing_law = name -> _draw_refusal(site, "no native draw constructor for `$name`; " *
                "the Distributions extension supplies the supported built-in laws")
            # Name the public package in the executable expression. Extensions
            # can provide a constructor without binding their module in Main.
            _generation_constructor(Val(head)) === nothing && return missing_law(head)
            ctor = :($(GlobalRef(@__MODULE__, :_generation_constructor))(Val($(QuoteNode(head)))))
            if head === :truncated && length(args) == 3 && _flat_law(first(args))
                # A flat density between two finite bounds is uniform there.
                _generation_constructor(Val(:Uniform)) === nothing && return missing_law(:Uniform)
                uniform = :($(GlobalRef(@__MODULE__, :_generation_constructor))(Val(:Uniform)))
                bounds = Any[_resolve_draw_calls(a, mod, names, site) for a in args[2:3]]
                flat = GlobalRef(@__MODULE__, :_bounded_flat)
                return dotted ? Expr(:., flat, Expr(:tuple, uniform, bounds...)) :
                    Expr(:call, flat, uniform, bounds...)
            end
            # A wrapper's first argument is the law it wraps.
            vals = if head in (:truncated, :Ordered, :censored, :weighted) && !isempty(args)
                Any[_generation_law(first(args), mod, names, site),
                    (_resolve_draw_calls(a, mod, names, site) for a in args[2:end])...]
            elseif head === :Ordinal
                # The structure and link tags are spelling, read by name as
                # the fitted surface reads them (`_lower_ordinal_response`).
                refusal = _ordinal_draw_refusal(args)
                refusal === nothing || return _draw_refusal(site, refusal)
                Any[QuoteNode(args[1].args[1] === :Cumulative ? :cumulative : :stopping),
                    GlobalRef(@__MODULE__, args[2].args[1]),
                    (_resolve_draw_calls(a, mod, names, site) for a in args[3:end])...]
            else
                Any[_resolve_draw_calls(a, mod, names, site) for a in args]
            end
            return dotted ? Expr(:., ctor, Expr(:tuple, vals...)) : Expr(:call, ctor, vals...)
        end
    end
    return _resolve_draw_calls(rhs, mod, names, site)
end

# Why an `Ordinal` law has no draw as written, or `nothing`. It is drawn in
# the forms the fitted surface lowers (`_lower_ordinal_response`).
function _ordinal_draw_refusal(args)
    4 <= length(args) <= 6 || return "`Ordinal` takes (structure, link, eta, Ref(c)), " *
        "then optionally a discrimination and `eachrow(effects)`"
    _ordinal_spelled_tags(args) || return "`Ordinal` opens with its structure, " *
        join(("`$k()`" for k in _ORDINAL_STRUCTURES), " or ") * ", and its link, " *
        join(("`$k()`" for k in _ORDINAL_LINK_TAGS), ", ", " or ") *
        "; got `$(args[1])` and `$(args[2])`"
    length(args) == 6 && args[1].args[1] === :Cumulative && return "matrix threshold " *
        "effects for cumulative responses are not built yet (row cutpoints must remain ordered)"
    return nothing
end

_flat_law(law) = (Meta.isexpr(law, :call) || _is_dotted_call(law)) && first(law.args) in (:flat, :Flat)
function _bounded_flat(uniform, lower, upper)
    isfinite(lower) && isfinite(upper) || throw(ArgumentError(
        "a flat density on ($lower, $upper) is improper and has no draw"))
    return uniform(lower, upper)
end

# The axes on a declaration describe the output domain. Broadcast a shared
# law across the domain without constructing a copy per cell. One whole-event
# law is sampled once and checked against its declared shape.
_draw_axis(axis) = length(axis)
_draw_axis(axis::Integer) = axis

# All streams in one invocation share the same score. A hidden dependency
# contributes exactly when it draws, even if its value never leaves a cell.
struct _ScoredDraw{R}
    rng::R
    logdensity::Base.RefValue{Float64}
end
_ScoredDraw(rng) = _ScoredDraw(rng, Ref(0.0))
_draw_rng(rng) = rng
_draw_rng(draw::_ScoredDraw) = draw.rng
_draw_one(rng, law) = sampling_draw(rng, law)
function _draw_one(draw::_ScoredDraw, law)
    value = sampling_draw(draw.rng, law)
    draw.logdensity[] += sampling_logdensity(law, value)
    return value
end

function _draw_event(rng, law, shape::Tuple)
    value = _draw_one(rng, law)
    isempty(shape) || (value isa AbstractArray && size(value) == shape) ||
        throw(DimensionMismatch("generated event has size $(size(value)), expected $shape"))
    return value
end

function _draw_elements(rng, laws, shape::Tuple)
    if isempty(shape)
        return laws isa AbstractArray ? map(law -> _draw_one(rng, law), laws) : _draw_one(rng, laws)
    end
    domain = CartesianIndices(shape)
    laws isa AbstractArray || return map(_ -> _draw_one(rng, laws), domain)
    Base.Broadcast.combine_axes(domain, laws) == axes(domain) ||
        throw(DimensionMismatch("broadcast law does not fit declared shape $shape"))
    return broadcast((_, law) -> _draw_one(rng, law), domain, laws)
end

# Each slice is one whole vector event. The distribution arguments can be
# shared or broadcast over the slices, just as they are in the density.
function _draw_slices(rng, laws, shape::Tuple{Int,Int}, dim)
    draws = _draw_elements(rng, laws, (shape[dim],))
    return _stack_slices(draws, shape, dim)
end

function _stack_slices(draws, shape, dim)
    width = shape[3 - dim]
    all(x -> x isa AbstractVector && length(x) == width, draws) ||
        throw(DimensionMismatch("generated vector does not match its declared slice width $width"))
    isempty(draws) && return Matrix{eltype(eltype(draws))}(undef, shape)
    return stack(draws; dims=dim)
end

"""
    ReactiveKernelsPPL.RetainedRows(values, rows, columns; weights=nothing)

Supply part of a generated `eachrow` matrix to [`prepare_generated`](@ref).
For design row `i`, retain `values[rows[i], columns]` exactly and draw the
other columns conditional on them. A `missing` row index draws a fresh joint
row. Indices refer to the physical matrix in the original declaration.

Load Distributions for multivariate normal and Student-t rows. For a partially
retained Student-t row, supply its fitted variance multiplier in `weights`,
indexed like the rows of `values`. A new row uses the marginal Student-t law.
"""
struct RetainedRows{V<:AbstractMatrix,R<:AbstractVector,C<:AbstractVector,W}
    values::V
    rows::R
    columns::C
    weights::W
end
RetainedRows(values, rows, columns; weights=nothing) = RetainedRows(values, rows, columns, weights)

_row_drawer(law, retained, kept, fresh) = throw(ArgumentError(
    "RetainedRows needs a conditional draw for $(typeof(law))"))

function _draw_retained_rows(rng, laws, shape, r::RetainedRows)
    n, width = shape
    length(r.rows) == n && size(r.values, 2) == width ||
        throw(DimensionMismatch("RetainedRows needs $n row indices and a matrix with $width columns"))
    valid(i, limit) = i isa Integer && !(i isa Bool) && 1 <= i <= limit
    all(i -> ismissing(i) || valid(i, size(r.values, 1)), r.rows) ||
        throw(ArgumentError("RetainedRows row indices must name fitted rows or be missing"))
    all(j -> valid(j, width), r.columns) && allunique(r.columns) ||
        throw(ArgumentError("RetainedRows needs distinct column indices in 1:$width"))
    if r.weights !== nothing
        r.weights isa AbstractVector && length(r.weights) == size(r.values, 1) ||
            throw(DimensionMismatch("RetainedRows needs one weight per fitted row"))
    end
    (isempty(r.columns) || all(ismissing, r.rows)) && return _draw_slices(rng, laws, shape, 1)
    kept = Vector{Int}(r.columns)
    fresh = setdiff(1:width, kept)
    # Factor a shared law once. A broadcast law varies by slice.
    prepare(d) = _row_drawer(d, r, kept, fresh)
    if laws isa AbstractArray
        Base.Broadcast.combine_axes(r.rows, laws) == axes(r.rows) ||
            throw(DimensionMismatch("broadcast law does not fit $n rows"))
        drawers = map(prepare, laws)
    else
        drawers = Ref(prepare(laws))
    end
    draws = broadcast((draw, i) -> draw(rng, i), drawers, r.rows)
    return _stack_slices(draws, shape, 1)
end

# A grouping axis is the same ordered set of levels used by array layout.
function _draw_axis_expr(ex)
    ex isa Expr || return ex
    if Meta.isexpr(ex, :call, 2) && first(ex.args) === :levels
        return Expr(:call, GlobalRef(@__MODULE__, :_ppl_levels), ex.args[2])
    end
    return Expr(ex.head, (_draw_axis_expr(a) for a in ex.args)...)
end

function _draw_site(st, name, mod, names, rng, retained=nothing; cell::Bool=false)
    lhs, rhs = st.args[2], st.args[3]
    slice = Meta.isexpr(lhs, :call, 2) && lhs.args[1] in (:eachrow, :eachcol)
    target = slice ? lhs.args[2] : lhs
    target isa Symbol || Meta.isexpr(target, :ref) ||
        _sfail("generation at `$name` needs a whole event or declared array axes")
    axes = target isa Symbol ? () : target.args[2:end]
    axes = Any[_resolve_draw_calls(_draw_axis_expr(a), mod, names, name) for a in axes]
    shape = Expr(:tuple, (Expr(:call, GlobalRef(@__MODULE__, :_draw_axis), a) for a in axes)...)
    law = _generation_law(rhs, mod, names, name)
    if slice
        length(axes) == 2 || _sfail("generation at `$name` needs two declared matrix axes")
        retained === nothing || return Expr(:call, GlobalRef(@__MODULE__, :_draw_retained_rows),
            rng, law, shape, retained)
        dim = lhs.args[1] === :eachrow ? 1 : 2
        return Expr(:call, GlobalRef(@__MODULE__, :_draw_slices), rng, law, shape, dim)
    end
    cell && length(axes) == 1 && return Expr(:call, GlobalRef(@__MODULE__, :_draw_cell_array),
        _draw_function(st), rng, law, only(axes))
    return _draw_sample(st, rng, law, shape)
end

# The array one `@plate` cell draws through its index, `z[i][k] ~ …`. An
# integer `k` locates one entry, as in an observation of that entry
# (`_entry_observation`): the cell holds that entry alone, and a dotted draw
# takes the entry's shape from the laws. A range or a vector declares an axis.
_draw_cell_array(draw, rng, laws, axis) = draw(rng, laws, (_draw_axis(axis),))
_draw_cell_array(draw, rng, laws, ::Integer) = [draw(rng, laws, ())]
# Where that array holds what the model reads at its index `e`.
_cell_entry_position(axis, e) = e
_cell_entry_position(k::Integer, e) = _ppl_range_position(k:k, e)

# `z[i][k]` as the name `z` and its indices `[i, k]`, or `nothing`.
function _entry_path(ex)
    indices = Any[]
    while Meta.isexpr(ex, :ref, 2)
        pushfirst!(indices, ex.args[2])
        ex = ex.args[1]
    end
    return ex isa Symbol && length(indices) > 1 ? (ex, indices) : nothing
end

# A cell holds the one entry it draws at position 1, and the model reads it at
# its own index: after `z[i][3] ~ …`, `z[i][3]` and `z[2][3]` are the entries
# of cells `i` and 2. `program` with each read of a generated site in `sites`
# written that way. An entry at the literal index 1 needs no change.
function _cell_entry_reads(program::Expr, sites)
    entries = Dict{Symbol,Any}()
    foreach(st -> _record_cell_entries!(entries, st, sites, Symbol[], Dict{Symbol,Any}()),
        program.args)
    return isempty(entries) ? program : _read_cell_entries(program, entries)
end

# Whether an index counts from the ends of the array it indexes: `end - 1`,
# not `g[end]`.
_reads_own_ends(e) = e === :begin || e === :end ||
    e isa Expr && e.head !== :ref && any(_reads_own_ends, e.args)

# `locals` holds the cell's own definitions, which a read outside it can't name.
function _record_cell_entries!(entries, st, sites, indices, locals)
    loop = _plate_loop(st)
    loop === nothing && return entries
    indices, locals = [indices; loop.args[1].args[1]], copy(locals)
    for c in loop.args[2].args
        c isa Expr || continue
        if Meta.isexpr(c, :(=), 2) && c.args[1] isa Symbol
            locals[c.args[1]] = _hsubst(c.args[2], locals)
        elseif _is_sample(c) || _is_broadcast_sample(c)
            path = _entry_path(c.args[2])
            path === nothing && continue
            name, at = path
            k = last(at)
            name in sites && at[1:end-1] == indices && k != 1 && !_is_literal_range(k) &&
                (entries[name] = (; indices, k = _hsubst(k, locals)))
        else
            _record_cell_entries!(entries, c, sites, indices, locals)
        end
    end
    return entries
end

_read_cell_entries(ex, entries) = ex
function _read_cell_entries(ex::Expr, entries)
    ex.head in (:quote, :inert) && return ex
    if _is_sample(ex) || _is_broadcast_sample(ex)
        return Expr(ex.head, ex.args[1:2]..., _read_cell_entries(ex.args[3], entries))
    end
    path = _entry_path(ex)
    if path !== nothing && haskey(entries, first(path))
        name, at = path
        at = Any[_read_cell_entries(a, entries) for a in at]
        (; indices, k) = entries[name]
        n = length(indices)
        # `begin` and `end` are the held entry's position already.
        if length(at) > n && !_reads_own_ends(at[n+1])
            k = _hsubst(k, Dict{Symbol,Any}(zip(indices, at)))
            at[n+1] = k == at[n+1] ? 1 :
                Expr(:call, GlobalRef(@__MODULE__, :_cell_entry_position), k, at[n+1])
        end
        return foldl((array, a) -> Expr(:ref, array, a), at; init = name)
    end
    return Expr(ex.head, (_read_cell_entries(a, entries) for a in ex.args)...)
end

# A scan's index locates an entry in the series. It declares no axes for
# the entry itself, so a dotted draw takes its shape from the laws.
function _draw_sample(st, rng, law, shape)
    return Expr(:call, _draw_function(st), rng, law, shape)
end
_draw_function(st) =
    GlobalRef(@__MODULE__, _is_broadcast_sample(st) ? :_draw_elements : :_draw_event)

struct _NativeDrawQuery{Role,Scored,F,D,L}
    program::F
    inputs::D
    layout::L
    paths::Dict{Symbol,Tuple{Vararg{Symbol}}}
    # A generated query draws the `sites`. For each set of them that a caller
    # supplies with its parameter draw, one program reads those values and
    # draws the others, prepared from `plan` when it is first asked for.
    sites::Vector{Symbol}
    # Where `constrain` returns the sampled values of a generated recurrence in
    # a submodel call. A draw returns them beside the call's value.
    records::Dict{Symbol,Tuple{Vararg{Symbol}}}
    plan::StructuralPlan
    variants::Dict{NTuple{2,Tuple{Vararg{Symbol}}},Any}
    lock::ReentrantLock
    # The generated quantities a caller asked for, or `nothing` for all.
    selection::Union{Nothing,Vector{Symbol}}
    # The array parameters the program reads, with their sizes in this binding.
    sizes::Vector{Pair{LayoutEntry,Tuple}}
end

# The sizes of the array parameters named in `read`. An axis that only an
# absent observation gives has no size in this binding: the layout holds one
# row in its place, which is not one to check against.
function _drawn_sizes(plan::StructuralPlan, layout::LayoutTable, read)
    absent = any(v -> v isa Union{_AbsentArray,_AbsentCells} && v.rows === :one,
        values(plan.columns))
    sizes = Pair{LayoutEntry,Tuple}[]
    for e in layout.entries
        # A cell latent's value has a shape of its own, one array per cell.
        e.name in read && !haskey(layout.cell_latents, e.name) &&
            !haskey(layout.cell_geometries, e.name) || continue
        dims = _constrained_size(e)
        dims === nothing && continue
        absent && (dims = _present_dims(plan, e, dims))
        dims === nothing || isempty(dims) || push!(sizes, e => dims)
    end
    return sizes
end
function _present_dims(plan::StructuralPlan, e::LayoutEntry, dims::Tuple)
    axis(source, n) = source === nothing ? n : _AbsentNumber{Int}(source)
    for p in plan.plate_parameters
        p.name === e.name && return (axis(_absent_plate_source(plan, p), only(dims)),)
    end
    _is_array_param(plan, e.name) || return nothing
    return Tuple(axis(d isa Int ? nothing :
        _unsized_observation(plan, plan.columns, _array_axis_read(d)), n)
        for (d, n) in zip(_array_param(plan, e.name).dims, dims))
end
# Values a caller supplies enter the program as they are. One of another size
# would broadcast over the rows, or give a result of its own size.
function _check_drawn_sizes(q::_NativeDrawQuery, draw::NamedTuple, values::NamedTuple)
    for (e, dims) in q.sizes
        if e.kind === :integer
            _integer_value(draw, get(q.layout.name_paths, e.name, (e.name,)), dims)
        elseif haskey(values, e.name)
            _check_entry_size(e, values[e.name], _draw_name(q.layout, e.name), dims)
        end
    end
    return nothing
end

# Read one physical site or an axis from the current binding, including the
# input spelling of pinned/conditioned values and bound scalar definitions.
function _draw_input(plan, name)
    name = _series_data_source(name)
    haskey(plan.draw_source.bindings, name) && return plan.draw_source.bindings[name]
    for key in (_conditioned_input(name), _bound_value_input(name), name)
        haskey(plan.columns, key) || continue
        v = plan.columns[key]
        _supplied(v) || _sfail("generation reads absent input `$name`")
        return v
    end
    # Preparation-folded definitions have no column in the binding.
    haskey(plan.frozen.values, name) && return plan.frozen.values[name]
    _sfail("generation needs a value for `$name`")
end

_draw_second_law(name) =
    _sfail("joint generation needs one conditional law for `$name`; a second factor does not specify a draw")

# A fitted plate's column that another statement also declares. A draw that
# needs it is refused; until then it stays unread, as the plate was.
struct _DrawConflict end

function _draw_declarations(stmts, observed; cell = false, factors = Set{Symbol}())
    defs = Dict{Symbol,Any}()
    order = Symbol[]
    function declare(name, st)
        haskey(defs, name) && _draw_second_law(name)
        defs[name] = st
        push!(order, name)
    end
    for st in stmts
        st isa LineNumberNode && continue
        loop = _plate_loop(st)
        scan = _scan_statement(st)
        if scan !== nothing && cell
            foreach(n -> declare(n, st), scan.states)
            continue
        elseif scan !== nothing
            # Its carried arrays, and the vector of its sampled values.
            for n in (scan.states..., _scan_values_name(scan))
                n in observed && continue
                if haskey(defs, n)
                    defs[n] = _DrawConflict()
                else
                    defs[n] = st
                    push!(order, n)
                end
            end
            continue
        elseif cell && loop !== nothing
            foreach(n -> declare(n, st), _draw_plate_columns(loop))
            continue
        elseif loop !== nothing
            # A fitted plate's columns are its outputs. Its cell runs only
            # when a draw reads one, so a statement it cannot run is
            # refused then (`_draw_plate_cell`).
            for n in _draw_plate_columns(loop; strict = false)
                n in observed && continue
                if haskey(defs, n)
                    defs[n] = _DrawConflict()
                else
                    defs[n] = st
                    push!(order, n)
                end
            end
            continue
        elseif _is_sample(st) || _is_broadcast_sample(st) || Meta.isexpr(st, :(=), 2)
            name = _merge_stem(_stmt_lhs(st))
            name in observed && continue
            name in factors && !Meta.isexpr(st, :(=)) && continue
            if name isa Symbol
                # A plate above may already write it: the two declarations
                # cannot both specify the draw.
                get(defs, name, nothing) isa _DrawConflict && continue
                if !cell && haskey(defs, name) && _plate_loop(defs[name]) !== nothing
                    defs[name] = _DrawConflict()
                    continue
                end
                declare(name, st)
                continue
            end
        end
        cell && _sfail("generation cannot run the `@plate` cell statement `$st`")
    end
    return defs, order
end

# The LHS visible outside a plate loses one cell index. A nested plate
# writing x[i][j] first produces x[i] and the outer plate then produces x.
# Without `strict`, the columns of the statements a draw can run are listed
# and the others are skipped.
function _draw_plate_columns(loop; strict = true)
    index = loop.args[1].args[1]
    columns = Any[]
    for st in loop.args[2].args
        st isa LineNumberNode && continue
        inner = _plate_loop(st)
        scan = _scan_statement(st)
        if scan !== nothing
            # The arrays the layout holds its sampled values in.
            append!(columns, _cell_scan_sites(scan))
            continue
        end
        targets = if inner !== nothing
            _draw_plate_columns(inner; strict)
        elseif _is_sample(st) || _is_broadcast_sample(st) || Meta.isexpr(st, :(=), 2)
            (_stmt_lhs(st),)
        elseif strict
            _sfail("generation cannot run the `@plate` statement `$st`")
        else
            ()
        end
        for lhs in targets
            lhs isa Symbol && continue
            target = Meta.isexpr(lhs, :call, 2) && _symbol_in(first(lhs.args), (:eachrow, :eachcol)) ?
                lhs.args[2] : lhs
            while Meta.isexpr(target, :ref) && !(length(target.args) == 2 && target.args[2] === index)
                target = target.args[1]
            end
            if !Meta.isexpr(target, :ref, 2)
                strict && _sfail("generated plate output `$lhs` needs its cell index `$index`")
                continue
            end
            push!(columns, target.args[1])
        end
    end
    return _untyped(unique!)(columns)
end

# The statements of a fitted plate that a draw runs. A sampled column whose
# value the draw takes from the parameters or the data is left out, so the
# cell's reads of it at its index read that value. `keep(name)` keeps the
# law of a sampled column, which a prior draw draws in the cell. Returns
# `nothing` when no statement remains. A cell's recurrence draws its sampled
# values when `keep` keeps their arrays. Otherwise it reads them, and
# `offsets` receives what locates each cell's step values. With `partial`, it
# draws the kept ones and reads the others: an observed array redrawn beside a
# latent one (`predictive_series.jl`). A cell takes its series `z[p]` from a
# value `supplied` for `z` and does not run the recurrence. `entries` receives
# what gives the cells that value, and the names the layout holds it under.
function _draw_fitted_plate(st, keep, offsets; partial = false, supplied = (),
        entries = Dict{Symbol,Any}())
    loop = _plate_loop(st)
    index, domain = loop.args[1].args
    body = Any[]
    given = IdDict{Any,Symbol}(s => z for (s, z) in _cell_series_scans(loop) if z in supplied)
    for s in loop.args[2].args
        scan = _scan_statement(s)
        if haskey(given, s)
            z = given[s]
            entries[_supplied_series_name(z)] = z
            for (seed, site) in zip(scan.seeds, _cell_scan_seed_sites(scan))
                entries[site] = Expr(:call, GlobalRef(@__MODULE__, :_series_seeds), z,
                    _stmt_lhs(seed).args[2])
            end
            entries[only(_cell_scan_step_sites(scan))] =
                Expr(:call, GlobalRef(@__MODULE__, :_series_steps), z, scan.lo)
            continue
        elseif Meta.isexpr(s, :(=), 2) && Meta.isexpr(s.args[1], :ref, 2) &&
                s.args[1].args[1] in values(given)
            push!(body, Expr(:(=), s.args[1], Expr(:ref, _supplied_series_name(s.args[1].args[1]),
                Expr(:call, GlobalRef(@__MODULE__, :_ppl_cell_scan_position),
                    _draw_axis_expr(domain), index))))
            continue
        end
        if scan !== nothing
            sites = _cell_scan_sites(scan)
            if all(keep, sites)
                push!(body, s)
                continue
            end
            any(keep, sites) && !partial && _sfail("a draw supplies every sampled value of the " *
                "recurrence of `$(first(scan.states))` in a `@plate` cell, or none")
            name = _cell_scan_offsets_name(scan)
            haskey(offsets, name) && _sfail("generation cannot tell apart two `@plate` " *
                "recurrences that both carry `$(first(scan.states))` first")
            offsets[name] = (; index, domain, scan, cell = loop.args[2])
            push!(body, _cell_scan_read(s, scan, index, domain, keep))
        elseif _plate_loop(s) !== nothing
            inner = _draw_fitted_plate(s, keep, offsets; partial, supplied, entries)
            inner === nothing || push!(body, inner)
        elseif s isa Expr && (_is_sample(s) || _is_broadcast_sample(s)) && !(_stmt_lhs(s) isa Symbol)
            keep(_merge_stem(_stmt_lhs(s))) && push!(body, s)
        else
            push!(body, s)
        end
    end
    all(s -> s isa LineNumberNode, body) && return nothing
    return Expr(:macrocall, st.args[1], st.args[2], Expr(:for, loop.args[1], Expr(:block, body...)))
end

_draw_cell_refs(ex, index, locals) = ex
function _draw_cell_refs(ex::Expr, index, locals)
    if Meta.isexpr(ex, :ref, 2) && ex.args[2] === index
        name = ex.args[1]
        name isa Symbol && haskey(locals, name) && return locals[name]
    end
    ex.head === :quote && return ex
    return Expr(ex.head, (_draw_cell_refs(a, index, locals) for a in ex.args)...)
end

# Each cell reads its own entry of a column its plate defines, which
# `_draw_cell_refs` has replaced. Any other read of the column, of another
# entry or of the whole vector, is another cell's value: the cells would be a
# recurrence over the plate's index, which a `@plate` does not express.
function _check_draw_cell_reads(cell, index, columns)
    reads = intersect(_statement_value_reads!(Set{Symbol}(), cell), columns)
    isempty(reads) && return nothing
    name = minimum(reads)
    entry = nothing
    walk(e) = e isa Expr && !(e.head in (:quote, :inert)) &&
        (Meta.isexpr(e, :ref) && e.args[1] === name ? (entry = e; true) : any(walk, e.args))
    walk(cell)
    entry === nothing && _sfail("a `@plate` cell reads `$name` without an index: " *
        "the plate defines `$name` one entry per cell, so the whole vector exists " *
        "only after the loop. Read this cell's own entry as `$name[$index]`, or " *
        "use the whole `$name` below the `@plate`")
    _sfail("a `@plate` cell reads `$entry`, an entry of `$name` other than its own: " *
        "each cell reads its own entry, `$name[$index]`. A cell that reads another " *
        "cell's entry makes the cells a recurrence over `$index`, which a `@plate` " *
        "does not express: write the loop as a `@scan`, or, if computing `$name` " *
        "reads no other cell, read `$entry` in a later `@plate`")
end

_draw_rhs(st, name, mod, names, rng; cell::Bool=false) = Meta.isexpr(st, :(=), 2) ?
    _resolve_draw_calls(last(st.args), mod, names, name) :
    _draw_site(st, name, mod, names, rng; cell)

# Construct the needed definitions in dependency order. The same traversal
# orders top-level draws and the declarations within one repeated call.
function _draw_lines(valueof, outputs, names; order=outputs)
    needed = Dict{Symbol,Tuple{Any,Vector{Symbol}}}()
    function visit(n)
        haskey(needed, n) && return
        value = _capture_reads(valueof(n); draw = true)
        # What the value reads as Julia scopes it: a closure's or a
        # generator's own variables are not reads (`v = map(v -> 2v, xs)`).
        deps = sort!(collect(intersect(_statement_value_reads!(Set{Symbol}(), value), names)); by=string)
        needed[n] = (value, deps)
        foreach(visit, deps)
    end
    foreach(visit, outputs)
    lines = Expr[]
    active = Set{Symbol}()
    function emit(n)
        n in active && _sfail("cyclic generation dependency at `$n`")
        haskey(needed, n) || return
        value, deps = pop!(needed, n)
        push!(active, n)
        foreach(emit, deps)
        push!(lines, Expr(:(=), n, value))
        delete!(active, n)
    end
    foreach(emit, order)
    return lines
end

function _draw_records(cell, captures, indices)
    T = ReactiveKernels._promote_op(cell, typeof(captures), eltype(indices))
    collect(T, Base.Generator(ReactiveKernels._PackedComprehensionElement(cell, captures), indices))
end

# Resolve a stream once for the whole site, before its law draws any elements.
# The sequential stream is already private to this invocation of the query.
_member_rng(rng, ::Nothing, site, i) = rng
function _member_rng(rng, choose, site, i)
    stream = choose(site, i)
    return isnothing(stream) ? rng : _member_stream(rng, stream)
end
_member_stream(rng, stream) = copy(stream)
_member_stream(draw::_ScoredDraw, stream) = _ScoredDraw(copy(stream), draw.logdensity)

_dotted_path(path) = Symbol(join(path, '.'))
_draw_site_name(paths, n) = haskey(paths, n) ? _dotted_path(paths[n]) : n

# Draw a record in one invocation of the cell. Only columns read outside
# this plate leave the cell. Selecting another local projects that same row.
function _draw_plate_values(defs, declaration_order, outputs, mod, names, rng, cells)
    expressions = Dict{Symbol,Expr}()
    for plate in unique(defs[n] for n in declaration_order if _plate_loop(defs[n]) !== nothing)
        columns = _draw_plate_columns(_plate_loop(plate))
        outside = Set{Symbol}(outputs)
        for st in values(defs)
            st === plate || _statement_value_reads!(outside, st)
        end
        exports = filter(in(outside), columns)
        isempty(exports) && continue
        cell = _draw_plate_cell(plate, exports, mod, names, rng, cells)
        _draw_plate_records!(expressions, cell, exports, cells)
    end
    return expressions
end

# The record cell of one plate that returns the columns `exports`: its body,
# the enclosing names it reads, and the indices it runs over. A nested
# plate's cell is added to `cells`.
function _draw_plate_cell(plate, exports, mod, names, rng, cells; member_rng = nothing, paths = nothing)
    loop = _plate_loop(plate)
    index, domain = loop.args[1].args
    columns = _draw_plate_columns(loop)
    locals = Dict(n => gensym(n) for n in columns)
    cell = _draw_cell_refs(loop.args[2], index, locals)
    _check_draw_cell_reads(cell, index, columns)
    cell_defs, order = _draw_declarations(cell.args, (); cell=true)
    projected = [locals[n] for n in exports]
    cell_names = union(names, keys(cell_defs), (index,))
    nested = _draw_plate_values(cell_defs, order, projected, mod, cell_names, rng, cells)
    # Each recurrence of the cell runs once, in the cell. The seeds and step
    # values it draws leave the cell as the columns the layout holds them in.
    scans = Dict{Symbol,Expr}()
    flatten = Set{Symbol}()
    order = copy(order)
    seen = Base.IdSet{Any}()
    for st in [cell_defs[n] for n in order]
        scan = st isa Expr && !(st in seen) ? _scan_statement(st) : nothing
        scan === nothing && continue
        push!(seen, st)
        carried, value = _draw_scan(scan, mod, cell_names, rng, ())
        handle = gensym(:scan)
        scans[handle] = value
        push!(order, handle)
        entry(k) = Expr(:call, GlobalRef(Base, :getindex), handle, k)
        for (k, n) in enumerate(carried)
            cell_defs[n] === st && (scans[n] = entry(k))
        end
        for (part, sites) in enumerate((_cell_scan_seed_sites(scan), _cell_scan_step_sites(scan))),
                (j, site) in enumerate(sites)
            scans[locals[site]] = Expr(:call, GlobalRef(Base, :getindex),
                entry(length(carried) + part), j)
            push!(order, locals[site])
            part == 2 && push!(flatten, site)
        end
    end
    # Only ordinary sampled columns directly in this plate have one member
    # index. Recover their authored names before emitting the cell's locals.
    columns_by_local = member_rng === nothing ? nothing : Dict(v => k for (k, v) in locals)
    lines = _draw_lines(projected, union(keys(cell_defs), keys(nested), keys(scans)); order) do n
        haskey(nested, n) && return nested[n]
        haskey(scans, n) && return scans[n]
        st = cell_defs[n]
        stream = rng
        if member_rng !== nothing && haskey(columns_by_local, n) && !Meta.isexpr(st, :(=))
            site = _draw_site_name(paths, columns_by_local[n])
            stream = Expr(:call, GlobalRef(@__MODULE__, :_member_rng), rng, member_rng, QuoteNode(site), index)
        end
        _draw_rhs(st, n, mod, cell_names, stream; cell = true)
    end
    body = Expr(:block, lines..., Expr(:tuple, projected...))
    reads = _closure_reads(Expr(:->, index, body))
    available = union(names, (rng,), first.(cells))
    member_rng === nothing || push!(available, member_rng)
    captures = sort!(collect(intersect(reads, available)); by=string)
    indices = _resolve_draw_calls(_draw_axis_expr(domain), mod, names, :plate)
    return (; index, body, captures, indices, flatten)
end

# The expression drawing a cell's records, and each exported column of it.
# The cell's program is compiled with the others once the query is complete.
# Returns the name the records are drawn under.
function _draw_plate_records!(expressions, cell, exports, cells)
    # The ordinary RK comprehension cell gives empty domains their
    # inferred element type. Pack the captures just as wide RK cells do.
    env = gensym(:captures)
    bindings = [Expr(:(=), n, Expr(:ref, env, k)) for (k, n) in enumerate(cell.captures)]
    program = Expr(:->, Expr(:tuple, env, cell.index), Expr(:block, bindings..., cell.body))
    handle = gensym(:cell)
    push!(cells, handle => program)
    rows = gensym(:records)
    expressions[rows] = Expr(:call, GlobalRef(@__MODULE__, :_draw_records),
        handle, Expr(:tuple, cell.captures...), cell.indices)
    for (k, n) in enumerate(exports)
        field = Expr(:call, Expr(:curly, GlobalRef(ReactiveKernels, :_PackIndex), k))
        column = Expr(:call, GlobalRef(Base, :map), field, rows)
        # The cells' step values stand end to end.
        expressions[n] = n in cell.flatten ?
            Expr(:call, GlobalRef(@__MODULE__, :_scan_flatten), column) : column
    end
    return rows
end

# The generated quantities a draw at a parameter value returns, by their
# program names in statement order. A draw names a submodel call's sampled
# locals by their author path, as the sampler's constrained draw does: the
# call's name holds their record. A generated call that samples is returned
# as that record, and a definition names its returned value where one is
# wanted. With a `selection`, a name is one `authored_roles` lists as
# generated, or the binding of a submodel call for what the whole draw holds
# under it. A value that a call computes is returned where its own name is
# asked for. `plan` lists the names when one selects nothing.
function _generated_outputs(src::_DrawSource, selection, plan = nothing)
    drawn = Set(src.generated_sites)
    paths = _scope_name_paths(src.scopes)
    roots = Set(s.binding for s in src.scopes if length(s.path) == 1)
    author = n -> get(paths, n, (n,))
    # The calls that hold an entry of `path`, outermost first.
    calls = path -> (path[1:k] for k in 1:length(path)-1)
    records = Set{Tuple{Vararg{Symbol}}}(c for n in drawn for c in calls(author(n)))
    whole(n) = haskey(paths, n) ? n in roots || n in drawn : !((n,) in records)
    selection === nothing && return filter(whole, src.generated)
    # The program holds what the outputs read, so a quantity that is not
    # asked for, and that none asked for reads, is neither drawn nor computed.
    wanted = Set{Symbol}(selection)
    found = Set{Symbol}()
    outputs = Symbol[]
    for n in src.generated
        path = author(n)
        # The names that select `n`. The name of a call that samples selects
        # its record, not the value it returns.
        names = whole(n) ? Symbol[n, _dotted_path(path), (_dotted_path(c) for c in calls(path))...] :
            path in records ? Symbol[] : Symbol[_dotted_path(path)]
        intersect!(names, wanted)
        isempty(names) && continue
        union!(found, names)
        push!(outputs, n)
    end
    for name in selection
        name in found && continue
        known = plan === nothing ? Symbol[] : authored_roles(plan).generated
        throw(ArgumentError("`$name` is not a generated quantity of this model" *
            (isempty(known) ? ", which has none" : "; it has `$(join(known, "`, `"))`")))
    end
    # One name of the result holds a value or a record, not both.
    values = Set{Tuple{Vararg{Symbol}}}(author(n) for n in outputs)
    for n in outputs, c in calls(author(n))
        c in values || continue
        call, name = _dotted_path(c), _dotted_path(author(n))
        throw(ArgumentError("`$call` is the value its submodel call returns and `$name` one " *
            "the call computes: one draw cannot hold both under `$call`. Ask for them in two queries"))
    end
    return outputs
end

# A native draw of the authored program. `:prior` draws every unobserved
# sampled site jointly: the sampler's parameters and the sampled generated
# quantities. `:generated` draws the generated quantities that activity
# analysis found (`_draw_source`) at a supplied parameter draw. It reads the
# sites in `given` from that draw, beside the parameters, and draws the rest.
# With `redraw`, it draws these observed recurrences alone, and refuses to
# draw a value that is neither theirs nor in the parameter draw.
function _prepare_draw(plan::StructuralPlan, ::Val{R}; given = (), partial = (),
        selection = nothing, with_logdensity::Bool = false, redraw = nothing) where {R}
    isbound(plan) || _sfail("bind the model inputs before preparing a draw")
    src = plan.draw_source
    src === nothing && _sfail("native generation needs the sampling declarations of an authored RKPPL program")
    layout = assign_layout(plan)
    prior = R === :prior
    observed = union(src.observed, plan.conditioned, (r.response for r in plan.responses))
    redraw === nothing || setdiff!(observed, redraw)
    # A factor on a computed value changes the joint law, even when every
    # individual declaration can be sampled.
    prior && any(p -> p.name ∉ observed, plan.factors) &&
        _sfail("the prior has a density factor on a computed value; supply a normalized joint generation law")
    fitted, order = _draw_declarations(_draws_on_data(src.draws, observed), observed;
        factors = Set(p.name for p in plan.factors))
    parameters = Set(e.name for e in layout.entries)
    drawn = Set(src.generated_sites)
    supplied = setdiff(Set{Symbol}(given), partial)
    for n in partial
        st = fitted[n]
        st isa Expr && _is_broadcast_sample(st) && Meta.isexpr(st.args[2], :call, 2) &&
            st.args[2].args[1] === :eachrow || throw(ArgumentError(
                "RetainedRows at `$n` needs a generated eachrow declaration"))
    end
    # The sampled columns each plate's cell draws: in a prior draw every
    # unobserved one, at a parameter draw the generated ones the caller did
    # not supply. The others are read from the parameter draw.
    keep = prior ? (n -> n ∉ observed) : (n -> n in drawn && !(n in supplied))
    fitted_plates = Dict{Symbol,Any}()
    offsets = Dict{Symbol,Any}()
    entries = Dict{Symbol,Any}()
    for st in unique(objectid, [st for st in Base.values(fitted) if st isa Expr && _plate_loop(st) !== nothing])
        kept = _draw_fitted_plate(st, keep, offsets; partial = redraw !== nothing, supplied, entries)
        kept === nothing && continue
        for n in _draw_plate_columns(_plate_loop(kept); strict = false)
            # Outside its cell a supplied series is the value given.
            fitted[n] === st && !(n in supplied) && (fitted_plates[n] = kept)
        end
    end
    sites = union(parameters, drawn)
    names = _collect_binders!(union(keys(fitted), src.inputs, sites, keys(offsets),
        keys(entries), keys(src.bindings)), src.model)
    # A submodel's private locals are reached through the binding of its
    # call; a repeated submodel returning a local directly can use the same
    # identifier for its return and for that local.
    paths = _scope_name_paths(src.scopes)
    outputs = prior ? [n for n in order if n in sites] :
        redraw !== nothing ? redraw : _generated_outputs(src, selection, plan)
    # At a parameter draw, the line that computes a generated quantity, and
    # the recurrence or the `@plate` cells that draw one, name it when they
    # fail (`_draw_failed`): by author path, as `authored_roles` lists it.
    labels = Dict{Symbol,String}()
    quantities = union(Set{Symbol}(src.generated), drawn)
    prior || foreach(n -> _draw_label!(labels, n, (n,), quantities, paths), src.generated)
    rng = gensym(:rng)
    member_rng = prior ? nothing : gensym(:member_rng)
    data = gensym(:inputs)
    params = gensym(:parameters)
    inputs = Symbol[]
    cells = Pair{Symbol,Any}[]
    plates = Dict{Symbol,Expr}()
    # Each recurrence runs once, as the loop it states, and gives its carried
    # arrays and its sampled values. A prior draw draws them. At a parameter
    # draw a generated recurrence draws them unless the caller supplies them,
    # and a fitted one reads them from the draw.
    scans = Dict{Symbol,Expr}()
    seen = Base.IdSet{Any}()
    for st in [fitted[n] for n in order]
        scan = st isa Expr && !(st in seen) ? _scan_statement(st) : nothing
        scan === nothing && continue
        push!(seen, st)
        held = _scan_values_name(scan)
        sampled = any(s -> !(_merge_stem(_stmt_lhs(s)) in observed), _scan_sampled(scan))
        centered = _scan_centered(scan)
        # The layout holds a centered recurrence's carried array itself:
        # nothing runs when the draw has it.
        !prior && sampled && centered && only(scan.states) in parameters && continue
        # A value supplied for a series is its sampled values too.
        if _scan_series(scan) && only(scan.states) in supplied
            entries[held] = only(scan.states)
            continue
        end
        reading = !(prior || !sampled || centered || (held in drawn && !(held in supplied)))
        reading && !(held in parameters || held in supplied) &&
            _sfail("generation reads the recurrence of `$(first(scan.states))`, whose sampled " *
                "values the parameter draw does not hold")
        carried, value = _draw_scan(reading ? _scan_statement(_scan_read(st, scan)) : scan,
            src.mod, names, rng, observed)
        handle = gensym(:scan)
        scans[handle] = value
        prior || _draw_label!(labels, handle, scan.states, quantities, paths)
        entry(k) = Expr(:call, GlobalRef(Base, :getindex), handle, k)
        for (k, n) in enumerate(carried)
            get(fitted, n, nothing) === st && (scans[n] = entry(k))
        end
        reading || get(fitted, held, nothing) !== st || (scans[held] = Expr(:call,
            GlobalRef(@__MODULE__, :_scan_values), entry(length(carried) + 1),
            entry(length(carried) + 2)))
    end
    # Where each cell's step values start in the array a fitted `@plate`
    # recurrence's layout holds them in: the cells' step counts, summed.
    model = union(src.inputs, src.observed)
    isempty(offsets) || foreach(st -> _activity_model_names!(model, st, false), src.model.args)
    for (name, at) in offsets
        isdisjoint(_statement_value_reads!(Set{Symbol}(), at.scan.hi),
            setdiff(_activity_cell_locals(at.index, at.cell, model), (at.index,))) ||
            _sfail("generation cannot count the steps of the recurrence of " *
                "`$(first(at.scan.states))`: its bound reads a value its `@plate` cell computes")
        cell, total = gensym(at.index), gensym(:offsets)
        bound = _resolve_draw_calls(_hsubst(at.scan.hi, Dict{Symbol,Symbol}(at.index => cell)),
            src.mod, union(names, (cell,)), name)
        first_step = _resolve_draw_calls(at.scan.lo, src.mod, names, name)
        scans[name] = Expr(:let, Expr(:block), Expr(:block,
            Expr(:(=), total, Expr(:call, GlobalRef(@__MODULE__, :_cell_scan_offsets))),
            Expr(:for, Expr(:(=), cell,
                _resolve_draw_calls(_draw_axis_expr(at.domain), src.mod, names, name)),
                Expr(:block, Expr(:call, GlobalRef(@__MODULE__, :_cell_scan_offset!),
                    total, bound, first_step))),
            total))
    end
    function valueof(n, inputs, fitted_column)
        if haskey(entries, n)
            entries[n]
        elseif n in partial
            retained = Expr(:call, GlobalRef(Base, :getproperty), params, QuoteNode(n))
            _draw_site(fitted[n], n, src.mod, names, rng, retained)
        elseif haskey(plates, n)
            plates[n]
        elseif !prior && (n in parameters || n in supplied)
            Expr(:call, GlobalRef(Base, :getproperty), params, QuoteNode(n))
        elseif haskey(scans, n)
            scans[n]
        elseif n in observed || haskey(plan.frozen.values, n) || !haskey(fitted, n)
            # Stop both dependency walks at a frozen definition. Its original
            # inputs may be absent or have different values on this design.
            push!(inputs, n)
            Expr(:call, GlobalRef(Base, :getproperty), data, QuoteNode(n))
        elseif haskey(fitted_plates, n)
            fitted_column(n)
        else
            st = fitted[n]
            st isa _DrawConflict && _draw_second_law(n)
            _plate_loop(st) === nothing ||
                _sfail("generation reads `$n`, which its `@plate` does not define")
            redraw === nothing || Meta.isexpr(st, :(=), 2) || _sfail("it reads `$n`, a sampled " *
                "value that the sampler's coordinates do not hold")
            _draw_rhs(st, n, src.mod, names, rng)
        end
    end
    # Find the plate columns the draw reads. Each one stands for what its own
    # cell reads; one cell per plate then computes all of them.
    probe = _draw_lines(outputs, union(names, keys(plates), keys(scans))) do n
        valueof(n, Symbol[], n -> begin
            cell = _draw_plate_cell(fitted_plates[n], [n], src.mod, names, rng, Pair{Symbol,Any}[])
            Expr(:call, GlobalRef(@__MODULE__, :_draw_records),
                Expr(:tuple, cell.captures...), cell.indices)
        end)
    end
    needed = Set{Symbol}(first(line.args) for line in probe)
    # A joint response can name sampled columns without individual draw laws.
    # Check only the sites a selection reaches. A full draw still needs every
    # site, including those absent from the declaration order used by priors.
    for n in (prior ? sites : drawn)
        selection !== nothing && n ∉ needed && continue
        haskey(fitted, n) || _sfail("prior site `$n` needs an explicit sampling declaration with a generation law")
    end
    for plate in unique(objectid, collect(Base.values(fitted_plates)))
        columns = filter(n -> n in needed && get(fitted_plates, n, nothing) === plate,
            _draw_plate_columns(_plate_loop(plate)))
        isempty(columns) && continue
        cell = _draw_plate_cell(plate, columns, src.mod, names, rng, cells; member_rng, paths)
        rows = _draw_plate_records!(plates, cell, columns, cells)
        # One label for every cell: an error is not caught per cell.
        prior || _draw_label!(labels, rows, columns, quantities, paths)
    end
    lines = _draw_lines(outputs, union(names, keys(plates), keys(scans))) do n
        valueof(n, inputs, n -> error("internal: plate column `$n` has no cell"))
    end
    sizes = prior ? Pair{LayoutEntry,Tuple}[] :
        _drawn_sizes(plan, layout, Set{Symbol}(first(line.args) for line in lines))
    isempty(labels) || (lines = Expr[_draw_named(line, labels) for line in lines])
    result = Expr(:tuple, Expr(:parameters, (Expr(:kw, n, n) for n in outputs)...))
    values = NamedTuple{Tuple(inputs)}(Tuple(_draw_input(plan, n) for n in inputs))
    bundle = data
    if !isempty(cells)
        bundle = gensym(:bindings)
        values = (; data=values, cells=Tuple(
            ReactiveKernels._ArrayFunction(ReactiveKernels.compile(last(cell))) for cell in cells))
        pushfirst!(lines,
            Expr(:(=), data, Expr(:., bundle, QuoteNode(:data))),
            (Expr(:(=), first(cell), Expr(:ref, Expr(:., bundle, QuoteNode(:cells)), k))
             for (k, cell) in enumerate(cells))...)
    end
    stream = rng
    if with_logdensity
        stream = gensym(:stream)
        pushfirst!(lines, Expr(:(=), rng, Expr(:call, GlobalRef(@__MODULE__, :_ScoredDraw), stream)))
        result = Expr(:tuple, Expr(:parameters, Expr(:kw, :values, result),
            Expr(:kw, :logdensity, Expr(:ref, Expr(:., rng, QuoteNode(:logdensity))))))
    end
    arguments = prior ? Expr(:tuple, stream, bundle) : Expr(:tuple, stream, bundle, params, member_rng)
    expr = Expr(:->, arguments, Expr(:block, lines..., result))
    if prior || redraw !== nothing
        # This draws every site, so a site without a draw refuses now.
        refusal = _first_draw_refusal(Expr(:block, expr, (last(cell) for cell in cells)...))
        refusal === nothing || _sfail(refusal)
    end
    compiled = ReactiveKernels.compile(expr)
    program = isempty(cells) ? compiled : ReactiveKernels._ArrayFunction(compiled)
    merge!(paths, layout.name_paths)
    return _NativeDrawQuery{R,with_logdensity,typeof(program),typeof(values),typeof(layout)}(
        program, values, layout, paths, copy(src.generated_sites), _generated_scan_records(src), plan,
        Dict{NTuple{2,Tuple{Vararg{Symbol}}},Any}(), ReentrantLock(),
        selection === nothing ? nothing : collect(Symbol, selection), sizes)
end

function _generated_scan_records(src::_DrawSource)
    scans = (_scan_statement(st) for st in src.draws.args if st isa Expr)
    states = Symbol[first(scan.states) for scan in scans
        if scan !== nothing && _scan_values_name(scan) in src.generated_sites]
    paths = _scan_value_paths!(_scope_name_paths(src.scopes), src.scopes, states)
    held = Set(Symbol(:_ppl_scan_z_, state) for state in states)
    return filter!(pair -> first(pair) in held, paths)
end

"""
    prepare_prior(bound)

Prepare native joint prior generation from a bound authored model. Calling
`q(rng)` returns one constrained NamedTuple of every unobserved sampled site:
the sampler's parameters and the sampled generated quantities. `q(rng, count)`
returns a vector of independent joint realizations. Both use a private copy of
the explicit stream. Pass a draw to `unconstrain(target_layout, draw)` for
replay on a compatible design. Each stochastic dependency is evaluated once.
Draws use the binding's frozen definitions as in [`prepare_generated`](@ref).
"""
prepare_prior(plan::StructuralPlan) = _prepare_draw(plan, Val(:prior))
prepare_prior(bound::RKPPLBoundModel) = prepare_prior(bind_data(bound))

# `retained` is the keyed form's alone. Defined above `prepare_generated`'s
# docstring, which documents the definition right after it.
function _keyed_only(keyed, retained)
    keyed || isempty(retained) || throw(ArgumentError("`retained` declares the keyed " *
        "query's RetainedRows sites; the RNG form takes RetainedRows in the draw"))
    return nothing
end

"""
    prepare_generated(bound; with_logdensity=false)

Prepare the model's generated quantities as a native query. A generated
quantity is an unobserved sampled site whose value reaches no observation and
no density factor, or a definition that reads such a site. The model's
activity analysis finds them when it lowers: no annotation marks them. They
add no sampler coordinate or term to the fitted density. The fitted density
and its gradient compute nothing of them.

Call `q(u, rng)` with packed sampler coordinates, or `q(draw, rng)` with
their constrained NamedTuple. It returns every generated quantity under its
authored name, drawn in dependency order and once per `@plate` cell, using a
copy of the RNG. A model with nothing observed has no coordinates: call
`q(Float64[], rng)`, or use [`prepare_prior`](@ref).

An array parameter that the query reads from `draw` must have its size in this
binding, as for [`unconstrain`](@ref); another size throws. One that the query
does not read may have any size or be left out.

Pass `member_rng = choose` to either call to give each member of a plate
its own stream. For each required `~` or `.~` site directly inside a single
`@plate`, the query calls `choose(site, i)` once per member. `site` is the
symbol from `authored_roles`, including a repeated submodel's dotted path,
and `i` is the plate index. Return a generator to draw the whole value from
a copy of it, or `nothing` to continue on the shared stream. Draws outside
the plate, nested plates and recurrences use the shared stream.

Draws use [`frozen_values`](@ref) supplied at binding for both distribution
arguments and array dimensions. You can omit training inputs used only by
those definitions. A separate read of a training input still needs its value.

A `draw` that also names generated sampled sites supplies their values: the
query reads them, draws the other sites from them and recomputes every
generated definition. The result holds a supplied array itself, not a copy.
A value drawn on one binding, such as a new group's
effect, is reused on another this way. Use [`RetainedRows`](@ref) to supply
selected columns of matching rows. [`authored_roles`](@ref) lists the
generated quantities without drawing them.

With `with_logdensity=true`, each call returns `(; values, logdensity)`.
`values` is the usual draw. `logdensity` sums the normalized log masses and
log densities of the model choices made in this call, on their original
support. A supplied value or computed definition adds nothing. With
[`RetainedRows`](@ref), only the fresh part contributes, conditional on the
retained part. A caller-owned law supplies [`sampling_logdensity`](@ref).

    prepare_generated(bound, names; with_logdensity=false)

Prepare only the generated quantities `names`, each an entry of
`authored_roles(bound).generated`. `q(u, rng)` returns those, and draws and
computes only what they read. A site whose law has no draw, such as one with
an improper `Flat()` density, fails the draw that asks for it; a query that
names neither it nor a quantity reading it does not ask.

A local of a submodel call stands in the call's record, whether the call
samples or computes it: `(Symbol("s.loc"),)` gives `(s = (loc = …,),)`. The
binding `s` of a call selects what a draw without `names` holds under `s`:
the record of the sampled locals, or the value the call returns if it samples
nothing. Such a value and a local of the same call do not fit under one name:
ask for them in two queries.

    prepare_generated(bound[, names]; keyed = true, retained = ())

Draw Normal sites and Gaussian or Student-t rows inside the RK graph with
ReactiveKernels' counter-based random numbers. The query batches over
posterior draws and translates to C++ and JAX. Call
`q(u, keys, position)`. `keys` maps each site [`keyed_sites`](@ref) lists to
an `Int64` key; for a site directly inside one `@plate`, to a vector of
`Int64` keys indexed by the plate's index, one per member; and for an
`eachrow` block of `MvNormalCholesky` or `MvTDistCholesky` rows, to a vector
of `Int64` keys, one per row. `position` is the `Int64` number of the draw.
For fixed inputs, the key and position determine the draw. Entry `j` (column-major,
from 1) of a site's value `x ~ Normal(m, s)` or `x .~ Normal.(m, s)` is
`m + s * z` with `z = random_normal(random_fold(key, position), j - 1)`. Row
`i` of `eachrow(B[1:n, 1:k]) .~ MvNormalCholesky(m, F)` is `m + F * z` with
`z = random_normals(random_fold(key_i, position), 0, k)`; a broadcast law
`MvNormalCholesky.(eachrow(M), Ref(F))` takes row `i`'s location from `M`.
A row of `MvTDistCholesky(nu, m, F)` is `m + sqrt((nu / 2) / g) * F * z` with
the same `z` and `g = random_gamma(random_fold(key_i, position), k, nu / 2)`.
A member's or a row's key draws its member or row alone.

`retained` names `eachrow` sites whose rows each call keeps in part, as
[`RetainedRows`](@ref) does in the RNG form: call
`q(u, keys, position; retained = (; B = RetainedRows(values, rows, columns)))`.
Row `i` keeps `x_r = values[rows[i], columns]` exactly and draws its other
columns, in increasing order, from their Gaussian law given `x_r`:
`m_o + L_or * (L_rr \\ (x_r - m_r)) + L_oo * z`. Here `_r` selects the
retained columns and `_o` the others, `L` is the lower Cholesky factor of
`F * F'` with the retained columns ordered first, and `z` is the standard
normals at the counters `0:k-length(columns)-1` of the row's key. A
`missing` row is drawn whole. For partially retained Student-t rows, supply
`RetainedRows(values, rows, columns; weights)` with one variance multiplier
per fitted row. Row `i` scales `z` by `sqrt(weights[rows[i]])` and draws no
`g`. The batched call
`q(U, keys, positions; retained)` takes one `RetainedRows` for every draw or
a vector of them, one per column of `U`.

The keyed form supports `Normal` and `eachrow` blocks of `MvNormalCholesky`
or `MvTDistCholesky` rows. Preparation refuses other laws by site and law,
and refuses sites in nested plates and recurrences. See the guide `keyed-draws`.
"""
function prepare_generated(plan::StructuralPlan; with_logdensity::Bool = false,
        keyed::Bool = false, retained = ())
    _keyed_only(keyed, retained)
    keyed ? _prepare_keyed(plan, nothing, with_logdensity, retained) :
    _prepare_draw(plan, Val(:generated); with_logdensity)
end
function prepare_generated(plan::StructuralPlan, names; with_logdensity::Bool = false,
        keyed::Bool = false, retained = ())
    _keyed_only(keyed, retained)
    keyed ? _prepare_keyed(plan, collect(Symbol, names), with_logdensity, retained) :
    _prepare_draw(plan, Val(:generated); selection = collect(Symbol, names), with_logdensity)
end
prepare_generated(bound::RKPPLBoundModel; with_logdensity::Bool = false, keyed::Bool = false,
    retained = ()) = prepare_generated(bind_data(bound); with_logdensity, keyed, retained)
prepare_generated(bound::RKPPLBoundModel, names; with_logdensity::Bool = false,
    keyed::Bool = false, retained = ()) =
    prepare_generated(bind_data(bound), names; with_logdensity, keyed, retained)

_draw_values(q, flat) = isempty(q.paths) ? flat :
    _scope_namedtuple(Any[(get(q.paths, name, (name,)), value) for (name, value) in pairs(flat)])

_prior_draw(q, rng) = _draw_values(q, q.program(rng, q.inputs))
(q::_NativeDrawQuery{:prior})(rng) = _prior_draw(q, copy(rng))
function (q::_NativeDrawQuery{:prior})(rng, count::Integer)
    count >= 0 || throw(ArgumentError("draw count must be nonnegative"))
    stream = copy(rng)
    return map(_ -> _prior_draw(q, stream), 1:count)
end
(q::_NativeDrawQuery{:generated})(u::AbstractVector, rng; member_rng = nothing) =
    q(constrain(q.layout, u), rng; member_rng)
# A generated site's value in a supplied draw, by the name a draw returns it
# under or the one `constrain` does.
function _supplied_site(q, draw, n)
    value = _scope_lookup(draw, get(q.paths, n, (n,)))
    value === _MISSING_SCOPED_VALUE && haskey(q.records, n) || return value
    return _scope_lookup(draw, q.records[n])
end
_retained_count(x) = Int(x isa RetainedRows)
_retained_count(x::NamedTuple) = sum(_retained_count, values(x); init=0)
function (q::_NativeDrawQuery{:generated,Scored})(draw::NamedTuple, rng; member_rng = nothing) where {Scored}
    given = Tuple(n for n in q.sites if _supplied_site(q, draw, n) !== _MISSING_SCOPED_VALUE)
    values = NamedTuple{given}(Tuple(_supplied_site(q, draw, n) for n in given))
    partial = Tuple(n for n in given if values[n] isa RetainedRows)
    length(partial) == _retained_count(draw) || throw(ArgumentError(
        "RetainedRows must name a generated sampled site, not a fitted value or definition"))
    isempty(given) && return _generated_draw(q, draw, (;), rng, member_rng)
    variant = lock(q.lock) do
        get!(() -> _prepare_draw(q.plan, Val(:generated); given, partial,
            selection = q.selection, with_logdensity = Scored), q.variants, (given, partial))
    end
    return _generated_draw(variant, draw, values, rng, member_rng)
end
_generated_result(q, result) = _draw_values(q, result)
_generated_result(q::_NativeDrawQuery{:generated,true}, result) =
    (; values = _draw_values(q, result.values), result.logdensity)
function _generated_draw(q, draw, given, rng, member_rng)
    values = merge(_flat_draw_values(q.layout, draw), given)
    _check_drawn_sizes(q, draw, values)
    return _generated_result(q, q.program(copy(rng), q.inputs, values, member_rng))
end

function _authored_outputs(plan::StructuralPlan, query)
    src = plan.draw_source
    src === nothing && throw(ContractValidationError(
        "[$query] the plan has no authored `@rkppl` program to read " *
        "(it was not lowered by `lower_rkppl`)"))
    return src, _authored_outputs(src.model, src.scopes)
end
function _authored_outputs(program::Expr, scopes)
    paths = _scope_name_paths(scopes)
    order = _authored_names!(Symbol[], Dict{Symbol,Any}(), program.args)
    return [n => _draw_site_name(paths, n) for n in order
        if haskey(paths, n) || !_internal_name(n)]
end

"""
    authored_roles(source) -> (; observed, fitted, generated, unreached)

The role of each name the model's author wrote, in authoring order, as the
model's activity analysis found it when the model lowered:

- `observed`: the sampled sites the caller conditioned on.
- `fitted`: the names a likelihood term reaches through any chain of values:
  the sampler's parameters and the definitions between them and the terms.
  A site that `lower_rkppl(…; keep)` names and what it reads are listed here
  too.
- `generated`: the generated quantities, which [`prepare_generated`](@ref)
  draws: the sampled sites that reach no likelihood term and the definitions
  that read one of them.
- `unreached`: the definitions that no likelihood term reads and that read no
  draw. A query computes one when it asks for it.

A likelihood term is an observation's law, a law on a value another statement
gives, or a restriction whose mass depends on a value the model samples. A
name a submodel holds is listed by its author path (`Symbol("z.x")`). A
response the call `z ~ sm(…)` observes is listed as `z`, its name in the
`:pointwise` query, whatever `sm` calls the value it returns. `source` is a
bound plan or a binding. Nothing is built or drawn.
"""
function authored_roles(plan::StructuralPlan)
    src, outputs = _authored_outputs(plan, :authored_roles)
    pick(names) = (set = Set{Symbol}(names); Symbol[name for (n, name) in outputs if n in set])
    # A returned local that observes a response shares the identifier of its
    # call's binding, which is the name the caller conditioned on.
    responses = Dict{Symbol,Symbol}(s.binding => Symbol(join(s.path, '.')) for s in src.scopes)
    observed = Symbol[get(responses, n, name) for (n, name) in outputs if n in src.observed]
    return (; observed, fitted = pick(src.fitted),
        generated = pick(src.generated), unreached = pick(src.unreached))
end
authored_roles(bound::RKPPLBoundModel) = authored_roles(bind_data(bound))

# The generated sampled sites by the names a draw holds them under: the
# authored ones in author order, then the values of each recurrence that no
# authored name holds.
_generated_sampled_outputs(src::_DrawSource, outputs) =
    _generated_sampled_outputs(src.generated_sites, src.draws, src.scopes, outputs)
function _generated_sampled_outputs(sites, program::Expr, scopes, outputs)
    sampled = Set(sites)
    named = Pair{Symbol,Symbol}[pair for pair in outputs if first(pair) in sampled]
    held = Set{Symbol}()
    for st in program.args
        loop = _plate_loop(st)
        if loop === nothing
            scan = _scan_statement(st)
            scan !== nothing && _scan_series(scan) && push!(held, _scan_values_name(scan))
            continue
        end
        foreach(p -> union!(held, _cell_scan_sites(_scan_statement(first(p)))), _cell_series_scans(loop))
    end
    paths = _scope_name_paths(scopes)
    append!(named, (n => _draw_site_name(paths, n) for n in sites
        if _internal_name(n) && !(n in held) && !any(p -> first(p) === n, named)))
    return named
end

"""
    generated_sampled_sites(source) -> Vector{Symbol}

List the sampled sites in the `generated` group of [`authored_roles`](@ref)
in author order. This includes omitted responses and uses dotted names for
submodel draws, such as `Symbol("s.offset")`. Definitions and computed return
values are excluded.

A recurrence that samples its one array at every entry, `z[t] ~ …` or
`z[p][t] ~ …` in a `@plate` cell, is listed as `z`, also when its step first
computes a local such as `gap = time[t] - time[t - 1]`. No authored name holds the
sampled values of another recurrence, such as `h[t] = phi * h[t - 1] + e` with
`e ~ …`. The list ends with the names a draw returns these values under.
Supply all of one recurrence's values to [`prepare_generated`](@ref), or none.

Pass a bound model or structural plan. The query uses activity analysis
without running the generator. Use [`generated_dependents`](@ref) to find
which later draws and definitions read a site.
"""
function generated_sampled_sites(plan::StructuralPlan)
    src, outputs = _authored_outputs(plan, :generated_sampled_sites)
    return Symbol[name for (_, name) in _generated_sampled_outputs(src, outputs)]
end
generated_sampled_sites(bound::RKPPLBoundModel) = generated_sampled_sites(bind_data(bound))

"""
    generated_dependents(source, sites) -> Vector{Symbol}

List the generated quantities that read a draw in `sites`, directly or through
other definitions and draws. For example, if `y ~ Normal(b, 1)` and
`z = 2 * y` are generated, both depend on a generated draw of `b`.

Pass a bound model or structural plan and one generated sampled site or a
collection of them, using the symbols of [`generated_sampled_sites`](@ref), including
dotted submodel names. Each dependent appears once in author order. The
requested sites themselves are excluded. This follows the reads found during
activity analysis without building a kernel or drawing values.
"""
function generated_dependents(plan::StructuralPlan, sites)
    src, outputs = _authored_outputs(plan, :generated_dependents)
    lookup = Dict(name => n for (n, name) in _generated_sampled_outputs(src, outputs))
    seeds = Set{Symbol}()
    for name in (sites isa Symbol ? (sites,) : sites)
        haskey(lookup, name) || throw(ArgumentError(
            "`$name` is not a generated sampled site of this model"))
        push!(seeds, lookup[name])
    end
    # Visit a statement once even when several of its inputs are reached.
    # Local names stay qualified by their plate until the final projection.
    queue = collect(_ActivityKey, seeds)
    reached = Set{_ActivityKey}(seeds)
    visited = Base.IdSet{Vector{_ActivityKey}}()
    while !isempty(queue)
        for written in get(src.generated_readers, pop!(queue), ())
            written in visited && continue
            push!(visited, written)
            for o in written
                o in reached && continue
                push!(reached, o)
                push!(queue, o)
            end
        end
    end
    return Symbol[name for (n, name) in outputs if n in reached && !(n in seeds)]
end
generated_dependents(bound::RKPPLBoundModel, sites) =
    generated_dependents(bind_data(bound), sites)

function ReactiveKernels.code_expr(q::_NativeDrawQuery)
    f = q.program
    return ReactiveKernels._program_expression(f isa ReactiveKernels._ArrayFunction ? f.native : f)
end
