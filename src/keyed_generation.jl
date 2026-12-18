# ── Keyed generated quantities ─────────────────────────────────────────
#
# `prepare_generated(bound, names; keyed = true)` draws the generated Normal
# sites that `names` read inside the RK graph, from ReactiveKernels'
# counter-based random numbers (`random_fold`, `random_normal`,
# `random_normals`; RK `docs/src/random.md`). The query is an RK program, so
# it batches over posterior draws and translates to C++ with the binding's
# other entries (BRM decision `0sce9rm`).
#
# Lowering the binding's model again under a keyed request rewrites each
# needed generated `~` or `.~` of a `Normal` into a definition that reads the
# site's key and the draw's position, keeps the generated definitions the
# selection reads, and leaves out every other generated statement
# (`_keyed_program`). A key and the position are definitions of their own,
# which the query takes as given values (`have`), as a cut does: they stay
# inputs of the native query and of the C++ entry, and nothing computes them
# from the data.

# The draws of one site at one position are standard normals at the counters
# 0, 1, ... of the site's key folded with the position, in column-major order.
@traceable _keyed_normal(key, position, location, scale) =
    location + scale * random_normal(random_fold(key, position), 0)
@traceable _keyed_normal_vector(key, position, n, location, scale) =
    location .+ scale .* random_normals(random_fold(key, position), 0, n)
@traceable _keyed_normal_matrix(key, position, m, n, location, scale) =
    location .+ scale .* reshape(random_normals(random_fold(key, position), 0, m * n), m, n)
# A dotted law without declared axes draws one entry per law of its
# broadcast, as `_draw_elements` does, or one value for a single law.
@traceable _keyed_normal_like(key, position, location::Real, scale::Real) =
    _keyed_normal(key, position, location, scale)
@traceable function _keyed_normal_like(key, position, location, scale)
    n = max(length(location), length(scale))
    return location .+ scale .* random_normals(random_fold(key, position), 0, n)
end

# The given values' definitions. The query supplies each, so their values
# only type the program.
_keyed_key() = 0
_keyed_member_keys() = Int[]
_keyed_position() = 0

const _KEYED_GIVEN = (:_keyed_key, :_keyed_member_keys, :_keyed_position)
_keyed_given_head(f::Symbol) = f in _KEYED_GIVEN
_keyed_given_head(f::GlobalRef) = f.mod === @__MODULE__() && f.name in _KEYED_GIVEN
_keyed_given_head(f::Expr) = Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode &&
    f.args[2].value isa Symbol && f.args[2].value in _KEYED_GIVEN
_keyed_given_head(f) = false
# A definition of a given value of a keyed query: a call of one of the
# functions above, which read nothing.
_keyed_given(ex) = Meta.isexpr(ex, :call, 1) && _keyed_given_head(ex.args[1])

const _KEYED_POSITION = :_rkppl_position
_keyed_port(prefix, site::Symbol) = Symbol(prefix, replace(String(site), '.' => "__"))

# A keyed lowering in progress: the generated quantities asked for, by the
# names `authored_roles` lists, and what `_draw_source` records of the sites
# it keys, in statement order.
mutable struct _KeyedRequest
    selection::Union{Nothing,Vector{Symbol}}
    sites::Vector{NamedTuple{(:site, :name, :port, :members),Tuple{Symbol,Symbol,Symbol,Bool}}}
    outputs::Vector{Symbol}
    applied::Int
end
_KeyedRequest(selection) = _KeyedRequest(selection,
    NamedTuple{(:site, :name, :port, :members),Tuple{Symbol,Symbol,Symbol,Bool}}[], Symbol[], 0)

const _KEYED_LOWERING = :_rkppl_keyed_lowering
_keyed_request() = get(task_local_storage(), _KEYED_LOWERING, nothing)::Union{Nothing,_KeyedRequest}

# How to lower a plan's model again: `r()` returns the unbound plan, lowered as
# the original call lowered it. A deep copy of the plan copies the recipe as it
# copies the plan's other code: the modules the source resolves in are shared,
# and the data the call captured are copied with the plan's own, so a copy
# still owns its data (`deepcopy` itself refuses a module).
struct _KeyedRelower{F}
    lower::F
end
(r::_KeyedRelower)() = r.lower()
Base.deepcopy_internal(r::_KeyedRelower, stackdict::IdDict) =
    _KeyedRelower(ReactiveKernels._deepcopy_code_fields(r.lower, stackdict))

# Keep a lowering's recipe with its draws, so that a keyed query can lower the
# same model again. A keyed lowering records none.
function _with_keyed_lowering(relower, plan::StructuralPlan)
    src = getfield(plan, :draw_source)
    (src === nothing || _keyed_request() !== nothing) && return plan
    return _with(plan; draw_source = _DrawSource(src.model, src.mod, src.inputs, src.observed,
        src.scopes, src.generated, src.generated_sites, src.generated_readers, src.draws,
        src.fitted, src.unreached, src.scoped_edits, src.bindings, _KeyedRelower(relower)))
end

# The model a recipe lowers again, without the original's builds: a keyed
# lowering shares none of its caches, and the plan does not keep them alive.
_keyed_model(m::RKPPLModel) = RKPPLModel(m.ast, m.mod, m.fixed, m.rewrites, m.conditioned,
    m.documentation, m.marginalized, m.chains, m.marginal_values, _ModelBuilds(), m.bindings)

# The refusal of a site the keyed form does not draw, by its name and law.
_keyed_refusal(site, reason) = throw(ArgumentError("keyed draw at `$site`: $reason; " *
    "`prepare_generated(bound, names)` draws it from an RNG"))

_keyed_law_name(rhs) =
    Meta.isexpr(rhs, :if) ? "a conditional law" :
    (Meta.isexpr(rhs, :call) || _is_dotted_call(rhs)) ?
        "`" * sprint(Base.show_unquoted, first(rhs.args)) * "`" :
    "`" * sprint(Base.show_unquoted, rhs) * "`"

# `(location, scale)` of a `Normal` law, dotted or not, or a refusal.
function _keyed_normal_arguments(rhs, site)
    dotted = _is_dotted_call(rhs)
    ok = (Meta.isexpr(rhs, :call) || dotted) && first(rhs.args) === :Normal
    ok || _keyed_refusal(site, "$(_keyed_law_name(rhs)) has no ReactiveKernels draw; " *
        "the keyed form draws `Normal` laws")
    args = dotted ? rhs.args[2].args : rhs.args[2:end]
    any(a -> Meta.isexpr(a, (:parameters, :kw)), args) && _keyed_refusal(site,
        "`Normal` takes its location and scale by position in the keyed form")
    length(args) <= 2 || _keyed_refusal(site, "`Normal` takes a location and a scale")
    location = length(args) >= 1 ? args[1] : 0.0
    scale = length(args) == 2 ? args[2] : 1.0
    return location, scale
end

# The definition drawing the generated sample `st` at `site` (its name `name`)
# from `key`, at the position the program reads. `index` is the loop variable
# of the one plate the statement is in, or `nothing`.
function _keyed_definition(st, name::Symbol, site::Symbol, key, index)
    body = _unwrap_trivia(st)
    lhs, rhs = body.args[2], body.args[3]
    location, scale = _keyed_normal_arguments(rhs, site)
    position = _KEYED_POSITION
    helper(f, args...) = Expr(:call, GlobalRef(@__MODULE__, f), args...)
    broadcast = _is_broadcast_sample(body)
    if index !== nothing
        Meta.isexpr(lhs, :ref, 2) && lhs.args[1] === name && lhs.args[2] === index ||
            _keyed_refusal(site, "the keyed form draws `$name[$index]` of a plate's cell, " *
                "one entry per member")
        draw = broadcast ? :_keyed_normal_like : :_keyed_normal
        return Expr(:(=), lhs, helper(draw, Expr(:ref, key, index), position, location, scale))
    end
    if lhs isa Symbol
        draw = broadcast ? :_keyed_normal_like : :_keyed_normal
        return Expr(:(=), lhs, helper(draw, key, position, location, scale))
    end
    Meta.isexpr(lhs, :ref) && lhs.args[1] === name && broadcast || _keyed_refusal(site,
        "the keyed form draws a whole `Normal` event or a declared vector or matrix of them")
    axes = lhs.args[2:end]
    lengths = Any[Expr(:call, :length, a) for a in axes]
    length(axes) == 1 && return Expr(:(=), name,
        helper(:_keyed_normal_vector, key, position, lengths[1], location, scale))
    length(axes) == 2 && return Expr(:(=), name,
        helper(:_keyed_normal_matrix, key, position, lengths..., location, scale))
    _keyed_refusal(site, "the keyed form draws vectors and matrices of `Normal` entries, " *
        "not arrays of $(length(axes)) axes")
end

# The plates that enclose each statement, outermost first.
function _keyed_plates!(out::IdDict{Any,Any}, st, loops::Tuple)
    loop = _plate_loop(st)
    loop === nothing && return (out[st] = loops; out)
    foreach(s -> _keyed_plates!(out, s, (loops..., loop)), loop.args[2].args)
    return out
end

# The fitted program of a keyed lowering: `ast` with each generated `Normal`
# sample that the request's outputs read as a keyed definition, the generated
# definitions they read, and no other generated statement; the given values'
# definitions come first. Records the keyed sites and outputs in `request`.
# Returns the program and the generated names it keeps.
function _keyed_program(request::_KeyedRequest, roles, ast::Expr, source::_DrawSource)
    request.applied += 1
    paths = _scope_name_paths(source.scopes)
    outputs = _generated_outputs(source, request.selection)
    append!(request.outputs, outputs)
    statements = roles.statements
    writers = Dict{_ActivityKey,Vector{Int}}()
    for (k, s) in enumerate(statements)
        roles.generated[k] || continue
        foreach(o -> push!(get!(() -> Int[], writers, o), k), s.outputs)
    end
    # Every generated statement the outputs read, through any chain of values.
    needed = falses(length(statements))
    wanted = Set{Symbol}(outputs)
    queue = Int[k for (k, s) in enumerate(statements)
        if roles.generated[k] && any(o -> o isa Symbol && o in wanted, s.outputs)]
    followed = Set{_ActivityKey}()
    while !isempty(queue)
        k = pop!(queue)
        needed[k] && continue
        needed[k] = true
        for r in statements[k].reads
            r in followed && continue
            push!(followed, r)
            foreach(w -> needed[w] || push!(queue, w), get(writers, r, ()))
        end
    end
    plates = IdDict{Any,Any}()
    foreach(st -> _keyed_plates!(plates, st, ()), ast.args)
    replacement = IdDict{Any,Any}()
    given = Expr[]
    kept = Set{Symbol}()
    for (k, s) in enumerate(statements)
        roles.generated[k] || continue
        if !needed[k]
            replacement[s.raw] = nothing
            continue
        end
        foreach(o -> o isa Symbol && push!(kept, o), s.outputs)
        s.kind === :sample || continue
        name = only(o for o in s.outputs if o isa Symbol)
        site = _draw_site_name(paths, name)
        _scan_statement(s.raw) === nothing || _keyed_refusal(site,
            "the keyed form does not draw a recurrence's sites yet")
        loops = get(plates, s.raw, ())
        length(loops) <= 1 || _keyed_refusal(site,
            "the keyed form draws inside one `@plate`, not nested plates")
        members = length(loops) == 1
        port = _keyed_port(members ? "_rkppl_member_keys_" : "_rkppl_key_", site)
        _mentions_symbol(ast, port) && _sfail("keyed draw at `$site`: the internal name " *
            "$port is already used by the model")
        index = members ? first(loops).args[1].args[1] : nothing
        replacement[s.raw] = _keyed_definition(s.raw, name, site, port, index)
        push!(request.sites, (; site, name, port, members))
        push!(given, Expr(:(=), port, Expr(:call,
            GlobalRef(@__MODULE__, members ? :_keyed_member_keys : :_keyed_key))))
    end
    _mentions_symbol(ast, _KEYED_POSITION) && _sfail("the keyed form's internal name " *
        "$(_KEYED_POSITION) is already used by the model")
    pushfirst!(given, Expr(:(=), _KEYED_POSITION,
        Expr(:call, GlobalRef(@__MODULE__, :_keyed_position))))
    fitted = _map_program(st -> haskey(replacement, st) ? replacement[st] : st, ast)
    return Expr(:block, given..., fitted.args...), kept
end

# ── The query ──────────────────────────────────────────────────────────

struct _KeyedDrawQuery{K}
    # The keyed binding: the same model, data and coordinates as the binding
    # the query was prepared from, with the selection's draws in its graph.
    plan::StructuralPlan
    built::NamedTuple
    prepared::K
    # The sites in key order: authored name, given value, and whether the
    # value is one key per plate member.
    sites::Vector{NamedTuple{(:site, :name, :port, :members),Tuple{Symbol,Symbol,Symbol,Bool}}}
    # The generated quantities returned, by their graph names, and the author
    # paths of submodel locals among them.
    want::Tuple
    paths::Dict{Symbol,Tuple{Vararg{Symbol}}}
    batched::Base.RefValue{Any}
end

# The given values of a keyed entry, in the order the query and the C++ entry
# take them: the sites' keys, then the position.
_keyed_have(q::_KeyedDrawQuery) = (Symbol[s.port for s in q.sites]..., _KEYED_POSITION)

"""
    keyed_sites(q) -> Vector{Pair{Symbol,Symbol}}

The sites a keyed generated query ([`prepare_generated`](@ref) with
`keyed = true`) draws, in the order its C++ entry takes their keys: each
`site => :site` takes one `Int64` key, and each `site => :members`, a site
directly inside one `@plate`, takes a vector of `Int64` keys indexed by the
plate's index. `site` is the name `authored_roles` lists.
"""
keyed_sites(q::_KeyedDrawQuery) = [s.site => (s.members ? :members : :site) for s in q.sites]

function _prepare_keyed(plan::StructuralPlan, selection, with_logdensity::Bool)
    with_logdensity && throw(ArgumentError("a keyed generated query has no " *
        "`with_logdensity`; the RNG form scores its draws"))
    isbound(plan) || _sfail("bind the model inputs before preparing a draw")
    src = plan.draw_source
    src === nothing && _sfail("native generation needs the sampling declarations of an authored RKPPL program")
    relower = src.relower
    relower === nothing && throw(ArgumentError("this binding has no keyed generated " *
        "query: lower the model with `lower_rkppl` or a model call"))
    # Refuse an unknown name before lowering again.
    _generated_outputs(src, selection, plan)
    request = _KeyedRequest(selection === nothing ? nothing : collect(Symbol, selection))
    # The keyed program names its generated values from its own source, so its
    # types never meet the fitted program's (`ReactiveKernels._kernel_gensym`).
    keyed = ReactiveKernels._with_kernel_names(
            Expr(:block, QuoteNode(:_rkppl_keyed), src.model)) do
        task_local_storage(_KEYED_LOWERING, request) do
            relower()
        end
    end::StructuralPlan
    request.applied == 1 || error("a keyed lowering rewrote $(request.applied) programs")
    # The same data, under the names the caller bound them by. A captured
    # callable is a typed port, not data: the keyed lowering has its own
    # (`_capture_arguments`), from the bindings it lowered with.
    frozen = plan.frozen
    ports = _capture_arguments(plan)
    columns = Dict{Symbol,Any}(k => v for (k, v) in pairs(entry_data(plan; derived = false))
        if !haskey(frozen.values, k) && !haskey(ports, k))
    bound = bind_data(keyed, columns; frozen, response_cell_ranks = _binding_cell_ranks(plan))
    built = build_kernel(bound)
    original = coordinate_names(assign_layout(plan))
    coordinate_names(built.layout) == original || error("the keyed program's coordinates " *
        "differ from the binding's")
    want = Tuple(request.outputs)
    have = (_query_have(bound)..., (s.port for s in request.sites)..., _KEYED_POSITION)
    prepared = _prepare_cached(bound, built.spec; have, want, bound = _query_bound(bound))
    return _KeyedDrawQuery(bound, built, prepared, request.sites, want,
        _scope_name_paths(src.scopes), Ref{Any}(nothing))
end

_keyed_value(s, keys) = haskey(keys, s.site) ? keys[s.site] : throw(ArgumentError(
    "the keyed query needs a key for `$(s.site)`" * (s.members ? ", one per member" : "")))
_keyed_argument(s, key::Integer) = s.members ? throw(ArgumentError(
    "`$(s.site)` is drawn per member of its plate: give a vector of keys")) : Int64(key)
_keyed_argument(s, keys::AbstractVector{<:Integer}) = s.members ? Vector{Int64}(keys) :
    throw(ArgumentError("`$(s.site)` is drawn once: give one key"))
_keyed_argument(s, key) = throw(ArgumentError("the key of `$(s.site)` is an integer" *
    (s.members ? " per member" : "") * ", got $(typeof(key))"))

_keyed_arguments(q, keys) = Any[_keyed_argument(s, _keyed_value(s, keys)) for s in q.sites]

function _keyed_result(q::_KeyedDrawQuery, values)
    flat = values isa NamedTuple ? values : NamedTuple{q.want}(values isa Tuple ? values : (values,))
    return isempty(q.paths) ? flat :
        _scope_namedtuple(Any[(get(q.paths, n, (n,)), v) for (n, v) in pairs(flat)])
end

function (q::_KeyedDrawQuery)(u::AbstractVector{<:Real}, keys, position::Integer)
    values = q.prepared(Vector{Float64}(u), _keyed_arguments(q, keys)..., Int64(position))
    return _keyed_result(q, values)
end

# ── C++ ────────────────────────────────────────────────────────────────
# A keyed query's entry is the cut of its program at the keys and the
# position (`have`): it takes `unconstrained`, the data and what the data
# entry prepares, then the keys in `keyed_sites` order and the position.

_keyed_wants(q::_KeyedDrawQuery) =
    NamedTuple{Tuple(_keyed_port("", _draw_site_name(q.paths, n)) for n in q.want)}(q.want)

ReactiveKernels.cpp_source(q::_KeyedDrawQuery; name = :generated, runtime = :portable) =
    ReactiveKernels.cpp_source(q.built, q.plan; want = _keyed_wants(q), name, runtime,
        have = _keyed_have(q))
ReactiveKernels.cpp_header(q::_KeyedDrawQuery; kwargs...) =
    ReactiveKernels.cpp_header(ReactiveKernels.cpp_source(q; kwargs...))
ReactiveKernels.cpp_entry(q::_KeyedDrawQuery; name = :generated) =
    ReactiveKernels.cpp_entry(q.built, q.plan; want = _keyed_wants(q), name,
        have = _keyed_have(q))
entry_data(q::_KeyedDrawQuery; kwargs...) = entry_data(q.built, q.plan; kwargs...)

# Posterior draws as the columns of `U`, each at its own position: the
# program vectorized over the coordinates and the position, once per query.
function (q::_KeyedDrawQuery)(U::AbstractMatrix{<:Real}, keys,
        positions::AbstractVector{<:Integer})
    size(U, 2) == length(positions) || throw(DimensionMismatch("the keyed query takes " *
        "one position per column of draws: $(size(U, 2)) columns, $(length(positions)) positions"))
    batch = q.batched[]
    if batch === nothing
        batch = q.batched[] = ReactiveKernels.vectorize(q.prepared;
            batched = (:unconstrained, _KEYED_POSITION))
    end
    values = batch(Matrix{Float64}(U), _keyed_arguments(q, keys)..., Vector{Int64}(positions))
    return _keyed_result(q, values)
end
