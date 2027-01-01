# ── Posterior-predictive draws ─────────────────────────────────────────
#
# The graph computes, for every observation, the arguments of the law it is
# drawn from: a value of the parameters and the design like any other, with
# no randomness in it. The draw happens at the query boundary, in ordinary
# Julia: `sampling_draw` draws each reconstructed law. For built-ins the
# Distributions.jl extension uses `rand(rng, law)` (user decision
# `ReactiveKernels:snag.predictive-rng-f-f51c6561/decisions/2026-10-21T10-08-19-848-05ameuz`,
# option 1; generation may reuse Distributions.jl, principle `0vu7yfd`).
# No RNG enters an RK kernel, and the sampler's coordinates, density and
# gradients are untouched: the law node is a separate WANT.

_law_name(label::Symbol) = Symbol(:_ppl_law_, label)

const _PREDICTIVE_RESPONSE_PREFIX = "_ppl_predictive_response_"
_predictive_response_node(name::Symbol) = Symbol(_PREDICTIVE_RESPONSE_PREFIX, name)
_is_predictive_response_node(name::Symbol) = startswith(string(name), _PREDICTIVE_RESPONSE_PREFIX)
_is_predictive_response_node(::Any) = false
function _predictive_response_name(node::Symbol)
    s = string(node)
    startswith(s, _PREDICTIVE_RESPONSE_PREFIX) || return nothing
    return Symbol(s[ncodeunits(_PREDICTIVE_RESPONSE_PREFIX)+1:end])
end

_is_logpdf_call(ex) = Meta.isexpr(ex, :call) && ex.args[1] isa Expr &&
    ex.args[1].head === :. && ex.args[1].args[2] == QuoteNode(:logpdf)
_has_logpdf_call(ex) = ex isa Expr && ex.head !== :(->) &&
    (_is_logpdf_call(ex) || any(_has_logpdf_call, ex.args))
_is_minus_infinity(ex) = ex == -Inf || ex == :(-Inf)

# Matches `_normalized_density`'s lazy `-Inf` guard (`d == -Inf ? -Inf : d + corr`)
# when `corr` adds a truncation mass without another `logpdf` call.
function _is_normalized_density_guard(ex, name::Symbol)
    Meta.isexpr(ex, :if, 3) || return false
    cond, a, b = ex.args
    Meta.isexpr(cond, :call, 3) && cond.args[1] === :(==) &&
        cond.args[2] === name && _is_minus_infinity(cond.args[3]) || return false
    _is_minus_infinity(a) || return false
    Meta.isexpr(b, :call, 3) && _symbol_in(b.args[1], (:+, :-)) &&
        b.args[2] === name && !_has_logpdf_call(b.args[3])
end

# The RK distribution object whose `logpdf` IS the cell's density at the
# response `y`, or `nothing`. The density may sit inside support guards
# (`cond ? density : -Inf`), the clamp law's tail arms (`y <= lo ?
# log(cdf(lo)) : density`) and, for truncation, minus the log mass inside the
# bounds (directly or behind `_normalized_density`'s lazy `-Inf` guard): the
# evidence algebra of `evidence.jl`. A density that computes anything else with
# the object's `logpdf` (a hurdle, a mixture, a weight) has no such object, so
# it is not drawn from one.
function _endpoint_density(ex, y::Symbol, kind::Symbol)
    ex isa Expr || return nothing
    if Meta.isexpr(ex, :block)
        body = filter(a -> !(a isa LineNumberNode), ex.args)
        if kind === :truncated && length(body) == 2 && Meta.isexpr(body[1], :(=), 2)
            lhs = body[1].args[1]
            if lhs isa Symbol && _is_normalized_density_guard(body[2], lhs)
                return _endpoint_density(body[1].args[2], y, kind)
            end
        end
        length(body) == 1 || return nothing
        return _endpoint_density(only(body), y, kind)
    elseif _is_logpdf_call(ex)
        length(ex.args) == 2 && y in _statement_value_reads!(Set{Symbol}(), ex.args[2]) ||
            return nothing
        return ex.args[1].args[1]
    elseif Meta.isexpr(ex, :if, 3)
        a, b = ex.args[2], ex.args[3]
        # One arm is the density; the other ends the cell without it (an
        # impossible observation, or a censored tail's mass).
        terminal(arm) = _is_minus_infinity(arm) || arm == 0.0 || !_has_logpdf_call(arm)
        terminal(b) && return _endpoint_density(a, y, kind)
        terminal(a) && return _endpoint_density(b, y, kind)
        return nothing
    elseif kind === :truncated && Meta.isexpr(ex, :call, 3) && ex.args[1] === :- &&
            !_has_logpdf_call(ex.args[3])
        return _endpoint_density(ex.args[2], y, kind)
    end
    return nothing
end

# A cell over a converted value (`_with_converted_arm`) states its law twice:
# over the converted value in the arm its test selects, and over the
# link-space input in the other. The test reads a generated converted value
# (`_ppl_cv_…`), as a plate argument or as a statement of the cell, which
# names such a branch. Both arms are one law, so a reader of the cell's law
# takes the link-space arm: it holds wherever the cell does, and it is the
# cell a predictor per row has.
_converted_cell_arguments(params::Vector, lanes::Vector) = Set{Symbol}(p for (p, lane) in zip(params, lanes)
    if p isa Symbol && _is_converted_name(_cell_argument_name(lane)))
_link_space_arms(ex, converted::Set{Symbol}) = ex
function _link_space_arms(ex::Expr, converted::Set{Symbol})
    isempty(converted) && return ex
    if Meta.isexpr(ex, :if, 3)
        reads = _statement_value_reads!(Set{Symbol}(), ex.args[1])
        any(name -> name in converted || _is_converted_name(name), reads) &&
            return _link_space_arms(ex.args[3], converted)
    end
    return Expr(ex.head, Any[_link_space_arms(a, converted) for a in ex.args]...)
end

# An RK distribution object's construction, as a named tuple of its
# arguments tagged with the object's name: `normal(loc, s)` gives
# `(law = Val{:normal}(), _1 = loc, _2 = s)`, `poisson(; log_rate = eta)`
# gives `(law = Val{:poisson}(), log_rate = eta)`. A value the extension maps
# to a Distributions.jl law.
function _law_fields(X)
    Meta.isexpr(X, :call) || return nothing
    ctor = X.args[1]
    name = ctor isa GlobalRef ? ctor.name : ctor isa Symbol ? ctor : return nothing
    tag = Expr(:call, Expr(:curly, GlobalRef(Base, :Val), QuoteNode(name)))
    fields = Any[Expr(:(=), :law, tag)]
    position = 0
    for a in X.args[2:end]
        if Meta.isexpr(a, :parameters)
            for kw in a.args
                Meta.isexpr(kw, :kw, 2) || return nothing
                push!(fields, Expr(:(=), kw.args[1], kw.args[2]))
            end
        elseif Meta.isexpr(a, :kw, 2)
            push!(fields, Expr(:(=), a.args[1], a.args[2]))
        else
            position += 1
            push!(fields, Expr(:(=), Symbol(:_, position), a))
        end
    end
    return fields
end

# The statements of `stmts` the last one needs, in order, and every name
# they read.
function _needed_statements(stmts::Vector{Expr})
    target = stmts[end]
    needed = _statement_value_reads!(Set{Symbol}(), target.args[2])
    keep = Expr[target]
    for st in reverse(stmts[1:end-1])
        names = _assigned_names(st)
        (isempty(names) || isempty(intersect(names, needed))) && continue
        pushfirst!(keep, st)
        _statement_value_reads!(needed, st.args[2])
    end
    return keep, needed
end

# A response whose observations have no single law to draw from.
_law_refused(r::LikelihoodSpec) = r.weights !== nothing || r.mi_jobs !== nothing ||
    r.family === MixtureFam || r.evidence.kind === :interval_censored

# The law plate of a response, read off its pointwise density plate: the same
# plate without the response's own input, whose cell keeps the cell
# statements the distribution object's arguments need and returns those
# arguments (`_law_fields`), with the evidence bounds. Returns `nothing` when
# the density is not one RK distribution object of the response.
function _law_statement(r::LikelihoodSpec, stmts::Vector{Expr})
    _law_refused(r) && return nothing
    # Predictive adapters identify RK library objects by their name. A caller
    # can author a density with the same name and a different sampling law.
    r.family isa _LocationScaleFamily &&
        r.family.binding.mod !== DistributionKernelSources && return nothing
    pw = _pw_name(r.label)
    i = findlast(st -> Meta.isexpr(st, :(=), 2) && st.args[1] === pw, stmts)
    i === nothing && return nothing
    rhs = stmts[i].args[2]
    _is_plate_do(rhs) || return nothing
    lanes = rhs.args[1].args[2:end]
    lambda = rhs.args[2]
    params = Meta.isexpr(lambda.args[1], :tuple) ? lambda.args[1].args : Any[lambda.args[1]]
    length(params) == length(lanes) || return nothing
    body = Expr[a for a in lambda.args[2].args if !(a isa LineNumberNode)]
    isempty(body) && return nothing
    locals, final = body[1:end-1], body[end]
    response = params[1]
    response isa Symbol || return nothing
    final = _link_space_arms(final, _converted_cell_arguments(params, lanes))
    endpoint = _endpoint_density(final, response, r.evidence.kind)
    endpoint === nothing && return nothing
    fields = _predictive_fields(endpoint)
    fields === nothing && return nothing
    ev = r.evidence
    if ev.kind !== :none
        push!(fields, Expr(:(=), :evidence,
            Expr(:call, Expr(:curly, GlobalRef(Base, :Val), QuoteNode(ev.kind)))))
        for (field, bound) in ((:lower, ev.lower), (:upper, ev.upper))
            bound === nothing && continue
            if bound isa Real
                push!(fields, Expr(:(=), field, Float64(bound)))
            else
                k = findfirst(==(bound), lanes)
                k === nothing && return nothing
                push!(fields, Expr(:(=), field, params[k]))
            end
        end
    end
    value = Expr(:tuple, fields...)
    keep, needed = _needed_statements(Expr[locals..., :(_ppl_law_cell = $value)])
    response in needed && return nothing
    used = [k for k in eachindex(params) if _symbol_in(params[k], needed)]
    cell = Expr(:block, LineNumberNode(0, :generator), keep[1:end-1]..., value)
    # The response's input is gone, and the arguments left may all be numbers
    # shared by every entry. A one-entry anchor keeps the plate batched; the
    # query broadcasts the laws over the response's entries, as Julia does.
    anchor = Symbol(:_ppl_law_anchor_, r.label)
    plate_call = Expr(:do, Expr(:call, :plate, :(fill(false, 1)), lanes[used]...),
        Expr(:(->), Expr(:tuple, anchor, params[used]...), cell))
    return Expr(:(=), _law_name(r.label), plate_call)
end

# A flat dotted observation has one event per entry. Use the same test for
# a draw method as generation, preserving the caller's constructor binding.
function _external_predictive_constructor(plan, p)
    p.args.broadcast && !_cell_broadcast_observation(plan, p.name) || return nothing
    get(p.args, :observation, p.name) === p.name || return nothing
    _external_call(p.args) || return nothing
    head = _external_constructor(p.args)
    _is_constructor_head(head) || return nothing
    ctor = _call_head_value(head)
    return ctor isa Type && _supplies_draw(ctor) ? ctor : nothing
end

# Reuse the density's argument lanes before it adds the presence mask. As
# for built-ins, replace the response by a singleton anchor. Only numeric
# columns cross a vectorized cut, in positional then keyword order. Keep
# the names in the target so even a keyword named `law` is unambiguous.
function _external_law_statement(name, inputs, args, keywords)
    lanes = copy(inputs)
    lanes[1] = :(fill(false, 1))
    values = Any[args..., (kw.args[end] for kw in keywords)...]
    isempty(values) && push!(values, _dovar(1)) # shape for a zero-argument law
    fields = _law_fields(Expr(:call, :external, values...))
    plate = _plate_closure(lanes, Expr[Expr(:tuple, fields...)])
    return Expr(:(=), name, plate)
end

function _external_law_builder(::Type{D}, ::Val{N}, ::Val{K}) where {D,N,K}
    return args -> D(ntuple(i -> args[i], Val(N))...;
        NamedTuple{K}(ntuple(i -> args[N + i], Val(length(K))))...)
end

# A dotted `@plate` cell draws one array per index only when its response
# holds arrays: the bound value, or, for a response the binding leaves
# absent, the value the built program types it as (`_absent_typed_as`).
# A cell whose location is one number per index draws one value per index.
_array_cell_response(plan::StructuralPlan, r::LikelihoodSpec) =
    _cell_broadcast_response(plan, r) && _holds_arrays(get(plan.columns, r.response, nothing))

# The predictive entry of a response: its law plate's cells as columns
# (`_ppl_law_columns`), and the response entries a ranged observation's cells
# belong to.
function _law_entry(r::LikelihoodSpec, plan::StructuralPlan, rs::Vector{Expr})
    name = _law_name(r.label)
    any(st -> _assigned_name(st) === name, rs) || return nothing
    columns = GlobalRef(@__MODULE__, _cell_broadcast_response(plan, r) &&
        !_array_cell_response(plan, r) ? :_ppl_law_value_cells : :_ppl_law_columns)
    response = QuoteNode(r.response)
    indices = Symbol(:_ppl_range_indices_, r.label)
    if r.range isa Expr && !_array_cell_response(plan, r) &&
            any(st -> _assigned_name(st) === indices, rs)
        return :((; $columns($name, $response)..., indices = $indices))
    end
    return :($columns($name, $response))
end

# The law plate returns one record per cell, `(law = Val{:normal}(), _1 = …,
# _2 = …, evidence = Val{:censored}(), lower = …)`. RK batches a value over
# positions (`vectorize`) only when its leaves are numbers or numeric arrays,
# so the predictive node holds those records as columns, one array per
# argument, keyed by the law's and the evidence's names:
# `(law = (normal = (_1 = A, _2 = B),), evidence = (censored = (lower = L,),))`.
# Every column has the law plate's shape. A response holding one array per
# index concatenates its indices' cells, in index order, and records each
# index's plate shape as a column of `sizes`. An empty response has no law.
# `response` names the response in errors.
function _flatten_law_cells(groups::AbstractVector{<:AbstractArray{T}}) where {T}
    total = sum(length, groups; init = 0)
    out = Vector{T}(undef, total)
    offset = 0
    for g in groups
        for x in g
            offset += 1
            out[offset] = x
        end
    end
    return out
end

_law_leaf_eltype(::Type{T}) where {T} = T <: AbstractArray ? _law_leaf_eltype(eltype(T)) : T
_is_empty_nested(x::AbstractArray) = isempty(x) || all(_is_empty_nested, x)
_is_empty_nested(::Tuple{}) = true
_is_empty_nested(::Any) = false

function _ppl_law_columns(cells::AbstractArray{T}, response::Symbol) where {T<:NamedTuple}
    isconcretetype(T) && return _law_record_columns(cells, T, response)
    return isempty(cells) ? (law = NamedTuple(),) :
        _law_record_columns(cells, typeof(first(cells)), response)
end
function _ppl_law_columns(groups::AbstractVector{<:AbstractArray{<:NamedTuple,N}},
        response::Symbol) where {N}
    sizes = Matrix{Int}(undef, N, length(groups))
    for (i, g) in enumerate(groups)
        sizes[:, i] .= size(g)
    end
    cells = _flatten_law_cells(groups)
    return (; _ppl_law_columns(cells, response)..., sizes)
end
function _ppl_law_columns(groups::AbstractVector{<:AbstractVector{<:AbstractArray}},
        response::Symbol)
    leaf = _law_leaf_eltype(typeof(groups))
    if typeintersect(leaf, NamedTuple) === Union{} && !_is_empty_nested(groups)
        throw(ContractValidationError(
            "[query] the observation laws of `$response` are $(typeof(groups)), not " *
            "records of law arguments"))
    end
    counts = Int[length(g) for g in groups]
    inner = _ppl_law_columns(_flatten_law_cells(groups), response)
    prev = hasproperty(inner, :counts) ? inner.counts : ()
    return (; inner..., counts = (counts, prev...))
end
# The laws of a dotted cell the binding observes as one value per index:
# one law per index, flattened, unless the cell broadcasts its law over
# arrays the binding could not see (an opaque location).
function _ppl_law_value_cells(groups::AbstractVector{<:AbstractArray{T}},
        response::Symbol) where {T<:NamedTuple}
    all(g -> length(g) == 1, groups) || _ppl_law_array_cells(response,
        isempty(groups) ? () : Base.tail(fieldnames(eltype(first(groups)))))
    return _ppl_law_columns(map(only, groups), response)
end
_ppl_law_value_cells(cells, response::Symbol) = _ppl_law_columns(cells, response)

# An empty response, or one whose law plate yields no typed cells.
function _ppl_law_columns(cells::Union{Tuple{},AbstractArray}, response::Symbol)
    _is_empty_nested(cells) || throw(ContractValidationError(
        "[query] the observation laws of `$response` are $(typeof(cells)), not " *
        "records of law arguments"))
    return (law = NamedTuple(),)
end

_law_column(cells, ::Val{field}) where {field} = map(c -> getfield(c, field), cells)
# `(name = (field = column, …),)` for a `Val{name}` tag.
_tagged_columns_expr(::Type{Val{name}}, fields::Tuple) where {name} =
    :(NamedTuple{($(QuoteNode(name)),)}((NamedTuple{$fields}(($((
        :(_law_column(cells, Val($(QuoteNode(f))))) for f in fields)...),)),)))
# A law argument that holds an array per cell: the cell broadcasts its law
# over an array per index, but the binding observes one value per index
# because it could not prove the cell's rank (an opaque location; see
# `_computed_cell_rank`). Its laws have no one-number-per-argument layout.
_ppl_law_array_cells(response::Symbol, fields) = throw(ContractValidationError(
    "[query] the observation cells of `$response` broadcast their law over an " *
    "array per index (law arguments $(join(fields, ", ")) hold arrays), but its " *
    "binding observes one value per index: the binding could not prove the " *
    "cells' rank from the model. Declare it when binding the design: " *
    "`bind_data(plan, design; response_cell_ranks = ($response = 1,))` for a " *
    "vector per index, `2` for a matrix"))
# `_law_statement` writes a cell as the law, its arguments, then `evidence`
# and the bounds. The field names are the cell type's, so the columns'
# layout is known when this compiles and the node stays concretely typed.
@generated function _law_record_columns(cells::AbstractArray,
        ::Type{NamedTuple{K,V}}, response::Symbol) where {K,V}
    i = findfirst(==(:evidence), K)
    args, bounds = i === nothing ? (K[2:end], ()) : (K[2:i-1], K[i+1:end])
    arrays = Tuple(f for (f, T) in zip(K, V.parameters)
        if f in args && T <: AbstractArray)
    isempty(arrays) || return :(_ppl_law_array_cells(response, $arrays))
    entry = :(law = $(_tagged_columns_expr(V.parameters[1], args)))
    i === nothing && return :(($entry,))
    return :(($entry, evidence = $(_tagged_columns_expr(V.parameters[i], bounds))))
end

# The laws of an observed recurrence are not values of the graph: `series`
# names those, which `prepare_predictive` draws itself (`predictive_series.jl`).
# Each draw-capable response also gets its own graph port so callers can select
# a subset of responses even when another response in the program has no law.
function _predictive_statements(points::Vector{Pair{Symbol,Any}},
        laws::Vector{Pair{Symbol,Any}}, series::Vector{Symbol})
    stmts = Expr[]
    for (name, value) in laws
        push!(stmts, Expr(:(=), _predictive_response_node(name), value))
    end
    covered = union(Set(first.(laws)), series)
    missing = Tuple(name for (name, _) in points if !(name in covered))
    if !isempty(missing)
        push!(stmts, Expr(:(=), :_ppl_predictive, Expr(:call,
            GlobalRef(@__MODULE__, :_ppl_predictive_unsupported),
            Expr(:tuple, QuoteNode.(missing)...))))
    else
        values = isempty(laws) ? :(NamedTuple()) :
            Expr(:tuple, (Expr(:(=), name, _predictive_response_node(name))
                for (name, _) in laws)...)
        push!(stmts, Expr(:(=), :_ppl_predictive, values))
    end
    return stmts
end

_ppl_predictive_unsupported(names::Tuple) = throw(ContractValidationError(
    "[query] This program has no law to draw " * join(names, ", ") *
    " from. For a flat caller-owned response like `y .~ MyLaw.(a, b)`, " *
    "define `sampling_draw(rng, d::MyLaw)` alongside `sampling_logdensity`. " *
    "Not covered yet: mixtures, hurdle models, Beta, joint multivariate " *
    "observations (`MvNormal` / `MvNormalCholesky` vectors, in a `@plate` " *
    "cell or whole), raw `LogDensity`, scalar `~` " *
    "observations and conditioned declarations. Weighted, interval-censored " *
    "and packed (`mi`) responses define no single draw"))

# ── Query surface ───────────────────────────────────────────────────────

"""
    PredictiveQuery

A prepared posterior-predictive query (`prepare_predictive`). Call it as
`q(u, rng)` for one draw of every observation at the parameters `u`, or use
[`predictive_draws!`](@ref) and [`predictive_laws`](@ref). Not thread-safe:
prepare one per thread.
"""
struct PredictiveQuery{K,T,S,L}
    kernel::K
    targets::T
    # The draws of the observed recurrences (`_SeriesDraw`).
    series::S
    # `nothing` for whole-model `:_ppl_predictive`; otherwise the selected
    # law response names matching the order of `kernel`'s outputs.
    law_names::L
end
PredictiveQuery(kernel, targets, series) = PredictiveQuery(kernel, targets, series, nothing)

_predictive_selection_names(name::Symbol) = (name,)
function _predictive_selection_names(names::Union{Tuple{Vararg{Symbol}},AbstractVector{Symbol}})
    isempty(names) && throw(ArgumentError(
        "[query] select at least one observation name for predictive draws"))
    selected = Tuple(names)
    allunique(selected) || throw(ArgumentError(
        "[query] selected predictive observation names must be distinct, got $(selected)"))
    return selected
end
function _predictive_selection_names(names)
    throw(ArgumentError("[query] selected predictive observations must be a Symbol or " *
        "a tuple or vector of Symbols, got $(typeof(names))"))
end

_predictive_query_value(::Nothing, raw) = raw
_predictive_query_value(::Tuple{}, ::Nothing) = NamedTuple()
_predictive_query_value(names::Tuple{Symbol}, raw) = NamedTuple{names}((raw,))
_predictive_query_value(names::Tuple{Vararg{Symbol}}, raw::Tuple) = NamedTuple{names}(raw)

_query_value(q::PredictiveQuery, u::AbstractVector) =
    q.kernel === nothing ? NamedTuple() : _predictive_query_value(q.law_names, q.kernel(u))
_query_value(q::PredictiveQuery, u::AbstractVector, discrete::NamedTuple) =
    q.kernel === nothing ? NamedTuple() :
        _predictive_query_value(q.law_names, q.kernel(u, discrete))

"""
    prepare_predictive(built, plan; on_error = nothing) -> PredictiveQuery
    prepare_predictive(built, plan, names; on_error = nothing) -> PredictiveQuery

Prepare posterior-predictive draws of every observation of `plan` (or of the
selected `names`, a `Symbol` or tuple/vector of `Symbol`s) on the graph
`built` (`build_kernel` of a binding of the same program). `plan` may
leave its responses absent (a prediction design): the laws read only the
values the observations' distributions receive, and each draw takes the
shape the response would have.

Selecting `names` cuts only those responses' graph ports (and selected
recurrences), so one response without a sampling law does not block drawing
other draw-capable responses in the same program. Whole-model
`prepare_predictive(built, plan)` still refuses loudly if any observation
has no sampling law, and requesting an unsupported or unknown name fails
loudly naming it.

The graph computes each observation's law arguments. Drawing happens in
ordinary Julia. Load Distributions for built-in laws, including `censored`
and `truncated` wrappers. For a flat response `y .~ MyLaw.(a, b)` with
numeric arguments, define [`sampling_draw`](@ref) on the caller's law type
alongside `sampling_logdensity`. Each entry gets its own draw even when
all arguments are shared. Raw `LogDensity`, general mixtures, weighted,
interval-censored and packed responses and conditioned declarations are
refused, naming them.

An observed recurrence, `z[t] ~ Normal(a * z[t - 1], s)` in a `@scan` at model
level or in a `@plate` cell, is drawn as a new series: each entry given the
entries just drawn before it, not given the observed ones. Its length is the
one its loop states. A seed or step reads the series only by its earlier
entries or its length; a definition that reads `z` elsewhere, and any read of
another observation, is of the data. A latent array of the same `@scan`, such
as a log-variance, keeps its value at `u`. Recurrences are drawn after the
other observations, in model order. Each seed and step is one scalar `~`.

Call the prepared query with a packed point and an explicit random-number
generator. [`predictive_draws!`](@ref) fills existing response storage, and
[`predictive_laws`](@ref) exposes the corresponding laws.
"""
function prepare_predictive(built, plan::StructuralPlan; on_error = nothing)
    kernel = _prepare_wants(built, plan, predictive_node(built); on_error)
    return PredictiveQuery(kernel, predictive_targets(built, plan), _prepare_series(plan), nothing)
end

function prepare_predictive(built, plan::StructuralPlan, names; on_error = nothing)
    isbound(plan) || throw(ContractValidationError(
        "[query] prepare_predictive requires a bound plan (bind_data first)"))
    predictive_node(built)
    targets = predictive_targets(built, plan, names)
    law_names = keys(_law_targets(targets))
    series_names = _series_names(targets)
    kernel = if isempty(law_names)
        _check_built_program(built, plan)
        nothing
    else
        want = length(law_names) == 1 ? predictive_node(built, only(law_names)) :
            predictive_node(built, law_names)
        _prepare_wants(built, plan, want; on_error)
    end
    series = isempty(series_names) ? () : _prepare_series(plan, series_names)
    return PredictiveQuery(kernel, targets, series, law_names)
end

function _built_observation_names(built)
    hasproperty(built, :program) && built.program isa Expr || return Symbol[]
    return _collect_pointwise_names!(Symbol[], built.program)
end
function _collect_pointwise_names!(out::Vector{Symbol}, ex)
    ex isa Expr || return out
    if Meta.isexpr(ex, :(=), 2) && ex.args[1] === :pointwise && Meta.isexpr(ex.args[2], :tuple)
        for a in ex.args[2].args
            if (Meta.isexpr(a, :(=), 2) || Meta.isexpr(a, :kw, 2)) && a.args[1] isa Symbol
                a.args[1] in out || push!(out, a.args[1])
            end
        end
        return out
    end
    for a in ex.args
        _collect_pointwise_names!(out, a)
    end
    return out
end
function _built_predictive_names(built)
    obs = _built_observation_names(built)
    ordered = Symbol[n for n in obs if haskey(built.spec.ports, _predictive_response_node(n))]
    for port in keys(built.spec.ports)
        n = _predictive_response_name(port)
        n === nothing || n in ordered || push!(ordered, n)
    end
    return ordered
end

"""
    predictive_node(built) -> Symbol
    predictive_node(built, name::Symbol) -> Symbol
    predictive_node(built, names::Tuple{Vararg{Symbol}}) -> Tuple{Vararg{Symbol}}

The graph value(s) of `built` (`build_kernel`'s result) holding the
observation law arguments: `:_ppl_predictive` for the whole program, or the
per-response port(s) for `name` or `names`. WANT the node(s) in any cut of
`built.spec`, or of a graph composed from it, beside other values and with
any HAVE that determines them (random effects, interventions or design data
as runtime inputs), and `vectorize` that cut over draws like any other. Then
turn the value into laws or draws with [`predictive_laws`](@ref),
[`predictive_draws`](@ref) or [`predictive_draws!`](@ref), given
[`predictive_targets`](@ref) (the full targets map, a selected targets map
from `predictive_targets(built, plan, names)`, or a single target record
`predictive_targets(built, plan).<name>`).

After vectorization, the `position` keyword of [`predictive_draws`](@ref)
selects one draw.

The values hold numbers only (one array per law argument), so a vectorized
cut stacks them on their trailing draw axis; their layout is otherwise not
part of the interface.
"""
function predictive_node(built)
    hasproperty(built, :spec) && haskey(built.spec.ports, :_ppl_predictive) ||
        throw(ArgumentError("[query] predictive_node needs a `build_kernel` " *
            "result, whose graph holds the observations' laws"))
    return :_ppl_predictive
end

function predictive_node(built, name::Symbol)
    predictive_node(built)
    node = _predictive_response_node(name)
    haskey(built.spec.ports, node) && return node
    if name in _built_observation_names(built)
        throw(ContractValidationError(
            "[query] observation `$name` has no graph law node for predictive draws " *
            "(it is an observed recurrence or an observation without a single sampling law)"))
    end
    available = _built_predictive_names(built)
    throw(ArgumentError("[query] unknown predictive observation `$name`" *
        (isempty(available) ? "" : "; available law nodes: " * join(available, ", "))))
end

function predictive_node(built, names::Tuple{Vararg{Symbol}})
    selected = _predictive_selection_names(names)
    return map(name -> predictive_node(built, name), selected)
end

function _cell_leaf_eltype(col::AbstractArray)
    T = eltype(col)
    while T <: AbstractArray
        T = eltype(T)
    end
    return T
end

function _cell_dims_eltype(::Type{<:AbstractVector{A}}) where {A<:AbstractArray}
    E = eltype(A)
    E <: AbstractArray && return Vector{_cell_dims_eltype(A)}
    return typeintersect(E, AbstractArray) === Union{} ? Tuple{Vararg{Int}} : Any
end
_cell_dims_eltype(::Type) = Any

function _cell_target_dims(col::AbstractVector)
    if _nested_array_entries(col)
        T = _cell_dims_eltype(typeof(col))
        out = Vector{T}(undef, length(col))
        for (i, c) in enumerate(col)
            out[i] = _cell_target_dims(c)
        end
        return out
    end
    return Tuple{Vararg{Int}}[size(c) for c in col]
end

function _all_observation_names(plan::StructuralPlan)
    names = Symbol[_observation_name(plan, r.response) for r in plan.responses]
    for p in plan.external_observations
        name = _observation_name(plan, p.name)
        name in names || push!(names, name)
    end
    for name in plan.conditioned
        name in names || push!(names, name)
    end
    return names
end

"""
    predictive_targets(built, plan) -> NamedTuple
    predictive_targets(built, plan, names) -> NamedTuple

The shape each draw-capable observation's draws take on the binding `plan` of
the program `built` was built from, keyed like `:pointwise`: the bound
response's shape, or, for a response `plan` leaves absent, the shape of the
operands it broadcasts with. A response holding one array per `@plate` index
(including nested plates) takes each index's shape recursively. For absent
array cells the target has `kind = :cells` and `dims = nothing`. The query
reads each shape from the current law arguments. A `response_cell_ranks`
declaration adds the expected `rank` to this target. An observed recurrence
has `kind = :series`: the graph holds no laws for it, and
[`prepare_predictive`](@ref) draws it.

Pass `names` (a `Symbol` or tuple/vector of `Symbol`s) to select a subset of
observations; unknown names raise `ArgumentError` and known observations
without a predictive law raise `ContractValidationError`.

Pass the result (or a single target record `targets.<name>` for a single
[`predictive_node`](@ref) cut) to [`predictive_laws`](@ref) and
[`predictive_draws`](@ref) with the value of [`predictive_node`](@ref) on a
cut over the same design.
"""
function predictive_targets(built, plan::StructuralPlan)
    # Binding gives a flat absent response that shape; a response holding one
    # array per index is classified by the program the graph was built from.
    program = hasproperty(built, :program) ? _absent_typed_as(plan, built.program) : plan
    has_spec = hasproperty(built, :spec)
    names = Symbol[]
    targets = Any[]
    for r in plan.responses
        public_name = _observation_name(plan, r.response)
        if has_spec
            haskey(built.spec.ports, _predictive_response_node(public_name)) || continue
        elseif _law_refused(r)
            continue
        end
        column = plan.columns[r.response]
        target = if _array_cell_response(program, r)
            dims = column isa _Absent ? nothing : _cell_target_dims(column)
            T = column isa _Absent ? _valueless_response_eltype(r) : _cell_leaf_eltype(column)
            base = (kind = :cells, dims = dims, eltype = T)
            rank = get(_binding_cell_ranks(plan), r.response, nothing)
            column isa _Absent && rank !== nothing ? (; base..., rank) : base
        else
            (kind = :array, dims = size(column), eltype = eltype(column))
        end
        push!(names, public_name)
        push!(targets, target)
    end
    builtin = NamedTuple{Tuple(names)}(Tuple(targets))
    extra = Pair{Symbol,Any}[]
    for p in plan.external_observations
        column = plan.columns[p.name]
        public_name = _observation_name(plan, p.name)
        if _observes_series(p)
            dims = column isa _Absent ? nothing : _series_size(column)
            push!(extra, public_name =>
                (kind = :series, dims = dims, eltype = eltype(column)))
            continue
        end
        ctor = _external_predictive_constructor(plan, p)
        ctor === nothing && continue
        has_spec && !haskey(built.spec.ports, _predictive_response_node(public_name)) && continue
        dims = column isa _Absent ? nothing : size(column)
        n = length(_external_arguments(p.args))
        keywords = Tuple(kw.args[1] for kw in _external_keywords(p.args))
        builder = _external_law_builder(ctor, Val(n), Val(keywords))
        push!(extra, public_name =>
            (kind = :array, dims = dims, eltype = eltype(column), builder = builder))
    end
    return (; builtin..., extra...)
end

function predictive_targets(built, plan::StructuralPlan, names)
    selected = _predictive_selection_names(names)
    available = predictive_targets(built, plan)
    known = _all_observation_names(plan)
    unsupported = Symbol[]
    unknown = Symbol[]
    for name in selected
        haskey(available, name) && continue
        if name in known
            push!(unsupported, name)
        else
            push!(unknown, name)
        end
    end
    isempty(unknown) || throw(ArgumentError(
        "[query] unknown predictive observation" *
        (length(unknown) == 1 ? " `$(only(unknown))`" : "s " * _quoted_names(unknown)) *
        (isempty(known) ? " (this plan has no observations)" :
            "; known observations: " * join(known, ", "))))
    isempty(unsupported) || _ppl_predictive_unsupported(Tuple(unsupported))
    return NamedTuple{selected}(map(name -> available[name], selected))
end

"""
    PredictiveLaws

The laws of one response's entries, shaped like the response
([`predictive_laws`](@ref)). Indexing builds that entry's
law from the arguments the graph computed; nothing is stored per entry.
"""
struct PredictiveLaws{T,N,S,P} <: AbstractArray{T,N}
    source::S
    dims::NTuple{N,Int}
    positions::P
end

# `source` is one response's law columns (`_ppl_law_columns`); `indices`, for
# a ranged response, the response entry each column position belongs to.
function PredictiveLaws(source::NamedTuple, dims::NTuple{N,Int}, indices = nothing) where {N}
    positions = nothing
    if indices !== nothing
        positions = zeros(Int, dims)
        for (k, i) in enumerate(indices)
            positions[i] = k
        end
    elseif !isempty(source.law)
        shape = try
            Base.Broadcast.broadcast_shape(_law_shape(source), dims)
        catch
            nothing
        end
        shape == dims || throw(DimensionMismatch("[query] the observation " *
            "laws have shape $(_law_shape(source)), which does not broadcast to " *
            "the response's shape $dims (a vectorized cut's value needs " *
            "`position = k` to select draw k)"))
    end
    T = isempty(source.law) ? Any :
        Base.promote_op(_entry_law, typeof(source), NTuple{N,Int}, typeof(positions))
    (T === Union{} || !isconcretetype(T)) && (T = Any)
    return PredictiveLaws{T,N,typeof(source),typeof(positions)}(source, dims, positions)
end

# Every column has the law plate's shape.
_law_shape(source::NamedTuple) = size(first(only(values(source.law))))

Base.size(L::PredictiveLaws) = L.dims
Base.IndexStyle(::Type{<:PredictiveLaws}) = IndexCartesian()
function Base.getindex(L::PredictiveLaws{T,N}, I::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(L, I...)
    return _entry_law(L.source, I, L.positions)
end

function _entry_law(source, I, positions)
    cell = _law_cell(source, I, positions)
    hasproperty(source, :builder) && return source.builder(Base.tail(values(cell)))
    return _predictive_law(cell)
end

# The law plate position entry `I` reads: a ranged response's own position,
# or Julia's broadcast of the plate's shape over the response's.
function _law_position(source, I::Tuple, positions)
    if positions !== nothing
        k = positions[I...]
        k == 0 && throw(ArgumentError("[query] entry $I of the response is " *
            "not one its observation loop covers"))
        return length(first(only(values(source.law)))) == 1 ? (1,) : (k,)
    end
    shape = _law_shape(source)
    return ntuple(d -> shape[d] == 1 ? 1 : I[d], length(shape))
end

# One entry's law cell, as `_law_statement` writes it: the law, its
# arguments, then `evidence` and the bounds.
function _law_cell(source::NamedTuple, I::Tuple, positions)
    J = _law_position(source, I, positions)
    law = source.law
    cell = (; law = Val(only(keys(law))), map(a -> a[J...], only(values(law)))...)
    hasproperty(source, :evidence) || return cell
    ev = source.evidence
    return (; cell..., evidence = Val(only(keys(ev))), map(b -> b[J...], only(values(ev)))...)
end

# Without the Distributions.jl extension there is nothing to build a law with.
_predictive_law(cell) = throw(ArgumentError("predictive draws build each " *
    "observation's law with Distributions.jl: run `using Distributions` " *
    "(it loads ReactiveKernelsPPL's Distributions extension)"))

_is_single_target(t::NamedTuple) =
    hasproperty(t, :kind) && t.kind isa Symbol &&
    hasproperty(t, :dims) && hasproperty(t, :eltype)

function _tuple_predictive_value(value::Tuple, targets::NamedTuple)
    _is_single_target(targets) && throw(ArgumentError(
        "[query] a tuple predictive value needs a NamedTuple of targets from " *
        "`predictive_targets(built, plan, names)`, not a single target"))
    length(value) == length(targets) || throw(ArgumentError(
        "[query] the predictive tuple holds $(length(value)) responses, the targets " *
        "$(length(targets)) ($(keys(targets)))"))
    return NamedTuple{keys(targets)}(value)
end

"""
    predictive_laws(value, targets; position = nothing) -> NamedTuple
    predictive_laws(value, target; position = nothing) -> AbstractArray
    predictive_laws(q::PredictiveQuery, u) -> NamedTuple

The law of every observation, keyed like `:pointwise`: a lazy
[`PredictiveLaws`](@ref) array shaped like each response (a number bound to a
response is one observation, as in `:pointwise`), and a (possibly nested)
vector of them for a response holding arrays per `@plate` index.

After finite integer marginalization, these are each entry's marginal
mixture laws. Use `predictive_draws` for a joint draw: it chooses one integer
state for all entries before drawing their conditional observations.

`value` is the value of [`predictive_node`](@ref) in any cut (a whole-model
`NamedTuple`, a multi-response `Tuple` from `predictive_node(built, names)`,
or a single-response entry from `predictive_node(built, name)`), and `targets`
is the matching [`predictive_targets`](@ref) map or single target record
`predictive_targets(built, plan).<name>`. A cut vectorized over draws returns
the value stacked on its trailing axis: `position = k` takes draw `k`'s laws,
without copying. `q(u)`'s laws are `predictive_laws(q, u)`.
"""
function predictive_laws(value::NamedTuple, targets::NamedTuple; position = nothing)
    if _is_single_target(targets)
        targets.kind === :series && throw(ArgumentError(
            "[query] an observed recurrence has no graph laws: an entry's law depends on " *
            "the entries drawn before it. `prepare_predictive(built, plan)(u, rng)` draws " *
            "a new series step by step"))
        return predictive_laws((; _single = value), (; _single = targets); position)._single
    end
    series = _series_names(targets)
    isempty(series) || _refuse_series_laws(series)
    value = position === nothing ? value : _at_position(value, position)
    if _integer_predictive(value)
        mixture = value._integer_mixture
        _check_integer_probabilities(mixture.probabilities)
        # Marginal laws describe individual entries. predictive_draws samples
        # a shared state first, retaining their joint dependence.
        active = findall(>(0), mixture.probabilities)
        components = [predictive_laws(_at_position(mixture.conditional, i), targets)
            for i in active]
        weights = mixture.probabilities[active]
        return map(keys(targets)) do name
            _integer_response_laws([component[name] for component in components], weights)
        end |> fields -> NamedTuple{keys(targets)}(fields)
    end
    if any(v -> v isa NamedTuple && _integer_predictive(v), values(value))
        names = keys(targets)
        keys(value) == names || throw(ArgumentError("[query] the predictive value " *
            "holds the laws of $(keys(value)), the targets $(names): pass the targets " *
            "of the design the value's cut evaluates"))
        return NamedTuple{names}(map(names) do name
            entry = value[name]
            target = targets[name]
            if entry isa NamedTuple && _integer_predictive(entry)
                mixture = entry._integer_mixture
                _check_integer_probabilities(mixture.probabilities)
                active = findall(>(0), mixture.probabilities)
                components = [_predictive_entries((; _single = _at_position(mixture.conditional, i)),
                    (; _single = target))._single for i in active]
                return _integer_response_laws(components, mixture.probabilities[active])
            end
            return _predictive_entries((; _single = entry), (; _single = target))._single
        end)
    end
    return _predictive_entries(value, targets)
end
predictive_laws(value::Tuple, targets::NamedTuple; position = nothing) =
    predictive_laws(_tuple_predictive_value(value, targets), targets; position)

function _predictive_entries(value, targets; rng = nothing)
    series = _series_names(targets)
    isempty(series) || _refuse_series_laws(series)
    names = keys(targets)
    keys(value) == names || throw(ArgumentError("[query] the predictive value " *
        "holds the laws of $(keys(value)), the targets $(names): pass the targets " *
        "of the design the value's cut evaluates"))
    any(entry -> hasproperty(entry, :_integer_element), value) ||
        return NamedTuple{names}(map(k -> _response_laws(value[k], targets[k]), names))
    choices = rng === nothing ? nothing : Dict{Symbol,Vector{Int}}()
    return NamedTuple{names}(map(names) do k
        entry = value[k]
        hasproperty(entry, :_integer_element) || return _response_laws(entry, targets[k])
        name, record = only(pairs(entry._integer_element))
        p = record.probabilities
        nstates = size(p, ndims(p))
        z_dims = size(p)[1:end-1]
        weights = reshape(p, prod(z_dims), nstates)
        dims = targets[k].dims
        0 in dims && return PredictiveLaws((; law = NamedTuple()), dims)
        laws = [_response_laws(_at_position(record.conditional, j), targets[k])
            for j in axes(weights, 2)]
        first_law = first(laws)
        cell_owners = if hasproperty(record, :owners)
            if first_law isa PredictiveLaws && first_law.positions !== nothing
                n_plate = length(first_law.source.indices)
                plate_owners = _integer_cell_owner_vector(record.owners, (n_plate,))
                mapped = Vector{Int}(undef, prod(dims))
                for (c, I) in enumerate(CartesianIndices(dims))
                    pos = first_law.positions[I]
                    mapped[c] = pos == 0 ? 0 : plate_owners[pos]
                end
                mapped
            else
                _integer_cell_owner_vector(record.owners, dims)
            end
        elseif z_dims == dims
            nothing
        else
            _integer_cell_owner_vector(z_dims, dims)
        end
        if cell_owners !== nothing
            n_elem = size(weights, 1)
            for e in cell_owners
                e == 0 || 1 <= e <= n_elem || throw(BoundsError(1:n_elem, e))
            end
        end
        rng === nothing && return _integer_response_laws(laws, weights, cell_owners)
        indices = get!(choices, name) do
            _membership_draws(rng, weights)
        end
        return map(CartesianIndices(dims)) do I
            c = LinearIndices(dims)[I]
            e = cell_owners === nothing ? c : cell_owners[c]
            e == 0 && throw(ArgumentError("[query] entry $(Tuple(I)) of the response is " *
                "not one its observation loop covers"))
            laws[indices[e]][I]
        end
    end)
end

_integer_predictive(value::NamedTuple) = keys(value) == (:_integer_mixture,) &&
    hasproperty(value._integer_mixture, :conditional) &&
    hasproperty(value._integer_mixture, :probabilities)

struct IntegerPredictiveLaws{N,C,W,O} <: AbstractArray{Any,N}
    components::C
    weights::W
    owners::O
end
function _integer_response_laws(components::AbstractVector{<:AbstractArray}, weights,
        owners = nothing)
    first_law = first(components)
    all(c -> size(c) == size(first_law), components) || throw(DimensionMismatch(
        "[query] integer states give different predictive response shapes"))
    return IntegerPredictiveLaws{ndims(first_law),typeof(components),typeof(weights),typeof(owners)}(
        components, weights, owners)
end
function _integer_response_laws(components::AbstractVector{<:AbstractVector{<:AbstractArray}},
        weights, owners = nothing)
    first_comp = first(components)
    all(c -> length(c) == length(first_comp), components) || throw(DimensionMismatch(
        "[query] integer states give different predictive response shapes"))
    isempty(first_comp) && return copy(first_comp)
    return [_integer_response_laws([c[i] for c in components], weights, owners)
        for i in eachindex(first_comp)]
end
Base.size(L::IntegerPredictiveLaws) = size(first(L.components))
Base.IndexStyle(::Type{<:IntegerPredictiveLaws}) = IndexCartesian()
function Base.getindex(L::IntegerPredictiveLaws{N}, I::Vararg{Int,N}) where {N}
    @boundscheck checkbounds(L, I...)
    return _integer_entry_mixture(L.components, L.weights, L.owners, CartesianIndex(I))
end
_integer_entry_mixture(components, weights::AbstractVector, ::Nothing, I) =
    _predictive_mixture([component[I] for component in components], weights)
function _integer_entry_mixture(components, weights::AbstractMatrix, owners, I)
    c = LinearIndices(first(components))[I]
    e = owners === nothing ? c : owners[c]
    e == 0 && throw(ArgumentError("[query] entry $(Tuple(I)) of the response is " *
        "not one its observation loop covers"))
    row = view(weights, e, :)
    _check_integer_probabilities(row)
    active = findall(>(0), row)
    return _predictive_mixture([components[j][I] for j in active], row[active])
end
_predictive_mixture(components, weights) = throw(ArgumentError(
    "predictive laws need `using Distributions`"))

function _check_integer_probabilities(weights)
    all(p -> isfinite(p) && p >= 0, weights) && sum(weights) > 0 ||
        throw(ArgumentError("[query] the integer posterior is undefined"))
    return nothing
end
function _integer_draw_index(rng, weights)
    _check_integer_probabilities(weights)
    return only(_membership_draws(rng, reshape(vec(weights), 1, :)))
end
function _predictive_draw_laws(value, targets, rng; position = nothing)
    value = position === nothing ? value : _at_position(value, position)
    if _integer_predictive(value)
        mixture = value._integer_mixture
        index = _integer_draw_index(rng, mixture.probabilities)
        return _predictive_draw_laws(_at_position(mixture.conditional, index), targets, rng)
    end
    if any(v -> v isa NamedTuple && _integer_predictive(v), values(value))
        names = keys(targets)
        keys(value) == names || throw(ArgumentError("[query] the predictive value " *
            "holds the laws of $(keys(value)), the targets $(names): pass the targets " *
            "of the design the value's cut evaluates"))
        # Draw one shared joint integer state across all selected responses.
        first_mix = first(v._integer_mixture for v in values(value)
            if v isa NamedTuple && _integer_predictive(v))
        index = _integer_draw_index(rng, first_mix.probabilities)
        nstates = length(first_mix.probabilities)
        unwrapped = NamedTuple{names}(map(names) do name
            entry = value[name]
            if entry isa NamedTuple && _integer_predictive(entry)
                length(entry._integer_mixture.probabilities) == nstates || throw(DimensionMismatch(
                    "[query] selected responses disagree on the number of marginalized integer states"))
                return _at_position(entry._integer_mixture.conditional, index)
            end
            return entry
        end)
        return _predictive_draw_laws(unwrapped, targets, rng)
    end
    return _predictive_entries(value, targets; rng)
end
predictive_laws(q::PredictiveQuery, u::AbstractVector) =
    predictive_laws(_query_value(q, u), q.targets)
predictive_laws(q::PredictiveQuery, u::AbstractVector, discrete::NamedTuple) =
    predictive_laws(_query_value(q, u, discrete), q.targets)

# Draw `k` of a vectorized cut's value: every leaf at position `k` of its
# trailing axis.
_at_position(x::Union{Tuple,NamedTuple}, k) = map(v -> _at_position(v, k), x)
function _at_position(x::AbstractArray, k::Integer)
    checkbounds(Bool, axes(x, ndims(x)), k) || throw(BoundsError(x, (k,)))
    return selectdim(x, ndims(x), k)
end

_empty_cell_laws(entry, dims::AbstractVector{<:Tuple}) =
    [PredictiveLaws(entry, d) for d in dims]
_empty_cell_laws(entry, dims::AbstractVector) =
    [_empty_cell_laws(entry, d) for d in dims]

function _flatten_target_dims(dims, counts::Tuple)
    isempty(counts) && return dims
    c = first(counts)
    dims isa AbstractVector || throw(DimensionMismatch(
        "[query] the observation laws are nested, but the response target has shape $(typeof(dims))"))
    length(dims) == length(c) || throw(DimensionMismatch(
        "[query] the observation laws have $(length(c)) groups, the response $(length(dims))"))
    flat = Any[]
    for (i, d) in enumerate(dims)
        d isa AbstractVector || throw(DimensionMismatch(
            "[query] nested observation group $i does not hold sub-groups"))
        length(d) == c[i] || throw(DimensionMismatch(
            "[query] nested observation group $i has $(c[i]) entries in the laws, " *
            "the response has $(length(d))"))
        append!(flat, d)
    end
    return _flatten_target_dims(flat, Base.tail(counts))
end

function _unflatten_by_counts(items::AbstractVector, counts::AbstractVector{<:Integer})
    total = sum(counts; init = 0)
    total == length(items) || throw(DimensionMismatch(
        "[query] nested observation law counts sum to $total, expected $(length(items))"))
    out = Vector{typeof(items)}(undef, length(counts))
    offset = 0
    for (i, n) in enumerate(counts)
        out[i] = items[offset+1:offset+n]
        offset += n
    end
    return out
end

function _response_laws(entry, target)
    if target.kind === :cells
        counts = hasproperty(entry, :counts) ? entry.counts : ()
        for c in counts
            ndims(c) == 1 || throw(DimensionMismatch("[query] the observation " *
                "laws hold $(ndims(c) - 1) more axes than one design's: a " *
                "vectorized cut's value needs `position = k` to select draw k"))
        end
        if !hasproperty(entry, :sizes)
            if hasproperty(target, :rank) && !isempty(entry.law) && prod(_law_shape(entry)) > 0
                throw(DimensionMismatch("[query] the laws are scalar per index, " *
                    "the binding declared cell rank $(target.rank)"))
            end
            if target.dims !== nothing
                return _empty_cell_laws(entry, target.dims)
            end
            laws = PredictiveLaws[]
            for c in reverse(counts)
                laws = _unflatten_by_counts(laws, c)
            end
            return laws
        end
        sizes = entry.sizes
        ndims(sizes) == 2 || throw(DimensionMismatch("[query] the observation " *
            "laws hold $(ndims(sizes) - 2) more axes than one design's: a " *
            "vectorized cut's value needs `position = k` to select draw k"))
        rank = size(sizes, 1)
        if hasproperty(target, :rank) && !isempty(axes(sizes, 2)) && rank != target.rank
            throw(DimensionMismatch("[query] the law arguments have cell rank " *
                "$rank, the binding declared $(target.rank)"))
        end
        dims = if target.dims === nothing
            [Tuple(view(sizes, :, i)) for i in axes(sizes, 2)]
        elseif isempty(counts)
            target.dims
        else
            _flatten_target_dims(target.dims, counts)
        end
        length(dims) == size(sizes, 2) || throw(DimensionMismatch(
            "[query] the observation laws have $(size(sizes, 2)) indices, the " *
            "response $(length(dims))"))
        laws = Vector{PredictiveLaws{<:Any,rank}}(undef, size(sizes, 2))
        offset = 0
        for i in axes(sizes, 2)
            shape = Tuple(view(sizes, :, i))
            n = prod(shape)
            laws[i] = PredictiveLaws(_index_source(entry, offset, shape), dims[i])
            offset += n
        end
        for c in reverse(counts)
            laws = _unflatten_by_counts(laws, c)
        end
        return laws
    end
    indices = hasproperty(entry, :indices) ? entry.indices : nothing
    source = hasproperty(target, :builder) ? (; entry..., target.builder) : entry
    dims = target.dims === nothing ? _law_shape(entry) : target.dims
    return PredictiveLaws(source, dims, indices)
end

# Index `i`'s columns of a response holding one array per index: its plate
# cells, in place.
function _index_source(entry, offset, shape)
    columns(nt) = map(c -> reshape(view(c, offset+1:offset+prod(shape)), shape), nt)
    law = map(columns, entry.law)
    hasproperty(entry, :evidence) || return (; law)
    return (; law, evidence = map(columns, entry.evidence))
end

"""
    predictive_draws(value, targets, rng; position = nothing) -> NamedTuple
    predictive_draws(value, target, rng; position = nothing) -> AbstractArray
    (q::PredictiveQuery)(u, rng) -> NamedTuple

One posterior-predictive draw of every observation (or one observation, given
a single target record `predictive_targets(built, plan).<name>` and the value
of `predictive_node(built, name)`), keyed like `:pointwise` and shaped like
the responses, from the laws [`predictive_laws`](@ref) gives for `value`,
`targets` and `position`. `value` may also be the `Tuple` returned by a
`predictive_node(built, names)` cut alongside `predictive_targets(built, plan, names)`.
`q(u, rng)` draws at the parameters `u`. Entries are drawn in order
(column-major, then index by index for responses holding arrays per index),
so a seeded `rng` reproduces the draws, and passing a copy of one RNG at
every posterior draw reuses one stream.
"""
function predictive_draws(value::NamedTuple, targets::NamedTuple, rng; position = nothing)
    if _is_single_target(targets)
        targets.kind === :series && throw(ArgumentError(
            "[query] an observed recurrence has no graph laws: `prepare_predictive(built, plan)` " *
            "draws a new series step by step"))
        laws = _predictive_draw_laws((; _single = value), (; _single = targets), rng;
            position)._single
        return _draw(rng, laws, targets.eltype)
    end
    return _draws(rng, _predictive_draw_laws(value, targets, rng; position), targets)
end
predictive_draws(value::Tuple, targets::NamedTuple, rng; position = nothing) =
    predictive_draws(_tuple_predictive_value(value, targets), targets, rng; position)

(q::PredictiveQuery)(u::AbstractVector, rng) =
    _query_draws(q, _query_value(q, u), u, (;), rng)
(q::PredictiveQuery)(u::AbstractVector, discrete::NamedTuple, rng) =
    _query_draws(q, _query_value(q, u, discrete), u, discrete, rng)

function _query_draws(q::PredictiveQuery, value, u, discrete, rng)
    isempty(q.series) && return predictive_draws(value, q.targets, rng)
    law_targets = _law_targets(q.targets)
    laws = isempty(law_targets) ? NamedTuple() : predictive_draws(value, law_targets, rng)
    return NamedTuple{keys(q.targets)}(merge(laws, _query_series(q, u, discrete, rng)))
end
function _query_series(q::PredictiveQuery, u, discrete, rng)
    layout = first(q.series).query.layout
    values = _flat_draw_values(layout, constrain(layout, u, discrete))
    return merge(map(s -> _draw_series(s, q.targets, values, rng), q.series)...)
end

_draws(rng, laws::NamedTuple, targets::NamedTuple) =
    NamedTuple{keys(laws)}(map(k -> _draw(rng, laws[k], targets[k].eltype), keys(laws)))

_array_type_with_rank(::Type{<:AbstractArray{<:Any,N}}, ::Type{T}) where {N,T} = Array{T,N}
_array_type_with_rank(::Type, ::Type{T}) where {T} = Array{T}
function _nested_draw_eltype(::Type{A}, ::Type{T}) where {A<:AbstractArray,T}
    E = eltype(A)
    if A <: AbstractVector && E <: AbstractArray
        return Vector{_nested_draw_eltype(E, T)}
    end
    return _array_type_with_rank(A, T)
end

# An empty response draws nothing, and keeps its element type (and nested
# container type for nested plates).
_draw(rng, L::AbstractArray, T) = isempty(L) ? Array{T}(undef, size(L)) :
    [sampling_draw(rng, L[I]) for I in CartesianIndices(L)]
function _draw(rng, L::AbstractVector{<:AbstractArray}, T)
    isempty(L) && return _nested_draw_eltype(typeof(L), T)()
    return [_draw(rng, Li, T) for Li in L]
end

"""
    predictive_draws!(out::NamedTuple, value, targets, rng; position = nothing) -> out
    predictive_draws!(out::AbstractArray, value, target, rng; position = nothing) -> out
    predictive_draws!(out::NamedTuple, q::PredictiveQuery, u, rng) -> out

Draw every observation (or one observation, given a single target record
`predictive_targets(built, plan).<name>`) into `out` (a result of
[`predictive_draws`](@ref) or `q(u, rng)`, or arrays of the same shapes),
reusing its storage.
"""
function predictive_draws!(out::NamedTuple, value::NamedTuple, targets::NamedTuple, rng;
        position = nothing)
    _is_single_target(targets) && throw(ArgumentError(
        "[query] predictive_draws! with a single target expects array storage, not a NamedTuple"))
    return _draws!(rng, out, _predictive_draw_laws(value, targets, rng; position))
end
predictive_draws!(out::NamedTuple, value::Tuple, targets::NamedTuple, rng;
        position = nothing) =
    predictive_draws!(out, _tuple_predictive_value(value, targets), targets, rng; position)
function predictive_draws!(out::AbstractArray, value::NamedTuple, target::NamedTuple, rng;
        position = nothing)
    _is_single_target(target) || throw(ArgumentError(
        "[query] predictive_draws! into array storage expects a single target record " *
        "from `predictive_targets(built, plan).<name>`"))
    target.kind === :series && throw(ArgumentError(
        "[query] an observed recurrence has no graph laws: `prepare_predictive(built, plan)` " *
        "draws a new series step by step"))
    laws = _predictive_draw_laws((; _single = value), (; _single = target), rng; position)._single
    return _draw!(rng, out, laws)
end
predictive_draws!(out::NamedTuple, q::PredictiveQuery, u::AbstractVector, rng) =
    _query_draws!(out, q, _query_value(q, u), u, (;), rng)
predictive_draws!(out::NamedTuple, q::PredictiveQuery, u::AbstractVector,
        discrete::NamedTuple, rng) =
    _query_draws!(out, q, _query_value(q, u, discrete), u, discrete, rng)

function _query_draws!(out, q::PredictiveQuery, value, u, discrete, rng)
    law_targets = _law_targets(q.targets)
    isempty(law_targets) || predictive_draws!(out, value, law_targets, rng)
    isempty(q.series) && return out
    foreach(pairs(_query_series(q, u, discrete, rng))) do (name, series)
        _copy_series!(getproperty(out, name), series, name)
    end
    return out
end
function _copy_series!(out, series, name)
    _series_size(out) == _series_size(series) || throw(DimensionMismatch("[query] the " *
        "output of `$name` has size $(_series_size(out)), the series $(_series_size(series))"))
    return copyto!(out, series)
end
_copy_series!(out::AbstractVector{<:AbstractArray}, series::AbstractVector{<:AbstractArray}, name) =
    length(out) == length(series) ? (foreach((o, s) -> _copy_series!(o, s, name), out, series); out) :
    throw(DimensionMismatch("[query] the output of `$name` has $(length(out)) indices, " *
        "the series $(length(series))"))

function _draws!(rng, out::NamedTuple, laws::NamedTuple)
    for k in keys(laws)
        _draw!(rng, getproperty(out, k), laws[k])
    end
    return out
end

function _draw!(rng, out::AbstractArray, L::AbstractArray)
    size(out) == size(L) || throw(DimensionMismatch("[query] the output has " *
        "shape $(size(out)), the response $(size(L))"))
    for I in CartesianIndices(L)
        out[I] = sampling_draw(rng, L[I])
    end
    return out
end
function _draw!(rng, out::AbstractVector, L::AbstractVector{<:AbstractArray})
    length(out) == length(L) || throw(DimensionMismatch("[query] the output " *
        "has $(length(out)) indices, the response $(length(L))"))
    foreach((o, Li) -> _draw!(rng, o, Li), out, L)
    return out
end
