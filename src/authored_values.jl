# ── The values a model's author wrote ─────────────────────────────────────
#
# A public listing of a bound model's authored values, one record each, for a
# consumer that picks some of them by their structure, such as PreWarmupHMC's
# automatic centre candidates (todo `ReactiveKernelsPPL/todos/
# 2026-12-11T20-33-58-099-09cvrd1`, decision `BatchedNUTS:initialization:
# package:snag.automatic-centre-a02a8e04/decisions/2026-12-11T20-20-15-390-0cmrdw8`).

const _AuthoredValue = NamedTuple{(:name, :shape, :reads, :positive),
    Tuple{Symbol,Tuple{Vararg{Int}},Union{Vector{Int},Symbol},Bool}}

"""
    authored_values(built, source; u0 = nothing, args = ())
        -> Vector{NamedTuple{(:name, :shape, :reads, :positive)}}

One record per value the model's author wrote, in authoring order: every name
a statement of the `@rkppl` program defines (`r = exp(mu)`), samples
(`sigma ~ Exponential(1)`, on its value scale), declares (`z[1:3] .~ …`) or
writes in a `@plate` cell or a `@scan` (`w[i] ~ …`, `h[t] ~ …`). Data, observed
names and internal names (`_ppl_…`, `_rkppl_…`) are not listed, nor is a name
that `prepare_query` does not serve, nor a value that is neither a real number
nor an array of real numbers (an `AbstractArray{<:Real}`) at `u0`: a tuple, a
`NamedTuple`, a vector of vectors, a struct or a function.

- `name`: the `Symbol` that `prepare_query(built, plan, (name,))` takes.
- `shape`: the value's `size` at the bound data, `()` for a real number.
- `reads`: the positions of the unconstrained vector the value reads,
  `ReactiveKernels.partition_footprint(prepare_query(built, plan, (name,)),
  u0, args...).unconstrained`: a sorted index vector, or `:whole`. It is the
  structural read set: both arms of a branch, and reads whose derivative
  vanishes at `u0`.
- `positive`: `true` only when the program proves the value strictly positive
  for every coordinate vector: a sampled value whose support is positive (a
  positive family, a lower bound of zero or more, the unit interval, a
  simplex), a positive number, data whose bound entries are all positive,
  scalar or elementwise `exp`, `exp2`, `exp10`, `logistic`, `log1pexp` and `cosh`, and
  sums, products, quotients, `sqrt`, `inv`, powers (`x ^ p`), `max` and `min`
  of proven-positive values, an entry of one, or a branch whose arms both
  are. Matrix functions such as `exp(M)` and `inv(M)` give no entrywise
  guarantee. Anything else is `false`, also where the value is positive but the
  program does not prove it.

`u0` is the point the values and footprints are evaluated at, defaulting
to zeros of the current binding's dimension. `args` are the further arguments a
query of this model takes after `u`, such as its integer state.

`source` can be a bound plan, a binding, or a model that needs no further
inputs. For example, if `binding = model(; x)` needs no observations,
`authored_values(built, binding)` lists the same records as
`authored_values(built, bind_data(binding))`.

A plan that was not lowered from an `@rkppl` program has no authored
statements to list and is refused.
"""
function authored_values(built, plan::StructuralPlan;
        u0 = nothing, args::Tuple = ())
    isbound(plan) || throw(ContractValidationError(
        "[authored_values] the plan is not bound: call bind_data first"))
    src = plan.draw_source
    src === nothing && throw(ContractValidationError(
        "[authored_values] the plan has no authored `@rkppl` program to list " *
        "(it was not lowered by `lower_rkppl`)"))
    _check_built_program(built, plan)
    layout = assign_layout(plan)
    u = u0 === nothing ? zeros(layout.total) : u0
    skip = union(src.inputs, src.observed, plan.conditioned)
    definitions = Dict{Symbol,Any}()
    names = Symbol[]
    _authored_names!(names, definitions, src.model.args)
    filter!(n -> !(n in skip) && !_internal_name(n), names)
    proof = _PositiveProof(definitions, _positive_sites(layout), plan, src.mod,
        Dict{Symbol,Bool}(), Set{Symbol}())
    # A local or eliminated value may have no port. A failure to prepare a
    # port that is present must reach the caller.
    filter!(n -> haskey(built.spec.ports, n) && !haskey(WORKFLOW_WANTS, n), names)
    isempty(names) && return _AuthoredValue[]
    # Every value and every read set at `u` from one query: one preparation and
    # one footprint compilation however many values are listed, instead of one
    # compiled query per value (snag `authored-values-0303ca11`, todo `02s20o3`).
    query = prepare_query(built, plan, Tuple(names))
    # The query is called only here, so its steps are interpreted.
    # `query(u, args...)` would first compile it as one function.
    all_values = Base.invokelatest(ReactiveKernels._call_once, query, u, args...)
    length(names) == 1 && (all_values = (all_values,))
    footprints = ReactiveKernels.partition_footprints(query, u, args...)
    return _authored_records(names, all_values, footprints, proof)
end

# The result tuple's type depends on every output. Iterating a dynamically
# typed zip specializes on that tuple and copies it on each step. Index it
# directly so only the individual value's type matters for its shape.
Base.@nospecializeinfer function _authored_records(names, @nospecialize(values::Tuple),
        footprints, proof)
    records = sizehint!(_AuthoredValue[], length(names))
    for i in eachindex(names, footprints)
        shape = _authored_shape(getfield(values, i))
        shape === nothing && continue
        name = names[i]
        reads = footprints[i].unconstrained
        push!(records, (; name, shape,
            reads = reads isa Symbol ? reads : collect(Int, reads),
            positive = _proven_positive(proof, name)))
    end
    return records
end

_internal_name(n::Symbol) = _generated_value_name(n) || startswith(String(n), "_ppl_")

# A listed value's shape: `()` for a real number, its `size` for an array of
# real numbers, and `nothing` for any other value, which is not listed. A
# tuple such as BRM's HSGP `<term>_basis` is not a number (snag
# `ReactiveKernelsPPL/snags?sig=authored-values-275b5042`).
_authored_shape(::Real) = ()
_authored_shape(value::AbstractArray{<:Real}) = size(value)
_authored_shape(_) = nothing

# The names the statements write, in order, and each plain definition's
# right side (`r = exp(mu)`), which the positivity proof reads.
function _authored_names!(names::Vector{Symbol}, definitions, stmts,
        seen = Set{Symbol}(); local_scope = false)
    for st in stmts
        st isa Expr || continue
        if st.head === :macrocall
            _authored_names!(names, definitions, Any[st.args[end]], seen; local_scope)
        elseif st.head === :block
            _authored_names!(names, definitions, st.args, seen; local_scope)
        elseif st.head === :for && length(st.args) == 2
            # A `@plate` or `@scan` loop: its index is no value.
            _authored_names!(names, definitions, Any[st.args[2]], seen; local_scope = true)
        elseif (st.head === :(=) && length(st.args) == 2) ||
                (st.head === :call && length(st.args) == 3 && _symbol_in(st.args[1], (:~, :.~)))
            lhs = st.head === :(=) ? st.args[1] : st.args[2]
            written = if st.head === :(=)
                sort!(collect(_collect_lhs_binders!(Set{Symbol}(), lhs)))
            else
                _sampled_lhs_names!(Symbol[], lhs)
            end
            for n in written
                n in seen && continue
                push!(seen, n)
                push!(names, n)
            end
            # A bare cell local can shadow an outer name.
            !local_scope && st.head === :(=) && lhs isa Symbol && (definitions[lhs] = st.args[2])
        end
    end
    return names
end

# A sampled site's value is positive by its support: the authored name of
# every layout entry whose transform maps onto positive values.
function _positive_sites(layout::LayoutTable)
    sites = Set{Symbol}()
    unproved = Set{Symbol}()
    authored = Dict{Symbol,Symbol}(k => first(v) for (k, v) in layout.cell_latents)
    for e in layout.entries
        positive = e.transform in (:exp, :logistic, :simplex) ||
            (e.transform in (:floored, :interval) && _nonnegative_bound(e.lo))
        push!(positive ? sites : unproved, get(authored, e.name, e.name))
    end
    return setdiff!(sites, unproved)
end
_nonnegative_bound(lo::Real) = !isnan(lo) && lo >= 0
_nonnegative_bound(lo::AbstractArray{<:Real}) = !isempty(lo) && all(x -> !isnan(x) && x >= 0, lo)
_nonnegative_bound(_) = false

struct _PositiveProof
    definitions::Dict{Symbol,Any}
    sites::Set{Symbol}
    plan::StructuralPlan
    mod::Module
    memo::Dict{Symbol,Bool}
    active::Set{Symbol}
end

function _proven_positive(p::_PositiveProof, name::Symbol)
    haskey(p.memo, name) && return p.memo[name]
    name in p.active && return false
    push!(p.active, name)
    result = name in p.sites ||
        (haskey(p.definitions, name) ? _proven_positive(p, p.definitions[name]) :
            _positive_data(p.plan, name))
    delete!(p.active, name)
    return p.memo[name] = result
end

_proven_positive(::_PositiveProof, x::Real) = x > 0
_proven_positive(::_PositiveProof, _) = false

const _POSITIVE_OF_ANYTHING = (:exp, :exp2, :exp10, :logistic, :log1pexp, :cosh)
const _POSITIVE_OF_POSITIVES = (:+, :*, :/, :sqrt, :inv, :min)

# The scalar rules below apply only where Julia calls the function on
# real numbers (09cvrd1). For example exp([0 -1; 1 0]) has a negative
# entry, and even a strictly positive matrix can have a negative inverse
# entry. Determine the operand kind structurally, never by sampling u0.
function _real_operand(p::_PositiveProof, x, dotted)
    info = _value_metadata(p.plan, x, Set{Symbol}(); data_axes = true)
    T = _OS.type_bound(info)
    T === Union{} && return false
    return T <: Real || (dotted && T <: AbstractArray{<:Real})
end

function _proven_positive(p::_PositiveProof, ex::Expr)
    pos(a) = _proven_positive(p, a)
    broadcast = _is_dotted_call(ex)
    if broadcast || (ex.head === :call && !isempty(ex.args))
        f = _undotted_head(ex.args[1])
        f === nothing && return false
        mod = ex.args[1] isa GlobalRef ? ex.args[1].mod : p.mod
        _standard_binding(mod, f) || return false
        args = broadcast ? ex.args[2].args : ex.args[2:end]
        f === :ifelse && return length(args) == 3 && pos(args[2]) && pos(args[3])
        dotted = broadcast || _is_dotted_operator_call(ex)
        all(a -> _real_operand(p, a, dotted), args) || return false
        f in _POSITIVE_OF_ANYTHING && return length(args) == 1
        f === :^ && return length(args) == 2 && pos(args[1])
        f === :max && return any(pos, args)
        f in _POSITIVE_OF_POSITIVES && return !isempty(args) && all(pos, args)
        return false
    elseif ex.head in (:if, :elseif) && length(ex.args) == 3
        return pos(ex.args[2]) && pos(ex.args[3])
    elseif ex.head === :ref && !isempty(ex.args)
        # An entry of a value all of whose entries are positive.
        return pos(ex.args[1])
    elseif ex.head === :block
        items = [a for a in ex.args if !(a isa LineNumberNode)]
        return length(items) == 1 && pos(only(items))
    end
    return false
end

# `+`, `.+` and `Base.:+` name the same function.
function _undotted_head(f)
    f isa GlobalRef && return f.name
    f isa Symbol || return nothing
    s = String(f)
    return startswith(s, ".") && length(s) > 1 ? Symbol(s[2:end]) : f
end

# The function the model's module calls under `f` is the standard one: the
# module binds nothing under the name, or the function Base or
# LogExpFunctions defines under it.
function _standard_binding(mod::Module, f::Symbol)
    isdefined(mod, f) || return true
    g = getfield(mod, f)
    return any(m -> isdefined(m, f) && getfield(m, f) === g, (Base, LogExpFunctions))
end

# Data whose bound value is a positive number, or numbers all positive.
function _positive_data(plan::StructuralPlan, name::Symbol)
    for key in (_bound_value_input(name), name)
        haskey(plan.columns, key) || continue
        v = plan.columns[key]
        v isa Real && return v > 0
        v isa AbstractArray{<:Real} && return !isempty(v) && all(>(0), v)
        return false
    end
    return false
end
