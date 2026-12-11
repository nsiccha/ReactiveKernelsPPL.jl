# ── The values a model's author wrote ─────────────────────────────────────
#
# A public listing of a bound model's authored values, one record each, for a
# consumer that picks some of them by their structure, such as PreWarmupHMC's
# automatic centre candidates (todo `ReactiveKernelsPPL/todos/
# 2026-12-11T20-33-58-099-09cvrd1`, decision `BatchedNUTS:initialization:
# package:snag.automatic-centre-a02a8e04/decisions/2026-12-11T20-20-15-390-0cmrdw8`).

"""
    authored_values(built, plan; u0 = zeros(built.layout.total), args = ())
        -> Vector{NamedTuple{(:name, :shape, :reads, :positive)}}

One record per value the model's author wrote, in authoring order: every name
a statement of the `@rkppl` program defines (`r = exp(mu)`), samples
(`sigma ~ Exponential(1)`, on its value scale), declares (`z[1:3] .~ …`) or
writes in a `@plate` cell or a `@scan` (`w[i] ~ …`, `h[t] ~ …`). Data, observed
names and internal names (`_ppl_…`, `_rkppl_…`) are not listed, nor is a name
that `prepare_query` does not serve.

- `name`: the `Symbol` that `prepare_query(built, plan, (name,))` takes.
- `shape`: the value's `size` at the bound data, `()` for a number.
- `reads`: the positions of the unconstrained vector the value reads,
  `ReactiveKernels.partition_footprint(prepare_query(built, plan, (name,)),
  u0, args...).unconstrained`: a sorted index vector, or `:whole`. It is the
  structural read set: both arms of a branch, and reads whose derivative
  vanishes at `u0`.
- `positive`: `true` only when the program proves the value strictly positive
  for every coordinate vector: a sampled value whose support is positive (a
  positive family, a lower bound of zero or more, the unit interval, a
  simplex), a positive number, data whose bound entries are all positive,
  `exp`, `exp2`, `exp10`, `logistic`, `log1pexp` and `cosh` of anything, and
  sums, products, quotients, `sqrt`, `inv`, powers (`x ^ p`), `max` and `min`
  of proven-positive values, an entry of one, or a branch whose arms both
  are. Anything else is `false`, also where the value is positive but the
  program does not prove it.

`u0` is the point the values and footprints are evaluated at (any point
gives the same `shape` and `reads`); `args` are the further arguments a
query of this model takes after `u`, such as its integer state.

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
    u = u0 === nothing ? zeros(built.layout.total) : u0
    skip = union(src.inputs, src.observed, plan.conditioned)
    definitions = Dict{Symbol,Any}()
    names = Symbol[]
    _authored_names!(names, definitions, src.model.args)
    filter!(n -> !(n in skip) && !_internal_name(n), names)
    proof = _PositiveProof(definitions, _positive_sites(built.layout), plan, src.mod,
        Dict{Symbol,Bool}(), Set{Symbol}())
    records = NamedTuple{(:name, :shape, :reads, :positive),
        Tuple{Symbol,Tuple{Vararg{Int}},Union{Vector{Int},Symbol},Bool}}[]
    for name in names
        q = try
            prepare_query(built, plan, (name,))
        catch e
            e isa ContractValidationError || rethrow()
            continue
        end
        value = Base.invokelatest(q, u, args...)
        reads = ReactiveKernels.partition_footprint(q, u, args...).unconstrained
        push!(records, (; name, shape = value isa AbstractArray ? size(value) : (),
            reads = reads isa Symbol ? reads : collect(Int, reads),
            positive = _proven_positive(proof, name)))
    end
    return records
end

_internal_name(n::Symbol) = startswith(String(n), "_")

# The names the statements write, in order, and each plain definition's
# right side (`r = exp(mu)`), which the positivity proof reads.
function _authored_names!(names::Vector{Symbol}, definitions, stmts)
    for st in stmts
        st isa Expr || continue
        if st.head === :macrocall
            _authored_names!(names, definitions, Any[st.args[end]])
        elseif st.head === :block
            _authored_names!(names, definitions, st.args)
        elseif st.head === :for && length(st.args) == 2
            # A `@plate` or `@scan` loop: its index is no value.
            _authored_names!(names, definitions, Any[st.args[2]])
        elseif (st.head === :(=) && length(st.args) == 2) ||
                (st.head === :call && length(st.args) == 3 && _symbol_in(st.args[1], (:~, :.~)))
            lhs = st.head === :(=) ? st.args[1] : st.args[2]
            written = Set{Symbol}()
            _collect_lhs_binders!(written, lhs)
            for n in sort!(collect(written))
                n in names || push!(names, n)
            end
            st.head === :(=) && lhs isa Symbol && (definitions[lhs] = st.args[2])
        end
    end
    return names
end

# A sampled site's value is positive by its support: the authored name of
# every layout entry whose transform maps onto positive values.
function _positive_sites(layout::LayoutTable)
    sites = Set{Symbol}()
    authored = Dict{Symbol,Symbol}(k => first(v) for (k, v) in layout.cell_latents)
    for e in layout.entries
        positive = e.transform in (:exp, :logistic, :simplex) ||
            (e.transform in (:floored, :interval) && _nonnegative_bound(e.lo))
        positive && push!(sites, get(authored, e.name, e.name))
    end
    return sites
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
const _POSITIVE_OF_POSITIVES = (:+, :*, :/, :sqrt, :inv, :min, :max, :^)

function _proven_positive(p::_PositiveProof, ex::Expr)
    pos(a) = _proven_positive(p, a)
    if ex.head === :call && !isempty(ex.args)
        f = _undotted_head(ex.args[1])
        f === nothing && return false
        _standard_binding(p.mod, f) || return false
        args = ex.args[2:end]
        f in _POSITIVE_OF_ANYTHING && return length(args) == 1
        f === :^ && return length(args) == 2 && pos(args[1])
        f === :max && return any(pos, args)
        f in _POSITIVE_OF_POSITIVES && return !isempty(args) && all(pos, args)
        f === :ifelse && return length(args) == 3 && pos(args[2]) && pos(args[3])
        return false
    elseif _is_dotted_call(ex) && ex.args[1] isa Symbol
        # `exp.(x)`, `max.(a, b)`: each entry is the function's value.
        return _proven_positive(p, Expr(:call, ex.args[1], ex.args[2].args...))
    elseif ex.head in (:if, :elseif) && length(ex.args) == 3
        return pos(ex.args[2]) && pos(ex.args[3])
    elseif ex.head === :ref && !isempty(ex.args)
        # An entry of a value all of whose entries are positive.
        return pos(ex.args[1])
    elseif ex.head === :block
        items = [a for a in ex.args if !(a isa LineNumberNode)]
        return !isempty(items) && pos(last(items))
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
