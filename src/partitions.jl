# Random partitions: the Chinese restaurant process law of cluster labels, and
# the number of clusters that sizes per-cluster arrays.
#
# A partition is a vector of cluster labels in order of first appearance
# (canonical labels): `z[1] == 1`, and each later `z[i]` is an existing label or
# the next one, `z[i] <= maximum(z[1:i-1]) + 1`. Canonical labels are one to one
# with set partitions, so a law over them is a law over partitions.
#
# Observed (`model | (; y, z)`), the law is an ordinary density of `alpha`, and
# `nclusters(z)` sizes the per-cluster arrays as any data-derived extent does.
# Unobserved, `z` has no fixed coordinate layout: the arrays it sizes grow with
# the number of occupied clusters, so lowering refuses it and names the
# particle samplers that condition `z` themselves.
#
# The density is owned by ReactiveKernelsDistributionKernels
# (`chinese_restaurant_process` / `chinese_restaurant_process_logdensity`):
# an observed `z ~ ChineseRestaurantProcess(alpha, n)` lowers directly to its
# graph (`_crp_observation_rhs` in `vector_observations.jl`, and
# `sampling_distribution_graph` for qualified or plate calls), with no
# `sampling_logdensity` callback in the compiled kernel. Direct callers of
# `sampling_logdensity` delegate to that same DistributionKernels kernel.

"""
    ChineseRestaurantProcess(alpha, n)

The Chinese restaurant process law of a random partition of `1:n` with
concentration `alpha > 0`, also called the Ewens distribution or the Dirichlet
process partition. Its value is a vector of `n` cluster labels in order of
first appearance: `z[1] == 1`, and each `z[i]` is an existing label or the next
one. Observation `i` joins an existing cluster with probability proportional to
its size and opens a new one with probability proportional to `alpha`. The log
density of a partition with `K` clusters of sizes `n_k` is the Ewens formula
`K log(alpha) + loggamma(alpha) - loggamma(alpha + n) + Σ loggamma(n_k)`.
Labels that are not in order of first appearance have log density `-Inf`, a
label vector whose length is not `n` throws a `DimensionMismatch`, and a
concentration that is not finite and positive, or a negative `n`, throws a
`DomainError`.

It is the law of the labels of a Dirichlet process mixture without a bound on
the number of clusters. [`nclusters`](@ref) sizes the per-cluster parameters:
`z ~ ChineseRestaurantProcess(alpha, length(y))`,
`mu[1:nclusters(z)] .~ Normal(0, s0)` and `y .~ Normal.(mu[z], s)`. Observed,
`model(; inputs...) | (; y, z)` is an ordinary model of the continuous
parameters at that partition. An unobserved partition has no fixed coordinate
layout, since the arrays it sizes grow with its number of clusters, and lowering
refuses it. The particle samplers `partition_smc` and `partition_gibbs` sample
it.
"""
struct ChineseRestaurantProcess{T<:Real}
    alpha::T
    n::Int
    function ChineseRestaurantProcess(alpha::T, n::Integer) where {T<:Real}
        isfinite(alpha) && alpha > 0 || throw(DomainError(alpha,
            "ChineseRestaurantProcess needs a finite concentration alpha > 0"))
        n >= 0 || throw(DomainError(n,
            "ChineseRestaurantProcess needs a nonnegative number of observations"))
        return new{T}(alpha, Int(n))
    end
end

"""
    nclusters(z)

The number of clusters that the labels `z` occupy, in order of first
appearance: the largest label, and `0` for no labels. In a model it sizes the
per-cluster arrays of a partition `z ~ ChineseRestaurantProcess(alpha, n)`:
`mu[1:nclusters(z)] .~ Normal(0, s0)`.
"""
nclusters(z::AbstractVector{<:Integer}) = isempty(z) ? 0 : Int(maximum(z))

sampling_distribution_graph(::Type{<:ChineseRestaurantProcess}, args::Tuple) =
    length(args) == 2 ?
        Expr(:call, GlobalRef(DistributionKernelSources, :chinese_restaurant_process), args...) :
        nothing

const _CRP_DENSITY_LOCK = ReentrantLock()
const _CRP_DENSITY = Ref{Any}(nothing)
function _crp_density()
    lock(_CRP_DENSITY_LOCK) do
        f = _CRP_DENSITY[]
        if f === nothing
            f = Base.invokelatest(ReactiveKernels.prepare,
                DistributionKernelSources.chinese_restaurant_process_logdensity)
            _CRP_DENSITY[] = f
        end
        return f
    end
end

sampling_logdensity(d::ChineseRestaurantProcess, z) =
    Base.invokelatest(_crp_density(), z, d.alpha, d.n)

# Sequential seating: observation `i` joins cluster `k` with probability
# `n_k / (alpha + i - 1)` or opens the next one.
function sampling_draw(rng, d::ChineseRestaurantProcess)
    z = Vector{Int}(undef, d.n)
    counts = Int[]
    for i in 1:d.n
        u = rand(rng) * (d.alpha + (i - 1))
        k, acc = length(counts) + 1, zero(u)
        for j in eachindex(counts)
            acc += counts[j]
            u < acc && (k = j; break)
        end
        k > length(counts) && push!(counts, 0)
        counts[k] += 1
        z[i] = k
    end
    return z
end

# An observed partition is the caller's labels. `z ~
# ChineseRestaurantProcess(alpha, n)` observed at `z = [1, 1, 2]` lowers as the
# data definition `z = <labels>` that its law observes, as `z = labels; z ~
# ChineseRestaurantProcess(alpha, n)` does: `mu[z]` gathers by data and
# `1:nclusters(z)` is a size the data decide. Which law it is decides this,
# so it is structure (`_holds_partition`).
_holds_partition(constructor) = false
_holds_partition(::Type{<:ChineseRestaurantProcess}) = true

# The value a law's constructor names in `mod`, or `nothing`: a name or an
# alias, a path through modules (`ReactiveKernelsPPL.ChineseRestaurantProcess`)
# or a captured binding. A name in `names` is the model's own value.
function _head_value(head, mod::Module, names = ())
    if head isa Symbol
        head in names && return nothing
    elseif Meta.isexpr(head, :., 2) && head.args[2] isa QuoteNode &&
            head.args[2].value isa Symbol
        parent = _value_path_module(head.args[1], mod, names)
        parent === nothing && return nothing
        head = GlobalRef(parent, head.args[2].value)
    end
    return _callee_binding(head, mod)
end
_law_constructor(rhs, mod::Module, names = ()) =
    Meta.isexpr(rhs, :call) && !isempty(rhs.args) ? _head_value(rhs.args[1], mod, names) : nothing

# The names a model's statements declare, which shadow the module's.
function _statement_names(ast::Expr)
    names = Set{Symbol}()
    for raw in ast.args
        st = raw isa Expr && !_is_block_macro(raw) ? _unwrap_trivia(raw) : raw
        st isa Expr || continue
        lhs = Meta.isexpr(st, :(=), 2) ? st.args[1] :
            _is_sample(st) || _is_broadcast_sample(st) ? st.args[2] : nothing
        Meta.isexpr(lhs, :ref) && (lhs = lhs.args[1])
        lhs isa Symbol && push!(names, lhs)
    end
    return names
end

# The rewrite of each observed partition: `ast` with the definitions appended,
# `data` reading their inputs, and the names rewritten. `values`, when given,
# are the caller's (read only).
function _observed_partition_definitions(ast::Expr, data::Set{Symbol}, observing,
        mod::Module; values = nothing)
    defs = Any[]
    names = Symbol[]
    declared = union(_statement_names(ast), data)
    for raw in ast.args
        raw isa Expr && !_is_block_macro(raw) || continue
        st = _unwrap_trivia(raw)
        _is_sample(st) && st.args[2] isa Symbol || continue
        z = st.args[2]
        _symbol_in(z, observing) || continue
        _holds_partition(_law_constructor(st.args[3], mod, declared)) || continue
        v = values === nothing ? nothing : get(values, z, nothing)
        v === nothing || v isa AbstractVector || _sfail("partition $z is observed " *
            "as a $(typeof(v)); observe its labels as a vector, one per element")
        input = _bound_value_input(z)
        (input in data || _mentions_symbol(ast, input)) &&
            _sfail("partition $z: the internal name $input is already used " *
                "by the model or its data")
        delete!(data, z)
        push!(data, input)
        push!(names, z)
        push!(defs, Expr(:(=), z,
            Expr(:call, GlobalRef(@__MODULE__, :_bound_array_value), input)))
    end
    isempty(defs) && return ast, names
    return Expr(:block, ast.args..., defs...), names
end

function sampling_geometry(::Type{<:ChineseRestaurantProcess}, args, shape)
    throw(ArgumentError("an unobserved `ChineseRestaurantProcess` partition has no " *
        "fixed coordinate layout: the arrays it sizes grow with its number of clusters. " *
        "Observe it to fit the model at one partition (`model(; inputs...) | (; y, z)`), " *
        "or sample it with the particle samplers `partition_smc` and `partition_gibbs` " *
        "(load SequentialMonteCarlo, WarmupHMC, LogDensityProblems, Random and Distributions)"))
end
