# Particle samplers for partition models (`z ~ ChineseRestaurantProcess(alpha,
# n)`): sequential Monte Carlo over the observations, each particle one
# partition of the observations seen so far, and Particle Gibbs (conditional
# SMC with a reference partition). Included by ReactiveKernelsPPLSMCExt; the
# structure they read is `src/partitions.jl`'s.
#
# Observation `p` joins cluster `k` of a particle's partition of `1:p-1` with
# prior probability `n_k / (alpha + p - 1)` and opens a new cluster with
# `alpha / (alpha + p - 1)`. The particle assigns it from the exact conditional
# over those options (the locally optimal proposal); its incremental weight is
# their total, the predictive density of observation `p` given the particle.
#
# - Conjugate cluster laws (`_ConjugatePair`) are integrated out: the particle
#   keeps per-cluster sufficient statistics and each predictive is closed form.
# - Otherwise the particle carries the cluster parameters. A new cluster's
#   parameters are one of `candidates` draws from the base law, and opening a
#   cluster weighs the candidates' average likelihood: an unbiased estimate of
#   its predictive (the auxiliary draws of Neal 2000, algorithm 8, as a
#   proposal). An observation's density given a cluster's parameters is the
#   model's own `:pointwise` term on a one-cluster binding of every
#   observation, computed once per cluster parameter value; base draws are the
#   model's own generation law of that binding with the shared values given.
# - Shared parameters (every other sampled parameter) start from prior draws.
#   After a resampling, fixed-kernel NUTS moves the shared and cluster
#   parameters of each particle given its partition, on the model's own
#   conditional binding at that partition (conjugate cluster parameters are
#   drawn from their exact conditional first and dropped after).
#
# SequentialMonteCarlo draws from the default RNG of the running task, so each
# run happens in a task of its own, seeded from the caller's RNG.

import SequentialMonteCarlo: particleCopy!
using SequentialMonteCarlo: csmc!
using LogExpFunctions: logsumexp
using SpecialFunctions: loggamma

# ── Conjugate pairs ─────────────────────────────────────────────────────────
#
# A conjugate pair is one or more cluster arrays and the one observation that
# reads them. Its hyperparameters are expressions of data and shared parameters,
# evaluated per particle; an observation-side hyperparameter may hold one value
# per observation.

abstract type _ConjugatePair end

# mu ~ Normal(m0, s0), y ~ Normal(mu[z], s): statistics Σ y/s², Σ 1/s².
struct _NormalMean <: _ConjugatePair
    cluster::Symbol
    observation::Symbol
    hyper::Vector{Any}      # m0, s0, s
end
# s2 ~ InverseGamma(a0, b0), mu ~ Normal(m0, sqrt(s2 / kappa0)),
# y ~ Normal(mu[z], sqrt(s2[z])): statistics n, Σ (y - m0), Σ (y - m0)².
struct _NormalInverseGamma <: _ConjugatePair
    mean::Symbol
    variance::Symbol
    observation::Symbol
    hyper::Vector{Any}      # m0, kappa0, a0, b0
end
# p ~ Beta(a, b), y ~ Bernoulli(p[z]): statistics successes, failures.
struct _BetaBernoulli <: _ConjugatePair
    cluster::Symbol
    observation::Symbol
    hyper::Vector{Any}      # a, b
end
# p ~ Beta(a, b), y ~ Binomial(N, p[z]): statistics successes, failures.
struct _BetaBinomial <: _ConjugatePair
    cluster::Symbol
    observation::Symbol
    hyper::Vector{Any}      # a, b, N
end
# lambda ~ Gamma(a, theta) (shape, scale), y ~ Poisson(lambda[z]):
# statistics Σ y, count.
struct _GammaPoisson <: _ConjugatePair
    cluster::Symbol
    observation::Symbol
    hyper::Vector{Any}      # a, theta
end
# eachrow(P[1:nclusters(z), 1:L]) .~ Dirichlet(a) (or eachcol),
# y[i] ~ Categorical(P[z[i], :]) (or broadcast): statistics total, counts[1:L].
struct _DirichletCategorical <: _ConjugatePair
    cluster::Symbol
    observation::Symbol
    orientation::Symbol     # :rows or :cols
    ncategories::Int
    hyper::Vector{Any}      # [a] or [L, a0]
end
_nstats(::_ConjugatePair) = 2
_nstats(::_NormalInverseGamma) = 3
_nstats(p::_DirichletCategorical) = p.ncategories + 1

_op_name(head::GlobalRef) = head.name
_op_name(head::Symbol) = head
_op_name(head) = nothing

function _cluster_index(ex, cluster::Symbol, partition::Symbol, cell_index)
    Meta.isexpr(ex, :ref, 2) && ex.args[1] === cluster || return false
    idx = ex.args[2]
    cell_index === nothing && return idx === partition
    return Meta.isexpr(idx, :ref, 2) && idx.args[1] === partition && idx.args[2] === cell_index
end

function _sqrt_arg(ex)
    if Meta.isexpr(ex, :call, 2) && _op_name(ex.args[1]) === :sqrt
        return ex.args[2]
    end
    if PPL._is_dotted_call(ex) && _op_name(ex.args[1]) === :sqrt && length(ex.args[2].args) == 1
        return only(ex.args[2].args)
    end
    return nothing
end

function _sqrt_cluster_index(ex, cluster::Symbol, partition::Symbol, cell_index)
    inner = _sqrt_arg(ex)
    inner !== nothing && _cluster_index(inner, cluster, partition, cell_index) && return true
    if Meta.isexpr(ex, :ref, 2) && _sqrt_arg(ex.args[1]) === cluster
        idx = ex.args[2]
        cell_index === nothing && return idx === partition
        return Meta.isexpr(idx, :ref, 2) && idx.args[1] === partition && idx.args[2] === cell_index
    end
    return false
end

function _nig_kappa(ex, variance::Symbol, cluster_names)
    inner = _sqrt_arg(ex)
    inner === nothing && return nothing
    inner === variance && return 1.0
    if Meta.isexpr(inner, :call, 3) && _op_name(inner.args[1]) in (:./, :/) &&
            inner.args[2] === variance
        kappa0 = inner.args[3]
        any(in(cluster_names), PPL._value_symbols(kappa0)) && return nothing
        return kappa0
    end
    return nothing
end

function _cluster_slice_index(ex, cluster::Symbol, orientation::Symbol, partition::Symbol,
        cell_index)
    if cell_index !== nothing
        Meta.isexpr(ex, :ref, 3) && ex.args[1] === cluster || return false
        idx = orientation === :rows ? ex.args[2] : ex.args[3]
        other = orientation === :rows ? ex.args[3] : ex.args[2]
        return other === :(:) && Meta.isexpr(idx, :ref, 2) &&
            idx.args[1] === partition && idx.args[2] === cell_index
    end
    slice_fn = orientation === :rows ? :eachrow : :eachcol
    if Meta.isexpr(ex, :call, 2) && _op_name(ex.args[1]) === slice_fn &&
            Meta.isexpr(ex.args[2], :ref, 3) && ex.args[2].args[1] === cluster
        idx = orientation === :rows ? ex.args[2].args[2] : ex.args[2].args[3]
        other = orientation === :rows ? ex.args[2].args[3] : ex.args[2].args[2]
        return idx === partition && other === :(:)
    end
    if Meta.isexpr(ex, :ref, 2) && ex.args[2] === partition &&
            Meta.isexpr(ex.args[1], :call, 2) && _op_name(ex.args[1].args[1]) === slice_fn &&
            ex.args[1].args[2] === cluster
        return true
    end
    return false
end

function _obs_hyper(ex, cell_index)
    cell_index === nothing && return ex
    !(cell_index in PPL._value_symbols(ex)) && return ex
    Meta.isexpr(ex, :ref, 2) && ex.args[2] === cell_index && ex.args[1] isa Symbol &&
        return ex.args[1]
    return nothing
end

function _slice_length(layout::PPL.LayoutTable, c::PPL._ClusterArray)
    i = findfirst(e -> e.name === c.name, layout.entries)
    i === nothing && error("cluster array `$(c.name)` missing from layout")
    dims = layout.entries[i].dims
    length(dims) == 2 || error("cluster slice array `$(c.name)` needs 2D dims, got $dims")
    return c.orientation === :rows ? dims[2] : dims[1]
end

# The conjugate pairs covering every cluster array and observation, or `nothing`.
function _conjugate_pairs(s::PPL._PartitionStructure, layout::PPL.LayoutTable)
    pairs = _ConjugatePair[]
    cluster_names = Set(c.name for c in s.clusters)
    cluster_readers = Dict(c.name => Symbol[c2.name for c2 in s.clusters
        if any(a -> c.name in PPL._value_symbols(a), c2.args)] for c in s.clusters)
    obs_readers = Dict(c.name => Symbol[o.name for o in s.observations
        if any(a -> c.name in PPL._value_symbols(a), o.args)] for c in s.clusters)
    claimed = Set{Symbol}()
    for o in s.observations
        used = [c for c in s.clusters if any(a -> c.name in PPL._value_symbols(a), o.args)]
        isempty(used) && return nothing
        all(c -> obs_readers[c.name] == [o.name] && !(c.name in claimed), used) || return nothing
        pair = if length(used) == 1
            c = only(used)
            isempty(cluster_readers[c.name]) || return nothing
            any(a -> any(in(cluster_names), PPL._value_symbols(a)), c.args) && return nothing
            reading = [i for (i, a) in enumerate(o.args)
                if any(in(cluster_names), PPL._value_symbols(a))]
            length(reading) == 1 || return nothing
            position = only(reading)
            if c.orientation === :vector &&
                    _cluster_index(o.args[position], c.name, s.partition, o.cell_index)
                if c.head === :Normal && length(c.args) == 2 &&
                        o.head === :Normal && length(o.args) == 2 && position == 1
                    s_arg = _obs_hyper(o.args[2], o.cell_index)
                    s_arg === nothing ? nothing : _NormalMean(c.name, o.name, Any[c.args..., s_arg])
                elseif c.head === :Beta && length(c.args) == 2 &&
                        o.head === :Bernoulli && length(o.args) == 1
                    _BetaBernoulli(c.name, o.name, Any[c.args...])
                elseif c.head === :Beta && length(c.args) == 2 &&
                        o.head === :Binomial && length(o.args) == 2 && position == 2
                    N_arg = _obs_hyper(o.args[1], o.cell_index)
                    N_arg === nothing ? nothing :
                        _BetaBinomial(c.name, o.name, Any[c.args..., N_arg])
                elseif c.head === :Gamma && length(c.args) == 2 &&
                        o.head === :Poisson && length(o.args) == 1
                    _GammaPoisson(c.name, o.name, Any[c.args...])
                else
                    nothing
                end
            elseif c.orientation in (:rows, :cols) && c.head === :Dirichlet &&
                    length(c.args) in (1, 2) && o.head === :Categorical && length(o.args) == 1 &&
                    _cluster_slice_index(o.args[1], c.name, c.orientation, s.partition, o.cell_index)
                _DirichletCategorical(c.name, o.name, c.orientation,
                    _slice_length(layout, c), Any[c.args...])
            else
                nothing
            end
        elseif length(used) == 2 && o.head === :Normal && length(o.args) == 2
            c1, c2 = used[1], used[2]
            mu_c, s2_c = if _cluster_index(o.args[1], c1.name, s.partition, o.cell_index) &&
                    _sqrt_cluster_index(o.args[2], c2.name, s.partition, o.cell_index)
                c1, c2
            elseif _cluster_index(o.args[1], c2.name, s.partition, o.cell_index) &&
                    _sqrt_cluster_index(o.args[2], c1.name, s.partition, o.cell_index)
                c2, c1
            else
                nothing, nothing
            end
            if mu_c !== nothing && mu_c.orientation === :vector && s2_c.orientation === :vector &&
                    s2_c.head === :InverseGamma && length(s2_c.args) == 2 &&
                    !any(a -> any(in(cluster_names), PPL._value_symbols(a)), s2_c.args) &&
                    mu_c.head === :Normal && length(mu_c.args) == 2 &&
                    !any(in(cluster_names), PPL._value_symbols(mu_c.args[1])) &&
                    isempty(cluster_readers[mu_c.name]) &&
                    cluster_readers[s2_c.name] == [mu_c.name]
                kappa0 = _nig_kappa(mu_c.args[2], s2_c.name, cluster_names)
                kappa0 === nothing ? nothing :
                    _NormalInverseGamma(mu_c.name, s2_c.name, o.name,
                        Any[mu_c.args[1], kappa0, s2_c.args[1], s2_c.args[2]])
            else
                nothing
            end
        else
            nothing
        end
        pair === nothing && return nothing
        for c in used
            push!(claimed, c.name)
        end
        push!(pairs, pair)
    end
    claimed == cluster_names || return nothing
    return pairs
end

# A hyperparameter at observation `i`: a scalar, or one entry per observation.
_at(v::Real, i) = v
_at(v::AbstractVector, i) = v[i]

_eval_hyper(problem, pair::_ConjugatePair, theta) =
    Any[_model_value(problem, a, theta) for a in pair.hyper]
function _eval_hyper(problem, pair::_NormalInverseGamma, theta)
    m0 = Float64(_model_value(problem, pair.hyper[1], theta))
    k0 = Float64(_model_value(problem, pair.hyper[2], theta))
    a0 = Float64(_model_value(problem, pair.hyper[3], theta))
    b0 = Float64(_model_value(problem, pair.hyper[4], theta))
    (isfinite(m0) && isfinite(k0) && k0 > 0 && isfinite(a0) && a0 > 0 &&
        isfinite(b0) && b0 > 0) || throw(DomainError((m0, k0, a0, b0),
        "Normal–inverse-gamma needs finite m0 and positive kappa0, a0, b0"))
    return Any[m0, k0, a0, b0]
end
function _eval_hyper(problem, pair::_DirichletCategorical, theta)
    raw = Any[_model_value(problem, a, theta) for a in pair.hyper]
    alpha = length(raw) == 1 ? Float64.(collect(raw[1])) :
        fill(Float64(raw[2]), Int(raw[1]))
    length(alpha) == pair.ncategories || throw(DimensionMismatch(
        "Dirichlet concentration has length $(length(alpha)), expected $(pair.ncategories)"))
    all(x -> isfinite(x) && x > 0, alpha) || throw(DomainError(alpha,
        "Dirichlet concentrations must be finite and positive"))
    return Any[alpha, sum(alpha)]
end

function _add!(stats, at, ::_NormalMean, h, y, i, sign)
    w = 1 / abs2(_at(h[3], i))
    stats[at + 1] += sign * w * y
    stats[at + 2] += sign * w
end
function _add!(stats, at, ::_NormalInverseGamma, h, y, i, sign)
    d = y - h[1]
    stats[at + 1] += sign
    stats[at + 2] += sign * d
    stats[at + 3] += sign * abs2(d)
end
function _add!(stats, at, ::_BetaBernoulli, h, y, i, sign)
    stats[at + 1] += sign * y
    stats[at + 2] += sign * (1 - y)
end
function _add!(stats, at, ::_BetaBinomial, h, y, i, sign)
    stats[at + 1] += sign * y
    stats[at + 2] += sign * (_at(h[3], i) - y)
end
function _add!(stats, at, ::_GammaPoisson, h, y, i, sign)
    stats[at + 1] += sign * y
    stats[at + 2] += sign
end
function _add!(stats, at, pair::_DirichletCategorical, h, y, i, sign)
    if isinteger(y) && 1 <= y <= pair.ncategories
        stats[at + 1] += sign
        stats[at + 1 + Int(y)] += sign
    end
end

# log p(y_i | the cluster's other observations), the cluster parameter
# integrated out under its base law. `stats === nothing` is an empty cluster.
_stat(stats, at, j) = stats === nothing ? 0.0 : stats[at + j]
function _predictive(::_NormalMean, h, stats, at, y, i)
    precision = 1 / abs2(h[2]) + _stat(stats, at, 2)
    mean = (h[1] / abs2(h[2]) + _stat(stats, at, 1)) / precision
    sd = sqrt(1 / precision + abs2(_at(h[3], i)))
    return -abs2((y - mean) / sd) / 2 - log(sd) - log(2π) / 2
end
function _nig_posterior(h, stats, at)
    m0, k0, a0, b0 = h[1], h[2], h[3], h[4]
    n = _stat(stats, at, 1)
    d1 = _stat(stats, at, 2)
    d2 = _stat(stats, at, 3)
    kn = k0 + n
    mn = m0 + d1 / kn
    an = a0 + n / 2
    bn = b0 + max(0.0, d2 - abs2(d1) / kn) / 2
    return mn, kn, an, bn
end
function _predictive(::_NormalInverseGamma, h, stats, at, y, i)
    mn, kn, an, bn = _nig_posterior(h, stats, at)
    scale2 = bn * (kn + 1) / kn
    return loggamma(an + 0.5) - loggamma(an) - log(2π * scale2) / 2 -
        (an + 0.5) * log1p(abs2(y - mn) / (2 * scale2))
end
function _predictive(::_BetaBernoulli, h, stats, at, y, i)
    a, b = h[1] + _stat(stats, at, 1), h[2] + _stat(stats, at, 2)
    return y == 1 ? log(a / (a + b)) : y == 0 ? log(b / (a + b)) : -Inf
end
_logbeta(a, b) = loggamma(a) + loggamma(b) - loggamma(a + b)
function _predictive(::_BetaBinomial, h, stats, at, y, i)
    N = _at(h[3], i)
    (isinteger(y) && 0 <= y <= N) || return -Inf
    a, b = h[1] + _stat(stats, at, 1), h[2] + _stat(stats, at, 2)
    return loggamma(N + 1) - loggamma(y + 1) - loggamma(N - y + 1) +
        _logbeta(y + a, N - y + b) - _logbeta(a, b)
end
function _predictive(::_GammaPoisson, h, stats, at, y, i)
    (isinteger(y) && y >= 0) || return -Inf
    shape = h[1] + _stat(stats, at, 1)
    scale = h[2] / (1 + _stat(stats, at, 2) * h[2])
    return loggamma(y + shape) - loggamma(shape) - loggamma(y + 1) -
        shape * log1p(scale) + y * (log(scale) - log1p(scale))
end
function _predictive(pair::_DirichletCategorical, h, stats, at, y, i)
    (isinteger(y) && 1 <= y <= pair.ncategories) || return -Inf
    ell = Int(y)
    return log(h[1][ell] + _stat(stats, at, 1 + ell)) -
        log(h[2] + _stat(stats, at, 1))
end

# One draw of the cluster parameter from its conditional given the cluster's
# observations, from the laws the model's own prior draws use (Distributions'
# with it loaded, `_generation_constructor`).
_law(head::Symbol, args...) = PPL._generation_constructor(Val(head))(args...)
function _conditional_draw(rng, ::_NormalMean, h, stats, at)
    precision = 1 / abs2(h[2]) + stats[at + 2]
    return (h[1] / abs2(h[2]) + stats[at + 1]) / precision + randn(rng) / sqrt(precision)
end
_conditional_draw(rng, ::Union{_BetaBernoulli,_BetaBinomial}, h, stats, at) =
    PPL.sampling_draw(rng, _law(:Beta, h[1] + stats[at + 1], h[2] + stats[at + 2]))
_conditional_draw(rng, ::_GammaPoisson, h, stats, at) =
    PPL.sampling_draw(rng, _law(:Gamma, h[1] + stats[at + 1], h[2] / (1 + stats[at + 2] * h[2])))

function _draw_pair!(values, rng, pair::_ConjugatePair, h, stats, offset, nstats, K)
    values[pair.cluster] = Float64[_conditional_draw(rng, pair, h, stats,
        (k - 1) * nstats + offset) for k in 1:K]
    return values
end
function _draw_pair!(values, rng, pair::_NormalInverseGamma, h, stats, offset, nstats, K)
    mu_vec = Vector{Float64}(undef, K)
    s2_vec = Vector{Float64}(undef, K)
    for k in 1:K
        at = (k - 1) * nstats + offset
        mn, kn, an, bn = _nig_posterior(h, stats, at)
        s2 = PPL.sampling_draw(rng, _law(:InverseGamma, an, bn))
        s2_vec[k] = s2
        mu_vec[k] = mn + randn(rng) * sqrt(s2 / kn)
    end
    values[pair.mean] = mu_vec
    values[pair.variance] = s2_vec
    return values
end
function _draw_pair!(values, rng, pair::_DirichletCategorical, h, stats, offset, nstats, K)
    L = pair.ncategories
    alpha = h[1]
    post = Vector{Float64}(undef, L)
    mat = pair.orientation === :rows ? Matrix{Float64}(undef, K, L) : Matrix{Float64}(undef, L, K)
    for k in 1:K
        at = (k - 1) * nstats + offset
        for ell in 1:L
            post[ell] = alpha[ell] + stats[at + 1 + ell]
        end
        draw = PPL.sampling_draw(rng, _law(:Dirichlet, post))
        if pair.orientation === :rows
            mat[k, :] = draw
        else
            mat[:, k] = draw
        end
    end
    values[pair.cluster] = mat
    return values
end

# ── The problem ────────────────────────────────────────────────────────────

mutable struct _PartitionProblem
    const plan::PPL.StructuralPlan        # every observation, z = ones(n)
    const inputs::Dict{Symbol,Any}        # the binding's inputs
    const observations::NamedTuple
    const sliced::Vector{Symbol}          # per-observation names a prefix slices
    const n::Int
    const structure::PPL._PartitionStructure
    const pairs::Union{Nothing,Vector{_ConjugatePair}}
    const offsets::Vector{Int}            # each pair's first statistic in a cluster
    const nstats::Int
    const built::Any
    const backend::Any
    const candidates::Int
    const moves::Int
    const max_tree_depth::Int
    const shared_prior::Any               # generation law of the shared parameters
    const cluster_prior::Any              # generation law of one cluster, shared given
    const pointwise::Any                  # one cluster's terms of every observation
    const layout::PPL.LayoutTable         # of `plan`
    conditional::Bool                     # Particle Gibbs: shared values fixed
    theta::NamedTuple                     # the fixed shared values when conditional
    stepsize::Float64
    acceptance::Vector{Float64}           # NUTS acceptance since the last adaptation
    targets::Dict{Vector{Int},Any}        # move targets of the current step
    targets_step::Int
end

_cluster_names(problem) = Tuple(c.name for c in problem.structure.clusters)

# The first `q` observations and per-observation data at partition `z`: the
# plan rebound, so its build serves every prefix and partition.
function _prefix_plan(problem, q, z)
    values = Dict{Symbol,Any}(problem.inputs)
    for name in problem.sliced
        v = haskey(problem.observations, name) ? getproperty(problem.observations, name) :
            PPL._bound_value(problem.plan, problem.plan.columns, name)
        values[name] = collect(selectdim(v, 1, 1:q))
    end
    values[problem.structure.partition] = collect(z)
    return PPL.bind_data(problem.plan, values)
end

# A value of the model's names (data, definitions and shared parameters) at the
# shared values `theta`.
function _model_value(problem, ex, theta::NamedTuple)
    s = problem.structure
    plan = problem.plan
    function lookup(n::Symbol)
        haskey(theta, n) && return getproperty(theta, n)
        haskey(problem.observations, n) && return getproperty(problem.observations, n)
        PPL._holds_bound_value(plan, plan.columns, n) &&
            return PPL._bound_value(plan, plan.columns, n)
        haskey(s.definitions, n) && return evaluate(s.definitions[n])
        throw(ArgumentError("the partition samplers have no value for `$n`"))
    end
    evaluate(e) = PPL._eval_value_expr(PPL._resolve_module_calls(e, s.mod, Set{Symbol}(),
        "partition model value"), lookup, :partition)
    return evaluate(ex)
end

# ── Particles ──────────────────────────────────────────────────────────────

mutable struct _CRPParticle
    p::Int
    z::Vector{Int}
    counts::Vector{Int}
    stats::Vector{Float64}           # conjugate statistics, `nstats` per cluster
    phi::Vector{NamedTuple}          # carried cluster parameters
    terms::Vector{Vector{Float64}}   # each carried cluster's observation terms
    theta::NamedTuple                # shared parameters
    alpha::Float64                   # the concentration at theta
    hyper::Vector{Vector{Any}}       # conjugate hyperparameters at theta
    logweight::Float64
    fresh::Bool                      # logweight is this step's own, not a copy's
end
_CRPParticle() = _CRPParticle(0, Int[], Int[], Float64[], NamedTuple[],
    Vector{Float64}[], (;), 1.0, Vector{Any}[], 0.0, false)

# Cluster parameters and their observation terms are never written in place,
# so copies share them.
function particleCopy!(dest::_CRPParticle, src::_CRPParticle)
    dest.p = src.p
    for f in (:z, :counts, :stats, :phi, :terms)
        a, b = getfield(dest, f), getfield(src, f)
        resize!(a, length(b))
        copyto!(a, b)
    end
    dest.theta, dest.alpha, dest.hyper = src.theta, src.alpha, src.hyper
    dest.logweight, dest.fresh = src.logweight, src.fresh
    return nothing
end

mutable struct _CRPScratch
    logw::Vector{Float64}
    candidates::Vector{NamedTuple}
    terms::Vector{Vector{Float64}}
end
_CRPScratch() = _CRPScratch(Float64[], NamedTuple[], Vector{Float64}[])

function _set_shared!(particle, problem, theta)
    particle.theta = theta
    particle.alpha = Float64(_model_value(problem, problem.structure.concentration, theta))
    particle.hyper = problem.pairs === nothing ? Vector{Any}[] :
        [_eval_hyper(problem, pair, theta) for pair in problem.pairs]
    return particle
end

_extract_cluster(c::PPL._ClusterArray, arr, k::Int) =
    c.orientation === :vector ? arr[k] :
    c.orientation === :rows ? Float64.(vec(arr[k, :])) :
    Float64.(vec(arr[:, k]))
_pack_one_cluster(c::PPL._ClusterArray, val) =
    c.orientation === :vector ? [val] :
    c.orientation === :rows ? reshape(Float64.(val), 1, :) :
    reshape(Float64.(val), :, 1)
_pack_clusters(c::PPL._ClusterArray, phis::Vector{NamedTuple}) =
    c.orientation === :vector ? Float64[getproperty(phi, c.name) for phi in phis] :
    c.orientation === :rows ?
        permutedims(reduce(hcat, [Float64.(getproperty(phi, c.name)) for phi in phis])) :
        reduce(hcat, [Float64.(getproperty(phi, c.name)) for phi in phis])

function _shared_draw(problem, rng)
    shared = problem.structure.shared
    isempty(shared) && return (;)
    draw = Base.invokelatest(problem.shared_prior.program, rng, problem.shared_prior.inputs, (;))
    return NamedTuple{Tuple(shared)}(Tuple(getproperty(draw, n) for n in shared))
end

# One cluster's parameters from the base law at theta.
function _cluster_draw(problem, rng, theta)
    q = problem.cluster_prior
    draw = Base.invokelatest(q.program, rng, merge(q.inputs, theta), (;))
    cs = problem.structure.clusters
    return NamedTuple{Tuple(c.name for c in cs)}(Tuple(
        _extract_cluster(c, getproperty(draw, c.name), 1) for c in cs))
end

# Every observation's log density given one cluster's parameters `phi`.
function _cluster_terms(problem, theta, phi)
    cs = problem.structure.clusters
    one_cluster = NamedTuple{Tuple(c.name for c in cs)}(Tuple(
        _pack_one_cluster(c, getproperty(phi, c.name)) for c in cs))
    values = merge(theta, one_cluster)
    pointwise = Base.invokelatest(problem.pointwise, PPL.unconstrain(problem.layout, values))
    terms = zeros(problem.n)
    for o in problem.structure.observations
        terms .+= vec(getproperty(pointwise, o.name))
    end
    return terms
end

_observed(problem, name, i) = getproperty(problem.observations, name)[i]

function _conjugate_term(problem, particle, k, i)
    stats = k > length(particle.counts) ? nothing : particle.stats
    total = 0.0
    for (j, pair) in enumerate(problem.pairs)
        at = (k - 1) * problem.nstats + problem.offsets[j]
        total += _predictive(pair, particle.hyper[j], stats, at,
            _observed(problem, pair.observation, i), i)
    end
    return total
end

function _add_observation!(particle, problem, k, i, sign)
    problem.pairs === nothing && return nothing
    for (j, pair) in enumerate(problem.pairs)
        at = (k - 1) * problem.nstats + problem.offsets[j]
        _add!(particle.stats, at, pair, particle.hyper[j],
            _observed(problem, pair.observation, i), i, sign)
    end
    return nothing
end

# The log weights of observation `p` joining each cluster of a particle's
# partition of 1:p-1, or opening one (one entry per candidate). `opened` is a
# carried cluster's parameters and terms to put first among the candidates: the
# reference's own, when it opened a cluster at `p`.
function _options!(logw, scratch, problem, particle, rng, p; opened = nothing)
    K = length(particle.counts)
    norm = log(particle.alpha + (p - 1))
    opening = p == 1 ? 0.0 : log(particle.alpha) - norm
    if problem.pairs !== nothing
        resize!(logw, K + 1)
        for k in 1:K
            logw[k] = log(particle.counts[k]) - norm + _conjugate_term(problem, particle, k, p)
        end
        logw[K + 1] = opening + _conjugate_term(problem, particle, K + 1, p)
        return logw
    end
    m = problem.candidates
    resize!(logw, K + m)
    for k in 1:K
        logw[k] = log(particle.counts[k]) - norm + particle.terms[k][p]
    end
    resize!(scratch.candidates, m)
    resize!(scratch.terms, m)
    for j in 1:m
        phi, terms = if j == 1 && opened !== nothing
            opened
        else
            draw = _cluster_draw(problem, rng, particle.theta)
            draw, _cluster_terms(problem, particle.theta, draw)
        end
        scratch.candidates[j], scratch.terms[j] = phi, terms
        logw[K + j] = opening - log(m) + terms[p]
    end
    return logw
end

# Assign observation `p`; returns the incremental log weight.
function _extend!(particle, problem, rng, p, scratch)
    logw = _options!(scratch.logw, scratch, problem, particle, rng, p)
    total = logsumexp(logw)
    choice = _categorical(rng, logw, total)
    K = length(particle.counts)
    k = min(choice, K + 1)
    if k == K + 1
        push!(particle.counts, 0)
        append!(particle.stats, zeros(problem.nstats))
        if problem.pairs === nothing
            push!(particle.phi, scratch.candidates[choice - K])
            push!(particle.terms, scratch.terms[choice - K])
        end
    end
    particle.counts[k] += 1
    _add_observation!(particle, problem, k, p, 1)
    push!(particle.z, k)
    particle.p = p
    return total
end

function _categorical(rng, logw, total)
    u = rand(rng)
    acc = 0.0
    for i in eachindex(logw)
        acc += exp(logw[i] - total)
        u < acc && return i
    end
    return findlast(isfinite, logw)
end

# The incremental weight of a reference particle at step `p`, from its state:
# observation `p` taken out of its cluster, and the options at `p` summed.
# Conditional on the reference, a cluster it opened at `p` is one of the
# candidates, and the others are fresh base draws.
function _reference_logweight(problem, particle, p, scratch)
    k = particle.z[p]
    previous = _CRPParticle()
    particleCopy!(previous, particle)
    resize!(previous.z, p - 1)
    previous.counts[k] -= 1
    _add_observation!(previous, problem, k, p, -1)
    opened = nothing
    if previous.counts[k] == 0
        k == length(previous.counts) || error("a reference cluster opened out of order")
        pop!(previous.counts)
        resize!(previous.stats, length(previous.stats) - problem.nstats)
        if problem.pairs === nothing
            opened = (pop!(previous.phi), pop!(previous.terms))
        end
    end
    logw = _options!(scratch.logw, scratch, problem, previous, Random.default_rng(), p; opened)
    return logsumexp(logw)
end

# ── Moves of the continuous parameters given a partition ────────────────────

# The model's conditional binding at a particle's partition of 1:q, cached per
# step and partition.
function _move_target(problem, z, q)
    if problem.targets_step != q
        empty!(problem.targets)
        problem.targets_step = q
    end
    get!(problem.targets, collect(z)) do
        plan = _prefix_plan(problem, q, z)
        layout = PPL.assign_layout(plan)
        sampler = PPL.prepare_sampler(problem.built, plan, zeros(layout.total);
            backend = problem.backend)
        (; layout, sampler)
    end
end

# The cluster arrays of a particle: the carried values, or for conjugate
# clusters one draw from their exact conditional.
function _cluster_arrays(problem, particle, rng)
    cs = problem.structure.clusters
    names = Tuple(c.name for c in cs)
    problem.pairs === nothing && return NamedTuple{names}(Tuple(
        _pack_clusters(c, particle.phi) for c in cs))
    K = length(particle.counts)
    values = Dict{Symbol,Any}()
    for (j, pair) in enumerate(problem.pairs)
        _draw_pair!(values, rng, pair, particle.hyper[j], particle.stats,
            problem.offsets[j], problem.nstats, K)
    end
    return NamedTuple{names}(Tuple(values[n] for n in names))
end

_needs_moves(problem) = problem.moves > 0 &&
    (!isempty(problem.structure.shared) || problem.pairs === nothing)

# Fixed-kernel NUTS on the shared and cluster parameters given the particle's
# partition of its first `q` observations: unit metric, the problem's step size.
function _move!(particle, problem, rng, q = particle.p)
    _needs_moves(problem) || return particle
    target = _move_target(problem, view(particle.z, 1:q), q)
    u = PPL.unconstrain(target.layout, merge(particle.theta, _cluster_arrays(problem, particle, rng)))
    chain = FixedKernelNUTSState(Xoshiro(rand(rng, UInt64)), u;
        metric = LinearAlgebra.Diagonal(ones(length(u))), stepsize = problem.stepsize,
        max_tree_depth = problem.max_tree_depth)
    for _ in 1:problem.moves
        transition = fixed_kernel_nuts_step(chain, target.sampler)
        chain = transition.state
        push!(problem.acceptance, transition.stats.acceptance_rate)
    end
    moved = PPL.constrain(target.layout, chain.position)
    shared = problem.structure.shared
    _set_state!(particle, problem, q,
        NamedTuple{Tuple(shared)}(Tuple(getproperty(moved, n) for n in shared)),
        NamedTuple{_cluster_names(problem)}(Tuple(getproperty(moved, n)
            for n in _cluster_names(problem))))
    return particle
end

# Set a particle's shared values and (carried) cluster arrays, and recompute
# what depends on them: the conjugate statistics (weighted by shared values)
# and every carried cluster's observation terms.
function _set_state!(particle, problem, q, theta, clusters)
    _set_shared!(particle, problem, theta)
    if problem.pairs === nothing
        cs = problem.structure.clusters
        names = Tuple(c.name for c in cs)
        K = length(particle.counts)
        resize!(particle.phi, K)
        resize!(particle.terms, K)
        for k in 1:K
            phi = NamedTuple{names}(Tuple(_extract_cluster(c, getproperty(clusters, c.name), k)
                for c in cs))
            particle.phi[k] = phi
            particle.terms[k] = _cluster_terms(problem, theta, phi)
        end
    else
        fill!(particle.stats, 0.0)
        for i in 1:q
            _add_observation!(particle, problem, particle.z[i], i, 1)
        end
    end
    return particle
end

# Robbins–Monro on the log step size towards a mean NUTS acceptance of 0.8,
# from the moves since the last call; the cloud adapts it, never one chain.
function _adapt_stepsize!(problem)
    isempty(problem.acceptance) && return problem.stepsize
    mean_acceptance = sum(problem.acceptance) / length(problem.acceptance)
    problem.stepsize *= exp(mean_acceptance - 0.8)
    empty!(problem.acceptance)
    return problem.stepsize
end

# ── Setup ──────────────────────────────────────────────────────────────────

function _partition_problem(binding::PPL.RKPPLBoundModel, observations::NamedTuple;
        candidates::Integer, moves::Integer, stepsize::Real, max_tree_depth::Integer,
        backend)
    isempty(observations) && throw(ArgumentError(
        "the partition samplers need the observations, as a NamedTuple"))
    lengths = unique(size(v, 1) for v in values(observations))
    length(lengths) == 1 || throw(DimensionMismatch(
        "each observation needs one entry per partition label; got lengths $lengths"))
    n = only(lengths)
    n >= 1 || throw(ArgumentError("the partition samplers need at least one observation"))
    candidates >= 1 || throw(ArgumentError("candidates must be positive, got $candidates"))
    moves >= 0 || throw(ArgumentError("moves must be nonnegative, got $moves"))
    stepsize > 0 || throw(ArgumentError("stepsize must be positive, got $stepsize"))
    partition = PPL._partition_name(binding.model)
    plan = binding | merge(observations, NamedTuple{(partition,)}((ones(Int, n),)))
    structure = PPL._partition_structure(plan, partition, Set(keys(observations)))
    layout = PPL.assign_layout(plan)
    pairs = _conjugate_pairs(structure, layout)
    offsets = Int[]
    nstats = 0
    for pair in something(pairs, ())
        push!(offsets, nstats)
        nstats += _nstats(pair)
    end
    built = PPL.build_kernel(plan)
    shared_prior = PPL.prepare_prior(plan)
    cluster_prior = nothing
    pointwise = nothing
    if pairs === nothing
        # The cluster's generation law with the shared values given (replaced
        # per draw), and its terms of every observation.
        start = shared_prior(Xoshiro(0))
        given = NamedTuple{Tuple(structure.shared)}(Tuple(getproperty(start, s)
            for s in structure.shared))
        cluster_prior = PPL.prepare_prior(isempty(given) ? plan : plan | given)
        pointwise = PPL.prepare_query(built, plan, :pointwise)
    end
    sliced = PPL._per_observation_names(plan, structure, n)
    problem = _PartitionProblem(plan, Dict{Symbol,Any}(binding.data), observations, sliced,
        n, structure, pairs, offsets,
        nstats, built, backend, Int(candidates), Int(moves), Int(max_tree_depth),
        shared_prior, cluster_prior, pointwise, layout, false, (;), Float64(stepsize),
        Float64[], Dict{Vector{Int},Any}(), -1)
    _needs_moves(problem) && backend === nothing && throw(ArgumentError(
        "moving the continuous parameters needs `backend`, a gradient backend of " *
        "`prepare_sampler` such as `AutoEnzyme(; mode = Enzyme.Reverse)`; " *
        "`moves = 0` moves nothing"))
    return problem
end

# ── Sequential Monte Carlo ───────────────────────────────────────────────

function _smc_model(problem, io::Ref)
    function mutate!(new::_CRPParticle, rng, p::Int, old::_CRPParticle, scratch::_CRPScratch)
        if p == 1
            new.p = 0
            for f in (:z, :counts, :stats, :phi, :terms)
                empty!(getfield(new, f))
            end
            _set_shared!(new, problem, problem.conditional ? problem.theta :
                _shared_draw(problem, rng))
        else
            particleCopy!(new, old)
            if !problem.conditional && io[].resample[p - 1]
                problem.targets_step == p - 1 || _adapt_stepsize!(problem)
                _move!(new, problem, rng, p - 1)
            end
        end
        new.logweight = _extend!(new, problem, rng, p, scratch)
        new.fresh = true
        return nothing
    end
    weight(p::Int, particle::_CRPParticle, scratch::_CRPScratch) =
        particle.fresh ? particle.logweight : _reference_logweight(problem, particle, p, scratch)
    return SMCModel(mutate!, weight, problem.n, _CRPParticle, _CRPScratch)
end

function _in_task(f, rng)
    seed = rand(rng, UInt64)
    task = Task() do
        Random.seed!(seed)
        f()
    end
    schedule(task)
    return fetch(task)
end

function PPL.partition_smc(rng::AbstractRNG, binding::PPL.RKPPLBoundModel,
        observations::NamedTuple; particles::Integer = 1000, candidates::Integer = 3,
        moves::Integer = 2, stepsize::Real = 0.25, max_tree_depth::Integer = 8,
        ess_threshold::Real = 0.5, backend = nothing)
    particles >= 2 || throw(ArgumentError("partition_smc needs at least two particles"))
    0 <= ess_threshold <= 1 || throw(ArgumentError("ess_threshold is a fraction in [0, 1]"))
    problem = _partition_problem(binding, observations; candidates, moves, stepsize,
        max_tree_depth, backend)
    io = Ref{Any}()
    model = _smc_model(problem, io)
    return _in_task(rng) do
        io[] = SMCIO{_CRPParticle,_CRPScratch}(Int(particles), problem.n, 1, false,
            Float64(ess_threshold))
        smc!(model, io[])
        draw_rng = Random.default_rng()
        (; partitions = [copy(p.z) for p in io[].zetas],
            parameters = [merge(p.theta, _cluster_arrays(problem, p, draw_rng))
                for p in io[].zetas],
            weights = io[].ws ./ sum(io[].ws), logevidence = io[].logZhats[end],
            ess = copy(io[].esses), resampled = copy(io[].resample),
            stepsize = problem.stepsize)
    end
end

# ── Particle Gibbs ─────────────────────────────────────────────────────────

# The reference path of a partition at the shared values and cluster arrays:
# one particle per step, holding the partition of 1:p.
function _reference_path!(path, problem, z, theta, clusters)
    cs = problem.structure.clusters
    names = Tuple(c.name for c in cs)
    carried = problem.pairs === nothing ? [NamedTuple{names}(Tuple(
        _extract_cluster(c, getproperty(clusters, c.name), k) for c in cs))
        for k in 1:PPL.nclusters(z)] : NamedTuple[]
    terms = [_cluster_terms(problem, theta, phi) for phi in carried]
    particle = _CRPParticle()
    _set_shared!(particle, problem, theta)
    for p in 1:problem.n
        k = z[p]
        if k > length(particle.counts)
            push!(particle.counts, 0)
            append!(particle.stats, zeros(problem.nstats))
            if problem.pairs === nothing
                push!(particle.phi, carried[k])
                push!(particle.terms, terms[k])
            end
        end
        particle.counts[k] += 1
        _add_observation!(particle, problem, k, p, 1)
        push!(particle.z, k)
        particle.p = p
        particle.fresh = false
        particleCopy!(path[p], particle)
    end
    return path
end

function PPL.partition_gibbs(rng::AbstractRNG, binding::PPL.RKPPLBoundModel,
        observations::NamedTuple; sweeps::Integer = 1000, warmup::Integer = 200,
        particles::Integer = 32, candidates::Integer = 3, moves::Integer = 1,
        stepsize::Real = 0.25, max_tree_depth::Integer = 8, backend = nothing, init = nothing)
    particles >= 2 || throw(ArgumentError("partition_gibbs needs at least two particles"))
    sweeps >= 0 && warmup >= 0 || throw(ArgumentError("sweeps and warmup must be nonnegative"))
    problem = _partition_problem(binding, observations; candidates, moves, stepsize,
        max_tree_depth, backend)
    problem.conditional = true
    io = Ref{Any}()
    model = _smc_model(problem, io)
    return _in_task(rng) do
        task_rng = Random.default_rng()
        z, theta, clusters = _gibbs_start(problem, task_rng, init)
        # Resampling at every step can leave all particles descended from
        # the reference for early labels. Use partition_smc's default ESS threshold.
        io[] = SMCIO{_CRPParticle,_CRPScratch}(Int(particles), problem.n, 1, true, 0.5)
        path = [_CRPParticle() for _ in 1:problem.n]
        _reference_path!(path, problem, z, theta, clusters)
        partitions = Vector{Vector{Int}}(undef, sweeps)
        parameters = Vector{NamedTuple}(undef, sweeps)
        for sweep in 1:(warmup + sweeps)
            # The partition (and new clusters' parameters) given the shared
            # values, then NUTS on the shared and cluster parameters given the
            # partition. The step size adapts during warm-up only.
            problem.theta = theta
            csmc!(model, io[], path, path)
            particle = _CRPParticle()
            particleCopy!(particle, path[end])
            z = copy(particle.z)
            _move!(particle, problem, task_rng, problem.n)
            sweep <= warmup ? _adapt_stepsize!(problem) : nothing
            theta = particle.theta
            clusters = _cluster_arrays(problem, particle, task_rng)
            _reference_path!(path, problem, z, theta, clusters)
            if sweep > warmup
                partitions[sweep - warmup] = z
                parameters[sweep - warmup] = merge(theta, clusters)
            end
        end
        (; partitions, parameters, stepsize = problem.stepsize,
            acceptance = isempty(problem.acceptance) ? NaN :
                sum(problem.acceptance) / length(problem.acceptance))
    end
end

# The starting partition, shared values and cluster arrays: `init`'s, or one
# SMC pass of a single particle.
function _gibbs_start(problem, rng, init)
    if init !== nothing
        z = collect(Int, init.partition)
        theta = NamedTuple{Tuple(problem.structure.shared)}(Tuple(getproperty(init, n)
            for n in problem.structure.shared))
        clusters = problem.pairs === nothing ?
            NamedTuple{_cluster_names(problem)}(Tuple(getproperty(init, n)
                for n in _cluster_names(problem))) : (;)
        return z, theta, clusters
    end
    theta = _shared_draw(problem, rng)
    particle = _CRPParticle()
    _set_shared!(particle, problem, theta)
    scratch = _CRPScratch()
    for p in 1:problem.n
        _extend!(particle, problem, rng, p, scratch)
    end
    return copy(particle.z), theta, _cluster_arrays(problem, particle, rng)
end
