# The model structure the partition samplers (`partition_smc`,
# `partition_gibbs`, ReactiveKernelsPPLSMCExt) read, and their docstrings.
# Included after surface.jl and generation.jl, whose model types and
# authored-program readers it uses; the law itself is partitions.jl's.

# ── The structure the particle samplers read ───────────────────────────────
#
# The samplers read the model's sampling declarations (the authored program a
# binding records for native generation): the partition `z ~
# ChineseRestaurantProcess(alpha, n)`, the per-cluster arrays sized by
# `nclusters(z)` (`mu[1:nclusters(z)] .~ Normal(0, s0)`, directly or through a
# definition `K = nclusters(z)`), the observations (each observed with `.~`,
# one entry per partition label) and every other sampled parameter, which is
# shared by all clusters. Nothing else may read the partition or a cluster
# array: a definition computed from them has no value until a particle holds
# a partition.

struct _ClusterArray
    name::Symbol
    head::Symbol           # the law's constructor name (`:Normal`, `:Dirichlet`)
    args::Vector{Any}      # its positional arguments, as authored
    orientation::Symbol    # :vector, :rows, or :cols
end

struct _PartitionObservation
    name::Symbol
    head::Symbol                       # the law's constructor name
    args::Vector{Any}                  # the law's arguments, as authored
    cell_index::Union{Nothing,Symbol}  # `@plate` index, or `nothing` for top-level `.~`
end

struct _PartitionStructure
    partition::Symbol
    concentration::Any
    count::Any
    clusters::Vector{_ClusterArray}
    observations::Vector{_PartitionObservation}
    shared::Vector{Symbol}
    definitions::Dict{Symbol,Any}
    mod::Module
end

_law_head(rhs) = Meta.isexpr(rhs, :call) ? rhs.args[1] :
    _is_dotted_call(rhs) ? rhs.args[1] : nothing
_head_name(head::GlobalRef) = head.name
_head_name(head::Symbol) = head
_head_name(head) = :other
_law_args(rhs) = Meta.isexpr(rhs, :call) ? Any[rhs.args[2:end]...] :
    _is_dotted_call(rhs) ? Any[rhs.args[2].args...] : Any[]
_is_partition_law(rhs, mod::Module) =
    (h = _law_head(rhs)) !== nothing && _holds_partition(_head_value(h, mod))

_is_one_to_partition(axis, reads_partition) =
    Meta.isexpr(axis, :call, 3) && axis.args[1] === :(:) && axis.args[2] == 1 &&
    reads_partition(axis.args[3])

function _cluster_orientation(lhs, name::Symbol, reads_partition)
    if Meta.isexpr(lhs, :ref, 2) && lhs.args[1] === name
        return _is_one_to_partition(lhs.args[2], reads_partition) ? :vector : nothing
    end
    if Meta.isexpr(lhs, :call, 2) && _symbol_in(lhs.args[1], (:eachrow, :eachcol)) &&
            Meta.isexpr(lhs.args[2], :ref, 3) && lhs.args[2].args[1] === name
        a1, a2 = lhs.args[2].args[2], lhs.args[2].args[3]
        if lhs.args[1] === :eachrow
            return _is_one_to_partition(a1, reads_partition) && !reads_partition(a2) ?
                :rows : nothing
        else
            return !reads_partition(a1) && _is_one_to_partition(a2, reads_partition) ?
                :cols : nothing
        end
    end
    return nothing
end

function _plate_partition_observation(loop::Expr, name::Symbol, reads_clusters)
    index = loop.args[1].args[1]
    index isa Symbol || _sfail("observation `$name`: `@plate` loop needs a symbol index")
    found = nothing
    for st in loop.args[2].args
        st isa LineNumberNode && continue
        (_plate_loop(st) !== nothing || _scan_statement(st) !== nothing) && _sfail(
            "observation `$name`: nested `@plate` or `@scan` inside a partition " *
            "observation plate is not supported")
        Meta.isexpr(st, :(=), 2) && _sfail("observation `$name`: `@plate` observation " *
            "cells for the partition samplers hold sampling statements only; got `$st`")
        _is_sample(st) || _sfail("observation `$name`: `@plate` observation cells for " *
            "the partition samplers hold sampling statements only; got `$st`")
        lhs = st.args[2]
        if Meta.isexpr(lhs, :ref, 2) && lhs.args[1] === name && lhs.args[2] === index
            law = st.args[3]
            Meta.isexpr(law, :call) && !isempty(law.args) || _sfail(
                "observation `$name` in `@plate` needs `$name[$index] ~ Law(...)`; got `$st`")
            any(reads_clusters, _law_args(law)) || _sfail("observation `$name` reads no " *
                "cluster array; every observation of a partition model reads its cluster")
            found = _PartitionObservation(name, _head_name(_law_head(law)),
                _law_args(law), index)
        end
    end
    found === nothing && _sfail("observation `$name` in `@plate` needs " *
        "`$name[$index] ~ Law(...)` reading its cluster's parameters")
    return found
end

function _partition_structure(plan::StructuralPlan, partition::Symbol, observed)
    src = plan.draw_source
    src === nothing && _sfail("the particle samplers need the sampling declarations " *
        "of an authored RKPPL program")
    # The observed partition's own definition of its labels
    # (`_observed_partition_definitions`) is the samplers' to supply.
    statements = filter(st -> !(Meta.isexpr(st, :(=), 2) && st.args[1] === partition),
        src.model.args)
    stmts, order = _draw_declarations(statements, ())
    haskey(stmts, partition) || _sfail("the model declares no partition `$partition`")
    st = stmts[partition]
    rhs = st isa Expr && _is_sample(st) ? st.args[3] : nothing
    (rhs !== nothing && st.args[2] === partition && _is_partition_law(rhs, src.mod) &&
        length(_law_args(rhs)) == 2) || _sfail(
        "the particle samplers need the partition declared as " *
        "`$partition ~ ChineseRestaurantProcess(alpha, n)`; got `$st`")
    concentration, count = _law_args(rhs)
    definitions = Dict{Symbol,Any}(n => s.args[2] for (n, s) in stmts
        if s isa Expr && Meta.isexpr(s, :(=), 2))
    # Whether name `n` is one of `targets` or a definition reading one.
    function reads(n::Symbol, targets, seen = Set{Symbol}())
        n in targets && return true
        (haskey(definitions, n) && n ∉ seen) || return false
        push!(seen, n)
        return any(m -> reads(m, targets, seen), _value_symbols(definitions[n]))
    end
    reads_partition(ex) = any(m -> reads(m, (partition,)), _value_symbols(ex))
    clusters = _ClusterArray[]
    for n in order
        s = stmts[n]
        s isa Expr && _is_broadcast_sample(s) || continue
        orientation = _cluster_orientation(s.args[2], n, reads_partition)
        orientation === nothing && continue
        law = s.args[3]
        h = _law_head(law)
        h === nothing && _sfail("cluster array `$n` needs one law per cluster, " *
            "`$(s.args[2]) .~ Normal(0, s0)`; got `$s`")
        any(reads_partition, _law_args(law)) && _sfail("the law of cluster array `$n` " *
            "reads the partition; cluster parameters are independent draws from one base law")
        push!(clusters, _ClusterArray(n, _head_name(h), _law_args(law), orientation))
    end
    isempty(clusters) && _sfail("no array is sized by the partition: declare the " *
        "per-cluster parameters as `mu[1:nclusters($partition)] .~ Normal(0, s0)`")
    names = Set{Symbol}(c.name for c in clusters)
    reads_clusters(ex) = any(m -> reads(m, union(names, (partition,))), _value_symbols(ex))
    observations = _PartitionObservation[]
    shared = Symbol[]
    for n in order
        n === partition && continue
        n in names && continue
        s = stmts[n]
        s isa Expr || _sfail("the particle samplers read top-level declarations; " *
            "`$n` is declared inside a block they do not read")
        if Meta.isexpr(s, :(=), 2)
            any(m -> m in names, _value_symbols(s.args[2])) && _sfail(
                "definition `$n` reads a cluster array; the particle samplers read the " *
                "cluster arrays only in the observations, as `$(first(names))[$partition]`")
            continue
        end
        if n in observed
            loop = _plate_loop(s)
            if loop !== nothing
                push!(observations, _plate_partition_observation(loop, n, reads_clusters))
            else
                _is_broadcast_sample(s) && s.args[2] === n || _sfail("observation `$n` " *
                    "needs one entry per label, `$n .~ Normal.(mu[$partition], s)`; got `$s`")
                law = s.args[3]
                _is_dotted_call(law) || _sfail("observation `$n` needs a broadcast law " *
                    "reading its cluster's parameters, `$n .~ Normal.(mu[$partition], s)`; got `$s`")
                any(reads_clusters, _law_args(law)) || _sfail("observation `$n` reads no " *
                    "cluster array; every observation of a partition model reads its cluster")
                push!(observations, _PartitionObservation(n, _head_name(_law_head(law)),
                    _law_args(law), nothing))
            end
        else
            (_plate_loop(s) !== nothing || _scan_statement(s) !== nothing) && _sfail(
                "the particle samplers read top-level declarations for shared parameters; " *
                "`$n` is declared inside a block they do not read")
            reads_clusters(s.args[3]) && _sfail("parameter `$n` reads the partition or a " *
                "cluster array; only observations may")
            push!(shared, n)
        end
    end
    isempty(observations) && _sfail("the model observes nothing that reads the partition")
    return _PartitionStructure(partition, concentration, count, clusters, observations,
        shared, definitions, src.mod)
end

# The name of a model's partition: its one `z ~ ChineseRestaurantProcess(…)`.
function _partition_name(m::RKPPLModel)
    names = Symbol[]
    for raw in m.ast.args
        raw isa Expr && !_is_block_macro(raw) || continue
        st = _unwrap_trivia(raw)
        _is_sample(st) && st.args[2] isa Symbol && _is_partition_law(st.args[3], m.mod) &&
            push!(names, st.args[2])
    end
    length(names) == 1 || throw(ArgumentError("the partition samplers need one partition " *
        "`z ~ ChineseRestaurantProcess(alpha, length(y))`; the model declares " *
        (isempty(names) ? "none" : join(("`$n`" for n in names), ", "))))
    return only(names)
end

# The data a prefix of the observations slices: the observations, and every
# bound array with one row per observation that their laws read, directly or
# through definitions.
function _per_observation_names(plan::StructuralPlan, s::_PartitionStructure, n::Int)
    names = Symbol[o.name for o in s.observations]
    seen = Set{Symbol}(names)
    function visit(ex)
        for m in _value_symbols(ex)
            m in seen && continue
            push!(seen, m)
            if haskey(s.definitions, m)
                visit(s.definitions[m])
            elseif _holds_bound_value(plan, plan.columns, m)
                v = _bound_value(plan, plan.columns, m)
                v isa AbstractArray && ndims(v) >= 1 && size(v, 1) == n && push!(names, m)
            end
        end
    end
    foreach(o -> foreach(visit, o.args), s.observations)
    return names
end

"""
    partition_smc(rng, binding, observations; particles = 1000, candidates = 3,
                  moves = 2, stepsize = 0.25, max_tree_depth = 8,
                  ess_threshold = 0.5, backend = nothing)

Sequential Monte Carlo over the observations of a model whose labels are a
partition `z ~ ChineseRestaurantProcess(alpha, length(y))`, with no bound on the
number of clusters. `binding` is the model with its inputs (`dpmm(; s0, s)`) and
`observations` a `NamedTuple` of the observed arrays, one entry per label
(`(; y)`); the sampler conditions `z` itself.

Each particle holds a partition of the observations seen so far. Observation
`p` joins an existing cluster or opens a new one, drawn from its exact
conditional given the particle, and the particle's weight grows by that
observation's predictive density. Conjugate cluster laws are integrated out
exactly: `Normal` means with a `Normal` observation of known scale,
`Normal`–`InverseGamma` (cluster means and variances), `Beta`–`Bernoulli`,
`Beta`–`Binomial`, `Gamma`–`Poisson` and `Dirichlet`–`Categorical`. Other cluster
parameters are carried by the particles: a new cluster takes one of
`candidates` draws from its base law. Shared parameters (`alpha` and every
other parameter that is not per cluster) start from the prior, and after each
resampling `moves` NUTS transitions (fixed kernel, unit metric, `max_tree_depth`)
move every particle's shared and cluster parameters given its partition, with
the step size adapted between resamplings towards a mean acceptance of 0.8.
`backend` is the gradient backend of these moves, as for
[`prepare_sampler`](@ref); a model with conjugate clusters and no shared
parameters needs none. Particles are resampled when their relative effective
sample size falls below `ess_threshold`.

Returns `(; partitions, parameters, weights, logevidence, ess, resampled,
stepsize)`: each particle's labels and constrained parameter values (conjugate
cluster parameters drawn from their exact conditional), the normalized weights,
the log evidence estimate, the relative effective sample size at each step and
whether it resampled after each step but the last. Load `SequentialMonteCarlo`, `WarmupHMC`,
`LogDensityProblems`, `Random` and `Distributions`.
"""
function partition_smc end

"""
    partition_gibbs(rng, binding, observations; sweeps = 1000, warmup = 200,
                    particles = 32, candidates = 3, moves = 1, stepsize = 0.25,
                    max_tree_depth = 8, backend = nothing, init = nothing)

Particle Gibbs for a model with a partition `z ~ ChineseRestaurantProcess(alpha,
length(y))` (see [`partition_smc`](@ref) for `binding`, `observations` and the
particle model). Each sweep draws a new partition by conditional SMC with
`particles` particles and the current partition as reference, at fixed shared
parameters, then takes `moves` NUTS transitions of the shared and cluster
parameters given the new partition. The step size adapts during the `warmup`
sweeps and stays fixed after them, so every retained sweep leaves the posterior
invariant. `init = (; partition, shared and cluster values...)` sets the start;
by default a single-particle pass from prior shared values.

Returns `(; partitions, parameters, stepsize, acceptance)`: the labels and
constrained parameter values of each retained sweep (conjugate cluster
parameters drawn from their exact conditional). Load `SequentialMonteCarlo`,
`WarmupHMC`, `LogDensityProblems`, `Random` and `Distributions`.
"""
function partition_gibbs end
