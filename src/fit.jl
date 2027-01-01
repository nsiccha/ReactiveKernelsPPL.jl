function _default_fit_backend()
    ext = Base.get_extension(@__MODULE__, :ReactiveKernelsPPLEnzymePreparationExt)
    ext === nothing && throw(ArgumentError(
        "load Enzyme for the default fit backend or supply `backend`"))
    return ext._fit_backend()
end

"""
    ReactiveKernelsPPL.point_estimate(plan, solver; initial, objective=:map,
                                      options, backend, progress=nothing)

Maximize a model-scale log density with a first-order Optim solver such as
`Optim.LBFGS()`. Load Optim and, for the default reverse-mode backend, Enzyme.
Supply a complete named tuple of model parameters as `initial`. The solver
starts at [`unconstrain`](@ref) of that point. Integer parameters stay fixed
at their initial values.

`:map` maximizes log prior plus log likelihood, `:mle` the log likelihood
alone. A named tuple such as `(prior = 1.0, likelihood = 2.0)` weights these
terms as in [`prepare_query`](@ref). Steps use unconstrained coordinates,
but none of these objectives includes the sampler's log Jacobian.

Return `(; estimate, logobjective, solution)` with named model parameters,
the maximized log score including constants and the original Optim result.
Check `Optim.converged(result.solution)` before relying on the estimate.
`options` accepts `Optim.Options`, including iteration limits and callbacks.
`progress` accepts a Treebars node.
"""
function point_estimate end

_point_objective(weights::NamedTuple) = weights
function _point_objective(objective)
    objective === :map && return (prior = 1.0, likelihood = 1.0)
    objective === :mle && return (prior = 0.0, likelihood = 1.0)
    throw(ArgumentError("choose :map, :mle or (prior = a, likelihood = b) as objective"))
end

# Preserve nested parameter paths, without passing the continuous part of
# the start as constant data to every evaluation.
function _point_integers(layout, initial)
    entries = filter(e -> e.kind === :integer, layout.entries)
    isempty(entries) && return nothing
    return _scoped_draw_values(layout, [
        e.name => _integer_value(initial, get(layout.name_paths, e.name, (e.name,)), Tuple(e.dims))
        for e in entries])
end

"""
    ReactiveKernelsPPL.fit(rng, plan; chains=4, backend, initial=nothing,
                           discrete=nothing, progress=nothing, kwargs...) -> WarmupFit

Run WarmupHMC on a bound model or plan. Load WarmupHMC and, for the default
reverse-mode backend, Enzyme. An explicit `backend` is passed to
[`prepare_sampler`](@ref). As with a prepared query, keep the bound data
unchanged while using the fit.

`initial` is the example point for sampler preparation. Supply a packed
vector or a complete named tuple on the model scale, as for
[`unconstrain`](@ref). The default is a zero vector of the binding's packed
dimension. `discrete` fixes integer parameters for the whole fit. Include
them also in a named `initial`. WarmupHMC chooses its own starting points
unless given `init`.

Each requested chain gets a separate Xoshiro generator seeded from `rng`
in slot order. Other keywords, including `n_draws`, `min_completed` and
`init`, go to `WarmupHMC.completion_warmup_mcmc`. By default all chains
must finish. A Treebars `progress` node covers preparation and sampling.
"""
function fit end

"""
    ReactiveKernelsPPL.WarmupFit

The conditioned model and WarmupHMC output from [`fit`](@ref). `f.results`
holds the original retained chains with their positions and diagnostics.
`f.completion` reports on all requested slots, including omitted chains.
Use [`restore_draws`](@ref) and [`predictive_draws`](@ref) to read draws.
"""
struct WarmupFit{P,B,R,C}
    plan::P
    built::B
    results::R
    completion::C
end

function Base.show(io::IO, f::WarmupFit)
    print(io, "WarmupFit(", length(f.results), "/", f.completion.n_requested,
        " chains, ", f.completion.n_samples, " draws)")
end

# Vectorize once and keep each chain's actual draw axis.
function _chain_values(finish, f::WarmupFit, query)
    reader = ReactiveKernels.vectorize(query; batched = :unconstrained)
    return map(f.results) do chain
        batch = reader(chain.posterior_position)
        (; chain.chain_index, values = finish(batch, chain.n_samples))
    end
end

"""
    restore_draws(f::WarmupFit, names::Tuple{Vararg{Symbol}})

Read parameters on their model supports and definitions by name, as in
[`prepare_query`](@ref). Return one `(; chain_index, values)` per retained
chain in `f.results` order, with the original chain index. Numbers and arrays
gain a final draw axis. A definition returning a custom Julia struct `T`
gives a `Vector{T}` of independent snapshots, including arrays held inside
each object. Even a single name stays keyed, so
`restore_draws(f, (:mu,))[1].values.mu` reads the first retained chain.
"""
function restore_draws(f::WarmupFit, names::Tuple{Vararg{Symbol}})
    allunique(names) || throw(ArgumentError("draw names must be distinct"))
    query = prepare_query(f.built, f.plan, names)
    return _chain_values(f, query) do batch, _
        NamedTuple{names}(length(names) == 1 ? (batch,) : batch)
    end
end

"""
    predictive_draws(f::WarmupFit, rng)
    predictive_draws(f::WarmupFit, rng, names)

Simulate all responses (or the selected `names`, a `Symbol` or tuple/vector of
`Symbol`s) once per retained draw, in `f.results` order and then column order,
consuming one continuous stream from `rng`. Return one `(; chain_index, values)`
per retained chain. For a response `y`, `values.y` has the response shape
followed by a draw axis. The laws and restrictions are those of
[`prepare_predictive`](@ref), which also draws an observed recurrence as a new
series.
"""
predictive_draws(f::WarmupFit, rng) =
    _predictive_fit_draws(f, prepare_predictive(f.built, f.plan), rng)
predictive_draws(f::WarmupFit, rng, names) =
    _predictive_fit_draws(f, prepare_predictive(f.built, f.plan, names), rng)

function _predictive_fit_draws(f::WarmupFit, q::PredictiveQuery, rng)
    if !isempty(q.series)
        # A recurrence is drawn entry by entry at one draw's parameters.
        return map(f.results) do chain
            draws = [q(chain.posterior_position[:, k], rng) for k in 1:chain.n_samples]
            names = keys(q.targets)
            (; chain.chain_index, values = NamedTuple{names}(
                map(name -> stack(draw -> draw[name], draws), names)))
        end
    end
    return _chain_values(f, q.kernel) do batch, n
        value = _predictive_query_value(q.law_names, batch)
        draws = [predictive_draws(value, q.targets, rng; position = k) for k in 1:n]
        names = keys(q.targets)
        NamedTuple{names}(map(name -> stack(draw -> draw[name], draws), names))
    end
end
