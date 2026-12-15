module ReactiveKernelsPPLWarmupHMCExt

import ReactiveKernelsPPL as PPL
import WarmupHMC as WH
import LogDensityProblems as LDP
using Random: AbstractRNG, Xoshiro
using PrecompileTools: @compile_workload

function _default_backend()
    ext = Base.get_extension(PPL, :ReactiveKernelsPPLEnzymePreparationExt)
    ext === nothing && throw(ArgumentError(
        "load Enzyme for the default fit backend or supply `backend`"))
    return ext._fit_backend()
end

function PPL.fit(rng::AbstractRNG, source::Union{PPL.StructuralPlan,PPL._PlanSource};
        chains = 4, backend = _default_backend(), initial = nothing,
        discrete = nothing, progress = nothing, kwargs...)
    chains isa Integer && !(chains isa Bool) && chains > 0 ||
        throw(ArgumentError("`chains` must be a positive integer"))
    plan = PPL._bound_plan(source)
    built = PPL.build_kernel(plan)
    # Keep any fixed integers in the binding so subsequent queries see the
    # same values as the sampler, even if the caller reuses their storage.
    plan = PPL._fixed_integer_query(plan, built.layout, discrete)
    u0 = initial === nothing ? zeros(built.layout.total) :
         initial isa NamedTuple ? PPL.unconstrain(built.layout, initial) : initial
    target = PPL.prepare_sampler(built, plan, u0; backend, progress, warm = true)
    rngs = [Xoshiro(rand(rng, UInt64)) for _ in 1:chains]
    out = WH.completion_warmup_mcmc(rngs, target; progress, kwargs...)
    return PPL.WarmupFit(plan, built, out.results, out.completion)
end

function PPL.adaptive_centering_problem(built, plan::PPL.StructuralPlan, problem, backend;
        cells::NamedTuple = (;), u0 = nothing, on_error = nothing, discrete = nothing)
    plan = PPL._fixed_integer_query(plan, PPL.assign_layout(plan), discrete)
    prepared = PPL._centering_cells(built, plan, cells; u0, on_error)
    LDP.dimension(problem) == prepared.dimension || throw(DimensionMismatch(
        "problem dimension $(LDP.dimension(problem)) ≠ model dimension $(prepared.dimension)"))
    map = _centering_reparametrization(prepared.kernel, prepared.records,
        _centering_chains(prepared.chains))
    WH.ReparametrizedProblem(map, problem, backend)
end

# One `MarkovChain` per recurrence `markov_chains` marked, each on its own
# frame kernel. Its accessors are `SharedAccessor`s of that kernel: WarmupHMC
# 0.3.11+ evaluates the kernel once per chain for all four, and earlier
# versions call each accessor on its own, as plain `f(x)[i]`.
function _centering_chains(records)
    isempty(records) && return ()
    pkgversion(WH) >= v"0.3.1" && isdefined(WH, :MarkovChain) ||
        throw(PPL.ContractValidationError("[centering] Markov chains (`markov_chains`) " *
            "need WarmupHMC 0.3.1 or later; this environment has WarmupHMC $(pkgversion(WH))"))
    Tuple(_centering_chain(chain, PPL._CenteringAccessor(Ref(chain.kernel)))
        for chain in records)
end
_centering_chain(chain, frame) = WH.MarkovChain(chain.states;
    log_scale = WH.SharedAccessor(frame, chain.log_scale),
    coefficient = WH.SharedAccessor(frame, chain.coef),
    drift = WH.SharedAccessor(frame, chain.drift),
    initial = WH.SharedAccessor(frame, CartesianIndex(chain.drift, 1)))

# Records arrive ordered by level. Each level reads the shared kernel at its own
# stage, so WarmupHMC evaluates the kernel once per level, after the earlier
# levels are mapped, and those reads see their model values.
function _centering_reparametrization(kernel, records, chains = ())
    shared = PPL._CenteringAccessor(Ref(kernel))
    if any(cell -> cell.stage > 1, records) && pkgversion(WH) < v"0.3.0"
        throw(PPL.ContractValidationError("[centering] cells that read other " *
            "selected cells' latents need WarmupHMC 0.3.0 or later, whose " *
            "accessors read earlier pairs at their model values; this " *
            "environment has WarmupHMC $(pkgversion(WH))"))
    end
    # WarmupHMC 0.2 has no stages, and its two-argument form is stage 1 on 0.3.
    accessor(index, stage) = stage == 1 ? WH.SharedAccessor(shared, index) :
        WH.SharedAccessor(shared, index, stage)
    identity = WH.Reparametrization(WH.PartiallyCentered(0.0),
        WH.PartiallyCentered(0.0), accessor(CartesianIndex(1, 1), 1),
        accessor(CartesianIndex(1, 1), 1))
    pairs = Pair{Int,typeof(identity)}[]
    for cell in records
        for element in 1:cell.size
            location = accessor(
                CartesianIndex(cell.location, cell.scalar_location ? 1 : element), cell.stage)
            log_scale = accessor(
                CartesianIndex(cell.log_scale, cell.scalar_log_scale ? 1 : element), cell.stage)
            push!(pairs, (cell.offset + element - 1) => WH.Reparametrization(
                WH.PartiallyCentered(cell.target), WH.PartiallyCentered(cell.source),
                location, log_scale))
        end
    end
    isempty(chains) ? WH.IndexedReparametrization(pairs) :
        WH.IndexedReparametrization(pairs; chains)
end

@compile_workload begin
    PPL._construction_workload()
end

end
