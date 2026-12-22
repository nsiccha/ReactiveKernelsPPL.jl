module SMCTargetTypeTests
# Data that generate another program give a prepared target another type. The
# SMC state and bridge have one type for all of them (snag
# smc-bridge-pair-d809e74f), so the NUTS steps, warmup and resampling compile
# once, not again for every (source, target) pair.
using ReactiveKernels, ReactiveKernelsPPL, DifferentiationInterface, Enzyme
using SequentialMonteCarlo, WarmupHMC, LogDensityProblems, Random, Test

const EXT = Base.get_extension(ReactiveKernelsPPL, :ReactiveKernelsPPLSMCExt)
const BACKEND = AutoEnzyme(mode=Enzyme.Reverse)

# Each response block adds a statement, so another `blocks` is another program
# over the same two coordinates.
function build(blocks)
    data = NamedTuple(Symbol(:y, j) => [0.3j, 0.1, -0.2j] for j in 1:blocks)
    source = Expr(:block, :(mu ~ Normal(0, 1)), :(b ~ Normal(mu, 0.5)),
        (:($(Symbol(:y, j)) .~ Normal.(mu + $(Float64(j)) * b, 1)) for j in 1:blocks)...)
    plan = bind_data(lower_rkppl(source, data; conditioned=keys(data)), data)
    return build_kernel(plan), plan
end
function target(blocks)
    built, plan = build(blocks)
    prepare_smc(built, plan, zeros(2); backend=BACKEND, model_id="blocks", binding_id="$blocks")
end
function window(blocks, previous; coordinates)
    built, plan = build(blocks)
    prepare_smc_window(built, plan, zeros(2); previous, backend=BACKEND,
        model_id="blocks", binding_id="window-$blocks", coordinates)
end

struct Quadratic{K} end
LogDensityProblems.capabilities(::Type{<:Quadratic}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(::Quadratic) = 2
LogDensityProblems.logdensity(::Quadratic{K}, u) where {K} = -K * sum(abs2, u) / 2
LogDensityProblems.logdensity_and_gradient(p::Quadratic{K}, u) where {K} =
    LogDensityProblems.logdensity(p, u), -K .* u
prepared(k) = prepare_smc(() -> Quadratic{k}(), zeros(2); backend=BACKEND,
    model_id="quadratic", binding_id="$k", frame_id="x")

mentions(T, S) = S === T || (S isa Union ? mentions(T, S.a) || mentions(T, S.b) :
    S isa UnionAll ? mentions(T, S.body) :
    S isa DataType && any(p -> p isa Type && mentions(T, p), S.parameters))
# Names of the methods in `owner` specialized for a signature containing `T`.
function specialized(owner, T)
    found = Set{Symbol}()
    for name in names(owner; all=true)
        isdefined(owner, name) || continue
        f = getfield(owner, name)
        f isa Union{Function,Type} || continue
        for m in methods(f), instance in Base.specializations(m)
            instance === nothing && continue
            mentions(T, instance.specTypes) && push!(found, m.name)
        end
    end
    return found
end
samplers(t) = union(specialized(WarmupHMC, typeof(t)), specialized(SequentialMonteCarlo, typeof(t)))
options(; kw...) = SMCOptions(; moves=1, stepsize=0.3, max_tree_depth=3, nthreads=2, kw...)

@testset "One state and bridge type for every target" begin
    @test isconcretetype(EXT.SMCState) && isconcretetype(EXT.BridgeTarget)
    targets = map(target, 1:3)
    @test allunique(map(typeof, targets))
    state = smc(targets[1]; rng=Xoshiro(1), particles=16, options=options())
    for t in targets[2:3], stages in (0, typemax(Int))
        next = update_smc(state, t; options=options(), stages)
        @test typeof(next) === typeof(state)
        @test next.source === state.target && next.target === t
        stages > 0 && (state = next)
    end
    partial = update_smc(state, targets[2]; options=options(), stages=0)
    resumed = resume_smc(targets[2], smc_checkpoint(partial); previous=targets[3])
    @test smc(resumed).positions == smc(partial).positions
    for t in targets
        # The endpoint methods are the positive control for the empty set.
        @test specialized(EXT, typeof(t)) ⊇ Set((:_density, :_gradient))
        @test isempty(samplers(t))
    end
end

@testset "Window, selective and prepared-density targets" begin
    previous = carry_smc(target(1), SMCReference([0.1, -0.1], [1.0, 0.6]); calibration_id="c")
    for make in (k -> window(k, previous; coordinates=:all),
            k -> window(k, previous; coordinates=:auto), prepared)
        targets = map(make, 1:2)
        @test allunique(map(typeof, targets))
        states = [smc(t; rng=Xoshiro(2), particles=16, options=options()) for t in targets]
        @test allequal(map(typeof, states))
        for t in targets
            @test :_gradient in specialized(EXT, typeof(t))
            @test isempty(samplers(t))
        end
    end
end

@testset "Tuning passes no target type to its sampler" begin
    tune(t; kw...) = tune_smc(t; rng=Xoshiro(3), init=zeros(2), temperatures=(0.0, 1.0),
        pilot_steps=8, options=options(), kw...)
    adaptive = (; pilot=:adaptive, max_reflections=1, recording_target=8, pilot_evaluations=100,
        callback=(progress, boundary) -> false)
    targets = map(target, 1:2)
    for kw in ((;), adaptive, (; adaptive..., reference=:pilot),
            (; adaptive..., grid_start=:independent))
        for t in targets
            @test tune(t; kw...) isa SMCTuningSchedule
        end
    end
    @test tune(targets[2]; previous=targets[1], adaptive...) isa SMCTuningSchedule
    for t in targets
        @test isempty(samplers(t))
    end
end
end
