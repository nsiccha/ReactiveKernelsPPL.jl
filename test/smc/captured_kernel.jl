module CapturedKernelReplay
using ReactiveKernels, ReactiveKernelsPPL, DifferentiationInterface, Enzyme
using SequentialMonteCarlo, WarmupHMC, LogDensityProblems, Random, Serialization, Test

const BACKEND = AutoEnzyme(mode=Enzyme.Reverse)

function model(; op=:sum, x=[2.0, 2.0])
    total = KernelSpec(:(total(x) = begin v = $op(x); return v end); mod=@__MODULE__)
    source = RKPPLModel(quote
        a ~ Normal(0, 1)
        z = total(x)
        y ~ Normal(a + z, 1)
    end; mod=@__MODULE__, bindings=(; total))
    data = (; x, y=0.1)
    plan = bind_data(lower_rkppl(source, data; conditioned=(:y,)), data)
    (; built=build_kernel(plan), plan)
end

batch(m) = prepare_smc(m.built, m.plan, zeros(1);
    backend=BACKEND, model_id="captured", binding_id="training")
window(m, previous; coordinates=:all, binding_id="window") =
    prepare_smc_window(m.built, m.plan, zeros(1);
        backend=BACKEND, model_id="captured", binding_id, previous, coordinates)

function replay(target, rebuilt)
    start = initialize_smc(target; rng=Xoshiro(97), particles=8)
    io = IOBuffer()
    serialize(io, smc_checkpoint(start))
    cp = deserialize(seekstart(io))
    restored = resume_smc(rebuilt, cp)
    @test restored.positions == start.positions
    @test restored.weights == start.weights
    @test restored.rng == start.rng
    @test smc_checkpoint(restored).target_scores == cp.target_scores
    return cp
end

@testset "Checkpoint replay with a captured child kernel" begin
    original, rebuilt = model(), model()
    # The live graph still belongs to the particular child it spliced.
    @test_throws "different program" prepare_query(original.built, rebuilt.plan, :likelihood)
    training = batch(original)
    replay(training, batch(rebuilt))
    carry = carry_smc(training, SMCReference([0.0], [1.0]); calibration_id="fit")
    cp = replay(window(original, carry), window(rebuilt, deepcopy(carry)))
    replay(window(original, carry; coordinates=:auto),
        window(rebuilt, deepcopy(carry); coordinates=:auto))

    # sum and prod coincide on this window. Scores alone cannot tell them apart.
    @test_throws "target/model/binding differs" resume_smc(window(model(op=:prod), carry), cp)
    other = window(rebuilt, carry; binding_id="other")
    @test_throws "target/model/binding differs" resume_smc(other, cp)
    @test_throws "endpoint densities differ" resume_smc(window(model(x=[1.0, 2.0]), carry), cp)
    carry.reference.location[1] += 1
    @test_throws "target/model/binding differs" resume_smc(window(rebuilt, carry), cp)
end
end
