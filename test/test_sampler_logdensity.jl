module SamplerLogDensityTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme
import LogDensityProblems

# The full-model sampler query (`prepare_sampler`) is a first-order
# LogDensityProblems target over every packed coordinate, the target WarmupHMC,
# Pathfinder and optimizers take (snag rkppl-sampler-qu-d9a47607).

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# Group levels around a sampled location and scale, Normal responses.
const MODEL = @rkppl begin
    mu ~ Normal(0, 1)
    tau ~ Exponential(1)
    sigma ~ Exponential(1)
    z[levels(g)] .~ Normal.(0, 1)
    y .~ Normal.(mu .+ tau .* z[g], sigma)
end

const G = repeat(1:4, inner = 3)
const Y = [0.3, 0.1, 0.5, -0.2, 0.0, -0.4, 1.1, 0.9, 1.3, 0.2, 0.4, 0.1]

@testset "the full-model sampler query is a LogDensityProblems target" begin
    plan = MODEL(; g = G) | (; y = Y)
    built = build_kernel(plan)
    n = built.layout.total
    u = [0.1 * sin(k) for k in 1:n]
    # The default non-allocating sampler and the ordinary one.
    for nonallocating in (:auto, false)
        q = prepare_sampler(built, plan, u; backend = BACKEND, nonallocating)
        @test LogDensityProblems.dimension(q) == n == 7
        @test LogDensityProblems.capabilities(typeof(q)) ==
            LogDensityProblems.LogDensityOrder{1}()
        direct = zeros(n)
        value_direct, _ = sampler_value_and_gradient!(q, direct, u)
        value, gradient = LogDensityProblems.logdensity_and_gradient(q, u)
        @test value == value_direct
        @test gradient == direct
        @test LogDensityProblems.logdensity(q, u) == q(u)
        @test LogDensityProblems.logdensity(q, u) ≈ value rtol = 1e-12
        # Each call returns a fresh gradient: a sampler keeps the gradients it
        # is handed in its trajectories, so a later call must not overwrite them.
        value2, gradient2 = LogDensityProblems.logdensity_and_gradient(q, u .+ 0.2)
        @test gradient2 !== gradient
        @test gradient == direct
        @test gradient2 == last(sampler_value_and_gradient!(q, zeros(n), u .+ 0.2))
        @test value2 ≈ q(u .+ 0.2) rtol = 1e-12
        # Any real vector is converted, as the query's own calls convert it.
        @test LogDensityProblems.logdensity(q, Float32.(u)) == q(Float32.(u))
        @test first(LogDensityProblems.logdensity_and_gradient(q, Float32.(u))) ≈
            q(Float32.(u)) rtol = 1e-12
        # refused: the target's dimension is the layout's coordinate count
        # (LogDensityProblems' `dimension` contract), so a point of another
        # length is a `DimensionMismatch`, never a read past the point.
        @test_throws DimensionMismatch LogDensityProblems.logdensity(q, zeros(n + 1))
        @test_throws DimensionMismatch LogDensityProblems.logdensity_and_gradient(q, zeros(n - 1))
    end
end

@testset "prepare a target from the bound model and a point" begin
    plan = MODEL(; g = G) | (; y = Y)
    built = build_kernel(plan)
    u = [0.1 * sin(k) for k in 1:built.layout.total]
    initial = constrain(built.layout, u)
    reference = prepare_sampler(built, plan, u; backend = BACKEND)
    for point in (initial, view(u, :))
        target = prepare_sampler(plan, point; backend = BACKEND)
        @test target isa SamplerQuery
        @test LogDensityProblems.dimension(target) == length(u)
        for x in (u, u .+ 0.1)
            value, gradient = LogDensityProblems.logdensity_and_gradient(target, x)
            expected, g = LogDensityProblems.logdensity_and_gradient(reference, x)
            @test value ≈ expected
            @test gradient ≈ g
        end
    end
    @test_throws UndefKeywordError prepare_sampler(plan, u)
    @test_throws ContractValidationError prepare_sampler(plan, u[2:end]; backend = BACKEND)
    @test_throws ContractValidationError prepare_sampler(plan, (; mu = 0.0); backend = BACKEND)
    @test_throws ArgumentError prepare_sampler(plan, initial; backend = BACKEND,
                                              nonallocating = :invalid)
end

@testset "backend = nothing prepares the density alone" begin
    plan = MODEL(; g = G) | (; y = Y)
    built = build_kernel(plan)
    n = built.layout.total
    u = [0.1 * sin(k) for k in 1:n]
    initial = constrain(built.layout, u)
    for nonallocating in (:auto, true, false)
        reference = prepare_sampler(built, plan, u; backend = BACKEND, nonallocating)
        for q in (prepare_sampler(built, plan, u; backend = nothing, nonallocating),
                  prepare_sampler(plan, initial; backend = nothing, nonallocating))
            @test q isa SamplerQuery
            @test q.ad === nothing
            # The density program is the one the first-order target runs.
            @test nameof(typeof(q.kernel)) === nameof(typeof(reference.kernel))
            @test LogDensityProblems.capabilities(typeof(q)) ==
                LogDensityProblems.LogDensityOrder{0}()
            @test LogDensityProblems.capabilities(q) == LogDensityProblems.LogDensityOrder{0}()
            @test LogDensityProblems.dimension(q) == n
            for x in (u, u .+ 0.2, Float32.(u))
                @test LogDensityProblems.logdensity(q, x) == q(x) ==
                    LogDensityProblems.logdensity(reference, x)
            end
            @test LogDensityProblems.logdensity(deepcopy(q), u) == q(u)
            @test_throws DimensionMismatch LogDensityProblems.logdensity(q, zeros(n + 1))
            # refused: an order-0 target supplies no gradient
            # (LogDensityProblems' `capabilities` contract).
            @test_throws "prepared with `backend = nothing`" LogDensityProblems.logdensity_and_gradient(q, u)
            @test_throws "prepared with `backend = nothing`" sampler_value_and_gradient!(q, zeros(n), u)
            @test_throws "prepared with `backend = nothing`" sampler_value_gradient_and_retained!(q, zeros(n), u)
        end
    end
    # A program that factors a sampled covariance, whose gradient differentiates
    # the ordinary program, and one that can fail numerically.
    gp = @rkppl begin
        s ~ Exponential(1)
        y ~ MvNormal(m, s .* C)
    end
    factored = gp(; m = zeros(2), C = [1.0 0.5; 0.5 1.0]) | (; y = [0.3, -0.2])
    for nonallocating in (:auto, true, false)
        q = prepare_sampler(factored, [0.1]; backend = nothing, nonallocating)
        reference = prepare_sampler(factored, [0.1]; backend = BACKEND, nonallocating)
        @test LogDensityProblems.logdensity(q, [0.4]) ==
            LogDensityProblems.logdensity(reference, [0.4])
        @test LogDensityProblems.logdensity(q, [-800.0]) === -Inf
        @test_throws ArgumentError LogDensityProblems.logdensity_and_gradient(q, [-800.0])
    end
    # refused: these options describe a gradient, and there is none.
    for option in ((; retain = (:pointwise,)), (; warm = true), (; native_forward_batch = true))
        @test_throws "`$(only(keys(option))) = " prepare_sampler(plan, initial;
            backend = nothing, option...)
    end
end

@testset "prepare a target without an observation" begin
    # Nothing is observed. The law on `h`, a value another statement defines,
    # is a term of the density, so `s`, which `h` reads, is a parameter.
    prior = @rkppl begin
        s ~ Exponential(1.0)
        h = s + 1
        h ~ Normal(0, 2)
    end
    for source in (prior, prior())
        target = prepare_sampler(source, (; s = 2.0); backend = BACKEND)
        value, gradient = LogDensityProblems.logdensity_and_gradient(target, [log(2.0)])
        # The prior of `s` and its log-Jacobian, then `Normal(0, 2)` at `h = 3`.
        @test value ≈ -2 + log(2.0) - (3.0^2 / 8 + log(2.0) + log(2π) / 2)
        @test gradient ≈ [-1.0 - 3.0 / 4 * 2.0]
    end
end

@testset "a deep copy of the sampler query is an independent target" begin
    # `cooperative_warmup_mcmc` and `completion_warmup_mcmc` deep-copy one
    # shared target per chain.
    plan = MODEL(; g = G) | (; y = Y)
    built = build_kernel(plan)
    n = built.layout.total
    u = [0.1 * cos(k) for k in 1:n]
    q = prepare_sampler(built, plan, u; backend = BACKEND)
    copied = deepcopy(q)
    value, gradient = LogDensityProblems.logdensity_and_gradient(q, u)
    value_c, gradient_c = LogDensityProblems.logdensity_and_gradient(copied, u)
    @test value_c == value
    @test gradient_c == gradient
    # Evaluating the copy elsewhere leaves the original's answer unchanged.
    LogDensityProblems.logdensity_and_gradient(copied, u .- 0.3)
    @test LogDensityProblems.logdensity_and_gradient(q, u) == (value, gradient)
end

end
