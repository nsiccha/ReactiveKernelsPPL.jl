module MarginalizedConstructorGuardTests
using Test, LinearAlgebra, Distributions, ReactiveKernels, ReactiveKernelsPPL
import DifferentiationInterface as DI
import Enzyme

@testset "shared affine definitions are classified once per data analysis" begin
    defs = Dict{Symbol,Any}(:a0 => :input, :b0 => :input)
    for i in 1:24
        a, b = Symbol(:a, i-1), Symbol(:b, i-1)
        defs[Symbol(:a, i)] = :($a + $b)
        defs[Symbol(:b, i)] = :($a - $b)
    end
    checked = Dict{Symbol,Bool}()
    @test ReactiveKernelsPPL._data_only(:(a24 + b24), Set([:input]), defs, Set{Symbol}(), checked)
    @test checked == Dict(name => true for name in keys(defs))
    # Walking a definition again at each read takes 2^24 walks here.
    ReactiveKernelsPPL._data_only(:(a24 + b24), Set([:input]), defs)
    @test (@allocated ReactiveKernelsPPL._data_only(:(a24 + b24), Set([:input]), defs)) < 10^6
    # A new data environment must not reuse the previous classification.
    @test !ReactiveKernelsPPL._data_only(:(a24 + b24), Set{Symbol}(), defs)
    @test !ReactiveKernelsPPL._data_only(:(a24 + parameter), Set([:input]), defs)
    cycles = Dict{Symbol,Any}(:a => :b, :b => :a)
    @test !ReactiveKernelsPPL._data_only(:a, Set{Symbol}(), cycles)
    @test ReactiveKernelsPPL._data_only(:a, Set([:b]), cycles)
end

const MODEL = @rkppl begin
    shift ~ Normal(0, 1)
    @scan begin
        x[1] ~ Normal(sum(weights), 1)
        for t in 2:T
            x[t] ~ Normal(sum(weights) * x[t - 1] + shift, sd)
        end
    end
    y .~ Normal.(x, noise)
end

@testset "marginalized constructors check results, including array reductions" begin
    programs = Any[]
    shared = nothing
    for n in (1, 2, 7)
        weights = [0.1, 0.2]
        a, sd, noise, shift = sum(weights), 0.4, 0.6, 0.25
        y = 0.2 .* sin.(1:n)
        plan = marginalize(MODEL(; T=n, weights, sd, noise), :x) | (; y)
        built = build_kernel(plan)
        push!(programs, built.program)
        @test any(r -> r.kind === :scan, recipe_inventory(built.spec))
        isnothing(shared) && (shared = built)
        mean, derivative = zeros(n), zeros(n)
        covariance = zeros(n, n)
        mean[1], covariance[1, 1] = a, 1
        for t in 2:n
            mean[t] = a * mean[t-1] + shift
            derivative[t] = a * derivative[t-1] + 1
            for j in 1:(t-1)
                covariance[t, j] = covariance[j, t] = a * covariance[t-1, j]
            end
            covariance[t, t] = a^2 * covariance[t-1, t-1] + sd^2
        end
        S = Symmetric(covariance + noise^2 * I)
        expected = logpdf(Normal(), shift) + logpdf(MvNormal(mean, S), y)
        # Exercise a single build across the seed boundary in addition to
        # comparing the programs emitted independently at each length.
        sampler = prepare_sampler(shared, plan, [shift];
            backend=DI.AutoEnzyme(; mode=Enzyme.Reverse))
        value, gradient = sampler_value_and_gradient!(sampler, [0.0], [shift])
        @test value ≈ expected rtol=1e-10
        @test only(gradient) ≈ -shift + dot(derivative, S \ (y - mean)) rtol=1e-9
        @test weights == [0.1, 0.2]
    end
    @test allequal(programs)
end

@testset "marginalization does not erase numerical constructor guards" begin
    for mean in (:(coefficient .* x[t - 1]), :(x[t - 1] .+ coefficient)),
            constructor in (:Normal, Symbol("Normal."))
        rhs = constructor === :Normal ? :(Normal($mean, 0.4)) :
            Expr(:., :Normal, Expr(:tuple, mean, 0.4))
        model = RKPPLModel(quote
            shift ~ Normal(0, 1)
            @scan begin
                x[1] ~ Normal(shift, 1)
                for t in 2:T
                    x[t] ~ $rhs
                end
            end
            y .~ Normal.(x, 0.6)
        end, @__MODULE__)
        # The argument is an array even though its entries are numbers.
        @test_throws ContractValidationError begin
            plan = marginalize(model(; T=3, coefficient=[0.2, 0.3]), :x) |
                (; y=zeros(3))
            built = build_kernel(plan)
            prepare_query(built, plan, :likelihood)(zeros(built.layout.total))
        end
        # With one seed and no transition, the invalid step argument is unread.
        seed_only = marginalize(model(; T=1, coefficient=[0.2, 0.3]), :x) |
            (; y=[0.1])
        seed_built = build_kernel(seed_only)
        @test prepare_query(seed_built, seed_only, :likelihood)([0.25]) ≈
            logpdf(Normal(0.25, sqrt(1 + 0.6^2)), 0.1)
    end
end
end
