module LatentPriorGuardedGatherTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme
using DifferentiationInterface: AutoEnzyme

positions(layout, name) = let entry = only(e for e in layout.entries if e.name === name)
    entry.offset:(entry.offset + entry.size - 1)
end

@testset "bind-time gather checks preserve lazy prior arguments" begin
    for argument in (:(enabled[j] ? scale[index[j]] : 1.0),
            :(a > 0 ? scale[index[j]] : 1.0),
            :((enabled[j] && scale[index[j]] > 0) ? 2.0 : 1.0))
        # The observation `seen` reads `a`, `scale` and `z`, so all three are
        # parameters.
        ast = quote
            a ~ Normal(0, 1)
            scale[1:2] .~ Exponential.(1)
            @plate for j in eachindex(index)
                z[j] ~ Normal(0, $argument)
            end
            seen ~ Normal(a + sum(scale) + sum(z), 1.0)
        end
        data = (; index=[3], enabled=[false], seen=0.5)
        saved = deepcopy(data)
        plan = lower_rkppl(ast, data; mod=@__MODULE__, conditioned=(:seen,))
        # Julia never reads scale[3] in the inactive arm, so binding and
        # ordinary reverse AD must preserve that valid execution.
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        point = unconstrain(built.layout, (; a=-0.2, scale=[1.0, 2.0], z=[0.1]))
        # At this point the observation's mean is -0.2 + (1.0 + 2.0) + 0.1 = 2.9,
        # and its log density's derivative in that mean is 0.5 - 2.9.
        residual = 0.5 - 2.9
        expected = logpdf(Normal(), -0.2) + logpdf(Normal(), 0.1) - 3 + log(2) +
            logpdf(Normal(2.9, 1.0), 0.5)
        query = prepare_query(built, bound, :sampler)
        @test Base.invokelatest(query, point) ≈ expected
        sampler = prepare_sampler(built, bound, point;
            backend=AutoEnzyme(; mode=Enzyme.Reverse))
        value, gradient = sampler_value_and_gradient!(sampler, similar(point), point)
        reference = zeros(length(point))
        reference[positions(built.layout, :a)] .= 0.2 + residual
        reference[positions(built.layout, :scale)] .= [0.0, -1.0] .+ residual .* [1.0, 2.0]
        reference[positions(built.layout, :z)] .= -0.1 + residual
        @test value ≈ expected
        @test gradient ≈ reference
        @test data == saved

        # Selecting the same arm still encounters Julia's bounds error.
        selected = bind_data(plan, (; index=[3], enabled=[true], seen=0.5))
        selected_built = build_kernel(selected)
        selected_point = unconstrain(selected_built.layout,
            (; a=0.2, scale=[1.0, 2.0], z=[0.1]))
        selected_query = prepare_query(selected_built, selected, :sampler)
        @test_throws BoundsError Base.invokelatest(selected_query, selected_point)
    end

    # A conditional's condition is always read, so this invalid gather is
    # still checked at binding, like an unconditional prior argument. The
    # observation `seen` reads `scale` and `z`, so `z`'s law is the density's.
    condition = quote
        scale[1:2] .~ Exponential.(1)
        @plate for j in eachindex(index)
            z[j] ~ Normal(0, scale[index[j]] > 0 ? 1.0 : 2.0)
        end
        seen ~ Normal(sum(scale) + sum(z), 1.0)
    end
    data = (; index=[3], seen=0.5)
    @test_throws "holds indices outside 1:2" bind_data(
        lower_rkppl(condition, data; mod=@__MODULE__, conditioned=(:seen,)), data)
end
end
