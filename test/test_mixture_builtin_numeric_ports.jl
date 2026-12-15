module TestMixtureBuiltinNumericPorts
using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using ReactiveKernelsDistributionKernels.DistributionKernelSources: normal
using DifferentiationInterface: AutoEnzyme
import Distributions as D

struct IntegerOffsetLaw end
@kernel integer_offset_density(value, offset::Int) = begin
    return normal(0.0 + offset, 1.0).logpdf(value)
end
ReactiveKernelsPPL.sampling_distribution_graph(::Type{IntegerOffsetLaw}, args::Tuple) = integer_offset_density

@testset "all-Normal mixtures promote the location, scale and observation" begin
    model = @rkppl begin
        s ~ Normal(0, 1)
        y .~ MixtureModel.(vcat.(Normal.(m, scale), Normal.(0, s)), Ref([0.4, 0.6]))
    end
    m, scale, y = [0, 1, -1], 1.25f0, Float32[0.25, 1.5, -0.5]
    bound = model(; m, scale) | (; y)
    built = build_kernel(bound)
    score = prepare_query(built, bound, :likelihood)
    latents = prepare_discrete_latents(built, bound)
    s = 0.8
    weights = hcat(0.4 .* D.pdf.(D.Normal.(m, Float64(scale)), y),
                   0.6 .* D.pdf.(D.Normal(0, s), y))
    totals = sum(weights; dims=2)
    probabilities = weights ./ totals
    @test score([s]) ≈ sum(log, totals)
    @test latents([s]).y.probabilities ≈ probabilities
    sampler = prepare_sampler(built, bound, [s]; backend=AutoEnzyme(; mode=Enzyme.Reverse))
    _, gradient = sampler_value_and_gradient!(sampler, zeros(1), [s])
    @test only(gradient) ≈ -s + sum(probabilities[:, 2] .* ((y ./ s).^2 .- 1)) / s
    @test score([-s]) == -Inf
    @test all(isnan, latents([-s]).y.probabilities)
end

@testset "builtin mixture endpoints promote numeric ports without changing caller inputs" begin
    for family in (:Normal, :Cauchy, :StudentT)
        component = family === :StudentT ? :(StudentT.(df, a, scale)) :
            Expr(:., family, Expr(:tuple, :a, :scale))
        ast = quote
            a ~ Normal(0, 1)
            y .~ MixtureModel.(vcat.($component, IntegerOffsetLaw.(offset)), Ref([0.4, 0.6]))
        end
        data = (; y=[0.2, -0.3], scale=2, df=3, offset=1)
        plan = lower_rkppl(ast, data; conditioned=(:y,), mod=@__MODULE__)
        point = [0.23]
        for inputs in (data, merge(data, (; scale=Float32(1.4), df=5, offset=-2)))
            saved = deepcopy(inputs)
            bound = bind_data(plan, inputs)
            # Changing the numeric type changes the declared input signature;
            # each signature gets its own prepared graph.
            built = build_kernel(bound)
            law(a) = family === :Normal ? D.Normal(a, inputs.scale) :
                family === :Cauchy ? D.Cauchy(a, inputs.scale) :
                D.LocationScale(a, inputs.scale, D.TDist(inputs.df))
            oracle(v) = D.logpdf(D.Normal(), only(v)) + sum(D.logpdf.(
                Ref(D.MixtureModel([law(only(v)), D.Normal(inputs.offset, 1)], [0.4, 0.6])), inputs.y))
            sampler = prepare_sampler(built, bound, point;
                backend=AutoEnzyme(; mode=Enzyme.Reverse))
            value, gradient = Base.invokelatest(sampler_value_and_gradient!, sampler, similar(point), point)
            h = cbrt(eps(Float64))
            @test value ≈ oracle(point) rtol=1e-10
            @test only(gradient) ≈ (oracle(point .+ h) - oracle(point .- h)) / (2h) rtol=1e-5 atol=1e-7
            @test isequal(inputs, saved)
        end
    end
end
end
