module ExternalPredictiveTests

using Test, Random, ReactiveKernelsPPL
using Distributions: Normal, Poisson, logpdf

# No Distributions subtype or rand method. The caller owns both operations.
struct ExtraZeros{T,P}
    rate::T
    prob::P
end
ExtraZeros(rate; prob) = ExtraZeros(rate, prob)
function ReactiveKernelsPPL.sampling_logdensity(d::ExtraZeros, y::Integer)
    y == 0 && return log(d.prob + (1 - d.prob) * exp(-d.rate))
    return log1p(-d.prob) + logpdf(Poisson(d.rate), y)
end
ReactiveKernelsPPL.sampling_draw(rng, d::ExtraZeros) =
    rand(rng) < d.prob ? 0 : rand(rng, Poisson(d.rate))

const shared = @rkppl begin
    a ~ Normal(0, 1)
    y .~ ExtraZeros.(exp(a), 0.3)
end
const varying = @rkppl begin
    a ~ Normal(0, 1)
    y .~ ExtraZeros.(exp.(a .+ x); prob=0.2)
end

function check_query(plan, expected)
    built = build_kernel(plan)
    q = prepare_predictive(built, plan)
    u = [0.25]
    @test collect(predictive_laws(q, u).y) == expected
    rng, reference = Xoshiro(2), Xoshiro(2)
    out = q(u, rng)
    @test size(out.y) == size(expected)
    @test out.y == map(d -> sampling_draw(reference, d), expected)
    @test predictive_draws!(out, q, u, rng) === out
    @test out.y == map(d -> sampling_draw(reference, d), expected)
    @test rand(rng) == rand(reference)
    return built
end

@testset "caller-owned response laws at a point and across retained chains" begin
    y = [0, 2, 1, 0, 3]
    shared_plan = shared() | (; y)
    shared_laws = fill(ExtraZeros(exp(0.25), 0.3), size(y))
    built = check_query(shared_plan, shared_laws)
    pw = prepare_query(built, shared_plan, :pointwise)
    @test Base.invokelatest(pw, [0.25]).y ≈ sampling_logdensity.(shared_laws, y)

    x = [-0.5, 0.0, 0.25, 0.5, 1.0]
    plan = varying(; x) | (; y)
    laws(a) = ExtraZeros.(exp.(a .+ x), 0.2)
    built = check_query(plan, laws(0.25))
    # A single column broadcasts over both columns of the response.
    # A missing entry skips scoring but still gets a predictive draw.
    xm = reshape(x[1:3], 3, 1)
    ym = [0 3; missing 0; 1 4]
    check_query(varying(; x = xm) | (; y = ym), repeat(laws(0.25)[1:3], 1, 2))
    design = bind_data(plan, (; x = x[1:3]))
    q = prepare_predictive(built, design)
    @test collect(predictive_laws(q, [0.25]).y) == laws(0.25)[1:3]
    check_query(shared() | (; y = Int[]), ExtraZeros{Float64,Float64}[])

    # Use known packed positions to check the fit reader independently of HMC.
    chains = [(; chain_index = i, posterior_position = U, n_samples = size(U, 2))
        for (i, U) in ((1, [0.0 0.5]), (3, [-0.5 0.2 1.0]))]
    fit = ReactiveKernelsPPL.WarmupFit(plan, built, chains, nothing)
    rng, reference = Xoshiro(33), Xoshiro(33)
    draws = predictive_draws(fit, rng)
    @test getproperty.(draws, :chain_index) == [1, 3]
    for (draw, chain) in zip(draws, chains)
        expected = stack(eachcol(chain.posterior_position)) do u
            map(d -> sampling_draw(reference, d), laws(only(u)))
        end
        @test size(draw.values.y) == (length(y), chain.n_samples)
        @test draw.values.y == expected
    end
    @test rand(rng) == rand(reference)
end

struct DensityOnly{T}
    a::T
end
ReactiveKernelsPPL.sampling_logdensity(d::DensityOnly, y) = -(y - d.a)^2
const no_draw = @rkppl begin
    a ~ Normal(0, 1)
    y .~ DensityOnly.(a)
end
@testset "density alone does not supply a predictive law" begin
    # A score does not specify how to generate observations. Do not invent
    # a sampler for a caller who provided only the scoring method.
    plan = no_draw() | (; y = [0.5, 0.0])
    built = build_kernel(plan)
    @test_throws ContractValidationError prepare_predictive(built, plan)([0.0], Xoshiro(2))
end

end
