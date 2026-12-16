# A Dirichlet process mixture with at most K clusters (truncated
# stick-breaking), the program of docs/src/dirichlet-process-mixture.md: the
# assignments sum out exactly, and the density, gradient, recovered
# assignments and emitted program are checked against plain Julia.
module DirichletProcessMixtureTests

using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme
using DifferentiationInterface: AutoEnzyme
using LogExpFunctions: logsumexp
using Random: Xoshiro
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

const STICK_BREAKING = @rkppl begin
    alpha ~ Gamma(1, 1)
    v[1:(K - 1)] .~ Beta(1, alpha)
    @scan begin
        rest[1] = 1.0
        for k in 2:K
            rest[k] = rest[k - 1] * (1 - v[k - 1])
        end
    end
    w = vcat(v, 1.0) .* rest
    mu[1:K] .~ Normal(0, s0)
    z[axes(y, 1)] .~ Categorical(w)
    y .~ Normal.(mu[z], s)
end

# Plain Julia: the stick-breaking weights and the joint density with the
# assignments summed out.
function stick_weights(v)
    w, rest = similar(v, length(v) + 1), one(eltype(v))
    for k in eachindex(v)
        w[k] = v[k] * rest
        rest *= 1 - v[k]
    end
    w[end] = rest
    return w
end
function marginal_logjoint(alpha, v, mu, y; s0, s)
    w = stick_weights(v)
    return logpdf(Gamma(1, 1), alpha) + sum(logpdf.(Beta(1, alpha), v)) +
        sum(logpdf.(Normal(0, s0), mu)) +
        sum(logsumexp(log.(w) .+ logpdf.(Normal.(mu, s), yi)) for yi in y)
end

const Y = [-3.2, -2.7, -3.9, 0.3, -0.4, 4.1, 3.6, 4.4]
const S0, S = 5.0, 1.0

point(K) = (; alpha = 0.8, v = [0.5 + 0.3 * sin(k) for k in 1:(K - 1)],
    mu = [3 * cos(1.7k) for k in 1:K])

@testset "the stick-breaking weights are a simplex" begin
    plan = marginalize(STICK_BREAKING(; K = 5, s0 = S0, s = S), :z) | (; y = Y)
    built = build_kernel(plan)
    p = point(5)
    u = unconstrain(built.layout, p)
    w = prepare_query(built, plan, (:w,))(u)
    @test w ≈ stick_weights(p.v)
    @test sum(w) ≈ 1
end

@testset "the assignments sum out exactly" begin
    K = 5
    plan = marginalize(STICK_BREAKING(; K, s0 = S0, s = S), :z) | (; y = Y)
    built = build_kernel(plan)
    @test coordinate_names(built.layout) == [:alpha;
        [Symbol("v.$k") for k in 1:(K - 1)]; [Symbol("mu.$k") for k in 1:K]]
    p = point(K)
    u = unconstrain(built.layout, p)
    reference = marginal_logjoint(p.alpha, p.v, p.mu, Y; s0 = S0, s = S)
    @test prepare_query(built, plan, :prior)(u) + prepare_query(built, plan, :likelihood)(u) ≈
        reference
    # Against the explicit model at every one of the K^N assignments of a
    # short series.
    short = Y[[1, 4, 6]]
    explicit = STICK_BREAKING(; K = 3, s0 = S0, s = S) | (; y = short)
    explicit_built = build_kernel(explicit)
    p3 = point(3)
    # The labels are integer state, passed beside the packed coordinates.
    ue = unconstrain(explicit_built.layout, merge(p3, (; z = ones(Int, length(short)))))
    joint = prepare_query(explicit_built, explicit, :sampler)
    states = vec(collect(Iterators.product(1:3, 1:3, 1:3)))
    summed = logsumexp([joint(ue, (; z = collect(z))) for z in states])
    marginal = marginalize(STICK_BREAKING(; K = 3, s0 = S0, s = S), :z) | (; y = short)
    marginal_built = build_kernel(marginal)
    @test prepare_query(marginal_built, marginal, :sampler)(
        unconstrain(marginal_built.layout, p3)) ≈ summed
end

@testset "Enzyme gradient against central differences" begin
    plan = marginalize(STICK_BREAKING(; K = 6, s0 = S0, s = S), :z) | (; y = Y)
    built = build_kernel(plan)
    u = unconstrain(built.layout, point(6))
    sampler = prepare_sampler(built, plan, u; backend = BACKEND)
    value, gradient = sampler_value_and_gradient!(sampler, zeros(length(u)), u)
    density = prepare_query(built, plan, :sampler)
    @test value ≈ density(u)
    h = 1e-6
    fd = [(density(u .+ h .* (1:length(u) .== i)) - density(u .- h .* (1:length(u) .== i))) / 2h
        for i in eachindex(u)]
    @test gradient ≈ fd rtol = 1e-6
end

@testset "each observation's cluster probabilities" begin
    K = 4
    plan = marginalize(STICK_BREAKING(; K, s0 = S0, s = S), :z) | (; y = Y)
    built = build_kernel(plan)
    p = point(K)
    u = unconstrain(built.layout, p)
    latents = prepare_discrete_latents(built, plan)
    probabilities = latents(u).parameters.elements.z.probabilities
    w = stick_weights(p.v)
    for (i, yi) in enumerate(Y)
        expected = log.(w) .+ logpdf.(Normal.(p.mu, S), yi)
        @test vec(probabilities[i, :]) ≈ exp.(expected .- logsumexp(expected))
    end
    draw = discrete_latent_draws(latents, u, Xoshiro(1)).parameters.z
    @test length(draw) == length(Y) && all(in(1:K), draw)
end

# Core constraint "Data-dependent iteration": more clusters and more
# observations run the same loops; they do not add statements.
expression_nodes(x) = 1
expression_nodes(x::Expr) = 1 + sum(expression_nodes, x.args; init = 0)
loop_count(x) = 0
loop_count(x::Expr) = (x.head === :for ? 1 : 0) + sum(loop_count, x.args; init = 0)

@testset "K and N are runtime sizes" begin
    sizes = Int[]
    for (K, n) in ((5, 8), (20, 8), (20, 64))
        y = [4 * sin(1.3i) for i in 1:n]
        plan = marginalize(STICK_BREAKING(; K, s0 = S0, s = S), :z) | (; y)
        built = build_kernel(plan)
        ast = code_expr(prepare_query(built, plan, :sampler))
        @test loop_count(ast) > 0
        push!(sizes, expression_nodes(ast))
    end
    @test allequal(sizes)
end

end
