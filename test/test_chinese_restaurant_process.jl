# The Chinese restaurant process partition law: its density against the Ewens
# formula, normalization over every partition, its draws, and an observed
# partition as an ordinary model of the continuous parameters (binding,
# queries, prior draws and the Enzyme gradient), with the number of
# observations and clusters as runtime sizes.
module ChineseRestaurantProcessTests

using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme
using DifferentiationInterface: AutoEnzyme
using LogExpFunctions: logsumexp
using SpecialFunctions: loggamma
using Random: Xoshiro
const PPL = ReactiveKernelsPPL
const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

const DPMM_AST = quote
    alpha ~ Gamma(1, 1)
    z ~ ChineseRestaurantProcess(alpha, length(y))
    mu[1:nclusters(z)] .~ Normal(0, s0)
    y .~ Normal.(mu[z], s)
end
const DPMM = @rkppl begin
    alpha ~ Gamma(1, 1)
    z ~ ChineseRestaurantProcess(alpha, length(y))
    mu[1:nclusters(z)] .~ Normal(0, s0)
    y .~ Normal.(mu[z], s)
end

# Plain Julia: the Ewens formula and every canonical label vector of 1:n.
function ewens(alpha, z)
    K = maximum(z)
    sizes = [count(==(k), z) for k in 1:K]
    return K * log(alpha) + loggamma(alpha) - loggamma(alpha + length(z)) +
        sum(loggamma, sizes)
end
function sequential_seating(alpha, z)
    n = length(z)
    total = 0.0
    counts = zeros(Int, n)
    K = 0
    for i in 1:n
        k = z[i]
        if i > 1
            total += (k == K + 1 ? log(alpha) : log(counts[k])) - log(alpha + (i - 1))
        end
        k == K + 1 && (K += 1)
        counts[k] += 1
    end
    return total
end
function partitions(n)
    out = Vector{Vector{Int}}()
    labels = zeros(Int, n)
    function visit(i, K)
        i > n && return push!(out, copy(labels))
        for k in 1:(K + 1)
            labels[i] = k
            visit(i + 1, max(K, k))
        end
    end
    visit(1, 0)
    return out
end
logjoint(alpha, mu, z, y; s0, s) = logpdf(Gamma(1, 1), alpha) + ewens(alpha, z) +
    sum(logpdf.(Normal(0, s0), mu)) + sum(logpdf.(Normal.(mu[z], s), y))

const Y = [-3.2, -2.7, -3.9, 0.3, -0.4, 4.1, 3.6, 4.4]
const Z = [1, 1, 1, 2, 2, 3, 3, 3]
const S0, S = 5.0, 1.0

@testset "the density is the Ewens formula" begin
    for n in 1:6, alpha in (1e-6, 0.3, 1.0, 4.5, 100.0)
        all_z = partitions(n)
        values = [PPL.sampling_logdensity(ChineseRestaurantProcess(alpha, n), z) for z in all_z]
        @test values ≈ [ewens(alpha, z) for z in all_z] atol = 1e-11
        @test values ≈ [sequential_seating(alpha, z) for z in all_z] atol = 1e-12
        @test logsumexp(values) ≈ 0 atol = 1e-11
    end
    d = ChineseRestaurantProcess(1.5, 3)
    # Labels that are not in order of first appearance name no partition.
    for z in ([2, 1, 1], [1, 3, 2], [1, 1, 0], [1, 2, 4])
        @test PPL.sampling_logdensity(d, z) == -Inf
    end
    @test_throws DimensionMismatch PPL.sampling_logdensity(d, [1, 1])
    for alpha in (0.0, -1.0, Inf, NaN)
        @test_throws DomainError ChineseRestaurantProcess(alpha, 3)
    end
    @test_throws DomainError ChineseRestaurantProcess(1.0, -1)
    @test nclusters(Int[]) == 0
    @test nclusters([1, 2, 2, 3, 1]) == 3
end

@testset "draws follow the sequential seating law" begin
    rng = Xoshiro(7)
    d = ChineseRestaurantProcess(0.8, 4)
    draws = [PPL.sampling_draw(rng, d) for _ in 1:40_000]
    all_z = partitions(4)
    @test all(z -> z in all_z, draws)
    frequencies = [count(==(z), draws) / length(draws) for z in all_z]
    @test frequencies ≈ [exp(ewens(0.8, z)) for z in all_z] atol = 0.01
end

@testset "an observed partition is an ordinary model" begin
    plan = DPMM(; s0 = S0, s = S) | (; y = Y, z = Z)
    built = build_kernel(plan)
    source = string(kernel_expr(plan, built.layout))
    @test occursin("chinese_restaurant_process", source)
    @test !occursin("sampling_logdensity", source)
    @test coordinate_names(built.layout) == [:alpha, Symbol("mu.1"), Symbol("mu.2"), Symbol("mu.3")]
    p = (; alpha = 0.7, mu = [-3.1, 0.2, 3.8])
    u = unconstrain(built.layout, p)
    reference = logjoint(p.alpha, p.mu, Z, Y; s0 = S0, s = S)
    @test prepare_query(built, plan, :prior)(u) + prepare_query(built, plan, :likelihood)(u) ≈
        reference
    pointwise = prepare_query(built, plan, :pointwise)(u)
    @test pointwise.z ≈ ewens(p.alpha, Z)
    @test pointwise.y ≈ logpdf.(Normal.(p.mu[Z], S), Y)
    # Lowered from the program and its data, it is the same model, and a new
    # partition rebinds it.
    data = (; y = Y, z = Z, s0 = S0, s = S)
    lowered = bind_data(lower_rkppl(DPMM_AST, data; mod = @__MODULE__,
        conditioned = (:y, :z)), data)
    @test prepare_query(build_kernel(lowered), lowered, :pointwise)(u).z ≈ ewens(p.alpha, Z)
    z2 = [1, 2, 1, 3, 2, 3, 3, 1]
    rebound = bind_data(lowered, merge(data, (; z = z2)))
    @test prepare_query(build_kernel(rebound), rebound, :pointwise)(u).z ≈ ewens(p.alpha, z2)
    # Repeated model-call bindings with another partition keep routing `z`
    # through `_observed_partition_definitions` (source-cache regression).
    repeated = DPMM(; s0 = S0, s = S) | (; y = Y, z = z2)
    @test prepare_query(built, repeated, :pointwise)(u).z ≈ ewens(p.alpha, z2)
    # Labels out of order have no density.
    bad = DPMM(; s0 = S0, s = S) | (; y = Y, z = [2, 2, 2, 1, 1, 3, 3, 3])
    @test prepare_query(build_kernel(bad), bad, :likelihood)(u) == -Inf
    # Prior draws at the partition: one mean per occupied cluster.
    draw = prepare_prior(plan)(Xoshiro(3))
    @test draw.alpha > 0 && length(draw.mu) == 3
end

@testset "Enzyme gradient against central differences" begin
    plan = DPMM(; s0 = S0, s = S) | (; y = Y, z = Z)
    built = build_kernel(plan)
    u = unconstrain(built.layout, (; alpha = 0.7, mu = [-3.1, 0.2, 3.8]))
    sampler = prepare_sampler(built, plan, u; backend = BACKEND)
    value, gradient = sampler_value_and_gradient!(sampler, zeros(length(u)), u)
    density = prepare_query(built, plan, :sampler)
    @test value ≈ density(u)
    h = 1e-6
    fd = [(density(u .+ h .* (1:length(u) .== i)) - density(u .- h .* (1:length(u) .== i))) / 2h
        for i in eachindex(u)]
    @test gradient ≈ fd rtol = 1e-6
end

# Requirement: an unobserved partition sizes arrays by its value, so it has no
# fixed coordinate layout (todo 0n8jqfr, design plan step 2); the refusal
# names the samplers that do sample it.
@testset "an unobserved partition is refused with the sampler named" begin
    err = try
        DPMM(; s0 = S0, s = S) | (; y = Y)
        nothing
    catch e
        e
    end
    @test err !== nothing
    @test occursin("partition_smc", sprint(showerror, err))
end

# Core constraint "Data-dependent iteration": more clusters and more
# observations run the same loops; they do not add statements. One build
# serves every partition.
expression_nodes(x) = 1
expression_nodes(x::Expr) = 1 + sum(expression_nodes, x.args; init = 0)

@testset "n and the number of clusters are runtime sizes" begin
    reference = DPMM(; s0 = S0, s = S) | (; y = Y, z = Z)
    built = build_kernel(reference)
    sizes = Int[]
    for (n, K) in ((8, 3), (8, 7), (64, 20))
        y = [4 * sin(1.3i) for i in 1:n]
        z = [min(i, K) for i in 1:n]
        plan = DPMM(; s0 = S0, s = S) | (; y, z)
        push!(sizes, expression_nodes(code_expr(prepare_query(build_kernel(plan), plan, :sampler))))
        p = (; alpha = 1.3, mu = [cos(k) for k in 1:K])
        u = unconstrain(assign_layout(plan), p)
        @test prepare_query(built, plan, :prior)(u) + prepare_query(built, plan, :likelihood)(u) ≈
            logjoint(p.alpha, p.mu, z, y; s0 = S0, s = S)
    end
    @test allequal(sizes)
end

end
