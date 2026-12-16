module GeneratedConstructionTests

using Test, ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
using Distributions: NegativeBinomial, logpdf
using SpecialFunctions: digamma
import Enzyme
const RK = ReactiveKernels
const PPL = ReactiveKernelsPPL

# Enter once, before the graph exists. Calling the prepared kernel and
# differentiating it here exposes a new method that a query wrapper calling
# invokelatest would hide. The counter also catches an evaluated thunk which
# leaves the world unchanged. Measure construction separately from Enzyme.
function immediate(unbound, data, u, value, gradient; cache = nothing)
    before_binding = RK._construction_evaluations()
    initial_world = Base.get_world_counter()
    plan = bind_data(unbound, data)
    @test RK._construction_evaluations() == before_binding
    @test Base.get_world_counter() == initial_world

    evaluations = RK._construction_evaluations()
    world = Base.get_world_counter()
    built = build_kernel(plan; cache)
    definition = kernel_expr(plan, built.layout)
    @test RK._construction_evaluations() == evaluations
    @test Base.get_world_counter() == world
    @test PPL._same_program(built.program, PPL._program_identity(definition))

    before_prepare = RK._construction_evaluations()
    build_world = Base.get_world_counter()
    kernel = prepare_query(built, plan, :sampler)
    @test RK._construction_evaluations() == before_prepare
    @test Base.get_world_counter() == build_world
    @test kernel(u) ≈ value
    g = zeros(length(u))
    _, primal = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(kernel),
        Enzyme.Active, Enzyme.Duplicated(copy(u), g))
    @test primal ≈ value
    @test g ≈ gradient
    return built
end

# Gaussian observations and priors here have unit standard deviation.
score(u, residual) = -0.5 * ((length(u) + length(residual)) * log(2pi) +
    sum(abs2, u) + sum(abs2, residual))

function linear_case(ast, data, slopes, a; cache = nothing)
    plan = lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__)
    residual = data.y .- a .* slopes
    immediate(plan, data, [a], score([a], residual), [sum(slopes .* residual) - a]; cache)
end

# The one-call sampler constructs a private graph. Check the underlying
# prepared objects directly, in the same caller that requested the build.
function private_sampler(plan, u)
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    evaluations = RK._construction_evaluations()
    world = Base.get_world_counter()
    sampler = prepare_sampler(plan, u; backend, nonallocating = false)
    @test RK._construction_evaluations() == evaluations
    @test Base.get_world_counter() == world
    g = zeros(length(u))
    value, gradient = RK.ad_value_and_gradient!(sampler.ad, g, u)
    @test gradient === g
    @test sampler.kernel(u) ≈ value
    return value, g
end

@testset "generated programs run and differentiate in their builder's world" begin
    @testset "one-call sampler on a retained model" begin
        model = @rkppl begin
            a ~ Normal(0, 1)
            y ~ Normal(a, 1)
        end
        for (a, y) in ((0.4, -0.3), (-0.5, 0.6))
            value, gradient = private_sampler(model() | (; y), [a])
            @test value ≈ score([a], [y - a])
            @test only(gradient) ≈ y - 2a
        end
    end

    @testset "fresh graph, staged constructor and replay with changed data" begin
        ast = quote
            a ~ Normal(0, 1)
            y .~ Normal.(a .* x, 1)
        end
        data = (; x = [0.3, -0.7], y = [0.4, 0.1])
        other = (; x = [-0.5, 1.0, 0.25], y = [0.8, 0.2, -0.3])
        fresh = linear_case(ast, data, data.x, 0.3)
        cache = KernelBuildCache()
        first = linear_case(ast, data, data.x, 0.3; cache)
        entry = cache.entry
        @test entry !== nothing
        again = linear_case(ast, other, other.x, -0.4; cache)
        @test cache.entry === entry
        @test fresh.spec.graph !== first.spec.graph
        @test first.spec.graph !== again.spec.graph
        @test fresh.program == first.program == again.program
    end

    @testset "the log-mean graph of a NegativeBinomial2 observation" begin
        # The generated conversion from log_mu to mu invokes a graph
        # constructor in the operation slot of the expanded kernel.
        ast = quote
            a ~ Normal(0, 1)
            c ~ Normal(0, 1)
            eta = a .+ x
            y .~ NegativeBinomial2.(exp.(eta), exp(c))
        end
        data = (; x = [-0.4, 0.2, 0.7], y = [0, 2, 5])
        plan = lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__)
        a, c = 0.3, -0.2
        mu, phi = exp.(a .+ data.x), exp(c)
        p = phi ./ (phi .+ mu)
        value = sum(logpdf.(NegativeBinomial.(phi, p), data.y)) - log(2pi) - (a^2 + c^2) / 2
        # Differentiate the log mass in the two unconstrained coordinates.
        residual = (data.y .- mu) ./ (phi .+ mu)
        da = phi * sum(residual) - a
        dc = phi * sum(digamma.(data.y .+ phi) .- digamma(phi) .+ log.(p) .- residual) - c
        immediate(plan, data, [a, c], value, [da, dc])
    end

    @testset "a scan step folds over its history" begin
        ast = quote
            a ~ Normal(0, 1)
            @scan begin
                z[1] = a
                for t in 2:T
                    z[t] = sum(z[k] * w[t - k] for k in 1:(t - 1))
                end
            end
            y .~ Normal.(z, 1)
        end
        programs = map((3, 6)) do T
            w = 0.5 .^ (1:T)
            slopes = [1.0]
            for t in 2:T
                push!(slopes, sum(slopes .* reverse(w[1:t-1])))
            end
            linear_case(ast, (; w, T, y = sin.(1:T)), slopes, 0.25).program
        end
        @test allequal(programs)
    end

    @testset "a plate cell folds a generator and guards an invalid square root" begin
        ast = quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                m = a * sum(w[j] * x[i] for j in 1:3)
                y[i] ~ Normal(x[i] > 0 ? m * sqrt(x[i]) : -a, 1)
            end
        end
        w = [0.2, -0.3, 0.6]
        for x in ([0.5, -1.0], [-4.0, 0.25, 2.0, -0.5])
            slopes = [v > 0 ? sum(w) * v * sqrt(v) : -1.0 for v in x]
            linear_case(ast, (; w, x, y = cos.(eachindex(x))), slopes, -0.2)
        end
    end

    @testset "first stops before the generator reads index zero" begin
        ast = quote
            z[1:n] .~ Normal.(0, 1)
            m = first(z[n - i] for i in 1:n)
            y ~ Normal(m, 1)
        end
        data = (; n = 3, y = 0.6)
        plan = lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__)
        u = [0.2, -0.5, 0.3]
        r = data.y - u[2]
        immediate(plan, data, u, score(u, [r]), [0.0, r, 0.0] - u)
    end

    @testset "filtered and nested generators at changing extents" begin
        # A direct emitter can spell a comprehension as Base.collect.
        filtered = Expr(:call, GlobalRef(Base, :collect),
            :((z[i] for i in 1:n if i > cutoff)))
        ast = quote
            z[1:n] .~ Normal.(0, 1)
            selected = sum($filtered)
            triangular = sum([z[i] * z[j] for i in 1:n for j in 1:i])
            y ~ Normal(selected + triangular, 1)
        end
        plan = lower_rkppl(ast, Set([:n, :cutoff, :y]); conditioned = (:y,), mod = @__MODULE__)
        programs = map(((3, 1), (7, 7))) do (n, cutoff)
            y = 0.5
            u = sin.(1:n) ./ 3
            # Twice the triangular sum equals the full square plus the diagonal.
            r = y - sum(u[cutoff+1:end]) - (sum(u)^2 + sum(abs2, u)) / 2
            gradient = -u .+ r .* (sum(u) .+ u .+ (1:n .> cutoff))
            immediate(plan, (; n, cutoff, y), u, score(u, [r]), gradient).program
        end
        @test allequal(programs)
    end
end
end
