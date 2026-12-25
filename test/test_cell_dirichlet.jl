module CellDirichletTests

using Test, Distributions, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsJAX
using DifferentiationInterface: AutoEnzyme
import Enzyme
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")

@rkppl first_weight(n, a) = begin
    w ~ Dirichlet(fill(a, n))
    return w[1]
end
const LOCAL = @rkppl begin
    @plate for i in eachindex(n)
        part[i] ~ first_weight(n[i], a[i])
        y[i] ~ Normal(part[i], 1)
    end
end

# The keyed BRM backend returns a scalar, collects the cells and reads the
# result in observation order. The only draw in the plate is the simplex.
@rkppl total_weight(entry_n) = begin
    w ~ Dirichlet(fill(1.0, entry_n))
    result = sum(w)
    return result
end
const TOTALS = @rkppl begin
    @plate for i in eachindex(axis)
        member[i] ~ total_weight(n[i])
        value = member[i]
        cells[i] = value
    end
    a = cells[order]
    y .~ Normal.(a, 1.0)
end
const VECTOR = @rkppl begin
    @plate for i in eachindex(y)
        w[i] ~ Dirichlet(alpha[i])
        y[i] ~ Normal(w[i][1], 1)
    end
end

function reference(u, alpha, y)
    offset = 0
    prior = jac = likelihood = 0.0
    values = Vector{Float64}[]
    for (a, obs) in zip(alpha, y)
        width = length(a) - 1
        block = u[offset .+ (1:width)]
        p = simplex_constrain(block)
        push!(values, p)
        prior += logpdf(Dirichlet(a), p)
        jac += simplex_logjac(block)
        likelihood += logpdf(Normal(first(p), 1), obs)
        offset += width
    end
    return (; values, prior, jac, likelihood, total = prior + jac + likelihood)
end

function check(bound, alpha, y, scoped; gradient=false)
    built = build_kernel(bound)
    layout = built.layout
    site = scoped ? "part.w" : "w"
    @test coordinate_names(layout) == [Symbol(site, ".", i, ".", j)
        for i in eachindex(alpha) for j in 1:(length(alpha[i]) - 1)]
    @test layout.total == sum(a -> length(a) - 1, alpha; init=0)
    u = [0.4cos(i) for i in 1:layout.total]
    saved = copy(u)
    expected = reference(u, alpha, y)
    draw = constrain(layout, u)
    actual = scoped ? draw.part.w : draw.w
    @test length(actual) == length(alpha)
    @test all(isapprox.(actual, expected.values))
    @test unconstrain(layout, draw) ≈ u
    @test logjac(layout, u) ≈ expected.jac
    for (query, target) in ((:prior, expected.prior), (:log_jacobian, expected.jac),
            (:likelihood, expected.likelihood), (:sampler, expected.total))
        @test Base.invokelatest(prepare_query(built, bound, query), u) ≈ target atol=1e-11
    end
    if gradient
        sampler = prepare_sampler(built, bound, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))
        value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ expected.total
        @test grad ≈ rk_fd_gradient(v -> reference(v, alpha, y).total, u) atol=1e-6
    end
    @test u == saved
    return built
end

@testset "Bare local Dirichlet with observations outside the plate" begin
    for n in ([2, 2], [1, 1], [1, 7])
        bound = TOTALS(; axis=1:2, n, order=[2, 1]) | (; y=ones(2))
        built = build_kernel(bound)
        u = zeros(sum(n .- 1))
        @test built.layout.total == length(u)
        @test length.(constrain(built.layout, u).member.w) == n
        @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈ 2logpdf(Normal(), 0.0)
    end
end

nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init=0) : 1

@testset "An independent simplex in each call to a plate submodel" begin
    sources = String[]
    bodies = []
    counts = Tuple{Int,Int}[]
    for n in ([2, 2], [1, 1], [1, 7], [3, 1, 2], Int[], repeat([2, 11], 6))
        y = [0.3sin(i) for i in eachindex(n)]
        a = [0.7 + 0.2i for i in eachindex(n)]
        alpha = fill.(a, n)
        saved = deepcopy((; n, a, y))
        bound = LOCAL(; n, a) | (; y)
        built = check(bound, alpha, y, true; gradient=n == [3, 1, 2])
        @test saved == (; n, a, y)
        push!(counts, (nodes(kernel_expr(bound, built.layout)), nodes(code_expr(built.spec))))
        push!(bodies, [(e.kind, e.depth) for e in recipe_inventory(built.spec)
            if e.kind !== :ordinary])
        push!(sources, jax_source(built, bound).text)
    end
    @test !isempty(first(bodies))
    @test allequal(counts)
    @test allequal(bodies)
    @test allequal(sources)
    @test occursin("jax.vmap", first(sources))
    @test occursin("UNTRANSLATED = {}", first(sources))
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "draws.py"), first(sources))
            driver = joinpath(dir, "check.py")
            cp(joinpath(@__DIR__, "jax_cell_dirichlet.py"), driver)
            @test success(pipeline(`$RK_JAX_PYTHON $driver`; stdout, stderr))
        end
    else
        @test_skip false
    end
end

@testset "Whole concentration vectors and the symmetric constructor" begin
    alpha = [[2.3], [0.4, 1.1, 3.2], [1.0, 0.8]]
    y = [0.5, 0.2, 0.1]
    bound = VECTOR(; alpha) | (; y)
    built = check(bound, alpha, y, false; gradient=true)
    if rk_jax_available()
        src = jax_source(built, bound)
        u = [0.4cos(i) for i in 1:built.layout.total]
        args = (u, jax_raw_data(bound, src)...)
        got = rk_jax_evaluate(src, :log_density, args; grad=:joint, prepare=:arguments)
        target(v) = reference(v, alpha, y).total
        @test got.value ≈ target(u) atol=1e-10
        @test got.grad ≈ rk_fd_gradient(target, u) atol=1e-6
    end
    symmetric = @rkppl begin
        @plate for i in eachindex(n)
            w[i] ~ Dirichlet(n[i], a)
            y[i] ~ Normal(w[i][1], 1)
        end
    end
    n = [1, 2, 4]
    check(symmetric(; n, a=2) | (; y), fill.(2.0, n), y, false)
    # A simplex has at least one entry, hence a nonnegative coordinate count.
    for k in (0, -1, 1.5, true)
        @test_throws ContractValidationError LOCAL(; n=[k], a=[1.0]) | (; y=[0.0])
    end
    for a in (0.0, -1.0, NaN, Inf)
        invalid = LOCAL(; n=[2], a=[a]) | (; y=[0.0])
        prior = prepare_query(build_kernel(invalid), invalid, :prior)
        @test Base.invokelatest(prior, [0.0]) == -Inf
    end
end

@testset "A shared simplex can supply a live concentration" begin
    model = @rkppl begin
        shared ~ Dirichlet(alpha)
        @plate for i in eachindex(n)
            part[i] ~ Dirichlet(fill(shared[1], n[i]))
            y[i] ~ Normal(part[i][1], 1.0)
        end
    end
    bound = model(; alpha=[1.0, 2.0], n=[1, 3]) | (; y=[0.1, 0.2])
    built = build_kernel(bound)
    u = [0.1, 0.2, 0.3]
    native = prepare_query(built, bound, :sampler)
    src = jax_source(built, bound)
    @test built.layout.total == 3
    if rk_jax_available()
        args = (u, jax_raw_data(bound, src)...)
        got = rk_jax_evaluate(src, :log_density, args; grad=:joint, prepare=:arguments)
        @test got.value ≈ Base.invokelatest(native, u) atol=1e-10
        @test got.grad ≈ rk_fd_gradient(x -> Base.invokelatest(native, x), u) atol=1e-6
    end
end

end
