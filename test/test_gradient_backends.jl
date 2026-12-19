module GradientBackendTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Enzyme
using DifferentiationInterface: DifferentiationInterface, AutoEnzyme, SecondOrder
const DI = DifferentiationInterface
const PPL = ReactiveKernelsPPL

# A generated program computes in `Float64`, so a gradient preparation refuses
# a backend that calls it with numbers of its own. Two stand-ins call a
# function the two ways a backend can: `OwnNumbers` with another number type,
# as a dual-number or operator-overloading backend does, and `PlainNumbers`
# with the `Float64` point, as finite differences do.
struct OwnNumbers <: DI.AbstractADType end
struct PlainNumbers <: DI.AbstractADType end
struct NotLoaded <: DI.AbstractADType end
DI.gradient(f::F, ::OwnNumbers, x::AbstractVector) where {F} = f(BigFloat.(x))
DI.gradient(f::F, ::PlainNumbers, x::AbstractVector) where {F} = (f(x); zero(x))
DI.gradient(f::F, ::NotLoaded, x::AbstractVector) where {F} = error("load the backend")

const REVERSE = AutoEnzyme(; mode = Enzyme.Reverse)
const FORWARD = AutoEnzyme(; mode = Enzyme.Forward)

const MODEL = @rkppl begin
    s ~ Exponential(1.0)
    a[levels(g)] .~ Normal.(0, 1)
    y .~ Normal.(a[g], s)
end
const PLAN = MODEL(; g = [1, 1, 2]) | (; y = [0.4, -1.1, 0.7])
const BUILT = build_kernel(PLAN)
const U = unconstrain(BUILT.layout, (; s = 1.25, a = [0.3, -0.2]))
const COUNTS = @rkppl begin
    p ~ Beta(2, 3)
    c ~ Binomial(12, p)
    r ~ Binomial(c, 0.5)
end
const PLATE = @rkppl begin
    a ~ Normal(0, 1)
    z[levels(g)] .~ Normal.(0, 1)
    @plate for i in eachindex(g)
        offset[i] = a + z[g[i]]
    end
    y ~ Normal(a + sum(z), 1.0)
end

# Every public function that prepares a gradient from a backend, as
# `name => backend -> preparation`.
function preparations()
    position(name) = findfirst(==(name), coordinate_names(BUILT.layout))
    own = sort([position(Symbol("a.1")), position(:s)])
    prior = select_factors(density_factors(BUILT, PLAN); kind = :prior)
    factors = prepare_cell_factors(BUILT, PLAN, :y;
        partitioned = (:a => [1, 2],), u0 = U, locality = :error)
    local_ad = prepare_cell_factor_ad(prepare_ad, factors, :outer, U,
        [position(Symbol("a.1"))], REVERSE)
    counts = COUNTS() | (; r = 3)
    plate = PLATE(; g = [1, 2, 1]) | (; y = 0.5)
    return [
        :prepare_sampler => b -> prepare_sampler(BUILT, PLAN, U; backend = b),
        :prepare_sampler => b -> prepare_sampler(PLAN, U; backend = b, warm = true),
        :prepare_sampler => b -> prepare_sampler(BUILT, PLAN, U; backend = b, nonallocating = true),
        :prepare_query_ad => b -> prepare_query_ad(prepare_ad, BUILT, PLAN, :likelihood, b, U),
        :prepare_query_ad => b -> prepare_query_ad(prepare_ad, BUILT, PLAN, prior, b, U),
        :prepare_query_ad => b -> prepare_query_ad(prepare_ad, BUILT, PLAN, [prior], b, U),
        :prepare_query_ad => b -> prepare_query_ad(prepare_ad_pullback, build_kernel(plate), plate,
            indexed_value(:offset), b, 1.0, zeros(3), 1; base = zeros(3), coordinates = 1:3),
        :prepare_cell_sampler => b -> prepare_cell_sampler(BUILT, PLAN, :y, U; backend = b),
        :prepare_compact_cell_sampler => b -> prepare_compact_cell_sampler(BUILT, PLAN, :y,
            U, own; backend = b),
        :prepare_compact_cell_ad => b -> prepare_compact_cell_ad(prepare_ad, BUILT, PLAN, :y,
            U, own, b),
        :prepare_partition_sampler => b -> prepare_partition_sampler(BUILT, PLAN, :y, U;
            by = :g, backend = b),
        :prepare_cell_factor_ad => b -> prepare_cell_factor_ad(prepare_ad, factors, :outer, U,
            [position(Symbol("a.1"))], b),
        :prepare_cell_pullback => b -> prepare_cell_pullback(factors, b, U),
        :prepare_cell_accumulator => b -> prepare_cell_accumulator(local_ad, b, U),
        :prepare_gibbs => b -> prepare_gibbs(build_kernel(counts), counts, [0.2];
            discrete = (; c = 4), backend = b),
    ]
end

refusal(prepare, backend) = try
    prepare(backend)
    nothing
catch err
    err
end

@testset "a backend with numbers of its own is refused at preparation" begin
    @testset "$name ($i)" for (i, (name, prepare)) in enumerate(preparations())
        err = refusal(prepare, OwnNumbers())
        @test err isa ArgumentError
        message = err isa ArgumentError ? err.msg : ""
        @test startswith(message, "$name: ")
        @test occursin("OwnNumbers()", message)
        @test occursin("BigFloat", message)
        @test occursin("AutoEnzyme(; mode = Enzyme.Reverse)", message)
        # The same preparation takes the recommended backend.
        @test refusal(prepare, REVERSE) === nothing
    end
end

@testset "either part of a second-order backend is checked" begin
    hvp(b) = prepare_query_ad(prepare_ad_hvp, BUILT, PLAN, :sampler, b, (one.(U),), U)
    @test refusal(hvp, SecondOrder(OwnNumbers(), REVERSE)) isa ArgumentError
    @test refusal(hvp, SecondOrder(REVERSE, OwnNumbers())) isa ArgumentError
    @test refusal(hvp, SecondOrder(REVERSE, FORWARD)) === nothing
end

@testset "a backend that calls with Float64 is not refused" begin
    @test PPL._check_gradient_backend(:prepare_sampler, PlainNumbers()) === nothing
    # An error of the backend's own is left to the preparation itself.
    @test PPL._check_gradient_backend(:prepare_sampler, NotLoaded()) === nothing
    # No backend at all is for each preparation to judge.
    @test PPL._check_gradient_backend(:prepare_sampler, nothing) === nothing
end

@testset "forward mode checks the reverse gradient" begin
    value, gradient = sampler_value_and_gradient!(
        prepare_sampler(BUILT, PLAN, U; backend = REVERSE), similar(U), U)
    forward = sampler_value_and_gradient!(
        prepare_sampler(BUILT, PLAN, U; backend = FORWARD), similar(U), U)
    @test forward[1] ≈ value
    @test forward[2] ≈ gradient
    density = prepare_query(BUILT, PLAN, :sampler)
    h = 1e-5
    differences = map(eachindex(U)) do i
        e = [j == i ? h : 0.0 for j in eachindex(U)]
        (Base.invokelatest(density, U + e) - Base.invokelatest(density, U - e)) / 2h
    end
    @test gradient ≈ differences rtol = 1e-6
end
end
