isdefined(@__MODULE__, :SMCSelectiveFixture) || include("selective_fixture.jl")
module SMCSelectiveFactorTests
using ..SMCSelectiveFixture
using ReactiveKernels, ReactiveKernelsPPL, Random, LinearAlgebra, Test
const F = SMCSelectiveFixture

# In these growing arrays the retained coordinates keep their relative order.
# With no active old coordinates the carry integrates to one, so the window is
# the full density divided by the old one, including both transform Jacobians.
function check_fresh_window(oldbuild, next, target, oldpoint, fresh, points)
    descriptor = smc_window_coordinates(target)
    @test descriptor.current_indices == fresh
    @test isempty(descriptor.active_old)
    point = zeros(next.built.layout.total)
    retained = setdiff(eachindex(point), fresh)
    point[retained] = oldpoint
    oldq = prepare_sampler(oldbuild.built, oldbuild.plan, oldpoint; backend=F.BACKEND)
    full = prepare_sampler(next.built, next.plan, point; backend=F.BACKEND)
    oldgradient = zero(oldpoint)
    oldvalue = first(sampler_value_and_gradient!(oldq, oldgradient, oldpoint))
    for u in points
        point[fresh] = u
        fullgradient, gradient = zero(point), zero(u)
        fullvalue = first(sampler_value_and_gradient!(full, fullgradient, point))
        @test fullgradient[retained] ≈ oldgradient atol=1e-10
        @test F.EXT._density(target, u) ≈ fullvalue - oldvalue atol=1e-11
        @test F.EXT._gradient(target, gradient, u) ≈ fullvalue - oldvalue atol=1e-11
        @test gradient ≈ fullgradient[fresh] atol=1e-10
    end
    return oldvalue, oldgradient
end

@testset "An old factor reading a fresh parent remains replaced by the carry" begin
    source = quote
        a[1:nb] .~ Normal.(0, 1)
        z ~ Normal(sum(a), 2)
        y .~ Normal.(z, 1)
    end
    # Observing z gives it a fitted coordinate. With no new observations,
    # its prior is the only old factor that would read the new a[2].
    oldbuild = F.build(1, [1], [1.4]; source)
    old = F.calibration(oldbuild, SMCReference([0.3, -0.7], [0.4, 0.6]))
    next = F.build(2, Int[], Float64[]; source)
    target = F.window(next, old)
    names = coordinate_names(next.built.layout)
    @test :z in names
    descriptor = smc_window_coordinates(target)
    @test isempty(descriptor.active_old)
    @test descriptor.fresh_slots == [1]
    @test names[only(descriptor.current_indices)] == Symbol("a.2")
    for x in (-0.4, 0.0, 1.2)
        gradient = zeros(1)
        expected = F.normal(x, 0, 1)
        @test F.EXT._density(target, [x]) ≈ expected atol=1e-12
        @test F.EXT._gradient(target, gradient, [x]) ≈ expected atol=1e-12
        @test gradient ≈ [-x] atol=1e-10
    end
end

@testset "Fresh coupled priors agree with full-model values and native Reverse" begin
    for orientation in (:rows, :cols)
        lhs = orientation === :rows ? :(eachrow(z[1:nb, 1:3])) :
            :(eachcol(z[1:3, 1:nb]))
        observed = orientation === :rows ? :(z[block, 1]) : :(z[1, block])
        source = quote
            $lhs .~ Dirichlet([1.5, 2.0, 3.0])
            y .~ Normal.($observed, 1)
        end
        oldbuild = F.build(2, Int[], Float64[]; source)
        oldpoint = [0.1, -0.2, 0.3, -0.4]
        old = F.calibration(oldbuild, SMCReference(oldpoint, ones(4)))
        next = F.build(3, Int[], Float64[]; source)
        target = F.window(next, old)
        fresh = orientation === :rows ? [3, 6] : [5, 6]
        check_fresh_window(oldbuild, next, target, oldpoint, fresh,
            ([0.2, -0.1], [-0.7, 0.4]))
        # One coupled simplex event cannot be split into old and fresh factors.
        @test_throws ArgumentError ReactiveKernelsPPL._smc_fresh_window_terms(
            next.built, next.plan, fresh[1:1], zeros(6))
        # The current whole-array slice transform has no observation row
        # lowering. Refuse this shape rather than materializing old coordinates.
        @test_throws ReactiveKernels.PartitionLocalityError F.window(
            F.build(3, [3], [0.4]; source), old)
    end
end

@testset "Fresh flat coordinates enter even without prior read support" begin
    source = quote
        z[1:nb] .~ Flat()
        y .~ Normal.(z[block], 1)
    end
    old = F.calibration(F.build(1, Int[], Float64[]; source),
        SMCReference([0.3], [0.4]))
    target = F.window(F.build(2, [2], [1.4]; source), old)
    descriptor = smc_window_coordinates(target)
    @test descriptor.current_indices == [2]
    @test descriptor.fresh_slots == [1]
    gradient = zeros(1)
    @test F.EXT._gradient(target, gradient, [0.2]) ≈ F.normal(1.4, 0.2, 1)
    @test gradient ≈ [1.2]
end

@testset "Derived densities cannot silently disappear at a fresh boundary" begin
    derived(expression) = quote
        z[1:nb] .~ Normal.(0, 1)
        value = $expression
        value ~ Normal(0.3, 1.7)
        y .~ Normal.(z[block], 1)
    end
    # The extra density owns no coordinate. There is no automatic assignment
    # of it to q_old versus p(fresh | active), so fail instead of omitting it.
    for expression in (:(sum(z)^2), :(z[nb]^2))
        source = derived(expression)
        old = F.calibration(F.build(1, Int[], Float64[]; source),
            SMCReference([0.3], [0.4]))
        @test_throws ArgumentError F.window(F.build(2, [2], [1.4]; source), old)
        old_only = F.window(F.build(1, [1], [1.4]; source), old)
        @test F.EXT._density(old_only, [0.2]) ≈
            F.normal(0.2, 0.3, 0.4) + F.normal(1.4, 0.2, 1)
    end
    # A read confined to z[1] belongs to the carry, even inside a power.
    for (expression, power) in ((:(z[1]), 1), (:(z[1]^2), 2))
        source = derived(expression)
        oldbuild = F.build(1, Int[], Float64[]; source)
        x = -0.4
        oldpoint = [x]
        old = F.calibration(oldbuild, SMCReference(oldpoint, [0.4]))
        next = F.build(2, [2], [1.4]; source)
        target = F.window(next, old)
        value, gradient = check_fresh_window(oldbuild, next, target, oldpoint, [2],
            ([0.2], [-0.7]))
        # Check the retained term itself, which cancels in the density ratio.
        @test value ≈ F.normal(x, 0, 1) + F.normal(x^power, 0.3, 1.7)
        @test only(gradient) ≈ -x - (x^power - 0.3) * power * x^(power - 1) / 1.7^2
        @test F.EXT._density(target, [0.2]) ≈
            F.normal(0.2, 0, 1) + F.normal(1.4, 0.2, 1)
    end
end

@testset "Fresh native work stays local as inactive history grows" begin
    source = quote
        m ~ Normal(0, 4)
        z[1:nb] .~ Normal.(m, 2)
        y .~ Normal.(z[block], 1)
    end
    nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init=0) : 1
    emitted, reads, allocated = Int[], Int[], Int[]
    for n in (101, 10_001)
        old = F.calibration(F.build(n, Int[], Float64[]; source),
            SMCReference(zeros(n+1), ones(n+1)))
        target = F.window(F.build(n+1, [n+1], [0.5]; source), old)
        @test smc_window_coordinates(target).current_indices == [1, n+2]
        point, gradient = [0.2, -0.1], zeros(2)
        F.EXT._gradient(target, gradient, point)
        push!(allocated, @allocated F.EXT._gradient(target, gradient, point))
        push!(emitted, nodes(code_expr(target.query.kernel)))
        footprint = Base.invokelatest(partition_footprint, target.query.kernel, point)
        support = footprint._ppl_smc_active
        support = support === :whole ? collect(eachindex(point)) : support
        @test support == [1, 2]
        push!(reads, length(support))
    end
    @test emitted[1] == emitted[2]
    @test reads[1] == reads[2]
    @test allocated[2] - allocated[1] < 16_384
    @info "Fresh selective work" emitted reads allocated
end

@testset "Repeated selective boundaries retain a flat bounded Gaussian" begin
    scale = (; diagonal=[1.1, 0.7, 0.9], indices=[[1, 2]],
        reflections=[[cos(pi/8), sin(pi/8)]])
    old = F.calibration(F.build(3, Int[], Float64[]), SMCReference(zeros(3), scale))
    earlybytes = 0
    for window in 1:12
        target = F.window(F.build(3, [mod1(window, 3)], [0.2]), old;
            binding_id="boundary-$window")
        old = carry_smc(target, SMCReference([0.1window], [0.5]);
            calibration_id="flat", maxrank=3)
        @test length(old.reference.location) == 3
        @test length(old.reference.scale.values) <= 3
        @test propertynames(old.frame) == (:model_id, :layout, :coordinates)
        window == 3 && (earlybytes = Base.summarysize(old))
    end
    @test Base.summarysize(old) <= earlybytes + 256
end
end
