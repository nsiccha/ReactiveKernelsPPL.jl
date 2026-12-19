using Test, ReactiveKernels, ReactiveKernelsPPL, DifferentiationInterface
import Enzyme

module DataDefinitionCutModels
using ReactiveKernels
using Statistics: mean

center_of(X) = mean(X)
row_totals(X) = vec(sum(X; dims = 2))

const LEVEL_CALLS = Ref(0)
const OTHER_CALLS = Ref(0)
offset(s) = s >= 0 ? s : fill(-s, 3)
struct UnreadableVector <: AbstractVector{Float64}
    n::Int
end
Base.size(v::UnreadableVector) = (v.n,)
Base.getindex(::UnreadableVector, ::Int) = error("inactive input was read")
function level_set(g)
    LEVEL_CALLS[] += 1
    return sort(unique(g))
end
function other_column(x)
    OTHER_CALLS[] += 1
    return 2 .* x
end
@kernel guarded_energy(raw, enabled) = begin
    energy = if enabled
        sum(raw .* raw)
    else
        0.0
    end
    return energy
end
end

const _DGC = DataDefinitionCutModels
_dgc_call(f, args...) = Base.invokelatest(f, args...)
_dgc_nodes(x) = x isa Expr ? 1 + sum(_dgc_nodes, x.args; init = 0) : 1

@testset "data definitions: a broadcast operand reads a named matrix" begin
    data = (; a = [1., 3.], b = [2., 4.], x = [0., 1.], y = [1., 2.])
    for (call, expected) in ((:(center_of(X)), 2.5), (:(row_totals(X)), [3., 7.]))
        # This call is the only use of X. Its result can be a scalar or
        # one value per observation, but it always reads the whole matrix.
        src = quote
            X = hcat(a, b)
            center = $call
            beta ~ Normal(0, 1)
            mu = center .+ beta .* x
            y .~ Normal.(mu, 1)
        end
        plan = lower_rkppl(src, data; mod = _DGC, conditioned = (:y,))
        bound = bind_data(plan, data)
        @test bound.columns[:X] == hcat(data.a, data.b)
        @test bound.columns[:center] == expected
        u = [0.25]
        built = build_kernel(bound)
        mu = expected .+ only(u) .* data.x
        @test _dgc_call(prepare_query(built, bound, (:mu,)), u) ≈ mu
        density = prepare_query(built, bound, :sampler)
        ad = prepare_ad(density, AutoEnzyme(; mode = Enzyme.Reverse), u;
            active = :unconstrained)
        value, gradient = _dgc_call(ad_value_and_gradient!, ad, similar(u), u)
        residual = data.y .- mu
        @test value ≈ -((1 + length(data.y)) * log(2pi) + only(u)^2 + sum(abs2, residual)) / 2
        @test only(gradient) ≈ sum(residual .* data.x) - only(u)
    end
end

@testset "data definitions: minimal cuts of the built model" begin
    src = quote
        groups = vcat(g, h)
        group_levels = level_set(groups)
        other = other_column(x)
        z[1:length(group_levels)] .~ Normal.(0, 1)
        a ~ Normal(0, 1)
        y .~ Normal.(a .* other, 1)
    end
    data = (; g = [3, 1, 3], h = [2, 1], x = [0.5, 1.0], y = [0.1, 0.3])
    saved = deepcopy(data)
    bound = bind_data(lower_rkppl(src, data; mod = _DGC, conditioned = (:y,)), data)
    built = build_kernel(bound)
    before = (_DGC.LEVEL_CALLS[], _DGC.OTHER_CALLS[])
    joined = prepare(built.spec; have = (:g, :h), want = :groups)
    levels = prepare(built.spec; have = (:g, :h), want = :group_levels)
    from_joined = prepare(built.spec; have = (:groups,), want = :group_levels)
    @test (_DGC.LEVEL_CALLS[], _DGC.OTHER_CALLS[]) == before
    @test _dgc_call(joined, data.g, data.h) == vcat(data.g, data.h)
    @test (_DGC.LEVEL_CALLS[], _DGC.OTHER_CALLS[]) == before
    @test _dgc_call(levels, data.g, data.h) == bound.columns[:group_levels]
    @test _DGC.LEVEL_CALLS[] == before[1] + 1
    @test _DGC.OTHER_CALLS[] == before[2]
    @test _dgc_call(from_joined, [8, 2, 8]) == [2, 8]

    # The workaround's separately authored graph computes exactly the same
    # values; the model cut needs neither its unrelated columns nor its point.
    @kernel standalone(g, h) = begin
        groups = vcat(g, h)
        group_levels = DataDefinitionCutModels.level_set(groups)
        return group_levels
    end
    control = prepare(standalone)
    for (g, h) in ((Int[], Int[]), ([4], Int[]), (collect(1:97), [2, 2, 99]))
        copies = (copy(g), copy(h))
        @test _dgc_call(levels, g, h) == _dgc_call(control, g, h)
        @test (g, h) == copies
    end
    @test isequal(data, saved)

    # Existing bindings supply the already evaluated values at those nodes.
    # Keeping producers must not cause another call during preparation or use.
    before = (_DGC.LEVEL_CALLS[], _DGC.OTHER_CALLS[])
    query = prepare_query(built, bound, :sampler)
    u = zeros(built.layout.total)
    @test isfinite(_dgc_call(query, u))
    @test (_DGC.LEVEL_CALLS[], _DGC.OTHER_CALLS[]) == before

    # Partial evaluation can stop at an intermediate without its raw inputs.
    frozen = prepare(built.spec; have = (:groups,), want = :group_levels,
        bound = (; groups = [7, 2, 7]))
    calls = _DGC.LEVEL_CALLS[]
    @test _dgc_call(frozen) == [2, 7]
    @test _dgc_call(frozen) == [2, 7]
    @test _DGC.LEVEL_CALLS[] == calls
end

@testset "data definitions: ragged inputs remain runtime arrays" begin
    src = quote
        totals = sum.(rows)
        width = 1 + sum(totals)
        a ~ Normal(0, 1)
        y .~ Normal.(a, width)
    end
    counts = Int[]
    for rows in (Vector{Float64}[], [Float64[], [0.2]],
            [collect(1.0:n) ./ 20 for n in 0:20])
        data = (; rows, y = [0.2])
        bound = bind_data(lower_rkppl(src, data; conditioned = (:y,)), data)
        built = build_kernel(bound)
        q = prepare(built.spec; have = (:rows,), want = :totals)
        saved = deepcopy(rows)
        @test _dgc_call(q, rows) == sum.(rows)
        @test rows == saved
        @test _dgc_call(q, [[2.0], Float64[], [1.0, 3.0]]) == [2.0, 0.0, 4.0]
        push!(counts, _dgc_nodes(code_expr(q)))
    end
    @test allequal(counts)
end

@testset "data definitions: a nested graph retains branches and ordinary reverse" begin
    src = quote
        energy = guarded_energy(raw, enabled)
        width = 1 + energy
        a ~ Normal(0, 1)
        y .~ Normal.(a, width)
    end
    programs = Any[]
    counts = Int[]
    for n in (0, 3, 41)
        raw = collect(range(0.1, 0.9; length = n))
        data = (; raw, enabled = true, y = [0.2])
        bound = bind_data(lower_rkppl(src, data; mod = _DGC, conditioned = (:y,)), data)
        built = build_kernel(bound)
        q = prepare(built.spec; have = (:raw, :enabled), want = :energy)
        saved = copy(raw)
        @test _dgc_call(q, raw, true) ≈ sum(abs2, raw)
        @test _dgc_call(q, fill(NaN, n), false) == 0.0
        @test _dgc_call(q, _DGC.UnreadableVector(max(n, 1)), false) == 0.0
        @test raw == saved
        push!(programs, built.program)
        push!(counts, _dgc_nodes(code_expr(q)))
        for enabled in (true, false)
            ad = prepare_ad(q, AutoEnzyme(; mode = Enzyme.Reverse), raw, enabled;
                active = :raw)
            value, grad = _dgc_call(ad_value_and_gradient!, ad, similar(raw), raw, enabled)
            @test value ≈ (enabled ? sum(abs2, raw) : 0.0)
            @test grad ≈ (enabled ? 2 .* raw : zeros(n))
        end
        frozen = prepare(built.spec; have = (:raw, :enabled), want = :energy,
            bound = (; raw, enabled = true))
        @test _dgc_call(frozen) ≈ sum(abs2, raw)
    end
    # Body size and the generated model stay independent of data length.
    @test allequal(counts)
    @test all(p -> ReactiveKernelsPPL._same_program(p, first(programs)), programs)
end

@testset "a computed broadcast operand read bare in a scalar plate cell" begin
    src = quote
        c = offset(scale)
        shifted = x .- c
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        mu = a .+ b .* shifted
        @plate for i in eachindex(mu)
            v[i] = mu[i] + c
        end
        y .~ Normal.(v, 1)
    end
    data = (; x = [2., 3., 4.], y = [1., 0., 2.], scale = 2.)
    plan = lower_rkppl(src, data; conditioned = (:y,), mod = _DGC)
    fit = bind_data(plan, data)
    state = frozen_values(fit, :c)
    @test state.values == (; c = 2.)
    # Same input type, same axes as mu. Silently zipping c with mu would
    # change the authored scalar addition into a different computation.
    @test_throws "index it (`c[i]`)" bind_data(plan, merge(data, (; scale = -2.)))

    counts = Int[]
    u = [0.2, -0.3]
    for (n, scale) in ((0, 1.0), (3, nothing), (37, 1.5))
        x, y = collect(1.0:n), sin.(1.0:n)
        bound = isnothing(scale) ? bind_data(fit, (; x, y); frozen = state) :
            bind_data(plan, (; x, y, scale))
        c = something(scale, data.scale)
        built = build_kernel(bound)
        pointwise = prepare_query(built, bound, :pointwise)
        push!(counts, _dgc_nodes(code_expr(pointwise)))
        r = [y[i] - (u[1] + u[2] * (x[i] - c) + c) for i in eachindex(x)]
        ll = @. -(log(2π) + r^2) / 2
        @test _dgc_call(pointwise, u).y ≈ ll
        sampler = prepare_sampler(built, bound, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        value, g = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ sum(ll) - log(2π) - sum(abs2, u) / 2
        @test g ≈ [sum(r), sum(r .* (x .- c))] .- u
    end
    @test allequal(counts)
end
