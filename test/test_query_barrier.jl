using DifferentiationInterface
using Enzyme
using ReactiveKernels
using ReactiveKernelsPPL
using Test

# Compare warmed public calls with their underlying kernels and operators
# from the same caller, including models with their own buffer allocations.
const _BARRIER_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# A scalar binomial rate: its gradient allocates nothing.
_barrier_rate = @rkppl begin
    theta ~ Uniform(0, 1)
    k ~ Binomial(n, theta)
end

# A hierarchical normal with per-group latents: its kernel allocates its
# pointwise buffer.
_barrier_groups = @rkppl begin
    mu ~ Normal(0, 5)
    tau ~ HalfCauchy(5)
    @plate for j in eachindex(y)
        theta[j] ~ Normal(mu, tau)
        y[j] ~ Normal(theta[j], sigma[j])
    end
end

_barrier_cases() = (
    (_barrier_rate(; n = 12) | (; k = 5), nothing),
    (_barrier_groups(; sigma = [1.5, 0.8, 2.0, 1.1, 0.9]) |
        (; y = [0.4, -1.2, 2.3, 0.1, 0.7]), :y),
)

# Call twice, then measure a third call. The vararg helpers specialize on their
# argument count, so the measurement holds no dynamic dispatch of their own.
_measure(f::F) where {F} = (f(); f(); @allocated f())
_direct_density(kernel, args::Vararg{Any,N}) where {N} = _measure(() -> kernel(args...))
_direct_gradient(ad, g, args::Vararg{Any,N}) where {N} =
    _measure(() -> ad_value_and_gradient!(ad, g, args...))
_query_density(q, args::Vararg{Any,N}) where {N} = _measure(() -> q(args...))
_public_sampler_density(q, u) = q(u)
_public_cell_density(q, u, cell) = q(u, cell)
_query_gradient(q, g, u) = _measure(() -> sampler_value_and_gradient!(q, g, u))
_cell_gradient(s, g, u, cell) = _measure(() -> cell_value_and_gradient!(s, g, u, cell))
_query_ad_gradient(q, g, u) = _measure(() -> ad_value_and_gradient!(q, g, u))
_factor_gradient(op, g, args::Vararg{Any,N}) where {N} =
    _measure(() -> ad_value_and_gradient!(op, g, args...))

# A cell whose observation reads one gathered sum: one factor term per row.
_barrier_factor = @rkppl begin
    z[1:n] .~ Normal.(0, 1)
    @plate for i in eachindex(y)
        y[i] ~ Normal(sum(exp.(z[rows[i]])), 1)
    end
end

function _exercise_direct_queries()
    for (plan, observation) in _barrier_cases()
        built = build_kernel(plan)
        n = built.layout.total
        u = [0.1 * sin(k) for k in 1:n]
        q = prepare_sampler(built, plan, u; backend = _BARRIER_BACKEND, warm = true)
        g = zeros(n)

        value, returned = sampler_value_and_gradient!(q, g, u)
        @test returned === g
        expected = ad_value_and_gradient!(q.ad, zeros(n), u)
        @test (value, g) == expected
        @test q(u) == value
        @test (@inferred _public_sampler_density(q, u)) == value
        @test q(Float32.(u)) == q(Vector{Float64}(Float32.(u)))

        @test _query_density(q, u) <= _direct_density(q.kernel, u) + 16
        @test _query_gradient(q, g, u) == _direct_gradient(q.ad, g, u)

        qa = prepare_query_ad(prepare_ad, built, plan, :sampler, _BARRIER_BACKEND, u)
        query = ad_value_and_gradient!(qa, zeros(n), u)
        @test query == ad_value_and_gradient!(qa.prepared, zeros(n), u)
        # The sampler can reverse a plate in vector order. Its sum of the
        # group contributions to the mean can round differently from the query.
        @test first(query) == first(expected)
        @test all(isapprox.(last(query), last(expected); rtol = 1e-14))
        @test _query_ad_gradient(qa, g, u) <=
              _direct_gradient(qa.prepared, g, u) + 32

        observation === nothing && continue
        cq = prepare_cell_query(built, plan, observation)
        cs = prepare_cell_sampler(built, plan, observation, u; backend = _BARRIER_BACKEND)
        for cell in (1, 3)
            cell_value, cell_g = cell_value_and_gradient!(cs, zeros(n), u, cell)
            @test cq(u, cell) == cell_value
            @test (@inferred _public_cell_density(cq, u, cell)) == cell_value
            @test (cell_value, cell_g) ==
                  ad_value_and_gradient!(cs.ad, zeros(n), u, cell)
        end
        @test _query_density(cq, u, 2) <=
              _direct_density(cq.kernel, u, 2) + 16
        @test _cell_gradient(cs, g, u, 2) == _direct_gradient(cs.ad, g, u, 2)
    end
end

@testset "build, prepare and call queries in one function" begin
    _exercise_direct_queries()
end

# A separate method definition advances the world without changing this
# model. Record both sides of the operator interface to catch a latest-world
# entry even when it makes no difference to the numerical answer.
struct _WorldProbe
    prepared_in::UInt
end
_probe_operator(kernel, backend, u; active) = _WorldProbe(ReactiveKernelsPPL._caller_world())
ReactiveKernels.ad_gradient(op::_WorldProbe, u) = ReactiveKernelsPPL._caller_world()

function _probe_query_world(plan)
    caller = ReactiveKernelsPPL._caller_world()
    Core.eval(Module(gensym(:Probe)), :(unrelated() = 0))
    @test caller < Base.get_world_counter()
    built = build_kernel(plan)
    u = zeros(built.layout.total)
    q = prepare_query_ad(_probe_operator, built, plan, :sampler, _BARRIER_BACKEND, u)
    @test q.prepared.prepared_in == caller
    @test ad_gradient(q, u) == caller
end

@testset "operator preparation and calls stay in the caller's world" begin
    _probe_query_world(_barrier_rate(; n = 12) | (; k = 5))
end

@testset "cell factor queries and operators allocate nothing of their own" begin
    rows = [[1, 3], [2], [3, 4, 1]]
    plan = _barrier_factor(; n = 4, rows) | (; y = [0.3, -0.2, 1.1])
    built = build_kernel(plan)
    n = built.layout.total
    u = [0.1 * sin(k) for k in 1:n]
    f = prepare_cell_factors(built, plan, :y; locality = :error)
    @test length(cell_reductions(f)) == 1
    term = prepare_cell_factor_query(f, 1)
    outer = prepare_cell_factor_query(f, :outer)
    cell = 3
    sums = [sum(term(u, cell, t) for t in eachindex(rows[cell]))]
    @test outer(u, sums, cell) ≈ -(log(2pi)) / 2 - (1.1 - sum(exp.(u[rows[cell]])))^2 / 2
    @test _query_density(term, u, cell, 2) <=
          _direct_density(term.residual, u, cell, 2) + 16
    @test _query_density(outer, u, sums, cell) <=
          _direct_density(outer.residual, u, sums, cell) + 16

    term_reads = partition_footprint_kernel(term.kernel)(u, cell, 2).unconstrained
    op = prepare_cell_factor_ad(prepare_ad, f, 1, u, term_reads, _BARRIER_BACKEND)
    g = zeros(length(term_reads))
    active = u[term_reads]
    value, gradient = ad_value_and_gradient!(op, g, u, active, term_reads, cell, 2)
    @test value ≈ exp(u[rows[cell][2]])
    @test gradient ≈ [exp(u[rows[cell][2]])]
    @test _factor_gradient(op, g, u, active, term_reads, cell, 2) <=
          _direct_gradient(op.prepared, g, u, active, op.slots, cell, 2) + 32

    outer_reads = partition_footprint_kernel(outer.kernel)(u, sums, cell).unconstrained
    outer_op = prepare_cell_factor_ad(prepare_ad, f, :outer, u, outer_reads, _BARRIER_BACKEND)
    outer_g = (zeros(1), zeros(length(outer_reads)))
    outer_active = u[outer_reads]
    # Also exercise a tuple of destinations for sums and coordinates.
    @test _factor_gradient(outer_op, outer_g, u, sums, outer_active, outer_reads, cell) <=
          _direct_gradient(outer_op.prepared, outer_g, u, sums, outer_active,
                           outer_op.slots, cell) + 64
end
