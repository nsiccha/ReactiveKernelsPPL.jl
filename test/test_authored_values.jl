# `authored_values(built, plan)`: one record per value the model's author
# wrote, with its shape, its structural read set over the unconstrained
# coordinates and whether the program proves it positive (todo
# `ReactiveKernelsPPL/todos/2026-12-11T20-33-58-099-09cvrd1`, for
# PreWarmupHMC's automatic centre candidates, decision `BatchedNUTS:
# initialization:package:snag.automatic-centre-a02a8e04/decisions/
# 2026-12-11T20-20-15-390-0cmrdw8`).
module AuthoredValuesTests
using Test, ReactiveKernelsPPL, ReactiveKernels

const AST = quote
    sigma ~ Exponential(1)
    mu ~ Normal(0, 1)
    tau ~ truncated(Normal(0, 1); lower = 0.5)
    r = exp(mu)
    d = mu - sigma
    z[1:3] .~ Normal.(0, 1)
    eff = mu .+ sigma .* z
    b = mu > 0 ? sigma : tau
    c = mu > 0 ? sigma : mu
    @plate for i in 1:3
        w[i] ~ Normal(mu, sigma)
    end
    m = sum(w)
    zd = 0.0 * mu + sigma
    p = sqrt(sigma) / (1 + tau) .+ exp.(z) .* 2
    ys = s * sigma
    y .~ Normal.(eff, sigma)
    # This observation reads `tau` and, through `m`, `w`, so every sampled
    # site is a parameter.
    seen ~ Normal(m, tau)
end
const DATA = (; y = [0.1, 0.4, -0.3], s = 0.5, seen = 0.5)

bound_model() = bind_data(lower_rkppl(AST, DATA; conditioned = (:y, :seen), mod = @__MODULE__), DATA)

@testset "authored_values lists the authored values" begin
    bound = bound_model()
    built = build_kernel(bound)
    records = authored_values(built, bound)
    # Authoring order; data (`s`) and the observed `y` and `seen` are not values.
    @test [r.name for r in records] ==
        [:sigma, :mu, :tau, :r, :d, :z, :eff, :b, :c, :w, :m, :zd, :p, :ys]
    byname = Dict(r.name => r for r in records)
    for n in (:sigma, :mu, :tau, :r, :d, :b, :c, :m, :zd, :ys)
        @test byname[n].shape == ()
    end
    for n in (:z, :eff, :w, :p)
        @test byname[n].shape == (3,)
    end
    # Reads, by position of each sampled site in the layout.
    at(n) = (e = only(filter(e -> e.name === n, built.layout.entries)); collect(e.offset:e.offset + e.size - 1))
    S, M, T, W, Z = at(:sigma), at(:mu), at(:tau), at(:w), at(:z)
    @test byname[:sigma].reads == S
    @test byname[:r].reads == M
    @test byname[:d].reads == sort(vcat(S, M))
    @test byname[:eff].reads == sort(vcat(S, M, Z))
    # A branch reads both arms.
    @test byname[:b].reads == sort(vcat(S, M, T))
    # A latent cell's value.
    @test byname[:m].reads == W
    # A read whose derivative vanishes at every point.
    @test byname[:zd].reads == sort(vcat(S, M))
    @test byname[:ys].reads == S
    # Every listed name is the query's, and its reads the query's footprint.
    u0 = zeros(built.layout.total)
    for r in records
        q = prepare_query(built, bound, (r.name,))
        @test ReactiveKernels.partition_footprint(q, u0).unconstrained == r.reads
    end
    # Positivity the program proves: a positive support (`Exponential`, a
    # lower bound of 0.5), `exp`, a branch of positive arms, sums, products,
    # quotients and `sqrt` of positives, positive data times a positive value.
    positive = Set(r.name for r in records if r.positive)
    @test positive == Set([:sigma, :tau, :r, :b, :p, :ys])
    # Never claimed for a value that can reach zero or below: a real
    # parameter, a difference, a branch with a real arm, a sum over a real
    # latent, `0.0 * mu + sigma` (not proven: `0.0 * mu` is not positive).
    for n in (:mu, :d, :z, :eff, :c, :w, :m, :zd)
        @test !byname[n].positive
    end
    # Sound on any point: a proven-positive value is positive there.
    for k in 1:5
        u = [3.0 * sin(7k + i) for i in 1:built.layout.total]
        for r in records
            r.positive || continue
            v = prepare_query(built, bound, (r.name,))(u)
            @test all(>(0), v)
        end
    end
end

# A model module that binds its own function under a standard name: the
# proof does not take that function for the standard one.
module OwnExp
exp(x) = -1.0
end

@testset "positivity reads the model module's own bindings" begin
    p = ReactiveKernelsPPL._PositiveProof(Dict{Symbol,Any}(:r => :(exp(mu))), Set{Symbol}(),
        bound_model(), OwnExp, Dict{Symbol,Bool}(), Set{Symbol}())
    @test !ReactiveKernelsPPL._proven_positive(p, :r)
    p = ReactiveKernelsPPL._PositiveProof(Dict{Symbol,Any}(:r => :(exp(mu))), Set{Symbol}(),
        bound_model(), @__MODULE__, Dict{Symbol,Bool}(), Set{Symbol}())
    @test ReactiveKernelsPPL._proven_positive(p, :r)
    @test !ReactiveKernelsPPL._proven_positive(p, Expr(:call, GlobalRef(OwnExp, :exp), :mu))
end

@testset "positivity distinguishes matrix operations from broadcast" begin
    M = [0.0 -1.0; 1.0 0.0]
    A = [2.0 1.0; 1.0 2.0]
    @test minimum(exp(M)) < 0 < minimum(exp.(M))
    @test minimum(inv(A)) < 0 < minimum(inv.(A))
    data = (; M, A, y = [0.2, 0.4])
    ast = quote
        mu ~ Normal(0, 1)
        _offset = mu + 1
        y .~ Normal.(_offset, 1)
    end
    plan = bind_data(lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__), data)
    R = ReactiveKernelsPPL
    proof = R._PositiveProof(Dict{Symbol,Any}(), Set{Symbol}(), plan,
        @__MODULE__, Dict{Symbol,Bool}(), Set{Symbol}())
    for expr in (:(exp(M)), :(inv(A)), :(A ^ -1), :(sqrt(A)), :(A / A))
        @test !R._proven_positive(proof, expr)
    end
    for expr in (:(exp.(M)), :(inv.(A)), :(A .^ -1), :(sqrt.(A)), :(A ./ A))
        @test R._proven_positive(proof, expr)
    end
    records = authored_values(build_kernel(plan), plan)
    @test [r.name for r in records] == [:mu, :_offset]
end

@testset "a rebound model uses its current coordinate count" begin
    model = @rkppl begin
        z[1:n] .~ Normal.(0, 1)
        y .~ Normal.(z, 1)
    end
    small = model(; n = 2) | (; y = zeros(2))
    built = build_kernel(small)
    large = bind_data(small, (; n = 5, y = zeros(5)))
    for (plan, n) in ((small, 2), (large, 5))
        z = only(authored_values(built, plan))
        @test z.name === :z
        @test z.shape == (n,)
        @test z.reads == collect(1:n)
    end
end

@testset "authored_values accepts models and bindings like build_kernel" begin
    # The observation reads `s`, so `s` is a coordinate. A model that holds its
    # observation needs no further inputs, and its call returns the bound plan.
    observed = condition(@rkppl(begin
        s ~ Exponential(1)
        t = 2s
        seen ~ Normal(s, 1.0)
    end); seen = 0.5)
    built = build_kernel(observed)
    records = authored_values(built, observed)
    @test records == authored_values(built, observed())
    @test [r.name for r in records] == [:s, :t]

    # A law on a value the model defines is a likelihood term: it reads `z`,
    # so `z` is a coordinate of a binding that observes nothing.
    model = @rkppl begin
        z[1:n] .~ Normal.(0, 1)
        total = sum(z)
        total ~ Normal(0, 1)
    end
    built = build_kernel(model(; n = 2))
    for n in (2, 5)
        binding = model(; n)
        u0 = fill(0.25, n)
        records = authored_values(built, binding; u0, args = ())
        @test records == authored_values(built, bind_data(binding); u0)
        @test records == [(; name = :z, shape = (n,), reads = collect(1:n), positive = false),
            (; name = :total, shape = (), reads = collect(1:n), positive = false)]
        @test_throws ContractValidationError authored_values(built, binding; u0 = zeros(n + 1))
    end
end

@testset "authored_values needs a bound plan" begin
    plan = lower_rkppl(AST, DATA; conditioned = (:y, :seen), mod = @__MODULE__)
    built = build_kernel(bind_data(plan, DATA))
    # refused: a value's shape and reads are at the bound data (todo 09cvrd1:
    # "`shape`: … at the bound data").
    @test_throws ContractValidationError authored_values(built, plan)
end

end # module
