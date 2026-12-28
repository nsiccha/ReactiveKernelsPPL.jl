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

# Values that are not a real number or an array of real numbers have no
# `shape` a consumer can pick by, so they are not listed (snag
# `ReactiveKernelsPPL/snags?sig=authored-values-275b5042`: a tuple such as
# BRM's HSGP `<term>_basis` was listed with the number shape `()`).
centre_pair(x) = (x, 2 .* x)
centre_parts(x, a) = (; lo = x, hi = a .+ x)
centre_lists(x, a) = [x, a .* x]

@testset "authored_values lists only numbers and arrays of numbers" begin
    model = @rkppl begin
        alpha ~ Normal(0, 1)
        z[axes(y, 1)] .~ Normal.(0, 1)
        pair = centre_pair(x)
        shift = pair[1]
        tp = centre_pair(alpha)
        parts = centre_parts(x, alpha)
        lists = centre_lists(x, alpha)
        bend = exp(alpha) + tp[2] + sum(parts.hi) + sum(lists[2])
        y .~ Normal.(z .+ bend .+ shift, noise)
    end
    bound = model(; noise = 0.4, x = [0.1, 0.2, 0.3]) | (; y = [0.2, -0.5, 0.3])
    built = build_kernel(bound)
    records = authored_values(built, bound)
    u0 = zeros(built.layout.total)
    byname = Dict(r.name => r for r in records)
    # The tuple, the NamedTuple and the vector of vectors are values the
    # program computes, whether they read only data or a parameter, but none
    # is a number or an array of numbers.
    for n in (:pair, :tp, :parts, :lists)
        q = prepare_query(built, bound, (n,))
        @test !(q(u0) isa Union{Real,AbstractArray{<:Real}})
        @test !haskey(byname, n)
    end
    @test byname[:alpha].shape == ()
    @test byname[:z].shape == (3,)
    @test byname[:bend].shape == ()
    @test byname[:bend].positive == false
    A = only(filter(e -> e.name === :alpha, built.layout.entries)).offset
    @test byname[:bend].reads == [A]
    @test all(r -> r.shape isa Tuple{Vararg{Int}}, records)
    @test ReactiveKernelsPPL._authored_shape(1) == ()
    @test ReactiveKernelsPPL._authored_shape(fill(0.5, 2, 3)) == (2, 3)
    @test ReactiveKernelsPPL._authored_shape(Real[1, 2.5]) == (2,)
    for v in ((1.0, 2.0), (; a = 1.0), [[1.0], [2.0]], sin, "a", 1.0 + 2.0im)
        @test ReactiveKernelsPPL._authored_shape(v) === nothing
    end
end

# A model given a child kernel as a binding, as BRM's programs are (snag
# `ReactiveKernelsPPL/snags?sig=authored-values-0303ca11`: listing 372 values
# took 2,136 s, each value generating the whole program again to check the
# binding and compiling its own query). Its values come from one query of all
# of them, and its binding is checked against the build once.
@kernel av_twice(x::Float64) = begin
    y = x + x
    return y
end

@testset "authored_values of a model with a child kernel" begin
    function listed(main)
        model = RKPPLModel(main; mod = @__MODULE__, bindings = (; helper = av_twice))
        data = (; y = 0.7)
        bound = bind_data(lower_rkppl(model, data; conditioned = (:y,)), data)
        @test any(v -> v isa KernelSpec, values(bound.draw_source.bindings))
        built = build_kernel(bound)
        return built, bound, authored_values(built, bound)
    end
    built, bound, records = listed(quote
        a ~ Normal(0, 1)
        mu = helper(a)
        v = exp(mu)
        y ~ Normal(mu, 1)
    end)
    A = only(filter(e -> e.name === :a, built.layout.entries)).offset
    @test records == [(; name = :a, shape = (), reads = [A], positive = false),
        (; name = :mu, shape = (), reads = [A], positive = false),
        (; name = :v, shape = (), reads = [A], positive = true)]
    # Each record is its own query's value and footprint.
    u0 = zeros(built.layout.total)
    for r in records
        q = prepare_query(built, bound, (r.name,))
        @test ReactiveKernelsPPL._authored_shape(q(u0)) == r.shape
        @test ReactiveKernels.partition_footprint(q, u0).unconstrained == r.reads
    end
    # Listing checked the binding: checking it again generates nothing.
    recheck() = @allocated ReactiveKernelsPPL._check_built_program(built, bound)
    recheck()
    generate = @allocated ReactiveKernelsPPL._binding_program(bound, built.program)
    @test 20 * recheck() < generate
    # One listed value: its query returns the value itself, not a tuple.
    _, _, single = listed(quote
        a ~ Normal(0, 1)
        y ~ Normal(helper(a), 1)
    end)
    @test single == [(; name = :a, shape = (), reads = [A], positive = false)]
end

# The query of a listing is called once, so compiling it as one function for
# that call is wasted (snag `ReactiveKernelsPPL/snags?sig=authored-values-9df5c4c9`).
@testset "authored_values does not compile its query" begin
    RK = ReactiveKernels
    # Whether Julia compiled code for the body of `k`, which is inlined into its
    # call. Inference alone leaves an entry without code.
    function compiled(k)
        for m in (methods(k)..., methods(RK._prepared_call)...), mi in Base.specializations(m)
            mi === nothing && continue
            types = Base.unwrap_unionall(mi.specTypes).parameters
            any(T -> T === typeof(k), types) && isdefined(mi, :cache) || continue
            code = mi.cache
            while true
                code.invoke == C_NULL || return true
                isdefined(code, :next) || break
                code = code.next
            end
        end
        return false
    end
    bound = bound_model()
    built = build_kernel(bound)
    # The listing asks for the footprints of its query, which keeps the query.
    kept = RK._FOOTPRINTS_KERNELS.typed
    before = collect(keys(kept))
    records = authored_values(built, bound)
    query = only(k for k in keys(kept) if !any(b -> b === k, before))
    @test !compiled(query)
    # An ordinary call compiles it and returns values of the listed shapes.
    values = query(zeros(built.layout.total))
    @test compiled(query)
    @test [ReactiveKernelsPPL._authored_shape(v) for v in values] == [r.shape for r in records]
end

@testset "record assembly scales with the number of named outputs" begin
    R = ReactiveKernelsPPL
    plan = bound_model()
    function assembly_bytes(n)
        names = [Symbol(:term, i) for i in 1:n]
        examples = (1.0, zeros(3), (1, 2), zeros(2, 3))
        outputs = Tuple(Any[examples[mod1(i, 4)] for i in 1:n])
        footprints = [(; unconstrained = i % 4 == 0 ? :whole : [i]) for i in 1:n]
        proof = R._PositiveProof(Dict{Symbol,Any}(), Set(names[1:4:end]), plan,
            @__MODULE__, Dict{Symbol,Bool}(), Set{Symbol}())
        records = R._authored_records(names, outputs, footprints, proof)
        # Skipping the tuple must keep the next value with its own footprint.
        @test records == [(; name = names[i],
            shape = ((), (3,), nothing, (2, 3))[mod1(i, 4)],
            reads = i % 4 == 0 ? :whole : [i], positive = i % 4 == 1)
            for i in 1:n if i % 4 != 3]
        bytes = @allocated again = R._authored_records(names, outputs, footprints, proof)
        @test again == records
        return bytes
    end
    # Four times as many fixed-size outputs. Copying the whole tuple per
    # record would allocate about sixteen times as many bytes.
    small = assembly_bytes(128)
    @test assembly_bytes(512) < 8 * small
end

@testset "authored_values needs a bound plan" begin
    plan = lower_rkppl(AST, DATA; conditioned = (:y, :seen), mod = @__MODULE__)
    built = build_kernel(bind_data(plan, DATA))
    # refused: a value's shape and reads are at the bound data (todo 09cvrd1:
    # "`shape`: … at the bound data").
    @test_throws ContractValidationError authored_values(built, plan)
end

end # module
