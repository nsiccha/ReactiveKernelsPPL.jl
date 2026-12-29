module RuntimeLatentPlateTests
using DifferentiationInterface, Enzyme, Random, Test, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsJAX
include("jax_python.jl")
include("jax_ppl_data.jl")

normal(x, m, s) = -0.5abs2((x - m) / s) - log(s) - 0.5log(2pi)
body(bound, built) = Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout)))
reverse_sampler(built, bound, u) =
    prepare_sampler(built, bound, u; backend=AutoEnzyme(; mode=Enzyme.Reverse))

# One latent per loop index, sized by a count read from data. `y` may hold
# more entries than the loop visits, as in Julia.
const PROGRAM = quote
    @plate for i in 1:N
        z[i] ~ Normal(0, 1)
        y[i] ~ Normal(z[i], 1)
    end
end

@testset "a data count sizes a latent plate" begin
    bodies = (Expr[], Expr[])
    unbound = lower_rkppl(PROGRAM, (:N, :y); mod=@__MODULE__, conditioned=(:y,))
    for n in (0, 1, 3, 7)
        data = (; N=n, y=vcat([0.2 - 0.1i for i in 1:n], 999.0))
        saved = deepcopy(data)
        for (mode, plan) in enumerate((unbound, lower_rkppl(PROGRAM, data;
                mod=@__MODULE__, conditioned=(:y,))))
            bound = bind_data(plan, data)
            built = build_kernel(bound)
            @test built.layout.total == n
            @test bound.n_obs == n
            z = [0.3i - 0.5 for i in 1:n]
            u = unconstrain(built.layout, (; z))
            expected = sum((normal(z[i], 0, 1) + normal(data.y[i], z[i], 1) for i in 1:n);
                init=0.0)
            @test Base.invokelatest(prepare_query(built, bound, :sampler), u) ≈ expected rtol=1e-12
            value, gradient = sampler_value_and_gradient!(
                reverse_sampler(built, bound, u), similar(u), u)
            @test value ≈ expected rtol=1e-12
            @test gradient ≈ [data.y[i] - 2z[i] for i in 1:n] rtol=1e-10
            push!(bodies[mode], body(bound, built))
            @test data == saved
        end
    end
    # The count is an input of one program, never part of it.
    @test all(group -> all(==(first(group)), group), bodies)
end

@testset "the count may be any data-only Julia expression" begin
    for (count, definitions, inputs) in (
            (:(length(y)), (), n -> (; y=fill(0.4, n))),
            (:K, (:(K = length(y)),), n -> (; y=fill(0.4, n))),
            (:N, (:((N, D) = size(X)),), n -> (; X=zeros(n, 2), y=fill(0.4, n + 2))),
            (:(size(X, 1) - 1), (), n -> (; X=zeros(n + 1, 3), y=fill(0.4, n))))
        ast = quote
            $(definitions...)
            @plate for i in 1:$count
                z[i] ~ Normal(0, 1)
                y[i] ~ Normal(z[i], 1)
            end
        end
        probe = inputs(1)
        plan = lower_rkppl(ast, keys(probe); mod=@__MODULE__, conditioned=(:y,))
        bodies = Expr[]
        for n in (0, 2, 5)
            data = inputs(n)
            bound = bind_data(plan, data)
            built = build_kernel(bound)
            @test built.layout.total == n
            z = [0.1i for i in 1:n]
            u = unconstrain(built.layout, (; z))
            @test Base.invokelatest(prepare_query(built, bound, :sampler), u) ≈
                sum((normal(z[i], 0, 1) + normal(0.4, z[i], 1) for i in 1:n); init=0.0) rtol=1e-12
            push!(bodies, body(bound, built))
        end
        @test all(==(first(bodies)), bodies)
    end
end

@testset "prior inputs and later coordinates follow the bound count" begin
    # `mu` and `index` hold more entries than the loop visits; `w` packs after
    # `z`, so its coordinates move with `N`.
    ast = quote
        s ~ Exponential(1)
        scale[1:2] .~ Exponential.(1)
        @plate for i in 1:N
            z[i] ~ Normal(mu[i], scale[index[i]])
        end
        @plate for j in 1:M
            w[j] ~ Normal(sum(z), s)
        end
        y .~ Normal.(sum(w), 1)
    end
    names = (:N, :M, :mu, :index, :y)
    plan = lower_rkppl(ast, names; mod=@__MODULE__, conditioned=(:y,))
    bodies = Expr[]
    for (n, m) in ((0, 0), (0, 2), (3, 0), (2, 3), (5, 1))
        data = (; N=n, M=m, mu=[0.1, -0.2, 0.3, 0.5, -0.4, 999.0],
            index=[1, 2, 1, 2, 2, 99], y=[0.3, -0.6])
        saved = deepcopy(data)
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        @test built.layout.total == 3 + n + m
        @test bound.n_obs == 2
        p = (; s=0.7, scale=[0.9, 1.3], z=[0.2i - 0.3 for i in 1:n],
            w=[0.4 - 0.1j for j in 1:m])
        u = unconstrain(built.layout, p)
        oracle = v -> begin
            q = constrain(built.layout, v)
            -q.s - sum(q.scale) + logjac(built.layout, v) +
                sum((normal(q.z[i], data.mu[i], q.scale[data.index[i]]) for i in 1:n);
                    init=0.0) +
                sum((normal(q.w[j], sum(q.z; init=0.0), q.s) for j in 1:m); init=0.0) +
                sum(normal(yi, sum(q.w; init=0.0), 1) for yi in data.y)
        end
        value, gradient = sampler_value_and_gradient!(
            reverse_sampler(built, bound, u), similar(u), u)
        @test value ≈ oracle(u) rtol=1e-12
        h = cbrt(eps(Float64))
        reference = map(eachindex(u)) do k
            hi, lo = copy(u), copy(u)
            hi[k] += h
            lo[k] -= h
            (oracle(hi) - oracle(lo)) / 2h
        end
        @test gradient ≈ reference rtol=5e-6 atol=1e-7
        push!(bodies, body(bound, built))
        @test data == saved
    end
    @test all(==(first(bodies)), bodies)
    # Julia bounds: the loop reads `mu[i]` at every visited index, so a count
    # past the end of `mu` is Julia's `BoundsError`, as for a literal range.
    short = bind_data(plan, (; N=3, M=0, mu=[0.1, 0.2], index=[1, 2, 1], y=[0.3]))
    @test_throws BoundsError prepare_query(build_kernel(short), short, :sampler)
end

@testset "a count below one is an empty Julia loop" begin
    plan = lower_rkppl(PROGRAM, (:N, :y); mod=@__MODULE__, conditioned=(:y,))
    for n in (0, -1, -4)
        bound = bind_data(plan, (; N=n, y=[0.2, 0.4]))
        built = build_kernel(bound)
        @test built.layout.total == 0
        @test Base.invokelatest(prepare_query(built, bound, :sampler), Float64[]) == 0.0
    end
end

@testset "only integer data can size a latent plate" begin
    latent(count) = quote
        @plate for i in 1:$count
            z[i] ~ Normal(0, 1)
        end
        y .~ Normal.(sum(z), 1)
    end
    plan = lower_rkppl(latent(:N), (:N, :y); mod=@__MODULE__, conditioned=(:y,))
    @test build_kernel(bind_data(plan, (; N=4, y=[0.2]))).layout.total == 4
    # Julia indexes `z[i]` by integer positions; `1:2.5` visits 1.0 and 2.0.
    @test_throws ContractValidationError bind_data(plan, (; N=2.5, y=[0.2]))
    # Packed positions come from data (CONTRIBUTING, "Runtime values and
    # sizes"): a sampled count cannot size a block of coordinates.
    sampled = quote
        k ~ Exponential(1)
        $(latent(:k).args...)
    end
    @test_throws ContractValidationError bind_data(
        lower_rkppl(sampled, (:y,); mod=@__MODULE__, conditioned=(:y,)), (; y=[0.2]))
end

@testset "the JAX module reads the count" begin
    ast = quote
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in 1:N
            z[i] ~ Normal(a + x[i], s)
            y[i] ~ Normal(z[i], 0.5)
        end
    end
    plan = lower_rkppl(ast, (:N, :x, :y); mod=@__MODULE__, conditioned=(:y,))
    if !rk_jax_available()
        @info "RK_JAX_PYTHON is not set: JAX parity for a counted latent plate skipped"
        @test_skip false
    else
        for n in (0, 1, 3)
            bound = bind_data(plan, (; N=n, x=[0.2, -0.4, 0.9, 99.0], y=[0.3, -0.1, 1.2, 99.0]))
            built = build_kernel(bound)
            src = jax_source(built, bound)
            @test occursin("UNTRANSLATED = {}", string(src))
            query = prepare_query(built, bound, :sampler)
            u = 0.2 .* randn(Xoshiro(7), built.layout.total)
            r = rk_jax_evaluate(src, "log_density", (u, jax_raw_data(bound, src)...);
                grad=true, prepare=true)
            @test r.value ≈ Base.invokelatest(query, u) rtol=1e-10
            reference = rk_fd_gradient(v -> Base.invokelatest(query, v), u)
            @test maximum(abs.(r.grad .- reference) ./ max.(1, abs.(reference))) < 1e-5
        end
    end
end

# `w` has a cell for every entry of `z`, whatever `z` is.
over(iterator, statements...) = quote
    $(statements...)
    @plate for j in $iterator
        w[j] ~ Normal(z[j], 0.8)
    end
    y .~ Normal.(sum(w), 1)
end
normals(range, name, mean, sd) = :(@plate for i in $range
    $name[i] ~ Normal($mean, $sd)
end)
latent(range, name) = normals(range, name, 0, 1)
standard(z) = sum((normal(zi, 0, 1) for zi in z); init=0.0)
cells(w, z) = sum((normal(w[j], z[j], 0.8) for j in eachindex(w, z)); init=0.0)
# The model, its data at `n` entries, and its log density without the terms of `y`.
const OVER_VALUES = (
    data = (over(:(eachindex(z)), latent(:(eachindex(x)), :z)),
        n -> (; x=0.1 .* (1:n)), (q, d) -> standard(q.z) + cells(q.w, q.z)),
    count = (over(:(eachindex(z)), latent(:(1:N), :z)),
        n -> (; N=n), (q, d) -> standard(q.z) + cells(q.w, q.z)),
    axes = (over(:(axes(z, 1)), latent(:(eachindex(x)), :z)),
        n -> (; x=0.1 .* (1:n)), (q, d) -> standard(q.z) + cells(q.w, q.z)),
    chain = (over(:(eachindex(z)), latent(:(eachindex(x)), :v), normals(:(eachindex(v)), :z, :(v[i]), 0.8)),
        n -> (; x=0.1 .* (1:n)), (q, d) -> standard(q.v) + cells(q.z, q.v) + cells(q.w, q.z)),
    array = (over(:(eachindex(z)), :(z[1:length(x)] .~ Normal.(0, 1))),
        n -> (; x=0.1 .* (1:n)), (q, d) -> standard(q.z) + cells(q.w, q.z)),
    scaled = (over(:(eachindex(z)), :(a ~ Normal(0, 1)), :(z = a .* x)),
        n -> (; x=0.1 .* (1:n)), (q, d) -> standard(q.a) + cells(q.w, q.a .* d.x)),
    computed = (over(:(eachindex(z)), latent(:(eachindex(x)), :v), :(z = exp.(v))),
        n -> (; x=0.1 .* (1:n)), (q, d) -> standard(q.v) + cells(q.w, exp.(q.v))),
    observation = (over(:(eachindex(z)), latent(:(eachindex(t)), :z), :(t .~ Normal.(z, 1))),
        n -> (; t=0.1 .* (1:n)), (q, d) -> standard(q.z) + cells(q.w, q.z) +
            sum((normal(d.t[i], q.z[i], 1) for i in eachindex(d.t)); init=0.0)),
    # Two operands of one length, each with its own way to give it.
    shifted = (over(:(eachindex(z)), latent(:(eachindex(x)), :v), :(z = v .+ x)),
        n -> (; x=0.1 .* (1:n)), (q, d) -> standard(q.v) + cells(q.w, q.v .+ d.x)),
    joined = (over(:(eachindex(z)), latent(:(1:N), :v), :(u[1:N] .~ Normal.(0, 1)), :(z = v .+ u)),
        n -> (; N=n), (q, d) -> standard(q.v) + standard(q.u) + cells(q.w, q.v .+ q.u)),
    solid = (over(:(eachindex(z)), :(a ~ Normal(0, 1)), :(z = a .* x)),
        n -> (; x=reshape(0.1 .* (1:n), 1, 1, n)),
        (q, d) -> standard(q.a) + cells(q.w, vec(q.a .* d.x))),
    residual = (over(:(eachindex(z)), latent(:(eachindex(t)), :v), :(t .~ Normal.(v, 1)), :(z = v .+ t)),
        n -> (; t=0.1 .* (1:n)), (q, d) -> standard(q.v) + cells(q.w, q.v .+ d.t) +
            sum((normal(d.t[i], q.v[i], 1) for i in eachindex(d.t)); init=0.0)),
)

@testset "a latent plate over another value reads its size from data: $kind" for kind in keys(OVER_VALUES)
    ast, inputs, prior = OVER_VALUES[kind]
    y = [0.3, -0.6]
    data(n) = merge(map(v -> v isa Number ? v : collect(v), inputs(n)), (; y))
    observed = kind in (:observation, :residual) ? (:t, :y) : (:y,)
    plan = lower_rkppl(ast, keys(data(1)); mod=@__MODULE__, conditioned=observed)
    bodies = Expr[]
    for n in (0, 2, 4)
        d = data(n)
        saved = deepcopy(d)
        bound = bind_data(plan, d)
        built = build_kernel(bound)
        u = 0.3 .* randn(Xoshiro(n), built.layout.total)
        oracle = v -> begin
            q = constrain(built.layout, v)
            prior(q, d) + sum(normal(yi, sum(q.w; init=0.0), 1) for yi in y)
        end
        @test length(constrain(built.layout, u).w) == n
        value, gradient = sampler_value_and_gradient!(
            reverse_sampler(built, bound, u), similar(u), u)
        @test value ≈ oracle(u) rtol=1e-12
        h = cbrt(eps(Float64))
        reference = zeros(length(u))
        for k in eachindex(u)
            hi, lo = copy(u), copy(u)
            hi[k] += h
            lo[k] -= h
            reference[k] = (oracle(hi) - oracle(lo)) / 2h
        end
        @test gradient ≈ reference rtol=5e-6 atol=1e-7
        push!(bodies, body(bound, built))
        @test d == saved
        # The JAX emitter refuses `eachindex` over three axes.
        if n == 2 && kind !== :solid && rk_jax_available()
            src = jax_source(built, bound)
            @test occursin("UNTRANSLATED = {}", string(src))
            r = rk_jax_evaluate(src, "log_density", (u, jax_raw_data(bound, src)...);
                grad=true, prepare=true)
            @test r.value ≈ value rtol=1e-10
            @test r.grad ≈ gradient rtol=1e-8
        end
    end
    @test all(==(first(bodies)), bodies)
end
end
