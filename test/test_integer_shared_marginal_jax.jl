module IntegerSharedMarginalJAXTests
using ReactiveKernels, ReactiveKernelsPPL, Test
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

@testset "shared-element integer-array marginals in JAX" begin
    cols = @rkppl begin
        p ~ Beta(2, 3)
        z[1:1, axes(y, 2)] .~ Bernoulli(p)
        y .~ Normal.(z, 1.0)
    end
    rows_binom = @rkppl begin
        p ~ Beta(2, 3)
        z[axes(y, 1), 1:1] .~ Binomial.(trials, p)
        y .~ Normal.(z, 1.0)
    end
    one_z = @rkppl begin
        p ~ Beta(2, 3)
        z[1:1] .~ Bernoulli(p)
        y .~ Normal.(z, 1.0)
    end
    grouped = @rkppl begin
        w ~ Dirichlet(ones(K))
        mu[1:K] .~ Normal.(0, 5)
        s ~ Exponential(1.0)
        z[1:G] .~ Categorical(w)
        y .~ Normal.(mu[z[g]], s)
    end
    grouped_loop = @rkppl begin
        w ~ Dirichlet(ones(K))
        mu[1:K] .~ Normal.(0, 5)
        z[1:G] .~ Categorical(w)
        @plate for i in eachindex(y)
            y[i] ~ Normal(mu[z[g[i]]], 1.0)
        end
    end
    grouped_poisson = @rkppl begin
        w ~ Dirichlet(ones(K))
        mu[1:K] .~ Normal.(0, 5)
        z[1:G] .~ Categorical(w)
        y .~ Poisson.(exp.(mu[z[g]]))
    end
    prior_one = @rkppl begin
        p ~ Beta(2, 3)
        z[1:1] .~ Bernoulli(p)
        t[1:N] .~ Normal.(z, 1.0)
        y .~ Normal.(t, 1.0)
    end
    prior_group = @rkppl begin
        w ~ Dirichlet(ones(K))
        mu[1:K] .~ Normal.(0, 5)
        z[1:G] .~ Categorical(w)
        t[1:N] .~ Normal.(mu[z[g]], 1.0)
        y .~ Normal.(t, 1.0)
    end
    # No parameter reaches `z` or its terms here, so `prepare_data` computes
    # the whole marginal, in NumPy.
    data_group = @rkppl begin
        a ~ Normal(0, 1)
        z[1:G] .~ Bernoulli(0.3)
        y .~ Normal.(z[g], 1.0)
        w .~ Normal.(a, 1.0)
    end
    # Each element is read by a column of `y`: the cells broadcast over them.
    data_cols = @rkppl begin
        a ~ Normal(0, 1)
        z[1:1, axes(y, 2)] .~ Bernoulli(0.3)
        y .~ Normal.(z, 1.0)
        w .~ Normal.(a, 1.0)
    end
    mktempdir() do dir
        for (name, model) in (("shared_cols", cols), ("shared_rows_binom", rows_binom),
                ("shared_one", one_z), ("shared_group", grouped),
                ("shared_group_loop", grouped_loop),
                ("shared_group_poisson", grouped_poisson), ("shared_prior", prior_one),
                ("shared_prior_group", prior_group), ("data_group", data_group),
                ("data_cols", data_cols))
            @testset "$name" begin
                program = nothing
                for n in (2, 13, 0)
                    y = if name in ("shared_cols", "data_cols")
                        reshape(collect(range(-0.2, 0.8; length = 3n)), 3, n)
                    elseif name == "shared_rows_binom"
                        reshape(collect(range(-0.2, 0.8; length = 3n)), n, 3)
                    elseif name == "shared_group_poisson"
                        mod.(1:n, 4)
                    else
                        collect(range(-0.2, 0.8; length = n))
                    end
                    inputs = if name == "shared_rows_binom"
                        (; trials = reshape(Int[mod(i, max(n, 1)) for i in 1:n], n, 1))
                    elseif name in ("shared_group", "shared_group_loop", "shared_group_poisson")
                        (; K = 3, G = 4, g = Int[mod1(i, 4) for i in 1:n])
                    elseif name == "shared_prior"
                        (; N = n)
                    elseif name == "shared_prior_group"
                        (; K = 3, G = 4, N = n, g = Int[mod1(i, 4) for i in 1:n])
                    elseif name == "data_group"
                        (; G = 4, g = Int[mod1(i, 4) for i in 1:n])
                    else
                        (;)
                    end
                    seen = startswith(name, "data") ? (; y, w = [0.1, -0.4]) : (; y)
                    plan = marginalize(model(; inputs...), :z) | seen
                    built = build_kernel(plan)
                    if program === nothing
                        program = built.program
                        source = jax_source(built, plan; values = (:pointwise, :_ppl_latents))
                        @test occursin("def log_density", source.text)
                        @test startswith(name, "data") ==
                            occursin("def _rkppl_integer_shared_pointwise_np", source.text)
                        write(joinpath(dir, name * ".py"), source)
                    else
                        @test built.program == program
                    end
                    u = [0.15 + 0.1 * (j - 1) for j in 1:built.layout.total]
                    density = prepare_query(built, plan, :sampler)
                    gradient = [(density(u .+ step) - density(u .- step)) / 2e-5
                        for step in (1e-5 .* ((1:length(u)) .== i) for i in eachindex(u))]
                    posterior = prepare_discrete_latents(built, plan)(u).parameters
                    element = posterior.elements.z
                    pw = prepare_query(built, plan, :pointwise)(u).y
                    open(joinpath(dir, name * string(n) * "_reference.py"), "w") do io
                        println(io, "raw = {", join([repr(string(k)) * ": " * _rk_py_input(v)
                            for (k, v) in pairs((; inputs..., seen...))], ", "), "}")
                        for (key, v) in pairs((; u, density = density(u), gradient, pw,
                                values = element.values, probabilities = element.probabilities))
                            println(io, key, " = ", _rk_py_input(v))
                        end
                    end
                end
                if rk_jax_available()
                    driver = joinpath(@__DIR__, "integer_marginal_jax.py")
                    @test success(pipeline(`$RK_JAX_PYTHON $driver $dir $name`; stdout, stderr))
                else
                    @test_skip "RK_JAX_PYTHON not set"
                end
            end
        end
    end
end
end
