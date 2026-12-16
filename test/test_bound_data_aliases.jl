module BoundDataAliasTests

using Test, ReactiveKernels, ReactiveKernelsPPL

call(f, args...) = Base.invokelatest(f, args...)

@testset "a saved index column has its own input" begin
    source = quote
        c[levels(g)] .~ Normal.(0, 2)
        k = g
        @plate for i in eachindex(y)
            y[i] ~ Normal(c[k[i]], 1)
        end
    end
    data = (; g = [1, 2, 1], y = [0.2, 0.3, -0.5])
    fit = bind_data(lower_rkppl(source, data; conditioned = (:y,), mod = @__MODULE__), data)
    built = build_kernel(fit)
    changed = (; g = [1, 1, 2], data.y)
    b = bind_data(fit, changed; frozen = frozen_values(fit, :k))
    u = [-0.2, 0.4]
    @test b.columns[:k] == data.g
    @test call(prepare_query(built, b, (:g, :k)), u) == (changed.g, data.g)
    @test call(prepare_query(built, b, :sampler), u) ≈ call(prepare_query(built, fit, :sampler), u)
    @test entry_data(built, b; derived = false).k == data.g
end

@testset "bound data aliases remain queryable and usable as partition keys" begin
    source = quote
        c[levels(g)] .~ Normal.(0, 2)
        h = g
        k = h
        @plate for i in eachindex(y)
            y[i] ~ Normal(c[k[i]], 1)
        end
    end
    plan = lower_rkppl(source, (:g, :y); conditioned = (:y,), mod = @__MODULE__)
    for n in (3, 30)
        data = (; g = [mod1(i, 3) for i in 1:n], y = [sin(i) for i in 1:n])
        saved = deepcopy(data)
        bound = bind_data(plan, data)
        built = build_kernel(bound)
        u = unconstrain(built.layout, (; c = [-0.2, 0.4, 0.1]))
        terms = @. -(log(2pi) + (data.y - u[data.g])^2) / 2
        prior = sum(@. -(log(2pi) + (u / 2)^2) / 2 - log(2))
        @test call(prepare_query(built, bound, :likelihood), u) ≈ sum(terms)
        @test call(prepare_query(built, bound, :sampler), u) ≈ prior + sum(terms)
        @test call(prepare_query(built, bound, (:h, :k)), u) == (data.g, data.g)

        # Retaining the aliases in the graph keeps ordinary cuts live: a new
        # source, of another length, changes both values without rebuilding.
        cut = prepare(built.spec; have = (:g,), want = (:h, :k))
        changed = [3, 1, 2, 3, 1]
        @test call(cut, changed) == (changed, changed)
        @test call(cut, Int[]) == (Int[], Int[])

        # Removing duplicate bound ports must not remove supplied key names.
        # `h` is an unmaterialized intermediate; `g` and `k` are columns.
        for key in (:g, :k)
            query = prepare_partition(built, bound, :y; by = key, locality = :error)
            for label in 1:3
                @test query(u, label) ≈ sum(terms[data.g .== label])
            end
        end
        @test data == saved
    end
end

end
