module PlateDataLocalTests

using Distributions, ReactiveKernels, ReactiveKernelsPPL, Test

const visits = Vector{Int}[]
positions(v) = (push!(visits, copy(v)); findall(isone, v))
flatten(v) = reduce(vcat, v; init = Float64[])
@kernel flatten_kernel(v) = begin
    result = reduce(vcat, v)
    return result
end

# The kernel needs the column's metadata at binding. With the Julia
# consumer the shape walk can be the first reader of the column.
function model(consumer)
    return quote
        a ~ Normal(0, 1)
        rate = a .+ x
        @plate for i in eachindex(flags)
            ids = positions(flags[i])
            chosen = ids[picks[i]]
            cell[i] = exp(rate[i]) .* chosen
        end
        loc = $consumer(cell)
        y .~ Normal.(loc, 1.0)
    end
end

@testset "one data-only local per row across binding and preparation" begin
    a = (; flags = [[1, 2, 1], [1, 1, 2]], picks = [[1, 2], [2]],
        x = [-0.1, 0.1], y = [0.1, -0.2, 0.3])
    b = merge(a, (; flags = reverse(a.flags)))
    c = (; flags = [[1, 2], Int[], [1, 1]], picks = [[1], Int[], [1, 2]],
        x = [0.25, 0.5, 0.75], y = a.y)
    for consumer in (:flatten_kernel, :flatten)
        data = (a, b, a, c)
        saved = deepcopy(data)
        plan = lower_rkppl(model(consumer), a; conditioned = (:y,), mod = @__MODULE__)
        empty!(visits)
        bound = bind_data(plan, a)
        @test visits == a.flags
        built = build_kernel(bound)
        queries = map(data) do d
            empty!(visits)
            fresh = bind_data(bound, d)
            query = prepare_query(built, fresh, :sampler)
            @test visits == d.flags
            query
        end
        empty!(visits)
        for (d, query) in zip(data, queries), point in (-0.5, 0.0, 0.1)
            loc = [exp(point + d.x[i]) * j for i in eachindex(d.flags)
                for j in findall(isone, d.flags[i])[d.picks[i]]]
            oracle = logpdf(Normal(), point) + sum(logpdf.(Normal.(loc, 1), d.y))
            @test Base.invokelatest(query, [point]) ≈ oracle rtol = 1e-12
        end
        @test isempty(visits)
        @test data == saved
    end
end

@testset "a reused local still checks the interior cell" begin
    src = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(flags)
            ids = positions(flags[i])
            loc[i] = a .* ids
            y[i] .~ Normal.(loc[i], 1)
        end
    end
    d = (; flags = [[1], [1, 2], [1]], y = [[0.1], [0.2], [0.3]])
    plan = lower_rkppl(src, d; conditioned = (:y,), mod = @__MODULE__)
    bound = bind_data(plan, d)
    bad = merge(d, (; flags = [[1], [1, 1], [1]]))
    empty!(visits)
    @test_throws "larger than its left side" bind_data(bound, bad)
    @test visits == bad.flags
end

function first_value(v)
    push!(visits, copy(v))
    return first(v)
end

@testset "column positions follow the iterator and the observation's presence" begin
    src = quote
        a ~ Normal(0, 1)
        @plate for i in 2:4
            value = first_value(x[i])
            y[i] ~ Normal(a * value, 1)
        end
        @plate for i in eachindex(z)
            value = first_value(w[i])
            z[i] ~ Normal(a * value, 1)
        end
    end
    d = (; x = [Int[], [2], Int[], [4]], w = [[7], [8]],
        y = Union{Float64,Missing}[0.0, 0.1, missing, -0.5], z = [0.2, 0.4])
    plan = lower_rkppl(src, d; conditioned = (:y, :z), mod = @__MODULE__)
    empty!(visits)
    bound = bind_data(plan, d)
    q = prepare_query(build_kernel(bound), bound, :sampler)
    @test sort(only.(visits)) == [2, 4, 7, 8]
    empty!(visits)
    a = 0.25
    oracle = logpdf(Normal(), a) +
        sum(logpdf(Normal(a * i, 1), d.y[i]) for i in (2, 4)) +
        sum(logpdf(Normal(a * first(d.w[i]), 1), d.z[i]) for i in eachindex(d.z))
    @test Base.invokelatest(q, [a]) ≈ oracle
    @test isempty(visits)
end

end
