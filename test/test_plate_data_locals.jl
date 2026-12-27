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

@kernel select_child(flags, rate, picks) = begin
    ids = positions(flags)
    selected = ids[picks]
    result = exp(rate) .* selected
    return result
end

@testset "a child shares fixed row inputs with the prepared parent" begin
    src = quote
        a ~ Normal(0, 1)
        rate = a .+ x
        @plate for i in eachindex(flags)
            cell[i] = select_child(flags[i], rate[i], picks[i])
        end
        loc = flatten_kernel(cell)
        y .~ Normal.(loc, 1.0)
    end
    d = (; flags = [[1, 2, 1], [1, 1, 2], Int[]], picks = [[1, 2], [2], Int[]],
        x = [-0.1, 0.1, 0.0], y = [0.1, -0.2, 0.3])
    other = merge(d, (; flags = [[1, 1, 2], [1, 2, 1], Int[]]))
    plan = lower_rkppl(src, d; conditioned = (:y,), mod = @__MODULE__)
    bound = bind_data(plan, d)
    built = build_kernel(bound)
    queries = map((d, other, d)) do data
        empty!(visits)
        fresh = bind_data(bound, deepcopy(data))
        @test sort(visits) == sort(data.flags)
        @test deepcopy(fresh).data_values.child_cache === nothing
        empty!(visits)
        q = prepare_query(built, fresh, :sampler)
        @test isempty(visits)
        @test fresh.data_values.child_cache === nothing
        q
    end
    empty!(visits)
    for (q, data) in zip(queries, (d, other, d)), a in (-0.5, 0.0, 0.1)
        loc = [exp(a + data.x[i]) * j for i in eachindex(data.flags)
            for j in findall(isone, data.flags[i])[data.picks[i]]]
        oracle = logpdf(Normal(), a) + sum(logpdf.(Normal.(loc, 1), data.y))
        @test Base.invokelatest(q, [a]) ≈ oracle rtol = 1e-12
    end
    @test isempty(visits)
end

@testset "a child's interior row still determines broadcast compatibility" begin
    src = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(flags)
            loc[i] = select_child(flags[i], a, picks[i])
            y[i] .~ Normal.(loc[i], 1)
        end
    end
    d = (; flags = [[1], [1, 1], [1]], picks = [[1], [2], [1]],
        y = [[0.1], [0.2], [0.3]])
    plan = lower_rkppl(src, d; conditioned = (:y,), mod = @__MODULE__)
    bound = bind_data(plan, d)
    bad = merge(d, (; picks = [[1], [1, 2], [1]]))
    @test_throws "larger than its left side" bind_data(bound, bad)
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

@kernel guarded_child(row, rate) = begin
    value = isempty(row) ? 0 : first_value(row)
    result = value * rate
    return result
end

@testset "a child never reads the inactive arm of an empty row" begin
    src = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(rows)
            loc[i] = guarded_child(rows[i], a)
        end
        y .~ Normal.(loc, 1)
    end
    d = (; rows = [[2], Int[], [3]], y = [0.1, 0.2, 0.3])
    plan = lower_rkppl(src, d; conditioned = (:y,), mod = @__MODULE__)
    empty!(visits)
    bound = bind_data(plan, d)
    q = prepare_query(build_kernel(bound), bound, :sampler)
    @test all(!isempty, visits)
    for a in (-0.5, 0.25)
        loc = a .* [2, 0, 3]
        oracle = logpdf(Normal(), a) + sum(logpdf.(Normal.(loc, 1), d.y))
        @test Base.invokelatest(q, [a]) ≈ oracle
    end
    @test all(!isempty, visits)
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

# A count that a range reads is computed where it is read, but the array it
# measures is not: a data-only array is computed once per row while binding,
# and one that reads a parameter once per cell of an evaluation.
scaled(a, v) = (push!(visits, Int[]); a .* v)

@testset "a named length computes the array it measures once" begin
    src = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(flags)
            n = length(positions(flags[i]))
            first_part[i] = a * sum(x[i][1:n])
            second_part[i] = a * sum(x[i][n:end])
        end
        y .~ Normal.(first_part .+ second_part, 1.0)
    end
    d = (; flags = [[1, 2, 1], [1, 2, 2]], x = [[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]],
        y = [0.1, -0.2])
    plan = lower_rkppl(src, d; conditioned = (:y,), mod = @__MODULE__)
    empty!(visits)
    bound = bind_data(plan, d)
    @test sort(visits) == sort(d.flags)
    q = prepare_query(build_kernel(bound), bound, :sampler)
    empty!(visits)
    for a in (-0.5, 0.25)
        loc = a .* [1.5 + 2.5, 2.0 + 7.5]
        @test Base.invokelatest(q, [a]) ≈
            logpdf(Normal(), a) + sum(logpdf.(Normal.(loc, 1), d.y))
    end
    @test isempty(visits)

    src = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(x)
            n = length(scaled(a, x[i]))
            first_part[i] = a * sum(x[i][1:n])
            second_part[i] = a * sum(x[i][n:end])
        end
        y .~ Normal.(first_part .+ second_part, 1.0)
    end
    d = (; x = [[0.5, 1.0], [2.0, 2.5, 3.0]], y = [0.1, -0.2])
    bound = bind_data(lower_rkppl(src, d; conditioned = (:y,), mod = @__MODULE__), d)
    q = prepare_query(build_kernel(bound), bound, :sampler)
    Base.invokelatest(q, [0.25])
    empty!(visits)
    @test Base.invokelatest(q, [0.25]) ≈ logpdf(Normal(), 0.25) +
        sum(logpdf.(Normal.(0.25 .* [1.5 + 1.0, 7.5 + 3.0], 1), d.y))
    @test length(visits) == length(d.x)
end

@testset "a named length leaves a missing row's data unread" begin
    src = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            days = t[rows[i]]
            n = length(days)
            y[i] ~ Normal(a * sum(days[2:n]), 1.0 + n)
        end
    end
    d = (; t = [0.5, 1.5, 2.0], rows = [[1, 2], [9, 10], [1, 2, 3]],
        y = Union{Missing,Float64}[0.3, missing, 0.7])
    bound = bind_data(lower_rkppl(src, d; conditioned = (:y,), mod = @__MODULE__), d)
    q = prepare_query(build_kernel(bound), bound, :sampler)
    @test Base.invokelatest(q, [0.4]) ≈ logpdf(Normal(), 0.4) +
        logpdf(Normal(0.4 * 1.5, 3.0), 0.3) + logpdf(Normal(0.4 * 3.5, 4.0), 0.7)
end

end
