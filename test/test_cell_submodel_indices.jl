# A submodel called in a `@plate` cell may keep an index in a local, `k = s`
# and then `hx[k]`, as the same statements written in the cell may. The call
# makes the local an indexed value of the cell, `m.k[c]`, and the read
# `hx[m.k[c]]`. The cell refused it: "cell gather indexes through `m.k`, which
# is not bound data" (todo `1ay1l9o`). The same holds for an indexed output
# that the cell or an earlier plate defines by hand. Each model is compared
# with the loop in plain Julia.
module CellSubmodelIndices
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions
import DifferentiationInterface as DI
import Enzyme

@rkppl fixed_index(hx, b) = begin
    k = 1
    mu = hx[k] + b
    return mu
end
@rkppl data_index(hx, s, b) = begin
    k = s
    mu = hx[k] + b
    return mu
end
@rkppl gathered_index(hx, start, c, b) = begin
    k = start[c]
    mu = hx[k] + b
    return mu
end
@rkppl unnamed_return(hx, s, b) = begin
    k = s
    return hx[k] + b
end
@rkppl branch_index(hx, s, b) = begin
    k = s > 3 ? 1 : s + 1
    mu = hx[k] + b
    return mu
end
@rkppl index_of_index(hx, s, order, b) = begin
    j = s
    k = order[j]
    mu = hx[k] + b
    return mu
end
@rkppl matrix_index(X, c, column, b) = begin
    k = column
    mu = X[c, k] + b
    return mu
end
@rkppl index_vector(hx, win, b) = begin
    k = win
    mu = sum(hx[k]) * b
    return mu
end
@rkppl nested_index(hx, s, b) = begin
    w ~ data_index(hx, s, b)
    return w + 1
end
@rkppl scan_index(hx, s, b) = begin
    k = s
    @scan begin
        S[1] = b
        for t in 2:4
            S[t] = S[t - 1] * hx[k] + 0.5
        end
    end
    return sum(S)
end
@rkppl latent_index(hx, s, b) = begin
    k = s
    z ~ Normal(hx[k] + b, 1)
    return z
end
@rkppl response_index(hx, s, b) = begin
    k = s
    yy ~ Normal(hx[k] + b, 1)
    return yy
end

function data(n)
    return (; n, adm = collect(range(1.0, 6.0; length = n)),
        hx = collect(range(-1.0, 1.0; length = n)),
        start = [mod(5c, n) + 1 for c in 1:n], order = collect(n:-1:1),
        column = [mod(c, 3) + 1 for c in 1:n],
        X = [sin(i + 2j) for i in 1:n, j in 1:3],
        win = [[c, mod(c, n) + 1] for c in 1:n], y = [0.5 + 0.1c for c in 1:n])
end

function density(program, d)
    plan = lower_rkppl(program, Tuple(keys(d)); conditioned = (:y,), mod = @__MODULE__)
    bound = bind_data(plan, d)
    built = build_kernel(bound)
    return (; bound, built, query = prepare_query(built, bound, :sampler))
end

# The cell observes the value it computes, or a later statement does.
observed(cells...) = quote
    b ~ Normal(0, 1)
    @plate for c in eachindex(adm)
        $(cells...)
        y[c] ~ Normal(m[c], 1)
    end
end
unobserved(cells...) = quote
    b ~ Normal(0, 1)
    @plate for c in eachindex(adm)
        $(cells...)
    end
    y .~ Normal.(m, 1)
end
loop(mean, d, b) = logpdf(Normal(0, 1), b) +
    sum(logpdf(Normal(mean(d, c, b), 1), d.y[c]) for c in eachindex(d.adm); init = 0.0)

const POINTS = (0.3, -0.8)
from_data(d, c, b) = d.hx[d.start[c]] + b

@testset "a submodel's local indexes a value in a cell" begin
    d = data(6)
    saved = deepcopy(d)
    for (call, mean) in (
            :(fixed_index(hx, b)) => (d, c, b) -> d.hx[1] + b,
            :(data_index(hx, start[c], b)) => from_data,
            :(gathered_index(hx, start, c, b)) => from_data,
            :(unnamed_return(hx, start[c], b)) => from_data,
            :(branch_index(hx, start[c], b)) =>
                (d, c, b) -> d.hx[d.start[c] > 3 ? 1 : d.start[c] + 1] + b,
            :(index_of_index(hx, start[c], order, b)) =>
                (d, c, b) -> d.hx[d.order[d.start[c]]] + b,
            :(matrix_index(X, c, column[c], b)) => (d, c, b) -> d.X[c, d.column[c]] + b,
            :(index_vector(hx, win[c], b)) => (d, c, b) -> sum(d.hx[d.win[c]]) * b,
            :(nested_index(hx, start[c], b)) => (d, c, b) -> from_data(d, c, b) + 1,
            :(scan_index(hx, start[c], b)) => (d, c, b) ->
                sum(accumulate((s, _) -> s * d.hx[d.start[c]] + 0.5, 1:3; init = b)) + b),
        place in (observed, unobserved)

        query = density(place(:(m[c] ~ $call)), d).query
        @testset "$call, $place" begin
            for b in POINTS
                @test query([b]) ≈ loop(mean, d, b) rtol = 1e-12
            end
        end
    end
    @test isequal(d, saved)
end

@testset "an index a cell or an earlier plate defines by hand" begin
    d = data(6)
    entry(d, c, b) = b * d.adm[1] + d.hx[min(c, 2)]
    for (program, mean) in (
            observed(:(k[c] = start[c]), :(m[c] = hx[k[c]] + b)) => from_data,
            unobserved(:(k[c] = start[c]), :(m[c] = hx[k[c]] + b)) => from_data,
            # The caller reads the call's local.
            observed(:(w[c] ~ data_index(hx, start[c], b)), :(m[c] = hx[w[c].k] + b)) => from_data,
            # Reading `x[1]` splits the plate, so `k` comes from an earlier one.
            observed(:(k[c] = min(c, 2)), :(x[c] = b * adm[c]),
                :(m[c] = x[1] + hx[k[c]])) => entry,
            unobserved(:(k[c] = min(c, 2)), :(x[c] = b * adm[c]),
                :(m[c] = x[1] + hx[k[c]])) => entry,
            (quote
                @plate for c in eachindex(adm)
                    k[c] = start[c]
                end
                $(place(:(m[c] = hx[k[c]] + b)).args...)
            end => from_data for place in (observed, unobserved))...)
        query = density(program, d).query
        for b in POINTS
            @test query([b]) ≈ loop(mean, d, b) rtol = 1e-12
        end
    end
end

@testset "an index in a submodel's prior, its response and a broadcast call" begin
    d = data(6)
    latent = density(observed(:(m[c] ~ latent_index(hx, start[c], b))), d).query
    for b in POINTS
        z = [0.2c - 0.5 for c in 1:6]
        prior = sum(logpdf(Normal(from_data(d, c, b), 1), z[c]) for c in 1:6)
        @test latent([b; z]) ≈ prior + loop((_, c, _) -> z[c], d, b) rtol = 1e-12
    end
    for program in (quote
                b ~ Normal(0, 1)
                @plate for c in eachindex(adm)
                    y[c] ~ response_index(hx, start[c], b)
                end
            end, quote
                b ~ Normal(0, 1)
                m .~ data_index.(Ref(hx), start, b)
                y .~ Normal.(m, 1)
            end)
        query = density(program, d).query
        for b in POINTS
            @test query([b]) ≈ loop(from_data, d, b) rtol = 1e-12
        end
    end
end

# `theta` is sampled, so the gradient reaches the entries the indices select.
sampled(tail...) = quote
    b ~ Normal(0, 1)
    theta[1:n] .~ Normal.(0, 1)
    @plate for c in eachindex(adm)
        m[c] ~ data_index(theta, start[c], b)
        $(tail...)
    end
    $((isempty(tail) ? (:(y .~ Normal.(m, 1)),) : ())...)
end

@testset "gradients, and one program for every length" begin
    for program in (sampled(:(y[c] ~ Normal(m[c], 1))), sampled())
        sources, allocations = String[], Int[]
        for n in (4, 6, 40)
            d = data(n)
            fx = density(program, d)
            push!(sources, string(Base.remove_linenums!(
                deepcopy(kernel_expr(fx.bound, fx.built.layout)))))
            u = [0.1sin(3i) for i in 1:(n + 1)]
            sampler = prepare_sampler(fx.built, fx.bound, u;
                backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
            b, theta = u[1], u[2:end]
            residual = [d.y[c] - theta[d.start[c]] - b for c in 1:n]
            expected = -u
            expected[1] += sum(residual)
            for c in 1:n
                expected[1 + d.start[c]] += residual[c]
            end
            gradient = similar(u)
            value, _ = sampler_value_and_gradient!(sampler, gradient, u)
            @test value ≈ sum(logpdf.(Normal(0, 1), theta)) +
                loop((d, c, b) -> theta[d.start[c]] + b, d, b) rtol = 1e-12
            @test gradient ≈ expected rtol = 1e-12
            push!(allocations, @allocations sampler_value_and_gradient!(sampler, gradient, u))
        end
        @test allequal(sources)
        @test allequal(allocations)
    end
end

@testset "empty data, an index outside the vector, and a branch that is not taken" begin
    program = observed(:(m[c] ~ data_index(hx, start[c], b)))
    none = (; data(6)..., adm = Float64[], start = Int[], y = Float64[])
    @test density(program, none).query([0.3]) ≈ logpdf(Normal(0, 1), 0.3) rtol = 1e-12

    outside = (; data(6)..., start = [1, 2, 7, 1, 2, 3])
    @test_throws BoundsError density(program, outside).query([0.3])
    guarded = observed(:(k[c] = start[c]), :(m[c] = k[c] > 6 ? b : hx[k[c]] + b))
    query = density(guarded, outside).query
    @test query([0.3]) ≈ loop(outside, 0.3) do d, c, b
        d.start[c] > 6 ? b : d.hx[d.start[c]] + b
    end rtol = 1e-12
end
end
