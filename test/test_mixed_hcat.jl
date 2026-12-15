module PPLMixedHcatTests
using ReactiveKernels, ReactiveKernelsPPL, DifferentiationInterface, Enzyme, Test
using Distributions: Normal, logpdf

@rkppl population(X) = begin
    beta[1:4] .~ Normal.(0.0, 1.0)
    return X * beta
end

function model(rhs, body, data)
    src = quote
        X = $rhs
        $(body.args...)
        y .~ Normal.(mu, 1.0)
    end
    return lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__)
end

function check_product(bound, X, y; gradient = false)
    built = build_kernel(bound)
    @test built.layout.total == size(X, 2)
    u = collect(1:size(X, 2)) ./ 5
    expected = sum(logpdf.(Normal(), u)) + sum(logpdf.(Normal.(X * u, 1.0), y))
    post = prepare_query(built, bound, :sampler)
    @test Base.invokelatest(post, u) ≈ expected
    if gradient
        sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        g = similar(u)
        value, _ = sampler_value_and_gradient!(sampler, g, u)
        @test value ≈ expected
        @test g ≈ X' * (y - X * u) - u
    end
    return kernel_expr(bound, built.layout)
end

@testset "hcat preserves matrix blocks in named products and submodel arguments" begin
    A = [1.0 0.1 0.0; 0.1 1.2 -0.1; 0.0 -0.1 1.0]
    x = [0.6, 0.2, 0.9]
    y = [-0.1, 0.3, 1.0]
    direct = quote
        beta[1:4] .~ Normal.(0.0, 1.0)
        mu = X * beta
    end
    nested = quote
        mu ~ population(X)
    end
    split = (; a = A[:, 1], b = A[:, 2], c = A[:, 3], x, y)
    for (rhs, body, data, X) in (
            (:(hcat(A, x)), direct, (; A, x, y), hcat(A, x)),
            (:(hcat(A, x)), nested, (; A, x, y), hcat(A, x)),
            (:(hcat(x, A)), nested, (; A, x, y), hcat(x, A)),
            (:(hcat(a, b, c, x)), direct, split, hcat(A, x)),
            (:(hcat(x, a, b, c)), direct, split, hcat(x, A)))
        bound = bind_data(model(rhs, body, data), data)
        @test bound.columns[:X] == X
        check_product(bound, X, y; gradient = body === nested)
    end

    # Refused because Julia requires equal row counts for hcat.
    @test_throws DimensionMismatch hcat(A, x[1:2])
    plan = model(:(hcat(A, x)), direct, (; A, x, y))
    @test_throws ContractValidationError bind_data(plan, (; A, x = x[1:2], y))

    empty = (; A = zeros(0, 3), x = Float64[], y = Float64[])
    check_product(bind_data(plan, empty), hcat(empty.A, empty.x), empty.y)
    bound = bind_data(plan, (; A, x, y))
    changed = prepare_query(build_kernel(bound), bound, (:mu,); inputs = (:A,))
    u = [0.2, 0.3, -0.5, 0.8]
    @test Base.invokelatest(changed, u, -A) ≈ hcat(-A, x) * u
    @test bound.columns[:X] == hcat(A, x)
end

@testset "axes of hcat follow the data when a matrix changes width" begin
    data = (; A = [0.2 0.7; 0.5 0.1], x = [0.3, -0.4], y = [-0.5, 0.8])
    more = (; A = reshape(collect(1.0:15.0), 3, 5), x = [0.2, 0.4, 0.6], y = [-0.1, 0.2, 0.9])
    matrix(d) = hcat(d.A, ones(length(d.x)), d.x)
    @test_throws DimensionMismatch hcat(data.A, ones(length(data.A)), data.x)
    for product in (:(X * beta), :(identity(X * beta)))
        body = quote
            beta[axes(X, 2)] .~ Normal.(0.0, 1.0)
            mu = $product
        end
        plan = model(:(hcat(A, ones(length(x)), x)), body, data)
        bound = bind_data(plan, data)
        rebound = bind_data(bound, more)
        first = check_product(bound, matrix(data), data.y)
        second = check_product(rebound, matrix(more), more.y; gradient = true)
        @test first == second

        # Refused because the intercept has length(A) entries, not size(A, 1).
        mismatch = model(:(hcat(A, ones(length(A)), x)), body, data)
        @test_throws ContractValidationError bind_data(mismatch, data)
    end
end
end
