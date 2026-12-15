module FrozenMatrixTests

using ReactiveKernels, ReactiveKernelsPPL, Distributions, Statistics, Test

@testset "frozen definitions: a matrix built at binding" begin
    src = quote
        X = hcat(a, b, c, x)
        beta[1:4] .~ Normal.(0.0, 1.0)
        mu = X * beta
        y .~ Normal.(mu, 1.0)
    end
    data = (a = [1., 0., 0.], b = [0., 1., 0.], c = [0., 0., 1.],
        x = [0.6, 0.2, 0.9], y = [-0.1, 0.3, 1.0])
    X = hcat(data.a, data.b, data.c, data.x)
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    state = frozen_values(fit, :X)
    @test state.values.X === fit.columns[:X]
    @test state.values.X == X
    info = (type = Vector{Float64}, size = (3,))
    @test state.inputs == (; a = info, b = info, c = info, x = info)

    design = (; y = reverse(data.y))
    lowered = lower_rkppl(src, design; conditioned = (:y,), mod = @__MODULE__, frozen = state)
    built = build_kernel(fit)
    u = [0.2, -0.3, 0.5, 0.1]
    for replay in (bind_data(fit, design; frozen = state), bind_data(lowered, design))
        @test frozen_values(replay, :X) == state
        @test all(k -> !ReactiveKernelsPPL._supplied(replay.columns[k]), keys(state.inputs))
        @test build_kernel(replay).program == built.program
        @test Base.invokelatest(prepare_query(built, replay, :observations), u).y.location ≈ X * u
    end
    replay = bind_data(lowered, design)
    likelihood = prepare_query(built, replay, :likelihood)
    @test Base.invokelatest(likelihood, u) ≈ sum(logpdf.(Normal.(X * u, 1), design.y))

    # Supplied operands need not even have the fitted length. Clearing
    # the record restores the ordinary hcat on this binding's columns.
    @test bind_data(replay, (; design..., x = [9.])).columns[:X] == X
    changed = merge(data, (; x = -data.x))
    @test bind_data(replay, changed).columns[:X] == X
    @test bind_data(replay, changed; frozen = nothing).columns[:X] ==
        hcat(data.a, data.b, data.c, changed.x)
    # A frozen definition and a supplied column cannot both own the name.
    @test_throws ContractValidationError bind_data(replay, (; design..., X))
end

@testset "frozen definitions: a matrix operand also read directly" begin
    src = quote
        X = hcat(ones(length(x)), x, z)
        beta[1:3] .~ Normal.(0, 1)
        mu = X * beta .+ x
        y .~ Normal.(mu, 1)
    end
    data = (x = [1., 2., 3.], z = [4., 5., 6.], y = [0., 1., 0.])
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    state = frozen_values(fit, :X)
    @test keys(state.inputs) == (:x, :z)
    @test state.values.X == hcat(ones(3), data.x, data.z)
    # The independent x in mu still needs a value (bind_data contract).
    @test_throws ContractValidationError bind_data(fit, (; data.y); frozen = state)
    replay = bind_data(fit, (; data.y, x = -data.x); frozen = state)
    built = build_kernel(fit)
    u = [0.2, -0.3, 0.5]
    @test Base.invokelatest(prepare_query(built, replay, :observations), u).y.location ≈
        state.values.X * u .- data.x
    query = prepare_query(built, replay, (:mu,); inputs = (:x,))
    @test Base.invokelatest(query, u, data.z) ≈ state.values.X * u .+ data.z
end

center_of(X) = mean(X)

@testset "frozen definitions: a fit reading a value matrix" begin
    src = quote
        X = hcat(a, b)
        center = center_of(X)
        beta ~ Normal(center, 1)
        mu = beta .* x
        y .~ Normal.(mu, 1)
    end
    data = (a = [1., 3.], b = [2., 4.], x = [0., 1.], y = [1., 2.])
    fit = bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data)
    @test fit.columns[:X] == hcat(data.a, data.b)
    state = frozen_values(fit, :center)
    @test keys(state.inputs) == (:a, :b)
    @test state.values.center == mean(fit.columns[:X])
    replay = bind_data(fit, (; data.x, data.y); frozen = state)
    @test !ReactiveKernelsPPL._supplied(replay.columns[:X])
    @test size(replay.columns[:X]) == size(fit.columns[:X])
    built = build_kernel(fit)
    @test Base.invokelatest(prepare_query(built, replay, :prior), [0.25]) ==
        Base.invokelatest(prepare_query(built, fit, :prior), [0.25])
end

end
