module ProgramMatchesTests
using ReactiveKernels, ReactiveKernelsPPL, Test

@testset "compare programs before choosing a query" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .+ x, 1)
    end
    data = (; x = [0.2, 0.4, 0.8], y = [1, 2, 3])
    plan = lower_rkppl(model, data; conditioned = (:y,))
    fit = bind_data(plan, data)
    built = build_kernel(fit)
    @test program_matches(built, fit)
    @test program_matches(built, bind_data(fit, (; x = [1.5], y = [4])))

    # Omitted y takes its type from the recorded integer argument. Sharing
    # the program allows prediction but cannot provide data for a score.
    x = [-0.5, 0.5]
    design = bind_data(fit, (; x))
    @test !ReactiveKernelsPPL._checked_program(design, built.program)
    @test program_matches(built, design)
    @test ReactiveKernelsPPL._checked_program(design, built.program)
    @test program_matches(built, design)
    obs = prepare_query(built, design, :observations)
    @test obs([0.25]).y.location ≈ 0.25 .+ x
    @test_throws r"leaves .*`y`.* absent" prepare_query(built, design, :likelihood)

    changed = bind_data(fit, (; x, y = [1.0, 2.0]))
    @test program_matches(built, changed) === false
    @test !ReactiveKernelsPPL._checked_program(changed, built.program)
    @test_throws "First difference, in the data arguments" prepare_query(built, changed, :prior)
    @test program_matches(build_kernel(changed), changed)

    # Neither an unbound plan nor an external graph supplies a pair of
    # programs to compare. Query preparation still accepts the external graph.
    @test_throws ContractValidationError program_matches(built, plan)
    external = (; built.spec, built.layout)
    @test_throws ContractValidationError program_matches(external, fit)
    @test prepare_query(external, fit, :observations)([0.25]).y.location ≈ 0.25 .+ data.x
end

@testset "a validation error during comparison is not a mismatch" begin
    src = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(x)
            y[i] .~ Normal.(a .* x[i], 1)
        end
    end
    data = (; x = [[0.1, 0.2], [0.3]])
    plan = lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__)
    bind(rank) = bind_data(plan, data; response_cell_ranks = (y = rank,))
    built = build_kernel(bind(1))
    @test program_matches(built, bind(1))
    wrong = bind(2)
    @test_throws "declared cell rank 2" program_matches(built, wrong)
    @test_throws "declared cell rank 2" prepare_query(built, wrong, :prior)
end

@kernel twice(x::Float64) = begin
    y = x + x
    return y
end

@testset "model forwarding and a changed child kernel" begin
    prior = @rkppl begin
        a ~ Normal(0, 1)
    end
    built = build_kernel(prior)
    @test program_matches(built, prior)
    @test program_matches(built, prior())

    child = deepcopy(twice)
    model = RKPPLModel(quote
        a ~ Normal(0, 1)
        mu = helper(a)
        y ~ Normal(mu, 1)
    end; mod = @__MODULE__, bindings = (; helper = child))
    plan = model() | (; y = 0.7)
    built = build_kernel(plan)
    @test program_matches(built, plan)
    ReactiveKernels.input_check!(child, :x, isfinite, :x)
    @test !program_matches(built, plan)
    @test_throws "First difference" prepare_query(built, plan, :sampler)
    @test program_matches(build_kernel(plan), plan)
end
end
