module DefinitionArithmeticTests
using Test, Distributions, Enzyme, DifferentiationInterface, ReactiveKernelsPPL

const SCALAR_ALIAS = quote
    t ~ Normal()
    v = m + t
    y .~ Normal.(v, s)
end
const ARRAY_ALIAS = quote
    t ~ Normal()
    v = m + s
    y .~ Normal.(v .+ t, 1.0)
end

g3(a, b, c) = a + b * c

@testset "nested broadcasts in a parameter-dependent mean" begin
    initial = (; loc=[0.3, 0.1, -0.2], scale=[1.0, 2.0, 0.5],
        x=[0.3, 1.0, 0.6], y=[0.4, 1.1, 0.2])
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    u = [0.25, -0.4]
    for (inner, reference, reads_v2) in (
            (:(hypot.(loc, x)), d -> hypot.(d.loc, d.x), false),
            (:(g3.(loc, scale, x)), d -> g3.(d.loc, d.scale, d.x), false),
            (:(hypot.(loc, x) .+ scale), d -> hypot.(d.loc, d.x) .+ d.scale, false),
            (:(g3.(v[2], scale, x)), d -> g3.(u[2], d.scale, d.x), true))
        model = quote
            v[1:2] .~ Normal.(0.0, 1.0)
            m = v[1] .* $inner
            y .~ Normal.(m, 0.5)
        end
        plan = lower_rkppl(model, initial; conditioned=(:y,), mod=@__MODULE__)
        built = build_kernel(bind_data(plan, initial))
        programs = Expr[]
        for n in (3, 0, 1, 17)
            data = map(x -> x[mod1.(1:n, length(x))], initial)
            saved = deepcopy(data)
            bound = bind_data(plan, data)
            f = reference(data)
            m = u[1] .* f
            @test prepare_query(built, bound, (:m,))(u) ≈ m
            sampler = prepare_sampler(built, bound, u; backend)
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ sum(logpdf.(Normal(), u)) +
                sum(logpdf.(Normal.(m, 0.5), data.y))
            score = (data.y .- m) ./ 0.5^2
            @test gradient ≈ [sum(score .* f), reads_v2 ? u[1] * sum(score) : 0.0] .- u
            @test data == saved
            push!(programs, Base.remove_linenums!(kernel_expr(bound, built.layout)))
        end
        @test all(==(first(programs)), programs)
    end
end

@testset "ordinary arithmetic survives named definitions" begin
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    for namesonly in (true, false)
        initial = (;m=0.2, s=1.2, y=[0.1, 0.4])
        plan = lower_rkppl(SCALAR_ALIAS, namesonly ? keys(initial) : initial;
            conditioned=(:y,), mod=@__MODULE__)
        built = build_kernel(bind_data(plan, initial))
        expressions = Expr[]
        for n in (0, 1, 4, 17)
            data = (;m=-0.3, s=0.8, y=fill(0.5,n))
            saved = deepcopy(data)
            bound = bind_data(plan, data)
            u = [0.25]
            sampler = prepare_sampler(built, bound, u; backend)
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ logpdf(Normal(), only(u)) +
                sum(logpdf.(Normal(data.m + only(u), data.s), data.y))
            @test only(gradient) ≈ -only(u) + sum(data.y .- data.m .- only(u)) / data.s^2
            @test data == saved
            push!(expressions, Base.remove_linenums!(kernel_expr(bound, built.layout)))
        end
        @test all(==(first(expressions)), expressions)

        vectors = (;m=[0.1, 0.2], s=[0.3, 0.4], y=[0.5, 0.7])
        vector_plan = lower_rkppl(ARRAY_ALIAS, namesonly ? keys(vectors) : vectors;
            conditioned=(:y,), mod=@__MODULE__)
        vector_built = build_kernel(bind_data(vector_plan, vectors))
        programs = Expr[]
        for n in (0, 1, 4, 17)
            data = (;m=fill(0.1,n), s=fill(0.3,n), y=fill(0.5,n))
            saved = deepcopy(data)
            bound = bind_data(vector_plan, data)
            u = [0.25]
            sampler = prepare_sampler(vector_built, bound, u; backend)
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            expected = data.m + data.s
            @test value ≈ logpdf(Normal(), only(u)) +
                sum(logpdf.(Normal.(expected .+ only(u), 1.0), data.y))
            @test only(gradient) ≈ -only(u) + sum(data.y .- expected .- only(u))
            @test data == saved
            push!(programs, Base.remove_linenums!(kernel_expr(bound, vector_built.layout)))
        end
        @test all(==(first(programs)), programs)
        bad = merge(vectors, (;s=[0.3]))
        @test_throws DimensionMismatch bad.m + bad.s
        @test_throws ReactiveKernelsPPL.ContractValidationError bind_data(vector_plan, bad)
    end
end
end
