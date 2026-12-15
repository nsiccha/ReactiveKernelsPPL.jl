module PlateLawShapeTests

using Test, ReactiveKernelsPPL

score(y, mu) = -abs2(y - mu)
Categorical(p::AbstractMatrix) = LogDensity(score, p[1, 1])

@testset "Only the built-in Categorical requires a probability vector" begin
    # A caller's constructor can take a matrix, even with the same name.
    # Julia has no such method for the built-in law (decision 0qvzfus).
    PPL = ReactiveKernelsPPL
    p = [0.2 0.8; 0.3 0.7]
    function arguments(head)
        rhs = :($head.(Ref(p)))
        node = PPL._shape_prepare_law_args(rhs, @__MODULE__, Set([:p]), Set{Symbol}())
        @test node.head === head
        PPL._shape_eval_law_args(node, rhs, nothing, _ -> p, Ref(true))
    end
    @test only(arguments(GlobalRef(@__MODULE__, :Categorical)))[] === p
    @test only(arguments(:(PlateLawShapeTests.Categorical)))[] === p
    @test_throws "passes a matrix as the probabilities" arguments(:Categorical)
end

@testset "A dotted plate observation keeps its caller's constructor" begin
    data = (; y=[[1.0, 3.0], [2.0], Float64[]], x=[[2.0, 1.0], [2.5], Float64[]])
    # Expanded submodels carry the defining module for both bindings.
    law = GlobalRef(@__MODULE__, :LogDensity)
    density = GlobalRef(@__MODULE__, :score)
    model = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] .~ $law.($density, a .+ x[i])
        end
    end
    plan = lower_rkppl(model, data; mod=@__MODULE__, conditioned=(:y,))
    bound = bind_data(plan, data)
    query = prepare_query(build_kernel(bound), bound, :likelihood)
    @test Base.invokelatest(query, [0.5]) ≈ sum(sum(score.(y, 0.5 .+ x))
        for (y, x) in zip(data.y, data.x))

    # Only the middle row would expand the response (decision 0ydpxx9).
    wide = merge(data, (; x=[data.x[1], [2.5, 3.0], data.x[3]]))
    @test_throws "larger than its left side" bind_data(plan, wide)
end

end
