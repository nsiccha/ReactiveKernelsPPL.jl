module PlateLawShapeTests

using Test, ReactiveKernelsPPL
const PPL = ReactiveKernelsPPL

score(y, mu) = -abs2(y - mu)
Categorical(p::AbstractMatrix) = LogDensity(score, p[1, 1])

@testset "Only the built-in Categorical requires a probability vector" begin
    # A caller's constructor can take a matrix, even with the same name.
    # Julia has no such method for the built-in law (decision 0qvzfus).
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

@testset "A late column can change the broadcast shape inside a plate" begin
    model = quote
        offset ~ Normal(0, 1)
        @plate for row in eachindex(response)
            response[row] .~ Normal.(offset .+ left[row] .+ right[row] .+ shift[row], scale[row])
        end
    end
    column() = [[1.0], [1.0], [1.0]]
    data = (; response=column(), left=column(), right=column(), shift=column(), scale=column())
    plan = lower_rkppl(model, data; mod=@__MODULE__, conditioned=(:response,))
    @test bind_data(plan, data) !== nothing
    wide = merge(data, (; scale=[[1.0], [1.0, 2.0], [1.0]]))
    @test_throws "larger than its left side" bind_data(plan, wide)
end

function last_checked(specs, rows, present=nothing)
    locals = Dict{Symbol,Any}()
    cell = PPL._ShapeCellLookup(:row, 0, locals, nothing)
    complete = Ref(true)
    prepared = isnothing(present) ? () : (PPL._ShapeColumn(:value, rows, present),)
    keys, probe = PPL._shape_key_buffers(specs)
    PPL._shape_walk_keyed!(keys, probe, rows, locals, cell, prepared, @__MODULE__,
        Set{Symbol}(), complete)
    return cell.value, complete[]
end

@testset "Only complete, keyable rows verify a plate shape" begin
    direct = PPL._ShapeDirectKey
    specs = PPL._ShapeCellKey[direct([[1], [2], [3], [4]])]
    @test last_checked(specs, 2:4, [false, true, true]) == (3, false)
    push!(specs, direct(Any[1, 1, sin, sin]))
    @test last_checked(specs, 1:4) == (4, true)

    varied = [ones(mod1(row, 32)) for row in 1:64]
    @test last_checked(PPL._ShapeCellKey[direct(varied)], 1:64) == (32, true)

    mixed = PPL._ShapeCellKey[direct(fill(ones(1), 4)),
        PPL._ShapeIndirectKey([ones(1), ones(2)], [1, 2, 1, 2]),
        PPL._ShapeSliceRangeKey(1:2, 1, [1, 1, 2, 1])]
    @test last_checked(mixed, 1:4) == (3, true)
    push!(mixed, direct(fill(ones(1, 1), 4)), direct(fill(ones(Int, 1), 4)))
    @test last_checked(mixed, 1:4) == (3, true)
end

@testset "Repeated shapes use width-independent specialization and reusable storage" begin
    columns(width) = PPL._ShapeCellKey[
        PPL._ShapeDirectKey(fill(zeros(slot), 4096)) for slot in 1:width]
    @test typeof(PPL._shape_key_buffers(columns(4))) === typeof(PPL._shape_key_buffers(columns(64)))
    mixed = PPL._ShapeCellKey[PPL._ShapeDirectKey(fill(ones(element, 2), 4096))
        for element in (Float64, Float32, Int, Int16, UInt8)]
    for specs in (columns(4), columns(5), columns(64), mixed)
        @test last_checked(specs, 1:4096) == (1, true)
        small = @allocated last_checked(specs, 1:512)
        large = @allocated last_checked(specs, 1:4096)
        @test large <= small + 4096
    end
end

end
