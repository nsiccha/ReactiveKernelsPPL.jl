# Binding a model leaves the caller's data as they are, so a definition writes
# only into arrays it makes itself. `@kernel` has the same rule (user decision
# `0tkx7cx` on ReactiveKernels).
module DefinitionWriteTests

using Test, ReactiveKernels, ReactiveKernelsPPL

call(f, args...) = Base.invokelatest(f, args...)

double!(x) = (x .*= 2; x)
total!(x) = (x .*= 2; (; total = sum(x)))

data() = (; x = [3.0, 1.0, 2.0], X = [1.0 2.0 3.0; 4.0 5.0 6.0], y = [0.5, -0.2, 0.1])
const NAMES = keys(data())

around(definitions, location) = Expr(:block,
    :(a ~ Normal(0, 1)), definitions..., :(y .~ Normal.($location, 1)))

@testset "a definition that writes into data is refused: $label" for (label, source) in (
        "a call" => around([:(dx = double!(x))], :(a .+ dx)),
        "data the model also reads" => around([:(dx = double!(x))], :(a .* x .+ dx)),
        "inside an expression" => around([:(dx = 1 .+ double!(x))], :(a .+ dx)),
        "a record" => around([:(s = total!(x))], :(a + s.total)),
        "one of Julia's functions" => around([:(dx = sort!(x))], :(a .+ dx)),
        "a view" => around([:(s = sum(double!(view(x, 1:2))))], :(a + s)),
        "a second name" => around([:(z = x), :(dx = double!(z))], :(a .+ dx)),
        "another definition" => around([:(z = x .+ 1), :(dx = double!(z))], :(a .+ dx)),
        "an argument of a law" => around([], :(a .+ double!(x))),
        "a function passed on" => around([:(s = sum(map(v -> sum(double!(v)), eachcol(X))))],
            :(a + s)),
        "a plate cell" => quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                m = sum(double!(view(X, :, i)))
                y[i] ~ Normal(a + m, 1)
            end
        end,
        "a definition a plate reads per index" => quote
            a ~ Normal(0, 1)
            dx = double!(x)
            @plate for i in eachindex(y)
                m = dx[i] * a
                y[i] ~ Normal(m, 1)
            end
        end)
    values = data()
    # From the names of the data, and from their values.
    @test_throws ContractValidationError lower_rkppl(source, NAMES;
        conditioned = (:y,), mod = @__MODULE__)
    @test_throws ContractValidationError lower_rkppl(source, values;
        conditioned = (:y,), mod = @__MODULE__)
    @test values == data()
end

@testset "the message names the definition, the array and the remedy" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        dx = double!(x)
        y .~ Normal.(a .+ dx, 1)
    end
    values = data()
    err = try
        model(; values.x) | (; values.y)
    catch e
        e
    end
    @test err isa ContractValidationError
    text = sprint(showerror, err)
    @test occursin("[dx]", text) && occursin("writes into `x`", text)
    @test occursin("f!(copy(x))", text)
    @test values == data()
end

@testset "a definition of a parameter follows the same rule" begin
    source = quote
        b[1:3] .~ Normal.(0, 1)
        m = double!(b)
        y .~ Normal.(m, 1)
    end
    @test_throws ContractValidationError lower_rkppl(source, NAMES;
        conditioned = (:y,), mod = @__MODULE__)
end

@testset "a definition may write into an array it makes: $label" for (label, definition, want) in (
        ("a copy", :(dx = double!(copy(x))), x -> 2x),
        ("a computed array", :(dx = double!(x .+ 1)), x -> 2(x .+ 1)),
        ("a local of a block", :(dx = begin
            c = copy(x)
            double!(c)
        end), x -> 2x),
        ("one of Julia's functions", :(dx = sort!(copy(x))), sort))
    plan = lower_rkppl(around([definition], :(a .+ dx)), NAMES;
        conditioned = (:y,), mod = @__MODULE__)
    values = data()
    for x in (values.x, [5.0, 7.0, 6.0])
        given = merge(values, (; x))
        saved = deepcopy(given)
        bound = bind_data(plan, given)
        query = prepare_query(build_kernel(bound), bound, (:dx,))
        @test call(query, [0.3]) == want(saved.x)
        @test given == saved
    end
end

end # module
