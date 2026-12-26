# A model leaves the caller's data and draws as they are, so its statements write
# only into arrays they make themselves. `@kernel` has the same rule (user
# decision `0tkx7cx` on ReactiveKernels).
module DefinitionWriteTests

using Test, Random, ReactiveKernels, ReactiveKernelsPPL
using LinearAlgebra: lmul!
using ReactiveKernelsPPL: SurfaceLoweringError

call(f, args...) = Base.invokelatest(f, args...)

double!(x) = (x .*= 2; x)
total!(x) = (x .*= 2; (; total = sum(x)))
count!(x) = (x .*= 2; length(x))

data() = (; x = [3.0, 1.0, 2.0], X = [1.0 2.0 3.0; 4.0 5.0 6.0],
    rows = [[1.0, 2.0], [3.0], [4.0, 5.0]], y = [0.5, -0.2, 0.1])
const NAMES = keys(data())

around(definitions, location) = Expr(:block,
    :(a ~ Normal(0, 1)), definitions..., :(y .~ Normal.($location, 1)))

function message(f)
    try
        f()
    catch e
        e isa SurfaceLoweringError || rethrow()
        return sprint(showerror, e)
    end
    return "nothing was refused"
end

@testset "a statement that writes into data is refused: $label" for (label, name, source) in (
        ("a call", :x, around([:(dx = double!(x))], :(a .+ dx))),
        ("data the model also reads", :x, around([:(dx = double!(x))], :(a .* x .+ dx))),
        ("inside an expression", :x, around([:(dx = 1 .+ double!(x))], :(a .+ dx))),
        ("a record", :x, around([:(s = total!(x))], :(a + s.total))),
        ("one of Julia's functions", :x, around([:(dx = sort!(x))], :(a .+ dx))),
        ("a view", :x, around([:(s = sum(double!(view(x, 1:2))))], :(a + s))),
        ("a second name", :z, around([:(z = x), :(dx = double!(z))], :(a .+ dx))),
        ("another definition", :z, around([:(z = x .+ 1), :(dx = double!(z))], :(a .+ dx))),
        ("an argument of a law", :x, around([], :(a .+ double!(x)))),
        ("a function passed on", :X,
            around([:(s = sum(map(sum, map(double!, eachcol(X)))))], :(a + s))),
        ("an anonymous function", :X,
            around([:(s = sum(map(v -> sum(double!(v)), eachcol(X))))], :(a + s))),
        ("a prior", :x, quote
            a ~ Normal(sum(double!(x)), 1)
            y .~ Normal.(a, 1)
        end),
        ("the size of an array", :x, quote
            b[1:count!(x)] .~ Normal.(0, 1)
            y .~ Normal.(b, 1)
        end),
        ("a sampled array", :b, quote
            b[1:3] .~ Normal.(0, 1)
            m = double!(b)
            y .~ Normal.(m, 1)
        end),
        ("a view in a plate cell", :X, quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                m = sum(double!(view(X, :, i)))
                y[i] ~ Normal(a + m, 1)
            end
        end),
        ("an entry in a plate cell", :rows, quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                y[i] ~ Normal(a + sum(double!(rows[i])), 1)
            end
        end),
        ("the range of a plate", :x, quote
            a ~ Normal(0, 1)
            @plate for i in 1:count!(x)
                y[i] ~ Normal(a, 1)
            end
        end),
        ("a step of a recurrence", :x, quote
            s ~ Exponential(1)
            @scan begin
                h[1] = 0.1
                for t in 2:length(y)
                    h[t] = 0.5 * h[t - 1] + sum(double!(x)) * s
                end
            end
            y .~ Normal.(h, 1)
        end),
        ("a definition a plate reads per index", :x, quote
            a ~ Normal(0, 1)
            dx = double!(x)
            @plate for i in eachindex(y)
                m = dx[i] * a
                y[i] ~ Normal(m, 1)
            end
        end))
    values = data()
    # From the names of the data, and from their values.
    for given in (NAMES, values)
        text = message(() -> lower_rkppl(source, given; conditioned = (:y,), mod = @__MODULE__))
        @test occursin("writes into `$name`", text)
    end
    @test values == data()
end

@testset "a model call names the statement and the remedy" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        dx = double!(x)
        y .~ Normal.(a .+ dx, 1)
    end
    values = data()
    text = message(() -> bind_data(model(; values.x) | (; values.y)))
    @test occursin("`dx = double!(x)` writes into `x`", text)
    @test occursin("f!(copy(x))", text)
    @test values == data()
end

@testset "a function bound at run time" begin
    # No global helper! and no ! in the closure's own name. Both the direct
    # call and the callback must be checked before binding evaluates them.
    @test !isdefined(@__MODULE__, :helper!)
    bindings = (; helper! = v -> double!(v))
    direct = RKPPLModel(around([:(dx = helper!(x))], :(a .+ dx)); mod = @__MODULE__, bindings)
    values = data()
    @test occursin("writes into `x`", message(() -> direct(; values.x) | (; values.y)))
    @test values == data()

    mapped(definition, bindings) = RKPPLModel(around([definition], :(a + s));
        mod = @__MODULE__, bindings)
    passed = mapped(:(s = sum(map(sum, map(helper!, eachcol(X))))), bindings)
    @test occursin("writes into `X`", message(() -> passed(; values.X) | (; values.y)))
    @test values == data()

    # lmul! writes into its second argument. The name alone cannot tell us that.
    scaled = mapped(:(s = sum(map(sum, map(helper!, x, eachcol(X))))), (; helper! = lmul!))
    @test occursin("writes into `X`", message(() -> scaled(; values.x, values.X) | (; values.y)))
    @test values == data()

    # A binding without ! can name a writer even when no other writer
    # appears in the statement. Binding must leave the caller's data intact.
    for (writer, total) in ((double!, 2sum(values.x)), (sort!, sum(values.x)))
        alias = mapped(:(s = sum(scale(x))), (; scale = writer))
        @test occursin("writes into `x`", message(() -> alias(; values.x) | (; values.y)))
        @test values == data()

        copied = mapped(:(s = sum(scale(copy(x)))), (; scale = writer))
        @test (copied(; values.x) | (; values.y)).columns[:s] == total
        @test values == data()
    end

    through_view = mapped(:(s = sum(scale(2.0, view(x, 1:2)))), (; scale = lmul!))
    @test occursin("writes into `x`", message(() -> through_view(; values.x) | (; values.y)))
    @test values == data()

    callback = mapped(:(s = sum(map(sum, map(scale, eachcol(X))))), (; scale = double!))
    @test occursin("writes into `X`", message(() -> callback(; values.X) | (; values.y)))
    @test values == data()

    pure = mapped(:(s = sum(scale(x))), (; scale = reverse))
    @test (pure(; values.x) | (; values.y)).columns[:s] == sum(values.x)
    @test values == data()

    # Resolving helper! must leave the other function's own name visible.
    mixed = mapped(:(s = sum(helper!(copy(x))) + sum(scale(x))), (; bindings..., scale = double!))
    @test occursin("writes into `x`", message(() -> mixed(; values.x) | (; values.y)))
    @test values == data()

    copies = mapped(:(s = sum(map(sum, map(helper!, eachcol(copy(X)))))), bindings)
    bound = copies(; values.X) | (; values.y)
    @test bound.columns[:s] == 2sum(values.X)
    @test values == data()
end

@testset "a generated quantity leaves a supplied draw unchanged" begin
    writes = @rkppl begin
        z[1:3] .~ Normal.(0, 1)
        w = double!(z)
    end
    @test occursin("writes into `z`", message(() -> prepare_generated(writes(), (:z, :w))))
    copies = @rkppl begin
        z[1:3] .~ Normal.(0, 1)
        w = double!(copy(z))
    end
    z = [1.0, 2.0, 3.0]
    drawn = call(prepare_generated(copies(), (:z, :w)), (; z), Xoshiro(1))
    @test drawn.w == [2.0, 4.0, 6.0]
    @test z == [1.0, 2.0, 3.0]

    generated(definition) = RKPPLModel(quote
        z[1:3] .~ Normal.(0, 1)
        $definition
    end; mod = @__MODULE__, bindings = (; scale = double!))
    alias = generated(:(w = scale(z)))
    @test occursin("writes into `z`", message(() -> prepare_generated(alias(), (:z, :w))))
    copied = generated(:(w = scale(copy(z))))
    drawn = call(prepare_generated(copied(), (:z, :w)), (; z), Xoshiro(1))
    @test drawn.w == [2.0, 4.0, 6.0]
    @test z == [1.0, 2.0, 3.0]
end

@testset "a statement may write into an array it makes: $label" for (label, definition, want) in (
        ("a copy", :(dx = double!(copy(x))), x -> 2x),
        ("a computed array", :(dx = double!(x .+ 1)), x -> 2(x .+ 1)),
        ("copies in an anonymous function", :(dx = map(i -> sum(double!(copy(x))), 1:3)),
            x -> fill(2sum(x), 3)),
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
