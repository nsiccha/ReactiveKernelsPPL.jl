module PlateLocalNameTests

using ReactiveKernelsPPL, Distributions, Test

# A name a `@plate` cell assigns for itself (`t = …`) that the enclosing
# program defines too. In Julia both are one variable, which the loop
# rebinds. The values are kept apart where nothing can see the difference,
# and refused where something would: the user decided that a name has one
# definition above its first read (`1c6l3c5`) and that syntax in a model
# means what it means in Julia (`0qvzfus`).

const X = [0.3, 0.5, -0.2]
const Y = [-0.1, 0.8, 0.2]

function density(model, u; inputs = (; x = X), observed = (; y = Y))
    plan = model(; inputs...) | observed
    built = build_kernel(plan)
    @test built.layout.total == length(u)
    return Base.invokelatest(prepare_query(built, plan, :sampler), u)
end
lower(model; inputs = (; x = X), observed = (; y = Y)) = bind_data(model(; inputs...) | observed)

# `a ~ Normal(0, 1)` and `s ~ Exponential(1)` at `u`, with `s`'s log Jacobian.
base(a, s) = logpdf(Normal(), a) + logpdf(Exponential(), s) + log(s)

@rkppl own_name_child(x) = begin
    b ~ Normal(0, 2)
    @plate for i in eachindex(x)
        t = b * x[i]
        c[i] = t + 1
    end
    t = b * 5
    return c .+ t
end

@testset "a name defined after the loop is another value" begin
    a, s = 0.1, exp(0.2)
    cell = sum(logpdf.(Normal.(a .+ X, s), Y))
    definition = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            t = a + x[i]
            y[i] ~ Normal(t, s)
        end
        t = a * 3
        z ~ Normal(t, s)
    end
    @test density(definition, [0.1, 0.2]; observed = (; y = Y, z = 0.4)) ≈
        base(a, s) + cell + logpdf(Normal(3a, s), 0.4)
    # A dotted cell, and a definition that reads only data.
    data_only = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            t = a .+ x[i]
            y[i] ~ Normal.(t, s)
        end
        t = 2 .* x
        z .~ Normal.(t, s)
    end
    @test density(data_only, [0.1, 0.2]; observed = (; y = Y, z = X)) ≈
        base(a, s) + cell + sum(logpdf.(Normal.(2 .* X, s), X))
    parameter = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            t = a + x[i]
            y[i] ~ Normal(t, s)
        end
        t ~ Normal(a, 2)
        seen ~ Normal(t, s)
    end
    # The observation `seen` reads the sampled `t`, which makes it a parameter.
    @test density(parameter, [0.1, 0.2, 0.3]; observed = (; y = Y, seen = 0.4)) ≈
        base(a, s) + cell + logpdf(Normal(a, 2), 0.3) + logpdf(Normal(0.3, s), 0.4)
    output = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            t = a + x[i]
            y[i] ~ Normal(t, s)
        end
        @plate for i in eachindex(x)
            t[i] = a * x[i]
        end
        z .~ Normal.(t, s)
    end
    @test density(output, [0.1, 0.2]; observed = (; y = Y, z = X)) ≈
        base(a, s) + cell + sum(logpdf.(Normal.(a .* X, s), X))
    # A submodel's body is a scope of its own, with the same rule inside it.
    submodel = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        t = a * 2
        m ~ own_name_child(x)
        y .~ Normal.(m .+ t, s)
    end
    b = 0.3
    @test density(submodel, [0.1, 0.2, 0.3]) ≈ base(a, s) + logpdf(Normal(0, 2), b) +
        sum(logpdf.(Normal.(b .* X .+ 1 .+ 5b .+ 2a, s), Y))
    # The cell's value is not listed under a spelling the author never wrote.
    plan = definition(; x = X) | (; y = Y, z = 0.4)
    @test [r.name for r in authored_values(build_kernel(plan), plan)] == [:a, :s, :t]
end

@testset "a name defined above the loop is refused" begin
    # refused: single assignment; the loop would rebind a model-level output (`1c6l3c5`).
    definition = @rkppl begin
        a ~ Normal(0, 1)
        t = a * 3
        @plate for i in eachindex(y)
            t = a + x[i]
            y[i] ~ Normal(t, 1)
        end
    end
    @test_throws "single assignment: `t` is defined at line" lower(definition)
    # refused: the same for a parameter the loop would replace.
    parameter = @rkppl begin
        a ~ Normal(0, 1)
        t ~ Normal(0, 1)
        @plate for i in eachindex(y)
            t = a + x[i]
            y[i] ~ Normal(t, 1)
        end
    end
    @test_throws "single assignment: `t` is defined at line" lower(parameter)
    # refused: a data-only definition is no bound data, so the message names the definition.
    data_only = @rkppl begin
        a ~ Normal(0, 1)
        t = 2 .* x
        @plate for i in eachindex(y)
            t = a + x[i]
            y[i] ~ Normal(t, 1)
        end
    end
    @test_throws "single assignment: `t` is defined at line" lower(data_only)
end

@testset "a read after the loop is refused" begin
    # refused: Julia reads the last cell's value here, and `t` has no definition yet.
    between = @rkppl begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            t = a + x[i]
            y[i] ~ Normal(t, 1)
        end
        q = t * 2
        t = a * 3
        z ~ Normal(q, 1)
    end
    @test_throws "after the `@plate` cell at line" lower(between; observed = (; y = Y, z = 0.1))
    inputs = (; x = [0.3, 0.5], xx = [[0.3, 0.5], [-0.2]])
    yy = [[0.1, 0.2], [0.4]]
    # refused: the inner loop rebinds the cell's `t`; the cell's own value gave another density.
    nested_read = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(yy)
            t = a * x[i]
            @plate for j in eachindex(yy[i])
                t = a + xx[i][j]
                yy[i][j] ~ Normal(t, s)
            end
            z[i] ~ Normal(t, s)
        end
    end
    @test_throws "after the `@plate` cell at line" lower(nested_read; inputs,
        observed = (; yy, z = [0.7, -0.6]))
    # With no later read, the inner loop's value is the only one seen.
    nested = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(yy)
            t = a * x[i]
            c[i] = t + 1
            @plate for j in eachindex(yy[i])
                t = a + xx[i][j]
                yy[i][j] ~ Normal(t, s)
            end
        end
        z .~ Normal.(c, s)
    end
    a, s = 0.1, exp(0.2)
    @test density(nested, [0.1, 0.2]; inputs, observed = (; yy, z = [0.7, -0.6])) ≈
        base(a, s) + sum(logpdf(Normal(a + inputs.xx[i][j], s), yy[i][j])
            for i in 1:2 for j in eachindex(yy[i])) +
        sum(logpdf.(Normal.(a .* inputs.x .+ 1, s), [0.7, -0.6]))
end

@testset "a second loop's name keeps a NamedTuple key of that spelling" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(x)
            t = a * x[i]
            c[i] = t + 1
        end
        @plate for i in eachindex(y)
            p = (t = a, u = x[i])
            t = p.t * p.u
            y[i] ~ Normal(t + c[i], s)
        end
    end
    a, s = 0.1, exp(0.2)
    @test density(model, [0.1, 0.2]) ≈ base(a, s) + sum(logpdf.(Normal.(2a .* X .+ 1, s), Y))
end

end
