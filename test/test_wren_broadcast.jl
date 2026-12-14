module WrenBroadcastTests

using ReactiveKernelsPPL
using ReactiveKernelsPPL: wren_source, to_wren, TranslationError
using WrenCore: WrenCore, @wren
using WrenDists: WrenDists
using Test

@wren function positive_draws(m)
    x ~ WrenCore.independent(WrenDists.HalfNormal.(m, 1.0))
end

# The user's Julia-broadcasting rule applies to each constructor, including
# constructors inside dotted wrappers. A wrapper's dot cannot turn
# `Normal(m, s)` into `Normal.(m, s)`.
@testset "Wren translation preserves inner constructor broadcasting" begin
    scalar = @rkppl begin
        x[1:n] .~ Normal(m, 1.0)
    end
    truncated = @rkppl begin
        x[1:n] .~ truncated.(Normal(m, 1.0), 0, Inf)
    end
    restricted = @rkppl begin
        x[1:n] .~ restricted.(Normal(m, 1.0), 0, Inf)
    end
    dotted = @rkppl begin
        x[1:n] .~ truncated.(Normal.(m, 1.0), 0, Inf)
    end

    for n in (1, 3)
        means = fill(0.2, n)
        @test_throws MethodError WrenDists.Normal(means, 1.0)
        for model in (scalar, truncated, restricted)
            @test_throws TranslationError wren_source(model(; n, m = means))
            @test wren_source(model(; n, m = 0.2)) isa Expr
        end
        for model in (scalar, truncated)
            observed(m) = ReactiveKernelsPPL.condition(model; n, m, x = fill(0.5, n))
            @test_throws TranslationError wren_source(observed(means))
            @test wren_source(observed(0.2)) isa Expr
        end

        # The valid dotted spelling translates and evaluates the same density.
        values = fill(0.5, n)
        translated = to_wren(dotted(; n, m = means))
        expected = WrenCore.logjoint(positive_draws(means),
            WrenCore.VarNamedTuple(; x = values))
        actual = WrenCore.logjoint(translated, WrenCore.VarNamedTuple(; x = values))
        @test actual ≈ expected
    end
end

@rkppl broadcast_row(m, sc) = begin
    yy ~ Normal(m, sc)
    return yy
end
@rkppl broadcast_effect(x) = begin
    b ~ Normal(0, 1)
    return b * x
end

# `y .~ sm.(x, s)` is one call of the submodel per entry. Wren translation
# refuses it, naming the `@plate` spelling, rather than reading the submodel
# as a distribution.
@testset "a dotted submodel call is refused, not read as a distribution" begin
    x, y = [0.5, -1.0, 1.5], [1.0, 2.0, 1.5]
    refusal(model) = try
        wren_source(model)
        nothing
    catch err
        err isa TranslationError || rethrow()
        sprint(showerror, err)
    end
    observed = @rkppl begin
        s ~ Exponential(1)
        y .~ broadcast_row.(x, s)
    end
    latent = @rkppl begin
        z .~ broadcast_effect.(x)
        y .~ Normal.(z, 1)
    end
    # The authored model and its binding hold the dotted call; the lowered
    # plan holds the plate cells it lowers to.
    for (model, f) in ((observed, "broadcast_row"), (latent, "broadcast_effect")),
            translated in (model, model(; x), model(; x) | (; y))
        message = refusal(translated)
        @test message !== nothing
        @test occursin("`$(f == "broadcast_row" ? "y .~ broadcast_row.(x, s)" :
            "z .~ broadcast_effect.(x)")` broadcasts submodel `$f`", message)
        @test occursin("@plate for", message)
    end
    plate = @rkppl begin
        @plate for i in eachindex(x)
            z[i] ~ broadcast_effect(x[i])
        end
        y .~ Normal.(z, 1)
    end
    @test wren_source(plate(; x) | (; y)) isa Expr
end

end # module
