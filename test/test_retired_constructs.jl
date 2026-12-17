using Distributions, ReactiveKernelsPPL, Test

@testset "retired implicit shrinkage declarations explain the replacement" begin
    # USER ownership mapping 15rhwoy/1f0k9oz: BRM owns these models;
    # their implicit coefficient allocation no longer belongs to the PPL.
    for (ast, model) in (
            (quote
                R2 ~ Beta(1, 1)
                phi ~ Dirichlet([1.0])
                mu = a .+ b .* x
                r2d2(mu, R2, phi)
                y .~ Normal.(mu, 1)
            end, "r2d2_coefs"),
            (quote
                a ~ Normal(0, 1)
                b ~ Horseshoe()
                mu = a .+ b .* x
                y .~ Normal.(mu, 1)
            end, "horseshoe_coefs"))
        err = try
            lower_rkppl(ast, (:x, :y); mod = ReactiveKernelsPPL,
                conditioned = (:y,))
            nothing
        catch error
            error
        end
        @test err isa SurfaceLoweringError
        message = sprint(showerror, err)
        @test occursin("retired", message)
        @test occursin("priors", message)
        @test occursin("BayesianRegressionModels.rkppl_model(:$model)", message)
    end
end

@testset "retired producer catalogue points to its owner" begin
    for name in ReactiveKernelsPPL._RETIRED_MODEL_HEADS
        ast = Expr(:block, Expr(:call, :~, :q, Expr(:call, name)))
        err = try
            lower_rkppl(ast, (); mod = ReactiveKernelsPPL)
            nothing
        catch error
            error
        end
        @test err isa SurfaceLoweringError
        @test occursin("BayesianRegressionModels.rkppl_model(:$name)",
            sprint(showerror, err))
        @test !isdefined(ReactiveKernelsPPL, name)
    end
end

module RetiredCatalogueCaller
using ReactiveKernelsPPL
@rkppl horseshoe_coefs(x) = begin
    b ~ Normal(0, 3)
    return b .* x
end
monotonic(x) = x .+ 0.5
mo(x) = x .+ 0.1
linear_pk_read_locs(x) = x .+ 0.2
tps_basis(x) = x .+ 0.2
@rkppl varying_effect(x) = begin
    b ~ Normal(0, 2)
    return b .* x
end
end

@testset "adopted statistical preparation helpers point to their owner" begin
    for name in ReactiveKernelsPPL._RETIRED_PREPARATION_HEADS
        err = try
            lower_rkppl(Expr(:block, Expr(:(=), :q, Expr(:call, name))), ();
                mod = ReactiveKernelsPPL)
            nothing
        catch error
            error
        end
        @test err isa SurfaceLoweringError
        @test occursin("BayesianRegressionModels.StatisticalPreparation",
            sprint(showerror, err))
        @test !isdefined(ReactiveKernelsPPL, name)
    end
    p = lower_rkppl(quote
        a ~ Normal(0, 1)
        m = tps_basis(x)
        y .~ Normal.(a .+ m, 1)
    end, (:x, :y); mod = RetiredCatalogueCaller, conditioned = (:y,))
    bound = bind_data(p, Dict(:x => [0.2, 0.4], :y => [0.3, -0.1]))
    built = build_kernel(bound)
    @test coordinate_names(built.layout) == [:a]
    @test Base.invokelatest(prepare_query(built, bound, :sampler), [0.1]) ≈
        logpdf(Normal(), 0.1) + sum(logpdf.(Normal.([0.5, 0.7], 1), [0.3, -0.1]))
end

@testset "retired catalogue spellings remain caller-owned bindings" begin
    p = lower_rkppl(quote
        q ~ horseshoe_coefs(x)
        m = monotonic(q)
        y .~ Normal.(m, 1)
    end, (:x, :y); mod = RetiredCatalogueCaller, conditioned = (:y,))
    bound = bind_data(p, Dict(:x => [0.2, 0.4], :y => [0.3, -0.1]))
    @test coordinate_names(build_kernel(bound).layout) == [Symbol("q.b")]
    p = lower_rkppl(quote
        a ~ Normal(0, 1)
        m = linear_pk_read_locs(x)
        y .~ Normal.(a .+ m, 1)
    end, (:x, :y); mod = RetiredCatalogueCaller, conditioned = (:y,))
    bound = bind_data(p, Dict(:x => [0.2, 0.4], :y => [0.3, -0.1]))
    built = build_kernel(bound)
    @test coordinate_names(built.layout) == [:a]
    @test Base.invokelatest(prepare_query(built, bound, :sampler), [0.1]) ≈
        logpdf(Normal(), 0.1) + sum(logpdf.(Normal.([0.5, 0.7], 1), [0.3, -0.1]))
    p = lower_rkppl(quote
        q ~ varying_effect(x)
        m = mo(q)
        y .~ Normal.(m, 1)
    end, (:x, :y); mod = RetiredCatalogueCaller, conditioned = (:y,))
    bound = bind_data(p, Dict(:x => [0.2, 0.4], :y => [0.3, -0.1]))
    @test coordinate_names(build_kernel(bound).layout) == [Symbol("q.b")]
end

@testset "retired implicit statistical constructs explain ordinary replacement" begin
    for (name, replacement) in ReactiveKernelsPPL._RETIRED_CONSTRUCT_MODELS
        ast = name in (:varying_effect, :varying_draws, :varying_slice) ?
            Expr(:block, Expr(:call, :~, :q, Expr(:call, name))) :
            Expr(:block, Expr(:(=), :q, Expr(:call, name)))
        err = try
            lower_rkppl(ast, (); mod = ReactiveKernelsPPL)
            nothing
        catch error
            error
        end
        @test err isa SurfaceLoweringError
        @test occursin("retired", sprint(showerror, err))
        @test occursin("BayesianRegressionModels.rkppl_model(:$replacement)",
            sprint(showerror, err))
    end
    for name in (:spline_basis, :hsgp_basis)
        ast = Expr(:block, Expr(:call, name, QuoteNode(:basis), :x))
        err = try
            lower_rkppl(ast, (:x,); mod = ReactiveKernelsPPL)
            nothing
        catch error
            error
        end
        @test err isa SurfaceLoweringError
        @test occursin("explicit priors", sprint(showerror, err))
    end
end

@testset "adopted PK helpers and legacy panel syntax name replacements" begin
    for name in ReactiveKernelsPPL._RETIRED_PK_HEADS
        err = try
            lower_rkppl(Expr(:block, Expr(:(=), :q, Expr(:call, name))), ();
                mod = ReactiveKernelsPPL)
            nothing
        catch error
            error
        end
        @test err isa SurfaceLoweringError
        @test occursin("downstream", sprint(showerror, err))
        @test !isdefined(ReactiveKernelsPPL, name)
    end
    for ast in (quote
            q ~ plate(x, y; subjects = N) do xx, yy
                yy .~ Normal.(xx, 1)
                xx
            end
        end, quote
            @plate q for i in 1:N
                y .~ Normal.(x, 1)
                x
            end
        end)
        err = try
            lower_rkppl(ast, (:x, :y); mod = ReactiveKernelsPPL,
                conditioned = (:y,))
            nothing
        catch error
            error
        end
        @test err isa SurfaceLoweringError
        @test occursin("retired", sprint(showerror, err))
        @test occursin("@plate for", sprint(showerror, err))
    end
end

# An authored `plate(...) do` is retired in model and submodel bodies
# (rkppl-use §13) in every spelling that names ReactiveKernels' `plate`:
# lowering refuses it and names the replacements, before anything is built.
# A qualified `ReactiveKernels.plate(...) do` used to build and fail only when
# evaluated, with a `MethodError` from a generated closure, and a `GlobalRef`
# lowered as a generated plate column (snag rkppl-retired-pl-1e933427).
module RetiredPlateDo
using Distributions, ReactiveKernels, ReactiveKernelsPPL
const RK = ReactiveKernels
module Helpers
plate(f, xs) = map(f, xs)
end
# The reported walk, written in a submodel body.
@rkppl qualified_walk(e, sigma, rows) = begin
    walk = ReactiveKernels.plate(rows) do r
        path = ReactiveKernels.scan(e[r]; init = 0.0) do d, x
            next = d + sigma * x
            return (next, next)
        end
        path
    end
    return walk
end
@rkppl bare_walk(e, sigma, rows) = begin
    walk = plate(rows) do r
        sigma .* e[r]
    end
    return walk
end
@rkppl aliased_walk(e, sigma, rows) = begin
    walk = RK.plate(rows) do r
        sigma .* e[r]
    end
    return walk
end
# The replacement: the same walk as a caller-owned function.
@kernel kernel_walk(e, sigma, rows) = begin
    walk = ReactiveKernels.plate(rows) do r
        path = ReactiveKernels.scan(e[r]; init = 0.0) do d, x
            next = d + sigma * x
            return (next, next)
        end
        path
    end
    return walk
end
const reported = @rkppl begin
    sigma ~ Exponential(1.0)
    e[1:n] .~ Normal.(0.0, 1.0)
    w ~ qualified_walk(e, sigma, rows)
    y .~ Normal.(reduce(vcat, w), 1.0)
end
const replaced = @rkppl begin
    sigma ~ Exponential(1.0)
    e[1:n] .~ Normal.(0.0, 1.0)
    w = kernel_walk(e, sigma, rows)
    y .~ Normal.(reduce(vcat, w), 1.0)
end
end

@testset "an authored plate(...) do is retired in every spelling" begin
    M = RetiredPlateDo
    lowered(ast) = try
        lower_rkppl(ast, (:n, :rows, :y); mod = M, conditioned = (:y,))
        nothing
    catch error
        error
    end
    walk(head) = Expr(:(=), :w, Expr(:do, Expr(:call, head, :rows),
        Expr(:->, Expr(:tuple, :r), Expr(:block, :(sigma .* e[r])))))
    model(statement) = Expr(:block, :(sigma ~ Exponential(1.0)),
        :(e[1:n] .~ Normal.(0.0, 1.0)), statement,
        :(y .~ Normal.(reduce(vcat, w), 1.0)))
    bodies = [
        "the model" => model(walk(:plate)),
        "the model" => model(walk(:(ReactiveKernels.plate))),
        "the model" => model(walk(:(RK.plate))),
        "the model" => model(walk(GlobalRef(ReactiveKernels, :plate))),
        "the model" => model(walk(ReactiveKernels.plate)),
        # Inside an indexed cell, and as the retired panel draw.
        "the model" => Expr(:block, :(sigma ~ Exponential(1.0)),
            Expr(:macrocall, Symbol("@plate"), LineNumberNode(0),
                :(for i in eachindex(rows)
                    $(walk(:(ReactiveKernels.plate)))
                    y[i] ~ Normal(sum(w), 1.0)
                end))),
        "the model" => Expr(:block, :(sigma ~ Exponential(1.0)),
            Expr(:call, :~, :y, Expr(:do, Expr(:call, :(ReactiveKernels.plate), :rows),
                Expr(:->, Expr(:tuple, :r), Expr(:block, :(Normal(0.0, sigma))))))),
        "submodel `qualified_walk`" => model(:(w ~ qualified_walk(e, sigma, rows))),
        "submodel `bare_walk`" => model(:(w ~ bare_walk(e, sigma, rows))),
        "submodel `aliased_walk`" => model(:(w ~ aliased_walk(e, sigma, rows)))]
    for (where, ast) in bodies
        err = lowered(ast)
        @test err isa SurfaceLoweringError
        message = sprint(showerror, err)
        @test occursin("$where writes `", message)
        @test occursin("(...) do`, which is retired", message)
        @test occursin("@plate for", message)
        @test occursin("caller-owned `ReactiveKernels.@kernel` function", message)
    end
    # The reported model is refused when it is bound, before any build.
    data = (; n = 6, rows = [[1, 2, 3], [4, 5, 6]])
    y = collect(0.1:0.1:0.6)
    @test_throws SurfaceLoweringError M.reported(; data...) | (; y)
    # A function of another module that is also named `plate` stays an
    # ordinary do-block call.
    p = lower_rkppl(model(walk(:(Helpers.plate))), (:n, :rows, :y); mod = M,
        conditioned = (:y,))
    bound = bind_data(p, Dict(:n => 6, :rows => data.rows, :y => y))
    built = build_kernel(bound)
    u = [0.15 - 0.1j for j in 1:built.layout.total]
    nt = constrain(built.layout, u)
    @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈
        sum(logpdf.(Normal.(nt.sigma .* nt.e, 1.0), y))
    # The caller-owned replacement evaluates the reported walk.
    bound = M.replaced(; data...) | (; y)
    built = build_kernel(bound)
    u = [0.15 - 0.1j for j in 1:built.layout.total]
    nt = constrain(built.layout, u)
    oracle = reduce(vcat, [cumsum(nt.sigma .* nt.e[r]) for r in data.rows])
    @test Base.invokelatest(prepare_query(built, bound, :likelihood), u) ≈
        sum(logpdf.(Normal.(oracle, 1.0), y))
end
