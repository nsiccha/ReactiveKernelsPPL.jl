module WholeVectorProductTests
using Test, ReactiveKernels, ReactiveKernelsPPL
using Distributions: Normal, logpdf
import DifferentiationInterface as DI
import Enzyme

# A per-observation matrix the graph computes (`(c .* r) .* U`, an N × Q
# matrix: an N-vector broadcast against a data matrix) times a vector of
# data (`w`, Q quadrature weights) is Julia's matrix-vector product: one
# value per observation (snag `rkppl-vector-dat-85351195`). Lowering read
# `w` as an observation column and refused `D * w` as a vector product;
# where `w` was a whole value (`normalized(w)`, or `U * w` over data only)
# it rewrote the product to the elementwise `D .* w`, which fails to
# broadcast when N ≠ Q and silently computes another density when N == Q.

normalized(w) = w ./ sum(w)

const BACKEND = DI.AutoEnzyme(; mode = Enzyme.Reverse)

function fixture(N, Q)
    t = [0.7 * sin(1.3i + 0.2) for i in 1:N]
    c = [0.5 + 0.4 * cos(0.9i) for i in 1:N]
    nodes = [0.1 + 0.8 * (k - 0.5) / Q for k in 1:Q]
    w = [0.2 + 0.1 * sin(2.1k) for k in 1:Q]
    y = [0.6 * cos(1.7i - 0.3) for i in 1:N]
    return (; t, c, nodes, w, y, U = exp.(t .* permutedims(nodes)))
end

prior(u) = logpdf(Normal(), u[1]) + logpdf(Normal(), u[2])
likelihood(f, y) = sum(logpdf.(Normal.(f, 1), y))

# The sampler's value against an independent log density of `(a, b)`, and
# its native Enzyme Reverse gradient against central differences of that
# oracle, at several points. Returns the generated program's text.
function check(model, data, y, oracle)
    bound = model(; data...) | (; y)
    built = build_kernel(bound)
    @test coordinate_names(built.layout) == [:a, :b]
    sampler = prepare_sampler(built, bound, [0.0, 0.0]; backend = BACKEND)
    for u in ([0.0, 0.0], [0.3, -0.2], [-0.4, 0.25])
        gradient = similar(u)
        value, _ = sampler_value_and_gradient!(sampler, gradient, u)
        @test value ≈ oracle(u) rtol = 1e-12
        for i in eachindex(u)
            h = 1e-6
            plus, minus = copy(u), copy(u)
            plus[i] += h
            minus[i] -= h
            @test gradient[i] ≈ (oracle(plus) - oracle(minus)) / (2h) rtol = 1e-6 atol = 1e-7
        end
    end
    return string(Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout))))
end

const SPELLINGS = (
    "data-only matrix definition" => (@rkppl(begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        r = exp.(a .+ b .* t)
        U = exp.(t .* permutedims(nodes))
        f = (1 ./ (1 .+ (c .* r) .* U)) * w
        y .~ Normal.(f, 1)
    end), (:t, :c, :nodes, :w)),
    "bound data matrix" => (@rkppl(begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        r = exp.(a .+ b .* t)
        f = (1 ./ (1 .+ (c .* r) .* U)) * w
        y .~ Normal.(f, 1)
    end), (:t, :c, :U, :w)),
    "named matrix" => (@rkppl(begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        r = exp.(a .+ b .* t)
        D = 1 ./ (1 .+ (c .* r) .* U)
        f = D * w
        y .~ Normal.(f, 1)
    end), (:t, :c, :U, :w)),
    "inline location" => (@rkppl(begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        y .~ Normal.((1 ./ (1 .+ (c .* exp.(a .+ b .* t)) .* U)) * w, 1)
    end), (:t, :c, :U, :w)),
    "weights a model function computes" => (@rkppl(begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        r = exp.(a .+ b .* t)
        wn = normalized(w)
        f = (1 ./ (1 .+ (c .* r) .* U)) * wn
        y .~ Normal.(f .* sum(w), 1)
    end), (:t, :c, :U, :w)),
    "weights also read whole" => (@rkppl(begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        r = exp.(a .+ b .* t)
        sw = sum(w)
        f = (1 ./ (1 .+ (c .* r) .* U)) * (w ./ sw)
        y .~ Normal.(f .* sw, 1)
    end), (:t, :c, :U, :w)),
)

@testset "a computed per-observation matrix times a data vector" begin
    for (N, Q) in ((7, 5), (5, 5), (1, 3))
        fx = fixture(N, Q)
        integrand(u) = 1 ./ (1 .+ (fx.c .* exp.(u[1] .+ u[2] .* fx.t)) .* fx.U)
        oracle(u) = prior(u) + likelihood(integrand(u) * fx.w, fx.y)
        for (name, (model, inputs)) in SPELLINGS
            @testset "N=$N, Q=$Q: $name" begin
                data = NamedTuple{inputs}(map(k -> getfield(fx, k), inputs))
                code = check(model, data, fx.y, oracle)
                # Julia's product, never the elementwise `.*`.
                @test occursin(r"(\)|D) \* \(?(w|wn)\b", code)
                @test !occursin(r"\.\* *\(?(w|wn)\b", code)
            end
        end
    end
end

@testset "a data matrix times a data vector, data only" begin
    for (N, Q) in ((7, 5), (5, 5))
        fx = fixture(N, Q)
        g = fx.U * fx.w
        oracle(u) = prior(u) + likelihood(u[1] .+ u[2] .* g, fx.y)
        for (name, model) in (
            "data" => @rkppl(begin
                a ~ Normal(0, 1); b ~ Normal(0, 1)
                g = U * w
                y .~ Normal.(a .+ b .* g, 1)
            end),
            "a model function's weights" => @rkppl(begin
                a ~ Normal(0, 1); b ~ Normal(0, 1)
                wn = normalized(w)
                g = U * wn
                y .~ Normal.(a .+ b .* (g .* sum(w)), 1)
            end),
        )
            @testset "N=$N, Q=$Q: $name" begin
                check(model, (; fx.U, fx.w), fx.y, oracle)
            end
        end
    end
end

# A `@plate` vector with one entry per column is the vector of a matrix
# product too (todos `1spj24x`, `0z87uye`). Lowering took it for a number, so
# a named `Z * be` with `Z = 2 .* X` became `Z .* be`: another density for a
# square matrix, and a refusal for any other. `X * be` itself was refused.
plate_products() = [
    "X * be" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        mu = a .+ X * be
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> a .+ X * be),
    "X * (a .* be)" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        mu = X * (a .* be)
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> X * (a .* be)),
    "a product named on its own" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        f = X * be
        mu = a .+ f
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> a .+ X * be),
    "a matrix scaled by a number" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        Z = 2 .* X
        mu = a .+ Z * be
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> a .+ (2 .* X) * be),
    "a matrix scaled by a parameter" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        Z = a .* X
        mu = a .+ Z * be
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> a .+ (a .* X) * be),
    "a chain of matrices" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        Z = X .- 1
        V = Z ./ 2
        mu = a .+ V * be
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> a .+ ((X .- 1) ./ 2) * be),
    "a scaled matrix times a scaled vector" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        Z = 2 .* X
        mu = a .+ Z * (a .* be)
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> a .+ (2 .* X) * (a .* be)),
    "a scaled matrix times a named vector" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        Z = 2 .* X
        v = a .* be
        mu = a .+ Z * v
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> a .+ (2 .* X) * (a .* be)),
    "a matrix scaled without dots" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        Z = 2 * X
        mu = a .+ Z * be
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> a .+ (2 * X) * be),
    "a function of each entry" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        Z = exp.(X)
        mu = a .+ Z * be
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> a .+ exp.(X) * be),
    "a matrix scaled by a parameter without dots" => (@rkppl(begin
        X = [x x .^ 2]
        a ~ Normal(0, 1)
        @plate for j in axes(X, 2)
            be[j] ~ Normal(0, 1)
        end
        Z = a * X
        mu = a .+ Z * (a .* be)
        y .~ Normal.(mu, 1)
    end), (X, a, be) -> a .+ (a * X) * (a .* be)),
]

# The sampler's value and its Enzyme Reverse gradient against Julia's own
# `location(a, v)`, `v` the `@plate` vector of `n` entries.
function check_plate(model, data, y, n, location)
    bound = model(; data...) | (; y)
    built = build_kernel(bound)
    names = coordinate_names(built.layout)
    @test length(names) == n + 1
    at_a = findfirst(==(:a), names)
    rest = setdiff(1:n+1, at_a)
    oracle(u) = sum(logpdf.(Normal(), u)) +
        sum(logpdf.(Normal.(location(u[at_a], u[rest]), 1), y))
    u = [0.3 + 0.2 * sin(1.9i) for i in 1:n+1]
    sampler = prepare_sampler(built, bound, u; backend = BACKEND)
    gradient = similar(u)
    value, _ = sampler_value_and_gradient!(sampler, gradient, u)
    @test value ≈ oracle(u) rtol = 1e-12
    h = 1e-6
    central = [(oracle(u .+ h .* (eachindex(u) .== i)) -
        oracle(u .- h .* (eachindex(u) .== i))) / 2h for i in eachindex(u)]
    @test gradient ≈ central rtol = 1e-6
end

@testset "a computed matrix times a plate vector" begin
    for N in (6, 2), (name, (model, location)) in plate_products()
        @testset "N=$N: $name" begin
            x = [0.7 * sin(1.3i + 0.2) for i in 1:N]
            y = [0.6 * cos(1.7i - 0.3) for i in 1:N]
            X = [x x .^ 2]
            check_plate(model, (; x), y, 2, (a, be) -> location(X, a, be))
        end
    end
end

# Naming a matrix, or writing its arithmetic with or without dots, does not
# change the product (todo `1x6te5s`). Only `Z = 2 .* X` and its like were
# recognized as matrices, and only beside a bare `be`. The reference is
# Julia's own evaluation of the same definitions.
const MATRIX_SPELLINGS = (:(2 * X), :(X * 2), :(X * a), :(X / 2), :(X / (2 + a)), :(-X),
    :(X + X), :(exp.(X)), :(exp.(a .* X)), :(abs2.(X .- a)), :(a * X + X), :(X),
    :(2 * (X .+ 1)), :(-(a .* X)),
    :(begin W = 2 .* X; W + X end), :(begin W = 2 * X; W .+ X end),
    :(begin W = a .* X; X - W end), :(begin W = X; W * 2 end))
const VECTOR_SPELLINGS = (:(be), :(a .* be), :(begin v = exp.(be); v end))

# `Z = <the last value>` after the definitions before it.
_steps(name, ex) = Meta.isexpr(ex, :block) ?
    (args = Base.remove_linenums!(deepcopy(ex)).args; Any[args[1:end-1]..., :($name = $(last(args)))]) :
    Any[:($name = $ex)]

@testset "every spelling of a computed matrix keeps its product" begin
    for N in (6, 2), matrix in MATRIX_SPELLINGS, vector in VECTOR_SPELLINGS
        x = [0.7 * sin(1.3i + 0.2) for i in 1:N]
        y = [0.6 * cos(1.7i - 0.3) for i in 1:N]
        # The vector is written in the product, or named before it.
        named = Meta.isexpr(vector, :block) ? Base.remove_linenums!(deepcopy(vector)).args : Any[vector]
        defs = Any[_steps(:Z, matrix)..., named[1:end-1]..., :(mu = a .+ Z * $(last(named)))]
        src = quote
            X = [x x .^ 2]
            a ~ Normal(0, 1)
            @plate for j in axes(X, 2)
                be[j] ~ Normal(0, 1)
            end
            $(defs...)
            y .~ Normal.(mu, 1)
        end
        bound = bind_data(lower_rkppl(src, (; x, y); conditioned = (:y,), mod = @__MODULE__), (; x, y))
        built = build_kernel(bound)
        u = [0.3 + 0.2 * sin(1.9i) for i in 1:3]
        k = constrain(built.layout, u)
        mu = Core.eval(@__MODULE__, :(let x = $x, X = [x x .^ 2], a = $(k.a), be = $(collect(k.be))
            $(defs...)
            mu
        end))
        value = Base.invokelatest(prepare_query(built, bound, :likelihood), u)
        @test value ≈ sum(logpdf.(Normal.(mu, 1), y)) rtol = 1e-12
    end
end

@testset "a number times a plate vector still scales it" begin
    N = 5
    x = [0.7 * sin(1.3i + 0.2) for i in 1:N]
    y = [0.6 * cos(1.7i - 0.3) for i in 1:N]
    scaled = @rkppl begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(x)
            z[i] ~ Normal(0, 1)
        end
        f = a * z
        g = z * 2
        mu = f .+ g .+ x * a
        y .~ Normal.(mu, 1)
    end
    check_plate(scaled, (; x), y, N, (a, z) -> a * z .+ z * 2 .+ x * a)
end

@testset "a vector times a vector stays Julia's refused product" begin
    fx = fixture(7, 7)
    m = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        r = exp.(a .+ b .* t)
        f = r * c
        y .~ Normal.(f, 1)
    end
    err = try
        build_kernel(m(; fx.t, fx.c) | (; fx.y))
        nothing
    catch e
        e
    end
    @test err isa Union{ContractValidationError,ReactiveKernelsPPL.SurfaceLoweringError}
    @test occursin("`f = r * c` calls `*(::Vector{Float64}, ::Vector{Float64})`, which Julia does not define",
        sprint(showerror, err))
    # The product of a matrix is a vector, and so is a function of one.
    for r in (:(X * [1.0, 2.0]), :(2 .* x), :(exp.(x)), :(a * x)), f in (:(r * x), :(r * (a .* x)))
        src = quote
            X = [x x .^ 2]
            a ~ Normal(0, 1)
            r = $r
            mu = $f
            y .~ Normal.(mu, 1)
        end
        data = (; x = [0.1, 0.2, 0.3], y = [0.4, 0.5, 0.6])
        @test_throws Union{ContractValidationError,ReactiveKernelsPPL.SurfaceLoweringError} build_kernel(
            bind_data(lower_rkppl(src, data; conditioned = (:y,), mod = @__MODULE__), data))
    end
end

end # module
