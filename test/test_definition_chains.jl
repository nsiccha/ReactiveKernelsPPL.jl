# Definitions that read the one before them more than once
# (`a2 = a1 .+ 0.5 .* a1`). Julia evaluates `n` of them in `n` steps, and the
# plan holds each as one named value (user decision `0fbe312`), so lowering may
# not visit a definition once per read path: a chain has `2^n` of those. Every
# shape below doubled its lowering with each added statement, or did worse
# (snag `lower-rkppl-doub-ccd07cac`).
module DefinitionChainTests
using Test, ReactiveKernelsPPL
using Distributions: Normal, Exponential, Poisson, logpdf
import Enzyme
using DifferentiationInterface: AutoEnzyme

name(i) = Symbol(:a, i)
helper(v) = v

# The statements `a0 = first; a1 = step(a0); …; an = step(a(n-1))`.
steps(first, step, n) = Any[:($(name(0)) = $first),
    (:($(name(i)) = $(step(name(i - 1)))) for i in 1:n)...]
# Each step reads the two before it: every path to `a0` is a different one.
pairs_of(first, step, n) = Any[:($(name(0)) = $first), :($(name(1)) = $(step(name(0), name(0)))),
    (:($(name(i)) = $(step(name(i - 1), name(i - 2)))) for i in 2:n)...]
program(parts...) = Expr(:block, :(b ~ Normal(0.0, 1.0)), :(sigma ~ Exponential(1.0)),
    reduce(vcat, (p isa Vector ? p : Any[p] for p in parts))...)
plate(body...) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :chains),
    Expr(:for, :(i = eachindex(y)), Expr(:block, body...)))

twice(p) = :($p .+ 0.5 .* $p)
ratio(p) = :($p ./ (1.0 .+ $p))
scalar_twice(p) = :($p + 0.5 * $p)
scalar_ratio(p) = :($p / (1.0 + $p))
position(p) = :($p + $p - $p)

const DATA = (; x = collect(1.0:5.0), y = collect(0.5:4.5), k = [1, 2, 0, 1, 3],
    g = [1, 2, 3, 1, 2], n = 5, M = reshape(collect(1.0:10.0), 5, 2),
    w = [[1.0, 2.0], [1.0], [2.0, 1.0, 3.0], [1.0, 1.0], [0.5]])
reads(ex, s) = ex === s || (ex isa Expr && any(a -> reads(a, s), ex.args))
data_of(ex) = NamedTuple(key => v for (key, v) in pairs(DATA) if reads(ex, key))
lower(ex) = lower_rkppl(ex, data_of(ex); mod = @__MODULE__,
    conditioned = Tuple(s for s in (:y, :k) if reads(ex, s)))

const GROUPED = :(zg[levels(g)] .~ Normal.(0.0, 1.0))
const SIZED = :(z[1:5] .~ Normal.(0.0, 1.0))
observe(location) = :(y .~ Normal.($location, sigma))

const SHAPES = [
    "a location" => n -> program(steps(:(b .* x), twice, n), observe(name(n))),
    "a location, as a ratio" => n -> program(steps(:(b .* x), ratio, n), observe(name(n))),
    "a location reading two back" => n -> program(
        pairs_of(:(b .* x), (p, q) -> :($p .+ 0.5 .* $q), n), observe(name(n))),
    "a linked location" => n -> program(steps(:(b .* x), twice, n),
        :(k .~ Poisson.(exp.($(name(n)))))),
    "a scale" => n -> program(steps(:(b .* x), ratio, n),
        :(y .~ Normal.(b, exp.($(name(n)))))),
    "a module call" => n -> program(steps(:(b .* x), p -> :(helper($p) .+ $p), n),
        observe(name(n))),
    "a scalar location" => n -> program(steps(:(b + 1.0), scalar_twice, n), observe(name(n))),
    "a scalar beside a column" => n -> program(steps(:(b + 1.0), scalar_twice, n),
        observe(:($(name(n)) .+ x))),
    "a scalar scale" => n -> program(steps(:(sigma + 1.0), scalar_twice, n),
        :(y .~ Normal.(b, $(name(n))))),
    "a prior's argument" => n -> program(steps(:(b + 1.0), scalar_twice, n),
        :(c ~ Normal($(name(n)), 1.0)), observe(:c)),
    "a gathered array" => n -> program(GROUPED, steps(:(sigma .* zg), twice, n),
        observe(:($(name(n))[g] .+ b))),
    "a gathered location" => n -> program(GROUPED, steps(:(sigma .* zg[g]), twice, n),
        observe(:($(name(n)) .+ b .* x))),
    "a plate latent" => n -> program(plate(:(u[i] ~ Normal(0.0, 1.0))),
        steps(:(sigma .* u), twice, n), observe(name(n))),
    "a cell latent's argument" => n -> program(plate(steps(:(sigma .* w[i]), twice, n)...,
        :(u[i] .~ Normal.($(name(n)), 1.0)), :(y[i] ~ Normal(sum(u[i]), sigma)))),
    "a number" => n -> program(steps(2.0, scalar_twice, n), observe(:(b .* x .* $(name(n))))),
    "a bound number" => n -> program(steps(:(n + 0), scalar_ratio, n),
        observe(:(b .* x .* $(name(n))))),
    "a position" => n -> program(SIZED, steps(:(n - 1), position, n),
        observe(:(z[$(name(n))] .+ b .* x))),
    "a position in data" => n -> program(steps(:(n - 1), position, n),
        observe(:(b .* x .+ M[$(name(n)), 1] .* sigma))),
    "the support of a law chosen by a condition" => n -> program(
        steps(:(sum(x) / 50), scalar_ratio, n),
        :(c ~ sum(x) > 1 ? truncated(Normal(0.0, 1.0), $(name(n)), Inf) :
            truncated(Normal(1.0, 1.0), $(name(n)), Inf)), observe(:c)),
]

# Doubling per statement multiplies the work of 4 more statements by 16 and
# more. Lowering a chain grows by less than 2.5 there, whatever it reads.
@testset "lowering a chain of definitions does not double: $shape" for (shape, chain) in SHAPES
    short, long = chain(6), chain(10)
    lower(short), lower(long)
    grows = (@allocated lower(long)) / (@allocated lower(short))
    @test grows < 4
    # A chain no doubling lowering finishes.
    grows < 4 && @test lower(chain(40)) isa ReactiveKernelsPPL.StructuralPlan
end

# A model with twice the definitions takes twice the lowering, not four times:
# each definition, and each part of a long sum, is settled once for everything
# that asks about it. `n` definitions side by side are one sum of `n` terms,
# which nests `n` deep.
const WIDE_SHAPES = [
    "definitions side by side" => n -> program(
        [:($(name(i)) = b .* x .+ $(float(i))) for i in 1:n],
        observe(foldl((p, q) -> :($p .+ $q), [name(i) for i in 1:n]))),
    "a chain of numbers" => n -> program(steps(:(b + 1.0), p -> :($p + 0.5), n),
        observe(:($(name(n)) .+ x))),
    "a chain of columns" => n -> program(steps(:(b .* x), p -> :($p .+ 0.5 .* x), n),
        observe(name(n))),
]
@testset "lowering grows as the definitions do: $shape" for (shape, model) in WIDE_SHAPES
    short, long = model(80), model(160)
    lower(short), lower(long)
    @test (@allocated lower(long)) / (@allocated lower(short)) < 2.5
end

# Julia's own evaluation of the chain, at the same values.
evaluate(statements, location; values...) = Core.eval(Module(:ChainValues), Expr(:block,
    (:($key = $value) for (key, value) in values)..., statements..., location))

@testset "a chain of definitions keeps Julia's value and gradient" begin
    n = 5
    x, y = DATA.x, DATA.y
    cases = [
        (steps(:(b .* x), twice, n), name(n)),
        (steps(:(b .* x), ratio, n), name(n)),
        (pairs_of(:(b .* x), (p, q) -> :($p .+ 0.5 .* $q), n), name(n)),
        (steps(:(b + 1.0), scalar_twice, n), :($(name(n)) .+ x)),
        (steps(2.0, scalar_twice, n), :(b .* x .* $(name(n)))),
        (steps(:(n + 0), scalar_ratio, n), :(b .* x .* $(name(n)))),
        (steps(:(n - 1), position, n), :(b .* x .+ x[$(name(n))] .* b)),
        (steps(2, position, n), :(b .* x .+ x[$(name(n))])),
    ]
    for (statements, location) in cases
        model = Expr(:block, :(b ~ Normal(0.0, 1.0)), statements...,
            :(y .~ Normal.($location, 1.0)))
        plan = lower(model)
        bound = bind_data(plan, data_of(model))
        built = build_kernel(bound)
        density(b) = logpdf(Normal(), b) + sum(logpdf.(Normal.(
            evaluate(statements, location; b, x, n = DATA.n), 1.0), y))
        for b in (0.3, 1.1)
            u = [b]
            sampler = prepare_sampler(built, bound, u;
                backend = AutoEnzyme(; mode = Enzyme.Reverse))
            value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ Base.invokelatest(density, b)
            h = 1e-6
            slope = (Base.invokelatest(density, b + h) - Base.invokelatest(density, b - h)) / 2h
            @test only(gradient) ≈ slope rtol = 1e-5
        end
    end
end

# A number computed from data folds into the expressions that read it, so a
# model without such a chain keeps its plan. One whose written-out form repeats
# a definition stays named where it is read again.
@testset "a number folds unless folding repeats what it repeats" begin
    folded(ex) = only(d.expr for d in lower(ex).derived)
    once = program(steps(2.0, scalar_twice, 2), observe(:(b .* x .* $(name(2)))))
    @test folded(once) == :((b .* x) .* ((2.0 + 0.5 * 2.0) + 0.5 * (2.0 + 0.5 * 2.0)))
    again = program(steps(2.0, scalar_twice, 3), observe(:(b .* x .* $(name(3)))))
    @test folded(again) == :((b .* x) .* (a2 + 0.5 * a2))
end

# The laws a condition chooses between need one support, compared through the
# definitions it reads. A chain is compared without being written out.
@testset "supports compare through a chain of definitions" begin
    law(lo) = :(truncated(Normal(0.0, 1.0), $lo, Inf))
    chosen(n, one, other) = program(steps(:(sum(x) / 50), scalar_ratio, n),
        :(same = $(name(n - 1)) / (1.0 + $(name(n - 1)))),
        :(c ~ sum(x) > 1 ? $(law(one)) : $(law(other))), observe(:c))
    for n in (2, 30)
        @test lower(chosen(n, name(n), :same)) isa ReactiveKernelsPPL.StructuralPlan
        @test lower(chosen(n, :(max(0.0, $(name(n)))), :(max(same, 0.0)))) isa
            ReactiveKernelsPPL.StructuralPlan
    end
    @test_throws ReactiveKernelsPPL.ContractValidationError lower(
        chosen(2, name(2), name(1)))
end
end
