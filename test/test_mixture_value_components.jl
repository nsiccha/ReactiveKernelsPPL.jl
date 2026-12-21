module MixtureValueComponentTests
# Mixture components of one family written with their own shape and scale,
# `Gamma.(shape, scale)` or `Beta.(a, b)`, as BayesianRegressionModels' value
# route emits them. No single-family mixture carries those families, so they
# compose through their component graphs, as components of different families
# do. The mean spellings keep the single-family lowering.
using Test, ReactiveKernels, ReactiveKernelsPPL
# Distributions.jl is only the oracle here. The module binds no unqualified
# family constructor: a component's `Gamma` or `Beta` is RKPPL's own.
import Distributions as D
import DifferentiationInterface as DI
import Enzyme

function finite_gradient(f, u)
    map(eachindex(u)) do i
        p, m = copy(u), copy(u)
        p[i] += 1e-5; m[i] -= 1e-5
        (f(p) - f(m)) / 2e-5
    end
end
recipe_count(spec::KernelSpec) = recipe_count(spec.graph)
recipe_count(graph) = sum(graph.recipes; init=0) do recipe
    1 + (recipe_kind(recipe) === :plate ? recipe_count(plate_body(recipe)) : 0)
end

positive(n) = (; y = [0.2 + 0.5abs(sin(i)) + 0.1i for i in 1:n])
unit(n) = (; y = [0.1 + 0.8abs(sin(i)) for i in 1:n])
grouped(n) = (; positive(n)..., g = [mod1(i, 3) for i in 1:n], K = 3)
covariate(n) = (; positive(n)..., x = [0.2i - 1.0 for i in 1:n])
indexed(n) = (; positive(n)..., g = [mod1(i, 3) for i in 1:n], u = [-0.5, 0.1, 0.7])
mixture_density(laws, w, y) = log(sum(w[k] * D.pdf(laws[k], y) for k in eachindex(laws)))

const CASES = (
    # A scale every row shares, as in the snag's report: an `Exponential` scale
    # and Dirichlet weights.
    shared = (; data = positive, graph = true, program = quote
            s ~ Exponential(1.0)
            w ~ Dirichlet([19.0, 1.0])
            y .~ MixtureModel.(vcat.(Gamma.(1.0, s), Gamma.(1.0, 0.25)), Ref(w))
        end,
        oracle = (v, d) -> sum(D.logpdf.(Ref(D.MixtureModel(
            [D.Gamma(1.0, v.s), D.Gamma(1.0, 0.25)], v.w)), d.y); init = 0.0)),
    # A scale per row from a group effect.
    row = (; data = grouped, graph = true, program = quote
            a ~ Normal(0.0, 1.0)
            z[1:K] .~ Normal.(0.0, 0.5)
            w ~ Dirichlet([19.0, 1.0])
            scale_row = exp.(a .+ z[g])
            y .~ MixtureModel.(vcat.(Gamma.(2.0, scale_row), Gamma.(2.0, 0.25)), Ref(w))
        end,
        oracle = (v, d) -> sum(eachindex(d.y); init = 0.0) do i
            mixture_density((D.Gamma(2.0, exp(v.a + v.z[d.g[i]])), D.Gamma(2.0, 0.25)),
                v.w, d.y[i])
        end),
    # A Gamma mean spelling beside a shape-scale component.
    spelled = (; data = covariate, graph = true, program = quote
            alpha ~ Gamma(2.0, 1.0)
            a ~ Normal(0.0, 1.0)
            b ~ Normal(0.0, 1.0)
            eta = a .+ b .* x
            y .~ MixtureModel.(vcat.(Gamma.(alpha, exp.(eta) ./ alpha),
                Gamma.(alpha, 0.5)), Ref([0.6, 0.4]))
        end,
        oracle = (v, d) -> sum(eachindex(d.y); init = 0.0) do i
            mixture_density((D.Gamma(v.alpha, exp(v.a + v.b * d.x[i]) / v.alpha),
                D.Gamma(v.alpha, 0.5)), (0.6, 0.4), d.y[i])
        end),
    # A scale read through an index from a link over a computed operand.
    indexed = (; data = indexed, graph = true, program = quote
            a ~ Normal(0.0, 1.0)
            b ~ Normal(0.0, 1.0)
            w ~ Dirichlet([3.0, 1.0])
            scale = exp.(a .+ b .* u)
            y .~ MixtureModel.(vcat.(Gamma.(2.0, scale[g]), Gamma.(2.0, 0.25)), Ref(w))
        end,
        oracle = (v, d) -> sum(eachindex(d.y); init = 0.0) do i
            mixture_density((D.Gamma(2.0, exp(v.a + v.b * d.u[d.g[i]])), D.Gamma(2.0, 0.25)),
                v.w, d.y[i])
        end),
    # Two Beta components with sampled and fixed shapes.
    beta = (; data = unit, graph = true, program = quote
            p ~ Gamma(2.0, 1.0)
            q ~ Gamma(2.0, 1.0)
            y .~ MixtureModel.(vcat.(Beta.(p, q), Beta.(2.0, 5.0)), Ref([0.3, 0.7]))
        end,
        oracle = (v, d) -> sum(D.logpdf.(Ref(D.MixtureModel(
            [D.Beta(v.p, v.q), D.Beta(2.0, 5.0)], [0.3, 0.7])), d.y); init = 0.0)),
    # Control: the Gamma mean spelling keeps the single-family lowering.
    mean = (; data = positive, graph = false, program = quote
            alpha ~ Exponential(1.0)
            m1 ~ Gamma(2.0, 1.0)
            m2 ~ Gamma(2.0, 1.0)
            y .~ MixtureModel.(vcat.(Gamma.(alpha, m1 ./ alpha), Gamma.(alpha, m2 ./ alpha)),
                Ref([0.5, 0.5]))
        end,
        oracle = (v, d) -> sum(D.logpdf.(Ref(D.MixtureModel(
            [D.Gamma(v.alpha, v.m1 / v.alpha), D.Gamma(v.alpha, v.m2 / v.alpha)],
            [0.5, 0.5])), d.y); init = 0.0)),
)

draw_values(layout, u) = map(x -> size(x, 1) == 1 ? x[1] : x[:, 1],
    restore_draws(layout, reshape(u, :, 1)))

@testset "one family's shape-scale components compose through component graphs" begin
    for (name, case) in pairs(CASES)
        @testset "$name" begin
            plan = lower_rkppl(case.program, case.data(3); mod = @__MODULE__,
                conditioned = (:y,))
            counts = Int[]
            for n in (0, 1, 12)
                data = case.data(n)
                bound = bind_data(plan, data)
                response = only(bound.responses)
                @test response.family === ReactiveKernelsPPL.MixtureFam
                @test length(response.mixture_components) == (case.graph ? 2 : 0)
                case.graph ||
                    @test response.mixture_family === ReactiveKernelsPPL.GammaLogFam
                built = build_kernel(bound)
                n > 0 && push!(counts, recipe_count(built.spec))
                likelihood = prepare_query(built, bound, :likelihood)
                dimension = length(coordinate_names(built.layout))
                for shift in (-0.3, 0.0, 0.4)
                    u = collect(shift .+ 0.1 .* (1:dimension))
                    @test Base.invokelatest(likelihood, u) ≈
                        case.oracle(draw_values(built.layout, u), data) rtol = 1e-12 atol = 1e-12
                end
                n == 12 || continue
                sampler = prepare_sampler(built, bound, zeros(dimension);
                    backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
                for shift in (-0.3, 0.4)
                    u = collect(shift .+ 0.1 .* (1:dimension))
                    value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
                    @test value ≈ Base.invokelatest(sampler, u)
                    @test gradient ≈ finite_gradient(v -> Base.invokelatest(sampler, v), u) atol = 1e-6 rtol = 1e-6
                end
            end
            # The observation count does not replicate graph work.
            @test allequal(counts)
        end
    end
    # The components were first lowered in the single-family spelling only to
    # read their families. That lowering asks to split `scale` into
    # `log_scale` for its link; the component graphs read `scale` itself, so
    # the plan keeps the definition whole, as for components of different
    # families.
    plan = lower_rkppl(CASES.indexed.program, indexed(3); mod = @__MODULE__,
        conditioned = (:y,))
    defined = union(Symbol[a.name for a in plan.assignments],
        Symbol[d.name for d in plan.derived], Symbol[first(p) for p in plan.named_values])
    @test :scale in defined
    @test :log_scale ∉ defined
    # Shapes and scales outside their domains make the observation impossible.
    data = positive(3)
    bound = bind_data(lower_rkppl(quote
        s ~ Normal(0.0, 1.0)
        y .~ MixtureModel.(vcat.(Gamma.(1.0, s), Gamma.(1.0, 0.25)), Ref([0.5, 0.5]))
    end, data; mod = @__MODULE__, conditioned = (:y,)), data)
    likelihood = prepare_query(build_kernel(bound), bound, :likelihood)
    @test Base.invokelatest(likelihood, [-0.5]) == -Inf
    @test Base.invokelatest(likelihood, [0.5]) ≈ sum(y -> mixture_density(
        (D.Gamma(1.0, 0.5), D.Gamma(1.0, 0.25)), (0.5, 0.5), y), data.y)
end
end
