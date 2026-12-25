module GatheredLinkTests

using DifferentiationInterface: AutoEnzyme
using Distributions: Exponential, Normal, Poisson, logpdf
using Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test

const computed = @rkppl begin
    offset ~ Normal(0, 2)
    width ~ Exponential(1)
    z[1:n] .~ Normal(0, 1)
    rate = exp.(offset .+ width .* z)
    count .~ Poisson.(rate[group])
end

const named = @rkppl begin
    offset ~ Normal(0, 2)
    width ~ Exponential(1)
    z[1:n] .~ Normal(0, 1)
    eta = offset .+ width .* z
    rate = exp.(eta)
    count .~ Poisson.(rate[group])
end

const direct = @rkppl begin
    offset ~ Normal(0, 2)
    width ~ Exponential(1)
    z[1:n] .~ Normal(0, 1)
    eta = offset .+ width .* z
    count .~ Poisson.(exp.(eta[group]))
end

function fixture(model, repeats=1)
    group = repeat([3, 1, 3, 2, 1, 1], repeats)
    count = repeat([0, 1, 2, 3, 1, 4], repeats)
    plan = model(; n=3, group) | (; count)
    built = build_kernel(plan)
    return (; plan, built, group, count)
end

# Compare on the model's own coordinate layout, including the log width Jacobian.
function reference(f, u)
    (; offset, width, z) = constrain(f.built.layout, u)
    lp = logpdf(Normal(0, 2), offset) + logpdf(Exponential(1), width) +
        log(width) + sum(logpdf.(Normal(0, 1), z))
    for (i, k) in zip(f.group, f.count)
        lp += logpdf(Poisson(exp(offset + width * z[i])), k)
    end
    return lp
end

function finite_difference(f, u, i)
    plus, minus = copy(u), copy(u)
    plus[i] += 1e-6
    minus[i] -= 1e-6
    return (reference(f, plus) - reference(f, minus)) / 2e-6
end

function check_density(f)
    @test only(f.plan.responses).link === ReactiveKernelsPPL.LogLink
    layout = f.built.layout
    point(a, width, z) = unconstrain(layout, (; offset=a, width, z))
    sampler = prepare_sampler(f.built, f.plan, zeros(layout.total);
        backend=AutoEnzyme(; mode=Enzyme.Reverse))
    evaluate(u) = sampler_value_and_gradient!(sampler, similar(u), u)
    for (a, width) in ((0.2, 0.4), (-0.7, 1.3))
        u = point(a, width, [0.2, -0.5, 0.1])
        lp, grad = evaluate(u)
        @test sampler(u) ≈ lp rtol=1e-14
        @test lp ≈ reference(f, u) rtol=1e-14
        @test grad ≈ [finite_difference(f, u, i) for i in eachindex(u)] rtol=1e-6
    end

    # A finite log rate with an unrepresentable rate still has a well-defined score.
    u = point(800.0, 1.0, zeros(3))
    @test sampler(u) == first(evaluate(u)) == -Inf
    u = point(-800.0, 1.0, zeros(3))
    lp, grad = evaluate(u)
    @test sampler(u) ≈ lp rtol=1e-14
    # At this point exp(-800) rounds to zero. The k * eta terms survive.
    prior = logpdf(Normal(0, 2), -800.0) + logpdf(Exponential(1), 1.0) +
        3 * logpdf(Normal(0, 1), 0.0)
    expected = prior + sum(-800 * k - log(factorial(k)) for k in f.count)
    @test lp ≈ expected rtol=1e-14
    @test grad[only(findall(==(:offset), coordinate_names(layout)))] ≈ 200 + sum(f.count)
    @test all(isfinite, grad)

    # Overflow of the scale itself produces a positive infinite log rate.
    u = point(0.0, 1.0, ones(3))
    u[only(findall(==(:width), coordinate_names(layout)))] = 800.0
    @test sampler(u) == first(evaluate(u)) == -Inf
end

structure(program) = [(e.kind, e.depth) for e in recipe_inventory(program)
    if e.kind !== :ordinary]

@testset "Inverse links through gathered definitions" begin
    for (label, model) in pairs((; computed, named, direct))
        @testset "$label" begin
            check_density(fixture(model))
        end
    end
    @testset "Repeated groups retain the observation loop" begin
        small, large, blank = fixture(computed), fixture(computed, 16), fixture(computed, 0)
        query(f) = prepare_query(f.built, f.plan, :likelihood)
        once, repeated = query(small), query(large)
        @test any(e -> e.kind === :plate, recipe_inventory(once))
        @test structure(small.built.spec) == structure(large.built.spec)
        @test structure(once) == structure(repeated)
        z = [0.1, 0.2, -0.5]
        u = unconstrain(small.built.layout, (; offset=0.1, width=0.4, z))
        @test repeated(u) ≈ 16 * once(u)
        @test query(blank)(u) == 0.0
        rate = prepare_query(small.built, small.plan, (:rate,))
        @test rate(u) ≈ exp.(0.1 .+ 0.4 .* z)
    end
    @testset "An unused group's overflow leaves other groups alone" begin
        group, count = [1, 3, 1], [1, 2, 0]
        plan = computed(; n=3, group) | (; count)
        built = build_kernel(plan)
        u = unconstrain(built.layout, (; offset=0.1, width=1.0, z=[0.1, 800.0, -0.5]))
        sampler = prepare_sampler(built, plan, zeros(length(u));
            backend=AutoEnzyme(; mode=Enzyme.Reverse))
        lp, grad = sampler_value_and_gradient!(sampler, similar(u), u)
        @test lp ≈ reference((; built, group, count), u)
        @test all(isfinite, grad)
        @test prepare_query(built, plan, (:rate,))(u)[2] == Inf
    end
    @testset "An alias retains the original probabilities" begin
        model = @rkppl begin
            effect ~ Normal(0, 1)
            prob = logistic.(effect .* x)
            alias = prob
            observed .~ Bernoulli.(alias[group])
        end
        x = [-1.0, 1.0, 0.25]
        plan = model(; x, group=[2, 3, 1, 2]) | (; observed=[false, true, true, true])
        @test only(plan.responses).link === ReactiveKernelsPPL.LogitLink
        built = build_kernel(plan)
        @test prepare_query(built, plan, :likelihood)([800.0]) ≈ -1600.0
        prob = prepare_query(built, plan, (:prob,))
        @test prob([0.25]) ≈ inv.(1 .+ exp.(-0.25 .* x))
    end
    @testset "A named gather keeps the predictor: $label" for (label, link, inline, model) in (
            ("Bernoulli", ReactiveKernelsPPL.LogitLink,
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    y .~ Bernoulli.(logistic.(eta[rows]))
                end),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    q = p[rows]
                    y .~ Bernoulli.(q)
                end)),
            ("Bernoulli, complementary log-log", ReactiveKernelsPPL.CloglogLink,
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    y .~ Bernoulli.(cexpexp.(eta[rows]))
                end),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    p = cexpexp.(eta)
                    q = p[rows]
                    again = q
                    y .~ Bernoulli.(again)
                end)),
            ("Binomial", ReactiveKernelsPPL.LogitLink,
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    y .~ Binomial.(4, logistic.(eta[rows]))
                end),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    q = p[rows]
                    y .~ Binomial.(4, q)
                end)),
            ("Poisson", ReactiveKernelsPPL.LogLink,
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    y .~ Poisson.(exp.(eta[rows]))
                end),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    rate = exp.(effect .* x)
                    own = rate[rows]
                    y .~ Poisson.(own)
                end)),
            ("a plate", ReactiveKernelsPPL.LogitLink,
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    y .~ Bernoulli.(logistic.(eta[rows]))
                end),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    q = p[rows]
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(q[i])
                    end
                end)))
        # At 40 the probability rounds to 1, at -800 it is 0.
        data = (; x = [1.0, -0.5, 0.25], rows = [2, 1, 3, 1])
        y = [0, 0, 1, 1]
        sampler(model) = let plan = model(; data...) | (; y), built = build_kernel(plan)
            @test only(plan.responses).link === link
            built, prepare_sampler(built, plan, zeros(1); backend=AutoEnzyme(; mode=Enzyme.Reverse))
        end
        (built, gathered), (_, direct) = sampler(model), sampler(inline)
        points = link === ReactiveKernelsPPL.LogitLink ? (0.3, 9.0, 40.0, -800.0) : (0.3, 2.0, -9.0)
        for u in points
            grad, expected = zeros(1), zeros(1)
            value = sampler_value_and_gradient!(gathered, grad, [u])
            @test first(value) ≈ first(sampler_value_and_gradient!(direct, expected, [u])) rtol=1e-13
            @test isfinite(first(value))
            @test grad ≈ expected rtol=1e-12
        end
        # Another reader of the gathered values still gets them.
        label == "Bernoulli" && @test prepare_query(built, model(; data...) | (; y), (:q,))([0.3]) ≈
            inv.(1 .+ exp.(-0.3 .* data.x[data.rows]))
    end
end

end
