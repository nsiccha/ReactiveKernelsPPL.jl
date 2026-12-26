module GatheredLinkTests

using DifferentiationInterface: AutoEnzyme
using Distributions: Exponential, Normal, Poisson, cdf, logpdf
using Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test
import StatsFuns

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
    # Each form selects the observations' predictors as its inline twin does,
    # so value and gradient agree also where the probability rounds to 0 or 1.
    x, rows = [1.0, -0.5, 0.25], [2, 1, 3, 1]
    function sampler(model, y, link; data=(; x, rows))
        plan = model(; data...) | (; y)
        @test all(r -> r.link === link, plan.responses)
        built = build_kernel(plan)
        n = built.layout.total
        prepared = prepare_sampler(built, plan, zeros(n); backend=AutoEnzyme(; mode=Enzyme.Reverse))
        return u -> (g = zeros(n); (first(sampler_value_and_gradient!(prepared, g, u)), g))
    end
    (; LogitLink, ProbitLink, CloglogLink, LogLink) = ReactiveKernelsPPL
    @testset "Named and indexed links keep the predictor: $kind" for (kind, link, points, inline, forms) in (
            ("Bernoulli", LogitLink, (0.3, 9.0, 40.0, -800.0),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    y .~ Bernoulli.(logistic.(eta[rows]))
                end),
                ["a named gather" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    q = p[rows]
                    y .~ Bernoulli.(q)
                end),
                "a plate over a named gather" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    q = p[rows]
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(q[i])
                    end
                end),
                "a plate that gathers" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    p = logistic.(eta)
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(p[rows[i]])
                    end
                end),
                "a cell's name for the gather" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    @plate for i in eachindex(y)
                        q = p[rows[i]]
                        y[i] ~ Bernoulli(q)
                    end
                end),
                "a plate fills it, another reads it" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    @plate for i in eachindex(x)
                        p[i] = logistic(effect * x[i])
                    end
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(p[rows[i]])
                    end
                end),
                "a plate fills it, the model gathers it" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    @plate for i in eachindex(x)
                        p[i] = logistic(effect * x[i])
                    end
                    y .~ Bernoulli.(p[rows])
                end),
                "a plate fills it by a name, the gather has one" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    @plate for i in eachindex(x)
                        own = logistic(effect * x[i])
                        p[i] = own
                    end
                    q = p[rows]
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(q[i])
                    end
                end),
                "a plate fills it by a name, the model gathers it" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    @plate for i in eachindex(x)
                        own = logistic(effect * x[i])
                        p[i] = own
                    end
                    y .~ Bernoulli.(p[rows])
                end),
                "a plate fills it and its predictor" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    @plate for i in eachindex(x)
                        eta[i] = effect * x[i]
                        p[i] = logistic(eta[i])
                    end
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(p[rows[i]])
                    end
                end)]),
            ("Bernoulli, gathered twice", LogitLink, (0.3, 40.0, -800.0),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    near = eta[rows]
                    y .~ Bernoulli.(logistic.(near[again]))
                end),
                ["named" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    q = p[rows]
                    r = q[again]
                    alias = r
                    y .~ Bernoulli.(alias)
                end),
                "in a plate" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    q = p[rows]
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(q[again[i]])
                    end
                end),
                "in the law" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    y .~ Bernoulli.(p[rows][again])
                end),
                "in a name" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    q = p[rows][again]
                    y .~ Bernoulli.(q)
                end),
                "in a cell" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(p[rows][again[i]])
                    end
                end)]),
            ("Bernoulli, complementary log-log", CloglogLink, (0.3, 2.0, -9.0),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    y .~ Bernoulli.(cexpexp.(eta[rows]))
                end),
                ["a named gather" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    p = cexpexp.(eta)
                    q = p[rows]
                    own = q
                    y .~ Bernoulli.(own)
                end),
                "a plate" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = cexpexp.(effect .* x)
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(p[rows[i]])
                    end
                end)]),
            ("Bernoulli, probit", ProbitLink, (0.3, 5.0, -9.0),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    y .~ Bernoulli.(normcdf.(eta[rows]))
                end),
                ["a named gather" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = normcdf.(effect .* x)
                    q = p[rows]
                    y .~ Bernoulli.(q)
                end),
                "a plate over a named gather" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = normcdf.(effect .* x)
                    q = p[rows]
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(q[i])
                    end
                end),
                "a plate fills it" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    @plate for i in eachindex(x)
                        p[i] = StatsFuns.normcdf(effect * x[i])
                    end
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(p[rows[i]])
                    end
                end)]),
            ("Binomial", LogitLink, (0.3, 40.0, -800.0),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    y .~ Binomial.(4, logistic.(eta[rows]))
                end),
                ["a named gather" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    q = p[rows]
                    y .~ Binomial.(4, q)
                end),
                "a plate" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    @plate for i in eachindex(y)
                        y[i] ~ Binomial(4, p[rows[i]])
                    end
                end)]),
            ("Poisson", LogLink, (0.3, 2.0, -9.0),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    y .~ Poisson.(exp.(eta[rows]))
                end),
                ["a named gather" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    rate = exp.(effect .* x)
                    own = rate[rows]
                    y .~ Poisson.(own)
                end),
                "a plate" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    rate = exp.(effect .* x)
                    @plate for i in eachindex(y)
                        y[i] ~ Poisson(rate[rows[i]])
                    end
                end),
                "a plate fills it" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    @plate for i in eachindex(x)
                        rate[i] = exp(effect * x[i])
                    end
                    @plate for i in eachindex(y)
                        y[i] ~ Poisson(rate[rows[i]])
                    end
                end),
                "gathered twice" => (@rkppl begin
                    effect ~ Normal(0, 1)
                    rate = exp.(effect .* x)
                    y .~ Poisson.(rate[rows][keep])
                end)]))
        # At 40 a probability rounds to 1, at -800 it is 0.
        y = [0, 0, 1, 1]
        data = kind == "Bernoulli, gathered twice" ? (; x, rows, again=[4, 2, 1, 3]) :
            kind == "Poisson" ? (; x, rows, keep=[1, 2, 3, 4]) : (; x, rows)
        direct = sampler(inline, y, link; data)
        @testset "$form" for (form, model) in forms
            named = sampler(model, y, link; data)
            for u in points
                (value, gradient), (expected, slope) = named([u]), direct([u])
                @test isfinite(value)
                @test value ≈ expected rtol=1e-13
                @test gradient ≈ slope rtol=1e-12
            end
        end
    end
    @testset "Other readers of a gathered link get its values" begin
        eta = 0.3 .* x[rows]
        for (model, expected) in (
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = logistic.(effect .* x)
                    q = p[rows]
                    y .~ Bernoulli.(q)
                end) => inv.(1 .+ exp.(.-eta)),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = cexpexp.(effect .* x)
                    q = p[rows]
                    y .~ Bernoulli.(q)
                end) => 1 .- exp.(.-exp.(eta)),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    p = normcdf.(effect .* x)
                    q = p[rows]
                    y .~ Bernoulli.(q)
                end) => cdf.(Normal(), eta),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    @plate for i in eachindex(x)
                        p[i] = logistic(effect * x[i])
                    end
                    q = p[rows]
                    y .~ Bernoulli.(q)
                end) => inv.(1 .+ exp.(.-eta)))
            plan = model(; x, rows) | (; y=[0, 0, 1, 1])
            @test prepare_query(build_kernel(plan), plan, (:q,))([0.3]) ≈ expected
        end
    end
    @testset "The indices of the plate that fills a probability" begin
        # A range that starts at 2, the labels of a grouping column, and a
        # range shorter than the predictor, whose other entries stay unread.
        y = [0, 1, 1]
        flat = @rkppl begin
            effect ~ Normal(0, 1)
            y .~ Bernoulli.(logistic.(effect .* z))
        end
        for (model, data, z) in (
                ((@rkppl begin
                    effect ~ Normal(0, 1)
                    @plate for i in 2:3
                        p[i] = logistic(effect * x[i])
                    end
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(p[read[i]])
                    end
                end), (; x, read=[2, 3, 2]), x[[2, 3, 2]]),
                ((@rkppl begin
                    effect ~ Normal(0, 1)
                    @plate for g in levels(group)
                        p[g] = logistic(effect * g)
                    end
                    y .~ Bernoulli.(p[group])
                end), (; group=[4, 2, 4]), [4.0, 2.0, 4.0]),
                ((@rkppl begin
                    effect ~ Normal(0, 1)
                    eta = effect .* x
                    @plate for i in 1:2
                        p[i] = logistic(eta[i])
                    end
                    @plate for i in eachindex(y)
                        y[i] ~ Bernoulli(p[read[i]])
                    end
                end), (; x, read=[2, 1, 2]), x[[2, 1, 2]]))
            filled, direct = sampler(model, y, LogitLink; data), sampler(flat, y, LogitLink; data=(; z))
            for u in (0.3, 40.0, -800.0)
                (value, gradient), (expected, slope) = filled([u]), direct([u])
                @test isfinite(value)
                @test value ≈ expected rtol=1e-13
                @test gradient ≈ slope rtol=1e-12
            end
        end
        # The predictor has a third entry, the probability does not.
        @test_throws "outside `1:2`" (@rkppl begin
            effect ~ Normal(0, 1)
            eta = effect .* x
            @plate for i in 1:2
                p[i] = logistic(eta[i])
            end
            @plate for i in eachindex(y)
                y[i] ~ Bernoulli(p[read[i]])
            end
        end)(; x, read=[2, 1, 3]) | (; y)
    end
    @testset "The entries of a matrix exponential" begin
        # `exp` of a square matrix is not the `exp` of its entries, so a rate
        # that is one of them is read as a value.
        blocks, pick, y = [[0.0 0.1; 0.2 0.0], [0.3 0.4; 0.5 0.1]], [1, 4, 2], [0, 1, 1]
        expected(u) = logpdf(Normal(), u) + sum(logpdf.(Poisson.(exp(exp(u) .* blocks[2])[pick]), y))
        for model in (
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    P = exp.(exp(effect) .* blocks)
                    q = P[k]
                    y .~ Poisson.(q[pick])
                end),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    P = exp.(exp(effect) .* blocks)
                    y .~ Poisson.(P[2][pick])
                end),
                (@rkppl begin
                    effect ~ Normal(0, 1)
                    P = exp.(exp(effect) .* blocks)
                    q = P[2]
                    @plate for i in eachindex(y)
                        y[i] ~ Poisson(q[pick[i]])
                    end
                end))
            plan = model(; blocks, pick, k=2) | (; y)
            value = prepare_query(build_kernel(plan), plan, :sampler)
            for u in (0.3, -1.2)
                @test value([u]) ≈ expected(u)
            end
        end
    end
    @testset "Cells with several observations" begin
        # A cell's gather holds one entry per observation of its group.
        groups, y = [[2, 1], [3], Int[]], [[0, 1], [1], Int[]]
        ragged = sampler((@rkppl begin
            effect ~ Normal(0, 1)
            p = logistic.(effect .* x)
            @plate for i in eachindex(y)
                y[i] .~ Bernoulli.(p[groups[i]])
            end
        end), y, LogitLink; data=(; x, groups))
        nested = sampler((@rkppl begin
            effect ~ Normal(0, 1)
            p = logistic.(effect .* x)
            q = p[rows]
            @plate for i in eachindex(y)
                @plate for j in eachindex(y[i])
                    y[i][j] ~ Bernoulli(q[groups[i][j]])
                end
            end
        end), y, LogitLink; data=(; x, rows=[1, 2, 3], groups))
        named = sampler((@rkppl begin
            effect ~ Normal(0, 1)
            p = logistic.(effect .* x)
            @plate for i in eachindex(y)
                @plate for j in eachindex(y[i])
                    own = p[groups[i][j]]
                    y[i][j] ~ Bernoulli(own)
                end
            end
        end), y, LogitLink; data=(; x, groups))
        direct = sampler((@rkppl begin
            effect ~ Normal(0, 1)
            eta = effect .* x
            @plate for i in eachindex(y)
                @plate for j in eachindex(y[i])
                    y[i][j] ~ Bernoulli(logistic(eta[groups[i][j]]))
                end
            end
        end), y, LogitLink; data=(; x, groups))
        # The outer cell names what its inner cells read.
        outer = sampler((@rkppl begin
            effect ~ Normal(0, 1)
            p = logistic.(effect .* x)
            @plate for i in eachindex(y)
                q = p[groups[i]]
                @plate for j in eachindex(y[i])
                    own = q[j]
                    y[i][j] ~ Bernoulli(own)
                end
            end
        end), y, LogitLink; data=(; x, groups))
        chained = sampler((@rkppl begin
            effect ~ Normal(0, 1)
            p = logistic.(effect .* x)
            @plate for i in eachindex(y)
                @plate for j in eachindex(y[i])
                    y[i][j] ~ Bernoulli(p[groups[i]][j])
                end
            end
        end), y, LogitLink; data=(; x, groups))
        filled = sampler((@rkppl begin
            effect ~ Normal(0, 1)
            @plate for i in eachindex(groups)
                @plate for j in eachindex(groups[i])
                    p[i][j] = logistic(effect * x[groups[i][j]])
                end
            end
            @plate for i in eachindex(y)
                @plate for j in eachindex(y[i])
                    y[i][j] ~ Bernoulli(p[i][j])
                end
            end
        end), y, LogitLink; data=(; x, groups))
        outer_shared = sampler((@rkppl begin
            effect ~ Normal(0, 1)
            @plate for i in eachindex(y)
                q = logistic(effect * x[i])
                @plate for j in eachindex(y[i])
                    y[i][j] ~ Bernoulli(q)
                end
            end
        end), y, LogitLink; data=(; x))
        # One probability for all observations of a group.
        shared = sampler((@rkppl begin
            effect ~ Normal(0, 1)
            p = logistic.(effect .* x)
            @plate for i in eachindex(y)
                @plate for j in eachindex(y[i])
                    y[i][j] ~ Bernoulli(p[i])
                end
            end
        end), y, LogitLink; data=(; x))
        flat = @rkppl begin
            effect ~ Normal(0, 1)
            eta = effect .* x
            y .~ Bernoulli.(logistic.(eta[rows]))
        end
        gathered = sampler(flat, [0, 1, 1], LogitLink; data=(; x, rows=[2, 1, 3]))
        grouped = sampler(flat, [0, 1, 1], LogitLink; data=(; x, rows=[1, 1, 2]))
        for u in (0.3, 40.0, -800.0), (reference, forms) in (
                gathered => (ragged, nested, named, direct, outer, chained, filled),
                grouped => (shared, outer_shared))
            value, gradient = reference([u])
            for cells in forms
                @test first(cells([u])) ≈ value rtol=1e-13
                @test last(cells([u])) ≈ gradient rtol=1e-12
            end
        end
    end
end

end
