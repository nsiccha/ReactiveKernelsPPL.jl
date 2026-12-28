module InverseLinkAliases

using ReactiveKernelsPPL, ReactiveKernelsJAX, Test
import LogExpFunctions, StatsFuns

module Links
import LogExpFunctions, StatsFuns
const probability = StatsFuns.normcdf
const eventprob = LogExpFunctions.cexpexp
end
using .Links: probability, eventprob

function shared(head, data; mod = @__MODULE__)
    source = quote
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        eta = a .+ b .* x
        p = $head.(eta)
        q = p[rows]
        y .~ Bernoulli.(q)
        z .~ Normal.(p, 1.0)
    end
    return bind_data(lower_rkppl(source, data; mod, conditioned = (:y, :z)), data)
end

@testset "A gather reads the probit predictor while a second response reads probabilities" begin
    data = (; x = [-1.0, 1.0], rows = [2, 1, 2], y = [0, 1, 0], z = [0.6, 0.3])
    for head in (:probability, :(Links.probability), :(StatsFuns.normcdf), :normcdf)
        plan = shared(head, data)
        @test [r.link for r in plan.responses] ==
            [ReactiveKernelsPPL.ProbitLink, ReactiveKernelsPPL.IdentityLink]
        built = build_kernel(plan)
        likelihood = prepare_query(built, plan, :likelihood)
        p = prepare_query(built, plan, (:p,))
        q = prepare_query(built, plan, (:q,))
        for u in ([4.0, 5.0], [0.2, 0.5])
            eta = u[1] .+ u[2] .* data.x
            probs = StatsFuns.normcdf.(eta)
            # At eta = 9 the probability rounds to one, but log P(y = 0) is finite.
            binary = sum(zip(data.y, eta[data.rows])) do (y, t)
                y == 0 ? StatsFuns.normlogccdf(t) : StatsFuns.normlogcdf(t)
            end
            @test p(u) ≈ probs
            @test q(u) ≈ probs[data.rows]
            @test likelihood(u) ≈ binary + sum(StatsFuns.normlogpdf.(data.z .- probs))
        end
        src = jax_source(built, plan; values = (:p, :q))
        @test occursin("UNTRANSLATED = {}", string(src))
    end
end

@testset "An imported complementary log-log alias also keeps the predictor" begin
    data = (; x = [-1.0, 1.0], rows = [2, 1, 2], y = [0, 0, 0], z = [0.6, 0.3])
    plan = shared(:eventprob, data)
    @test [r.link for r in plan.responses] ==
        [ReactiveKernelsPPL.CloglogLink, ReactiveKernelsPPL.IdentityLink]
    built = build_kernel(plan)
    u = [1.5, 2.5]
    eta = u[1] .+ u[2] .* data.x
    probs = LogExpFunctions.cexpexp.(eta)
    @test prepare_query(built, plan, (:p,))(u) ≈ probs
    @test prepare_query(built, plan, :likelihood)(u) ≈
        -sum(exp, eta[data.rows]) + sum(StatsFuns.normlogpdf.(data.z .- probs))
    @test occursin("UNTRANSLATED = {}", string(jax_source(built, plan; values = (:p, :q))))
end

# 0.2.165 stopped on every one of these with a MethodError.
@testset "An inner cell keeps the predictor of an alias its enclosing cell calls" begin
    data = (; x = [-1.0, 1.0], y = [[0, 1], [0]])
    for head in (:probability, :(Links.probability), :normcdf)
        enclosing = quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                p = $head(a * x[i])
                @plate for j in eachindex(y[i])
                    y[i][j] ~ Bernoulli(p)
                end
            end
        end
        inner = quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(y)
                eta = a * x[i]
                @plate for j in eachindex(y[i])
                    p = $head(eta)
                    y[i][j] ~ Bernoulli(p)
                end
            end
        end
        for source in (enclosing, inner)
            plan = bind_data(lower_rkppl(source, data; mod = @__MODULE__,
                conditioned = (:y,)), data)
            @test all(r -> r.link === ReactiveKernelsPPL.ProbitLink, plan.responses)
            likelihood = prepare_query(build_kernel(plan), plan, :likelihood)
            # At a = 9 the probability of group 2 rounds to one, but log P(y = 0) is finite.
            for a in (0.4, 9.0)
                @test likelihood([a]) ≈ sum(eachindex(data.y)) do i
                    sum(y -> y == 0 ? StatsFuns.normlogccdf(a * data.x[i]) :
                        StatsFuns.normlogcdf(a * data.x[i]), data.y[i])
                end
            end
        end
    end
end

module Other
const probability = identity
const eventprob = identity
normcdf(x) = 0.25
end
module Mutable
import StatsFuns
probability = StatsFuns.normcdf
normcdf = StatsFuns.normcdf
end

@testset "Only the constant function binding identifies a link" begin
    data = (; x = [-1.0, 1.0], rows = [2, 1, 2], y = [0, 1, 0], z = [0.6, 0.3])
    for (mod, head) in ((@__MODULE__, :(Other.normcdf)), (Other, :probability),
            (Other, :eventprob), (Mutable, :probability), (Mutable, :normcdf))
        plan = shared(head, data; mod)
        @test all(r -> r.link === ReactiveKernelsPPL.IdentityLink, plan.responses)
    end
    source = quote
        a ~ Normal(0, 1)
        y .~ Bernoulli.(probability.(a .* x))
    end
    # As in test_activity_roles.jl, a model value shadows the module function.
    @test_throws "which is a model value" lower_rkppl(source,
        (; data.x, probability = data.z, y = [0, 1]); mod = @__MODULE__, conditioned = (:y,))

    shifted = quote
        a ~ Normal(0, 1)
        p = probability.(1.0, 2.0, a .* x)
        y .~ Bernoulli.(p)
    end
    inputs = (; data.x, y = [0, 1])
    plan = bind_data(lower_rkppl(shifted, inputs; mod = @__MODULE__, conditioned = (:y,)), inputs)
    @test only(plan.responses).link === ReactiveKernelsPPL.IdentityLink
    @test prepare_query(build_kernel(plan), plan, (:p,))([0.5]) ≈
        StatsFuns.normcdf.(1.0, 2.0, 0.5 .* data.x)
end

end
