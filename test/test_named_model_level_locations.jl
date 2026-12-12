module NamedModelLevelLocationTests
using DifferentiationInterface, Distributions, Enzyme, Random, ReactiveKernels,
    ReactiveKernelsPPL, Test
using LogExpFunctions: logistic
import ReactiveKernelsPPL: LatentTerm

# A response location may name one model-level value that reads per-cell
# latents, such as the sum of a `@plate` of `@scan` trajectories whose start
# is a latent with a sampled scale. As in Julia, naming the value changes
# neither whether the program is legal nor its density (`rkppl-use` §9; user
# decision `0fbe312`). The named form took `_lower_location`'s latent arm,
# which reads its location through a LatentTerm. A LatentTerm reads a plate
# latent or a derived column, and only a per-observation definition is a
# derived column, so the contract refused the model-level one with "latent
# term over total needs a per-cell latent parameter (a `PlateParameter`) or a
# derived column that transforms one" while its inline twin
# `y .~ Normal.(sum(paths), 1.0)` built (snag `named-model-scop-ac12f2bb`;
# BRM emits this shape for a cell read whole at model scope).

const DATA = (; site = [1, 2, 3], nt = 4, step_sd = 0.3)
const OBS = (; y = [0.4, 0.9, 1.7, 1.2])

# One trajectory per cell. `law` is the start's law, `seed` the trajectory's
# first entry.
trajectories(law, seed) = quote
    r ~ Normal(0.0, 1.0)
    s ~ HalfNormal(0.5)
    rho = logistic.(r)
    @plate for i = eachindex(site)
        start[i] .~ $law
        start_i = start[i]
        w[i] .~ Normal.(fill(0.0, nt), 1.0)
        w_i = w[i]
        @scan begin
            x[1] = $seed
            for k = 2:nt
                x[k] = rho * x[k - 1] + step_sd * w_i[k]
            end
        end
        paths[i] = x
    end
end
# A plate of scalar latents whose law reads sampled parameters.
const SCALARS = quote
    m ~ Normal(0.0, 1.0)
    tau ~ HalfNormal(1.0)
    @plate for i = eachindex(site)
        th[i] ~ Normal(m, tau)
    end
end
named(body, rhs) = Expr(:block, body.args..., :(total = $rhs),
    :(y .~ Normal.(total, 1.0)))
inline(body, rhs) = Expr(:block, body.args..., :(y .~ Normal.($rhs, 1.0)))

cell(v, i) = v isa AbstractMatrix ? view(v, :, i) : v[i]

# The response's log likelihood from the constrained parameters `p`.
function trajectory_loglik(p; seed_scaled = false, divisor = 1)
    rho = logistic(p.r)
    total = zeros(DATA.nt)
    for i in eachindex(DATA.site)
        x = zeros(DATA.nt)
        x[1] = (seed_scaled ? p.s : 1.0) * only(cell(p.start, i))
        for k in 2:DATA.nt
            x[k] = rho * x[k - 1] + DATA.step_sd * cell(p.w, i)[k]
        end
        total .+= x
    end
    return sum(logpdf.(Normal.(total ./ divisor, 1.0), OBS.y))
end
scalar_loglik(p) = sum(logpdf.(Normal.(sum(p.th), 1.0), OBS.y))

function bound(ast)
    cols = merge(DATA, OBS)
    return bind_data(lower_rkppl(ast, keys(cols); mod = @__MODULE__,
        conditioned = (:y,)), cols)
end

# The named program builds and keeps `total` one model-level value; its
# likelihood is the oracle's at two points; it has its inline twin's
# coordinates and density; and its native Enzyme Reverse gradient matches
# central differences.
function check(body, rhs, oracle)
    plan = bound(named(body, rhs))
    loc = only(r.predictor for r in plan.responses if r.response === :y)
    @test any(a -> a.name === :total, plan.assignments)
    @test !any(d -> d.name === :total, plan.derived)
    @test all(p -> p.name !== loc ||
        all(t -> t.kind !== LatentTerm, p.terms), plan.predictors)
    built = build_kernel(plan)
    twin = bound(inline(body, rhs))
    tbuilt = build_kernel(twin)
    @test coordinate_names(built.layout) == coordinate_names(tbuilt.layout)
    dim = built.layout.total
    likelihood = prepare_query(built, plan, :likelihood)
    density = prepare_query(built, plan, :sampler)
    tdensity = prepare_query(tbuilt, twin, :sampler)
    sampler = prepare_sampler(built, plan, zeros(dim);
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    rng = Xoshiro(20261211)
    for _ in 1:2
        u = 0.4 .* randn(rng, dim)
        @test likelihood(u) ≈ oracle(constrain(built.layout, u)) rtol = 1e-12
        @test density(u) ≈ tdensity(u) rtol = 1e-14
        g = zeros(dim)
        value, _ = sampler_value_and_gradient!(sampler, g, u)
        @test value ≈ density(u) rtol = 1e-12
        h = 1e-6
        fd = [(density(u .+ h .* (1:dim .== k)) -
               density(u .- h .* (1:dim .== k))) / 2h for k in 1:dim]
        @test g ≈ fd rtol = 1e-6
    end
end

@testset "a named model-level value reading plate latents as a location" begin
    sampled = trajectories(:(Normal.(0.0, s)), :start_i)
    @testset "sum of trajectories whose start has a sampled scale" check(
        sampled, :(sum(paths)), trajectory_loglik)
    @testset "the sampled scalar in the trajectory's seed" check(
        trajectories(:(Normal.(0.0, 1.0)), :(s * start_i)), :(sum(paths)),
        p -> trajectory_loglik(p; seed_scaled = true))
    @testset "a composition of the sum" check(sampled, :(sum(paths) ./ 3),
        p -> trajectory_loglik(p; divisor = 3))
    # A sum of scalar plate latents already lowered as its twin; the narrowed
    # arm keeps it so.
    @testset "sum of scalar plate latents" check(SCALARS, :(sum(th)),
        scalar_loglik)
end

# A per-observation definition reading a plate latent still lowers through
# the LatentTerm, as a derived column, and a pure alias of a plate latent
# reads that latent.
@testset "a per-observation latent transform keeps its LatentTerm" begin
    latent_location(defs...) = Expr(:block,
        :(sigma ~ Exponential(1)),
        Expr(:macrocall, Symbol("@plate"), LineNumberNode(1),
            Expr(:for, :(i = eachindex(x_obs)),
                Expr(:block, :(x_true[i] ~ Normal(0, 1))))),
        defs...,
        :(y .~ Normal.(w, sigma)), :(x_obs .~ Normal.(x_true, 0.5)))
    for (defs, column) in (((:(a ~ Normal(0, 1)), :(w = a .+ x_true)), :w),
            ((:(w = x_true),), :x_true),
            ((:(v = x_true), :(w = v)), :x_true))
        plan = lower_rkppl(latent_location(defs...), (:y, :x_obs);
            conditioned = (:y, :x_obs))
        yloc = only(p for p in plan.predictors if p.name === :y_loc)
        @test only(yloc.terms).kind === LatentTerm
        @test only(yloc.terms).columns == [column]
        column === :w && @test any(d -> d.name === :w, plan.derived)
    end
end

end
