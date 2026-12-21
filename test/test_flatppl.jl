module FlatPPLTests

# The FlatPPL entry: RKPPL selects the sampler cut and binds its data;
# ReactiveKernels translates the graph. These tests check the program RKPPL
# assembles around that translation and the bundle it writes. Numerical
# agreement with native RK is checked by the FlatPPL consumer, outside Julia.
using Test, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernels: @traceable
import JSON, SHA
const RK = ReactiveKernels
const P = ReactiveKernelsPPL

const REGRESSION = @rkppl begin
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    mu = a .+ 0.5 .* x
    y .~ Normal.(mu, sigma)
end

regression() = REGRESSION(; x = [-0.8, 0.1, 0.6]) | (; y = [0.3, -0.2, 0.9])

# The predictor entry (`want = :mu`) is the cut's deterministic part over the
# same packed point.
@testset "flatppl_source: program around a translated entry" begin
    plan = regression()
    built = build_kernel(plan)
    out = RK.flatppl_source(built, plan; want = :mu)
    n = built.layout.total
    @test occursin("point = elementof(cartprod(unconstrained = cartpow(reals, $n)))", out.code)
    @test occursin("inputs = point", out.code)
    @test occursin(r"outputs = model\(point\.unconstrained", out.code)
    @test out.meta.format == "RKPPL-FlatPPL-1"
    @test out.meta.want == "mu"
    @test out.meta.coordinates ==
        Dict("unconstrained[$j]" => string(c) for (j, c) in enumerate(coordinate_names(built.layout)))
    # Every bound field holds the entry input it names, with its value.
    data = entry_data(built, plan)
    for (field, input) in out.meta.inputs
        @test out.data[field] == data[Symbol(input)]
        @test occursin("bound.$field", out.code)
    end
    # The program binds only what the entry reads: the predictor reads the
    # data entry's `0.5 .* x`, not the response.
    @test !isempty(out.meta.inputs) && "y" ∉ values(out.meta.inputs)
    @test isempty(out.meta.observations)
    @test isempty(out.meta.correlation_factors)
    @test_throws "at least one sampler coordinate" RK.flatppl_source(
        build_kernel(REGRESSION(; x = [0.1]) | (; y = [0.2], a = 0.0, sigma = 1.0)),
        REGRESSION(; x = [0.1]) | (; y = [0.2], a = 0.0, sigma = 1.0); want = :mu)
end

@testset "flatppl_source: bound data" begin
    @test P._flatppl_data(:k, 3) == ("integers", 3)
    @test P._flatppl_data(:s, 0.5) == ("reals", 0.5)
    @test P._flatppl_data(:x, [1.0, 2.0]) == ("cartpow(reals, 2)", [1.0, 2.0])
    @test P._flatppl_data(:g, [2, 1]) == ("cartpow(integers, 2)", [2, 1])
    # JSON nests a matrix by row.
    @test P._flatppl_data(:X, [1.0 2.0 3.0; 4.0 5.0 6.0]) ==
        ("cartpow(reals, [2, 3])", [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    # Ragged cells use RK's segment record, an empty cell included.
    domain, value = P._flatppl_data(:m, [[1.0, 2.0], Float64[], [3.0]])
    @test domain == "cartprod(values = cartpow(reals, 4), starts = cartpow(integers, 4), " *
        "ends = cartpow(integers, 3))"
    s = RK.flatppl_segments([[1.0, 2.0], Float64[], [3.0]])
    @test value == Dict("values" => s.values, "starts" => s.starts, "ends" => s.ends)
    @test_throws "is empty" P._flatppl_data(:x, Float64[])
    @test_throws "not finite" P._flatppl_data(:x, [1.0, NaN])
    @test_throws "Vector{Tuple{Int64}}" P._flatppl_data(:dims, [(2,), (3,)])
    @test P._flatppl_field(Symbol("##plate_argument#12"), 4) == "d4___plate_argument_12"
end

@testset "flatppl_source: a scalar law's argument is a number" begin
    Term = RK._FlatPPL.Term
    scalar = Term("x", Float64, nothing, nothing, false)
    @test RK._flatppl_function_call(nothing, P._one_distribution_argument,
        Any[scalar, :refused]) === scalar
    mapped = Term("x", Float64, 3, nothing, true)
    @test RK._flatppl_function_call(nothing, P._one_distribution_argument,
        Any[mapped, :refused]) === mapped
    vector = Term("x", Float64, 3, nothing, false)
    @test_throws "refused (it is 3 values)" RK._flatppl_function_call(nothing,
        P._one_distribution_argument, Any[vector, :refused])
end

@testset "write_flatppl: a complete bundle or none" begin
    plan = regression()
    built = build_kernel(plan)
    mktempdir() do root
        dest = joinpath(root, "bundle")
        @test write_flatppl(built, plan, dest; want = :mu) == dest
        @test sort(readdir(dest)) == ["SHA256SUMS", "data.json", "main.flatppl", "map.json"]
        out = RK.flatppl_source(built, plan; want = :mu)
        @test read(joinpath(dest, "main.flatppl"), String) == out.code
        @test JSON.parsefile(joinpath(dest, "map.json"))["coordinates"] == out.meta.coordinates
        for line in readlines(joinpath(dest, "SHA256SUMS"))
            digest, file = split(line, "  ")
            @test digest == bytes2hex(open(SHA.sha256, joinpath(dest, file)))
        end
        @test_throws "already exists" write_flatppl(built, plan, dest; want = :mu)
        # A failing compiler check publishes nothing.
        failed = joinpath(root, "failed")
        @test_throws Base.IOError write_flatppl(built, plan, failed; want = :mu,
            cli = joinpath(root, "no-compiler"))
        @test !ispath(failed)
        @test readdir(root) == ["bundle"]
        generative = joinpath(root, "generative")
        write_flatppl(built, plan, generative; program = :generative)
        @test read(joinpath(generative, "main.flatppl"), String) == flatppl_model(built, plan).code
        @test JSON.parsefile(joinpath(generative, "map.json"))["program"] == "generative"
    end
end

# The generative program states each site's law from its typed record and the
# shared distribution table. Its values and gradients against native RK are
# checked by the FlatPPL consumer, outside Julia.
const DRAWS = @rkppl begin
    tau ~ HalfNormal(1.3)
    m ~ truncated(Normal(0.5, 2.0), -1.0, 3.0)
    s ~ Gamma(2.0, 0.5)
    z[1:3] .~ Normal.(m, tau)
    b[1:2] .~ Normal.(0, 1)
    mu = z[g] .+ b[1] .+ b[2] .* x
    y .~ Normal.(mu, s)
end

@testset "flatppl_model: draws from the typed law records" begin
    plan = DRAWS(; g = [1, 2, 3, 1], x = [-0.8, 0.1, 0.6, 1.2]) | (; y = [0.3, -0.2, 0.9, 0.1])
    built = build_kernel(plan)
    out = flatppl_model(built, plan)
    @test out.meta.program == "generative"
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test sort!(collect(keys(var))) == ["b", "m", "s", "tau", "z"]
    # A half law and a truncation normalize the law on their window; Gamma's
    # scale becomes the table's rate.
    @test occursin("$(var["tau"]) ~ normalize(truncate(Normal(0, 1.3), interval(0.0, inf)))", out.code)
    @test occursin("$(var["m"]) ~ normalize(truncate(Normal(0.5, 2.0), interval(-1.0, 3.0)))", out.code)
    @test occursin("$(var["s"]) ~ Gamma(2.0, (1.0 / 0.5))", out.code)
    # A law with scalar arguments repeats over the site's shape, after the
    # sites it reads.
    @test occursin("$(var["z"]) ~ iid(Normal($(var["m"]), $(var["tau"])), 3)", out.code)
    draw(name) = findfirst("$(var[name]) ~", out.code).start
    @test draw("m") < draw("z") && draw("tau") < draw("z")
    @test out.meta.point[var["tau"]] == "interval(0.0, inf)"
    @test out.meta.point[var["m"]] == "interval(-1.0, 3.0)"
    @test out.meta.point[var["z"]] == "cartpow(reals, 3)"
    # The location is computed from the given sites, never from a view of the
    # packed point (the coefficient block `b`).
    @test !occursin("unconstrained", out.code)
    @test only(out.meta.observations) ∉ values(var)
    # FlatPPL's idiom: the prior measure, the observation kernel, its
    # likelihood at the data, and the Bayes update.
    @test occursin("Pi_prior = Pi_1", out.code)
    @test occursin(r"L = likelihoodof\(K_model, record\(\w+ = bound\.\w+\)\)", out.code)
    @test occursin("Pi_post = bayesupdate(L, Pi_prior)", out.code)
    @test occursin("outputs = logdensityof(Pi_post, point)", out.code)
end

# Positive latent vectors whose laws read per-element data. With the FlatPPL
# tools of this writing, a dotted positive law (`Exponential.(r)`) infers real
# support, so the named posterior's free chart maps zero to zero; a function
# broadcast keeps the support (BRM's RB-4 reproducer, FlatPPLRust snag
# infer-the-suppor-06b0146f). The free chart's round trip, score and gradient
# against native RK are checked by the FlatPPL consumer.
const POSITIVE = @rkppl begin
    sigma[1:2] .~ Exponential.(scale)
    lam[1:2] .~ Gamma.(shape, 0.5)
    y .~ Normal.(0.0, sigma[g] .* lam[g])
end

@testset "flatppl_model: a law with per-element arguments is a function broadcast" begin
    plan = POSITIVE(; scale = [1.0, 2.0], shape = [2.0, 3.5], g = [1, 2, 2, 1]) |
        (; y = [0.3, -0.2, 0.9, 0.1])
    out = flatppl_model(build_kernel(plan), plan)
    var = Dict(v => k for (k, v) in out.meta.sites)
    # Exponential's scale becomes the table's rate; a scalar argument is
    # passed beside the per-element one.
    @test occursin(Regex("$(var["sigma"]) ~ broadcast\\(p1 -> Exponential\\(1\\.0 / \\(p1\\)\\), bound\\.\\w+\\)"), out.code)
    @test occursin(Regex("$(var["lam"]) ~ broadcast\\(\\(p1, p2\\) -> Gamma\\(p1, p2\\), bound\\.\\w+, \\(1\\.0 / 0\\.5\\)\\)"), out.code)
    # No law is a dotted call.
    @test !occursin(r"\b(Exponential|Gamma|Normal)\.\(", out.code)
    @test out.meta.point[var["sigma"]] == "cartpow(interval(0.0, inf), 2)"
    @test out.meta.point[var["lam"]] == "cartpow(interval(0.0, inf), 2)"
end

@testset "flatppl_model: a flat site is a value of its domain" begin
    # A flat law has constant density: the site is `elementof` its domain
    # under `Lebesgue`, and a draw that reads it follows in a kernel of every
    # earlier site (`jointchain`).
    flat = @rkppl begin
        m ~ Flat()
        tau ~ Exponential(1.0)
        z[1:2] .~ Normal.(m, tau)
        y .~ Normal.(z, 1.0)
    end
    bound = flat() | (; y = [0.1, 0.2])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    m, tau, z = var["m"], var["tau"], var["z"]
    @test occursin("$m = elementof(reals)", out.code)
    @test occursin("Pi_1 = joint(Lebesgue(cartprod($m = reals)), lawof(record($tau = $tau)))", out.code)
    @test occursin("K_2 = kernelof(record($z = $z), $m = $m, $tau = $tau)", out.code)
    @test occursin("Pi_2 = jointchain(Pi_1, K_2)", out.code)
    @test occursin("Pi_prior = Pi_2", out.code)
end

# A truncation whose bounds are data. With the FlatPPL tools of this writing,
# a truncated law keeps its interval chart only for bounds set one by one as
# compiler inputs, not for loaded data or one record (FlatPPLRust snag
# construct-the-de-2585fc25), so each bound is an external real whose value
# the bundle carries. The free chart against native RK is checked by the
# FlatPPL consumer.
@testset "flatppl_model: a truncation with data bounds reads externals" begin
    model = @rkppl begin
        m ~ truncated(Normal(0.0, 2.0), lo, hi)
        s ~ Exponential(1.0)
        y .~ Normal.(m, s)
    end
    bound = model(; lo = -1.0, hi = 2.5) | (; y = [0.3, -0.2, 0.9, 0.1])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin("$(var["m"]) ~ normalize(truncate(Normal(0.0, 2.0), interval(x_lo, x_hi)))", out.code)
    @test count("x_lo = external(reals)", out.code) == 1
    @test count("x_hi = external(reals)", out.code) == 1
    @test out.meta.point[var["m"]] == "interval(x_lo, x_hi)"
    @test out.meta.externals == Dict("x_lo" => -1.0, "x_hi" => 2.5)
    @test sort!(collect(values(out.meta.inputs))) == ["y"]
end

# A design matrix assembled from data columns (`DesignMatrix`) is prepared at
# binding: the location cut reads it as bound data. A scale predicted on the
# log scale (`ScalePredictorRef` with `LogLink`) is its predictor's exp,
# applied once (here an intercept: one scale for every row).
function design_plan(; lognormal = false)
    cols = Dict{Symbol,AbstractVector}(:y => [1.0, 2.0, 1.5, 2.5, 3.0, 2.0],
        :x => [0.5, -1.0, 1.5, 0.0, -0.5, 1.0], :w => [0.2, 0.4, -0.3, 1.1, 0.0, -0.7])
    preds = P.PredictorSpec[P.PredictorSpec(:mu, P.IdentityLink,
        P.TermSpec[P.TermSpec(P.MatrixTerm, [:x, :w], (matrix = :X,), :X, :X_term)], :mu)]
    priors = P.PopulationPrior[P.PopulationPrior(:mu, :Intercept, 0.5, 2.0),
        P.PopulationPrior(:mu, :x, 0.0, 1.0), P.PopulationPrior(:mu, :w, 0.0, 0.5)]
    scale, family = :sigma, P.GaussianFam
    if lognormal
        push!(preds, P.PredictorSpec(:logsd, P.IdentityLink,
            P.TermSpec[P.TermSpec(P.InterceptTerm, P.ColumnRef[], NamedTuple(), :Intercept, :intercept)],
            :logsd))
        push!(priors, P.PopulationPrior(:logsd, :Intercept, -0.5, 1.0))
        scale, family = P.ScalePredictorRef(:logsd, P.LogLink), P.LogNormalFam
    end
    return P.StructuralPlan(
        P.LikelihoodSpec[P.LikelihoodSpec(family, P.IdentityLink, :y, :mu, scale, nothing,
            P.ResponseEvidence(:none, nothing, nothing), :y_resp)],
        preds, priors,
        P.SampledParameter[P.SampledParameter(:sigma, :exponential, (arg1 = 1.0,), nothing, :sigma)],
        P.AssignmentSpec[], cols, 6;
        matrices = P.DesignMatrix[P.DesignMatrix(:X, Union{Nothing,Symbol}[nothing, :x, :w], :X)])
end

@testset "flatppl_model: a design matrix is bound data" begin
    plan = design_plan()
    out = flatppl_model(build_kernel(plan), plan)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin(r"\w+ = cartpow\(reals, \[6, 3\]\)", out.code)
    @test occursin(Regex("$(only(out.meta.observations)) ~ broadcast\\(\\(p1, p2\\) -> Normal\\(p1, p2\\), " *
        "\\w+\\(bound\\.\\w+, $(var["mu_coef"])\\), $(var["sigma"])\\)"), out.code)
    @test out.meta.point[var["mu_coef"]] == "cartpow(reals, 3)"
    plan = design_plan(lognormal = true)
    out = flatppl_model(build_kernel(plan), plan)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin(Regex("$(only(out.meta.observations)) ~ broadcast\\(\\(p1, p2\\) -> LogNormal\\(p1, p2\\), " *
        "\\w+\\(bound\\.\\w+, $(var["mu_coef"])\\), exp\\(\\w+\\($(var["logsd_coef"])\\)\\)\\)"),
        out.code)
    @test count("exp", out.code) == 1
end

# A location that is a definition (BRM's delay masses `pmf = censored_pmf(…)`)
# has no predictor node; the lowering reads it over the rows at the plate
# (`_ppl_rows`): one number for every row, or one per row.
@traceable flatppl_shares(mu, sigma, k) =
    exp.(mu .+ sigma .* k) ./ sum(exp.(mu .+ sigma .* k))
const VALUE_LOCATION = @rkppl begin
    mu ~ Normal(-1.0, 0.5)
    sigma ~ Exponential(1.0)
    pmf = flatppl_shares(mu, sigma, k)
    y .~ Normal.(pmf, 0.05)
end

@testset "flatppl_model: a location that is a definition" begin
    bound = VALUE_LOCATION(; k = [1.0, 2.0, 3.0, 4.0]) | (; y = [0.15, 0.2, 0.3, 0.35])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin(Regex("$(only(out.meta.observations)) ~ broadcast\\(\\(p1, p2\\) -> Normal\\(p1, p2\\), " *
        "\\w+\\(bound\\.\\w+, $(var["mu"]), $(var["sigma"])\\), 0\\.05\\)"), out.code)
    # One entry fills every row in Julia's broadcast, which a FlatPPL
    # broadcast over the location does not do: it is refused, not drawn once.
    bound = VALUE_LOCATION(; k = [1.0]) | (; y = [0.15, 0.2, 0.3, 0.35])
    @test_throws r"`y`: a law argument of \(1,\) entries over \(4,\) observations" flatppl_model(
        build_kernel(bound), bound)
end

@testset "flatppl_model: a plate latent is a vector site" begin
    # One number per plate index: a law with shared arguments repeats over the
    # plate (`iid`), one with an argument per index is a function broadcast.
    plate = @rkppl begin
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            e[i] ~ Normal(0, s)
        end
        @plate for k in eachindex(r)
            w[k] ~ Exponential(r[k])
        end
        y .~ Normal.(e .* w[g], 1.0)
    end
    bound = plate(; r = [1.0, 0.75], g = [1, 2, 2]) | (; y = [0.1, 0.2, -0.3])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin("$(var["e"]) ~ iid(Normal(0, $(var["s"])), 3)", out.code)
    @test occursin(Regex("$(var["w"]) ~ broadcast\\(p1 -> Exponential\\(1\\.0 / \\(p1\\)\\), bound\\.\\w+\\)"), out.code)
    @test out.meta.point[var["e"]] == "cartpow(reals, 3)"
    @test out.meta.point[var["w"]] == "cartpow(interval(0.0, inf), 2)"
end

@testset "flatppl_model: a site without a FlatPPL form yet is refused" begin
    # A recurrence reads its own earlier values: no draw states it yet.
    walk = @rkppl begin
        phi ~ Normal(0, 0.5)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                innovation ~ Normal(0, 1)
                h[t] = phi * h[t - 1] + innovation
            end
        end
        y .~ Normal.(h, 0.3)
    end
    bound = walk(; T = 3) | (; y = [0.1, 0.2, -0.1])
    @test_throws "has no FlatPPL form yet" flatppl_model(build_kernel(bound), bound)
    # Observations without a draw are one likelihood term; while
    # ReactiveKernels does not translate it, the response is refused with
    # ReactiveKernels' reason.
    counts = @rkppl begin
        a ~ Normal(0.0, 1.0)
        y .~ Poisson.(exp.(a .+ x))
    end
    bound = counts(; x = [-0.5, 0.5]) | (; y = [1, 2])
    @test_throws r"`y`: a likelihood ReactiveKernels does not translate yet \(.+\) has no FlatPPL form yet" flatppl_model(build_kernel(bound), bound)
    prior = @rkppl begin
        a ~ Normal(0, 1)
    end
    @test_throws "observes no response" flatppl_model(build_kernel(prior()), prior())
end

end
