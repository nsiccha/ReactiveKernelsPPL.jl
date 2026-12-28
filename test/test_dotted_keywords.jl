module DottedKeywordTests
using ReactiveKernels, ReactiveKernelsPPL, Distributions, DifferentiationInterface, Enzyme, Test
using LogExpFunctions: logsumexp
using Statistics: mean

# Julia's broadcast pairs up the entries of positional arguments only. A
# keyword's value goes whole to each call (snag dotted-vector-ex-349aedee):
# `f.(x; by = w)` is `[f(v; by = w) for v in x]`, however long `w` is.

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

weighted_total(v; weight) = weight * sum(v)
shifted(x; by = 0.0) = x + by
centred(x; ref) = x - sum(ref) / length(ref)
scaled(x, z; scale = 1.0, by = 0.0) = scale * x * z + by

const x = [0.3, -0.2, 0.5, 0.1]
const y = [0.2, -0.4, 0.1, 0.6]
const t = [[1.0], [1.0, 2.0], [1.0], Float64[]]
const w = [1.0, 2.0, 3.0]
const n = [1, 0, 2, 1]
const DATA = (; t, x, y, w, n)

program(block) = Expr(:block, :(a ~ Normal(0, 1)), :(b ~ Normal(0, 1)),
    :(s ~ Exponential(1)), filter(st -> !(st isa LineNumberNode), block.args)...)
lowered(block, data = DATA) = lower_rkppl(program(block), data; mod = @__MODULE__,
    conditioned = (:y,))
named(block, data = DATA) = lower_rkppl(program(block), Tuple(keys(data));
    mod = @__MODULE__, conditioned = (:y,))

normal(mu, s, y) = sum(logpdf.(Normal.(mu, s), y); init = 0.0)
# A parameter no density reads is not in the layout.
prior(q) = sum(logpdf(k === :s ? Exponential(1) : Normal(), q[k])
    for k in (:a, :b, :s) if haskey(q, k); init = 0.0)

function differences(f, p)
    h = cbrt(eps(Float64))
    return map(eachindex(p)) do i
        up, down = copy(p), copy(p)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / 2h
    end
end

# The sampler's density against `oracle(q)`, the log likelihood of the
# constrained values `q` written with Distributions, plus the priors.
function check(plan, oracle, data = DATA; gradient = false)
    original = deepcopy(data)
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    target(p) = (q = constrain(built.layout, p);
        oracle(q) + prior(q) + logjac(built.layout, p))
    p = [0.3sin(i) for i in 1:built.layout.total]
    @test Base.invokelatest(prepare_query(built, bound, :sampler), p) ≈ target(p)
    if gradient
        replayed = ReactiveKernelsPPL._eval_kernel_def(kernel_expr(bound, built.layout))
        replay = prepare_query((; spec = replayed, layout = built.layout), bound, :sampler)
        @test Base.invokelatest(replay, p) ≈ target(p)
        sampler = prepare_sampler(built, bound, zeros(length(p)); backend = BACKEND)
        value, grad = sampler_value_and_gradient!(sampler, similar(p), p)
        @test value ≈ target(p)
        @test grad ≈ differences(target, p) rtol = 1e-5 atol = 1e-7
    end
    @test isequal(data, original)
    return built
end

cells(loc) = quote
    @plate for i in eachindex(x)
        pred[i] = (a + b * x[i]) .* t[i]
    end
    loc = $loc
    y .~ Normal.(loc, s)
end
predictions(q, d) = [(q.a + q.b * d.x[i]) .* d.t[i] for i in eachindex(d.x)]
totals(q, weight, d = DATA) = weighted_total.(predictions(q, d); weight)

@testset "one result per plate cell, the keyword shared by every call" begin
    for (loc, weight) in (
            :(weighted_total.(pred; weight = 2.0)) => q -> 2.0,
            :(weighted_total.(pred, weight = 2.0)) => q -> 2.0,
            :(weighted_total.(pred; weight = exp(b) + 1)) => q -> exp(q.b) + 1)
        check(lowered(cells(loc)), q -> normal(totals(q, weight(q)), q.s, y))
    end
    check(lowered(cells(:(weighted_total.(pred; weight = b)))),
        q -> normal(totals(q, q.b), q.s, y); gradient = true)
    # The call written in the law itself.
    inline = cells(:unused)
    filter!(st -> !Meta.isexpr(st, :(=)), inline.args)
    inline.args[end] = :(y .~ Normal.(weighted_total.(pred; weight = b), s))
    check(lowered(inline), q -> normal(totals(q, q.b), q.s, y))
    # No cells at all, and a program whose size does not follow their number.
    empty_data = map(empty, DATA)
    check(lowered(cells(:(weighted_total.(pred; weight = b))), empty_data),
        q -> 0.0, empty_data)
    many = map(v -> repeat(v, 25), DATA)
    source(d) = (plan = bind_data(lowered(cells(:(weighted_total.(pred; weight = b))), d), d);
        string(kernel_expr(plan, build_kernel(plan).layout)))
    @test length(source(many)) <= length(source(DATA)) + 40
end

@testset "a keyword of a call over columns" begin
    cases = (
        (:(shifted.(b .* x; by = 0.5)), q -> shifted.(q.b .* x; by = 0.5)),
        (:(shifted.(b .* x, by = a)), q -> shifted.(q.b .* x; by = q.a)),
        (:(a .+ scaled.(b, x; scale = a, by = 0.1)),
            q -> q.a .+ scaled.(q.b, x; scale = q.a, by = 0.1)),
        (:(shifted.(shifted.(b .* x; by = a); by = 1.0)), q -> q.b .* x .+ q.a .+ 1.0),
        # Whole columns, also of another length than the observations.
        (:(centred.(b .* x; ref = x)), q -> q.b .* x .- mean(x)),
        (:(centred.(b .* x; ref = w)), q -> q.b .* x .- 2.0),
        (:(centred.(b .* x; ref = a .* w)), q -> q.b .* x .- 2q.a),
        (:(b .* centred.(x; ref = x)), q -> q.b .* (x .- mean(x))),
        (:(b .* round.(x; digits = 1)), q -> q.b .* round.(x; digits = 1)),
        # A keyword's column gives the result no rows.
        (:(centred.(b; ref = x) .* x), q -> (q.b - mean(x)) .* x),
        (:(sum(shifted.(w; by = a)) .* x), q -> (6.0 + 3q.a) .* x),
    )
    for (loc, mu) in cases, lower in (named, lowered)
        check(lower(quote
            loc = $loc
            y .~ Normal.(loc, s)
        end), q -> normal(mu(q), q.s, y))
    end
    check(named(quote
        by = 2a
        ref = b .* x
        loc = shifted.(centred.(b .* x; ref); by)
        y .~ Normal.(loc, s)
    end), q -> normal(q.b .* (x .- mean(x)) .+ 2q.a, q.s, y); gradient = true)
end

@testset "a keyword inside a composition of predictors" begin
    for (sd, scale) in (
            :(shifted.(eta; by = b)) => (q, eta) -> eta .+ q.b,
            :(centred.(eta; ref = w)) => (q, eta) -> eta .- 2.0,
            :(centred.(eta; ref = w .* b)) => (q, eta) -> eta .- 2q.b,
            :(centred.(x; ref = eta)) => (q, eta) -> x .- mean(eta))
        check(named(quote
            eta = a .+ b .* x
            sd = exp.($sd)
            y .~ Normal.(eta, sd)
        end), q -> (eta = q.a .+ q.b .* x; normal(eta, exp.(scale(q, eta)), y)))
    end
    check(named(quote
        eta = a .+ b .* x
        sd = exp.(centred.(eta; ref = eta))
        y .~ Normal.(eta, sd)
    end), q -> (eta = q.a .+ q.b .* x; normal(eta, exp.(eta .- mean(eta)), y));
        gradient = true)
end

@testset "a keyword in a plate cell" begin
    for (cell, mu) in (
            :(sum(shifted.(t[i]; by = b); init = 0.0)) =>
                q -> [sum(shifted.(t[i]; by = q.b); init = 0.0) for i in eachindex(t)],
            # One keyword value per cell is one call per cell, never the whole
            # column to each call.
            :(b * round(x[i]; digits = n[i])) =>
                q -> [q.b * round(x[i]; digits = n[i]) for i in eachindex(x)],
            :(sum(centred.(t[i]; ref = x)) + b) =>
                q -> [sum(centred.(t[i]; ref = x)) + q.b for i in eachindex(t)])
        check(lowered(quote
            @plate for i in eachindex(x)
                u[i] = $cell
            end
            y .~ Normal.(u, s)
        end), q -> normal(mu(q), q.s, y))
    end
end

@testset "a keyword beside a declared array" begin
    g = [1, 3, 2, 1]
    data = (; DATA..., g)
    zprior(q) = sum(logpdf.(Normal(), q.z))
    for (loc, mu) in (
            :(shifted.(z; by = a)[g] .* x) => q -> (q.z .+ q.a)[g] .* x,
            :(shifted.(z[g]; by = a)) => q -> q.z[g] .+ q.a,
            :(centred.(b .* x; ref = z)) => q -> q.b .* x .- mean(q.z),
            :(centred.(z[g]; ref = z)) => q -> q.z[g] .- mean(q.z))
        check(named(quote
            z[1:3] .~ Normal.(0, 1)
            loc = $loc
            y .~ Normal.(loc, s)
        end, data), q -> normal(mu(q), q.s, y) + zprior(q), data)
    end
end

@testset "a keyword beside integers summed out" begin
    trials = [2, 5, 1]
    observed = [1.2, 3.9, 0.1]
    # Each `k[i]` enters one call. The keyword is the same in all of them.
    model = @rkppl begin
        b ~ Normal(0, 1)
        k[axes(trials, 1)] .~ Binomial.(trials, 0.35)
        y .~ Normal.(shifted.(k; by = b), 0.7)
    end
    plan = marginalize(model(; trials), :k) | (; y = observed)
    expected(b) = logpdf(Normal(), b) + sum(zip(trials, observed)) do (m, yi)
        logsumexp([logpdf(Binomial(m, 0.35), k) + logpdf(Normal(k + b, 0.7), yi) for k in 0:m])
    end
    density = prepare_query(build_kernel(plan), plan, :sampler)
    @test all(b -> density([b]) ≈ expected(b), (-0.4, 0.8))
    # A keyword reads the whole array at every element, and summing out element
    # by element needs terms that read `k` only at their own.
    joined = @rkppl begin
        k[axes(trials, 1)] .~ Binomial.(trials, 0.35)
        y .~ Normal.(centred.(k; ref = k), 0.7)
    end
    refused = marginalize(joined(; trials), :k) | (; y = observed)
    @test_throws "only at their own element" build_kernel(refused)
end

# What each entry reads (`jax_source(…; structure = true)`): the operands' own
# elements beside a keyword of data, everything beside one of parameters.
@testset "a keyword in the structure read-out" begin
    data = (; DATA..., g = [1, 3, 2, 1])
    for (loc, terms) in (
            :(shifted.(z[g]; by = 0.5)) => [(:z, :index)],
            :(centred.(z[g]; ref = w)) => [(:z, :index)],
            :(shifted.(z[g]; by = a)) => [(:a, :shared), (:z, :everything)],
            :(centred.(z[g]; ref = z)) => [(:z, :everything)])
        plan = bind_data(named(quote
            z[1:3] .~ Normal.(0, 1)
            loc = $loc
            y .~ Normal.(loc, s)
        end, data), data)
        built = build_kernel(plan)
        read = ReactiveKernelsPPL._sr_expr(ReactiveKernelsPPL._structure_context(built, plan,
            kernel_expr(plan, built.layout)), :loc)
        @test sort!([(term.array, term.form) for term in read.terms]) == terms
    end
end
end
