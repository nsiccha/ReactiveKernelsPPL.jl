module ScanBoundExpressionTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions
using ReactiveKernelsJAX
import DifferentiationInterface as DI
import Enzyme

# A top-level `@scan` loop `for t in 2:length(y)` evaluates its bound once,
# before the loop, as Julia does: it is the model that defines
# `T = length(y)` above the scan and runs `for t in 2:T` (todo `0sp3554`).
# Each case writes one model both ways and checks that the two have the same
# coordinates, structure, density and gradient, at several data lengths; the
# latent case also checks the density against an independent recursion.

nl(x, m, s) = logpdf(Normal(m, s), x)

# The model with `T = <bound>` above its scan and `for t in lo:T`, from the one
# that writes `for t in lo:<bound>`.
function named(ast::Expr)
    out = Any[]
    for st in ast.args
        if Meta.isexpr(st, :macrocall) && st.args[1] === Symbol("@scan")
            block = deepcopy(st.args[end])
            k = findlast(a -> Meta.isexpr(a, :for), block.args)
            range = block.args[k].args[1].args[2]
            push!(out, :(T = $(range.args[3])))
            range.args[3] = :T
            push!(out, Expr(:macrocall, st.args[1:end-1]..., block))
        else
            push!(out, st)
        end
    end
    return Expr(:block, out...)
end

build(ast, data, observed) = begin
    plan = lower_rkppl(ast, data; conditioned = observed, mod = @__MODULE__)
    bound = bind_data(plan, data)
    (; plan, bound, built = build_kernel(bound))
end

structure(f) = [(e.kind, e.depth) for e in recipe_inventory(f.built.spec)
    if e.kind !== :ordinary]

function value_and_gradient(f, u)
    sampler = prepare_sampler(f.built, f.bound, u;
        backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
    return sampler_value_and_gradient!(sampler, similar(u), u)
end

query(f, name, u) = Base.invokelatest(prepare_query(f.built, f.bound, name), u)

# The expression and named spellings of `ast` agree on `data`.
function parity(ast, data, observed)
    e, n = build(ast, data, observed), build(named(ast), data, observed)
    @test coordinate_names(e.built.layout) == coordinate_names(n.built.layout)
    @test structure(e) == structure(n)
    u = [0.1cos(i) for i in 1:e.built.layout.total]
    for name in (:prior, :likelihood)
        @test query(e, name, u) == query(n, name, u)
    end
    ve, ge = value_and_gradient(e, u)
    vn, gn = value_and_gradient(n, u)
    @test ve == vn
    @test ge == gn
    return e, u
end

const LATENT = quote
    phi_raw ~ Normal(0, 1)
    sigma ~ Exponential(1)
    phi = tanh(phi_raw)
    @scan begin
        u[1] ~ Normal(0, 1)
        for t in 2:length(y)
            eps ~ Normal(0, 1)
            u[t] = phi * u[t - 1] + eps
        end
    end
    y .~ Normal.(u, sigma)
end

# `LATENT`'s log density on the unconstrained coordinates, written as plain
# Julia: `sigma = exp(u[2])` contributes its log Jacobian `u[2]`.
function latent_logdensity(u, y)
    phi_raw, ls = u[1], u[2]
    phi, sigma = tanh(phi_raw), exp(ls)
    lp = nl(phi_raw, 0, 1) + logpdf(Exponential(1), sigma) + ls
    z = u[3]
    lp += nl(z, 0, 1) + nl(y[1], z, sigma)
    for t in 2:length(y)
        e = u[t + 2]
        z = phi * z + e
        lp += nl(e, 0, 1) + nl(y[t], z, sigma)
    end
    return lp
end

emitted(f) = string(Base.remove_linenums!(kernel_expr(f.bound, f.built.layout)))

@testset "a latent scan's expression bound is its named length" begin
    for n in (1, 2, 5, 40)
        y = [0.3sin(t) for t in 1:n]
        f, u = parity(LATENT, (; y), (:y,))
        # One innovation per step: the trajectory has length(y) entries.
        @test f.built.layout.total == 2 + n
        # The density, against the recursion written out.
        phi_raw, ls, z0, eps = u[1], u[2], u[3], u[4:end]
        phi, sigma = tanh(phi_raw), exp(ls)
        traj = [z0]
        for e in eps
            push!(traj, phi * traj[end] + e)
        end
        @test query(f, :likelihood, u) ≈ sum(nl.(y, traj, sigma))
        @test query(f, :prior, u) ≈ nl(phi_raw, 0, 1) +
            logpdf(Exponential(1), sigma) + nl(z0, 0, 1) + sum(nl.(eps, 0, 1); init = 0.0)
        # Value and gradient, against Enzyme's ordinary reverse pass over the
        # plain Julia density.
        v, g = value_and_gradient(f, u)
        vj, gj = DI.value_and_gradient(latent_logdensity,
            DI.AutoEnzyme(; mode = Enzyme.Reverse), u, DI.Constant(y))
        @test v ≈ vj rtol = 1e-12
        @test g ≈ gj rtol = 1e-10 atol = 1e-12
    end
    # The loop is retained: a longer series has the same program structure and
    # the same emitted kernel, which reads the length from the data.
    short = build(LATENT, (; y = zeros(3)), (:y,))
    long = build(LATENT, (; y = zeros(60)), (:y,))
    @test structure(short) == structure(long)
    @test any(e -> e[1] === :scan, structure(long))
    @test emitted(short) == emitted(long)
    # Rebinding reads the new data's length.
    m = RKPPLModel(LATENT, @__MODULE__)
    for n in (4, 9)
        b = m() | (; y = zeros(n))
        @test build_kernel(b).layout.total == 2 + n
    end
end

@testset "a centered scan's expression bound reads data arithmetic" begin
    ast = quote
        phi ~ Normal(0, 0.5)
        s ~ Exponential(1)
        @scan begin
            h[1] ~ Normal(0, 1)
            h[2] ~ Normal(0, 1)
            for t in 3:(length(x) + k)
                h[t] ~ Normal(phi * h[t - 1] - 0.1 * h[t - 2], s)
            end
        end
        y .~ Normal.(h, 1)
    end
    for (n, k) in ((3, 1), (10, 3))
        data = (; y = [0.2t for t in 1:n], x = zeros(n - k), k)
        f, _ = parity(ast, data, (:y,))
        # One coordinate per step of the trajectory: `length(x) + k` entries.
        @test coordinate_names(f.built.layout)[3:end] == [Symbol("h.", t) for t in 1:n]
    end
end

const OBSERVED = quote
    phi ~ Uniform(-1, 1)
    sigma ~ Exponential(1)
    a ~ Normal(0, 1)
    @scan begin
        y[1] ~ Normal(a, sigma / sqrt(1 - phi^2))
        for t in 2:length(y)
            y[t] ~ Normal(a + phi * (y[t - 1] - a), sigma)
        end
    end
end

@testset "an observed scan's expression bound reads the observed series" begin
    for n in (2, 7, 30)
        parity(OBSERVED, (; y = [0.4sin(0.9t) for t in 1:n]), (:y,))
    end
end

isdefined(@__MODULE__, :rk_jax_evaluate) ||
    include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

prepare_inputs(src) =
    first.(only(g for g in src.functions if g.name == "prepare_data").inputs)

# Standalone JAX reads the generated bound from the data as the named length
# does: the same inputs, the same source at every length, and the density
# and gradient of the plain Julia recursion.
@testset "a JAX export of an expression bound reads its length from the data" begin
    lines = Int[]
    for n in (3, 12)
        data = (; y = [0.3sin(t) for t in 1:n])
        f = build(LATENT, data, (:y,))
        src = jax_source(f.built, f.bound)
        @test occursin("UNTRANSLATED = {}", string(src))
        reference = build(named(LATENT), data, (:y,))
        @test prepare_inputs(src) == prepare_inputs(jax_source(reference.built, reference.bound))
        push!(lines, count(==('\n'), string(src)))
        if rk_jax_available()
            raw = Tuple(getproperty(data, Symbol(k)) for k in prepare_inputs(src))
            u = [0.1cos(i) for i in 1:f.built.layout.total]
            result = rk_jax_evaluate(src, "log_density", (u, raw...); grad = true, prepare = true)
            vj, gj = DI.value_and_gradient(latent_logdensity,
                DI.AutoEnzyme(; mode = Enzyme.Reverse), u, DI.Constant(data.y))
            @test result.value ≈ vj rtol = 1e-10
            @test result.grad ≈ gj rtol = 1e-8 atol = 1e-10
        else
            @info "RK_JAX_PYTHON is not set: scan bound JAX parity skipped"
            @test_skip false
        end
    end
    @test lines[1] == lines[2]
end

@rkppl sbe_ar1(phi, s, obs) = begin
    @scan begin
        h[1] ~ Normal(0, 1)
        for t in 2:length(obs)
            h[t] ~ Normal(phi * h[t - 1], s)
        end
    end
    return h
end
@rkppl sbe_ar1_n(phi, s, n) = begin
    @scan begin
        h[1] ~ Normal(0, 1)
        for t in 2:n
            h[t] ~ Normal(phi * h[t - 1], s)
        end
    end
    return h
end

@testset "a top-level submodel call's scan bound is an expression" begin
    body(call) = quote
        phi ~ Normal(0, 0.5)
        s ~ Exponential(1)
        sigma ~ Exponential(1)
        a ~ $call
        y .~ Normal.(a, sigma)
    end
    named_length = Expr(:block, :(T = length(y)), body(:(sbe_ar1_n(phi, s, T))).args...)
    for n in (2, 6)
        data = (; y = [0.1t for t in 1:n])
        reference = build(named_length, data, (:y,))
        u = [0.1cos(i) for i in 1:reference.built.layout.total]
        vr, gr = value_and_gradient(reference, u)
        # The body reads the length of an argument, or the caller passes an
        # expression for the body's bound.
        for call in (:(sbe_ar1(phi, s, y)), :(sbe_ar1_n(phi, s, length(y))))
            f = build(body(call), data, (:y,))
            @test f.built.layout.total == reference.built.layout.total
            @test structure(f) == structure(reference)
            for name in (:prior, :likelihood)
                @test query(f, name, u) == query(reference, name, u)
            end
            v, g = value_and_gradient(f, u)
            @test v == vr
            @test g == gr
        end
    end
end

# Irregular AR(1) errors (rkppl-use §12), called at top level: the returned
# carried array is the observed series.
@rkppl sbe_ar1_errors(mu, sigma, phi, time) = begin
    @scan begin
        y[1] ~ Normal(mu[1], sigma / sqrt(1 - phi^2))
        for t in 2:length(time)
            k = time[t] - time[t - 1]
            y[t] ~ Normal(mu[t] + phi^k * (y[t - 1] - mu[t - 1]),
                sigma * sqrt((1 - phi^(2k)) / (1 - phi^2)))
        end
    end
    return y
end
@rkppl sbe_ar1_errors_n(mu, sigma, phi, time, n) = begin
    @scan begin
        y[1] ~ Normal(mu[1], sigma / sqrt(1 - phi^2))
        for t in 2:n
            k = time[t] - time[t - 1]
            y[t] ~ Normal(mu[t] + phi^k * (y[t - 1] - mu[t - 1]),
                sigma * sqrt((1 - phi^(2k)) / (1 - phi^2)))
        end
    end
    return y
end

@testset "a top-level submodel observes its scan over length(time)" begin
    body(call) = quote
        a ~ Normal(0, 1)
        sigma ~ Exponential(1)
        phi ~ Uniform(-1, 1)
        mu = a .+ 0.0 .* time
        y ~ $call
    end
    for n in (2, 8)
        # Irregular integer gaps (2, 1, 2, …): `phi^k` is real for a negative
        # `phi` too.
        time = cumsum([1 + isodd(t) for t in 1:n])
        data = (; y = [0.3sin(t) for t in 1:n], time)
        reference = build(Expr(:block, :(T = length(time)),
            body(:(sbe_ar1_errors_n(mu, sigma, phi, time, T))).args...), data, (:y,))
        f = build(body(:(sbe_ar1_errors(mu, sigma, phi, time))), data, (:y,))
        @test coordinate_names(f.built.layout) == coordinate_names(reference.built.layout)
        u = [0.1cos(i) for i in 1:f.built.layout.total]
        @test query(f, :likelihood, u) == query(reference, :likelihood, u)
        @test value_and_gradient(f, u) == value_and_gradient(reference, u)
        # The density, against the recursion written out.
        a, sigma = u[1], exp(u[2])
        phi = 2 / (1 + exp(-u[3])) - 1
        y = data.y
        expected = nl(y[1], a, sigma / sqrt(1 - phi^2)) + sum((begin
            k = time[t] - time[t - 1]
            nl(y[t], a + phi^k * (y[t - 1] - a), sigma * sqrt((1 - phi^(2k)) / (1 - phi^2)))
        end for t in 2:n); init = 0.0)
        @test query(f, :likelihood, u) ≈ expected
    end
end

# A random walk from a fixed start, integrated out by `marginalize`.
const WALK = quote
    a ~ Normal(0, 1)
    s ~ Exponential(1)
    noise ~ Exponential(1)
    @scan begin
        x[1] = 0.0
        for t in 2:length(y)
            z ~ Normal(0, 1)
            x[t] = x[t - 1] + s * z
        end
    end
    y .~ Normal.(a .+ x, noise)
end

@testset "a marginalized scan's expression bound is its named length" begin
    for n in (2, 9)
        y = [0.2sin(t) for t in 1:n]
        plans = map((WALK, named(WALK))) do ast
            marginalize(RKPPLModel(ast, @__MODULE__)(), :x) | (; y)
        end
        built = map(build_kernel, plans)
        @test coordinate_names(built[1].layout) == coordinate_names(built[2].layout) ==
            [:a, :s, :noise]
        u = [0.1, -0.2, 0.3]
        for name in (:prior, :likelihood)
            values = map((b, p) -> Base.invokelatest(prepare_query(b, p, name), u), built, plans)
            @test values[1] == values[2]
        end
    end
    # refused, as for a defined length: a filter over a vector the model
    # defines needs its length supplied as data. The refusal names the
    # expression the author wrote and how to supply it.
    censored = quote
        mu ~ Normal(0, 1)
        sigma ~ Exponential(1)
        noise ~ Exponential(0.5)
        @scan begin
            x[1] ~ Normal(0, sigma)
            for t in 2:length(order)
                x[t] ~ Normal(x[t - 1], sigma)
            end
        end
        gap[1:K] .~ restricted.(Flat.(), 0, Inf)
        value = vcat(measured, limit .- gap)[order]
        value .~ Normal.(mu .+ x, noise)
    end
    data = (; measured = [0.1, 0.4, 0.2], limit = [0.5], K = 1, order = [1, 4, 2, 3])
    # `marginalize` returns the bound model; building it applies the marginal.
    refusal(ast) = try
        build_kernel(marginalize(RKPPLModel(ast, @__MODULE__)(; data...), :x))
        "no error"
    catch e
        sprint(showerror, e)
    end
    message = refusal(censored)
    @test occursin("the length `length(order)` of its `@scan` is not supplied", message)
    @test occursin("model(; T = …)", message)
    @test occursin("the length `T` of its `@scan` is not supplied", refusal(named(censored)))
end

lowering_error(ast, data; observed = (:y,)) = try
    build(ast, data, observed)
    nothing
catch e
    e
end

@testset "an invalid expression bound is refused as its named length is" begin
    # A bound below the first step's predecessor, and a bound that is not an
    # integer, are refused when the model is bound. The refusal names what
    # the author wrote. The observation `seen` reads the trajectory `h`, so
    # `h` and `s` are parameters and binding checks the scan's bound.
    short = quote
        s ~ Exponential(1)
        @scan begin
            h[1] ~ Normal(0, 1)
            h[2] ~ Normal(0, 1)
            for t in 3:(length(w) - 3)
                h[t] ~ Normal(h[t - 1], s)
            end
        end
        seen ~ Normal(sum(h), 1.0)
    end
    fractional = quote
        s ~ Exponential(1)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:sum(w)
                h[t] ~ Normal(h[t - 1], s)
            end
        end
        seen ~ Normal(sum(h), 1.0)
    end
    for (ast, w, spelled) in ((short, [1.0, 2.0, 3.0, 4.0], "length(w) - 3"),
            (fractional, [1.5, 2.0], "sum(w)"))
        err = lowering_error(ast, (; w, seen = 0.5); observed = (:seen,))
        @test err isa ContractValidationError
        @test occursin("`$spelled` must bind an integer", sprint(showerror, err))
        # refused: the named length is refused too.
        @test lowering_error(named(ast), (; w, seen = 0.5); observed = (:seen,)) isa
            ContractValidationError
    end

    # refused: a latent trajectory has no length before the scan writes it;
    # in Julia `length(h)` throws `UndefVarError` there.
    own = quote
        s ~ Exponential(1)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:length(h)
                h[t] ~ Normal(h[t - 1], s)
            end
        end
        y .~ Normal.(h, 1)
    end
    err = lowering_error(own, (; y = zeros(3)))
    @test err isa SurfaceLoweringError
    @test occursin("reads `h` before the scan defines it", err.message)
    @test occursin("UndefVarError", err.message)

    # refused: a name defined below the scan, as for a named length.
    later = quote
        s ~ Exponential(1)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:(n + 1)
                h[t] ~ Normal(h[t - 1], s)
            end
        end
        n = length(y) - 1
        y .~ Normal.(h, 1)
    end
    @test lowering_error(later, (; y = zeros(3))) isa SurfaceLoweringError
end

@testset "a bound the model defines from drawn values has their declared length" begin
    # `length(z)` of a drawn `z[1:3]`, of a vector computed from a drawn
    # number, of a plate's values over `2:4`, and `size(Z, 2)` are 3 in Julia,
    # whatever the length of the series the trajectory's sum is compared with
    # (four rows here). The scan read the response's rows for such a bound,
    # four steps, a wrong density.
    y = [-0.4, 0.0, 0.4, 0.8]
    scan_to(hi) = Expr(:macrocall, Symbol("@scan"), LineNumberNode(@__LINE__, Symbol(@__FILE__)),
        quote
            level[1] = s
            for t in 2:$hi
                level[t] = level[t - 1] + s
            end
        end)
    statement(q) = only(filter(a -> !(a isa LineNumberNode), q.args))
    model(def, hi) = Expr(:block, :(s ~ Exponential(1)), def, scan_to(hi),
        statement(quote
            @plate for i in eachindex(y)
                y[i] ~ Normal(sum(level), 1)
            end
        end))
    # `level[t] = t * s`, so the sum of `n` steps is `s * n * (n + 1) / 2`.
    expected(s, n) = sum(nl.(y, s * n * (n + 1) / 2, 1))
    for (def, hi, n) in ((:(z[1:3] .~ Normal.(0, 1)), :(length(z)), 3),
            (:(w = s .* (1:3)), :(length(w)), 3),
            (statement(quote
                @plate for j in 2:4
                    w[j] = s * j
                end
            end), :(length(w)), 3),
            (:(Z[1:2, 1:3] .~ Normal.(0, 1)), :(size(Z, 2)), 3),
            (:(z[1:3] .~ Normal.(0, 1)), :(length(z) + 1), 4))
        f, u = parity(model(def, hi), (; y), (:y,))
        @test query(f, :likelihood, u) ≈ expected(exp(u[1]), n)
    end

    # refused: a bound that a drawn number decides gives the trajectory no
    # fixed length; it is not read as the response's rows.
    drawn = model(:(m = 2), :(round(Int, s + 2)))
    for ast in (drawn, named(drawn))
        err = lowering_error(ast, (; y))
        @test err isa ContractValidationError
        @test occursin("no fixed number of steps", sprint(showerror, err))
    end
end

end # module
