# A dotted submodel call is Julia's broadcast of the call (the user's
# feedback on decision `19hpqpr`: standard broadcasting semantics):
# `y .~ sm.(x, s)` is `y[i] ~ sm(x[i], s)` for every `i`, so it lowers as the
# explicit plate-cell spelling and its density is the hand-inlined model's.
module SubmodelBroadcastTests
using DifferentiationInterface, Distributions, Enzyme, Random, ReactiveKernels,
    ReactiveKernelsPPL, Test

@rkppl row(m, sc) = begin
    yy ~ Normal(m, sc)
    return yy
end
@rkppl row_dotted(m, sc) = begin
    yy ~ Normal.(m, sc)
    return yy
end
@rkppl noisy(m, sc) = begin
    b ~ Normal(0, 1)
    yy ~ Normal(m + b, sc)
    return yy
end
@rkppl effect(x) = begin
    b ~ Normal(0, 1)
    return b * x
end
@rkppl keyword_row(m; sc = 0.5) = begin
    yy ~ Normal(m, sc)
    return yy
end
@rkppl shifted_row(m, w) = begin
    yy ~ Normal(m + sum(w), 1)
    return yy
end
@rkppl rows(m, sc) = begin
    yy .~ row.(m, sc)
    return yy
end
@rkppl effects(x) = begin
    w .~ effect.(x)
    return w
end

bound(ast, inputs, observations) =
    RKPPLModel(ast, @__MODULE__)(; inputs...) | observations

function value_and_gradient(plan, u)
    built = build_kernel(plan)
    sampler = prepare_sampler(built, plan, u;
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    g = similar(u)
    value, _ = sampler_value_and_gradient!(sampler, g, u)
    return value, g, built
end

function central_difference(f, u; h = 1e-6)
    g = zero(u)
    for i in eachindex(u)
        up, down = copy(u), copy(u)
        up[i] += h
        down[i] -= h
        g[i] = (f(up) - f(down)) / (2h)
    end
    return g
end

function check_density(plan, reference, u)
    value, g, built = value_and_gradient(plan, u)
    @test value ≈ reference(u) rtol = 1e-12
    @test g ≈ central_difference(reference, u) rtol = 1e-6 atol = 1e-8
    return built
end

lowering_error(f) = try
    f()
    nothing
catch err
    err isa SurfaceLoweringError || rethrow()
    sprint(showerror, err)
end

point(n) = [0.4 * sin(1.3k + 0.2) for k in 1:n]

@testset "observed broadcast of a scalar body" begin
    for n in (0, 1, 4)
        x = [cos(0.9i) for i in 1:n]
        y = [sin(0.7i) + 0.5 for i in 1:n]
        reference(u) = let s = exp(u[1])
            logpdf(Exponential(1), s) + u[1] + sum(logpdf.(Normal.(x, s), y); init = 0.0)
        end
        for ast in (
                :(begin s ~ Exponential(1); y .~ row.(x, s) end),
                :(begin s ~ Exponential(1); y .~ row_dotted.(x, s) end),
                :(begin s ~ Exponential(1)
                    @plate for i in eachindex(y); y[i] ~ row(x[i], s); end end))
            built = check_density(bound(ast, (; x), (; y)), reference, point(1))
            @test coordinate_names(built.layout) == [:s]
        end
    end
end

@testset "each call owns its locals" begin
    for n in (0, 3)
        x = [cos(0.9i) for i in 1:n]
        y = [sin(0.7i) + 0.5 for i in 1:n]
        reference(u) = let s = exp(u[1]), b = u[2:end]
            logpdf(Exponential(1), s) + u[1] + sum(logpdf.(Normal(0, 1), b); init = 0.0) +
                sum(logpdf.(Normal.(x .+ b, s), y); init = 0.0)
        end
        dotted = bound(:(begin s ~ Exponential(1); y .~ noisy.(x, s) end), (; x), (; y))
        built = check_density(dotted, reference, point(n + 1))
        plate = bound(:(begin s ~ Exponential(1)
            @plate for i in eachindex(y); y[i] ~ noisy(x[i], s); end end), (; x), (; y))
        @test coordinate_names(built.layout) ==
            coordinate_names(build_kernel(plate).layout)
        check_density(plate, reference, point(n + 1))
    end
end

@testset "latent broadcast and per-call locals" begin
    for n in (0, 3)
        x = [cos(0.9i) for i in 1:n]
        y = [sin(0.7i) + 0.5 for i in 1:n]
        reference(u) = sum(logpdf.(Normal(0, 1), u); init = 0.0) +
            sum(logpdf.(Normal.(u .* x, 1), y); init = 0.0)
        check_density(bound(:(begin z .~ effect.(x); y .~ Normal.(z, 1) end),
            (; x), (; y)), reference, point(n))
    end
    x, y = [0.5, -1.0, 1.5], [1.0, 2.0, 1.5]
    # `z[i].b` reads call `i`'s local, as in the plate-cell spelling.
    reads = bound(:(begin
        z .~ effect.(x)
        y .~ Normal.(z[2].b, 1)
    end), (; x), (; y))
    check_density(reads, u -> sum(logpdf.(Normal(0, 1), u)) +
        sum(logpdf.(Normal(u[2], 1), y)), point(3))
end

@testset "numbers, Ref and keywords are shared by every call" begin
    x, y = [0.5, -1.0, 1.5], [1.0, 2.0, 1.5]
    fixed(sd) = u -> sum(logpdf.(Normal.(x, sd), y))
    # `t` gives each model one coordinate; the observation `seen` reads it, so
    # it is a parameter.
    seen = 0.5
    filler(u) = logpdf(Normal(0, 1), u[1]) + logpdf(Normal(u[1], 1), seen)
    # Scalar data and a literal are numbers: one value for every call.
    check_density(bound(:(begin
            y .~ row.(x, sd0)
            t ~ Normal(0, 1)
            seen ~ Normal(t, 1)
        end), (; x, sd0 = 0.7), (; y, seen)), u -> fixed(0.7)(u) + filler(u), point(1))
    # Julia broadcasts no keyword argument.
    check_density(bound(:(begin
            y .~ keyword_row.(x; sc = 0.7)
            t ~ Normal(0, 1)
            seen ~ Normal(t, 1)
        end), (; x), (; y, seen)), u -> fixed(0.7)(u) + filler(u), point(1))
    # `Ref(w)` passes the whole vector to every call.
    w = [0.25, -0.5]
    check_density(bound(:(begin
            y .~ shifted_row.(x, Ref(w))
            t ~ Normal(0, 1)
            seen ~ Normal(t, 1)
        end), (; x, w), (; y, seen)),
        u -> sum(logpdf.(Normal.(x .+ sum(w), 1), y)) + filler(u),
        point(1))
    # With no array argument a latent broadcast is one call.
    one = bound(:(begin z .~ effect.(1.5); y .~ Normal.(z, 1) end), (;), (; y))
    built = check_density(one,
        u -> logpdf(Normal(0, 1), u[1]) + sum(logpdf.(Normal(1.5u[1], 1), y)), point(1))
    @test coordinate_names(built.layout) == [Symbol("z.b")]
end

@testset "array expressions and lengths in the program" begin
    programs = Dict{Int,Expr}()
    for n in (2, 3, 11)
        x = [cos(0.9i) for i in 1:n]
        y = [sin(0.7i) + 0.5 for i in 1:n]
        reference(u) = let s = exp(u[1])
            logpdf(Exponential(1), s) + u[1] + sum(logpdf.(Normal.(2 .* x, s), y))
        end
        check_density(bound(:(begin s ~ Exponential(1); y .~ row.(x .* 2, s) end),
            (; x), (; y)), reference, point(1))
        # An expression supplies the axis of a latent broadcast too.
        latent(u) = sum(logpdf.(Normal(0, 1), u)) +
            sum(logpdf.(Normal.(u .* (x .+ 1), 1), y))
        built = check_density(bound(:(begin z .~ effect.(x .+ 1); y .~ Normal.(z, 1) end),
            (; x), (; y)), latent, point(n))
        programs[n] = built.program
    end
    # The calls are a runtime loop: more entries do not grow the program.
    @test ReactiveKernelsPPL._same_program(programs[3], programs[11])
end

@testset "dotted calls inside a body and at a generated site" begin
    x, y = [0.5, -1.0, 1.5], [1.0, 2.0, 1.5]
    reference(u) = let s = exp(u[1])
        logpdf(Exponential(1), s) + u[1] + sum(logpdf.(Normal.(x, s), y))
    end
    # A latent body broadcasts its calls; each owns its locals (`z.w.b`).
    nested = bound(:(begin z ~ effects(x); y .~ Normal.(z, 1) end), (; x), (; y))
    built = check_density(nested, u -> sum(logpdf.(Normal(0, 1), u)) +
        sum(logpdf.(Normal.(u .* x, 1), y)), point(3))
    @test coordinate_names(built.layout) == Symbol.("z.w.b." .* string.(1:3))
    # No observation reads `replicate`: its calls are generated quantities,
    # and the density holds nothing of them.
    generated = bound(:(begin
        s ~ Exponential(1)
        y .~ row.(x, s)
        replicate .~ row.(x, s)
    end), (; x), (; y))
    built = check_density(generated, reference, point(1))
    @test coordinate_names(built.layout) == [:s]
    @test authored_roles(generated).generated == [Symbol("replicate.yy")]
    # A draw runs the calls in order, each at its own element of `x`.
    draw, oracle = prepare_generated(generated)(point(1), Xoshiro(1)), Xoshiro(1)
    @test draw.replicate.yy == [rand(oracle, Normal(xi, exp(point(1)[1]))) for xi in x]
end

contract_error(f) = try
    f()
    nothing
catch err
    err isa ContractValidationError || rethrow()
    sprint(showerror, err)
end

@testset "array arguments have the axis's size" begin
    y = [1.0, 2.0, 1.5, 2.5]
    for x in ([0.5, -1.0, 1.5, 0.0, 9.0], [0.5, 1.0], [0.5])
        observed = contract_error(() -> build_kernel(bound(:(begin
            s ~ Exponential(1)
            y .~ row.(x, s)
        end), (; x), (; y))))
        @test observed !== nothing && occursin("broadcasts submodel `row`", observed)
        @test occursin(length(x) == 1 ? "bind a number instead" : "DimensionMismatch", observed)
        # A latent array read by a later broadcast has its plate's size.
        latent = contract_error(() -> build_kernel(bound(:(begin
            z .~ effect.(x)
            s ~ Exponential(1)
            y .~ row.(z, s)
        end), (; x), (; y))))
        @test latent !== nothing && occursin("`z`", latent)
    end
    # Two array arguments of a latent broadcast. An observation reads the
    # latent, so its calls are fitted and their sizes checked at binding.
    x, w = [0.5, -1.0, 1.5], [0.1, 0.2]
    both = contract_error(() -> build_kernel(bound(:(begin
        z .~ shifted_row.(x, w)
        seen ~ Normal(sum(z), 1)
    end), (; x, w), (; seen = 0.5))))
    @test both !== nothing && occursin("`w`", both)
end

@testset "a shape the program does not show is refused" begin
    x, y = [0.5, -1.0, 1.5], [1.0, 2.0, 1.5]
    unknown = lowering_error(() -> build_kernel(bound(:(begin
        t ~ effect(2.0)
        y .~ row.(t, 1.0)
    end), (; x), (; y))))
    @test unknown !== nothing && occursin("Ref(t)", unknown) &&
        occursin("@plate for", unknown)
    plain = lowering_error(() -> build_kernel(bound(:(begin
        s ~ Exponential(1)
        y ~ row.(x, s)
    end), (; x), (; y))))
    @test plain !== nothing && occursin("y .~ row.(x, s)", plain)
    indexed = lowering_error(() -> build_kernel(bound(:(begin
        s ~ Exponential(1)
        y[1:2] .~ row.(x, s)
    end), (; x), (; y))))
    @test indexed !== nothing && occursin("@plate for", indexed)
    inside = lowering_error(() -> build_kernel(bound(:(begin
        s ~ Exponential(1)
        m = row(1.0, s)
        y .~ Normal.(m, 1)
    end), (; x), (; y))))
    @test inside !== nothing && occursin("statement of its own", inside)
    # The whole-column stream keeps its meaning: a scalar body is no stream,
    # and neither is a body whose return is a broadcast of calls.
    for callee in (:row, :rows)
        stream = lowering_error(() -> build_kernel(bound(:(begin
            s ~ Exponential(1)
            y ~ $callee(x, s)
        end), (; x), (; y))))
        @test stream !== nothing && occursin("observation-stream", stream)
    end
    # A per-cell call passes one value per argument.
    cell = lowering_error(() -> build_kernel(bound(:(begin
        z .~ effects.(x)
        y .~ Normal.(z, 1)
    end), (; x), (; y))))
    @test cell !== nothing && occursin("w ~ effect(x", cell)
end
end
