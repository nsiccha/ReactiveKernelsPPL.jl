module BindTimeNormalizerTests
# A law's normalizer over bound data is computed once when the data is bound:
# a count likelihood's binomial coefficient and a Beta prior's beta function
# beside their validity checks, a Student-t normalizer over degrees of
# freedom shared by every cell of an array prior, and the inverse factor and
# log determinant of a covariance every observed row shares.
using DifferentiationInterface, Distributions, Enzyme, LinearAlgebra, ReactiveKernels,
      ReactiveKernelsPPL, Test

const backend = AutoEnzyme(; mode = Enzyme.Reverse)

expression_text(x) = sprint(print, Base.remove_linenums!(deepcopy(x)))
# The program, and the arms of each branch it calls: a `~` statement's density
# behind its validity check can be a branch callable whose arms are lowered
# apart from the program, so its normalizer is written there.
function program(q)
    k = q.kernel
    arms = (expression_text(code_expr(spec)) for c in k.callables
            if c isa ReactiveKernels._KernelBranch
            for spec in (c.then_spec, c.else_spec) if spec !== nothing)
    join((expression_text(code_expr(k)), arms...), '\n')
end
special_calls(q) = count(f -> occursin(f, program(q)), ("loggamma", "logbeta", "logabsgamma"))
expression_size(x::Expr) = 1 + sum(expression_size, x.args; init = 0)
expression_size(x) = 1

# One sampler per binding, with its value and gradient at each point. `agree`
# compares the sampler's own value with the one beside the gradient.
function evaluations(model, points; agree = ==)
    built = build_kernel(model)
    q = prepare_sampler(built, model, first(points); backend)
    q, map(points) do u
        g = zeros(length(u))
        value, _ = sampler_value_and_gradient!(q, g, u)
        @test agree(q(u), value)
        (u, value, g)
    end
end

logistic(u) = inv(1 + exp(-u))

@testset "a count likelihood and its Beta prior" begin
    counts = @rkppl begin
        theta ~ Beta(a, 1)
        k ~ Binomial(n, theta)
    end
    compiled_types = Any[]
    for (n, k, a) in ((10, 3, 1.0), (20, 7, 2.5), (0, 0, 1.0))
        q, results = evaluations(counts(; n, a) | (; k), ([0.2], [-1.5]))
        push!(compiled_types, typeof(q.kernel.f))
        @test special_calls(q) == 0
        for (u, value, g) in results
            theta = logistic(only(u))
            @test value ≈ logpdf(Binomial(n, theta), k) + logpdf(Beta(a, 1), theta) +
                          log(theta) + log1p(-theta)
            @test only(g) ≈ (k + a) * (1 - theta) - (n - k + 1) * theta
        end
    end
    @test all(==(first(compiled_types)), compiled_types)
    # A Beta prior over parameters keeps its normalizer in the program.
    shapes = @rkppl begin
        a ~ LogNormal(0, 1)
        theta ~ Beta(a, 1)
        k ~ Binomial(n, theta)
    end
    q, ((_, value, _),) = evaluations(shapes(; n = 10) | (; k = 3), ([0.1, 0.2],))
    @test special_calls(q) > 0
    a, theta = exp(0.1), logistic(0.2)
    @test value ≈ logpdf(LogNormal(0, 1), a) + 0.1 + logpdf(Beta(a, 1), theta) +
                  log(theta) + log1p(-theta) + logpdf(Binomial(10, theta), 3)
end

@testset "a Student-t array prior with shared degrees of freedom" begin
    # The observations `seen` read `lambda` cell by cell, so its cells are
    # parameters with their prior. Each adds its own term and that term's
    # derivative.
    scales = @rkppl begin
        lambda[1:K] .~ restricted.(StudentT.(nu, 0, 1), 0, Inf)
        seen .~ Normal.(lambda, 1.0)
    end
    reference(nu, u) = sum(x -> logpdf(TDist(nu), exp(x)) + x, u; init = 0.0)
    derivative(nu, u) = 1 - (nu + 1) * exp(2u) / (nu + exp(2u))
    observed(u) = sum(x -> logpdf(Normal(exp(x), 1.0), 0.5), u; init = 0.0)
    observed_derivative(u) = (0.5 .- exp.(u)) .* exp.(u)
    structures = Int[]
    compiled_types = Any[]
    for (nu, K) in ((3.0, 5), (3.0, 50), (7.5, 1), (3.0, 0))
        points = ([0.4 * sin(i) for i in 1:K], [-0.3 * cos(i) for i in 1:K])
        q, results = evaluations(scales(; K, nu) | (; seen = fill(0.5, K)), points)
        @test special_calls(q) == 0
        if K in (5, 50)
            expr = Base.remove_linenums!(deepcopy(code_expr(q.kernel)))
            push!(structures, expression_size(expr))
            push!(compiled_types, typeof(q.kernel.f))
            @test occursin("for ", sprint(print, expr))
        end
        for (u, value, g) in results
            @test value ≈ reference(nu, u) + observed(u)
            @test g ≈ derivative.(nu, u) .+ observed_derivative(u)
        end
    end
    # Increasing the live plate extent retains iteration in RK's emitted
    # primal instead of copying its cell body for each data element.
    @test structures[1] == structures[2]
    @test compiled_types[1] === compiled_types[2]
    # Degrees of freedom that are a parameter keep the normalizer. `seen`
    # reads `lambda`, whose law reads `nu`, so both are parameters.
    free = @rkppl begin
        nu ~ LogNormal(1, 0.5)
        lambda[1:K] .~ restricted.(StudentT.(nu, 0, 1), 0, Inf)
        seen ~ Normal(sum(lambda), 1.0)
    end
    u = [log(3.0), -0.5, 0.25]
    q, ((_, value, _),) = evaluations(free(; K = 2) | (; seen = 0.5), (u,))
    @test special_calls(q) > 0
    @test value ≈ logpdf(LogNormal(1, 0.5), 3.0) + log(3.0) + reference(3.0, u[2:3]) +
        logpdf(Normal(sum(exp, u[2:3]), 1.0), 0.5)
end

# Snag `data-factor-inve-fecbbcfa`: the call that inverted the factor also
# checked the mean, so every evaluation inverted a constant again.
@noinline warm_value_bytes(q, u) = (q(u); q(u); @allocated q(u))
@noinline function warm_gradient_bytes(q, g, u)
    sampler_value_and_gradient!(q, g, u)
    sampler_value_and_gradient!(q, g, u)
    @allocated sampler_value_and_gradient!(q, g, u)
end
# What a gradient may allocate when the mean reads the data vector `x`. On Julia
# 1.13, Enzyme without the dogfood repair `constant_merged_addresses` copies `x`
# once per gradient (snag `Enzyme/const-slot-self-0d3818e5`). One more inverse
# of the 2×2 factor, at least 96 bytes, still exceeds this limit.
# The copy is made in a call of its own: where it is inlined and does not
# escape, Julia 1.13 leaves out the 32 bytes of its `Array` object.
@noinline copied(x) = copy(x)
@noinline copy_bytes(x) = (copied(x); copied(x); @allocated copied(x))
function gradient_byte_limit(x)
    repaired = VERSION < v"1.13" || (isdefined(Enzyme, :has_dogfood_repair) &&
        Enzyme.has_dogfood_repair(:constant_merged_addresses))
    return repaired ? 0 : copy_bytes(x)
end

@testset "a covariance every observed row shares" begin
    by_factor = @rkppl begin
        a[1:2] .~ Normal.(0, 1)
        M = a' .+ x .* a'
        eachrow(Y) .~ MvNormalCholesky.(eachrow(M), Ref(L))
    end
    by_covariance = @rkppl begin
        a[1:2] .~ Normal.(0, 1)
        M = a' .+ x .* a'
        eachrow(Y) .~ MvNormal.(eachrow(M), Ref(S))
    end
    by_list = @rkppl begin
        a[1:2] .~ Normal.(0, 1)
        M = a' .+ x .* a'
        eachrow(Y) .~ MvNormal.(eachrow(M), Ss)
    end
    one_law = @rkppl begin
        a[1:2] .~ Normal.(0, 1)
        eachrow(Y) .~ MvNormal(a, S)
    end
    one_law_factor = @rkppl begin
        a[1:2] .~ Normal.(0, 1)
        eachrow(Y) .~ MvNormalCholesky(a, L)
    end
    lower(S) = Matrix(cholesky(S).L)
    S1, S2 = [1.4 0.2; 0.2 0.8], [2.1 -0.3; -0.3 1.2]
    outcomes(n) = [0.1k * sin(i + k) for i in 1:n, k in 1:2]
    slopes(n) = collect(range(-0.5, 0.5; length = n))
    u = [0.3, -0.2]
    for (model, inputs, row_scale) in (
            (by_factor, (x, S) -> (; x, L = lower(S)), x -> 1 .+ x),
            (by_covariance, (x, S) -> (; x, S), x -> 1 .+ x),
            (by_list, (x, S) -> (; x, Ss = [S]), x -> 1 .+ x),
            (one_law, (x, S) -> (; S), x -> one.(x)),
            (one_law_factor, (x, S) -> (; L = lower(S)), x -> one.(x)))
        compiled_types = Any[]
        # The second binding has another matrix, the third more rows.
        for (n, S) in ((3, S1), (3, S2), (40, S1))
            x, Y = slopes(n), outcomes(n)
            # The derivative's compiled code may add 40 rows in another order
            # than the value's, which moves the sum by a few last digits.
            q, ((_, value, g),) = evaluations(model(; inputs(x, S)...) | (; Y), (u,);
                agree = isapprox)
            push!(compiled_types, typeof(q.kernel.f))
            scale = row_scale(x)
            @test value ≈ sum(logpdf.(Normal(), u)) +
                sum(logpdf(MvNormal(scale[i] .* u, S), Y[i, :]) for i in 1:n)
            @test g ≈ -u .+ sum(scale[i] .* (S \ (Y[i, :] .- scale[i] .* u)) for i in 1:n)
            @test warm_value_bytes(q, u) == 0
            limit = haskey(inputs(x, S), :x) ? gradient_byte_limit(x) : 0
            @test warm_gradient_bytes(q, g, u) <= limit
        end
        @test all(==(first(compiled_types)), compiled_types)
    end

    # A matrix of data that has no factor prepares, and is refused where the
    # density reads it: a sampler rejects the point and a query throws. The
    # mean's length is reported first, and no rows read no matrix.
    x, Y = slopes(3), outcomes(3)
    asymmetric, indefinite = [1.0 0.5; 0.1 1.0], [1.0 0.0; 0.0 -1.0]
    infinite = [1.0 0.0; 0.0 Inf]
    refusal(model, data) = (built = build_kernel(model | data);
        prepare_query(built, model | data, :likelihood))
    for (S, exception) in ((indefinite, ReactiveKernels.FactorizationFailure),
            (infinite, ReactiveKernels.FactorizationFailure), (asymmetric, ArgumentError),
            (ones(3, 3), DimensionMismatch))
        for model in (by_covariance(; x, S), by_list(; x, Ss = [S]), one_law(; S),
                by_factor(; x, L = S), one_law_factor(; L = S))
            q = refusal(model, (; Y))
            @test_throws exception q(u)
        end
    end
    for model in (by_covariance(; x, S = indefinite), one_law(; S = indefinite))
        plan = model | (; Y)
        # Preparation warns that the program throws at its exemplar.
        q = @test_logs min_level=Base.CoreLogging.Error prepare_sampler(
            build_kernel(plan), plan, u; backend)
        @test q(u) == -Inf
    end
    none = by_covariance(; x = Float64[], S = indefinite)
    @test refusal(none, (; Y = zeros(0, 2)))(u) == 0
end

end
