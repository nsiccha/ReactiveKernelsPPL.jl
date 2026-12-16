module RuntimeObservationRangeTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions
using Random: Xoshiro

normal(x, m, s) = -0.5abs2((x-m)/s) - log(s) - 0.5log(2pi)
const PROGRAM = quote
    a ~ Normal(0, 1)
    @plate for i in lo:hi
        y[i] ~ Normal(a + x[i], 1.2)
    end
end

@testset "runtime observation ranges retain their selected indices" begin
    bodies = (Expr[], Expr[])
    names = (:y, :x, :lo, :hi)
    unbound = lower_rkppl(PROGRAM, names; mod=@__MODULE__, conditioned=(:y,))
    for (lo, hi) in ((1, 0), (1, 1), (2, 4))
        data = (; y=[0.1, -0.2, 0.4, 0.6, 999.0],
            x=[0.2, 0.7, -0.3, 0.4, -999.0], lo, hi)
        saved = deepcopy(data)
        for (mode, plan) in enumerate((unbound, lower_rkppl(PROGRAM, data;
                mod=@__MODULE__, conditioned=(:y,))))
            bound = bind_data(plan, data)
            built = build_kernel(bound)
            @test bound.n_obs == length(lo:hi)
            query = prepare_query(built, bound, :sampler)
            for a in (-0.3, 0.5)
                expected = normal(a, 0, 1) +
                    sum((normal(data.y[i], a + data.x[i], 1.2) for i in lo:hi); init=0.0)
                @test Base.invokelatest(query, [a]) ≈ expected rtol=1e-12
            end
            push!(bodies[mode], Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout))))
            @test data == saved
        end
    end
    @test all(group -> all(==(first(group)), group), bodies)
    @test_throws ContractValidationError bind_data(unbound,
        (; y=[0.1], x=[0.2], lo=1, hi=2))
end

@testset "a derived observation under a caller-owned law has its own rows" begin
    ast = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(outcome)
            z[i] ~ Normal(a, 1)
        end
        selected = raw[rows]
        selected .~ LogDensity.(normal, a, 1)
        outcome .~ Normal.(z, 1)
    end
    plan = lower_rkppl(ast, (:raw, :rows, :outcome); mod=@__MODULE__,
        conditioned=(:selected, :outcome))
    raw = [0.2, 0.6, -0.5]
    outcome = collect(0.1:0.1:0.8)
    for rows in ([3], [3, 1], Int[])
        bound = bind_data(plan, (; raw, rows, outcome))
        @test bound.n_obs == length(outcome)
        built = build_kernel(bound)
        u = unconstrain(built.layout, (; a=0.1, z=zeros(length(outcome))))
        terms = Base.invokelatest(prepare_query(built, bound, :pointwise), u)
        @test terms.selected ≈ logpdf.(Normal(0.1, 1), raw[rows])
        @test terms.outcome ≈ logpdf.(Normal(0, 1), outcome)
    end
end

@testset "an observation count from a destructured size stays data" begin
    ast = quote
        N, D = size(X)
        a ~ Normal(0, 1)
        @plate for i in 1:N
            y[i] ~ Normal(a, 1)
        end
    end
    plan = lower_rkppl(ast, (:X, :y); mod=@__MODULE__, conditioned=(:y,))
    bodies = Expr[]
    for n in (0, 1, 4)
        y = [0.2, -0.1, 0.3, 0.7, 999.0]
        bound = bind_data(plan, (; X=zeros(n, 2), y))
        built = build_kernel(bound)
        query = prepare_query(built, bound, :likelihood)
        @test Base.invokelatest(query, [0.4]) ≈
            sum((normal(y[i], 0.4, 1) for i in 1:n); init=0.0) rtol=1e-12
        @test bound.n_obs == n
        push!(bodies, Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout))))
    end
    @test all(==(first(bodies)), bodies)
end

# A binding without `y` (a design binding, or a fit rebound to one) predicts
# the entries an authored range selects. The range's bounds are source
# literals or data, so the absent response is sized from them; before, a
# location that reads no per-index data left it one entry long and binding
# refused the range ("response slice … indexes outside (1,)").
@testset "an absent response covers its authored observation range" begin
    latent(range) = quote
        a ~ Normal(0, 1)
        @plate for i in $range
            z[i] ~ Normal(a + x[i], 1)
            y[i] ~ Normal(z[i], 0.5)
        end
    end
    lower(range, names) =
        lower_rkppl(latent(range), names; mod=@__MODULE__, conditioned=(:y,))
    x, y = [0.2, -0.4, 0.9], [0.3, -0.1, 1.2]
    u(built, n) = unconstrain(built.layout, (; a=0.3, z=collect(range(-0.5, 0.5; length=n))))
    draw(built, bound, n) = prepare_predictive(built, bound)(u(built, n), Xoshiro(3)).y
    for range in (:(eachindex(x)), :(1:3), :(1:N))
        design = bind_data(lower(range, (:N, :x)), (; N=3, x))
        fitted = bind_data(lower(range, (:N, :x, :y)), (; N=3, x, y))
        built, fitted_built = build_kernel(design), build_kernel(fitted)
        @test predictive_targets(built, design).y.dims == (3,)
        @test draw(built, design, 3) == draw(fitted_built, fitted, 3)
        # One program serves the fitted binding and the fit rebound without `y`.
        rebound = bind_data(fitted, (; N=3, x))
        @test ReactiveKernelsPPL._same_program(
            (ReactiveKernelsPPL._program_identity(kernel_expr(b, build_kernel(b).layout))
                for b in (fitted, rebound))...)
    end
    fitted = bind_data(lower(:(1:N), (:N, :x, :y)), (; N=3, x, y))
    # Rebinding to another count changes the latent's length: rebuild.
    for n in (2, 0)
        rebound = bind_data(fitted, (; N=n, x=x[1:n]))
        built = build_kernel(rebound)
        @test predictive_targets(built, rebound).y.dims == (n,)
        fresh = bind_data(lower(:(1:N), (:N, :x, :y)), (; N=n, x=x[1:n], y=y[1:n]))
        @test draw(built, rebound, n) == draw(build_kernel(fresh), fresh, n)
    end
    # A range that starts past 1 sizes the response to its last entry. The
    # location reads only a scalar, so no per-index operand sizes it.
    scalar = quote
        a ~ Normal(0, 1)
        @plate for i in 2:4
            y[i] ~ Normal(a + s, 0.5)
        end
    end
    bound = bind_data(lower_rkppl(scalar, (:s,); mod=@__MODULE__, conditioned=(:y,)), (; s=0.1))
    @test predictive_targets(build_kernel(bound), bound).y.dims == (4,)
end

@testset "a named scale follows the inferred indices of an absent response" begin
    ast = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(t)
            loc[i] = t[i] .+ a
        end
        width = 1.25
        @plate for i in eachindex(y)
            y[i] .~ Normal.(loc[i], width)
        end
        @plate for i in eachindex(t)
            z[i] .~ Normal.(loc[i], width)
        end
    end
    lower(data) = lower_rkppl(ast, data; mod=@__MODULE__, conditioned=(:y,))
    training = (; t=[[0., 1.], [2.]], y=[[0.1, -0.2], [2.1]])
    fit = bind_data(lower(training), training)
    for t in (Vector{Float64}[], [[1.]], [[1.], [2., 3., 4.]], [[1.], Float64[], [-3., 4.]])
        design = (; t)
        rng = Xoshiro(12)
        expected = [[rand(rng, Normal(x + 0.5, 1.25)) for x in cell] for cell in t]
        for bound in (bind_data(lower(design), design; response_cell_ranks=(; y=1)),
                      bind_data(fit, design))
            @test bound.n_obs == length(t)
            @test length(bound.columns[:y]) == length(t)
            roles = authored_roles(bound)
            @test :y in roles.observed && :a in roles.fitted && :z in roles.generated
            draw = prepare_generated(bound, (:z,))
            @test draw((; a=0.5), Xoshiro(12)).z == expected
        end
    end
end
end
