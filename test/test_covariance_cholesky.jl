module CovarianceCholeskyTests
using ReactiveKernels, ReactiveKernelsPPL, LinearAlgebra, Test
using ReactiveKernelsJAX
using DifferentiationInterface: AutoEnzyme, gradient
import Distributions as D
import Enzyme
import MutatingFunctions
const P = ReactiveKernelsPPL
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

@kernel covariance_factor(s::Float64, Sigma::Matrix{Float64}) = begin
    F = P._covariance_cholesky(exp(2s) .* Sigma, size(Sigma, 1))
    value = sum(F)
    return value
end

@testset "covariance adapter representation, validation and ownership" begin
    for T in (Float32, Float64, BigFloat), k in (0, 1, 3, 7)
        B = T[sin(i + 2j) for i in 1:k, j in 1:k]
        A = B * B' + 2I
        before = copy(A)
        F = P._covariance_cholesky(A, k)
        @test F isa Matrix{T}
        @test F ≈ Matrix(cholesky(Symmetric(A, :L)).L)
        @test F * F' ≈ A
        @test all(iszero, triu(F, 1))
        @test !Base.mightalias(F, A)
        @test A == before
    end
    for delta in (0.0, 5e-9)
        A = [4.0 2.0+delta; 2.0 5.0]
        @test P._covariance_cholesky(A, 2) ≈ [2.0 0.0; 1.0 2.0]
    end
    # A covariance that cannot be factored, here or at a point a sampler
    # proposes, is a numerical failure: sampler targets reject that point and
    # every other caller sees the error (decision 1xy7nz7). Non-finite entries
    # are reported before they are compared for symmetry.
    for (A, message) in (([0.0;;], "not positive definite"), ([-1.0;;], "not positive definite"),
                         ([1.0 2.0; 2.0 1.0], "not positive definite"),
                         ([NaN;;], "non-finite entry"), ([1.0 Inf; Inf 1.0], "non-finite entry"),
                         ([1.0 NaN; 0.5 1.0], "non-finite entry"),
                         ([1.0 0.5; -Inf 1.0], "non-finite entry"))
        for factor in (A -> P._covariance_cholesky(A, size(A, 1)),
                       A -> MutatingFunctions.apply!!(fill(NaN, size(A)), P._covariance_cholesky,
                                                      A, size(A, 1)))
            err = try factor(A) catch e; e end
            @test err isa ReactiveKernels.FactorizationFailure
            @test err isa ReactiveKernels.NumericalFailure
            @test occursin(message, sprint(showerror, err))
        end
    end
    # refused: a finite covariance must be symmetric (distribution domain, P3)
    @test_throws ArgumentError P._covariance_cholesky([4.0 2.0+2e-8; 2.0 5.0], 2)
    # A Cholesky factor with a nonpositive or non-finite diagonal, or a
    # non-finite entry, is a numerical failure too.
    for (F, message) in (([0.0;;], "nonpositive diagonal"), ([-1.0 0.0; 0.5 1.0], "nonpositive diagonal"),
                         ([NaN;;], "non-finite entry"), ([1.0 0.0; Inf 1.0], "non-finite entry"),
                         ([1.0 NaN; 0.5 1.0], "non-finite entry"))
        err = try P._cholesky_factor_logdet(F, size(F, 1)) catch e; e end
        @test err isa ReactiveKernels.FactorizationFailure
        @test occursin(message, sprint(showerror, err))
    end
    # refused: a finite factor must be lower triangular (distribution domain, P3)
    @test_throws ArgumentError P._cholesky_factor_logdet([1.0 0.2; 0.5 1.0], 2)
    @test P._cholesky_factor_logdet([2.0 0.0; 0.5 3.0], 2) ≈ log(6.0)
    @test_throws DimensionMismatch P._covariance_cholesky(zeros(2, 3), 2)
    @test_throws DimensionMismatch P._covariance_cholesky(zeros(2, 2), 3)

    A = [4.0 2.0; 2.0 5.0]
    empty_rows = zeros(0, 2)
    @test P._mvnormal_slices_logpdf(P._SliceRows(), empty_rows, zeros(2), A) == 0
    @test isempty(P._mvnormal_slices_pointwise(P._SliceRows(), empty_rows, zeros(2), A))
    @test P._mvt_slices_logpdf(P._SliceRows(), empty_rows, 5.0, zeros(2), A) == 0
    @test isempty(P._mvt_slices_pointwise(P._SliceRows(), empty_rows, 5.0, zeros(2), A))
    F = fill(NaN, 2, 2)
    @test MutatingFunctions.apply!!(F, P._covariance_cholesky, A, 2) === F
    @test F == [2.0 0.0; 1.0 2.0]
    A[2, 2] = 10.0
    @test MutatingFunctions.apply!!(F, P._covariance_cholesky, A, 2) === F
    @test F ≈ P._covariance_cholesky(A, 2)
    before = copy(A)
    disjoint = MutatingFunctions.apply!!(A, P._covariance_cholesky, view(A, :, :), 2)
    @test !Base.mightalias(disjoint, A)
    @test A == before
    @test disjoint ≈ P._covariance_cholesky(A, 2)
    for A in (zeros(0, 0), [9.0;;], Matrix{Float64}(I, 3, 3))
        got = MutatingFunctions.apply!!(F, P._covariance_cholesky, A, size(A, 1))
        @test got ≈ P._covariance_cholesky(A, size(A, 1))
    end
end

@testset "covariance factor ordinary reverse and JAX" begin
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    native = prepare(covariance_factor; have=(:s, :Sigma), want=:value)
    runtime_source = jax_source(covariance_factor; have=(:s, :Sigma), want=:value)
    sources = []
    for k in (0, 1, 3, 7)
        B = [sin(i + 2j) for i in 1:k, j in 1:k]
        A = B * B' + 2I
        source = jax_source(covariance_factor; have=(:s, :Sigma), want=:value,
                            data=(; Sigma=A))
        push!(sources, source.text)
        expected = exp(0.2) * sum(cholesky(Symmetric(A, :L)).L)
        @test native(0.2, A) ≈ expected
        @test gradient(s -> native(s, A), backend, 0.2) ≈ expected
        if rk_jax_available()
            got = rk_jax_evaluate(runtime_source, "kernel", (0.2, A); grad=true)
            @test got.value ≈ expected
            @test got.grad ≈ expected rtol=2e-10 atol=1e-12
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
    # The matrix size remains data; only the backend specializes its executable.
    @test all(==(first(sources)), sources)
end

# The observation `seen` reads `b`, so the rows of `b` are parameters under
# their multivariate prior. `y` is observed under the same sampled covariance.
const NORMAL_MODEL = @rkppl begin
    s ~ Normal(0, 1)
    Sigma = exp(2s) .* base
    eachrow(b[1:n, 1:k]) .~ MvNormal(zeros(k), Sigma)
    y ~ MvNormal(zeros(k), Sigma)
    seen ~ Normal(sum(b), 1.0)
end
const STUDENT_MODEL = @rkppl begin
    s ~ Normal(0, 1)
    Sigma = exp(2s) .* base
    eachrow(b[1:n, 1:k]) .~ MvTDist(nu, zeros(k), Sigma)
    y[1:k] ~ MvTDist(nu, zeros(k), Sigma)
    seen ~ Normal(sum(b), 1.0)
end

@testset "multivariate covariance priors and observations" begin
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    for (model, law) in ((NORMAL_MODEL, (mu, S) -> D.MvNormal(mu, S)),
                         (STUDENT_MODEL, (mu, S) -> D.MvTDist(5.0, mu, S)))
        sources = []
        for n in (1, 2, 7)
            k = 2
            data = (; base=[2.0 0.3; 0.3 1.5], k, n, nu=5.0)
            y = [0.2, -0.5]
            seen = 0.5
            plan = model(; data...) | (; y, seen)
            built = build_kernel(plan)
            u = [-0.2 + 0.1sin(i) for i in 1:built.layout.total]
            nt = constrain(built.layout, u)
            dist = law(zeros(k), exp(2nt.s) .* data.base)
            expected = D.logpdf(D.Normal(), nt.s) + D.logpdf(dist, y) +
                sum((D.logpdf(dist, row) for row in eachrow(nt.b)); init=0.0) +
                D.logpdf(D.Normal(sum(nt.b), 1.0), seen)
            query = prepare_query(built, plan, :sampler)
            @test query(u) ≈ expected
            g = gradient(query, backend, u)
            @test g ≈ rk_fd_gradient(query, u) rtol=2e-6 atol=1e-8
            sampler = prepare_sampler(built, plan, u; backend)
            for v in (u, u .+ 0.1)
                value, grad = sampler_value_and_gradient!(sampler, similar(v), v)
                @test value ≈ query(v)
                @test grad ≈ gradient(query, backend, v) rtol=2e-10 atol=1e-12
            end
            source = jax_source(built, plan)
            push!(sources, source.text)
            if rk_jax_available()
                inputs = merge(data, (; y, seen))
                names = first.(only(f for f in source.functions if f.name == "prepare_data").inputs)
                raw = Tuple(getproperty(inputs, Symbol(name)) for name in names)
                got = rk_jax_evaluate(source, "log_density", (u, raw...);
                                      grad=true, prepare=:arguments)
                @test got.value ≈ expected rtol=1e-10
                @test got.grad ≈ g rtol=2e-9 atol=1e-10
            else
                @test_skip "RK_JAX_PYTHON not set"
            end
        end
        @test all(==(first(sources)), sources)
    end
end

const CONSTANT_COVARIANCE = [1.5 0.4 0.0; 0.4 1.5 0.4; 0.0 0.4 1.5]

@testset "a sampled mean beside a constant covariance" begin
    # Data or literal covariance, sampled mean: the factorization reads only
    # constants, and ordinary Enzyme reverse differentiates the model.
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    y = [0.2, -0.1, 0.3]
    for (body, data, S) in (
            (quote
                m ~ Normal(0, 1)
                y ~ MvNormal(fill(m, 3), S)
            end, (; y, S=CONSTANT_COVARIANCE), CONSTANT_COVARIANCE),
            (quote
                m ~ Normal(0, 1)
                y ~ MvNormal(fill(m, 3), Diagonal(ones(3)))
            end, (; y), Matrix(1.0I, 3, 3)))
        plan = bind_data(lower_rkppl(body, keys(data); mod=@__MODULE__,
                                     conditioned=(:y,)), data)
        built = build_kernel(plan)
        query = prepare_query(built, plan, :sampler)
        sampler = prepare_sampler(built, plan, [0.0]; backend)
        for u in ([0.0], [0.37], [-1.2])
            m = only(u)
            expected = D.logpdf(D.Normal(), m) + D.logpdf(D.MvNormal(fill(m, 3), S), y)
            @test query(u) ≈ expected rtol=1e-12
            value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ expected rtol=1e-12
            @test only(grad) ≈ -m + sum(S \ (y .- m)) rtol=1e-10
        end
    end
end
end
