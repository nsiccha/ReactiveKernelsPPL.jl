using DifferentiationInterface
using Distributions
using Enzyme
using LinearAlgebra
using ReactiveKernels
using ReactiveKernelsPPL
using Test

include("fixtures/array_cell_rows.jl")

@testset "ordinary callable array cells collect Julia matrices" begin
    for kind in (:helper, :direct, :literal, :columns, :alias, :matrix, :submodel), n in (0, 3, 11)
        fx = _acr_build(kind, n)
        saved = deepcopy(fx.data)
        expected = _acr_expected(kind, fx.data, fx.u)
        @test coordinate_names(fx.built.layout) == [:a, :b, :sigma]
        @test fx.bound.n_obs == length(fx.data.y)
        # Whole and indexed consumers share the collected Julia matrix.
        location = _acr_query(fx, :location)
        @test Base.invokelatest(location, fx.u) ≈ expected.location
        @test size(Base.invokelatest(location, fx.u)) == (n, 2)
        # A column expression becomes a predictor; the other consumers
        # remain model-level values with authored query names.
        if kind !== :columns
            reads = _acr_query(fx, :reads)
            @test Base.invokelatest(reads, fx.u) ≈ expected.reads
        end
        pointwise = prepare_query(fx.built, fx.bound, :pointwise)
        terms = Base.invokelatest(pointwise, fx.u)
        @test keys(terms) == (:y,)
        @test size(terms.y) == size(fx.data.y)
        @test terms.y ≈ expected.pointwise
        q = prepare_sampler(fx.built, fx.bound, fx.u;
            backend=AutoEnzyme(; mode=Enzyme.Reverse))
        value, gradient = sampler_value_and_gradient!(q, similar(fx.u), fx.u)
        oracle(w) = _acr_expected(kind, fx.data, w).value
        @test value ≈ expected.value
        @test gradient ≈ _acr_findiff(oracle, fx.u) rtol=1e-5 atol=1e-7
        @test fx.data == saved
    end
end

@testset "cell laws read row outputs, draws and locals" begin
    cells = (
        :local_row => quote
            r = X[i, :]
            y[i] ~ Normal(a * sum(r), sigma)
        end,
        :shared_row => quote
            r = a .* X[i, :]
            b[i, 1:K] = r
            y[i] ~ Normal(sum(r), sigma)
        end,
        :output_row => quote
            b[i, 1:K] = a .* X[i, :]
            y[i] ~ Normal(sum(b[i, :]), sigma)
        end,
        :draw_row => quote
            c[i, 1:K] ~ MvNormal(zeros(K), S)
            r = sum(c[i, :])
            y[i] ~ Normal(a + r, sigma)
        end,
        :local_prior => quote
            r = X[i, :]
            c[i] ~ Normal(a * sum(r), 1)
        end,
        :output_prior => quote
            m[i] = a * sum(X[i, :])
            c[i] ~ Normal(m[i], 1)
        end)
    for (kind, cell) in cells
        latent = kind in (:local_prior, :output_prior)
        body = quote
            a ~ Normal(0, 1)
            sigma ~ Exponential(1)
            @plate for i in eachindex(y)
                $(cell.args...)
            end
        end
        latent && push!(body.args, :(y .~ Normal.(c, sigma)))
        programs = map(((3, 2), (7, 4))) do (n, K)
            X = reshape(sin.(1:n*K), n, K)
            y = cos.(1:n)
            S = Matrix{Float64}(I, K, K)
            data = (; X, y, K, S)
            saved = deepcopy(data)
            bound = bind_data(lower_rkppl(body, data; conditioned = (:y,)), data)
            built = build_kernel(bound)
            u = 0.2 .* sin.(1:built.layout.total)
            function oracle(v)
                z = constrain(built.layout, v)
                score = logpdf(Normal(), z.a) + logpdf(Exponential(), z.sigma) + log(z.sigma)
                for i in eachindex(y)
                    mu = z.a * sum(X[i, :])
                    if latent
                        score += logpdf(Normal(mu, 1), z.c[i])
                        mu = z.c[i]
                    elseif kind === :draw_row
                        score += logpdf(MvNormal(zeros(K), S), z.c[i, :])
                        mu = z.a + sum(z.c[i, :])
                    end
                    score += logpdf(Normal(mu, z.sigma), y[i])
                end
                return score
            end
            if kind in (:shared_row, :output_row)
                @test prepare_query(built, bound, (:b,))(u) ≈ constrain(built.layout, u).a .* X
            elseif kind === :output_prior
                @test prepare_query(built, bound, (:m,))(u) ≈
                    constrain(built.layout, u).a .* vec(sum(X; dims = 2))
            end
            sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
            value, g = sampler_value_and_gradient!(sampler, similar(u), u)
            @test value ≈ oracle(u)
            @test g ≈ _acr_findiff(oracle, u) rtol = 1e-5 atol = 1e-7
            @test data == saved
            built.program
        end
        @test allequal(programs)
    end
end

@testset "an offset iterator reads the corresponding packed row" begin
    body = quote
        a ~ Normal(0, 1)
        @plate for i in 2:3
            b[i, 1:2] = a .* X[i, :]
            y[i] ~ Normal(sum(b[i, :]), 1)
        end
    end
    data = (; X = [NaN NaN; 3.0 4.0; 5.0 6.0], y = [NaN, 0.2, 0.3])
    bound = bind_data(lower_rkppl(body, data; conditioned = (:y,)), data)
    built = build_kernel(bound)
    u = [0.25]
    @test prepare_query(built, bound, (:b,))(u) ≈ only(u) .* data.X[2:3, :]
    @test prepare_query(built, bound, :pointwise)(u).y ≈
        logpdf.(Normal.(only(u) .* [7, 11], 1), data.y[2:3])
end
