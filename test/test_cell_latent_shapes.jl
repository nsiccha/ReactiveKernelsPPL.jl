module CellLatentShapeTests
using ReactiveKernels, ReactiveKernelsPPL, Distributions, DifferentiationInterface, Enzyme,
    LinearAlgebra, Test
using ReactiveKernelsJAX
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

# A dotted cell latent `v[i] .~ D.(args…)` holds, at each index, the Julia
# broadcast of its arguments, so their shapes must follow from data. Model
# arrays declared with `1:n` axes have their declared shape, Julia's `*` of
# arrays is a matrix product, and `vcat`/`hcat` concatenate (snag
# `rkppl-cell-laten-d4b604ba`: a per-cell data matrix times a vector built
# from a declared array and a scalar parameter).

_cls_fd(f, u; h = 1e-5) = [begin
        up, down = copy(u), copy(u)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / (2h)
    end for i in eachindex(u)]

# One cell per data matrix, each with its own number of rows.
const MATVEC = quote
    b[1:2] .~ Normal.(0.0, 1.0)
    c ~ Normal(0.0, 1.0)
    @plate for s in eachindex(y)
        coef = vcat(exp.(b), exp(c))
        mu = X[s] * coef
        eta[s] .~ Normal.(mu, 1.0)
        y[s] ~ Normal(sum(exp.(eta[s])), 1.0)
    end
end

function matvec_oracle(q, d)
    lp = sum(logpdf.(Normal(), q.b)) + logpdf(Normal(), q.c)
    for s in eachindex(d.y)
        mu = d.X[s] * vcat(exp.(q.b), exp(q.c))
        lp += sum(logpdf.(Normal.(mu, 1.0), q.eta[s]))
        lp += logpdf(Normal(sum(exp.(q.eta[s])), 1.0), d.y[s])
    end
    return lp
end

matvec_data(rows) = (; X = [reshape(0.1 .* collect(1:(3r)) .+ s / 10, r, 3) for (s, r) in enumerate(rows)],
    y = collect(1.0:length(rows)))

# Every binding of one lowering: the density and its Enzyme gradient match the
# oracle, the cells keep one program whatever their number and shapes, and
# so does the JAX module, whose density and gradient match too.
function check_bindings(model, oracle, datasets; jax = true)
    structure = lower_rkppl(model, keys(first(datasets)); conditioned = (:y,))
    programs, texts = [], String[]
    for data in datasets
        bound = bind_data(structure, data)
        built = build_kernel(bound)
        u = 0.05 .* collect(1:built.layout.total) .- 0.2
        f(v) = oracle(constrain(built.layout, v), data)
        @test Base.invokelatest(prepare_query(built, bound, :sampler), u) ≈ f(u) rtol = 1e-12
        sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
        @test value ≈ f(u) rtol = 1e-12
        @test gradient ≈ _cls_fd(f, u) rtol = 1e-6 atol = 1e-8
        push!(programs, [(r.kind, r.depth) for r in recipe_inventory(built.spec)])
        jax || continue
        src = jax_source(built, bound)
        push!(texts, src.text)
        if rk_jax_available()
            inputs = only(g for g in src.functions if g.name == "prepare_data").inputs
            raw = Tuple(getproperty(data, Symbol(name)) for (name, _) in inputs)
            result = rk_jax_evaluate(src, :log_density, (u, raw...); grad = true, prepare = true)
            @test result.value ≈ f(u) rtol = 1e-10
            @test result.grad ≈ _cls_fd(f, u) rtol = 1e-6 atol = 1e-8
        else
            @test_skip "RK_JAX_PYTHON not set"
        end
    end
    @test all(==(first(programs)), programs)
    @test all(==(first(texts)), texts)
end

@testset "a data matrix times a vector concatenated from parameters sizes each cell" begin
    d = matvec_data([2, 3])
    bound = bind_data(lower_rkppl(MATVEC, d; conditioned = (:y,)), d)
    built = build_kernel(bound)
    @test coordinate_names(built.layout) == [:c, Symbol("b.1"), Symbol("b.2"),
        Symbol("eta.1.1"), Symbol("eta.1.2"), Symbol("eta.2.1"), Symbol("eta.2.2"),
        Symbol("eta.2.3")]
    q = constrain(built.layout, collect(0.1:0.1:0.8))
    @test q.eta == [[0.4, 0.5], [0.6, 0.7, 0.8]]
    check_bindings(MATVEC, matvec_oracle, [matvec_data([2, 3]), matvec_data([4, 1, 2]),
        matvec_data([3, 0, 1, 2])])
end

@testset "a declared array read whole, `[a; b]`, and a product of two parameters" begin
    # `b` read whole has its declared length; `[x; y]` is `vcat(x, y)`.
    whole = quote
        b[1:3] .~ Normal.(0.0, 1.0)
        @plate for s in eachindex(y)
            eta[s] .~ Normal.(X[s] * exp.(b), 1.0)
            y[s] ~ Normal(sum(eta[s]), 1.0)
        end
    end
    whole_oracle(q, d) = sum(logpdf.(Normal(), q.b)) + sum(
        sum(logpdf.(Normal.(d.X[s] * exp.(q.b), 1.0), q.eta[s])) +
        logpdf(Normal(sum(q.eta[s]), 1.0), d.y[s]) for s in eachindex(d.y))
    check_bindings(whole, whole_oracle, [matvec_data([2, 3]), matvec_data([1, 4, 2])])
    bracket = quote
        b[1:2] .~ Normal.(0.0, 1.0)
        c ~ Normal(0.0, 1.0)
        @plate for s in eachindex(y)
            eta[s] .~ Normal.(X[s] * [exp.(b); exp(c)], 1.0)
            y[s] ~ Normal(sum(exp.(eta[s])), 1.0)
        end
    end
    check_bindings(bracket, matvec_oracle, [matvec_data([2, 3]), matvec_data([3, 1])])
    # A declared matrix times a cell latent: both operands are sampled.
    sampled = quote
        A[1:2, 1:2] .~ Normal.(0.0, 1.0)
        @plate for s in eachindex(y)
            z[s] .~ Normal.(x[s], 1.0)
            w[s] .~ Normal.(A * z[s], 0.5)
            y[s] ~ Normal(sum(w[s]), 1.0)
        end
    end
    sampled_oracle(q, d) = sum(logpdf.(Normal(), q.A)) + sum(
        sum(logpdf.(Normal.(d.x[s], 1.0), q.z[s])) +
        sum(logpdf.(Normal.(q.A * q.z[s], 0.5), q.w[s])) +
        logpdf(Normal(sum(q.w[s]), 1.0), d.y[s]) for s in eachindex(d.y))
    xs(n) = [[0.1s, -0.2s] for s in 1:n]
    check_bindings(sampled, sampled_oracle, [(; x = xs(2), y = [0.5, 1.0]),
        (; x = xs(3), y = [0.5, 1.0, -0.3])])
end

@testset "matrix products, row vectors and concatenations keep Julia's shapes" begin
    # A data matrix times a declared matrix: a matrix at each index.
    matmat = quote
        B[1:3, 1:2] .~ Normal.(0.0, 1.0)
        @plate for s in eachindex(y)
            eta[s] .~ Normal.(X[s] * B, 1.0)
            y[s] ~ Normal(sum(eta[s]), 1.0)
        end
    end
    d = matvec_data([2, 3])
    bound = bind_data(lower_rkppl(matmat, d; conditioned = (:y,)), d)
    built = build_kernel(bound)
    @test built.layout.total == 6 + 2 * 2 + 3 * 2
    q = constrain(built.layout, collect(1.0:16.0))
    @test size.(q.eta) == [(2, 2), (3, 2)]
    matmat_oracle(q, d) = sum(logpdf.(Normal(), q.B)) + sum(
        sum(logpdf.(Normal.(d.X[s] * q.B, 1.0), q.eta[s])) +
        logpdf(Normal(sum(q.eta[s]), 1.0), d.y[s]) for s in eachindex(d.y))
    check_bindings(matmat, matmat_oracle, [d, matvec_data([1, 2, 4])])
    # A transposed data vector times a vector is a number, as in Julia: one
    # draw per index, not a vector of one.
    dot = quote
        b[1:3] .~ Normal.(0.0, 1.0)
        @plate for s in eachindex(y)
            eta[s] .~ Normal.(x[s]' * b, 1.0)
            y[s] ~ Normal(eta[s], 1.0)
        end
    end
    dd = (; x = [[1.0, 2.0, 3.0], [0.5, -1.0, 0.25]], y = [0.3, -0.4])
    bound = bind_data(lower_rkppl(dot, dd; conditioned = (:y,)), dd)
    built = build_kernel(bound)
    @test built.layout.total == 3 + 2
    @test constrain(built.layout, collect(0.1:0.1:0.5)).eta isa Vector{Float64}
    dot_oracle(q, d) = sum(logpdf.(Normal(), q.b)) + sum(
        logpdf(Normal(d.x[s]' * q.b, 1.0), q.eta[s]) +
        logpdf(Normal(q.eta[s], 1.0), d.y[s]) for s in eachindex(d.y))
    check_bindings(dot, dot_oracle, [dd])
    # `hcat` of a declared vector and a data vector: a two-column matrix.
    columns = quote
        b[1:2] .~ Normal.(0.0, 1.0)
        @plate for s in eachindex(y)
            eta[s] .~ Normal.(hcat(b, x[s]), 1.0)
            y[s] ~ Normal(sum(eta[s]), 1.0)
        end
    end
    dc = (; x = [[1.0, 2.0], [0.5, -1.0], [0.0, 3.0]], y = [0.3, -0.4, 1.0])
    bound = bind_data(lower_rkppl(columns, dc; conditioned = (:y,)), dc)
    built = build_kernel(bound)
    @test size.(constrain(built.layout, collect(1.0:14.0)).eta) == fill((2, 2), 3)
    columns_oracle(q, d) = sum(logpdf.(Normal(), q.b)) + sum(
        sum(logpdf.(Normal.(hcat(q.b, d.x[s]), 1.0), q.eta[s])) +
        logpdf(Normal(sum(q.eta[s]), 1.0), d.y[s]) for s in eachindex(d.y))
    check_bindings(columns, columns_oracle, [dc])
end

@testset "a correlation factor read whole is K×K, as the sized latent states it" begin
    # The same program with the cell's axes stated (`w[s][1:2]`) is the
    # reference: the inferred shape must give the same coordinates, density
    # and gradient.
    inferred = quote
        L ~ LKJCholesky(2, 2.0)
        @plate for s in eachindex(y)
            w[s] .~ Normal.(L * x[s], 1.0)
            y[s] ~ Normal(sum(w[s]), 1.0)
        end
    end
    stated = quote
        L ~ LKJCholesky(2, 2.0)
        @plate for s in eachindex(y)
            w[s][1:2] .~ Normal.(L * x[s], 1.0)
            y[s] ~ Normal(sum(w[s]), 1.0)
        end
    end
    d = (; x = [[0.5, -1.0], [2.0, 0.25], [1.0, 1.0]], y = [0.3, -0.4, 1.0])
    builds = map((inferred, stated)) do ast
        bound = bind_data(lower_rkppl(ast, d; conditioned = (:y,)), d)
        built = build_kernel(bound)
        (; bound, built)
    end
    @test coordinate_names(builds[1].built.layout) == coordinate_names(builds[2].built.layout)
    u = 0.1 .* collect(1:builds[1].built.layout.total) .- 0.3
    @test length.(constrain(builds[1].built.layout, u).w) == [2, 2, 2]
    values = map(builds) do b
        sampler = prepare_sampler(b.built, b.bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
        sampler_value_and_gradient!(sampler, similar(u), u)
    end
    @test first(values[1]) ≈ first(values[2]) rtol = 1e-12
    @test last(values[1]) ≈ last(values[2]) rtol = 1e-10
end

@testset "shapes Julia does not give fail when the data are bound" begin
    message(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end
    bindfail(ast, d) = message(() -> build_kernel(bind_data(lower_rkppl(ast, d;
        conditioned = (:y,)), d)))
    # The data matrices have three columns, the vector two entries.
    @test occursin("multiplies an array with 3 columns by one with 2 rows",
        bindfail(quote
            b[1:2] .~ Normal.(0.0, 1.0)
            @plate for s in eachindex(y)
                eta[s] .~ Normal.(X[s] * b, 1.0)
                y[s] ~ Normal(sum(eta[s]), 1.0)
            end
        end, matvec_data([2, 3])))
    # A vector times a vector is not a product in Julia.
    @test occursin("which Julia does not", bindfail(quote
            b[1:2] .~ Normal.(0.0, 1.0)
            @plate for s in eachindex(y)
                eta[s] .~ Normal.(x[s] * b, 1.0)
                y[s] ~ Normal(sum(eta[s]), 1.0)
            end
        end, (; x = [[1.0, 2.0]], y = [0.1])))
    # Stacked rows need the same number of columns.
    @test occursin("different numbers of columns", bindfail(quote
            B[1:2, 1:2] .~ Normal.(0.0, 1.0)
            @plate for s in eachindex(y)
                eta[s] .~ Normal.(vcat(B, X[s]), 1.0)
                y[s] ~ Normal(sum(eta[s]), 1.0)
            end
        end, matvec_data([1])))
    # An array declared over `levels(g)` has no shape a cell reads yet.
    err = message(() -> lower_rkppl(quote
            z[levels(g)] .~ Normal.(0.0, 1.0)
            @plate for s in eachindex(y)
                eta[s] .~ Normal.(X[s] * z, 1.0)
                y[s] ~ Normal(sum(eta[s]), 1.0)
            end
        end, (; g = [1, 2, 3], matvec_data([2])...); conditioned = (:y,)))
    @test occursin("must follow from data", err)
    @test occursin("an array declared with `1:n` axes", err)
end
end
