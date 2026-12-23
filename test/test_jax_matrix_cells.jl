module JAXMatrixCellTests

using DifferentiationInterface, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Random, Test
using ReactiveKernelsJAX
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
include("jax_ppl_data.jl")

function check_matrix(plan, ncoords; built = build_kernel(plan), u = 0.2 .* randn(Xoshiro(7), ncoords))
    @test built.layout.total == ncoords
    src = jax_source(built, plan; cells = nothing)
    @test occursin("UNTRANSLATED = {}", string(src))
    if rk_jax_available()
        query = prepare_query(built, plan, :sampler)
        r = rk_jax_evaluate(src, "log_density", (u, jax_raw_data(plan, src)...);
                        grad = :joint, prepare = :arguments)
        @test r.value ≈ query(u) rtol = 1e-10
        @test r.joint_value ≈ r.value rtol = 1e-10
        @test r.grad ≈ rk_fd_gradient(query, u) rtol = 1e-6
    else
        @test_skip false
    end
    return src
end

@rkppl matrix_draw(m, n) = begin
    z[1:m, 1:n] .~ Normal.(0, 1)
    return sum(z)
end

const DRAWS = @rkppl begin
    @plate for i in eachindex(m)
        curves[i] ~ matrix_draw(m[i], n[i])
        y[i] ~ Normal(curves[i], 1)
    end
end

@testset "Each matrix draw has its own row and column counts" begin
    y = [0.4, -0.2]
    plan = DRAWS(; m = [2, 1], n = [2, 3]) | (; y)
    built = build_kernel(plan)
    u = collect(0.1:0.1:0.7)
    values = [[0.1 0.3; 0.2 0.4], [0.5 0.6 0.7]]
    @test constrain(built.layout, u).curves.z == values
    @test coordinate_names(built.layout) == Symbol.(["curves.z.1.1.1", "curves.z.1.2.1",
        "curves.z.1.1.2", "curves.z.1.2.2", "curves.z.2.1.1", "curves.z.2.1.2", "curves.z.2.1.3"])
    score = prepare_query(built, plan, :sampler)
    residual = y .- sum.(values)
    expected = -0.5 * (9 * log(2π) + sum(abs2, u) + sum(abs2, residual))
    @test score(u) ≈ expected
    sampler = prepare_sampler(built, plan, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
    value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ expected
    @test gradient ≈ [fill(residual[1], 4); fill(residual[2], 3)] .- u
    src = check_matrix(plan, 7; built, u)
    @test occursin("jax.vmap", src.text)

    # Repartition the same seven coordinates, then include empty matrices
    # on either axis. Neither sizes nor the number of members enter the source.
    for (m, n) in (([1, 3], [4, 1]), ([0, 2, 3, 1], [4, 0, 1, 5]))
        p = DRAWS(; m, n) | (; y = 0.1 .* collect(eachindex(m)))
        @test check_matrix(p, sum(m .* n)).text == src.text
    end
    large = DRAWS(; m = repeat([1, 17], 8), n = repeat([17, 1], 8)) | (; y = zeros(16))
    @test jax_source(build_kernel(large), large).text == src.text
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "draws.py"), src)
            driver = joinpath(dir, "check.py")
            cp(joinpath(@__DIR__, "jax_matrix_cells.py"), driver)
            @test success(pipeline(`$RK_JAX_PYTHON $driver`; stdout, stderr))
        end
    end
end

@rkppl jax_ppl_matrix_basis(n) = begin
    s ~ Exponential(1.0)
    z[1:n, 1:2] .~ Normal.(0, 1)
    return sum(z) * s
end

@testset "jax_source(built, plan): matrix cell latents" begin
    model = @rkppl begin
        @plate for i in eachindex(k)
            curves[i] ~ jax_ppl_matrix_basis(k[i])
            y[i] ~ Normal(curves[i], 1)
        end
    end
    texts = map(([3, 4], [3, 3], [0, 2, 7], [0, 0])) do k
        check_matrix(model(; k) | (; y = fill(0.1, length(k))), length(k) + 2 * sum(k)).text
    end
    @test allequal(texts)
end

@testset "Inferred matrix sizes from a list of matrices" begin
    model = @rkppl begin
        @plate for i in eachindex(y)
            M[i] .~ Normal.(A[i], 1)
            y[i] ~ Normal(sum(M[i]), 1)
        end
    end
    A = [[0.1 0.2; 0.3 0.4], [0.5 0.6 0.7]]
    check_matrix(model(; A) | (; y = [0.4, -0.2]), 7)
end

@testset "A column read uses the member's own row stride" begin
    # Inferred shapes, with a column read that distinguishes Julia's order
    # from a row-major reshape or a stride taken from the padded row count.
    matrices = @rkppl begin
        s ~ Exponential(1.0)
        @plate for i in eachindex(y)
            M[i] .~ Normal.(A[i], 1)
            y[i] ~ Normal(sum(M[i][:, 2]), s)
        end
    end
    bind_matrices(A) = matrices(; A) | (; y = [0.4, -0.2])
    a = [0.1 0.2; 0.3 0.4]
    check_matrix(bind_matrices([a, fill(0.5, 1, 2)]), 7)
    check_matrix(bind_matrices([a, [0.5 0.6 0.7]]), 8)
end

# A matrix draw scaled by a row or a column vector, or multiplied by a matrix,
# as in BayesianRegressionModels' grouped HSGP, Student-t and correlated
# varying effects (snag jax-export-of-a-abc4dd7b).
@rkppl jax_ppl_row_scaled(m, n) = begin
    s[1:n] .~ LogNormal.(0, 1)
    z[1:m, 1:n] .~ Normal.(0, 1)
    b = z .* transpose(s)
    return sum(b)
end

@rkppl jax_ppl_column_scaled(m, n) = begin
    tau ~ LogNormal(0, 1)
    w[1:m] .~ Gamma.(2, 0.5)
    z[1:m, 1:n] .~ Normal.(0, 1)
    b = sqrt.(w) .* (z .* tau)
    return sum(b)
end

@rkppl jax_ppl_correlated(m, n, L) = begin
    tau[1:n] .~ LogNormal.(0, 1)
    z[1:m, 1:n] .~ Normal.(0, 1)
    b = z * transpose(tau .* L)
    return sum(b)
end

const ROW_SCALED = @rkppl begin
    @plate for i in eachindex(m)
        c[i] ~ jax_ppl_row_scaled(m[i], n[i])
        y[i] ~ Normal(c[i], 1)
    end
end

const COLUMN_SCALED = @rkppl begin
    @plate for i in eachindex(m)
        c[i] ~ jax_ppl_column_scaled(m[i], n[i])
        y[i] ~ Normal(c[i], 1)
    end
end

# One correlation factor shared by all members, as in BRM, and one per member.
const CORRELATED = @rkppl begin
    @plate for i in eachindex(m)
        c[i] ~ jax_ppl_correlated(m[i], n, L)
        y[i] ~ Normal(c[i], 1)
    end
end

const MEMBER_CORRELATED = @rkppl begin
    @plate for i in eachindex(m)
        c[i] ~ jax_ppl_correlated(m[i], n[i], L[i])
        y[i] ~ Normal(c[i], 1)
    end
end

@testset "A matrix draw broadcasts with vectors and multiplies a matrix" begin
    # ReactiveKernels before 0.2.5 refused these at export, with "mixing a
    # packed matrix and an unpacked array" or "`*` on a packed matrix", also
    # when every member has the same column count. Per-member data matrices
    # L[i] whose column counts differ require ReactiveKernels 0.2.7+.
    shapes = (([3, 2], [2, 2]), ([3, 2], [1, 1]), ([0, 2, 4], [3, 3, 3]),
        ([3, 2], [2, 3]), ([1, 3], [3, 1]), ([2, 0, 3], [1, 4, 2]))
    observed(m) = (; y = 0.1 .* collect(eachindex(m)))
    for (model, ncoords) in ((ROW_SCALED, (m, n) -> sum(n .+ m .* n)),
            (COLUMN_SCALED, (m, n) -> sum(1 .+ m .+ m .* n)))
        texts = map(shapes) do (m, n)
            check_matrix(model(; m, n) | observed(m), ncoords(m, n)).text
        end
        @test allequal(texts)
    end
    L = [1.0 0.0; 0.3 0.9]
    texts = map(([3, 2], [0, 2, 4], [1, 3])) do m
        check_matrix(CORRELATED(; m, n = 2, L) | observed(m), sum(2 .+ 2 .* m)).text
    end
    @test allequal(texts)
    lower = Dict(1 => fill(0.7, 1, 1), 2 => L, 3 => [1.0 0.0 0.0; 0.3 0.9 0.0; -0.2 0.4 0.8])
    texts = map((([3, 2], [2, 3]), ([2, 0, 3], [1, 3, 2]), ([1, 3], [3, 1]))) do (m, n)
        plan = MEMBER_CORRELATED(; m, n, L = [lower[k] for k in n]) | observed(m)
        check_matrix(plan, sum(n .+ m .* n)).text
    end
    @test allequal(texts)
end

end
