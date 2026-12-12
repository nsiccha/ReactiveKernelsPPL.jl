module JAXMatrixCellTests

using DifferentiationInterface, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Random, Test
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

end
