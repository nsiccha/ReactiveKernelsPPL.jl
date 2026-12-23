module PlateChartTests

using Test, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsJAX
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))
const PPL = ReactiveKernelsPPL

@rkppl basis(n) = begin
    s ~ Exponential(1.0)
    # Both the prior and the chart depend on this member's sampled scale.
    z[1:n] .~ Normal.(0, s)
    ls = fill(log(s), n)
    return sum(z) * s
end
const MODEL = @rkppl begin
    @plate for i in eachindex(k)
        curves[i] ~ basis(k[i])
        y[i] ~ Normal(curves[i], 1)
    end
end
const Z = Symbol("curves.z")
const LS = Symbol("curves.ls")
cells(ls = LS) = (var"curves.z" = (location = 0.0, log_scale = ls, coupled = true),)
binding(k) = MODEL(; k) | (; y = 0.1 .* collect(eachindex(k)))

@rkppl matrix_basis(n) = begin
    s ~ Exponential(1.0)
    z[1:n, 1:2] .~ Normal.(0, 1)
    ls = fill(log(s), n, 2)
    zeroes = zeros(n, 2)
    broadcast_ls = zeroes .+ log(s)
    return sum(z) * s
end
const MATRIX_MODEL = @rkppl begin
    @plate for i in eachindex(k)
        curves[i] ~ matrix_basis(k[i])
        y[i] ~ Normal(curves[i], 1)
    end
end
matrix_binding(k) = MATRIX_MODEL(; k) | (; y = 0.1 .* collect(eachindex(k)))

function check_export(built, plan, bind, width, prog, q, chart; cs = cells())
    src = jax_source(built, plan; cells = cs)
    # One program for equal lengths, an empty member and a larger plate.
    for k in ([3, 3], [0, 2, 1], collect(1:12))
        p = bind(k)
        @test jax_source(build_kernel(p), p; cells = cs).text == src.text
    end
    if rk_jax_available()
        density = PPL._chart_query(prog, plan, prog.wants.log_density)
        reference(x) = Base.invokelatest(density, x, chart)
        expected = reference(q)
        gradient = rk_fd_gradient(reference, q)
        mktempdir() do dir
            write(joinpath(dir, "charted.py"), src)
            write(joinpath(dir, "plain.py"), jax_source(built, plan))
            cp(joinpath(@__DIR__, "jax_plate_chart.py"), joinpath(dir, "check.py"))
            @test success(`$RK_JAX_PYTHON $(joinpath(dir, "check.py")) $width $expected $gradient`)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

@testset "A scoped cell acts on its entire plate block" begin
    plan = binding([3, 4])
    built = build_kernel(plan)
    prog = PPL._chart_program(built, plan, cells())
    query(want) = PPL._chart_query(prog, plan, want)
    chart = (var"curves.z" = 0.35,)
    q = 0.1 .* collect(1:9)
    ls = [fill(q[1], 3); fill(q[2], 4)]
    u = [q[1:2]; q[3:end] .* exp.(-0.35 .* ls)]
    ends = Base.invokelatest(query(prog.wants.endpoints), q, chart)
    @test ends[Z][:log_scale] ≈ ls
    @test Base.invokelatest(query(prog.wants.to_model), q, chart) ≈ u
    @test Base.invokelatest(query(prog.wants.from_model), u, chart) ≈ q
    expected = Base.invokelatest(prepare_query(built, plan, :sampler), u) - 0.35 * sum(ls)
    @test Base.invokelatest(query(prog.wants.log_density), q, chart) ≈ expected
    @test q == 0.1 .* collect(1:9)

    # WarmupHMC's native accessor reads the same families in packed order.
    native = PPL._centering_cells(built, plan, cells(); u0 = nothing, on_error = nothing)
    rec = only(native.records)
    @test (rec.name, rec.offset, rec.size) == (Z, 3, 7)
    @test Base.invokelatest(native.kernel, q)[rec.log_scale] ≈ ls
    # The affine map must stay triangular even through the plate's block reads.
    @test_throws r"reads .* itself" PPL._chart_program(built, plan, cells(Z))
    @test_throws r"shape" PPL._chart_program(built, plan, cells(Symbol("curves.s")))

    @test occursin("def to_model", jax_source(built, plan; cells = cells(0.0)).text)
    check_export(built, plan, binding, 1, prog, q, chart)
end

@testset "A scoped matrix cell packs its computed log-scale" begin
    plan = matrix_binding([3, 4])
    built = build_kernel(plan)
    q = 0.1 .* collect(1:16)
    chart = (var"curves.z" = 0.35,)
    # fill produces padded matrices. Broadcasting over a prepared matrix
    # produces one flat row and a pair of dimensions per member.
    for cs in (cells(), cells(Symbol("curves.broadcast_ls")))
        prog = PPL._chart_program(built, plan, cs)
        check_export(built, plan, matrix_binding, 2, prog, q, chart; cs)
    end
end

@testset "Matrix endpoints follow plate order, then column order" begin
    A = [[1.0 2.0; 3.0 4.0], zeros(0, 2), [5.0 6.0 7.0]]
    data = (; A, B = reverse(A), y = zeros(length(A)))
    ast = quote
        @plate for i in eachindex(A)
            M[i] .~ Normal.(A[i], 1)
            y[i] ~ Normal(sum(M[i]) + sum(B[i]), 1)
        end
    end
    model = lower_rkppl(ast, data; conditioned = (:y,))
    plan = bind_data(model, data)
    built = build_kernel(plan)
    cs = (M = (location = :A, log_scale = 0.0),)
    prog = PPL._chart_program(built, plan, cs)
    mapping = PPL._chart_query(prog, plan, prog.wants.to_model)
    q = collect(0.1:0.1:0.7)
    loc = [1., 3., 2., 4., 5., 6., 7.]
    @test Base.invokelatest(mapping, q, (M = 0.5,)) ≈ q .- 0.5 .* loc
    native = PPL._centering_cells(built, plan, cs; u0 = nothing, on_error = nothing)
    @test Base.invokelatest(native.kernel, q)[only(native.records).location] == loc
    # Same total length, wrong partition into members.
    @test_throws r"shape" PPL._chart_program(built, plan, (M = (location = :B, log_scale = 0.0),))

    # Use a separate input for the endpoint so a rebind can change its
    # shape independently of the latent's.
    p = bind_data(model, (; A, B = A, data.y))
    src = jax_source(build_kernel(p), p; cells = (M = (location = :B, log_scale = 0.0),))
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "charted.py"), src)
            cp(joinpath(@__DIR__, "jax_plate_location.py"), joinpath(dir, "check.py"))
            @test success(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`)
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

end
