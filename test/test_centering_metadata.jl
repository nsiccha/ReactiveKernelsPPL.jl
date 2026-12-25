# Shared sampler hints do not change RKPPL's affine coordinate map.
module CenteringMetadataTests

using Test, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsJAX

const MODEL = @rkppl begin
    log_s ~ Normal(0, 1)
    z[1:N] .~ Normal.(0, 1)
    log_scale = log_s
    total = exp(log_s) * sum(z)
    y ~ Normal(total, se)
end

@testset "affine cells accept Boolean coupling metadata" for n in (1, 4)
    plan = MODEL(; N = n, se = 0.7) | (; y = 0.4)
    built = build_kernel(plan)
    cell = (location = 0.0, log_scale = :log_scale, target = 0.0)
    cells = (z = cell,)
    plain_source = string(jax_source(built, plan; cells))
    @test occursin("def log_density", plain_source)
    records(cs) = ReactiveKernelsPPL._centering_records(built, plan, cs;
        u0 = nothing, on_error = nothing)
    plain = records(cells)
    sampler = prepare_query(built, plan, :sampler)
    entries = Dict(e.name => e for e in built.layout.entries)
    indices = entries[:z].offset .+ (0:n-1)
    q = 0.1 .* collect(1:built.layout.total)
    original_q = copy(q)
    for coupled in (false, true)
        annotated = (z = merge(cell, (; coupled)),)
        # The complete emitted module, including the density differentiated
        # by JAX and CELLS metadata, is identical to omitting the hint.
        @test string(jax_source(built, plan; cells = annotated)) == plain_source
        r = records(annotated)
        @test r.records == plain.records
        @test r.kernel_names == plain.kernel_names
        # The common validator also serves the native WarmupHMC adapter,
        # which accepts a fixed source as well as a target.
        native_cells = (z = merge(annotated.z, (; source = 0.4)),)
        @test only(records(native_cells).records).source == 0.4

        prog = ReactiveKernelsPPL._chart_program(built, plan, annotated)
        query(want) = ReactiveKernelsPPL._chart_query(prog, plan, want)
        to_model = query(prog.wants.to_model)
        density = query(prog.wants.log_density)
        jacobian = query(prog.wants.log_jacobian)
        for c in (0.0, 0.3, 1.0)
            chart = (z = c,)
            expected = copy(q)
            ls = q[entries[:log_s].offset]
            expected[indices] .*= exp(-c * ls)
            correction = -n * c * ls
            @test Base.invokelatest(to_model, q, chart) ≈ expected
            @test Base.invokelatest(jacobian, q, chart) ≈ correction atol = 1e-14
            @test Base.invokelatest(density, q, chart) ≈
                Base.invokelatest(sampler, expected) + correction
        end
        @test q == original_q
        @test annotated == (z = merge(cell, (; coupled)),)

        # A sampler hint cannot waive the affine map's dependency checks:
        # a location that reads its own latent is still invalid.
        @test_throws r"reads `z` itself" records((z = merge(annotated.z,
            (; location = :total)),))
    end

    # `coupled` is a Boolean sampler flag, not an affine endpoint. Refuse
    # malformed hints instead of silently interpreting numbers or strings.
    for coupled in (0, 1, 0.5, "true", nothing)
        @test_throws r"`z.coupled` must be a Bool" records(
            (z = merge(cell, (; coupled)),))
    end
    @test_throws r"unknown field" records((z = merge(cell, (; coupling = true)),))
end

end
