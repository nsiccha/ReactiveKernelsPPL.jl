module FlatPPLPackedTests

using Test, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsFlatPPL
const RK = ReactiveKernels

function programs(bound)
    built = build_kernel(bound)
    return RK.flatppl_source(built, bound), flatppl_model(built, bound)
end

input(out, name) = out.data[only(k for (k, v) in out.meta.inputs if v == name)]

@testset "FlatPPL visits the observed stopping-ratio stages in order" begin
    model = @rkppl begin
        b ~ Normal(0.0, 1.0)
        t[1:n_cuts] .~ Normal.(0.0, 1.0)
        y .~ Ordinal.(StoppingRatio(), ProbitLink(), b .* x, Ref(t))
    end
    bind(n, y) = model(; x = collect(range(-0.5, 1.5; length = length(y))),
        n_cuts = n) | (; y)
    # The final category visits all three stages and never stops.
    y = [1, 4, 2, 3]
    density, draw = programs(bind(3, y))
    obs = [1, 2, 2, 2, 3, 3, 4, 4, 4]
    @test input(density, "_ppl_srl_obs_y_resp") == obs
    @test input(density, "_ppl_srl_stage_y_resp") == [1, 1, 2, 3, 1, 2, 1, 2, 3]
    @test input(density, "_ppl_srl_y_y_resp") == y[obs]
    @test length(density.meta.coordinates) == 4
    larger, other = programs(bind(7, [8, 1, 3, 4, 2, 7]))
    @test length(larger.meta.coordinates) == 8
    @test density.code == larger.code && density.main != larger.main
    @test draw.code == other.code
end

@testset "FlatPPL packed LKJ density with bound dimension and shape" begin
    model = @rkppl begin
        U ~ LKJCholesky(K, eta, 'U')
        y .~ Normal.(U[1, 2] .+ U[2, 3] .* x, 0.8)
    end
    bind(K, eta) = model(; x = [-0.5, 1.5], K, eta) | (; y = [0.1, 0.7])
    density, draw = programs(bind(3, 1.5))
    larger, other = programs(bind(5, 0.65))
    @test length(density.meta.coordinates) == 3
    @test length(larger.meta.coordinates) == 10
    @test input(density, "eta") == 1.5
    @test input(larger, "eta") == 0.65
    @test density.code == larger.code && density.main != larger.main
    @test draw.code == other.code
    @test occursin("scan(", density.code)
    @test occursin("isfinite(", density.code)

    # At zero the diagonal term vanishes. The separate normalizer is
    # -Inf, which cannot be written to the bundle's JSON data.
    invalid = bind(3, 0.0)
    built = build_kernel(invalid)
    want = :_ppl_prior_U_diagonal
    point = [0.4, -0.3, 0.1]
    @test prepare_query(built, invalid, (want,))(point) == 0.0
    @test prepare_query(built, invalid, :sampler)(point) == -Inf
    @test input(RK.flatppl_source(built, invalid; want), "eta") == 0.0
    @test_throws "not finite" RK.flatppl_source(built, invalid)
end

end
