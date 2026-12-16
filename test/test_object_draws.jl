module ObjectDrawTests

using Test, ReactiveKernelsPPL, Distributions

struct Reading{T}
    value::T
end

@testset "Object-valued definitions in retained chains" begin
    model = @rkppl begin
        m ~ Normal(0, 1)
        y .~ Normal.(m, 1)
        entry = Reading(m)
        twice = 2m
        series = Reading(x .+ m)
    end
    x = [1.0, 2.0]
    plan = model(; x) | (; y = [0.1, 0.4])
    built = build_kernel(plan)

    # Replay known positions without sampling. Only chain 3 was retained.
    U = [0.25 0.75]
    chain = (; chain_index = 3, n_samples = 2, posterior_position = U)
    f = ReactiveKernelsPPL.WarmupFit(plan, built, [chain], (; n_requested = 3, n_samples = 2))
    q = prepare_query(built, plan, (:entry,))
    expected = [Base.invokelatest(q, U[:, j]) for j in axes(U, 2)]
    @test expected == [Reading(0.25), Reading(0.75)]
    numeric = only(restore_draws(f, (:twice,)))
    @test numeric.values.twice == [0.5, 1.5]

    @testset "names = $names" for names in ((:entry,), (:entry, :twice))
        result = only(restore_draws(f, names))
        @test result.chain_index == 3
        @test keys(result.values) == names
        @test result.values.entry isa Vector{Reading{Float64}}
        @test result.values.entry == expected
        if :twice in names
            @test result.values.twice == numeric.values.twice
        end
    end

    @testset "An object can retain a computed array" begin
        read_series = prepare_query(built, plan, (:series,))
        series = only(restore_draws(f, (:series,))).values.series
        @test series isa Vector{Reading{Vector{Float64}}}
        for j in axes(U, 2)
            @test series[j].value == Base.invokelatest(read_series, U[:, j]).value == x .+ U[1, j]
        end
        @test !Base.mightalias(series[1].value, series[2].value)
        again = only(restore_draws(f, (:series, :twice))).values
        @test again.twice == numeric.values.twice
        @test again.series[1].value == series[1].value
        @test !Base.mightalias(again.series[1].value, series[1].value)
        @test U == [0.25 0.75]
    end
end

end
