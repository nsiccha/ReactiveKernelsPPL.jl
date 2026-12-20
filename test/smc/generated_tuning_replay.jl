using Test
@testset "SMC checkpoint recovery for a $variant law and helper" for variant in ("module", "captured")
    mktempdir() do directory
        script = joinpath(@__DIR__, "generated_tuning_process.jl")
        project = dirname(Base.active_project())
        command = `$(Base.julia_cmd()) --startup-file=no --project=$project $script`
        @test success(pipeline(`$command write $directory $variant`; stdout=stdout, stderr=stderr))
        @test success(pipeline(`$command read $directory $variant`; stdout=stdout, stderr=stderr))
    end
end
