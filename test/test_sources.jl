# The docs environment names ReactiveKernels, ReactiveKernelsDistributionKernels
# and WarmupHMC directly, so Pkg takes their [sources] from docs/Project.toml,
# not from this package's. Both must name the same revisions, or the site is
# built against other code than the tests run.
using TOML, Test

@testset "docs/Project.toml pins what Project.toml pins" begin
    root = joinpath(@__DIR__, "..")
    package = TOML.parsefile(joinpath(root, "Project.toml"))["sources"]
    docs = TOML.parsefile(joinpath(root, "docs", "Project.toml"))["sources"]
    shared = intersect(keys(package), keys(docs))
    @test issubset(["ReactiveKernels", "ReactiveKernelsDistributionKernels", "WarmupHMC"], shared)
    for name in shared
        @test docs[name] == package[name]
    end
end
