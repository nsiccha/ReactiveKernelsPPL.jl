using Pkg
using TOML

# A flat environment for running test/runtests.jl directly (the
# `rkppl-current` CI job, a fleet run of the whole suite): this package by
# path, its dependencies, its test extras, their compat bounds and their
# [sources], which Julia 1.11 and later read. It replaces ReactiveKernels.jl's
# packages/setup_ppl_native.jl, which developed the monorepo's packages by path.
length(ARGS) == 1 || error("usage: julia test/environment.jl <environment>")
root = normpath(joinpath(@__DIR__, ".."))
project = TOML.parsefile(joinpath(root, "Project.toml"))
deps = copy(project["deps"])
for name in project["targets"]["test"]
    deps[name] = project["extras"][name]
end
deps[project["name"]] = project["uuid"]
compat = Dict(name => bound for (name, bound) in project["compat"]
    if name == "julia" || haskey(deps, name))
sources = Dict{String,Any}(name => source for (name, source) in get(project, "sources", Dict())
    if haskey(deps, name))
sources[project["name"]] = Dict("path" => root)
env = abspath(only(ARGS))
mkpath(env)
open(joinpath(env, "Project.toml"), "w") do io
    TOML.print(io, Dict("deps" => deps, "compat" => compat, "sources" => sources))
end
Pkg.activate(env)
Pkg.instantiate()
Pkg.precompile()
println("ReactiveKernelsPPL test environment: Julia ", VERSION)
Pkg.status()
