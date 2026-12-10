using Pkg
using TOML

# A flat environment for running test/runtests.jl directly (the CI test
# shards, a fleet run of the whole suite): this package by path, its
# dependencies, its test extras, their compat bounds and their [sources], which
# Julia 1.11 and later read. It replaces ReactiveKernels.jl's
# packages/setup_ppl_native.jl, which developed the monorepo's packages by path.
#
# Enzyme and EnzymeCore come from one checkout of the commit test/enzyme.toml
# names, cloned into the environment and developed by path. Before anything
# loads Enzyme, that checkout's deps/dogfood-libenzyme/install.jl provisions
# the native libEnzyme build the commit declares and canaries.jl checks it
# (supported: official Julia 1.10 and 1.13 on x86_64 Linux).
length(ARGS) == 1 || error("usage: julia test/environment.jl <environment>")
root = normpath(joinpath(@__DIR__, ".."))
project = TOML.parsefile(joinpath(root, "Project.toml"))
deps = copy(project["deps"])
for name in project["targets"]["test"]
    deps[name] = project["extras"][name]
end
deps[project["name"]] = project["uuid"]
deps["EnzymeCore"] = project["weakdeps"]["EnzymeCore"]
compat = Dict(name => bound for (name, bound) in project["compat"]
    if name == "julia" || haskey(deps, name))
sources = Dict{String,Any}(name => source for (name, source) in get(project, "sources", Dict())
    if haskey(deps, name))
sources[project["name"]] = Dict("path" => root)
env = abspath(only(ARGS))
mkpath(env)

enzyme = TOML.parsefile(joinpath(@__DIR__, "enzyme.toml"))
checkout = joinpath(env, "Enzyme.jl")
isdir(checkout) ||
    run(`git clone --quiet --filter=blob:none --no-checkout $(enzyme["url"]) $checkout`)
run(`git -C $checkout fetch --quiet origin`)
run(`git -C $checkout checkout --quiet --detach $(enzyme["rev"])`)
sources["Enzyme"] = Dict("path" => checkout)
sources["EnzymeCore"] = Dict("path" => joinpath(checkout, "lib", "EnzymeCore"))

open(joinpath(env, "Project.toml"), "w") do io
    TOML.print(io, Dict("deps" => deps, "compat" => compat, "sources" => sources))
end
Pkg.activate(env)
Pkg.instantiate(; allow_autoprecomp = false)
# Fresh processes: the installer writes Enzyme_jll's preferences, which must be
# in place before Enzyme is first loaded or precompiled.
julia = `$(Base.julia_cmd()) --startup-file=no`
libenzyme = joinpath(checkout, "deps", "dogfood-libenzyme")
run(`$julia $(joinpath(libenzyme, "install.jl")) $env`)
run(`$julia --project=$env $(joinpath(libenzyme, "canaries.jl"))`)
run(`$julia --project=$env -e 'using Pkg; Pkg.precompile()'`)
println("ReactiveKernelsPPL test environment: Julia ", VERSION, ", Enzyme ", enzyme["rev"])
Pkg.status()
