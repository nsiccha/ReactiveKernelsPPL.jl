using Pkg
using TOML

# A flat environment for running test/runtests.jl directly (the CI test
# shards, a fleet run of the whole suite): this package by path, its
# dependencies and test dependencies from test/Project.toml, with their compat
# bounds and [sources]. Julia 1.11 and later read [sources]; on Julia 1.10 this
# script adds the url sources and develops the path sources itself. Julia 1.10
# does not read a dependency's [sources] either, so test/Project.toml repeats
# the pins its dependencies declare. It replaces
# ReactiveKernels.jl's packages/setup_ppl_native.jl, which developed the
# monorepo's packages by path.
#
# Enzyme and EnzymeCore are added by url at the commit test/enzyme.toml names,
# so environments with the same commit share the compiled packages in the depot.
# Julia 1.10 would otherwise install a registered EnzymeCore. Before anything
# loads Enzyme, deps/dogfood-libenzyme/install.jl of the installed package
# provisions the native libEnzyme build the commit declares and canaries.jl
# checks it (supported: official Julia 1.10 and 1.13 on x86_64 Linux).
length(ARGS) == 1 || error("usage: julia test/environment.jl <environment>")
project = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))
deps, compat, sources = project["deps"], project["compat"], project["sources"]
# Preferences this environment sets for its packages: the precompile workloads
# of ReactiveKernelsPPL are on here.
preferences = project["preferences"]
# The copied project lives elsewhere; path sources are relative to test/ here.
for source in values(sources)
    haskey(source, "path") || continue
    source["path"] = normpath(joinpath(@__DIR__, source["path"]))
end
env = abspath(only(ARGS))
mkpath(env)

enzyme = TOML.parsefile(joinpath(@__DIR__, "enzyme.toml"))
sources["Enzyme"] = Dict("url" => enzyme["url"], "rev" => enzyme["rev"])
sources["EnzymeCore"] = merge(sources["Enzyme"], Dict("subdir" => "lib/EnzymeCore"))

function write_project(env, deps, compat, sources)
    open(joinpath(env, "Project.toml"), "w") do io
        TOML.print(io, Dict("deps" => deps, "compat" => compat, "sources" => sources,
                            "preferences" => preferences))
    end
end

if VERSION < v"1.11"
    # Add the url sources to the project without the path sources, then write
    # the whole project and develop the path sources. Nothing precompiles yet.
    paths = filter(pair -> haskey(last(pair), "path"), sources)
    without_paths(table) = filter(pair -> !haskey(paths, first(pair)), table)
    write_project(env, without_paths(deps), without_paths(compat), Dict())
    Pkg.activate(env)
    withenv("JULIA_PKG_PRECOMPILE_AUTO" => "0") do
        Pkg.add([Pkg.PackageSpec(; name, url = source["url"], rev = source["rev"],
                                 subdir = get(source, "subdir", nothing))
                 for (name, source) in without_paths(sources)])
        write_project(env, deps, compat, sources)
        Pkg.develop([Pkg.PackageSpec(; name, path = source["path"]) for (name, source) in paths])
    end
else
    write_project(env, deps, compat, sources)
    Pkg.activate(env)
end
Pkg.instantiate(; allow_autoprecomp = false)
# Fresh processes: the installer writes Enzyme_jll's preferences, which must be
# in place before Enzyme is first loaded or precompiled.
julia = `$(Base.julia_cmd()) --startup-file=no`
found = readchomp(`$julia --project=$env -e 'print(Base.find_package("Enzyme"))'`)
libenzyme = joinpath(dirname(dirname(found)), "deps", "dogfood-libenzyme")
run(`$julia $(joinpath(libenzyme, "install.jl")) $env`)
run(`$julia --project=$env $(joinpath(libenzyme, "canaries.jl"))`)
# Refuse an older dogfood pin or mismatched native library before precompiling
# the whole suite (see `enzyme-use`, "Stating a dogfood floor").
run(`$julia --project=$env -e '
    using Enzyme
    isdefined(Enzyme, :require_dogfood_repairs) ||
        error("ReactiveKernelsPPL test environment needs Enzyme dogfood 3c0370e3 or later")
    Enzyme.require_dogfood_repairs(
        :frozen_constant_arguments,
        :shared_callee_roots_arguments,
        :inline_memory_phi,
        :augmented_call_operand_types,
        :ignored_call_primals,
        :forwarded_argument_roots,
        :noinline_replaced_calls,
        :constant_merged_addresses,
        :constant_record_neighbours,
        :compared_const_arrays;
        requester = "ReactiveKernelsPPL test environment")
    # On Julia 1.13, Reverse of a row gather from a reshaped view can
    # mistake a dimension for the row index pointer (test_array_definition_gathers.jl).
    if VERSION.major == 1 && VERSION.minor == 13
        Enzyme.require_dogfood_repairs(:partial_argument_copies;
            requester = "ReactiveKernelsPPL row gather tests on Julia 1.13")
    end
'`)
run(`$julia --project=$env -e 'using Pkg; Pkg.precompile()'`)
println("ReactiveKernelsPPL test environment: Julia ", VERSION, ", Enzyme ", enzyme["rev"])
Pkg.status()
