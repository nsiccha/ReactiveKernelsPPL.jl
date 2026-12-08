# A package an environment names directly takes its source from that
# environment only, never from a dependency's [sources] (measured on Julia
# 1.13; earlier versions read no dependency's [sources] at all). The test
# environment names this package's deps and test extras, and docs/Project.toml
# names the docs' packages, so where a dependency pins one of them, this
# package pins it too, at the same revision. Otherwise the tests or the site
# would run against other code than the dependency pins, or not resolve. A
# dependency that pins a branch (Distributions' fork pins SpecialFunctions and
# StatsFuns at `dogfood`) leaves the revision open; this package then pins a
# commit of the same repository, as ReactiveKernels does.
using TOML, Test

const _SOURCES_ROOT = normpath(joinpath(@__DIR__, ".."))

_source_url(url) = replace(rstrip(url, '/'), r"\.git$" => "")
_source_subdir(subdir) = (path = normpath(subdir); path in (".", "./") ? "" : rstrip(path, '/'))
_exact_revision(rev) = occursin(r"^[0-9a-f]{40}$", rev)

# A pin as (url, rev, subdir), comparable across spellings of one repository.
# A path pin names the pinning package's own repository at its own revision.
function _source_key(source, owner = nothing)
    if haskey(source, "path")
        owner === nothing && return ("path", normpath(source["path"]), "")
        url, rev, subdir = owner
        return (url, rev, _source_subdir(joinpath(subdir, source["path"])))
    end
    return (_source_url(source["url"]), source["rev"], _source_subdir(get(source, "subdir", "")))
end

@testset "a dependency's pin of a directly named package is this package's pin" begin
    project = TOML.parsefile(joinpath(_SOURCES_ROOT, "Project.toml"))
    pins = project["sources"]
    direct = Set(keys(project["deps"])) ∪ Set(project["targets"]["test"])
    manifest_file = Base.project_file_manifest_path(Base.active_project())
    @test manifest_file !== nothing
    manifest = TOML.parsefile(manifest_file)["deps"]
    checked = 0
    for (name, entries) in sort!(collect(manifest); by = first), entry in entries
        haskey(entry, "repo-url") || continue
        file = Base.locate_package(Base.PkgId(Base.UUID(entry["uuid"]), name))
        @test file !== nothing
        file === nothing && continue
        dependency = TOML.parsefile(joinpath(dirname(dirname(file)), "Project.toml"))
        owner = _source_key(Dict("url" => entry["repo-url"], "rev" => entry["repo-rev"],
            "subdir" => get(entry, "repo-subdir", "")))
        for (pinned, source) in get(dependency, "sources", Dict())
            pinned in direct || continue
            checked += 1
            @testset "$name pins $pinned" begin
                @test haskey(pins, pinned)
                if haskey(pins, pinned)
                    ours, theirs = _source_key(pins[pinned]), _source_key(source, owner)
                    @test _exact_revision(ours[2])
                    if _exact_revision(theirs[2])
                        @test ours == theirs
                    else
                        @test (ours[1], ours[3]) == (theirs[1], theirs[3])
                    end
                end
            end
        end
    end
    # ReactiveKernels pins Distributions, SpecialFunctions and StatsFuns;
    # WarmupHMC pins PrecompileTools and SciMLBase.
    @test checked >= 5
end

@testset "docs/Project.toml repeats each pin of a package it names" begin
    package = TOML.parsefile(joinpath(_SOURCES_ROOT, "Project.toml"))["sources"]
    docs = TOML.parsefile(joinpath(_SOURCES_ROOT, "docs", "Project.toml"))
    for name in sort!(collect(keys(docs["deps"])))
        haskey(package, name) || continue
        @testset "$name" begin
            @test haskey(docs["sources"], name)
            haskey(docs["sources"], name) && @test docs["sources"][name] == package[name]
        end
    end
end
