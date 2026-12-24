using Documenter, DocumenterVitepress, DocumenterInterLinks, ReactiveKernels
using ReactiveKernelsPPL, AlgebraOfVega

include("pages.jl")
include("lint.jl")
lint_docs(SITE_PAGES)
include("Tutorials.jl")

# Some RKPPL docstrings link to ReactiveKernels functions with `@ref`.
# ReactiveKernels.jl's own site documents them, so those links resolve against
# its inventory.
const RK_LINKS = InterLinks(
    "ReactiveKernels" => "https://nsiccha.github.io/ReactiveKernels.jl/dev/",
)

# The inventory lists a docstring under the function's name when it documents
# the function, and under `name-Tuple{...}` when it documents one method. The
# inventory is the one of ReactiveKernels' current docs, not of the commit
# pinned here, and any release can move a docstring from one to the other. So
# look the entry up by the function's name, and prefer the function's own. A
# function that is no longer listed stops the build here, before the examples
# run.
function rk_extref(name)
    full = "ReactiveKernels.$name"
    entries = [item for item in RK_LINKS["ReactiveKernels"] if item.domain == "jl" &&
        (item.name == full || startswith(item.name, "$full-"))]
    isempty(entries) && error("ReactiveKernels' documentation does not list `$full`, ",
        "which a ReactiveKernelsPPL docstring links to")
    entry = argmin(item -> item.name != full, entries)
    return "@extref ReactiveKernels :jl:$(entry.role):`$(entry.name)`"
end

const RK_FALLBACKS = ExternalFallbacks(
    "partition_footprint" => rk_extref("partition_footprint"),
    "ReactiveKernels.plate_cell" => rk_extref("plate_cell"),
    "cpp_source" => rk_extref("cpp_source"),
)

makedocs(
    sitename = "ReactiveKernelsPPL.jl",
    repo = Documenter.Remotes.GitHub("nsiccha", "ReactiveKernelsPPL.jl"),
    modules = [ReactiveKernelsPPL],
    plugins = [Tutorials.BuildAssets(), RK_LINKS, RK_FALLBACKS],
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/nsiccha/ReactiveKernelsPPL.jl",
        devurl = "dev",
        devbranch = "master",
    ),
    pages = SITE_PAGES,
    checkdocs = :exports,
    warnonly = false,
)

DocumenterVitepress.deploydocs(
    repo = "github.com/nsiccha/ReactiveKernelsPPL.jl",
    devbranch = "master",
    push_preview = true,
)
