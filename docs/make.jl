using Documenter, DocumenterVitepress, DocumenterInterLinks, ReactiveKernels
using ReactiveKernelsPPL, AlgebraOfVega

include("pages.jl")
include("lint.jl")
lint_docs(SITE_PAGES)
include("Tutorials.jl")

# Some RKPPL docstrings link to ReactiveKernels functions with `@ref`.
# ReactiveKernels.jl's own site documents them, so those links resolve against
# its inventory. An entry that is no longer there fails the build.
const RK_LINKS = InterLinks(
    "ReactiveKernels" => "https://nsiccha.github.io/ReactiveKernels.jl/dev/",
)
const RK_FALLBACKS = ExternalFallbacks(
    "partition_footprint" =>
        "@extref ReactiveKernels :jl:method:`ReactiveKernels.partition_footprint-Tuple{PreparedKernel, Vararg{Any}}`",
    "ReactiveKernels.plate_cell" =>
        "@extref ReactiveKernels :jl:method:`ReactiveKernels.plate_cell-Tuple{KernelSpec, Symbol}`",
    "cpp_source" =>
        "@extref ReactiveKernels :jl:method:`ReactiveKernels.cpp_source-Tuple{KernelSpec}`",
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
