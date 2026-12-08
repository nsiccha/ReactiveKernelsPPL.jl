using Documenter, DocumenterVitepress, ReactiveKernels
using ReactiveKernelsPPL, AlgebraOfVega

include("pages.jl")
include("lint.jl")
lint_docs(SITE_PAGES)
include("Tutorials.jl")

makedocs(
    sitename = "ReactiveKernelsPPL.jl",
    repo = Documenter.Remotes.GitHub("nsiccha", "ReactiveKernelsPPL.jl"),
    modules = [ReactiveKernelsPPL],
    plugins = [Tutorials.BuildAssets()],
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
