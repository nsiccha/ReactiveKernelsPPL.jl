# The lint that all our documentation sites share, from the DocsFits commit that
# Project.toml pins. It needs no installed package: `julia docs/lint.jl`.
# Through git, because raw.githubusercontent.com refuses some GitHub runners (503).
using TOML
include("pages.jl")
let source = TOML.parsefile(joinpath(@__DIR__, "Project.toml"))["sources"]["DocsFits"], dir = mktempdir()
    run(`git clone -q --no-checkout $(source["url"]) $dir`)
    run(`git -C $dir checkout -q --detach $(source["rev"])`)
    include(joinpath(dir, "src", "Lint.jl"))
end
# The Julia docs environment has neither R nor the FlatPPL Python compiler.
Lint.lint_docs(@__DIR__, SITE_PAGES; figure="fit_figure(",
    example_contains=["Tutorials.receipt(", "<summary>Reproduce</summary>"],
    static_fences=["cpp-rkppl.md" => "text", "flatppl-programs.md" => "python"],
    sources=[joinpath(@__DIR__, "..", "src")], readme=joinpath(@__DIR__, "..", "README.md"))
