# ReactiveKernelsPPL.jl

ReactiveKernelsPPL adds probabilistic models, parameter declarations,
coordinate transformations and log-density queries to
[ReactiveKernels](https://github.com/nsiccha/ReactiveKernels.jl). An `@rkppl`
model lowers to ordinary ReactiveKernels graphs, so its queries, gradients and
JAX or C++ sources come from the graph compiler. It does not choose an
inference algorithm.

```julia
using ReactiveKernelsPPL

model = @rkppl begin
    a ~ Normal(prior_location, prior_scale)
    b ~ Normal(prior_location, prior_scale)
    sigma ~ Exponential(noise_scale)
    mu = a .+ b .* x
    y .~ Normal.(mu, sigma)
end

x = [-1.0, 0.0, 1.0]
y = [-0.8, 1.1, 2.9]
bound = model(; x, prior_location=0.0, prior_scale=2.0, noise_scale=1.0) | (; y)
built = build_kernel(bound)
u = unconstrain(built.layout, (; a=1.0, b=2.0, sigma=0.3))
density = prepare_query(built, bound, :sampler)
density(u)
```

For a sampler that needs gradients, use `prepare_sampler(built, bound, u; backend)`
in place of the last two lines. The [sampler example](docs/src/index.md#preparing-a-sampler-target)
shows the imports and how to get the value and gradient together.

## Installation

ReactiveKernelsPPL and several of its dependencies are not registered, so it
is installed from its repository. On Julia 1.13 and later, Pkg reads the
`[sources]` of `Project.toml`, and those of the packages they name, so one
command installs it:

```julia-repl
pkg> add https://github.com/nsiccha/ReactiveKernelsPPL.jl
```

Julia 1.10 to 1.12 do not follow a dependency's `[sources]`. Add the
unregistered packages and the SpecialFunctions fork together in one call.

```julia-repl
pkg> add https://github.com/nsiccha/OutputSignatures.jl https://github.com/nsiccha/MutatingFunctions.jl https://github.com/nsiccha/Treebars.jl https://github.com/nsiccha/ReactiveKernels.jl:packages/ReactiveKernels https://github.com/nsiccha/ReactiveKernels.jl:packages/ReactiveKernelsDistributionKernels https://github.com/nsiccha/ReactiveKernelsPPL.jl https://github.com/nsiccha/SpecialFunctions.jl#dogfood
```

The command follows the current ReactiveKernels branch. For a Git pin at
0.2.404 or later, set `subdir = "packages/ReactiveKernels"` for the core in
`[sources]`. Earlier revisions use the repository root. If you also use a
code generator such as `ReactiveKernelsJAX`, install it from the same Git
revision as the core. The JAX printer moved out of the core in 0.2.395.

`Project.toml`'s `[sources]` names the package's runtime source requirements.
`test/Project.toml` adds the test dependencies and their source pins, including
the Distributions and StatsFuns numerical repairs and WarmupHMC's dependency
forks. Those test pins do not become requirements of downstream consumers.

The WarmupHMC extensions need WarmupHMC 0.2.21 or later, which is not in
General. Add it from its `dev` branch; on Julia 1.13 its own `[sources]` bring
the forks it needs:

```julia-repl
pkg> add https://github.com/nsiccha/WarmupHMC.jl#dev
```

## Documentation

[nsiccha.github.io/ReactiveKernelsPPL.jl](https://nsiccha.github.io/ReactiveKernelsPPL.jl/dev/)
has the guides (models, laws, integer parameters, coordinate updates, JAX and
C++ sources of a model, Wren models), two worked examples and the API
reference. ReactiveKernels' own site covers the graph compiler:
[nsiccha.github.io/ReactiveKernels.jl](https://nsiccha.github.io/ReactiveKernels.jl/dev/).

### Precompile workloads

The package can compile a small model end to end while its images are built,
so that the first model of a fresh process finds that code compiled. On one
CPU this adds about eight minutes to every build of the images, and a build
follows every update of the package or of one of its dependencies. It saves a
fresh process about two and a half minutes. The workloads are therefore off
unless the environment switches them on, which pays where at least three
processes start per build:

```toml
# LocalPreferences.toml beside the environment's Project.toml
[ReactiveKernelsPPL]
precompile_workload = true
```

The environment has to list ReactiveKernelsPPL under `[deps]` or `[extras]`.
The test environment switches them on (`test/Project.toml`).

## Tests

The suite is long, so CI runs it as sixteen parallel shards on Julia 1, after
one job has compiled the packages for all of them. They run in the flat
environment `test/environment.jl` writes: the package, its dependencies
and its test dependencies from `test/Project.toml`, with their compat bounds
and `[sources]`. Its Enzyme is the `dogfood` line of
[nsiccha/Enzyme.jl](https://github.com/nsiccha/Enzyme.jl) at the commit
`test/enzyme.toml` names, which carries repairs no registered Enzyme release
has yet, with the native libEnzyme build that commit declares. The script
provisions that build, which exists for official Julia 1.10 and 1.13 on x86_64
Linux.

```sh
julia --startup-file=no --check-bounds=yes test/environment.jl /tmp/rkppl-env
RKPPL_TEST_SHARD=1/16 julia --startup-file=no --check-bounds=yes --project=/tmp/rkppl-env test/runtests.jl
```

Both commands take `--check-bounds=yes`: Julia keeps separate compiled packages
for each setting of that flag, and would compile everything twice otherwise.

`RKPPL_TEST_SHARD=k/N` runs the k-th of N groups of test files, balanced by
the minutes each file took in one whole-suite run (`test/shard_minutes.toml`;
only their ratios matter).
`RKPPL_TEST_FILES=a.jl,b.jl` runs only the named files; earlier files still
load, with their tests removed, for the helpers later files use. A failing
test or test file does not stop the suite: every later file still runs, and
the run then fails, listing each recorded failure. An earlier file that does
not load is printed, and is listed as a failure only if a chosen file failed too.

The lines that begin with `TEST_FILE` say how far a run has got: `queued` for
each chosen file, with the seconds it took in the whole-suite run, then `start`
and `passed` or `failed`, with its seconds, as each one runs.

`julia --project=. -e 'using Pkg; Pkg.test()'` runs the whole suite in one
process and reads the same `[sources]`, but with registered Enzyme.

## Contributing

Read the [core constraints](CONTRIBUTING.md) before changing a lowering,
extension or example. Every change to public API bumps the patch version and
adds an entry to [CHANGELOG.md](CHANGELOG.md).

## History

Until version 0.1.395 the package lived in
[ReactiveKernels.jl](https://github.com/nsiccha/ReactiveKernels.jl) under
`packages/ReactiveKernelsPPL`. This repository carries that directory's full
history (`git filter-repo --subdirectory-filter`), so `git log` and
`git blame` reach back to its first commit.

## License

[MIT](LICENSE)
