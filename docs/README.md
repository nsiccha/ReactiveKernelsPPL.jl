# Documentation

The reader knows Julia and may know Stan or brms. The site teaches
probabilistic model authoring, binding and density queries; graph authoring is
ReactiveKernels' site, and statistical model construction owned by other
packages is linked from the relevant example. The pages, `Tutorials.jl` and the
VitePress theme came from ReactiveKernels.jl's `docs/` when ReactiveKernelsPPL
moved out of that repository; links to its remaining pages point at
<https://nsiccha.github.io/ReactiveKernels.jl/dev/>. The lint and the script that
draws the figures are DocsFits', at the commit pinned in `Project.toml`.

## Pages

### Start

- `index.md`: install ReactiveKernelsPPL and evaluate a model's log density on the first screen.

### Guides

- `rkppl.md`: declare a probabilistic model, bind observations and query its density.
- `rkppl-law-choice.md`: choose a law by a data condition.
- `stratified-laws.md`: per-group vector laws and non-centred overlays.
- `wren.md`, `wren-constructs.md`: translate Wren models and their program constructs.
- `integer-parameters.md`: integer latents, marginalized or sampled.
- `coordinate-updates.md`: the conditional density of one packed coordinate.
- `cpp-rkppl.md`: emit portable C++ for a model.
- `jax-submodels.md`, `jax-centering.md`, `jax-structure.md`: a model's JAX module, its submodel functions, partial centering and structure read-out.
- `flatppl-programs.md`: write a model as a FlatPPL program and evaluate it from Python.

### Examples

- `eight-schools.md`: evaluate a hierarchical density and inspect its named components.
- `discrete-latents.md`: compute conditional latent probabilities in a hidden Markov model.

### Reference

- `ppl-api.md`: find exported authoring, binding, coordinate and query APIs.

## Build

With Julia 1.13 or later, which reads the `[sources]` of `docs/Project.toml`,
run `julia --project=docs -e 'using Pkg; Pkg.instantiate()'`, then
`julia --project=docs docs/make.jl`. The build executes every runnable
example, checks exported docstrings, runs the documentation lint, and fails on
warnings. It writes figures, generated views and execution receipts into the
build directory. It does not fit statistical models or rerun performance
benchmarks.
