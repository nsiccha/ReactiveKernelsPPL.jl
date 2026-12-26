# FlatPPL programs

[FlatPPL](https://github.com/flatppl) is a probabilistic language that other
tools compile, for example to JAX. A bound model can be written as a FlatPPL
program and evaluated from Python without Julia.

```@example flatppl
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsFlatPPL, JSON

model = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    sigma ~ Exponential(1.0)
    y .~ Normal.(a .+ b .* x, sigma)
end
bound = model(; x = [-1.0, 0.0, 1.0]) | (; y = [0.2, 0.1, 0.9])
built = build_kernel(bound)
directory = joinpath(mktempdir(), "regression")
write_flatppl(built, bound, directory)
readdir(directory)
```

The directory must not exist yet. `write_flatppl` needs the packages
ReactiveKernelsFlatPPL and JSON loaded.

## Files

| File | Contents |
| :-- | :-- |
| `main.flatppl` | The program to load. It passes this data set's sizes to the model. |
| `model.flatppl` | The model, with array sizes supplied by `main.flatppl`. |
| `data.json` | The bound data. |
| `map.json` | The coordinates or sites in order, and the format's name. |
| `SHA256SUMS` | Checksums of the four other files. |

```@example flatppl
print(read(joinpath(directory, "main.flatppl"), String))
```

For this regression, changing the number of observations leaves the model text unchanged.

```@example flatppl
longer = model(; x = collect(0.0:0.5:4.0)) | (; y = zeros(9))
flatppl_model(built, bound).code == flatppl_model(build_kernel(longer), longer).code
```

In a generative program, each ordinal response reads the cutpoints as one
vector. An `LKJCholesky` factor reads its packed coordinates in order, and a
recurrence with a positive seed and real innovations has one support set per
block. Their lengths can change without rewriting these parts of the model.
For mixed supports the compiler must check membership in `cartprod` of
vector sets, with the blocks concatenated into a single vector.

Adding an empty group can change how a response is represented. If the
writer cannot express the draw, it writes the response's log density as a term
instead. Look for an `o_` field in `meta.observations`.

## Two programs

| `program` | Point | Value |
| :-- | :-- | :-- |
| `:density` (default) | The packed sampler coordinates, `point.unconstrained` | The sampler's log density with its Jacobian, or another query given as `want` |
| `:generative` | Site values and any packed blocks | The joint log density in those coordinates |

Fields in `meta.sites` take constrained values. Fields in `meta.packed`, such
as an `LKJCholesky` factor, take sampler coordinates and include the
log-Jacobian for that block.

Some models can be written as only one of the two. The error names the operation
that has no FlatPPL form.

`ReactiveKernels.flatppl_source(built, bound)` and `flatppl_model(built, bound)`
return the texts of the two programs without writing files: `code` is
`model.flatppl` and `main` is `main.flatppl`.

## From Python

Run Python in the parent directory of the exported `regression` bundle.
With the FlatPPL compiler's Python package and JAX, evaluate the log density
and gradient at zero in the three packed coordinates.

```python
import jax
jax.config.update("jax_enable_x64", True)
from jax.experimental import checkify
from flatppl import Context

module = Context().load("regression/main.flatppl")
logdensity = module.compile(dtype="float64", target="cpu")
density = jax.jit(checkify.checkify(jax.value_and_grad(logdensity)))
u = jax.numpy.zeros(3)
error, (value, gradient) = density({"unconstrained": u})
error.throw()
print(value, gradient["unconstrained"])
```

Some models check an array index while they run, for example one with a series
per group. JAX compiles such a check only through `checkify`, and
`error.throw()` raises an error if the check failed.

## Data

- **Kinds of data:** numbers, arrays, vectors of vectors, and named tuples or
  immutable structs that a data-only helper returns. A package's own type needs
  a method of `ReactiveKernelsFlatPPL.translate_input` that returns the value
  standing for it.
- **Other data:** write the bundle again. Checks on bound data, such as a
  positive shape, run while writing and are not in the text.

## Your own law for a parameter

Write the law's density and its `constrain`, `unconstrain` and `logjac`
functions as `@kernel`s. Inside a `@plate`, the packed density of a law with
plain Julia functions is refused, because the translation cannot read them.
