# C++ of a probabilistic program

This guide continues [C++ source](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp) and
[Probabilistic graphs](rkppl.md): it emits portable C++ for a model built with
`@rkppl`, as `jax_source(built, plan)` emits a JAX module of it. One source
serves every data set of the program: the data stay run-time inputs, and so do
lengths and the number of coordinates.

## Emit the entries

`cpp_source(built, plan; want, name, runtime)` translates one entry of a
`build_kernel` output. `plan` is a binding of the program,
`model(; data...) | (; y)`, or the plan `bind_data` lowers it to
(ReactiveKernelsPPL 0.1.357 and later for the former); its values only type
the inputs.

```@example cppppl
using ReactiveKernels, ReactiveKernelsPPL

model = @rkppl begin
    sigma ~ restricted(Normal(0, 1), 0, Inf)
    rho ~ Uniform(lo, hi)
    b[1:K] .~ Normal.(0, 1)
    lnrm = log(sum(cases) / length(cases))
    eta = lnrm .+ rho .* x .+ sum(b)
    traj = exp.(eta)
    y .~ Normal.(eta, sigma)
end
bound = model(; x = [0.1, 0.4, 0.9], cases = [3.0, 5.0, 4.0], lo = 0.1, hi = 2.0,
    K = 2) | (; y = [1.2, 1.9, 2.4])
built = build_kernel(bound)
entries = (cpp_source(built, bound; name = :log_density),
           cpp_source(built, bound; want = :traj, name = :trajectory),
           cpp_source(built, bound; want = :data, name = :prepare))
source = join(entries, "\n")
foreach(entry -> print(cpp_header(entry)), entries)
```

`want` selects what an entry computes:

- `:sampler` (the default), the log density a sampler targets: prior,
  likelihood and the log Jacobian of the transforms; `:prior`, `:likelihood`
  and `:log_jacobian` give its terms;
- any value of the program by its name, such as the trajectory `traj` above;
- a tuple of those, or a named tuple whose names name the fields of the
  output record ([Aggregate C records](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp-aggregate));
- `:data`, the data entry below.

Concatenated entries retain their public names and share one runtime. From
ReactiveKernels 0.1.631 they also share identical private portable helpers,
including model value-gradients. Take `cpp_header` declarations per entry.

## Inputs

An entry takes `unconstrained` first: the point a sampler moves, in the order
`coordinate_names(built.layout)` names its coordinates, coefficient blocks
first and then parameters in the order they are declared. The model's data
follow by the names the model reads them, in sorted order, and then the values
the data entry computes. Their types are the types the binding gave them: a
vector is a pointer and a length, an integer `K` an `int64_t`.

The declared array `b[1:K]` reads `K` when the entry runs, so a data set with
another `K`, or other lengths, calls the same compiled code. So does a simplex
of data length, `w ~ Dirichlet(alpha)`: its transform reads `length(alpha) - 1`
coordinates at every length, none at length 1, where it gives `[1.0]`
(ReactiveKernelsPPL 0.1.369 and later). The length of
`unconstrained` must be the number of coordinates for that data; another
length returns status 2, the length error, where native evaluation throws.
Per-element bounds, `p[1:length(lo)] .~ restricted.(Flat.(), lo, hi)`, must
have the array's size: another size returns status 1, the dimension error,
where native evaluation throws a `DimensionMismatch`. Entries picked by data
positions, `b[rows]` or `z[1:n]`, read those positions when the entry runs; a
position outside the array returns status 3, the bounds error (from
ReactiveKernelsPPL 0.1.357 and ReactiveKernels 0.1.555).

The transforms are Stan's: a lower bound `lo` gives `lo + exp(u)`, an upper
bound `hi - exp(u)`, an interval `lo + (hi - lo) * logistic(u)`, a positive
law `exp(u)`, and a simplex, `w ~ Dirichlet(alpha)` (ReactiveKernelsPPL
0.1.357 and later), the softmax of the isometric sum-to-zero map of its
`length(alpha) - 1` coordinates, as Stan 2.37 and later samples it
(`simplex_constrain`, ReactiveKernelsPPL 0.1.377 and later). Each comes with
its log Jacobian in `:sampler` and `:log_jacobian`. A point a Stan program
samples therefore maps onto `unconstrained` by its coordinate names. A
simplex's data entry calls `loggamma` and needs the Boost headers
([C++ source](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp)).
The density takes the prepared terms.

An ordered vector, `c ~ Ordered(Normal(0, 2), n)` (ReactiveKernelsPPL 0.1.371
and later), is Stan's ordered transform too: `c[1] = u[1]` and
`c[i] = c[i - 1] + exp(u[i])`, with the log Jacobian `sum(u[2:end])`. Its
length `n` is data the entry reads when it runs, so one source serves every
`n`, 0 and 1 included: cutpoints of an ordinal response,
`Ordered(Normal(0, 1), length(levels(y)) - 1)`, have one source for any number
of levels.

Scalar priors of one family, such as `a ~ Normal(0, 1)` and `b ~ Normal(0, 2)`,
share one prior: a plate over the parameters packed in a tuple, `(a, b)`, with
settings in typed vector literals, `Float64[0.0, 0.0]` and `Float64[1.0, 2.0]`.
Such a program translates from ReactiveKernels 0.1.573
([C++ arrays](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp-arrays)).

A vector literal the program defines, `v = [a, b]` or `v = Float64[a, b]`, or
passes to a kernel, `f([a, b], [K])`, translates from ReactiveKernels 0.1.585
and ReactiveKernelsPPL 0.1.383, with the checks it reaches. Observation rows
are the broadcast of the lengths beside them, read when the entry runs: two
other lengths are status 1. A location is filled from a number or a vector.
An undotted constructor's argument that a kernel computes must be a number,
as in Julia.

## A joint latent per index

From ReactiveKernelsPPL 0.2.78, a plate can draw
[one simplex per index](cpp-rkppl-cells.md) with `theta[i] ~ Dirichlet(n, a)`,
and from 0.2.80 [an array per index](cpp-rkppl-cells.md#An-array-per-index)
and an observation inside its plate.

## The data entry

From RKPPL 0.2.61, [`ReactiveKernels.cpp_data_split`](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp-data-split)
finds the data-only work that feeds `:sampler`.
Call `want = :data` once per data set and pass its outputs to the other
entries as constant inputs. Along with binding-derived values such as
`lnrm` and integer positions `1:n`, it prepares likelihood normalizers
(`_ppl_lnorm_y_resp`), Dirichlet terms, group counts, and basis or index
arrays computed inside submodels and called kernels. Regenerate headers and
bindings together when upgrading, as these fields follow graph order.
A model with nothing to prepare refuses `want = :data`.
Multiple prepared values return in a record
([Aggregate C records](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp-aggregate)).

## Gradients

`gradient = :unconstrained` adds a value-and-gradient entry beside the value
entry (ReactiveKernelsPPL 0.1.360 and later), as
[C++ gradient entries](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp-gradient) describes for `cpp_source(spec; …)`:

```@example cppppl
with_gradient = cpp_source(built, bound; name = :log_density, gradient = :unconstrained)
print(cpp_header(with_gradient))
```

`log_density_gradient` takes the same inputs as `log_density` and returns
the same status. It writes the value and one derivative per element of
`unconstrained`. A nonzero status (such as 2 for a wrong length) leaves the
value unchanged and zeros the gradient. Use `runtime = :portable` and one
scalar `want` such as `:sampler` or `:prior`. Data and derived data stay
constant. Neither can appear in `gradient`, and the data entry has no
gradient. If the data entry computes a matrix, the value and gradient
entries take the same input record (ReactiveKernels 0.1.564 and later).

For `y .~ Normal.(0, s)` with a shared `s = exp.(a)` or `s = exp.((-).(a))`,
use ReactiveKernels 0.2.29 or later with ReactiveKernelsDistributionKernels
0.1.36 or later. The sampler uses the log scale directly. At a log scale of
`-800`, for example, the reciprocal scale overflows but the log density at
the mean stays finite. The range check needs no extra input.

Static Enzyme differentiates the entry. Compile with `clang++ -S -emit-llvm`,
then `opt` with the Enzyme plugin and
`-passes=preserve-nvvm,enzyme,preserve-nvvm-end`. Use libEnzyme `105f4496`
or later. Earlier builds can stop with `Mismatched activity` when an entry
allocates an array and has a parameter with two finite bounds.
[C++ gradient entries](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp-gradient)
gives the minimum for other entries.
`test_cpp_source.jl` compares the compiled gradients for this model,
conditional laws and both log scales with native Enzyme.

## R and WebAssembly bindings

`cpp_entry(built, plan; want, name, gradient)` translates the same entry and
returns it as a `CppEntry` (ReactiveKernelsPPL 0.1.364 and later). Its
`source` is the text `cpp_source` returns for those arguments, and the
[R and WebAssembly bindings](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp-bindings) are written from it, as for a
kernel's entry. Translate each entry of a program once and bind them together:

```@example cppppl
model_entries = [cpp_entry(built, bound; want = :data, name = :prepare),
                 cpp_entry(built, bound; name = :log_density, gradient = :unconstrained),
                 cpp_entry(built, bound; want = :traj, name = :trajectory)]
r_bindings = cpp_r_bindings(model_entries)
print(cpp_r_registration(model_entries; package = "mypackage", rcpp = true))
```

An R function calls the data entry once per data set and passes what it
returns to the other entries under its name:

```text
data <- list(K = 2L, cases = c(3, 5, 4), hi = 2, lo = 0.1,
             x = c(0.1, 0.4, 0.9), y = c(1.2, 1.9, 2.4))
inputs <- c(list(unconstrained = u), data, list(lnrm = .rk_prepare(data)))
lp <- .rk_log_density(inputs)
g <- .rk_log_density_gradient(inputs)$gradient$unconstrained
```

A data entry that computes several values returns a named list, which `c`
joins to the inputs in the same way. `cpp_r_bindings(built, plan; kwargs...)`
and `cpp_wasm_bindings(built, plan; kwargs...)` bind one entry from these
arguments. A package with a gradient entry compiles the C that
`benchmark/cpp_export/export.py` writes and vendors it with `vendor.py`, as
the bindings guide describes. ReactiveKernelsPPL's `test_cpp_source.jl`
builds an R package from this model's value entries and checks them against
native evaluation.

## The entries in Julia

`entry_data(plan)` is a binding's data as the entries take them, one named
tuple in `cpp_header`'s order after `unconstrained`, with prepared values last.
Use `entry_data(built, plan)` to reuse a build or `derived = false` to get
only raw data without building. `entry_kernel(built, plan; want)` is the cut
`cpp_entry` translates, as a kernel of `unconstrained` and that record.

```@example cppppl
data = entry_data(bound)
log_density = prepare(entry_kernel(built, bound))
log_density([0.1, 0.2, -0.3, 0.4], data)
```

The kernel reads each datum from the record by its name, so one kernel serves
every data set of the program. Differentiate it with respect to
`unconstrained` with `ReactiveKernels.ad_value_and_gradient_kernel`, or call it
from another kernel: that kernel's `cpp_source` translates the call, the data
crossing as one record ([Aggregate C records](https://nsiccha.github.io/ReactiveKernels.jl/dev/cpp-aggregate)).
`want = :data` takes `entry_data(plan; derived = false)` and returns what
the data entry computes. A program value named `data` is refused; pass another
`record` name. The kernel is built with
`ReactiveKernels.record_input(spec, name => fields)`, which takes any
kernel's inputs as the fields of one record.

## One unit's density as a kernel

A model of several units, such as subjects or sites, is a density of each unit
plus one density they share. `partition_kernels` returns both as kernels, with
the unit's label as an input, and a third kernel for the named values. It takes
the arguments of the partitioned `jax_source`: `by` names the unit of each
observation, `global_factors` the prior events the units share and
`unit_factors` the prior events of each unit.

```@example cppunits
using ReactiveKernels, ReactiveKernelsPPL
visits = @rkppl begin
    mu ~ Normal(0, 1)
    b[1:K] .~ Normal.(mu, 0.5)
    y .~ Normal.(b[site], 0.3)
end
plan = visits(; K = 2, site = [1, 2, 1], station = [10, 20, 10]) | (; y = [0.4, -0.1, 0.7])
built = build_kernel(plan)
factors = density_factors(built, plan)
kernels = partition_kernels(built, plan, :y; by = :station,
    global_factors = select_factors(factors; site = :mu),
    unit_factors = Dict(10 => select_factors(factors; site = :b, entries = 1),
        20 => select_factors(factors; site = :b, entries = 2)),
    expected_layout = built.layout)
unit = prepare(kernels.unit_log_density; bound = (; data = kernels.data))
shared = prepare(kernels.global_log_density; bound = (; data = kernels.data))
u = [0.1, 0.2, -0.3]
(unit(u, 10), unit(u, 20), shared(u))
```

The three add up to the log density:

```@example cppunits
unit(u, 10) + unit(u, 20) + shared(u) ≈ prepare_query(built, plan, :sampler)(u)
```

`data` is one record that all three kernels take, as in `entry_kernel`. Call
them from another kernel, or differentiate `unit_log_density` with respect to
`unconstrained` with `ReactiveKernels.ad_value_and_gradient_kernel`.

## What is not translated yet

Integer parameters, responses with missing entries and functions without C++
translations raise a `ContractValidationError` or `CppEmissionError` naming the
unsupported operation. See [plate limitations](cpp-rkppl-cells.md#Limitations)
for cell latents and observations. ReactiveKernelsPPL supplies the C++
translations for its own operations, as it does for JAX.
