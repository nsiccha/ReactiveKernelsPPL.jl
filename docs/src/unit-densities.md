# One unit's density as a kernel

A model of several units, such as subjects or sites, is a density of each unit
plus one density they share. `partition_kernels` returns both as kernels, with
the unit's label as an input, and a third kernel for the named values. It takes
the arguments of the partitioned `jax_source`: `by` names the unit of each
observation, `global_factors` the prior events the units share and
`unit_factors` the prior events of each unit.

```@example cppunits
using ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsCpp, ReactiveKernelsJAX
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

`data` is one record that all three kernels take. Call them from another
kernel, or differentiate `unit_log_density` with respect to `unconstrained`
with `ReactiveKernels.ad_value_and_gradient_kernel`.

The kernels fit one choice of prior events per unit. When that choice changes,
call `partition_kernels` again and use its kernels with its data: older data
are not detected and can leave events out of a sum.

## The kernels in C++ and JAX

ReactiveKernels' `cpp_source` and `jax_source` translate all three kernels, once
`ReactiveKernelsCpp` or `ReactiveKernelsJAX` is loaded.
Pass the types of the arguments, as `data` is a record:

```@example cppunits
types = (; unconstrained = Vector{Float64}, label = Int, data = typeof(kernels.data))
cpp = cpp_source(kernels.unit_log_density; name = :unit, types, runtime = :portable,
    gradient = :unconstrained)
jax = jax_source(kernels.unit_log_density; name = :unit, want = :unit_log_density, types,
    data = (:data,))
nothing # hide
```

- **C++** needs `runtime = :portable`, because only that runtime takes a
  record as an argument. `gradient = :unconstrained` adds the entry
  `unit_gradient`, which needs static Enzyme when it is compiled. A label that
  names no unit makes the entry return a nonzero status.
- **JAX** needs `data = (:data,)`: the number of parameters follows from the
  data, and JAX must know it when it traces. Call
  `prepared = prepare_data(data)` once per data set, with `data` a `dict` of
  the record's fields, and then `unit(u, label, **prepared)`. It works under
  `jax.jit`, `jax.grad` and `jax.vmap` over labels. A label that names no unit
  raises an error at run time.

One translation serves data sets of any size, as long as the same priors are
selected: a record with other fields belongs to other kernels.
