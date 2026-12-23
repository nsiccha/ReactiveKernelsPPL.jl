# One unit's density as a kernel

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

`data` is one record that all three kernels take. Call them from another
kernel, or differentiate `unit_log_density` with respect to `unconstrained`
with `ReactiveKernels.ad_value_and_gradient_kernel`.

The kernels fit one choice of prior events per unit. When that choice changes,
call `partition_kernels` again and use its kernels with its data: older data
are not detected and can leave events out of a sum.
