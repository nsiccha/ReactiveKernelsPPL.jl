# PPL API

Exported interfaces are grouped by kind. The entries below come from the revision used to build this site.

## Defining helpers at runtime

One function can build, prepare and call a query or sampler directly.
Preparation and execution use the caller's Julia world.
Define helpers before calling the model. If a running function defines a method
with `Core.eval` or `@eval`, Julia may still call the previous method or report
that the new method is too new. On Julia 1.12 and later this also applies to
new global bindings.

Lowering, binding, construction and inspection already see fresh bindings.
After installing a helper, enter the latest world once for both preparation
and the evaluation loop. For the [regression example](rkppl.md), call
`Base.invokelatest(evaluate_points, built, bound, points)`.

## Types

```@autodocs
Modules = [ReactiveKernelsPPL]
Order = [:type]
Public = true
Private = false
```

## Functions

```@autodocs
Modules = [ReactiveKernelsPPL]
Order = [:function]
Public = true
Private = false
```

## Macros

```@autodocs
Modules = [ReactiveKernelsPPL]
Order = [:macro]
Public = true
Private = false
```

## Constants and modules

```@autodocs
Modules = [ReactiveKernelsPPL]
Order = [:constant, :module]
Public = true
Private = false
```

## Public names that are not exported

Import these explicitly, for example
`using ReactiveKernelsPPL: adaptive_centering_problem`, or call them qualified.
On Julia 1.11 and later their docstrings appear in the sections above.
This includes `ReactiveKernelsPPL.point_estimate`,
`ReactiveKernelsPPL.fit` and its result type `WarmupFit`.
The link enum `LinkFunction` and its values `IdentityLink`, `LogitLink`,
`LogLink`, `ProbitLink` and `CloglogLink` are public in the same way.

```@autodocs
Modules = [ReactiveKernelsPPL]
Public = false
Private = true
Filter = f -> f === Main.ReactiveKernelsPPL.adaptive_centering_problem ||
    f === Main.ReactiveKernelsPPL.fit ||
    f === Main.ReactiveKernelsPPL.point_estimate ||
    f === Main.ReactiveKernelsPPL.WarmupFit ||
    f === Main.ReactiveKernelsPPL.RetainedRows ||
    f === Main.ReactiveKernelsPPL.LinkFunction
```

## Additional exports

These exported bindings have no separate docstring. Their definitions are linked below.

```@eval
Main.Tutorials.export_index(Main.ReactiveKernelsPPL; undocumented=true)
```
