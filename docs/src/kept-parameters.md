# Kept generated parameters

A parameter that no observation reads is a
[generated quantity](generated-quantities.md). The sampler skips it, and the
model's graph does not hold it. To compute from such a parameter at values you
already have, name it in `keep` when you lower the model. The graph then holds
it as a coordinate with its prior.

Here no observation reads `b`, so without `keep` neither `b` nor `curve` would
be in the graph.

```@example kept
using ReactiveKernelsPPL, Random, Distributions
model = @rkppl begin
    a ~ Normal(0, 1)
    y .~ Normal.(a .* x, 1)
    b ~ Normal(a, 1)
    curve = b .* x
end
data = (; x = [1.0, 2.0, 3.0], y = [0.5, 1.0, 1.4])
fit = bind_data(lower_rkppl(model, data; conditioned = (:y,)), data)
draw = prepare_generated(fit, (:b,))([0.3], Xoshiro(5))

plan = bind_data(lower_rkppl(model, data; conditioned = (:y,), keep = (:b,)), data)
built = build_kernel(plan)
u = unconstrain(built.layout, (; a = 0.3, draw.b))
curve = prepare_query(built, plan, (:curve,))(u)
@assert curve == draw.b .* data.x
curve
```

## What `keep` holds

`keep` takes the names [`generated_sampled_sites`](@ref) lists, including
dotted submodel names. A parameter that a kept one is drawn from becomes a
coordinate too. Other generated quantities are still drawn by
`prepare_generated`. A kept whole-number parameter has no coordinate. Pass
its value beside them, `q(u, (; count = 2))`, as for any
[integer parameter](integer-parameters.md).

The plan binds new data like any other. To read many draws at once, batch a
reader over the coordinates.

The graph is for reading. Sampler preparations refuse it, because no
observation informs a kept parameter. Sample the plan without `keep`.

## Passing the values as inputs

To pass the values beside the coordinates instead, condition on the names
without supplying values. Name every generated parameter above them as well,
or it becomes a coordinate.

```@example kept
given = bind_data(lower_rkppl(model, data; conditioned = (:y, :b)), data)
q = prepare_query(build_kernel(given), given, (:curve,); have = (:b,))
@assert q([0.3], draw.b) == curve
```
