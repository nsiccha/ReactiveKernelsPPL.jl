# Stratified vector laws and overlays

A plate can state one multivariate draw per group. The factor may depend on
that group's stratum; `sg` below aligns each group label with its stratum.
`K` is a bound input, including for the per-stratum LKJ factors.

```@example stratified
using ReactiveKernelsPPL, LinearAlgebra
using CategoricalArrays: levels

centered = @rkppl begin
    tau[levels(s), 1:K] .~ HalfNormal.(1)
    @plate for k in levels(s)
        L[k] ~ LKJCholesky(K, 2.0)
    end
    sg = s[indexin(levels(g), g)]
    @plate for j in levels(g)
        c[j, 1:K] ~ MvNormalCholesky(zeros(K), tau[sg[j], :] .* L[sg[j]])
    end
    @plate for i in eachindex(g)
        mu[i] = dot(x[i, :], c[g[i], :])
        y[i] ~ Normal(mu[i], 1.0)
    end
end

noncentred = merge(centered, quote
    z[levels(g), 1:K] .~ Normal.(0, 1)
    @plate for j in levels(g)
        c[j, 1:K] = (tau[sg[j], :] .* L[sg[j]]) * z[j, :]
    end
end)

g, s = ["a", "b", "a", "b"], ["u", "v", "u", "v"]
x = [1.0 0.2; 1.0 -0.3; 1.0 0.5; 1.0 0.1]
bound = noncentred(; K=2, g, s, x) | (; y=[0.1, -0.2, 0.3, 0.0])
built = build_kernel(bound)
prepare_query(built, bound, :sampler)(zeros(built.layout.total))
```

`merge` replaces the complete `c` declaration, removes its former coordinates
and density, and retains the other statements. A bare `c = ...` replacement,
scoped call paths, and whole-name pins use the same declaration matching.
Sized replacements match the complete authored axes. The base model is unchanged.
For a scoped row replacement, keep the loop explicit:
`@plate for j in levels(g); block.c[j, 1:K] = F[j] * block.z[j, :]; end`.
A scoped plate whose outputs belong to one submodel call is merged into that
call with its lexical temporaries and outputs together. Nested calls and
reusable submodel variants use the same rule.
The two models give the same distribution of `c` in different coordinates;
their sampler densities at corresponding points need not be equal.

A pin of a local of a submodel called in each plate cell, `v[i] ~ law(n[i])`,
supplies the local's column as a draw holds it:
`merge(model, (; var"v.tau" = [0.3, 0.5]))` gives cell `k` the `k`th entry,
and a ragged local takes one array per cell. For one value in every cell,
write the definition `merge(model, :(v[i].tau = 0.3))` or pin the variant
`merge(law, (; tau = 0.3))` that the cell calls.

Moving arithmetic from each observation to a shared group value can change
floating-point gradient accumulation. An overlay intended to continue an
earlier non-centred program exactly can also replace its observation rows
with the earlier arithmetic. For example,
`@plate for i in eachindex(g); block.b[i, 1:K] = block.tau[s[i], :] .* block.z[g[i], :]; end`
retains observation-wise products for an independent group effect. The group
definition of `block.c` can remain for other reads. For a correlated effect,
the observation-row replacement is
`block.b[i, 1:K] = (block.tau[s[i], :] .* block.L[s[i]]) * block.z[g[i], :]`
inside the same explicit loop. Preserve the earlier multiplication order.
Check coordinates, densities and ordinary gradients against the earlier
program when relying on exact continuation; the scoped-plate regression
covers scalar and two-margin effects, including strict partition gradients.
For runtime-sized LKJ factors, buffered native gradients require Enzyme's
`union_payload_loads` dogfood repair: without it, zero-filling a union-held
buffer can fail type analysis. This is a backend requirement, independent of
the scoped overlay.

The slice spelling can take a collection of matrices too:
`eachrow(c[levels(g), 1:K]) .~ MvNormalCholesky.(Ref(zeros(K)), factors)`.
A retained plate can produce `factors[j] = tau[sg[j], :] .* L[sg[j]]`.
Normal and t slice laws accept varying mean vectors, factors or covariance
matrices, and t degrees of freedom, with ordinary Julia broadcast pairing.
`Ref(F)` shares one matrix. Row assembly and factor construction retain runtime
iteration; strict likelihood partitions select the needed group and stratum
before their matrix work.

## Which coordinates does a cell need?

For a prior or log-Jacobian event selected from `density_factors(built, bound)`,
`factor_coordinates(selection)` lists the packed coordinates the event owns.
`factor_support(selection)` gives an upper bound on the coordinates its query
may read, including shared parameters. Compact derivatives with
`coordinates = :support` use that bound.

A caller-defined Julia `logjac` that receives a view of one ragged cell's
block and returns `0.0` without using it adds none of the block's
coordinates. The bound stays conservative where the compiler cannot rule a
read out. For example, `(u, shape, mean, scale) -> scale > 0 ? 0.0 : sum(u)`
reads the block only in a branch that a positive scale never takes. The
support follows both arms, so it contains the whole block even though
changing its entries leaves the Jacobian unchanged. A copy of the view and a
function chosen by dispatch at run time count the same way.
