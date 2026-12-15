# Generated quantities

A sampled site is a parameter when its value reaches a likelihood term
through any chain of values. A site that reaches none is a generated
quantity, and so is a definition that reads one. Nothing marks it: the role
follows from the program and from what the call observes. A generated
quantity has no sampler coordinate and no density, and the density and its
gradient compute nothing of it.

```@example generated
using ReactiveKernelsPPL, Random, Distributions
model = @rkppl begin
    a ~ Normal(0, 5)
    sigma ~ Exponential(1.0)
    mu = a .+ x
    y .~ Normal.(mu, sigma)
    yrep .~ Normal.(mu, sigma)
end
fit = model(; x = [0.0, 1.0, 2.0]) | (; y = [0.1, 1.3, 1.9])
authored_roles(fit)
```

The replicate `yrep` is no coordinate of the fit. `prepare_generated` draws
it at a parameter draw:

```@example generated
built = build_kernel(fit)
u = unconstrain(built.layout, (; a = 0.2, sigma = 0.5))
prepare_generated(fit)(u, Xoshiro(3))
```

A call that omits the response observes nothing. Every site is then a
generated quantity, and the model has no coordinates:

```@example generated
prior = model(; x = [0.0, 1.0, 2.0])
prepare_generated(prior)(Float64[], Xoshiro(4))
```

To keep the fit's coordinates on a design without response values, condition
on the response without a value, or rebind the fit:

```@example generated
design = (; x = [3.0, 4.0])
held = bind_data(lower_rkppl(model, design; conditioned = (:y,)), design)
authored_roles(held)
```

## The rule

An observation is a sampled site the call conditions on. A likelihood term is
one of:

- an observation's law;
- a law on a name another statement defines, or on an input (a density
  factor);
- a `restricted(...)` law whose mass moves with a sampled value;
- a caller-owned law that is a density only: it supplies `sampling_geometry`
  and no `sampling_draw`. Nothing says such a density keeps its mass when its
  arguments move, so its site stays a parameter. With `sampling_draw` the
  law is a distribution, and an unread site under it is drawn. With neither
  method it is no latent's law: an unread site under it is generated, and
  only a draw that asks for it fails.

A sampled site whose value reaches a likelihood term through any chain of
values is a parameter. Every other sampled site is a generated quantity, and
so is a definition that reads one. A definition that no likelihood term reads
and that reads no draw is listed as `unreached`: a query computes it when it
is asked for. The role of a statement does not depend on where it stands in
the program. `authored_roles(bound)` lists each authored name once under
`observed`, `fitted`, `generated` or `unreached`, a submodel's site by its
author path (`Symbol("z.x")`), without building anything.

The analysis runs once, when the model lowers. The program the sampler fits
is the authored program without its generated statements. Two checks of a
parameter's statement apply to a generated one too. One that reads a name
neither the model, its inputs nor its module defines is refused when the
model lowers. A `.~` whose laws are wider than its declared left side, or
do not broadcast with it, is refused when the data is bound.

`marginalize` follows the same rule. A latent it names that reaches no
likelihood term is a generated quantity: its sum is 1, so there is nothing to
sum out, and `prepare_generated` draws it.

## Draws

`prepare_generated(bound)` prepares the draw. Call it with packed
coordinates, `q(u, rng)`, or with their constrained values, `q(draw, rng)`.
It returns every generated quantity under its authored name: each sampled
site drawn once from the values it reads, in statement order and once per
`@plate` cell, and each definition recomputed from them. The random stream is
a copy of `rng`.

`prepare_generated(bound, names)` prepares only the quantities `names`, each
an entry of `authored_roles(bound).generated` or the binding of a submodel
call. It returns those and draws only what they read.

Sampled sites are named as a layout names them. A submodel call is the record
of its sampled locals, and a recurrence's sampled values stand under the
layout's array names. A draw therefore packs into the layout of the same
model with its response observed.

A `draw` that also names generated sampled sites supplies them. The query
reads those values, draws the others and recomputes the definitions. This
carries one draw of a new group's effect to another design. For a `@plate`
recurrence a draw supplies all of its arrays or none.

An omitted response is drawn from the law its density states: the
location-scale laws, `Poisson`, `NegativeBinomial`, `NegativeBinomial2`,
`BetaBinomial2`, `ZeroInflatedPoisson`, `ZeroInflatedBinomial`,
`HurdlePoisson`, `InverseGaussian`, `VonMises`, `CircularVonMises` and the
fused heads such as `PoissonLog` and `BernoulliLogit`. `truncated` draws
from the truncated law, `censored` gives the clamped value and `weighted`
draws from the unweighted law. A `restricted(...)` whose mass is a constant
draws from the truncated law too. One whose mass moves with a sampled value
is a likelihood term, so what it reads is fitted.

## Prior draws

`prepare_prior(bound)` draws every unobserved sampled site of a bound model
jointly from its prior, parameters and generated quantities alike, each child
from its parents' drawn values. It reads what a fitted `@plate` defines and
draws the cell's sampled columns, and it draws a `@scan`, at model level or
in a cell, as the loop it states. `unconstrain(layout, draws[k])` packs one
draw into the coordinates of a compatible target.

Each site needs a proper law with a draw. Half-normal, Dirichlet, ordered
and LKJ laws draw on their constrained support, and a caller-owned law
supplies `sampling_draw(rng, law)`. An improper flat prior, a density-only
restriction and a factor on a derived value have no draw.

```@example prior_generation
using ReactiveKernelsPPL, Random, Distributions
model = @rkppl begin
    a ~ Normal(location, 1)
    b[1:n] .~ Normal.(a, 0.5)
end
q = prepare_prior(model(; location=0.2, n=3))
q(Xoshiro(7), 4)
```

## Limits

- A site whose law has no draw lowers, and the draw that asks for it fails
  with the site's name: an improper `Flat()` or `ICAR` law, and a
  `CategoricalLogit`, `OrderedLogistic`, `Ordinal`, `Multinomial`,
  `MixtureModel` or `interval_censored` response. A draw that supplies the
  site's value does not ask, and neither does `prepare_generated(bound, names)`
  when `names` read nothing of it.
- A value is checked when it is drawn: a law argument outside its domain,
  or a drawn value an integer support does not take, fails that draw. The
  error names the quantity, ``draw at `q`: …``, and keeps Julia's message.
- The JAX and C++ sources hold the fitted program. They draw no generated
  quantity.
