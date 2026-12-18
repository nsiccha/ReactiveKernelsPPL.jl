# Generated quantities

An unobserved sampled site is a parameter if its value reaches a likelihood
term, even indirectly. Otherwise it is a generated quantity, as is any
definition that reads it. Generated quantities have no sampler coordinates
and contribute nothing to the fitted density or gradient.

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

Use `prepare_generated` to draw `yrep` at a given parameter value.

```@example generated
built = build_kernel(fit)
u = unconstrain(built.layout, (; a = 0.2, sigma = 0.5))
prepare_generated(fit)(u, Xoshiro(3))
```

Omit `y` here and every draw is generated. The model has no coordinates.

```@example generated
prior = model(; x = [0.0, 1.0, 2.0])
prepare_generated(prior)(Float64[], Xoshiro(4))
```

To keep the fit's coordinates, rebind the fit or condition on `y` without
supplying values.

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

Roles follow dependencies and observations, regardless of statement order.
`authored_roles(bound)` lists each name once under `observed`, `fitted`,
`generated` or `unreached` without building a kernel. Submodel names use
dotted paths such as `Symbol("z.x")`. A definition that reads no draw and
reaches no likelihood is `unreached`. Queries compute it on demand.

Lowering analyzes roles once and excludes generated statements from the
fit. It still checks names. If `spread` is undefined in `q ~ Normal(a, spread)`,
the error names both `q` and `spread`. Binding checks known `.~` broadcast
axes against the declared left side.

If a latent named by `marginalize` reaches no likelihood, its probabilities
sum to 1. There is nothing to sum out, and `prepare_generated` draws it.

## Which outputs need a draw?

Before conditioning on `ynew`, list the generated draws.

```@example generated
forecast = @rkppl begin
    b ~ Normal(0, 1)
    baseline = 2 * b
    ynew ~ Normal(b, 1)
    doubled = 2 * ynew
    gain ~ Exponential(1)
    scaled = gain * ynew
end
source = forecast()
sites = generated_sampled_sites(source)
```

The list contains only `b`, `ynew` and `gain`, in author order.
To reuse these draws, call `prepare_generated(source, sites)((;), rng)`
and pass the result to later queries. Each query recomputes only the
definitions it needs.

Which outputs depend on the response?

```@example generated
generated_dependents(source, :ynew)
```

Only `doubled` and `scaled` need `ynew`. Starting at `b` also reaches
`baseline` and `ynew` itself. To trace several draws, pass their names
together.

```@example generated
generated_dependents(source, (:b, :gain))
```

Each dependent appears once in author order, excluding the requested draws.
Both queries accept a bound model or structural plan and use the dotted
names of `authored_roles`, such as `Symbol("s.offset")`. They read the
dependency analysis without running the generator.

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

## Independent streams for plate members

By default, every draw advances the same private copy of `rng`. If one
member needs a longer array, the next member starts later in that stream.
To reproduce the second member's draws across designs, give each member
its own generator.

```@example generated
effects = @rkppl begin
    @plate for i in eachindex(mu)
        z[i] .~ Normal.(mu[i], 1)
    end
end
streams = Dict(:z => [Xoshiro(11), Xoshiro(23)])
function redraw(n)
    bound = effects(; mu = [zeros(n), zeros(3)])
    q = prepare_generated(bound, (:z,))
    q((;), Xoshiro(17); member_rng = (site, i) -> streams[site][i]).z
end
long, short = redraw(4), redraw(0)
@assert long[2] == short[2]
(long, short)
```

Both `q(draw, rng; member_rng = choose)` and `q(u, rng; member_rng = choose)`
call `choose(site, i)` once per required sampled site and member, even for
an empty array. The query draws the whole value from a copy of the returned
generator. Return `nothing` to use the shared stream for that draw. Supplied
values and sites the query never reads skip the lookup.

`site` is the symbol listed by `authored_roles`, including a repeated
submodel's dotted name such as `Symbol("sensors.group.z")`. The index `i`
is the value of the plate loop variable. If members can change order, use
`i` to look up a stable member identifier. Include the site, identifier
and draw number in your choice of stream to distinguish repeated draws.

The lookup applies to `~` and `.~` directly inside one layer of `@plate`.
Top-level draws, nested plates and `@scan` recurrences keep the shared stream.

## Keyed draws in the graph

`prepare_generated(bound, names; keyed = true)` draws the `Normal` sites
that `names` read inside the RK program, with ReactiveKernels'
counter-based random numbers, instead of from a Julia RNG. The query then
batches over posterior draws, and its C++ entry draws the same values.

Call `q(u, keys, position)`. `keyed_sites(q)` lists the keys `keys` must
hold. A site takes one `Int64` key. A site directly inside one `@plate`
takes a vector of keys, one per member, indexed by the plate's index.
`position` is the `Int64` number of the posterior draw. Entry `j` of a
site, in column-major order, is `location + scale * random_normal(k, j - 1)`
with `k = random_fold(key, position)`. A draw is therefore a pure function
of its key, its position and its entry. A member's draws depend on its own
key alone, so another member's size does not move them, and positions can
be split into chunks or reordered.

```@example keyed
using ReactiveKernelsPPL, ReactiveKernels, Distributions
model = @rkppl begin
    mu ~ Normal(0, 5)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
    @plate for i in 1:n
        yrep[i] ~ Normal(mu, sigma)
    end
    ahead ~ Normal(mu, sigma)
end
fit = model(; n = 2) | (; y = [0.3, 1.1, 0.8])
q = prepare_generated(fit, (:yrep, :ahead); keyed = true)
keyed_sites(q)
```

```@example keyed
built = build_kernel(fit)
u = unconstrain(built.layout, (; mu = 0.5, sigma = 0.4))
keys = (; yrep = [101, 102], ahead = 7)
draw = q(u, keys, 3)
@assert draw.ahead == 0.5 + 0.4 * random_normal(random_fold(7, 3), 0)
@assert q(hcat(u, u), keys, [3, 4]).ahead[1] == draw.ahead
draw
```

`q(U, keys, positions)` takes one column of `U` and one entry of
`positions` per draw and gives every value an extra trailing axis.

`cpp_source(q; name)` and `cpp_entry(q; name)` give the C++ entry.
It takes `unconstrained`, the data and the values the data entry prepares,
as `cpp_source(built, bound)` does (see `entry_data(q)`). Then it takes the
keys in `keyed_sites` order, a vector with its length for a plate site,
and finally the position. Compile with `-ffp-contract=off` for the same digits
as native Julia (RK's random draws). A site with any law other than
`Normal` is refused when the query is prepared, naming the site and its
law. So is a site in a nested plate or a recurrence. A selection that
reads no such site still prepares.

## Scoring a forward draw

Pass `with_logdensity=true` when preparing the query. The same draw comes
back under `values`. Its `logdensity` sums each sampled choice's log mass
or log density on the scale of the model. The sum includes draws from
both the shared stream and any streams chosen by `member_rng`.

```@example forward
using ReactiveKernelsPPL, Random, Distributions
m = @rkppl begin
    flag ~ Bernoulli(0.25)
    offset ~ Uniform(0, 4)
    total = 2*flag + offset
end
q = prepare_generated(m(); with_logdensity=true)
r = q((;), Xoshiro(7))
@assert r.values == prepare_generated(m())((;), Xoshiro(7))
@assert r.logdensity ≈ log(r.values.flag ? 1/16 : 3/16)
r
```

Even `prepare_generated(m(), (:total,); with_logdensity=true)` draws and
scores both inputs. Computing `total` adds nothing. Its marginal density
would combine all the ways to get that total.

Supplying `flag` leaves only the offset's density. Supplying both inputs
gives zero. With `RetainedRows`, fresh columns contribute their density
conditional on the retained values. A weight on a fitted density leaves
the draw law unchanged. A custom law needs `sampling_logdensity(law, value)`
only when asked to score a draw.

## Keeping part of a correlated row

Suppose a fit has one pair of effects per level A, B and D. The design
uses A, B and C. The matrices have the same size, but copying the fitted
matrix would assign D's effects to C.

Use the physical row law on a design with the responses unconditioned.
Supply the fitted scales and correlation factor. Give each design row its
fitted row index or `missing` for a new level. Here we retain the first
effect for A and B and draw their second effects given the first.

```@example retained
using ReactiveKernelsPPL, Distributions, Random
effects = @rkppl begin
    tau[1:2] .~ Exponential.(1)
    L ~ LKJCholesky(2, 2.0)
    eachrow(b[1:n, 1:2]) .~ MvNormalCholesky(zeros(2), tau .* L)
    second = b[index, 2]
end
q = prepare_generated(effects(; n=3, index=[2, 3, 3]), (:b, :second))
bfit = [0.4 -0.5; -1.0 0.3; 1.2 0.8]
b = ReactiveKernelsPPL.RetainedRows(bfit, [1, 2, missing], [1])
draw = q((; tau=[1.0, 2.0], L=[1.0 0.0; 0.6 0.8], b), Xoshiro(311))
@assert draw.b[1:2, 1] == bfit[1:2, 1]
@assert draw.second == draw.b[[2, 3, 3], 2]
draw
```

Both reads of C use the same fresh joint row. Omit `b` to redraw every
level, including A and B. For a non-centred fit, query its computed `b`
at the fitted point with `prepare_query`. Apply the map to this physical
matrix where the design samples `b`. The fitted model's standardized
coordinates have different conditional laws.

For `MvTDistCholesky(nu, mu, F)`, pass `weights=wfit` to `RetainedRows`.
Each partially retained row uses its fitted variance multiplier from
`wfit` in fitted row order. Given that weight, the row is Gaussian with
mean `mu` and covariance `wfit[i] * F * F'`. A new row draws jointly from
the Student-t law with one fresh multiplier shared by all columns.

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
- A scale, length or branch can depend on the draw. If the draw fails,
  `prepare_generated` reports the quantity's name and Julia's error message.
- The JAX and C++ sources of a binding hold the fitted program. They draw no
  generated quantity. The C++ entry of a keyed query draws its `Normal`
  sites. A keyed query has no JAX module yet.
