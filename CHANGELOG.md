# Changelog

All notable changes to ReactiveKernelsPPL.jl are documented here, newest
first.

Every landing that adds or changes public API (an export, a macro, a keyword,
a method, or documented behaviour a dependant can rely on) bumps the patch
digit in `Project.toml` and adds its entry under a new heading at the top of
this file. An entry that breaks something a dependant relies on says
**Breaking:** and what to change. The minor digit is the breaking one in
[semantic versioning](https://semver.org/) before 1.0: 0.2.0 moved it.
A package or app that calls that API states the version as its floor, for
example `[compat] ReactiveKernelsPPL = "0.1.1"`. An environment that pins an
older ReactiveKernelsPPL commit is then refused when it resolves, with
`Unsatisfiable requirements detected for package ReactiveKernelsPPL`, instead
of failing or silently behaving differently at run time. Changes before 0.1.1
are recorded in the git history only.

## 0.2.199

- **Added:** `lower_rkppl(…; keep = (:b,))` holds sampled sites that no
  observation reads in the graph, so a query can compute from them at given
  draws. Each named site is a coordinate with its prior, together with the
  parameters it is drawn from. A whole-number site is integer state, passed
  beside the coordinates as `q(u, (; n = 2))`. Names are those `generated_sampled_sites` lists. `authored_roles`
  lists a kept site as `fitted`. Such a graph is only read: every
  sampler preparation refuses it, also those for Gibbs, slices and SMC.
  Without `keep` nothing changes.

## 0.2.198

- **Fixed:** `partition_smc` and `partition_gibbs` evaluate what an observation's
  law reads of the partition at the labels it is weighed for. With
  `y .~ Normal.(mu[z], sd[z])`, every cluster had the scale of cluster 1, without
  an error, so the evidence and the partitions were those of another model. This
  held for any read beside the index of a cluster array, in a broadcast or a
  `@plate`, and for conjugate and carried clusters. Data read by
  label (`sd[z]`, `N[z]`) and a `Normal` scale that reads `nclusters(z)` need no
  change to the call.
- **Added:** `proposal = :joint` in both samplers draws complete partitions from
  their prior and weighs each by all observations together. It samples laws whose
  value for an earlier observation a later label can change, such as
  `Normal.(mu[z] .- sum(mu), s)`.
- **Breaking:** the default `proposal = :sequential` refuses such a law, which it
  sampled wrongly, with an error that names the expression and the keyword. Pass
  `proposal = :joint`. The law of a cluster array that combines other clusters
  (`Normal(0, sum(tau))`) is refused too: clusters are drawn independently.
- **Fixed:** a partition law written with its module,
  `z ~ ReactiveKernelsPPL.ChineseRestaurantProcess(alpha, n)`, binds and samples
  as the bare name does.

## 0.2.197

- **Added:** Partitioned `jax_source(built, plan, observations; ...)` accepts
  `runtime_checks = :raise` (default), `:checkify`, or `:debug_check` (refusing
  `:nan` and unknown modes with `ArgumentError`), forwarding the mode to the
  exported model kernels and emitting `_rk_checked_unit` accordingly. Under
  `:checkify`, both kernel checks and partition label / local-coordinate-count
  checks travel as `jax.experimental.checkify` values with no host callbacks in
  the compiled program, including across ragged partition tails and
  point-conditioned events. Under `:debug_check`, both kinds of check use
  `checkify.debug_check` so the module runs on released JAX without host
  callbacks and surfaces checks only under `checkify.checkify`.

## 0.2.196

- **Fixed:** `prepare_generated(bound, names)` returns a value that a submodel
  call computes when `names` asks for it. With `shifted = x .+ offset` in the
  call `s ~ station(x)`, `(Symbol("s.shifted"),)` was accepted, as an entry of
  `authored_roles(bound).generated`, and its value was missing from the result
  without a message. It now stands in the call's record,
  `(s = (shifted = …,),)`, beside the sampled locals asked for. This holds for
  nested calls, calls in a `@plate` and the keyed form too. The binding of a
  nested call, `Symbol("s.w")`, selects what the binding of a call at model
  scope does: the record of its sampled locals, or the value it returns if it
  samples nothing. Without `names` the draw is unchanged. **Breaking:** two
  selections that lost a value without a message are refused. One asks for the
  returned value of a call that samples nothing and for a local of that call,
  `(:s, Symbol("s.shifted"))`: a result cannot hold both under `s`, so ask for
  them in two queries. The other names a call for which a draw holds nothing.

## 0.2.195

- **Added:** `prepare_predictive(built, plan, names)`,
  `predictive_targets(built, plan, names)`, `predictive_draws(fit, rng, names)`,
  `predictive_node(built, name)`, and `predictive_node(built, names)` select a
  subset of draw-capable responses (a `Symbol`, tuple, or vector of `Symbol`s)
  through per-response graph ports. One response without a sampling law (such as
  raw `LogDensity`, `weighted`, `interval_censored`, or `MixtureModel`) no
  longer blocks drawing other draw-capable responses in the same model, while
  whole-model `prepare_predictive(built, plan)` still refuses loudly if any
  observation lacks a sampling law. `predictive_laws`, `predictive_draws`, and
  `predictive_draws!` also accept a single-response cut value with a single
  target record or a tuple cut value from `predictive_node(built, names)`, and
  2-argument `predictive_targets(built, plan)` now consistently lists every
  draw-capable response.
- **Fixed:** Posterior-predictive draws (`prepare_predictive`,
  `predictive_targets`, `predictive_laws`, `predictive_draws`,
  `predictive_draws!`, and vectorized `predictive_node` cuts) now work for
  nested-plate responses of arbitrary nesting depth, including empty subjects,
  empty members, zero-length outer containers, and matrix leaves. Rebinding or
  matching a nested-plate prediction design that omits the response no longer
  hits a `StackOverflowError` during cell-broadcast validation.

## 0.2.194

- **Fixed:** A query from `prepare_generated` refuses an array parameter of the
  wrong size in a draw the caller supplies, `q(draw, rng)`. One value for four
  rows, `(; lam, c = [5])` with `yrep .~ Normal.(c .+ x, 1.0)`, broadcast over
  all of them, and `yrep .~ Normal.(c, 1.0)` returned as many entries as `c`
  had, both without an error. An integer array now throws the `ArgumentError`
  of the density queries, and any other the `ContractValidationError` of
  `unconstrain`. Only the arrays that the requested quantities read are
  checked. A design without the observation that sizes an array takes any
  length as before. **Breaking:** a longer array that the model reads by index,
  such as `a` of three groups with `a[1:J]`, `J = 2` and `a[g]`, gave the right
  values and is now refused. Pass the design's own groups, `a[1:2]`.
  `unconstrain` now states both sizes in every such error.

## 0.2.193

- **Fixed:** One entry of a data vector whose position the model computes can
  scale a term with dots: `a .* x[k[3]] .+ eta`, `a .* x[length(x) - 1] .+ eta`
  or `a .* exp.(x[k[3]]) .+ eta`. `bind_data` refused these with "term
  references missing column _rkppl_leaf_1", although `a * x[k[3]] .+ eta` and a
  product on its own line worked. Values and gradients are those of the Julia
  expression.

## 0.2.192

- **Fixed:** A product with the rows of a data matrix that each observation
  reads may stand on its own line. `r = M[g, :] * b` and
  `r = M[g, :] * b .+ eta` stopped with "derived column is scalar-valued",
  although the same product in the law worked. `M2[g, :] * b` with `M2` computed
  from data stopped everywhere, with "row-varying column g outside a reduction"
  or, when `M2` has another number of rows than the observations, with "does not
  broadcast". `g` selects rows as in Julia, so it may be a mask. The rows stay
  gathered in the program, also under a name that only products read
  (`G = M[g, :]`, then `G * b`): binding stores no matrix with one row per
  observation.
- **Fixed:** Such a product on its own line takes an expression as its
  coefficients, over a data matrix and a declared array: `r = z[g, :] * (s .* b)`
  stopped with "derived column is scalar-valued", or with "column length 2 ≠ the
  5 rows of y" when `s` is data with one value per column.

## 0.2.191

- **Fixed:** Part of a data matrix can be read at positions that data give.
  `sum(M[2:3, j])`, `sum(M[j:3, 1])`, `sum(M[2:size(M, 1), 2])`,
  `sum(M[2:3, [1, 2]])`, `sum(M[:, j])` and `sum(M[rows, 1])` stopped with
  "indexing changes length", although the same reads with literal positions
  worked. Every such read of a data array, or of a matrix computed from data, is
  now the value Julia reads, computed when the data are bound. That includes one
  column for the observations, `a .* M[:, j]`, when the model is lowered from
  the names of its data. Positions outside the array fail at binding with
  Julia's `BoundsError`. `M[g, :] * b` still gathers its rows in the program.

## 0.2.190

- **Fixed:** A query refuses an integer array of the wrong size on every call
  when an observation gives its size, such as `c[axes(y, 1)] .~ Poisson.(lam)`
  with `y .~ Normal.(c, 1.0)`. `q(u, (; c = [5]))` for four observations
  returned a number, because the one count broadcast over all four rows, and
  other lengths failed with a `DimensionMismatch`. Each now throws the
  `ArgumentError` the `@plate` form throws: ``integer parameter `(:c,)` requires
  an integer array of size (4,)``. This also holds for a `@plate` over such an
  array and in a JAX module. One program still serves every number of
  observations. A design without `y` checks the size when its other data give
  it, and otherwise takes any length as before. The JAX module of such a model
  no longer states `DIMENSION` and `PARAMETERS`, whose sizes were those of the
  data it was written from: use `m.dimension(prepared)` and
  `m.parameters(prepared)`.

## 0.2.189

- **Fixed:** A submodel that keeps an index in a local, `k = s` and then
  `hx[k]`, can be called in a `@plate` cell (`m[c] ~ sm(hx, start[c], b)`). It
  was refused with "cell gather indexes through `m.k`, which is not bound
  data", although the same statements worked when written in the cell. A cell
  can now read `hx[k[c]]` for any `k[c]` that the cell or an earlier `@plate`
  computes, as the Julia loop does.

## 0.2.188

- **Changed:** A generated kernel names each distribution together with its
  module, `ReactiveKernelsPPL.PPLGeneratedModels.beta(a, b).logpdf(y)`. Some
  places wrote the bare name. ReactiveKernels is about to follow Julia where a
  value of a kernel has the name of a kernel object: the name then means the
  value. A Beta regression with coefficients `beta` would have stopped with
  "objects of type Float64 are not callable". Values and gradients are
  unchanged.

## 0.2.187

- **Fixed:** A `@plate` cell that assigns one name twice, such as `k = 1` and
  later `k = 2`, is refused with both statements as the model writes them, and
  their lines. When the second value read only data, the message showed
  `k = var"_ppl_pv_##_rkppl_selected_local#…"`, a name that is nowhere in the
  model. A cell that assigns its loop variable is refused by its own statement
  too. `lower_rkppl` refuses both with a `SurfaceLoweringError`, as it does for
  a name defined twice at model level. Before, `build_kernel` refused them with
  an `ArgumentError`.
  **Breaking:** the cell is refused also where nothing reads the second value,
  as at model level. `(u, j) = f(x[i])` followed by `(v, j) = g(x[i])` evaluated
  before. Give the second value its own name, or write `_` for a value that the
  cell does not use.

## 0.2.186

- **Fixed:** `jax_source` exports models with a multivariate normal or Student-t
  prior on the slices of an array, such as
  `eachcol(B[1:3, 1:J]) .~ MvNormalCholesky(mu, F)`, with ReactiveKernels newer
  than `6aa63fa90` too. There the export was refused, because it follows the
  method Julia calls, which for `Float64` loops over single entries. The module
  keeps the form that handles all slices at once, as with the pinned
  ReactiveKernels. A package that moves to a newer ReactiveKernels and exports
  such models needs this version.

## 0.2.185

- **Fixed:** On Julia 1.13 the gradient of a model compiles again when its
  responses read columns of a matrix gathered by row, such as `P = X[g, :]`
  with `y1 .~ Normal.(P[:, 1], s)`, and no rule knows the shape of `X`. Enzyme
  stopped with `IllegalTypeAnalysisException`. The index `g` gives the rows of
  the result, as in Julia, so the location now reads its column in place
  instead of choosing between a view and a copy when the density runs.

## 0.2.184

- **Fixed:** `generated_sampled_sites` lists a series whose `@scan` step
  computes a local before it samples the entry, such as
  `gap = time[t] - time[t - 1]` and then `z[t] ~ Normal(phi^gap * z[t - 1], 1)`,
  as `z`, like the same step written on one line. `generated_dependents` accepts
  that name and `prepare_generated` reads a value supplied for it. This holds at
  model level, in a `@plate` cell (`z[p][t] ~ …`) and for a series a submodel
  returns. The list gave internal names instead, and a supplied `z` was ignored
  without a message: the query drew a new series. `prepare_prior` returns such a
  series when it is generated. A draw still holds the internal names, and
  supplying them still works. The coordinates of a fit keep their names.
  **Breaking:** for `z ~ sub(…)` outside a `@plate`, where `sub` returns such a
  series `y`, a draw's `z` is now the record of the call's sampled locals, as it
  is for the one-line step. It was the array. Read `draw.z.y`.
  `generated_dependents` refuses the internal name of such a series: pass the
  name `generated_sampled_sites` lists.

## 0.2.183

- **Fixed:** `unconstrain` packs a prior or generated draw of a submodel call
  `z ~ sub(…)` whose `@scan` step computes a local or draws its own noise
  (`e ~ …; y[t] = rate * y[t - 1] + e`). It stopped with "missing scan state
  _ppl_scan_z_z.y". The names in a draw and in the result of `constrain` stay
  as they are.
- **Fixed:** `prepare_generated` reads the values of such a `z` from the result
  of `constrain`. It ignored them without a message and drew a new `z`.

## 0.2.182

- **Fixed:** An index may be one number that a call computes. With
  `pick(i) = i - 1` in the model's module, `Normal.(k[pick(4)] .+ k, s)` for a
  computed vector `k`, the entry under a name (`r = k[pick(4)]`) and
  `i = pick(n); k[i]` read one entry, as in Julia. They stopped with
  `array_info requires rank ≥ 1`. The same holds for an entry `c[pick(4)]` of
  a declared array whose axis is declared by position (`c[1:4]`).
- **Fixed:** An index may be computed from `end` or `begin`: `k[pick(end)]`,
  `k[min(end, 3)]`, `k[[1, end]]` and `m[pick(end), 1]` read what Julia reads,
  for a computed value, a declared array or data. They were refused with
  messages about a coefficient vector or an unknown function. The value may be
  written inline (`(a .* x)[pick(end)]`); one computed from data alone needs a
  name first, and the message says so.

## 0.2.181

- **Fixed:** `marginalize` integrates out a series `x[g][t] ~ …` of a `@plate`
  cell again, also one of a submodel that the cell calls (`y[g] ~ sm(…)`, named
  `y.x`). Since 0.2.167 binding refused it with "its `@scan` is not a statement
  of a `@plate` cell".

## 0.2.180

- **Fixed:** `prepare_generated` draws an omitted response that a `@plate`
  cell states as one entry, `z[i][k] ~ D(…)` or `z[i][k] .~ D.(…)`, as that
  entry: each cell holds `[draw]`, one number for a scalar law or one draw per
  margin for a vector of laws, as when the entry is observed. The index was
  read as the length of the cell's array. A vector of laws stopped with
  `broadcast law does not fit declared shape (1,)`, an undotted scalar law
  with `generated event has size ()`, and `z[i][3] .~ Normal.(m, 1)` drew
  three values. The model reads the entry at its own index, in the cell and
  outside it: after `z[i][3] ~ …`, `z[2][3]` is the entry of cell 2, and
  another index raises a `BoundsError`. A range, `z[i][1:K] .~ …`, still
  declares `K` entries.

## 0.2.179

- **Faster:** A query with runtime `inputs`
  (`prepare_query(built, plan, want; inputs = (:x,))`) compiles the data-only
  `@plate` columns it computes from them. It evaluated their expressions row by
  row on every call: at 2,000 rows a column took about 20 ms, and now takes
  0.02 to 0.5 ms. Preparing the query takes longer: about 3 s for the first one
  with such a column in a Julia process, and up to 0.1 s for each column after
  that. Values, element types and errors are the same. A cell with an anonymous
  function (`sum(v -> v * x[i], w)`) or a dotted call with keywords
  (`round.(v .* x[i]; digits = 1)`) is evaluated as before.

## 0.2.178

- **Fixed:** A latent `@plate` over a value that is not data, such as
  another latent plate, a declared array or a computed vector
  (`@plate for j in eachindex(z)`), reads its size from the data that shape
  this value. The generated program held the number before, so each data
  length had a program of its own. Densities do not change.
- **Fixed:** Without the observation `y`, the prior of a model with a latent
  `@plate for i in eachindex(y)` is refused, naming `y`, when no other data give
  `y` its length. It was served for one cell, whatever number the fit had.
  Two observations of one loop, `y1[i]` and `y2[i]` over `eachindex(y1)`, give
  each other this length, in either order; without both it is not known.
- **Changed:** The code that reads a model, binds it and writes its program is
  compiled without optimization. A new Julia process reaches the first gradient
  of a small hidden Markov model with 10% fewer instructions. Finished programs
  are compiled as before.

## 0.2.177

- **Fixed:** A generated quantity can read the latent series `x[p]` of a
  `@scan` that writes `x[p][t] ~ …` beside an observed `y[p][t] ~ …` in a
  `@plate` cell. Binding refused the model with "reads `x`, which neither the
  model, its inputs nor module `Main` defines". `authored_roles` lists `x` as
  fitted.
- **Fixed:** `generated_sampled_sites` lists a series `z[p][t] ~ …` per
  `@plate` cell as `z`, and `prepare_generated` reads a value supplied for it.
  The list left it out, and a supplied value was ignored: the query drew a new
  series.
- **Fixed:** `generated_sampled_sites` also lists the sampled values of a
  recurrence that no authored name holds, such as the noise `e` of
  `h[t] = phi * h[t - 1] + e`, under the names a draw returns them. Code that
  reused only the listed sites silently drew that recurrence again.
  `generated_dependents` accepts these names. `prepare_prior` returns `z` as
  well.

## 0.2.176

- **Fixed:** A response argument may call a function on a read at `end` or
  `begin`: `Normal.(shift.(k, k[end]), s)`, `shift.(x; by = x[end]) .* a` and
  `max.(k, c[begin])` give the density of the same call on a named read
  (`r = k[end]`). They stopped with "calls `shift.`, which is neither a
  built-in value function nor defined in the model module", although the
  function was defined there.
- **Fixed:** In a response argument such as `flag ? f(x) : x[end]`, where one
  arm calls a function and `end` or `begin` occurs in the branch, `f` ran also
  when its arm was not selected, and an error it threw stopped `bind_data`.

## 0.2.175

- **Fixed:** One entry of a column's negation lowers. `q = (-).(r)` or
  `q = .-r` followed by `y .~ Normal.(q[2], 1)` was refused with `r is a
  derived column`, while `q = -1.0 .* r` lowered. It happened when `r` is a
  `@plate` output whose cells are vectors over one column
  (`r[i] = [a * x[i], b * x[i]]`), and for a column `r = a .* x` when the law
  also has a term per observation (`Normal.(q[2], exp.(x))`). The same holds
  for `(+).(r)` and for the entry written inline, `(-).(r)[2]`.

## 0.2.174

- **Added:** A read by position of a value that the model computes lowers
  inside a dotted expression. With `k = a .* eta` and a `@plate` output `num`,
  `Normal.(k[2] .* a .+ eta, 1)`, `k[g] .* k`, `exp(k[2]) .* b .* eta` and
  `num[[1, 3]] .* w` give the density of the same read under a name of its own
  (`r = k[2]`). They were refused with `composition node :(k[2]) is not
  admitted`.
- **Fixed:** `m[end] .* eta` over a computed vector `m`, also with `begin` or
  `end - 1`, stopped in `bind_data` with `derived column references unknown
  name end`.

## 0.2.173

- **Added:** A dotted call takes keywords wherever a dotted call lowers:
  `loc = weighted_total.(pred; weight = b)`, `f.(x, by = 0.5)`, the shorthand
  `f.(x; by)` and `round.(x; digits = 1)`. As in Julia, only the positional
  arguments are paired entry by entry; a keyword's value goes whole to every
  call, so a column passed as a keyword may have any length and gives the
  result no rows. These calls stopped with "unsupported expression head
  parameters in a vector expression".

## 0.2.172

- **Fixed:** `prepare_generated` and `prepare_prior` draw from a `@scan` that
  carries a latent array beside an observed one, such as a state-space model
  with states `x` and measurements `y`. A generated quantity that read `x`
  stopped with a `BoundsError` when `x` was seeded first and with a
  `SurfaceLoweringError` when `y` was.

## 0.2.171

- **Fixed:** When a series in a `@plate` cell is omitted and no likelihood
  reads it, `authored_roles` lists it as generated even when its `@scan`
  uses `.~`. `prepare_generated` draws each entry in order, one number for
  a scalar law or one draw per margin for a vector of laws.

## 0.2.170

- **Breaking:** `authored_roles(fit).observed` lists a response that a
  submodel call observes by the name the caller conditions on, which is also
  its name in the `:pointwise` query. For `z ~ ar1(mu, sigma, phi)` with `z`
  supplied, it lists `z`. Before, it listed `z.y` when `ar1` returns its local
  `y`. Code that looks for the dotted name in `observed` must look for `z`.
  The other roles keep their dotted names, so an omitted `z` is still
  generated as `z.y`.

## 0.2.169

- **Added:** `prepare_predictive` draws an observed recurrence: `z[t] ~ …` in
  a `@scan`, or `z[p][t] ~ …` in a `@plate` cell. It used to refuse the whole
  model. Each draw is a new series with the length the loop states, and each
  entry is drawn given the entries drawn before it, not given the observed
  ones. A latent array of the same `@scan` keeps its value at the parameters.
  `predictive_draws!` and `predictive_draws(fit, rng)` draw them too.
  `predictive_laws` refuses a recurrence by name, because an entry's law
  depends on the draw.

## 0.2.168

- **Fixed:** `cpp_source` and `cpp_entry` translate a probability that a model
  reads as a value, such as `p = normcdf.(eta)` or `p = logistic.(eta)` with
  `z .~ Normal.(p, s)`. They stopped with "call to `_ppl_normcdf` … has no C++
  translation or captured source yet", or the same for `_ppl_logistic`.

## 0.2.167

- **Fixed:** Calling a name that the model defines as a value is refused, as
  Julia raises a `MethodError` for it. With `exp = 2a`, a later `exp(0.5)`
  silently called Julia's `exp`. In a `@plate` or `@scan`, `twice(0.5)` after
  `twice = a * x[i]` silently called the module's `twice`. To call the
  function, give the value another name.
- **Fixed:** `condition(plan; y = …)` and `plan | (; y)` accept a bound plan
  whose response has a loop over its own indices (`@plate for i in
  eachindex(y)`, `y[:] .~ …`, `y .~ row.(…)` with a submodel `row`) or whose
  latent has one entry per such index. They stopped with "internal input …
  drop it from bind_data" for an input the caller never supplied.
- **Fixed:** A recurrence per `@plate` cell, `z[p][t] ~ …` in a `@scan` or
  `z[p] ~ ar1(mu)` with a submodel, is generated when no likelihood reads `z`,
  as at model level. It was sampled with the parameters, so the model had a
  coordinate for every entry. If its number of steps was the length of a value
  that reads a parameter, `2:length(mu)` with `mu = a .+ x[p]`, the model did
  not bind.

## 0.2.166

- **Fixed:** A model with a nested `@plate` whose inner cell reads an inverse
  link by a name or an index, such as `y[i][j] ~ Bernoulli(p[groups[i][j]])`
  with `p = logistic.(eta)`, lowers again. In 0.2.165 it stopped with a
  `MethodError` for `_cell_alias_link`.

## 0.2.165

- **Fixed:** With `const f = StatsFuns.normcdf`, `p = f.(eta)` and
  `q = p[rows]`, `y .~ Bernoulli.(q)` now scores the gathered predictors
  on the probit scale, even when a probability rounds to one. The same
  holds for a complementary log-log link under an alias of
  `LogExpFunctions.cexpexp`. Other uses of `p` and `q` still read
  probabilities in Julia and JAX.

## 0.2.164

- **Added:** Dirichlet process mixtures with no maximum number of clusters.
  `z ~ ChineseRestaurantProcess(alpha, n)` is a random partition of `1:n` with concentration
  `alpha`, and `nclusters(z)` the number of its clusters: `mu[1:nclusters(z)] .~ Normal(0, s0)`
  and `y .~ Normal.(mu[z], s)`.
- With the partition observed, `model(; inputs...) | (; y, z)` is an ordinary model of `alpha`
  and the cluster parameters. The number of clusters is a runtime size, so another partition
  reuses the build. Lowering refuses an unobserved partition, because the arrays it sizes have
  no fixed length.
- `partition_smc(rng, model(; inputs...), (; y))` and `partition_gibbs` sample the partition
  too. The first is sequential Monte Carlo over the observations and also estimates the log
  evidence, the second is Particle Gibbs. Both need SequentialMonteCarlo, WarmupHMC,
  LogDensityProblems, Random and Distributions loaded.
- They integrate these cluster parameters out exactly: Normal means at a known scale,
  Normal and inverse-gamma means and variances, Beta with Bernoulli or Binomial, Gamma with
  Poisson, and Dirichlet with Categorical. The particles carry any other cluster parameter, and
  NUTS moves it together with the shared parameters.
- The new example page "Dirichlet process mixture without truncation" compares the two
  samplers on the data of the stick-breaking example.

- Needs ReactiveKernels 0.2.386, ReactiveKernelsDistributionKernels 0.1.54 and, for C++,
  ReactiveKernelsCpp 0.1.7. **Export JAX modules again:** since ReactiveKernels 0.2.299 a module
  of several functions could skip a runtime check and return a number for an input that the check
  refuses. Versions 0.2.349 to 0.2.370 repair further wrong results of `jax_source` and of its
  `prepare_data`; the changelog of ReactiveKernels lists the programs that were affected.
- **Fixed, wrong results in Julia too:** a sum over a plate moved whole numbers out of their
  cells, where they can wrap around or round (ReactiveKernels 0.2.374). The sum of
  `1e-3 * (t - t0)` over times in nanoseconds since 1970 was 0.
- An exported JAX module refuses a parameter point that is too short with the message about its
  length. It stopped with "BoundsError: range exceeds array bounds".
- A model that observes one vector or the rows of a matrix under a multivariate normal law exports
  to C++, with its gradient: `y ~ MvNormal(mu, S)`, `eachrow(Y) .~ MvNormal(mu, S)`,
  `eachrow(Y) .~ MvNormal.(eachrow(M), Ref(S))`, and the same with `MvNormalCholesky`.
  `cpp_source` stopped at the factorization of the matrix or at `eachrow`. A matrix without a
  factor returns status 11, and an asymmetric covariance or a factor with an entry above its
  diagonal status 1. With a mean per row, the data entry factors a matrix that is data, once per
  data set. A matrix per row has no translation yet.
- `flatppl_source` and `flatppl_model` write these laws too, with FlatPPL's `MvNormal`. The
  program checks the matrix as Julia does, because FlatPPL accepts an asymmetric covariance and a
  factor with a negative diagonal or an entry above it. Where Julia refuses the matrix, the density
  is `-inf`.
- On Julia 1.13, differentiating a model that gathers rows of a reshaped view can fail
  with `IllegalTypeAnalysisException`. The test environment uses Enzyme and EnzymeCore
  from the same revision with the `partial_argument_copies` repair. This pin applies
  only to the tests.

## 0.2.163

- **Fixed:** the FlatPPL writers accept a `@plate` cell that names the length of
  one of its arrays, `n = length(days)`, and reads the name as the end of a
  range: `for k in 2:n` in a `@scan`, or `days[1:n - 1]`. They stopped with "a
  range whose ends are values of each cell", although `2:length(days)` was
  written. The same holds for integer arithmetic on a length, for a named range
  such as `later = 2:length(days)`, and for a length that `fill` or `zeros`
  takes. A form that the writers refuse when it is spelled out, such as
  `ones(length(days))`, is still refused.

## 0.2.162

- **Added** `program_matches(built, plan)` compares a binding with the
  program recorded by `build_kernel` before you choose a query. It returns
  `false` for a different program and propagates errors that prevent comparison.
  A prediction design can match even when it omits the response.

## 0.2.161

- **Fixed:** with `P = exp.(A)` over a vector `A` of square matrices, a likelihood that reads the
  entries of one matrix by a name, `q = P[2]` and `y .~ Poisson.(q[pick])`, had a wrong density
  since 0.2.151. It used the exponentials of the entries of `A[2]`, not the entries of the
  matrix exponential.
- A likelihood reads the predictor in three more ways of writing a probability or rate, where it
  read the rounded value, so that an observation against a predictor of 40 had log density `-Inf`:
  a value that a `@plate` fills and another statement reads (`p[i] = logistic(eta[i])`, then
  `y[i] ~ Bernoulli(p[rows[i]])` or `y .~ Bernoulli.(p[rows])`), a name of the outer cell of nested
  plates (`q = p[groups[i]]`, then `y[i][j] ~ Bernoulli(q[j])`), and an index of an index
  (`p[rows][again]`). The link's argument becomes a value of the model, `logit_p` for `p`.
- Binding refuses an index outside `1:n` also where the model reads the link of a value that a
  `@plate` over `1:n` fills, such as `rate = exp.(eta .+ 1)`. It stopped at the first evaluation.
- A dotted law in a cell that observes one 0 or 1 as an integer, `y[i] .~ Bernoulli.(p[i])`, is
  the law without the dots. It stopped with "no method matching (Array{Bool})(::Bool)".

## 0.2.160

- **Fixed:** `ReactiveKernels.flatppl_source` now writes the packed sampler
  density for stopping-ratio ordinal observations with shared cutpoints
  and for `LKJCholesky` factors whose shape is supplied as data.

## 0.2.159

- **Fixed:** changing the number of ordinal cutpoints, the dimension of an
  `LKJCholesky` factor or the length of a mixed-support recurrence no longer
  repeats their formulas or sets in the generative FlatPPL model. The sampler
  density also uses the packed factor scan. Mixed supports require a compiler
  that checks membership in positional products of vector sets.

## 0.2.158

- **Fixed:** with `bindings = (; scale = sort!)`, lowering now rejects
  `scale(x)` before binding or drawing can change the caller's array.
  Use `scale(copy(x))` to sort a private copy.

## 0.2.157

- **Fixed:** a model that supplies `helper!` through `bindings` now rejects
  `map(helper!, eachcol(X))` before the function can change the caller's
  matrix. To change only a copy, use `map(helper!, eachcol(copy(X)))`.

## 0.2.156

- `flatppl_source` writes the packed density of a mixture whose weights are one
  computed vector for all rows, such as `Ref([1 - w, w])`. It stopped at the
  check of the weights. The check accepts the same weights as before.
- `flatppl_source` and `flatppl_model` write a model that observes a recurrence in
  each cell of a `@plate`, such as an AR(1) series per group, if all groups have
  the same number of observations. They stopped with "a range whose ends are
  values of each cell".
- `flatppl_model` writes a model with a recurrence that draws nothing itself, such
  as a state computed from separate innovations `z`. It stopped with
  `KeyError: kernel has no port :_ppl_scan_z_state`.
- `flatppl_source` and `flatppl_model` write a dotted parameter that is one number
  per index of a `@plate`, such as `z[i] .~ Normal.(loc[i], 1)` with a number
  `loc[i]`. They stopped at `axes`.
- `flatppl_model` writes a response whose law it cannot state with the given
  arguments as the response's own density, as it does for a response without a
  law. An empty group now uses the density term even with shared parameters,
  so the padding zero in its data never enters the draw as an observation.
- The text of a FlatPPL model no longer holds generated names with a random
  number, such as `d4___plate_argument_488370082998000013`. They made it differ
  between two sessions and between data sets of different size. The names in
  `data.json` and the keys in the `inputs` of `map.json` change with them.
- Both programs now accept counts in groups of different lengths, including
  empty groups. An empty list of positions, such as `g[c]` in `z[c][g[c]]`,
  is still refused.
- The [FlatPPL guide](docs/src/flatppl-programs.md) shows how to export a model
  and evaluate its log density and gradient from Python.

## 0.2.155

- **Breaking:** lowering refuses a statement of a model that writes into an array it did not
  make, such as `dx = double!(x)`. Binding ran that call on the caller's own `x`, although
  `bind_data` promises to leave the data as they are, and a generated quantity ran it on a
  draw the caller supplied. Write into a copy: `dx = double!(copy(x))`. The rule is the one
  `@kernel` has since ReactiveKernels 0.2.305. It finds a function by its name `f!`, so it
  misses one that writes into an argument without the `!`.
- The docstrings of `bind_data`, `prepare_query` and `prepare_generated` say which arrays are
  shared, not copied: a bound array, which must stay unchanged while the binding is used; a
  query's result, which can be a view of the point `u`; and a supplied draw, which
  `prepare_generated` returns as it is.

## 0.2.154

- **Fixed:** `Bernoulli.(normcdf.(eta))` and `Binomial.(n, normcdf.(eta))` keep a finite log
  density and gradient at extreme predictors. An observed 0 at a predictor of 9 had log density
  `-Inf`, and it is -43.63. Export JAX modules and C++ sources again to get this.
- Needs ReactiveKernels 0.2.340 and ReactiveKernelsDistributionKernels 0.1.51.
  **Breaking** there: since 0.2.305 `@kernel` refuses a statement that writes into an array it
  did not make. Make the array and write into it in one statement. Since 0.2.316 `jax_source`
  refuses the reading of an array after a store that it cannot give to that name. Since 0.2.330
  `g(p = 2a) = …` in a kernel has an optional positional argument, as in Julia: call `g(b)`, not
  `g(p = b)`, or declare a keyword, `g(; p = 2a) = …`.
- Generate JAX modules and portable C++ sources again: ReactiveKernels 0.2.315 to 0.2.339
  repair wrong results of both. Its changelog lists the programs that were affected.
- `prepare_cell_query` with bound data no longer repeats, at every evaluation, a cell's work
  that reads data alone. Preparation computes it once for all cells, so it does more work.
- `flatppl_model` writes a model with a `Gumbel` response. It was refused.

## 0.2.153

- `cpp_source` and `cpp_entry` write the C++ of a model whose observations are written as a
  `@plate` that reads a number, such as `y[i] ~ Normal(mu, 1)` or `y[i] ~ Normal(m[i], s)`.
  The call stopped with "call to `_ppl_range_values` … has no C++ translation or captured
  source yet". The dotted form `y .~ Normal.(mu, 1)` was not affected.

## 0.2.152

- `jax_source(built, plan; runtime_checks = :debug_check)` writes a module that runs on a
  released JAX. The call stopped with an `ArgumentError` for every model. In the other modes a
  model that can fail numerically needs our JAX fork, for example one with an ODE solve or with
  `k .~ BetaBinomial.(n, a, b)` and sampled `a` and `b`. The cost of this mode: a failed check
  goes unnoticed unless the caller runs the function through JAX's `checkify`. The value of a
  density is then what the arithmetic gives: NaN, infinite or a finite wrong number.

## 0.2.151

- A likelihood reads the predictor also where the model names or indexes the probability or
  rate on the way: `p = logistic.(eta)`, then `q = p[rows]` and `y .~ Bernoulli.(q)`, or a
  `@plate` cell `y[i] ~ Bernoulli(p[i])`, `Bernoulli(p[rows[i]])` or `Bernoulli(q[i])`, also
  in nested plates (`y[i][j] ~ Bernoulli(p[i])`). These forms read the rounded probability, so
  an observed 0 at a predictor of 40 had the log density `-Inf` in place of about -40. The same
  holds for the links `exp`, `cexpexp` and `normcdf`, and for each law whose mean, rate or
  probability can be given through its link, such as `Binomial` and `Poisson`. A name for such
  a gather stays a value of the model. Its argument becomes one too: `logit_q` for `q`.
- A model reads the values of a definition with `cexpexp` or `normcdf`, `p = cexpexp.(eta)`
  and `q = p[rows]`. The generated code called these functions by a name that it does not
  define.
- An inner cell of nested plates takes a link written in its law,
  `y[i][j] ~ Bernoulli(logistic(eta[i]))`. It stopped with "takes a number".
- A model with nested plates keeps its nested observations when a definition is split into its
  link and the link's argument.

## 0.2.150

- **Breaking:** `flatppl_source`, `flatppl_model` and `write_flatppl` need their back end
  loaded: `using ReactiveKernelsFlatPPL` before the first call. Without it the call stops and
  names the package to add. It is in the ReactiveKernels.jl repository, under `packages/`.
  The calls themselves, their arguments and the programs they return are unchanged.
- A package that gives its own type a FlatPPL form adds a method to
  `ReactiveKernelsFlatPPL.translate_input`. The older name `ReactiveKernels._flatppl_input`
  still works with this version.
- `flatppl_model` writes a model with a law that FlatPPL does not have, such as a `Chi` prior
  or an `InverseGaussian` response: the site takes its own density term. It stopped with
  "no FlatPPL law for this distribution kernel". `Gumbel` and `VonMises` responses are still
  refused, with the statement that ReactiveKernels does not translate yet.
- `entry_data`, `entry_kernel` and `partition_kernels` need no back end. What the data entry
  prepares follows from the model's Julia code (`ReactiveKernels.data_split`), where it
  followed from the C++ translation, so its list of prepared values can differ from the one
  of an earlier version. Generate C++ headers, sources and bindings again together.
- `tune_smc` with `pilot = :continuous` keeps to the `max_tree_depth` of its options. The
  pilot used trees of up to depth 10 and tuned the step size with them.

## 0.2.149

- `ReactiveKernelsPPL.model_text(model)` returns the program of an `RKPPLModel` or
  `RKPPLSubmodel` as text: the statements as written, each docstring above its statement,
  and a submodel under its signature. After `merge` it has the replaced statements. The name
  is public and not exported.
- Displaying a model or a submodel prints that text, and below it, as comments, the names of
  its fixed values and observations and the changes made inside submodels. It printed every
  internal field.
- `initialize_gibbs` keeps to `max_tree_depth` during warm-up too. Warm-up used trees of up to
  depth 10, whatever limit was given, and tuned the step size with them.

## 0.2.148

- **Breaking:** `jax_source`, `cpp_source`, `cpp_header`, `cpp_entry` and the C++ bindings of
  a built model need their back end loaded: `using ReactiveKernelsJAX` or
  `using ReactiveKernelsCpp` before the first call. Without it the call stops and names
  the package to add. Both packages are in the ReactiveKernels.jl repository, under
  `packages/`. The calls themselves, their arguments and the code they return are unchanged.
  A change to this package's own JAX or C++ translation rebuilds only that extension.
- **Breaking:** `model(; data...) | (; name = value)` refuses a name that the program never
  mentions. A misspelt response was ignored and left unobserved. Correct the name.
- **Breaking:** `StructuralPlan` takes its 7 arguments or all of its fields, `LikelihoodSpec`
  8 arguments, 10 with keywords, or all of its fields, and `SubmodelScope` all of its fields.
  The positional forms in between, kept for older callers, are gone.
- The kernels of `partition_kernels` translate to C++ and JAX: one unit's density with its
  gradient, the shared density and the named values. A label that names no unit is
  refused there too. The guide "One unit's density as a kernel" shows how.
- Needs ReactiveKernels 0.2.304. Versions before 0.2.301 can give wrong values in
  `prepare_nonallocating` for one form of `scan` in a kernel that a model calls, and in
  JAX code for a loop that assigns its own variable. JAX modules of some models stop with
  an error. Its changelog describes the repairs under 0.2.289, 0.2.296, 0.2.298 and 0.2.301.
- `to_wren` and `wren_source` refuse a bound plan that sums a parameter or a chain out, as
  they refuse such a model. The Wren model had the parameter back.
- `prepare_filter` refuses a scan that reads an input at another time than the current one,
  such as `x[t] - x[1]`. The filter holds the current value only and read that instead.
- `prepare_joined_windows` returns the right gradient through a boundary input that has only
  an upper bound. Its sign was wrong.
- `coordinate_names` leaves out integer parameters, which have no coordinates. Every name
  after one was shifted.
- The structure read-out of a JAX module counts the elements of a simplex, one more than its
  coordinates, and those of a latent with its own `ParameterGeometry`, and no longer reports a matrix as a parameter's weight when another parameter
  scales it.
- A keyed draw of a dotted `Normal` without declared axes has the broadcast shape of its
  arguments, matrices included.
- A definition that binds several names, `(a, b) = f(x)`, is kept when an integer is updated
  by `prepare_gibbs` or summed out by `marginalize`.
- A parameter on the unit interval, such as a `Beta` one, can be a cell of a chart or of
  adaptive centering.
- An observed definition may use every function that other definitions may, such as `logistic`.

## 0.2.147

- A covariance or Cholesky factor that is data and that every observed row
  shares is factored once, when the data are bound, also where the mean is
  computed from parameters: `eachrow(Y) .~ MvNormalCholesky.(eachrow(M), Ref(L))`,
  the same with `MvNormal` or a one-element list `[S]`, and
  `eachrow(Y) .~ MvNormal(mu, S)` or `y ~ MvNormal(mu, S)`. Every evaluation
  inverted it again (96 or 192 bytes per log density and 96 to 448 per gradient
  at two outcomes, whatever the number of rows) and now allocates nothing for
  it. On Julia 1.13, Enzyme can still copy a data vector that the mean reads
  once per gradient, a separate defect.
  Values and gradients are unchanged. A matrix that has no factor is refused as
  before, by the evaluation: a sampler target is `-Inf` there and other queries
  throw, after a mean of the wrong length is reported.

## 0.2.146

- `KernelBuildCache` replays a model that takes a function from
  `ReactiveKernels.compile_helper`, or a named tuple, through `RKPPLModel`'s
  `bindings`. The type of such a value holds names, flags and a hash of the
  function's source, which the cache refused to store, so every build of the
  model expanded its program again. Builds share the instructions when the
  values have the same types, as functions built from the same source do.

## 0.2.145

- A model that takes functions or child kernels through
  `RKPPLModel(…; bindings)` and omits a response observed in cells
  (`y[i] .~ Normal.(loc, spread(loc, s))`) now binds that response with one
  array per index, as the same model does with those names in its module. The
  binding could not see through a callee supplied in `bindings`, so it took
  one value per index, and predictive draws were refused with "the binding
  could not prove the cells' rank" unless `response_cell_ranks` declared it.
- Such a binding no longer hashes the whole graph of each child kernel for
  every recipe that calls it. In a test model with two child kernels,
  `bind_data` took 172 ms and now takes 17 ms, about the 16 ms it takes with
  the names in the module.
- A nested `@plate` over data alone may call a function or kernel from
  `bindings`. It failed with "objects of type `_CapturedRef` are not callable".
  Over no cells, a data-only plate that calls one keeps its element type
  (`Vector{Float64}`, not `Vector{Any}`).

## 0.2.144

- **Breaking:** a FlatPPL program is two files, so that one model serves data of
  any size. `flatppl_source` and `flatppl_model` return `(; code, main, data,
  meta)`: `code` is the model, `model.flatppl`, which declares each array size
  as an input, and `main` is `main.flatppl`, which loads the model with this data
  set's sizes. `write_flatppl` writes both and lists them in `SHA256SUMS`. Load
  `main.flatppl` as before. A caller that writes `code` to `main.flatppl` itself
  must write both files. The format in `map.json` is `RKPPL-FlatPPL-2`. Two
  forms still have text for one size: an `LKJCholesky` factor, and in
  `flatppl_model` a recurrence whose elements have different supports.
- `flatppl_model` no longer returns `meta.externals`: `main.flatppl` passes a
  truncation bound given as data to the model, and nothing is left to set before
  compiling.
- `flatppl_source` and `flatppl_model` write a model whose data-only helper
  returns a named tuple, an immutable struct, or a tuple or vector of structs,
  as in `d = design(x, index, n)` and `mu = location(a, b, d)`. They tried to
  translate the helper itself and stopped. The value is now a record in
  `data.json`, and its scalar integers are sizes. A package's own type works
  once it has a method of `ReactiveKernels._flatppl_input`. A part without a
  FlatPPL form, such as a string, is refused only where the program reads it.
- `y .~ CategoricalLogit.(eachrow(E))` (or `eachcol`) is written as a FlatPPL
  program for any number of classes. It was refused as `a for loop`. A class
  beyond the logits is refused while writing, since its density is zero
  everywhere.
- A location computed by an undotted call, `mu = f(a, x)`, translates to
  FlatPPL. It stopped at `_observation_rows` or at `axes`.
- Needs ReactiveKernels 0.2.277. Its breaking changes since 0.2.257 are listed
  in its changelog under 0.2.261, 0.2.270, 0.2.274 and 0.2.276.

## 0.2.143

- `KernelBuildCache` reuses its instructions for a child kernel supplied through
  `RKPPLModel`'s `bindings` that the model calls inside a plate or a larger
  expression, such as `mu = 2 * child(a)`. Since 0.2.94 only an assignment like
  `v = child(a)` did, and one other call of such a child made every build of the
  model construct its whole graph again. Each build still uses the current
  child, and `spec` has the same named ports as before.
- With such a child in a lazy branch, or one that returns several results, each
  build expands the program again but reuses the assembly instructions.

## 0.2.142

- A location that adds a number the model computes (`s = exp(b)`) to a value
  with one entry per observation, such as `w .+ s`, `exp.(w) .+ s` or
  `X * beta .+ s`, no longer allocates on a warmed gradient. The number was
  first filled into a vector over the observations, twice per gradient
  (16256 bytes at 1000 observations). Log densities and gradients agree with
  0.2.141 to rounding. Models with several observed tables of different
  lengths had this allocation since 0.2.127, models with one table before that.
- The `:observations` query of such a location, written inside the response
  (`q .~ Normal.(X * beta .+ s, 0.5)`), works on a new design without `q`. It
  was refused because the filled vector took its length from `q`.

## 0.2.141

- **Changed default:** the precompile workloads no longer run unless the
  environment asks for them. On one CPU they added about eight minutes to
  every build of the package's images (524 s against 55 s), and saved a fresh
  process about two and a half minutes, most of it on its first model (184 s
  against 48 to 56 s). The images are rebuilt whenever ReactiveKernelsPPL or
  one of its dependencies changes, so the workloads pay only where at least
  three processes start per build. Such an environment, for example a
  benchmark with pinned packages or a test suite whose images are cached
  between runs, switches them on and gets the earlier behaviour:

  ```toml
  # LocalPreferences.toml beside the environment's Project.toml;
  # or [preferences.ReactiveKernelsPPL] in that Project.toml
  [ReactiveKernelsPPL]
  precompile_workload = true
  ```

  The environment has to list ReactiveKernelsPPL under `[deps]` or `[extras]`
  for Julia to read the preference. Results and warm speed do not depend on
  it.
- The preference now governs every workload of the package. `false` used to
  stop only the workload in the package's own image, while the Distributions,
  Enzyme and WarmupHMC extension images still ran the construction workload
  and the Enzyme preparation extension its own.

## 0.2.140

- FlatPPL can compile the packed density (`flatppl_source`) of a model that
  reads a scalar integer, such as the number of groups `J` in `z[1:J]`. It
  stopped at `zeros requires a static size`. The integer is now a number in
  the program text and no field of `data.json`. An observed integer stays in
  `data.json`. Write the program again for another number of groups.
- The packed density of a model with `L ~ LKJCholesky(K, eta)` at a literal
  `eta` is written. It was refused as `a for loop`.
- Building a model with a caller's own law (`sampling_distribution_graph`
  returning a `KernelSpec`) that checks a parameter computed from the sampling
  point evaluates no generated Julia code. It did since 0.2.136; values were
  right.

## 0.2.139

- New: `partition_kernels(built, plan, observations; by, partitioned,
  global_factors, unit_factors, expected_layout, values)` returns a partitioned
  model as three `KernelSpec`s: one unit's log density with its label as an
  input, the log density the units share, and the named values. They take the
  arguments of the partitioned `jax_source` and compute what its module
  computes. The model's data are one run-time record, returned as `data`. A
  kernel can call them, and `ReactiveKernels.ad_value_and_gradient_kernel`
  builds their derivative kernels.

## 0.2.138

More models have a FlatPPL program (`flatppl_model`, `flatppl_source`):

- A parameter given a value (`m ~ Normal(a, s)` with `m = 0.4`) is an
  observation of the generative program, stated by its own density. It was
  refused as a conditioned parameter.
- A parameter under a caller's law (a `ParameterGeometry`) is a value of the
  support that the law declares, weighted by the law's density. FlatPPL
  chooses the coordinates, so the law's own transform does not enter the
  generative program. `support = :real` with one coordinate per value is
  accepted. Any other declared support is refused by name.
- A range given as data (`x = 0.0:0.5:1.0`) is bound as the vector of its
  values, in both programs. It was refused as an unsupported input.
- The packed density (`flatppl_source`) of a model with two or more
  coefficients declared one by one (`a ~ Normal(0, 1); b ~ Normal(0, 1)`) is
  written, and so are Student-t, Gamma, Beta, Cauchy, HalfNormal, Dirichlet,
  Poisson, NegativeBinomial2, BernoulliLogit and BinomialLogit terms.
- `y ~ BetaBinomial(n, exp(a), b)` is written when `b` is data, a computed
  value that cannot be negative, or a parameter whose prior has a nonnegative
  support. The program gives NaN where Julia rejects the point. Checks on data
  are settled when the program is written and leave no text, so the program is
  valid only for the data it was written with: write it again for other data.
- Both programs accept more of the operations ReactiveKernels translates:
  censored, truncated and interval observations of a Normal response,
  `transpose` of a matrix, a plate over `eachrow(m)`, and `fill(s, n)` with a
  length from the data.

Requires ReactiveKernels 0.2.257, and pins it and
ReactiveKernelsDistributionKernels 0.1.45 at that commit.

## 0.2.137

A matrix the model computes may be multiplied by a vector computed from a
`@plate` vector, however either is written. With `X = [x x .^ 2]`, the products
`Z * (s .* be)` and `Z * v` were refused, and so was `Z * be` for matrices such
as `Z = 2 * X`, `Z = X / 2`, `Z = exp.(X)`, `Z = s * X`, `Z = X + X` or
`Z = X`. Only a matrix computed with dotted operators (`Z = 2 .* X`) worked, and
only beside `be` itself. With `be[axes(X, 2)] .~ ...` all of them were accepted.
A product of two vectors is still refused.

A prediction design may omit an observation that the model joins to other data
by row, as in `M = hcat(y, x)`, `M = hcat([y y .^ 2], x)` or
`M = hcat(y .* x, x)`, when `M` sizes a parameter. While the design's rows are
worked out, the omitted observation has an unknown number of them. It had one,
which such a matrix joined to the rows of `x`.

A definition that reads only a known size of a value computed from an omitted
observation has its value: `K = size(M, 2)` with `be[1:K]`, and
`al = ones(size(M, 2))` with `be ~ Dirichlet(al)`. A size along the
observation's own rows is known when other data give the design those rows.
A size that nothing but the omitted observation decides is still refused,
naming it.

`authored_values` compiles one query for all values it lists, where it compiled
one more per value to find which coordinates each value reads. On a model with
372 values its first call took 98 s instead of 940 s. The records are the same.

## 0.2.136

The rejection of a trial point from 0.2.135 now also covers the checks inside
a kernel the model calls: a density `f` of `y .~ LogDensity.(f, …)`, any other
captured `@kernel`, and a caller-owned law whose `sampling_distribution_graph`
method returns a `KernelSpec`. An example is BRM's `family_by`, whose density
picks a law for each observation. With
`y .~ LogDensity.(f, code, mu, b)`, a `NaN` in a `mu` computed from the trial
point stopped the sampler with a `DomainError` before; the log density is now
`-Inf` and the gradient `NaN`. Each argument of the call decides for the checks
that read it, so an invalid `b` from data still throws a `DomainError`. The
kernel itself is unchanged, and calling it directly keeps its ordinary checks.
`kernel_expr` shows such a call as `_trial_kernel(f, :mu)(…)`.

## 0.2.135

A sampler now rejects a trial point where a distribution argument computed
from that point is NaN or negative infinity, or zero where the argument must
be strictly positive: the log density is `-Inf` and the gradient `NaN`, as
for other `ReactiveKernels.NumericalFailure`s. For example, the shape
`exp(a) / (1 + exp(a))` of `y ~ BetaBinomial(5, alpha, b)` lies strictly
between 0 and 1, but evaluates to `NaN` at `a = 800` and to zero at
`a = -800`; both points stopped the sampler with a `DomainError` before. The
prepared density query throws `ReactiveKernels.DistributionParameterFailure`
there. Every other failed check still throws a `DomainError`: a finite
negative argument, an invalid argument that does not depend on the trial
point (bound data, a literal), an invalid trial count, and a direct
`sampling_distribution_graph` construction. A nonnegative argument such as a
Poisson rate may still be zero. A program whose arguments depend on no
sampled value keeps its checks and sampler unchanged. Emitted code rejects
the same trials: the `jax_source` density returns `-inf`, a `cpp_source`
entry returns status 12, and the JavaScript density throws an error named
`DistributionParameterFailure`.

FlatPPL programs of a bound model, beside `cpp_source` and `jax_source`:

- `ReactiveKernels.flatppl_source(built, plan; want = :sampler, name = :model)`
  is the density program. It cuts the entry `want` as `cpp_source` does,
  binds `entry_data` as the record `bound`, and lets ReactiveKernels translate
  the graph over the free point `point.unconstrained` in RKPPL's sampler
  coordinates.
- `flatppl_model(built, plan; name = :model)` is the model in FlatPPL's own
  idiom: a prior measure, the observation kernel, its likelihood at the data
  and `bayesupdate`, evaluated at the sites' constrained values. FlatPPL
  chooses the transforms. A site with an exact law is a draw from the law its
  typed record declares, printed from the distribution kernel the lowering
  evaluates (`ReactiveKernelsDistributionKernels.flatppl_law`). A law with
  per-element arguments is a function broadcast
  (`broadcast(p1 -> Exponential(1.0 / (p1)), bound.scale)`), never a dotted
  call, which the current FlatPPL tools give real support. Half and
  literal truncations are normalized on their window. A flat site is a value
  of its domain under `Lebesgue`. Any other site is weighted by its own
  density (`logweighted`), the term `density_factors` records for it.
  A design matrix prepared at binding (`DesignMatrix`) is bound data the
  location reads; a scale or probability predicted on the log or logit
  scale (`ScalePredictorRef` with `LogLink` or `LogitLink`) is its
  predictor's `exp` or `invlogit`, applied once. A location that is
  a definition (`pmf = …; y .~ Normal.(pmf, s)`) is read from that
  definition, one number for every row or one per row.
  A Poisson, Bernoulli or Binomial response is drawn at the coordinate the
  lowering evaluates its kernel at: the linear predictor at `log_rate` or
  `logit`, whose inverse link the law applies once, or a bare parameter at
  the natural coordinate; Bool observations are `booleans`. A Binomial with
  zero-trial rows is drawn as FlatPPL's formulas state it, one trial that
  never succeeds where there are none (`Binomial(max(n, 1),
  ifelse(equal(n, 0), 0.0, p))`). A prior argument written as a literal
  list (`[1.0, 0.4]`) is one value per element. A site with its own density
  term is a value of its domain; a term that reads earlier sites weights
  their joint measure (`logweighted(functionof(…), joint(…))`) and reads its
  recording program's own data (a plate's argument vectors).
  A Student-t response is drawn as its law, degrees of freedom first. A
  negative binomial (`NegativeBinomial2`), Gamma (by scale or mean), Weibull
  or Beta (by logit mean) response is drawn as its law at the coordinate the
  lowering evaluates its kernel at, a linked predictor at `log_mu`,
  `log_scale`, `log_theta` or `logit_mu` or a bare value at the parameter,
  beside its auxiliary (dispersion, shape, precision) at its natural value;
  before, these responses were density terms. A zero-inflated or hurdle
  Poisson response is drawn as FlatPPL's own formulas state these laws, a
  normalized superposition of a weighted zero atom and the weighted
  Poisson law, restricted to positive counts and normalized for a hurdle
  (`normalize(superpose(weighted(p, Dirac(0)), weighted(1.0 - p,
  Poisson(exp(m)))))`), its probability of zero read as a parameter or a
  logit-linked predictor. A finite mixture of Gaussian components
  (`MixtureModel.(vcat.(Normal.(…), …), weights)`) is drawn per row as
  `normalize(ksuperpose(Normal, weights, mu = […], sigma = […]))`, its
  weights literal, a simplex, one probability and its complement (a
  parameter or a computed `[1 - w, w]`), or a complement pair per row
  (`vcat.(1 .- w, w)`). RKPPL's `logistic` of a number translates as
  FlatPPL's `invlogit`. A
  dotted cell's response that holds one vector of observations per index
  (real values, or counts in nonempty cells, under any law drawn above
  except one with trials) is drawn over its entries in cell order, an
  argument per cell read at each entry's cell and a shared value the cell
  reads per index as that value.
  A law chosen by bound Bool data (`s ~ flag ? A : B`) is drawn as the arm
  the data select. A simplex is drawn from its Dirichlet law over
  `stdsimplex(K)`, and a categorical response from one law of that simplex.
  An ordered vector is a value of `ordered(K)` weighted by its element
  densities, or of constant density for flat elements. A plain vector
  repeats its element law. An LKJ Cholesky factor (`L ~ LKJCholesky(K,
  eta)`, lower or upper), for which FlatPPL has neither a set nor a free
  chart, is its packed block: a value of `cartpow(reals, P)` in RKPPL's
  chart, weighted by FlatPPL's `LKJCholesky` density at the factor it gives
  plus that map's log-Jacobian, its shape a number or bound data. The other
  sites and the observations read the factor computed from it. Such a field
  is listed in `meta.packed` with its site and sampler coordinates, not in
  `meta.sites`. In `flatppl_source`, RKPPL's LKJ chart (the factor, its log
  diagonal, the log-Jacobian and the density at a literal shape) translates
  for a factor whose size is known at binding. An
  ordinal response (`Ordinal` with cumulative or stopping-ratio structure and
  a logit, probit or cloglog link, or `OrderedLogistic`) over one vector of
  cutpoints is one categorical law per row, `Categorical(softmax(...))` of
  its category log masses, each cutpoint distance scaled by a literal
  positive discrimination. A prior whose argument is a list of computed
  entries takes the site's own density.
  A plate over a value that reads a parameter (`@plate for s in
  eachindex(center)` with `center = a .+ x`) has the cell count its data
  give it: every entry (`entry_data`, `cpp_source`, `flatppl_model`)
  counts the cells from those data, as binding does, instead of refusing
  the program as one whose count binding computes on the host. The data
  may be values the graph computes from its inputs, such as a grouping's
  level positions (`center ~ 1 + (1 | rate | stream)` in BRM).
  A density on a definition (`total ~ D` with `total = f(x)`, a dotted one
  included) weights the prior measure by a function of the sites it reads,
  `logweighted(r -> f(r.x), Pi)`.
  A recurrence (`@scan`) is its packed block, a non-centered scan's seeds
  and steps or a centered scan's states, as a value of `cartpow(reals, k)`
  weighted by the density the lowering records for it; the observations
  read its trajectory, which ReactiveKernels translates as a FlatPPL
  `scan`. A scan whose blocks pack on their own scales (a positive seed) is
  a vector of its blocks' sets, one per element
  (`cartprod(interval(0.0, inf), reals, …)`), weighted by its density with
  the seed's support check (from ReactiveKernels 0.2.230; earlier versions
  refuse it).
  A stochastic `@scan` inside a plate has one packed site per seed and per
  step draw; the joint prior is weighted once by the scan's initial and
  transition densities summed over the cells.
  An observation under a law from a caller's constructor is its own density
  term, the one the lowering states for it, weighting a point mass at zero
  (`logweighted(term, Dirac(0))`) jointly with the drawn responses' kernel;
  `meta.observations` names each weight beside the drawn responses. A
  response with no draw (a law in neither table, censored evidence, per-index
  data in a plate) is likewise its own term, the lowering's density for that
  response alone, and the other responses stay drawn; before, any such
  response made every observation one likelihood term. While
  ReactiveKernels does not translate its density, the response is refused
  with ReactiveKernels' reason and why it has no draw. A conditioned
  declaration (a simplex, vector, plate or level array given as data) is
  refused as a conditioned parameter, as a conditioned scalar already was:
  its density has no site in the program.
  A cell latent's packed total, its last offset, translates as the offsets
  read at their length, with the size of its packed slice the data's
  largest offset; before, every density with a cell latent of array shapes
  stopped at "no recorded source for last".
  A cell latent's index cells and shapes bind as ReactiveKernels' cell
  operations read them, scalar shapes as their ranks, and its blocks and
  response rows translate with those operations (`cell_block`,
  `read_index`).
  A truncation whose bounds are data reads each bound as an external real
  (`x_<name> = external(reals)`), with its value in the bundle's
  `meta.externals`, to be set one by one before compiling.
  A plate latent (one number per index) and a dotted cell latent (the array
  packing every index's values) are vector sites drawn elementwise.
  Observations that have no draw (a law outside the location-scale table, a
  link, per-index data in a plate) are one likelihood term weighting a point
  mass the likelihood observes; while ReactiveKernels does not translate that
  term, the response is refused with its reason. A site with no FlatPPL form
  yet is refused with its reason.
- `write_flatppl(built, plan, destination; program = :density | :generative,
  want, name, cli)` writes either program as a bundle: `main.flatppl`,
  `data.json`, `map.json` and `SHA256SUMS`. It needs the JSON package
  (`ReactiveKernelsPPLJSONExt`).

The compiled entries (`cpp_source`, `entry_kernel`, `flatppl_source`) now
take a model with a plate over a value computed from the data
(`@plate for i in eachindex(v)` with `v = rate .- sum(rate) / length(rate)`).
The data entry counts the plate's cells from the value, so the caller passes
the data alone. Such a model was refused with "the program cannot compute
`_rkppl_extent_v` from the data in the graph".

A definition that multiplies gathered rows by a model-level matrix
(`B = Z[g, :] * M`) now has one row per observation and reads by column
(`B[:, j]`). It was refused as scalar-valued.

Requires ReactiveKernels 0.2.215 and ReactiveKernelsDistributionKernels
0.1.44, and pins both at ReactiveKernels 0.2.240's commit. A `@scan` inside
a plate needs 0.2.229, a positive scan seed 0.2.230, a mixture weight
written as `logistic.(...)` 0.2.232, and the packed density of a model with
Normal, LogNormal or Exponential terms (`flatppl_source`) 0.2.240. Two or
more coefficients declared one by one (`a ~ Normal(0, 1); b ~ Normal(0, 1)`)
still stop there; declared as one array (`b[1:2] .~ Normal.(0, 1)`) they are
written.

## 0.2.134

`VonMises` responses, exact and circular, evaluate at any concentration. Their
density used the unscaled Bessel function, which overflows above a
concentration of about 700, so the value and the gradient stopped there with an
`AmosException`. `cpp_source` now translates that density. It refused every
model with a `VonMises` response.

`jax_source` works for a marginalized integer array that observations share
through an index and that no parameter reaches, such as `z[1:G] .~
Bernoulli(0.3)` with `y .~ Normal.(z[g], 1.0)`. `prepare_data` stopped with a
Python `NameError`.

## 0.2.133

Rebuilding a printed density kernel with function ports such as `typeof(M.f)`
or literal `Symbol` arguments to graph selectors no longer evaluates generated
Julia code. This requires ReactiveKernels 0.2.191 or later. The package, tests
and documentation pin ReactiveKernels 0.2.199 and ReactiveKernelsDistributionKernels
0.1.39 at commit `0395b519`, which also keeps model construction free of
invalidation when a package extends `Symbol` equality on Julia 1.10.

## 0.2.132

A prediction design may omit an integer observation that per-row arithmetic
gathers by, and the fit's build serves it. With `e = 2 .* k` and
`q = a .* e[y]`, a fit on a `Vector` wrote the gather in another form than a
binding without `y`, and every query of it on the fit's build was refused,
`:prior` included. The generated program no longer depends on how the integers
are stored: a `Vector`, a range, a view and an omitted observation share one,
so a build also serves the same column in another storage. Values that read `y`
are still refused, naming it.

## 0.2.131

`bind_data(plan, design; frozen)` binds without an index column that only
frozen values read, such as `r_fit` in `e = cw[r_fit]` with
`cw = cumsum(w_fit)`, below a frozen `mean(e)`. A design that omits an
observation used as an index (`w[y]`) binds too. Binding checked the positions
such a column holds, and stopped with "AbsentObservationError: `r_fit` is
absent in this binding". An omitted index now has no positions to check. An
index the design supplies is checked as before.

## 0.2.130

A named definition may multiply a matrix the model computes by a `@plate`
vector with one entry per column. After `Z = 2 .* X` with `X = [x x .^ 2]`,
`mu = a .+ Z * be` was computed as `a .+ Z .* be`: a wrong density, without an
error, where `X` has as many rows as columns, and a refusal elsewhere.
`mu = a .+ X * be` itself was refused with "cannot broadcast with the rows of
`y`". Both now have Julia's value. The same product written in the response,
over a matrix bound as data, or with `be[axes(X, 2)] .~ ...` was correct.

## 0.2.129

`bind_data(plan, design; frozen)` binds without an input that reaches the
frozen values only through a definition undefined at `1`, such as
`lx = log.(w_fit .- 1.2)` below a frozen `mean(lx)`. Binding evaluated `lx` at
ones to learn its type and shape, and stopped with "its value's type and shape
cannot be determined without `w_fit`'s values: DomainError". A definition that
only frozen values read no longer stops a binding, whatever its expression.
A definition the program does read, such as `q = log.(y .- 1.2)` when a
prediction design omits `y`, takes its type from inference and its shape from
the call where the ones are rejected. It is still refused, naming the input to
supply, where only the values tell its size (an array a function returns).

## 0.2.128

A prediction design may omit an observation that a design matrix is computed
from. With `M = [y y .^ 2]`, or `m = mean(y)` and `M = hcat(m .* x, x)`, and
`b[axes(M, 2)] .~ Normal.(0, 1)`, a binding without `y` generated another
program, and every query of it on the fit's build was refused, `:prior`
included. Such a binding now supplies the width of `M`, which the shapes of
its operands decide. What reads an entry of `M`, or a size that the rows or
values of `y` decide, is still refused, naming `y`.

A parameter sized by a masked selection, `b[axes(kept, 1)]` with
`kept = w[w .> 1]`, had one entry per entry of the mask, not of the selection.
Binding now refuses it and says to select with `findall(w .> 1)`, whose count
it knows.

## 0.2.127

A model with several observed tables generates one program whether or not the
tables are equally long, so a build serves a rebinding that changes only the
tables' row counts. Before, `xeta = a .+ b .* xa; x .~ Normal.(xeta, 1.0)`
beside a second table `z` could need another `build_kernel` when one table
grew: the row count of the whole model decided how each location was written,
and that count is one table's only while all have the same length. Each
location now follows the table it locates.

A location that adds a value of unknown shape to a data column, such as
`xa .+ b[1]` with `b = A * u`, or to an effect read at one (`b[subject, 1]`),
no longer copies the sum to the table's rows, which the column or effect
already has. This also applies to models with one table.

## 0.2.126

A prediction design may omit an observation that a location reads through a
computed value, and the fit's build serves it. With `m = mean(y)` and
`mu = a .+ m .* x`, or `yc = y .- mean(y)` and `mu = a .+ b .* yc`, a binding
without `y` generated another program, and every query of it on the fit's
build was refused, `:prior` included. The same holds where a second response's
location reads `y` itself (`z .~ Normal.(c .+ d .* y, s)`). Values that read
`y` are still refused, naming it.

## 0.2.125

One entry of a `@plate` output over a stepped range bounded by data can be
read outside the plate again, as in 0.2.98. After
`@plate for j in lo:2:hi; w[j] = s * j; end`, `y .~ Normal.(w[4], 1)`,
`m = w[t]` and reads through `w[begin]`, `w[end]` and `w[v]` build and bind.
From 0.2.116 they failed in `bind_data` with "no method matching
`_ppl_range_position(::Vector{Int64}, ::Int64)`". A range in a law's
arguments, such as `1:n`, is still read as a value.

## 0.2.124

An `interval_censored.(D, hi)` response of `-Inf` is the event `(-Inf, hi]`,
open below, with mass `CDF(hi)`; with an `Inf` upper end as well, the row
contributes `0`. Binding refused every infinite interval response before, so
a classed response could not hold its lowest class (open below) beside closed
classes and its top class (open above) in one vector. Each row selects its
one-sided mass lazily, as a `-Inf` data bound does, so neither the value nor
the Enzyme gradient reads the infinite end, and a discrete law never converts
it to an integer. This holds for every univariate response family and for
mixtures. `Inf` and `NaN` interval responses stay refused, as does a `-Inf`
`censored` observation or `truncated` count.

## 0.2.123

An unconditioned ordinal or categorical response is an ordinary generated
quantity. A model with an omitted
`y .~ Ordinal.(Cumulative(), LogitLink(), eta, Ref(c))` now lowers without
binding `Cumulative` or `LogitLink` in the model module: the structure and
link are read as spelling, as they are for an observed response.
`prepare_generated` and `prepare_prior` draw the level of an `Ordinal`
(either structure, any link, a discrimination, stopping-ratio threshold
effects), `OrderedLogistic` or `CategoricalLogit` response from the class
probabilities its density states. `interval_censored` still has no draw.

## 0.2.122

A mixture whose components share the `Gamma` or `Beta` family now lowers when
a component is written with its own shape and scale, as in
`y .~ MixtureModel.(vcat.(Gamma.(1.0, s), Gamma.(1.0, 0.25)), Ref(w))`,
`Gamma.(2.0, exp.(eta))` per row, or `Beta.(a, b)`. Such components compose
through their component graphs, as components of different families do.
Earlier versions refused them with "mixture components over GammaValueFam
(or BetaShapeFam) are not admitted in v1". Components written in the mean
spellings `Gamma.(alpha, mu ./ alpha)` and
`Beta.(mu .* kappa, (1 .- mu) .* kappa)` keep their single-family lowering.

## 0.2.121

A dotted cell latent `v[i] .~ D.(args…)` can now read more sampled model
values in its arguments, as long as their shapes still follow from data:

- An array declared with `1:n` axes, read whole. For example `b` from
  `b[1:K] .~ …`, `B` from `eachrow(B[1:n, 1:K]) .~ …`, or `L` from
  `L ~ LKJCholesky(K, eta)`. A `:` read of such an array, such as
  `B[i, :]`, has that axis.
- Julia's `*` of arrays. `X[i] * vcat(exp.(b), exp(c))` has `size(X[i], 1)`
  entries at each index, `X[i] * B` is a matrix, and `x[i]' * b` is a number.
- `vcat`, `hcat`, `[a; b]` and `[a b]`.

Extents that Julia would refuse to multiply or concatenate fail when the data
are bound, with a `DimensionMismatch` that names them. The JAX host and the
C++ data entry compute the same shapes and refuse the same extents. Arrays declared over `levels(g)` or another data vector still
fail at lowering with "must follow from data".

## 0.2.120

`cpp_source` now translates multivariate slices inside and outside a plate.
For example, `eachrow(v[i][1:n[i], 1:K]) .~ MvNormalCholesky(mu, L)`
allows a different number of rows at each index, including zero. The same
compiled entries handle changes in the data. A cell can also draw an upper
correlation factor with indexed arguments `LKJCholesky(K[i], eta[i], 'U')`.

## 0.2.119

`jax_source(built, plan, observations; partition_only = true, ...)` exports
the partition targets without translating full-model scores or unselected
prior and log-Jacobian sites. Observations can still read the transformed
parameters. Pass a nonempty `values` to include `constrain` in this mode.
The default export still includes the full model.

## 0.2.118

`jax_source` now exports `lkj_chol_constrain(u, K)` inside an ordinary
ReactiveKernels kernel. Pass only the `K * (K - 1) ÷ 2` unconstrained
partials. The lower factor uses the same stable row calculation as a
declared `LKJCholesky` factor, including when `tanh` rounds to ±1.

## 0.2.117

For `q = prepare_query(built, plan, indexed_value(:offset); base, coordinates)`,
`jax_source(q)` exports a JAX module and `entry_data(q)` supplies its inputs.
After `p = module.prepare_data(**raw)`, call `module.indexed_value(x, row, **p)`
with the selected values and a one-based row. Differentiate with respect to
`x` to get one derivative per selected coordinate. The remaining coordinates
retain their saved values.

## 0.2.116

A response can be defined by a literal. For example, `t = 2.0` followed
by `t .~ Normal.(a, s)` scores one observation. A law can use a range
such as `1:n` or a slice of a data matrix such as `M[1, :]` or
`M[4:end, 1]` directly in its arguments.

In a `@plate`, `y[rows[s]] ~ Normal(mu[s], sd)` can select a scalar from
a flat response vector. A vector of positions can select a joint event
for `MvNormal`. Each selection keeps its order and repeated positions.
A cell can observe a value computed from its local variables, a row
output or a multivariate row draw. A scalar prior can read a cell local
or an indexed output such as `m[i] = a * sum(X[i, :])`.

For numeric vectors, `exp.(-exp.(eta))` now has the same finite Enzyme
Reverse gradient as `exp.(.-exp.(eta))` when the inner exponential
overflows. This works inline and in a named definition.

One build of a marginalized linear Gaussian `@scan` serves both seed-only
and longer series with a runtime length. A seed-only series evaluates no
transition.

## 0.2.115

`export_spec(built, plan)` returns the full model graph with captured helper
functions bound as code. Compose it with other kernels before choosing inputs
and outputs for C++ export. Numerical inputs and intermediate values stay
available by their graph names.

## 0.2.114

Build, prepare and call queries, samplers and derivative operators directly
in one function. This includes cells, partitions and density factors.

**Breaking:** Preparation and execution use the caller's Julia world. If
your function defines a helper with `Core.eval` or `@eval`, or installs a
binding on Julia 1.12 or later, call `Base.invokelatest(run_model, built, plan)`
once after the definitions. Put preparation and the evaluation loop inside
`run_model`. Lowering, binding, building and program inspection still see
fresh bindings directly.

## 0.2.113

A submodel can read a caller's value even when its defining module imports
a function of the same name. For example, a law taking `scale` reads the
caller's parameter when the submodel imports `Distributions.scale`.
Calls still use the functions in the submodel's defining module.

## 0.2.112

`cpp_source`, `cpp_entry`, `entry_kernel` and `entry_data` accept a model
that calls a function it gets through `bindings`, such as a `compile_helper`
result or a package's own function. The entries translate those calls as they
translate a module's function, so no entry takes the function as an input,
the data entry included. Before, every entry refused such a model with
`unsupported aggregate ABI type`.

## 0.2.111

`prepare_sampler(...; retain = (:pointwise,))` and other retained presets
now use reusable buffers by default with reverse-mode Enzyme when both
programs qualify. `sampler_value_and_gradient!` skips copying retained
outputs. `sampler_value_gradient_and_retained!` returns independent arrays
from the same gradient sweep. Pass `nonallocating = false` to prepare
the ordinary sampler. This requires ReactiveKernels 0.2.186 and MutatingFunctions
0.1.10 or later.

## 0.2.110

`entry_kernel(q)` exposes one draw of a keyed generated query as a
ReactiveKernels kernel. An enclosing kernel can supply the data, keys,
retained row inputs and position at run time and translate the whole
computation to C++ in one entry. `entry_signature(q)` gives the input
types and maps data fields and authored names, including dotted sites,
to the kernel's ports.

## 0.2.109

The keyed generated query draws `eachrow` blocks of Student-t rows,
`eachrow(b[1:n, 1:k]) .~ MvTDistCholesky(nu, location, F)` or a broadcast law
`MvTDistCholesky.(nu, eachrow(M), Ref(F))`, natively, in C++ and in JAX. Their
keys are those of `MvNormalCholesky` rows, one per row. Row `i` is
`location + sqrt((nu / 2) / g) * F * z`, with `stream = random_fold(keys[i], position)`,
`z = random_normals(stream, 0, k)` and `g = random_gamma(stream, k, nu / 2)`.
With `retained = (:b,)`, a row retained in part is drawn from its Gaussian law
at its fitted variance multiplier, which the call gives as
`RetainedRows(values, rows, columns; weights)`; it draws no `g`. The C++ and
JAX entries of such a site take the weights after its columns. The entries of
`MvNormalCholesky` rows are unchanged. `MvTDist` rows, which give a covariance,
are refused by name.

## 0.2.108

`RKPPLModel` and `RKPPLSubmodel` now accept a kernel object from `bindings`
in calls such as `gain(a).value()`. The captured object takes precedence over
a same-named object in `mod`, including in scoped edits made with `merge`.

## 0.2.107

When `prepare_sampler` selects the non-allocating kernel, reverse gradients
of `MvNormal` and `MvTDist` slices now reuse the factor and solve buffers
for a sampled covariance or scale matrix. This applies to both
`nonallocating = :auto` and `true`. Use `nonallocating = false` for the
ordinary program.

## 0.2.106

Sampler gradients now use ReactiveKernels' generated reverse for summed
plates whose reverse sweep runs as vector code. An explicit `plate_reverse`
project preference or enclosing `ReactiveKernels.with_plate_reverse` still
takes precedence. Set `plate_reverse = "off"` for ordinary backend reverse.

## 0.2.105

`cpp_source` now emits data and sampler entries for a plate that draws
one correlation factor per index with `L[i] ~ LKJCholesky(K, eta)`.
The sampler keeps the triangle marker (`'L'` or `'U'`) in the density
call, so it no longer needs a column of characters.

## 0.2.104

When a prediction omits an observation `y`, `bind_data` now infers its rows
from the law before sizing definitions such as `w = y[1:6]` or
`q = sum(y[1:3])`. A predictor reading `y[2:end]` uses the same program
with or without `y`. Queries that need the missing values still fail by name.

If a law's arguments cannot broadcast together, the error now gives their
individual sizes. For example, a seven-row location and a six-row scale
used to be described as a scalar law.

## 0.2.103

ReactiveKernels 0.2.139 and ReactiveKernelsDistributionKernels 0.1.39 are
required, and this package pins ReactiveKernels 0.2.139. An environment that
pins an older ReactiveKernels is refused when it resolves: move its pin to
0.2.139 or later.

The floor is not lower because ReactiveKernels 0.2.104 to 0.2.138 could stop
with an `UndefVarError` when a censored or interval-censored response has bound
limits.

`cpp_source` translates the data entry of a dotted cell latent whose arguments
broadcast together at an index, such as `v[i] .~ Normal.(mu[i], sd[i])` with
`sd[i]` a number or a vector. Before, only the sampler entry translated.

## 0.2.102

Selecting the prior and Jacobian of one column of independent simplexes
now reads just that column's packed coordinates and any prior parameters.
When `eachcol(P[1:3, 1:n]) .~ Dirichlet(alpha)` grows by one column with
fixed `alpha` and no new observations, `prepare_smc_window` with
`coordinates=:auto` samples the two new coordinates. Earlier columns stay
in the carried reference, as earlier rows already did for `eachrow`.

## 0.2.101

`jax_source(built, plan)` now uses the kernels and functions supplied in
`bindings` when translating data definitions for `prepare_data`. For example,
a model can compute category indices from the caller's labels and levels.
When a function has no host translation, `jax_data_inputs` asks for the
computed result and leaves out the Julia function.

## 0.2.100

A sequential Monte Carlo checkpoint resumes on a rebuilt model, or in another
process, when a law with its own geometry reads a captured binding:
`a[1:2] ~ MyLaw(center(z))` with `MyLaw` or `center` in the model's `bindings`.
Resuming refused it with "target/model/binding/frame differs", even for the
unchanged model, and an adaptive pilot failed at its first checkpoint. The same
holds for a carried reference whose coordinates have bounds or plate cells that
call a captured function. A captured closure is matched by its name and the
values it closes over, so it resumes in a new process that runs the same code.

`carry_smc(state; parameters, calibration_id)` accepts a parameter whose bound
reads another parameter again, such as `b ~ Uniform(a, a + width)`. It refused
it with "a selected transform still needs nonscalar calibration data".

## 0.2.99

A law can read a literal range of a data vector in place:
`y .~ Normal.(a .+ c .* z[4:10], exp.(d .* z[4:10]))`, also alone
(`Normal.(z[4:10], s)`), as `z[4:end]`, and inside a definition
(`mu = a .+ z[4:10]`). It used to be refused, either asking for the slice as
data under its own name or with "call `:` is not in the slice-1 elementwise
vocabulary", and `w = z[4:10]` was refused when a law read `w` alone. The
range is the one its named definition holds: `bind_data` takes the slice once,
and refuses one that does not broadcast with the rows or reads positions the
vector does not have. A range of an observation (`y[2:end]` in another law)
stays in the program, so a binding may still leave the observation absent.
Rows of a data matrix (`M[4:10, 1]`) are still refused in a law; bind them as
data.

## 0.2.98

One entry of a `@plate` output over a stepped range can be read outside a plate.
After `@plate for j in 1:2:4; w[j] = s * j; end`, both `m = w[3]` and
`y .~ Normal.(w[3], 1)` build, as do `w[begin]`, `w[end]` and `w[n]` with a
number `n` bound as data, also over a range such as `lo:2:hi`. These reads
failed with "array_info requires rank ≥ 1". So did `m = w[n]` and `m = w[end]`
over `lo:hi`, and `w[n]` over a literal range such as `1:4` could fail with
"factor base must be a bare coefficient vector"; both build now. An index the
range does not hold is still an error.

## 0.2.97

`KernelBuildCache` now reuses the constructor for a direct assignment such
as `v = child(a)` when `RKPPLModel` receives the child kernel in `bindings`.
Previously these builds left the cache empty. Each build uses the current
child graph, including when the constructor came from a package image.

## 0.2.96

An observation named `sum` now gives the same log density as the same
observation under another name. Previously the sampler tried to call the
observed value when totaling a response's log likelihood. The fix also
protects calls such as `exp.(x)` and `log(x)` in parameter transforms.

## 0.2.95

`resume_smc` now accepts a copied or serialized checkpoint when the rebuilt
model captures the same child kernels through `RKPPLModel` bindings. Batch
and window targets compare the children's generated programs. Previously
even a copy of the original checkpoint failed with "SMC checkpoint
target/model/binding differs".

## 0.2.94

`prepare_generated(...; keyed = true)` now draws Normal vectors and matrices
with declared axes inside a single `@plate`, including in a member's submodels.
Each member keeps its own shape and key. An empty member leaves the other
members' draws unchanged. If JAX cannot return a site's value, the
error names the site and gives the backend's reason.

## 0.2.93

`marginalize` sums out an integer array that a count response reads one element
at a time: `y .~ Poisson.(k .+ 1.0)`, `y .~ Binomial.(n, p)` and
`y .~ NegativeBinomial2.(mu, phi)` with a `p` or `mu` that reads `k`, latent
trials `y .~ Binomial.(k, p)`, and `LogNormal` responses. It refused them with
"reads several of its elements together". Every data-only normalizing term is
evaluated once, not once per integer value.

`prepare_gibbs` now draws all elements of such an array at once, as it does for
other responses. The draws have the same distribution, but a seeded chain gives
different values than before.

A positive location that adds an array parameter to a scalar through a log link,
such as `y .~ NegativeBinomial2.(exp.(b .+ 0.3 .* z), phi)`, now evaluates. It
stopped with "no method matching isless(::Float64, ::Vector{Float64})" for
`NegativeBinomial2`, `Exponential`, `Weibull` and `InverseGaussian` responses.

`prepare_predictive` on a summed-out integer array no longer warns that its
laws are not concretely typed.

## 0.2.92

A response can now use a named value such as `eta` below inside a larger
expression when `dose` is a number supplied with the data.

```julia
eta = log(dose) .+ b .* time
y .~ Normal.(c .* eta, s)
```

This used to fail with “sub-predictor eta must be affine”. For a curve that
also reads a declared parameter array, a response using `exp.(eta)` could
fail if another response read `eta` first. Both response orders now give
the same density as naming each step separately.

## 0.2.91

`prepare_filter`, `filter_parameter_names` and `filter_parameters` now read
`bindings` on `RKPPLModel` and `RKPPLSubmodel` (and their scoped `merge`
rewrites) like `lower_rkppl` does. Captured `@kernel` scan providers,
`@traceable` helpers, ordinary functions and closures, submodels, modules,
custom law heads and fixed numerical/array values work in finite-state filters
without putting names in the model's module; locals, declarations, parameters,
inputs, observations and data still shadow `bindings`, and built-in law
spellings keep their built-in lowerings. Filter checkpoints remain data-only,
normalizing captured references and checking captured numeric/array values on
`resume_filter`.

## 0.2.90

A literal range of a computed vector, such as `(c .* z)[4:10]`, can now be the
only term beside an intercept, or a whole predictor, in a location or under an
inverse link. `y .~ Normal.(a .+ (c .* z)[4:10], 1.0)` and
`y .~ Normal.(a, exp.((c .* z)[4:10]))` stopped at binding with "term
references missing column _rkppl_leaf_1". Beside another term with one value
per row, the same range already worked. The slice is Julia's: one that does not
broadcast with the rows is still refused when the data are bound.

## 0.2.89

A kernel passed through `bindings` of an `RKPPLModel` or `RKPPLSubmodel` is now
read like the same kernel defined in the model's module when a model binds.
`bind_data` binds a data definition the kernel reads as a whole array, such as
`x = axis(x_raw)` in `f = whole(x, a)`, and knows the axes of the kernel's
output. It used to leave `x` to preparation, so `plan.columns` lacked it. With
the shapes known, `bind_data` also refuses such a call when Julia does not
define it, for example `X * a` of two vectors inside the kernel.

## 0.2.88

- **Breaking:** for models whose density was wrong. After
  `@plate for j in 1:3; w[j] = s * k[j]; end` (or over a data-bound range
  `1:n`), `w` always keeps only the entries of its range, even when later
  statements only index it rather than reading it whole. Out-of-range indexed
  reads — literal (`w[4]`, `w[end + 1]`, `w[2:4]`), data-indexed (`w[g[i]]`,
  `w[g]`, `w[i + 1]`), or reads across a wider plate or `@scan` — now fail at
  lowering or `bind_data` naming the range (`1:3`), instead of returning a
  value computed from `k[4]`. A generated quantity that reads such an entry
  through data fails when it is drawn. `w[end]` reads entry 3, unvisited
  entries of `k` are never evaluated, lazy branch arms keep runtime semantics,
  and in-range reads keep their speed (parameters already declared on the same
  range need no slice).

## 0.2.87

`bound_value_inputs(plan)` is new. It tells which inputs a binding holds under
a name of RKPPL's own, and the name the caller passed each of them by: a data
number `tau` that the model reads as one value gives
`Dict(:_rkppl_value_tau => :tau)`, and the value of a conditioned declaration is
listed the same way. Use it to list a binding's inputs once each under the
caller's names, or to translate the names of `bound_inputs`. `entry_data` cannot
give that list when predicting without the response, because its record leaves
out inputs that have no value.

## 0.2.86

`prepare_predictive` works again for a model whose summed-out integer array
has no elements, for example `marginalize(model(; trials = Int[]), :k)` with
`k[axes(trials, 1)] .~ Binomial.(trials, 0.35)` and `y = Float64[]`. Its draws
and laws of `y` are empty, as before ReactiveKernels 0.2.41. With that version
and later it stopped with "type Array has no field `y`".

## 0.2.85

`bound_inputs(plan)` returns the fixed inputs for `ReactiveKernels.prepare`
under the graph's names. Unlike `plan.columns`, it includes captured helpers
and frozen graph values. Pass the record as `bound` and include its keys in
`have`. Use `entry_data` for data under the caller's names instead.

## 0.2.84

`RKPPLModel` and `RKPPLSubmodel` now resolve a caller-owned law supplied
through `bindings` when selecting a geometry or density graph. This works
for whole parameters and individual `@plate` cells, including constructors
such as `Law{Family}`. The graph still receives the model's argument values
at run time.

## 0.2.83

This release corrects four cases where a model could silently compute the
wrong density. Check existing fits that use any of the patterns below.

- **Breaking:** A value defined in a
  `@plate` over a range is read at the range's own indices. After

  ```julia
  @plate for j in 2:4
      w[j] = s * j
  end
  ```

  `w[2]` is `2s`. It gave `3s`, the second value computed, without an error, and
  `w[4]` threw a `BoundsError`. The same held for ranges such as `0:3` and
  `1:2:5`, and for generated values. A read at an index outside
  the range is an error. `eachindex(w)` is `2:4`, `lastindex(w)` is 4, and
  `sum(w)`, `length(w)` and `exp.(w)` work. To broadcast with a one-based
  vector `k` of three entries, write `collect(w) .* k` so the indices match.
- **Breaking:** After
  `@plate for j in 1:3; w[j] = s * k[j]; end`, `w` has three entries when `k` has
  more. `sum(w)` and `length(w)` counted one for every entry of `k`.
- A loop over part of a latent array now reads the requested entries. The
  following model used to throw a `BoundsError` when evaluating its density.

  ```julia
  @plate for j in 1:4
      z[j] ~ Normal(0, 1)
  end
  @plate for i in 2:4
      y[i] ~ Normal(z[i], 1)
  end
  ```

- **Breaking:** A `@plate` cell that
  defines `x[c] = ...` and then reads `x` without an index is refused. In Julia
  that is the whole vector, which can still have unassigned entries.
  RKPPL used the cell's own entry, so `sum(x)` gave
  `x[c]` and `length(x)` gave 1. Write `x[c]` for the cell's entry, or use the
  whole `x` below the plate.
- A `@plate` that only defines values may branch on its data using a ternary
  expression such as `w[j] = k[j] > 1 ? a : b`, or `if`, `&&` and `||`.
  Only the branch taken runs. These expressions used to throw a `TypeError`.
- A vector computed from a plate's own index has the length of the plate's
  range. With `@plate for j in 1:3; w[j] = s * j; end` and four observations,
  `c[1:3] .~ Normal.(0, w)` was refused with "its prior arg2 has 4", and a later
  plate over `eachindex(w)` with "no extent established by bound data". The
  latter also held for `w = s .* (1:3)`.
- **Breaking:** A top-level `@scan` can use a drawn array's declared size
  to determine the number of steps.
  With `z[1:3] .~ Normal.(0, 1)` and `for t in 2:length(z)`, or `T = length(z)`
  above `for t in 2:T`, the scan took one step per observation, four with four
  observations, instead of three. The same held for the `length` of a vector
  computed from a drawn number (`w = s .* (1:3)`) or of a plate's values, and
  for `size(Z, 2)`. RKPPL rejects a bound that depends on a draw's value,
  such as `round(Int, s + 2)`, because it gives the scan no fixed number of
  steps. For a one-based drawn vector, use `length(z)` in place of the
  unsupported `lastindex(z)`.
- Lowering used less memory in two benchmarks with 320 definitions each.
  For a single sum over all definitions, allocations fell from 1,150 MiB
  to 33 MiB. For a chain where each definition reads the previous one, they
  fell from 2,550 MiB to 55 MiB. The lowered plans are the same.
- `prepare_cell_factors` finds a sum computed in an earlier `@plate` again,
  when the observation loop runs over every cell of that plate, as in
  `loc[i] = 0.01 * sum(...)` read by `y[i] .~ Normal.(loc[i], sigma)`. It
  reported no sum, so a cell's curvature coupled all entries the sum reads.
  Densities and gradients were right.
- ReactiveKernels 0.2.62 is required. Its 0.2.59 runs the bound data of a cell
  factor graph again, which `prepare_cell_factors` needs. Since 0.2.60, loading
  a package that adds `similar` or `zip` methods, such as CategoricalArrays,
  no longer discards the compiled code that builds models. Its 0.2.62 repairs
  reverse gradients that allocated, or that Enzyme refused, for a plate no
  parameter reaches.

## 0.2.82

A module binding (`Tools.offset`) or a binding of a captured model is
accepted as a bare additive term of a predictor, as it already was inside a
call or through a definition. `w = a .* x .+ Tools.offset` lowers with
`Tools.offset`'s value, and so do `.- Tools.offset`, a leading
`Tools.offset .+ …`, an array constant read whole, and `offset` bound with
`RKPPLModel(main; mod, bindings = (; offset))`. Such a term was refused with
"not affine in data", although it reads no data. A binding whose value is
neither a real number nor an array of real numbers is refused with "a law
argument cannot use … as a real value".

## 0.2.81

`jax_source(q)` emits a JAX module of the keyed generated query `q`.
`prepare_data(**raw)` prepares the data, and `generated(u, given..., **prepared)`
returns a dict of the draws, equal to `q`'s to rounding, nested by submodel.
`given` holds what the C++ entry takes after its data: the keys in
`keyed_sites` order, each retaining site's values, row map and columns, and
the position. The constant `KEYED_SITES` lists the sites and their kinds. A
plate member site of ragged lengths returns its members as the rows of a
padded matrix, with their lengths under `<site>_lengths`. JAX draws only at a
static length (an input's length, a literal or what `prepare_data` computes
from the data): a draw whose length the program computes at run time is
refused with a `JAXEmissionError` naming its site.

`jax_source(built, plan; have)` cuts the module as `cpp_source(built, plan; have)`
does. Every function takes the given values after `unconstrained` (and the
integer state and `chart`), in the order `have` names them, under the Python
names `INPUTS` lists; `prepare_data` is unchanged. `have` refuses what
`cpp_source`'s refuses, each by name, with a `[jax]` prefix. Without `have`
the module is unchanged.

## 0.2.80

`cpp_source`, `cpp_entry` and `cpp_header` translate a plate's dotted cell
latents, `v[i] .~ Normal.(mu[i], 1)`: at each index an array of the shape its
arguments have there, a vector or a matrix, and a sized declaration
`v[i][1:n[i]] .~ …`. The data entry computes each index's dimensions, the
offsets of its block, the packed length and each argument's entries at every
index, and the sampler takes them. One source serves every number of indices
and every shape, an index with an empty array and a plate of no indices
included. Before, `want = :data` stopped at `call to _ppl_cell_latent_dims …
has no C++ translation` and `want = :sampler` at `unsupported aggregate ABI type
Any of _rkppl_latent_v_arg1`.

A response observed inside a plate over its own indices
(`@plate for i in eachindex(y); y[i] ~ …`, or `axes(y, 1)`) translates too: the
data entry computes the indices binding holds from the response. Before, every
entry was refused with `the program cannot compute _rkppl_range_y_resp from the
data in the graph`.
So does a response whose cells observe vectors of their own lengths, an empty
one included: `y[i] .~ Normal.(m, sigma)` with `y` a vector of vectors (snag
`cpp-ragged-plate-2ad1b9aa`).

The data entry of a model with a conditioned scalar declaration (`near ~
Normal(mu, 1)` with `near` given) translates. Before, it stopped at
`_conditioned_scalar_value` having no C++ translation. A data entry, and so
`entry_data`, no longer includes a value binding computed that the C ABI does
not carry, such as a dotted latent's vector of ranges; the sampler computes it.

Still refused with the pinned ReactiveKernels 0.2.52: multivariate slices,
whose sampler needs ReactiveKernels 0.2.94; a cell `LKJCholesky`, whose `Char`
ReactiveKernels translates from 0.2.122 (snag `cpp-source-char-39c56240`); a
cell latent's Julia-callback endpoints; and the data entry of a dotted latent
whose arguments broadcast together at an index (snag
`cpp-source-axes-26eb8124`). The guide `cpp-rkppl-cells` shows the new forms.

## 0.2.79

A law family passed in runtime-capture `bindings` keeps its built-in lowering.
`RKPPLModel(src; mod, bindings=(; Normal=Distributions.Normal))` read
`y ~ Normal(mu, 1)` as an external law and failed with `sampling RHS Normal
needs sampling_geometry for parameter use`, and in a captured submodel with
`unknown distribution ##rkppl_capture_N_LogNormal`. A built-in spelling on the
right side of `~` or `.~` (the law, a wrapper's or a mixture's components, and
both arms of `c ? A : B`) now ignores a binding of its name, exactly as it
ignores the model module's own binding. Everywhere else, including every value
inside the law and every caller-owned law, `bindings` resolve names as before.

## 0.2.78

`cpp_source`, `cpp_entry` and `cpp_header` translate a plate's joint cell
latents: one simplex per index, `theta[i] ~ Dirichlet(n, a)`,
`Dirichlet(alpha)` or `Dirichlet(alpha[i])`, and a caller-owned
`ParameterGeometry` whose `constrain` and `logjac` endpoints are `@kernel`
graphs. The data entry computes each index's shape, the offsets of its block
of the packed vector and the packed total, with the checks binding makes (a
negative extent is status 1), and the sampler takes them. One source serves
every number of indices and every shape, a plate of no indices and a simplex
of length 1 included. A cell Dirichlet's sampler calls `loggamma`, so it
needs the Boost headers. Before, `want = :sampler` stopped at
`unsupported aggregate ABI type Any of _rkppl_latent_theta_shapes[]` and
`want = :data` at `call to _ppl_cell_joint_shapes … has no C++ translation`
(snag `cpp-entry-of-a-p-20574160`). A geometry with a Julia callback as an
endpoint the entry calls is refused, naming the latent; `jax_source`
translates callbacks. Dotted cell latents (`v[i] .~ …`), multivariate slices
per index and a cell `LKJCholesky` have no C++ entry yet.

## 0.2.77

The keyed generated query draws `eachrow` blocks of `MvNormalCholesky` rows,
`eachrow(b[1:n, 1:k]) .~ MvNormalCholesky(location, F)` or a broadcast law
`MvNormalCholesky.(eachrow(M), Ref(F))`. Such a site takes a vector of
`Int64` keys, one per row, and `keyed_sites(q)` lists it as `:rows`. Row `i`
is `location + F * random_normals(random_fold(keys[i], position), 0, k)`.
`prepare_generated(bound[, names]; keyed = true, retained = (:b,))` keeps part
of such rows per call: `q(u, keys, position; retained = (; b = RetainedRows(values, rows, columns)))`
returns `values[rows[i], columns]` exactly and draws the other columns from
their Gaussian law given those. The batched call takes one `RetainedRows` for
every draw or a vector of them, one per column of `U`. The C++ entry takes
each retained site's values, row map (0 for a new row) and columns after the
keys, and needs Eigen. `MvTDistCholesky` rows, `eachcol` blocks, RetainedRows
weights and `retained` without `keyed = true` are refused by name. The keyed
draws moved to their own guide page, Keyed draws.

Fixed: the C++ entry of a keyed dotted site without declared axes, such as
`fresh .~ Normal.(mu .+ x, sigma)` or `Normal.(mu, sigma .* x)`, compiles. In
0.2.72 it took `length` of the number among the law's arguments, which the
C++ entry has no translation of.

## 0.2.76

The `:observations` record of a dotted `@plate` cell holds each cell's own
scale when its location-scale law reads the scale through an inverse link, as
in `sigma = exp.(log_sigma)` with `y[i] .~ Normal.(mu[i], sigma[i])`. A
per-index scale gives one value per cell, a per-entry scale (`exp.(s .+ x[i])`)
one per entry and a scale every cell shares one number. Before, every cell held
the whole `sigma` vector, whether the model named it or wrote the link inline,
and a per-entry scale threw `MethodError: no method matching exp(::Vector{Float64})`.
The density and `:pointwise` were already right.

## 0.2.75

- The ordered and simplex transforms are now each written once, as a
  `ReactiveKernels.@kernel` (`_ordered_constrain_kernel` and
  `_simplex_log_kernel`). The host functions `ordered_constrain`,
  `simplex_constrain` and `simplex_logjac`, whole-vector parameters, ragged
  `@plate` Dirichlet cells, and the native, JAX and C++ outputs all use them.
  The separate Julia loops, `MutatingFunctions.apply!!` methods, JAX Python
  strings and C++ strings are removed.
- A whole-vector `Dirichlet` prior on a simplex now stays finite far in the
  tail, as a `@plate` Dirichlet cell already did. At `[-800, 2, 0.1]` it
  returned `NaN`, because `exp` underflowed to 0 and the density computed
  `0 * log(0)`; it now reads the log weights directly.
- `cpp_source` and `jax_source` now decide which inputs are data in one shared
  place. A frozen definition whose value is held as a column now stays a data
  input in both exporters, instead of being recomputed from fit inputs the
  export does not have.
- Ordered parameters are slower: native densities and gradients take about
  1.2 to 1.5 times as long, and C++ gradients 1.7 times at 5 elements and
  1.1 to 1.2 times from 20 elements on. C++ gradients with a simplex take
  about 1.3 times as long. C++ densities take at most 1.25 times as long,
  and native simplexes are as fast as before or faster. ReactiveKernels' C++
  writes one array and loop for each vector operation of the transform,
  where the removed C++ text used one.

## 0.2.74

`authored_values(built, source)` lists only values that are a real number or
an array of real numbers (an `AbstractArray{<:Real}`) at `u0`. A tuple, a
`NamedTuple`, a vector of vectors, a struct or a function that a statement
defines is no longer listed: it was listed with `shape = ()`, the shape of a
number, so a consumer that picks values by shape, such as PreWarmupHMC's
automatic centre candidates, took it for a scalar. BRM's HSGP `<term>_basis`
is such a tuple. Every record's `shape` is now `()` for a real number or the
`size` of an array of real numbers; numbers and arrays of numbers keep their
records unchanged. Query a value that is not listed directly with
`prepare_query`.

## 0.2.73

- Capture a runtime model block with `RKPPLModel(main; mod, bindings)` and
  a complete submodel definition with `RKPPLSubmodel(def; mod, bindings)`.
  Each definition can supply its own helpers, kernels, constants and nested
  submodels without installing names in a module. The captured models
  support `merge`, and literal docstrings on a submodel and its declarations
  keep their source locations.
- A keyed generated query (`prepare_generated(bound[, names]; keyed = true)`)
  of a captured model lowers it again with the same bindings.

## 0.2.72

`prepare_generated(bound[, names]; keyed = true)` is the keyed form of the
generated query. It draws the generated `Normal` sites the selection reads
inside the RK program, with ReactiveKernels' counter-based random numbers.
`q(u, keys, position)` takes one `Int64` key per site, a vector of keys for a
site directly inside one `@plate` (one per member), and the draw's `Int64`
position. Entry `j` of a site is `location + scale * random_normal(k, j - 1)`
with `k = random_fold(key, position)`. `q(U, keys, positions)` draws one
column of coordinates per position. `keyed_sites(q)` lists the sites in key
order. `cpp_source(q)`, `cpp_entry(q)` and `entry_data(q)` give its C++
entry, which takes the keys and the position after the data. Any other law
is refused when the query is prepared, naming the site and its law. So are
sites of nested plates and recurrences. The RNG form is unchanged.

## 0.2.71

`KernelBuildCache` documents and tests how to reuse one construction across
values of a number that a Julia function's call receives: bind the number as
data. With `c = f(loc)`, builds over any `loc` of one type share the stored
construction, including one kept in a package image, and their samplers share
one preparation. A number written in the model, as in `c = f(45.9)`, stays part
of the program, so a build over another number constructs its own. Behaviour is
unchanged.

## 0.2.70

An operator broadcast written in function form reads as its dotted operator
everywhere: `(-).(x)` is `.-x` and `(+).(a, b)` is `a .+ b`, as in Julia.
Before, a law refused the function form of an operator over a model value, as
in `t .~ Exponential.(w .* exp.((-).(eta)))`, unless a definition named the
result first. BayesianRegressionModels 0.3.17 and later write a model value's
negation this way.

## 0.2.69

`entry_data(plan; derived = false)` gives the data of any binding, each value
under the name the caller passed it by, without building the model. The
documentation now says so. Use it to list or describe a model's data instead
of reading `plan.columns`, which also holds computed values and holds a number
`s` as `_rkppl_value_s`.

`entry_data(plan; derived = :binding)` is new. It gives the data, then what
binding computed from them, and does not build the model either. The default
also prepares values such as normalizer sums, which can take seconds.

Two results of `derived = false` change:

- A model with integer parameters lists its data. The call used to refuse it
  with an error about C++ entries.
- A `missing` observation is `missing` in the record. It used to be the number
  1, which reads as observed.

With `derived = true`, the default, both kinds of model are still refused.

## 0.2.68

A `plate(...) do` written in a model or submodel body is refused when the
model is lowered (when it is bound, before `build_kernel`), in every spelling
that names ReactiveKernels' `plate`: the bare name, a qualified or aliased
path (`ReactiveKernels.plate`, `RK.plate`), a `GlobalRef` and the function
itself spliced into the source. The
`SurfaceLoweringError` names the body (`the model` or ``submodel `name` ``)
and the replacements for this retired form: indexed `@plate for` statements
with explicit arrays, or a caller-owned `ReactiveKernels.@kernel` function,
which keeps its own `plate(...) do`. Before, a qualified spelling built and
failed only when evaluated, with a `MethodError` from a generated closure (a
`CppEmissionError` from `cpp_source`); the bare name failed binding with
`unsupported expression head do in an array expression`; and a `GlobalRef`
lowered as a generated plate column. A function of another module that is
also named `plate` (`Helpers.plate(xs) do x … end`) stays an ordinary
do-block call. `test/test_retired_constructs.jl` checks each spelling in both
bodies, inside a `@plate for` cell and as a panel draw.

## 0.2.67

`factor_support` documents and tests a tighter bound that holds since 0.2.57,
the first release on ReactiveKernels 0.2.50 or later. A ragged cell's block is
left out when the cell passes a view of it to a Julia function that provably
never uses that argument, such as a caller's `logjac` that returns a constant.
This also holds through a forwarding wrapper whose target the binding fixes.
Values and gradients are unchanged. The support stays an upper bound: eager
reads of other arguments, copies, reads inside branches, ambiguous or run-time
dispatch, and Base, Core or generated callees still count every coordinate the
view could reach.

## 0.2.66

`prepare_sampler(plan, initial; backend = nothing)`, and the form that takes
a build, prepare the log density without a gradient. The result is a
`SamplerQuery` that LogDensityProblems sees as a `LogDensityOrder{0}` target:
`dimension` and `logdensity` work, no AD package has to be loaded and no
gradient is compiled. Use it for a gradient-free sampler, a check at a fixed
point or a density benchmark. Before, the call threw an internal
`MethodError`. `backend` stays a required keyword. Asking such a query for a
gradient throws an `ArgumentError`, as do `retain`, `warm = true` and
`native_forward_batch = true` without a backend. `prepare_smc` and
`prepare_joined_windows`, which use the gradient, refuse `backend = nothing`
with an `ArgumentError` that says so.

## 0.2.65

A law can add a single data entry to a sampled scalar `m`, either inline or
through a named definition.

- In `y .~ Normal.(M[1, end] .+ m, 0.8)`, every observation uses the last
  entry of the first row. The data matrix can have any size that admits
  that read. Binding used to require its axes to broadcast with `y`.
- With `k ~ Categorical(w)`, `y .~ Normal.(centers[k + 1] .+ m, 0.8)` reads
  the entry after `k` whether `k` is sampled or observed. Lowering used
  to refuse this expression even after the suggested `r = centers[k + 1]`.

## 0.2.64

An authored comprehension reaches ReactiveKernels as written. Before, every
untyped `[value for x in itr]` outside a `@scan` was compiled as
`map(x -> value, itr)`, and every other untyped comprehension as
`Base.collect(generator)`. A typed comprehension assigned to a name
(`q = Float64[1 - h[c] for c in 1:n]`) or computed from data alone was
refused. Now `[…]` and `T[…]` compile as written, with Julia's values and
gradients. ReactiveKernels' `prepare_nonallocating`
fills one reused buffer for a comprehension of numbers over ranges or dense
vectors (ReactiveKernels 0.2.18 and later), so with ReactiveKernels 0.2.54 the
gradient of a model reading `q = [1 - h[c] for c in 1:n]` allocates nothing,
where the `map` it became allocated its result on every gradient. A
comprehension of data alone (`[Float64(i)^2 / n for i in 1:n]`, `T[…]` too)
evaluates at binding, as a generator of data does. A comprehension written
inside a law argument (`y .~ Normal.([v[i] - d[i] / 2 for i in 1:n], 1.0)`,
`T[…]` too) is read as its named definition is, as a module call there is.

## 0.2.63

A scalar `@plate` assignment such as `v[i] = mu[i] + c` accepts a number
computed by a data-only call, even when `c` also appears in a broadcast
such as `x .- c`. Binding checks the computed or frozen result and still
asks for `c[i]` if the call returns a vector.

## 0.2.62

- Weighted `prepare_query` now keeps a frozen alias independent of its live
  source when reusing a graph built before freezing. For example, with
  `m = prior_x` and `m` frozen, the prior can use the saved `m` while the
  likelihood uses current `prior_x`. Changing aliases still raises an error
  if switching graphs would discard caller edits.

## 0.2.61

- C++ export uses `ReactiveKernels.cpp_data_split` to find work that depends
  only on data, including work inside submodels and called kernels. The data
  entry prepares basis matrices, frequency and index arrays, group counts such
  as `length(levels(g))`, Dirichlet terms and likelihood normalizer sums once
  per data set. The sampler, its gradient and other entries take the prepared
  values as constant inputs.
- **Breaking:** Regenerate C headers and bindings together. Models with
  these values can now have a `want = :data` entry and additional fields in
  `entry_data` and C signatures. After the values computed at binding,
  prepared fields follow the graph order from `cpp_data_split`. Call the data
  entry once per data set and pass its results to the other entries.
- `entry_data(plan)` now builds the program, reusing the private build on
  retained `@rkppl` models. Pass `entry_data(built, plan)` to use an existing
  build or `derived = false` to get the raw data without building.

## 0.2.60

Preparing a gradient now refuses an AD backend that calls the model with
numbers of its own, such as dual or tracked numbers, with an `ArgumentError`
that names the backend and one that works. Before, `prepare_sampler` returned
a query and its first gradient call threw a `MethodError` of an internal
check. This holds for every function that prepares a gradient from a backend:
the sampler, query, cell, partition, cell-factor, Gibbs and SMC window
preparations, and both parts of a `SecondOrder`. `AutoEnzyme` and
finite-difference backends work as before. To check a reverse-mode gradient
independently, prepare a second one with `AutoEnzyme(; mode = Enzyme.Forward)`.

## 0.2.59

`prepare_generated(bound, names)` now checks for sampling declarations only
at sites the requested quantities need. You can draw a coefficient without
simulating a joint response that depends on it. Requesting the response or
a quantity that reads it still requires a generation law.

## 0.2.58

`marginalize(plan, :z)` sums finite integer parameters out of a bound plan,
the result of `model(; inputs...) | (; y)` or of `from_wren`, as
`marginalize(model(; inputs...), :z) | (; y)` does: the same density,
gradient, layout, `:pointwise` terms and recovered assignments, and observing
other data keeps the marginal. Before, every bound plan was refused, so a
translated Wren mixture needed a round trip through `rkppl_source` and
`@rkppl` before its assignments could be summed out. A linear-Gaussian
recurrence is still rewritten before lowering and needs the model or binding,
as do the `predictive` and `filtered` keywords; on a bound plan they are
refused with that instruction, as is a name that is not a free integer
parameter of the plan.

`initialize_gibbs` starts its warm-up kernel at the supplied `u0` with a unit
diagonal scale, as the SMC pilot does. Before, it ran Pathfinder from `u0` on
the continuous conditional of the initial integer state, which the first
sweep replaces, and started from a Pathfinder draw.

The new example page "Dirichlet process mixture" fits a truncated
stick-breaking mixture with its labels summed out (`@scan` weights,
`marginalize(model, :z)`, WarmupHMC's quorum completion sampler) and recovers
the number of occupied clusters, co-clustering probabilities and the mass in
the last stick; `test/test_dirichlet_process_mixture.jl` checks its density
against plain Julia and against every assignment of a short series, its
Enzyme gradient against central differences, and that `K` and the number of
observations change no generated code.

## 0.2.57

When a sampled parameter falls outside its law’s domain, a truncated
density now returns `-Inf` and contributes zero to the gradient. For
example, `truncated(Chi(nu), lo, hi)` at `nu <= 0` and a truncated
`Weibull` with nonpositive shape or scale could throw a `DomainError`
or return `NaN`. Scalar and array priors, scan steps and observations
now skip the interval probability when the base density rejects the point.
Exporting guarded truncations with `jax_source(...; float_type = Float32)`
requires ReactiveKernels 0.2.52 or later.

## 0.2.56

**Breaking:** When a requested value is a generated quantity of the current
binding, `prepare_query` now raises `ContractValidationError` and shows how to
draw it with `prepare_generated`. Code that catches `KeyError` for that case
should catch `ContractValidationError` instead. Unknown names in a tuple still
raise `KeyError`.

## 0.2.55

- A statement that reads a name before the model assigns it is refused again
  when `conditioned` names it, as Julia's `UndefVarError` would be (decision
  `1c6l3c5`): `ys ~ LogDensity(f, m)` above `ys = log.(raw)` with
  `conditioned = (:ys,)` fails with "reads `ys` before line … defines it".
  From 0.2.10 to 0.2.54 that model lowered and observed `log.(raw)`, as if the
  assignment came first. A conditioned name that the model only declares with
  `~` or `.~` is still an input before it has a value, as in
  `@plate for i in eachindex(y)` with `y[i] .~ …` (0.2.10).

## 0.2.54

For `v[i] ~ law(n[i])` inside a plate, `merge(model, (; var"v.tau" = taus))`
and `model(; n, var"v.tau" = taus)` now pin the local `tau` in every cell.
Supply the column as it appears in a draw, with one entry per cell. A ragged
local takes one array per cell. Nested paths such as `var"v.s.t"` work too.
Each entry replaces the declaration in that cell, removing its density,
coordinates and Jacobian. This gives the same model as
`merge(model, :(v[i].tau = taus[i]))` with `taus` supplied as data.

A pin on a variant, including `merge(outer, (; var"s.t" = 0.7))`, supplies
the same value to every call of the variant. A model pin of the same path
takes precedence. Model pins require a vector. Binding checks its length
against the cell count.

`to_wren` and `wren_source` now name and reject a model's own pin, condition
or replacement of a submodel local. Export reconstructs each call from its
definition and could silently lose the model's changes, leaving a pinned
local such as `k.b` free. A variant's own pin remains part of its definition.

## 0.2.53

`restore_draws(f, names)` documents its result for a definition that returns
a custom Julia struct: a vector of objects, alone or alongside numeric draws.
Each retained draw owns its object, including any arrays it contains. This
is guaranteed since 0.2.43, which requires ReactiveKernels 0.2.44 or later.
It relies on the struct batching added in ReactiveKernels 0.2.41; older
ReactiveKernels releases raise an `ArgumentError` for such a definition.

## 0.2.52

`generated_sampled_sites(source)` lists the generated draws in author order,
including omitted responses and dotted submodel sites. It excludes definitions
so callers can reuse the draws and recompute only the outputs they need.

## 0.2.51

`authored_roles` now lists every observed column of a joint response in
authoring order. For example, `eachrow(hcat(y1, y2))` contributes both
`:y1` and `:y2` to `observed` before and after binding data.

## 0.2.50

`generated_dependents(source, sites)` lists which generated quantities
read one or more specified draws. It follows both definitions and later
draws without running the generator. Names follow the author order and
submodel paths of `authored_roles`.

## 0.2.49

When a model defines `rate = exp.(eta)` and observes
`count .~ Poisson.(rate[group])`, the likelihood now reads `eta[group]`
on the log scale. A log rate of −800 keeps its finite contribution for a
positive count. Overflow of the rate or a positive infinite log rate gives
a log density of `-Inf`. Queries for `rate` still return the exponentiated
values. The same indexing rule applies to other supported elementwise
inverse links, including `logistic.(eta)` for Bernoulli probabilities.

## 0.2.48

- `ReactiveKernelsPPL.point_estimate(plan, Optim.LBFGS(); initial, objective=:map)`
  fits named parameters on the model scale and returns the log score and
  original solver result. Use `:mle` for likelihood alone. Both the estimator
  and `prepare_query` / `prepare_query_ad` accept prior and likelihood weights
  such as `(prior = 1.0, likelihood = 2.0)`. These scores omit the sampler's
  log Jacobian.

## 0.2.47

- With `prepare_generated(bound; with_logdensity=true)`, each call returns
  the usual draw under `values` and the joint log density of the choices
  it sampled under `logdensity`. Selecting output names still counts each
  newly drawn dependency once. The default result and fitted density stay
  the same.

## 0.2.46

Freezing an alias such as `m = prior_x` now keeps the saved `m` when new
data changes `prior_x`. Other uses of `prior_x` see the new data.
`prepare_query` and `prepare_sampler` can reuse the fit build. For direct
`ReactiveKernels.prepare`, use `build_kernel` on the frozen binding and
pass its columns and frozen values. Apply graph edits to that build.

## 0.2.45

- For flat responses such as `y .~ MyLaw.(a, b)`, `prepare_predictive` and
  `predictive_draws(fit, rng)` use the caller's `sampling_draw(rng, d::MyLaw)`
  method. The constructor can take shared or entry-specific numeric arguments.
  `predictive_laws` returns the caller's laws.

## 0.2.44

When a prediction design omits `y`, a plate over `eachindex(y)` now binds
`y[i] .~ Normal.(loc[i], width)` with a named shared scale just as it does
with a literal scale. The scale column follows the row count inferred from
`loc`, including when rebinding a fit to a different number of rows.

## 0.2.43

When Julia shape checks run a positional child `@kernel` in a retained
`@plate`, the first ordinary query preparation can reuse matching pure
data-only calls and gathers. Sampled inputs stay live. Each `bind_data`
starts fresh. This requires ReactiveKernels 0.2.44 or later.

## 0.2.42

`prepare_generated` and `prepare_prior` now resolve bare `mean(x)`, `std(x)`
and `var(x)` when drawing from live data, including inside plate cells.
Rebinding uses the new column unless the definition was frozen.

## 0.2.41

`jax_source(built, plan; cells)` now reads matrix locations and log-scales
stored as one flat row per plate member. It checks both dimensions of each
matrix and packs the entries in Julia column order, including when members
have different column counts. This fixes an `IndexError` when evaluating a
chart whose log-scale broadcasts over a prepared matrix.

## 0.2.40

`jax_source` now exports dotted array draws inside a plate whose distribution
arguments read sampled values at the current index. For example, the scale
in `beta[i][1:2] .~ Normal.(0.0, [1.0, r[i]])` can depend on a draw `r[i]`.
The draw's dimensions still come from data. Both plain and charted models
recompute the arguments when the parameters change.

**Breaking:** When a latent plate iterates over an observation axis such
as `eachindex(y)`, the exported `prepare_data` now derives the plate length
from `y`. If you supplied the internal `_rkppl_cells_<name>` argument for
that axis, omit it when you regenerate the module.

## 0.2.39

`prepare_generated` and `prepare_prior` now use frozen definitions for
distribution arguments and array dimensions. A saved fit can omit training
inputs used only by those definitions, even when selecting a single site
inside a submodel. Binding checks broadcast dimensions against the same
frozen values when replacement data is present.

## 0.2.38

- Moves the `ReactiveKernels` and `ReactiveKernelsDistributionKernels` source
  pins across `Project.toml`, `test/Project.toml` and `docs/Project.toml` from
  `ce6167a7e` (RK 0.2.25 / DK 0.1.35) to `1a1d12b4d` (RK 0.2.30 / DK 0.1.36) and
  raises the `ReactiveKernels` 0.2-line compat floor to `0.2.27` (`0.1.694`
  stays compatible on the 0.1 line).
- With `ReactiveKernels` 0.2.27, `prepare_sampler` with default bound
  least-squares statistics keeps the authored product for lazy or custom
  `AbstractMatrix` designs (and their adjoints) without calling `getindex` or
  densifying, while array-backed designs keep least-squares statistics.
- Also brings in `ReactiveKernels` 0.2.26 (eliding proved-safe JAX domain
  checks through copies and products under scale guards), 0.2.28 (construction
  and gradient-preparation invalidation immunity when packages add `Base`
  methods) and 0.2.29–0.2.30 / `ReactiveKernelsDistributionKernels` 0.1.36
  (C++ `sign(x)`, Normal log-scale far tail and `enumerate`/`get!`
  first-position dictionaries).
- Updates `test/test_custom_bound_arrays.jl` to exercise linear-Gaussian
  `prepare_sampler` with default statistics enabled for both a zero-`getindex`
  custom operator and a tall linear adjoint, checking zero scalar reads and
  agreement of values and Enzyme reverse gradients against dense references.

## 0.2.37

`KernelBuildCache` again reuses construction instructions for direct calls
inside generated `@recipe` assignments. Each build uses the current Julia
function or child kernel, and a supplied input still takes precedence.

## 0.2.36

- A named design such as `X = hcat(A, x)` accepts data matrices alongside
  vectors, including when a submodel reads `X`. Each matrix contributes
  all its columns in order. Rebinding with a different width updates
  coefficients sized by `axes(X, 2)`.

## 0.2.35

- `frozen_values(bound, :X)` now saves a named matrix built at binding
  from `X = hcat(a, b)`. Rebinding can omit columns used only to build
  `X`. A column also read directly still takes its current value, including
  when passed to a prepared query at each call.

## 0.2.34

- Lowering now recognizes a named matrix such as `X = hcat(a, b)` when
  its only use is a data-only call in a broadcast predictor. For example,
  `center = center_of(X)` can supply the scalar offset in
  `mu = center .+ beta .* x`.

## 0.2.33

- `ReactiveKernelsPPL.fit(rng, plan; chains=4)` runs WarmupHMC and keeps
  the conditioned model with the sampler results and completion report.
  `restore_draws(fit, (:name,))` reads parameters and definitions by name.
  `predictive_draws(fit, rng)` simulates responses. Both preserve the
  original chain indices and draw counts.

## 0.2.32

Binding preserves the observation axis of a data-only broadcast nested in
a parameter-dependent column. For example, `m = v[1] .* hypot.(loc, x)`
now computes the inner broadcast once per binding and uses it for each draw.

## 0.2.31

- Fixed a binding error for dotted observations such as
  `y[i] .~ LogDensity.(score, mu[i], scale)` inside a `@plate`. Shape checks
  preserve the constructor's module and still check each argument against
  the observation's axes.

## 0.2.30

Queries from `prepare_generated` accept
`member_rng = (site, i) -> streams[site][i]`. Giving each plate member its
own stream keeps its draws reproducible when another member's array changes
length. Omit the keyword or return `nothing` to use the shared stream.

## 0.2.29

- A submodel may sample an omitted, unconditioned response argument with
  `~` or `.~`. For example, with `members[i] ~ sensor(x[i], y[i])`,
  `prepare_generated(bound, (Symbol("members.z"),))` can draw a local `z`
  without `y` when its dependencies are available. Conditioning on `y`
  still retains the fitted parameters.

## 0.2.28

- Lowering now reports an undefined name required by a generated statement
  and identifies the quantity that reads it. Binding checks the known axes
  of a generated `.~` against its declared dimensions.
- **Breaking:** When a generated quantity fails at draw time, for example
  because of a negative scale, `prepare_generated` now raises `ArgumentError`
  with the quantity's name and Julia's original message. Update code that
  catches the original exception type. A plate or scan reports the arrays
  it draws together. Checks that depend on the draw stay at draw time.

## 0.2.27

`prepare_generated` accepts `ReactiveKernelsPPL.RetainedRows` at a generated
`eachrow` site. Keep selected columns of matching rows and draw the others
conditionally under a multivariate normal or Student-t law. New rows get
fresh joint draws. Partially retained Student-t rows use fitted variance
weights.

## 0.2.26

- Fixes kernel construction for a full response with a computed, identity-linked
  scale, including Beta regression with a concentration returned by a submodel.
  Only indexed responses check whether a plate already selected the requested rows.

## 0.2.25

Model values accept filtered and nested comprehensions again. For example,
`[x[i] for i in 1:n if i > 1]` skips the first entry and
`[x[i] * x[j] for i in 1:n for j in 1:i]` returns a vector in Julia's
iteration order. A generator passed to a function stays lazy, so the
function can stop without evaluating the remaining entries.

## 0.2.24

The C++ sampler now reads `levels(g)` from plain numeric input vectors at
run time. A grouped effect such as `z[1:length(levels(g))]` can use
the same entry when the labels or the number of groups change.

## 0.2.23

- Mixtures of `Normal` components now promote integer and `Float32`
  locations, scales and observations at the density call. A marginalized
  integer can supply a component's location while retaining its integer
  type in posterior states and draws.

## 0.2.22

`build_kernel` now accepts a model input named `subject` when a repeated
submodel observes ragged arrays. When several distribution parameters
varied by group, the generated code used `subject` for an intermediate
result and ReactiveKernels rejected the assignment.

## 0.2.21

- Moves the `ReactiveKernels` and `ReactiveKernelsDistributionKernels` source
  pins across `Project.toml`, `test/Project.toml` and `docs/Project.toml` from
  `c647c342` (RK 0.2.22 / DK 0.1.34) to `ce6167a7e` (RK 0.2.25 / DK 0.1.35) and
  raises the `ReactiveKernels` 0.2-line compat floor to `0.2.24` (`0.1.694`
  stays compatible on the 0.1 line).
- With `ReactiveKernels` 0.2.24, `prepare_sampler`'s default non-allocating
  mode reads a read-only row slice inside an array-valued `@plate` cell in
  place wherever copying it would allocate per cell (such as a row of
  `transpose(...)`), while keeping the single reused cell buffer for a dense
  matrix row read from outside the cells (zero per-cell allocation). Nested
  cell programs are inspected via `code_expr(q.kernel; cells = true)`.
- Updates `test/test_readonly_cell_slices.jl` (`channels`) to inspect nested
  cell programs via `code_expr(q.kernel; cells = true)` and cover both the
  allocating (transposed) in-place path and the dense reused-buffer path.

## 0.2.20

**Breaking:** `@generate` is removed, and a model's generated quantities come
from its activity analysis. An author does not mark them: whether an
unobserved sampled site is a parameter or a generated quantity follows from
the program, never from an annotation. `@generate` was added in 0.1.265
without that design being approved. A model that still contains `@generate`
fails when it lowers.

The rule is StanBlocks'. An observation is a sampled site the caller
conditions on. A likelihood term is an observation's law, a law on a value
another statement gives (a density factor), or a `restricted(...)` whose mass
moves with a value the model samples. A site whose value reaches a likelihood
term through any chain of values is a parameter. A site that reaches none is
a generated quantity, and so is a definition that reads one. A generated
quantity has no sampler coordinate and no density, and the density and its
gradient compute nothing of it. The analysis is one pass over the program
when it lowers.

A caller-owned law is a distribution when it supplies `sampling_draw`. One
that supplies `sampling_geometry` and no `sampling_draw` is a density only:
nothing says its mass stays put when its arguments move, so a site under it
stays a parameter and its density a likelihood term, as before this version.
A law without a geometry is no latent's law: an unread site under it is
generated, and only a draw that asks for it fails.

What changes for an existing model:

- **A response the call omits is drawn, not fitted.** `m(; x)` without `y`
  kept the parameters `y` reads as coordinates, with an absent observation.
  Now nothing reaches a likelihood term through an unobserved `y`. With
  nothing observed the model has zero coordinates and `prepare_generated`
  draws everything (StanBlocks' fixed-parameter case). To keep the
  coordinates of a fit without the response's values, condition on the
  response without a value (`conditioned = (:y,)`).
- **An unobserved site that no observation reads leaves the sampler.** A
  replicate `yrep .~ Normal.(mu, sigma)` or a new group's effect was a
  parameter with its prior as density. `prepare_generated` now draws it at
  each parameter draw, and `coordinate_names`, the layout and the sampler's
  dimension no longer hold it.
- **A latent `marginalize` names that reaches no likelihood term is drawn,
  not summed out.** Its sum is 1, so the density is the same, and
  `prepare_generated` draws the latent. `marginalize` then has nothing to do
  for that name and says nothing.

`prepare_generated(bound)` prepares the generated quantities. `q(u, rng)`,
or `q(draw, rng)` with a constrained NamedTuple, returns each one under its
authored name at that parameter draw, drawn in dependency order and once per
`@plate` cell. Sampled sites are named as a layout names them: a submodel
call is the record of its sampled locals, and a recurrence's sampled values
stand under the layout's array names. A generated draw therefore packs into
the layout of the same model with its response observed
(`unconstrain(layout, draw)`). A `draw` that also names generated sampled
sites supplies them: the query reads them, draws the others and recomputes
every generated definition, which carries a draw to another design.

`authored_roles(bound)` is new. It returns `(; observed, fitted, generated,
unreached)`, each authored name once, without building anything.

Draws cover more programs. A `@scan`, at model level or in a `@plate` cell,
is drawn as the loop it states, by `prepare_prior` too, which refused it
before. A restriction whose mass is a constant draws from the truncated law.
A `prepare_prior` program printed by `code_expr` takes `(rng, inputs)`.
A bare name a `@plate` cell samples and that no likelihood term reads is the
cell's own draw, one per cell (`e ~ Normal(0, 1)` then
`yrep[i] = mu[i] + e`). A cell's bare law that a term reads, or that names a
value the model holds, is refused as before.

`bind_data` binds a program that reads no input without any column. It
refused empty columns before. A site conditioned without a value is then an
observation without a value.

An omitted response is drawn from the law its density states. The count laws
(`Poisson`, `NegativeBinomial`, `NegativeBinomial2`, `BetaBinomial2`,
`ZeroInflatedPoisson`, `ZeroInflatedBinomial`, `HurdlePoisson`),
`InverseGaussian`, `VonMises`, `CircularVonMises` and the fused heads
(`PoissonLog`, `BernoulliLogit`, `BinomialLogit`, `NegativeBinomial2Log`,
`GammaLog`, `BetaLogit`) now have a draw. A `censored` response draws the
clamped value, and a weight changes no draw.

A site whose law has no draw lowers, and the draw that asks for it fails with
the site's name: an improper `Flat()` or `ICAR` law, and a `CategoricalLogit`,
`OrderedLogistic`, `Ordinal`, `Multinomial`, `MixtureModel` or
`interval_censored` response. A `draw` that supplies the site's value does
not ask. `prepare_generated(bound, names)` prepares only the generated
quantities `names`: it returns those and draws only what they read, so a
site without a draw that they do not read does not stop them.
`prepare_prior` draws every site and refuses when it is prepared, as before.

## 0.2.19

- Moves the `ReactiveKernels` and `ReactiveKernelsDistributionKernels` source
  pins from `f7d0a83d` (RK 0.2.5 / DK 0.1.32) to `c647c342` (RK 0.2.22 / DK
  0.1.34) across `Project.toml`, `test/Project.toml` and `docs/Project.toml`,
  and raises the `ReactiveKernels` 0.2-line compat floor to `0.2.15` (`0.1.694`
  stays compatible on the 0.1 line).
- On the ReactiveKernels 0.2 line, JAX export now covers per-member data
  matrices `L[i]` with differing column counts, `transpose(z)` / `z'`, and
  matrix products on either side of a plate-cell matrix draw (RK 0.2.7;
  restores `MEMBER_CORRELATED` in `test_jax_matrix_cells.jl`), hoists shared
  scalar rules such as `loggamma` behind per-entry Student-t guards (RK
  0.2.11), keeps compact padded row sums when a cell runs a domain check (RK
  0.2.15), and also picks up RK 0.2.6–0.2.22 and DK 0.1.33–0.1.34 (including
  linear `prepare_query` on definition chains, nested-arm hoisting, prepared
  kernel calls in JAX, non-allocating comprehension buffers, `cpp_data_split`,
  C++ `cumsum` / `logsumexp`, and zero-trial `Binomial` / `BetaBinomial`
  fast paths).

## 0.2.18

Inverse links written inside dotted `@plate` observations (for example
`counts[i] .~ BetaBinomial2.(trials[i], logistic.(argeta[i]), 5.0)` or
`y[i] .~ Normal.(mu[i], exp.(log_sd[i]))`), as well as auxiliary inverse links
and compound `Gamma(alpha, exp(eta) / alpha)` /
`Beta(logistic(eta) * phi, (1 - logistic(eta)) * phi)` spellings in plate
cells, now fold into the law's link-space ports (`logit_mu`, `log_rate`,
`log_scale`, etc.) instead of materializing the link in an opaque plate column
(snag `per-row-logit-li-5719e8c2`). Before, dotted `@plate` cells kept
`IdentityLink` and materialized `_ppl_logistic.(argeta[i])` into a per-row
vector before calling the probability-space density, losing precision around
`eta = 30`, returning `-Inf` with a wrong gradient from `eta = 36` onward, and
allocating one vector per row on every evaluation. Julia semantics are
preserved: an undotted scalar-only link (`logistic`, `normcdf`, `cexpexp`) on a
non-scalar value inside a dotted cell is still refused, and undotted `exp(M[i])`
on a matrix is left as matrix exponential.

In addition, `PPLGeneratedModels._ppl_logistic(x::Real)` now uses a lazy sign
branch instead of `exp(-log1pexp(-x))`, so Julia infers `foldable = true` and
`nothrow = true` and `ReactiveKernels` composes materialized cell broadcasts
such as `Normal.(logistic.(argeta[i]), 1.0)` lazily without per-row vector
allocations, while keeping finite Enzyme Reverse gradients on both tails.

## 0.2.17

`Base.merge` no longer moves an added statement above a statement that defines a
name it reads:

- Adding an observation of bound data that reads an earlier base statement or
  submodel call — such as `v ~ law(n, w)` followed by an overlay adding
  `w .~ Normal.(v.gw, 1.0)` (or an indirect chain, `@plate` or `@scan`
  observation) — keeps the observation after the definitions it reads instead of
  hoisting it in front of `v ~ law(n, w)` and failing definition-before-use.
- An added declaration that reads only earlier inputs still moves immediately
  before its first use, and a true cycle on a non-data name is still refused at
  lowering.

## 0.2.16

Data-only definitions in `@rkppl` that return a structured or custom read-only
`AbstractArray` / `AbstractMatrix` (for example a lazy linear operator whose
storage is `O(n + M)` and whose `*` / `LinearAlgebra.mul!` action avoids dense
`n × M` materialization) now keep their concrete type and storage through
`bind_data`, `entry_data`, `frozen_values`, and `prepare_query(...; inputs=...)`
instead of being densified to `Matrix`/`Array`:

- `_bound_column_value` preserves non-dense `AbstractArray` values (and
  wrappers over them such as `A'`) verbatim, matching caller-supplied columns
  in `bind_data`, while still normalizing `BitArray`, `AbstractRange`, and
  dense-`Array`-backed view/reshape/permute/reinterpret/adjoint/transpose
  wrappers to dense `Array`s.
- Column and cell missing-value checks (`_validate_columns`,
  `_validate_response_cell`) short-circuit when `!(Missing <: eltype(col))`,
  eliminating the `O(n × M)` `getindex` scan on non-`Missing`-typed bound
  arrays (both data-only definitions and caller-supplied columns).
- `prepare_query(...; inputs=...)` compares re-evaluated non-dense
  `AbstractArray` values by type, size, and fields (`_same_shape` /
  `_same_derived_value`) without calling elementwise `isequal`/`getindex`.

## 0.2.15

A dotted call of a submodel is Julia's broadcast of the call (todo
`0c906cu`): `y .~ sm.(x, s)` is `y[i] ~ sm(x[i], s)` for each `i`. It
lowers as the `@plate` spelling `@plate for i in eachindex(y); y[i] ~
sm(x[i], s); end`, so it has that spelling's program, coordinates, values and
gradients, and the program does not grow with the number of entries. An array
argument, also an array expression such as `x .* 2`, supplies entry `i`; a
number or scalar datum is shared by every call; `Ref(v)` passes `v` whole; and
keywords are passed unchanged, since Julia broadcasts no keyword argument.
Each call owns its locals, read as `y[i].b` with coordinates `y.b.1`, `y.b.2`,
…. The calls run over the entries of an observed left side, else of the first
array argument, and with neither, `z .~ sm.(1.0)` is the one call
`z ~ sm(1.0)`. The same holds in `@generate` and in a submodel body called as a
latent (`w .~ inner.(x)` in `z ~ outer(x)` gives `z.w.b`). Before, every dotted
submodel call failed with "calls submodel `sm` with `=`".

Binding refuses an array argument whose size differs from the axis, where
Julia's broadcast throws a `DimensionMismatch`, and an array with one entry,
which Julia's broadcast would repeat for every call. Lowering refuses, with the
spelling to use: an argument whose shape the model does not show (pass
`Ref(v)` or write the plate), `y ~ sm.(x)` without the dotted tilde, an indexed
left side, a dotted call inside a per-cell call's body, and a stream call
`y ~ outer(x)` whose body returns a broadcast of calls (as for a body that
returns a nested stream call). `to_wren` and `wren_source` do not translate a
dotted submodel call yet: they refuse it with a `TranslationError` naming the
`@plate` spelling, whose calls translate when they are latent.

A per-cell observation submodel may end in a plain scalar draw
`yy ~ Normal(m, sc)`, as a hand-written cell `y[i] ~ Normal(x[i], s)` does.
Before, `y[i] ~ sm(x[i], s)` on data `y` required the dotted
`yy ~ Normal.(m, sc)`.

A submodel called inside an expression (`m = sm(1.0, s)`) now says that a
submodel call is a statement of its own, instead of describing it as a
binding with `=`.

## 0.2.14

`marginalize` of integer arrays whose elements are shared by several observations or latent-array entries.

- `marginalize(model, :z)` now sums out an integer array element by element whenever every density term reading `z` sums cells that each read one element of `z`, including elements shared across cells:
  - one element per row or column of a matrix response through broadcasting (`z[axes(y, 1)]`, `z[axes(y, 1), 1:1]`, `z[1:1, axes(y, 2)]`);
  - one element for all observations (`z[1:1]`, or `z[1:J]` with `J = 1`);
  - one element per group through a data index (`y .~ Normal.(mu[z[g]], s)`, `zg = z[g]; y .~ Normal.(mu[zg], s)`, `y .~ Normal.(z[g], 1.0)`, `z[levels(grp)]`, or `@plate for i in eachindex(y); y[i] ~ Normal(mu[z[g[i]]], s); end`);
  - a latent array whose prior reads `z` in any of these forms (`t[1:4] .~ Normal.(z, 1.0)`, `t[1:6] .~ Normal.(mu[z[g]], 1.0)`).
  Cost stays linear in cells and support size at runtime, with ordinary Enzyme reverse gradients, sequential `:pointwise` predictive factors, element posteriors in `prepare_discrete_latents`, element-sharing draws in `prepare_predictive`, and emitted JAX (`jax_source`) parity wherever `jax_source` translates the plate's ranks. Models with one observation per element keep the existing fused per-element fast path, and terms that couple several elements of `z` together (`sum(z)`, `z[g1] .+ z[g2]`, `z .+ z[g]`) remain refused.
- Nested integer gathers (`mu[z[g]]`, `zg = z[g]; mu[zg]`, `centers[z[g]]`) are now accepted in explicit and marginalized models alike, validating the outer data index against `z`'s axis and keeping runtime bounds checks on `z`.

## 0.2.13

Two reads of data at a position the program decides at run time now give
Julia's value; each was refused before, never computed wrongly.

- An observed integer indexes as a sampled one does. With `k ~
  Categorical(w)` conditioned on `k = 2`, `y .~ Normal.(centers[k], s)`,
  `centers[k] .+ m`, `r = centers[k]` and a declared array's `mu[k]` read
  entry 2, whatever law observes `k`. Before, binding refused them with
  "indexes by k, which reads a real-valued parameter". An observed `2.0` or
  `true` is no index in Julia, and binding refuses it with "is observed as a
  Float64, not an integer".
- An entry of data at a bound number's position, `v[n]` or `v[n - 1]` with
  `n` bound as an integer, reads as written in a law argument, as it already
  did in a definition. Before, lowering refused it ("does not read in a law
  argument yet"), and so it refused the definition `r = v[n - 1]` that its
  message suggested when `r` was read beside a sampled value (`r .+ m`).
  An endpoint beside the number, `v[end - n + 2]` or `v[begin + n - 2]`,
  reads its entry too, in a law or a definition; before, binding refused
  even the definition with "references unknown name end". Like the
  definition, an `n` that is no valid position raises Julia's own
  `BoundsError` or `ArgumentError` when the density runs.

## 0.2.12

A top-level `@scan` loop can end at a data expression, as a scan in a
`@plate` cell already could:

```julia
@scan begin
    h[1] ~ Normal(0, 1)
    for t in 2:length(y)
        h[t] ~ Normal(phi * h[t - 1], s)
    end
end
```

Julia evaluates the bound once, before the loop, so this model is the one
that defines `T = length(y)` above the scan and loops `for t in 2:T`: it has
the same coordinates, density and gradient, and binding checks the bound
as it checks a named length (an integer at least the number of seeds), with
the refusal naming the expression (todo `0sp3554`). Before, lowering refused
the expression and named that spelling. The same holds for a scan in the
body of a submodel called at top level, such as `ar1_errors(mu, sigma, phi,
time)` looping `for t in 2:length(time)`, and for a call that passes an
expression for the body's length argument.

A bound that reads what the scan itself writes, such as `length(h)` for a
latent trajectory `h`, is refused at lowering: before the loop `h` has no
value, which Julia reports as `UndefVarError`. An observed carried array is
data and has its length.

## 0.2.11

- A `@plate` cell may read an already-computed earlier entry of an output or
  per-cell latent defined earlier in the same plate:

  ```julia
  @plate for c in eachindex(adm)
      x[c] = b * adm[c]
      loc[c] = x[1] + x[c]
  end
  ```

  This covers constant, index-derived (`x[min(c, 1)]`, `x[max(c - 1, 1)]`),
  data-indexed (`x[g[c]]`), slice (`x[1:c]`), generator, cell `@scan`,
  density-factor, and observed-law (`w[c] ~ Normal(x[1], 1)`) reads, as well
  as chained outputs, shared cell locals, ragged array-valued outputs, and
  per-cell latents (`z[c] ~ Normal(b, 1); loc[c] = z[max(c - 1, 1)] + z[c]`).
  Lowering splits the non-recurrent producer into an earlier plate stage and
  enforces Julia's iteration order: reading a later entry errors instead of
  returning a value (at `bind_data` when unconditional and data-only, and on
  evaluation otherwise), while inactive lazy branches and empty plates do not
  throw. True recurrences (`x[c] = … x[c - 1] …`, `z[c] ~ … z[c - 1] …`, or
  a cell `@scan` feeding back into `x[c]`) remain refused and point to a
  top-level `@scan`.

## 0.2.10

Fixes to what `bind_data`, lowering, `merge` and `marginalize` accept.

- A data input may have any name. `bind_data` took some words RKPPL uses for
  itself as reads of an input of that name: laws and evidence kinds (`none`,
  `normal`, `gamma`, `beta`, `censored`), keywords (`dims`) and the labels of
  a model's statements (`Intercept`, `x_term`, `y_resp`). An unused input or a
  whole-value input with such a name was then checked as a column with one
  value per response row, and refused with, for example, `[none] column length
  2 ≠ the 5 rows of y`. The same input under another name bound.
- **Breaking:** for models whose density was wrong. A `@plate` cell that
  reads an entry of its own output other than its own is refused wherever the
  read stands. In

  ```julia
  @plate for c in eachindex(adm)
      x[c] = b * adm[c]
      loc[c] = x[1] + x[c]
  end
  ```

  the read `x[1]` gave the cell's own `x[c]`: the density was finite and
  wrong, and any position but 1 threw a `BoundsError` at evaluation. The same
  held for `x[min(c, 1)]` (refused before 0.1.421), for such a read inside
  the cell's `@scan` or an observed law's argument, and for a gather `x[g[c]]`
  in a cell that also calls a function on `c`. The refusal names the read.
  When computing `x` reads no other cell, read it in a later plate:

  ```julia
  @plate for c in eachindex(adm)
      x[c] = b * adm[c]
  end
  @plate for c in eachindex(adm)
      loc[c] = x[1] + x[c]
  end
  ```
- A `merge` edit can add a plate and then replace an output of one of the
  model's plates by a statement that reads it:

  ```julia
  merge(model, quote
      @plate for j in levels(g)
          factors[j] = tau[sg[j], :] .* L[sg[j]]
      end
      eachrow(c[levels(g), 1:K]) .~ MvNormalCholesky.(Ref(zeros(K)), factors)
  end)
  ```

  The added plate goes above its first read, as `merge` documents. It stayed
  at the end of the program, so from 0.2.0 the merged model was refused with
  "reads `factors` before".
- A `@plate` cell can assign a name that the model defines after the loop:

  ```julia
  @plate for i in eachindex(y)
      t = a + x[i]
      y[i] ~ Normal(t, s)
  end
  t = a * 3
  z ~ Normal(t, s)
  ```

  Each `t` is its own value, as running the statements in order gives. From
  0.2.0 the model was refused with "captured from the enclosing scope and is
  assigned".
- **Breaking:** for models whose density was wrong. A name that an inner
  `@plate` assigns is refused where the enclosing cell defines it above the
  loop and reads it below. Julia has one variable there and reads the inner
  loop's last value; RKPPL used the cell's own. At model level, a name defined
  above a loop that assigns it was already refused; the message now says
  "single assignment" and names both lines. Give the cell's value its own
  name.
- Two plates may use the same cell name when the second also has a
  `NamedTuple` field of that name (`p = (t = a, u = x[i]); t = p.t * p.u`). The
  field was renamed with the value, and reading it failed.
- `marginalize` of a scalar integer together with an integer array builds
  again: `marginalize(model, :a, :z)`. From 0.2.0 it was refused with "reads
  `_ppl_integer_elements`, which a later statement defines".
- A query that supplies a gathered value reaches every reader of it. With

  ```julia
  zg = z[g]
  mu1 = a .+ zg
  mu2 = b .* zg
  ```

  a query given `zg` used it in `mu1`, while `mu2` gathered the model's own
  `z[g]` again: a density that needs both was wrong, without an error. It
  happened to arithmetic that reads a gather which is also read elsewhere.
  Queries that do not supply `zg` give the same values as before.
- **Breaking:** for models whose density was wrong. Summing an integer array
  out (`marginalize(…, :z)`) gave a wrong density when several observations read the same element through
  broadcasting, such as one class per row of a matrix response:

  ```julia
  z[axes(y, 1)] .~ Bernoulli(0.3)
  y .~ Normal.(z, 1.0)              # `y` is a matrix
  ```

  Each observation was summed over a class of its own. Such a model is now
  refused, with that reason; `prepare_gibbs` can update `z`, which it refused
  before. The same holds for an array of one entry beside several observations,
  and where the prior of a latent array reads `z` this way. Models with one
  observation per element were and are correct.
- An integer array also sums out beside an undotted number, as in
  `y .~ Normal.(z .+ 2k, 1.0)`, which was refused. `prepare_gibbs` draws all
  elements of such an array at once instead of one after another.
- A comprehension over a tuple is a vector again, as in Julia:
  `v = [b * x for x in (2.0, 3.0)]`. From 0.2.0 it was a tuple, so `X * v` was
  refused, and `sum` of plate cells built that way threw a `MethodError`.
- A loop over some of the groups may use a vector as its location:

  ```julia
  @plate for j in 2:K
      y[j] .~ Normal.(theta[j], 1)
  end
  ```

  It threw a `DimensionMismatch` when the density ran, unless the location was
  computed in the loop.
- `lower_rkppl(model, design; conditioned = (:y,))` again accepts a design
  without `y` when the model reads `y`, as in `@plate for i in eachindex(y)`.
  This is how predictions are made before there are observations. From 0.2.0 it
  was refused with "reads `y` before its own statement defines it".
- A matrix built from one factor per level may be multiplied again, as in
  `F = sd[s[i], :] .* L[s[i]]; row = F * z[g[i], :]` with
  `L[k] ~ LKJCholesky(2, 1)` in a loop over levels. From 0.2.0 it was refused,
  because the check at binding took `L[k]` for a number.
- A law may read data at an integer parameter again:
  `y .~ Normal.(centers[z], s)` with `centers` as data. From 0.2.0 it was
  refused unless the model named the value first.
- `prepare_coordinate_conditional` reads matrix products from its cache again,
  and a `@plate` over the groups of a response at the moved group only. Both
  were recomputed whole for each trial value. One trial of a logistic
  regression with 4,000 rows and 200 coefficients takes 14 µs instead of
  62 µs, and one of a model with 1,000 groups 0.14 µs instead of 3.5 µs.
  Results are the same up to the constant that a conditional omits.
- `prepare_gibbs` accepts a parameter whose bounds read an integer parameter,
  as in `k ~ Bernoulli(0.3); x ~ Uniform(0, k + 1)`. From 0.2.0 it stopped
  with "`_ppl_int_x` is assigned twice".
- The refusal of a call that Julia does not define no longer says "takes an
  array here, and its argument is a number" where that is not the reason:
  `log.(x .+ 3)` over a column of text says that an argument is text, and
  `ifelse.(flag, x, 0.0)` over integers says that the condition must be `true`
  or `false`.

## 0.2.9

`to_wren` and `wren_source` pass a submodel's function the names its body
reads from its callers. An `@rkppl` body resolves a name it neither binds nor
takes in the calls around it, innermost first, then in the calling program
(§12). Its Wren function was passed only the submodel's arguments, so a body
such as `b ~ Normal(0, exp(w))` under a program that draws `w` translated, but
evaluating the model failed with ``UndefVarError: `w` not defined``. Each call
now passes each such name its caller binds as an argument after the
submodel's own: `c ~ reads_draw(w)` and `@wren function reads_draw(w)`. This
covers draws, definitions, data, call values, a plate's index and a cell's
local, reads at any depth (a call that binds none of the names passes them on
to the calls it makes), variants whose replacement reads them, and calls made
per plate cell. A read of a local of a call, `z.b`, is passed as that local
(`z_parts.b`), and `col[i].b` of the calls an earlier cell made as the column
`col_b`. A free name no caller binds is still read from the program's module.
The source of a model whose submodels read no caller's names is unchanged.

## 0.2.8

- Structural correlated Gaussian outcomes (`MvNormalCholeskyFam`) now recognize
  every proven lower-triangular Cholesky factor spelling (`Diagonal(sd) * C`,
  `diagm(sd) * C`, `sd .* C`, `C .* sd`, `C * Diagonal(sd)`, `C .* sd'`,
  `s * C` for a positive-support scalar `s`, bare `C`, `LowerTriangular(...)`,
  and inline `Ref(...)` expressions), data-sized scales (`sd[1:K]` with `K`
  bound as data alongside `LKJCholesky(K, η)`), and bound outcome matrices
  (`eachrow(Y)`) paired with either `eachrow(hcat(mu1, ...))` or a matrix mean
  (`eachrow(M)`).
- Matrix-mean correlated outcomes (`eachrow(Y) .~ MvNormalCholesky.(eachrow(M),
  Ref(L))`) emit one data-independent program shared across bindings with
  different `K` (no unrolling by `K`, zero per-row allocations under
  `prepare_nonallocating`, and matching `jax_source` emission). Factors that
  are not proven lower-triangular Cholesky factors, shadowed `Diagonal`/`diagm`
  bindings, and width mismatches keep the general density or fail closed at
  lowering/`bind_data`.
- `LikelihoodSpec` adds trailing optional `joint_outcomes` and `factor_kind`
  fields (defaulting to `nothing`, preserving corpus goldens for existing
  models).
- Translating a Wren model again reuses the preparation an earlier translation
  made. The translations of one `@wren` definition with the same `loops` and the
  same conditioned names share one owner, as the bindings of one `@rkppl` model
  do without a `KernelBuildCache`: a fresh [`from_wren`](@ref) of a model, or of
  another model of the definition with other data values or row counts, builds
  on the last build and shares its sampler and workflow-query preparation. A
  translation whose program or parameter count differs builds afresh. The owner
  lives as long as the definition.
- Preparing a query or sampler on a build no longer generates the build's
  program again to check it: the build records that its own binding generated
  it. The check for a possible `NumericalFailure` reads each compiled body, and
  each function the build defined for the model, once per world instead of on
  every preparation; an answer that read a mutable value is read again.

## 0.2.7

`jax_source` translates a plate cell's `y[i] ~ MvNormal(mu, Sigma)` or
`MvNormalCholesky(mu, L)` whose matrix differs in size between cells, such as
`exp(2log_sigma) .* A[i] .+ exp(2log_tau) .* J[i]` computed from per-cell data
matrices of sizes 3, 2 and 4. The module was emitted, but its `log_density`
raised `ValueError: Incompatible shapes for broadcasting` at every point
(todo `06xoazm`): such a cell holds the matrix packed, its entries in one
vector with its two sizes, and the density read that vector as a square
matrix. The density now reads the matrix at its sizes and gives the native
value, `-inf` where the matrix cannot be factored. A matrix whose sizes are
not the length of the cell's vector raises
`DimensionMismatch: MvNormal observes a vector whose length differs from the
sizes of its covariance` when the module runs (`factor` for
`MvNormalCholesky`), as native evaluation throws `DimensionMismatch`.
Tested with ReactiveKernels 0.2.5; the 0.1 line runs the same translation,
untested there.

## 0.2.6

`@generate` and prior draws read the values a fitted `@plate` defines. In

```julia
s ~ Exponential(1)
@plate for i in eachindex(y)
    mu[i] = s * x[i]
    y[i] ~ Normal(mu[i], 1)
end
@generate begin
    @plate for i in eachindex(y)
        yrep[i] ~ Normal(mu[i], 1)
    end
end
```

`prepare_generated` stopped with ``generation needs a value for `mu` `` for
every range, and so did `prepare_prior` for a model whose prior site reads
such a value (`w[1:n] .~ Normal.(mu, 1)`). A draw that reads a column of a
fitted plate now runs that plate's cell once for all the columns it reads,
one entry per cell in the range's order: a generated draw computes the
plate's definitions from the supplied parameters and reads its sampled
columns (`z[i] ~ Normal(m[i], 1)`) from them, and a prior draw draws those in
the cell too. Values chained through several cells, plates and definitions
between them are each computed once. A fitted plate's sampled cell local
(`t ~ …` without an index) has no value in a parameter draw, and a generated
draw that needs one is refused, naming it.

- A fitted plate's loop variable and its bare cell locals stay in its cell,
  as in a Julia loop. `@generate i = …` beside a plate over `i`, or a
  generated name equal to a cell local, was refused with "redefines a fitted
  or input name".
- A generated `@plate` cell that reads its own column other than as its own
  entry, `x[1]` or the whole `x`, is refused with the reason, as a fitted
  cell is; the refusal was "cyclic generation dependency".
- A function argument with the name of the definition it computes,
  `v = map(v -> v + theta, x)`, is no read of that definition; it was
  refused as a cyclic generation dependency.

## 0.2.5

`Distributions.BetaBinomial(n, α, β)`, the three-argument shape form that BRM
emits for its `BetaBinomial(trials, alpha, beta)`, now scores RK's own
`beta_binomial` law, as `Binomial(n, p)` and the other mapped constructors
already did. It applies wherever a model module binds the constructor:
qualified, imported or aliased. Before, each observation called
`Distributions.logpdf`, and native Enzyme differentiated Distributions' own
implementation once per term (snag `rkppl-betabinomi-c242016d`). The density is
the same: Distributions' argument checks (`n ≥ 0`, both shapes positive, each
violation a `DomainError`) and its support (`-Inf` for a value that is not an
integer in `0:n`, including a `Float64` count, `NaN` and `±Inf`). Generated
draws (`prepare_generated`) still construct the Distributions law and call its
`rand`. Other arities keep `sampling_logdensity`.

**Breaking:** a model body that passes a `BetaBinomial(n, α, β)` value to a
Distributions function other than `logpdf`, such as `cdf(BetaBinomial(n, α,
β), k)` or `mean(BetaBinomial(n, α, β))` in a definition, now fails with a
`MethodError`. A constructor written as a value is RK's own law (decision
`1h2jmlk`), and this law has only a `logpdf` endpoint, as the law a
`Binomial(n, p)` value already maps to has. Before, such a call evaluated
Distributions' own function. `logpdf(BetaBinomial(n, α, β), k)` keeps working
and now evaluates RK's law. Write any other quantity from the law's arguments
(the mean is `n * α / (α + β)`).

## 0.2.4

A sampler no longer stops when it proposes a point where an `MvNormal` or
`MvTDist` covariance, or an `MvNormalCholesky` or `MvTDistCholesky` factor,
computed from parameters cannot be factored in floating point: scales many
orders of magnitude apart, a scale that overflows to `Inf` or underflows to
zero, or a `NaN`. The density code now throws
`ReactiveKernels.FactorizationFailure`, a `ReactiveKernels.NumericalFailure`,
instead of `ArgumentError`, so `SamplerQuery`, slice and window problems
answer `-Inf` with a `NaN` gradient there, as they do for a failed ODE solve
and as Stan rejects the proposal (decision `1xy7nz7`, snag
`mvnormal-paramet-e521c2fe`). Before, the first such proposal ended the fit
with `ArgumentError: MvNormal covariance or MvTDist scale matrix is not
positive definite` (or "not symmetric" for an overflow).

The failure covers a covariance or scale matrix with a pivot that is not
positive or a non-finite entry (an entry is checked before it is compared for
symmetry), and a factor with a nonpositive diagonal entry or a non-finite
entry. Every other caller, such as a `prepare_query` density, raises it with
the same message as before. `prepare_sampler` keeps its exception handler for
a program that uses one of these laws; it reads which of this package's
functions can throw from their code. The density functions `jax_source`
emits (`log_density`, `log_prior`, `log_likelihood`, `log_jacobian`) answer
`-inf` at such a point too; its other functions raise `FactorizationFailure`
where JAX export raised `DomainError`.

**Breaking:** code that catches `ArgumentError` for a covariance that is not
positive definite catches `ReactiveKernels.FactorizationFailure` instead. A
finite covariance that is not symmetric (beyond `1e-8`), and a finite factor
that is not lower triangular, still raise `ArgumentError`, and wrong
dimensions still raise `DimensionMismatch`.

ReactiveKernels 0.1.694 is still supported. It has no `FactorizationFailure`
(0.2.4 adds it), so there these matrices raise `ArgumentError` as before, in
sampler targets too.

## 0.2.3

`Project.toml` declares SpecialFunctions at the `dogfood` branch of our fork
instead of at commit `34ca7f6c`, as BayesianRegressionModels and
ReactiveKernelMethods do. A package or app that depends on
ReactiveKernelsPPL and one of those no longer has to name a SpecialFunctions
source itself to avoid `[sources] conflict for 'SpecialFunctions'`.

A fresh resolve takes the branch's current commit. That is now `51941d72`,
which adds one repair to `34ca7f6c`: `gamma_inc(a, x)` keeps its accuracy for
`x` close to a large `a`, and no longer raises `DomainError` there. The CDFs
of Gamma and Poisson laws use it.

## 0.2.2

A plate cell can bound its draw by a value it computes from data on
ReactiveKernels 0.2, as on 0.1. For example,

```julia
@plate for i in eachindex(bases)
    lo = mean_floor(bases[i])
    r[i] ~ restricted(LogNormal(0.0, 1.0), lo, Inf)
end
```

and the same prior in a submodel that the cell calls. `build_kernel` failed
with `Statements are read in order, as in Julia` for these bounds in
`restricted`, `truncated` and `Uniform`: the generated kernel read the bounds
above the statement computing them. Generated statements now follow the
definitions they read in every model.

## 0.2.1

Plain JAX export of a matrix draw in a plate now works when the matrix
meets a vector or a matrix, as it did before 0.1.418. On the
ReactiveKernels 0.2 line this release needs 0.2.5; the source pins move
to it.

Since 0.1.418, `jax_source` refused, for example,
`z .* transpose(s)`, `sqrt.(w) .* (z .* tau)` and
`z * transpose(tau .* L)` for `z[1:m, 1:n] .~ Normal.(0, 1)` in a plate
member. The errors were "mixing a packed matrix and an unpacked array"
and "`*` on a packed matrix". This happened even when every member had
the same column count. ReactiveKernels 0.2.5 exports these, and row and
column counts can both differ by member.

On ReactiveKernels 0.1, export still refuses these expressions.
`transpose(z)`, `A * z`, `sum(z; dims)` and a product of two matrix
draws are still refused on every ReactiveKernels release. A one-row or
one-column `z` beside a longer array, which Julia would repeat, raises
`DimensionMismatch` when the module runs.

## 0.2.0

**Breaking.** Julia syntax in a model means what it means in Julia, and
nothing else (user decision `0qvzfus`, "Do it now", for RKPPL as well as BRM;
with decisions `1c6l3c5`, "Require definition before use", and `0ydpxx9`,
"Refuse it", on `.~` shapes). A model that relied on one of the readings
below no longer lowers or binds, and the refusal says what to write instead;
the forms under "Julia's value" change from a refusal or an internal error to
Julia's value. Requires ReactiveKernels 0.1.694 or 0.2 and
ReactiveKernelsDistributionKernels 0.1.27.

Refused now, with what to write:

- **Statements run in order.** A statement that reads a name a later
  statement defines or declares, or its own, is refused at lowering: "the
  statement at line 4 reads `mu` before line 5 defines it: in Julia this is
  an `UndefVarError`". This holds in `@plate` cells. Move each definition
  above its first read: `m ~ Normal(0, 1); mu = x .+ m; y .~ Normal.(mu, s)`.
  A cycle (`a = b; b = a`) is this refusal too. In a `merge` edit, declare
  a new input before its use, as in `z ~ Normal(); b = s * z`. The splice
  puts `z` before the statement that needs it, including in a submodel.
- **A scan's loop bound is supplied.** `for t in 2:T` with `T` neither data
  nor a definition is refused at lowering, in a `@plate` cell too. It took
  the observed series' length; write `T = length(y)` above the scan, or bind
  `T` as data. A bound written as an expression (`for t in 2:length(y)`)
  stays refused, and the refusal now names `T = length(y)` and
  `for t in 2:T`.
- **`.~` broadcasts to its left side's shape.** A right side whose broadcast
  is larger than the left side is refused at binding:
  `z[1:4] .~ Normal.(m', 1)` scored four coordinates under sixteen laws, and
  `y .~ Normal.(v', s)` each of three observations under three laws. Scalars
  and singleton axes on the right still expand (`Y .~ Normal.(v .+ m, s)` for a matrix
  `Y` with one row per entry of `v`). Write the right side at the left side's
  shape, even in a model with no sampled parameters. To score the same
  value against each law in `Normal.(m, s)` for a vector `m` and scalar `s`,
  pass `y = fill(value, length(m))`.
  For one mean per column of a matrix `Y`, use `Y .~ Normal.(c', s)`
  with `length(c) == size(Y, 2)`. Julia applies the adjoint before broadcasting.
  For a packed `mi_jobs` response, the laws broadcast on the full observation
  axis before the row indices select the stored outcomes.
- **Probability vectors.** Binding reports a matrix passed as one vector in
  `Categorical(P)` or `Multinomial.(N, Ref(P))`. For one probability vector
  per row, use `eachrow(P)` in a dotted constructor. For a shared vector
  `p`, use `Categorical(p)` or `Multinomial.(N, Ref(p))`.
- **Forms Julia rejects, on sampled operands,** are refused at binding with
  the dotted spelling named (`exp.(z)`, `z .* w`, `z .+ 1`, `z .^ 2`), as
  they were for data operands. They failed at the first evaluation with
  Julia's `MethodError`, `DimensionMismatch` or `UndefKeywordError` on
  internal array types. This includes indexed definitions in a `@plate`
  cell. For vector entries of `mm` and scalar `x`, write
  `r[i] = exp.(mm[i]) .* x` or `r[i] = mm[i] .+ x`. The shape check covers
  interior cells of a ragged plate too. Other refusals include passing a
  number where an array is required (`vec(t)`, `diff(t)`, `sort(t)`), a call that needs `dims`
  (`cumsum(B)`, `diff(B)`), a solve of mismatched sizes (`B \ c`), and a law
  built from a matrix (`q ~ Normal(inv(B), 1)`, `y .~ Normal.(B / B, s)`):
  binding now evaluates the program on a generic point instead of the
  origin, where every sampled matrix was singular.
- **A Bool mask index** (`v[bv]`, `z[bv]`) is refused at binding: in Julia
  it selects the entries where `bv` is `true`, which RKPPL does not compute;
  the refusal names `v[findall(bv)]`, which gathers those positions.
- **`big(x)`** is refused at lowering, naming `Float64(x)`: a model computes
  with `Float64` values, not `BigInt` or `BigFloat`. In a law argument it
  failed at evaluation.
- **A scalar law built from an array** (`q ~ Normal(z, 1)`, a NamedTuple
  `(; x = a)` in a law) is refused at binding: Julia's `Normal` takes numbers
  (`MethodError`) and its broadcast refuses a NamedTuple (`ArgumentError`).
  The refusal names `Normal.(…)` with `.~`.
- **A definition that is not a number:** `x = im`, `'c'`, `"s"`, `:sym`,
  `nothing` or `missing` is refused at lowering, naming what to write
  instead. A non-real literal in a Normal location also gets a diagnostic.
  For a scalar Normal, reduce a vector-valued map to a number or use
  `.~ Normal.(...)` for a vector of draws.
- `diag(z)` and `tr(z)` with a vector `z` are refused at binding. Use a
  matrix argument. To form a diagonal matrix from `z` use `diagm(z)`,
  and for that matrix's trace use `sum(z)`.
- A floating-point literal in an array read such as `v[1.0]` is refused
  before evaluation. Write an integer position such as `v[1]`.
- **`@. m = ex`** is Julia's in-place `m .= …` into an existing `m`, which a
  model has not made: it is refused, naming `m = @. ex`.
- Lowering explains how to replace a comprehension with a filter, nested
  iteration or destructuring, a `let` block of several statements or an
  anonymous function of several statements.
- **Messages that were not true of Julia now are, and name a spelling:**
  `exp(B)` of a sampled matrix (the matrix function, which RKPPL computes
  for data: `exp.(B)` elementwise, `rk_expm(collect(B))` for the matrix
  exponential); a range in a law
  argument (`r = 1:3`, then read `r`); a slice of data in a law (bind
  `r = M[1, :]` as data); an entry of data at a bound number in a law
  (`r = v[n]`, then read `r`).

Changed value:

- **A function the model's module defines under a standard name is that
  function.** With `exp(x::Real) = 7.0 + x` in the module passed as `mod`,
  `exp(a)`, `exp(x)` of a sampled `x` and `exp.(x .+ mu)` call it, as in
  Julia; they called Base's `exp`. A module that binds the standard
  function, or nothing, under the name keeps the built-in meaning.

Julia's value now (refused or an internal error before):

- A sampled vector or matrix can use its own length as a linear position
  or range endpoint, as in `z[length(z)]` and `phi[2:length(phi)]`.
- postfix `'` in every position: `v' * w`, `z' * w`, `X' * X`, `v .+ w'`;
- an inline literal power of integer data, `y .~ Normal.(n ^ -1, s)`, is
  `Base.literal_pow`, `1 / n` (a `DomainError`);
- chained comparisons `a < b < 2` and `z .< 2 .< w` evaluate each middle
  operand once when needed. In `v .< a < b < c`, Julia skips `c` if
  `a < b` is false.
- `@. v + w * 2` and `ifelse.(z .> 1, 1.0, 0.0)` of a sampled `z`.
- matrix functions of a square data matrix (`exp(M)`, `sqrt(M)`, `M ^ 2`);
  of a vector they are refused, naming `exp.(v)`, as Julia has no method;
- dotted operators outside the elementwise vocabulary, as Julia's broadcast
  of the operator: `iv .÷ 2`, `.!bv`, `a .& b`; a dotted call of a function
  value, `(x -> x ^ 2).(z)`, is `broadcast`;
- comprehensions and generators over one iterator, `[x ^ 2 for x in z]` and
  `sum(x ^ 2 for x in z)` (Julia's `map`), and `map(x -> x ^ 2, v)`, also as
  an array prior's argument. In a `@scan`, a generator such as
  `sum(y[k] for k in 1:(t - 1))` retains its range so the scan can verify
  that every read is in the history.
- Rectangular comprehensions and generator arguments preserve Julia's
  iterator scope. With input `i = 3`, both `[i + j for i in 1:2, j in 1:i]`
  and `collect(i + j for i in 1:2, j in 1:i)` produce a 2 by 3 matrix.
- a one-expression `let` block and an anonymous function called in place.
  Arguments are evaluated once in caller scope, including unused arguments.
  In `((x, t) -> x + t)(t, 2t)` the first argument reads the outer `t`,
  giving `3t`. A `let` evaluates its bindings in sequence.
- `B[:]`, every entry in linear order (`vec(B)`); a field of a NamedTuple
  literal, `(; x = a).x`; a block used as a value, `begin a; b end` (its last
  expression), also as an array prior's argument;
- one entry of data at fixed positions in a definition a response reads:
  `loc = M[2, 3]`, `M[end, end]`, `v[n - 1]` for a bound number `n`.

Generated kernels on ReactiveKernels 0.2

- Generated kernels declare a second producer with `@recipe name = …`.
  This includes the bound value of a supplied scalar such as `T` and the
  checked values of an observed `@scan` array. The same declaration appears
  in `kernel_expr` and in fresh and cached builds. ReactiveKernels 0.2
  requires this spelling for an assignment to an argument or to a name
  assigned earlier in the kernel.
- A generated plate now follows the definitions of values its cell captures.
  For example, an observed `@scan` whose first distribution uses `h = mu + T`
  emits `h` before the plate that scores the first observation.
- Generated parameter transforms follow the definitions of their bounds,
  including intermediate values such as `h = a + 1`. Packed coordinates
  keep their original positions.
- A scan step can use a scale defined above the scan, and a later
  definition can read the resulting trajectory.
- A plate cell that reads a value it holds takes that value as an
  argument of the same name, as a Julia closure argument shadows the name
  it captures. It no longer assigns the captured name, which
  ReactiveKernels 0.2 refuses in a plate cell. For example, each group's
  density column of an observed `@scan` per group, read by the cell that
  sums it.

## 0.1.422

ReactiveKernelsPPL now depends on Treebars (0.1.14, at ReactiveKernels' own
source pin) instead of loading it as an extension trigger.

- `prepare_sampler(...; progress = node)` and every `prepare_query_ad` method
  take a Treebars node and show their preparation on it in phases: "prepare
  the density program" (or "the query program") and then "prepare its
  gradient" (or "its derivative"), under which ReactiveKernels' `prepare_ad`
  shows its own three phases, including the native compile. A vector of factor
  selections shows one child per selection. `progress = nothing`, the default,
  records nothing and prepares the same operator, which is called without a
  `progress` keyword. The form that takes a plan, binding or model with its
  initial values passes `progress` on in the same way.

## 0.1.421

When a deterministic `@plate` calls a helper such as `pick(i, n, z)`, the
helper now receives the loop index and the whole vector `z` on each
iteration. The vector can have a different length from the response,
just as when the helper's comprehension is written directly in the loop.

## 0.1.420

A free name in a nested submodel now resolves in the call that makes it,
as a free name in any submodel resolves in its caller. In

```julia
@rkppl inner(n) = begin
    rho = exp(w)
    b[1:n] .~ Normal.(0, rho)
    return sum(b)
end
@rkppl outer(n) = begin
    w ~ Normal(0, 1)
    v ~ inner(n)
    return v
end
```

`inner`'s `w` is `outer`'s local: `c.w` for `c ~ outer(n)`, `c[i].w` for
`c[i] ~ outer(ns[i])` in a plate cell. Lowering refused both before, with
`[c.v.rho] assignment references unknown name w` (or `array plate column
reads unknown name w`). A free name reads the arguments and locals of the
calls around it, innermost first, then the model; a replacement made with
`merge(submodel, …)` reads them the same way. A lambda, generator or `let`
in the body that binds the name keeps it its own, and a caller's value
that one of those binders would capture is refused.

**Breaking:** a nested submodel that reads a name which both a call
around it and the model bind now reads the call's value, where it read the
model's before. To keep reading the model's value, pass it as an argument.

## 0.1.419

Each call to a plate submodel can now draw its own simplex with
`w ~ Dirichlet(fill(a, n))`. The width may vary by record. Julia and JAX
use `n - 1` coordinates per draw, so a width of one gives `[1.0]` without
any free coordinates.

## 0.1.418

Plain JAX export of a matrix draw in a plate now takes both dimensions
from each member. For example, a 2×2 draw followed by a 1×3 draw uses
seven coordinates in Julia column-major order.

## 0.1.417

ReactiveKernelsPPL now supports ReactiveKernels 0.2 as well as 0.1.694
and later 0.1 releases.

- Generated kernels use `@recipe name = …` when they define a supplied
  argument or give a name a second producer. Examples include a bound
  scalar `T` and the checked values of an observed `@scan` array.
  The same declarations appear in `kernel_expr`, fresh builds and
  cached builds.
- A generated plate follows the definitions of values its cells capture.
  For example, a scan whose initial distribution uses `h = mu + T` emits
  `h` before the plate that scores the first observation.
- Generated kernels reconstruct a scan trajectory before computing a
  quantity such as `sqrt.(h)` from it, including inline scale arguments.
- Generated parameter transforms follow the definitions of their bounds,
  including intermediate values such as `h = a + 1`. Packed coordinates
  keep their original positions.
- A plate cell that reads a value it holds takes that value as an
  argument of the same name, as a Julia closure argument shadows the name
  it captures. It no longer assigns the captured name, which
  ReactiveKernels 0.2 refuses in a plate cell. For example, each group's
  density column of an observed `@scan` per group, read by the cell that
  sums it.

## 0.1.416

Requires ReactiveKernels 0.1.694. Update older pins before resolving.
JavaScript export again supports prediction queries that check the length of
the packed input. A short or long vector raises `ContractValidationError`
in native Julia and a JuliaError of that name in JavaScript.

## 0.1.415

`authored_values(built, source)` now accepts a binding or a model that
needs no further inputs. It returns the same records as the bound plan.

## 0.1.414

Count likelihoods now read observed counts and trials of any integer type,
such as `Int32`, `UInt8`, `UInt64` or `Bool` columns, as they read `Int`
columns. Before, these bound and built but failed at the first evaluation
with a `MethodError` from the law's `Int` argument check. The law reads an
exact `Int` copy, and every bound column keeps its own type for other
readers. This covers Binomial with any link or a probability,
BetaBinomial2, ZeroInflatedBinomial, Binomial mixtures, NegativeBinomial
and ZeroInflatedPoisson. `bind_data` refuses a count or trial above
`typemax(Int)`.

## 0.1.413

AST rewriting passes in surface lowering now track child object identity (`===`)
instead of comparing argument arrays or subexpressions with `==`, and
`_resolve_module_calls` resolves interpolated `nothing`/`missing` values under
keyword calls identically to their spelled names. Previously,
`_module_observation_laws` (and sibling AST passes) threw
`TypeError: non-boolean (Missing) used in boolean context` when lowering
expressions carrying an interpolated `$missing` argument.

## 0.1.412

`bind_data` now keeps a derived observation read whole by a caller-owned
law independent of other responses, just as when supplied directly.
With a latent plate, a short selection could previously set `n_obs` and
cause binding to reject a longer response depending on column order.

## 0.1.411

`jax_source(built, plan; cells)` now accepts matrix locations and log-scales
for plate latents with a shared column count. Rows can vary by member.
The chart packs each matrix in Julia column-major order and checks each
endpoint's shape when the module runs with new data.

## 0.1.410

`jax_source(built, plan; runtime_checks = :nan)` lets a sampler handle a
failed runtime check on the device. Only the affected chain returns NaN.
A numerical failure first still gives `-inf`. The default `:raise` keeps
ordinary checks raising. This keyword requires ReactiveKernels 0.1.679.

## 0.1.409

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- `prepare_sampler(plan, initial; backend)` builds a first-order sampler
  target directly from a bound plan, a model binding or a model with no
  inputs. Pass named parameter values or a packed real vector. The existing
  `prepare_sampler(built, plan, u; backend)` form still accepts a graph you
  edited or want to reuse.

## 0.1.408

- Select a whole array-valued plate latent by its authored name in
  `adaptive_centering_problem` and `jax_source(...; cells)`, including a
  submodel's `var"curves.z"`. A named endpoint can supply one matching array
  per member. The chart packs their entries in plate order. JAX supports one
  vector per member, including unequal lengths.

## 0.1.407

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- `jax_source` now supports a matrix of scalar draws per `@plate` index,
  including `z[1:n, 1:2] .~ Normal.(0, 1)` in a repeated submodel. Row
  counts may vary by index. The matrices of one latent must share a column
  count, which `prepare_data` checks. Packed coordinates retain Julia's
  column-major order.

## 0.1.406

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- `authored_values(built, plan; u0, args)` lists queryable model values in
  authoring order. Each record gives the name accepted by `prepare_query`,
  the shape for the current binding, and the structural footprint in
  unconstrained coordinates. The footprint includes both arms of a branch
  and reads whose derivative is zero at `u0`.
- The record's `positive` field indicates whether the support or expression
  proves strict positivity. For example, `exp.(M)` is positive entrywise
  for a real matrix, while the matrix exponential `exp(M)` can contain
  negative entries. PreWarmupHMC uses this flag to select centre candidates.

## 0.1.405

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- Binomial-logit likelihoods now sum the same stable logit terms used by
  pointwise queries. A full count at a large positive logit could erase
  another row's contribution or make a finite likelihood `NaN`. With
  literal or bound scalar trials, empty observations now contribute zero.
  The generated C++ data fields retain their names and order.

## 0.1.404

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- A response location may name a model-level value that reads per-cell
  latents, as its inline twin may. `total = sum(paths)` over a `@plate` of
  `@scan` trajectories whose start is a latent with a sampled scale, then
  `y .~ Normal.(total, 1.0)`, builds with the coordinates and density of
  `y .~ Normal.(sum(paths), 1.0)`, and so do a trajectory seeded with a
  sampled scalar (`x[1] = s * start_i`) and `total = sum(paths) ./ 3`. The
  named forms were refused when lowered (for an `@rkppl` model, at
  `build_kernel`) with "latent term over total needs a per-cell latent
  parameter (a `PlateParameter`) or a derived column that transforms one".
  BRM emits this shape for a cell read whole at model scope
  (`y ~ Normal(sum(series), 1.0)`). A per-observation definition reading a
  plate latent, and a pure alias of one, still lower through the latent
  location as before. A named definition indexing an undeclared name by a
  latent (`mu = a .+ c[x_true]`) is still refused, now as its inline twin is
  ("factor index x_true must be a data column", a `SurfaceLoweringError`)
  instead of by the contract.

## 0.1.403

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- A `@plate` cell reads a position inside a position it computes per index,
  as the Julia loop does: `haz[g[c - 1]]` reads `g` at `c - 1` and then that
  entry of `haz`, and `haz[win[c - 1][2]]` reads entry 2 of `win[c - 1]`, in
  any cell statement and in a `@scan` step. The cell binds the inner position
  first (`k = c - 1`, then `w = g[k]`) and reads `haz[w]`, so the program, its
  density and its gradient are those of that spelling, which lowered before.
  These reads were refused with "cell reads index the loop variable (`v[i]`)
  or gather through an index column (`v[g[i]]`) — got :(g[c - 1])
  (cross-index reads need `@scan`)", inside a `@scan` too. As in Julia, a
  plate over `eachindex(y)` that reads `g[i - 1]` reads out of bounds at
  `i = 1`, and evaluating the density throws a `BoundsError` there.
- A cell that reads what the plate's own cells define per index (an indexed
  output `x[i] = …` or a per-cell latent `z[i] ~ …`) at another index, such as
  `x[i - 1]`, is refused with a message that names the recurrence: "cell reads
  `x[i - 1]`, an entry of `x` other than its own: `x` is defined in this
  `@plate`'s cells, and each cell reads its own entry, `x[i]`. A cell that
  reads another cell's entry makes the cells a recurrence over `i`, which a
  `@plate` does not express: write the loop over `i` as a top-level `@scan`."
  When the plate's cells hold a `@scan`, the message adds "The `@scan` inside
  the cell recurs over its own loop, not over `i`." The refusal ended in
  "(cross-index reads need `@scan`)", which a cell whose read already sat in
  its own `@scan` could not act on. The other cell-read refusals keep their
  message without that hint.

## 0.1.402

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- A `@plate` definition cell reads one entry of an array at the loop index
  together with other positions, as the Julia loop does: `M[i, 2]`,
  `M[idx[i], 2]` through an integer data column, `M[2, i]` over a plate of
  columns, `M[i, end]`, and a label gather into an array declared over
  `levels(…)`, `z[g[i], 1]`. This holds inline (`r[i] = c[i] * log(M[i, 2])`)
  and through a cell local (`e = M[i, 2]`), for a model value such as
  `M = reshape(exp.(z), n, 3)` and for a data matrix. Such a plate now runs its
  cells as retained RK plate cells, as one reading `M[i, :]` or applying a
  reduction already did, and as observation and prior cells already read
  these entries. Until now it was refused at lowering with "one-dimensional
  cell refs only (`v[i]`)".

## 0.1.401

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- `Poisson.(stock)`, `Bernoulli.(q)`, and `Binomial.(n, q)` read a bare
  model-scope `@scan` carried array, `@plate` latent parameter (outside or
  inside its `@plate`), or bound data value on its own rate/probability scale
  (`IdentityLink`), matching every other response family, declared arrays, and
  named definitions (`rate = stock .+ 0.0`). Previously, `_bare_slot_name`
  excluded only deterministic definitions and declared arrays, so `@scan`
  carried arrays and `@plate` latents entered the bare-scalar-parameter
  `LogLink`/`LogitLink` branch without matching `_is_bare_param_location`,
  silently evaluating `Poisson.(exp.(stock))` / `Bernoulli.(logistic.(q))` /
  `Binomial.(n, logistic.(q))`, while bare bound data columns were refused at
  lowering. Explicit inverse-link spellings (`Poisson.(exp.(h))`,
  `Bernoulli.(logistic.(h))`, `Binomial.(n, logistic.(h))`) and fused heads
  (`PoissonLog.(h)`, `BernoulliLogit.(h)`, `BinomialLogit.(n, h)`) keep their
  link-scale semantics, and bare sampled scalar parameters keep their existing
  lowering.

## 0.1.400

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- A literal range of positions reads a slice of the axis it indexes, as in
  Julia: `sum(M[2:3, :])`, `sum(M[:, 2:3])`, `M[2:3, 1:2]` and
  `R = M[2:3, :]` of a model matrix, `sum(v[2:3])`, `v[2:end]`,
  `v[1:(end - 1)]` and `v[1:2:4]` of a declared vector, `B[1:1, :]`,
  `B[2:end, 2]` and the linear `B[2:5]` of a declared matrix, and
  `full[1:2]` or `spread(b)[1:2]` of a computed vector. A `:` written
  through a module binding of `Base.:(:)` (BRM's `Colon_(2, 3)`) reads the
  same. Each read equals the same positions with the endpoints bound as
  data (`M[a:b, :]`, `full[1:K]`), in value and gradient, in the
  likelihood, in a prior and as a density factor's value. These reads were
  refused at validation with "reads the array value M by positions or `:`
  …" (or "reads array v by positions …"), although a range is positions;
  binding also no longer turns a literal range into a bind-time index
  column, which made a single range a gather and refused two ranges or a
  linear range of a matrix. Binding refuses a literal range outside a
  declared array's axis (`v[2:5]` of a 4-vector), as it refuses a position
  there; Julia's own `BoundsError` covers an array-valued definition at
  evaluation.

## 0.1.399

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- `Chi(nu)` and `Chisq(nu)` are sampled-parameter priors, as `Gamma` and
  `Weibull` are: `s ~ Chisq(nu)`, a declared array `d[1:n] .~ Chi.(df)` with
  one degrees-of-freedom value per entry, a per-cell `@plate` prior, and
  `truncated(Chi(nu), lo, hi)` or `restricted(...)`. Each takes one argument,
  the degrees of freedom `nu > 0`, in Distributions.jl's order, and its value
  is positive, packed through a log transform. The density is the
  distribution kernels' `chi(nu)` or `chi_squared(nu)`, and `prepare_prior`
  draws from Distributions.jl's `Chi` or `Chisq`. These priors were lowered as
  an external sampling right-hand side and refused with "sampling RHS `x`
  calls `Chi`, which is not defined in module ..." or, with Distributions
  loaded in the model's module, "sampling RHS Distributions.Chi needs
  sampling_geometry for parameter use".
- Observed data from a built-in prior family that has no response lowering
  (`Chi`, `Chisq`, `InverseGamma`, `Uniform`, `DiscreteUniform`), such as
  `y .~ Chi.(nu)`, `y[i] ~ Chi(nu)` in a `@plate` cell, or a submodel stream
  whose body observes one, is scored by the law the model module (or the
  submodel's module) binds under that name, through the open sampling
  protocol. With `using Distributions: Chi`, observed `Chi` and `Chisq` data
  keep the scoring they had before, and observed `InverseGamma` and `Uniform`
  data, refused until now, are scored by Distributions.jl's laws. Parameter
  use of these families stays built in, as does a conditioned declaration
  such as `s ~ Chisq(nu)` with `s` observed. A module that binds no law of
  that name gets "response y: `Chi` is a built-in prior family with no
  response lowering; observed data uses the law the model module binds under
  that name".

## 0.1.398

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- A `@plate` cell reads a value at a position it computes from per-index
  values, as the Julia loop does. In a `@scan` step, `haz[win[c][j - 1]]`,
  with data `win` holding one index vector per cell, reads entry `j - 1` of
  `win[c]` and then that entry of `haz`. Any cell statement reads
  `haz[win[c][2]]`, `haz[start[c] + 1]` and `haz[c + 1]` the same way, and a
  step reads the loop variable beside its own (`haz[c + j]`) or a matrix row
  (`haz[winm[c, j - 1]]`). The cell binds the per-index part once
  (`w = win[c]`, `k = c + 1`) and reads the position there, so the program,
  its density and its gradient are those of that spelling, which lowered
  before. These reads were refused with "cell reads index the loop variable
  (`v[i]`) or gather through an index column (`v[g[i]]`) … (cross-index
  reads need `@scan`)", inside a `@scan` too, where that remedy did not
  apply. Reads of what the cell binds itself (its locals and outputs, a
  scan's trajectories, its latents) are unchanged: the plate's own output at
  another index, `x[i - 1]`, is a recurrence, written with `@scan`.
- An observed response named `total` in a dotted `@plate` cell builds, as any
  other name does: `total[i] .~ Normal.(accumulated[days[i]], 1.0)` was refused
  with "kernel port :_ppl_group_total has type Any; cannot redeclare it as
  Float64". The cell read each per-index value under the alias
  `_ppl_group_<name>`, and `_ppl_group_total` is also the local the cell sums
  an index's densities into. Each alias is now a hygienic name that neither an
  authored name nor one of the lowering's own names can equal. The reduction
  keeps its label: `cell_reductions(f)` still reports `(:_ppl_group_total,)`,
  also beside an authored `total`. Densities, gradients and every other
  program are unchanged.

## 0.1.397

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

- A dotted `@plate` cell reads a number every index shares as that number
  in its density, as it does in its `:observations` arguments since 0.1.366:
  `nu` in `y[i] .~ StudentT.(nu, loc, s)` is no longer zipped into the cell
  as one copy per index. What the number alone determines then runs once per
  evaluation instead of once per index or entry: since 0.1.290 the Student-t
  normalizer of `nu` (three `lgamma` and, in the gradient, two `digamma`
  calls) ran on every observed entry. A location-scale law (Student t, …)
  now reads a shape argument it knows is `Float64`, such as `nu`, as it is,
  without the `1.0 *` that promotes other arguments to the distribution
  kernel's `Float64` port, as scalar priors already did. The scale keeps
  that port: ReactiveKernels' stable rewrites read it to divide by a sampled
  scale with one reciprocal before the plate's cells.
  `jax_source` then passes `nu` to `_rk_padded_row_sums` as a `"shared"`
  operand again and evaluates the normalizer once per call (per chain under
  `vmap`). A number read through a predictor that only offsets it (`a` in
  `Normal.(a, sigma)`) is shared the same way. A shared array, and a number
  each index owns (`nu * w[i]`), keep their per-index values. Densities,
  gradients and every query's values are unchanged.

## 0.1.396

Affine cells accept an optional Boolean `coupled` sampler hint, so callers
can pass the same cell specifications to PreWarmupHMC and
`jax_source(built, plan; cells)` without removing metadata. Both `true` and
`false` leave the coordinate map, density, emitted JAX module and endpoint
dependency checks unchanged. A non-Boolean hint is refused with a diagnostic
naming the cell and field.

## 0.1.395

A program that applies a function of a generated namespace to numbers, such
as BRM's fitted `x_loc = constant(...)` emitted as
`x_loc = brm_value_function(45.9)`, keeps its staged construction in a
`KernelBuildCache`: a repeat `build_kernel(plan; cache)` replays it instead of
expanding `@kernel` and compiling the program's helpers again. The number is
part of the program, so a build over another number stages its own. Before,
such a call was not a slot of the staged construction, so every build of the
program went through its full expansion.

## 0.1.394

Requires ReactiveKernels 0.1.610 and ReactiveKernelsDistributionKernels
0.1.27.

Rebuilding one model now shares its query preparation and accepts more models.
Without a `KernelBuildCache`, the builds of one `@rkppl` model's bindings
already shared its last eligible build and sampler preparation. Now
[`prepare_query`](@ref) with a workflow preset or with authored value names
prepares on that private build too, and the same query on a later binding
reuses that preparation for its own data. A model whose program reaches a
library function through its own module, such as `size` or, with `using
LogExpFunctions`, `softmax`, is now eligible: before, any such name gave every
binding a fresh build. The model's own functions, other captured values and
names without a binding still do. A plan now keeps that build while the plan
lives, also when the caller no longer holds the model, as with a plan from
`from_wren`: before, the next garbage collection dropped it, and every later
build of the plan started afresh. Values are unchanged. A build whose graph
has been edited, and a query with runtime `inputs`, still prepare on the
caller's own build.

## 0.1.393

A distribution constructor written as a value in a definition or a plate
cell, such as `pmf = censored_pmf(LogNormal(mu, sigma); D = 15)` or `d =
LogNormal(mu, sigma)`, is RK's own law at those parameters: the law the same
constructor gives under `~` (`sampling_distribution_graph`), never a
Distributions.jl struct. A function receives an RK `KernelObjectValue`
(ReactiveKernels 0.1.610), reads the law through its endpoints (`d.cdf(x)`)
and its parameters by name, and can have a method per law. `jax_source` and
`cpp_source` translate the model. With Distributions loaded, `logpdf`, `cdf`,
`ccdf`, `logcdf`, `logccdf` and `quantile` of such a law, written in place or
through a name holding it, call the law's endpoint of that name, as `~` scores
it. A definition holding a law as a sampling right side, `w ~ d`, scores its
`logpdf` endpoint: `sampling_logdensity` has a method for a `KernelObjectValue`.
A lambda or generator is left as written. **Breaking:** a function that
received the Distributions struct receives RK's law instead: give it a method
for the law (`KernelObjectValue{typeof(lognormal)}`) or read the law through
its endpoints. Another Distributions function of a law, such as `mean` or
`truncated`, has no method for it.

## 0.1.392

Requires ReactiveKernels 0.1.593 and ReactiveKernelsDistributionKernels
0.1.27.

- A function written in a definition's call binds its own names, as in
  Julia: `s = apply_at(((i,) -> w[i]), w .* a, 3)` binds, and so does a
  lambda's bare or typed parameter (`i -> …`, `(i::Int) -> …`), a local
  its body assigns, a `let`, and a generator's iteration name in a call's
  argument (`total([w[j] * a for j in 1:3])`). Only the names it reads from
  outside are reads of the model, so a parameter spelled like a model name
  (`(a,) -> w[a]`) reads no `a`, and a call reading only data through it
  still runs once, in `bind_data`. Before, `bind_data` refused it with
  `assignment references unknown name i` (or `j`).
- A `do` block is the function passed first, as in Julia:
  `s = apply_at(w .* a, 3) do i; w[i]; end` is
  `s = apply_at(i -> w[i], w .* a, 3)`. Before, it was refused with
  `unsupported expression head do`. `plate(...) do` keeps its retirement
  message.

## 0.1.391

Requires ReactiveKernels 0.1.593 and ReactiveKernelsDistributionKernels
0.1.27.

- A `@plate` cell observes one entry of its index's bound array outside a
  `@scan`: `y[i][k] ~ D(…)`, or `y[i][k] .~ D.(…)` when the entry holds
  one value per margin. It is the statement of the one-iteration loop
  `@plate for t in k:k; y[i][t] ~ D(…); end`, and lowers as it, so each
  cell's other entries stay unread, `:pointwise.y` holds one array per
  cell with the entry's density (dotted, its margins' densities),
  predictions draw that entry, and a binding without `y` is a prediction
  design. `k` is one index: a number, data such as `k[i]`, a cell local,
  or an expression with `begin` and `end`. Before, lowering failed with
  ``cell refs index a bare column (`v[i]`)``.
- In an entry statement and in an inner `@plate` loop alike, an undotted
  constructor under `.~` is one law every margin of the entry shares
  (`y[i][t] .~ Normal(mu, 1)`); its arguments must be numbers, and a
  refusal names the authored statement and the dotted spelling. Before,
  the inner loop refused it as `Normal(y_selected_argument[i], 1)`.
- An entry statement lowering cannot take names itself and its remedy: a
  latent entry (`z[i][1] ~ …`, not bound data) points to the whole
  per-index declaration `z[i] .~ D.(…)`, and several entries in one
  statement (`y[i][1:2] .~ …`) to an inner `@plate` loop. Two statements
  observing entries of one response in cells (two entries, or two inner
  loops) are refused at lowering as a single-assignment error naming both
  statements; before, building failed with `pointwise observation names
  must be unique`.

## 0.1.390

- A cut of a built program takes its given values by name, and its data by
  the model's names. `have` on `cpp_source`, `cpp_header`, `cpp_entry` and
  `entry_kernel` names values of the program the entry takes as given
  instead of computing them: a parameter, a definition, or a submodel's value
  by its path (`Symbol("delays.delay_params")`). The entry's inputs are
  `unconstrained`, the model's data, the data entry's values, then the given
  values under the names `have` gives them, a submodel's return included,
  each typed as the program declares it or else as its value at the binding
  (an array dense, also where the program computes a view), so a caller
  (and the R and WebAssembly bindings) never names a binding-internal port
  such as `_rkppl_value_s`, which a cut of `built.spec` takes.
  `entry_kernel` takes the given values as inputs of their own after the
  data record.
- `prepare_query(built, plan, want; have)` is the same cut natively: the
  query is called `q(u, given...)`, before any runtime `inputs`.
- A cut that reads no coordinate of `unconstrained` leaves it unread, and its
  length is then not checked. `have` refuses, naming it, `unconstrained`, a
  datum (by its name or its port), a value binding computes from the data, a
  name the program does not define, and a name given twice; the data entry
  (`want = :data`) takes no given values. Calls without `have` are
  unchanged (snag `cut-without-unco-546cd716`, decision `0x3xoxd`).

## 0.1.389

Requires ReactiveKernels 0.1.593 and ReactiveKernelsDistributionKernels
0.1.27.

- An observed `@scan` in a `@plate` cell observes entries holding one value
  per margin. With `y[i][t]::Vector{Float64}` and every seed and step of `y`
  dotted, such as `y[i][1] .~ Normal.(mu .+ cell_shift[i], 1)` and
  `y[i][t] .~ Normal.(mu .+ 0.2 .* y[i][t - 1], 1)`, each margin scores
  under its own law as Julia's broadcast does, an undotted constructor being
  one law every margin shares. Families keep their support and wrapper
  normalizers per margin, `:pointwise.y` nests cell, time and margin, the
  program adds no coordinates, and its structure does not grow with the
  number of cells, times or margins. A binding without `y` is a prediction
  design, as for number entries. Before, evaluation failed with
  `observed @scan array y[1] must hold real numbers; got eltype
  Vector{Float64}`.
- That refusal now names the spelling that observes margins. An array an
  undotted `~` observes, and a top-level observed array, still hold
  numbers; a law with more margins than its entry is a `DimensionMismatch`
  naming the statement.
- `jax_source` translates a dotted observed-scan statement over number
  entries as before, and refuses entries holding margins with an emission
  error naming the statement.
## 0.1.388

Requires ReactiveKernels 0.1.591.

The portable C++ of a program with a simplex parameter (`w ~ Dirichlet(alpha)`)
compiles against libc++, LLVM's C++ standard library (macOS's, and the one in
wasi-sdk's wasm32 sysroot), so such a model exports to WebAssembly. Its
transform calls `std::max`, which the portable runtime now declares through
`<algorithm>`. Before, only builds against GCC's libstdc++ compiled it; libc++
refused it with "no member named 'max' in namespace 'std'".

## 0.1.387

A named tuple's field names and a typed array literal are Julia values on
every value path: a definition, a top-level `@scan` seed or step, a centered
step, and a `@scan` in a `@plate` cell.

```julia
q = sum((a = w[1], b = w[2]))
@scan begin
    p[1] = i0
    p[2] = i0
    for t in 3:T
        p[t] = r * sum(Float64[p[t - 1], p[t - 2]]) / 2
    end
end
```

Before, a definition refused `sum((a = w[1], b = w[2]))` and the plain
`sum((w[1], w[2]))` ("unsupported expression head tuple"), a top-level step
refused a field name as a leaf, and a top-level step and a `@plate`-cell
`@scan` refused `Float64[...]` ("step leaf `Float64`", "array plate column
reads unknown name Float64"). A field name labels a value, whatever a model
value of that name is: in `(r = p[t - 1], b = p[t - 2])` the label `r` is not
the parameter `r`. A type's name is its type, unless a model value or a local
of that name shadows it. A leaf that is neither a model value nor a function
or type still fails by name; the message now ends "or a function or type".
A data-only named tuple is computed at binding as the `NamedTuple` it spells.

## 0.1.386

`prepare_discrete_latents` and `discrete_latents_node` recover the component
memberships of a mixture response that `censored`, `truncated`,
`interval_censored` or `weighted` wraps, which they refused before. Each
observation's membership is proportional to `w_k` times component `k`'s
probability of what was observed, the terms the likelihood sums: its density
at an exact observation, its CDF at the lower bound for a censored observation
at or below it, its probability of reaching the upper bound for one at or
above it (for a discrete law, the CCDF at `upper - 1`), and its mass over an
interval-censored observation's interval. A truncation's normalizer is the
mixture's own, common to every component, so the terms are the densities
(binding refuses an observation outside the window). A weight scales the
observation's whole log density and leaves its membership unchanged. The
sampler's density and gradient are unchanged. Mixtures with missing entries,
ranges, packed rows or one array per `@plate` index are still refused.

## 0.1.385

The C++ entries of a model whose likelihood has a data-only normalizer no
longer compute it on every call. Native preparation folds that sum to one
constant: a count law's (Poisson, binomial, negative binomial, weighted or
not), such as the sum of `-loggamma(y + 1)` over the counts, and the
`lognormalizer` sum of a law whose `observation_logdensity_split` holds
(LogNormal, 0.1.384). Now every entry takes it as an input instead, under its
generated name such as `_ppl_lnorm_y_resp` (`_ppl_lchoose_y_resp` for the
fused binomial-logit form), after what binding computes, in sorted order, and
the data entry (`want = :data`) computes it once per data set. It needs
ReactiveKernels 0.1.588, which translates the fused binomial-logit form's
grouped sum that such an entry's planner may choose. EpiNow2's exported
gradient went from 1.08 to 1.04 times Stan's time per call, with the same
values and gradients (ReactiveKernels 0.1.588; todo `1v26o95`).

[`entry_data`](@ref) returns the sums too, after what binding computed, at the
values native preparation folds them to, and [`entry_kernel`](@ref) takes and,
with `want = :data`, returns them. The new method `entry_data(built, plan)`
computes them on a build you already have; `entry_data(plan)` builds the
program when it has a sum (a retained `@rkppl` model reuses its last build).

**Breaking:** the C declarations of such a model's entries (`cpp_header`) gain
one `double` input per such likelihood, an unweighted LogNormal response
included, and its data entry returns them; a model whose only data-only value
is such a sum now has a data entry. A caller that passes the data entry's
results on, as the R and WebAssembly bindings and `entry_data` records do,
needs no change. A caller that wrote C against an earlier header passes the
new inputs from the data entry.

## 0.1.384

Requires ReactiveKernels 0.1.586 and ReactiveKernelsDistributionKernels
0.1.27.

- An inverse link written in a parameter slot reaches the law in the
  coordinate the law declares for it, through one mechanism for every law and
  slot. New are the mean of `Gamma` (in `exp.(eta) ./ alpha`),
  `NegativeBinomial2`, `InverseGaussian`, `Beta` and the beta-binomial, the
  scale of `Gamma`, `Exponential` and the location-scale laws, the shape of
  `Weibull`, the `r` of `NegativeBinomial`, and a Bernoulli or Binomial
  probability under `cexpexp`. `Poisson`, `Bernoulli`, `Binomial`, the
  Weibull scale and the zero-inflated forms already did. A parameter that
  differs by row is then spared the inverse link and the logarithm that undid
  it: `y .~ Gamma.(alpha, exp.(eta))`, which was evaluated at the converted
  scale, now passes the scale in its log coordinate. A slot for which the law
  declares no coordinate (a Gamma shape, a precision, Student-t `nu`) is
  converted as before, and a link written in a slot whose argument the
  predictor lowering cannot read keeps its value route.
- A positive linked parameter that is one value for every row costs one
  inverse link per call, as before. For `Normal`, `StudentT`, `Laplace`,
  `Cauchy`, `Logistic` and `LogNormal` the rows share one reciprocal scale. A
  positive parameter of another law (a sampled scalar under `exp`, a scalar
  expression, an intercept-only predictor) is converted once per call while
  the converted value lies between 2^-256 and 2^256, and is passed in link
  space outside that range, where the converted value would lose the density
  or its derivative. A Beta or beta-binomial mean that is one value for every
  row is converted once: beside a precision that is one too, to the law's two
  shapes; beside a precision per row, to the mean and its complement, from
  which each row forms its shapes. The law derives them from the log odds
  without the loss of the complement that a converted mean has, so a mean
  near one keeps its density and its derivative.
- A Beta or beta-binomial mean that reaches the law as a value, as in
  `m = logistic.(eta)` followed by `prop .~ Beta.(m .* kappa, (1 .- m) .* kappa)`,
  is bound with its complement `1 .- m`. The complement is a statement before
  the plate, where ReactiveKernels' stable rewrites compute
  `1 .- logistic.(eta)` from `eta`, and the law takes the log odds from the
  two. The density and its derivative hold in the tails as they did when the
  model's two shapes reached the law. Valid means are those with a positive
  mean and a positive complement.
- A definition the model names and a law reads through its inverse link runs
  the program of the link written in the slot, in every slot. Beside a law's
  first slot the definition is split as its author could have written it:
  `sd = exp.(c .+ d .* z)` followed by `y .~ Normal.(mu, sd)` is lowered as
  `log_sd = c .+ d .* z` and `sd = exp.(log_sd)`. The law reads `log_sd` in
  link space; `sd` stays a value of the model, computed from the same
  `log_sd` for every other reader and read by its name in the observation
  record. The new name carries the link's prefix (`log_`, `logit_`) and a
  number where the model already uses it; a definition whose argument is
  already a name gets none. The density program of such a model shows
  `log_sd = …` where it showed `sd = …`. Before, the law read `sd` in its
  natural coordinate and took its logarithm in every row. A named inverse
  link in a law's first slot keeps the link-space likelihood, as before.
- A location that reads a named linked scale inside a sum
  (`sd = exp.(c .+ d .* z)` followed by `y .~ Normal.(a .+ b .* sd, sd)`)
  failed with `type Nothing has no field args`.
- A broadcast regression over a design matrix with a separate intercept,
  `y .~ Normal.(a .+ X * beta, sigma)`, keeps its bound least-squares
  statistics. Without a factor term its location reads the declared
  coefficients as positions of its view of the packed point, not as the
  declared parameters themselves, which the `Intercept .+ X * b` entry below
  describes: the statistics read a position of a live vector
  as a live coefficient, and a partitioned cell query of `a .+ z[id] .* grid`
  then caches only the shared coordinates its density reads.
- A Binomial regression with a logit link emits its summed plate beside the
  whole-vector formula. Binding takes the sum when it weighted that plate by
  row multiplicity and the formula otherwise. One built model serves a
  rebinding from repeated to distinct rows and back, and bindings that choose
  alike share their compiled program. A probit inverse link (a response
  without a probit coordinate, an auxiliary parameter) no longer allocates a
  row-sized array per gradient call, and a negated coefficient vector no
  longer allocates a copy of itself.
- An unweighted `LogNormal` response without censoring or truncation
  evaluates the part of its density that reads only the observations once at
  binding, as the count responses do.

## 0.1.383

`cpp_source` and `cpp_entry` translate programs with a vector literal of their
own, `v = [a, b]`, `v = Float64[a, b]`, or a literal passed to a kernel,
`f([a, b], [K], [2])`, and three checks such programs reach. These are the
number of observation rows a location is read over, the location over those
rows, and an undotted constructor's argument that a kernel computes. A row
count beside an observation is the broadcast of the lengths there, read when
the entry runs, and two other lengths are the dimension error (status 1). A
location is filled from a number or read from a vector of the row count or of
length 1. An undotted constructor's argument that is not a number is refused
with lowering's `ContractValidationError`, as `jax_source` refuses it.
`cpp_source` refused each before; EpiNow2's model reaches all of them.
Requires ReactiveKernels 0.1.585.

## 0.1.382

A `@plate` cell's local that reads a parameter and that arguments of several
observations read is no longer evaluated with the data of a row where all of
those observations are missing:

```julia
@plate for i in eachindex(y1)
    m = a * sqrt(x[i])
    y1[i] ~ Normal(m, 1)
    y2[i] ~ Normal(2m, 1)
end
```

with `y1[2]` and `y2[2]` both `missing` no longer evaluates `sqrt(x[2])`, so
`x[2] = -1.0` no longer throws a `DomainError` when the model is prepared or
evaluated, in Julia or through `jax_source`. The local keeps its one column,
so a cell query of both observations still computes it once. At such a row
the column computes the local at a row where one of the observations is
present: no observation reads that value, and it has the local's type, so the
column stays concretely typed for a vector-valued local too. Other cell
columns the local reads are read at that same row. Rows where at least one of
the observations is present, and a column with no present row, are computed
as before.

## 0.1.381

A binding (`RKPPLBoundModel`), or a captured model with no inputs, is now
accepted by every function that takes a bound plan second, as `build_kernel`
and [`prepare_query`](@ref) already accepted it. Each reads the plan
`bind_data(binding)` lowers it to. The new forms are `density_factors`,
`prepare_discrete_latents`, `prepare_partition`, `prepare_partition_sampler`,
`prepare_slices`, `prepare_gibbs`, `prepare_coordinate_conditional`,
`jax_source` (both forms), `adaptive_centering_problem`, `prepare_smc`,
`prepare_smc_window` and `prepare_filter(model, binding)`. So
`density_factors(built, binding)` on a build of that binding no longer raises
a `MethodError`. Values are unchanged.

## 0.1.380

[`entry_data`](@ref) and [`entry_kernel`](@ref) give a Julia caller the
boundary the C++ entries take. `entry_data(plan)` is a binding's data as one
named tuple, under the names the model reads them and in the order
`cpp_header` declares the inputs after `unconstrained`: the data in sorted
order, then what binding computed from them (data-only definitions, presence
masks, plate extents and response ranges), in sorted order. `derived = false`
leaves out what binding computed. `entry_kernel(built, plan; want = :sampler)`
is the cut `cpp_entry` translates, as a kernel of `(unconstrained, data)` that
evaluates no source: prepare it, differentiate it with respect to
`unconstrained`, or call it from another kernel, whose `cpp_source` translates
it. One kernel serves every data set of the program. `want = :data` takes the
data alone and returns what binding computes from them. A program value named
like the record's input (`record`, `:data` by default) is refused, naming the
keyword. Requires ReactiveKernels 0.1.581.

## 0.1.379

Queries on builds from one `KernelBuildCache` now share their preparation, as
the builds' samplers do (0.1.353). [`prepare_query`](@ref) with a workflow
preset or with authored value names prepares on the cache's private copy of
the program, and the same query on a later build reuses that preparation for
its own data. On the Wren announcement models, a cached build's `:sampler`
query takes about a tenth of the preparation time it took. Values are
unchanged. A build whose graph has been edited, and a query with runtime
`inputs`, still prepare on the caller's own build.

## 0.1.378

A top-level `@scan` seed or step may call a function of the model module that
the generated PPL scope does not define, such as the caller's own helper, as a
definition may: as a call head, inside a generator fold with or without
`init`, and passed by name (`sum(f, p[(t - 2):(t - 1)])`):

```julia
double(x) = 2x
@scan begin
    p[1] = i0
    for t in 2:T
        p[t] = r * sum(double(p[s]) * w[t - s] for s in 1:(t - 1))
    end
end
```

Its name reached the generated program bare, where it is undefined, so the
first evaluation failed with ``UndefVarError: `double` not defined``. Lowering
now resolves such a name to the model module's binding. A name the generated
scope defines (`exp`, `sum`, `logistic`, `logaddexp`) keeps that scope's
meaning, and every program that built before is unchanged.

## 0.1.377

**Breaking:** a simplex, `p ~ Dirichlet(alpha)` and the simplex slices
`eachrow(P[…]) .~ Dirichlet(…)` / `eachcol(…)`, samples Stan's unconstrained
coordinates (Stan 2.37 and later): the softmax of the isometric sum-to-zero
map of its K − 1 coordinates, with log-Jacobian `Σ log(p) + log(K) / 2`.
Before, it sampled RKPPL's own stick-breaking coordinates,
`z[j] = logistic(u[j] + log(K - j))`, which are neither Stan's current nor its
older transform. A Stan point of a model with a simplex now maps onto
`unconstrained` by its coordinate names, as every other coordinate already
did, so a matched check against Stan needs no simplex adapter (snag
rkppl-simplex-co-e8d1963b, decision `1a8gypm`). The origin `u = 0` is now the
uniform simplex; before, it was skewed towards the first entry (for K = 3,
`[0.667, 0.167, 0.167]`).

The constrained simplex, its prior and the likelihood at a given simplex are
unchanged. What changes is which coordinates name it, and the log-Jacobian:
`simplex_constrain`, `simplex_unconstrain` and `simplex_logjac`, the native
and non-allocating kernels, the slices, `jax_source` and `cpp_source` all use
the new transform. To change: unconstrained draws, inits or points of a
simplex model stored before this version no longer name the same simplex.
Map them through the old constrained values: `unconstrain(layout, nt)` of the
`constrain`ed draw from the earlier version gives the new coordinates. Code
that hand-writes RKPPL's stick-breaking map, to pair RKPPL coordinates with
Stan's, pairs them by name now. The ReactiveKernels floor is 0.1.574, whose
`jax_source` translates the slices' `logsumexp(z; dims = 1)`.

## 0.1.376

`prepare_sampler` under `nonallocating = :auto` no longer lowers and compiles
the ordinary density it then discards. Where the non-allocating sampler
applies, ReactiveKernels decides whether the ordinary program would run a
plate as matrix products without preparing it. The sampler, its values and its
gradient are unchanged, and so is which requests keep the ordinary sampler.
Requires ReactiveKernels 0.1.571.

## 0.1.375

An index written as integer arithmetic over `end` or `begin` inside a
definition is a position again: `loc = b .* x .- Z[end - (1 + 1), end]` reads
`Z[1, 2]` of a 3×2 `Z`. Since commit `55f787f33` resolved a definition's
operators to Base's, the index's `-` became `Base.:-`, and lowering refused
it: "indexing `Z[end - 2, end]` reads array Z by positions …". Index positions
are now left as written; only the indexed value's arithmetic is resolved.

A data-only call is evaluated by `bind_data` again, once, and its value is a
bound column, when a parameter-dependent definition reads it through
arithmetic: with `vx = column_variances(X)`, `k = sum(vx)` and
`s_eff = sigma * k`, `bound.columns[:vx]` holds the variances. Since
`55f787f33`, `sigma * k` held `Base.:*`, which counted as a module call, so
binding left `vx` for preparation to compute instead. Base's arithmetic
operators are no module calls for that decision.

## 0.1.374

A `@plate` cell's local that reads a parameter and that several arguments
of one observation read is skipped at that observation's missing row:

```julia
@plate for i in eachindex(y)
    m = a * sqrt(x[i])
    y[i] ~ Normal(m, exp(m))
end
```

with `y[2] = missing` no longer evaluates `sqrt(x[2])`, so `x[2] = -1.0` no
longer throws a `DomainError` when the model is evaluated. Each argument that
reads the local computes it under the observation's missing-data guard, as a
single reader already did. The local no longer has a column of its own, so it
is computed once per reading argument at a present row, not once per row.

A local that arguments of several observations read (`y1[i] ~ Normal(m, s)`
and `y2[i] ~ Normal(2m, s)`) keeps its column, computed once per row, so a
cell query of both observations still computes it once. It is still computed
at a row where all of those observations are missing.

## 0.1.373

An integer array declared by a `@plate` loop's cells, which each read it only
at their own element, is elementwise again for `prepare_gibbs` and
`marginalize`:

```julia
@plate for i in eachindex(y)
    z[i] ~ Categorical(w)
    y[i] ~ Normal(mu[z[i]], 1.0)
end
```

`prepare_gibbs` draws all of `z` together and exactly again, as it does for
the declared array `z[axes(y, 1)] .~ Categorical(w)`, instead of one element
after another. `marginalize(model, :z)` sums it out element by element again
instead of refusing with "the likelihood of `y` reads several of its
elements together". Since 0.1.297 a loop over its response's own indices
reads them from an input that binding fills, and the analysis did not
recognise that input as holding every position.

## 0.1.372

A declaration observing a whole array through a caller-owned law and
conditioned with `|` (`y ~ LogDensity(f, early, late)`, `model() | (; y)`) is
again an alias of its input port, so a query of the built program binds it by
the declaration's name:

```julia
switch = ReactiveKernels.prepare(built.spec; have = built.spec.have_names,
    want = (:switch,), bound = (; y))
```

Since 0.1.291 such a binding threw `bound port y is not in the plan's HAVE
boundary`, which broke the changepoint example the discrete-latents tests run
(`test/discrete_latent_examples/changepoint.jl`): the absence check
that reading a conditioned scalar makes (`AbsentObservationError`) was applied
to array-valued declarations too, whose inputs never hold an absence marker,
and it made the declaration a computed value instead of the input. Conditioned
scalars keep the check.

## 0.1.371

`cpp_source` translates an ordered vector, `c ~ Ordered(d, n)`, which it
refused before with a `CppEmissionError` naming `_ordered_constrain_kernel`.
The C++ is Stan's ordered transform, step for step as native execution:
`c[1] = u[1]`, `c[i] = c[i - 1] + exp(u[i])` in one loop whose length the
entry reads when it runs, with the log Jacobian `sum(u[2:end])`. A length that
is data, such as `n` or `length(levels(y)) - 1`, now keeps the transform, its
Jacobian and its element prior at every length, 0 included, so the bindings of
one program emit one source for every `n`; a binding with `n = 0` emitted
another program before. Native values and gradients are unchanged.

## 0.1.370

A `@plate` cell's local computed from data alone, and read only by the cell's
observation arguments, is skipped at a missing observation's row, as the
arguments themselves are:

```julia
@plate for i in eachindex(y)
    s = sqrt(x[i])
    y[i] ~ Normal(b * s, 1.3)
end
```

with `y[2] = missing` no longer evaluates `sqrt(x[2])`, so `x[2] = -1.0` no
longer throws a `DomainError` while binding. Since 0.1.329 such a local has
had a column of its own, which binding computed at every row. It still has
that column and is still computed once, at preparation, at the rows where an
observation reads it. A local that a public value or a latent prior's
argument also reads is computed at every row, as the authored loop computes
it there.

## 0.1.369

A simplex whose length is data, `w ~ Dirichlet(ones(K))` or `w ~
Dirichlet(alpha)` with `alpha` bound, is one program for every length,
1 included: a binding of length 1 runs the simplex transform of its zero
coordinates, which gives `[1.0]` with log-Jacobian 0, instead of the constant
`[1.0]`. Before, that binding's program had no transform, so the C++ source
`cpp_source` emitted from it differed from every longer binding's and could
not serve the program's other data sets. `cpp_source`, `jax_source` and
`kernel_expr` now agree across lengths. A simplex of literal length 1,
`Dirichlet([2.0])`, is still the constant. Values and gradients are unchanged.

## 0.1.368

`SamplerQuery` is an immutable struct, and a query whose program cannot fail
numerically calls its kernel and gradient without an exception handler. On
small models the two cost the public calls about 3 to 15 ns over calling the
prepared kernel and gradient directly.

- **Breaking:** `SamplerQuery` is no longer mutable: `ismutable(q)` is
  `false`, and `===` compares contents. Its kernel, gradient and layout travel
  with it, so a caller holding it in a local variable or an immutable field
  passes them to each call as they are; a mutable holder made every call
  gather the kernel's heap pointers again. `q.discrete = values` still sets the
  integer state, which lives in a mutable cell the query shares with its
  copies; `deepcopy` still gives an independent query. A caller that keeps a
  query in a field of its own mutable struct now pays that gathering for the
  whole query: keep it in an immutable holder. The query's internal `value`
  field is gone.
- `prepare_sampler` (and the Gibbs continuous target) decides whether the
  program can throw a `ReactiveKernels.NumericalFailure`. It cannot when every
  function, type and module the prepared program calls or holds (its compiled
  body, operations and constants, and the closures the build defines for the
  model) belongs to Base, the standard libraries, ReactiveKernels,
  ReactiveKernelsPPL, ReactiveKernelsDistributionKernels, their extensions or
  the packages they use, and it calls no ODE solve. A helper function or law
  of the caller's (`LogDensity.(f, …)`), or a value of the caller's type, keeps
  the handler and the `-Inf` / `NaN` answer. So does a query built from its
  parts with `SamplerQuery(kernel, ad, layout)`. The check reads the program
  once per preparation (milliseconds on small models).

## 0.1.367

The `:observations` query returns a number that a dotted `@plate` cell shares
across its indices as that number again. Over a ragged plate,
`y[i] .~ Normal.(m, sigma)` gives `obs.y.scale == sigma`, and
`y[i] .~ Normal.(a, sigma)` gives a number for both `location` and `scale`,
as do Student t and LogNormal cells and a number bound as data. Named
parameters computed from such a number are numbers too:
`y[i] .~ BernoulliLogit.(a)` gives a number for `logit` and `probability`,
and `t[i] .~ Exponential.(s)` one for `scale`. From 0.1.290 on, the cell
read every argument through a per-index column so that a shared vector
broadcasts against each index's response, and these arguments came back as
one copy per index: `[0.8, 0.8, 0.8]` for three indices, an empty
vector for none. An argument that varies by index (`m`, `dose[i] * sigma`)
keeps one value per index, and so does a shared array. Densities, their
derivatives and the other queries are unchanged.

Because the shared number no longer comes through a column over the
response's indices, a binding that leaves the cell's response absent now
answers `:observations`, as its refusal of the other presets advises: a
prediction design that omits `yraw`, for a `y` gathered from it, gives the
per-index locations and the shared scale. Before, the column read the absent
`y`, and the query refused.

## 0.1.366

A top-level `@scan` seed or step takes a function passed as a value and a
dotted call, as Julia and a `@scan` in a `@plate` cell do:
`p[t] = r * sum(abs2, p[(t - 2):(t - 1)])`, `sum(exp.(p[(t - 2):(t - 1)]))`,
`map(logistic, …)` and `sum(Base.abs2, …)`, in seeds, steps, centered steps
(`h[t] ~ Normal(sum(abs2, …), s)`) and an innovation's argument. Before,
`build_kernel` refused them with ``step leaf `abs2` is not a scalar parameter
or definition or supplied data value``. The function is the one a call of
that name calls; `logistic` passed as a value is the inverse link, as when
called. A model value of the same name still shadows it, and a name that is
neither a model value nor a function is still refused by name.

## 0.1.365

A caller-owned law (`LogDensity(f, …)`, a type with a `sampling_logdensity`
method, a `@kernel` density) on a definition that reads a sampled value and
no observed data is a density factor, as a built-in family there already is
(user decision `1bbkgdx`): `d ~ LogDensity(f, a)` adds `f(d, a)` to `prior`,
and `d .~ LogDensity.(f, a)` adds the sum over `d`'s entries, whatever shape
the graph computes for `d`. `density_factors` catalogues it as a `:prior`
event at site `d`. Conditioning `d` by name (`lower_rkppl(…; conditioned =
(:d,))`, or `bind_data(plan, data; conditioned = (:d,))`) counts it in
`likelihood` and `:pointwise` instead. A change-of-variables term, a soft
constraint or a penalty on a derived value is so stated in `prior`.

**Breaking:** such a statement counted in `likelihood` and `:pointwise`
before, and its dotted form was refused unless lowering proved `d` a vector
from data shapes (`d = b .+ x`). A model that needs the old role conditions
`d` by name. A definition of data alone, or one that reads observed data, is
observed as before, and so is a caller-owned law on bound data.
`from_wren` conditions the term of a top-level `@addloglikelihood` that reads
a parameter, so it still counts in `likelihood`, as in Wren; such a
translation is a bound plan even when the model observes nothing else, so
`bind_data(from_wren(model))` fails there with a `MethodError`. Pass the
result to `build_kernel` and the `prepare_*` queries, which take either.

## 0.1.364

`cpp_entry(built, plan; want, name, gradient)` returns the portable C++ entry
of a built `@rkppl` program as a `ReactiveKernels.CppEntry`, translated once:
its `source` is what `cpp_source(built, plan; want, name, gradient)` returns,
and ReactiveKernels' `cpp_header`, `cpp_r_bindings`, `cpp_r_registration` and
`cpp_wasm_bindings` write its header and its R `.Call` and WebAssembly
bindings from it, as for a kernel's entry. `plan` may also be the binding, as
for `cpp_source`. `cpp_r_bindings(built, plan; kwargs...)` and
`cpp_wasm_bindings(built, plan; kwargs...)` bind one entry directly.
`cpp_source(built, plan)` is unchanged.

## 0.1.363

The rows of an array gathered per observation times a vector,
`mu = a .+ b[g, :] * sd` or `B[:, g]' * w`, in a definition or directly in a
response argument, are again Julia's matrix-vector product with one value per
observation, and binding checks the gathered index again: a positional gather
refuses a non-integer or non-positive index with a `ContractValidationError`.
Since 0.1.290 such a product in arithmetic over declared values took Base's
`*` and was read as one model-level call, so its index went unchecked and the
model was later refused at lowering ("derived column is scalar-valued").

A `@plate` cell's bound that is a model value, the same number in every cell
and every binding, is one bound again, as a literal is:
`w[i] ~ restricted(Normal(0, s[i]), 0.0, c)` with `c = 2.0`, or with a
model's own `Inf = 2.0` that shadows Base's (0.1.301), takes the interval
transform on (0, 2). Since 0.1.345 such a bound was one copy per cell, which
took the per-element transform: the same values, but its layout entry's
transform was `:bounded` instead of `:interval`. A cell's own bounds
(`lo[i]`) and a bound read from data (`h`) still take the per-element
transform, which the program reads per binding, so one program serves every
value.

A cell argument read from a data column that is shorter than the cell's
range, `n2` with three entries in `k2[i] ~ Binomial(n2[i], theta)` over
`eachindex(k2)` with five, is refused at binding as "indexed operand n2 does
not cover the authored response range" again. Since the cell checks such an
argument as one number in a private column of its own (0.1.289), the
refusal was `data definition ##_rkppl_selected#… failed to evaluate:
BoundsError…`, which named neither the column nor the range.

## 0.1.362

A `SamplerQuery`'s `q(u)` and `sampler_value_and_gradient!(q, g, u)` call the
prepared kernel and gradient directly when the caller runs in the latest
world. The density call no longer boxes its value (16 bytes per call), and
neither call crosses `Base.invokelatest`. A
caller in an older world, such as one function that defines code, then
builds, prepares and calls, still goes through `Base.invokelatest`, which it
needs to see that code, including redefinitions after preparation. Values,
gradients and the `-Inf` / `NaN` answer at a
`ReactiveKernels.NumericalFailure` are unchanged.

## 0.1.361

A Normal regression whose location adds a declared scalar to a design
product, `y .~ Normal.(Intercept .+ X * b, sigma)`, now reads the bound
least-squares statistics, as `X * b` alone and `Intercept .+ x .* b` already
did. The lowering read each declared scalar coefficient of such a location
from its packed parameter block, an entry of a vector view that inference
cannot prove a number, so the statistics refused the intercept and the binding
kept its per-row plate. The location now reads the declared parameter itself.
Values and derivatives agree with the per-row plate to rounding. A design
whose columns already hold a constant column repeats the intercept, so the
rank guard keeps that binding's per-row plate.

## 0.1.360

`cpp_source(built, plan; gradient = :unconstrained)` adds a value-and-gradient
entry `name_gradient` beside the entry, as ReactiveKernels'
`cpp_source(spec; gradient)` does. It takes the entry's inputs, writes the
value, and writes the derivative of the value with respect to
`unconstrained` into a buffer of its length; on a nonzero status, such as 2
for a point of the wrong length, the value is unchanged and the derivative
zero. Static Enzyme computes the derivative, so the source compiles only with
the Enzyme plugin: libEnzyme `d446e665` or later, and `cb5597b1` for an
array filled in a loop at `-O2` in the case ReactiveKernels'
`docs/src/cpp-gradient.md` describes. The data stay constant: naming a data input, or a
value the data entry computes, in `gradient`, or asking the data entry
(`want = :data`) for a gradient, is refused with a `ContractValidationError`
naming it. ReactiveKernels' own refusals pass through: the exception runtime,
a WANT that is not one scalar, and a name that is no input. Before, a consumer
differentiated the value entry with a hand-written Enzyme call.

## 0.1.359

Observed `Multinomial` counts take any probability vector. Rows of a count
matrix, `eachrow(C) .~ Multinomial.(N, Ref(p))`, count columns,
`eachrow(hcat(c1, c2, c3)) .~ Multinomial.(N, Ref(p))`, and one count vector,
`c ~ Multinomial(N, p)`, lower with `p` given as data, a definition, a sampled
simplex or computed in the statement (`Ref(probs(cuts, eta[1]))`), shared
(`Ref(p)`, or an undotted `Multinomial(N, p)` under `.~`) or per row
(`eachrow(P)`). They compose ReactiveKernelsDistributionKernels' `multinomial`
law (0.1.24) in the observation plate, multinomial coefficient included, with
ordinary native reverse derivatives. Before, only count columns over a
declared Dirichlet simplex lowered, and the rows of a count matrix were
refused as "slice declaration `eachrow(C)` takes one two-axis array". Count
columns over a declared Dirichlet simplex keep the structural shared-simplex
response. Probabilities that are not nonnegative or do not sum to one raise
`DomainError`, as `Categorical`'s do; a count row that does not sum to its
trials, or a positive count at probability zero, has likelihood `-Inf`.
Rows or columns of data observed with a law that is not one vector's (such as
`eachrow(C) .~ Normal.(a, 1)`) are now refused as observations naming that
law, not as slice declarations. Requires ReactiveKernelsDistributionKernels
0.1.24.

## 0.1.358

A design that omits a response whose law argument is a matrix product of
bound data and declared coefficients, `y .~ Normal.(X * b, s)` or
`eta = X * b; y .~ Normal.(eta, s)`, now binds the response with the
matrix's rows, `size(X, 1)`. This holds for the location, a link's argument
(`Poisson.(exp.(X * b))`) and a scale (`Normal.(0, exp.(X * b))`). Before, no
per-observation column carried those rows, so the absent `y` held one entry:
`prepare_predictive` on the fit's build was refused as a different program,
on the design's own build as reading `y`, and the assigned spelling failed
with `DimensionMismatch` (the observation laws have shape (n,), which does
not broadcast to the response's shape (1,)). Every law argument whose rows
the bound data decide now sizes an absent response, as a per-observation
column already did; rows that disagree with such a column are refused at
binding ("this law argument of the absent response y has … rows").

## 0.1.357

`cpp_source(built, plan)` emits C++ for more `@rkppl` programs
(ReactiveKernels 0.1.555 and later):

- per-element bounds on a declared array,
  `p[1:length(lo)] .~ restricted.(Flat.(), lo, hi)`: a bound whose size
  differs from the array's returns status 1, the dimension error, where
  native evaluation throws a `DimensionMismatch`. Before, every entry that read
  such a parameter raised `CppEmissionError` naming
  `_array_prior_cells_mismatch`;
- entries picked by data positions, `picked = b[rows]`, `b[1:(on != 0 ? K : 0)]`
  and `z[1:n]` of a derived vector: a position outside the array returns status
  3, the bounds error. Before, these raised `CppEmissionError` naming
  `_readonly_gather` or "vector indexing with Vector{Int64}";
- a data entry (`want = :data`) that computes several values, one of them
  positions such as `1:n`: it returns those positions as a vector of
  integers, as binding holds them and the other entries take them. Before, it
  raised "unsupported aggregate ABI type UnitRange{Int64}";
- a simplex, `w ~ Dirichlet(alpha)`: its stick-breaking transform, as
  `simplex_constrain` computes it, and the checks of its concentration. A
  concentration that is not finite and positive, which binding refuses, gives
  the graph's density of -Inf. Before, the entry raised `CppEmissionError`
  naming `_arg_length`, `all` or `_simplex_constrain_logjac_kernel`. The
  length check of another multivariate slice prior's vector argument shared
  by every slice is translated too (status 1); an argument given per slice
  still raises `CppEmissionError`.

`cpp_source` and `cpp_header` also take a binding, `model(; data...)`, or a
model with nothing to bind, as the plan `bind_data` lowers it to, as the other
entry points that read a bound plan do. Before, that was a `MethodError`.

## 0.1.356

A mixture whose probability vector is computed from parameters and shared
by every row (`MixtureModel.(comps, Ref([1 .- w, w]))` or a named `Ref(p)`,
with `w = logistic(a)`) again computes each component's row-invariant work
once per evaluation. Its support check (finite, nonnegative entries summing
to one) is now one model-level `Bool` computed before the rows, as a check
over scalar parameters already was. Since ReactiveKernels 0.1.494 a plate
decides a branch above its row loop only when Julia proves the condition the
same at every row, which a check that loops over a vector never is, so the
check, each component's shared work (a normalizer's `log(scale)`, a
skewness's shape) and the branch ran once per row. Values, gradients and the
`-Inf` of an invalid vector are unchanged; a component still runs only when
the vector is valid. A vector computed from data alone is checked at binding
and was not affected. Probabilities given per row keep a check per row.

## 0.1.355

A `Bool` or integer zero-inflation column, `y .~ ZeroInflatedPoisson.(rate, z)`
or `ZeroInflatedBinomial.(n, p, z)` with `z = Bool[1, 0, 1]` or `[1, 0, 1]`,
is again a probability of one or zero. Since the declared `Float64` argument
of the distribution kernels refused other number types (RK 0.1.442), such a
binding failed with a `MethodError`. A `Float64` column's program is unchanged.

A bind-time support refusal for a column a `@plate` cell reads at its index,
`y[i] ~ ZeroInflatedPoisson(rate, z[i])` or `StudentT(nuc[i], mu, s)`, names
the column again (`zi data z must lie in [0, 1]`) rather than an internal
`##_rkppl_selected#…` name.

## 0.1.354

A design that omits an observation written in a plate of its own,
`@plate for i in eachindex(y)`, now binds one cell per index of the values
that plate gathers at its index: values another plate wrote per index
(`loc[i]` from `@plate for i in eachindex(x)`, as BRM emits a kernel cell's
law arguments) or bound data (`z[i]`). Before, the absent
`y` held one cell whatever the design's length, so the observation plate
iterated one index. This affected a caller-owned law,
`y[i] .~ LogDensity.(f, loc[i], ref[i], s)`, and a family whose argument
composes such values, `y[i] .~ Normal.(loc[i] .- ref[i], s)`. A family that
reads one such value as it is (`Normal.(loc[i], s)`) was already sized.
Values gathered at that plate's index with different numbers of indices are
refused at binding ("reads per index"). The operands of a family's or a
caller-owned law's absent response already follow this rule.

## 0.1.353

Samplers on builds from one `KernelBuildCache` now share their preparation.
When builds replay the same program with the same Julia functions and child
kernels, [`prepare_sampler`](@ref) prepares on one private copy of that
program, assembled at the first sampler, and later samplers reuse its prepared
density and gradient for their own data, as they already did on a retained
`@rkppl` model. This holds for separately translated or lowered models too. A
build whose graph has been edited prepares its own sampler. The handle keeps
that copy, and the functions it calls, for its most recent such program.

## 0.1.352

A `MixtureModel` component named by an unqualified continuous constructor
(`Gamma`, `Exponential`, `LogNormal`, `Beta`, `InverseGamma`, `Weibull`,
`Laplace`, `Logistic`, `Uniform`, `TDist`, as well as `Normal`, `Cauchy` and
`StudentT`) is now RKPPL's own family, evaluated by the RK distribution
kernel, as the same constructor is in every other sampling statement. A model
module that loads only ReactiveKernelsPPL can therefore write
`MixtureModel.(vcat.(Normal.(mu, s), Gamma.(k, theta)), Ref([p, 1 - p]))` or
`MixtureModel.(vcat.(Exponential.(lam), Normal.(m, s)), vcat.(1 .- w, w))`.
Before, those components needed a module binding for `Gamma` or
`Exponential` (in practice `using Distributions`) and were otherwise refused
with "sampling RHS y calls `Gamma`, which is not defined in module". A mixture
of `Beta` with another family, refused since 0.1.348, now lowers too. Components
keep Distributions.jl's parameterization and positional defaults
(`Gamma(shape, scale)`, `Exponential()`, `Beta(a)`); a scale, shape or degrees
of freedom outside its domain makes the observation's density zero, and a
wrong argument count is refused when the model is lowered. A qualified
constructor (`D.TDist`) or a caller-owned type keeps its
`sampling_distribution_graph` mapping.

## 0.1.351

`cpp_source(built, plan; want, name, runtime)` and `cpp_header(built, plan)`
emit portable C++ of a `build_kernel` output, as `jax_source(built, plan)`
emits JAX. One source serves every data set of the program: an entry takes
`unconstrained`, then the model's data by its own names, and lengths, extents
and the number of coordinates are run-time values. `want` selects the
`:sampler` density, `:prior`, `:likelihood`, `:log_jacobian`, any value by name
(a trajectory definition), or several of them as one output record. The data
entry, `want = :data`, computes the model's data-only definitions from the data,
once per data set, and the other entries take them as inputs. An
`unconstrained` of the wrong length returns status 2, the length error. Integer
parameters and responses with missing entries are refused, naming them.

A law chosen by a condition, `x ~ c ? A : B` or `if`/`elseif`/`else` in the
law's place, is a scalar declaration's law. The laws must share one support,
which gives `x` its transform; supports are compared as written, through the
definitions they read, and laws whose supports differ are refused, naming both.
The density is a lazy branch over the laws, each scored as its own declaration
would be, and `prepare_prior` draws from the selected law. Before, every such
law was refused.

Requires ReactiveKernels 0.1.552, for C++ of `view(v, a:b)` and of the packed
point's check.

## 0.1.350

Repeated bindings of a retained `@rkppl` model whose data include a real
scalar, such as `model(; P = 3, s0 = 2.0, X)` or a value pinned at binding
time, again reuse the construction of the model's most recent program, and
their samplers share its preparation. Since 0.1.291 declared each generated
real scalar input as its value type or the matching absence marker, every such
binding had built its graph anew. A scalar of a number type that neither Julia
nor the ReactiveKernels packages define still gets a fresh build.

## 0.1.349

A product whose matrix lowering already knows (an `hcat` definition, a value
computed from one, an inline `hcat`, or the matrix whose columns a
declaration's coefficients span, as in `B[axes(Xd, 2), 1:2]`) keeps Julia's
bare `*` in a fully declared definition. `P = X * B` is again a value with the
matrix's observation rows, and `y1 .~ Normal.(P[:, 1], 1)` reads its column in
place instead of copying it. Every other undotted operator of such a definition
is still Base's, as 0.1.346 resolves it.

Base's undotted `+`, `-`, `*` and `/` inside a dotted producer join its plate
where Julia computes them entry by entry over operands of known shape: a
negation, a sum or difference of equal ranks, a product with at most one
vector, and a quotient by a number. `mu = effects[idx] .* exp.(-((x ./ scale) .^
power))` is again one plate that reads `effects` through a borrowed gather,
instead of a row-length vector per call. The authored statement is unchanged.

Requires ReactiveKernels 0.1.550, whose non-allocating sampler gives a declared
response mean (`_ppl_mu_y::AbstractVector = logistic.(eta)`) a buffer of its own
again, so a beta-binomial likelihood allocates no row vector for its value or
gradient.

## 0.1.348

A `MixtureModel` observation whose continuous components name different
single-family constructors (`Normal`, `Gamma`, `Beta`), such as
`MixtureModel.(vcat.(Normal.(mu, s), Gamma.(k, theta)), Ref(w))`, now lowers
through the component graphs that other heterogeneous components use. Before,
it was refused with "mixture components must share one family". Components
keep their Distributions.jl parameterization (`Gamma(shape, scale)`), and a
component whose support excludes an observation contributes zero density
there. `Beta` has no component graph yet, so a mixture of `Beta` with another
family is now refused with "mixture component k needs a
sampling_distribution_graph mapping". Mixtures over different discrete
families, and link-named spellings (`GammaLog`, `BetaLogit`), keep the
single-family lowering and its refusal.

## 0.1.347

An observation of a caller-owned law in a dotted `@plate` cell,
`y[i] .~ LogDensity.(f, loc[i], s)`, now holds one array per index on a
binding that omits it, as a family's cell such as `y[i] .~ Normal.(loc[i], s)`
does. `bind_data(plan, design; response_cell_ranks = (y = 1,))` accepts it,
where it was refused with "must name a dotted plate likelihood". Without a
declaration the rank comes from the binding being rebound, or from the law
arguments the cell computes per index (a cell local, a reader's cells), as for
a family's cell. The absent observation then has one cell per index, which
the graph built from a binding that observed those cells accepts. Before, it
stayed one flat absent value and that graph refused it.

## 0.1.346

An authored alias that the lowering absorbs into the value it names, such as
`w = th`, is emitted as a bare alias of that value. Its declared type is no
longer repeated as a local declaration, which asked Julia to convert the value
and need not be an identity for a user-owned type. Alias identity, duplicate
names and dangling names are checked as before.

Requires ReactiveKernels 0.1.540. Its loop-marker repair lets a model that
draws `pop ~ design_effects(Xm, 2)` run again, and its least-squares repairs
restore the bound statistics of `y .~ Normal.(a .+ b .* x, sigma)`.

## 0.1.345

A plate cell's own data bounds (`x[i] ~ truncated(D, lo[i], hi[i])` and
`restricted(D, lo[i], hi[i])`) are read from data per cell again, so entries
that are infinite leave that cell unbounded on that side. Before, the layout
did not recognise the cell's private bound column as data, gave every cell the
finite interval transform, and refused the binding. A cell bound that reads a
whole data vector (`restricted(Flat(), -Inf, upper)`) is now refused at
binding, and the message asks for the cell's element (`upper[i]`); the binding
accepted it before. Integer data bounds of a scalar truncation (`lo = 0`) bind
and run; this needs ReactiveKernels 0.1.535, now the dependency floor.

## 0.1.344

`to_wren` and `wren_source` translate three submodel uses they refused
before. A submodel called once per index of a `@plate`, `col[i] ~ sm(x[i])`,
is one call per index in Wren, whose `col` is a vector of the calls'
records (its values a vector of `VarNamedTuple`s; the program holds the same
draws as columns, `col.t[i]`); the calls' return values, and each local the
program reads (`col[i].b`, `col.b`), go into vectors of their own. A read of
a local of a call made inside a call, `z.w.b`, is returned by `z`'s function
beside its value as the field `w_b`. A variant whose edit or pin names a
local of a call its body makes, `merge(sm, :(w.tau ~ D), (; var"w.b" = 0.25))`,
calls the variant that `w`'s submodel's own `merge` makes of those edits; a
name of the outer variant that an edit reads is passed to it as an argument.
A submodel called once per step of a `@scan`, an observed submodel called per
plate index, and an edit of a local of a per-index call remain refused by
name.

The model `to_wren` returns can be evaluated and differentiated in the
function that called `to_wren`, with no `Base.invokelatest`: `to_wren` no
longer defines a method at run time, but builds each translated function's
model in one module the extension makes when it loads. Every body, a
submodel's included, reads the names of the program's module, as `@rkppl`
resolves a submodel's free names in its caller. Before, a submodel whose own
module binds such a name differently was refused where the program's body
read the name too, and otherwise translated with its own module's binding,
unlike the program.

## 0.1.343

An undotted univariate law over a vector definition is refused: `~` scores
one draw, so in `sums = C * phi; sums ~ Normal(0, 1)` the value `sums` must be
a number. Lowering refuses a value it shapes as an array; otherwise the value
is checked where the model computes it, natively and in `jax_source`. The
`ContractValidationError` names `sums .~ Normal.(0, 1)` and the joint laws.
Before, such a model bound and built, then failed at its first evaluation
with a `MethodError` from a distribution kernel's argument check. A JAX
emission whose undotted constructor argument is an array now raises its
statement's own refusal, as native evaluation does.

A data-only vector definition under a joint law,
`ys = y .* 2; ys ~ MvNormal(fill(m, 6), S)`, is a derived response observed
in `likelihood`; its tests now assert its density and gradient. Requires
ReactiveKernels 0.1.534 for that gradient with a constant covariance.

## 0.1.342

`Ref([theta, 1 - theta])` mixture weights over a sampled `theta` again take
the two logarithms once per call. Since 0.1.289 the arithmetic in a dotted
constructor's argument reaches the response as Base's `-`, which the
complement-pair spelling did not recognise. The weights then became a
computed vector whose support was checked, and whose logarithms were taken,
in every observation, and the lowering-time check that `theta`'s prior lies
in `[0, 1]` was skipped. Values are unchanged. PosteriorDB `normal_mixture`
(1000 observations) took 19.6 µs for the density and 45 µs for value and
gradient on 0.1.341, and takes 3.0 µs and 9.3 µs again on 0.1.342 (gordito,
Julia 1.10.12, Enzyme 0.13.221, bound statistics on).

## 0.1.341

A `@plate` cell reads the model's scalar parameters and its own scalar
latents directly where a constructor needs numbers. Since 0.1.291 the cell
check made each one, for example `mu`, `tau` and `sigma` in
`theta[i] ~ Normal(mu, tau)` and `y[i] ~ Normal(theta[i], sigma)`, into a
private column copied and checked in every cell. Their values are numbers by
construction, so they no longer get the check. The same holds for a cell's
single definitions of such numbers, `q = mu .+ theta[i]` read as `q` and
`q[i] = mu .+ theta[i]` read as `q[i]` (the form an inlined submodel writes
its locals in). Values are unchanged; the reverse gradient of that model at
20,000 cells took half the time. Data and computed arguments (`x[i]`, `x`,
`mu .+ v`) keep their check.

In a cell or scan state, the refusal for an array argument of a `~`
constructor now asks for one element (`x[i]`) and names the `@plate` line.
It no longer suggests the dotted constructor, which `~` refuses as well.

An indexed read of an unknown name in a cell's `~` (`theta[i] ~
Normal(nope[i], tau)`) is refused at lowering under its authored name, as it
was before 0.1.291, instead of at binding under a private column label.
`conditioned` names that are not Symbols raise `SurfaceLoweringError`, as
data names do, instead of a `MethodError`.

## 0.1.340

`to_wren` and `wren_source` translate programs that a Wren model states with
constructs of its own, where they were refused before: latents drawn in a
`@plate` (into an array of the plate's length), `@scan` recurrences (a loop
after the seeds, with a step's draws in an array), arrays declared over labels
(`c[levels(g)]`, `c[unique(g)]`, read at the labels' positions; a `levels(g)`
axis is `DataAPI.levels(g)` as in the program, even where its module binds
another `levels`), joint draws
(`MvNormal`, `MvNormalCholesky`, `Dirichlet`, rows and columns of a matrix
declared with its axes, and observed `Multinomial` rows of `hcat` columns),
and submodel calls (one `@wren function` per submodel, observation streams,
reads of a call's locals and `merge` variants included). Sizes stay runtime
values: the translated function's text does not change with the data, and an
empty plate or range is an empty loop. The program's draw names carry over,
except that a scan the program packs into `_ppl_scan_z_<array>` names each
step draw on its own in Wren. A `@plate` that draws latents, or reads its loop
index other than as an index, is a plain loop rather than `@batch`. A latent count drawn in a
`@plate` or a scan is held in a `Vector{Int}`. A joint draw or a slice that
observes an array with `missing` entries is refused, since a distribution of
vectors has no density at a missing entry. Distributions WrenDists lacks
(`LKJCholesky`, `Ordered`, `MvTDist`) remain refused with that reason. The
guide "Wren program constructs" lists each construct and what is not
translated yet.

## 0.1.339

A row-by-level definition (`@plate for j in levels(g); c[j, 1:K] = …; end`,
also as a merge overlay into a submodel) lowers in a model module that binds
no function named `levels`. Its stacked rows count the axis with
`DataAPI.levels(g)`, as every `levels(g)` axis reads, instead of calling
whatever `levels` the model module binds; before, such a module failed with
`definition c = … calls levels, which is not defined in module …`. A value
call the model itself writes, such as `s[indexin(levels(g), g)]`, still calls
the module's `levels`, as every function call in a definition does.

## 0.1.338

The trials of an observed `Binomial`, `BetaBinomial2` or
`ZeroInflatedBinomial` array, or of `Binomial` mixture components, may be
integer model state: a latent count shared by every observation
(`detections .~ Binomial.(N, p)` with `N ~ Poisson(lam)`, the repeated
detections of an N-mixture model), one count per observation from a
declared array or a `@plate` cell, or a definition reading integer state
and data. The value travels with the integer state of each evaluation,
natively, in prepared samplers and in emitted JAX; an observed count above
its trials has density `-Inf`, as in `Distributions`.
`LikelihoodSpec.trials` may hold the new `TrialsValue`. Trials computed
from a real-valued parameter are refused, and `Multinomial` trials remain
data, because each row's counts must sum to them.

## 0.1.337

Labels under a `Categorical` whose probabilities are not a sampled simplex
skip their missing entries, as a response's do: `y .~ Categorical(p)` over
given probabilities, `y .~ Categorical.(ps)`, a plate's `y[i] ~ Categorical(p)`,
and probabilities computed in a plate cell (`w[i] ~ Categorical(phi * theta[:, doc[i]])`)
used to throw `MethodError: _ppl_categorical_logdensity(::Missing, …)` when
evaluated. So does any caller-owned law observed entry by entry with `.~`
(`y .~ LogDensity.(f, …)`). Binding holds such an array, when its type
admits `missing`, as owned concrete storage beside a presence mask that the
program reads, so one program serves every absence pattern; all-missing
labels bind as `Int`. A law whose events span several entries cannot skip
one: `bind_data` refuses missing entries under an undotted declaration
(`y ~ MvNormal(…)`, `y ~ LogDensity(f, …)`), under `eachrow(Y) .~ …`, and
inside an array per plate index, with a `ContractValidationError` naming the
observation, where these failed when evaluated. The same arrays without
missing entries bind as before.

The Wren translation carries missing labels under a `Categorical` of given
probabilities both ways, shared and per column.

## 0.1.336

`Poisson` and `NegativeBinomial` declarations are integer parameters: an
unobserved count's value travels beside the real vector, like that of a
`Binomial`, in every query that takes integer values, scalar, array or plate
cell. A latent count can be the trials of a scalar observation
(`detected ~ Binomial(N, p)`). `marginalize` and `prepare_gibbs` refuse a
count by name, because its values have no upper bound; restricted to an
interval with a finite data bound, it is enumerated.

The Wren translation carries these counts both ways, `PoissonLog(l)` as
`Poisson(exp(l))` and WrenDists' `Geometric(p)` as `NegativeBinomial(1, p)`.
An observed array with missing entries translates both ways too: Wren
observes each entry under `if !ismissing(y[i])`, which skips the entries an
`@rkppl` response skips.

## 0.1.335

A computed bound of a broadcast array prior is its named definition, as a
scalar prior's already is: `s[1:K] .~ restricted.(Normal(0, 2), max(0.0, lo),
hi)` and `truncated.(D, lo + 1, hi)` lower as if `s_lower = max(0.0, lo)` were
written first, instead of failing with `truncation bounds must be literals`.
The bound may be a number shared by every element or an array with one bound
per element (a literal array included); a data-only bound is computed at
binding and a parameter-dependent one in the graph. A changed data bound needs
no relowering, and its value is never written into the program; as for a bound
written as a name, a shared bound's finiteness still selects the transform when
the data are bound. Vector density factors (`d .~ restricted.(…)`) take the
same bounds.

## 0.1.334

Scoped `merge` overrides can replace array rows with an explicit `@plate`
whose outputs belong to one submodel call. The loop, lexical temporaries and
multiple outputs stay together; nested calls and reusable submodel variants
retain the same replacement semantics. This also lets a non-centred overlay
preserve earlier observation-wise arithmetic when exact native-gradient
continuation is required.

## 0.1.333

A `@plate` cell's observation keeps its inverse link again, as it did before
0.1.290: `y[i] ~ Bernoulli(logistic(a + b * x[i]))`, the same link through cell
locals (`p = logistic(eta); y[i] ~ Bernoulli(p)`), and `Poisson(exp(...))` lower
with `LogitLink` and `LogLink`, so the density and its gradient use the stable
linked form instead of `log(logistic(eta))`, which reached `-Inf` for a large
`|eta|`. The cell's number check on the undotted constructor's argument now
applies to the link's argument: it refuses the same values, a whole vector
under the link included, with the "must be numbers" refusal instead of
Julia's `MethodError`.

A product with a design matrix in a definition (`P = X * B`, also when a
submodel returns `X * beta`) is a per-observation value again, as it was before
a definition over declared values took Base's operators. Its rows are the
matrix's observation rows, so a column read `P[:, j]` in a cell is a view of
the cell's row instead of a copy. Values are unchanged; a cell query of such a
model takes about half the time and 64 fewer bytes.

## 0.1.332

Binding an explicitly indexed plate keeps private cell columns on the plate's
own axis when its cell count differs from the response row count. Frozen
preprocessing can replay without nested array training inputs: `FrozenValues`
retains recursive type and shape descriptors, including ragged element shapes,
and no training values. Supplied public cell values remain query boundaries.

## 0.1.331

Per-cell `LKJCholesky` JAX emission accepts the built-in lower and upper
orientation characters. This uses ReactiveKernels' general character
translation; the dependency floor is ReactiveKernels 0.1.514.

## 0.1.330

LKJ Cholesky transforms retain row scales in log space from the unconstrained
coordinates. The prior and Jacobian remain accurate when `tanh(u)` rounds to
±1, including for stacks and plate cells, and ordinary Enzyme derivatives
remain finite in those tails. Supported JAX factor emission uses the same
stable formulas. Factor entries use the same log scales. LKJ declarations
over `levels(...)` again reach their stack lowering
instead of the joint-cell rejection. Requires LogExpFunctions 0.3.6 or the
already supported 1.x versions for `logcosh` (introduced in 0.3.6), and
ReactiveKernels 0.1.513 to retain non-allocating factor storage.

## 0.1.329

Public per-cell values remain graph boundaries when preparing a HAVE/WANT
query. Supplied submodel columns, including data-derived positions and ragged
latent arrays, cut their original producers instead of recomputing them from
fitted inputs. Shared private cell work remains shared, and plate composition
runs after the query boundary is selected.

## 0.1.328

Multivariate Normal and Student-t covariance/scale factorizations use
LinearAlgebra through RK's numerical adapter instead of separate handwritten
loops. Element types, matrix results, symmetry and shape validation, and
positive-definiteness errors are preserved. Float64 destination calls retain
shape and alias checks. Requires ReactiveKernels 0.1.503.

JAX emission also translates the existing preconstructed-observation density
wrapper, preserving its shared law and covariance factor.

## 0.1.327

Discarded density-factor catalogues and queries no longer leave their graphs
and data-prefix caches retained by a long-lived binding. Live queries keep
their prepared values, and authored data definitions remain shared across
graphs of the same binding. Requires ReactiveKernels 0.1.498.

## 0.1.326

`prepare_cell_factors` again exposes row terms for weighted observations of
joint cell latents, with weights and indices in separate columns or in
per-cell NamedTuples. Term values, packed-coordinate footprints and ordinary
gradients support repeated indices and empty rows as data sizes change.
Requires ReactiveKernels 0.1.493 for the bound-input composition repair.

## 0.1.325

`L[i] ~ LKJCholesky(K, eta)` declares one correlation factor per cell in
`eachindex`, `axes`, and range plates. The same declaration works inside
per-cell submodels, including nested calls. Dimensions and concentrations
remain runtime inputs and may vary by index; factors with different widths
pack their own triangular coordinate blocks. Lower and upper factors reuse
the retained LKJ transforms and the RK distribution graph, with separate
prior and Jacobian terms and nested draw names.

## 0.1.324

The structure read-out of `jax_source(built, plan; structure = true)` follows
a declared matrix read with one index per axis. `z[g, 1]`, `b[g, 2]`,
`b[2, h]` and `b[:, 3]` now state an `index` term whose positions are in the
matrix's column-major order (`g .+ J` for the second column of a matrix with
`J` rows). Before, each read as `everything`. A value computed from the
matrix keeps its positions through arithmetic with scalars and with arrays
whose declarations give the same axes. So a block of effects written
`b = z .* tau[1]` and read as `b[level, 1]`, the form BayesianRegressionModels
samples for a group-level block, states `index` terms for `z` and `tau`, also
when a submodel returns the block and a call on the data computes `level`.

Broadcasts whose operands do not share positions keep their dependence and
linearity, but a gather from them reads as `everything`. Summing the whole
broadcast still states a `shared` read, without inventing element weights.
A block of a matrix (`b[g, 1:2]`), a product of two matrices, and a matrix
whose rows are simplexes read as `everything`, as before. The module without
`structure` is unchanged. Guide: "JAX structure read-out", section "Arrays of
two axes".

## 0.1.323

A plate cell draws a multivariate law per slice of an array it owns, as a
model states it for a declared array: `eachrow(v[i][1:n[i], 1:K]) .~
MvNormalCholesky(mu, F)` draws each row of `v[i]`, `eachcol(v[i][1:K,
1:n[i]]) .~ D(…)` each column and `v[i][1:K] ~ D(…)` one vector, for
`MvNormal`, `MvNormalCholesky`, `MvTDist` and `MvTDistCholesky`. A submodel
called per cell (`v[i] ~ law(n[i], K, L)`) may declare
`eachrow(b[1:n, 1:K]) .~ MvNormalCholesky(zeros(K), L)` (and the column and
vector forms) in its body, and a cell may declare its own bare local
`eachrow(b[1:n[i], 1:K]) .~ …`. The law's arguments are that index's values,
so a factor may come from the cell's own draws, `MvNormalCholesky(zeros(K),
tau .* L)` with `tau[1:K] .~ Exponential.(1)` in the same body, and per-slice
arguments broadcast as at model level (`MvNormalCholesky.(eachrow(M), Ref(L))`
gives row `r` the mean `M[r, :]`, `MvNormalCholesky.(mus, Ref(L))` the mean
`mus[r]`). Extents come
from data per index; empty indices hold `0 × K` arrays. Coordinates are
`v.b.<i>.<row>.<col>`, and `constrain(layout, u).v.b` holds one matrix per
index.

The cell adds the slices' density with that index's arguments, the density
the model-level declaration uses, and the cells stay one retained plate
iteration each. A scoped `merge` of the non-centred body per cell
(`v[i].z[1:n[i], 1:2] .~ Normal.(0, 1)`, `v[i].b = v[i].z * transpose(L)`,
0.1.309) replaces the declaration and gives the same coordinates and log
density as the hand-written non-centred plate.

Before, the submodel was refused, with and without the overlay: "submodel
`law` is called per cell (…), so its body holds what a cell holds: … unsupported
statement: `eachrow(b[1:n, 1:K]) .~ MvNormalCholesky(zeros(K), L)`". The
hand-written cell was refused too: "cell responses sample `name[i]` exactly".
Refused with what is supported: `Dirichlet`, `Ordered` and `ICAR` slices per
index, cells over `levels(…)`, and axes other than `1:n`.

## 0.1.322

JAX `prepare_data` reconstructs a response's observation indices from the
raw response when its plate uses `eachindex`, `axes`, or `:`. Python callers
no longer need to supply an internal `_rkppl_range_*` binding column. The
same generated module accepts changed data lengths, including empty and
ragged latent cells.

## 0.1.321

The structure read-out of `jax_source(built, plan; structure = true)` lists
every observed statement, and a statement's roles together read every
parameter its density depends on. Before, only statements of built-in
families were listed, each with only the parameters reaching the roles it
describes (`location`, `scale`, `trials`, `nu`): a statement of a caller-owned
law was missing from `STRUCTURE` and `observation_reads`, so "no observation
reads this array" and "a statement was left out" looked the same.

- A statement of a caller-owned law (`y .~ LogDensity.(f, x)`, a caller's own
  distribution type) has the law's name as its `family`, no `link` (`None`)
  and one role per argument that is a value of the model, named by position
  as written (`argument_2` is `x` above) or by keyword. Where each observation
  is scored with its own entry of the arguments (`.~` over a bound vector),
  the reads are followed as a built-in family's are; inside a `@plate` loop
  and for one law scoring a whole array they read as `everything`.
- The role `other` reads the parameters a statement's density depends on
  through no other role, such as the cutpoints of an ordinal family or a
  zero-inflation probability: `everything` for an array, a `shared` read
  without weights for a scalar. It has no `value`. A consumer that walks every
  role of a statement needs no change; one that reads only `location` and
  `scale` should also read `other`.
- A statement the read-out does not describe, such as a declaration given an
  observed value, is listed without a family (`None`) and with that role
  alone.

Modules of models whose roles already read every parameter keep their
`STRUCTURE` and tables; the docstring of `observation_reads` states the rule.

## 0.1.320

`merge` replaces complete indexed declarations inside anonymous `@plate`
blocks. A whole-name replacement or pin removes the old declaration, and a
replacement plate matches its complete axes, even when its loop binder has
a different name. Definitions and attached factors keep their separate roles
introduced in 0.1.315; a pin removes both. Other statements survive. Plate
outputs keep their array role before factor classification, so a dotted factor
on a computed plate vector is neither a scalar draw nor an absent response.
This lets a centered group law,
`c[j, 1:K] ~ MvNormalCholesky(zeros(K), F[j])`, be replaced by the
non-centred row definition `c[j, 1:K] = F[j] * z[j, :]` and a standard-normal
law for `z`. The original coordinates and prior disappear. Existing scoped
whole-name edits also reach these declarations.

Multivariate row laws inside plates accept varying arguments. Dotted normal
and Student-t slice constructors accept collections of mean vectors and
factor or covariance matrices, with ordinary Julia broadcast pairing;
`Ref` still marks a shared argument. Plate row definitions retain their row
and width loops, and per-level LKJ stacks accept a bound positive `K`,
including `K=1`. Their transforms and densities retain runtime iteration.
Selected likelihood partitions read the selected groups and strata through
these definitions. Independent LKJ density selections likewise read only
the selected factors. The stratified-law tests compare densities and ordinary
Enzyme gradients with independent references, including lower and upper LKJ
factors, and check runtime dimensions and partition locality.

Requires ReactiveKernels 0.1.487 for its row assembly operation.

## 0.1.319

The JAX structure read-out follows positional, single-output `@kernel`
calls through their authored graph. A basis matrix computed inside a kernel
and multiplied there by parameter coefficients now yields a `matrix` term,
including nested basis kernels with data-only plates and tuple outputs.
Parameter-dependent coefficient scales are named in `weight_reads`; their
term has `weight = "none"`. Read tables compute the inner data values from
each call's data arguments, so the module remains independent of data sizes
and values. Operations the reader cannot follow retain conservative reads.

## 0.1.318

A scalar definition in a plate cell can carry a density factor, as it can
at model scope: `t[i] = sum(x[i]); t[i] ~ Normal(0, width)` scores the
computed value without allocating another parameter or Jacobian. A
submodel called per cell can likewise write `t = sum(x); t ~ Normal(0,
width)` and return either `t` or another local. Returning `t` selects its
definition; the factor does not count as a second binding.

The existing JAX refusal for a dotted latent whose distribution reads a
sampled per-cell value still applies, including `x[1:n] .~ Normal.(0, s)`
when `s` is sampled inside the cell. Factors on sums of ragged latents with
data-only distribution arguments translate and use ordinary JAX reverse AD.

## 0.1.317

Loading a package that defines equality between its own type and a `Symbol`
no longer invalidates construction through the Base-number syntax walker,
scoped cell edits, cell gather checks or response-range binding. Those
paths compare syntax names and immutable Symbol paths without calling
generic equality on untyped expression fields or captured tuples.

## 0.1.316

A `@plate` cell reads its statements in dependency order, as a model does, so
where a local is declared no longer changes the program. Before, a cell
statement that read a local the cell declares further down, such as
`b = z .* tau` above `z[1:n, 1:1] .~ Normal.(0, 1)` in a submodel called per
cell, read `z` from its own per-index plate instead of the cell's local. Its
native Enzyme gradient then differed in the last bit (8.9e-16) from the cell
declaring `z` first, although coordinates and densities were equal. A scoped
`merge` that declares a fresh per-cell local (`v[i].z[1:n[i], 1:1] .~ …`)
places it at the end of the call's body, so the law plus its non-centred
overlay hit this against the hand-written non-centred submodel. Each such
declaration is now placed just before the first statement that reads it, and
all three spellings lower to one program with bit-identical values and
gradients. A cell that reads nothing before its declaration lowers exactly as
before. Statements at model scope were already order-independent.

## 0.1.315

`merge` distinguishes a computed definition from its attached density factor.
For `t = sum(x); t ~ Normal(0, s)`, overriding `t ~ ...` replaces only the
factor, and overriding `t = ...` replaces only the definition. The quoted
directive `merge(model, :(@remove_factor t))` removes the factor and keeps
the computation. These edits support scalar and dotted factors, scoped paths
such as `f.t`, and reusable submodel variants. For a call made in a plate
cell, the removal names the factor as the cell reads the call:
`merge(model, :(@remove_factor v[i].t))`. A NamedTuple pin removes both
statements and binds the supplied value without density. Previously a valid
definition-plus-factor pair was incorrectly rejected as a broken base.
A returned computed vector with a dotted factor also remains a computed
value when a submodel expands, rather than becoming a sampled output stream.

## 0.1.314

The structure read-out of `jax_source(built, plan; structure = true)` follows
a definition that reads data alone as the data value it is, whatever computes
it (a call, a kernel function, a plate), with the rank of the value the
binding has. A design matrix built in the program, `X = hcat(ones(length(g)),
x)` then `X * beta`, now states one `matrix` term of shape `(N, P)` for
`beta`, as a bound `X` does. So do the product a submodel returns
(`p ~ population_effects(X, 2)`, the form BayesianRegressionModels writes for
a population part), the matrix written where it is multiplied, and a basis a
kernel function computes (`PHI = basis(x)`, then `PHI * (tau .* z)`). Before,
`beta` read as an `index` term whose `index` ran over `1:N`, past the
array's `P` elements, and whose `weight` had shape `(N, P)` instead of the
`(N,)` the form states.

What else the read-out now states:

- An array of one element that every observation reads (`theta[1:1]` in
  `y .~ Normal.(theta, sigma)`) has the index 1 throughout. Before, its index
  ran over `1:N`.
- `X * (w .* beta)` with a data weight per coefficient states the matrix whose
  column `j` is `w[j]` times column `j` of `X`. Before, `w` was applied as one
  weight per observation.
- A product of data, `X * w`, is the vector the program computes. Before, the
  tables that read it computed the broadcast `X .* w`.
- A data matrix broadcast against an array (`X .* z`), and a product with data
  whose rank this binding does not give, read as `everything`.

A call of a kernel function with a parameter among its arguments
(`basis_product(x, z)`) reads as `everything`, as before: a product inside
the function is not followed yet. The module without `structure` is
unchanged. Guide: "JAX structure read-out", section "Data the program
computes".

## 0.1.313

A binding without the observed array (a design binding for prediction, or a
fit rebound without `y`) works when the observation loop runs over an
authored range, `@plate for i in 1:N` or `1:3`, as it does over
`eachindex(x)`. Before, when the observation's location read no per-index
data (`y[i] ~ Normal(z[i], 0.5)` with a latent `z`), binding refused with
`ContractValidationError: [y_resp] response slice :(y[1:N]) indexes outside
(1,)`. The absent response now covers the range's selected entries, whose
bounds are source literals or data: `predictive_targets(...).y.dims ==
(N,)`, and predictive draws equal those of the fitted binding at the same
seed and parameters. One program still serves the fitted and the absent
binding.

Three repairs to behaviour since 0.1.291 (`7d0f69c2d`, `919894f09`), each restoring what the
tests and `rkppl-use` describe:

- **A response loop over its own indices binds without the response.** In
  `@plate for i in eachindex(y); y[i] .~ D.(…); end` (also `axes(y, d)` and `y[:]`) the
  program read `y` to select the loop's other operands, so a binding without `y` refused
  predictive queries ("this binding leaves `y` absent …, and this query reads it"). Binding
  now supplies those indices as the internal input `_rkppl_range_<label>`, from `y` or
  from its sized stand-in when `y` is absent. One program still serves both bindings.
- **A dotted cell observed as one value per index draws one value per index.**
  `predictive_targets` reported `kind = :cells` for every dotted cell, so `y[i] .~
  Normal.(a + sum(times[rows[i]]), s)` with `y` absent drew one-entry vectors. A dotted
  cell now draws arrays per index only when its response holds arrays (the bound value, or
  the type the built program gives an absent one). When an opaque helper hides an array
  location, drawing and the raw predictive cut again refuse with the error naming
  `response_cell_ranks`, instead of drawing as if each index held one value. Densities keep
  Julia's broadcasting.
- **A latent prior's gathered argument is checked at binding again.**
  `@plate for j in eachindex(index); z[j] ~ Normal(0, scale[index[j]]); end` with an
  `index` entry outside `scale`'s declared positions bound silently and failed later with
  `BoundsError`. Binding now refuses it ("… holds indices outside 1:2"), naming the
  latent. Entries no cell selects are still not read. Conditional argument reads and cells
  chosen by sampled values keep Julia's bounds check at evaluation.

## 0.1.312

Two computed data definitions that share a graph node, such as two calls to
the same pure kernel with the same inputs, can both be bound by name. Queries
and direct preparation of the built kernel no longer fail with a duplicate
bound-port error. The computed definitions remain available as graph
producers. Requires ReactiveKernels 0.1.481.

## 0.1.311

`jax_source(built, plan)` takes a data-only value the program computes with
a helper neither `prepare_data` nor the functions translate as an input of
`prepare_data`, named in `UNTRANSLATED`, also when nothing has run on the
binding before. Binding leaves such a value to a query's preparation when a
parameter-dependent call reads it, as BRM's program for
`calibration = constant(opaque_scale(x))` does: `calibration` feeds the design
`X_mu`, which `pop_mu ~ brm_population_effects(X_mu, …)` reads. Before,
`jax_source` on a fresh binding raised `JAXEmissionError: … The recipe reads
data alone, and prepare_data does not compute it on the host either`, and
the same call after `prepare_query` or `frozen_values` on that binding
emitted the module. Now `jax_source` evaluates each data-only definition the
program computes that the binding does not hold yet, from the binding's data
as `frozen_values` does, and the binding keeps the value: the module is the
same whichever queries ran on the binding before. A definition that fails to
evaluate raises `ContractValidationError`, naming it.

## 0.1.310

A model definition keeps the level axis of its value where its other operands
are one entry per level read through a data-only helper, and a `@plate` cell
reads it by label as a model-level gather does. With the data-only stratum of
each level, `sg = s[indexin(levels(g), g)]`, a gather `tau[sg, 1]` has `sg`'s
own axis, so `c = tau[sg, 1] .* z` keeps `z`'s `levels(g)` axis (as
`c = 2 .* z` already did), and `c[g, :]` at model level and `c[g[i], :]` in a
cell both look the labels up. Before, `c` had no axes: the model-level gather
was refused as positional, and the cell read the label as a Julia position
(`ArgumentError: invalid index: "a" of type String`). So a law stated per
level, `c[levels(g), 1:1] .~ Normal.(0, tau[sg, 1])`, merged with the overlay
`z[levels(g), 1:1] .~ Normal.(0, 1); c = tau[sg, 1] .* z`, lowers, and its
values equal the per-observation non-centred body's (`b[i, 1:1] = tau[s[i], :]
.* z[g[i], :]`). Its gradient sums each level's adjoints in another order, so it
agrees to rounding, not bit for bit. A cell read of a definition whose axes are
not inferred, or with one linear index into a two-axis value, still reads
positions, as Julia does. A selected level subset reads zero at the omitted
levels, in a cell as at model level. A `:` index in a prior argument
(`Normal.(0, tau[sg, :])`) is no longer reported as an unknown name `:`.
`test/test_definition_level_reads.jl` checks densities against Distributions
and native Enzyme Reverse gradients against finite differences, with string
labels and integer labels other than `1:G`, and that more rows, levels and
strata leave the emitted kernel unchanged (snag `rkppl-stratified-c6ac425d`).

## 0.1.309

A scoped `merge` reaches a submodel called in a `@plate` cell. Name the
call's locals as the cell reads them and its arguments as the cell passes
them: for `@plate for i in eachindex(n)  v[i] ~ levels_law(n[i])  end`,

```julia
merge(model, quote
    v[i].z[1:n[i]] .~ Normal.(0, 1)
    v[i].b = v[i].z .* v[i].tau
end)
```

re-spells `levels_law`'s `b[1:n] .~ Normal.(0, tau)` non-centred in every
cell. The result lowers to the plan of the plate whose cell calls the
non-centred law, with the same coordinates (`v.tau.1`, `v.z.1.1`, …) and
density. As at model scope, a statement naming a local replaces its
declaration, a statement naming no local declares one at the end of the
call's body, and nested calls take longer paths (`v[i].s.w`). The index
name binds the cell index, so `v[j].z` works too. A variant
`merge(submodel, :(s.w ~ …))` now also applies its edits of nested calls in
every cell of a plate that calls it; they were previously dropped there.

Refused, with a message saying what to write: a per-cell local named
without the cell index (`v.z`), a pin of a per-cell call's local
(`var"v.tau" = 0.3`, or a variant's pin of a nested local called per cell,
which was previously dropped), and a path indexed at a segment that is not a
plate column.

## 0.1.308

NamedTuple fields in plate cells read their values without treating field
labels as captured model names or lambda locals. This repairs binding a
multi-history `@scan` inside a cell when only some of its named trajectories
are needed, including the per-country Imperial renewal model. Authored
NamedTuple cell values also retain their ordinary Julia captures, including
`v -> (a = a * v,)` when `a` is shared outside the lambda.

## 0.1.307

A scalar model parameter used as a per-level prior argument stays shared:
`@plate for k in levels(g); z[k] ~ Normal(a, s); end` lowers to the
whole-array prior `z[levels(g)] .~ Normal.(a, s)` when `a` and `s` have
scalar priors. Since 0.1.291, the constructor's number check had caused
an unnecessary plate of identical copies for each such argument. Cell-local
arguments and data whose shape is not proved retain their checks.

## 0.1.306

`jax_source(built, plan; structure = true)` adds the model's structure
read-out to the module, for any bound model, hand-written or BRM-emitted. The
constant `STRUCTURE` lists each observed statement with its family, link and
roles (`location`, `scale`, `trials`, ...), what feeds each role (a parameter,
data, a constant or a computed value with the parameters it reads and is
linear in), and for each parameter array the form of each read term; and each
named value that is linear in some parameter. `observation_reads(prepared)`
returns which elements each observation reads, as `index` (an element per
observation with its weight), `shared` (every element, with rank-one weights:
a scalar parameter, a sum over an array), `matrix` (a data matrix) or
`everything` (not followed); a weight that is not data is `None`. The tables
are data-only definitions of the program, so `prepare_data` computes them from
the data and one module serves every data set. `structure_values(u,
**prepared)` (with `cells`, `(q, chart, **prepared)`) returns the role values
and the linear named values at a point. Without `structure` the module is
unchanged. Guide: "JAX structure read-out".

Cells of `adaptive_centering_problem` and `jax_source(…; cells)` now accept a
latent whose support transform acts on each coordinate alone (positive or
bounded, besides identity). The map acts on its packed coordinates, so its
location and log-scale are on that scale: for `level .~ LogNormal.(mu, sd)`,
`mu` and `log(sd)`. A transform that mixes coordinates (simplex, ordered,
Cholesky factors) is still refused, with a message saying so.

## 0.1.305

`prepare_partition` and `prepare_partition_sampler` evaluate a partition
whose cells fill a component buffer, such as a whole-event `LogDensity`
mixture whose components are built per event. Every value call and gradient
used to throw `ArgumentError: this kernel was prepared from exemplar
argument types (Vector{Float64}, Int64, Nothing) and was called with
(Vector{Float64}, Int64, Float64)`: ReactiveKernels returned the partition's
value as its plan. The floor is ReactiveKernels 0.1.477.

## 0.1.304

A density-factor query (`prepare_query` or `prepare_query_ad` of a
`select_factors` selection) of a model with an elementwise two-axis array prior,
such as the group block `z[levels(g), 1:K] .~ Normal.(0, 1)` that BRM emits,
no longer throws `ArgumentError: plate_partition: a partition runs over a
one-dimensional plate domain; this plate's domain has 2 dimensions`. Since
0.1.291 such a prior's densities keep the array's axes, and the catalogue's
plate of those events had the array's two-dimensional domain. Every selection
reads each plate site of its catalogue, so every query of the model failed,
whichever events it selected (BRM's learned SVI centring of a model with an
authored vector the units own). The events' plate now runs over their linear
(column-major) positions, as their entries are numbered, and reads each
density there. Event identities and the sampler's program are unchanged.

A query computes such a site's densities a whole first-axis row at a time, so
a selection reads the rows its events lie in, and `factor_support` covers
those rows. A selection of whole rows, as a BRM unit owns its level's row of a
group block, is supported by exactly its own coordinates; one element of a
row is supported by the whole row, where RKPPL 0.1.281, which flattened the
array, gave the element alone. Its value and gradient are the element's own.

## 0.1.303

A `truncated` or `restricted` bound of a draw in a `@scan` lowers again when it
is written as a name or as `Inf`. Since 0.1.291, `@scan` checks every argument
of a draw's constructor as a number where the graph computes it, and the layout
read that check in place of the bound:

- in a `@plate` cell's `@scan`, a bound named by data or by a parameter
  (`innovation ~ restricted(Normal(0.2 * h[t - 1], s), lo, hi)`,
  `h[2] ~ restricted(Flat(), 0, ub)`) or a literal `Inf` was refused at
  lowering: `truncation bounds must be literals (a finite Real or ±Inf)`;
- in a model-level `@scan`, a literal infinite bound
  (`e ~ truncated(Normal(0, sd), lo, Inf)`) failed in generation with
  `unknown captured value Inf`, and adjacent seeds with the same named bounds
  took one layout block each instead of sharing one.

The layout reads each bound as written. The draw's density still checks it, so
a bound that is not a number is refused where the graph computes it, as Julia's
undotted constructor refuses it.

## 0.1.302

Data-only definitions retain their producers in the built model graph after
binding. For example, a model with `groups = vcat(g1, g2)` now supports
`prepare(built.spec; have = (:g1, :g2), want = :groups)` directly, including
cuts through dependent definitions. These cuts accept changed inputs without
rebinding the model and can partially evaluate definitions with `bound=`.
Ordinary bound model queries continue to use their cached values.

## 0.1.301

A `@plate` cell reads Base's named numbers as the numbers they name, as the
model level does: `w[i] ~ restricted(Normal(0, s[i]), 0.0, Inf)` leaves the
upper side open, exactly as the Float64 `Inf` does, inline or in a submodel
called per cell. Before, the name `Inf` as a cell prior's bound became a
value computed in every cell, which the layout took for a finite upper bound,
so the parameter took a bounded transform and the density was NaN. Julia
prints the number `Inf` as `Inf`, so a program printed as text and parsed
back now evaluates as the original. A keyword shorthand naming one in a
cell, `f(x[i]; pi)`, passes the number, as Julia's `f(x[i]; pi = pi)` does. A
model name or a model-module binding of the same spelling still shadows the
number.

## 0.1.300

**Breaking:** the bracketed joint-response form is removed.
`[y1, y2] ~ MvNormalCholesky([mu1, mu2], L)` is refused at lowering, and so
is every other `~` or `.~` statement whose left-hand side is a vector
literal. Write the rows the statement draws:
`eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))`.
Since 0.1.293 that statement lowers to the same joint response and generates
the same kernel. The refusal prints the refused statement respelled as rows.

One model needs more than the respelling. `hcat` joins columns of one
length, so a mean that is one number beside a mean with one value per row is
written as a column, for example `fill(a, length(x))`. The bracketed form
read each mean as a location that broadcast down the rows.

`merge` refuses an override written in the bracketed form with the same
message. A joint response is still replaced and pinned by its outcome
columns, through its row statement.

## 0.1.299

Binding a model whose `@plate for` holds a data-only `@scan` (a recurrence
over data within each subject) no longer raises
`ContractValidationError: [bind] … unsupported expression head do in a data
definition`. Such a column is evaluated as its kernel graph, as a column with
a nested plate is, and the names its cell reads exclude the scan step's own
formals and names.

## 0.1.298

A dotted `@plate` cell accepts a caller-owned law again:
`y[i] .~ LogDensity.(score, loc[i], sigma)`, where `score` is a function or
a `@kernel` of the model module. From 0.1.290 on, binding such a model
failed with `array plate column reads unknown name score`, because the cell
collected the law's name into a column of its own, as it does a model value.

A dotted cell's argument that names a binding of the model module is one
object for every index, as it is for a flat response
(`y .~ LogDensity.(score, loc, sigma)`). This covers a function or kernel
and any other constant that is neither a number nor an array (a type, a
constant object), written bare or through a module path (`Laws.score`), in
any argument position (`LogDensity.(score, SHIFT, loc[i], sigma)`). A model
name still shadows a module binding of the same name, and a constant number
or array is still read as an input.

## 0.1.297

`prepare_partition_sampler` with `partitioned` (a shared prefix) no longer
throws `PlanningError: authored call argument dependencies are cyclic` when
its residual keeps a checked call, such as the transform of a positive scalar
that only some partitions read (BRM's minibatch SVI of a panel with
district-year totals). Since RK 0.1.446 a plan orders each checked call after
its arguments by its producer map. The conditional residual renumbers its
recipes and kept the original map; the map now follows the renumbering.
`test/test_partition_prefix_checked_calls.jl` checks the value and gradient of
every partition, compact and dense, with and without the shared coordinates,
against the likelihood written out. `prepare_compact_cell_ad` with
partitioned coordinates and a cell query's local footprint
(`partition_footprint_kernel(q; shared = false)`) build the same conditional
residual; no test exercises them with a checked call yet.

## 0.1.296

A latent `@plate` takes its cell count from data:

```julia
@plate for i in 1:N
    z[i] ~ Normal(0, 1)
    y[i] ~ Normal(z[i], 1)
end
```

declares `N` cells of `z`. `N` is a bound number or any Julia expression of
data: `1:length(y)`, `1:size(X, 1) - 1`, or `N` from `N, D = size(X)`.
Before, lowering this loop failed with `MethodError: no method matching
iterate(::Expr)`; only a literal range, `eachindex(v)` and `axes(v, d)` sized
a latent. Binding evaluates the authored range as Julia, so a count below one
is an empty loop. The generated program reads the count as an input: bindings
with different counts, zero included, share one program, and coordinates
packed after the latent move with the count. Per-cell prior inputs
(`z[i] ~ Normal(mu[i], scale[index[i]])`) select the visited indices and obey
Julia bounds, as for the other latent iterators. A count that reads the
observed array itself (`1:length(y)`) binds as the latent's cell count, as
`eachindex(y)` does. `jax_source` reads the count too: at 0, 1 and 3 cells the
JAX log density equals the native one to `rtol = 1e-10` and its gradient
agrees with central differences to `1e-5`. A count that is not an integer, or
that reads a sampled value, is refused at binding.

Not built yet: a latent range whose first index is not the literal `1`
(`2:N`, `lo:N`), refused at lowering as before. Two limits of every loop over
an authored range, a literal one included, apply here as well: a binding
without the observed array fails where `eachindex(x)` sizes the absent
response, and `marginalize` refuses an integer latent sampled in such a loop.
Tests: `test_runtime_latent_plates.jl`.

## 0.1.295

Gaussian scan marginalization recognizes the numerical-result guards added
to scalar Normal constructors in 0.1.291. Centred recurrences, coupled states,
dependent seeds and grouped scans again retain their affine transition. The
integrated transition still checks the resulting constant and coefficients;
array-valued arguments and genuinely nonlinear state dependence remain refused.
Data-dependency classification visits each shared definition once per analysis,
avoiding repeated traversal when a coupled filter expands its affine graph.

## 0.1.294

A strict cell or partition query (`prepare_partition`, or `prepare_cell_query`
with `locality = :error`) accepts an observation loop whose cells hold one
array per index and read an argument that another `@plate` computes:

```julia
@plate for i = eachindex(a)
    mu[i] = a[i] .+ b[i] .* x[i]
end
@plate for i = eachindex(y)
    y[i] .~ Normal.(mu[i], sigma)
end
```

Since 0.1.291 such a loop selects its cells and their per-index arguments at
the loop's indices. That selection of an argument had no row form, so
`prepare_partition` refused the model with `PartitionLocalityError`
(`_ppl_range_values(…)` "has no row form"), and a cell query without
`locality = :error` computed the argument plate for every index. The
selection is now read at the query's rows: a partition computes its own cells
of the argument plate and reads its own parameters only, as before 0.1.291.
A loop over some of the cells (`for i = 2:5`) reads each selected cell's
argument at the loop's index. This is the program BayesianRegressionModels
emits for a `@plate for` cell that observes one array per subject, which its
minibatch SVI and per-subject SAEM partition by subject. Requires
ReactiveKernels 0.1.453.

## 0.1.293

Explicit joint rows take the structural joint response.
`eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))`
lowers like the bracketed form when its outcomes are bare data columns and
`L = sd .* C` multiplies a literally sized scale declaration
(`sd[1:K] .~ Exponential.(1)`) by an `LKJCholesky` declaration: one entry in
`plan.responses`, the joint contract checks at lowering, one plate without
matrices, and a sampler gradient that allocates nothing. In 0.1.291 this
spelling was evaluated as a general density that built its `hcat` matrices
at every evaluation. For two outcomes and 400 rows, one value-and-gradient
call took 922 µs and allocated 211 kB there, against 0.4 µs and no
allocation now; both give the same density and gradient. Every other row
statement (a data factor, `eachrow(Y)`, a scale vector sized by data, a
derived outcome) keeps the general density.

The mean columns follow `hcat`. Columns of one value per row give each
outcome row its own mean. One row of numbers (`hcat(a, 2a)`) is the mean of
every outcome row. A shared mean beside a varying one is a filled column
(`fill(a, length(x))`), which costs no allocation.

**Breaking:** inside that statement class, a number beside a column
(`hcat(a, mu2)`) is refused at lowering with the `hcat` rule; 0.1.291 raised
Julia's error at evaluation. The scale declaration must have positive
support and one entry per outcome, as for the bracketed form; 0.1.291
accepted such a model until it was evaluated.

`merge` replaces and pins a joint-row statement by its outcome columns, as
it does for the bracketed form: an override names the complete statement, a
pin supplies every outcome, and a statement for one member is refused. A
docstring before rows of columns documents each column. Rows of outcome
columns under `MvNormalCholesky` that use `~`, or name an outcome nothing
binds, are refused in those terms.

The bracketed joint-response compatibility form remains.

## 0.1.292

`jax_source` translates models with multivariate Student-t slices
(`MvTDistCholesky`, `MvTDist`, 0.1.290). This replaces "Not verified yet:
`jax_source` of a model with these slices" under 0.1.290. The parity case
`_JAX_CASES.mvt_slices` in `test/test_jax_source.jl` has a sampled `nu` with
the factor form over columns (`tau .* L` from an `LKJCholesky` factor) and a
literal `nu` with a scale matrix over rows. At its test point the JAX log
density equals the native one to `rtol = 1e-10`, its gradient agrees with
central differences of the native density to `1e-5`, and the float32 module
agrees with the float64 module to float32 rounding. The module is standalone
(`UNTRANSLATED = {}`).

The t density calls `loggamma`. From ReactiveKernels 0.1.443 on,
`jax_source` threw a `MethodError` in `_jax_rule_body` for a model calling
`loggamma` or `log1pexp`; 0.1.447 repaired it, so the `[compat]` floor for
ReactiveKernels is now 0.1.447.

Not translated yet: a literal matrix argument of a slice law, normal or t,
for example `MvTDist(nu, mu, [1.0 0.3; 0.3 2.0])` or
`MvNormalCholesky(mu, [1.0 0.0; 0.3 1.2])`. `jax_source` throws
`JAXEmissionError` ("the construct `typed_vcat` … has no JAX translation
yet"). Native execution accepts such a literal. For `jax_source`, pass the
matrix as data (`MvTDist(nu, mu, S)`), as the parity case does; a literal
location vector (`[0.5, -0.5]`) translates.

## 0.1.291

Built-in location-scale observations accept integer and Float32 numerical
arguments again after ReactiveKernels 0.1.443 began enforcing authored input
declarations. For example, `k ~ Binomial(n, p); y .~ Normal.(k, 1.0)` keeps
`k` as integer state and adapts its value at the distribution kernel's
Float64 port. Density and evidence endpoints use the same boundary.
Caller-authored distribution kernels retain their declared argument types,
including literal scales and the values returned by observation queries.


Selected cells retain their own missing-value masks. Nested selections keep
their authored observation names in queries, including frozen responses.
Mixture keyword values remain shared unless explicitly indexed; their axes
are independent of observation axes. Built-in mixture endpoints use the same
numeric port promotion as scalar priors, preserving caller-owned argument
types before that boundary.

Plate cells preserve Julia constructor broadcasting before their arguments
are collected into columns. A scalar response can broadcast against a
shared vector of distributions in each cell (`y[i] .~ Normal.(m .+ t, s)`).
Cells can explicitly declare a local array (`z[1:K] .~ Normal.(0, 1)`) or a
matrix row (`z[i, 1:K] .~ Normal.(0, 1)`), with runtime extents and ordinary
prior, transform and gradient paths.

Scalar scan seeds and steps accept `~` and `.~` with dotted or undotted
scalar constructors over numerical arguments. The authored recurrence and
inactive-cell evaluation boundaries are retained.

**Breaking:** undotted scalar constructors inside plate and scan cells no
longer silently treat array arguments as per-element values. This applies
equally to data, definitions and sampled values, including per-level priors.
Use an indexed numerical argument for one draw, or explicitly broadcast the
constructor and `.~` for an array of draws.

Scalar distribution constructors retain Julia broadcasting semantics on
declared arrays, observations and defined values. `D(args...)` constructs one
distribution; `D.(args...)` broadcasts that constructor. A dotted scalar
constructor over numbers still produces one distribution. Consequently, for
scalar `a`, `m` and `s`, `a ~ Normal(m, s)`, `a ~ Normal.(m, s)`,
`a .~ Normal(m, s)` and `a .~ Normal.(m, s)` express the same density.
The plain `~` still requires one draw: an array of distributions is not one
distribution.

Explicitly conditioned `.~` statements retain their observation role when
the value is scalar or absent. An otherwise unbound bare `.~` statement whose
constructor is known to produce one scalar distribution can declare a scalar;
to omit an observed scalar's value, retain its existing plan or name it in
`conditioned`. An array-valued constructor such as `Normal.(mvec, s)` retains
the omitted-observation route when its bare target is neither supplied nor
explicitly declared. Declaring that latent array requires its own axes.

Declared array priors use Julia's broadcast axes for dotted scalar
constructors. A length-one vector argument extends across a declared vector;
for a 2 × 3 declaration, a length-two vector varies by row and a 1 × 3 row
varies by column. These forms previously failed the exact-size check.
Incompatible axes remain errors. Dimensions are read from runtime inputs.

**Breaking:** an array in a scalar family's numeric argument is refused in
an undotted constructor.
`x[1:n] .~ Normal(mu0, s)` with a vector `mu0` used to lower and give each
element its own mean. It is now refused with a message that names
`Normal.(mu0, s)`; write the dotted constructor to read an argument per
element. The same holds inside a wrapper (`truncated.(Normal(mu0, s), lo, hi)`,
`truncated(Normal(mu0, s), lo, hi)`), for the thresholds of an ordinal
response and for a density factor on a vector definition. A top-level
`z ~ Normal(zeros(n), 1)` is refused too; declare the intended array as
`z[1:n] .~ Normal.(0, 1)`. The refusal comes
at lowering where the argument's shape is known (a declared array or literal
vector), and from `bind_data` for a direct data input, whichever values the
plan was lowered beside. Computed arguments, including module function
calls, are checked where the graph computes their results. An undotted wrapper around a dotted scalar constructor
(`truncated(Normal.(mu, s), lo, hi)`) accepts number arguments, for which
the broadcast produces one distribution. Array arguments are refused,
naming `truncated.(…)`, because the undotted wrapper requires one distribution.
The `lower` and `upper` keywords of `truncated` and `censored` retain
Julia's open-endpoint value, `nothing`. A bound expression may return a
number or `nothing` at each evaluation. Keyword arguments stay shared under
broadcasting; per-element array bounds use positional arguments to the
dotted wrapper.

An observed array takes the undotted constructor: `y .~ Normal(m, s)` with
number arguments shares one Normal across observations, as does
`y .~ Normal.(m, s)`. Before,
it was refused with "broadcast the object". This covers the scalar response
families, the fused heads (`BernoulliLogit(eta)`, `PoissonLog(eta)`, …) and
the wrappers: `truncated`, `censored` and `interval_censored` undotted, and
each of them and `weighted` dotted around an undotted distribution
(`weighted.(Normal(m, s), w)`). An array argument is refused as on a declared
array. The leveled families (`CategoricalLogit`,
`OrderedLogistic`, `Ordinal`, `Multinomial`) and `MixtureModel` lower dotted
only; undotted, their refusal now says that one distribution for every element
is not built. `x[1:n] .~ Ref(Normal(m, s))` and
`y .~ Ref(Normal(m, s))` explicitly share the one constructed Normal.
`Ref` does not make an invalid constructor valid: `Ref(Normal(mu0, s))`
still fails when `mu0` is an array. A law whose constructor takes a whole
vector keeps that vector (`y .~ Categorical(w)`,
`eachrow(B[…]) .~ MvNormal(mu, S)`, `b[1:K] ~ MvNormal(mu, S)`).
Retained RK-owned law values, including laws over vector-valued events,
broadcast as shared scalar objects; they do not require `Ref`.
This scalar-family repair does not change caller-owned types' broadcast
contracts or reinterpret arbitrary `Ref` operands.
Inside a dotted scalar constructor, `Normal.(Ref(m), Ref(s))` reads the
shared numbers. An undotted `Normal(Ref(m), s)` still receives a `Ref` and
is invalid.

Observed scalar-law slices retain their authored selection. For example,
`y[1:2] .~ Normal(m, s)` uses the first two observations when the bound `y`
has three elements; changing the unselected tail does not change its density.
Authored loops and data-indexed gathers follow the same rule, including
empty selections. This replaces the previous full-response coverage refusal
with exact Julia selection. Bounds checks remain, and
missing entries are skipped automatically within the selected entries.
Array-valued observation cells select their outer cells and per-index
operands before evaluating each cell's broadcast.

`StructuralPlan` records `number_arguments`: the data an undotted constructor
reads as an argument, each with the message a binding raises for an array
there. Its `observation_names` map retains public names for selected responses.
The shorter positional constructors supply empty records for both fields.
Wren's `@addloglikelihood value` translates to a fresh named value scored by
`LogDensity(identity)`. Its contribution belongs to `likelihood`; the model's
prior remains separate. Generated names avoid every authored input and
definition, including later definitions. A derived observation that aliases
a scalar input validates as a scalar and binds its graph node once.

Observation loops may use data-derived colon endpoints, including `1:N`
after `N, D = size(X)`. Binding evaluates those endpoints from data, and
emission retains the runtime range. The observation scores exactly those
indices, including empty and shifted ranges, with ordinary bounds checks.

Named deterministic definitions over declared inputs retain ordinary Julia
arithmetic before shape inference. Names-only lowering accepts scalar
`v = m + t`; `v = m + s` no longer silently stretches unequal vector lengths.

A dense matrix column used as a categorical law is validated without an
escaping copied vector. Its density reads the observed matrix entry;
other array implementations retain their ordinary column-indexing behavior.

Vector-law observations preserve their constructor's Julia broadcasting.
Categorical probabilities may be bound data or computed values; a shared
vector uses `Categorical(p)`, `Categorical.(Ref(p))`, or
`Ref(Categorical(p))`, while `Categorical.(ps)` constructs one law per
element. Declared categorical arrays follow the same constructor boundaries.
Shared vector-law constructors validate even with empty observations; a
genuinely empty constructor broadcast constructs no laws.

Whole observed vectors support `y ~ MvNormal(mu, S)`. Matrix rows and explicit
joint columns support `eachrow(Y) .~ MvNormal.(eachrow(M), Ref(S))` and
`eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(mu1, mu2)), Ref(L))`.
Shared RK-owned laws and explicit `Ref` work for observed and declared
slices; a singleton mean slice broadcasts over multiple slices.
Explicit joint rows track every outcome column when binding a prediction
design. Prior and mean queries work with omitted outcomes; a query that
reads an omitted outcome refuses it by name.
Generated array inputs preserve element type and rank without requiring
dense storage, so views and absent-array placeholders satisfy the signature.
Real scalar inputs admit their represented type or its matching absence
marker. Reading an omitted conditioned scalar raises `AbsentObservationError`;
unused raw queries keep working, including for integer observations.

**Breaking:** `Categorical.(p)` no longer silently treats a vector of scalar
probabilities as one categorical law. It calls the constructor on each
entry, including the ordinary integer category-count overload and scalar
probability domain checks. Use one of the shared-vector forms above.
Likewise, a dotted caller-owned constructor on the right of `~` no longer
changes that operator to `.~`; an array of laws requires `.~` unless that
array itself implements a whole-event sampling law.

The bracketed joint-response compatibility form remains until its consumers
adopt explicit row syntax.

## 0.1.290

Multivariate Student-t slice priors: `eachrow(B[a, b]) .~ D`,
`eachcol(B[a, b]) .~ D` and the one vector `b[ax] ~ D` take
`D = MvTDistCholesky(nu, mu, F)` (Stan's `multi_student_t_cholesky`: `nu`
degrees of freedom, location `mu`, scale matrix `F * F'` with `F` its lower
Cholesky factor) and `D = MvTDist(nu, mu, Sigma)` (Distributions.jl's
constructor, `Sigma` a symmetric positive-definite scale matrix). `nu` is a
shared positive scalar: a literal, data, a definition or a sampled
parameter. The location is shared or per slice
(`MvTDistCholesky.(Ref(nu), eachrow(M), Ref(F))`); the scale is shared. The
slices are centered (the entries are the coordinates), as for the
multivariate normal slices, whose solve and factor checks they share. A
density factor on a vector definition (`d ~ MvTDist(nu, m, S)`), pointwise
queries (one density per slice) and prior draws (with Distributions
loaded) cover them too. `0 < nu < Inf` is checked at runtime
(`ArgumentError`); a literal `nu ≤ 0` is refused at lowering. Before,
`MvTDistCholesky` was no RKPPL name (`lower_rkppl` threw "calls
`MvTDistCholesky`, which is not defined") and `MvTDist` went to the
external-law protocol, which reads no slices ("sampling RHS MvTDist needs
sampling_geometry for parameter use").

The factor and covariance checks the multivariate normal slices share with
these name both families: "MvNormalCholesky or MvTDistCholesky factor has a
nonpositive diagonal entry", "… is not lower triangular", "MvNormal
covariance or MvTDist scale matrix is not symmetric" / "… is not positive
definite". The checks themselves are unchanged.

Not built yet: a multivariate t observed one vector per `@plate` cell
(`y[i] ~ MvTDist(nu, mu, Sigma)`), a joint response
(`[y1, y2] ~ MvTDistCholesky(...)`), a vector latent per `@plate` cell,
and a per-slice `nu`. Not verified yet: `jax_source` of a model with these
slices.

## 0.1.289

A `@scan` seed or step takes keyword arguments as Julia does. A keyword's
name is not a model value, and the value it passes reads whatever the
statement may read: `sum(a[s] * w[t - s] for s in 1:(t - 1); init = 0.0)`,
`f(x, name = v)` and the shorthand `f(x; name)`, which passes the value of
that name. That holds for assigned seeds, deterministic and sampled steps, a
centered step, an innovation's arguments and an observed carried array.

Before, a top-level `@scan` read the keyword's name as a value. For a fold
written with `init`, the form a fold over a possibly empty range needs,
`build_kernel` threw ``ContractValidationError: … step leaf `init` is not a
scalar parameter or definition or supplied data value`` (`seed leaf` in a
seed, `unknown captured value` in a centered step). With a step local of the
keyword's name the model built, passed the keyword under the local's internal
name and failed at evaluation with a `MethodError`. The front end also refused
a carried array, and a step local defined further down, that shares a
keyword's name. A `@scan` in a `@plate` cell already took keywords.

## 0.1.288

Wren models translate to `@rkppl` programs and back. With WrenCore and
WrenDists loaded, `from_wren(model)` returns the program of a `WrenCore.Model`
bound to the model's arguments and observing what it observes, and
`to_wren(program)` returns the Wren model of a captured model, a binding or a
bound plan. `rkppl_source` and `wren_source` return the translated source as
Julia expressions. The four names and `TranslationError` are public and not
exported. The translated model states the same joint density at the same
parameter values, under the same parameter names, with the target language's
own distributions.

A translation maps statement to statement: sampling statements, repeated draws
(`@iid` and declared arrays), loops (`for` and `@batch for`, dotted statements
and `@plate`), observations (`@observe`, conditioning and `|`), definitions and
tracked values. Wren's flat prior followed by an observation of the same
parameter is one `@rkppl` declaration, `restricted` on a bounded flat prior.
A statement without a counterpart throws a `TranslationError` that names it:
`@addloglikelihood`, branches, submodels, distributions of arrays, `@scan`,
joint draws and arrays indexed by labels among them. The guide "Wren models"
lists the statement and distribution tables.

Repeated Wren draws retain the distinction between a shared distribution and
a broadcast constructor. Translation to Wren checks undotted scalar
constructors even inside dotted `truncated` and `restricted` wrappers, so an
array argument cannot silently become an elementwise constructor call.
Destructuring assignments, `Categorical` observations, and finite-support
latent `Bernoulli`, `Binomial`, and `Categorical` values also translate; logit
parameterizations of latent Bernoulli and Binomial laws use the equivalent
probability-scale declaration. Integer values travel beside the continuous
coordinates. The self-contained Wren test modules run first in the suite so
a focused extension check does not load unrelated test dependencies.

## 0.1.287

`prepare_cell_factors` of a dotted observation of a gather,
`y[g] .~ Normal.(mu[rows[g]], sigma)` written inline or through a cell local
`m = mu[rows[g]]`, exposes one reduction, `_ppl_group_total`, with one term
per entry. `reduction_rows(f, 1, g)` are the entries' rows of `mu`
(`rows[g]`), each term is one entry's density and reads only what that entry
reads (`sigma` and its own row's coordinates), and the outer reads no
coordinate. Before, the cell had no reduction and its outer read every
coordinate `mu` reads, in every cell (todo 1pgzqtr).

A cell with no factored sum that gathers a computed value by an integer
vector (`m = mu[rows[g]]`) has the cell itself as its outer factor, so the
outer reads what `prepare_cell_query` reads, and under `locality = :error`
raises where the cell query does. Before, it was the cell flattened into
ordinary recipes, where that gather read all of `mu`: a multivariate
observation of a gathered mean and an observed `@scan` of a positive-support
family (no entry plates) read every series' states. Other cells with no
factored sum keep the flattened outer, which reads the same. Values are
unchanged.

A sum over a Boolean mask gather (`mu[mask[g]]`) is no reduction, and its
outer reads `mu` whole, as the cell query does. The mask was taken for the
sum's row labels, and preparing such a cell's factors failed with a
`DimensionMismatch` or `BoundsError`. Requires ReactiveKernels 0.1.441.

**Breaking:** `cell_reductions` of a dotted cell over a gather gains one
entry, so a consumer that took that cell as one term (BRM's sparse Laplace)
receives its entries as terms.

## 0.1.286

Cell-factor queries (`prepare_cell_factor_query`), operators
(`prepare_cell_factor_ad`) and accumulators (`prepare_cell_accumulator`) cross
the world-age barrier of their calls as references. They were immutable and
held their prepared kernels inline, so every call copied them into boxes at
`Base.invokelatest`, and an operator's derivative verb was forwarded
unspecialized and boxed its prepared operator again. They are now mutable,
like `SamplerQuery` and `CompactCellAD`. A call allocates what its prepared
kernel or operator allocates, plus the result box. Bytes per call of an
observed AR(1) scan term at 8 packed coordinates, fresh processes, Julia
1.10.12 with Enzyme dogfood: value 4,240 → 1,744, gradient 7,712 → 2,208,
Hessian-vector product 14,160 → 2,880, `accumulate_cell!` 12,608 → 7,552.
Values and gradients are unchanged. A Reverse derivative still allocates a
zero copy of the packed base per call, which is Enzyme's (snag
`first-order-reve-a2566acf`).

## 0.1.285

Requires ReactiveKernels 0.1.440. A query that recovers conditional integer
state (the joint states of an eliminated integer, its ragged pointwise terms,
mixture latents conditional on it, a partially eliminated state) and its JAX
module work again: since ReactiveKernels 0.1.393 they raised
`MethodError: no method matching _batch_buffer!(::Base.RefValue{Any}, ::Int64)`,
and `jax_source` of such a model `ArgumentError: Union{} does not have
elements`. A sampler prepared under `RK_BATCHED_PLATES=0` after the default
one of the same build now runs its plates cell by cell, as asked.

## 0.1.284

`jax_source(built, plan; cells)` emits a module whose log density takes the
partial centering of selected latents as a runtime argument, so a JAX sampler
can adapt the centering on the device. `cells` has the grammar of
`adaptive_centering_problem`: each entry names a whole identity-transformed
real latent, its `location` and `log_scale` (a `Real` or the name of a scalar
or latent-shaped graph value) and its authored `target`. The functions take
`(q, chart, **prepared)`, or `(q, discrete, chart, **prepared)` with integer
parameters: `q` holds chart coordinates and `chart` is a dict with one value
per cell (a float, or an array of the latent's shape for one value per
element), which `jax.jit` traces, so one compile serves every chart value;
`prepare_data` is unchanged. Per element,
`m = t·loc + exp(t·ls)·(q − c·loc)·exp(−c·ls)` gives the model coordinate and
the log density adds `(t − c)·ls`. `to_model` returns the packed model
coordinates, `from_model` its inverse (when no cell reads another charted
latent), `endpoints` each cell's location and log-scale at the model point,
and `CELLS` the cells' names, targets and levels in level order. A cell whose
endpoints read another selected latent nests at its model value. The chart is
part of the RK graph, so its endpoints are computed once with the model's own
terms: on a grouped regression, a chart composed in JAX around the
model-coordinate module compiled its value and gradient to twice the model's
matrix products, and the charted module to the model's count
(`benchmark/jax_chart_sharing.jl`). A `source` field, non-identity
transforms, an endpoint reading its own latent, cycles between cells and
`markov_chains` marks are refused, and so is a model whose generated program
would read a selected latent's packed coordinates directly instead of its model
value. Without `cells` the module is unchanged
byte for byte. The guide page "JAX partial centering" gives the re-charting
recipe.

## 0.1.283

A fully observed `@scan` whose seed or step law has only written numbers
(`s[1] ~ Normal(0, 1)` with `s` observed) binds again. From 0.1.274 binding
evaluated that entry's density as a value of the data alone and refused its
endpoint call (`ContractValidationError: … unsupported call head`). The
plate's cell now runs as its kernel (probe row A16 of
`benchmark/near_miss/probe_families.jl`).

A predictor that gathers a definition reading undeclared names
(`b = z .* tau[1]; mu = b[level, 1]`) is refused naming them: "predictor mu
reads `z` and `tau`, which are not data columns, definitions, or declared
parameters", with the declaration to write. It previously said "factor
indexing takes `coefficients[group]` exactly".

A named column gather read directly by an elementwise broadcast that is not
arithmetic (`ranef = b[g, 1]; p = logistic.(a .+ ranef)`) borrows a read-only
view, as the inline `b[g, 1]` does, instead of copying a row vector. Both
spellings now allocate the same bytes for a value and its gradient. A
broadcast that also reads a name the body does not bind keeps the copy.

Inside a cell `@scan`, the composed scalar read `mu[rows[g][t]]` gives the
density and gradient of `mu[rows[g]][t]` and of `m = mu[rows[g]]`, at a cost
linear in the series length (pinned; it lowers since 0.1.274). Outside a
`@scan` it stays refused ("cross-index reads need `@scan`").

## 0.1.282

The first binding of a design that omits a dotted `@plate` response
(`y[i] .~ D.(…)`) reads the response's cell rank off every law argument the
cell reads per index, a cell local included: a location computed in the cell
(`loc = 1.0 .+ 0.1 .* conc[rows[i]]`, `conc` from a helper) and a scale
(`s ./ sqrt.(k[i])`) each make it hold one array per index, as
`response_cell_ranks = (y = 1,)` does. Before, only a location defined by its
own `@plate` was read, so such a response bound one value per index, and its
predictive node held an array per law argument: `prepare_predictive` raised a
`MethodError`, and a cut vectorized over draws refused the node with
`position output arrays must have numeric elements`. A reduction of the same
local (`1.0 + 0.1 * sum(conc[rows[i]])`) still gives one value per index.
When no argument's rank can be inferred (a helper whose result Julia cannot
infer) and the laws turn out to hold arrays, the predictive node raises a
`ContractValidationError` naming the response and `response_cell_ranks`.

## 0.1.281

An observed cell `@scan`'s length check formats the array's name (`y[g]`)
only when it fails. A cell factor term evaluates the check in every call, and
the formatted name cost 264 bytes and about 1 µs per term. Requires
ReactiveKernels 0.1.436, whose cell factors read a scan bound `length(time)`
or `length(m)` of a gather `m = mu[rows[g]]` from the gather's index: a term's
cost no longer grows with its series, and the `length(m)` spelling gives one
term per entry instead of keeping the total in the outer factor.

## 0.1.280

`lower_rkppl(model::RKPPLModel, data; conditioned, frozen, cache)` takes the
`frozen` and `cache` keywords of `lower_rkppl(ast, data; …)`, with the same
meaning. Before, the model method took only `conditioned`, and any other
keyword, `frozen = nothing` and `cache = nothing` included, raised a
`MethodError`. A model carrying deferred scoped `merge` edits must be lowered
as the model (lowering `model.ast` omits them), so such a model could neither
lower a data-free design from a `frozen_values` record nor reuse a stored
lowering. Now each input the record describes and the data omit is data of
its recorded type and size, the plan carries the record, and a
`LoweringCache` stores and replays the structural pass after the model's
submodels are expanded with its scoped edits. The model method still takes no
`mod`: a model lowers in the module it was captured in.

## 0.1.279

A `LoweringCache` reuses a program that calls a function the lowering module
itself defines, such as a helper a builder generates into its definitions
module (BRM's `constant(...)` emits one). The entry is keyed by that
function's identity: later calls from the same module, in the same process or
after loading a package image, reuse the structural pass, and a new method of
the function is called by the replayed plan as by fresh lowering. Another
module's function of the same name lowers anew. The entry holds the function,
and with it its module, until the cache drops the entry, so keep the cache
with the builder's definitions. Before, any such program took the ordinary
lowering path on every call.

## 0.1.278

A scoped `merge` statement whose path names no local of its call now declares
one there, as a fresh name does at model scope. Before, lowering refused it
with `merge scope (:x,) has no local z`: a scoped statement could replace a
call's local but not add one. One `merge` on the calling model can therefore
re-spell a law that a submodel states. Where `x ~ completed(missing_rows)`
calls a body with argument `rows` that draws
`y[axes(rows, 1)] .~ Normal.(mu, sigma)`, the overlay
`x.z[axes(missing_rows, 1)] .~ Normal.(0, 1)` with `x.y = mu .+ sigma .* x.z`
gives the non-centred model. The new statement joins the call's body where
`merge(submodel, …)` appends a fresh name, so the model has the plan, the
coordinates and the density of the one that calls that variant, or a
hand-written non-centred submodel.

A scoped statement is written in the calling program's names, as a scoped
replacement already was: the call's locals as author paths (`x.z`), its
arguments as the expressions the call passes (`missing_rows`, not `rows`).

Still refused: a path through a call the model does not make, an indexed
assignment to a local nothing declares (`x.c[1] = 2`), a pin of a local that
does not exist, and a new local named like an argument of the submodel. A
misspelled local in a scoped replacement (`z.w.tua ~ …`) now declares `tua`
beside `tau` instead of failing, as a misspelled name at model scope does.

## 0.1.277

A multivariate slice declaration (`eachrow(B[a, b]) .~ D`,
`eachcol(B[a, b]) .~ D` or the one vector `b[a] ~ D`) now reads its axes as
an elementwise declaration `B[a, b] .~ D.(…)` does. The level source of a
`levels(g)` or `1:length(levels(g)) - k` axis may be a definition computed
from data at bind, such as `gg = vcat(g1, g2)` or a table with one entry per
group, and an axis may be such a definition itself (`eachrow(B[lv, 1:K])`).
Before, a slice axis accepted only a data column there. A correlated block
over a level table the model computes then failed to lower with
"`levels(gg)` needs a data grouping column", at model scope and when the
table reached a submodel as an argument, while the elementwise declaration
on the same axis lowered. Coordinates and densities are those of the same
declaration over a data column with the same levels. A level source that
reads a parameter is still refused, now with the elementwise declaration's
message ("gg must be data").

## 0.1.276

A dotted `@plate` observation whose argument gathers a model value at the
cell's bound rows, `y[g] .~ Normal.(mu[rows[g]], sigma)`, also through a cell
local (`m = mu[rows[g]]`), keeps that read local in `prepare_cell_query`,
`prepare_cell_sampler` and their footprints: cell `g` computes `mu` at
`rows[g]` and reads only the coordinates those rows read, through gathers,
matrix products, `vcat` and a bound sparse product alike. Before, every cell
computed `mu` whole and its footprint held every group's coordinates, under
`locality = :error` too. A gathered value with no row form (one an ordinary
function computes) is now listed as `:whole` by `partition_locality` and
raises `PartitionLocalityError` under `locality = :error`; it was listed as
shared. So is a value gathered through one Boolean mask per cell
(`mu[mask[g]]`), which selects entries by value; written as plain indexing in
a cell local, that read made the cell query throw `BoundsError`. Densities and
gradients are unchanged, and so is the whole-model program, which still reads
the gather in place. Requires ReactiveKernels 0.1.426.

## 0.1.275

A dotted sum or product of three or more operands, `.+(a, b, c)` or
`.*(a, b, c)`, now fuses into its observation plate as the nested binary
spelling `(a .+ b) .+ c` does. BRM emits a predictor with a group effect
beside another row-length term as such a sum, `eta = .+(Intercept, ranef,
smooth)`, read through a link (`p = logistic.(eta)`). Before, that sum stayed
an ordinary broadcast, and its named column gather `ranef = b[g, 1]` was
copied into a row-length vector of its own. Now the plate reads the gather in
place, so the named spelling costs what the inline one does. The row-length term may be the result of a `@kernel` call, as BRM's
HSGP value is: the call still runs once, and the plate reads its result.
Densities are unchanged, because Julia's `+(a, b, c)` also folds from the
left. On a 2,000-row BetaBinomial2 logit model with a smooth, one
Enzyme-reverse gradient allocated 129 kB named and 97 kB inline before, and
32 kB for either now.

## 0.1.274

An observed `@scan` whose carried arrays are all observed data (no per-step
innovation, no history read), at top level or in a `@plate` cell, computes its
entries' conditional densities as RK plates instead of a sequential scan: one
one-entry plate per seed and one plate over the steps, whose reads `x[t - k]`
go through shifted index ranges, concatenated in entry order. Given the
parameters these densities are independent, so:

- `prepare_cell_factors` of a cell holding such a scan exposes one reduction
  over the series' entries. `reduction_rows(f, j, cell)` are the entry
  positions `1:n`, each term is one seed's or step's conditional density and
  reads only that entry's positions of what the cell reads (an AR(1) step
  reads the means of its own and the previous entry, through a cell-local
  `m = mu[rows[g]]` or a submodel's `mu[rows[g]]` argument), and the outer is
  their plain sum. Before, the series was one term in the outer factor,
  reading every coordinate the series reads.
- A top-level observed series' entry cells (`prepare_cell_query(built, plan,
  :y)`) read only their own entries.

Values, gradients, `likelihood` and `:pointwise` are unchanged, up to the
order of summation. `recipe_inventory` shows plates where it showed a
`:scan`, and `kernel_expr` and `jax_source` show the plates. A scan with a
carried array that is not data, a per-step innovation or a history read keeps
its sequential scan and one factor. A cell's bound that reads a
parameter-dependent value (`for t in 2:length(m)` with `m = mu[rows[g]]`) gets
the same plates but keeps the total in the outer factor, because the entries'
row labels then read parameters: bound such a loop by data (`length(y[g])`,
`length(time)`). A cell bound read from data that does not match the observed
array's length raises its `DimensionMismatch` when the model is built rather
than when it is evaluated. Needs ReactiveKernels 0.1.420.

**Breaking:** `cell_reductions` of a cell holding a fully observed scan gains
one entry, so a consumer that took that cell as one term (BRM's sparse
Laplace) receives its entries as terms.

## 0.1.273

`@rkppl` declarations expose their named helper and submodel calls to notebook
dependency analysis. In Pluto, editing a helper now reruns the dependent model
and its queries; previously a query could silently retain its old value.
This includes qualified and broadcast calls and calls inside submodel bodies
and keyword defaults. Capturing a model still leaves helper execution and
data binding deferred.

## 0.1.272

Repeated submodel calls in a `@plate` can observe a data argument directly
with `~` or `.~`, including after a nested deterministic plate. The shared
submodel validator still rejects assignments that redefine an argument.

## 0.1.271

A first `bind_data` with an omitted dotted plate response can infer array
cells from a computed location such as `mu[i] = a .+ times[rows[i]]`.
For an opaque location, `response_cell_ranks=(y=1,)` declares vector cells.
Rebinding inherits the declaration. Predictive draws take each cell's
dimensions from the current law arguments, including empty groups.

## 0.1.270

A truncated prior keeps staged `KernelBuildCache` assembly: the expansion
inlines the library normalizer kernel, which is now reused while its binding
and graph revision are unchanged. An edit to that kernel re-stages the
program.

## 0.1.269

- A native `@generate` block can call a submodel per record in a `@plate`.
  The indexed output holds the submodel's return. A generated binding such
  as `offsets = value.offset` exposes that local from the same draws.

## 0.1.268

- Restored `deepcopy` for bound plans that retain native draw declarations.
  Each copy owns its fitted data and resolves code in the original model module.

## 0.1.267

A `KernelBuildCache` hit for a model whose child kernel is called with a
computed argument or inside a `@plate` no longer expands the program. Each
build splices the child's current graph into fresh ports. A child in a lazy
branch still takes the current-operands path. Requires ReactiveKernels
0.1.405.

## 0.1.266

- Model export forwards the chosen ragged plate layout to the JAX emitter.
  A grouped export provides prepared layouts and device timing for the caller's
  own step at its candidate batch widths.

## 0.1.265

- Added native joint prior draws with `prepare_prior` and generated-only
  declarations with `@generate` and `prepare_generated`. Caller-owned
  sampling RHS types can define `sampling_draw(rng, law)`.

## 0.1.264

- Partitioned JAX modules export `prepare_unit_coordinates` and
  `unit_log_density_parts` for scoring a unit from shared and local values.

## 0.1.263

`prepare_partition` in generated JAX modules selects repeated row reads by
the number of distinct coordinates needed per unit. Adding unrelated table
rows preserves that reuse on the full-point `unit_log_density` interface.

## 0.1.262

`KernelBuildCache` reuses graph assembly for finite-interval parameters and
nested calls to imported numerical functions, including the matrix transpose
in correlated effects and the cumulative sum in monotonic effects. For child
kernels inside plates and helpers with computed arguments, each build expands
the current calls and can reuse the resulting assembly instructions.

## 0.1.261

`KernelBuildCache` now reuses graph assembly for models that call RKPPL's
positive or unit-interval bijector, including regressions with a sampled
positive scale.

## 0.1.260

- A caller-owned `KernelBuildCache()` can stage graph assembly for `build_kernel(bound; cache)` across independent fits and package-image workloads. Each build uses its current layout and bindings and has fresh editable ports.

## 0.1.259

A dotted observation inside a repeated submodel now retains its inner
broadcast when another response uses a fitted predictor. Both responses
can bind ragged readings. A custom log density receives each reading with
its corresponding scalar arguments.

## 0.1.258

`prepare_cell_factors` keeps a gathered sum in the outer likelihood when
computing its row labels requires the sampled point. This preserves checks
such as validating the indices against the length of a sampled vector.

## 0.1.257

`prepare_partition` can group the coefficient rows that a unit's common
observations read across independent feature columns. Its density and
gradient reuse those indices at every point. Requires ReactiveKernels 0.1.376.

## 0.1.256

`prepare_partition` of a partitioned `jax_source` module runs each event's
runtime checks of the data once, over all cells, and raises when the binding
fails one, as `log_density` does. `unit_log_density` and
`global_log_density` now evaluate models whose events contain runtime checks,
such as the shape check of a joint cell latent and the pivot check of a
Cholesky factor, instead of refusing them. Requires ReactiveKernels 0.1.369.

## 0.1.255

Density-factor selections can be reused by `prepare_query` and partitioned
`jax_source` when a new binding reconstructs the same categorical data in a
fresh pool. The binding check includes all entries, declared levels in order,
ordered status, array type and shape.

## 0.1.254

- **Breaking:** the fused GLM statements `y ~ NormalIDGLM(X, alpha, beta,
  sigma)`, `y ~ BernoulliLogitGLM(X, alpha, beta)` and `y ~ PoissonLogGLM(X,
  alpha, beta)` are removed. Lowering refuses them and names the statement to
  write: `y .~ Normal.(alpha .+ X * beta, sigma)`,
  `y .~ BernoulliLogit.(alpha .+ X * beta)` or
  `y .~ Poisson.(exp.(alpha .+ X * beta))`. A model states its per-observation
  likelihood, and the lowering of that statement carries the efficient
  computation.
- **Breaking:** `LikelihoodSpec` no longer has the `glm_alpha` and `glm_beta`
  fields or keywords, and the families `NormalIDGLMFam`,
  `BernoulliLogitGLMFam` and `PoissonLogGLMFam` are gone. A hand-built plan
  uses `GaussianFam`, `BernoulliLogitFam` or `PoissonLogFam` with a predictor.
  The all-fields positional constructors take two arguments fewer.
- `condition(plan; y = ...)` and `plan | (; y = ...)` rebind a bound plan
  whose model computes a design matrix (`X = hcat(x1, x2)`) read as a value,
  as in `y .~ Normal.(alpha .+ X * beta, sigma)`. The rebinding builds the
  matrix again from its columns. Before, it was refused with `column X is
  computed by the model (X = hcat(...)) — drop it from bind_data`.

## 0.1.253

Requires ReactiveKernels 0.1.360.

`jax_source(built, plan, observations; by, partitioned, global_factors, unit_factors, expected_layout)` exports the full sampler and constrain functions together with a shared density and an indexed unit density. The caller supplies disjoint atomic factor selections and passes the returned ownership data to the module’s `prepare_partition`. Each unit takes its own full packed point under JAX batching and differentiation.

## 0.1.252

- `jax_source` supports joint cell latents with translatable geometry and
  density endpoints. Each cell reads its own packed coordinates. The constrained
  shape and the packed size can differ and are recomputed by `prepare_data`.
  For vector-valued cells, `constrain` returns the padded constrained rows
  under the parameter name and their logical lengths under `<name>_lengths`.

## 0.1.251

Requires ReactiveKernels 0.1.358.

- A ReactiveKernels law with `location` and `scale` ports, a `logpdf` that
  takes one observation, and all kernel-valued arguments bound can serve as an
  elementwise response, including a law defined in the model's own module.
  `Cauchy`, `Laplace`, `Logistic` and the standardized `TDist.(nu)` join
  `Normal` and `StudentT`, for example `y .~ Laplace.(mu, sigma)`. The summed
  observation plate can compute a shared log scale once and group identical
  bound rows. All four new responses support weighting, truncation, censoring
  and interval censoring in native Julia and JAX. Additional numeric law
  parameters may vary by row.
- An inverse link may be named or qualified. `p = logistic.(eta)` followed by
  `y .~ Bernoulli.(p)`, and `LogExpFunctions.logistic.(eta)`, select the same
  natural-parameter likelihood as the inline `logistic.(eta)`. A qualified
  call is identified by its constant binding, including aliases and re-exports
  of the same function; a mutable global alias keeps ordinary call semantics.
  Other readers of the named value still get the value.
- An indexed observation with elementwise row arithmetic, such as `@plate for
  i in eachindex(y); y[i] ~ Normal(a + b * x[i], sigma); end`, exposes its row
  operands to grouping and regression statistics like the dotted form. Opaque
  calls and conditionals in the row expression stay in the indexed cell.
- For a one-based response vector, `y[:]`, `y[eachindex(y)]` and `y[axes(y,
  1)]` use the unsliced likelihood when their operands cover the same rows.
- A factor term (`alpha[g]` with declared levels) gathers its coefficients by
  level in every spelling: with a reference level, with missing labels, beside
  matrix terms and beside a scan. Preparation no longer builds a dense
  contrast matrix for the cases the direct gather did not cover, whose cost
  grew with rows times levels. The factor term contributes zero to the
  predictor for a row whose label is outside its declared axis, including when
  every row has the reference level.

## 0.1.250

- A submodel called in a plate can build an indexed fitted value and observe
  readings in an inner subject plate. Each endpoint keeps its own parameters.
  Pointwise densities follow the endpoint, subject and reading axes, including
  subjects with no readings. A named scale or degrees of freedom can be
  shared or supplied separately for each endpoint.
- Latent parameters indexed over an observed response read their packed
  length from the binding. One generated program serves different row counts.

## 0.1.249

- For a joint latent `theta[i] ~ F(args...)` with an ordinary Julia geometry,
  cell and partition footprints now report the packed coordinates of the
  selected cells. A unit that reads its own simplex keeps its own coordinates
  local in downstream inference. Shared arguments still contribute their reads.

## 0.1.248

- A joint cell latent's law may read a data array shared by every index,
  `theta[i] ~ F(length(alpha), alpha)` with `alpha` read whole rather than at
  the index. Every index's density and geometry endpoints receive the whole
  `alpha`, whatever the number of indices. Before, binding read `alpha` as one
  entry per index and refused it with `column length 3 ≠ n_obs 4` when the
  counts differed.

## 0.1.247

- The constrained factor of an `LKJCholesky` prior and its diagonal are each
  built by one helper (`_ppl_lkj_lower`, and now `_ppl_lkj_diagonal`) from a
  fresh `zeros`/`ones` array. With ReactiveKernels 0.1.356 or later, the
  default non-allocating sampler keeps one buffer for each, so its native
  Enzyme Reverse gradient no longer allocates them, and Enzyme's shadows of
  them, on every call. For a correlated `MvNormalCholesky` response with an
  `LKJCholesky(K, 2.0)` prior, those four arrays were the gradient's only
  allocations (384 B at K = 2 and 448 B at K = 3 per call, measured through a
  dynamically dispatched call that adds 32 B of its own); it now allocates
  0 B.

## 0.1.246

- A parameter geometry whose law has two or more arguments, for example a
  joint `@plate` cell latent such as BRM's simplex per cell, now compiles a
  type stable primal and native Enzyme derivative. So does a law given a type
  (`Law(Normal, loc, scale)`), and an endpoint written `(u, shape, args...)`.
  Before, Julia compiled the call to the endpoint for widened argument types
  (`Vararg{Any}`, `Type`), so every cell called `constrain` with boxed
  arguments and Enzyme differentiated it at run time (`runtime_generic_augfwd`,
  `runtime_generic_rev` and `jl_box_int64` at `_ppl_cell_joint_constrain`,
  with a type-stability warning at preparation). The endpoint wrappers now
  take `Vararg{Any,N}` and inline the endpoint call.

## 0.1.245

- `cell_pullback!` and partition-sampler gradients accept a shared prefix
  value that is a fixed-size immutable array, such as a StaticArrays
  `SVector`. Before, the pass threw `setindex!(::SVector, ...)` while zeroing
  that value's shadow.

## 0.1.244

- `indexed_value(name)` selects one authored plate row for `prepare_query`
  and `prepare_query_ad`. Supply a frozen packed base and coordinate positions
  at preparation, then pass the compact active vector and row index per call.

## 0.1.243

- Fresh `build_kernel` calls can reuse lowered graph construction instructions
  across models. Each model supplies its current helpers and recipe inputs,
  including when several tasks construct graphs concurrently.

## 0.1.242

- A sized prior inside a plate submodel can use a shared base distribution
  in `restricted.` or `truncated.`. For example,
  `x[1:n] .~ restricted.(Normal(m, 1), 0, Inf)` gives each element in that
  cell the Normal prior and a positive transform with its log Jacobian.
  Using `truncated.` also normalizes the prior over the interval.

## 0.1.241

- A Poisson-log regression without weights, evidence or a response range
  lowers to the summed observation plate every other count likelihood uses:
  a `logkernel` plate plus a `lognormalizer` plate whose sum folds to one
  constant at binding. Its whole-vector formula (`dot(y, eta) - sum(exp, eta)`
  with the generated names `_ppl_yf_<label>` and `_ppl_lfact_<label>`) is
  removed, so the general plate passes now apply to it: the predictor is
  computed inside the plate, and rows that repeat run once. Values and
  gradients agree with the removed formula to rounding. Timed against it in
  one process (2000 rows unless stated, Julia 1.10.12, Enzyme `dogfood`
  0.13.221, a Linux fleet host), density and value-with-gradient: one
  continuous covariate 8.0 to 4.6 µs and 13.8 to 10.7 µs; one covariate with
  five distinct values 7.95 µs to 117 ns and 13.8 µs to 277 ns; a cubic trend
  over 40 rows 215 to 154 ns and 377 to 326 ns, with one effect per row 236
  to 205 ns and 458 to 409 ns; a five-column design matrix unchanged.
  The Binomial-logit regression keeps its whole-vector form.

## 0.1.240

- A submodel called in a plate can declare an elementwise prior such as
  `w[1:prod(modes)] .~ Normal.(0, 1)`. Each call gets its own array under
  the submodel's name, with dimensions taken from that cell's bound data.
  A scalar prior in the same cell can use a computed per-cell lower or upper
  bound. Empty plates retain the declared rank of their array draws.

## 0.1.239

- Prepared `NegativeBinomial2` samplers can fold the count factorial sum
  into bound data. Pointwise queries continue to return full log densities.
  Finite Normal interval likelihoods share the interval probability with
  both endpoint derivatives and use log-tail subtraction for narrow or
  distant intervals.

## 0.1.238

- Packages can retain a `LoweringCache()` and pass it to
  `lower_rkppl(ast, design; cache, conditioned, frozen)` across image loads.
  Each call uses its own fitted values and recomputes data-dependent input
  classifications before reusing compatible structural work.

## 0.1.237

- A marginalized Gaussian scan in a plate can gather a shared predictor by
  each group's row indices in the observation offset, loading or scale.
  The index vector may be written inline or assigned to a cell local.

## 0.1.236

- Repeated sampler density calls reuse intermediate storage when unpacking array parameters, evaluating ordered slices and reducing categorical probability columns.

## 0.1.235

- `marginalize` integrates a coupled Gaussian scan inside a plate, including
  scans in per-cell submodels. Predictive and filtered values and conditional
  trajectory draws follow each group’s own observation sequence.

## 0.1.234

- Integer-array marginalization reduces the candidate scores in each element's
  plate cell. JAX emission supports the marginal density, pointwise terms and
  element posterior probabilities.
- Predictive queries over a marginalized integer array return one posterior
  mixture law per entry. Joint draws reuse an element's sampled component
  across all responses that read it.

## 0.1.233

- Rebuilding an eligible program from the same captured `@rkppl` model
  reuses its graph construction and sampler preparation. Each build has
  independent public ports and checks. Each binding supplies its own layout,
  prefix values and sampler buffers.

## 0.1.232

- `prepare_coordinate_conditional` follows a scalar parameter's packed read
  through its transforms and derived values. A hyperparameter used only in a
  group prior now skips the observation likelihood on each coordinate trial.

## 0.1.231

- `marginalize` carries a square root of the filtered covariance for a vector
  Gaussian scan. This preserves small observation and process variances when
  successive innovations differ by many orders of magnitude.

## 0.1.230

- The package image prepares a coordinate conditional and a marginalized
  state-space likelihood. Loading Enzyme also activates an image that prepares
  a mixed discrete/continuous Gibbs problem and the sampler used by batch SMC.
- A downstream package can call `prepare_coordinate_conditional` during its
  first model build in a precompile workload. It can immediately read the
  coordinate ranges of the newly generated program.

## 0.1.229

- Requires ReactiveKernels 0.1.325. A matrix of simplexes, one per row or
  column (`eachcol(W[1:K, 1:G]) .~ Dirichlet(alpha)` and its `eachrow` form),
  now constrains, takes its log Jacobian and evaluates its Dirichlet density
  in buffers the non-allocating sampler owns. An LDA-shaped topic mixture
  (K = 5 topics, 40 documents, 120 words, 3000 tokens) went from 128 KB to
  400 bytes per log density call, and from 305 KB to 7.7 KB per gradient,
  with bitwise-identical values and gradients.

## 0.1.228

- Loading Distributions or WarmupHMC after RKPPL can use precompiled model
  construction for binding and `build_kernel`. A separate image covers
  WarmupHMC together with Enzyme. Building these extension images takes
  longer once per environment and saves recompilation on a fresh process's
  first model.

## 0.1.227

- A sampler or SMC target prepared on another binding of one build
  (`prepare_sampler(built, plan, u)`, `prepare_smc(built, plan, u; …)`) reuses
  the build's earlier preparation: RK's bound template, its non-allocating
  program and the program of its gradient. Only the new binding's data prefix
  runs again, and its buffers are its own. For cumulative `update_smc`, keep
  the first batch's build: on RKPPLBench's batched-SMC regression (three
  coefficients, 100 rows per batch, one thread) a later batch's target took
  about 5 ms to prepare, against 170–280 ms before; a build per batch is a new
  graph, which prepares everything again. The ReactiveKernels compat floor is
  0.1.323, which provides the reuse (snag `rkppl-smc-with-d-80655b87`).

## 0.1.226

- Row-wise Dirichlet parameters now use the same column scan as column-wise
  parameters for their stick-breaking transform and log-Jacobian. Native
  reverse-mode differentiation of the scan passes the strict type-stability
  check. Each simplex keeps its declared row or column orientation.

## 0.1.225

- An integer array sized by an observation (`z[axes(y, 1)] .~ Categorical(w)`
  with `y` observed) no longer puts the binding's size into its programs. The
  program may not read that extent (a design binding may lack the
  observation), so `_integer_value` had checked the integer state against the
  binding's number, spliced as a literal: every data size generated other
  programs, and `prepare_gibbs` with `initialize_gibbs` recompiled about 12 s
  at each new number of observations (Gen-home-turf mixture, N = 100 then
  1,000). Such an axis is now checked for its rank in the program; the size is
  still checked against the binding wherever an integer state enters
  (`prepare_gibbs`, query preparation, the Gibbs state), and an authored
  literal extent (`z[1:3]`) is still checked in the program. One program
  serves every N: `prepare_gibbs` at N = 1,000 after N = 100 took 0.53 s
  instead of 4.1–4.5 s. In an emitted JAX module, such an integer array
  raises `ValueError` for a state of another rank, and the module serves
  every number of observations; its layout metadata reports the binding's
  extent, as before.
- Binding and `build_kernel` recompile less in a process that loads
  Distributions after RKPPL. Eleven cached name-set analyses converted their
  cached value through a declared `::Set{Symbol}`, which sizes a new set with
  `IteratorSize` of an abstract type; DataStructures' `IteratorSize` for its
  sorted containers then invalidated 1,014 RK/RKPPL method instances. They
  now return the cached set by dispatch: 66 remain (census in the
  Gen-home-turf benchmark's load order, Julia 1.10.12).
## 0.1.224

- `filter_step` no longer deep-copies each particle's carried state or calls
  the prepared transition once per particle through `invokelatest`. All
  particles of an ensemble member advance in one call, each carry is copied
  array by array, and a resampled parent's first child keeps the parent's
  new state instead of a copy. SequentialMonteCarlo's buffers are reused
  from step to step while the particle count stays the same. The random
  draws and their order are unchanged, so a seeded filter gives exactly the
  same clouds and `log_normalizer` as before.
- On the AR(1) state-space model `x[t] ~ Normal(phi * x[t - 1], sx)`,
  `y .~ Normal.(x, sy)` at 1,000 particles (one thread, loaded host), a step
  takes 0.12–0.15 ms, where it took 3.8–4.4 ms in the same runs, and
  allocates 0.16 MB instead of 1.65 MB.

## 0.1.223

- `jax_source`: `prepare_data` computes a dotted `@plate` cell latent's
  per-index dimensions as a list of rows again, the form host code indexes a
  vector of numeric tuples in since ReactiveKernels 0.1.287. It had kept them
  as a tuple of columns, so reading one index's dimensions read a column
  instead: `prepare_data` raised `IndexError: tuple index out of range` or a
  broadcast error such as `(6,)` against `(6,6,5,8,4,4)`, for BRM's ragged
  per-cell steps among others. The functions still take the dimensions as
  columns.
- Requires ReactiveKernels 0.1.321, whose plates map a scan's padded tuple
  outputs by their length, so the JAX module of a marginalized `@plate` cell
  filter or a per-group random walk runs again.

## 0.1.222

- `marginalize(model, :z)` sums out an integer array: a declaration
  `z[axes(y, 1)] .~ Categorical(w)` (or `Binomial.(n, p)`, `Bernoulli`,
  `DiscreteUniform`, restricted) or the integers of a `@plate` loop,
  `z[i] ~ Categorical(w)`. When every density term that reads `z` sums cells
  that each read it only at their own element (the condition under which
  `prepare_gibbs` draws all elements at once), the density holds
  `Σ_i logsumexp_s (log p(z_i = s) + log p(y_i | z_i = s))`, computed with
  one evaluation of those cells per support value, so its cost is linear in
  the number of elements and in the support size. The guide's mixture
  spelling now matches the components written out as
  `MixtureModel.(vcat.(…), Ref(w))` in density and Enzyme gradient. Elements
  may have their own supports, scalars may be summed out beside the array,
  and a submodel's array is named by its author path (`Symbol("c.z")`).
  `:pointwise` holds each element's predictive factors (sequential in field
  order when several responses read it). `prepare_discrete_latents` returns
  each element's posterior under `parameters.elements.z` (`values`, and
  `probabilities` with one row per element; given each joint state of
  summed-out scalars on a trailing axis), and `discrete_latent_draws` returns
  the drawn array as `parameters.z`. A term coupling elements (`sum(z)`, a
  recurrence) is refused with an `ArgumentError` naming it. `jax_source` and
  `prepare_predictive` refuse such a model by name for now (native only).
  Before, every integer array was refused with a misleading `@scan` error.

## 0.1.221

- The log-Jacobian of every logistic-based transform (unit, interval, and an
  element bounded on both sides) is `log(hi - lo) - abs(u) - 2 *
  log1pexp(-abs(u))`, where it was `log(hi - lo) - log1pexp(-u) -
  log1pexp(u)`. The two are equal. The new form, which Stan and Wren use, needs
  one `log1pexp` per coordinate instead of two, in the log density and in its
  gradient, and is within 0.42 ulp of a 256-bit oracle (1.2 ulp before).
  Generated programs (`kernel_expr`) show the new expression.
- On the PosteriorDB UKDrivers port (a level `@scan` of 192 interval-bounded
  states; Julia 1.13.1, registered Enzyme 0.13.221, one CPU of a loaded host)
  the prepared sampler's log density takes 2.3 µs and its gradient 6.6–6.9 µs,
  down from 3.8 µs and 12.5–13.1 µs, with ReactiveKernels 0.1.318's
  affine-logistic slopes. The log density at the benchmark point is
  unchanged to the bit, and the gradient agrees to 4e-14 relative (snag
  `ukdrivers-log1pe-1df47969`).

## 0.1.220

- A coordinate of a vector parameter in `prepare_coordinate_conditional` now
  reads a likelihood plate only at the rows that read that element, so its
  cost no longer grows with the number of elements:
  - a plate with one cell per element, as
    `@plate for j in eachindex(y); y[j] .~ Normal.(theta[j], 1); end` writes it,
    is read at the moved element's cell, as the vector's prior already was;
  - a plate reading the vector through a bound integer index vector, as
    `y .~ Normal.(theta[g], 1)` does, is read only at the rows whose index is
    the moved element's, through RK's `plate_partition`. An element no row
    reads has none.
- The rows of each element and their bookkeeping are computed once per
  element when the conditional is prepared, which takes memory linear in the
  data. Values are unchanged; a plate the conditional cannot read this way is
  still evaluated whole, as before.
- Measured (one thread, single-site random-walk MH, two conditional
  evaluations per step, J groups of 10 rows, median per step at J = 10, 100
  and 1,000 on a loaded host): the `theta[g]` spelling took 0.20, 0.48 and
  3.97 µs and now takes 0.28, 0.29 and 0.40 µs (288 bytes per step); the
  per-group `@plate` spelling took 0.30, 1.78 and 17.1 µs and now takes 0.18,
  0.18 and 0.20 µs (no allocation).
- `CoordinateBlock` (internal) names the plates read at the moved element's
  rows: `cells` (one cell per element) and `parts` (gathered).

## 0.1.219

- With WarmupHMC 0.3.11 or later, a Markov chain from `markov_chains` runs its
  frame kernel once per map, inverse or log density, and at most twice per
  gradient, where it ran four and eight times. Its four accessors (log step
  SD, coefficient, drift and initial location) are now `SharedAccessor`s of
  that kernel, which WarmupHMC 0.3.11 evaluates once for all of them. With
  earlier WarmupHMC each accessor still runs the kernel on its own, as before,
  so the compat floor is unchanged.
- On a per-group walk moved off the model as written (`phi = c = 0.5`, one
  thread, 30 paired rounds on a loaded host), one gradient of the
  `adaptive_centering_problem` takes 0.34 ms and 0.56 MiB at 3 × 623 states,
  0.68 ms and 1.1 MiB at 6 × 623 and 1.7 ms and 2.8 MiB at 12 × 790. Reading
  the accessors separately took 0.82, 1.7 and 4.3 ms and 1.7, 3.3 and
  8.3 MiB in the same run. A hand-built `MarkovChain` reading the coordinates
  directly takes 0.19, 0.37 and 0.95 ms, so the chain now costs 1.7–1.8 times
  it at every size.

## 0.1.218

- `prepare_gibbs` accepts a model whose other integers are marginalized
  (`marginalize(model, :a)`). Each remaining integer is updated from its
  collapsed conditional, which sums over the marginalized integers, and the
  continuous step targets the density with them summed out. Before, it was
  refused with `prepare_gibbs currently requires explicit integer
  parameters`. A model whose integers are all marginalized is refused with
  NUTS as the remedy.
- Fixed the dependency analysis of a cell body that builds a NamedTuple
  field named after an enclosing value (`pointwise = (y = …,)`): the body's
  read of that value was lost, so a query selecting statements by their
  reads could omit it.

## 0.1.217

- A Markov chain from `markov_chains` costs its reparametrized gradient a pass
  linear in its length, where it grew faster. The frame of a recurrence per
  `@plate` index (each index's coefficients, drift and log step SDs) is now
  concatenated into a vector sized before it is written. Before, it grew
  element by element, and Enzyme's reverse pass recorded every reallocation.
  On a per-group walk moved off the model as written (`phi = c = 0.5`), one
  gradient of the `adaptive_centering_problem` takes 0.46 ms and 1.7 MiB at
  3 × 623 states and 2.2 ms at 12 × 790, down from 5.9 ms and 9.8 MiB and
  35 ms; a hand-built `MarkovChain` reading the coordinates directly takes
  0.21 ms and 0.23 MiB, and 0.60 ms.
- Each marked chain has a frame kernel of its own, so K chains cost the sum of
  their frames per map instead of K times it.
- WarmupHMC reads a chain's four accessors one at a time, so a map or gradient
  still evaluates the chain's frame four times; `?adaptive_centering_problem`
  now says so.

## 0.1.216

- `jax_source(built, plan)` translates in Julia's latest world, as
  `ReactiveKernels.jax_source` does from ReactiveKernels 0.1.313 on: a
  function that builds a model calling its own functions and translates it
  gets the module a translation from the top level gives, and its data-only
  definitions are computed by `prepare_data` instead of staying in
  `UNTRANSLATED` with "has no applicable Julia method". Requires
  ReactiveKernels 0.1.313.

## 0.1.215

- Each element of an integer array may have its own support when a support
  bound is read per element: `Binomial.(n, p)` with a vector of trials `n`,
  `DiscreteUniform.(lo, hi)` with vector endpoints, or a per-element
  restriction. Before, `prepare_gibbs` refused such an array with
  `ArgumentError: Binomial trials must be a nonnegative integer, got [2, 5, 3]`
  (or the DiscreteUniform bounds error). Single-site updates enumerate each
  element's own range. The joint update evaluates each value some element can
  take once; an element whose own support excludes that value keeps an
  in-support value in that evaluation and gets probability zero.
- `z[axes(y, 1)] .~ Categorical.(ws)` over data holding one probability vector
  per element reads element `i`'s law from `ws[i]`, as in Julia, with support
  `1:length(ws[i])`, including vectors of different lengths. Before, `ws` was
  read as one shared probability vector and the density failed with a
  `DimensionMismatch`. A shared `Categorical(w)` is unchanged.
- The joint update of an integer array draws every element in one pass, one
  uniform per element in element order as before, without allocating per
  element: one draw of 1000 mixture assignments takes about 95 µs instead of
  220 µs.

## 0.1.214

- An integer parameter indexes an array as in Julia: a scalar one reads one
  entry (`mu[k]`), an integer array one entry per element (`mu[z]`), in
  locations and named definitions. Julia checks the bounds when the program
  runs; indexing a level axis by an integer is refused at binding. An integer
  array's `Categorical` prior may share a whole probability vector, including
  a sampled simplex: `z[axes(y, 1)] .~ Categorical(w)`.
- A data array is indexed by an integer parameter the same way:
  `centers[z]` per element and `centers[k]` for a scalar.
- An integer parameter may be written as a `@plate` loop cell: with
  `z[i] ~ Categorical(w)` and `y[i] ~ Normal(mu[z[i]], 1.0)` in one cell, a
  cell gathers through its own latent's value at `i`. The loop means the same
  parameter as `z[axes(y, 1)] .~ Categorical(w)` with `mu[z]`: densities,
  gradients and constrained values agree. A cell's `Categorical` reads its
  probabilities as one whole vector, a sampled simplex or bound data.
- `prepare_gibbs` updates integer arrays, declared or written as `@plate`
  cells, each as its own block after the scalar blocks. When every density
  term reading the array sums plate cells that read only their own element
  (`mu[z[i]]` over every position of the loop), all elements are drawn
  together from one evaluation per support value; otherwise each element is
  drawn in turn from its exact conditional. All elements share one support.

## 0.1.213

- `marginalize` integrates out a vector state in which one array reads
  another's draw of the same seed or step when that draw's scale is an
  expression, as in a process observed at the start and the end of each
  interval: `x0[t] ~ Normal(rho * x1[t - 1], sd * sqrt(1 - rho * rho))`,
  `x1[t] ~ Normal(phi * x0[t], sd * sqrt(1 - phi * phi))`. Before, it was
  refused with `SurfaceLoweringError: @scan: the local
  _rkppl_marginal_<array>__step_scale__<n> is defined twice in one step`,
  or, for seeds (`x1[1] ~ Normal(phi * x0[1], s)` after
  `x0[1] ~ Normal(0, 2 * sd)`), `single assignment:
  _rkppl_marginal_<array>__seed_scale__<n> is defined twice at model level`.
- `?marginalize` states that an innovation scale of 0 at a step is exact
  with finite native gradients, and that in emitted JAX a scale reaching 0
  through `sqrt` has a NaN gradient.

## 0.1.212

- Added `ReactiveKernels.ad_cost_profile(q::SamplerQuery, u; seconds,
  threshold, allocations)`: where the posterior value `q(u)` and its gradient
  `sampler_value_and_gradient!` spend their time at `u`, split by the
  statements of the prepared sampler (authored names, `_ppl_lik_<response>`,
  `_ppl_prior_<name>`, `log_jacobian`, and a plate cell's statements as
  `plate_<name>`), for the ordinary and the non-allocating sampler. BRM's
  `rk_logdensity_problem` holds its sampler as `problem.query`. Requires
  ReactiveKernels 0.1.309.

## 0.1.211

- A number bound to a data name is one position, as in Julia. Called with
  `T = 3` (the model call or `lower_rkppl(ast, data)`), `h[T]` reads one
  element of a scan state and `z[N]` or `B[N, 2]` one element of a declared
  array, in a broadcast location, a named definition and a plate cell alike,
  as the literal `h[3]` does. Before, `y .~ Normal.(mu .+ h[T], 1)` failed
  with `array_info requires rank ≥ 1` and `y .~ Normal.(mu .+ z[N], 1)` with
  `gather index N must be a vector column`. Integer arithmetic of bound
  numbers, literals and endpoints is the position it evaluates to
  (`h[T - 1]`, `z[end - K + 1]`), and so is a definition of one
  (`k = T - 1`). Binding refuses a value outside the array or one that is
  not an integer, and a new value rebinds without lowering again. A plan
  lowered from data names alone still reads `z[K]` per observation; binding
  a number to `K` now says to lower from the values.

## 0.1.210

- `jax_source(built, plan; values)` accepts a parameter in `values`
  (`values = (:mu,)`, or a submodel parameter by its dotted name
  `Symbol("e.spread")`): `constrain` returns it once, as the parameter. It
  also accepts a submodel call (`e` in `e ~ shared(1.0, N)`): `constrain`
  returns the call's value under `return` in the namespace that holds the
  call's parameters, `constrain(u, **prepared)["e"]["return"]`, at any depth
  (`["outer"]["inner"]["return"]`). `return` is a keyword, so no authored
  name takes that key. A call whose namespace holds nothing else keeps its
  own key. Both crashed before with `ArgumentError: tuple must be non-empty`
  (snag `rkppl-jax-source-4f06381a`).

## 0.1.209

- `merge(model, override)` appends any statement whose left-hand side names
  nothing in the model, whatever its shape: a fresh sized or indexed
  declaration (`z[1:N] .~ Normal.(0, 1)`, `b[1:K] ~ MvNormal(…)`,
  `eachrow(B[a, b]) .~ …`) and a top-level `@plate` / `@scan` block, which
  0.1.207 refused with `merge indexed override … matches no declaration` and
  `merge override … is not a splicing statement`. The merged model lowers
  exactly as the hand-written one with the statement appended; a name the
  appended block shares with another statement fails at lowering through the
  single-assignment gate. An indexed assignment to an undeclared name
  (`c[1] = 2`) still fails, now naming the element write.

## 0.1.208

- `prepare_coordinate_conditional` prepares the conditional log density of
  one packed coordinate given the others. Each emitted product `A * w` of a
  matrix constant in the coordinates and a contiguous parameter vector is
  cached, so a trial value costs one column of `A`. A coordinate of such a
  vector evaluates only the terms that read it, and a sum over the vector's
  cells, such as its prior or Jacobian, at the moved cell alone.
  `coordinate_state`, `coordinate_logdensity`, `set_coordinate!` and
  `refresh_products!` hold and move a point with its cached products.
- `coordinate_slice_step!` and `coordinate_slice_sweep!` update coordinates
  by slice sampling their conditionals: stepping out by doubling, shrinkage
  and the acceptance test for doubled intervals (Neal 2003), with initial
  width 10 and at most 20 doublings by default.
- Not covered: free integer parameters are refused, products over
  transformed vectors are recomputed in full, and the fused
  `BernoulliLogitGLM` spelling hides its product from the cache. Native
  execution only.

## 0.1.207

- `prepare_gibbs` derives exact finite conditionals for explicit scalar
  integer blocks and a continuous conditional over the real coordinates.
  Each conditional omits whole emitted density terms independent of its
  block. `initialize_gibbs`, `gibbs_step!` and `gibbs_draws` combine exact
  integer draws with a WarmupHMC NUTS transition. RNGs stay outside the model
  graph, and saved draws own their storage.
- Without `stepsize`, `initialize_gibbs` adapts the NUTS kernel during
  `warmup` sweeps (default 1000) with WarmupHMC's continuously adapting
  kernel, which follows the continuous conditional as the integers change,
  then fixes it for every later sweep. `stepsize` (and `metric`) supply a
  fixed kernel instead.
- Joint integer blocks are configurable through `blocks`; their support
  product remains a runtime plate. Nested author namespaces and purely
  discrete models are supported. Integer arrays and already marginalized
  integer models are not implemented by this initial driver. Discarding
  sweeps does not adapt the kernel.

## 0.1.206

- Finite integer declarations (`Binomial`, `Bernoulli`, `Categorical`,
  `DiscreteUniform`, scalar or array) occupy named runtime state beside the
  continuous vector. Queries take `q(u, discrete)`; sampler and derivative
  preparation take `discrete` as a keyword. Constrained draws preserve their
  integer types. Binomial trials, DiscreteUniform endpoints and restriction
  bounds read data; Categorical probabilities may read a sampled simplex.
  Cached cell, factor, partition, slice, window and SMC queries retain a
  private copy of the integer state used to prepare their row plans.
- `marginalize(model, :name, ...)` sums out scalar finite integer parameters
  in runtime loops. The density and ordinary derivatives use the exact
  joint sum, and `prepare_discrete_latents` / `discrete_latent_draws` recover
  their joint posterior under `parameters`. Marginal pointwise terms are
  sequential predictive log probabilities, including ragged observations.
  Predictive draws and observation-latent recovery use one shared integer
  state. Integer arrays remain explicit; normalized integer truncation and
  marginal density-factor catalogues are not implemented.
- Explicit integer state and finite marginalization execute in JAX: the
  density, ordinary gradients, recovered joint integer probabilities and
  sequential pointwise terms, with the support summed in a runtime loop. A
  pointwise field holding nested arrays still raises `JAXEmissionError`.

## 0.1.205

- `prepare_query(built, plan, :observations)` exposes named numeric parameters
  from additional observation distribution graphs. Bernoulli/BernoulliLogit
  return `probability` and `logit`; Exponential returns `scale`. Count and
  positive-valued laws use the same extraction mechanism. Existing
  Normal/Student t/LogNormal `location` and `scale` fields are unchanged.
  Shared scalars, ranged observations and ragged cells retain their shapes.
  The public query and `workflow_wants(:observations)` select the same graph
  for native evaluation, ordinary derivatives and emitted JavaScript.
  Requires ReactiveKernels 0.1.292 for nested JavaScript outputs.
- Rebinding a dotted observation to empty per-index data can leave its response
  absent; the binding retains the cell rank from the data's array type.

## 0.1.204

- A `jax_source` module's density functions (`log_density`, `log_prior`,
  `log_likelihood` and `log_jacobian`) answer `-inf` where a numerical method
  cannot evaluate the model, such as an ODE solve that fails or exceeds its
  step budget, also from a plate cell, a scan step or a branch, as the native
  sampler targets answer `-Inf` (0.1.195): a NumPyro or BlackJAX sampler then
  rejects the point instead of aborting. Their gradient there is unspecified.
  `constrain` raises there, and every other runtime check still raises. Needs
  ReactiveKernels 0.1.279, and for a model with an ODE solve the JAX it names
  (its `jax_source` docstring).

## 0.1.203

- `marginalize(model, :x; predictive, filtered)` names values of the Kalman
  filter as ordinary values of the marginalized program. `predictive =
  (location = :mu, variance = :v, scale = :sd)` (any of the three) names each
  observed entry's one-step-ahead predictive law given the entries before it;
  `filtered = (mean = :m, variance = :v)` names the filtered moments of the
  state given the observations up to each step, keyed by array for a call
  integrating out several (`filtered = (level = (mean = :level_mean,),)`).
  `prepare_query(built, plan, (:mu, :sd))` returns them and `jax_source(…;
  values = (:mu, :sd))` emits them, on every form `marginalize` takes: a bound
  response, `missing` entries (the forecast of each missing one), a vector the
  model defines, rows observing `x[step]` (one value per row), a `@plate` cell
  (one vector per index), a vector state and a submodel's recurrence. The
  density is unchanged, and nothing is added when nothing is named. A name the
  model already uses, a name starting with `_rkppl`, a repeated name, and one
  call naming values for recurrences that different statements observe are
  refused (snag `marginalize-the-5a1c5f81`).

## 0.1.202

- An observed vector merged with other values is observed entry by entry
  (data augmentation). In
  `below[1:K] .~ restricted.(Flat.(), -Inf, limit)`,
  `value = vcat(measured, below)[order]`, `value .~ Normal.(mu, s)`, the
  condition `| (; measured)` used to be refused at lowering, with a message
  that called `value` a scalar definition. Now each entry of `measured` is an
  observation: it enters `likelihood` and `:pointwise.measured`, in the order
  of `measured`. The other entries of `value` are one density factor, which
  enters `prior`. The merge may be `vcat(parts…)[order]` or `vcat(parts…)`
  (also `[a; b]`), with any number of observed parts in any position, each
  merged whole, and a built-in family whose arguments are one value or one
  value per entry. `order` must be a permutation of the merged entries,
  checked by `bind_data`. The same holds for `marginalize(model, :x)` over
  such a vector: the measured entries' one-step-ahead predictive densities
  are the likelihood. Bound as an input instead, `measured` is not
  conditioned, and every entry's density is a prior factor, as before.
  Other definitions that read observed data and a sampled value are still
  refused, and the message now names both reads. `jax_source` emits the
  split.

## 0.1.201

- Ordinal thresholds may be any vector the model computes, for
  `OrderedLogistic` and both `Ordinal` structures. `Ref(cuts)` shares one
  computed vector (a definition such as `cuts = m .+ s .- mean(s)`, or an
  inline expression); inside a dotted `@plate` cell, `Ref(cuts)` of a cell
  local gives each index its own vector, as in Julia; a bare argument such
  as `rows[g]` over a computed value gives each observation its own. Before,
  sampled thresholds had to name a declared vector, and per-observation
  thresholds had to be data. The program reads a computed vector's length
  when it runs: a level beyond it has log density `-Inf`, and cumulative
  cutpoints that do not increase give `-Inf` through the existing lazy
  guard. A stopping-ratio response over computed thresholds takes its stage
  lanes from the observed levels alone (observation `i` visits stages
  `1..y[i]`), and each lane reads its threshold only within the vector;
  beside threshold effects it observes one lane per observation through
  `rk_ordinal_stopping_logpdf`. Native values, ordinary Enzyme Reverse and
  `jax_source`, where a centring `mean` is ReactiveKernels' Statistics
  translation (ReactiveKernels 0.1.262).

## 0.1.200

- `pool_smc` also takes `smc_checkpoint` records, alone or mixed with SMC
  states, so clouds finished in separate processes pool without their
  target: save each cloud's checkpoint with `Serialization`, deserialize the
  records in one process with the SMC extension loaded, and pool them. The
  pooling process prepares no target and evaluates no density, so the records
  may come from other hosts. A checkpoint passes the target-free checks
  `resume_smc` makes, and the identity, temperature and source checks of the
  state method; package versions are not compared. A record that is not a
  checkpoint is refused (snag `pool-smc-cannot-81731f5b`).

## 0.1.199

- **Breaking:** the link enum `LinkFunction` and its values `IdentityLink`,
  `LogitLink`, `LogLink`, `ProbitLink` and `CloglogLink` are no longer
  exported. They are declared `public` instead (on Julia 1.11 and later,
  through Compat), as `adaptive_centering_problem` is since 0.1.172.
  BayesianRegressionModels exports its own `LogitLink`, `ProbitLink` and
  `CloglogLink`, and two packages exporting one name leave it undefined in
  every module that loads both. With this change, BRM's unqualified
  `Ordinal(Cumulative(), ProbitLink(), ...)` works beside
  `using ReactiveKernelsPPL`, and GLM.jl's `IdentityLink` and `LogLink` do
  too. Code that names RKPPL's link values outside an `@rkppl` model, such as
  a hand-built `PredictorSpec(:eta, LogitLink, terms, :eta)`, adds
  `using ReactiveKernelsPPL: LinkFunction, IdentityLink, LogitLink, LogLink, ProbitLink, CloglogLink`
  (or the names it uses), or writes them qualified. `@rkppl` models are
  unchanged: they name a link by its spelling, such as `ProbitLink()`. A link
  value printed where its name is not imported now shows qualified, as
  `ReactiveKernelsPPL.LogitLink`.

## 0.1.198

- `interval_censored`, `censored` and `truncated` evidence on an `Ordinal`
  or `OrderedLogistic` response keeps a finite, precise log mass in both
  tails, for both structures and every link. The cumulative cells read the
  link's log-CDF and log-CCDF at the cutpoints, and the stopping-ratio cells
  ReactiveKernelsDistributionKernels' `rk_ordinal_stopping_logtail`. They
  took the logarithm of the exponentiated tails, so an event whose
  probability lies below `floatmin` read `-Inf` (a Probit event about 60
  latent standard deviations out), giving NaN gradients, and a log mass
  within `eps` of zero read `0`. The `jax_source` module of stopping-ratio
  evidence now has a reverse-mode gradient. Requires
  ReactiveKernelsDistributionKernels 0.1.12.

## 0.1.197

- `pool_smc(states)` combines independent SMC clouds of one prepared target:
  `log_normalizer` is the log of the clouds' mean normalizer estimate,
  `cloud_weights` are proportional to each cloud's estimate,
  `effective_clouds` counts how many clouds carry the pool, and
  `positions`/`weights` hold every particle weighted by its cloud weight times
  its weight in the cloud. It refuses clouds of different targets or
  temperatures, and of different sources below temperature 1. A cloud that
  holds a mode which takes over along the path with only a few slowly
  improving particles has a low log normalizer, and nothing in its own history
  shows it; the error is one-sided, so the pool is dominated by the highest
  clouds (snag `tempered-smc-log-c57394d6`).

## 0.1.196

- `markov_chains` reads every marked name back from the lowered graph. A
  marked array whose name contains `_frame_` or ends in `_frame` got no
  `MarkovChain` (its per-state values were taken for a frame scan's carry),
  and marking both `x` and `x_frame` gave two values one name. A name whose
  last character is multi-byte, such as `η`, made `adaptive_centering_problem`
  throw a `StringIndexError`. The frame scans now carry
  `_rkppl_chainframe_<x>_<role>`, a prefix no per-state value has.
- The `markov_chains` docstring states the chain contract a caller can check.
  A recurrence per `@plate` index is one chain, not one per index: every
  index's states in plate order, each index restarting at its own seed law
  (coefficient 0), with per-state controls, so no centring makes one index's
  states depend on another's. `WarmupHMC.reparam_sources(rp).chains` holds one
  `(; phi, c)` per marked array, sorted by name, with one entry per state.
  This is the behaviour since 0.1.188; only the documentation is new.

## 0.1.195

- RKPPL's density targets answer `-Inf` where a numerical method cannot
  evaluate the model, such as an ODE its solver cannot integrate there
  (`ReactiveKernels.NumericalFailure`, needs ReactiveKernels 0.1.251): the
  sampler query's value `q(u)` and `sampler_value_and_gradient!` (and so its
  LogDensityProblems `logdensity` and `logdensity_and_gradient`),
  `SliceProblem` and `JoinedWindowsProblem`. The gradient is filled with
  `NaN`. Every other exception still propagates. This is Stan's rejection of
  a proposal whose ODE solve fails: WarmupHMC takes the point as a divergent
  leaf and Pathfinder's line search backs off it, where before the first such
  point ended the run. `sampler_value_gradient_and_retained!` keeps throwing
  the failure, since its retained presets have no value there.

## 0.1.194

- `marginalize` integrates out a recurrence a submodel holds, named by its
  author path: `marginalize(model, Symbol("z.x"))` for the `@scan` array `x`
  of `z ~ sm(…)` (nested calls: `Symbol("z.w.x")`). It lowers as its
  top-level spelling does, scalar or vector state, and
  `marginalized_latent_draws` nests its draws under the call (`draws.z.x`),
  as `constrain` nests sampled locals. A path naming no local of a call is
  refused, naming it.

## 0.1.193

- `prepare_sampler` prepares a density that throws at `u0` (needs
  ReactiveKernels 0.1.250). The default non-allocating sampler evaluates the
  density once at `u0` to give its operations their buffers; an error there
  (an ODE that does not integrate at `u0 = zeros`, say) used to fail
  preparation, although `u0` is documented as a type/shape exemplar. It now
  warns, naming the error: the operations that evaluation did not reach
  allocate on every gradient call, with unchanged values and gradients. The
  docstring says so, and that a point where the model evaluates reuses every
  buffer.

## 0.1.192

- `marginalize` integrates out a top-level `@scan` with a vector state: one
  carrying several arrays (a local linear trend, `level` and `slope`), or
  reading one at a lag above 1 (an AR(p) seeded at `x[1]`, …, `x[p]`). Name
  every array the scan carries, `marginalize(model, :level, :slope)`; a
  subset is refused, naming the arrays left out. Seeds may be affine in the
  seeds above them, and a step may read the values written above it in the
  same step. One Normal observation of bound data reads the arrays, its
  location affine in them. The filter carries the window `a[t - j]`, `j < p`,
  of every array as one Gaussian state, written out entry by entry, and
  `marginalized_latent_draws` returns each array under its name.
  `prepare_marginalized_latents` keys a vector state by its first array.
  Missing entries, a defined observed vector, gathered rows and a vector
  state in a `@plate` cell are refused, as is an array name holding `__`.
  `jax_source` translates it.

## 0.1.191

- `marginalize(model, :x)` integrates out a recurrence whose rows observe
  the state at their steps, `y .~ Normal.(offset .+ loading .* x[step], noise)`
  with `step` bound integer data: a step may have several rows or none
  (several sensors, irregular sampling). The Kalman filter runs over events,
  each step and then each of its rows in their order, so its density is
  exact for any pattern, and `:pointwise` holds each row's predictive density
  given the rows before it in that order. `offset`, `loading` and `noise` may
  be one value or one value per row. The scan's length is supplied, since the
  rows do not say how many steps there are; an unsupplied length is refused,
  naming it, as are missing entries beside gathered rows and gathered rows in
  a `@plate` cell. One program serves every number of steps, rows and rows
  per step. `jax_source` translates it.

## 0.1.190

- `marginalize(model, :x)` observes a vector the model computes, as long as
  it does not read `x`. Censored rows enter the Kalman filter this way (data
  augmentation): each censored row's unknown value is a latent bounded by
  its own range (per-element bounds, 0.1.179), and the measured rows join
  those values in time order, for example
  `gap[1:K] .~ restricted.(Flat.(), 0, Inf)`,
  `value = vcat(measured, limit .- gap)[order]`,
  `value .~ Normal.(level .+ x, noise)`. The filter observes each entry at its
  value, so the marginalized density is the augmented model's with `x`
  integrated out. Its term is classified as the observation it replaces: a
  definition reading parameters is a factor, not a likelihood term, as
  without `marginalize`. The scan's length
  is supplied; an unsupplied length is refused, naming it, as is an
  observation that is neither bound data nor a definition.

## 0.1.189

- `marginalize(model, :x)` accepts an observed vector with `missing`
  entries: each missing entry is a step that only predicts. The Kalman filter
  carries the state through it without an update, the likelihood has no
  term for it (its `:pointwise` entry is 0), and the exact draws condition on
  the present entries alone. One program serves every pattern of missing
  entries, and `jax_source` translates it: `prepare_data` reads the filter's
  presence and filled values from the raw response, before storing the
  response filled. A missing entry in a `@plate` cell's series is refused at
  lowering, naming the observation.

## 0.1.188

- `markov_chains(model, :x)` marks a latent linear-Gaussian `@scan` array as a
  WarmupHMC Markov chain (WarmupHMC 0.3.1 or later). The recurrence qualifies
  as for `marginalize`: one carried array seeded once, each step linear in
  `x[t - 1]` with Normal innovations, at top level or in a `@plate` cell. It is
  lowered in its states: a non-centred step (`e ~ Normal(0, 1);
  x[t] = a * x[t - 1] + s * e`) becomes its centred law, so the packed
  coordinates are the states. A frame scan the density does not read records
  each state's coefficient, drift and log step SD.
  `adaptive_centering_problem` then gives each marked recurrence one
  `WarmupHMC.MarkovChain`, whose warm-up adapts its centring per time step.
  A recurrence per `@plate` index is one chain restarting at each index.
  `cells` is now optional. Models without marked recurrences are unchanged.
- The transition scans of `marginalize` record literal coefficients as
  floats, so their carried arrays keep one element type.

## 0.1.187

- `jax_source` translates the length check of a top-level observed `@scan`
  array, so the module of a program with one is standalone
  (`UNTRANSLATED = {}`), including a top-level recurrence integrated out by
  `marginalize`. When the module runs, an array whose length differs from
  the scan's raises, as the native check does.

## 0.1.186

- `marginalize(model, :x)` also integrates out a recurrence inside a `@plate`
  cell, one Kalman filter per index: a cell `@scan` carrying `x` as in 0.1.183,
  observed by `y[g] .~ Normal.(offset .+ loading .* x, noise)` of bound data
  holding one vector per index. A cell definition or per-index output read
  only by that observation (`loc[g] = …`) is part of it. Offset, loading and
  scale may be one value per index (`level[g]`, a declared array or data
  vector) or one per entry (`x[g]` of data holding one vector per index).
  `marginalized_latent_draws` returns one trajectory per index.

## 0.1.185

- `adaptive_centering_problem` accepts nested cells: a cell's location or
  log-scale may read another selected cell's latent, for example
  `z_u = (location = :unit_location, ...)` with
  `unit_location = mu .+ tau_g .* z_g[group]` beside a `z_g` cell. The reads
  order the cells into levels; each level is centred about the model-frame
  values of the levels it reads, so re-centering a parent keeps the meaning of
  the coordinates centred on it. WarmupHMC maps the levels in order, and the
  joint endpoint kernel runs once per level. Before, any read of a selected
  latent was refused. A cell reading its own latent, and cells reading each
  other's (a cycle), are refused naming the read or the cycle.
- Nested levels need WarmupHMC 0.3.0, whose accessors read earlier pairs at
  their model values; with WarmupHMC 0.2 they are refused. The compat bound
  is widened to `"0.2.21, 0.3"`, and single-level cells behave as before on
  both.

## 0.1.184

- `prepare_query(built, plan, want; inputs = (:x,))` prepares once and leaves
  the named data values as call arguments: `q(u, xx)` gives what preparing on
  a binding with `x = xx` gives, without binding or preparing again. Data
  definitions and value matrices binding computes from an input are evaluated
  again on every call. A call checks that each input keeps its bound type and
  size, and that nothing other than floating-point values changes in what
  binding computes from it. Preparation refuses observations and the data
  binding checks against them, factor labels, and integer or Boolean data,
  naming why. Queries without `inputs` are unchanged.

## 0.1.183

- `marginalize(model, :x)` integrates a linear-Gaussian latent `@scan` array out
  of the density exactly, as a Kalman filter, on the model as written. It
  applies to a model or a binding and composes with `|`, `condition` and
  `merge`. The recurrence carries `x` alone from a Normal or fixed seed, each
  step is linear in `x[t - 1]` with Normal innovations and coefficients that
  may read parameters, data and the loop index, and one Normal observation
  `y .~ Normal.(offset .+ loading .* x, noise)` of bound data reads it
  (directly or through a definition read only by it). The layout drops `x` and
  its innovations; `:pointwise.y` holds one-step-ahead predictive densities.
  `prepare_marginalized_latents` and `marginalized_latent_draws` return exact
  draws of `x` by forward filtering, backward sampling. Other forms, including
  recurrences in `@plate` cells or submodels, are refused naming the statement.

## 0.1.182

- A location whose per-row summands are all computed by the model, such as
  `m = level .+ state` over a top-level `@scan` carried array, takes its rows
  from those summands instead of from its response. On a design that leaves
  the response absent, `prepare_query(built, design, (:m,))` therefore
  evaluates the location by its authored name, as other definitions do,
  instead of refusing that it reads the absent response. The absent response
  takes the scan's length from its supplied bound, so `:observations`,
  `prepare_predictive` and `predictive_laws` give one entry per step. Values,
  densities and gradients of bindings that supply the response are unchanged.

## 0.1.181

- **Breaking:** `jax_source(built, plan; doc)` no longer replaces the module
  docstring. The docstring keeps its generated first line, then `doc`, the
  author's description of the model, then the generated `Data:` list and
  `Model documentation:` statement docstrings. `doc` takes a string or a Julia
  docstring such as `@doc TOY_MODEL` (a docstring above
  `const TOY_MODEL = @rkppl …` belongs to the binding, so the caller passes
  it). A caller that passed `doc` to replace the generated docstring now gets
  both; no caller in this repository or its known consumers passed it.
  Requires ReactiveKernels 0.1.242.

## 0.1.180

- A range that reads `end` or `begin` inside an index over data or over a
  computed array (`x[1:(end - 1)]`, `P[2:end, :]`) stays in its reference and
  reads that array's extent when the model runs. Lowering had named such an
  index as a data-only gather index of its own, which left `end` unbound:
  preparing the model raised `UndefVarError: end not defined`.
- A data definition or inline gather index whose reference reads `end` or
  `begin` (`idx = g[2:end]`, then `z[idx]`, or `z[g[2:end]]`) binds as the
  integer column it evaluates to. Binding had counted that `end` as a name
  the definition reads, so it refused the read as `not a bound column`. An
  endpoint outside every reference is still no bound value.

## 0.1.179

- Declared arrays take one bound per element: `x[1:n] .~ restricted.(D.(…), lo, hi)`,
  `truncated.(D.(…), lo, hi)` and `Uniform.(lo, hi)` accept arrays of the
  declared shape beside shared numbers, on one- and two-axis arrays: bound
  data, data-only definitions, literal arrays, or values computed from
  parameters with the array's axes. A `@plate` cell's own bounds
  (`x[i] ~ restricted(D, lo[i], hi[i])`) work the same way. Each element has
  its own transform and log-Jacobian, as Stan's
  `vector<lower=L, upper=U>[n]`. A `-Inf`/`Inf` entry
  leaves its element unbounded on that side, and truncation takes the
  one-sided mass there. The program reads bounds from data and branches per
  element on their finiteness, so one program serves every length and every
  pattern of infinite entries. A bound computed from parameters is taken to be
  finite. Binding refuses a bound array of another size, a vector bound on a
  two-axis array, and an array bound on a scalar parameter.

## 0.1.178

- A top-level `@scan` reads every model value whole, indexed as in a Julia
  loop, when the model is lowered as well as when it is bound. A definition
  the scan reads that combines a parameter with data (`w = 2 .* x;
  loc = a .+ cos.(w)`, read as `loc[t]` in a step) and the data it reads now
  have no observation axis of their own: the program binds and evaluates as
  the Julia loop it reads as, whether the response observes the whole
  trajectory or a gathered subset (`y .~ Normal.(acc[rows], s)`), and `x` may
  be longer than the scan. Before, `bind_data` refused it with
  `w is a derived column` or `derived column is scalar-valued`.

## 0.1.177

- JAX modules retain authored submodel names and documentation, reuse compatible
  submodel functions across calls, and share computation among the density and
  constrain entries. Static output selection keeps unused submodel work lazy;
  distinct lowered forms and interleaved dependencies retain separate named
  functions. Native graphs, queries and public entry signatures are unchanged.

## 0.1.176

- Absent responses retain the outer extent of collected scalar `@plate`
  outputs, including helper calls and iterators over computed values. Binding
  derives the extent from the iterator's data and declared axes without
  evaluating the cell. Predictive targets and draws follow the new design's
  observation count when replaying a fitted model with responses omitted.

## 0.1.175

- Adaptive affine cells prepare one joint endpoint kernel, sharing common
  graph work across cells and location/log-scale roles. The indexed map orders
  cells by packed coordinate so WarmupHMC evaluates that kernel once per map
  or inverse, and shares its results across scoring candidates. Constants stay
  runtime bound inputs; array endpoints remain read-only. Requires WarmupHMC
  0.2.21, whose identity maps skip endpoint evaluation entirely.

## 0.1.174

- `sampling_distribution_graph` maps `Categorical`, `Poisson`, `Binomial`
  and `Bernoulli` constructors to owned density objects. Constructor defaults
  and checks remain in the graph; real observations outside integer support
  return `-Inf`. The mappings compose in native programs and JAX emission,
  sharing the existing count arithmetic and binding data-only normalizers.
  Requires ReactiveKernelsDistributionKernels 0.1.10.

## 0.1.173

- Adaptive affine cells accept `Real` constants for `location` and `log_scale`,
  shared across the selected block. Constants can mix with named graph queries
  without adding sampler-only declarations to the model; their values remain
  runtime configuration and use the same concrete accessor type across blocks.

## 0.1.172

- **Breaking:** `adaptive_centering_problem` is no longer exported. It is
  declared `public` instead (on Julia 1.11 and later, through Compat, now a
  direct dependency). BayesianRegressionModels has long exported a different
  `adaptive_centering_problem`, and two packages exporting one name leave it
  undefined in every module that loads both. With this change, BRM's
  unqualified `adaptive_centering_problem(model, problem, ad_backend; ...)`
  works again beside `using ReactiveKernelsPPL`. Callers of RKPPL's
  graph-backed adapter add
  `using ReactiveKernelsPPL: adaptive_centering_problem` or call
  `ReactiveKernelsPPL.adaptive_centering_problem(built, plan, problem, backend; cells)`;
  its arguments and behaviour are unchanged.

## 0.1.171

- A compact cell or partition query gathers its constant base rows with a
  counted loop (ReactiveKernels 0.1.222's `_gather_copy`) instead of Base's
  vector-index read, whose loops left their Enzyme Reverse caches to libc
  allocations on every call. With ReactiveKernels 0.1.222's one-cell
  partitions, a one-subject gradient of BRM's joint NLME toy makes 22 libc
  allocator calls instead of 79 and costs about its share of the whole-cohort
  sweep; values and gradients are unchanged bit for bit. Needs
  ReactiveKernels 0.1.222.

## 0.1.170

- A categorical-logit response reads its logits as one slice per
  observation: `y .~ CategoricalLogit.(eachrow(E))` (or `eachcol(E)`, or
  an inline matrix expression), and the `@plate` cell
  `y[i] ~ CategoricalLogit(E[i, :])`. A slice holds the K−1 non-reference
  logits with class 1 the zero reference, as the positional
  `CategoricalLogit.(eta_2, …, eta_K)` reads its arguments, and K is the
  slice length + 1 when the model runs. One lowered program, query type and
  sampler type therefore serve every class count. The slice form takes
  weights, censoring and missing responses like the positional form; an
  observation beyond its slice has log density `-Inf`. `mi()` missingness
  does not select logit slices yet. `jax_source` translates every form;
  requires ReactiveKernels 0.1.221.

## 0.1.169

- `SMCOptions(cloud_kernels=J)` fits each stage's NUTS kernels to the stage
  target's weighted cloud before moving it: a diagonal Gaussian mixture with at
  most `J` components (count by BIC) gives each component its own diagonal
  scales and a step size tuned on discarded trial transitions. Each move picks a
  component from the responsibilities at the particle and accepts with
  probability `min(1, r_j(x')/r_j(x))`, so every move keeps the stage target
  invariant. Particles in different modes, such as relabelled mixture
  components, no longer share one pilot chain's metric. Default `0` keeps the
  frozen kernels and the random stream unchanged. Stage histories record the
  fit, step sizes, `tuning_evaluations` and `selection_rejections`.
  `tune_smc` and `initialize_filter_smc` refuse options with `cloud_kernels > 0`.

## 0.1.168

- A categorical response binds outcomes that hold only some of its classes
  when the model states the class count K. `CategoricalLogit.(eta2, eta3)`
  states it with its locations plus the reference, and `Categorical(s)` with
  `s ~ Dirichlet(3, 1.0)` with the concentration's length. Replaying a fit on
  a design whose rows all name one class, which reads that class's pointwise
  probabilities, therefore binds instead of raising "leveled response must
  cover every level 1..K exactly". A `Categorical` simplex now takes K from its
  concentration rather than from the largest observed code. Codes outside
  `1..K` and non-integer codes are still refused. A level count read from the
  observations, with no stated support, still requires every code `1..K`.

## 0.1.167

- `prepare_sampler(...; nonallocating = :auto)` keeps buffer reuse when
  `with_plate_reverse` is enabled. Eligible summed plates receive generated
  reverse programs after cache activity and ownership are determined;
  unsupported regions use ordinary backend differentiation. Explicit
  `nonallocating = true` also installs the eligible rules. Requires
  ReactiveKernels 0.1.207.

## 0.1.166

- `adaptive_centering_problem(built, plan, problem, backend; cells)` connects
  named latent parameters and graph-derived affine locations/log-scales to
  WarmupHMC's adaptive partial centering. Scalar and rectangular real-valued
  latent blocks share whole graph queries across their coordinates (WarmupHMC
  0.2.19+), including shared reductions over unselected parameters;
  supported prior families are not restricted to Normal. Selected affine
  quantities must be independent of every selected latent, as required by
  the indexed source-vector transform and its inverse.

## 0.1.165

- `jax_source(built, plan; float_type = Float32)` emits the model's module in
  float32: `unconstrained`, the prepared data and every value are `float32`,
  and the module does not turn on JAX's 64-bit mode. The default `Float64`
  module is its reference. The module's simplex and multivariate normal
  helpers allocate in their inputs' dtype (the same values in a `Float64`
  module). Requires ReactiveKernels 0.1.204 (snag jax-source-float-5e6b7604).

## 0.1.164

- Require ReactiveKernels 0.1.202 and ReactiveKernelsDistributionKernels 0.1.7
  for the shared incomplete-beta value/partials graph. Censored Student-t JAX
  gradients use the generated scalar rule instead of reversing 300 fraction
  iterations.

## 0.1.163

- `jax_source(built, plan)` emits the same module whatever the caller
  imported: the data-only definitions `prepare_data` computes resolve their
  callees as `bind_data` does, in the generated scope. Before, they resolved
  in the caller's `Main`. A stochastic `@scan` in a `@plate` cell then left
  its step counts in `UNTRANSLATED` ("`plate` is not defined in module
  `Main`") unless that `Main` had `using ReactiveKernels`, and `prepare_data`
  took the internal column `_rkppl_scan_<state>_count_values` as an input.
  Requires ReactiveKernels 0.1.201.

## 0.1.162

- A density catalogue (`density_factors`) keeps an elementwise site as a plate
  site in a binding where it has no events. Every selection's query structure
  reads each plate site of the catalogue by cells, with no cells where it
  selects no entries, and adds the folded data-only constant whenever the
  catalogue folds a site. Compact derivative queries
  (`prepare_query_ad(...; coordinates = :support)`) whose selections read the
  same sites whole therefore share one program across their entries, and
  across bindings whose plates have rows in different places: a package
  image's workload on one binding compiles the programs another binding calls.
  A compact factor query also keeps its selection's row plan behind one
  reference instead of boxing it on every call. Values and gradients are
  unchanged. Requires ReactiveKernels 0.1.193, whose partitions read such a
  plate's lane without a per-call allocation, so a plate a selection does not
  read costs nothing per call.

## 0.1.161

- `@scan` lowers a literal backward window sum such as
  `sum(h[(t - 11):(t - 1)])` to the corresponding scalar lag reads in both
  single-state and multi-state scans. It retains `sum`'s accumulator
  promotion and the runtime scan length. Other history slices in centered
  single-state densities now use views, as multi-state scans already did.
  Requires ReactiveKernels 0.1.192.

## 0.1.160

- A cell latent whose plate iterates a sampled vector with a data-known
  shape binds its counts and prior arguments through that shape, without
  evaluating the sampled vector. Generated cell positions use the same
  domain as the plate.
- `jax_source` computes those plate extents from the authored data's runtime
  axes. Python callers no longer supply the internal extent column, and one
  emitted module serves changing uniform, ragged and empty cell sizes.
  Requires ReactiveKernels 0.1.174.

## 0.1.159

- `rescore_smc_tuning_checkpoint(target, partial_or_directory; previous,
  rtol=1e-10)` explicitly re-anchors adaptive tuning checkpoints on another
  CPU. It checks saved endpoint probe scores and delegates each active
  pilot's cached evaluation and retained gradients to WarmupHMC's public
  re-scoring API, retaining RNG/adaptation progress and audit history.
  Partial inputs return independent copies. Directory inputs atomically
  replace `tuning_latest.jls` after validation; `output_dir` selects a
  separate destination. Ordinary tuning resume remains exact and now
  reports measured score drift. Requires WarmupHMC 0.2.18. This does not
  migrate checkpoints across package versions or promise identical future
  trajectories across CPUs.

## 0.1.158

- A response whose element type admits `missing`
  (`Vector{Union{Missing,Float64}}`) is bound with its presence mask
  `_rkppl_present_<y>` however many entries are missing, none included, and
  a guarded observation argument reads that mask as data rather than as a
  constant in the generated program. One program then serves every absence
  pattern of that type: a binding with no missing entries runs the same
  guarded likelihood as one with some, with the same values. A response
  whose type does not admit `missing` is unchanged.
- `jax_source`: such a response is passed to `prepare_data` as the caller
  has it, by its authored name, with `None` for a missing entry;
  `prepare_data` computes the presence mask and the stored values itself.
  It used to take the internal `_rkppl_present_<y>` as a parameter, and only
  when an entry was missing, so the module differed between none and some
  missing entries. A derived value whose binding guards missing
  observations is now computed by `prepare_data`, where it used to be an
  input listed in `UNTRANSLATED`. Requires ReactiveKernels 0.1.167.

## 0.1.157

- `jax_source` of a program with a dotted `@plate` cell latent,
  `v[i] .~ D.(args…)` whose length per index comes from data (BRM's
  non-centred per-unit steps, `z ~ Normal(zero_i[i], 1)` with one vector per
  index): `prepare_data` now computes each index's dimensions, the packed
  offsets, the block table and the arguments' entries in host NumPy, and the
  functions read a cell's block through the padded table. The module takes
  only the bound data (`UNTRANSLATED = {}`), with the native value and
  gradient. It used to raise `JAXEmissionError` (`the function
  _ppl_cell_blocks has loops or branches`) on a fresh binding, and after a
  native query emitted a module that took the block table and the other
  helper values as inputs the binding's data do not hold (snag
  `jax-source-of-a-30375424`). Requires ReactiveKernels 0.1.166.
- Not built yet, and refused with `JAXEmissionError` naming the case: an
  argument that reads a sampled array at the index (`b[i] .~ Normal.(a[i], 1)`
  with `a[i]` a cell latent, `Normal.(m[rows[i]], 1)` with `m` sampled), and
  an array of rank 2 or more at each index. Arguments of data beside scalar
  parameters translate.

## 0.1.156

- New `rescore_smc_checkpoint(target, checkpoint; previous = nothing,
  rtol = 1e-10)` re-anchors an `smc_checkpoint` on the current host. A
  checkpoint written on one host could not be resumed on another whose CPU
  code generation differs (AVX-512 versus AVX2): `resume_smc` compares the
  recomputed endpoint scores bit for bit, and those hosts round the same
  log density 1–2 ulp apart (snag `smc-checkpoint-c-396259c8`). The new
  function runs every `resume_smc` check, accepts scores within
  `abs(new - old) <= rtol * max(abs(old), 1)`, and returns a copy carrying
  this host's scores and an appended `rescored` record
  `(; changed, max_abs, max_rel, rtol, codegen)`. `resume_smc` stays exact.
- A refused `resume_smc` now names how many endpoint scores differ and the
  largest deviation with its particle, and points to
  `rescore_smc_checkpoint` when the deviation is within its default `rtol`.
  The `resume_smc` docstring states the code-generation requirement.

## 0.1.155

- Compact-cell Hessian-vector products and the mixed derivatives of a cell
  pullback work for a cell that reads many shared values:
  `prepare_compact_cell_ad` with `prepare_ad_hvp` or `prepare_ad_third` and
  `partitioned` coordinates, then `ad_gradient_and_hvp` or `cell_pullback!`
  with `prepare_cell_accumulator` at orders 1 and 2. Each shared value is an
  inactive input of the cell's derivative, and from about 28 of them both
  Hessian-vector compositions raised `EnzymeRuntimeActivityError`. BRM's
  sparse Laplace raised it from NLMEEstimation's `check_protocol` on a model
  whose cells read 33 shared values (snag `varyingsource3-b-82246291`).
  Requires ReactiveKernels 0.1.158.

## 0.1.154

- A selective SMC window (`prepare_smc_window(…; coordinates = :auto)`) whose
  fresh prior reads a data-valued scale through a named definition, as BRM
  emits it (`z_prior_scale = s; z[1:n] .~ Normal.(z_prior_mean,
  z_prior_scale)` with `s` bound as data), now prepares, with the same
  density and gradient as the direct `Normal.(m, s)`. It threw `cannot merge
  structural aliases for value :z_prior_scale: Number does not match Float64`
  (snag `selective-fresh-96f7fe96`). Requires ReactiveKernels 0.1.156.

## 0.1.153

- A packed point of another length is refused, not read. Every cut of a built
  program that reads `unconstrained` (a raw `ReactiveKernels.prepare(built.spec;
  have = (:unconstrained, …), want, bound)`, each lane of its `vectorize`d
  form, `prepare_query`, the sampler and its gradient, cell, partition,
  density-factor and cell-factor queries, predictive draws, a compact
  overlay's base, a `jax_source` module) checks at each call that the point
  holds the binding's packed total, and refuses another length with
  `ContractValidationError: [layout] packed length 16 ≠ layout total 6: a
  packed point holds the coordinates of the binding whose layout packed it;
  match another binding's coordinates by coordinate_identities(layout)`. The
  total is read from the binding's data like every block position (the last
  block's `_ppl_last_<name>`, or a number when no position reads data), so one
  program still serves every extent. Before, a point longer than the binding's
  layout (a draw of a fit with more levels, evaluated on a design bound with
  fewer) was read with the binding's positions, so every coordinate after a
  level-sized block came silently from the wrong entry, and a shorter one
  failed only with whichever `BoundsError` its reads reached. The check is a
  ReactiveKernels input check (`input_check!`, ReactiveKernels 0.1.155, now the
  compat floor), which reads the point's length alone. Snag
  `rk-prepared-cut-0e0b98ed`, decision `05x3m7a`.

## 0.1.152

- A two-axis array whose prior takes a per-element argument
  (`m[1:R, 1:K] .~ Normal.(loc, 1.0)` with `loc` an `R × K` matrix) generates
  one program for every size. The argument's size check reads the extents the
  array's own reshape reads (`_array_prior_cells(loc, (R, K))`); before, it
  spelled one binding's size as a literal (`_array_prior_cells(loc, (2, 3))`),
  so every `R` and `K` generated its own `kernel_expr` and `build_kernel`. A
  data-only argument is still computed once at preparation, and an observed
  (conditioned) array reads its own size. Snag `rkppl-per-elemen-c7b44344`.

## 0.1.151

- `model_view`'s `text/html` rendering carries a scoped style, so a generated
  program wider than its host page scrolls horizontally inside its listing
  instead of widening the page (a 3,900 px document at a 1,400 px viewport on
  the documentation's Eight schools page). The retired-construct diagnostics
  for the PK heads and `linear_pk_log_f` name the downstream domain package
  instead of a specific consumer package.

## 0.1.150

- Shared-prefix cell and partition derivatives work when a shared value that
  cells read is a `NamedTuple` with scalar fields, such as a source record
  `(; min_dose, …, weights, normalizer)`: `cell_pullback!` with
  `prepare_cell_pullback` / `prepare_cell_accumulator`, and
  `partition_value_and_gradient!` / `partition_batch_value_and_gradient!` of a
  `prepare_partition_sampler` with partitioned coordinates. They threw
  `MethodError: no method matching _zero_cell_shadow!(::Float64)` (the cell
  pullback and the batch) or `ArgumentError: broadcasting over dictionaries
  and NamedTuples is reserved` (one label's gradient) (snag
  `rkppl-zero-cell-a7c54028`). Requires ReactiveKernels 0.1.152.

## 0.1.149

- `jax_source(built, plan)` emits a model whose data-only definition has no
  translation and is read by its fields, as BRM's
  `graph = car_graph(area, from, to); phi[1:graph.n_struct] ~ ICAR(graph.node1,
  graph.node2)` is. The definition (`graph`, a named tuple) is an input of
  `prepare_data`, listed in `UNTRANSLATED` and passed as a `dict` by field name
  (the binding's own value of it), and `prepare_data` computes the fields the
  program reads, including a declared array's extent. Before, emission raised
  ``ArgumentError: jax_source: `keep` names `_ppl_last_r.phi`, which is no
  data-only value of the program``. In a submodel the input is spelled with
  `_` (`r.graph` is `r_graph`).
- `g = prep(labels); n = g.n` with `prep` untranslatable takes `g` as the
  input and computes `n`; before, `n` was the input, and `UNTRANSLATED` also
  listed `g`, which was no input, with the reason "`g` is not defined in
  module `Main`" for `n`.
- Requires ReactiveKernels 0.1.151. Snag `jax-source-refus-8c6ed1ec`.

## 0.1.148

- `jax_source(built, plan)`: a multivariate normal observed per plate cell
  (`y[g] ~ MvNormal(mu, Sigma)`, `MvNormalCholesky`) translates, ragged cells
  and empty rows included: the density through the lower Cholesky factor of
  the cell's leading block, its padding an identity block, with a runtime
  check that the covariance is positive definite, as native has. The cell's
  `LogDensity` value translates as the call of its law. Requires
  ReactiveKernels 0.1.146.

## 0.1.147

- `jax_source(built, plan)`: `prepare_data` takes a conditioned
  declaration's observed value by its authored name. A whole vector
  observed through a caller-owned law (`y ~ LogDensity(f, …)` bound
  `model(; …) | (; y)`) or a parameter fixed by conditioning (`| (; a = 0.8)`)
  is `y` / `a` in `prepare_data`'s signature, `DATA` and the module
  docstring, as a response is; it was `_rkppl_conditioned_y`, a name only the
  Julia binder uses. **Breaking:** a caller that passed
  `_rkppl_conditioned_<name>` passes `<name>`.

## 0.1.146

- `jax_source` translates simplex and ordered slice priors,
  `eachcol(S[1:K, 1:G]) .~ Dirichlet(alpha)`, `eachrow(...)`, and
  `... .~ Ordered(Normal(m, s), K)`, including the one-entry simplex (K = 1,
  no coordinates). BRM's monotonic effects (`mo()`) declare their increment
  simplices this way. Before, emission raised `JAXEmissionError` ("the
  function `_simplex_slices_constrain` has loops or branches"; for ordered
  slices, "a type applied to a computed parameter"). The slice transforms
  `_simplex_slices_constrain`, `_simplex_slices_logjac`,
  `_simplex_slices_breaks` and `_ordered_slices_constrain` are now
  `@traceable`; native values and derivatives are unchanged. Requires
  ReactiveKernels 0.1.145 (`cumsum(x; dims)`, `end` and static dimensions in
  plain helpers). Snag `jax-source-simpl-249ccdc6`.

## 0.1.145

- A vector definition that reads a sampled value and no observed
  (conditioned) data carries a density factor, as a scalar definition
  already did: `d .~ Normal.(0, s)` adds
  `sum(logpdf.(Normal.(0, s), d))` to `prior` (one support-checked density
  per entry, any built-in scalar family), and `d ~ MvNormal(m, S)` or
  `d ~ MvNormalCholesky(m, L)` adds the joint density. Neither adds a
  coordinate or transform; a conditioned factor enters `likelihood`. Both
  were refused at lowering ("responses derive from bound data only",
  "needs a scalar definition"). A `.~` over a definition of data alone is
  still an observation, and one reading observed data and a sampled value
  is still refused. `StructuralPlan.factors` holds `ArrayParameter`
  factors beside the scalar `SampledParameter` ones.
- An inline broadcast over data as a gather index (`cs[start .+ size]`) is
  the same index vector as its named definition; it was refused as an index
  "by literal positions or `:`". Snag `rkppl-vector-val-c101b992`.

## 0.1.144

- Independent ICAR fields over one graph: `eachrow(phi[1:K, 1:N]) .~
  ICAR(node1, node2)` (field `k` is `phi[k, :]`) and `eachcol(phi[1:N, 1:K])
  .~ ICAR(node1, node2)` (field `k` is `phi[:, k]`), with `K` and `N` data.
  Each field has its own unit-scale ICAR prior over the shared edge list; the
  density is the graph law `icar_rows_logdensity` / `icar_cols_logdensity`,
  native and Enzyme Reverse, one density factor per field, and it translates
  through `jax_source`. Lowering refused both with "rows or columns of
  independent ICAR fields are not built yet". A per-field edge list
  (`ICAR.(eachrow(E), …)`) is refused. Requires
  ReactiveKernelsDistributionKernels 0.1.6. Snag `independent-icar-2e025fad`.

## 0.1.143

- A partition query or sampler whose keys hold each label once, such as one
  `@plate` cell per subject partitioned by subject, runs each partition as
  that one cell at one row (ReactiveKernels `plate_partition(…; single = true)`,
  0.1.140, now the compat floor), and computes the subject-level values its
  cell reads there as numbers instead of one-element arrays. Values are equal
  (a design row times its coefficients is summed in column order, so a value
  through it can differ in the last bits). On BRM's `unit_cost.jl` toys (24
  subjects), one subject's local partition gradient went from 2,144 to 1,248
  bytes (PK) and 9,440 to 7,712 bytes (joint PK/QT), and its time from 2.0–2.3
  to 1.4–1.6 (PK) and 4.2–4.3 to 3.4–3.6 (joint) times its share of a
  whole-cohort sweep, with bitwise equal values and gradients. Partitions
  whose keys repeat a label are unchanged. Todo `1yggoad`.

## 0.1.142

- `jax_source(built, plan)`: a data value the program reads only through its
  bound copy (`v = a .* r`, a scan length `T`, `m0 .+ s0 .* z`) is a
  `prepare_data` parameter by its authored name (`r`), which computes the
  copy; `prepare_data` asked for `_rkppl_value_r`, so a caller holding the
  authored data got a `KeyError`. `DATA` lists the authored name. Requires
  ReactiveKernels 0.1.134.

## 0.1.141

- A `@plate` cell `@scan` that carries two or more arrays, or one array at a
  lag depth above 1, may pass a lag to a module function
  (`s[t] = add(s[t - 1], z[t - 1])`, or `+` bound to a module function as
  BRM's RK emission binds it). Lowering refused it before with a
  `SurfaceLoweringError` saying the definition "qualifies a call with
  `:carry`, which is not a module visible in" the model's module: the step's
  NamedTuple carry (`carry.s_lag1`) was read as a module path. A lambda's arguments and assigned locals and a
  generator's iteration names are now lexical names of their body when
  lowering resolves calls, as in Julia; a name no scope binds is still checked
  as a module path. Snag `a-brm-plate-cell-bf665a16`.

## 0.1.140

- **Breaking for `jax_source` callers:** a module's `prepare_data` takes the
  data the caller binds, by the names the model reads (columns and scalar
  values such as a prior scale or a period), and computes the data-only
  definitions `bind_data` evaluates (`w = cos.(x ./ period)`) itself, in host
  NumPy. It took the binding's internal copies of scalar values
  (`_rkppl_value_<name>`) and those definitions' values, which only Julia
  computed, so a Python caller could not bind new data. Pass the same names
  the model is bound with: `m.prepare_data(**raw)`. `DATA` describes those
  parameters. A definition without a host translation stays an input, named
  with the reason in the new module constant `UNTRANSLATED` (`{}` when every
  definition is computed); so does a derived definition whose binding guards
  missing observations. A response with missing values still passes its
  presence mask as `_rkppl_present_<name>`. Frozen definitions
  (`frozen_values`) stay inputs. Needs ReactiveKernels 0.1.130.
- **Breaking for `jax_source` callers:** a module whose parameter sizes read
  data (a `levels(g)` axis, a scan over a data length) no longer states the
  emitting binding's `DIMENSION` and `PARAMETERS`, which differed between
  datasets of one program. The new functions `dimension(prepared)` and
  `parameters(prepared)` give them for the data `prepare_data` returned; a
  module whose layout reads no data keeps the constants too. Use
  `m.dimension(prepared)` in place of `m.DIMENSION`.
- The functions jit with the prepared data as arguments: a prepared integer
  that sets a shape is a `StaticInt` (ReactiveKernels 0.1.130).
- `jax_source` translates per-group recurrences over series of different
  lengths: an observed `@scan` in a `@plate` cell, a deterministic one over a
  ragged input, and one with a draw per step (a random walk per group), and a
  ragged `@plate` whose cell reads a per-group value. RKPPL's own helpers
  have translations (`_ppl_rows`, `_observed_scan_cell_bound`,
  `_ppl_cell_scan_position`, `_ppl_cell_scan_nsteps`); the cell's scan
  bound check is a runtime check.
- **Breaking for `jax_source` callers:** the module's functions take
  `(unconstrained, **prepared)`: the prepared data is passed by keyword, as
  `f(u, **m.prepare_data(**raw))` already did, and positional prepared
  arguments are no longer accepted (user GO `08jy2dh`). The signatures name
  no internal values.
- `constrain` returns what native `constrain(layout, u)` does: a submodel's
  values nested under its name (`{"lv": {"sigma": …}}`, was `"lv.sigma"`),
  and a parameter with no coordinates in this binding (`b[axes(X, 2)]` with
  no columns) as an empty array, which it left out, so the module differed
  between bindings.
- A module's functions have docstrings (what each computes, how to call it)
  and type annotations. The model's own docstrings (`rkppl_documentation`)
  are listed in the module docstring, and `constrain`'s docstring lists each
  returned value with its docstring.
- `prepare_data` computes chained data-only definitions (`angle = x ./ period`
  read by `cos.(angle)`) and a submodel's (`v.mask`): a name was resolved as a
  global function (`Base.angle`) or reported undefined. A layout whose block
  ends in a submodel's scope (`b_g.z`, BRM's group effects) is read under its
  `prepare_data` key; it raised `the layout reads ..., which prepare_data does
  not return`.

## 0.1.139

- Base's named numbers are those numbers: `Inf`, `NaN`, `pi`, `π`, `ℯ` and the
  typed `Inf32`, `NaN16`, … (Base's exported numeric constants) read as the
  numbers they name, like a literal `0.5`, wherever a model reads a value:
  data-only and parameter-dependent definitions
  (`w = ifelse.(flag .> 0.5, -Inf, 0.0)`), inline response arguments, plate
  cells, prior arguments (`Normal(0, pi)`), bounds and submodel bodies. `-Inf`
  is the literal, and an irrational reads as its Float64 value, as `pi` did. A
  model name with the same spelling, or the model module's own binding of it,
  shadows them; a module's own numeric constant is still an input name that
  data binds. Before, only `Inf` in a bound and `pi` inside an expression
  resolved: `bind_data` refused the others with `assignment references unknown
  name Inf` (`array plate column reads unknown name Inf` in a cell, `arg arg2
  references unknown name pi` for a bare prior argument). Snag
  `rkppl-assignment-88ffa090`.

## 0.1.138

- A docstring written before a top-level `@plate` or `@scan` block now fails
  with a `SurfaceLoweringError` that quotes the docstring and says to write it
  before a declaration inside the block (where it is retained) or to use a `#`
  comment. It used to fail saying `@plate` is only admitted at model top level
  (nested plates do not lower), or that `@scan` must not be nested inside
  another macro, although the block was at top level. A docstring on a loop
  stays refused, as in Julia (`cannot document the following expression`).
  Models that lowered before lower unchanged. Snag `rkppl-docstring-454e2a8c`.

## 0.1.137

- An undotted `*` beside a value that may be an array stays Julia's product.
  A per-observation matrix the model computes (an observation vector
  broadcast against a data matrix, `(c .* r) .* U`), named or inline, times a
  vector of data (`w`, quadrature weights) is the matrix-vector product: one
  value per observation, with `w` read whole. Lowering used to refuse it
  ("combines vectors without dots"). **Correctness:** `U * w` over data only,
  and `D * wn` with weights a model function computes (`wn = normalized(w)`),
  were rewritten to the elementwise `.*`, which failed with a
  `DimensionMismatch` at the first evaluation when the matrix was not square,
  and computed another density when it was; both now compute Julia's
  product. A vector times a vector (`r * c`, each one value
  per observation) is refused at binding, as Julia refuses it. Snag
  `rkppl-vector-dat-85351195`.

## 0.1.136

- A model call (`model(; data)`, `model(; data) | (; y)`, `@rkppl data begin
  … end`) names what its lowering generates (a cell `@scan`'s seeds, a
  selected cell argument, a destructured value) by the declaration's source,
  as `lower_rkppl` has since 0.1.109, instead of with `gensym`'s process
  counter. One declaration rebound at other sizes now gives an equal
  `kernel_expr`, and two builds of one binding share their types, so the
  second compiles nothing more where such a name reaches a type (a selected
  argument in a split node). Values and gradients are unchanged. Snag
  `kernel-expr-of-a-26ed1e5c`.

## 0.1.135

- The full-model sampler query is a LogDensityProblems target. With
  `LogDensityProblems` loaded, a `SamplerQuery` from `prepare_sampler`
  implements `dimension` (`layout.total`), `capabilities`
  (`LogDensityOrder{1}`), `logdensity` (`q(u)`) and `logdensity_and_gradient`,
  which returns a fresh gradient vector on every call, so it can be passed to
  WarmupHMC, Pathfinder or an optimizer directly. A point of another length is
  a `DimensionMismatch`. Before this, `LogDensityProblems.dimension(q)` was a
  `MethodError` and only `slice_problem` and `joined_problem` targets existed.
  A query still serves one caller at a time: give each concurrent chain its
  own query, or let a sampler deep-copy one per chain.

## 0.1.134

- Bound data for `censored`, `truncated` and `interval_censored` evidence may
  hold its side's infinity: a `-Inf` lower or `Inf` upper entry removes that
  bound for its row, and a scalar datum removes it for every row, as a literal
  `-Inf`/`Inf` does. One response vector with a per-row detection limit
  (`censored.(Normal.(mu, s), lo, Inf)` with `lo[i] = -Inf` on measured rows)
  now binds; an `Inf` interval upper end is the right-censored event
  `(y, Inf)`. A truncation normalizer or interval mass over a bound read at
  run time selects the one-sided mass lazily on such rows, so values and
  gradients are those of Distributions.jl's law without the bound, and a
  discrete endpoint never converts an infinity to an integer. NaN, and the
  opposite infinity (`Inf` below, `-Inf` above), are still refused at binding.
  Snag `rkppl-censored-v-43aaa6f9`.

## 0.1.133

- The sampler is non-allocating by default: `prepare_sampler`'s
  `nonallocating` now defaults to `:auto`, which prepares the density and its
  gradient over `ReactiveKernels.prepare_nonallocating`. Values and gradients
  equal the ordinary sampler's; across 25 PosteriorDB models they are bitwise
  equal, the gradient takes 0.977 of the ordinary time and the density 0.946
  (geometric means under load), and the gradient allocates nothing except
  where a sampled covariance is factored. `:auto` keeps the ordinary sampler
  for `retain`, `native_forward_batch = true`, backends other than
  reverse-mode `AutoEnzyme`, programs with a destructuring assignment (a
  multi-output recipe), the opt-in plate reverse and programs whose plates run
  as matrix products (RK's batched plates, which a non-allocating program runs
  cell by cell). `nonallocating = true`
  requires the non-allocating sampler, as before, and `nonallocating = false`
  prepares the ordinary one. A query's type now holds a `NonAllocatingKernel`
  by default; code that read `q.kernel` as a `PreparedKernel` passes
  `nonallocating = false`.
- MutatingFunctions is a dependency, no longer an optional one, so the default
  needs no `using MutatingFunctions`. It is unregistered: `[sources]` pins it
  by git URL, and an environment on Julia 1.10, which ignores `[sources]`,
  adds `https://github.com/nsiccha/MutatingFunctions.jl` itself.
  `ReactiveKernelsPPLMutatingFunctionsExt` no longer exists; its methods are
  part of the package.

## 0.1.132

- A cell or partition query evaluates the observations it names in the
  program's order (the order its observations are authored in), whatever order
  the caller lists them in: `prepare_partition`, `prepare_partition_sampler`,
  `prepare_cell_query`, `prepare_compact_cell_sampler` and
  `prepare_compact_cell_ad`. Naming the same observations in another order now
  prepares the same program and type, and gives bitwise the same values and
  gradients. Before, each order was its own program. BRM's NLME partition named
  one downstream program's three observations in two orders for two bindings that
  differ only in which plates have rows, so a package image built on one
  binding compiled the NLME partition kernels again for the other (snag
  `derived-kernels-b8900b11`). The query's `observations` field holds that
  order. A caller that listed observations in another order sums their terms in
  another order than before: its value can differ in the last bits.

## 0.1.131

- A compact factor query (`prepare_query_ad(...; coordinates)`) whose
  coordinates cover its factors' support, as `coordinates = :support` always
  does, reads a parameter block at a partition's rows from the active vector,
  at slots its plan computes once per query. Before, every element read went
  through the packed overlay: a lookup in the sparse slot map and a branch.
  Gradients are bit-identical in the measured models; values agree to within
  rounding (relative 1e-15).
  Native Enzyme Reverse, Julia 1.10.12: a 2048-entry hierarchical prior's
  gradient takes 7–9 µs instead of 80–89 µs and its value 1–2 µs instead of
  66–78 µs; 256 eight-entry unit queries of it take a median 23–27 µs per
  sweep instead of 42–45 µs (snag `compact-factor-q-abfa7a8e`). Coordinates
  that leave a coordinate the factors read to the base keep the overlay read,
  and the Enzyme check of 0.1.130 now applies only to them. The rebound program
  before 0.1.123 read the overlay the same way, so this was not a regression.

## 0.1.130

- Preparing a compact factor query (`prepare_query_ad(...; coordinates)`) whose
  program reads a parameter block at a partition's rows checks the loaded
  Enzyme first, on Julia 1.10 with an Enzyme backend. Its native
  differentiation can need dogfood repair `const_slot_reloads` (dogfood
  `0147c6f`): in a large enough program the first gradient raised a misleading
  `EnzymeRuntimeActivityError` without it, after the whole preparation (snag
  `rk-partition-pat-8d339a5f`). Dogfood from `a68104d` reports its repairs, so
  a missing one throws `Enzyme.DogfoodRepairMissing` at preparation. Registered
  Enzyme and older dogfood cannot report them and get one warning naming the
  floor. A query that reads the overlay only by scalars, and other Julia
  versions, are not checked. Needs ReactiveKernels 0.1.125.

## 0.1.129

- A `@plate` output whose cell reads no per-index value, such as
  `c[i] = exp(log_a)` or `c[i] = 0.5`, holds one value per index, as the Julia
  loop leaves it: over three indices `c` is three entries, so a later plate's
  `c[i]`, `length(c)` and `sum(c)` read them all. Before, `c` was the bare
  scalar: a later plate's `c[2]` raised `BoundsError: attempt to access
  Float64 at index [2]`, and `sum(c)` and `length(c)` returned one entry's
  value with no error, so a density reading them was wrong (snag
  `plate-output-of-c4a0ca87`). It is one RK plate over the plate's indices,
  read from the data when the model runs, and RK evaluates its shared work once
  per call. Plates lowered through whole-array broadcasts were affected, such
  as one whose cells only compute values or draw per-index latents; a plate
  whose cells observe data already kept one value per index
  (`test_invariant_plate_outputs.jl`).

## 0.1.128

- Under `prepare_sampler(...; nonallocating = true)`, a program that factors a
  sampled covariance (`MvNormal` with a computed covariance, such as a Gaussian
  process) keeps the non-allocating density, still 0 B, but differentiates the
  ordinary program, so its gradient allocates what the ordinary gradient does
  (7 KB on a 3-parameter Gaussian process). With every array of that density in
  a reused buffer, reverse mode tapes them, and the gradient took 1.4 to 3 times
  the ordinary one. Values and gradients are unchanged. This narrows 0.1.124's
  0 B gradient for these programs.

## 0.1.127

- Requires ReactiveKernels 0.1.115. A dotted cell latent's cell reads only its
  own block (0.1.126) also when the cell reads a value computed from
  parameters, such as a location `mu = mu_Intercept .+ tau .* z[g]` read as
  `mu[i]`, in one cell or written to a plate output that a second plate
  observes (BRM's emitted program). Before, every index's footprint held every
  index's coordinates of the latent there (snag `dotted-cell-late-3789b8ea`).
  Values and ordinary Reverse gradients are unchanged
  (`test_cell_vector_latent_footprints.jl`).

## 0.1.126

- A dotted cell latent, `x[i] .~ D.(args…)` in a `@plate` cell, is read in
  its cell through a view of its own block of the packed vector, indexed by a
  bound table of unit ranges, as a joint cell latent's block is. A strict
  cell query's footprint, a partition's footprint (`prepare_partition(…; by)`)
  and their compact gradients then hold that index's coordinates only. Before,
  every index read every index's coordinates, so a consumer that assigns
  coordinates to units by footprint (BRM's SVI and NLME views) kept them all
  global, and a compact gradient per label carried the whole latent. Values,
  ordinary Reverse gradients, draws and the emitted program's independence
  of the data's size are unchanged (`test_cell_vector_latent_footprints.jl`).
- Not built yet: a latent whose prior transforms its coordinates (a
  positive or bounded family, such as `LogNormal`) still reads every index's
  coordinates. Its cell views the constrained vector, a plate over the whole
  latent, and the cell windows do not compute that plate at a view's rows; a
  top-level `view(x, r[i])` of such a vector reads all of it the same way.

## 0.1.125

- Fixes wrong Reverse gradients from 0.1.124 for multivariate normal
  densities. The value was right; the gradient lost the density's
  contribution, or returned uninitialized memory for it. Measured cases:
  - slice priors `eachrow(B[…]) .~ MvNormal(mu, Sigma)` and
    `.~ MvNormalCholesky(mu, F)` beside a `@plate`, such as correlated group
    effects with a sampled scale and LKJ factor (the slice prior alone was
    right);
  - `MvNormal` with a sampled covariance, observed in a plate cell or as one
    vector (a Gaussian process, with no plate).

  0.1.124 handed fresh `undef` storage for the slices' solved margins and the
  covariance factor to a helper Julia does not inline, a shape Enzyme
  differentiates wrongly here (Enzyme snag `rkppl-mvnormal-s-1df3d9b3`). The
  helpers now start from zeroed storage. Values are unchanged. The
  non-allocating sampler still reuses those buffers, and its gradients are
  now right too. A dependant that fits such models with 0.1.124 should take
  0.1.125 as its floor.

## 0.1.124

- With MutatingFunctions loaded, through the new weak dependency and
  `ReactiveKernelsPPLMutatingFunctionsExt`, the non-allocating sampler
  (`prepare_sampler(...; nonallocating = true)`) also reuses buffers for:
  - the simplex transform, the vector and its log-Jacobian;
  - the ordered transform;
  - an `MvNormal` covariance's Cholesky factor and the slices' solved margins.

  A warmed density (`q.kernel(u)`) and gradient then allocate nothing for
  Dirichlet parameters, ordered vectors and `MvNormal` likelihoods, as well as
  for the shapes of 0.1.119. Values and gradients are unchanged.
- The `MvNormal` factor zeroes its upper triangle before the factor loop
  rather than inside it. Native Enzyme reverse otherwise put the loop's reads
  on its tape, 704 B per gradient at K = 20.
- One vector's slice rows are a reshaped view rather than a reshaped
  `Vector`, which builds an array object.
- The ReactiveKernels compat floor is 0.1.113.

## 0.1.123

- A compact authored-factor query (`prepare_query_ad(...; coordinates)`) keeps
  much less per query. The queries of one selection structure now call that
  structure's one prepared program, with their own selection (cell
  memberships, row plan, coordinate slots, folded constant) as call arguments.
  Before, each query rebound its own copy of the program: a kernel, plan and
  constants table per query. A dense query (no `coordinates`) still rebinds per
  selection. Values and gradients are unchanged.
- **Breaking** for a custom `prepare_operator` of a compact query: it now receives the selection's
  arguments after `(base, active)` and must pass them on, as `prepare_ad` and
  the other ReactiveKernels operators do. The query's own verbs
  (`ad_value_and_gradient(q, base, active)` and the rest) append them. A direct
  call of `q.prepared` passes `q.context` after `(base, active)`.

## 0.1.122

- Windows of one recurrence, fitted apart, can be joined through their boundary
  state (multiple shooting): `prepare_joined_windows(built, plans, us; boundary
  = :h_out => :h_in, backend)` takes one binding of a program per window, in
  time order, and returns a `JoinedWindows`. `h_in` is a declared parameter the
  window's `@scan` starts from (`h[1] = h_in`), `h_out` an authored value, the
  state at the window's end (`h_out = h[T]`, or a per-index output of a `@plate`
  of recurrences). The joined log density feeds each window's output to the
  next window's input entry with the same `coordinate_identities` (a level label
  or the position), drops a fed entry's prior and Jacobian, and counts every
  coordinate held by an earlier window (a global, a unit's static) once, so
  windows that cover a series one after another have the series' value and
  gradient; gradients flow back through each output. `joined_value_and_gradient!`,
  `joined_point`, `window_points`, `joined_coordinates` and `joined_problem` (a
  `LogDensityProblems` target, `JoinedWindowsProblem`) read and evaluate it. A
  scan's sampled steps, the inputs and the parameters named in `locals` belong
  to their window only. Not built: a plate of stochastic recurrences (the
  density catalogue below refuses its cell scans), boundary inputs with joint
  supports (a simplex) or bounds that read parameters.
- `prepare_query(built, plan, (:a, :b))` evaluates authored values by name (a
  definition, a carried array, a per-index output), the tuple of their values
  (one name gives its value itself), and `prepare_query_ad` takes the same tuple
  for pullbacks and pushforwards.
- `density_factors` catalogues a model with a top-level non-centered `@scan`
  (a deterministic or assigned seed, several carried arrays, innovations): the
  scan's sampled seeds and steps are one atomic prior event owning its packed
  block, as a joint law is. It used to refuse the whole model, and so did
  `prepare_slices` and selective SMC windows built on it.
- A binding whose level labels differ from the build's, with the same packed
  shape, now keeps its own labels in a query's layout (`q.layout` of
  `prepare_sampler`, `prepare_slices`, and so `coordinate_identities` of it).
  It used to report the build's labels, so a unit could be matched to another
  binding's unit at the same position.

## 0.1.121

- A simplex whose `Dirichlet` concentration is bound data, such as
  `s ~ Dirichlet(alpha)` with `alpha` bound beside the data or BRM's monotonic
  effect with its concentration as an input, keeps one program for every
  concentration length. The packed coordinates already read `length(alpha)`;
  the concentration check now reads it too, where it used to write this
  binding's length as a number, so a build for 3 levels served no binding with 4.

## 0.1.120

- A partition query or sampler (`prepare_partition`,
  `prepare_partition_sampler`) keeps less per label. A label's plan held its
  rows and gathered data once for every statement reading them, and a
  shared-prefix sampler keeps two plans per label; on BRM's minibatch SVI
  target for a toy with one station per unit, one label's four plans held 82
  small arrays with 11 distinct contents. Equal arrays of the plans of one
  preparation are now one object (ReactiveKernels 0.1.107). The plans are also
  stored once per label, in a label-indexed `AbstractDict` (`q.plans` and
  `s.plans` read as before), where a `Dict` kept about two inline slots of each.
- A density catalogue (`density_factors`) no longer keeps a copy of its
  binding's data. It kept one to refuse a selection's query after an in-place
  change of the bound data, and now keeps a hash of every element of it
  instead, which refuses the same queries.
- Measured on that SVI target (BRM `2c9500f4`, 128 to 512 units, live heap with
  each object counted once): the partition sampler from 5.6 to 3.1 KB per unit
  (6.4 to 2.7 KB with `field_states = :units`), its value query from 2.8 to 1.8
  KB, the model's own value query from 2.0 to 1.1 KB, and the catalogue's copy,
  2.5 KB per unit, is gone. Values and gradients are unchanged. Per-unit factor
  queries (`prepare_query_ad(...; coordinates = :support)`, about 7 KB per unit
  there) are unchanged.

## 0.1.119

- `prepare_sampler(...; nonallocating = true)` with ReactiveKernels 0.1.106
  allocates nothing per call, after warm-up, in its density kernel
  (`q.kernel(u)`) and its gradient (`sampler_value_and_gradient!`) for a
  design-matrix product, a coefficient vector of scalar parameters, a `@scan`
  trajectory, a ranged response gather (a plate over `eachindex(y)`) and an
  interval-bounded vector. Values and gradients are unchanged. The gather
  `_ppl_range_values` is `@traceable`, so the non-allocating kernel gathers
  into a buffer of its own. Still allocating: the simplex and ordered
  transforms and an `MvNormal` covariance's Cholesky factor. `q(u)` itself
  returns its number through the world-age barrier, which boxes it (16 B).
  The ReactiveKernels compat floor is 0.1.106.

## 0.1.118

- A declared `L ~ LKJCholesky(K, eta)` factor whose dimension `K` reads data
  (a bound integer such as `channels`, `length(channels)`, `size(M, 2)` or a
  definition) is read by the program: its packed range, the `K(K - 1)/2`
  partials count (`_ppl_lkj_count_L`), the transform, Jacobian and prior loops,
  the prior's normalizer, and the positions of every block packed after it.
  Every `K` of one declaration now generates the same `kernel_expr` and one
  `build_kernel` serves every binding, conditioned factors included. Before,
  the program spelled `K`, so each dimension generated its own program and
  shifted the literal positions of the blocks after it. A literal `K` keeps
  the program it always had. With a literal `eta`, a data `K` computes the
  normalizer in the program (`lkj_logconst`'s general formula, which equals its
  `eta == 1` branch to rounding). This removes "an LKJ array's dimension" from
  the 0.1.108 list of paths that stay literal; per-level LKJ stacks keep their
  literal `K`, and LKJ scalar edges and stacks keep their literal coordinates.
- **Breaking:** a raw `ReactiveKernels.prepare(built.spec; have = (:unconstrained,),
  want = :L)` cut of a factor whose `K` reads data now needs that data, as a cut
  of a data-sized array already does: name it in `have` or pass it as `bound`
  (`rkppl-use` section 14). A literal `K` needs nothing new.

## 0.1.117

- **Slices of one bound model.** `prepare_slices(built, plan, observations, u0;
  by, backend)` prepares the model restricted to the cells whose label (as
  `prepare_partition_sampler`'s `by` gives it) is in a chosen set, for example
  one region of a national binding.
  - A slice's density is its cells, plus every authored prior and Jacobian term
    that owns a coordinate they reach, with the coordinates those terms read added
    in turn. Each term counts once, however many labels reach it.
  - `slice_coordinates(slices, labels)` gives the slice's packed positions in
    the whole binding; nothing outside them is read or differentiated, and other
    labels' cells are not evaluated.
  - `slice_value_and_gradient!(slices, g, u, labels; compact = true)` evaluates
    one label or a collection of them. `slice_problem(slices, labels; base)` is a
    first-order `LogDensityProblems` target over the compact coordinates, through
    the new `ReactiveKernelsPPLLogDensityProblemsExt`.
  - The binding is prepared once, and another label set reuses its compiled
    kernels.
  - For units nested in the labels, a label's slice equals the model bound to
    that label's data alone, in value and gradient.
  - A density that owns no coordinate and reads coordinates both inside and
    outside a slice is refused for that slice with a `ContractValidationError`.
- **`coordinate_identities(layout)`.** It names each packed coordinate by its
  authored path and an index holding the bound label of a `levels(g)`,
  `unique(g)` or data-vector axis, or the level at each position of the
  positional twin `1:length(levels(g))` (BRM's group effects); other axes,
  `1:length(levels(g)) - k` included, keep positions. The same coordinate of
  two bindings therefore compares equal where `coordinate_names` gives its
  position. `LayoutTable` keeps a declared array's bound axis labels for this
  in a new last field, `axis_labels`; its existing constructors are unchanged.
  `coordinate_names` is unchanged.
- **A factor selection of many sites prepares a concretely typed program.**
  `prepare_query` and `prepare_query_ad` add a selection's site totals two at a
  time, left to right, instead of in one `+` over all of them. Julia does not
  infer Base's varargs `+` past 32 operands, so a selection of more sites (a
  slice's prior on a real model) left a call dispatched at run time in the
  prepared program, which RK warned about. The sum and its rounding are
  unchanged.

## 0.1.116

- Authored-factor queries (`prepare_query` and `prepare_query_ad` over
  `select_factors` selections) prepare one program per selection structure of a
  catalogue, meaning the same kinds and sites, each read whole or by cells, and
  rebind it for each selection. A query keeps its own entries, row plan,
  coordinate slots and derivative workspace. Neither the query nor the binding
  keeps a copy of the model graph, which each selection used to leave in the
  binding (about two per selection, for the binding's lifetime). On a toy with
  one scalar prior per unit, 1,024 per-unit
  `prepare_query_ad(...; coordinates = :support)` queries kept 4.3 MB instead of
  159 MB and prepared in 7.8 ms per unit instead of 70 ms, with the same values
  and gradients.

## 0.1.115

- An ordered or threshold vector's length may be a bare bound name, as an array
  axis and an `LKJCholesky` dimension already may: `c ~ Ordered(Normal(0, 1), n)`
  and `t[1:n] .~ Normal.(0, 1)` with `n` an integer bound beside the data, read
  by `OrderedLogistic`, cumulative and stopping-ratio `Ordinal` responses. Before,
  lowering refused it with "length must be a nonnegative integer or a data-only
  expression", although `Int(n)` passed. The program reads `n` from the binding,
  so one build serves every count. A fractional, negative, Boolean or sampled
  value fails at binding.

## 0.1.114

- `prepare_partition` and `prepare_partition_sampler` lower their partition
  kernels from the exemplar point (`u0`) and the first label, as
  `prepare_cell_query` already lowers its kernel from `u0`. A value whose
  producer branches on a type, such as BRM's `flatten_cells`
  (`eltype(cells) <: Number ? cells : reduce(vcat, cells)`), now takes its typed
  arm and is computed at each partition's rows. A response that reads such a
  collected plate value whole, `y .~ Normal.(flatten_cells(cells), sd)`, then
  reads only its own partition's coordinates, as the cell query's footprint of
  the same cells already said. Before, the value was computed whole:
  `locality = :error` refused it, and with `partitioned` each partition read
  every unit's coordinates of that value and was refused with
  `PartitionSeparabilityError`.
- **Breaking:** a `PartitionQuery`'s `q.kernel` is typed for a
  `Vector{Float64}` point and the first label's type, as a `CellQuery`'s kernel
  is. `q(u, label)` still takes any point and label type, preparing a kernel for
  a new pair once, and so does
  `ReactiveKernels.partition_footprint(q.kernel, u, label, nothing)` (ReactiveKernels
  0.1.104). A direct `q.kernel(u, label, plan)` call and a held
  `partition_footprint_kernel(q.kernel)` need that point and label type: call
  `q(u, label)` or `partition_footprint` instead. A key column with no label is
  refused by name.
- Requires ReactiveKernels 0.1.104.

## 0.1.113

- An external law's packed range and the shape its `constrain` and `logjac`
  endpoints receive are read from the data, like a declared array's: BRM's
  GMRF field `field[1:support.geometry.ncoordinates] ~ law(…)` reads
  `unconstrained[4:_ppl_last_field]` and `(_ppl_axis1_field,)`, where 0.1.108
  spliced this binding's `unconstrained[4:15], (12,)`. Every
  station and read count of such a field now generates the same `kernel_expr`,
  and one `build_kernel` serves every binding, the empty field included. The
  same holds for a `@plate` of open-RHS latents over data
  (`@plate for i in eachindex(x)`). Snag `gmrf-field-packe-ab48cb09`.
- The endpoints still receive a fresh `Vector`. For a host (non-`@kernel`)
  endpoint, a data-read range copies with `collect(view(…))` rather than
  `unconstrained[a:b]`: when that range is empty at run time, Enzyme's
  `ReverseWithPrimal` returns a wrong value (not gradient) for `getindex` and
  `copy(view(…))` there, so `prepare_sampler` would report a wrong density for
  an empty field (Enzyme snag `enzyme-autodiff-e13097c4`). Composed `@kernel`
  endpoints and plates keep `unconstrained[a:b]`, whose rows cell and partition
  queries follow.
- An extent read through a property of bound data, `z[1:support.geometry.n]`
  or a geometry's packed count `:($(args[1]).geometry.n)`, reads that value.
  0.1.108 took the dotted read for a module path, which names no data, and so
  kept the literal.
- Of the paths 0.1.108 lists as literal, an external law's geometry shape and
  size no longer are, except when the extent reads an observation.

## 0.1.112

- `prepare_sampler(...; nonallocating = true)` keeps one type across the values
  of a bound number, as the ordinary sampler does since 0.1.105. Rebinding one
  build with other numbers reuses the compiled density and gradient instead of
  compiling them again, and each query still owns its buffers. Requires
  ReactiveKernels 0.1.103.

## 0.1.111

- `partitioned = :none` declares that partitions own no parameter, for
  `prepare_partition`, `prepare_partition_sampler`, `prepare_cell_query`,
  `prepare_cell_factors` and `prepare_compact_cell_ad`. Every coordinate is then
  shared, as with an all-`missing` label vector on some parameter, which keeps
  working. The default `partitioned = ()` still declares nothing, so strict
  locality still refuses a value with no row form. A parameter named `none` makes
  the bare symbol ambiguous and is refused; `(:none,)` still names that parameter.
- `partition_batch_value_and_gradient!(s, g, u, labels; weights = nothing)` gives a
  batch of partitions' summed value and its gradient over the whole packed vector,
  running one pullback through the shared values instead of one per label. Sweeping
  400 units of one space-time toy took 8.9 s through `partition_value_and_gradient!`
  and 69 ms this way, with the same values and gradients. A whole-model gradient
  took 23 ms there, so a batch is for a subset of the units. It requires native
  `AutoEnzyme` reverse. `PartitionSampler` gains a type parameter.
- Requires ReactiveKernels 0.1.100, whose refusal names these routes.

## 0.1.110

- One `build_kernel` now also serves a binding with other level labels, or
  another number of them: `prepare_query`, `prepare_sampler` and the cell and
  partition preparations no longer refuse it with "needs its own
  `build_kernel(plan)`". The program reads the labels from the binding, so the
  build was already correct for them; only the check compared their values. Each
  query reads this binding's layout, so a factor term's coefficient names
  (`coordinate_names`, such as `mu.g_b`) are this binding's. A path that still
  holds a literal sized by the labels, such as a legacy coefficient width or a
  response-derived threshold count, generates another program and is still
  refused.
- A selection of levels that runs to the end, `c[levels(g)[2:end]] .~ …`, reads
  its extent from the binding like every other level axis. Before, its size
  stayed one binding's literal: the check that a size reads data took `end` for
  a name, and the bind-time evaluator could not evaluate it. Both now treat
  `end` and `begin` in an index as Julia does.

## 0.1.109

- Lowering one source twice gives one set of generated names (a selected
  argument, an index, a destructured value, a density port), so with
  ReactiveKernels 0.1.99 two builds of one model in a process share their
  types and the second compiles nothing more. A name is a function of the
  source and its position in the lowering, instead of `gensym`. A submodel
  called twice still has its names apart: one lowering counts once over its
  submodels. Requires ReactiveKernels 0.1.99.

## 0.1.108

- Sizes and data-derived numbers stay data in the generated program, never one
  binding's literals. A packed block reads its range from the data the program
  already has: `z[1:n] .~ LogNormal.(mu, sd)` is `view(unconstrained, 1:n)`, the
  next block starts at `n + 1`, `Z[1:r, 1:k]` is `reshape(flat, r, k)`, and
  `s ~ truncated(Normal(0, 1), floor, Inf)` is `floor + exp(u)`. Every extent of
  one declaration and every value of such a bound now generates the same
  `kernel_expr`, and one `build_kernel` serves every binding. No input is added,
  so a cut needs the data it always did, and a model whose positions depend on
  no data generates the program it always did. This covers declared arrays
  (elementwise and slices), `@plate` latents over data, scans (centered and
  non-centered, with their prior bounds), threshold vectors, an ordered
  response's level count, and the positions of coefficient, GLM, external and
  LKJ array blocks. Requires ReactiveKernels 0.1.97.
- The prepared query type is the same whenever the data take the same arms: RK
  still splits a plate's data-bound branch by the arms its lanes take, so an
  empty likelihood, or an ordered response with no interior level, prepares its
  own type from the same program. Other level labels keep the program and its
  type, and still ask for their own `build_kernel` (`_program_identity`).
- What stays literal: any size read from an observation, since it can be absent
  in a design binding (a `@plate` latent over `eachindex(y)`, thresholds counted
  from `levels(y)`); a read that does not evaluate to the size binding packs;
  legacy coefficient and GLM block widths, and so the scalar coordinates packed
  after them; positive vectors and LKJ scalar edges and stacks, whose statements
  are one per coordinate; an LKJ array's dimension; an external law's geometry
  shape and size; a plate latent over a computed value; a transform's kind when
  a bound's value decides it (an infinite data-derived bound); and a number the
  model's author wrote. Density-factor queries keep their own literal row counts
  and windows.

## 0.1.107

- A `partitioned` cell family (`prepare_cell_query`, `prepare_cell_factors`,
  `prepare_compact_cell_ad` and their operators) works when its shared prefix
  reads only some shared coordinates. Since 0.1.102 such a family threw
  `BoundsError` at an unchanged point, or, when the coordinate the prefix reads
  came later in the packed vector, counted every call as a shared change, so
  any raw call ended a live `with_cell_batch` or `cell_pullback!` pass. Values
  were never stale.
- `prepare_compact_cell_ad` with `partitioned` reads a shared coordinate its
  residual reads at rows from the base, as a local partition does. Since 0.1.102
  its derivatives otherwise refused such a coordinate as outside the footprint,
  although a compact selection may hold only partitioned coordinates. A prefix
  that reads every shared coordinate compiles as before. A cell that also reads
  a block at rows can still raise `EnzymeRuntimeActivityError` under static
  Reverse until Enzyme carries the repair of its read of base and active rows
  (Enzyme snag `static-reverse-m-c913effd`).
- With a prefix, a pass and a raw call's comparison now follow the coordinates
  the prefix reads, as its cache does since 0.1.102. Changing a shared
  coordinate the prefix does not read leaves a live pass valid; the pass reads
  its own copied point, so its results are unchanged. A family with no prefix
  still counts every shared coordinate.
## 0.1.106

- `prepare_sampler` has one type across the values of a bound number, such as a
  prior's location or scale, as `prepare_query` already had. Rebinding one build
  with other numbers reuses the compiled gradient instead of compiling it again;
  another row count does too, on the same gather schedule. Requires
  ReactiveKernels 0.1.95. Values and gradients are unchanged.
- A gather with a bound response scale, such as `y .~ Normal.(z[idx], noise)`,
  gives up a gradient speedup it only had while the number was spelled in the
  generated code: `log(noise)` now runs on every row there, as it already did in
  the density and in programs without a gather (ReactiveKernels 0.1.95 has the
  numbers; snag `bound-response-s-9739d33d` tracks lifting it out of the loop).
  A prior's numbers are computed above their loop and cost about 6 percent.

## 0.1.105

- Binding refuses a fixed `nu` or `zi` outside its support on every spelling. A
  `ZeroInflatedPoisson.(rate, z)` or `StudentT.(nu, mu, s)` column, in a dotted
  observation or a `@plate` cell, a computed argument (`z ./ 2`) and a definition
  (`zz = 1.5 .* z`, `zz = z .- 0.1`) built before, and the likelihood was `-Inf`
  at every coordinate; only a scalar was refused. They now fail
  `[y_resp] zi data z must lie in [0, 1]` or
  `[y_resp] nu data nu must be finite positive numerics`, over the rows the
  response observes. An infinite `nu` column, which gave a finite density, is
  refused as a scalar and a literal already were. A value that reads a sampled
  name keeps its lazy `-Inf` branch, and values in support have the same density.
- A scale fixed by an offsets-only definition (`sd = w .- 3`) is refused the same
  way, and a refusal of a computed scale says what was written instead of
  `_rkppl_synth_1`.

## 0.1.104

- Each observation's pointwise density plate declares its cell's density as
  `Float64`, as a grouped observation's totals plate already did. A partition
  of several observations (`prepare_partition`) then knows each observation's
  sum type even when its density comes from a helper or a censoring branch
  that inference cannot type, so with a ReactiveKernels release that guards a
  partition sum without cells (0.1.90 and later) a unit with no cell of such
  an observation neither computes nor reads the work only that observation
  needs. Values are unchanged.

## 0.1.103

- `prepare_partition` and `prepare_partition_sampler` with `partitioned`
  (a cached shared prefix) evaluate a joint vector observation cell, such as
  `y[i] ~ MvNormal([mu[left[i]], mu[right[i]]], C)` in an `@plate for` loop,
  again: every call refused the label's own plan with `this kernel was
  prepared from exemplar argument types …`. Requires ReactiveKernels 0.1.91.

## 0.1.102

- Partition sampler gradients with `shared=false` differentiate a compact
  conditional program over local coordinates. They reuse shared prefix values
  without allocating cotangents for that frontier, and mixed shared/local
  parameter reads materialize only the selected rows. Full gradients retain
  the shared-prefix pullback; compact and dense destinations keep their existing
  values and coordinate order. Requires ReactiveKernels 0.1.89.
- Shared-prefix active storage and cache invalidation follow the coordinates
  actually read by that prefix. Shared parameters read only at selected rows
  remain in the compact residual instead of creating whole-panel cotangents.
  Auxiliary scalar predictor cells use the same compact slot map as the
  observation partition, avoiding a shadow of the full packed point.
  Conditional row reads gather their base rows before mixing them with active
  coordinates, so the mixed call retains only those rows in either AD direction.

## 0.1.101

- Add `prepare_discrete_latents(built, plan)`, `discrete_latent_draws` and
  `discrete_latents_node`: the posteriors of the discrete latents a program
  sums out, at given parameters, and exact draws from them. A whole-event
  hidden Markov observation (`y ~ LogDensity(normal_hmm_logdensity, …)` and
  the other RK hidden Markov laws, observed or conditioned) gives its state
  path's posterior; a plain `MixtureModel` response gives each observation's
  component probabilities. The graph computes the posteriors; drawing happens
  in plain Julia at the query boundary. Other summed-out latents are refused,
  naming them. Requires ReactiveKernelsDistributionKernels 0.1.4.

## 0.1.100

- Adaptive `tune_smc(...; grid_start=:independent)` starts each grid pilot at
  its own copy of `init` and runs up to `options.nthreads` pilots concurrently.
  Seeds and completed schedules are independent of worker count; evaluators
  and sampler state are privately owned. The reference pilot remains serial.
  The default `:sequential` strategy retains its preceding-knot warm starts.
- Independent tuning checkpoints retain every active/completed knot and resume
  with a different worker count. Callbacks and atomic checkpoint writes are
  serialized, stops are cooperative, and workers join before return or error.
- `resume_smc(...; nthreads=n)` overrides the saved production worker cap.
  Omission retains it. Numerical clouds, evidence and RNG streams are preserved;
  worker-count history and reduction diagnostics may differ across counts.

## 0.1.99

- Submodel tuple and named-tuple returns preserve whole vector fields,
  including unread returns and fields whose labels match caller bindings.
  A returned field shared between a bare likelihood argument and arithmetic
  keeps its value in either response order. This restores the documented
  Julia return-value semantics without changing the local-first meaning of
  `call.local` or explicit return-property reads with `getproperty`.

## 0.1.98

- SMC checkpoint and carried-coordinate identities normalize caller-owned
  sampling expressions just as built programs do. Helpers resolved in a fresh
  generated model module no longer make adaptive tuning, production or carried
  checkpoints depend on that transient module when deserialized. The sampler
  state and RNG restoration are unchanged. Existing checkpoints still require
  their original Julia/package versions; this does not migrate older files
  that already contain missing generated-module references.

## 0.1.97

- `L ~ LKJCholesky(K, eta)` accepts positive integer dimensions from bound
  scalar data and data-only expressions such as `length(channels)`, including
  reusable submodel arguments. Rebinding the same definition fixes the packed
  coordinate count at `K*(K-1)÷2`, including the constant factor at `K=1`, with
  the existing normalized prior, Jacobian and native Reverse path.

## 0.1.96

- `prepare_query_ad` accepts a vector of authored `FactorSelection`s from one
  catalogue, validates its bound program once, and returns queries in order.
  With `coordinates=:support`, fixed coordinate maps and selected plate rows
  use compact storage. Existing single-selection binding checks remain.
- Per-event `factor_support` borrows a supplied exemplar for read-only use;
  calls without one share a catalogue-owned default. Selection support reuses
  the event footprint kernels. Ownership inventory no longer copies the full
  packed point for every event. Requires ReactiveKernels 0.1.84.

## 0.1.95

- Require ReactiveKernels 0.1.83 for precise cell-query footprints through
  visible scalar generator sums, including GMRF readers with data-only index
  helpers. The authored model and ordinary native Reverse remain unchanged.

## 0.1.94

- A built observation graph can be rebound between empty and nonempty data
  with unchanged parameter layout and data types. Empty observations retain
  their plates and contribute zero likelihood while priors, Jacobians and
  ordinary reverse-mode gradients remain active. This includes heterogeneous
  mixtures, ranged observations and arrays observed inside plate cells.

## 0.1.93

- Export `rkppl_documentation(model_or_plan; path=nothing)` and immutable
  `RKPPLDocumentation` records. Literal Julia docstrings on declarations,
  reusable definitions and component uses retain raw Markdown, authored paths,
  definition provenance and source locations outside the numerical graph.
  Lowered plans instantiate nested and repeated component documentation once
  per authored scope, including per-cell components. Binding, pins and
  unannotated replacements preserve it; annotated replacements update it.
- Documentation queries copy the record vector without resolving components,
  evaluating data or rendering Markdown. Generated kernel source remains the
  actual numerical program; authored documentation is available separately.

## 0.1.92

- Native `MixtureModel` observations compose heterogeneous full-real component
  graphs, including Normal/Cauchy and caller-owned `sampling_distribution_graph`
  mappings with independent argument counts. Components retain their ordinary
  value computations inside the existing weighted log-sum-exp lowering.
  Requires ReactiveKernels 0.1.80 for shared component work inside support guards.

## 0.1.91

- Adaptive `tune_smc` accepts nested Treebars progress, an observational stop
  callback, and atomic latest checkpoints through `checkpoint_dir`, `resume`
  and `overwrite`. Cooperative interruption returns `SMCTuningPartial`, never
  a usable schedule. Resumption restores WarmupHMC's active sampler and both
  random streams while retaining completed reference/grid pilots; target,
  binding/frame, endpoint scores, configuration and versions are checked.
  In-memory partials can also be serialized and passed as `resume=partial`.
  Boundary history and obsolete checkpoint retention are bounded; the active
  sampler payload still contains its retained draws. Stops occur at sampler
  initialization/window boundaries or between pilots, not at hard deadlines.

## 0.1.90

- Native `MixtureModel` also accepts computed shared probability vectors
  through `Ref`, including `Ref([1 - w, w])` for a derived logistic scalar,
  named vectors, and general-K expressions. These values retain their
  authored priors and whole-vector input axes. Existing literal, simplex
  and bounded sampled-complement validation remains. Computed data-only
  vectors are validated at binding; general live vectors are checked for
  finite, nonnegative, normalized probabilities before logs.
- Regression coverage checks normalized density, ordinary Enzyme Reverse,
  pointwise likelihood, full printed-source replay, zero probabilities,
  changed shared data, support, type stability and bounded emitted size.

## 0.1.89

- Export `parameter_metadata(built/layout)` to inspect stored constrained
  parameter ranks and shapes, ragged cell shapes, authored name paths and
  packed coordinate counts without evaluating or preparing the model.

## 0.1.88

- Each bound plan reuses demanded data-only results across binding, layout,
  building and query preparation. Whole-value preprocessing used to run again
  for parameter sizes and each prepared query. New bindings have independent
  stores, unused expressions remain lazy, and `frozen_values` can read an
  existing result. Results live with the binding; bound inputs and results
  remain read-only. Requires ReactiveKernels 0.1.79.

## 0.1.87

- Native `MixtureModel` responses accept an expression-valued probability
  vector per observation, such as `vcat.(1 .- w, w)` for a logistic predictor
  `w`. Inline expressions and named values read the same graph, with the
  authored priors, coordinates and component laws. Each probability vector
  must have one entry per component, be finite and nonnegative, and sum to
  one. Zero-probability components retain finite gradients when logistic
  probabilities saturate. Shared probabilities continue to use `Ref(weights)`,
  with an axis independent of the observations even for scalar component locations.

## 0.1.86

- Host transforms synchronize their lazy bijector caches. Concurrent
  `constrain` calls can share a completed, read-only layout, including on first
  use. Caller-owned geometry and bound functions must also support concurrent
  calls. Draw restoration shapes and selective graph queries are unchanged.

## 0.1.85

- A data-only definition that computes a sparse array stays sparse when bound
  (`L = sparse(F)`). It used to be converted to a dense array, which lost the
  structure a cell reads through: a `SparseMatrixCSC` left factor reads its right
  operand only at the columns its rows store (RK 0.1.77). A dense value keeps
  being bound as before.

## 0.1.84

- `prepare_cell_factors`: a sum whose summands read another sum is no longer a
  reduction. With `dose = sum(a[events[i]] .* exp.(e[events[i]]))` and
  `y[i] .~ Normal.(0.01 * dose .* exp.(eta[obs[i]]), sigma)`, only `dose` is one;
  the density total stays in the outer factor, which reads `dose` from its sum
  vector as a number and computes the total at its own rows. Such a cell used to
  be refused under `locality = :error` (`0.01dose has no row form, and its type is
  not known to be a number`). When that type was known, each term of the density
  total recomputed `dose` and read all of its source, every cell's coordinates,
  with no refusal. Requires RK 0.1.76.
- **Breaking:** `cell_reductions(f)` of such a cell lists one sum fewer, so the sum
  vector passed to the outer factor is shorter and the total has no summand query.
  Follow `cell_reductions(f)`; sums that read no other sum are unchanged.

## 0.1.83

- Strict cell queries accept a response location whose sum has a summand of
  unknown shape, and a declared `LKJCholesky` factor read at rows. `mu = .+(r, f)`
  with `f` a submodel's result is computed at the cell's rows, as is the factor
  in `b = L * z`, instead of being refused as `PartitionLocalityError` (or
  computed whole per cell under `locality = :warn`). Values and derivatives are
  unchanged. A value of neither one entry nor one per row keeps its
  `DimensionMismatch`, and a reader of the whole factor (`sum(L)`) still keeps
  it whole. Requires ReactiveKernels 0.1.74.

## 0.1.82

- Strict cell queries and cell factors read one element of a computed matrix at
  the cell's row, through ReactiveKernels 0.1.73: a producer plate's
  `signal[p] = exp(a[p]) .* paths[p] .+ b[p, 2]` with `b = z * F` reads only row
  `p` of `z`. Its footprint is that row's coordinates and the coordinates of `F`.
- `prepare_cell_factors(...; partitioned)` computes an array-valued producer
  plate's cell at the selected row, so a term's local footprint is that
  trajectory's coordinates. 0.1.79 refused such a cell, and from 0.1.80 it
  prepared with the producer's input read whole in every term.
- **Breaking:** under `locality = :error`, a matrix with no row form read as
  `M[p, 2]` is now refused by name, as `v[p]` of such a value already was
  (ReactiveKernels 0.1.73 says what to change).
- Requires ReactiveKernels 0.1.73.

## 0.1.81

- Every object of a model whose caller-owned law takes an argument with a
  resolved binding (a property read `cells[i].geometry`, an array literal
  `[1.0, 0.4]`) deep-copies, at model level and in an `@plate` cell: the layout,
  the plan, the built program, `density_factors`, `prepare_cell_query` and
  `prepare_cell_factors`. `deepcopy` failed with `deepcopy of Modules not
  supported`, because the generated program rebuilt such a binding as
  `Core.GlobalRef(<module>, :name)`, holding the module as a value. It now reads
  the module through its own binding, so `kernel_expr` and `code_expr` print
  `Core.GlobalRef(Base.Base, :vect)` where they printed
  `Core.GlobalRef(Base, :vect)`. The printed source still replays, and such a
  law's value and gradient are unchanged. A joint cell latent's printed source
  whose law takes such an argument now replays too; it held
  `$(QuoteNode(:(Base.vect)))`, which does not parse back into that source.
- `RKPPLModel`, a binding of one (`model(; x)`) and `RKPPLSubmodel` deep-copy too;
  the copy shares the module the source resolves in.

## 0.1.80

- Strict cell factors now know which values are numbers, as `prepare_cell_query`
  already did: `prepare_cell_factor_query`, `prepare_cell_factor_ad`, compact
  cell derivatives and local footprints prepare from the packed point (`u0`, or
  zeros). A centred pool's `sum(z)` and a readout's scalar arguments no longer
  refuse. Query calls with other argument types cache a specialization, so a
  recording vector is still passed through without copying.
- **Breaking:** without a shared prefix, direct calls to a `CellFactorQuery`'s
  `q.kernel` and its full footprint kernel need the exact prepared types
  (`Vector{Float64}`, `Int` positions, a `Vector{Float64}` of sums). Call `q(...)`
  instead, or `partition_footprint_kernel(q; shared = false)`.
- A value now known to be a number has no rows, so what it reads is read whole by
  each cell and appears in that cell's footprint, where it used to be refused.
  Values and derivatives are right; a caller screening cell width sees the cost.
- An outer factor with no reductions differentiates one active vector. Callers
  keep the `(sums, coordinates)` shape for directions and results. Forward over
  reverse now works on such a factor, and large cells no longer raise
  `EnzymeRuntimeActivityError` on the unused sum operand under reverse over forward.
- Requires ReactiveKernels 0.1.70.

## 0.1.79

- `prepare_partition` and `prepare_partition_sampler` accept a key as its labels,
  per observation: `by = (; y = labels)`, or `y => labels` pairs, with one label
  per cell. The labels need not be data of the model and no statement need read
  them, which is what a model bound through BRM needs: BRM binds only the columns
  a statement reads. They stay out of the program; the query owns a copy, and
  `built` and `plan` are unchanged. A parameter named in `partitioned` under such
  a key gives its levels' labels, `parameter => labels`.
- **Breaking:** a partition key whose length differs from its plate's cell count
  is refused at preparation (RK 0.1.69). A shorter key used to be accepted and
  left the cells past its end out of every partition, so the labels no longer
  summed to the likelihood. Requires RK 0.1.69.

## 0.1.78

- `prepare_partition` and `prepare_partition_sampler` accept the pairs their
  documentation promises for `by`: one `observation => column` pair or a
  collection of such pairs (a vector, a tuple, a generator), besides one column
  name, a named tuple and a dictionary. A vector or tuple of pairs used to be
  read by position and refused as giving no key column, and a single pair raised
  a `MethodError`. Any other `by`, such as a vector of names, raises a
  `ContractValidationError` that names the accepted spellings, as does a `by`
  that gives no key for a named observation; an observation given two different
  columns raises one naming both. Requires ReactiveKernels 0.1.68.

## 0.1.77

- **Breaking:** the learning filter's window boundary keeps correlations. At each
  rollover the members' weighted covariance is summarized by up to
  `max_reflections` leading correlation directions (new
  `initialize_filter_smc` keyword, default 16), fitted in the members'
  marginally standardized frame with `WarmupHMC.fit_gaussian_moments`; the
  remaining directions share the remaining standardized variance equally. The
  next window's prior and ensemble draws use this diagonal-plus-low-rank
  Gaussian instead of the marginal moments. A diagonal boundary treated the
  marginal widths of correlated parameters (a hierarchical intercept and its
  group effects) as independent information, so every window contracted the
  directions the data do not inform, compounding to about 1 % of the exact
  posterior width after twelve windows. `max_reflections=0` restores the
  diagonal boundary and walk.
- Replenishment random walks use the same correlated covariance of the weighted
  members (`2.38^2/d` times it), so moves stay inside the narrow parameter
  combinations the data pin down instead of being rejected there. At most the
  distinct-position ESS minus 2 directions are kept; with none the walk stays
  diagonal.
- `carry_smc(completed; basis=:correlation)` carries the same standardized
  correlation summary (diagonal-plus-low-rank reference, `max_reflections`
  directions). Unlike `basis=:fit`, which learns covariance directions in native
  coordinates and spends them on the widest coordinates, it keeps correlations
  among parameters on very different scales; use it for a learning-filter
  calibration. `fit_diagnostics` reports `directions` and
  `effective_sample_size`.
- History entries add `boundary_directions` and `proposal_directions`;
  `proposal_scale` is the walk's per-coordinate standard deviation.
  Parameter-learning checkpoints use schema 3 and record `max_reflections`.

## 0.1.76

- A joint cell latent's cell reads its packed block through a view of the
  packed vector, so an observation that selects entries of `field[i]` reads
  only those coordinates and a strict cell query's footprint is their
  positions (an empty selection reads none). A transform that couples the
  block, or computes it whole, reads the cell's own block. Joint priors stay
  one factor per index; shape checks, values and ordinary Reverse gradients
  are unchanged, and a cell's work no longer grows with its block's length.
- Strict cell factors (`prepare_cell_factors(...; locality = :error)`) now
  accept such observations: a factor term reads only its row's coordinate,
  with the joint shape check still applied to the whole value. Per-index
  weights and indices may come as data columns or as one named tuple of row
  vectors per index (`r = rows[i]; mu[i] = r.weight1 .* field[i][r.index1]`).
  Requires ReactiveKernels 0.1.67.

## 0.1.75

- Strict cell queries, compact cell derivatives and cell factors compute
  per-position helpers at the cell's rows, including enumerated
  comprehensions and loops that push one row per trajectory. The outer factor
  and the cell query now agree on such helpers. Require ReactiveKernels 0.1.66.

## 0.1.74

- Prepared queries of a model whose caller-owned law takes an authored
  argument with a resolved binding (a property read `holder.inner`, an array
  literal `[1.0]`) can be deep-copied, for example once per chain, and the
  copy evaluates as the original. This needs ReactiveKernels 0.1.65, now the
  compat floor. `model_view(built; bound)` displays such a model's generated
  source instead of failing with `deepcopy of Modules not supported`.

## 0.1.73

- **Breaking:** learning-filter replenishment now resamples the current weighted
  parameter/filter pairs, then moves them with particle-Metropolis random walks
  scaled by `2.38/sqrt(d)` times the members' weighted spread, accepted by the
  window prior ratio times the window likelihood-estimate ratio. It no longer
  discards learned positions to draw a fresh window-prior population, and the
  tuned NUTS kernel now drives only explicit recovery (its `moves` still sets
  proposals per member). Replenishment triggers on the ESS over distinct
  parameter positions, so resampled copies sharing the weight no longer hide a
  collapse. Full spatial collapse raises `SMCDegeneracyError` after mutation;
  invalid Gaussian rollover scales report coordinates and the preserved input
  state. Failed steps consume neither their observation nor the input RNG.
- `tune_filter_smc(state; ...)` independently tunes the current window reference;
  `rejuvenate_smc(state; tuning, moves)` attempts fixed-budget recovery without
  resampling, consuming data or changing weights/evidence. Failed attempts remain
  transactional; retry a failed observation only after recovery succeeds.
- Bounded learning histories distinguish assimilation and recovery, and report
  distinct members, distinct-position ESS, actual movement, weighted coordinate
  spread, the random-walk scale and kernel budgets separately from acceptance
  and member ESS. Parameter-learning checkpoints
  use schema 2 and require matching versions. The marginal-Gaussian/independent
  state boundary approximation is unchanged; diversity does not certify mixing.

## 0.1.72

- `factor_support` of a vector simplex (`s ~ Dirichlet(alpha)`) or ordered
  vector (`c ~ Ordered(D, n)`) prior or Jacobian now names only the entry's
  own packed block plus any sampled hyperparents; the ordering Jacobian names
  all but the first coordinate. Earlier versions returned every packed
  coordinate, because the transform read its block inside a larger
  expression. Values, gradients and ownership are unchanged.

## 0.1.71

- Map resolved TDist, Gumbel, Weibull, InverseGamma, InverseGaussian,
  Rayleigh, Chi, Chisq, FDist and BetaPrime constructors to owned distribution
  graphs. Preserve their arities, defaults and parameterizations, including
  BetaPrime's one-argument equal-shape constructor. Caller-authored restriction
  and normalization remain distinct; custom laws retain the existing fallback.
- Use the same inverse-Gaussian object for built-in responses and constructor
  graphs, including evidence tails and posterior-predictive laws. Require
  DistributionKernels 0.1.3.

## 0.1.70

- Add `prepare_smc_window(...; coordinates=:auto)` for changing authored
  coordinate sets. Compact targets combine the old active marginal, fresh
  owned prior events and new observations, retaining native derivatives.
- Add `smc_window_coordinates` and `smc_recover` for compact particle order
  and lazy correlated recovery. Selective `carry_smc` integrates the inactive
  conditional into one bounded-rank joint Gaussian with loss diagnostics.
  Compact covariance scales also serve as normalized importance references.
- Default `coordinates=:all` retains its strict frame contract. Selective
  windows reject partly fresh atomic events, ownerless densities whose
  structural support reaches fresh coordinates, and unsupported observation
  locality. See `prepare_smc_window` for the supported boundaries. Requires
  RK 0.1.61.

## 0.1.69

- Expose strict local factors for ordinary array sums such as
  `sum(z[rows[k]] + w[rows[k]])`, including transparent forwarding helpers,
  with or without shared-prefix caching. Each term retains both gathered
  operands and the original addition's shape checks. Requires RK 0.1.60.


## 0.1.68

- **Breaking:** SMC now raises `SMCDegeneracyError` instead of returning or
  advancing an exactly collapsed positive-dimensional cloud, even at temperature
  1. The exception preserves the input state and rejected-stage diagnostics.
  Catch it explicitly when recovery is wanted; a single constant coordinate,
  unchanged move or surviving ancestor is not a failure criterion.
- `rejuvenate_smc(state; tuning, moves)` runs a fixed number of independently
  tuned mutation transitions at the current temperature, without resampling or
  changing weights or evidence. The new schedule and RNG continuation survive
  checkpoints. Bounded stage histories distinguish `kind=:temper` and
  `kind=:rejuvenate`; failed attempts never advance the input state. Recovery
  restores an opportunity to explore, not a guarantee of posterior accuracy.

## 0.1.67

- Evaluate selected density events whose cell vectors were folded into bound
  constants. Flat prior events retain their authored coordinate ownership and
  empty read support, including dense and compact native derivatives and
  selections mixed with active factors.

## 0.1.66

- Compose authored Distributions Normal, LogNormal, Gamma, Exponential,
  Cauchy, Laplace, Logistic and DirichletMultinomial constructors into owned
  arithmetic graphs. Resolve constructor identities and defaults, preserving
  Gamma's scale parameterization. Shared normalization and bound-data terms
  can be reused across observations; stored distribution objects and custom
  families retain the numerical callback and caller-owned graph extension.
- Require DistributionKernels 0.1.2 and RK 0.1.59 for these graphs and their
  composed lazy support guards.

## 0.1.65

- Add `with_cell_batch(owner, u) do batch` for value-only fixed-point sweeps
  over cells, summands and outer factors. The callback owns a copied point,
  refreshes shared values once, and rejects expired, mismatched or invalidated
  batches without requiring an AD backend.
- Add `partition_footprint_kernel(q; shared=false)` for structural footprints
  restricted to declared local coordinates, including queries with no shared
  prefix. Value and local-footprint queries also accept compatible active
  `cell_pullback!` contexts. Full footprints and mixed derivatives remain
  available through their existing APIs. Requires RK 0.1.58.

## 0.1.64

- Caller-owned sampling laws may return a density `KernelSpec` from
  `sampling_distribution_graph`, alongside an expression constructing an RK
  object with `.logpdf(value)`. Density graphs compose for whole parameters,
  joint plate-cell latents and observations, independently of
  `sampling_geometry`. Static reconstruction preserves printed source replay
  for local specs and parametric constructors; complete explicit keyword
  boundaries compose in declaration order. Omitted defaults and splats keep
  the ordinary numerical RHS path. Requires RK 0.1.57 for object endpoint
  arguments computed inside a plate cell.

## 0.1.63

- Preserve vector-event broadcasts and grouped input axes in finite-state
  filters. Broadcast kernel-backed `LogDensity` laws and nested truncated
  laws retain their observation semantics, including singleton records.
- Infer current slices and finite carries from source-recorded vector helpers
  using declared input ports, including grouped recurrences and current-clock
  gathers. Drop unused group diagnostics and historical input columns.
  Whole-vector event laws keep their full helper computation. Requires RK
  0.1.56; see `prepare_filter` for supported helper shapes and record examples.

## 0.1.62

- Add `density_factors`, `select_factors`, `factor_coordinates` and
  `factor_support` for authored
  prior and coordinate-Jacobian events. `prepare_query` and `prepare_query_ad`
  accept factor selections; `coordinates` prepares compact derivatives over
  a read-only packed base. Joint laws and coupled transforms remain atomic,
  and structural supports retain hyperparameter dependencies. Owned coordinates
  are available separately from those transitive read supports. Requires
  RK 0.1.55 for independent selected cells of shared upstream plates.

## 0.1.61

- Add `partitioned` to compact cell AD and cell factor preparation, caching
  shared-only whole-array producers while retaining strict local derivatives
  over the partitioned coordinates. Factor preparation also accepts `u0`.
- Add `prepare_cell_pullback`, `cell_pullback!`, `prepare_cell_accumulator`
  and `accumulate_cell!`. Accumulate weighted local gradient, HVP and third
  contributions into shared cotangents, then apply the prefix pullback once
  per pass for exact mixed population derivatives with linear storage.
  Local derivative verbs accept the active pass in place of their base
  vector to avoid per-cell shared-coordinate scans.
  Require RK 0.1.54 for additive native Enzyme differentiation.

## 0.1.60

- Compute interval-censored likelihoods and truncated-prior normalizers
  with shared log-space subtraction. Censored observations use the same
  distribution log tails. Normal intervals in either far tail retain finite
  log densities and ordinary native Reverse gradients; LogNormal and the
  other closed-form log-tail families benefit from the same calculation.
- Preserve log-space tail accumulation for mixture evidence and stable
  Normal tails for probit ordinal observations. Interval endpoints and
  censoring/truncation semantics are unchanged.

## 0.1.59

- Strict cell queries and outer factors accept ordinary helper gathers such
  as `gather(z, indices) = [z[i] for i in indices]`, including wrappers and
  row-wise scalar operations. Values, packed footprints and native compact
  derivatives retain only the selected local coordinates. Requires RK 0.1.53;
  cross-row helper work still faces locality checks.

## 0.1.58

- Preserve ordinary reverse derivatives when mixture components have equal
  log densities, including all-zero initialization of complement-weight
  mixtures. Scalar and dotted `logaddexp` vocabulary calls use RK's existing
  stable primal, which retains the difference at finite ties. Values and
  mixture weights are unchanged.

## 0.1.57

- Add `prepare_smc(make_problem, u0; backend, model_id, binding_id, frame_id)`
  for prepared LogDensityProblems densities with supplied gradients. The
  factory rebuilds independent problem workspaces for pilots, production runs,
  mutation workers, updates and resume. Reuse Gaussian-reference tempering,
  fixed tuning schedules and nonfinite diagnostics; checkpoints retain data
  and explicit identities without serializing the factory or solver state.

## 0.1.56

- Recognize calibrated arrays of any rank and `eachrow`/`eachcol` slice
  declarations in finite-state filters and static parameter selection,
  including scoped submodels. Their priors are neither evaluated nor scored
  again. Missing calibration reports the authored declaration instead of an
  internal `haskey(..., nothing)` error.

## 0.1.55

- Discover gathered sums in guarded NegativeBinomial2 cells, including
  weighted summands, cell-local vectors and nonlinear outer densities over
  multiple sums. Preserve local summand footprints and ordinary native Enzyme
  derivatives. Require RK 0.1.52 for typed identity traversal during factoring.

## 0.1.54

- Add `SMCOptions(nthreads=Threads.nthreads())` for concurrent fixed-kernel
  particle mutation. Workers own sampler/AD scratch and disjoint output
  columns. Serial weighting, resampling and child-seed draws preserve the
  existing one-worker random stream, including for uneven particle counts.
  Stage summaries record the mutation worker count; checkpoint continuation
  retains the requested count. Concurrent Enzyme execution requires its
  concurrent-GC repair, currently available on the dogfood line.

## 0.1.53

- Prepare cell queries with the canonical packed `Vector{Float64}` and `Int`
  position types, preserving strict locality through opaque scalar helpers,
  type-selected collectors and guarded captured-array reads. Uncached queries
  preserve local reads through other Float64 vector types, using cached
  specializations for each packed-vector and position type, including Cartesian
  indices. Require RK 0.1.51 for this lowering.
- **Breaking:** direct calls to a cell query's `q.kernel` require those exact
  argument types. Call `q(u, i)` for other vector and position types; the kernel
  remains available for footprint analysis.

## 0.1.52

- Require RK 0.1.49 for strict cell queries through a visible type-selected
  scalar collector and broadcast offset. Selected values and ordinary Reverse
  gradients keep constant allocation as the plate grows. Vector flattening
  and conditions that depend on runtime values retain their locality limits.

## 0.1.51

- Add optional `partitioned` and `u0` to `prepare_cell_query` and
  `prepare_partition`. A declared shared prefix caches whole group-level
  producers before strict residual lowering. Shared-coordinate changes,
  including in-place edits, refresh owned cache values; local changes reuse
  them. Partition queries retain the sampler's separability check.
- `partition_locality(q)` reports the executed residual. `q.kernel` retains
  the original packed-coordinate footprint, including prefix dependencies;
  call `q(u, index)` for cached evaluation. Undeclared queries retain their
  behavior. Cached queries copy non-dense position vectors at preparation's
  dense boundary and require separate instances for concurrent callers.
- Apply the shared split before strict sampler preparation and preserve full
  and local gradients through the prefix. Each query compares shared
  coordinates in O(shared dimension); refreshing adds the shared computation.
  Cache storage grows with group-level outputs, not row-capable observations.



## 0.1.48

- Add `carry_smc(completed; basis=:fit, max_reflections=16, maxiter=100)`.
  The public WarmupHMC 0.2.10 moment fitter learns bounded correlation
  directions from the weighted completed cloud, including selected static
  coordinates, and retains its owned data-only diagnostics. No old cloud or
  dense covariance is retained. Finite fitting budgets can lose correlations;
  convergence of fitted directions does not certify covariance accuracy.

- Add `carry_smc(completed; basis=portable_scale)` to fit weighted posterior
  moments in a supplied bounded-reflection basis. The learned orientation is
  retained, while proposal magnitudes are replaced by posterior moments; no
  dense covariance or retained cloud is introduced. Explicit `scale` keeps its
  existing copy-as-given meaning. Clarify that a tuning reference is a normalized
  proposal and need not have posterior covariance.
- Document read-only learning-state positions, weights, retained-window length
  and bounded replenishment/acceptance diagnostics for consumers.

- Add selected-static `carry_smc(completed; parameters=...)` and
  `smc_parameters(carried, u)`. Completed fits with latent histories can
  carry only selected parameter moments and portable native geometry;
  scan coordinates, unused bound data and unused definitions are discarded.
  The filter uses that constrained-parameter mapping by default.
- `prepare_filter_smc` accepts an explicit `calibration_model_id` when a
  consumer's verified batch and streaming identity schemes differ. Both
  identities remain checked and checkpointed, and the ordinary filter's
  boundary identity is preserved.

- Add `prepare_filter_smc`, `tune_filter_smc` and `initialize_filter_smc`
  for bounded-window parameter learning over authored finite-state filters.
  A shared carried Gaussian initializes the ensemble. Predictive scores
  reweight its members; low ESS triggers replenishment and fixed-kernel
  particle-Metropolis moves that rebuild the conditional states. Rejections
  keep the previous likelihood estimate and state cloud. Independent pilot
  kernels remain fixed throughout production.
- Window boundaries explicitly approximate the joint posterior by Gaussian
  marginal parameter moments and an independent pooled state distribution.
  This discards parameter correlations and parameter-state dependence, and
  is not exact full-history SMC². An ordinary state-only filter can supply
  the initial pooled boundary without counting its training likelihood twice.
  Records, diagnostics and data-only checkpoints have bounded retention;
  replay validates source, coordinate, calibration and mapping identities.

- Add `carry_smc`, `SMCCarriedReference` and `prepare_smc_window` for
  bounded-window static-parameter updates. The carried normalized Gaussian
  replaces the old posterior; only the new window's likelihood is evaluated.
  Original priors and coordinate Jacobians are not counted again. Summaries
  retain the coordinate/preprocessing identity and no old observations.
  Correlated portable scales, independent pilot tuning, bounded diagnostics
  and exact checkpoint continuation use the existing SMC engine. This is an
  explicit assumed-density approximation, not full-history posterior replay.

## 0.1.47

- Fit `tune_smc(...; pilot=:adaptive, reference=:pilot)` from retained pilot
  draw moments in the learned reflection basis, with
  `reference_inflation=2.0` multiplying fitted standard deviations. The
  reference no longer reuses the pilot's local mutation scale. Cross-covariances
  in that basis are discarded; inflation does not guarantee posterior coverage.
  Each grid pilot still exports its mutation scale and paired step size unchanged.
- Record the reference pilot's native-coordinate `draw_sd` and inflation in
  `schedule.pilot.reference_work`. Bounded stage summaries add `coordinate_sd`
  for the post-mutation cloud and `reference_sd` for the initial Gaussian
  reference (`nothing` on exact posterior-to-posterior updates), without keeping
  historical clouds or allocating a dense covariance.
- **Breaking:** learned-reference runs change numerically. Setting
  `reference_inflation=1` uses uninflated pilot moments, not the old mutation
  scale. Checkpoint replay requires matching package versions and code; rebuild
  schedules and checkpoints when upgrading.

## 0.1.43

- Require ReactiveKernels 0.1.47 for strict factor queries of ragged censored
  observations sharing array-valued predictors with another in-cell
  observation. Factors preserve empty and repeated rows, structural packed
  reads, and ordinary Reverse derivatives through both censored atoms and
  density terms.

## 0.1.42

- Add independent, pre-production pilot tuning with `tune_smc`, a data-only
  `SMCTuningSchedule` and `SMCOptions(tuning=...)`. The fixed kernel chosen for
  each production stage depends only on temperature and the prepared schedule.
  Schedules validate their exact bridge identities and normalized reference;
  cumulative updates require fresh tuning or explicit untuned options.
  `smc_reference` returns an owned reference for initial bridges. Checkpoints
  retain tuning without rerunning pilots. Bounded stage summaries record the
  selected kernel, evaluation count, mean acceptance and particle displacement.
- Support normalized correlated `SMCReference`s and fixed NUTS metrics from
  WarmupHMC's plain bounded-reflection scale data. `pilot=:adaptive` learns a
  portable active scale with its paired step size at each fixed temperature;
  optional `reference=:pilot` learns and freezes a normalized reference before
  the grid pilots and production. Explicit independent RNG/initial positions,
  bounded geometry/recording pools and data-only checkpoints preserve the
  separation from production adaptation. Requires WarmupHMC 0.2.9.

## 0.1.41

- Preserve row-local coordinate supports for retained conditional cell
  predictors such as `a > 0 ? z[group[i],1] : z[group[i],2]`, including named
  gathered columns and ragged index vectors. Footprints union both arms
  when bound indices prove their reads in range; otherwise the conservative
  whole-block support remains. Values, native Reverse and inactive-error
  semantics are unchanged. Requires ReactiveKernels 0.1.44.

## 0.1.40

- Fix ordinary cell queries for a named summand such as
  `terms = exp.(eta[r1[k]])` followed by `sum(terms)` and
  `sum(eta[r2[k]] .^ 2)`. Both gathers contribute their rows to the shared
  predictor window; earlier versions could omit the second gather's rows
  and throw `BoundsError`. Require ReactiveKernels 0.1.43 for this repair.

## 0.1.39

- Preserve strict cell and partition locality through nested data-only calls
  in sampled compositions. Binding exposes eager data subexpressions and
  follows visible kernels' metadata dependencies through named values, so
  their actual shapes reach downstream concatenations, gathers and designs.
  Helpers run once at their required stage; shared plate captures keep
  preparation staging and lazy expressions retain their evaluation scope.

## 0.1.38

- Require ReactiveKernels 0.1.42. A partition sampler with `partitioned`
  reuses shared-only intermediates across labels and local-coordinate
  changes, refreshing them when shared coordinate values change. Cached
  arrays own their storage, and failed refreshes remain invalid until retried
  successfully. Full gradients retain the shared prefix's pullback.
- Add `shared = false` to `partition_value_and_gradient!` and
  `partition_footprint` for local derivatives only, skipping that pullback.
  Compact destinations follow the local footprint; dense destinations keep
  the full packed length with shared entries zero. This requires the existing
  `partitioned` declaration; separability checks remain in force.
- Accept bare Symbol and Pair partition declarations consistently. Prepare
  matching kernels and AD operators for mixed concrete partition-label types.

## 0.1.37

- Report invalid SMC densities, gradients and density ratios with exported
  `SMCNonfiniteError`, retaining copied exact unconstrained positions, values,
  gradients, endpoint and bridge temperature. Error display is bounded and
  mutation failures propagate directly across the worker task. Initial fits,
  cumulative updates and checkpoint evaluation preserve fail-fast behavior
  and input state/RNG ownership. **Breaking:** callers catching `DomainError`
  for these numerical failures should catch `SMCNonfiniteError` instead.

## 0.1.36

- Add optional finite-state filtering through `prepare_filter`,
  `initialize_filter`, `filter_step`, `filter_stream`, `filter_checkpoint`
  and `resume_filter`. Transitions derive from authored scans, submodels and
  kernel providers. Fixed constrained parameter ensembles retain conditional
  state clouds; state-only warm-up avoids reweighting calibrated parameters.
  Authored parameter transitions support explicitly dynamic models.
- Add `filter_parameter_names` and `filter_parameters` to select fixed
  parameters from nested constrained draws without historical latent paths.
  Bound-plan preparation selects required fixed inputs without retaining
  training columns or freezing newly computed covariates. Frozen preprocessing,
  temporal design rows and fixed-vector products, zero-state models,
  selected fixed groups, predictive scores, bounded
  diagnostics, explicit RNG ownership and portable continuation are covered.
  Work and retained size remain bounded in elapsed time for fixed particles,
  group count and finite lag depth. Requires ReactiveKernels 0.1.41.

## 0.1.35

- Preserve natural scalar expressions in strict partition queries through
  ReactiveKernels 0.1.40. Scalar offsets beside a design product retain their
  broadcast shape instead of passing through an opaque row-normalization
  helper. Shared predictors may have a different row count from observations;
  ordinary indexed `exp` and subtraction need no model annotations.

## 0.1.34

- Add optional SequentialMonteCarlo/WarmupHMC integration: `prepare_smc`,
  `initialize_smc`, `smc`, `smc_step`, `update_smc`, `smc_checkpoint` and
  `resume_smc`. Adaptive bridges start from a scored normalized diagonal
  Gaussian reference or a previous posterior for cumulative data. Fixed NUTS
  moves preserve the target; priors and coordinate Jacobians occur once.
  Explicit RNG state, stage checkpoints, bounded diagnostics and ancestry
  use linear-size storage. This first implementation runs particles serially
  and replays complete data histories after parameter changes.

## 0.1.33

- Require ReactiveKernels 0.1.39 for local direct reads in sum-factored
  cells. An outer density combining independent sum inputs with scalar
  predictor reads keeps only those predictors' packed coordinates, including
  when several sums and direct reads are composed from an earlier plate.
  Factor preparation passes its locality policy to the recovered row reads.

## 0.1.32

- Require ReactiveKernels 0.1.38 for visible-kernel metadata dependencies.
  Data-only tuple components feeding completed-covariate gathers now bind
  once before shape analysis. Strict cell queries retain local parameter
  reads through the completed column, design product and gathered effect,
  matching the same model supplied with those arrays directly.

## 0.1.31

- Require ReactiveKernels 0.1.37 to identify visible kernel plate domains.
  Data-only definitions such as `ids = entry_axis(ends)` now bind once before
  shape analysis, so grouped kernel columns with computed domains retain
  strict cell locality through a design matrix and offset. Domain aliases
  and ragged groups are supported; other data-only captures keep their
  existing preparation-time staging.

## 0.1.30

- A partition's plan holds the bound data at the label's rows too (design
  blocks included), and the compact sampler reads a packed block's rows from
  its active vector at slots computed once per label from that label's slot
  map, not through the overlay's per-element slot load and branch; a
  partition reading a packed coordinate outside its footprint is refused by
  name at preparation. Requires ReactiveKernels 0.1.36.
- Grouped compact partitions on Julia 1.10 use ordinary Enzyme Reverse with
  dogfood `a6458e9c` (constant-field repairs after `1280e6ee`). On the BRM
  `4e53855` nested panel (42,768 rows, 12 regions), compact evaluation and
  gradient take 2.55 ms versus 3.47 ms dense and 8.84 ms for BRM's unit path;
  the whole sweep's per-unit share is 1.15 ms (compact 2.22×). These are
  interleaved minima over 15 rounds on a Linux fleet host, Julia 1.10.12, one Julia
  thread, libEnzyme `782c9d95`; values and gradients pass independent checks.
  The 1.5× target remains unmet. The earlier 2.04× measurement used runtime
  activity and is not comparable ordinary-Reverse acceptance evidence.


## 0.1.29

- Require ReactiveKernels 0.1.35 for graph-visible shape propagation.
  A grouped vector plate followed by an entry gather can feed
  `lx = log.(entries)`, `X = hcat(one, lx)` and `mu = X * beta .+ offset`
  in `prepare_cell_query(...; locality = :error)`. Each cell reads its
  owning group and the shared coefficients. Previously lost shape facts
  inserted a whole-vector normalization and strict preparation failed.

## 0.1.28

- Fix outer `prepare_cell_factor_ad` preparation for exactly one sum.
  Its active sum exemplar is always a vector, matching the documented
  `(sums, direct_active)` directions; singleton kernel output unwrapping
  previously produced a zero-dimensional array and rejected vector HVP
  and third-order directions before differentiation.

## 0.1.27

- `ParameterGeometry` accepts function-shaped `@kernel` endpoints in its
  existing `constrain`, `unconstrain` and `logjac` slots. Host transforms retain
  prepared callables; emitted transforms compose the authored graph at a full
  argument boundary, including explicitly supplied keywords. This exposes
  identity and row-local vector transforms to strict partitions while preserving
  actual coupled dependencies and the caller's joint prior. Scalar cells
  and joint cell latents use the same endpoints. Printed `kernel_expr` source
  reconstructs the geometry through `sampling_geometry`, including parametric
  law constructors. Ordinary callbacks,
  omitted defaults and splatted arguments retain their numerical call path.
  Requires ReactiveKernels 0.1.33.

## 0.1.26

- `prepare_cell_factor_query(f, :outer)` and
  `prepare_cell_factor_query(f, j)` return scalar `CellFactorQuery` objects
  for the outer density and one summand, before compact AD indices are
  known. Call `outer(u, sums, cell)` or `term(u, cell, term_position)`.
  Recording `AbstractVector{Float64}` points pass through without copying;
  the public `kernel` supports RK's structural footprint API for discovering
  each factor's packed-coordinate selection, including retained branches.
  This completes the value/support preparation path for the sum-factored
  derivatives added in 0.1.25.

## 0.1.25

- `prepare_cell_factors(built, plan, observation)`, `cell_reductions` and
  `reduction_rows` discover a cell's sums, including inline expressions,
  local names and earlier plate outputs. `prepare_cell_factor_ad` prepares
  any RK derivative operator for the outer density (`:outer`, active over
  the sum vector and selected direct packed coordinates) or one summand
  (a reduction index, active over selected packed coordinates). Calls use
  the ordinary RK derivative verbs and compact coordinate selections.
  Empty reductions make no summand calls; no-sum cells have an ordinary
  outer density. The pieces support Hessian and third-order chain rules for
  sparse Laplace without a dense block over every coordinate a sum reads.
  Requires ReactiveKernels 0.1.32.

## 0.1.24

- Document and test the corrected upstream `DirichletMultinomial` dependency
  used by the optional Distributions adapter. The repository acceptance setup
  pins Distributions commit `83cec5e3a8a35167d54f19da9dc5afb54f59273e`, whose
  `logpdf` rejects invalid counts and mismatched totals before evaluating the
  density. Native Enzyme gradients on valid observations are unchanged.
  Other environments must select that dependency revision explicitly;
  upgrading RKPPL alone does not repair Distributions 0.25.132. The adapter
  continues to delegate directly to the distribution's public `logpdf`.


## 0.1.23

- `prepare_partition` and `prepare_partition_sampler` (dense and compact)
  prepare the partition with a plan port: each label's plan (ReactiveKernels
  `partition_plan`) is computed once at preparation (`PartitionQuery.plans`,
  `PartitionSampler.plans`) and passed to every evaluation and gradient, so a
  call recomputes no row bookkeeping. On registered Enzyme (0.13.216) the
  gradient of a planned partition needs runtime activity
  (`AutoEnzyme(; mode = Enzyme.set_runtime_activity(Enzyme.Reverse))`): the
  plan's row vectors meet the active vector in the body's views, which
  Enzyme's static activity analysis refuses (Enzyme snag
  `plan-const-int-r-4671f4a7`). Requires ReactiveKernels 0.1.28.
## 0.1.22

- `prepare_compact_cell_ad(prepare_operator, built, plan, observations, base0,
  indices0, backend, exemplars...; on_error, locality)` and `CompactCellAD`:
  a ReactiveKernels derivative operator (`prepare_ad_hvp`, `prepare_ad_third`,
  `prepare_ad`, `prepare_ad_pullback`, `prepare_ad_pushforward`) over one cell's
  log density, active over a compact selection of packed coordinates, as
  `prepare_compact_cell_sampler` is for the gradient. The ReactiveKernels
  verbs take it with `base, active, indices, cell` last:
  `ad_gradient_and_hvp(q, directions, base, active, indices, cell)` gives the
  cell's `m × m` Hessian block over its `m` selected coordinates from one
  call with the `m` unit directions, and
  `ad_gradient_hvp_and_third(q, (v,), base, active, indices, cell)` the
  third-order contraction `∇(vᵀ H v)` over the selection. Each call costs one
  cell, not the model. Static (default-activity) Enzyme needs Enzyme
  `dogfood` from `21a909f7`; registered Enzyme 0.13.216 raises
  `EnzymeRuntimeActivityError` at the compact overlay's read (Enzyme snag
  `static-reverse-s-f9483e9c`).

## 0.1.21

- `prepare_partition(built, plan, observations; by, locality = :error)`,
  `PartitionQuery`, `partition_labels`, `prepare_partition_sampler(built, plan,
  observations, u0; by, backend, locality)`, `PartitionSampler` and
  `partition_value_and_gradient!(s, g, u, label)`: one partition of the named
  observations (all cells whose key equals a label, such as one subject's)
  as one compiled pass, with its value and dense gradient. `by` names a
  supplied data column with one entry per cell of each observation's plate
  (one name, or `observation => column` pairs). Requires ReactiveKernels
  0.1.24.
- `prepare_partition_sampler(…; compact = true, partitioned = ())`: with
  `compact` (the default) the gradient is over each partition's footprint,
  the packed coordinates it reads, computed at preparation for every label
  (`ReactiveKernels.partition_footprint(s, label)` lists them; `g` has the
  footprint's length), the active coordinates overlaying a read-only packed
  base as in `prepare_compact_cell_sampler` (native Enzyme Reverse needs
  `Enzyme.set_runtime_activity`); `compact = false` gives a dense gradient
  over the whole packed vector, nonzero only on the footprint (atlas-17, one
  unit: compact 2.6 ms, dense 3.1 ms). `partitioned` names the parameters whose
  rows belong to one partition each, bare when indexed by the key column
  (`z[levels(subject)]`) or as `parameter => labels`; a partition that reads
  another label's rows of them is refused at preparation with a
  `ReactiveKernels.PartitionSeparabilityError`. The sampler prepares the
  footprint kernel once (`ReactiveKernels.partition_footprint_kernel`).
- An LKJ factor's unconstrained block is read as a statement of its own
  (`_ppl_lkj_raw_<name>`), as every other block is: read inside the `tanh.`
  expression, a cell or partition counted the whole packed vector as read, so
  a model with correlated group effects had every coordinate in every
  partition's footprint.
- `prepare_cell_query`, `prepare_cell_sampler` and
  `prepare_compact_cell_sampler` take `locality = :error | :warn | :ignore`
  (`nothing`, the default, reads ReactiveKernels' `cell_locality`
  preference): with `:error` a query is refused with a
  `ReactiveKernels.PartitionLocalityError` naming each model value the cell
  reads at its rows but would compute whole, and the statement that computes
  it.

## 0.1.20

- A constructed endpoint (`object(; …).endpoint(x)`) accepts any method-bearing
  kernel object, including one a downstream front end builds on ReactiveKernels'
  object skeleton. Requires ReactiveKernels 0.1.20.

## 0.1.19

- A categorical's level labels no longer reach the generated program as a
  literal array. The level codes of a gather over a `levels(g)` axis, a
  factor contrast and a level plate's values read the axis's labels as a
  data-only graph value (`_ppl_levels(g)`, `_ppl_unique(g)` or
  `_ppl_values(g)`, indexed by the axis's selection), which preparation
  folds under `bound=`, and `_declared_codes` matches labels through a
  dictionary instead of a nested loop. The labels are still the program's:
  a build's recorded program carries them as quoted data, so `prepare_query`
  refuses a binding with other labels as before (`rkppl-use` §14). On a
  downstream application program, whose two region columns hold 43,796 rows over
  10,950 labels each, the two level-code statements compiled for 60 s and
  45 s of the bound-data prefix's first call and matched for 1.2 s of its
  warm run. A `jax_source` module computes the labels in `prepare_data`
  (`_rk_levels`: the sorted distinct values of a plain column).

## 0.1.18

- A cell query (`prepare_cell_query`, compact cell samplers) computes an
  affine predictor with an offset at the cell's rows: RKPPL declares the
  predictor's coefficient vector `::AbstractVector{Float64}`, as its other
  coordinate views are declared. For `mu = a .+ b .* x .+ z[g]` with
  `y .~ Normal.(mu, s)`, one cell allocates 592 B at 100 and at 100,000 rows;
  0.1.17 computed `mu` whole in every cell (1,424 B and 800,576 B).
- With ReactiveKernels 0.1.16, a cell also computes at its rows a covariate
  completed from drawn entries (`observed .+ mask .* vcat(free, grouped)[lookup]`,
  as BRM completes `mi()` covariates) and read through a gather, a location
  RKPPL reads through a typed alias, and a location gathered from a sum of a
  predictor at two row indices. Requires ReactiveKernels 0.1.16.

## 0.1.17

- **Breaking:** ReactiveKernelsPPL has no Reactant path, following
  ReactiveKernels 0.1.15. Generated kernels read packed blocks through
  `Base.view` (they called `ReactiveKernels._tensorized_view`) and carry no
  `within_compile` branches. The fields of a `SamplerQuery` can no longer be
  compiled with Reactant; call the query natively. Requires ReactiveKernels
  0.1.15.

## 0.1.16

- A query preparation (`prepare_query`, `prepare_sampler`, `prepare_query_ad`,
  `prepare_cell_query`, `prepare_cell_sampler`,
  `prepare_compact_cell_sampler`, `prepare_predictive`, `jax_source`) checks
  that its binding generates the build's program once per binding and build,
  and a cell query reads its observation's plate from the program the build
  recorded. On 0.1.15 and earlier every preparation generated the whole
  program again for the check, and a cell query generated it a second time,
  however small its query: on a 223,941-coordinate BRM program (1,984
  statements) each cell query and each compact cell sampler took about 50 s,
  against 0.02 s and 0.10 s now once the cell has compiled. The first
  preparation of a binding still generates the program once. A binding of
  another program is refused on every preparation, as before.

## 0.1.15

- A `@plate` cell that computes an array per index (`b[i, 1:1] = …`) looks a
  label index up on a `levels(…)` axis also when the index is a definition
  computed from data (`g = glab[pos]`, then `z[g[i], :]` over
  `z[levels(g), 1:1]`), as it does for a data column. This includes an index
  passed to a submodel, such as BRM's stratified group effects over a
  grouping computed from data. On 0.1.14 and earlier the cell indexed the
  array with the label itself: a string label raised `ArgumentError: invalid
  index`, and an integer label read the entry at that position, a
  `BoundsError` past the axis and the wrong level otherwise, right only where
  every label equals its position (labels `1:G`). The data-column spelling is
  unchanged.

## 0.1.14

- A compact cell sampler (`prepare_compact_cell_sampler`) reads a selected
  packed coordinate in constant time, through a map from packed position to
  selection slot that the sampler keeps. It was a binary search over the
  selection on every read. The selection is checked once when it changes,
  where every call checked it, so a run of `cell_value_and_gradient!` calls
  over one selection pays one comparison each. Values and gradients are
  unchanged. On BRM's regional panel at 34,626 packed coordinates with a
  2,892-coordinate selection, a 27-row cell's gradient takes ~38 µs instead
  of ~78 µs, a one-row cell's ~2.9 µs instead of ~4.1 µs, and one subject's
  2,795 cell gradients ~14 ms instead of ~21 ms. The sampler holds one
  `Int32` per packed coordinate.

## 0.1.13

- A proven scalar location stays a scalar beside a design matrix, a `@scan`
  or a latent `@plate` too, as it already did in a plan with one ordinary
  observation axis: the observation plate broadcasts it, with no row vector
  and no fused row product (`dot`) of it per evaluation. Densities and
  gradients are unchanged. A plan with a packed `mi(…)` response keeps the
  rows, since it gathers every plate input by job.

## 0.1.12

- A `@plate` output holding one number per index (`c[i] = sum(lam)`) lowers
  as a location, a scale or a composition operand also when its cell reads a
  composed predictor (`f = 0.4 .* mu[main] .+ u[m]`, then
  `lam = exp.(f[rows[i]])`). On 0.1.11 and earlier lowering refused it with
  "predictor c applies `_ppl_plate_column` inside a composition".

## 0.1.11

- Probit and cloglog cumulative-ordinal interior levels are accurate when
  both their cutpoints lie far above `eta`: the mass comes from the
  complementary tails. On 0.1.10 and earlier the log-CDFs rounded it away. A
  probit level between 7 and 8 was off by `6.7e-6`, and a cloglog level
  between 5 and 6 gave `-Inf` where the log mass is `-148.4`. Values,
  gradients and pointwise values below the upper tail are unchanged.

## 0.1.10

- A `@plate` cell may destructure, as Julia does: `(u, v) = f(x[i])` binds
  each element, with `f` run once per cell, whether it reads parameters or
  only data. An extra element is dropped, and a missing one raises
  `BoundsError` at evaluation. On 0.1.9 and earlier lowering refused it with
  `selected plate assignments bind a local or an indexed scalar column`.

## 0.1.9

- A sampling right-hand side whose head is a parametric constructor,
  `T[i] ~ Law{LogNormal}(loc, s)` or `b ~ Law{LogNormal}(…)`, lowers as
  Julia's constructor call, in a joint `@plate` cell latent and at model
  level: its `sampling_geometry` receives the constructor `Law{LogNormal}`.
  On 0.1.8 and earlier lowering refused it with `external RHS … needs a
  module-visible constructor`. The constructor's base and type parameters
  resolve in the model module; one that names no binding there, or a model
  value, is refused, naming it.

## 0.1.8

- A design rebound from a binding without a dotted-cell response that held
  one array per index there (`bind_data(fit, (; t = tnew))`, `y` absent)
  observes one array per index, also when its cells read only computed
  values. `build_kernel(design)` then builds the fit's program, and a query
  of it on the fit binding equals the fit's own build. On 0.1.7 and earlier
  that build observed one value per index, and the fit binding was refused
  as a different program.

## 0.1.7

- A dotted `@plate` cell observing one array per index (`y[i] .~ D.(…)`)
  binds when its loop iterates another array's indices
  (`@plate for i in eachindex(total)`) and some cells are empty, so that the
  response holds fewer entries in all than there are cells. On 0.1.6 and
  earlier binding refused it with `response slice … indexes outside`: the
  loop range was checked against the flattened entries, not the cells.
  Binding now validates every entry the cells observe. Before, it read only
  as many flattened entries as there are cells, so an invalid entry past them
  (a negative Poisson count in the last cell) was not refused.

## 0.1.6

- An index written as integer arithmetic of literals is the position it
  evaluates to, as in Julia: `cs[4 + 1]` reads `cs[5]`, `Z[2 * 1, 1]` reads
  `Z[2, 1]`, and `z[end - (1 + 1)]` reads `z[end - 2]`. A submodel position
  `cs[S + 1]` called with a literal `S` reads that position too. On 0.1.5
  and earlier `lower_rkppl` refused these with `ContractValidationError`.

## 0.1.5

- A value computed with `cexpexp.` (the inverse cloglog link) evaluates where
  a distribution argument reads it: a Gamma mean `Gamma.(k, cexpexp.(eta) ./ k)`,
  an ordinal discrimination `Ordinal.(…, cexpexp.(eta))` and a transformed
  mean. On 0.1.4 and earlier lowering and `build_kernel` succeeded, and the
  first evaluation raised `UndefVarError: _ppl_cexpexp not defined`. Requires
  ReactiveKernels 0.1.9.

## 0.1.4

- A location summand computed from `ifelse.` over scalars is a scalar, as one
  computed from `logistic` is: `x[rows] .+ b .* s` with
  `s = ifelse.(a .> 0, a, b)`, or the same `ifelse.` inline. On 0.1.3 and
  earlier `bind_data` failed with `ContractValidationError:
  [_rkppl_leaf_1_off] term references missing column _rkppl_leaf_1`.
  Requires ReactiveKernels 0.1.8.

## 0.1.3

- A location summand computed from a `logistic` value is a scalar, as one
  computed from `exp` is: `p .+ e .* logistic.(a)` and `p .+ e .* s` with
  `s = logistic.(a)` beside a product definition `e = logistic.(b) .* exp.(a)`,
  `x[rows] .+ b .* logistic.(a)`, `x .+ 2 .* logistic(a)`, `x .+ e`, and a
  data-only `m = logistic(mean(x))` read as `x .+ b .* m`. On 0.1.2 and
  earlier `bind_data` failed with `ContractValidationError:
  [_rkppl_leaf_1_off] term references missing column _rkppl_leaf_1`.
  Requires ReactiveKernels 0.1.7.

## 0.1.2

- `logistic` is a scalar value function, as `exp` is. Undotted over a scalar,
  `logistic(x)` is the inverse logit, the same function `logistic.` broadcasts
  (`exp(-log1pexp(-x))`, with finite derivatives at any argument): in a
  definition (`p = logistic(logit_p)`, `e = logistic(z) .* exp.(r)`), a prior
  argument, a distribution argument (`Binomial.(n, logistic(a))`), a
  data-only definition, a plate cell, and a `@scan` seed or step.
  `admitted_functions()` lists it. Before, lowering refused it as a value
  (``calls `logistic`, which only lowers in `.~` responses, not as a value``),
  and a `@scan` body read it as the logistic distribution kernel
  (``kernel object :location_scale has 0 unbound kernel port(s)``).
- A count response's rate or mean is any value, inline as its named
  definition: `Poisson.(logistic(a) .* x)`, `Poisson.(.*(0.25, logistic(a),
  exp.(b .* x) .* p))`, `Poisson.(e[g])`, `NegativeBinomial2.(exp.(d) .* (u .+
  v), phi)`, a dotted function that is not a link (`Poisson.(abs.(eta) .+
  0.1)`), and a mixture component's rate. This covers `Poisson`,
  `NegativeBinomial2`, `NegativeBinomial`, `HurdlePoisson`,
  `ZeroInflatedPoisson`, `InverseGaussian`, `Exponential`, `BetaBinomial2` and
  `ZeroInflatedBinomial`. Before, those slots took only a name or a dotted
  inverse link (``broadcast the link (`exp.(eta)` …)``), while
  `rate = logistic(a) .* x; Poisson.(rate)` lowered.
- **Breaking:** an undotted inverse link over a vector in a link slot
  (`Bernoulli.(exp(eta))`, `Binomial.(n, normcdf(eta))`) fails at lowering with
  the dotted spelling, as Julia's `MethodError` and the same call in a
  definition do. A Bernoulli or Binomial probability read it as the dotted
  link; write `exp.(eta)`. Over a scalar it is the dotted link's value
  (`Poisson.(exp(a))`).

## 0.1.1

- A `@plate` output whose cells are vectors is one vector per cell at model
  scope, as the Julia loop leaves it: `sum(cells)` adds the cells
  elementwise, `cells[g]` is cell `g`'s vector and `cells[k]` (a data index
  vector) the cells `k`, and a value computed from them is a location like
  any other vector (`obs .~ Normal.(sum(cells), s)`,
  `obs .~ Normal.(sum(cells[k]) .+ cells[3], s)`). Before, a location reading
  `cells[1]` or `sum(cells)` failed `bind_data` with `term references missing
  column _rkppl_leaf_1`, and `sum(cells)` over cells that read one array per
  index raised `MethodError` from `zero(Vector{Float64})`. Native values and
  ordinary Enzyme Reverse gradients.
- A cell that builds an array literal from per-index values
  (`cells[i] = [b * a1[i], b * a2[i]]`, `[x[i]; y[i]]`, a comprehension) runs
  once per index, as a retained RK plate cell. It was evaluated over whole
  columns, which built one array per literal entry (`[b .* a1, b .* a2]`), so
  `cells[k]` was checked against each cell's length instead of the cells.
- Requires ReactiveKernels 0.1.2.
