# Probabilistic graphs

ReactiveKernelsPPL adds probabilistic models and coordinate transforms to the graph compiler.

## Declaration and binding

Declare or define each model variable before using it.

```@example ppl
using ReactiveKernelsPPL

model = @rkppl begin
    a ~ Normal(prior_location, prior_scale)
    b ~ Normal(prior_location, prior_scale)
    sigma ~ Exponential(noise_scale)
    mu = a .+ b .* x
    # Each entry of y gets one location. All entries share sigma.
    y .~ Normal.(mu, sigma)
end

x = [-1.0, 0.0, 1.0]
y = [-0.8, 1.1, 2.9]
bound = model(; x, prior_location=0.0, prior_scale=2.0, noise_scale=1.0) | (; y)
built = build_kernel(bound)
u = unconstrain(built.layout, (; a=1.0, b=2.0, sigma=0.3))
density = prepare_query(built, bound, :sampler)
density(u)
```

The left side shapes `.~` even inside plates. Repeat observations explicitly
with `y = fill(value, length(x))`.

Supply named values or packed vectors. Reuse or edit the graph with
`prepare_sampler(built, bound, u; backend)`.

```@example ppl
using DifferentiationInterface: AutoEnzyme
import Enzyme, LogDensityProblems

backend = AutoEnzyme(; mode = Enzyme.Reverse)
initial = (; a = 1.0, b = 2.0, sigma = 0.3)
target = prepare_sampler(bound, initial; backend)
value, gradient = LogDensityProblems.logdensity_and_gradient(target, u)
@assert value ≈ density(u) # hide
@assert length(gradient) == length(u) && all(isfinite, gradient) # hide
(; value, gradient)
```

Prepare and call queries and samplers directly.

```@example ppl
function evaluate_points(built, bound, points)
    q = prepare_query(built, bound, :sampler)
    return map(q, points)
end
evaluate_points(built, bound, [u, zero(u)])
```

Define helpers first. See [runtime definitions](ppl-api.md) for `Base.invokelatest`.

Bind inputs with `model(; inputs...)` and observations with `| (; y)`.
Sites reaching no observation are [generated quantities](generated-quantities.md).
Pinning a variable by keyword removes its declaration and density.
Supported responses share one program across `missing` patterns.

```@example ppl
builds = KernelBuildCache()
reopened = build_kernel(bound; cache=builds)
coordinate_names(reopened.layout)
```

To share the cached construction, bind a number that changes between builds as
data: `f(loc)`, not `f(45.9)`.

In a `merge` edit, declare new inputs before reading them. To replace
`b ~ Normal(0, s)`, write `merge(model, quote z ~ Normal(0, 1); b = s * z end)`.
This inserts `z` before the replacement for `b`. A declaration with no
earlier use goes at the end of its scope, also within submodels and plate
cells.

See [stratified vector laws](stratified-laws.md) for per-group laws and non-centred overlays.
For MAP and MLE, see [point estimates](point-estimates.md).

## Fitting by chain

Fit the same regression to 60 simulated observations.

```@example ppl
using Random, WarmupHMC, Distributions
import Enzyme

xfit = repeat(x, 20)
yfit = 1 .+ 2 .* xfit .+ 0.3 .* randn(Xoshiro(7), length(xfit))
plan = model(; x=xfit, prior_location=0.0, prior_scale=2.0, noise_scale=1.0) | (; y=yfit)
f = ReactiveKernelsPPL.fit(Xoshiro(1), plan; chains=4, n_draws=1000)
draws = restore_draws(f, (:sigma, :mu))
replicas = predictive_draws(f, Xoshiro(2))

for (r, d, p) in zip(f.results, draws, replicas)
    @assert r.chain_index == d.chain_index == p.chain_index # hide
    @assert length(d.values.sigma) == r.n_samples # hide
    @assert size(d.values.mu) == size(p.values.y) == (length(xfit), r.n_samples) # hide
    @show r.chain_index r.n_samples r.n_divergent_samples
end
```

Each retained chain pairs positive `d.values.sigma[j]` and location
`d.values.mu[:,j]` with simulated `p.values.y[:,j]`. A definition returning
a custom struct `T` (such as `entry = Reading(mu)`) yields an independent
`Vector{T}` under `d.values.entry`, alone or beside numeric draws, including
nested arrays. Check `f.completion` for omitted slots when lowering
`min_completed`; keep bound data unchanged.

`predictive_draws` and `prepare_predictive` simulate an observed recurrence as
a new series, entry by entry. Each entry is drawn given the simulated entries
before it, not given the observed ones:

```@example ppl
ar = @rkppl begin
    phi ~ Uniform(-1, 1)
    @scan begin
        z[1] ~ Normal(0, 1)
        for t in 2:length(z)
            z[t] ~ Normal(phi * z[t - 1], 1)
        end
    end
end
ar_plan = ar() | (; z = [0.2, 0.5, -0.3, 0.1])
simulate = prepare_predictive(build_kernel(ar_plan), ar_plan)
simulate([0.4], Xoshiro(3)).z
```

## Editing density factors

`merge` edits definitions and their factors independently, leaving the original
unchanged. The quoted `@remove_factor` directive retains the definition.
Scoped targets such as `f.total` and submodel variants are supported.

```@example ppl
field = @rkppl begin
    x[1:n] .~ Normal.(0, scale)
    total = sum(x)
    total ~ Normal(0, sum_scale)
end
broader = merge(field, :(total ~ Normal(0, 2 * sum_scale)))
changed_total = merge(field, :(total = 2 * sum(x)))
without_sum_factor = merge(field, :(@remove_factor total))
without_sum_factor(; n=3, scale=1.0, sum_scale=0.1)
```

## Coordinates

The layout orders parameters for packing and unpacking.

```@example ppl
parameters = constrain(built.layout, u)
(; names=coordinate_names(built.layout), parameters)
```

The sampler target includes the prior, likelihood and support-transform log Jacobian. A likelihood query excludes the other terms; a pointwise query keeps observation contributions under their response names.

```@example ppl
likelihood = prepare_query(built, bound, :likelihood)
pointwise = prepare_query(built, bound, :pointwise)
contributions = pointwise(u).y
@assert sum(contributions) ≈ likelihood(u)
(; contributions, sum=sum(contributions), likelihood=likelihood(u))
```

See [integer parameters](integer-parameters.md) for conditional queries,
exact marginalization and joint posterior recovery.

## Observation parameters

`:observations` reads named numeric distribution parameters from the model
graph, preserving shared scalars and observation order:

```@example ppl
outcomes = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    @plate for i in eachindex(x)
        event[i] ~ BernoulliLogit(a + b * x[i])
        time[i] ~ Exponential(exp(a + b * x[i]))
    end
end
observed = outcomes(; x) | (; event = Bool[0, 1, 1], time = [0.5, 1.0, 2.0])
outcome_kernel = build_kernel(observed)
coordinates = unconstrain(outcome_kernel.layout, (; a = 0.2, b = 0.4))
parameters = prepare_query(outcome_kernel, observed, :observations)
parameters(coordinates)
```

Use `prepare_query_ad` for derivatives or `ReactiveKernels.js_source` for
JavaScript. [`WORKFLOW_WANTS`](@ref) lists the fields and coverage.

## Inspection

Displaying a model prints its program as written, with docstrings; `model_text`
returns the text.

```@example ppl
print(ReactiveKernelsPPL.model_text(outcomes))
```

The model view shows the bound model's generated program and graph.

```@example ppl
using Main.Tutorials
Tutorials.html(model_view(built; bound))
```

[`entry_data`](@ref) lists the data by the caller's names. [`bound_inputs`](@ref)
returns the graph's fixed inputs. `bound.columns` is internal.

```@example ppl
entry_data(bound; derived = false)
```

```@example ppl
# The inputs held under a name of RKPPL's own, each with the caller's name.
bound_value_inputs(bound)
```

`ReactiveKernels.prepare(built.spec; have, want)` accepts public per-cell columns
such as `Symbol("cells.idx")` and `Symbol("cells.z")` in `have`, cutting their
producers. Supply one value per authored iteration, in iterator order; values
may be ragged arrays. Other live parameters can keep the fitted unconstrained
point and its packing inputs.

## Integrating out a linear-Gaussian recurrence

A linear-Gaussian latent `@scan` observed through an affine Normal law integrates out exactly. `marginalize(model, :x)` keeps the source and lowers the recurrence and observation into a Kalman filter, removing `x` and its innovations from the sampler while scoring the exact marginal density.

```@example marginal
using ReactiveKernelsPPL, Random

model = @rkppl begin
    level ~ Normal(0, 2)
    sd ~ Exponential(1)
    length_scale ~ LogNormal(0, 1)
    noise ~ Exponential(0.5)
    @scan begin
        x[1] ~ Normal(0, 1)
        for t in 2:T
            e ~ Normal(0, 1)
            r = exp(-gap[t] / length_scale)
            x[t] = r * x[t - 1] + sqrt(1 - r * r) * e
        end
    end
    y .~ Normal.(level .+ sd .* x, noise)
end

gap = [1.0, 0.5, 2.0, 1.0, 0.7, 1.3]
y = [0.3, 0.5, -0.1, 0.0, 0.4, 0.2]
latent = build_kernel(model(; gap, T = length(y)) | (; y))
plan = marginalize(model(; gap, T = length(y)), :x) | (; y)
built = build_kernel(plan)
(; latent=coordinate_names(latent.layout), marginal=coordinate_names(built.layout))
```

Each step's coefficients may read parameters, data and the loop index, covering irregular gaps and resets where a new series begins. The pointwise query holds each observation's one-step-ahead predictive density. Forward filtering and backward sampling then draw the integrated-out trajectory, one per parameter draw:

```@example marginal
u = unconstrain(built.layout, (; level=0.2, sd=0.3, length_scale=1.5, noise=0.2))
latents = prepare_marginalized_latents(built, plan)
marginalized_latent_draws(latents, u, Xoshiro(1)).x
```

Named in the call, the filter exposes one-step-ahead predictive location, variance or scale and filtered state mean and variance as program values, queryable by name and emitted by `jax_source(built, plan; values = …)` without changing the density:

```@example marginal
named = marginalize(model(; gap, T = length(y)), :x;
    predictive = (location = :y_loc, scale = :y_sd),
    filtered = (mean = :x_mean, variance = :x_var)) | (; y)
built_named = build_kernel(named)
values_of = prepare_query(built_named, named, (:y_loc, :y_sd, :x_mean))
values_of(u)
```

At a `missing` entry of `y` the filter predicts, without an update or likelihood term. The draws condition on the present entries alone, and one program serves every pattern of missing entries:

```@example marginal
y_gaps = Union{Missing,Float64}[0.3, missing, -0.1, 0.0, missing, 0.2]
with_gaps = marginalize(model(; gap, T = length(y_gaps)), :x) | (; y = y_gaps)
built_gaps = build_kernel(with_gaps)
latents_gaps = prepare_marginalized_latents(built_gaps, with_gaps)
marginalized_latent_draws(latents_gaps, u, Xoshiro(1)).x
```

The observed vector may also be computed by the model if it does not read `x`. Censored rows enter the filter this way (data augmentation): each censored row's unknown value is a latent bounded by its own range (per-element bounds), and the measured rows join those values in time order. The scan's length is then supplied, and the measured rows are conditioned: their one-step-ahead predictive densities are the likelihood and `:pointwise.measured`, and the censored rows' densities are prior factors. Bound as inputs instead, the measured rows are not conditioned, and the whole density is a prior factor:

```@example marginal
censored = @rkppl begin
    level ~ Normal(0, 2)
    phi ~ Uniform(-1, 1)
    sigma ~ Exponential(1)
    noise ~ Exponential(0.5)
    @scan begin
        x[1] ~ Normal(0, sigma / sqrt(1 - phi^2))
        for t in 2:T
            x[t] ~ Normal(phi * x[t - 1], sigma)
        end
    end
    gap[1:K] .~ restricted.(Flat.(), 0, Inf)    # a row below its limit: limit - gap
    value = vcat(measured, limit .- gap)[order]
    value .~ Normal.(level .+ x, noise)
end
measured = [0.3, 0.5, 0.0, 0.4]
limit = [-0.2, -0.3]                            # rows 3 and 6 fell below these
order = invperm([1, 2, 4, 5, 3, 6])
augmented = marginalize(censored(; T = 6, K = 2, limit, order), :x) | (; measured)
built_censored = build_kernel(augmented)
censored_pointwise = prepare_query(built_censored, augmented, :pointwise)
v = zeros(built_censored.layout.total)
(; coordinates = coordinate_names(built_censored.layout), pointwise = censored_pointwise(v))
```

Rows may also observe the state at their steps, `x[step]` with `step` bound integer data, so a step has several rows or none (several sensors, irregular sampling). The filter runs over the steps and their rows in order; supply the scan's length:

```@example marginal
sensors = @rkppl begin
    phi ~ Uniform(-1, 1)
    sigma ~ Exponential(1)
    bias[1:S] .~ Normal.(0, 1)
    noise ~ Exponential(0.5)
    @scan begin
        x[1] ~ Normal(0, sigma / sqrt(1 - phi^2))
        for t in 2:T
            x[t] ~ Normal(phi * x[t - 1], sigma)
        end
    end
    y .~ Normal.(bias[sensor] .+ x[step], noise)
end
step = [1, 1, 2, 4, 4, 5]                       # step 3 has no row
sensor = [1, 2, 1, 1, 2, 2]
readings = [0.2, 0.4, -0.1, 0.3, 0.1, 0.0]
rows = marginalize(sensors(; T = 5, S = 2, step, sensor), :x) | (; y = readings)
built_rows = build_kernel(rows)
u = zeros(built_rows.layout.total)
(; coordinates=coordinate_names(built_rows.layout),
    x=marginalized_latent_draws(prepare_marginalized_latents(built_rows, rows), u, Xoshiro(1)).x)
```

A `@scan` carrying several arrays, or reading one at a lag above one, has a vector state: name every array it carries, and the filter carries them as one Gaussian state, as in a local linear trend:

```@example marginal
trend = @rkppl begin
    s_level ~ Exponential(1)
    s_slope ~ Exponential(0.5)
    noise ~ Exponential(1)
    @scan begin
        level[1] ~ Normal(0, 2)
        slope[1] ~ Normal(0, 1)
        for t in 2:T
            level[t] ~ Normal(level[t - 1] + slope[t - 1], s_level)
            slope[t] ~ Normal(slope[t - 1], s_slope)
        end
    end
    y .~ Normal.(level, noise)
end
series = [0.1, 0.4, 0.9, 1.1, 1.8, 2.2]
smooth = marginalize(trend(; T = length(series)), :level, :slope) | (; y = series)
built_trend = build_kernel(smooth)
u = zeros(built_trend.layout.total)
draws = marginalized_latent_draws(prepare_marginalized_latents(built_trend, smooth), u, Xoshiro(1))
(; coordinates=coordinate_names(built_trend.layout), draws.level, draws.slope)
```

`marginalize(model, :x)` also integrates an AR(p) seeded at `x[1]`, …, `x[p]`.
For `x` inside `z ~ sm(…)`, use `marginalize(model, Symbol("z.x"))` and read `draws.z.x`.

A `@plate` filters each group's observation vector separately and returns one trajectory per group:

```@example marginal
grouped = @rkppl begin
    phi ~ Uniform(-1, 1)
    sigma ~ Exponential(1)
    noise ~ Exponential(0.5)
    level[1:G] .~ Normal.(0, 2)
    @plate for g in eachindex(y)
        @scan begin
            x[1] ~ Normal(0, 1)
            for t in 2:length(y[g])
                x[t] ~ Normal(phi * x[t - 1], sigma)
            end
        end
        y[g] .~ Normal.(level[g] .+ x, noise)
    end
end
ys = [[0.3, 0.5, -0.1], [0.0, 0.4], [0.2, 0.1, 0.6, 0.3]]
cells = marginalize(grouped(; G = length(ys)), :x) | (; y = ys)
built_cells = build_kernel(cells)
u = zeros(built_cells.layout.total)
latents = prepare_marginalized_latents(built_cells, cells)
(; coordinates=coordinate_names(built_cells.layout),
    x=marginalized_latent_draws(latents, u, Xoshiro(1)).x)
```

For coupled arrays, `marginalize(model, :level, :slope; predictive = (location = :loc, scale = :pred_sd))` returns each group's predictive locations and scales in time order. Submodel paths work inside cells too.
Offsets, loadings and scales can gather a shared predictor as `mu[rows[g]]` or
`ix = rows[g]; mu[ix]`, one index per observation.

The filter requires Normal observations. Nested plates, missing entries or gathered state steps in a cell, and vector states observed through missing entries, a defined vector or gathered steps are currently unsupported.

## Adaptive partial centering

Pass named locations and log-scales to WarmupHMC's affine cells.
Import `adaptive_centering_problem` explicitly because BayesianRegressionModels
exports a different function with that name.

```@example adaptive_centering
using ReactiveKernelsPPL, WarmupHMC, LogDensityProblems, Enzyme
using ReactiveKernelsPPL: adaptive_centering_problem
using DifferentiationInterface: AutoEnzyme

model = @rkppl begin
    mu ~ Normal(0, mu_sd)
    sigma ~ Exponential(sigma_scale)
    z[1:N] .~ Normal.(0, 1)
    z_location = mu .+ offsets
    z_log_scale = log(sigma)
    total = z_location .+ exp(z_log_scale) .* z
    y .~ Normal.(total, se)
end
plan = model(; N = 4, offsets = [-0.2, 0.1, 0.3, -0.1],
    mu_sd = 2.0, sigma_scale = 1.0, se = 0.3) | (; y = [0.1, 0.2, 0.7, -0.2])
built = build_kernel(plan)
u0 = zeros(built.layout.total)
problem = prepare_sampler(built, plan, u0; backend = AutoEnzyme())
adaptive = adaptive_centering_problem(built, plan, problem, AutoEnzyme();
    cells = (z = (location = :z_location, log_scale = :z_log_scale),), u0)
@assert LogDensityProblems.logdensity(adaptive, u0) ==
    LogDensityProblems.logdensity(problem, u0)
(; dimension = LogDensityProblems.dimension(adaptive),
    logdensity = LogDensityProblems.logdensity(adaptive, u0))
```

Pass `adaptive` to WarmupHMC with nonlinear adaptation enabled. The selected
latent starts in its authored non-centered coordinates; the sampler can adapt
its centering and returns draws in the original model frame. A cell can set
`target = 1.0` for an authored centered coordinate and `source` for a
different initial sampler frame (0 non-centered, 1 centered).

Each location or log-scale is a `Real` constant shared by the block or a
symbol naming a scalar or latent-shaped array in the model graph. A
zero-centered block uses
`cells = (z = (location = 0.0, log_scale = :z_log_scale),)`,
with no declaration for the zero. Graph values and their derivatives
may depend on unselected latent parameters. The adapter selects identity, positive or bounded
coordinates without changing their priors; a real ICAR block, for example, keeps its density
and soft sum constraint.

Any latent or definition can be named. Append a missing one before binding,
without editing the model's text:
`merge(model, quote log_s = log(s); z_location = a_mean .+ effect end)`.
Definitions only cells read leave the sampler and `jax_source` without [`cells`](jax-centering.md) unchanged.

A cell's location and log-scale must not read its own latent. They may read
another selected cell's latent, as in a nested hierarchy where unit effects
`z_u` are centred about `unit_location = mu .+ tau_g .* z_g[group]` and the
group effects `z_g` about `mu`:
`cells = (z_g = (location = :mu, log_scale = :log_tau_g), z_u = (location = :unit_location, log_scale = :log_tau_u))`.
Such a read sees the other cell's model-frame values. The reads order the
cells into levels, which WarmupHMC maps in order, so re-centering a parent level
keeps the meaning of the coordinates centred on it. The adapter checks these
graph dependencies before sampling and refuses own reads and cycles. Nested
levels need WarmupHMC 0.3.0 or later.

A latent random walk or AR(1) series observed only in parts has no good
fixed frame: written in its innovations, the step size falls as the series
grows; written in its states, it mixes badly where nothing is observed.
Mark its `@scan` with `markov_chains(model, :w)` before binding. It
qualifies when linear-Gaussian in its previous state, as for `marginalize`,
centred or non-centred, at top level or in a `@plate` cell. RKPPL lowers it in its states, and `adaptive_centering_problem`
gives it one WarmupHMC `MarkovChain` (WarmupHMC 0.3.1 or later), which adapts
how far to centre each time step. `cells` may then be omitted, or given in the
same call when neither reads the other's latents. In a `@plate`
cell the recurrence is still one chain: every index's states in plate order,
restarting at each index, so no index's centring reads another's states.
`WarmupHMC.reparam_sources` lists one `(; phi, c)` per marked array, with one
entry per state; the `markov_chains` docstring gives the count.

With WarmupHMC 0.2.21 or later, RKPPL
prepares one joint endpoint kernel, sharing common graph work
across selected cells and their location/log-scale roles. It runs once per
vector and level on a map or inverse, and shares results across scoring
candidates. Within a level, cells follow packed coordinate order, not
keyword order. Identity
maps skip endpoint evaluation. Ordinary AD differentiates the joint graph;
arrays stay read-only, never concatenated into a new endpoint buffer.
For Enzyme differentiation through cached matrix endpoints, use the
`const_array_reshape` repair (dogfood `9c4df614` or later).

The [Eight-schools example](eight-schools.md) checks the complete density decomposition and its coordinate transformation.
