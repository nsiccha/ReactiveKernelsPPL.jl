# Dirichlet process mixture without truncation

The [stick-breaking example](dirichlet-process-mixture.md) bounds the number of clusters by `K` and checks that the bound does not bind. This page writes the Dirichlet process mixture with no bound. The cluster labels are a random partition of the observations with the law `ChineseRestaurantProcess`, and there are as many cluster means as the partition has clusters. With the partition observed, the model is an ordinary model of its continuous parameters. With it unobserved, the particle samplers `partition_smc` and `partition_gibbs` sample the partition together with them. The data are the stick-breaking page's 60 observations, so the two pages' results can be compared.

## Data

The data are 60 draws from three normal clusters with unit noise. The generating labels are kept only to compare with the result.

```@example crp
using ReactiveKernelsPPL, Distributions, Random, AlgebraOfVega
using DocsFits: fit_figure
using Statistics: mean
using Main.Tutorials

rng = Xoshiro(2026)
centers = [-3.0, 0.5, 4.0]
shares = [0.4, 0.25, 0.35]
labels = rand(rng, Categorical(shares), 60)
y = centers[labels] .+ randn(rng, 60)
(; observations=length(y), clusters_used=length(unique(labels)))
```

## Model

```@example crp
dpmm = @rkppl begin
    alpha ~ Gamma(1, 1)
    z ~ ChineseRestaurantProcess(alpha, length(y))
    mu[1:nclusters(z)] .~ Normal(0, s0)
    y .~ Normal.(mu[z], s)
end
nothing # hide
```

`ChineseRestaurantProcess(alpha, n)` is the law of a partition of `n` observations. Observation `i` joins an existing cluster with probability proportional to the cluster's size and opens a new one with probability proportional to `alpha`. Its value is a vector of labels in order of first appearance: `z[1] == 1`, and each later label is an existing one or the next. `nclusters(z)` is the number of clusters, and it sizes the means. The concentration `alpha` has the stick-breaking page's prior, and the prior scale `s0` and the noise `s` are inputs of the binding.

## A given partition

Observed, the partition is data: `mu[z]` gathers by the labels, and `nclusters(z)` is a size that the data decide. The generating labels, renumbered in order of first appearance, give a model of `alpha` and three means. Its density includes the prior probability of the partition given `alpha` (the Ewens formula), so a fit at a given partition also learns the concentration. Binding another partition reuses the build, as other runtime sizes do.

```@example crp
first_appearance(labels) = (seen = Dict{Int,Int}(); [get!(seen, l, length(seen) + 1) for l in labels])
given = dpmm(; s0=5.0, s=1.0) | (; y, z=first_appearance(labels))
coordinate_names(build_kernel(given).layout)
```

Unobserved, the partition is refused when the model is lowered. The arrays it sizes have no fixed length, so the model has no fixed coordinates for a sampler of a fixed-dimension density such as NUTS.

```@example crp
try
    dpmm(; s0=5.0, s=1.0) | (; y)
catch err
    print(sprint(showerror, err))
end
```

## Sequential Monte Carlo

`partition_smc` adds the observations one at a time. Each particle holds a partition of the observations seen so far and a value of `alpha`. Observation `p` joins a cluster or opens one, drawn from its exact conditional given the particle, and the particle's weight grows by the predictive density of that observation. Normal means observed with a known scale are integrated out exactly, so a particle keeps each cluster's count and sum instead of its mean. After each resampling, NUTS moves `alpha` given each particle's partition, with gradients from the `backend` passed in (here Enzyme's reverse mode).

```@example crp
using SequentialMonteCarlo, WarmupHMC, LogDensityProblems, Enzyme, DifferentiationInterface

backend = AutoEnzyme(; mode=Enzyme.Reverse)
binding = dpmm(; s0=5.0, s=1.0)
smc = partition_smc(Xoshiro(1), binding, (; y); particles=1000, backend)
(; log_evidence=smc.logevidence, smallest_relative_ess=minimum(smc.ess),
    resamplings=count(smc.resampled))
```

The result holds each particle's labels, its parameter values and its normalized weight. The means are drawn from their exact conditional at the particle's partition, so each particle has one mean per occupied cluster. Weighted sums over the particles estimate posterior expectations, and `logevidence` estimates the log marginal likelihood of the observations. The relative effective sample size, recorded after each observation, is the particles' effective number divided by their count. The particles are resampled when it falls below one half, and the NUTS moves follow each resampling.

```@example crp
smc_occupied = nclusters.(smc.partitions)
smc_alpha = sum(smc.weights .* [p.alpha for p in smc.parameters])
(; mean_clusters=sum(smc.weights .* smc_occupied), mean_alpha=smc_alpha)
```

## Particle Gibbs

`partition_gibbs` is a Markov chain over the partition and the continuous parameters. Each sweep draws a new partition by conditional SMC with 16 particles, keeping the current partition as the reference, and then moves `alpha` by NUTS given the new partition. The step size adapts during the warm-up sweeps and stays fixed after them.

```@example crp
gibbs = partition_gibbs(Xoshiro(2), binding, (; y); sweeps=1000, warmup=200,
    particles=16, backend)
gibbs_occupied = nclusters.(gibbs.partitions)
(; mean_alpha=mean(p.alpha for p in gibbs.parameters), acceptance=gibbs.acceptance)
```

## Clusters

The figure compares the two samplers' posterior distributions of the number of occupied clusters. In both, four to eight clusters hold about three quarters of the probability. As on the stick-breaking page, the Dirichlet process mixture opens small clusters for observations in the tails of the larger ones, and its number of occupied clusters does not settle on the generating three. The two estimates differ by their Monte Carlo errors: 1000 particles that resampled only a few times, and 1000 correlated sweeps.

```@example crp
shown = 1:max(maximum(smc_occupied), maximum(gibbs_occupied))
smc_probability = [sum(smc.weights[smc_occupied .== k]) for k in shown]
gibbs_probability = [mean(gibbs_occupied .== k) for k in shown]
rows = (; clusters=[shown; shown], probability=[smc_probability; gibbs_probability],
    sampler=repeat(["Sequential Monte Carlo", "Particle Gibbs"]; inner=length(shown)))
plot = data(rows) *
    mapping(:clusters => nonnumeric => "Occupied clusters",
        :probability => "Posterior probability"; color=:sampler => "Sampler", dodge=:sampler) *
    visual(BarPlot) *
    config(width=440, height=300)
fit_figure(plot;
    caption="Posterior distribution of the number of occupied clusters among the 60 observations, from sequential Monte Carlo and from Particle Gibbs, with no bound on the number of clusters.")
```

Whether two observations share a cluster does not depend on how the clusters are labeled. The first pair below comes from one generating cluster, the second from two clusters four units apart.

```@example crp
first_a, first_b = findall(==(1), labels)[1:2]
other = findfirst(==(3), labels)
together_smc(i, j) = sum(smc.weights[[z[i] == z[j] for z in smc.partitions]])
together_gibbs(i, j) = mean(z[i] == z[j] for z in gibbs.partitions)
(; same_generating_cluster=(smc=together_smc(first_a, first_b), gibbs=together_gibbs(first_a, first_b)),
    different_clusters=(smc=together_smc(first_a, other), gibbs=together_gibbs(first_a, other)))
```

## Other cluster laws

The means here are integrated out because a Normal mean observed with a Normal of known scale is conjugate. The samplers also integrate out Normal–inverse-gamma (cluster means and variances), Beta–Bernoulli, Beta–Binomial, Gamma–Poisson and Dirichlet–Categorical (simplex rows or columns with a `@plate` Categorical observation). Any other cluster law, for example `y .~ Laplace.(mu[z], s)` or an independent scale per cluster, is carried by the particles: a new cluster's parameters are one of `candidates` draws from the base law, and NUTS moves them with the shared parameters. The [PPL reference](ppl-api.md) documents both samplers' keywords and results.

An observation's law may also read the partition itself. Data with one entry per possible cluster, as in `y .~ Normal.(mu[z], sd[z])`, is read at the label that an observation is weighed for, and the scale of a Normal mean may read the number of clusters, as in `Normal.(mu[z], s * nclusters(z))`. A law that combines the clusters or other labels, such as `Normal.(mu[z] .- sum(mu), s)`, has no weight per observation, because a later label changes the density of the earlier observations. Both samplers refuse it and name the alternative, `proposal=:joint`. That draws complete partitions from their prior and weighs each by all observations together. The observations do not guide these draws, so it suits small data sets, and the effective sample size of `partition_smc` shows whether there were enough particles.

## Checks

The build fails unless the weights form a distribution, every partition labels all observations in order of first appearance with one mean per cluster, and the two samplers' cluster-count distributions agree to within 0.1.

```@example crp
first_appearance_order(z) = z[1] == 1 && all(i -> z[i] <= maximum(z[1:(i - 1)]) + 1, 2:length(z))
@assert sum(smc.weights) ≈ 1
@assert all(z -> length(z) == length(y) && first_appearance_order(z), smc.partitions)
@assert all(z -> length(z) == length(y) && first_appearance_order(z), gibbs.partitions)
@assert all(((p, z),) -> length(p.mu) == nclusters(z), zip(smc.parameters, smc.partitions))
@assert maximum(abs, smc_probability .- gibbs_probability) < 0.1
Tutorials.receipt("dirichlet-process-partition"; checks=(
    log_evidence=smc.logevidence,
    largest_difference=maximum(abs, smc_probability .- gibbs_probability),
    smc_mean_alpha=smc_alpha, gibbs_mean_alpha=mean(p.alpha for p in gibbs.parameters),
))
```

```@raw html
<details><summary>Reproduce</summary>
```

The seeds appear above. Run these shell commands from the repository root.

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Download the <a href="./receipts/dirichlet-process-partition.toml" download>execution receipt</a>.

```@raw html
</details>
```
