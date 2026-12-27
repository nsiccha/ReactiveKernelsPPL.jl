# Dirichlet process mixture

A Dirichlet process mixture lets the data decide how many clusters a mixture has. This page writes one with at most `K` clusters, the truncated stick-breaking form: `K` is an upper bound, not the number of clusters, and the fit below checks that the bound is not binding. Each observation's cluster label is summed out exactly, so the sampler sees a smooth density of the continuous parameters only, and the labels are recovered afterwards from their exact conditional distribution. The fit uses WarmupHMC's quorum completion sampler with Enzyme gradients.

## Data

The data are 60 draws from three normal clusters with unit noise. The generating labels are kept only to compare with the result; the model receives the observations alone.

```@example dpmm
using ReactiveKernelsPPL, Distributions, Random, AlgebraOfVega
using DocsFits: fit_figure
using Main.Tutorials

rng = Xoshiro(2026)
centers = [-3.0, 0.5, 4.0]
shares = [0.4, 0.25, 0.35]
labels = rand(rng, Categorical(shares), 60)
y = centers[labels] .+ randn(rng, 60)
(; observations=length(y), clusters_used=length(unique(labels)))
```

## Model

The stick-breaking construction draws `K - 1` proportions `v[k] ~ Beta(1, alpha)`. Cluster `k` takes the share `v[k]` of the stick that clusters `1, …, k - 1` left over, and the last cluster takes what remains, so the `K` weights sum to one. The remaining stick is a recurrence, which `@scan` writes as one loop over the clusters. The concentration `alpha` has its own prior: small values favor few clusters, large values many. Each cluster has a normal mean, and each observation a categorical label `z[i]` and a normal likelihood around its cluster's mean.

```@example dpmm
dpmm = @rkppl begin
    alpha ~ Gamma(1, 1)
    v[1:(K - 1)] .~ Beta(1, alpha)
    @scan begin
        rest[1] = 1.0
        for k in 2:K
            rest[k] = rest[k - 1] * (1 - v[k - 1])
        end
    end
    w = vcat(v, 1.0) .* rest
    mu[1:K] .~ Normal(0, s0)
    z[axes(y, 1)] .~ Categorical(w)
    y .~ Normal.(mu[z], s)
end

K = 50
bound = marginalize(dpmm(; K, s0=5.0, s=1.0), :z) | (; y)
built = build_kernel(bound)
coordinate_names(built.layout)
```

`marginalize(…, :z)` sums each label over the `K` clusters: the density holds, for every observation, the log-sum-exp over clusters of the log weight plus the log likelihood. The cost is linear in the number of observations and in `K`, and the generated program loops over both at run time, so changing `K` or the number of observations changes no code. The coordinates are `alpha`, the `K - 1` proportions and the `K` means; there is no coordinate per observation.

The bound `K`, the prior scale `s0` and the noise `s` are inputs of the binding, not part of the model source. A model with unknown noise, or with a scale per cluster, declares those as parameters in the same way.

## Fit

`prepare_sampler` returns a `LogDensityProblems` target with Enzyme reverse-mode gradients. `completion_warmup_mcmc` runs independent adaptive chains and admits only chains that pass its health checks (step size, divergences and posterior mass compared with the other chains). With `min_completed` equal to the number of chains, every chain must pass, and the draws are those of ordinary multi-chain sampling.

Each chain keeps 8,000 draws because it moves slowly between different numbers of occupied clusters. Successive draws are correlated, so the effective sample size can be much smaller than the 32,000 draws we keep.

```@example dpmm
using WarmupHMC, LogDensityProblems, Enzyme, DifferentiationInterface

target = prepare_sampler(built, bound, zeros(built.layout.total);
    backend=AutoEnzyme(; mode=Enzyme.Reverse))
chains = 4
fit = completion_warmup_mcmc([Xoshiro(seed) for seed in 1:chains], target; n_draws=8_000)
positions = reduce(hcat, (r.posterior_position for r in fit.results))
divergent = fit.completion.n_divergent_samples
(; admitted=length(fit.results), draws=size(positions, 2), divergent)
```

The cluster labels inside the mixture are exchangeable up to the stick-breaking order, so the means of individual clusters are not identified across draws: a chain may give the label 2 to the cluster near 4 in one region and the label 3 in another. Summaries below are therefore invariant to relabeling: the number of occupied clusters, the probability that two observations share a cluster, and the mass left in the last stick.

## Clusters

`prepare_discrete_latents` gives each label's exact conditional distribution at a parameter value, and `discrete_latent_draws` draws all labels from it with the supplied random number generator. Drawing the labels once per posterior draw of the continuous parameters gives draws from their joint posterior.

```@example dpmm
latents = prepare_discrete_latents(built, bound)
draw_rng = Xoshiro(7)
assignments = [discrete_latent_draws(latents, positions[:, j], draw_rng).parameters.z
    for j in axes(positions, 2)]
occupied = [length(unique(z)) for z in assignments]
counts = [count(==(k), occupied) for k in 1:K]
probability = counts ./ length(occupied)
(; mode=argmax(counts), probability_of_three=probability[3])
```

## Diagnostics

Cluster labels can change from one chain to another, so comparing the mean of cluster 2 across chains can be misleading. We check two quantities that keep their meaning across chains. The first is the log of the concentration `alpha`, stored in the first coordinate. The second is the number of occupied clusters. The array below has dimensions draws × chains × quantities.

For this example we aimed for R-hat at most 1.01 and at least 400 effective draws in the bulk of each distribution. With four sets of chain seeds, the first 500 draws per chain missed both targets each time. At 8,000 draws per chain all four fits met both targets.

```@example dpmm
using MCMCDiagnosticTools

draws = minimum(r -> size(r.posterior_position, 2), fit.results)
offsets = cumsum([0; [size(r.posterior_position, 2) for r in fit.results]])
invariant = [q == 1 ? fit.results[c].posterior_position[1, d] :
        occupied[offsets[c] + d] for d in 1:draws, c in 1:chains, q in 1:2]
(; max_rhat=maximum(rhat(invariant)), min_bulk_ess=minimum(ess(invariant; kind=:bulk)),
    min_tail_ess=minimum(ess(invariant; kind=:tail)), divergent,
    divergent_percent=100 * divergent / size(positions, 2))
```

The figure shows the posterior distribution of the number of occupied clusters. It spreads over four to eight clusters rather than concentrating at the three that generated the data. That is the posterior of the Dirichlet process mixture itself, not of the truncation or the sampler. Its prior keeps opening clusters as observations accumulate, and a small cluster holding one or two observations from the tails of the larger ones costs the likelihood little, so the number of occupied clusters does not settle on the generating number as the data grow (Miller and Harrison, 2013, *A simple example of Dirichlet process mixture inconsistency for the number of components*).

```@example dpmm
shown = 1:maximum(occupied)
plot = data((; clusters=collect(shown), probability=probability[shown])) *
    mapping(:clusters => "Occupied clusters", :probability => "Posterior probability") *
    visual(BarPlot; color="#2a78d6") *
    config(width=440, height=300)
fit_figure(plot;
    caption="Posterior distribution of the number of occupied clusters among the 60 observations, truncation K = 50.")
```

Whether two observations belong together is also label invariant, and better determined than the number of clusters: a split of a generating cluster into a large and a small part leaves most pairs of its observations together. The first pair below comes from one generating cluster, the second from two clusters four units apart.

```@example dpmm
same(i, j) = sum(z -> z[i] == z[j], assignments) / length(assignments)
first_a, first_b = findall(==(1), labels)[1:2]
other = findfirst(==(3), labels)
(; same_generating_cluster=same(first_a, first_b), different_clusters=same(first_a, other))
```

## Truncation

The truncated model is the Dirichlet process mixture only if the last stick carries almost no mass: its weight `w[K]` bounds the prior probability of every cluster beyond `K`. The weights are a named value of the model, so a query returns them at each draw.

```@example dpmm
weights = prepare_query(built, bound, (:w,))
last_weight = [weights(positions[:, j])[K] for j in axes(positions, 2)]
(; median=quantile(last_weight, 0.5), percentile_99=quantile(last_weight, 0.99),
    largest=maximum(last_weight), most_occupied=maximum(occupied))
```

A bound near the number of occupied clusters is not enough. The concentration's posterior has a long right tail, and draws there occupy many more clusters than a typical draw (`most_occupied`) and leave mass on the sticks beyond them. With `K = 15`, in a run like this one, such draws use every cluster and leave the last stick a weight of up to about a quarter. `K = 50` keeps the last weight below `1e-3` in at least 99% of the draws, which the checks below assert. The `largest` value comes from a single draw in that tail: it changes with the random numbers, and in some runs it is above `1e-3`. If the 99th percentile is not small, increase `K`: the fit costs time linear in `K`, and nothing else changes.

## Checks

The build fails unless every chain was admitted, the labels lie in range, the occupied-cluster probabilities form a distribution and the last stick's weight is below `1e-3` in at least 99% of the draws.

```@example dpmm
@assert length(fit.results) == chains
@assert all(z -> all(in(1:K), z), assignments)
@assert sum(probability) ≈ 1
@assert quantile(last_weight, 0.99) < 1e-3
Tutorials.receipt("dirichlet-process-mixture"; checks=(
    admitted=length(fit.results), divergent,
    mode=argmax(counts), percentile_99_last_weight=quantile(last_weight, 0.99),
    largest_last_weight=maximum(last_weight),
))
```

## Without a cap on the clusters

The truncation is a modeling approximation, chosen here so that the whole model is a fixed-dimension smooth density that NUTS, tempered SMC (`prepare_smc`) and the Gibbs sampler (`prepare_gibbs` on the model without `marginalize`) all accept. The Dirichlet process itself has no bound: the [example without truncation](dirichlet-process-partition.md) samples it with `partition_smc` and `partition_gibbs`, whose particles hold partitions with as many clusters as they occupy. The [integer parameter guide](integer-parameters.md) documents finite integer parameters and their summation; the [PPL reference](ppl-api.md) documents `marginalize`, `prepare_discrete_latents` and `discrete_latent_draws`.

```@raw html
<details><summary>Reproduce</summary>
```

The seeds appear above. Run these shell commands from the repository root.

```sh
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Download the <a href="./receipts/dirichlet-process-mixture.toml" download>execution receipt</a>.

```@raw html
</details>
```
