# Point estimates

Use `ReactiveKernelsPPL.point_estimate` to fit a conditioned model with
a first-order solver from Optim 2. Give `initial` on the model scale.
Integer parameters stay at their supplied values. Enzyme supplies the
default reverse-mode gradient.

```@example point
using ReactiveKernelsPPL, Distributions
import Enzyme, Optim

counts = @rkppl begin
    rate ~ Gamma(shape, scale)
    count ~ Poisson(rate)
end
plan = counts(; shape=2.0, scale=1.0) | (; count=3)
initial = (; rate=1.5)
result = ReactiveKernelsPPL.point_estimate(plan, Optim.LBFGS();
    initial, objective=:map, options=Optim.Options(iterations=10))
@assert Optim.converged(result.solution) # hide
@assert isapprox(result.estimate.rate, 2.0; atol=1e-6) # hide
(result.estimate, result.logobjective, Optim.converged(result.solution))
```

The solver steps in log rate. The default `:map` maximizes log prior plus
log likelihood on the rate scale, giving a rate of 2. Use `:mle` for the
likelihood alone or supply a weight for each log density.

```@example point
weights = (prior=1.0, likelihood=2.0)
mle = ReactiveKernelsPPL.point_estimate(plan, Optim.LBFGS(); initial, objective=:mle)
weighted = ReactiveKernelsPPL.point_estimate(plan, Optim.LBFGS(); initial, objective=weights)
@assert Optim.converged(mle.solution) && Optim.converged(weighted.solution) # hide
@assert isapprox(mle.estimate.rate, 3.0; atol=1e-6) # hide
@assert isapprox(weighted.estimate.rate, 7/3; atol=1e-6) # hide
(mle.estimate.rate, weighted.estimate.rate)
```

With one observed count of 3, the likelihood peaks at 3. Giving that
observation twice the weight yields 7/3. The sampling target `:sampler`
adds the log Jacobian to the unweighted joint density in log space.
It peaks at a rate of 2.5.

Check `Optim.converged(result.solution)` and
`Optim.iteration_limit_reached(result.solution)`. Even on early termination,
`logobjective` is the log score at the returned point, including constants.
To evaluate a weighted score directly, pass the weights to `prepare_query`
or `prepare_query_ad`. A zero weight skips the corresponding term.

```@example point
built = build_kernel(plan)
score = prepare_query(built, plan, weights)
@assert score(Optim.minimizer(weighted.solution)) ≈ weighted.logobjective # hide
score(unconstrain(built.layout, initial))
```
