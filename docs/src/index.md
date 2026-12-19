# ReactiveKernelsPPL

ReactiveKernelsPPL adds probabilistic models, parameter declarations,
coordinate transformations and log-density queries to
[ReactiveKernels](https://nsiccha.github.io/ReactiveKernels.jl/dev/). An
`@rkppl` model lowers to ordinary ReactiveKernels graphs.

Install it from its repository. On Julia 1.13 and later this one command
installs it with its unregistered dependencies; the
[README](https://github.com/nsiccha/ReactiveKernelsPPL.jl#installation) lists
them for Julia 1.10 to 1.12:

```sh
julia -e 'using Pkg; Pkg.add(url = "https://github.com/nsiccha/ReactiveKernelsPPL.jl")'
```

A model declares sampled values with `~`. Call it with the inputs and use `|`
to observe `y`: what reaches `y` is a parameter. This gives you a bound plan
ready for `build_kernel`.

```@example start
using ReactiveKernelsPPL

model = @rkppl begin
    a ~ Normal(prior_location, prior_scale)
    b ~ Normal(prior_location, prior_scale)
    sigma ~ Exponential(noise_scale)
    mu = a .+ b .* x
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

## Preparing a sampler target

The `:sampler` query returns a function that evaluates the log density.
For a sampler that needs gradients, use `prepare_sampler` once you have
`built`, `bound` and `u`. You can skip the separate density query above.

For this example, add `DifferentiationInterface`, `Enzyme` and
`LogDensityProblems` to your Julia environment. Importing `Enzyme` loads
the differentiation backend. Importing `LogDensityProblems` enables the
sampler interface.

```@example start
using DifferentiationInterface: AutoEnzyme
import Enzyme, LogDensityProblems

backend = AutoEnzyme(; mode = Enzyme.Reverse)
target = prepare_sampler(built, bound, u; backend)
value, gradient = LogDensityProblems.logdensity_and_gradient(target, u)
@assert isfinite(value) # hide
@assert length(gradient) == LogDensityProblems.dimension(target) == length(u) # hide
@assert all(isfinite, gradient) # hide
(; value, gradient)
```

Pass `target` to a sampler that supports the first-order LogDensityProblems
interface. Choose a packed point `u` where the model evaluates so that
preparation can allocate reusable buffers.

A gradient-free sampler or a density benchmark needs no differentiation
backend. Pass `backend = nothing` to get a target with `dimension` and
`logdensity` only. Preparation then compiles no gradient.

```@example start
value_only = prepare_sampler(built, bound, u; backend = nothing)
@assert LogDensityProblems.capabilities(value_only) == LogDensityProblems.LogDensityOrder{0}() # hide
@assert LogDensityProblems.logdensity(value_only, u) ≈ value # hide
LogDensityProblems.logdensity(value_only, u)
```

The [probabilistic-graph guide](rkppl.md) explains declarations, binding,
coordinates and queries. ReactiveKernelsPPL prepares densities; it does not
choose an inference method for you.
