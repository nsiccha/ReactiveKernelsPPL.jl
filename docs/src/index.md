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

A model declares parameters with `~`, binds its inputs with a call and its
observations with `|`, and prepares the log density a sampler needs:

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

The [probabilistic-graph guide](rkppl.md) explains declarations, binding,
coordinates and queries. ReactiveKernelsPPL prepares densities; it does not
choose an inference method for you.
