# One simplex per index in C++

From ReactiveKernelsPPL 0.2.78, a plate can draw a separate simplex for
each observation. Here `y[i]` measures the first component of `theta[i]`
with Gaussian noise. Define the draws inside the plate and observe `y`
after it. Then emit the [data and sampler entries](cpp-rkppl.md):

```@example cppcells
using ReactiveKernels, ReactiveKernelsPPL

model = @rkppl begin
    @plate for i in eachindex(y)
        theta[i] ~ Dirichlet(n, a)
    end
    y .~ Normal.(getindex.(theta, 1), 0.2)
end
bound = model(; n = 3, a = 1.5) | (; y = [0.1, 0.6])
built = build_kernel(bound)
data = cpp_source(built, bound; want = :data, name = :prepare)
sampler = cpp_source(built, bound; want = :sampler, name = :log_density)
print(cpp_header(data), cpp_header(sampler))
```

Each three-component simplex uses two unconstrained coordinates, so the
sampler takes four coordinates in one vector. The data entry computes each
simplex's shape, its offset in that vector and the total length once per
data set. A negative extent returns status 1. The same source handles other
plate and simplex sizes, including an empty plate and a simplex of length
one, which uses no coordinates.

For a shared concentration vector use `Dirichlet(alpha)`. For a vector per
index use `Dirichlet(alpha[i])`; the simplices can then have different
lengths. The sampler applies Stan's simplex transform to each block. Its
prior calls `loggamma`, so compiling the sampler requires the Boost headers.

## Limitations

A caller-defined `ParameterGeometry` per index translates when `constrain`
and `logjac` are `@kernel` graphs. Calling a Julia callback instead raises a
`ContractValidationError` naming the latent. `jax_source` can translate those
callbacks.

C++ entries do not yet support dotted cell latents (`v[i] .~ Normal.(mu[i], 1)`),
multivariate slices per index, a cell `LKJCholesky`, or an observation
`y[i] ~ …` inside a plate over `eachindex(y)`.