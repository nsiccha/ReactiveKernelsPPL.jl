# Cell latents in C++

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

## An array per index

From ReactiveKernelsPPL 0.2.80, a plate can draw an array per index with a
dotted statement. Here `v[i]` has the length of `mu[i]`, and `y[i]` observes
its sum:

```@example cppcells
model = @rkppl begin
    @plate for i in eachindex(mu)
        v[i] .~ Normal.(mu[i], 1.0)
        s[i] = sum(v[i])
    end
    y .~ Normal.(s, 1.0)
end
bound = model(; mu = [[0.1, 0.4], [0.2], Float64[]]) | (; y = [0.3, -0.1, 0.0])
built = build_kernel(bound)
data = cpp_source(built, bound; want = :data, name = :prepare)
sampler = cpp_source(built, bound; want = :sampler, name = :log_density)
print(cpp_header(data), cpp_header(sampler))
```

The coordinates are one packed vector. The data entry computes each index's
dimensions, the offsets of the blocks, the packed length and the entries of
`mu` in plate order, once per data set. The same source serves any number of
indices and any lengths, an empty array among them. A matrix `A[i]` gives a
matrix per index, packed column-major as Julia stores it. A sized declaration
`v[i][1:n[i]] .~ Normal.(0.0, 1.0)` takes each extent from `n`.

Arguments can broadcast together at an index, from ReactiveKernelsPPL 0.2.87:
in `v[i] .~ Normal.(mu[i], sd[i])`, `sd[i]` is a number or an array of the
same size as `mu[i]`.

## An observation inside its plate

From the same version, `y[i] ~ …` can be observed inside a plate over its own
indices, `eachindex(y)` or `axes(y, 1)`:

```@example cppcells
model = @rkppl begin
    @plate for i in eachindex(y)
        theta[i] ~ Dirichlet(n, a)
        y[i] ~ Normal(theta[i][1], 0.2)
    end
end
bound = model(; n = 3, a = 1.5) | (; y = [0.1, 0.6])
built = build_kernel(bound)
print(cpp_header(cpp_source(built, bound; want = :data, name = :prepare)))
```

The data entry computes the plate's indices from `y`, so the caller passes
`y` alone.

## Limitations

A caller-defined `ParameterGeometry` per index translates when `constrain`
and `logjac` are `@kernel` graphs. Calling a Julia callback instead raises a
`ContractValidationError` naming the latent. `jax_source` can translate those
callbacks.

With ReactiveKernels 0.2.139, the version this package pins, C++ entries
do not yet support:

- multivariate slices (`eachrow(v[1:n, 1:2]) .~ MvNormalCholesky(…)`), in a
  plate or not: the sampler calls slice helpers of this package that have no
  C++ translation;
- a cell `LKJCholesky`: the sampler reads its triangle, `'L'` or `'U'`, from
  an array of `Char`, which has no C++ translation.
