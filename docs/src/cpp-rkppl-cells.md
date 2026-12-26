# Cell latents in C++

From ReactiveKernelsPPL 0.2.78, a plate can draw a separate simplex for
each observation. Here `y[i]` measures the first component of `theta[i]`
with Gaussian noise. Define the draws inside the plate and observe `y`
after it. Then emit the [data and sampler entries](cpp-rkppl.md):

```@example cppcells
using ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsCpp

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

From ReactiveKernelsPPL 0.2.103, both C++ entries support
`v[i] .~ Normal.(mu[i], sd[i])`. Julia's broadcast rules apply separately at
each index. For example, a scalar scale applies to every entry of a matrix.
A `1 × 2` mean and a `3 × 1` scale give a `3 × 2` draw. If the two shapes
are incompatible at any index, the data entry returns status 1.

## A correlation factor per index

From ReactiveKernelsPPL 0.2.105, each cell can draw a Cholesky factor of
a correlation matrix. Here `y[i]` measures the correlation between the
first two variables with Gaussian noise.

```@example cppcells
model = @rkppl begin
    @plate for i in eachindex(y)
        L[i] ~ LKJCholesky(K, eta)
    end
    y .~ Normal.(getindex.(L, 2, 1), 0.5)
end
bound = model(; K = 3, eta = 2.0) | (; y = [0.1, 0.6])
built = build_kernel(bound)
data = cpp_source(built, bound; want = :data, name = :prepare)
sampler = cpp_source(built, bound; want = :sampler, name = :log_density)
print(cpp_header(data), cpp_header(sampler))
```

The default factor is lower triangular. To draw an upper triangular factor,
use `U[i] ~ LKJCholesky(K, eta, 'U')` and read `U[i][1, 2]` instead.
Each factor uses `K * (K - 1) ÷ 2` unconstrained coordinates. The two
factors above use six in total.

For different dimensions and concentrations at each index, use
`U[i] ~ LKJCholesky(K[i], eta[i], 'U')`. With `K = [2, 3]` the two blocks
use one and three coordinates. Changing the lengths or values of `K` and
`eta` requires another call to the data entry. The C++ source stays the same.

## Multivariate slices

From ReactiveKernelsPPL 0.2.120, the C++ sampler can score multivariate
slices inside and outside a plate. Here each group has `n[i]` rows of
`K` correlated measurements. The rows share a mean vector `mu` and a lower
Cholesky factor `L`. The observation measures the sum of the group's entries.

```@example cppcells
model = @rkppl begin
    @plate for i in eachindex(n)
        eachrow(v[i][1:n[i], 1:K]) .~ MvNormalCholesky(mu, L)
        s[i] = sum(v[i])
    end
    y .~ Normal.(s, 1)
end
bound = model(; n = [2, 0, 3], K = 2, mu = [0.1, -0.2],
              L = [1.0 0.0; 0.3 0.8]) | (; y = [0.1, 0.6, 0.4])
built = build_kernel(bound)
@assert built.layout.total == 10
data = cpp_source(built, bound; want = :data, name = :prepare)
sampler = cpp_source(built, bound; name = :log_density)
print(cpp_header(data), cpp_header(sampler))
```

The data entry packs four, zero and six coordinates. The middle group
still contributes an observation with mean zero. Run the same entries
with other row counts, a different `K` or an empty plate.

Outside a plate, use `eachrow(v[1:n, 1:K])`, `eachcol(v[1:K, 1:n])` or
one vector `v[1:K] ~ MvNormalCholesky(mu, L)`. If there is nothing to
prepare from the data, emit just the sampler. For a covariance matrix use
`MvNormal(mu, C)` and compile with Eigen headers. Student-t rows use
`MvTDistCholesky(nu, mu, L)`. An unusable factor or a covariance that
cannot be factored returns status 11 and leaves the result unchanged.

From ReactiveKernelsPPL 0.2.163, a model can also observe one vector,
`y ~ MvNormal(mu, C)`, or the rows of a matrix, `eachrow(Y) .~ MvNormal(mu, C)`.
A mean per row is `eachrow(Y) .~ MvNormal.(eachrow(M), Ref(C))`. The same forms
take `MvNormalCholesky` and a factor. An asymmetric covariance or a factor with
an entry above its diagonal then returns status 1.

With a mean per row, a matrix that is data is factored in the data entry
(`want = :data`), once per data set, and the sampler takes that factor as an
input. The data entry returns status 0 also for a matrix without a factor. The
sampler then refuses it with status 11 or 1.

## An observation inside its plate

From ReactiveKernelsPPL 0.2.80, `y[i] ~ …` can be observed inside a plate over its own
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
