# Keyed draws

`prepare_generated(bound, names; keyed = true)` draws Normal sites and
correlated Gaussian or Student-t rows inside the RK program. The query
uses ReactiveKernels' counter-based random numbers, batches over posterior
draws and reproduces the draws in C++ and JAX to rounding.

Call `q(u, keys, position)`. `keyed_sites(q)` lists the keys `keys` must
hold. A site takes one `Int64` key. A site directly inside one `@plate`
takes a vector of keys, one per member, indexed by the plate's index.
`position` is the `Int64` number of the posterior draw. Entry `j` of a
Normal site, in column-major order, is `location + scale * random_normal(k, j - 1)`
with `k = random_fold(key, position)`. A draw is therefore a pure function
of its key, its position and its entry. A member's draws depend on its own
key alone, so another member's size does not move them, and positions can
be split into chunks or reordered.

```@example keyed
using ReactiveKernelsPPL, ReactiveKernels, Distributions
using ReactiveKernelsCpp, ReactiveKernelsJAX
model = @rkppl begin
    mu ~ Normal(0, 5)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
    @plate for i in 1:n
        yrep[i] ~ Normal(mu, sigma)
    end
    ahead ~ Normal(mu, sigma)
end
fit = model(; n = 2) | (; y = [0.3, 1.1, 0.8])
q = prepare_generated(fit, (:yrep, :ahead); keyed = true)
keyed_sites(q)
```

```@example keyed
built = build_kernel(fit)
u = unconstrain(built.layout, (; mu = 0.5, sigma = 0.4))
keys = (; yrep = [101, 102], ahead = 7)
draw = q(u, keys, 3)
@assert draw.ahead == 0.5 + 0.4 * random_normal(random_fold(7, 3), 0)
@assert q(hcat(u, u), keys, [3, 4]).ahead[1] == draw.ahead
draw
```

`q(U, keys, positions)` takes one column of `U` and one entry of
`positions` per draw and gives every value an extra trailing axis.

A submodel called once per plate member can declare an array such as
`z[1:length(x), 1:k] .~ Normal.(0, 1)`. Each member takes one key for
its whole matrix. The batched result for `z` has one row per member and
one column per draw. Each entry holds that member's matrix, which can
have zero rows. The same rule applies to vectors declared with one axis.

## Rows of a correlated block

An `eachrow` block of `MvNormalCholesky` rows takes one key per row, and
`keyed_sites(q)` lists it as `:rows`. Row `i` is
`location + F * random_normals(random_fold(key_i, position), 0, k)`, so it
depends on its own key alone. A broadcast law
`MvNormalCholesky.(eachrow(M), Ref(F))` takes row `i`'s location from row
`i` of `M`.

With `retained = (:b,)`, each call can keep part of the rows, as
[`RetainedRows`](@ref ReactiveKernelsPPL.RetainedRows) does in the RNG form.
Row `i` keeps `values[rows[i], columns]` exactly. Its other columns are drawn
from their Gaussian law given those, with the standard normals at the first
counters of its key. A `missing` row is drawn whole.

```@example keyed
rows = @rkppl begin
    mu[1:2] .~ Normal.(0, 1)
    y .~ Normal.(mu[1] .+ mu[2] .* x, 1)
    eachrow(b[1:n, 1:2]) .~ MvNormalCholesky(mu, F)
end
F = [1.0 0.0; 0.6 0.8]
fitted = rows(; n = 3, x = [0.0, 1.0, 2.0], F) | (; y = [0.3, 1.1, 2.2])
qb = prepare_generated(fitted, (:b,); keyed = true, retained = (:b,))
bfit = [0.4 -0.5; -1.0 0.3; 1.2 0.8]
kept = ReactiveKernelsPPL.RetainedRows(bfit, [1, 2, missing], [1])
ub = unconstrain(build_kernel(fitted).layout, (; mu = [0.1, 0.5]))
b = qb(ub, (; b = [31, 32, 33]), 1; retained = (; b = kept)).b
@assert b[1:2, 1] == bfit[1:2, 1]
@assert b[3, :] == [0.1, 0.5] .+ F * random_normals(random_fold(33, 1), 0, 2)
b
```

The batched call takes one `RetainedRows` for every draw, or a vector of
them with one per column of `U`.

Rows of `MvTDistCholesky(nu, mu, F)` take the same keys. Each new row of
width `k` uses counters `0:k-1` for the normals and counter `k` for one
Gamma(`nu / 2`, 1) draw `g`. The whole deviation from `mu` is multiplied by
`sqrt((nu / 2) / g)`. With `MvTDistCholesky.(nu, eachrow(M), Ref(F))`,
`nu` can be a scalar or a vector of degrees of freedom, one per row.

A partially retained row uses its fitted variance multiplier
`weights[rows[i]]` in place of a new Gamma draw. Only the conditional
noise is scaled by the square root of that weight.

```@example keyed
heavy = @rkppl begin
    eachrow(b[1:n, 1:2]) .~ MvTDistCholesky(nu, mu, F)
end
qt = prepare_generated(heavy(; n = 3, nu = 5.0, mu = [0.1, 0.5], F); keyed = true,
    retained = (:b,))
kept = ReactiveKernelsPPL.RetainedRows(bfit, [1, 2, missing], [1]; weights = [0.5, 2.0, 1.3])
t = qt(Float64[], (; b = [31, 32, 33]), 1; retained = (; b = kept)).b
stream = random_fold(33, 1)
@assert t[1:2, 1] == bfit[1:2, 1]
@assert t[3, :] ≈ [0.1, 0.5] .+ sqrt(2.5 / random_gamma(stream, 2, 2.5)) .*
    (F * random_normals(stream, 0, 2))
t
```

## Call a draw from another kernel

`entry_kernel(q)` returns the ReactiveKernels graph for one draw. Here the
query supplies two standard Normal draws per row. The enclosing kernel
applies a fitted factor to introduce scale and correlation. It can take
the number of new rows as an argument.

```@example keyed
@rkppl standard_rows(rows) = begin
    z[1:rows, 1:2] .~ Normal.(0, 1)
    return z
end
groups = @rkppl begin
    g ~ standard_rows(n)
end
site = Symbol("g.z")
noise = prepare_generated(groups(; n = 3), (site,); keyed = true)
draw_rows = entry_kernel(noise)
s = entry_signature(noise)
@assert Base.keys(s.inputs) == (:unconstrained, s.data.n, s.keys[site], s.position)
@assert s.inputs[s.data.n] == Int64
s
```

`s.inputs` maps the kernel's input names to Julia types in argument order.
The first input is always the packed parameter vector, empty here.
Pass each value of `entry_data(noise)` separately in order, including any
prepared values. Here the only field is `n`. Then pass the keys in
`keyed_sites(noise)` order, any retained row arguments in the order
described below for C++, and the absolute draw position.

```@example keyed
@kernel effects(u::Vector{Float64}, n::Int64, key::Int64, position::Int64,
                factor::Matrix{Float64}) = begin
    z = draw_rows(u, n, key, position)
    b = z * transpose(factor)
    return b
end
simulate = prepare(effects)
factor = [1.5 0.0; -0.3 0.8]
@assert simulate(Float64[], 3, 11, 7, factor) ≈
    noise(Float64[], Dict(site => 11), 7).g.z * transpose(factor)
@assert size(simulate(Float64[], 5, 11, 7, factor)) == (5, 2)
entry = cpp_entry(effects; name = :effects)
print(cpp_header(entry))
```

The same C++ entry accepts both row counts. `s.data`, `s.keys` and
`s.retained` map the data fields and authored sites to input ports.
`s.outputs` maps selected names such as `Symbol("g.z")` to output ports
in the query's result order. One output returns directly, here as a
matrix. For several outputs, destructure the results in that order.

## JAX

`jax_source(q)` emits the same draws as a JAX module. `prepare_data(**raw)`
prepares the data, and `generated(u, given..., **prepared)` returns a dict
of the draws. `given` holds what the C++ entry takes after its data: the
keys in `keyed_sites` order, the retained values, rows, columns and Student-t
weights, and the position. `INPUTS` names them, and `KEYED_SITES` lists the sites.

```@example keyed
lines = split(string(jax_source(qt)), '\n')
print(join(filter(startswith(r"INPUTS|KEYED_SITES"), lines), "\n"))
```

JAX draws only at static lengths: an input's length, a literal or what
`prepare_data` computes from the data. A draw whose length the program
computes at run time, such as from a parameter, has no JAX translation.
`jax_source(q)` refuses it and names the site; the native query and
`cpp_source(q)` still draw it.

For a vector per member, JAX returns padded rows and a separate array of
lengths. For a matrix per member, the site's result is a pair
`(values, shapes)`. Each row of `shapes` gives the member's row and column
counts, including zero dimensions. Outside the JIT-compiled function, read
`m, n = map(int, shapes[i])` and reshape the valid part of its padded row
in column-major order with `values[i, :m*n].reshape((m, n), order="F")`.

## C++ and limits

`cpp_source(q; name)` and `cpp_entry(q; name)` give the C++ entry.
It takes `unconstrained`, the data and the values the data entry prepares,
as `cpp_source(built, bound)` does (see `entry_data(q)`). Then it takes the
keys in `keyed_sites` order, a vector with its length for a plate or rows
site. Each retained site follows with its values, row map (0 for a new
row) and columns. For a Student-t site, pass a vector of weights after
the columns, one per fitted row. The position comes last. Compile with
`-ffp-contract=off` for the same digits as native Julia (RK's random
draws); the rows' conditional law needs Eigen. Any other law is refused
when the query is prepared, naming the site and its law. So is a site in a
nested plate or a recurrence. A selection that reads no such site still
prepares.
