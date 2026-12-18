# Keyed draws

`prepare_generated(bound, names; keyed = true)` draws the `Normal` sites
that `names` read inside the RK program, with ReactiveKernels'
counter-based random numbers, instead of from a Julia RNG. The query then
batches over posterior draws, and its C++ entry draws the same values.

Call `q(u, keys, position)`. `keyed_sites(q)` lists the keys `keys` must
hold. A site takes one `Int64` key. A site directly inside one `@plate`
takes a vector of keys, one per member, indexed by the plate's index.
`position` is the `Int64` number of the posterior draw. Entry `j` of a
site, in column-major order, is `location + scale * random_normal(k, j - 1)`
with `k = random_fold(key, position)`. A draw is therefore a pure function
of its key, its position and its entry. A member's draws depend on its own
key alone, so another member's size does not move them, and positions can
be split into chunks or reordered.

```@example keyed
using ReactiveKernelsPPL, ReactiveKernels, Distributions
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

`cpp_source(q; name)` and `cpp_entry(q; name)` give the C++ entry.
It takes `unconstrained`, the data and the values the data entry prepares,
as `cpp_source(built, bound)` does (see `entry_data(q)`). Then it takes the
keys in `keyed_sites` order, a vector with its length for a plate site,
and finally the position. Compile with `-ffp-contract=off` for the same digits
as native Julia (RK's random draws). A site with any law other than
`Normal` is refused when the query is prepared, naming the site and its
law. So is a site in a nested plate or a recurrence. A selection that
reads no such site still prepares.
