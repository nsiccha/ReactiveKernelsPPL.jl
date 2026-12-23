# JAX submodels

This guide continues [JAX source](https://nsiccha.github.io/ReactiveKernels.jl/dev/jax) on ReactiveKernels' site: how the JAX module of an `@rkppl` model shares the functions of its submodels.

## Named submodels and shared entries

Repeated calls to an authored submodel share a Python function when their
selected computations agree. A scoped rewrite that changes the computation
gets a separate function. Each function carries the submodel's documentation.
The native model retains its expanded graph, so individual locals remain
queryable.

The public density functions and `constrain` call a shared model function.
Their output selectors are fixed by the wrappers, allowing JAX to trace only
the requested computation. Call them as before: `log_density(u, **prepared)`.
The submodel functions likewise take a static `outputs` selection; their
arguments and array lengths remain runtime inputs. Consecutive statements
that the same outputs need share one selection block (`if _entry in (...):`,
or `if any(name in outputs for name in (...)):` in a submodel function), and
the checks every public function runs, such as the packed-length check, run
once before the per-function returns.

A plate may use separate functions for a scalar return value and a batched
density. Combined computations, such as grouped scalar priors, retain their
shared graph boundary. Interleaved dependencies split a submodel into named
portions that execute in the original dependency order.

```@example jax_submodels
using ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsJAX

@rkppl effect(loc, scale, spread_rate, n) = begin
    "Mean of the effect."
    mean ~ Normal(loc, scale)
    "Spread of the members around the mean."
    spread ~ Exponential(spread_rate)
    "Standardised member deviations."
    z[1:n] .~ Normal.(0, 1)
    return mean .+ spread .* z
end

model = @rkppl begin
    a ~ effect(a_loc, a_scale, a_rate, n)
    b ~ effect(b_loc, b_scale, b_rate, n)
    y .~ Normal.(a .+ b, noise)
end
bound = model(; n = 3, a_loc = 0.0, a_scale = 1.0, a_rate = 1.0,
               b_loc = 0.0, b_scale = 1.0, b_rate = 1.0, noise = 1.0) |
        (; y = [0.1, 0.2, 0.3])
built = build_kernel(bound)
print(jax_source(built, bound))
```

