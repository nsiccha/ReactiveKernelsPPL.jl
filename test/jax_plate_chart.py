"""Use one emitted module across plate sizes. Compare against the plain model."""

import sys
import numpy as np
import charted
import plain
import jax
import jax.numpy as jnp


def trace_size(x):
    """Include nested calls and control-flow bodies in the growth check."""
    if hasattr(x, "eqns"):
        return sum(1 + trace_size(e.params) for e in x.eqns)
    if hasattr(x, "jaxpr"):
        return trace_size(x.jaxpr)
    if isinstance(x, dict):
        return sum(map(trace_size, x.values()))
    if isinstance(x, (tuple, list)):
        return sum(map(trace_size, x))
    return 0


def check(k):
    n = len(k)
    sizes = np.asarray(k) * int(sys.argv[1])
    data = dict(k=np.asarray(k, dtype=np.int64), y=0.1 * np.arange(1, n + 1))
    p = charted.prepare_data(**data)
    base = plain.prepare_data(**data)
    key = "curves.z"
    assert [cell["name"] for cell in charted.CELLS] == [key]
    block = charted.parameters(p)[key]
    assert (block["start"], block["stop"]) == (n, n + sum(sizes))
    q = jnp.sin(jnp.arange(charted.dimension(p)) + 0.1)
    group = np.repeat(np.arange(n), sizes)

    def reference(point, c):
        ls = point[group]
        u = point.at[n:].set(point[n:] * jnp.exp(-c * ls))
        return plain.log_density(u, **base) - jnp.sum(c * ls)

    def density(point, c):
        return charted.log_density(point, {key: c}, **p)

    vg = jax.value_and_grad(density)
    evaluate = jax.jit(vg)
    if k == [3, 4]:
        value, gradient = evaluate(0.1 * jnp.arange(1, len(q) + 1), 0.35)
        np.testing.assert_allclose(value, float(sys.argv[2]), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(gradient, np.asarray(sys.argv[3:], dtype=float),
                                   atol=1e-7, rtol=1e-6)
    for c in (0.0, 0.35, 1.0, jnp.linspace(0.1, 0.9, sum(sizes))):
        chart = {key: c}
        ls = q[group]
        ends = charted.endpoints(q, chart, **p)[key]
        np.testing.assert_allclose(ends["log_scale"], ls, atol=1e-12)
        u = charted.to_model(q, chart, **p)
        np.testing.assert_allclose(u, q.at[n:].set(q[n:] * jnp.exp(-c * ls)), atol=1e-12)
        np.testing.assert_allclose(charted.from_model(u, chart, **p), q, atol=1e-12)
        expected = jax.value_and_grad(reference)(q, c)
        for got, want in zip(evaluate(q, c), expected):
            np.testing.assert_allclose(got, want, atol=1e-11, rtol=1e-11)
    return trace_size(jax.make_jaxpr(vg)(q, 0.35))


small = check([3, 4])
check([3, 3])
check([0, 2, 1])
check([0, 0])
assert check(list(range(1, 13))) == small
