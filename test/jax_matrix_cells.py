"""Rebind one exported matrix model and check both its gradient and its trace."""

import numpy as np
import jax
import draws


def trace_size(x):
    if hasattr(x, "eqns"):
        return sum(1 + trace_size(e.params) for e in x.eqns)
    if hasattr(x, "jaxpr"):
        return trace_size(x.jaxpr)
    if isinstance(x, dict):
        return sum(map(trace_size, x.values()))
    if isinstance(x, (tuple, list)):
        return sum(map(trace_size, x))
    return 0


def check(shapes):
    m, n = np.asarray(shapes, dtype=np.int64).T
    y = np.linspace(-0.2, 0.4, len(m))
    data = draws.prepare_data(m=m, n=n, y=y)
    sizes = m * n
    assert draws.dimension(data) == sum(sizes)
    u = np.sin(np.arange(sum(sizes)) + 0.1)
    member = np.repeat(np.arange(len(y)), sizes)
    residual = y - np.bincount(member, weights=u, minlength=len(y))
    expected = -0.5 * (u @ u + residual @ residual + (len(u) + len(y)) * np.log(2 * np.pi))
    joint = jax.value_and_grad(draws.log_density)
    value, gradient = jax.jit(joint)(u, **data)
    np.testing.assert_allclose(value, expected, rtol=1e-11)
    np.testing.assert_allclose(gradient, residual[member] - u, atol=1e-11)
    return trace_size(jax.make_jaxpr(joint)(u, **data))


small = check([(2, 2), (1, 3)])
check([(1, 3), (2, 2)])
check([(0, 5), (7, 0), (1, 2)])
large = check([(1, 17), (17, 1)] * 8)
assert 0 < small == large, (small, large)
