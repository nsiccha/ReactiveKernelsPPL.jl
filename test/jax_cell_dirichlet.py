"""Rebind one plate and differentiate through each member's simplex."""

from math import lgamma, log, pi

import jax
import numpy as np
import draws


def check(widths):
    n = np.asarray(widths, dtype=np.int64)
    a = 0.6 + 0.1 * np.arange(len(n))
    y = np.cos(np.arange(len(n)))
    data = draws.prepare_data(n=n, a=a, y=y)
    u = np.sin(np.arange(sum(n - 1)) + 0.1)
    assert draws.dimension(data) == len(u)
    joint = jax.value_and_grad(draws.log_density)
    value, grad = jax.jit(joint)(u, **data)
    result = draws.constrain(u, **data)["part"]
    np.testing.assert_array_equal(result["w_lengths"], n)
    expected = 0.0
    offset = 0
    for i, k in enumerate(n):
        j = np.arange(1, k)
        scale = np.sqrt(j * (j + 1))
        w = u[offset : offset + k - 1] / scale
        # Isometric sum-to-zero coordinates, followed by softmax.
        z = np.cumsum(np.r_[w, 0][::-1])[::-1] - np.r_[0, j * w]
        p = np.exp(z) / np.exp(z).sum()
        np.testing.assert_allclose(result["w"][i, :k], p, atol=1e-12)
        expected += lgamma(k * a[i]) - k * lgamma(a[i]) + a[i] * np.log(p).sum()
        expected += 0.5 * (log(k) - log(2 * pi) - (y[i] - p[0]) ** 2)
        # Differentiate the density and the first-entry observation in z,
        # then apply the transpose of the isometric basis.
        dz = a[i] * (1 - k * p) - (y[i] - p[0]) * p[0] * p
        dz[0] += (y[i] - p[0]) * p[0]
        du = (np.cumsum(dz)[:-1] - j * dz[1:]) / scale
        np.testing.assert_allclose(grad[offset : offset + k - 1], du, atol=1e-10)
        offset += k - 1
    np.testing.assert_allclose(value, expected, atol=1e-10, rtol=1e-11)
    # Include nested functions and branch bodies in the growth check.
    return jax.jit(joint).lower(u, **data).as_text().count("stablehlo.")


small = check([2, 3])
check([1, 1])
check([1, 7])
check([])
large = check([2, 11] * 6)
assert 0 < small == large, (small, large)

# The smaller probability rounds to zero, but its log and derivative are finite.
data = draws.prepare_data(n=[2], a=[1.0], y=[1.0])
value, grad = jax.jit(jax.value_and_grad(draws.log_density))(np.array([1000.0]), **data)
np.testing.assert_allclose(value, -1000 * np.sqrt(2) - log(pi) / 2)
np.testing.assert_allclose(grad, [-np.sqrt(2)])
