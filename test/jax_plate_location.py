"""Rebind the plate latent and its matrix endpoint independently."""

import numpy as np
import charted
import jax
import jax.numpy as jnp


def check(shapes):
    a = [np.zeros(shape) for shape in shapes]
    b = [np.arange(m * n, dtype=float).reshape(m, n) + 10 * i
         for i, (m, n) in enumerate(shapes)]
    p = charted.prepare_data(A=a, B=b, y=np.zeros(len(shapes)))
    loc = np.concatenate([m.ravel(order="F") for m in b])
    q = jnp.arange(len(loc)) / 10
    chart = {"M": jnp.linspace(0.1, 0.9, len(loc))}
    np.testing.assert_array_equal(charted.endpoints(q, chart, **p)["M"]["location"], loc)
    u = charted.to_model(q, chart, **p)
    np.testing.assert_allclose(u, q - chart["M"] * loc)
    np.testing.assert_allclose(charted.from_model(u, chart, **p), q, atol=1e-12)


def reject(a, b):
    p = charted.prepare_data(A=a, B=b, y=np.zeros(len(a)))
    q = jnp.zeros(charted.dimension(p))
    try:
        jax.block_until_ready(charted.endpoints(q, {"M": 0.5}, **p))
        jax.effects_barrier()
    except Exception as error:
        assert "chart endpoint shapes differ" in str(error), error
    else:
        raise AssertionError("accepted matrix endpoints with different shapes")


check([(2, 2), (0, 2), (1, 2)])
check([(1, 1), (3, 1)])
check([(3, 4), (1, 4), (0, 4), (2, 4)])
check([(2, 2), (0, 2), (1, 3)])
check([(1, 3), (2, 0), (0, 5), (3, 2)])

# Native _chart_pack_cells requires each member's shape to match, even
# when the total length or every member's element count is unchanged.
a = [np.zeros((2, 2)), np.zeros((1, 2))]
reject(a, a[::-1])
reject(a, [m.reshape(-1, 1) for m in a])
# Only the row check can distinguish these empty matrices.
reject([np.zeros((2, 0))], [np.zeros((3, 0))])
# Only the column check can distinguish these empty matrices.
reject([np.zeros((0, 2))], [np.zeros((0, 3))])
