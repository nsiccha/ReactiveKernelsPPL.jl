import jax
import jax.numpy as jnp
import numpy as np
import scalar
import vector
from cases import cases, changed, expected


for module, (raw, x, seed, reference) in zip((scalar, vector, scalar), cases):
    assert set(raw) == set(module.DATA)
    data = module.prepare_data(**raw)
    # A ragged input has extra length and offset arrays beside its storage.
    assert set(module.PREPARED) <= set(data)

    def evaluate(x, row, **prepared):
        value, pullback = jax.vjp(lambda u: module.indexed_value(u, row, **prepared), x)
        return value, pullback(jnp.asarray(seed))[0]
    run = jax.jit(evaluate)
    for i, (value, gradient) in enumerate(reference, 1):
        actual, dx = run(x, i, **data)
        np.testing.assert_allclose(actual, value)
        np.testing.assert_allclose(dx, gradient)
        assert dx.shape == x.shape

data = vector.prepare_data(**changed)
x = cases[1][1]
read = jax.jit(vector.indexed_value)
for i, value in enumerate(expected, 1):
    np.testing.assert_allclose(read(x, i, **data), value)
np.testing.assert_allclose(read(np.array([2., 3.]), 1, **data), [5., 5.])

# Trace both primal and reverse with the binding passed as arguments.
# A full packed overlay or gradient would introduce a 513-element temporary.
def trace(binding):
    return jax.make_jaxpr(jax.value_and_grad(
        lambda u, row, p: vector.indexed_value(u, row, **p).sum()))(x, 1, dict(binding)).jaxpr


small = trace(vector.prepare_data(**cases[1][0]))
large = trace(data)
assert len(large.eqns) < 2 * len(small.eqns)
assert all(out.aval.shape != (513,) for eq in large.eqns for out in eq.outvars)

# The binding can change the width, even to zero. A traced array has
# a single result shape, so a mixed-width binding must not return padding.
empty = vector.prepare_data(**dict(changed, rows=[np.array([], dtype=int)] * 2))
assert read(x, 1, **empty).shape == (0,)
with np.testing.assert_raises_regex(ValueError, "same length"):
    vector.prepare_data(**dict(changed, rows=[[1], [1, 2]]))
for positions in [[0], [1, 1], [3, 1], [514]]:
    with np.testing.assert_raises_regex(ValueError, "positions"):
        vector.prepare_data(**dict(changed, _ppl_cell_coordinates=positions))
with np.testing.assert_raises_regex(ValueError, "active vector"):
    read(x[:1], 1, **data)
with np.testing.assert_raises_regex(TypeError, "integer row"):
    read(x, 1.5, **data)
for i in [0, 4]:
    with np.testing.assert_raises_regex(Exception, "outside plate"):
        read(x, i, **data).block_until_ready()
