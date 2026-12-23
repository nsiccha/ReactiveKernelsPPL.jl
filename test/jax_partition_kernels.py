# The kernels of `partition_kernels` in JAX against their native values
# (partition_targets.jl): one module per kernel, one trace per data shape.
import jax
import numpy as np

import inputs
import shared
import unit
import values

for case in inputs.cases:
    of_unit, of_shared, of_values = (m.prepare_data(case["data"]) for m in (unit, shared, values))

    def density(u, label):
        return unit.unit(u, label, **of_unit)

    units = jax.jit(jax.vmap(jax.value_and_grad(density), (None, 0)))
    for point in case["points"]:
        u = point["u"]
        value, gradient = units(u, case["labels"])
        np.testing.assert_allclose(value, point["unit"], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(gradient, np.array(point["gradient"]), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(jax.jit(lambda u: shared.shared(u, **of_shared))(u), point["shared"],
                                   rtol=1e-13, atol=1e-13)
        named = jax.jit(lambda u: values.values(u, **of_values))(u)
        assert len(named) == len(point["values"])
        for got, expected in zip(named, point["values"]):
            np.testing.assert_allclose(got, expected, rtol=1e-13)
    try:
        jax.block_until_ready(jax.jit(density)(case["points"][0]["u"], inputs.unknown))
        jax.effects_barrier()
    except Exception as error:
        assert "unknown partition label" in str(error), error
    else:
        raise AssertionError("an unknown label was accepted")
