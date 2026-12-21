import inspect

import jax
import numpy as np

import blank
import inputs
import named
import selected


def prepare(module, raw):
    args = inspect.signature(module.prepare_data).parameters
    return module.prepare_data(**{k: raw[k] for k in args})


u = inputs.point
p = prepare(selected, inputs.raw)
q = selected.prepare_partition(p, inputs.ownership)
assert selected.dimension(p) == len(u)
for name in ("log_density", "log_prior", "log_jacobian", "log_likelihood"):
    assert not hasattr(selected, name) and not hasattr(named, name)
assert not hasattr(selected, "constrain")

params = selected.parameters(p)
field = params["field"]["start"]
z = params["z"]["start"]
values = named.constrain(u, **prepare(named, inputs.raw))
np.testing.assert_allclose(values["field"], np.exp(u[field:params["field"]["stop"]]))
rows = inputs.raw["group"] - 1
np.testing.assert_allclose(values["mu"], values["field"][rows] + values["z"][rows])

shared = jax.jit(jax.value_and_grad(selected.global_log_density))(u, **q)
for actual, expected in zip(shared, inputs.shared):
    np.testing.assert_allclose(actual, expected, atol=2e-8)


def unit(point, label, binding):
    return selected.unit_log_density(point, label, **binding)


score = jax.value_and_grad(unit)
batch = jax.jit(jax.vmap(score, (None, 0, None)))
v, g = batch(u, inputs.labels, q)
np.testing.assert_allclose(v, [x for x, _ in inputs.expected], atol=1e-10)
np.testing.assert_allclose(g, [x for _, x in inputs.expected], atol=2e-8)

# Only the varying coordinates of this unit. The omitted prior's field
# coordinate still has a nonzero derivative through the observations.
c = selected.prepare_unit_coordinates(q, u, [z], [[field], [field + 1], []])
parts = jax.jit(jax.value_and_grad(selected.unit_log_density_parts, (0, 1)))
value, (dz, dx) = parts(u[[z]], u[[field]], 10, **c)
i = list(inputs.labels).index(10)
np.testing.assert_allclose(value, v[i])
np.testing.assert_allclose([dz[0], dx[0]], g[i, [z, field]])
assert dx[0] != 0

empty = blank.prepare_partition(prepare(blank, inputs.raw), inputs.blank)
assert blank.global_log_density(u, **empty) == blank.unit_log_density(u, 99, **empty) == 0

# The same source serves longer fields and more observations. Count the
# bodies inside the label check too, where the selected reads actually run.
def trace_size(binding):
    point = np.zeros(selected.dimension(binding["prepared"]))
    def count(closed):
        return sum(1 + sum(count(branch) for branch in eq.params.get("branches", ()))
                   for eq in closed.jaxpr.eqns)
    return count(jax.make_jaxpr(score)(point, 10, binding))


larger = selected.prepare_partition(prepare(selected, inputs.more), inputs.larger)
assert trace_size(larger) == trace_size(q)
