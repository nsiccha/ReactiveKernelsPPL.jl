"""Compiler-only check for the support of a positive seed and real innovations."""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
from flatppl import Context
from jax.experimental import checkify


jax.config.update("jax_enable_x64", True)
with TemporaryDirectory() as directory:
    path = Path(directory) / "main.flatppl"
    path.write_text('''flatppl_compat = "0.1"
domain = cartprod(cartpow(interval(0.0, inf), 1), cartpow(reals, 2))
point = elementof(cartprod(x = domain))
inputs = point
outputs = logdensityof(Lebesgue(domain), point.x)
''')
    score = Context().load(path).compile(target="cpu", dtype="float64")
    checked = jax.jit(checkify.checkify(score))
    for seed, expected in [(0.5, 0.0), (-0.5, -jnp.inf)]:
        error, value = checked({"x": jnp.array([seed, -0.5, 0.5])})
        error.throw()
        assert value == expected, (seed, value)
