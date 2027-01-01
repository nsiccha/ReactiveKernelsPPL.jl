import importlib
import inspect

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import checkify

import chk_blank
import chk_f32
import chk_mod
import chk_only
import inputs
import ref_mod


def prepare(module, raw):
    args = inspect.signature(module.prepare_data).parameters
    return module.prepare_data(**{k: raw[k] for k in args})


def outputs(closed):
    for eq in closed.jaxpr.eqns:
        yield eq
        for sub in ("jaxpr", "branches", "call", "fun_jaxpr", "body_jaxpr", "cond_jaxpr"):
            inner = eq.params.get(sub)
            for c in (inner if isinstance(inner, (list, tuple)) else [inner] if inner is not None else []):
                if hasattr(c, "jaxpr"):
                    yield from outputs(c)


def assert_no_callbacks(fn, *args):
    assert not jax.make_jaxpr(fn)(*args).effects
    lowered = jax.jit(fn).lower(*args)
    assert "callback" not in lowered.as_text().lower()
    return lowered.compile()


p_ref = prepare(ref_mod, inputs.raw)
q_ref = ref_mod.prepare_partition(p_ref, inputs.ownership)

p_chk = prepare(chk_mod, inputs.raw)
q_chk = chk_mod.prepare_partition(p_chk, inputs.ownership)

p_only = prepare(chk_only, inputs.raw)
q_only = chk_only.prepare_partition(p_only, inputs.ownership_only)

params = ref_mod.parameters(p_ref)
loc_i = params["location"]["start"]
gate_i = params["gate"]["start"]
z0 = params["z"]["start"]

u_good = inputs.u_base.copy()
u_good[loc_i] = 0.2
u_good[gate_i] = 0.5
u_neg_gate = u_good.copy()
u_neg_gate[loc_i] = -20.0
u_neg_gate[gate_i] = -0.5
u_bad_guard = u_good.copy()
u_bad_guard[loc_i] = -20.0
u_bad_guard[gate_i] = 0.5
u_bad_loc = u_good.copy()
u_bad_loc[loc_i] = 3.0
u_bad_loc[gate_i] = 0.5

labels = np.array([10, 21, 42, 99])
points = np.stack([u_good + 0.05 * k for k in range(len(labels))])

# 1. Zero host callbacks and exact value/gradient parity for global, unit,
# compact parts, constrain, and full log_density under :checkify.
g_ref_fn = jax.jit(jax.value_and_grad(lambda u: ref_mod.global_log_density(u, **q_ref)))
g_chk_fn = assert_no_callbacks(
    checkify.checkify(jax.value_and_grad(lambda u: chk_mod.global_log_density(u, **q_chk))),
    u_good,
)
err, (gv, gg) = g_chk_fn(u_good)
assert err.get() is None
rgv, rgg = g_ref_fn(u_good)
np.testing.assert_allclose(gv, rgv, rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(gg, rgg, rtol=1e-12, atol=1e-12)

u_ref_fn = jax.jit(jax.vmap(jax.value_and_grad(lambda u, l: ref_mod.unit_log_density(u, l, **q_ref))))
u_chk_fn = assert_no_callbacks(
    jax.vmap(checkify.checkify(jax.value_and_grad(lambda u, l: chk_mod.unit_log_density(u, l, **q_chk)))),
    points,
    labels,
)
err, (uv, ug) = u_chk_fn(points, labels)
assert not np.any(np.asarray(err.has_error()))
ruv, rug = u_ref_fn(points, labels)
np.testing.assert_allclose(uv, ruv, rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(ug, rug, rtol=1e-12, atol=1e-12)

# Full log_density and partition_only + values constrain also emit no callbacks.
full_chk = assert_no_callbacks(
    checkify.checkify(jax.value_and_grad(lambda u: chk_mod.log_density(u, **p_chk))),
    u_good,
)
err, (fv, fg) = full_chk(u_good)
assert err.get() is None
rfv, rfg = jax.jit(jax.value_and_grad(lambda u: ref_mod.log_density(u, **p_ref)))(u_good)
np.testing.assert_allclose(fv, rfv, rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(fg, rfg, rtol=1e-12, atol=1e-12)

constrain_chk = assert_no_callbacks(
    checkify.checkify(lambda u: chk_only.constrain(u, **p_only)["mu"]),
    u_good,
)
err, mu_chk = constrain_chk(u_good)
assert err.get() is None
ref_c = ref_mod.constrain(u_good, **p_ref)
np.testing.assert_allclose(
    mu_chk,
    ref_c["z"][np.asarray(inputs.raw["group"]) - 1]
    + np.log(np.abs(ref_c["location"]) + np.asarray(inputs.raw["scale"])),
    rtol=1e-12,
)

# Compact unit_log_density_parts parity + zero callbacks + ragged local lengths.
shared_idx = np.array([loc_i, gate_i])
local_rows = [np.array([z0]), np.array([z0 + 1]), np.array([z0 + 2]), np.array([], dtype=int)]
c_ref = ref_mod.prepare_unit_coordinates(q_ref, u_good, shared_idx, local_rows)
c_chk = chk_mod.prepare_unit_coordinates(q_chk, u_good, shared_idx, local_rows)
c_only = chk_only.prepare_unit_coordinates(q_only, u_good, shared_idx, local_rows)

parts_chk_1 = assert_no_callbacks(
    jax.vmap(checkify.checkify(jax.value_and_grad(
        lambda s, loc, l: chk_mod.unit_log_density_parts(s, loc, l, **c_chk), (0, 1)))),
    points[:3, shared_idx],
    np.array([[points[0, z0]], [points[1, z0 + 1]], [points[2, z0 + 2]]]),
    labels[:3],
)
err, (pv, (pdg, pdz)) = parts_chk_1(
    points[:3, shared_idx],
    np.array([[points[0, z0]], [points[1, z0 + 1]], [points[2, z0 + 2]]]),
    labels[:3],
)
assert not np.any(np.asarray(err.has_error()))
np.testing.assert_allclose(pv, ruv[:3], rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(pdg, rug[:3, shared_idx], rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(pdz[:, 0], [rug[0, z0], rug[1, z0 + 1], rug[2, z0 + 2]], rtol=1e-12, atol=1e-12)

# partition_only unit_log_density_parts also agrees with zero callbacks.
parts_only = assert_no_callbacks(
    jax.vmap(checkify.checkify(jax.value_and_grad(
        lambda s, loc, l: chk_only.unit_log_density_parts(s, loc, l, **c_only), (0, 1)))),
    points[:3, shared_idx],
    np.array([[points[0, z0]], [points[1, z0 + 1]], [points[2, z0 + 2]]]),
    labels[:3],
)
err, (pov, _) = parts_only(
    points[:3, shared_idx],
    np.array([[points[0, z0]], [points[1, z0 + 1]], [points[2, z0 + 2]]]),
    labels[:3],
)
assert not np.any(np.asarray(err.has_error()))
np.testing.assert_allclose(pov, ruv[:3], rtol=1e-12, atol=1e-12)

# Global density kernel check failure also surfaces via checkify.
err_gb, _ = g_chk_fn(u_bad_loc)
assert "location must be below two" in err_gb.get()

# 2. Per-lane failure isolation: unknown label, wrong local count, kernel check,
# and guarded point-dependent branch (active vs inactive arm across ragged tail).
bad_pts = np.stack([u_good, u_neg_gate, u_bad_guard, u_bad_loc, u_good])
bad_lbls = np.array([10, 10, 10, 21, 999])
u_chk_5 = assert_no_callbacks(
    jax.vmap(checkify.checkify(jax.value_and_grad(lambda u, l: chk_mod.unit_log_density(u, l, **q_chk)))),
    bad_pts,
    bad_lbls,
)
err5, (v5, g5) = u_chk_5(bad_pts, bad_lbls)
msgs = [jax.tree.map(lambda x: x[i], err5).get() for i in range(len(bad_lbls))]
assert msgs[0] is None, msgs
assert msgs[1] is None, msgs  # gate < 0 skips the guarded branch (a = -20 is inactive)
assert "guarded parameter below -10" in msgs[2], msgs
assert "location must be below two" in msgs[3], msgs
assert "unknown partition label" in msgs[4], msgs
np.testing.assert_allclose(v5[0], ruv[0], rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(g5[0], rug[0], rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(v5[4], 0.0)
np.testing.assert_allclose(g5[4], 0.0)

# Compact parts: wrong local coordinate count (label 99 has 0 locals, passed 1)
# and unknown label (label 999) both fail with the parts message while valid lanes pass.
parts_bad = assert_no_callbacks(
    jax.vmap(checkify.checkify(jax.value_and_grad(
        lambda s, loc, l: chk_mod.unit_log_density_parts(s, loc, l, **c_chk), (0, 1)))),
    np.stack([u_good[shared_idx], u_good[shared_idx], u_good[shared_idx]]),
    np.array([[u_good[z0]], [u_good[z0]], [u_good[z0]]]),
    np.array([10, 99, 999]),
)
err_pb, (v_pb, (dg_pb, dz_pb)) = parts_bad(
    np.stack([u_good[shared_idx], u_good[shared_idx], u_good[shared_idx]]),
    np.array([[u_good[z0]], [u_good[z0]], [u_good[z0]]]),
    np.array([10, 99, 999]),
)
pb_msgs = [jax.tree.map(lambda x: x[i], err_pb).get() for i in range(3)]
assert pb_msgs[0] is None, pb_msgs
assert "incorrect local coordinate count" in pb_msgs[1], pb_msgs
assert "unknown partition label" in pb_msgs[2], pb_msgs
np.testing.assert_allclose(v_pb[0], ruv[0], rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(v_pb[1:], 0.0)

# 3. Caller's outer lax.cond under vmap(checkify(...)): inactive lane with
# unknown label AND failing point must neither raise nor corrupt active lanes.
def conditional_unit(u, label, active):
    return jax.lax.cond(
        active,
        lambda: chk_mod.unit_log_density(u, label, **q_chk),
        lambda: jnp.zeros((), dtype=jnp.float64),
    )

oc_fn = assert_no_callbacks(
    jax.vmap(checkify.checkify(jax.value_and_grad(conditional_unit))),
    np.stack([u_good, u_bad_loc]),
    np.array([10, 999]),
    np.array([True, False]),
)
err_oc, (v_oc, g_oc) = oc_fn(
    np.stack([u_good, u_bad_loc]),
    np.array([10, 999]),
    np.array([True, False]),
)
assert not np.any(np.asarray(err_oc.has_error())), [jax.tree.map(lambda x: x[i], err_oc).get() for i in range(2)]
np.testing.assert_allclose(v_oc[0], ruv[0], rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(g_oc[0], rug[0], rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(v_oc[1], 0.0)
np.testing.assert_allclose(g_oc[1], 0.0)

# 4. Unwrapped jit refuses to compile; eager call raises directly.
try:
    jax.jit(lambda u, l: chk_mod.unit_log_density(u, l, **q_chk))(u_good, 10)
except ValueError as exc:
    assert "checkify" in str(exc), exc
else:
    raise AssertionError("jit without checkify compiled a :checkify partitioned module")

for call, expected_msg in [
    (lambda: chk_mod.unit_log_density(u_good, 999, **q_chk), "unknown partition label"),
    (lambda: chk_mod.unit_log_density(u_bad_loc, 10, **q_chk), "location must be below two"),
]:
    try:
        call()
    except Exception as exc:
        assert expected_msg in str(exc), exc
    else:
        raise AssertionError("eager :checkify call accepted failing input: " + expected_msg)

# 5. Batch-by-reference memory invariant: _rk_checked_unit must not broadcast
# the full reference point across the vmap batch axis in unit_log_density_parts.
# Here reference has size 5 and batch size is 7 (coprime so shape (7, 5) is unambiguous).
s7 = np.tile(u_good[shared_idx], (7, 1))
z7 = np.tile(np.array([u_good[z0]]), (7, 1))
l7 = np.full(7, 10)
tr_parts = jax.make_jaxpr(
    jax.vmap(checkify.checkify(jax.value_and_grad(
        lambda s, loc, l: chk_mod.unit_log_density_parts(s, loc, l, **c_chk), (0, 1))))
)(s7, z7, l7)
for eq in outputs(tr_parts):
    for var in eq.outvars:
        shape = getattr(var.aval, "shape", ())
        assert not (7 in shape and u_good.size in shape), shape

# 6. Empty partition_only module (zero kernel checks in base.text) imports and checks labels.
q_blank = chk_blank.prepare_partition(prepare(chk_blank, inputs.raw), inputs.ownership_blank)
blank_fn = assert_no_callbacks(
    jax.vmap(checkify.checkify(lambda u, l: chk_blank.unit_log_density(u, l, **q_blank))),
    np.stack([u_good, u_good]),
    np.array([99, 1001]),
)
err_b, v_b = blank_fn(np.stack([u_good, u_good]), np.array([99, 1001]))
assert jax.tree.map(lambda x: x[0], err_b).get() is None
assert "unknown partition label" in jax.tree.map(lambda x: x[1], err_b).get()
np.testing.assert_allclose(v_b, [0.0, 0.0])

# 7. Float32 partitioned :checkify module works with zero callbacks and float32 outputs.
p_f32 = prepare(chk_f32, inputs.raw)
q_f32 = chk_f32.prepare_partition(p_f32, inputs.ownership_f32)
u_f32 = u_good.astype(np.float32)
f32_fn = assert_no_callbacks(
    jax.vmap(checkify.checkify(jax.value_and_grad(lambda u, l: chk_f32.unit_log_density(u, l, **q_f32)))),
    np.stack([u_f32, u_f32]),
    np.array([10, 999]),
)
err_f32, (v_f32, g_f32) = f32_fn(np.stack([u_f32, u_f32]), np.array([10, 999]))
assert v_f32.dtype == jnp.float32
assert jax.tree.map(lambda x: x[0], err_f32).get() is None
assert "unknown partition label" in jax.tree.map(lambda x: x[1], err_f32).get()
np.testing.assert_allclose(v_f32[0], ruv[0], rtol=1e-5, atol=1e-5)

# 8. runtime_checks = :debug_check runs on simulated released JAX (without Error.has_error),
# compiles with zero host callbacks, and surfaces failures under checkify.checkify.
del checkify.Error.has_error
try:
    importlib.reload(chk_mod)
except ImportError:
    pass
else:
    raise AssertionError(":checkify module with checks must refuse JAX without has_error")

import dbg_blank
import dbg_mod

p_dbg = prepare(dbg_mod, inputs.raw)
q_dbg = dbg_mod.prepare_partition(p_dbg, inputs.ownership)
c_dbg = dbg_mod.prepare_unit_coordinates(q_dbg, u_good, shared_idx, local_rows)

dbg_unit_plain = jax.jit(jax.vmap(jax.value_and_grad(lambda u, l: dbg_mod.unit_log_density(u, l, **q_dbg))))
assert "callback" not in dbg_unit_plain.lower(points, labels).as_text().lower()
dv, dg = dbg_unit_plain(points, labels)
np.testing.assert_allclose(dv, ruv, rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(dg, rug, rtol=1e-12, atol=1e-12)

dbg_global_plain = jax.jit(jax.value_and_grad(lambda u: dbg_mod.global_log_density(u, **q_dbg)))
assert "callback" not in dbg_global_plain.lower(u_good).as_text().lower()
dgv, dgg = dbg_global_plain(u_good)
np.testing.assert_allclose(dgv, rgv, rtol=1e-12, atol=1e-12)
np.testing.assert_allclose(dgg, rgg, rtol=1e-12, atol=1e-12)

# Unchecked invalid label does not raise in plain :debug_check, and is surfaced under checkify.
jax.block_until_ready(dbg_unit_plain(np.stack([u_good, u_good]), np.array([10, 999]))[0])
jax.effects_barrier()

dbg_unit_chk = jax.jit(jax.vmap(checkify.checkify(lambda u, l: dbg_mod.unit_log_density(u, l, **q_dbg))))
err_du, _ = dbg_unit_chk(np.stack([u_good, u_good]), np.array([10, 999]))
assert jax.tree.map(lambda x: x[0], err_du).get() is None
assert "unknown partition label" in jax.tree.map(lambda x: x[1], err_du).get()

dbg_parts_chk = jax.jit(jax.vmap(checkify.checkify(
    lambda s, loc, l: dbg_mod.unit_log_density_parts(s, loc, l, **c_dbg))))
err_dp, _ = dbg_parts_chk(
    np.stack([u_good[shared_idx], u_good[shared_idx]]),
    np.array([[u_good[z0]], [u_good[z0]]]),
    np.array([10, 99]),
)
assert jax.tree.map(lambda x: x[0], err_dp).get() is None
assert "incorrect local coordinate count" in jax.tree.map(lambda x: x[1], err_dp).get()

dbg_full_chk = jax.jit(checkify.checkify(lambda u: dbg_mod.log_density(u, **p_dbg)))
assert dbg_full_chk(u_good)[0].get() is None
assert "location must be below two" in dbg_full_chk(u_bad_loc)[0].get()

if hasattr(dbg_mod, "_rk_checks"):
    dbg_global_chk = jax.jit(checkify.checkify(lambda u: dbg_mod.global_log_density(u, **q_dbg)))
    assert dbg_global_chk(u_good)[0].get() is None
    assert "location must be below two" in dbg_global_chk(u_bad_loc)[0].get()

q_dbg_blank = dbg_blank.prepare_partition(prepare(dbg_blank, inputs.raw), inputs.ownership_blank)
assert float(jax.jit(lambda u, l: dbg_blank.unit_log_density(u, l, **q_dbg_blank))(u_good, 99)) == 0.0
err_db, _ = jax.jit(checkify.checkify(lambda u, l: dbg_blank.unit_log_density(u, l, **q_dbg_blank)))(
    u_good, 1001)
assert "unknown partition label" in err_db.get()
