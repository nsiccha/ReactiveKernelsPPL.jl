
@jax.tree_util.register_static
class _RKValueShape(tuple):
    """The plate size and the result shape of one compiled row."""


def _rk_value_tree(point, /, **data):
    # Integer parameters are a separate positional input of the model.
    # Keep them distinct from any user column named "discrete".
    state = data.pop(_RK_QUERY_PORT, None)
    if state is None:
        return rk_value_plate(point, **data)
    return rk_value_plate(point, state, **data)


def _rk_value_shape(point, data, active_size):
    # Trace the model with abstract coordinates. As in prepare_partition,
    # run only data checks here. A named ragged result carries its logical
    # lengths alongside the array, in particular for a plate of empty rows.
    closed, leaves, reads = _rk_event_trace(_rk_value_tree, point, data)
    if _rk_has_effect(closed, reads, "point"):
        # _rk_read_event runs point checks over a whole density event. Doing
        # that here could execute a check on a row the caller never asked for.
        raise NotImplementedError("indexed_value needs row-local translation of parameter-dependent checks")
    shape = closed.out_avals[0].shape
    count = math.prod(shape[:_RK_PLATE_RANK])
    member = shape[_RK_PLATE_RANK:]
    wanted = [False] + [True] * (len(closed.out_avals) - 1)
    _, *lengths = _rk_run_effects(closed, [None, *map(jnp.asarray, leaves)], reads, "data", wanted)
    if lengths and count:
        if len(lengths) != 1 or lengths[0] is None or not member:
            raise ValueError("indexed_value needs a fixed row shape")
        sizes = np.asarray(lengths[0])
        width = int(sizes.flat[0])
        if not np.all(sizes == width):
            raise ValueError("indexed_value needs rows of the same length in one binding")
        member = (width, *member[1:])
    return _RKValueShape((active_size, count, *member))


def _rk_prepare_indexed(prepared, base, coordinates, state=None):
    base = np.asarray(base, dtype=np.float64)
    if base.shape != (dimension(prepared),):
        raise ValueError("indexed_value needs a full packed base vector")
    positions = np.asarray(coordinates)
    if (positions.ndim != 1 or (positions.size and not np.issubdtype(positions.dtype, np.integer))
            or np.any(positions < 1) or np.any(positions > base.size)
            or np.any(positions[:-1] >= positions[1:])):
        raise ValueError("indexed_value needs sorted, unique one-based packed positions")
    slots = np.full(base.size, -1, dtype=np.intp)
    slots[positions.astype(np.intp) - 1] = np.arange(positions.size)
    data = dict(prepared)
    if state is not None:
        state = jax.tree.map(np.asarray, state)
        data[_RK_QUERY_PORT] = state
    point = jax.ShapeDtypeStruct(base.shape, base.dtype)
    shape = _rk_value_shape(point, data, positions.size)
    return PreparedData({**prepared, _RK_QUERY_PORT: (base, slots, state, shape)})


def _rk_indexed_array(point, /, **data):
    return _rk_value_tree(point, **data)["value"]


def indexed_value(x, row, /, **prepared):
    """Read one 1-based row. Differentiate with respect to the selected values x."""
    base, slots, state, shape = prepared.pop(_RK_QUERY_PORT)
    if state is not None:
        prepared[_RK_QUERY_PORT] = state
    active_size, count, *member = shape
    x, row = jnp.asarray(x, dtype=jnp.float64), jnp.asarray(row)
    if x.shape != (active_size,):
        raise ValueError("indexed_value active vector must match the coordinate selection")
    if row.ndim or not jnp.issubdtype(row.dtype, jnp.integer):
        raise TypeError("indexed_value needs one integer row")
    if not count:
        raise IndexError("indexed_value cannot read an empty plate")
    _rk_check((row >= 1) & (row <= count), "indexed_value row outside plate")
    # RK's event positions are zero-based in Julia's linear order. Each
    # successive element of the same row is a whole plate stride away.
    index = row.astype(jnp.int64) - 1
    if member:
        index = index + count * jnp.arange(math.prod(member))
    empty = jnp.empty((0,), dtype=jnp.int64)
    mapping = (jnp.asarray(base), jnp.asarray(slots), empty, empty)
    value = _rk_read_event(_rk_indexed_array, x, index, prepared, coordinates=mapping)
    return jnp.reshape(value, member, order="F")
