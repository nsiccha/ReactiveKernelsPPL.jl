# ── JAX ────────────────────────────────────────────────────────────────
# A keyed query's JAX module is the same cut in Python: `prepare_data` from
# the raw data, then `generated(unconstrained, <keyed_sites' keys>, <retained
# values, rows, columns and weights>, position, **prepared)`.

function ReactiveKernels.Emission.emission(::ReactiveKernelsJAX.JAXTarget, ::typeof(ReactiveKernels.jax_source),
        q::_KeyedDrawQuery; doc = nothing)
    entries = _keyed_jax_entries(q, q.want)
    ReactiveKernels.Emission.in_latest_world(ReactiveKernels.JAXSource) do
        try
            _keyed_jax_module(q, entries, doc)
        catch e
            e isa ReactiveKernels.JAXEmissionError || rethrow()
            # Name the sites that fail on their own. Keep the backend's
            # reason: even a statically sized draw can have an unsupported
            # output representation.
            failing = [s for s in q.sites if !_keyed_jax_translates(q, s.name)]
            isempty(failing) && rethrow()
            throw(ReactiveKernels.JAXEmissionError("keyed draw at " *
                join(("`" * string(s.site) * "`" for s in failing), ", ") * ": " * e.message *
                ". For draws whose length the program computes at run time, use " *
                "`cpp_source(q)` or the native query. JAX draws only at a static length."))
        end
    end
end

_keyed_jax_module(q, entries, doc) = ReactiveKernelsJAX.with_float_type(Float64) do
    _jax_module_of(q.built, q.plan; values = (), doc, float_type = Float64,
        cut = _keyed_have(q), entries)
end

function _keyed_jax_translates(q, name)
    try
        _keyed_jax_module(q, _keyed_jax_entries(q, (name,)), nothing)
        true
    catch e
        e isa ReactiveKernels.JAXEmissionError || rethrow()
        false
    end
end

# The `generated` function of the values `want` (graph names), nested by
# author path as the native query returns them, with its docstring and the
# module's `KEYED_SITES`.
function _keyed_jax_entries(q, want)
    wants = _scope_namedtuple(Any[(get(q.paths, n, (n,)), n) for n in want])
    docs(over) = (generated = "The keyed generated quantities" * over *
        " Returns a dict of the values, a submodel's nested under its name. Entry `j` " *
        "(column-major, from 1) of a `Normal` site is `location + scale * z`, `z` the " *
        "standard normal at counter `j - 1` of `random_fold(key, position)`; each plate " *
        "member and each `eachrow` row draws from its own key, a row as " *
        "`location + factor * z` with `z` at counters `0:k-1`, and a Student-t row with " *
        "its deviation times `sqrt((nu / 2) / g)`, `g` the Gamma(`nu / 2`, 1) draw at counter `k`.",)
    given = " `given` is the keys of `KEYED_SITES`' sites in order (an `Int64`, or a " *
        "vector of them for a site of kind `members` or `rows`), then each retaining " *
        "site's values, row map, columns and Student-t weights, then the position; " *
        "`INPUTS` names them."
    (functions = (generated = wants,), docs, given,
     constants = (KEYED_SITES = [String(s.site) => String(s.kind) for s in q.sites],))
end
