using Test, Distributions, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsCpp, ReactiveKernelsJAX
using ReactiveKernels: JAXSource, JAXEmissionError
using ReactiveKernelsPPL: RetainedRows
isdefined(@__MODULE__, :rk_jax_available) ||
    include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

# The keyed generated query's JAX module, `jax_source(q)`, and the cut it is
# made of, `jax_source(built, plan; have)` (todo
# `ReactiveKernelsPPL:keyed-generated/todos/2026-12-18T01-40-45-474-1k5k90y`):
# draws equal to the native query's to rounding, static lengths translated,
# a length the program computes at run time refused by its site. Toy data only.

# `name(u, given..., **prepare_data(**raw))` of module `src`, jitted once,
# for each tuple of given values in `calls`: the results as named tuples.
const KEYED_JAX_DRIVER = raw"""
import importlib.util, sys
import numpy as np
spec = importlib.util.spec_from_file_location("keyed_module", sys.argv[1])
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
import jax
exec(open(sys.argv[2]).read())
prepared = m.prepare_data(**RAW)
f = jax.jit(lambda *a: getattr(m, NAME)(*a, **prepared))
def jl(x):
    if isinstance(x, dict):
        return "(; " + ", ".join("%s = %s" % (k, jl(v)) for k, v in x.items()) + ")"
    if isinstance(x, tuple):
        return "(" + ", ".join(jl(v) for v in x) + ",)"
    a = np.asarray(x, dtype=np.float64)
    flat = "Float64[" + ", ".join(repr(float(v)) for v in a.reshape(-1, order="F")) + "]"
    return ("only(" + flat + ")" if a.ndim == 0 else flat if a.ndim == 1 else
            "reshape(" + flat + ", " + ", ".join(str(d) for d in a.shape) + ")")
print("[" + ", ".join(jl(f(U, *given)) for given in CALLS) + "]")
"""
keyed_py(x::Integer) = "np.int64($x)"
keyed_py(x) = _rk_py_input(x)
function keyed_jax(src, raw::NamedTuple, u, calls; name = "generated")
    mktempdir() do dir
        module_path, args_path, driver = joinpath.(dir, ("m.py", "args.py", "driver.py"))
        write(module_path, src)
        write(args_path, "NAME = $(repr(name))\nU = $(keyed_py(u))\nRAW = {" *
            join((repr(String(k)) * ": " * keyed_py(v) for (k, v) in pairs(raw)), ", ") *
            "}\nCALLS = [" * join(("(" * join(map(keyed_py, c), ", ") * ",)" for c in calls),
            ", ") * "]\n")
        write(driver, KEYED_JAX_DRIVER)
        Core.eval(Module(), Meta.parse(read(`$RK_JAX_PYTHON $driver $module_path $args_path`, String)))
    end
end

@rkppl keyed_jax_effect(location, scale) = begin
    e ~ Normal(location, scale)
    return 2 * e
end

# Static lengths: plate members, a scalar, a broadcast over data, a declared
# axis of a data extent and a submodel's site.
const KEYED_JAX = @rkppl begin
    mu ~ Normal(0, 5)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
    @plate for i in 1:n
        yrep[i] ~ Normal(mu, sigma)
    end
    ahead ~ Normal(mu, sigma)
    fresh .~ Normal.(mu .+ x, sigma)
    counted[1:m] .~ Normal.(mu, 1)
    g ~ keyed_jax_effect(mu, 1.5)
end
# Members of ragged lengths, drawn from the data and their keys alone.
const KEYED_JAX_MEMBERS = @rkppl begin
    @plate for i in eachindex(m)
        w[i] .~ Normal.(m[i], 1)
    end
end
const KEYED_JAX_ROWS = @rkppl begin
    mu[1:2] .~ Normal.(0, 1)
    y .~ Normal.(mu[1] .+ mu[2] .* x, 1)
    eachrow(B[1:n, 1:2]) .~ MvNormalCholesky(mu, F)
end
const KEYED_JAX_STUDENT_ROWS = @rkppl begin
    mu[1:2] .~ Normal.(0, 1)
    y .~ Normal.(mu[1] .+ mu[2] .* x, 1)
    eachrow(B[1:n, 1:2]) .~ MvTDistCholesky(nu, mu, F)
end
# The length of `v` is computed from a parameter.
const KEYED_JAX_RUNTIME = @rkppl begin
    sigma ~ Exponential(1)
    y .~ Normal.(0, sigma)
    k = Int(ceil(3 * sigma))
    v .~ Normal.(fill(0.0, k), 1)
    ahead ~ Normal(0, sigma)
end

@testset "a keyed JAX module draws what the native query draws" begin
    raw = (; n = 2, m = 3, x = [0.5, 1.0, 1.5], y = [0.3, 1.1, 0.8])
    fit = KEYED_JAX(; n = raw.n, m = raw.m, x = raw.x) | (; y = raw.y)
    q = prepare_generated(fit; keyed = true)
    sites = first.(keyed_sites(q))
    @test Set(sites) == Set([:yrep, :ahead, :fresh, :counted, Symbol("g.e")])
    src = jax_source(q)
    @test src isa JAXSource
    @test occursin("KEYED_SITES = {" * join(("\"$s\": \"$k\"" for (s, k) in keyed_sites(q)),
        ", ") * "}", string(src))
    u = unconstrain(build_kernel(fit).layout, (; mu = 0.5, sigma = 0.4))
    draw_keys = Dict(:yrep => [101, 102], :ahead => 7, :fresh => 9, :counted => 11,
        Symbol("g.e") => 13)
    positions = (3, 1_000_003)
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        jaxed = keyed_jax(src, raw, u,
            [(getindex.(Ref(draw_keys), sites)..., p) for p in positions])
        for (p, j) in zip(positions, jaxed)
            native = q(u, draw_keys, p)
            for name in (:yrep, :ahead, :fresh, :counted)
                @test getproperty(j, name) ≈ getproperty(native, name) rtol = 1e-13
            end
            @test j.g.e ≈ native.g.e rtol = 1e-13
        end
        # A member draws from the data and its own key, its rows padded.
        m = [[0.1, 0.2], [0.5], [1.0, 2.0, 3.0]]
        qm = prepare_generated(KEYED_JAX_MEMBERS(; m); keyed = true)
        jm = only(keyed_jax(jax_source(qm), (; m), Float64[], [([4, 5, 6], 2)]))
        @test jm.w_lengths == [2, 1, 3]
        @test all(jm.w[i, 1:length(r)] ≈ r for (i, r) in
            enumerate(qm(Float64[], (; w = [4, 5, 6]), 2).w))
        # The cut does not leave the keys held as data: C++ still takes them.
        @test cpp_source(qm; name = :w) isa String
    end
end

@testset "keyed JAX draws preserve each member's matrix shape and values" begin
    z, v = Symbol("members.group.z"), Symbol("members.group.v")
    keys = Dict(z => [11, 12], v => [21, 22])
    for n in (3, 0)
        raw = (; x = [zeros(n), zeros(2)], widths = [1, 2])
        q = prepare_generated(KeyedFixtures.SIZED_MEMBERS(; raw...); keyed = true)
        src = jax_source(q)
        @test src isa JAXSource
        if !rk_jax_available()
            @test_skip "RK_JAX_PYTHON not set"
            continue
        end
        given = (map(s -> keys[first(s)], keyed_sites(q))..., 5)
        group = only(keyed_jax(src, raw, Float64[], [given])).members.group
        native = q(Float64[], keys, 5).members.group
        values, shapes = group.z
        @test shapes == [n 1; 2 2]
        @test group.v_lengths == [n, 2]
        for i in eachindex(native.z)
            # Only the prefix belongs to this member, even for an empty matrix.
            @test values[i, 1:length(native.z[i])] ≈ vec(native.z[i]) rtol = 1e-13
            @test group.v[i, 1:length(native.v[i])] ≈ native.v[i] rtol = 1e-13
        end
    end
end

@testset "keyed eachrow rows and retained rows in JAX" begin
    F = [1.0 0.0; 0.6 0.8]
    raw = (; n = 3, x = [0.0, 1.0, 2.0], F, y = [0.3, 1.1, 2.2])
    fit = KEYED_JAX_ROWS(; n = 3, x = raw.x, F) | (; y = raw.y)
    u = unconstrain(build_kernel(fit).layout, (; mu = [0.1, 0.5]))
    fitted = [0.4 -0.5; -1.0 0.3; 1.2 0.8]
    q = prepare_generated(fit, (:B,); keyed = true)
    qr = prepare_generated(fit, (:B,); keyed = true, retained = (:B,))
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        @test only(keyed_jax(jax_source(q), raw, u, [([31, 32, 33], 1)])).B ≈
            q(u, (; B = [31, 32, 33]), 1).B rtol = 1e-13
        cases = (([1, 2, 0], [1]), ([2, 0, 1], [2]), ([1, 2, 3], Int[]), ([3, 1, 0], [2, 1]))
        jaxed = keyed_jax(jax_source(qr), raw, u,
            [([31, 32, 33], fitted, rows, columns, 5) for (rows, columns) in cases])
        for ((rows, columns), j) in zip(cases, jaxed)
            native = qr(u, (; B = [31, 32, 33]), 5; retained = (; B = RetainedRows(fitted,
                [i == 0 ? missing : i for i in rows], columns))).B
            @test j.B ≈ native rtol = 1e-13
            # Retained columns are the fitted values.
            for (i, r) in enumerate(rows)
                r == 0 || @test j.B[i, columns] == fitted[r, columns]
            end
        end
    end
end

@testset "keyed Student-t rows and retained rows in JAX" begin
    F = [1.0 0.0; 0.6 0.8]
    fitted, weights = [0.4 -0.5; -1.0 0.3; 1.2 0.8], [0.5, 2.0, 1.3]
    # `nu` below 2 takes the Gamma draw's branch for shapes below 1.
    for nu in (5.0, 0.7)
        raw = (; n = 3, x = [0.0, 1.0, 2.0], F, nu, y = [0.3, 1.1, 2.2])
        fit = KEYED_JAX_STUDENT_ROWS(; n = 3, x = raw.x, F, nu) | (; y = raw.y)
        u = unconstrain(build_kernel(fit).layout, (; mu = [0.1, 0.5]))
        q = prepare_generated(fit, (:B,); keyed = true)
        qr = prepare_generated(fit, (:B,); keyed = true, retained = (:B,))
        whole, retaining = jax_source(q), jax_source(qr)
        @test whole isa JAXSource && retaining isa JAXSource
        if !rk_jax_available()
            @test_skip "RK_JAX_PYTHON not set"
        else
            @test only(keyed_jax(whole, raw, u, [([31, 32, 33], 1)])).B ≈
                q(u, (; B = [31, 32, 33]), 1).B rtol = 1e-12
            cases = (([1, 2, 0], [1]), ([2, 0, 1], [2]), ([1, 2, 3], Int[]), ([3, 1, 0], [2, 1]))
            jaxed = keyed_jax(retaining, raw, u,
                [([31, 32, 33], fitted, rows, columns, weights, 5) for (rows, columns) in cases])
            for ((rows, columns), j) in zip(cases, jaxed)
                native = qr(u, (; B = [31, 32, 33]), 5; retained = (; B = RetainedRows(fitted,
                    [i == 0 ? missing : i for i in rows], columns; weights))).B
                @test j.B ≈ native rtol = 1e-12
                for (i, r) in enumerate(rows)
                    r == 0 || @test j.B[i, columns] == fitted[r, columns]
                end
            end
        end
    end
end

@testset "a keyed draw whose length the program computes is refused by its site" begin
    # refused (todo 1k5k90y): JAX traces a draw at a static length, so a
    # runtime-integer-length site has no translation; the refusal names it.
    fit = KEYED_JAX_RUNTIME() | (; y = [0.3, 1.1])
    q = prepare_generated(fit, (:v, :ahead); keyed = true)
    message = try
        jax_source(q)
        ""
    catch e
        e isa JAXEmissionError || rethrow()
        e.message
    end
    @test startswith(message, "keyed draw at `v`: an array whose length depends on data")
    @test occursin("JAX draws only at a static length", message)
    @test !occursin("`ahead`", message)
    # The other site translates, and the C++ entry draws `v`.
    @test jax_source(prepare_generated(fit, (:ahead,); keyed = true)) isa JAXSource
    @test cpp_source(prepare_generated(fit, (:v,); keyed = true); name = :v) isa String
end

@rkppl keyed_jax_noise(s0) = begin
    tau ~ LogNormal(0, 1)
    scale = s0 * tau
    scale
end
const KEYED_JAX_CUT = @rkppl begin
    sigma ~ keyed_jax_noise(s0)
    rho ~ Uniform(lo, hi)
    k ~ LogNormal(0, 1)
    eta = rho .* x .+ k
    y .~ Normal.(eta, sigma)
end

@testset "jax_source(built, plan; have): given values follow `u`" begin
    raw = (; x = [0.1, 0.5, 0.9], lo = 0.1, hi = 2.0, s0 = 0.7, y = [1.2, 1.9, 2.4])
    bound = KEYED_JAX_CUT(; x = raw.x, lo = raw.lo, hi = raw.hi, s0 = raw.s0) | (; y = raw.y)
    built = build_kernel(bound)
    u = [-0.3, 0.1, 0.4]
    tau = Symbol("sigma.tau")
    cuts = ((:k,) => 1.3, (tau,) => 1.3, (:eta,) => [0.2, 0.4, 0.6])
    sources = [jax_source(built, bound; have) for (have, _) in cuts]
    # A submodel's value takes a Python name, which `INPUTS` lists.
    @test occursin("INPUTS = (\"unconstrained\", \"sigma_tau\", ", string(sources[2]))
    @test occursin("def log_density(unconstrained: ArrayLike, k: ArrayLike, **prepared", string(sources[1]))
    if !rk_jax_available()
        @test_skip "RK_JAX_PYTHON not set"
    else
        for ((have, value), src) in zip(cuts, sources)
            for (name, query) in (("log_density", :sampler), ("log_prior", :prior))
                @test only(keyed_jax(src, raw, u, [(value,)]; name)) ≈
                    prepare_query(built, bound, query; have)(u, value) rtol = 1e-13
            end
        end
    end
    # refused as `cpp_source(built, plan; have)` refuses (decision `0x3xoxd`).
    @test_throws r"\[jax\] `have` names `x`, which comes from the data" jax_source(built, bound;
        have = (:x,))
    @test_throws r"\[jax\] `have` names `k` twice" jax_source(built, bound; have = (:k, :k))
    @test_throws r"\[jax\] `have` names `nope`, which is not a value" jax_source(built, bound;
        have = (:nope,))
end
