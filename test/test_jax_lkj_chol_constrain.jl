module JAXCompactLKJTests
using ReactiveKernels, ReactiveKernelsPPL, Test
using ReactiveKernelsJAX
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

@kernel function compact_factor(segment, channels)
    factor = lkj_chol_constrain(segment, length(channels))
    return factor
end

@kernel function guarded_sum(segment, k, active)
    total = active ? sum(lkj_chol_constrain(segment, k)) : 0.0
    return total
end

# Give the same exported function several shapes. Use a weighted sum so
# the pullback visits both the diagonal and every off-diagonal entry.
function write_cases(io)
    native = prepare(compact_factor)
    println(io, "import numpy as np\ncases = []")
    for k in (1, 2, 4, 8)
        u = k == 2 ? [0.2] : 0.2 .* cos.(1:(k * (k - 1) ÷ 2))
        L = native(u, collect(1:k))
        w = reshape(sin.(1:k^2), k, k)
        g = rk_fd_gradient(x -> sum(w .* lkj_chol_constrain(x, k)), u)
        println(io, "cases.append((", join(_rk_py_input.((u, L, w, g)), ", "), "))")
    end
end

@testset "standalone LKJ Cholesky factor" begin
    src = jax_source(compact_factor; have = (:segment, :channels), functions = (evaluate = :factor,),
        types = (; segment = Vector{Float64}, channels = Vector{Int}))
    guarded = jax_source(guarded_sum; have = (:segment, :k, :active), want = :total,
        types = (; segment = Vector{Float64}, k = Int, active = Bool))
    @test count("def _ppl_lkj_rows(", src.text) == 1
    if rk_jax_available()
        mktempdir() do dir
            path = joinpath(dir, "factor.py")
            write(path, src)
            guarded_path = joinpath(dir, "guarded.py")
            write(guarded_path, guarded)
            cases = joinpath(dir, "cases.py")
            open(write_cases, cases, "w")
            check = raw"""
import jax, jax.numpy as jnp, numpy as np, runpy, sys
f = runpy.run_path(sys.argv[1])["evaluate"]
guarded = jax.jit(jax.value_and_grad(runpy.run_path(sys.argv[3])["kernel"]))
def score(u, channels, w):
    L = f(u, channels)
    return jnp.sum(w * L), L
pullback = jax.value_and_grad(score, has_aux=True)
evaluate = jax.jit(pullback)
traces = []
for u, L, w, g in runpy.run_path(sys.argv[2])["cases"]:
    channels = np.arange(len(L))
    (_, actual), grad = evaluate(u, channels, w)
    np.testing.assert_allclose(actual, L, rtol=2e-13, atol=1e-15)
    np.testing.assert_allclose(guarded(u, len(L), True)[0], L.sum(), rtol=2e-13)
    np.testing.assert_allclose(grad, g, rtol=1e-7, atol=2e-9)
    if len(L) > 2:
        trace = str(jax.make_jaxpr(pullback)(u, channels, w))
        traces.append(trace.count("cumsum["))
assert traces[0] == traces[1] > 0, traces

# tanh has saturated. Check both representable remainders and true underflow.
tail = jax.jit(jax.value_and_grad(lambda x: f(x, np.arange(2))[1, 1]))
for x in (-34.4, 34.4, 1000.):
    y, dy = tail(np.array([x]))
    expected = 0. if x == 1000. else 1. / np.cosh(x)
    np.testing.assert_allclose([y, dy[0]], [expected, -np.tanh(x) * expected], rtol=1e-13)

for n, k in ((0, 0), (1, 3), (2, 2)):
    # Tracing a skipped call must neither scatter invalid rows nor raise.
    y, dy = guarded(np.ones(n), k, False)
    assert y == 0
    np.testing.assert_array_equal(dy, np.zeros(n))
    try:
        jax.jit(f)(np.zeros(n), np.arange(k)).block_until_ready()
    except ValueError as exc:
        assert "LKJ" in str(exc), exc
    else:
        raise AssertionError((n, k))
"""
            @test success(pipeline(`$RK_JAX_PYTHON -c $check $path $cases $guarded_path`; stderr))
        end
    else
        @test_skip false
    end
end
end
