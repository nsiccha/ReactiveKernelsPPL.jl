module JAXRuntimeChecks
using ReactiveKernels, ReactiveKernelsPPL, Test
using ReactiveKernelsJAX
import Distributions as D
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

# The arithmetic stays finite even on a failed check.
@traceable function checked_location(a)
    a < 2 || throw(ArgumentError("location must be below two"))
    return a
end

const MODEL = @rkppl begin
    a ~ Normal(0, 1)
    mu = checked_location(a)
    y .~ Normal.(mu, 1)
end

# The shapes are values of the trial point, so a failed check of one rejects the
# point: a numerical failure, which needs the JAX fork in every other mode.
const SHAPES = @rkppl begin
    a ~ Exponential(1)
    b ~ Exponential(1)
    k .~ D.BetaBinomial.(n, a, b)
end

@testset "JAX checks apply per chain and only to densities" begin
    y = [0.25, -0.5]
    plan = MODEL() | (; y)
    built = build_kernel(plan)
    native = prepare_query(built, plan, :sampler)
    good = native([0.5])
    @test isfinite(good)
    @test_throws "location must be below two" native([3.0])

    values = (:mu,)
    default = jax_source(built, plan; values)
    @test default.text == jax_source(built, plan; values, runtime_checks = :raise).text
    @test_throws ArgumentError jax_source(built, plan; runtime_checks = :quiet)
    device = jax_source(built, plan; values, runtime_checks = :nan)
    @test occursin("def explain(", device.text)
    longer = MODEL() | (; y = repeat(y, 8))
    @test jax_source(built, longer; values, runtime_checks = :nan).text == device.text

    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "device.py"), device)
            write(joinpath(dir, "default.py"), default)
            path = joinpath(dir, "check.py")
            write(path, """
                import device, default
                import jax, numpy as np

                y = np.array($(_rk_py(y)))
                p = device.prepare_data(y=y)
                ref = default.prepare_data(y=y)
                points = np.array([[0.5], [3.0], [-0.75]])
                batch = jax.vmap(jax.value_and_grad(lambda u: device.log_density(u, **p)))
                assert not jax.make_jaxpr(batch)(points).effects
                lowered = jax.jit(batch).lower(points)
                assert 'callback' not in lowered.as_text().lower()
                v, g = map(np.asarray, lowered.compile()(points))
                assert np.isnan(v[1]), v
                np.testing.assert_allclose(v[0], $good, rtol=1e-12)
                for i in [0, 2]:
                    value, grad = jax.value_and_grad(default.log_density)(points[i], **ref)
                    np.testing.assert_allclose(v[i], value, rtol=1e-12)
                    np.testing.assert_allclose(g[i], grad, rtol=1e-12)
                assert device.explain(device.log_density, points[0], **p) is None
                bad = points[1]
                assert np.isnan(device.log_likelihood(bad, **p))
                assert np.isfinite(device.log_prior(bad, **p))
                assert device.log_jacobian(bad, **p) == 0
                for f in (lambda: default.log_density(bad, **ref),
                          lambda: device.explain(device.log_density, bad, **p),
                          lambda: device.constrain(bad, **p)):
                    try:
                        jax.block_until_ready(f())
                        jax.effects_barrier()
                    except Exception as exc:
                        assert 'location must be below two' in str(exc), exc
                    else:
                        raise AssertionError('missing location failure')
                """)
            @test success(pipeline(`$RK_JAX_PYTHON $path`; stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

@testset "JAX checks only on request run on a released JAX" begin
    n, k = fill(6, 4), [0, 1, 3, 2]
    plan = SHAPES(; n) | (; k)
    built = build_kernel(plan)
    good = [0.3, -0.2]
    native = prepare_query(built, plan, :sampler)(good)
    default = jax_source(built, plan)
    request = jax_source(built, plan; runtime_checks = :debug_check)
    @test occursin("has_error", default.text)
    @test !occursin("has_error", request.text)
    @test occursin("checkify.debug_check(", request.text)

    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "default.py"), default)
            write(joinpath(dir, "request.py"), request)
            path = joinpath(dir, "check.py")
            write(path, """
                import importlib
                import jax, numpy as np
                from jax.experimental import checkify

                import default
                data = dict(n=np.array($(_rk_py(n))), k=np.array($(_rk_py(k))))
                good, bad = np.array($(_rk_py(good))), np.array([-800.0, 0.0])
                p = default.prepare_data(**data)
                value, grad = jax.value_and_grad(default.log_density)(good, **p)
                assert default.log_density(bad, **p) == -np.inf

                # What a released JAX lacks: the default module refuses it.
                del checkify.Error.has_error
                try:
                    importlib.reload(default)
                except ImportError:
                    pass
                else:
                    raise AssertionError('the default module needs no JAX fork')

                import request
                p = request.prepare_data(**data)
                density = lambda u: request.log_density(u, **p)
                v, g = jax.jit(jax.value_and_grad(density))(good)
                np.testing.assert_allclose(v, $native, rtol=1e-12)
                np.testing.assert_allclose(v, value, rtol=1e-12)
                np.testing.assert_allclose(g, grad, rtol=1e-12)
                # A failed check goes unnoticed, and is there on request.
                jax.block_until_ready(jax.jit(density)(bad))
                jax.effects_barrier()
                checked = jax.jit(checkify.checkify(density))
                assert checked(good)[0].get() is None
                assert 'distribution parameter must be' in checked(bad)[0].get()
                """)
            @test success(pipeline(`$RK_JAX_PYTHON $path`; stdout, stderr))
        end
    else
        @test_skip "RK_JAX_PYTHON not set"
    end
end

end
