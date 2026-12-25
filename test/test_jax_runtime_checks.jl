module JAXRuntimeChecks
using ReactiveKernels, ReactiveKernelsPPL, Test
using ReactiveKernelsJAX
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

end
