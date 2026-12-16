module TruncatedInvalidParameterTests
using Test, Distributions, ReactiveKernels, ReactiveKernelsPPL, Enzyme
using DifferentiationInterface: AutoEnzyme

# A law whose sampled parameter lies outside its domain rejects the point: its
# log density is -Inf with a zero slope (ReactiveKernelsDistributionKernels
# 0.1.29 and 0.1.31). A truncated law keeps that rejection. Its mass reads the
# law's tails, which keep their standalone behaviour at such a parameter
# (decision 0ltkp6f): a `DomainError`, which `SamplerQuery` passes on and which
# ended a fit, or a zero mass, whose `-Inf + Inf` made the density NaN. So the
# mass is not evaluated where the law's density is already -Inf: for a scalar
# prior, a declared array's prior, a scan step and an observation. At a valid
# parameter the value and gradient are the truncated law's.

const BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)

# Built and prepared once, at `valid` for `name`; every other coordinate is 0:
# the centre of an interval, or one above a lower bound.
function _sampler(plan, name, valid)
    built = build_kernel(plan)
    offset = only(e for e in built.layout.entries if e.name === name).offset
    point(value) = (u = zeros(built.layout.total); u[offset] = value; u)
    q = prepare_sampler(built, plan, point(valid); backend = BACKEND)
    return (; q, point, offset)
end

function _evaluate(s, value)
    u = s.point(value)
    g = fill(NaN, length(u))
    v, _ = sampler_value_and_gradient!(s.q, g, u)
    return (; u, density = s.q(u), value = v, gradient = g)
end

function _central_difference(q, u; h = 1e-6)
    map(eachindex(u)) do i
        step = h .* (eachindex(u) .== i)
        (q(u .+ step) - q(u .- step)) / 2h
    end
end

function _check(s, valid, invalid)
    r = _evaluate(s, valid)
    @test isfinite(r.density)
    @test r.value ≈ r.density
    @test r.gradient ≈ _central_difference(s.q, r.u) rtol = 1e-5
    for value in invalid
        r = _evaluate(s, value)
        @test r.density == -Inf
        @test r.value == -Inf
        @test all(isfinite, r.gradient)
        # Only the parameter's own Normal(0, 1) prior contributes here.
        @test r.gradient[s.offset] ≈ -value
    end
end

@testset "truncated scalar prior at an invalid law parameter" begin
    # Observe a child of x so the model fits x under the truncated prior.
    for (lo, hi) in ((0.5, 3.0), (0.5, Inf))
        chi = @rkppl begin
            nu ~ Normal(0, 1)
            x ~ truncated(Chi(nu), lo, hi)
            seen ~ Normal(x, 1.0)
        end
        # nu = -1 and -3 threw a DomainError from the tails; nu = 0 gave NaN.
        _check(_sampler(chi(; lo, hi) | (; seen = 1.75), :nu, 1.5), 1.5, (-1.0, -3.0, 0.0))
    end
    weibull_scale = @rkppl begin
        theta ~ Normal(0, 1)
        x ~ truncated(Weibull(2.0, theta), 0.5, 3.0)
        seen ~ Normal(x, 1.0)
    end
    s = _sampler(weibull_scale() | (; seen = 1.75), :theta, 1.5)
    _check(s, 1.5, (-0.5, 0.0))
    # Independently: x = 1.75 at the interval's centre, whose logistic
    # Jacobian there is log((3 - 0.5) / 4).
    let theta = 1.5, x = 1.75
        z(b) = (b / theta)^2
        mass = log(exp(-z(0.5)) - exp(-z(3.0)))
        expected = -theta^2 / 2 - log(2pi) / 2 + log(2 / theta) + log(x / theta) -
            z(x) - mass + log(2.5 / 4) + logpdf(Normal(x, 1.0), 1.75)
        @test s.q(s.point(theta)) ≈ expected
    end
    weibull_shape = @rkppl begin
        k ~ Normal(0, 1)
        x ~ truncated(Weibull(k, 1.0), 0.5, 3.0)
        seen ~ Normal(x, 1.0)
    end
    _check(_sampler(weibull_shape() | (; seen = 1.75), :k, 1.5), 1.5, (-0.5,))
    inverse_gamma_shape = @rkppl begin
        a ~ Normal(0, 1)
        x ~ truncated(InverseGamma(a, 1.0), 0.5, 3.0)
        seen ~ Normal(x, 1.0)
    end
    _check(_sampler(inverse_gamma_shape() | (; seen = 1.75), :a, 1.5), 1.5, (-0.5,))
    inverse_gamma_scale = @rkppl begin
        s ~ Normal(0, 1)
        x ~ truncated(InverseGamma(2.0, s), 0.5, 3.0)
        seen ~ Normal(x, 1.0)
    end
    _check(_sampler(inverse_gamma_scale() | (; seen = 1.75), :s, 1.5), 1.5, (-0.5,))
end

@testset "truncated declared-array prior at an invalid law parameter" begin
    weibull = @rkppl begin
        k ~ Normal(0, 1)
        x[1:n] .~ truncated.(Weibull.(k, 1.0), 0.5, 3.0)
        y .~ Normal.(x, 1.0)
    end
    for n in (3, 17)
        plan = weibull(; n) | (; y = fill(1.75, n))
        _check(_sampler(plan, :k, 1.5), 1.5, (-0.5,))
    end
    chi = @rkppl begin
        nu ~ Normal(0, 1)
        x[1:3] .~ truncated.(Chi.(nu), 0.5, Inf)
        y .~ Normal.(x, 1.0)
    end
    _check(_sampler(chi() | (; y = ones(3)), :nu, 1.5), 1.5, (-1.0, 0.0))
end

@testset "truncated scan step at an invalid law parameter" begin
    model = @rkppl begin
        k ~ Normal(0, 1)
        @scan begin
            h[1] ~ Exponential(1.0)
            for t in 2:T
                h[t] ~ truncated(Weibull(k, h[t - 1]), 0.1, 5.0)
            end
        end
        y .~ Normal.(h, 1.0)
    end
    _check(_sampler(model(; T = 4) | (; y = ones(4)), :k, 1.5), 1.5, (-0.5,))
end

@testset "truncated observation at an invalid law parameter" begin
    weibull_scale = @rkppl begin
        theta ~ Normal(0, 1)
        y .~ truncated.(Weibull.(2.0, theta), 0.5, 3.0)
    end
    weibull_plan = weibull_scale() | (; y = [1.0, 1.5])
    _check(_sampler(weibull_plan, :theta, 1.5), 1.5, (-0.5, 0.0))
    # `_normalized_density`'s lazy guard keeps the observation's predictive law
    # and parameters readable (`_endpoint_density`).
    let built = build_kernel(weibull_plan)
        pq = prepare_predictive(built, weibull_plan)
        @test length(predictive_laws(pq, [1.5]).y) == 2
        oq = prepare_query(built, weibull_plan, :observations)
        obs = Base.invokelatest(oq, [1.5]).y
        @test obs.shape == 2.0 && obs.scale ≈ 1.5
    end
    weibull_shape = @rkppl begin
        k ~ Normal(0, 1)
        y .~ truncated.(Weibull.(k, 1.0), 0.5, 3.0)
    end
    _check(_sampler(weibull_shape() | (; y = [1.0, 1.5]), :k, 1.5), 1.5, (-0.5, 0.0))
    student_t = @rkppl begin
        nu ~ Normal(0, 1)
        y .~ truncated.(StudentT.(nu, 0.0, 1.0), 0.5, 3.0)
    end
    _check(_sampler(student_t() | (; y = [1.0, 1.5]), :nu, 3.0), 3.0, (-1.0, 0.0))
    inv_gauss = @rkppl begin
        mu ~ Normal(0, 1)
        y .~ truncated.(InverseGaussian.(mu, 1.0), 0.5, 3.0)
    end
    _check(_sampler(inv_gauss() | (; y = [1.0, 1.5]), :mu, 1.5), 1.5, (-0.5, 0.0))
    # Conditioned truncated priors (no response lowering required for prior-only
    # families such as Chi) keep the lazy guard under `_conditioned_support_guard`.
    chi_scalar = @rkppl begin
        nu ~ Normal(0, 1)
        x ~ truncated(Chi(nu), 0.5, Inf)
    end
    _check(_sampler(chi_scalar() | (; x = 1.0), :nu, 1.5), 1.5, (-1.0, -3.0, 0.0))
    chi_array = @rkppl begin
        nu ~ Normal(0, 1)
        x[1:2, 1:2] .~ truncated.(Chi.(nu), 0.5, Inf)
    end
    _check(_sampler(chi_array() | (; x = [1.0 1.5; 1.2 1.8]), :nu, 1.5), 1.5, (-1.0, 0.0))
end

end
