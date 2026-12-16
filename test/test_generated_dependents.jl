module GeneratedDependentsTests
using Test, Distributions, ReactiveKernelsPPL

@testset "only outputs that need the omitted draw" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        ya ~ Normal(a, 1)
        b ~ Normal(a, 1)
        before = 2 * b
        yb ~ Normal(b, 1)
        after = 2 * yb
        gain ~ Exponential(1)
        from_b = gain * b
        from_yb = gain * yb
    end
    fit = m() | (; ya = 0.25)
    target = m() | (; ya = 0.25, yb = 0.5)
    @test authored_roles(fit) == (; observed = [:ya], fitted = [:a],
        generated = [:b, :before, :yb, :after, :gain, :from_b, :from_yb], unreached = Symbol[])
    @test authored_roles(target) == (; observed = [:ya, :yb], fitted = [:a, :b],
        generated = [:gain, :from_b, :from_yb], unreached = [:before, :after])
    @test generated_dependents(fit, :yb) == [:after, :from_yb]
    @test generated_dependents(fit, :b) == [:before, :yb, :after, :from_b, :from_yb]
    @test generated_dependents(fit, (:yb, :gain)) == [:after, :from_b, :from_yb]
    @test generated_dependents(fit, [:gain, :yb, :b, :gain]) ==
        [:before, :after, :from_b, :from_yb]
    @test generated_dependents(target, :gain) == [:from_b, :from_yb]
    @test generated_dependents(fit, ()) == Symbol[]
    for name in (:ya, :a, :after, :unknown)
        @test_throws "`$name` is not a generated sampled site" generated_dependents(fit, (:yb, name))
    end
    @test_throws ArgumentError generated_dependents(target, :yb)
end

@rkppl component(mu) = begin
    z ~ Normal(mu, 1)
    return 2 * z
end

@testset "submodel names and chains through a second draw" begin
    m = @rkppl begin
        left ~ component(1)
        right ~ component(2)
        delta = left - right
        center = 2 * delta
        next ~ Normal(center, 1)
        total = next + left
        isolated ~ Normal(0, 1)
    end
    bound = m()
    l, r = Symbol("left.z"), Symbol("right.z")
    @test generated_dependents(bound, l) == [:left, :delta, :center, :next, :total]
    @test generated_dependents(bind_data(bound), r) == [:right, :delta, :center, :next, :total]
    @test generated_dependents(bound, (r, l)) == [:left, :right, :delta, :center, :next, :total]
    @test isempty(generated_dependents(bound, :isolated))
    @test_throws ArgumentError generated_dependents(bound, :z)
end

@testset "plate locals keep their scope and reading a shared output only goes forward" begin
    m = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(x)
            tmp = a * x[i]
            left[i] = tmp
        end
        @plate for i in eachindex(x)
            tmp = b * x[i]
            right[i] = tmp
        end
        combined = left + right
    end
    for x in (Float64[], [1.0, 2.0], zeros(1000))
        p = m(; x)
        @test generated_dependents(p, :a) == [:left, :combined]
        @test generated_dependents(p, :b) == [:right, :combined]
    end
end

@testset "recurrences and other draws need no running generator" begin
    m = @rkppl begin
        drift ~ Normal(0, 1)
        @scan begin
            h[1] ~ Normal(drift, 1)
            for t in 2:T
                h[t] ~ Normal(h[t-1] + drift, 1)
            end
        end
        y .~ Normal.(h, 1)
        total = sum(y)
    end
    p = m(; T = 4)
    @test generated_dependents(p, :drift) == [:h, :y, :total]
    @test generated_dependents(p, :h) == [:y, :total]
    # Flat has no sampling law, so a query that prepared draws would fail.
    improper = @rkppl begin
        z ~ Flat()
        doubled = 2 * z
    end
    @test generated_dependents(improper(), :z) == [:doubled]
end
end
