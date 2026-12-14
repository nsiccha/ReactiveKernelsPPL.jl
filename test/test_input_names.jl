module InputNameTests

using ReactiveKernelsPPL, Test

# Plan records carry tags (`:none` evidence, a law's `:gamma`), labels
# (`:y_resp`, `:x_term`) and keyword names beside the model names they read. An
# input may have any of those names. Every check below binds one program under
# such a name and under `past`, which no record holds, and expects the same.

summed(x, m) = x .+ sum(m)
rename(ex, name) = ex === :INPUT ? name :
    ex isa Expr ? Expr(ex.head, map(a -> rename(a, name), ex.args)...) : ex

function bound(program, name, value, data)
    all = merge(data, NamedTuple{(name,)}((value,)))
    plan = lower_rkppl(rename(program, name), all; conditioned = (:y,), mod = @__MODULE__)
    return bind_data(plan, all)
end
function density(plan)
    built = build_kernel(plan)
    u = [0.2 * cos(i) for i in 1:built.layout.total]
    return Base.invokelatest(prepare_query(built, plan, :sampler), u)
end
binds(args...) = bound(args...) isa StructuralPlan

const Y5 = (; y = [0.1, -0.4, 0.3, 0.8, -0.2])

@testset "an unused input binds whatever its name" begin
    cases = [
        "one law" => (quote
            a ~ Normal(0.0, 1.0)
            y .~ Normal.(a, 1.0)
        end, Y5, (:none, :normal, :y_resp, :y_eta_value)),
        "scalar laws" => (quote
            a ~ Normal(0.0, 1.0)
            s ~ Gamma(2.0, 1.0)
            t ~ Exponential(1.0)
            b ~ Beta(2.0, 2.0)
            y .~ Normal.(a + b, s + t)
        end, Y5, (:none, :normal, :gamma, :exponential, :beta)),
        "supports" => (quote
            a ~ truncated(Normal(0.0, 1.0), 0.0, Inf)
            b ~ restricted(Normal(0.0, 1.0), 0.0, Inf)
            y .~ Normal.(a + b, 1.0)
        end, Y5, (:truncated, :restricted, :restricted_half, :positive)),
        "predictor terms" => (quote
            a ~ Normal(0.0, 1.0)
            b ~ Normal(0.0, 1.0)
            mu = a .+ b .* x
            y .~ Normal.(mu, 1.0)
        end, merge(Y5, (; x = collect(1.0:5.0))),
            (:none, :Intercept, :intercept, :x_term, :y_resp)),
        "group effects" => (quote
            a ~ Normal(0.0, 1.0)
            z[levels(g)] .~ Normal.(0.0, 1.0)
            y .~ Normal.(a .+ z[g], 1.0)
        end, merge(Y5, (; g = ["u", "v", "u", "v", "u"])),
            (:none, :normal, :levels, :g_term, :Intercept)),
        "censored response" => (quote
            a ~ Normal(0.0, 1.0)
            y .~ censored.(Normal.(a, 1.0), -0.5, Inf)
        end, Y5, (:none, :censored)),
        "latent plate" => (quote
            a ~ Normal(0.0, 1.0)
            s ~ Gamma(2.0, 1.0)
            @plate for i in eachindex(y)
                z[i] ~ Normal(a, s)
                y[i] ~ Normal(z[i], 1.0)
            end
        end, Y5, (:none, :normal, :gamma, :z_lat, :y_resp)),
        "simplex" => (quote
            w ~ Dirichlet([1.0, 1.0, 1.0])
            y .~ Normal.(w[1], 1.0)
        end, Y5, (:none, :simplex_dirichlet)),
        "simplex in each cell" => (quote
            @plate for i in eachindex(y)
                w[i] ~ Dirichlet(alpha)
                y[i] ~ Normal(w[i][1], 1.0)
            end
        end, merge(Y5, (; alpha = [1.0, 2.0, 3.0])), (:none, :shared, :cells)),
        "recurrence" => (quote
            @scan begin
                h[1] ~ Normal(0.0, 1.0)
                for t in 2:T
                    h[t] ~ Normal(h[t - 1], 1.0)
                end
            end
            y .~ Normal.(h, 1.0)
        end, merge(Y5, (; T = 5)), (:none, :normal, :sample)),
        "keyword" => (quote
            a ~ Normal(0.0, 1.0)
            c = sum(M; dims = 1)
            y .~ Normal.(a + c[1], 1.0)
        end, merge(Y5, (; M = ones(2, 3))), (:none, :dims)),
    ]
    for (title, (program, data, names)) in cases
        @testset "$title" begin
            # Neither five rows nor one: no observation axis accepts it.
            @test binds(program, :past, [1.0, 2.0], data)
            for name in names
                @test binds(program, name, [1.0, 2.0], data)
            end
        end
    end
end

@testset "a whole-value input keeps its shape whatever its name" begin
    program = quote
        scale ~ Normal(0.0, 1.0)
        Y = summed(x .* exp(scale), INPUT)
        y .~ Normal.(Y, 1.0)
    end
    for value in (zeros(0, 3), fill(0.25, 2, 3), fill(-0.25, 1, 3), Float64[])
        n = value isa Matrix ? 9 : 4
        data = (; x = collect(range(0.1, 1.0; length = n)), y = zeros(n))
        scale = 0.2 * cos(1)
        z = data.x .* exp(scale) .+ sum(value)
        expected = -(n + 1) * log(2pi) / 2 - scale^2 / 2 - sum(abs2, z) / 2
        for name in (:past, :none, :normal, :y_resp)
            @test density(bound(program, name, value, data)) ≈ expected
        end
    end
end

@testset "a row operand still needs the response's rows whatever its name" begin
    program = quote
        a ~ Normal(0.0, 1.0)
        b ~ Normal(0.0, 1.0)
        y .~ Normal.(a .+ b .* INPUT, 1.0)
    end
    x = collect(1.0:5.0)
    expected = density(bound(program, :past, x, Y5))
    for name in (:past, :none, :normal, :Intercept, :intercept, :y_resp)
        @test_throws ContractValidationError bound(program, name, [1.0, 2.0], Y5)
        @test density(bound(program, name, x, Y5)) == expected
    end
end

@testset "a grouping column and a response can have a tag's name" begin
    groups = quote
        z[levels(INPUT)] .~ Normal.(0.0, 1.0)
        y .~ Normal.(z[INPUT], 1.0)
    end
    labels = ["u", missing, "u", "v", missing]
    expected = density(bound(groups, :past, labels, Y5))
    for name in (:none, :normal)
        @test density(bound(groups, name, labels, Y5)) == expected
    end

    response(name) = begin
        program = rename(:(begin
            a ~ Normal(0.0, 1.0)
            INPUT .~ Normal.(a, 1.0)
        end), name)
        data = NamedTuple{(name,)}((Y5.y,))
        density(bind_data(lower_rkppl(program, data; conditioned = (name,),
            mod = @__MODULE__), data))
    end
    # A response named after the density its program calls (`normal`) gets a
    # renamed cell variable, so its sum may round differently.
    a = 0.2 * cos(1)
    expected = -(a^2 + sum(abs2, Y5.y .- a) + 6log(2pi)) / 2
    for name in (:past, :none, :normal)
        @test response(name) ≈ expected
    end
end

end
