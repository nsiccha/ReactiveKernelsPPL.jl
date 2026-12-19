# A `@plate` over a range defines the entries of that range: after
# `@plate for j in 2:4; w[j] = s * j; end`, `w[2]` is `2s`. Its column holds
# these three values, and a later read once took position 2 of it, `3s`: a
# wrong density without an error. After `for j in 1:3`, `sum(w)` also counted a
# fourth entry when the data the cells read had one. Every model here is
# compared with the same loop in Julia (`Entries` keeps a range's values).
module PlateRangeTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions, Random
using LinearAlgebra: dot
import DifferentiationInterface as DI
import Enzyme

struct Entries{R,V}
    range::R
    values::V
end
Entries(f::Function, range) = Entries(range, [f(j) for j in range])
Base.getindex(e::Entries, j::Integer) = e.values[only(findall(==(j), e.range))]
Base.getindex(e::Entries, js::AbstractVector) = [e[j] for j in js]

const DATA = (; k = [2.0, 0.5, 1.0, 3.0], g = [2, 3, 4, 2], h = [1, 2, 3, 2], lo = 2, n = 3,
    M = [1.0 2; 3 4; 5 6; 7 8], y = [-0.4, 0.0, 0.4, 0.8])
const k, g, M, y = DATA.k, DATA.g, DATA.M, DATA.y

plate(range, cells...) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :model),
    Expr(:for, :(j = $range), Expr(:block, cells...)))
observe(mean) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(2, :model),
    :(for i in eachindex(y); y[i] ~ Normal($mean, 1); end))
model(statements...) = Expr(:block, :(s ~ Exponential(1)), statements...)
reads(ex, name) = ex === name || ex isa Expr && any(a -> reads(a, name), ex.args)

function bound(ast; data = DATA)
    names = Tuple(name for name in keys(data) if reads(ast, name))
    inputs = data[names]
    return bind_data(lower_rkppl(ast, inputs; conditioned = (:y,), mod = @__MODULE__), inputs)
end

# The likelihood and its gradient in the unconstrained point `u`, against `expected(u)`.
function check(ast, expected, u = [log(1.5)])
    plan = bound(ast)
    built = build_kernel(plan)
    likelihood = prepare_query(built, plan, :likelihood)
    @test likelihood(u) ≈ expected(u)
    sampler = prepare_sampler(built, plan, u; backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
    value, gradient = sampler_value_and_gradient!(sampler, similar(u), u)
    prior = prepare_query(built, plan, :prior)
    log_jacobian = prepare_query(built, plan, :log_jacobian)
    density(v) = expected(v) + prior(v) + log_jacobian(v)
    @test value ≈ density(u)
    h = 1e-5
    @test gradient ≈ map(eachindex(u)) do i
        step = [j == i ? h : 0.0 for j in eachindex(u)]
        (density(u + step) - density(u - step)) / 2h
    end rtol = 1e-6
end
normal(mean, y = y) = sum(logpdf.(Normal.(mean, 1), y))

@testset "a later statement reads the entry a range names" begin
    for (range, indices) in ((:(2:4), 2:4), (:(lo:4), 2:4), (:(0:3), 0:3), (:(1:2:5), 1:2:5), (:(1:4), 1:4))
        w(s) = Entries(j -> s * j, indices)
        last_index = last(indices)
        check(model(plate(range, :(w[j] = s * j)), observe(:(w[$last_index]))),
            u -> normal(w(exp(u[1]))[last_index]))
        check(model(plate(range, :(w[j] = s * j)), observe(:(w[end]))),
            u -> normal(w(exp(u[1]))[last_index]))
        check(model(plate(range, :(w[j] = s * j)), observe(:(sum(w) / length(w)))),
            u -> normal(sum(w(exp(u[1])).values) / length(indices)))
    end
    for (cell, value) in ((:(w[j] = s * j), (s, j) -> s * j), (:(w[j] = s), (s, j) -> s),
            (:(w[j] = s * k[j]), (s, j) -> s * k[j]), (:(w[j] = s * j * k[j]), (s, j) -> s * j * k[j]),
            (:(w[j] = exp(s) * k[j - 1]), (s, j) -> exp(s) * k[j - 1]),
            (:(w[j] = s * k[g[j]]), (s, j) -> s * k[g[j]]),
            (:(w[j] = s * M[j, 2]), (s, j) -> s * M[j, 2]),
            (:(w[j] = dot(M[j, :], [s, 1.0])), (s, j) -> dot(M[j, :], [s, 1.0])))
        w(u) = Entries(j -> value(exp(u[1]), j), 2:4)
        check(model(plate(:(2:4), cell), observe(:(w[2]))), u -> normal(w(u)[2]))
        check(model(plate(:(2:4), cell), observe(:(w[g[i]]))), u -> normal(w(u)[g]))
        check(model(plate(:(2:4), cell), :(m = w[g]), :(y .~ Normal.(m, 1))), u -> normal(w(u)[g]))
        check(model(plate(:(2:4), cell), observe(:(sum(w[j] for j in 2:3)))), u -> normal(w(u)[2] + w(u)[3]))
    end
end

@testset "ranges carry through later definitions" begin
    w(u) = Entries(j -> exp(u[1]) * j, 2:4)
    first_plate = plate(:(2:4), :(w[j] = s * j))
    check(model(plate(:(2:4), :(w[j] = s * j), :(v[j] = w[j] + 1)), observe(:(v[2]))), u -> normal(w(u)[2] + 1))
    check(model(first_plate, plate(:(2:4), :(v[j] = w[j] * k[j])), observe(:(v[g[i]]))),
        u -> normal(w(u)[g] .* k[g]))
    check(model(first_plate, plate(:(3:4), :(v[j] = w[j] - w[j - 1])), observe(:(v[4]))), u -> normal(exp(u[1])))
    check(model(first_plate, :(m = w[3]), observe(:m)), u -> normal(w(u)[3]))
    check(model(first_plate, :(v = exp.(w ./ 4)), observe(:(v[2]))), u -> normal(exp(w(u)[2] / 4)))
    check(model(first_plate, :(y[2:4] .~ Normal.(collect(w), 1))), u -> normal(w(u).values, y[2:4]))
    check(model(first_plate, :(y .~ Normal.(map(w -> w * s, k), 1))), u -> normal(exp(u[1]) .* k))
end

@testset "a plate's values report the indices of its range" begin
    w(u, j) = exp(u[1]) * j
    for (range, first_one, last_one) in ((:(2:4), 2, 4), (:(1:2:4), 1, 3), (:(lo:4), 2, 4)),
            (read, value) in ((:(w[end]), u -> w(u, last_one)), (:(w[begin]), u -> w(u, first_one)),
                (:(last(w) - first(w)), u -> w(u, last_one) - w(u, first_one)),
                (:(s * lastindex(w)), u -> w(u, last_one)), (:(s * firstindex(w)), u -> w(u, first_one)),
                (:(s * last(axes(w, 1))), u -> w(u, last_one)))
        check(model(plate(range, :(w[j] = s * j)), :(m = $read), observe(:m)), u -> normal(value(u)))
    end
    check(model(plate(:(2:4), :(w[j] = s * j)), plate(:(axes(w, 1)), :(v[j] = w[j] + j)), observe(:(v[4]))),
        u -> normal(w(u, 4) + 4))
    # A `@scan` up to the number of entries.
    walk = Expr(:macrocall, Symbol("@scan"), LineNumberNode(4, :model), quote
        level[1] = s
        for t in 2:length(w)
            level[t] = level[t - 1] + s
        end
    end)
    check(model(plate(:(2:4), :(w[j] = s * j)), walk, observe(:(sum(level)))), u -> normal(6exp(u[1])))
    @test_throws "reads `w` whole" bound(model(plate(:(2:4), :(w[j] = s * j)),
        :(m = last(eachindex(2 .* w))), observe(:(s * m))))
end

@testset "a range of fewer rows than the data defines its own entries" begin
    for range in (:(1:3), :(1:n))
        check(model(plate(range, :(w[j] = s * k[j])), observe(:(sum(w)))), u -> normal(exp(u[1]) * sum(k[1:3])))
        check(model(plate(range, :(w[j] = s * k[j])), observe(:(s * length(w)))), u -> normal(3exp(u[1])))
        check(model(plate(range, :(w[j] = s * k[j])), :(y[1:3] .~ Normal.(w, 1))),
            u -> normal(exp(u[1]) .* k[1:3], y[1:3]))
        check(model(plate(range, :(w[j] = s * k[j])), plate(range, :(v[j] = w[j] * k[j])), observe(:(sum(v)))),
            u -> normal(exp(u[1]) * sum(abs2, k[1:3])))
    end
end

@testset "an entry the range does not name is an error" begin
    first_plate = plate(:(2:4), :(w[j] = s * j))
    @test_throws "reads `w[1]`, but the `@plate` that defines `w` has the indices `2:4`" bound(
        model(first_plate, observe(:(w[1]))))
    @test_throws "has the indices `1:2:3`" bound(model(plate(:(1:2:3), :(w[j] = s * j)), observe(:(w[2]))))
    plan = bound(model(first_plate, observe(:(w[h[i]]))))
    @test_throws BoundsError prepare_query(build_kernel(plan), plan, :likelihood)([0.0])
    # `w` starts at 2 and `k` at 1, so Julia's broadcast of the two has no common indices.
    for statement in (:(v = w .* k), :(y .~ Normal.(w, 1)))
        @test_throws "Write `collect(w)`" bound(model(first_plate, statement, observe(:s)))
    end
end

# A cell that reads an earlier cell's entry splits its plate in two, and the
# second plate reads the first one's values at the range's indices.
@testset "a cell reads an earlier entry of its own plate over a range" begin
    w(u, j) = exp(u[1]) * j
    for (read, value) in ((:(w[2] + w[j]), (u, j) -> w(u, 2) + w(u, j)),
            (:(w[max(j - 1, 2)]), (u, j) -> w(u, max(j - 1, 2))),
            (:(sum(w[l] for l in 2:j)), (u, j) -> sum(l -> w(u, l), 2:j)))
        check(model(plate(:(2:4), :(w[j] = s * j), :(v[j] = $read)), observe(:(v[g[i]]))),
            u -> normal([value(u, j) for j in g]))
    end
    @test_throws "reads `w[1]`, but the `@plate` that defines `w` has the indices `2:4`" bound(
        model(plate(:(2:4), :(w[j] = s * j), :(v[j] = w[1])), observe(:(v[2]))))
    @test_throws "reads `w[4]`, a later entry" bound(
        model(plate(:(2:4), :(w[j] = s * j), :(v[j] = w[4])), observe(:(v[2]))))
end

@testset "generated values keep their range" begin
    # A draw that reaches no likelihood makes its dependent definitions generated.
    ast = model(observe(:s), :(a ~ Normal(s, 1)), plate(:(2:4), :(q[j] = a * j)),
        :(r = q[2]), plate(:(2:3), :(d[j] = q[j] + q[4])), :(total = sum(q)))
    p = bound(ast)
    @test authored_roles(p).generated == [:a, :q, :r, :d, :total]
    @test generated_sampled_sites(p) == [:a]
    @test generated_dependents(p, :a) == [:q, :r, :d, :total]
    draw = prepare_generated(p)((; s = 0.5, a = 1.5), Xoshiro(1))
    @test draw == (; a = 1.5, q = [3.0, 4.5, 6.0], r = 3.0, d = [9.0, 10.5], total = 13.5)
    # So does a fitted value that a draw reads.
    ast = model(plate(:(2:4), :(w[j] = s * j)), observe(:(w[2])),
        :(r ~ Normal(w[2], 1)), plate(:(3:4), :(d[j] = w[j] + r)), :(total = sum(w) + r))
    draw = prepare_generated(bound(ast))((; s = 1.5), Xoshiro(1))
    r = rand(Xoshiro(1), Normal(3.0, 1))
    @test draw == (; r, d = [4.5 + r, 6.0 + r], total = 13.5 + r)
end

# A latent drawn in one plate has every entry, so a plate over a part of its
# indices reads each of its locations at that index.
@testset "a plate over a part of a latent observes its own entries" begin
    latent(range) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(1, :model),
        :(for j in $range; z[j] ~ Normal(0, 1); end))
    partial(range, mean) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(2, :model),
        :(for i in $range; y[i] ~ Normal($mean, 1); end))
    z = [0.1, -0.2, 0.3, 0.7]
    for (range, rows) in ((:(2:4), 2:4), (:(2:3), 2:3), (:(lo:4), 2:4)),
            (mean, value) in ((:(z[i]), (s, z, i) -> z[i]), (:(2 * z[i] + 1), (s, z, i) -> 2z[i] + 1),
                (:(s * z[i]), (s, z, i) -> s * z[i]), (:(z[i] + k[i]), (s, z, i) -> z[i] + k[i]))
        # Only a mean that reads s puts it in the sampler's coordinates.
        u = reads(mean, :s) ? [0.4; z] : z
        check(model(latent(:(1:4)), partial(range, mean)),
            v -> normal([value(exp(v[1]), v[end-3:end], i) for i in rows], y[rows]), u)
    end
    check(model(latent(:(1:4)), partial(:(2:4), :(z[i - 1]))), v -> normal(v[1:3], y[2:4]), z)
end

# A branch is taken per index, and only the branch taken runs.
@testset "a cell that only defines values may branch" begin
    for (cell, value) in (
            (:(w[j] = k[j] > 1 ? s : 2s), (s, j) -> k[j] > 1 ? s : 2s),
            (:(w[j] = j > 1 ? s : 2s), (s, j) -> j > 1 ? s : 2s),
            (:(w[j] = k[j] > 1 && j > 1 ? s : 2s), (s, j) -> k[j] > 1 && j > 1 ? s : 2s),
            (:(w[j] = j == 1 || k[j - 1] > 1 ? s : 2s), (s, j) -> j == 1 || k[j - 1] > 1 ? s : 2s),
            (:(w[j] = k[j] > 1 ? (j > 2 ? s : 3s) : 2s), (s, j) -> k[j] > 1 ? (j > 2 ? s : 3s) : 2s),
            (:(w[j] = y[j] > 0 ? s * log(y[j]) : 0.5), (s, j) -> y[j] > 0 ? s * log(y[j]) : 0.5),
            (:(w[j] = s > k[j] ? s : 2s), (s, j) -> s > k[j] ? s : 2s))
        check(model(plate(:(1:4), cell), observe(:(w[i]))), u -> normal([value(exp(u[1]), j) for j in 1:4]))
    end
end
end
