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

function bound(ast; data = DATA, conditioned = (:y,))
    names = Tuple(name for name in keys(data) if reads(ast, name))
    inputs = data[names]
    return bind_data(lower_rkppl(ast, inputs; conditioned, mod = @__MODULE__), inputs)
end

# The likelihood and its gradient in the unconstrained point `u`, against `expected(u)`.
function check(ast, expected, u = [log(1.5)]; data = DATA, conditioned = (:y,))
    plan = bound(ast; data, conditioned)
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

@testset "one entry of a stepped range is read outside a plate" begin
    data = merge(DATA, (; hi = 4, t = 4))
    w(u, j) = exp(u[1]) * j
    for (range, reads) in ((:(1:2:4), (:(w[3]) => 3, :(w[begin]) => 1, :(w[end]) => 3, :(w[n]) => 3)),
            (:(lo:2:hi), (:(w[4]) => 4, :(w[begin]) => 2, :(w[end]) => 4, :(w[t]) => 4, :(w[t - 2]) => 2)),
            (:(1:2:6), (:(w[end]) => 5,))), (read, j) in reads
        stepped = plate(range, :(w[j] = s * j))
        check(model(stepped, :(y .~ Normal.($read, 1))), u -> normal(w(u, j)); data)
        check(model(stepped, :(m = $read), :(y .~ Normal.(m, 1))), u -> normal(w(u, j)); data)
    end
    stepped = plate(:(lo:2:hi), :(w[j] = s * j))
    check(model(stepped, :(y .~ Normal.(w[v], 1))), u -> normal(w.(Ref(u), [2, 4, 4, 2]));
        data = merge(data, (; v = [2, 4, 4, 2])))
    literal = plate(:(1:2:4), :(w[j] = s * j))
    @test_throws "has the indices `1:2:4`" bound(model(literal, :(y .~ Normal.(w[2], 1))))
    for (first_plate, read) in ((literal, :(w[lo])), (stepped, :(w[3])), (stepped, :(w[n])), (stepped, :(w[t + 1])))
        @test_throws "BoundsError" bound(model(first_plate, :(y .~ Normal.($read, 1))); data)
        @test_throws "BoundsError" bound(model(first_plate, :(m = $read), :(y .~ Normal.(m, 1))); data)
    end
end

# The same reads of a range without a step: a number bound as data is one index.
@testset "one entry is read at an index bound as data" begin
    data = merge(DATA, (; hi = 4, t = 4))
    w(u, j) = exp(u[1]) * j
    for range in (:(1:4), :(2:4), :(lo:hi)), (read, j) in (:(w[n]) => 3, :(w[t - 1]) => 3, :(w[end]) => 4)
        first_plate = plate(range, :(w[j] = s * j))
        check(model(first_plate, :(y .~ Normal.($read, 1))), u -> normal(w(u, j)); data)
        check(model(first_plate, :(m = $read), :(y .~ Normal.(m, 1))), u -> normal(w(u, j)); data)
    end
    # One-based ranges are checked at binding, others when the density runs.
    for statement in (:(y .~ Normal.(w[t], 1)), :(y .~ Normal.(w[lo - 2], 1)))
        @test_throws "outside `1:3`" bound(model(plate(:(1:3), :(w[j] = s * j)), statement); data)
        for range in (:(2:3), :(lo:3))
            plan = bound(model(plate(range, :(w[j] = s * j)), statement); data)
            @test_throws BoundsError prepare_query(build_kernel(plan), plan, :likelihood)([0.0])
        end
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

@testset "one-based plate ranges enforce bounds on indexed reads" begin
    extra = merge(DATA, (;
        k_neg4 = [2.0, 0.5, 1.0, -1.0],
        g_oob = [1, 2, 3, 4],
        g_tail_oob = [1, 2, 4, 4],
        g_empty = Int[],
        hi = 4,
        idx = 4,
        J = 3,
        y_miss4 = Union{Float64,Missing}[-0.4, 0.0, 0.4, missing],
    ))
    obs_on(mean, dom; yname = :y) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(2, :model),
        :(for i in $dom; $yname[i] ~ Normal($mean, 1); end))

    p13 = plate(:(1:3), :(w[j] = s * k[j]))
    p1n = plate(:(1:n), :(w[j] = s * k[j]))

    # Literal, endpoint, range, and data-indexed out-of-range reads name the range.
    for p in (p13, p1n)
        @test_throws "1:3" bound(model(p, :(y .~ Normal.(w[4], 1))); data = extra)
        @test_throws "1:3" bound(model(p, observe(:(w[4]))); data = extra)
        @test_throws "1:3" bound(model(p, observe(:(w[end + 1]))); data = extra)
        @test_throws "1:3" bound(model(p, observe(:(w[idx]))); data = extra)
        @test_throws "1:3" bound(model(p, :(v = w[2:4]), observe(:(sum(v)))); data = extra)
        @test_throws "1:3" bound(model(p, :(v = w[1:hi]), observe(:(sum(v)))); data = extra)
        @test_throws "1:3" bound(model(p, observe(:(w[g_oob[i]]))); data = extra)
        @test_throws "1:3" bound(model(p, :(m = w[g_oob]), :(y .~ Normal.(m, 1))); data = extra)
        @test_throws "1:3" bound(model(p, :(y .~ Normal.(w[g_oob], 1))); data = extra)
        @test_throws "1:3" bound(model(p,
            Expr(:macrocall, Symbol("@plate"), LineNumberNode(2, :model),
                :(for i in eachindex(y); mu[i] = w[g_oob[i]]; end)),
            :(y .~ Normal.(mu, 1))); data = extra)
        @test_throws "1:3" bound(model(p, obs_on(:(w[i + 1]), :(1:3))); data = extra)
        @test_throws "1:3" bound(model(p, observe(:(w[h[i] + 1]))); data = extra)
    end
    for idx_ex in (:(w[0]), :(w[begin - 1]))
        @test_throws "1:3" bound(model(p13, observe(idx_ex)); data = extra)
        @test_throws "1:n" bound(model(p1n, observe(idx_ex)); data = extra)
    end

    # Rebinding a data-bound range re-checks against the new range.
    ast_rebind = model(p1n, :(y .~ Normal.(w[3], 1)))
    ub = lower_rkppl(ast_rebind, (:k, :n, :y); conditioned = (:y,), mod = @__MODULE__)
    b3 = bind_data(ub, (; k, n = 3, y))
    @test prepare_query(build_kernel(b3), b3, :likelihood)([log(1.5)]) ≈ normal(1.5 * k[3])
    @test_throws "1:2" bind_data(ub, (; k, n = 2, y))
    @test_throws "1:2" bind_data(b3, (; k, n = 2, y))

    ast_g = model(p1n, observe(:(w[g[i]])))
    ub_g = lower_rkppl(ast_g, (:k, :n, :g, :y); conditioned = (:y,), mod = @__MODULE__)
    bg_ok = bind_data(ub_g, (; k, n = 3, g = DATA.h, y))
    @test prepare_query(build_kernel(bg_ok), bg_ok, :likelihood)([log(1.5)]) ≈
        normal(1.5 .* k[DATA.h])
    @test_throws "1:3" bind_data(bg_ok, (; k, n = 3, g = extra.g_oob, y))
    @test_throws "1:2" bind_data(bg_ok, (; k, n = 2, g = DATA.h, y))

    # In-range reads, `w[end]`, and direct queries see only the range's entries.
    for r in (:(1:3), :(1:n))
        p = plate(r, :(w[j] = s * k[j]))
        check(model(p, observe(:(w[end]))), u -> normal(exp(u[1]) * k[3]))
        check(model(p, observe(:(w[end - 1]))), u -> normal(exp(u[1]) * k[2]))
        check(model(p, observe(:(w[h[i]]))), u -> normal(exp(u[1]) .* k[DATA.h]))
        plan = bound(model(p, :(y[1:3] .~ Normal.(w, 1))))
        wval = prepare_query(build_kernel(plan), plan, (:w,))([log(1.5)])
        @test length(wval) == 3
        @test wval ≈ 1.5 .* k[1:3]
    end

    # Wider later plates, observations, latent priors, elementwise defs, generated quantities, @scan.
    @test_throws "1:3" bound(model(p13, plate(:(1:4), :(v[j] = w[j] + 1)), observe(:(sum(v)))); data = extra)
    @test_throws "1:3" bound(model(p13, plate(:(1:hi), :(v[j] = w[j] + 1)), observe(:(sum(v)))); data = extra)
    @test_throws "1:3" bound(model(p13, obs_on(:(w[i]), :(1:4))); data = extra)
    @test_throws "1:3" bound(model(p13, observe(:(w[i]))); data = extra)
    check(model(p13, obs_on(:(w[i]), :(1:2))), u -> normal(exp(u[1]) .* k[1:2], y[1:2]))
    @test_throws "1:3" bound(model(p13,
        Expr(:macrocall, Symbol("@plate"), LineNumberNode(2, :model),
            :(for j in 1:4; z[j] ~ Normal(w[j], 1); end)),
        :(y .~ Normal.(z, 1))); data = extra)
    @test_throws "1:3" bound(model(p13, :(v = exp.(w)), observe(:(v[4]))); data = extra)
    @test_throws "1:3" bound(model(p13, :(v = exp.(w)), observe(:(v[g_oob[i]]))); data = extra)
    @test_throws "1:3" bound(model(p13, :(v = w), observe(:(v[4]))); data = extra)
    @test_throws "1:3" bound(model(p13, :(v = w), observe(:(v[g_oob[i]]))); data = extra)
    # Generated quantities: a definition of a drawn value, and a draw that reads a fitted one.
    @test_throws "1:3" bound(model(p13, observe(:s), :(r ~ Normal(w[4], 1))); data = extra)
    for r in (:(1:3), :(1:n))
        generated(read) = prepare_generated(bound(model(observe(:s), :(a ~ Normal(s, 1)),
            plate(r, :(q[j] = a * k[j])), :(r = $read)); data = extra))((; s = 0.5, a = 1.5), Xoshiro(1)).r
        @test generated(:(q[end])) == 1.5 * k[3]
        @test generated(:(sum(q[h]))) == 1.5 * sum(k[DATA.h])
        @test_throws (r == :(1:3) ? "1:3" : "BoundsError") generated(:(q[4]))
        @test_throws "BoundsError" generated(:(sum(q[g_oob])))
    end
    for r in (:(1:3), :(1:n))
        @test_throws "1:3" bound(model(plate(r, :(w[j] = s * k[j])),
            Expr(:macrocall, Symbol("@scan"), LineNumberNode(2, :model), Expr(:block,
                :(x[1] = w[1]),
                :(for t in 2:3; x[t] = x[t - 1] + w[4]; end))),
            observe(:(x[3]))); data = extra)
    end

    # Unvisited entries never run; unselected tail, missing rows, lazy arms, empty ranges.
    check(model(plate(:(1:3), :(w[j] = s * log(k_neg4[j]))), observe(:(w[end]))),
        u -> normal(exp(u[1]) * log(extra.k_neg4[3])); data = extra)
    check(model(p13, obs_on(:(w[g_tail_oob[i]]), :(1:2))),
        u -> normal(exp(u[1]) .* k[extra.g_tail_oob[1:2]], y[1:2]); data = extra)
    check(model(p13, obs_on(:(w[g_oob[i]]), :(eachindex(y_miss4)); yname = :y_miss4)),
        u -> normal(exp(u[1]) .* k[extra.g_oob[1:3]], y[1:3]);
        data = extra, conditioned = (:y_miss4,))
    check(model(p13, :(m = false ? w[4] : w[1]), :(y .~ Normal.(m, 1))),
        u -> normal(exp(u[1]) * k[1]))
    check(model(p1n, :(m = n >= 4 ? w[4] : w[1]), :(y .~ Normal.(m, 1))),
        u -> normal(exp(u[1]) * k[1]))
    plan_taken = bound(model(p13, :(m = true ? w[4] : w[1]), :(y .~ Normal.(m, 1))))
    @test_throws BoundsError prepare_query(build_kernel(plan_taken), plan_taken, :likelihood)([0.0])
    @test_throws "1:3" bound(model(p13, :(m = w[4] > 0 ? 1.0 : 2.0), :(y .~ Normal.(m, 1))))
    @test_throws "1:3" bound(model(p1n, :(m = w[4] > 0 ? 1.0 : 2.0), :(y .~ Normal.(m, 1))))
    @test_throws "1:0" bound(model(plate(:(1:0), :(w[j] = s * k[j])), observe(:(w[1]))))
    @test_throws "1:0" bound(model(plate(:(1:0), :(w[j] = s * k[j])), observe(:(w[end]))))
    @test_throws "1:0" bound(model(p1n, observe(:(w[1]))); data = merge(extra, (; n = 0)))
    @test_throws "1:0" bound(model(p1n, observe(:(w[end]))); data = merge(extra, (; n = 0)))
    check(model(plate(:(1:0), :(w[j] = s * k[j])), :(v = w[g_empty]), observe(:(s + length(v)))),
        u -> normal(exp(u[1])); data = extra)

    # Matching-extent parameter needs no slice; wider parameter, data-only, mixed, constant.
    ast_match = model(:(z[1:J] .~ Normal.(0, 1)), plate(:(1:J), :(w[j] = s * z[j])), observe(:(w[h[i]])))
    plan_m = bound(ast_match; data = extra)
    built_m = build_kernel(plan_m)
    @test !occursin("_rkppl_range_z", string(kernel_expr(plan_m, built_m.layout)))
    check(ast_match, u -> normal(exp(u[1]) .* u[2:4][DATA.h]), [log(1.5), 0.2, -0.3, 0.5]; data = extra)

    check(model(:(z[1:4] .~ Normal.(0, 1)), plate(:(1:3), :(w[j] = s * z[j])), observe(:(w[end]))),
        u -> normal(exp(u[1]) * u[4]), [log(1.5), 0.2, -0.3, 0.5, 9.9])
    @test_throws "1:3" bound(model(:(z[1:4] .~ Normal.(0, 1)),
        plate(:(1:3), :(w[j] = s * z[j])), observe(:(w[4]))))
    @test_throws "1:3" bound(model(:(z[1:4] .~ Normal.(0, 1)),
        plate(:(1:3), :(w[j] = s * z[j])), observe(:(w[g_oob[i]]))); data = extra)

    p_data = plate(:(1:3), :(w[j] = 2 * k[j]))
    @test_throws "1:3" bound(model(p_data, observe(:(s + w[4]))))
    @test_throws "1:3" bound(model(p_data, observe(:(s + w[g_oob[i]]))); data = extra)
    @test_throws "1:3" bound(model(p_data, observe(:(w[g_oob[i]]))); data = extra)
    @test_throws "1:3" bound(model(p_data, :(m = w[g_oob]), :(y .~ Normal.(s .+ m, 1))); data = extra)

    check(model(plate(:(1:3), :(z[j] ~ Normal(k[j], 1)), :(w[j] = s * z[j])), observe(:(w[end]))),
        u -> normal(exp(u[1]) * u[4]), [log(1.5), 0.2, -0.3, 0.5])
    check(model(:(z[1:4] .~ Normal.(0, 1)), plate(:(1:n), :(w[j] = s * z[h[j]])), observe(:(w[end]))),
        u -> normal(exp(u[1]) * u[1 + DATA.h[3]]), [log(1.5), 0.2, -0.3, 0.5, 9.9])

    p_const = plate(:(1:3), :(w[j] = s))
    @test_throws "1:3" bound(model(p_const, observe(:(w[4]))))
    @test_throws "1:3" bound(model(p_const, observe(:(w[g_oob[i]]))); data = extra)
    check(model(p_const, observe(:(w[end]))), u -> normal(exp(u[1])))
end
end
