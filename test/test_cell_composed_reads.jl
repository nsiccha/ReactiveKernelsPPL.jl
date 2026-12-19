# A `@plate` cell reads a model vector at a position it computes from
# per-index values, as the Julia loop does: `haz[win[c][j - 1]]` in a `@scan`
# step, with data `win[c]` one index vector per cell, reads entry `j - 1` of
# `win[c]` and then that entry of `haz`; `haz[win[c][2]]` and `haz[c + 1]` in
# an ordinary cell statement likewise. The cell binds the per-index part once
# (`w = win[c]`, `k = c + 1`) and the position reads it there, the spelling
# cells lowered before. Before, the cell refused such a read: "cell reads index
# the loop variable (`v[i]`) or gather through an index column (`v[g[i]]`) …
# (cross-index reads need `@scan`)", inside a `@scan` too (snag
# `rkppl-determinis-09ba7a5f`, from BRM's cohort-by-lag model). A position
# inside such a part reads the same way (`haz[g[c - 1]]`). A read of an earlier
# entry of an output or per-cell latent defined above it in the same plate
# splits into an earlier stage and checks iteration order; a true recurrence
# stays refused, and the refusal names that recurrence instead of asking for a
# `@scan` the cell may already hold (snag `rkppl-scan-hint-7af2c505`).
module CellComposedReadsTests
using Test, ReactiveKernels, ReactiveKernelsPPL, Distributions
using Random: Xoshiro
import DifferentiationInterface as DI
import Enzyme

_logistic(x) = inv(1 + exp(-x))

# Cohorts `c` start on day `c`; cohort `c` meets day `win[c][j]` at lag `j`
# (the last day repeats past the end), also as the matrix row `winm[c, :]`.
# `take[t]` lists the entries of the cohorts' profiles, laid end to end, that
# fall on day `t`.
function cohort_data(n, L)
    win = [[min(c + j - 1, n) for j in 1:(L - 1)] for c in 1:n]
    take = [[(t - l - 1) * L + l + 1 for l in 0:(L - 1) if t - l >= 1] for t in 1:n]
    return Dict{Symbol,Any}(:adm => collect(range(1.0, 6.0; length = n)),
        :hx => collect(range(-1.0, 1.0; length = n)), :stay => fill(1 / L, L),
        :win => win, :winm => permutedims(reduce(hcat, win)), :start => collect(1:n),
        :take => take, :y => [mod(7t, 13) for t in 1:n])
end

# One cohort's profile through its scan, `pre` before the scan; `read(c, j)`
# is the hazard the cohort meets at step `j`.
function cohort_program(read, L; pre = ())
    quote
        kappa ~ Beta(2, 20)
        b ~ Normal(0, 1)
        haz = logistic.(b .* hx .- 2)
        @plate for c in eachindex(adm)
            $(pre...)
            @scan begin
                V[1] = 1.0
                S[1] = 1.0
                for j in 2:$L
                    V[j] = V[j - 1] * (1 - $(read(:c, :j)))
                    S[j] = S[j - 1] * (1 - kappa * V[j - 1] * (1 - $(read(:c, :j))))
                end
            end
            sched[c] = adm[c] .* S .* stay
        end
        flat = reduce(vcat, sched)
        @plate for t in eachindex(y)
            y[t] ~ Poisson(sum(flat[take[t]]) + 0.1)
        end
    end
end

function build(program, data)
    plan = lower_rkppl(program, Tuple(keys(data)); mod = @__MODULE__, conditioned = (:y,))
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    sampler = prepare_sampler(built, bound, zeros(built.layout.total);
        backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
    return (; built, sampler, names = coordinate_names(built.layout))
end

value_gradient(f, u) = sampler_value_and_gradient!(f.sampler, similar(u), u)

# Value against `oracle(u)`, gradient against its central finite differences.
function check(f, oracle, points)
    for u in points
        value, gradient = value_gradient(f, u)
        @test value ≈ oracle(u) rtol = 1e-12
        h = cbrt(eps(Float64))
        fd = map(eachindex(u)) do i
            up, dn = copy(u), copy(u)
            up[i] += h
            dn[i] -= h
            (oracle(up) - oracle(dn)) / (2h)
        end
        @test gradient ≈ fd rtol = 1e-6 atol = 1e-8
    end
end

# The cohort model's density by loops, at unconstrained `kappa` (logit), `b`.
function cohort_oracle(d, L, u)
    kappa, b = _logistic(u[1]), u[2]
    haz = _logistic.(b .* d[:hx] .- 2)
    lp = logpdf(Beta(2, 20), kappa) + log(kappa) + log1p(-kappa) + logpdf(Normal(0, 1), b)
    flat = Float64[]
    for c in eachindex(d[:adm])
        V, S = ones(L), ones(L)
        for j in 2:L
            h = haz[d[:win][c][j - 1]]
            V[j] = V[j - 1] * (1 - h)
            S[j] = S[j - 1] * (1 - kappa * V[j - 1] * (1 - h))
        end
        append!(flat, d[:adm][c] .* S .* d[:stay])
    end
    for t in eachindex(d[:y])
        lp += logpdf(Poisson(sum(flat[d[:take][t]]) + 0.1), d[:y][t])
    end
    return lp
end

const POINTS = ([-2.5, 0.2], [-1.0, -0.4], [0.3, 0.9])

@testset "a cell scan reads a model vector at a position computed per index" begin
    n, L = 40, 9
    d = cohort_data(n, L)
    saved = deepcopy(d)
    composed = build(cohort_program((c, j) -> :(haz[win[$c][$j - 1]]), L), d)
    @test composed.names == [:kappa, :b]
    check(composed, u -> cohort_oracle(d, L, u), POINTS)
    # The spelling that lowered before, and other positions naming the same
    # entries: a per-index number, the loop variable itself, a matrix row.
    hoisted = build(cohort_program((c, j) -> :(hz[$j - 1]), L; pre = (:(hz = haz[win[c]]),)), d)
    others = [build(cohort_program(read, L), d) for read in (
        (c, j) -> :(haz[min(start[$c] + $j - 2, $n)]),
        (c, j) -> :(haz[min($c + $j - 2, $n)]),
        (c, j) -> :(haz[winm[$c, $j - 1]]))]
    for u in POINTS
        value, gradient = value_gradient(composed, u)
        for f in (hoisted, others...)
            v, g = value_gradient(f, u)
            @test v ≈ value rtol = 1e-14
            @test g ≈ gradient rtol = 1e-13
        end
    end
    @test isequal(d, saved)
end

@testset "a stochastic cell scan reads a model vector at a composed position" begin
    n, L = 6, 4
    d = cohort_data(n, L)
    d[:y] = [0.5 + 0.1c for c in 1:n]
    program(read; pre = ()) = quote
        b ~ Normal(0, 1)
        s ~ Exponential(1)
        haz = logistic.(b .* hx .- 2)
        @plate for c in eachindex(adm)
            $(pre...)
            @scan begin
                h[1] ~ Normal(0, 1)
                for t in 2:$L
                    h[t] ~ Normal($read * h[t - 1], s)
                end
            end
            loc[c] = h[$L]
            y[c] ~ Normal(loc[c], 1)
        end
    end
    composed = build(program(:(haz[win[c][t - 1]])), d)
    local_ = build(program(:(haz[w[t - 1]]); pre = (:(w = win[c]),)), d)
    @test composed.names == local_.names
    for k in 1:3
        u = [0.2 * sin(k + i) for i in eachindex(composed.names)]
        v1, g1 = value_gradient(composed, u)
        v2, g2 = value_gradient(local_, u)
        @test v1 ≈ v2 rtol = 1e-14
        @test g1 ≈ g2 rtol = 1e-13
    end
end

@testset "a cell statement reads a model vector at a composed position" begin
    n = 6
    d = cohort_data(n, 4)
    d[:y] = [0.5 + 0.1c for c in 1:n]
    oracle(u) = let b = u[1], haz = _logistic.(u[1] .* d[:hx] .- 2)
        logpdf(Normal(0, 1), b) +
            sum(logpdf(Normal(haz[d[:win][c][2]], 1), d[:y][c]) for c in 1:n)
    end
    for read in (:(haz[win[c][2]]), :(haz[min(c + 1, $n)]), :(haz[min(start[c] + 1, $n)]))
        # Whole-column evaluation (the response observed after the plate)
        # and the retained plate cell (the response observed in it).
        for program in (quote
                    b ~ Normal(0, 1)
                    haz = logistic.(b .* hx .- 2)
                    @plate for c in eachindex(adm)
                        loc[c] = $read
                    end
                    y .~ Normal.(loc, 1)
                end, quote
                    b ~ Normal(0, 1)
                    haz = logistic.(b .* hx .- 2)
                    @plate for c in eachindex(adm)
                        loc[c] = $read
                        y[c] ~ Normal(loc[c], 1)
                    end
                end)
            check(build(program, d), oracle, ([0.1], [-0.7], [1.3]))
        end
    end
end

@testset "a cell reads a position inside a position computed per index" begin
    n, L = 6, 4
    d = cohort_data(n, L)
    d[:y] = [0.5 + 0.1c for c in 1:n]
    # The previous cohort's entries; the first cohort reads its own.
    prev(c) = max(c - 1, 1)
    for (read, entry) in ((:(haz[start[max(c - 1, 1)]]), c -> d[:start][prev(c)]),
            (:(haz[win[max(c - 1, 1)][2]]), c -> d[:win][prev(c)][2]))
        oracle(u) = let b = u[1], haz = _logistic.(u[1] .* d[:hx] .- 2)
            logpdf(Normal(0, 1), b) +
                sum(logpdf(Normal(haz[entry(c)], 1), d[:y][c]) for c in 1:n)
        end
        for program in (quote
                    b ~ Normal(0, 1)
                    haz = logistic.(b .* hx .- 2)
                    @plate for c in eachindex(adm)
                        loc[c] = $read
                    end
                    y .~ Normal.(loc, 1)
                end, quote
                    b ~ Normal(0, 1)
                    haz = logistic.(b .* hx .- 2)
                    @plate for c in eachindex(adm)
                        loc[c] = $read
                        y[c] ~ Normal(loc[c], 1)
                    end
                end)
            check(build(program, d), oracle, ([0.1], [-0.7], [1.3]))
        end
    end
    # In a `@scan` step, beside the step's own loop variable, and the spelling
    # that binds the inner part first.
    L = 9
    d = cohort_data(40, L)
    composed = build(cohort_program((c, j) -> :(haz[win[max($c - 1, 1)][$j - 1]]), L), d)
    bound_first = build(cohort_program((c, j) -> :(haz[w[$j - 1]]), L;
        pre = (:(w = win[max(c - 1, 1)]),)), d)
    @test composed.names == bound_first.names == [:kappa, :b]
    for u in POINTS
        v1, g1 = value_gradient(composed, u)
        v2, g2 = value_gradient(bound_first, u)
        @test v1 ≈ v2 rtol = 1e-14
        @test g1 ≈ g2 rtol = 1e-13
    end
end

# The message `lower_rkppl` refuses `program` with.
function refusal(program, data)
    try
        lower_rkppl(program, Tuple(keys(data)); mod = @__MODULE__, conditioned = (:y,))
    catch err
        err isa ReactiveKernelsPPL.SurfaceLoweringError || rethrow()
        return sprint(showerror, err)
    end
    return "lowered"
end

@testset "a cell reading another cell's entry is refused as a recurrence" begin
    d = cohort_data(6, 4)
    recurrence(name) = ["cell reads `$name", "`$(first(name))` is defined in this " *
        "`@plate`'s cells", "write the loop over `c` as a top-level `@scan`"]
    in_scan = "The `@scan` inside the cell recurs over its own loop, not over `c`"
    # The plate's output read at the previous index inside the cell's own
    # `@scan`: the `@scan` there recurs over `j`, not over `c`.
    msg = refusal(quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            @scan begin
                s[1] = b * adm[c]
                for j in 2:4
                    s[j] = s[j - 1] + (c > 1 ? x[c - 1] : 0.0)
                end
            end
            x[c] = s[4]
        end
        y .~ Normal.(x, 1)
    end, d)
    @test all(m -> occursin(m, msg), recurrence("x[c - 1]"))
    @test occursin(in_scan, msg)
    @test !occursin("cross-index reads need", msg)
    # A forward read at the same index is an order error (1c6l3c5).
    msg = refusal(quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            loc[c] = x[c]
            x[c] = b * adm[c]
        end
        y .~ Normal.(loc, 1)
    end, d)
    @test occursin("reads `x` before", msg)
    @test !occursin("recurrence", msg)
    # A per-cell latent whose own prior depends on its previous cell through the
    # cell's `@scan` is a true recurrence over `c`.
    msg = refusal(quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            @scan begin
                s[1] = b * adm[c]
                for j in 2:4
                    s[j] = s[j - 1] + (c > 1 ? z[c - 1] : 0.0)
                end
            end
            z[c] ~ Normal(s[4], 1)
        end
        y .~ Normal.(z, 1)
    end, d)
    @test all(m -> occursin(m, msg), recurrence("z[c - 1]"))
    @test occursin(in_scan, msg)
    # Direct self-recurrences on a plate output or per-cell latent stay refused.
    for (cell, name) in ((:(x[c] = c == 1 ? b * adm[c] : x[c - 1] + b * adm[c]), "x[c - 1]"),
            (:(z[c] ~ Normal(c == 1 ? b : z[c - 1], 1)), "z[c - 1]"))
        out = first(name) == 'x' ? :x : :z
        msg = refusal(quote
            b ~ Normal(0, 1)
            @plate for c in eachindex(adm)
                $cell
            end
            y .~ Normal.($out, 1)
        end, d)
        @test all(m -> occursin(m, msg), recurrence(name))
        @test !occursin("@scan` inside the cell", msg)
        @test !occursin("cross-index reads need", msg)
    end
end

# Without an index `x` is the whole vector in Julia, and held the cell's entry
# here: `sum(x)` was `x[c]` and `length(x)` was 1 (todo `0dppwq5`).
@testset "a cell reading its own output without an index is refused" begin
    adm, y = [1.0, 2.0, 3.0, 4.0], [0.6, 0.7, 0.8, 0.9]
    d = Dict{Symbol,Any}(:adm => adm, :y => y)
    define = :(x[c] = b * adm[c])
    program(plates...) = Expr(:block, :(b ~ Normal(0, 1)),
        (Expr(:macrocall, Symbol("@plate"), LineNumberNode(0),
            Expr(:for, :(c = eachindex(adm)), Expr(:block, cells...))) for cells in plates)...,
        :(y .~ Normal.(loc, 1)))
    scan(read) = Expr(:macrocall, Symbol("@scan"), LineNumberNode(0), Expr(:block,
        :(s[1] = x[c]), :(for j in 2:3; s[j] = s[j - 1] + $read; end)))
    whole(name, target) = "a cell statement for `$target` reads `$name` without an index"
    for cells in ((:(loc[c] = sum(x)),), (:(loc[c] = x),), (:(loc[c] = x[c] * length(x)),),
            (:(t = maximum(x)), :(loc[c] = t + x[c])),
            (:(loc[c] = sum(x[c] * k for k in eachindex(x))),),
            (scan(:(sum(x))), :(loc[c] = s[3])))
        msg = refusal(program((define, cells...)), d)
        @test occursin("reads `x` without an index", msg)
        @test occursin("Read this cell's own entry as `x[c]`", msg)
    end
    @test occursin(whole("x", "loc[c]"), refusal(program((define, :(loc[c] = sum(x)))), d))
    nested = Dict{Symbol,Any}(:adm => adm, :y => [[0.6, 0.7], [0.8], [0.9], [1.0]])
    for (define, law) in ((:(x[c] = b * adm[c]), :(y[c] ~ Normal(sum(x), 1))),
            (:(x[c] = b * adm[c]), :(y[c] ~ Normal(x, 1))),
            (:(x[c] = b * adm[c]), :(y[c] .~ Normal.(x, 1))),
            (:(x[c] = b * adm[c]), :(y[c] .~ Normal.(sum(x), 1))),
            (:(x[c] .~ Normal.(zeros(2), 1)), :(y[c] .~ Normal.(sum(x), 1))))
        msg = refusal(quote
            b ~ Normal(0, 1)
            @plate for c in eachindex(y)
                $define
                $law
            end
        end, Meta.isexpr(law, :call) && law.args[1] === :~ ? d : nested)
        @test occursin(whole("x", "y[c]"), msg)
    end
    # A name a function binds, and the whole `x` below the plate, are read as in Julia.
    b, x = 0.7, 0.7 .* adm
    for (p, loc) in (
            program((define, :(loc[c] = x[c] + sum(x -> x, (1.0, 2.0)) + max(c, 2)))) =>
                [x[c] + 3 + max(c, 2) for c in 1:4],
            program((define,), (:(loc[c] = sum(x) / length(x) + adm[c]),)) =>
                sum(x) / 4 .+ adm)
        plan = bind_data(lower_rkppl(p, Tuple(keys(d)); mod = @__MODULE__,
            conditioned = (:y,)), d)
        @test Base.invokelatest(prepare_query(build_kernel(plan), plan, :sampler), [b]) ≈
            logpdf(Normal(), b) + sum(logpdf.(Normal.(loc, 1), y))
    end
end

# A `@plate` cell may read an earlier-computed entry of an output or per-cell
# latent defined above it in the same plate (`x[1] + x[c]`, `x[min(c, 1)]`,
# `x[max(c - 1, 1)]`, `x[g[c]]`, inside a `@scan`, generator, or observed law):
# lowering splits the non-recurrent producer into an earlier plate and validates
# that every read indexes at or before the cell's own iteration.
@testset "a cell reading an earlier entry of its own plate output gives Julia's density and gradient" begin
    adm, g = [1.0, 2.0, 3.0, 4.0], [1, 1, 2, 1]
    y, w = [0.6, 0.7, 0.8, 0.9], [0.1, 0.2, 0.3, 0.4]
    d = Dict{Symbol,Any}(:adm => adm, :g => g, :y => y)
    define = :(x[c] = b * adm[c])
    program(plates...) = Expr(:block, :(b ~ Normal(0, 1)),
        (Expr(:macrocall, Symbol("@plate"), LineNumberNode(0),
            Expr(:for, :(c = eachindex(adm)), Expr(:block, cells...))) for cells in plates)...,
        :(y .~ Normal.(loc, 1)))
    scan(read) = Expr(:macrocall, Symbol("@scan"), LineNumberNode(0), Expr(:block,
        :(s[1] = x[c]), :(for j in 2:3; s[j] = s[j - 1] + $read; end)))
    pts = ([0.7], [-0.4], [1.2])
    normal_oracle(loc_fn) = u -> let b = u[1], x = b .* adm, loc = loc_fn(b, x)
        logpdf(Normal(0, 1), b) + sum(logpdf.(Normal.(loc, 1), y))
    end

    # Representative read shapes get full primal + Enzyme Reverse AD checks;
    # additional spelling variations are verified on exact primal density.
    ad_cases = [
        (define, :(loc[c] = x[1] + x[c])) => (b, x) -> [x[1] + x[c] for c in 1:4],
        (define, :(loc[c] = x[max(c - 1, 1)])) => (b, x) -> [x[max(c - 1, 1)] for c in 1:4],
        (define, :(loc[c] = sum(x[k] for k in 1:c))) => (b, x) -> [sum(x[1:c]) for c in 1:4],
        (define, :(loc[c] = sum(x[1:c]))) => (b, x) -> [sum(x[1:c]) for c in 1:4],
        (define, :(loc[c] = x[begin] + x[c])) => (b, x) -> [x[1] + x[c] for c in 1:4],
        (define, scan(:(x[min(j, 1)])), :(loc[c] = s[3])) => (b, x) -> [x[c] + 2 * x[1] for c in 1:4],
        (define, :(loc[c] = x[g[c]])) => (b, x) -> x[g],
        (define, :(loc[c] = x[g[c]] + max(c - 1, 1))) => (b, x) -> [x[g[c]] + max(c - 1, 1) for c in 1:4],
        # Multi-stage chain inside one plate.
        (define, :(m[c] = x[1] + x[c]), :(loc[c] = m[max(c - 1, 1)] + m[c])) =>
            (b, x) -> let m = [x[1] + x[c] for c in 1:4]; [m[max(c - 1, 1)] + m[c] for c in 1:4] end,
        # Shared cell local defined before the split and read after it.
        (:(t = exp(b * adm[c])), :(x[c] = t + 1.0), :(loc[c] = t + x[1] + x[c])) =>
            (b, _) -> let t = exp.(b .* adm), x = t .+ 1.0; [t[c] + x[1] + x[c] for c in 1:4] end,
        # Shadowed lambda parameter does not trigger a false cross-cell read.
        (define, :(loc[c] = x[c] + sum(x -> x[1], [[1.0], [2.0]]) + max(c, 2))) =>
            (b, x) -> [x[c] + 3 + max(c, 2) for c in 1:4],
    ]
    for (cells, loc_fn) in ad_cases
        check(build(program(cells), d), normal_oracle(loc_fn), pts)
    end
    primal_cases = [
        (define, :(loc[c] = x[1])) => (b, x) -> fill(x[1], 4),
        (define, :(loc[c] = x[min(c, 1)])) => (b, x) -> [x[min(c, 1)] for c in 1:4],
        (define, :(loc[c] = x[c] + x[min(c, 1)])) => (b, x) -> [x[c] + x[min(c, 1)] for c in 1:4],
        (define, :(loc[c] = x[c] + x[max(c - 1, 1)])) => (b, x) -> [x[c] + x[max(c - 1, 1)] for c in 1:4],
        (define, :(loc[c] = abs(x[1]))) => (b, x) -> fill(abs(x[1]), 4),
        (define, :(loc[c] = abs(x[min(c, 1)]))) => (b, x) -> [abs(x[min(c, 1)]) for c in 1:4],
        (define, :(loc[c] = abs(x[max(c - 1, 1)]))) => (b, x) -> [abs(x[max(c - 1, 1)]) for c in 1:4],
        (define, :(t = x[1]), :(loc[c] = t + x[c])) => (b, x) -> [x[1] + x[c] for c in 1:4],
        (define, :(t = x[max(c - 1, 1)]), :(loc[c] = t + x[c])) => (b, x) -> [x[max(c - 1, 1)] + x[c] for c in 1:4],
        (define, :(loc[c] = sum(x[1] * k for k in 1:2) + max(c, 2))) =>
            (b, x) -> [3 * x[1] + max(c, 2) for c in 1:4],
        (define, scan(:(x[1])), :(loc[c] = s[3])) => (b, x) -> [x[c] + 2 * x[1] for c in 1:4],
        (define, scan(:(x[min(c, 1)])), :(loc[c] = s[3])) => (b, x) -> [x[c] + 2 * x[min(c, 1)] for c in 1:4],
        (define, scan(:(x[max(c - 1, 1)])), :(loc[c] = s[3])) => (b, x) -> [x[c] + 2 * x[max(c - 1, 1)] for c in 1:4],
        (define, :(loc[c] = x[g[c]] + x[c])) => (b, x) -> [x[g[c]] + x[c] for c in 1:4],
        (define, :(loc[c] = x[c] + max(c - 1, 1))) => (b, x) -> [x[c] + max(c - 1, 1) for c in 1:4],
        (define, scan(:(x[c])), :(loc[c] = s[3])) => (b, x) -> 3x,
    ]
    for (cells, loc_fn) in primal_cases
        plan = lower_rkppl(program(cells), Tuple(keys(d)); mod = @__MODULE__, conditioned = (:y,))
        bound = bind_data(plan, d)
        q = prepare_query(build_kernel(bound), bound, :sampler)
        oracle = normal_oracle(loc_fn)
        for u in pts
            @test Base.invokelatest(q, u) ≈ oracle(u) rtol = 1e-13
        end
    end
    # `@rkppl` model path (`_lower_model`, `prepare_prior`, and `authored_values`
    # hiding internal split columns).
    model_split = @rkppl begin
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            t = exp(b * adm[c])
            x[c] = t + 1.0
            loc[c] = t + x[1] + x[c]
        end
        y .~ Normal.(loc, 1)
    end
    bound_m = model_split(; adm) | (; y)
    built_m = build_kernel(bound_m)
    @test [r.name for r in authored_values(built_m, bound_m)] == [:b, :t, :x, :loc]
    draw = prepare_prior(bound_m)(Xoshiro(7))
    u_m = unconstrain(built_m.layout, draw)
    x_val, loc_val = Base.invokelatest(prepare_query(built_m, bound_m, (:x, :loc)), u_m)
    t_ref = exp.(draw.b .* adm)
    x_ref = t_ref .+ 1.0
    @test x_val ≈ x_ref
    @test loc_val ≈ [t_ref[c] + x_ref[1] + x_ref[c] for c in 1:4]
    # Explicit two-plate spelling agrees to rounding.
    single = build(program((define, :(loc[c] = x[min(c, 1)] + x[1]))), d)
    manual = build(program((define,), (:(loc[c] = x[min(c, 1)] + x[1]),)), d)
    for u in pts
        v1, g1 = value_gradient(single, u)
        v2, g2 = value_gradient(manual, u)
        @test v1 ≈ v2 rtol = 1e-14
        @test g1 ≈ g2 rtol = 1e-13
    end

    # Observed law's argument: constant index, data index, and combined with own entry.
    observed = merge(d, Dict{Symbol,Any}(:w => w))
    for (w_mean, mean_fn) in (
            (:(x[1]), x -> fill(x[1], 4)),
            (:(x[g[c]]), x -> x[g]),
            (:(x[max(c - 1, 1)] + x[c]), x -> [x[max(c - 1, 1)] + x[c] for c in 1:4]))
        p = program((define, :(loc[c] = x[c]), :(w[c] ~ Normal($w_mean, 1))))
        plan = lower_rkppl(p, Tuple(keys(observed)); mod = @__MODULE__, conditioned = (:y, :w))
        bound = bind_data(plan, observed)
        built = build_kernel(bound)
        sampler = prepare_sampler(built, bound, zeros(built.layout.total);
            backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
        f = (; built, sampler, names = coordinate_names(built.layout))
        oracle = u -> let b = u[1], x = b .* adm, wm = mean_fn(x)
            logpdf(Normal(0, 1), b) + sum(logpdf.(Normal.(x, 1), y)) +
                sum(logpdf.(Normal.(wm, 1), w))
        end
        check(f, oracle, pts)
    end

    # Per-cell latent read at an earlier index in the same plate (directly and in `@scan`).
    p_lat = quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            z[c] ~ Normal(b, 1)
            loc[c] = z[max(c - 1, 1)] + z[c]
        end
        y .~ Normal.(loc, 1)
    end
    f_lat = build(p_lat, d)
    @test f_lat.names == [:b, Symbol("z.1"), Symbol("z.2"), Symbol("z.3"), Symbol("z.4")]
    lat_oracle = u -> let b = u[1], z = u[2:5], loc = [z[max(c - 1, 1)] + z[c] for c in 1:4]
        logpdf(Normal(0, 1), b) + sum(logpdf.(Normal.(b, 1), z)) + sum(logpdf.(Normal.(loc, 1), y))
    end
    check(f_lat, lat_oracle, ([0.3, 0.1, -0.2, 0.5, -0.4], [-0.5, 0.4, 0.2, -0.1, 0.8]))

    p_lat_scan = quote
        @plate for c in eachindex(adm)
            z[c] ~ Normal(0, 1)
            @scan begin
                s[1] = z[c]
                for j in 2:4
                    s[j] = s[j - 1] + z[max(c - 1, 1)]
                end
            end
            loc[c] = s[4]
        end
        y .~ Normal.(loc, 1)
    end
    f_lat_scan = build(p_lat_scan, d)
    lat_scan_oracle = u -> let z = u[1:4], loc = [z[c] + 3 * z[max(c - 1, 1)] for c in 1:4]
        sum(logpdf.(Normal.(0, 1), z)) + sum(logpdf.(Normal.(loc, 1), y))
    end
    check(f_lat_scan, lat_scan_oracle, ([0.2, -0.3, 0.5, -0.1], [-0.4, 0.1, -0.2, 0.6]))

    # Density factor on an earlier-stage deterministic output in the same plate.
    p_fac = quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            x[c] = b * adm[c]
            x[c] ~ Normal(x[1], 1)
        end
        y .~ Normal.(x, 1)
    end
    fac_oracle = u -> let b = u[1], x = b .* adm
        logpdf(Normal(0, 1), b) + sum(logpdf.(Normal.(x[1], 1), x)) + sum(logpdf.(Normal.(x, 1), y))
    end
    check(build(p_fac, d), fac_oracle, pts)

    # Plate axis distinct from observation axis (`length(adm) != length(y)`).
    d_diff = Dict{Symbol,Any}(:adm => adm, :g => g, :y => [0.2, 0.5, 0.8, 1.1, 1.4, 1.7, 2.0])
    p_diff = quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            x[c] = b * adm[c]
            loc[c] = x[1] + x[g[c]] + x[c]
        end
        y .~ Normal.(sum(loc), 1)
    end
    diff_oracle = u -> let b = u[1], x = b .* adm, s = sum(x[1] + x[g[c]] + x[c] for c in 1:4)
        logpdf(Normal(0, 1), b) + sum(logpdf.(Normal.(s, 1), d_diff[:y]))
    end
    check(build(p_diff, d_diff), diff_oracle, pts)

    # Ragged array-valued cell output read at an earlier index.
    d_rag = Dict{Symbol,Any}(:t => [[1.0, 2.0], [3.0], Float64[]], :y => [0.4, 0.8, 1.2])
    p_rag = quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(t)
            x[c] = b .* t[c]
            loc[c] = sum(x[1]) + sum(x[c])
        end
        y .~ Normal.(loc, 1)
    end
    plan_rag = lower_rkppl(p_rag, d_rag; mod = @__MODULE__, conditioned = (:y,))
    bound_rag = bind_data(plan_rag, d_rag)
    built_rag = build_kernel(bound_rag)
    sampler_rag = prepare_sampler(built_rag, bound_rag, zeros(built_rag.layout.total);
        backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
    f_rag = (; built = built_rag, sampler = sampler_rag, names = coordinate_names(built_rag.layout))
    rag_oracle = u -> let b = u[1], x = [b .* v for v in d_rag[:t]],
            loc = [sum(x[1]) + sum(x[c]) for c in 1:3]
        logpdf(Normal(0, 1), b) + sum(logpdf.(Normal.(loc, 1), d_rag[:y]))
    end
    check(f_rag, rag_oracle, pts)
end

@testset "a cell reading a later entry of its own plate output is an error" begin
    adm, y, w = [1.0, 2.0, 3.0, 4.0], [0.6, 0.7, 0.8, 0.9], [0.1, 0.2, 0.3, 0.4]
    g_ok, g_bad = [1, 1, 2, 1], [2, 1, 2, 1]
    d_ok = Dict{Symbol,Any}(:adm => adm, :g => g_ok, :y => y)
    d_bad = Dict{Symbol,Any}(:adm => adm, :g => g_bad, :y => y)
    define = :(x[c] = b * adm[c])
    program(cells...) = quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            $(cells...)
        end
        y .~ Normal.(loc, 1)
    end

    # Unconditional data-only later-entry reads fail at `bind_data`.
    for (p, data, substr) in (
            (program(define, :(loc[c] = x[2] + x[c])), d_ok, "reads `x[2]`, a later entry"),
            (program(define, :(loc[c] = x[min(c + 1, 4)])), d_ok, "reads `x[2]`, a later entry"),
            (program(define, :(loc[c] = x[c + 1])), d_ok, "reads `x[2]`, a later entry"),
            (program(define, :(loc[c] = x[end])), d_ok, "reads `x[4]`, a later entry"),
            (program(define, :(loc[c] = sum(x[1:4]))), d_ok, "reads `x[4]`, a later entry"),
            (program(define, :(loc[c] = x[g[c]])), d_bad, "reads `x[2]`, a later entry"),
            (quote
                b ~ Normal(0, 1)
                @plate for c in eachindex(adm)
                    z[c] ~ Normal(b, 1)
                    loc[c] = z[min(c + 1, 4)]
                end
                y .~ Normal.(loc, 1)
            end, d_ok, "reads `z[2]`, a later entry"))
        plan = lower_rkppl(p, Tuple(keys(data)); mod = @__MODULE__, conditioned = (:y,))
        err = try
            bind_data(plan, data)
            nothing
        catch e
            e
        end
        @test err isa ReactiveKernelsPPL.ContractValidationError
        @test occursin(substr, sprint(showerror, err))
    end

    # Observed law's argument reading a later entry (constant or data index) fails at `bind_data`.
    for (w_mean, data) in ((:(x[2]), merge(d_ok, Dict{Symbol,Any}(:w => w))),
            (:(x[g[c]]), merge(d_bad, Dict{Symbol,Any}(:w => w))))
        p = program(define, :(loc[c] = x[c]), :(w[c] ~ Normal($w_mean, 1)))
        plan = lower_rkppl(p, Tuple(keys(data)); mod = @__MODULE__, conditioned = (:y, :w))
        @test_throws ReactiveKernelsPPL.ContractValidationError bind_data(plan, data)
    end

    # Out-of-bounds indices fail at `bind_data`.
    for idx in (0, 5)
        p = program(define, :(loc[c] = x[$idx]))
        plan = lower_rkppl(p, Tuple(keys(d_ok)); mod = @__MODULE__, conditioned = (:y,))
        @test_throws ReactiveKernelsPPL.ContractValidationError bind_data(plan, d_ok)
    end

    # Rebinding the same plan from valid `g` to later-entry `g` fails cleanly.
    p_gather = program(define, :(loc[c] = x[g[c]] + x[c]))
    plan_g = lower_rkppl(p_gather, Tuple(keys(d_ok)); mod = @__MODULE__, conditioned = (:y,))
    bound_ok = bind_data(plan_g, d_ok)
    @test Base.invokelatest(prepare_query(build_kernel(bound_ok), bound_ok, :sampler), [0.5]) isa Float64
    @test_throws ReactiveKernelsPPL.ContractValidationError bind_data(plan_g, d_bad)

    # Later-entry reads inside a cell `@scan` or generator fail on evaluation.
    p_scan_bad = program(define,
        Expr(:macrocall, Symbol("@scan"), LineNumberNode(0), Expr(:block,
            :(s[1] = x[c]), :(for j in 2:3; s[j] = s[j - 1] + x[j]; end))),
        :(loc[c] = s[3]))
    p_gen_bad = program(define, :(loc[c] = sum(x[k] for k in 1:4)))
    p_shadow_bad = program(define, :(loc[c] = sum(x[c] for c in 1:2)))
    for p_bad in (p_scan_bad, p_gen_bad, p_shadow_bad)
        plan = lower_rkppl(p_bad, Tuple(keys(d_ok)); mod = @__MODULE__, conditioned = (:y,))
        bound = bind_data(plan, d_ok)
        q = prepare_query(build_kernel(bound), bound, :sampler)
        @test_throws ArgumentError Base.invokelatest(q, [0.5])
    end
end

@testset "lazy branches, empty plates, and retained structure as data grows" begin
    # Inactive branch containing an out-of-bounds or later-entry read does not throw.
    adm, y = [1.0, 2.0, 3.0, 4.0], [0.6, 0.7, 0.8, 0.9]
    d_lazy = Dict{Symbol,Any}(:adm => adm, :flag => [false, false, false, false], :y => y)
    p_prev = quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            x[c] = b * adm[c]
            loc[c] = c > 1 ? x[c - 1] : 0.0
        end
        y .~ Normal.(loc, 1)
    end
    prev_oracle = u -> let b = u[1], x = b .* adm, loc = [c > 1 ? x[c - 1] : 0.0 for c in 1:4]
        logpdf(Normal(0, 1), b) + sum(logpdf.(Normal.(loc, 1), y))
    end
    check(build(p_prev, d_lazy), prev_oracle, ([0.7], [-0.4]))

    p_flag = quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            x[c] = b * adm[c]
            loc[c] = flag[c] ? x[min(c + 1, 4)] : x[c]
        end
        y .~ Normal.(loc, 1)
    end
    flag_oracle = u -> let b = u[1], x = b .* adm
        logpdf(Normal(0, 1), b) + sum(logpdf.(Normal.(x, 1), y))
    end
    check(build(p_flag, d_lazy), flag_oracle, ([0.7], [-0.4]))
    # Activating the branch with a later-entry read throws on evaluation.
    d_active = Dict{Symbol,Any}(:adm => adm, :flag => [true, false, false, false], :y => y)
    plan_flag = lower_rkppl(p_flag, Tuple(keys(d_active)); mod = @__MODULE__, conditioned = (:y,))
    bound_active = bind_data(plan_flag, d_active)
    @test_throws ArgumentError Base.invokelatest(
        prepare_query(build_kernel(bound_active), bound_active, :sampler), [0.5])

    # Empty plates execute zero cells (even with `x[2]`) and equal the prior.
    d_empty = Dict{Symbol,Any}(:adm => Float64[], :g => Int[], :y => Float64[])
    for (idx, rhs) in enumerate((:(x[1] + x[c]), :(x[2] + x[c]), :(x[g[c]] + x[c])))
        p_empty = quote
            b ~ Normal(0, 1)
            @plate for c in eachindex(adm)
                x[c] = b * adm[c]
                loc[c] = $rhs
            end
            y .~ Normal.(loc, 1)
        end
        if idx == 1
            check(build(p_empty, d_empty), u -> logpdf(Normal(0, 1), u[1]), ([0.7], [-0.4]))
        else
            plan = lower_rkppl(p_empty, Tuple(keys(d_empty)); mod = @__MODULE__, conditioned = (:y,))
            bound = bind_data(plan, d_empty)
            q = prepare_query(build_kernel(bound), bound, :sampler)
            for u in ([0.7], [-0.4])
                @test Base.invokelatest(q, u) ≈ logpdf(Normal(0, 1), u[1]) rtol = 1e-13
            end
        end
    end

    # Increasing data length does not replicate emitted bodies or control flow.
    p_scale = quote
        b ~ Normal(0, 1)
        @plate for c in eachindex(adm)
            x[c] = b * adm[c]
            loc[c] = x[1] + x[g[c]] + x[c]
        end
        y .~ Normal.(loc, 1)
    end
    plan_scale = lower_rkppl(p_scale, (:adm, :g, :y); mod = @__MODULE__, conditioned = (:y,))
    exprs = String[]
    for n in (4, 20, 80)
        dn = Dict{Symbol,Any}(
            :adm => collect(range(1.0, 6.0; length = n)),
            :g => [max(1, c - mod(c, 3)) for c in 1:n],
            :y => [0.3 + 0.05c for c in 1:n])
        bound = bind_data(plan_scale, dn)
        ke = kernel_expr(bound, assign_layout(bound))
        push!(exprs, string(Base.remove_linenums!(deepcopy(ke))))
        built = build_kernel(bound)
        oracle = u -> let b = u[1], x = b .* dn[:adm],
                loc = [x[1] + x[dn[:g][c]] + x[c] for c in 1:n]
            logpdf(Normal(0, 1), b) + sum(logpdf.(Normal.(loc, 1), dn[:y]))
        end
        if n == 20
            sampler = prepare_sampler(built, bound, zeros(built.layout.total);
                backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
            f = (; built, sampler, names = coordinate_names(built.layout))
            check(f, oracle, ([0.4], [-0.6]))
        else
            q = prepare_query(built, bound, :sampler)
            for u in ([0.4], [-0.6])
                @test Base.invokelatest(q, u) ≈ oracle(u) rtol = 1e-13
            end
        end
    end
    @test exprs[1] == exprs[2] == exprs[3]
end
end
