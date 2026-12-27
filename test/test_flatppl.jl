module FlatPPLTests

# The FlatPPL entry: RKPPL selects the sampler cut and binds its data;
# ReactiveKernels translates the graph. These tests check the program RKPPL
# assembles around that translation and the bundle it writes. No test runs a
# program with the FlatPPL tools: whether its density agrees with native RK is
# not checked for the current format, `RKPPL-FlatPPL-2`. The programs of an
# observed multivariate normal are evaluated in Julia (`evaluate`).
using Test, ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelsFlatPPL
using ReactiveKernels: @traceable
using LogExpFunctions: logistic
import JSON, LinearAlgebra, SHA
import Distributions as D
const RK = ReactiveKernels
const P = ReactiveKernelsPPL
const EXT = Base.get_extension(P, :ReactiveKernelsPPLFlatPPLExt)

const REGRESSION = @rkppl begin
    a ~ Normal(0, 1)
    sigma ~ Exponential(1)
    mu = a .+ 0.5 .* x
    y .~ Normal.(mu, sigma)
end

# The model's text with the numbers its main program loads it with.
sized(out) = foldl(eachmatch(r", (\w+) = ([^,()]+)",
        match(r"load_module\(\"model\.flatppl\"(.*)\)", out.main)[1]); init = out.code) do code, m
    replace(code, Regex("\\b$(m[1])\\b(?! = external)") => m[2])
end

regression() = REGRESSION(; x = [-0.8, 0.1, 0.6]) | (; y = [0.3, -0.2, 0.9])

# The predictor entry (`want = :mu`) is the cut's deterministic part over the
# same packed point.
@testset "flatppl_source: program around a translated entry" begin
    plan = regression()
    built = build_kernel(plan)
    out = RK.flatppl_source(built, plan; want = :mu)
    n = built.layout.total
    @test occursin("point = elementof(cartprod(unconstrained = cartpow(reals, $n)))", out.main)
    @test occursin("inputs = point", out.main)
    @test occursin("outputs = model.model_logdensity(point.unconstrained)", out.main)
    @test occursin(r"model_logdensity\(u\) = model\(u", out.code)
    @test out.meta.format == "RKPPL-FlatPPL-2"
    @test out.meta.want == "mu"
    @test out.meta.coordinates ==
        Dict("unconstrained[$j]" => string(c) for (j, c) in enumerate(coordinate_names(built.layout)))
    # Every bound field holds the entry input it names, with its value.
    data = entry_data(built, plan)
    for (field, input) in out.meta.inputs
        @test out.data[field] == data[Symbol(input)]
        @test occursin("bound.$field", out.code)
    end
    # The program binds only what the entry reads: the predictor reads the
    # data entry's `0.5 .* x`, not the response.
    @test !isempty(out.meta.inputs) && "y" ∉ values(out.meta.inputs)
    @test isempty(out.meta.observations)
    @test isempty(out.meta.correlation_factors)
    @test_throws "at least one sampler coordinate" RK.flatppl_source(
        build_kernel(REGRESSION(; x = [0.1]) | (; y = [0.2], a = 0.0, sigma = 1.0)),
        REGRESSION(; x = [0.1]) | (; y = [0.2], a = 0.0, sigma = 1.0); want = :mu)
end

@testset "flatppl_source: bound data" begin
    @test EXT._flatppl_data(:k, 3) == ("integers", 3)
    @test EXT._flatppl_data(:s, 0.5) == ("reals", 0.5)
    @test EXT._flatppl_data(:x, [1.0, 2.0]) == ("cartpow(reals, 2)", [1.0, 2.0])
    @test EXT._flatppl_data(:g, [2, 1]) == ("cartpow(integers, 2)", [2, 1])
    # JSON nests a matrix by row.
    @test EXT._flatppl_data(:X, [1.0 2.0 3.0; 4.0 5.0 6.0]) ==
        ("cartpow(reals, [2, 3])", [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    # Ragged cells use RK's segment record, an empty cell included.
    domain, value = EXT._flatppl_data(:m, [[1.0, 2.0], Float64[], [3.0]])
    @test domain == "cartprod(values = cartpow(reals, 4), starts = cartpow(integers, 4), " *
        "ends = cartpow(integers, 3))"
    s = RK.flatppl_segments([[1.0, 2.0], Float64[], [3.0]])
    @test value == Dict("values" => s.values, "starts" => s.starts, "ends" => s.ends)
    @test_throws "is empty" EXT._flatppl_data(:x, Float64[])
    @test_throws "not finite" EXT._flatppl_data(:x, [1.0, NaN])
    # A cell latent's index cells and shapes, as RK's cell operations read
    # them: the integer segment record with each entry's cell, the widths of
    # one-dimensional shapes and the ranks (zeros) of scalar ones.
    domain, value = EXT._flatppl_data(:pos, [[1, 2], [1]])
    s = RK.flatppl_segments([[1, 2], [1]])
    @test domain == "cartprod(values = cartpow(integers, 3), starts = cartpow(integers, 3), " *
        "ends = cartpow(integers, 2), cells = cartpow(integers, 3))"
    @test value == Dict("values" => s.values, "starts" => s.starts, "ends" => s.ends,
        "cells" => s.cells)
    # Counts can have an empty cell. It holds a padding zero, marked in `starts`.
    s = RK.flatppl_segments([[1, 2], Int[]])
    @test s.starts == [1, 0, 2]
    @test EXT._flatppl_data(:y, [[1, 2], Int[]])[2] == Dict("values" => s.values,
        "starts" => s.starts, "ends" => s.ends, "cells" => s.cells)
    @test EXT._flatppl_data(:dims, [(2,), (3,)]) == ("cartpow(integers, 2)", [2, 3])
    @test EXT._flatppl_data(:dims, [(), (), ()]) == ("cartpow(nonnegintegers, 3)", [0, 0, 0])
    @test EXT._flatppl_data(:y, [true, false]) == ("cartpow(booleans, 2)", [true, false])
    @test EXT._flatppl_field(Symbol("##plate_argument#12"), 4) == "d4_plate_argument"
end

# A range is data by its values, as in native execution.
@testset "a range is bound as its values" begin
    y = (; y = [0.3, -0.2, 0.9])
    ranged, plain = (REGRESSION(; x) | y for x in (0.0:0.5:1.0, [0.0, 0.5, 1.0]))
    for write in (flatppl_model, (b, m) -> RK.flatppl_source(b, m; want = :mu))
        a, b = write(build_kernel(ranged), ranged), write(build_kernel(plain), plain)
        @test a.code == b.code
        @test a.data == b.data
    end
end

@testset "flatppl_source: a scalar law's argument is a number" begin
    Term = ReactiveKernelsFlatPPL.Operand
    scalar = Term("x", Float64, nothing, nothing, false)
    @test ReactiveKernelsFlatPPL.translate_call(nothing, P._one_distribution_argument,
        Any[scalar, :refused]) === scalar
    mapped = Term("x", Float64, 3, nothing, true)
    @test ReactiveKernelsFlatPPL.translate_call(nothing, P._one_distribution_argument,
        Any[mapped, :refused]) === mapped
    vector = Term("x", Float64, 3, nothing, false)
    @test_throws "refused (it is 3 values)" ReactiveKernelsFlatPPL.translate_call(nothing,
        P._one_distribution_argument, Any[vector, :refused])
end

@testset "flatppl_source: a cell latent's packed total is its last offset" begin
    # Binding counts a cell latent's offsets up from zero by its cells' sizes;
    # the packed total (`_ppl_cell_latent_size`, Julia's `last`) is the
    # offsets read at their length, and its value, their largest, sizes the
    # packed slice FlatPPL reads. Before, the density stopped there: "no
    # recorded source for last".
    F = ReactiveKernelsFlatPPL
    offsets = F.input_operand("cells_offsets", [0, 3, 5])
    total = ReactiveKernelsFlatPPL.translate_call(nothing, P._ppl_cell_latent_size, (offsets,))
    @test total.code == "cells_offsets[lengthof(cells_offsets)]"
    @test total.element === Int && total.n === nothing && total.bounds == (5, 5)
    # Offsets that do not start at zero are not a cell latent's: the call
    # keeps its own translation.
    @test ReactiveKernelsFlatPPL.translate_call(nothing, P._ppl_cell_latent_size,
        (F.input_operand("other", [1, 3, 5]),)) === nothing
    m = @rkppl begin
        sigma ~ Exponential(1.0)
        a ~ Normal(0, 1)
        center = a .+ x
        @plate for s in eachindex(center)
            e[s] .~ Normal.(zeros(n_weeks), 1.0)
            week[s] = center[s] .+ e[s]
        end
        y .~ Normal.(reduce(vcat, week), sigma)
    end
    bound = m(; x = [0.1, 0.2], n_weeks = 3) | (; y = collect(range(-0.5, 0.5; length = 6)))
    # What follows it (a ragged sum) is ReactiveKernels' to translate.
    err = try
        RK.flatppl_source(build_kernel(bound), bound); nothing
    catch e
        sprint(showerror, e)
    end
    @test err === nothing || !occursin("source for last", err)
end

@testset "flatppl_source: the packed density of a regression" begin
    # Its Normal and Exponential kernels guard their value (`s > 0 ? ... : -Inf`),
    # which ReactiveKernels translates from 0.2.240.
    m = @rkppl begin
        b[1:2] .~ Normal.(0, 1)
        s ~ Exponential(1.0)
        y .~ Normal.(b[1] .+ b[2] .* x, s)
    end
    bound = m(; x = [-0.5, 0.5, 1.0]) | (; y = [0.1, 1.3, -0.4])
    out = RK.flatppl_source(build_kernel(bound), bound)
    @test occursin("model_logdensity(u) = model(u", out.code)
    @test occursin("bound.", out.code)
    # Coefficients declared one by one share a prior plate over their tuple
    # `(a, b)`, which ReactiveKernels translates from 0.2.253.
    m = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        s ~ Exponential(1.0)
        y .~ Normal.(a .+ b .* x, s)
    end
    bound = m(; x = [-0.5, 0.5, 1.0]) | (; y = [0.1, 1.3, -0.4])
    @test occursin("bound.", RK.flatppl_source(build_kernel(bound), bound).code)
end

# The check of a probability vector is written entry by entry, which FlatPPL can
# express; `all(isfinite, w)` is not.
@testset "flatppl_source: the packed density of a mixture with shared weights" begin
    data = (; x = [0.1, 0.2, 0.3]); y = (; y = [0.3, -0.5, 0.2])
    two = @rkppl begin
        a ~ Normal(0, 1); c ~ Normal(0, 1)
        w = logistic(c)
        y .~ MixtureModel.(vcat.(Normal.(a .+ x, 1.0), Normal.(a .+ x .+ 1.0, 2.0)), Ref([1 - w, w]))
    end
    three = @rkppl begin
        a ~ Normal(0, 1); c ~ Normal(0, 1)
        w = logistic(c)
        y .~ MixtureModel.(vcat.(Normal.(a .+ x, 1.0), Normal.(a .+ x, 2.0), Normal.(a .+ x, 3.0)),
            Ref([1 - w, 0.25 * w, 0.75 * w]))
    end
    for model in (two, three)
        bound = model(; data...) | y
        out = RK.flatppl_source(build_kernel(bound), bound)
        @test occursin("model_logdensity(u) = model(u", out.code)
    end
end

# The FlatPPL names in the programs of a multivariate normal observation, with
# their meaning in Julia. The definitions of these programs are Julia syntax, so
# their text can be evaluated. FlatPPL's `MvNormal` averages the two triangles of
# its covariance, and `ifelse` evaluates both arms in either language.
const FLATPPL_NAMES = (; inf = Inf, lall = all, indicesof = x -> collect(eachindex(x)),
    rowstack = rows -> permutedims(reduce(hcat, rows)), colstack = columns -> reduce(hcat, columns),
    splitblocks = (x, n) -> [x[i:i + n - 1] for i in 1:n:length(x)], diag = LinearAlgebra.diag,
    MvNormal = (mean, S) -> D.MvNormal(mean, LinearAlgebra.Symmetric((S + S') / 2)),
    logdensityof = D.logpdf,
    lower_cholesky = function (S)
        F = LinearAlgebra.cholesky(LinearAlgebra.Symmetric((S + S') / 2); check = false)
        LinearAlgebra.issuccess(F) ? Matrix(F.L) : fill(NaN, size(S))
    end)
function evaluate(out, u)
    program = Module()
    # The data hold a matrix by its rows.
    matrix(x) = x isa Vector{<:Vector} ? permutedims(reduce(hcat, x)) : x
    bound = (; (Symbol(field) => matrix(value) for (field, value) in out.data)...)
    for (name, value) in pairs((; FLATPPL_NAMES..., bound))
        Core.eval(program, :($name = $value))
    end
    for line in split(sized(out), '\n')
        occursin(r"^\w+\([^=]*\) = ", line) && Core.eval(program, Meta.parse(line))
    end
    return Core.eval(program, :(model_logdensity($u)))
end

# One vector under a multivariate normal law, and the rows of a matrix with one
# mean or with a mean per row.
@testset "flatppl_source: an observed multivariate normal" begin
    vector = @rkppl begin
        mu[1:K] .~ Normal.(0, 1)
        y ~ MvNormal(mu, S)
    end
    scaled = @rkppl begin
        mu[1:K] .~ Normal.(0, 1)
        tau ~ Exponential(1)
        y ~ MvNormal(mu, tau .* S)
    end
    vector_factor = @rkppl begin
        mu[1:K] .~ Normal.(0, 1)
        y ~ MvNormalCholesky(mu, S)
    end
    rows = @rkppl begin
        mu[1:K] .~ Normal.(0, 1)
        eachrow(Y) .~ MvNormal(mu, S)
    end
    rows_factor = @rkppl begin
        mu[1:K] .~ Normal.(0, 1)
        eachrow(Y) .~ MvNormalCholesky(mu, S)
    end
    means = @rkppl begin
        a[1:K] .~ Normal.(0, 1)
        b[1:K] .~ Normal.(0, 1)
        M = a' .+ x .* b'
        eachrow(Y) .~ MvNormal.(eachrow(M), Ref(S))
    end
    means_factor = @rkppl begin
        a[1:K] .~ Normal.(0, 1)
        b[1:K] .~ Normal.(0, 1)
        M = a' .+ x .* b'
        eachrow(Y) .~ MvNormalCholesky.(eachrow(M), Ref(S))
    end
    S = ([1.0 0.3; 0.3 0.8], [1.0 0.3 0.1; 0.3 0.8 -0.2; 0.1 -0.2 1.5])
    L = ([1.0 0.0; 0.3 0.9], [1.0 0.0 0.0; 0.3 0.8 0.0; 0.1 -0.2 1.5])
    indefinite, asymmetric = [1.0 2.0; 2.0 1.0], [1.0 0.2; 0.3 1.0]
    covariances = (indefinite, asymmetric)
    factors = ([1.0 0.0; 0.3 0.0], [1.0 0.0; 0.3 -0.9], asymmetric)
    x = [0.1, -0.4, 0.7]
    Y(k) = [sin(i + 2j) for i in 1:3, j in 1:k]
    vectors(model) = M -> model(; K = size(M, 1), S = M) | (; y = Y(size(M, 1))[1, :])
    matrices(model) = M -> model(; K = size(M, 1), S = M) | (; Y = Y(size(M, 1)))
    located(model) = M -> model(; K = size(M, 1), S = M, x) | (; Y = Y(size(M, 1)))
    for (name, bind, accepted, refused) in (
            ("one vector", vectors(vector), S, covariances),
            ("a computed covariance", vectors(scaled), S, covariances),
            ("one vector by its factor", vectors(vector_factor), L, factors),
            ("rows", matrices(rows), S, covariances),
            ("rows by their factor", matrices(rows_factor), L, factors),
            ("a mean per row", located(means), S, ()),
            ("a mean per row by the factor", located(means_factor), L, ()))
        @testset "$name" begin
            programs = map(accepted) do M
                bound = bind(M)
                built = build_kernel(bound)
                out = RK.flatppl_source(built, bound)
                u = [0.4 * sin(1.3k) for k in 1:built.layout.total]
                @test evaluate(out, u) ≈ prepare_query(built, bound, :sampler)(u) rtol = 1e-12
                @test occursin("logdensityof(MvNormal(", flatppl_model(built, bound).code)
                out
            end
            @test allequal(out.code for out in programs)
            for M in refused
                bound = bind(M)
                built = build_kernel(bound)
                u = fill(0.1, built.layout.total)
                @test_throws Union{RK.FactorizationFailure,ArgumentError} prepare_query(
                    built, bound, :sampler)(u)
                @test evaluate(RK.flatppl_source(built, bound), u) == -Inf
            end
        end
    end
    # A program is written for one size of each array, so sizes that do not agree
    # are refused where it is written.
    bound = vector(; K = 2, S = S[2]) | (; y = [0.2, 0.1])
    @test_throws "MvNormal observes a vector of length 2" RK.flatppl_source(build_kernel(bound), bound)
    bound = vector_factor(; K = 2, S = L[2]) | (; y = [0.2, 0.1])
    @test_throws "MvNormalCholesky observes a vector of length 2" RK.flatppl_source(
        build_kernel(bound), bound)
end

# An AR(1) series per group: FlatPPL takes the end of the recurrence from the
# group's own array, and the generated names in the model's text do not differ
# between two bindings.
@testset "FlatPPL: an observed recurrence in each group" begin
    series = @rkppl begin
        phi ~ Normal(0.0, 0.5)
        sigma ~ Exponential(1.0)
        a ~ Normal(0.0, 1.0)
        @plate for g in eachindex(y)
            m = a .+ x[g]
            s = fill(sigma, length(time[g]))
            r = fill(tanh(phi), length(time[g]))
            @scan begin
                y[g][1] ~ Normal(m[1], s[1] / sqrt(1 - r[1]^2))
                for t in 2:length(time[g])
                    k = time[g][t] - time[g][t - 1]
                    y[g][t] ~ Normal(m[t] + r[t]^k * (y[g][t - 1] - m[t - 1]),
                        s[t] * sqrt((1 - r[t]^(2 * k)) / (1 - r[t]^2)))
                end
            end
        end
    end
    set(groups, n) = series(; time = [collect(1.0:n) for _ in 1:groups],
        x = [[0.1 * (i + j) for j in 1:n] for i in 1:groups]) |
        (; y = [[sin(i + j) for j in 1:n] for i in 1:groups])
    for write in (RK.flatppl_source, flatppl_model)
        small, large = (write(build_kernel(m), m) for m in (set(2, 3), set(3, 4)))
        @test small.code == large.code
        @test small.main != large.main
        @test !occursin(r"\d{12}", small.code)
    end
end

# FlatPPL fixes array sizes when it compiles. It takes the length of a cell's
# vector as the end of a range, but no value of the cell, so a length the cell
# names must still be that length where a range reads it.
@testset "FlatPPL: a cell's named length is written as the length" begin
    data = (; level = [1.0, 2.0], t = [0.1, 0.4, 0.9, 1.3, 1.6, 2.2])
    even, ragged = [[1, 3, 5], [2, 4, 6]], [[1, 3, 5], [2, 4]]
    # The density and the generative program, `nothing` for one that this
    # ReactiveKernels does not write.
    function programs(cell, bound)
        ast = quote
            phi ~ Normal(0, 1)
            @plate for i in eachindex(level)
                days = t[rows[i]]
                $(cell.args...)
            end
        end
        plan = bind_data(lower_rkppl(ast, bound; conditioned = (:y,), mod = @__MODULE__), bound)
        built = build_kernel(plan)
        map((RK.flatppl_source, flatppl_model)) do write
            try
                write(built, plan).code
            catch e
                e isa InterruptException && rethrow()
                nothing
            end
        end
    end
    inline = quote
        a = phi .* days[2:length(days)]
        b = level[i] .* days[1:length(days) - 1]
        y[i] .~ Normal.(a .+ b, 1.0)
    end
    named = quote
        n = length(days)
        a = phi .* days[2:n]
        b = level[i] .* days[1:n - 1]
        y[i] .~ Normal.(a .+ b, 1.0)
    end
    derived = quote
        before = length(days) - 1
        later = 2:length(days)
        a = phi .* days[later]
        b = level[i] .* days[1:before]
        y[i] .~ Normal.(a .+ b, 1.0)
    end
    for rows in (even, ragged)
        bound = (; data..., rows, y = [fill(0.5, length(r) - 1) for r in rows])
        written = programs(inline, bound)
        rows === even && @test !any(isnothing, written)
        @test programs(named, bound) == written
        @test programs(derived, bound) == written
    end
    # Two recurrences share the bound.
    recurrences(n) = quote
        @scan begin
            s[1] = days[1]
            for k in 2:$n
                s[k] = phi * s[k - 1] + days[k]
            end
        end
        @scan begin
            r[1] = s[1]
            for k in 2:$n
                r[k] = phi * r[k - 1] + s[k]
            end
        end
        y[i] .~ Normal.(level[i] .+ r, 1.0)
    end
    bound = (; data..., rows = even, y = [[0.5, 1.0, 2.0], [1.5, 2.5, 3.0]])
    written = programs(recurrences(:(length(days))), bound)
    @test !any(isnothing, written)
    @test programs(Expr(:block, :(n = length(days)), recurrences(:n).args...), bound) == written
end

# Their translation needs ReactiveKernels' forms for a checked law and
# `logaddexp` inside a condition, one small vector per row, copies of arrays
# and integer cells of different lengths.
@testset "flatppl_source: the packed density of $name" for (name, model, data, y) in (
    ("a mixture with weights by row", (@rkppl begin
        a ~ Normal(0, 1); c ~ Normal(0, 1)
        w = logistic.(c .+ z)
        y .~ MixtureModel.(vcat.(Normal.(a .+ x, 1.0), Normal.(a .+ x, 2.0)), vcat.(1 .- w, w))
    end), (; x = [0.1, 0.2, 0.3], z = [0.4, -1.0, 0.7]), [0.3, -0.5, 0.2]),
    ("a mixture of three components", (@rkppl begin
        a ~ Normal(0, 1); c ~ Normal(0, 1)
        w = logistic.(c .+ z)
        y .~ MixtureModel.(vcat.(Normal.(a .+ x, 1.0), Normal.(a .+ x, 2.0), Normal.(a .+ x, 3.0)),
            vcat.(1 .- w, 0.25 .* w, 0.75 .* w))
    end), (; x = [0.1, 0.2, 0.3], z = [0.4, -1.0, 0.7]), [0.3, -0.5, 0.2]),
    ("zero-inflated counts", (@rkppl begin
        a ~ Normal(0, 1); c ~ Normal(0, 1)
        p = logistic(c)
        y .~ ZeroInflatedPoisson.(exp.(a .+ x), p)
    end), (; x = [0.1, 0.2, 0.3]), [0, 3, 1]),
    ("counts in series of different lengths", (@rkppl begin
        @plate for c in eachindex(y)
            z[c] .~ Normal.(zloc[c], 1.0)
            zc = z[c]
            y[c] .~ Poisson.(exp.(zc[g[c]] .+ t[c]))
        end
    end), (; zloc = [zeros(3), zeros(3)], g = [[1, 2, 3, 1, 2, 3], [2, 1]],
        t = [[0.1, 0.5, 0.9, 1.3, 0.2, 0.8], [0.4, 1.1]]), [[1, 0, 2, 3, 0, 1], [2, 4]]),
    ("counts with an empty series", (@rkppl begin
        a ~ Normal(0, 1)
        @plate for c in eachindex(y)
            y[c] .~ Poisson.(exp.(a .+ t[c]))
        end
    end), (; t = [[0.1, 0.5], Float64[], [0.4]]), [[1, 0], Int[], [2]]),
    ("a recurrence with a positive first element", (@rkppl begin
        phi ~ Normal(0, 0.5)
        @scan begin
            h[1] ~ Exponential(1.0)
            for t in 2:T
                innovation ~ Normal(0, 1)
                h[t] = phi * h[t - 1] + innovation
            end
        end
        y .~ Normal.(h, 0.3)
    end), (; T = 3), [0.3, -0.5, 0.2]))
    bound = model(; data...) | (; y)
    out = RK.flatppl_source(build_kernel(bound), bound)
    @test occursin("model_logdensity(u) = model(u", out.code)
end

# A caller's law whose coordinate functions are kernels, one value per cell. The
# cells share its parameter, and its log-Jacobian is the same number in each.
RK.@kernel shifted_density(value, location) = begin
    return -(value - location)^2 / 2
end
RK.@kernel doubled(u, shape, location) = begin
    return 2.0 * u[1]
end
RK.@kernel halved(value, shape, location) = begin
    return [value / 2.0]
end
RK.@kernel doubled_logjac(u, shape, location) = begin
    return log(2.0)
end
struct DoubledLaw end
P.sampling_geometry(::Type{DoubledLaw}, args, shape) = P.ParameterGeometry(shape, 1;
    support = :real, constrain = doubled, unconstrain = halved, logjac = doubled_logjac)
P.sampling_distribution_graph(::Type{DoubledLaw}, args::Tuple) = shifted_density

@testset "flatppl_source: the packed density of a caller's law in a plate" begin
    model = @rkppl begin
        a ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            w[i] ~ DoubledLaw(a)
            y[i] ~ Normal(w[i], 1.0)
        end
    end
    bound = model() | (; y = [0.3, -0.5, 0.2])
    out = RK.flatppl_source(build_kernel(bound), bound)
    @test occursin("model_logdensity(u) = model(u", out.code)
end

@testset "write_flatppl: a complete bundle or none" begin
    plan = regression()
    built = build_kernel(plan)
    mktempdir() do root
        dest = joinpath(root, "bundle")
        @test write_flatppl(built, plan, dest; want = :mu) == dest
        @test sort(readdir(dest)) == ["SHA256SUMS", "data.json", "main.flatppl",
            "map.json", "model.flatppl"]
        out = RK.flatppl_source(built, plan; want = :mu)
        @test read(joinpath(dest, "main.flatppl"), String) == out.main
        @test read(joinpath(dest, "model.flatppl"), String) == out.code
        @test length(readlines(joinpath(dest, "SHA256SUMS"))) == 4
        @test JSON.parsefile(joinpath(dest, "map.json"))["coordinates"] == out.meta.coordinates
        for line in readlines(joinpath(dest, "SHA256SUMS"))
            digest, file = split(line, "  ")
            @test digest == bytes2hex(open(SHA.sha256, joinpath(dest, file)))
        end
        @test_throws "already exists" write_flatppl(built, plan, dest; want = :mu)
        # A failing compiler check publishes nothing.
        failed = joinpath(root, "failed")
        @test_throws Base.IOError write_flatppl(built, plan, failed; want = :mu,
            cli = joinpath(root, "no-compiler"))
        @test !ispath(failed)
        @test readdir(root) == ["bundle"]
        generative = joinpath(root, "generative")
        write_flatppl(built, plan, generative; program = :generative)
        out = flatppl_model(built, plan)
        @test read(joinpath(generative, "main.flatppl"), String) == out.main
        @test read(joinpath(generative, "model.flatppl"), String) == out.code
        @test JSON.parsefile(joinpath(generative, "map.json"))["program"] == "generative"
    end
end

# The generative program states each site's law from its typed record and the
# shared distribution table. No test compares its values and gradients with
# native RK (see the top of this file).
const DRAWS = @rkppl begin
    tau ~ HalfNormal(1.3)
    m ~ truncated(Normal(0.5, 2.0), -1.0, 3.0)
    s ~ Gamma(2.0, 0.5)
    z[1:3] .~ Normal.(m, tau)
    b[1:2] .~ Normal.(0, 1)
    mu = z[g] .+ b[1] .+ b[2] .* x
    y .~ Normal.(mu, s)
end

@testset "flatppl_model: draws from the typed law records" begin
    plan = DRAWS(; g = [1, 2, 3, 1], x = [-0.8, 0.1, 0.6, 1.2]) | (; y = [0.3, -0.2, 0.9, 0.1])
    built = build_kernel(plan)
    out = flatppl_model(built, plan)
    @test out.meta.program == "generative"
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test sort!(collect(keys(var))) == ["b", "m", "s", "tau", "z"]
    # A half law and a truncation normalize the law on their window; Gamma's
    # scale becomes the table's rate.
    @test occursin("$(var["tau"]) ~ normalize(truncate(Normal(0, 1.3), interval(0.0, inf)))", out.code)
    @test occursin("$(var["m"]) ~ normalize(truncate(Normal(0.5, 2.0), interval(-1.0, 3.0)))", out.code)
    @test occursin("$(var["s"]) ~ Gamma(2.0, (1.0 / 0.5))", out.code)
    # A law with scalar arguments repeats over the site's shape, after the
    # sites it reads.
    @test occursin("$(var["z"]) ~ iid(Normal($(var["m"]), $(var["tau"])), 3)", sized(out))
    draw(name) = findfirst("$(var[name]) ~", sized(out)).start
    @test draw("m") < draw("z") && draw("tau") < draw("z")
    @test out.meta.point[var["tau"]] == "interval(0.0, inf)"
    @test out.meta.point[var["m"]] == "interval(-1.0, 3.0)"
    @test out.meta.point[var["z"]] == "cartpow(reals, 3)"
    # The location is computed from the given sites, never from a view of the
    # packed point (the coefficient block `b`).
    @test !occursin("unconstrained", out.code)
    @test only(out.meta.observations) ∉ values(var)
    # FlatPPL's idiom: the prior measure, the observation kernel, its
    # likelihood at the data, and the Bayes update.
    @test occursin("Pi_prior = Pi_1", out.code)
    @test occursin(r"L = likelihoodof\(K_model, record\(\w+ = bound\.\w+\)\)", out.code)
    @test occursin("Pi_post = bayesupdate(L, Pi_prior)", out.code)
    @test occursin("outputs = logdensityof(model.Pi_post, point)", out.main)
end

# FlatPPL has no Chi or Gumbel law: such a site is a value of its domain
# weighted by its own density, and such a response its own density term.
@testset "flatppl_model: a law FlatPPL has not is its own density term" begin
    prior = @rkppl begin
        s ~ Chi(3)
        r[1:2] .~ Chi.(4)
        y .~ Normal.(0.0, s .* r[g])
    end
    plan = prior(; g = [1, 2, 1]) | (; y = [0.3, -0.2, 0.9])
    out = flatppl_model(build_kernel(plan), plan)
    var = Dict(v => k for (k, v) in out.meta.sites)
    for name in ("s", "r")
        @test !occursin("$(var[name]) ~", out.code)
        @test occursin("$(var[name]) = elementof(", out.code)
        @test occursin(Regex("$(var[name]) = logweighted\\(term\\d+_$name"), out.code)
    end
    @test out.meta.point[var["s"]] == "interval(0.0, inf)"
    response = @rkppl begin
        mu ~ Normal(0, 1)
        s ~ Exponential(1)
        y .~ InverseGaussian.(1.0, s)
        z .~ Normal.(mu, s)
    end
    plan = response() | (; y = [0.3, 0.2, 0.9], z = [0.1, 0.4])
    out = flatppl_model(build_kernel(plan), plan)
    @test count(startswith("o_"), out.meta.observations) == 1
    @test length(out.meta.observations) == 2
    @test occursin(r"o_\w+_y = logweighted\(", out.code)
    # The density of a Gumbel response declares a local's type in a branch
    # (translated since ReactiveKernels 0.2.310).
    gumbel = @rkppl begin
        mu ~ Normal(0, 1)
        y .~ Gumbel.(mu, 1.0)
    end
    plan = gumbel() | (; y = [0.3, -0.2, 0.9])
    built = build_kernel(plan)
    @test occursin("logweighted(", flatppl_model(built, plan).code)
end

# Positive latent vectors whose laws read per-element data. With the FlatPPL
# tools of this writing, a dotted positive law (`Exponential.(r)`) infers real
# support, so the named posterior's free chart maps zero to zero; a function
# broadcast keeps the support (BRM's RB-4 reproducer, FlatPPLRust snag
# infer-the-suppor-06b0146f). No test compares the free chart's round
# trip, score and gradient with native RK.
const POSITIVE = @rkppl begin
    sigma[1:2] .~ Exponential.(scale)
    lam[1:2] .~ Gamma.(shape, 0.5)
    y .~ Normal.(0.0, sigma[g] .* lam[g])
end

@testset "flatppl_model: a law with per-element arguments is a function broadcast" begin
    plan = POSITIVE(; scale = [1.0, 2.0], shape = [2.0, 3.5], g = [1, 2, 2, 1]) |
        (; y = [0.3, -0.2, 0.9, 0.1])
    out = flatppl_model(build_kernel(plan), plan)
    var = Dict(v => k for (k, v) in out.meta.sites)
    # Exponential's scale becomes the table's rate; a scalar argument is
    # passed beside the per-element one.
    @test occursin(Regex("$(var["sigma"]) ~ broadcast\\(p1 -> Exponential\\(1\\.0 / \\(p1\\)\\), bound\\.\\w+\\)"), out.code)
    @test occursin(Regex("$(var["lam"]) ~ broadcast\\(\\(p1, p2\\) -> Gamma\\(p1, p2\\), bound\\.\\w+, \\(1\\.0 / 0\\.5\\)\\)"), out.code)
    # No law is a dotted call.
    @test !occursin(r"\b(Exponential|Gamma|Normal)\.\(", out.code)
    @test out.meta.point[var["sigma"]] == "cartpow(interval(0.0, inf), 2)"
    @test out.meta.point[var["lam"]] == "cartpow(interval(0.0, inf), 2)"
end

@testset "flatppl_model: a flat site is a value of its domain" begin
    # A flat law has constant density: the site is `elementof` its domain
    # under `Lebesgue`, and a draw that reads it follows in a kernel of every
    # earlier site (`jointchain`).
    flat = @rkppl begin
        m ~ Flat()
        tau ~ Exponential(1.0)
        z[1:2] .~ Normal.(m, tau)
        y .~ Normal.(z, 1.0)
    end
    bound = flat() | (; y = [0.1, 0.2])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    m, tau, z = var["m"], var["tau"], var["z"]
    @test occursin("$m = elementof(reals)", out.code)
    @test occursin("Pi_1 = joint(Lebesgue(cartprod($m = reals)), lawof(record($tau = $tau)))", out.code)
    @test occursin("K_2 = kernelof(record($z = $z), $m = $m, $tau = $tau)", out.code)
    @test occursin("Pi_2 = jointchain(Pi_1, K_2)", out.code)
    @test occursin("Pi_prior = Pi_2", out.code)
end

# A truncation bound named by data is a number the main program passes to the
# model. FlatPPL keeps the map from the interval to free coordinates for a bound
# known when it compiles, not for one it loads as data (FlatPPLRust snag
# construct-the-de-2585fc25).
@testset "flatppl_model: a truncation bound given as data is passed to the model" begin
    model = @rkppl begin
        m ~ truncated(Normal(0.0, 2.0), lo, hi)
        s ~ Exponential(1.0)
        y .~ Normal.(m, s)
    end
    bound = model(; lo = -1.0, hi = 2.5) | (; y = [0.3, -0.2, 0.9, 0.1])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin("$(var["m"]) ~ normalize(truncate(Normal(0.0, 2.0), interval(x_lo, x_hi)))", out.code)
    @test count("x_lo = external(reals)", out.code) == 1
    @test count("x_hi = external(reals)", out.code) == 1
    @test occursin(r"load_module\(.*, x_lo = -1\.0, x_hi = 2\.5\b", out.main)
    @test out.meta.point[var["m"]] == "interval(-1.0, 2.5)"
    @test sort!(collect(values(out.meta.inputs))) == ["y"]
end

# A design matrix assembled from data columns (`DesignMatrix`) is prepared at
# binding: the location cut reads it as bound data. A scale predicted on the
# log scale (`ScalePredictorRef` with `LogLink`) is its predictor's exp,
# applied once (here an intercept: one scale for every row).
function design_plan(; lognormal = false)
    cols = Dict{Symbol,AbstractVector}(:y => [1.0, 2.0, 1.5, 2.5, 3.0, 2.0],
        :x => [0.5, -1.0, 1.5, 0.0, -0.5, 1.0], :w => [0.2, 0.4, -0.3, 1.1, 0.0, -0.7])
    preds = P.PredictorSpec[P.PredictorSpec(:mu, P.IdentityLink,
        P.TermSpec[P.TermSpec(P.MatrixTerm, [:x, :w], (matrix = :X,), :X, :X_term)], :mu)]
    priors = P.PopulationPrior[P.PopulationPrior(:mu, :Intercept, 0.5, 2.0),
        P.PopulationPrior(:mu, :x, 0.0, 1.0), P.PopulationPrior(:mu, :w, 0.0, 0.5)]
    scale, family = :sigma, P.GaussianFam
    if lognormal
        push!(preds, P.PredictorSpec(:logsd, P.IdentityLink,
            P.TermSpec[P.TermSpec(P.InterceptTerm, P.ColumnRef[], NamedTuple(), :Intercept, :intercept)],
            :logsd))
        push!(priors, P.PopulationPrior(:logsd, :Intercept, -0.5, 1.0))
        scale, family = P.ScalePredictorRef(:logsd, P.LogLink), P.LogNormalFam
    end
    return P.StructuralPlan(
        P.LikelihoodSpec[P.LikelihoodSpec(family, P.IdentityLink, :y, :mu, scale, nothing,
            P.ResponseEvidence(:none, nothing, nothing), :y_resp)],
        preds, priors,
        P.SampledParameter[P.SampledParameter(:sigma, :exponential, (arg1 = 1.0,), nothing, :sigma)],
        P.AssignmentSpec[], cols, 6;
        matrices = P.DesignMatrix[P.DesignMatrix(:X, Union{Nothing,Symbol}[nothing, :x, :w], :X)])
end

@testset "flatppl_model: a design matrix is bound data" begin
    plan = design_plan()
    out = flatppl_model(build_kernel(plan), plan)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin(r"\w+ = cartpow\(reals, \[6, 3\]\)", sized(out))
    @test occursin(Regex("$(only(out.meta.observations)) ~ broadcast\\(\\(p1, p2\\) -> Normal\\(p1, p2\\), " *
        "\\w+\\(bound\\.\\w+, $(var["mu_coef"])\\), $(var["sigma"])\\)"), out.code)
    @test out.meta.point[var["mu_coef"]] == "cartpow(reals, 3)"
    plan = design_plan(lognormal = true)
    out = flatppl_model(build_kernel(plan), plan)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin(Regex("$(only(out.meta.observations)) ~ broadcast\\(\\(p1, p2\\) -> LogNormal\\(p1, p2\\), " *
        "\\w+\\(bound\\.\\w+, $(var["mu_coef"])\\), exp\\(\\w+\\($(var["logsd_coef"])\\)\\)\\)"),
        out.code)
    @test count("exp", out.code) == 1
end

# A location that is a definition (BRM's delay masses `pmf = censored_pmf(…)`)
# has no predictor node; the lowering reads it over the rows at the plate
# (`_ppl_rows`): one number for every row, or one per row.
@traceable flatppl_shares(mu, sigma, k) =
    exp.(mu .+ sigma .* k) ./ sum(exp.(mu .+ sigma .* k))
const VALUE_LOCATION = @rkppl begin
    mu ~ Normal(-1.0, 0.5)
    sigma ~ Exponential(1.0)
    pmf = flatppl_shares(mu, sigma, k)
    y .~ Normal.(pmf, 0.05)
end

@testset "flatppl_model: a location that is a definition" begin
    bound = VALUE_LOCATION(; k = [1.0, 2.0, 3.0, 4.0]) | (; y = [0.15, 0.2, 0.3, 0.35])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin(Regex("$(only(out.meta.observations)) ~ broadcast\\(\\(p1, p2\\) -> Normal\\(p1, p2\\), " *
        "\\w+\\(bound\\.\\w+, $(var["mu"]), $(var["sigma"])\\), 0\\.05\\)"), out.code)
    # One entry fills every row in Julia's broadcast, which a FlatPPL
    # broadcast over the location does not do: it is refused, not drawn once.
    # ReactiveKernels does not translate its density either.
    bound = VALUE_LOCATION(; k = [1.0]) | (; y = [0.15, 0.2, 0.3, 0.35])
    @test_throws r"`y`: an observation density .*stated because the response has no draw: a law argument of \(1,\) entries over \(4,\) observations" flatppl_model(
        build_kernel(bound), bound)
end

# ReactiveKernels writes a value per entry of a dotted cell only if every cell
# has an entry. With an empty cell the response is its own density, which reads
# the cells as they are; the other binding keeps the draw.
@testset "flatppl_model: a dotted response with an empty cell" begin
    decay = @rkppl begin
        a ~ Normal(0.0, 1.0)
        sigma ~ Exponential(1.0)
        @plate for i in eachindex(y)
            conc = dose[i] .* exp.(-exp(a + 0.1 * dose[i]) .* t[i])
            y[i] .~ Normal.(conc, sigma)
        end
    end
    observed(t) = let bound = decay(; dose = [2.0, 4.0, 1.0], t) | (; y = map(x -> cos.(x), t))
        only(flatppl_model(build_kernel(bound), bound).meta.observations)
    end
    @test !startswith(observed([[0.1, 0.2], [0.3], [0.4, 0.5]]), "o_")
    @test startswith(observed([[0.1, 0.2], Float64[], [0.4, 0.5]]), "o_")
    # Even a law with no per-entry argument must not observe a padding zero.
    shared = @rkppl begin
        a ~ Normal(0.0, 1.0)
        sigma ~ Exponential(1.0)
        @plate for c in eachindex(y)
            y[c] .~ Normal.(a, sigma)
        end
    end
    for middle in ([0.0], Float64[])
        bound = shared() | (; y = [[0.1, 0.2], middle, [0.4, 0.5]])
        out = flatppl_model(build_kernel(bound), bound)
        @test startswith(only(out.meta.observations), "o_") == isempty(middle)
    end
    # Counts alike, with one model text for data of any size.
    counts = @rkppl begin
        a ~ Normal(0.0, 1.0)
        @plate for c in eachindex(y)
            y[c] .~ Poisson.(exp.(a .+ t[c]))
        end
    end
    small, large = map((([[0.1, 0.5], Float64[], [0.4]], [[1, 0], Int[], [2]]),
            ([Float64[], [0.3, -0.2, 0.9], [0.4], Float64[]], [Int[], [2, 0, 3], [1], Int[]]))) do (t, y)
        bound = counts(; t) | (; y)
        flatppl_model(build_kernel(bound), bound)
    end
    @test startswith(only(small.meta.observations), "o_")
    @test small.code == large.code
end

# A position has no neutral value, so an empty cell of positions is refused.
@testset "an empty cell of positions is refused" begin
    m = @rkppl begin
        @plate for c in eachindex(y)
            z[c] .~ Normal.(zloc[c], 1.0)
            zc = z[c]
            y[c] .~ Poisson.(exp.(zc[g[c]] .+ t[c]))
        end
    end
    bound = m(; zloc = [zeros(2), zeros(2)], g = [[1, 2], Int[]], t = [[0.1, 0.5], Float64[]]) |
        (; y = [[1, 0], Int[]])
    built = build_kernel(bound)
    @test_throws "empty index cell" RK.flatppl_source(built, bound)
    @test_throws "empty index cell" flatppl_model(built, bound)
end

# A count or binary response is drawn at the coordinate RKPPL's lowering
# evaluates its kernel at (`_response_coordinate!`): the linear predictor at
# `log_rate` or `logit`, whose inverse link the law's table applies once
# (`flatppl_law(…; ports)`), or a bare parameter at the natural coordinate.
@testset "flatppl_model: a linked response is drawn at its coordinate" begin
    poisson = @rkppl begin
        a ~ Normal(0.0, 1.0)
        y .~ Poisson.(exp.(a .+ x))
    end
    bound = poisson(; x = [-0.5, 0.5]) | (; y = [1, 2])
    out = flatppl_model(build_kernel(bound), bound)
    @test occursin(Regex("$(only(out.meta.observations)) ~ broadcast\\(x -> Poisson\\(exp\\(x\\)\\), " *
        "\\w+\\(bound\\.\\w+, \\w+\\)\\)"), out.code)
    bernoulli = @rkppl begin
        a ~ Normal(0.0, 1.0)
        y .~ Bernoulli.(logistic.(a .+ x))
    end
    bound = bernoulli(; x = [-0.5, 0.5]) | (; y = [true, false])
    out = flatppl_model(build_kernel(bound), bound)
    @test occursin("x -> Bernoulli(invlogit(x))", out.code)
    @test occursin(r"\w+_y = cartpow\(booleans, 2\)", sized(out))
    binomial = @rkppl begin
        a ~ Normal(0.0, 1.0)
        y .~ Binomial.(n, logistic.(a .+ x))
    end
    bound = binomial(; x = [-0.5, 0.5], n = [3, 4]) | (; y = [1, 2])
    out = flatppl_model(build_kernel(bound), bound)
    @test occursin(r"broadcast\(\(x, y\) -> Binomial\(x, invlogit\(y\)\), bound\.\w+_n, ", out.code)
    rate = @rkppl begin
        lam ~ Gamma(2.0, 1.0)
        y .~ Poisson.(lam)
    end
    bound = rate() | (; y = [0, 2, 1])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin("$(only(out.meta.observations)) ~ iid(Poisson($(var["lam"])), 3)", sized(out))
    # FlatPPL's Binomial takes positive trials: a zero-trial row is the point
    # mass at zero, one trial that never succeeds (FlatPPL's formulas).
    bound = binomial(; x = [-0.5, 0.5], n = [3, 0]) | (; y = [1, 0])
    out = flatppl_model(build_kernel(bound), bound)
    @test occursin("broadcast((n, m) -> Binomial(max(n, 1), ifelse(equal(n, 0), 0.0, " *
        "invlogit(m))), bound.", out.code)
end

# A prior argument written as a literal list (`[1.0, 0.4]`, as BRM writes
# coefficient priors that differ) is one value per element of the site.
# A Student-t response is its law, degrees of freedom first: the kernel's
# branch for infinite degrees of freedom stays out of the program.
@testset "flatppl_model: a two-parameter response is drawn at its coordinate" begin
    # The lowering reads these laws at a link's coordinate of the location
    # (`_response_coordinate!`) beside the auxiliary at its natural value;
    # each kernel's FlatPPL law takes that pair (`ports`), predictor first.
    law(m, data, y) = let bound = m(; data...) | y
        out = flatppl_model(build_kernel(bound), bound)
        only(l for l in split(out.code, '\n') if startswith(l, "$(only(out.meta.observations)) ~"))
    end
    x = (; x = [-0.5, 0.5, 1.0])
    counts = @rkppl begin
        a ~ Normal(0, 1)
        phi ~ Exponential(1.0)
        y .~ NegativeBinomial2.(exp.(a .+ x), phi)
    end
    @test occursin("NegativeBinomial(y, ((y) / (exp(x))))", law(counts, x, (; y = [1, 2, 0])))
    positive = (; y = [1.2, 0.7, 2.5])
    scale = @rkppl begin
        a ~ Normal(0, 1)
        k ~ Exponential(1.0)
        y .~ Gamma.(k, exp.(a .+ x))
    end
    # FlatPPL's Gamma takes a rate: at log scale `x` it is `exp(-x)`.
    @test occursin("Gamma(y, exp(-(x)))", law(scale, x, positive))
    mean = @rkppl begin
        a ~ Normal(0, 1)
        k ~ Exponential(1.0)
        y .~ Gamma.(k, exp.(a .+ x) ./ k)
    end
    @test occursin("Gamma(y, exp(log(y) - (x)))", law(mean, x, positive))
    weibull = @rkppl begin
        a ~ Normal(0, 1)
        k ~ Exponential(1.0)
        y .~ Weibull.(k, exp.(a .+ x))
    end
    @test occursin("Weibull(y, exp(x))", law(weibull, x, positive))
    beta = @rkppl begin
        a ~ Normal(0, 1)
        phi ~ Exponential(0.2)
        y .~ Beta.(logistic.(a .+ x) .* phi, (1 .- logistic.(a .+ x)) .* phi)
    end
    @test occursin("Beta(((y) * invlogit(x)), ((y) * invlogit(-(x))))",
        law(beta, x, (; y = [0.2, 0.7, 0.45])))
end

@testset "flatppl_model: zero-inflated, hurdle and mixture responses are drawn" begin
    law(m, data, y) = let bound = m(; data...) | y
        out = flatppl_model(build_kernel(bound), bound)
        only(l for l in split(out.code, '\n') if startswith(l, "$(only(out.meta.observations)) ~"))
    end
    x = (; x = [-0.5, 0.5, 1.0], z = [0.2, -0.1, 0.4])
    counts = (; yc = [0, 2, 1])
    # A predicted probability of zero is its linear predictor's `invlogit`,
    # applied once; the rate is drawn at its log coordinate.
    zip = @rkppl begin
        a ~ Normal(0, 1); b ~ Normal(0, 1)
        yc .~ ZeroInflatedPoisson.(exp.(a .+ x), logistic.(b .+ z))
    end
    text = law(zip, x, counts)
    @test occursin("(m, p) -> normalize(superpose(weighted(p, Dirac(0)), " *
        "weighted(1.0 - p, Poisson(exp(m)))))", text)
    @test occursin(r", invlogit\.\(", text)
    hurdle = @rkppl begin
        a ~ Normal(0, 1)
        hu ~ Beta(2.0, 2.0)
        yc .~ HurdlePoisson.(exp.(a .+ x), hu)
    end
    @test occursin("weighted(1.0 - p, normalize(truncate(Poisson(exp(m)), interval(1, inf))))",
        law(hurdle, x, counts))
    y = (; y = [0.1, 1.3, -0.4])
    rows = @rkppl begin
        a ~ Normal(0, 1); c ~ Normal(0, 1)
        s ~ Exponential(1.0); tau ~ Exponential(1.0)
        w = 0.5 .+ 0.4 .* tanh.(c .+ z)
        y .~ MixtureModel.(vcat.(Normal.(a .+ x, s), Normal.(a .+ x, tau)), vcat.(1 .- w, w))
    end
    @test occursin("(m1, m2, s1, s2, p) -> normalize(ksuperpose(Normal, [1.0 - p, p], " *
        "mu = [m1, m2], sigma = [s1, s2]))", law(rows, x, y))
    literal = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1.0); tau ~ Exponential(1.0)
        y .~ MixtureModel.(vcat.(Normal.(a .+ x, s), Normal.(a .+ x .+ 1.0, tau)), Ref([0.3, 0.7]))
    end
    @test occursin("ksuperpose(Normal, [0.3, 0.7], ", law(literal, x, y))
    simplex = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1.0); tau ~ Exponential(1.0)
        w ~ Dirichlet(2, 2.0)
        y .~ MixtureModel.(vcat.(Normal.(a .+ x, s), Normal.(a .+ x .+ 1.0, tau)), Ref(w))
    end
    @test occursin(r"ksuperpose\(Normal, \[w1, w2\], .*, s\d+_w\[1\], s\d+_w\[2\]\)$",
        law(simplex, x, y))
    # A computed pair every row reads (`Ref([1 - w, w])`) is its one
    # probability; RKPPL's `logistic` of a number is FlatPPL's `invlogit`.
    shared = @rkppl begin
        a ~ Normal(0, 1); c ~ Normal(0, 1)
        s ~ Exponential(1.0); tau ~ Exponential(1.0)
        w = logistic(c)
        y .~ MixtureModel.(vcat.(Normal.(a .+ x, s), Normal.(a .+ x .+ 1.0, tau)), Ref([1 - w, w]))
    end
    bound = shared(; x...) | y
    out = flatppl_model(build_kernel(bound), bound)
    @test occursin("ksuperpose(Normal, [1.0 - p, p], ", out.code)
    @test occursin(r"\w+\(port1\) = invlogit\(port1\)", out.code)
    # A weight each row computes with `logistic.(...)` broadcasts a call of
    # RKPPL's helper, which FlatPPL names (ReactiveKernels 0.2.232).
    rowwise = @rkppl begin
        a ~ Normal(0, 1)
        w = logistic.(a .+ z)
        y .~ MixtureModel.(vcat.(Normal.(a .+ x, 1.0), Normal.(a .+ x, 2.0)), vcat.(1 .- w, w))
    end
    bound = rowwise(; x...) | y
    out = flatppl_model(build_kernel(bound), bound)
    @test occursin("ksuperpose(Normal, [1.0 - p, p], ", out.code)
    helper = match(r"(\w+)\(\w+\) = invlogit\(\w+\)", out.code)
    @test helper !== nothing && occursin(helper[1] * ".(", out.code)
end

@testset "flatppl_model: a Student-t response is drawn" begin
    model = @rkppl begin
        a ~ Normal(0.0, 1.0)
        nu ~ Gamma(2.0, 0.1)
        s ~ Exponential(1.0)
        y .~ StudentT.(nu, a .+ x, s)
    end
    bound = model(; x = [0.1, -0.4, 0.9]) | (; y = [0.2, -0.6, 1.7])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin(Regex("$(only(out.meta.observations)) ~ broadcast\\(\\(p1, p2, p3\\) -> " *
        "locscale\\(StudentT\\(p1\\), p2, p3\\), $(var["nu"]), \\w+\\(.*\\), $(var["s"])\\)"), out.code)
    @test !occursin("logweighted", out.code)
end

@testset "flatppl_model: a literal list argument is per-element data" begin
    model = @rkppl begin
        b[1:2] .~ Normal.(0.0, [1.0, 0.4])
        y .~ Normal.(b[g], 1.0)
    end
    bound = model(; g = [1, 2, 2]) | (; y = [0.1, 0.5, -0.2])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin(Regex("$(var["b"]) ~ broadcast\\(\\(p1, p2\\) -> Normal\\(p1, p2\\), 0\\.0, bound\\.(\\w+)\\)"), out.code)
    field = match(Regex("$(var["b"]) ~ .*bound\\.(\\w+)\\)"), out.code)[1]
    @test out.data[field] == [1.0, 0.4]
    # One entry fills every element in Julia's broadcast, which a FlatPPL
    # broadcast over the list does not do: it is refused.
    model = @rkppl begin
        b[1:2] .~ Normal.(0.0, [0.4])
        y .~ Normal.(b[g], 1.0)
    end
    bound = model(; g = [1, 2, 2]) | (; y = [0.1, 0.5, -0.2])
    @test_throws "1 literals for 2 elements" flatppl_model(build_kernel(bound), bound)
    # A list of computed entries (BRM's R2D2 prior scales) is not a value the
    # program reads: the site takes its own density.
    model = @rkppl begin
        R2 ~ Beta(1.0, 1.0)
        b[1:2] .~ Normal.(0.0, [1.0, 0.5 * sqrt(R2 / v)])
        y .~ Normal.(b[g], 1.0)
    end
    bound = model(; g = [1, 2, 2], v = 0.3) | (; y = [0.1, 0.5, -0.2])
    sites, _ = EXT._flatppl_sites(P._bound_plan(bound))
    @test only(s for s in sites if s.name === :b).kernel === :term
end

@testset "flatppl_model: a plate latent is a vector site" begin
    # One number per plate index: a law with shared arguments repeats over the
    # plate (`iid`), one with an argument per index is a function broadcast.
    plate = @rkppl begin
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            e[i] ~ Normal(0, s)
        end
        @plate for k in eachindex(r)
            w[k] ~ Exponential(r[k])
        end
        y .~ Normal.(e .* w[g], 1.0)
    end
    bound = plate(; r = [1.0, 0.75], g = [1, 2, 2]) | (; y = [0.1, 0.2, -0.3])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin("$(var["e"]) ~ iid(Normal(0, $(var["s"])), 3)", sized(out))
    @test occursin(Regex("$(var["w"]) ~ broadcast\\(p1 -> Exponential\\(1\\.0 / \\(p1\\)\\), bound\\.\\w+\\)"), out.code)
    @test out.meta.point[var["e"]] == "cartpow(reals, 3)"
    @test out.meta.point[var["w"]] == "cartpow(interval(0.0, inf), 2)"
end

@testset "flatppl_model: a plate latent's term reads its own plate argument" begin
    # A plate latent with no draw has its density term, which reads an earlier
    # site and, per plate index, an argument the recording program computes
    # from the data. FlatPPL cannot close a term over a kernel's argument, so
    # the earlier part's measure joined with the site's Lebesgue measure is
    # weighted by the term as a function of both fields.
    model = @rkppl begin
        tau ~ Exponential(1.0)
        @plate for k in eachindex(r)
            w[k] ~ restricted(Normal(0.0, tau * r[k]), 0.0, 2.0)
        end
        y .~ Normal.(x .* w[g], 1.0)
    end
    bound = model(; r = [1.0, 0.75], g = [1, 2, 2], x = [1.0, 0.5, -0.4]) |
        (; y = [0.1, 0.5, 0.3])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    tau, w = var["tau"], var["w"]
    domain = "cartpow(interval(0.0, 2.0), 2)"
    @test occursin("$w = elementof($domain)", sized(out))
    term = match(Regex("logweighted\\(functionof\\((\\w+)\\($w, $tau\\), $tau = $tau, $w = $w\\), " *
        "joint\\(Pi_1, joint\\($w = Lebesgue\\(\\Q$domain\\E\\)\\)\\)\\)"), sized(out))
    @test term !== nothing
    # The term reads the plate's argument from the program's own data.
    call = match(Regex("$(term[1])\\($w, $tau\\) = \\w+\\(([^)]*)\\)"), out.code)
    fields = [chop(a; head = length("bound."), tail = 0) for a in split(call[1], ", ")
        if startswith(a, "bound.")]
    @test any(f -> out.data[f] == [1, 2], fields)
end

# A dotted cell's response holds one vector of observations per index: its
# entries in cell order are drawn, with an argument per cell read at each
# entry's cell, and a shared value the cell reads per index is that value.
@testset "flatppl_model: a dotted cell's response is drawn over its entries" begin
    cells = @rkppl begin
        @plate for c in eachindex(y)
            z[c] .~ Normal.(zloc[c], 1.0)
            sigma[c] ~ Exponential(s[c])
            zc = z[c]
            y[c] .~ Normal.(zc[g[c]] .+ t[c], sigma[c])
        end
    end
    data = (; zloc = [zeros(3), zeros(3)], s = [1.0, 0.75],
        g = [[1, 2, 3, 1, 2, 3], [2, 1]], t = [[0.1, 0.5, 0.9, 1.3, 0.2, 0.8], [0.4, 1.1]])
    y = (; y = [[0.3, -0.1, 0.4, 0.2, 0.0, 0.5], [0.1, -0.2]])
    bound = cells(; data...) | y
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    obs = only(out.meta.observations)
    m = match(Regex("$obs ~ broadcast\\(\\(p1, p2\\) -> Normal\\(p1, p2\\), \\w+\\(.*\\), " *
        "$(var["sigma"])\\[bound\\.(\\w+)\\]\\)"), out.code)
    @test m !== nothing
    @test out.data[m[1]] == [1, 1, 1, 1, 1, 1, 2, 2]
    @test occursin(Regex("record\\($obs = bound\\.\\w+\\.values\\)"), out.code)
    shared = @rkppl begin
        sigma ~ Exponential(0.8)
        @plate for c in eachindex(y)
            z[c] .~ Normal.(zloc[c], 1.0)
            zc = z[c]
            y[c] .~ Normal.(zc[g[c]] .+ t[c], sigma)
        end
    end
    bound = shared(; data.zloc, data.g, data.t) | y
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    @test occursin(Regex("$(only(out.meta.observations)) ~ broadcast\\(.*, $(var["sigma"])\\)\$", "m"), out.code)
    # Counts in cells are drawn too, from an integer segment record. Counts with
    # an empty cell are the response's own density term.
    counts = @rkppl begin
        @plate for c in eachindex(y)
            z[c] .~ Normal.(zloc[c], 1.0)
            zc = z[c]
            y[c] .~ Poisson.(exp.(zc[g[c]] .+ t[c]))
        end
    end
    bound = counts(; data.zloc, data.g, data.t) | (; y = [[1, 0, 2, 3, 0, 1], [2, 4]])
    out = flatppl_model(build_kernel(bound), bound)
    obs = only(out.meta.observations)
    @test occursin(Regex("$obs ~ broadcast\\(x -> Poisson\\(exp\\(x\\)\\), "), out.code)
    @test occursin(Regex("record\\($obs = bound\\.\\w+\\.values\\)"), out.code)
    @test EXT._flatppl_cell_observations([[1, 2], [0]])
    @test !EXT._flatppl_cell_observations([[1, 2], Int[]])
    # With as many entries as cells, an argument per cell and one per entry
    # agree only when every cell has one entry.
    @test EXT._flatppl_response_rows((; name = :y), [[0.1], [0.2]]) == (2,)
    @test_throws "same count" EXT._flatppl_response_rows((; name = :y), [[0.1, 0.2], Float64[]])
end

# FlatPPL states no choice between laws: a choice on bound data is, for that
# data, the arm Julia's evaluation selects, and a choice on any other value
# keeps the site's own density.
@testset "flatppl_model: a law chosen by bound data is the selected arm" begin
    model = @rkppl begin
        s ~ flag ? Exponential(1.0) : Gamma(2.0, 0.5)
        y .~ Normal.(0.0, s)
    end
    for (flag, law) in ((false, "Gamma(2.0, (1.0 / 0.5))"), (true, "Exponential(1.0 / (1.0))"))
        bound = model(; flag) | (; y = [0.3, -0.2])
        out = flatppl_model(build_kernel(bound), bound)
        var = Dict(v => k for (k, v) in out.meta.sites)
        @test occursin("$(var["s"]) ~ $law", out.code)
    end
    bound = model(; flag = false) | (; y = [0.3, -0.2])
    plan = P._bound_plan(bound)
    exponential = P.SampledParameter(:s, :exponential, (arg1 = 1.0,), nothing, :s, ())
    gamma = P.SampledParameter(:s, :gamma, (arg1 = 2.0, arg2 = 0.5), nothing, :s, ())
    sampled = P.SampledParameter(:s, :branch, (arg1 = :c,), :positive, :s,
        ((:c, exponential), (true, gamma)))
    @test EXT._flatppl_branch_arm(sampled, plan) === sampled
end

# A simplex is drawn from its Dirichlet law over `stdsimplex(K)` and a
# categorical response from one law of that simplex; an ordered vector is a
# value of `ordered(K)` weighted by its element densities, or of constant
# density for flat elements; a plain vector repeats its element law.
@testset "flatppl_model: a constrained vector is a value of its FlatPPL set" begin
    simplex = @rkppl begin
        p ~ Dirichlet(alpha)
        g .~ Categorical.(Ref(p))
    end
    bound = simplex(; alpha = [1.5, 2.0, 0.8]) | (; g = [1, 3, 2, 1, 2])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    p = var["p"]
    @test occursin(Regex("$p ~ Dirichlet\\(bound\\.\\w+\\)"), out.code)
    @test occursin(Regex("$(only(out.meta.observations)) ~ iid\\(Categorical\\($p\\), 5\\)"), sized(out))
    @test out.meta.point[p] == "stdsimplex(3)"
    ordered = @rkppl begin
        c ~ Ordered(Normal(0.5, 2.0), 3)
        y .~ Normal.(c[g], 0.7)
    end
    bound = ordered(; g = [1, 2, 3, 2, 1]) | (; y = [-0.4, 0.3, 1.2, 0.5, -1.0])
    out = flatppl_model(build_kernel(bound), bound)
    c = Dict(v => k for (k, v) in out.meta.sites)["c"]
    @test occursin("$c = elementof(ordered(3))", sized(out))
    @test occursin(Regex("$c = logweighted\\(\\w+, Lebesgue\\(ordered\\(3\\)\\)\\)"), sized(out))
    flat = @rkppl begin
        c ~ Ordered(Flat(), 3)
        y .~ Normal.(c[g], 0.7)
    end
    bound = flat(; g = [1, 2, 3, 2, 1]) | (; y = [-0.4, 0.3, 1.2, 0.5, -1.0])
    out = flatppl_model(build_kernel(bound), bound)
    c = Dict(v => k for (k, v) in out.meta.sites)["c"]
    @test occursin("Lebesgue(cartprod($c = ordered(3)))", sized(out))
    site(family, args) = EXT._flatppl_vector_site(P.VectorParameter(:t, family, args, 3, :t))
    @test site(:vector_normal, (arg1 = 0.0, arg2 = 1.0)).kernel === :normal
    @test site(:vector_flat, (;)).kernel === :lebesgue
    @test site(:ordered_student_t, (arg1 = 3.0, arg2 = 0.0, arg3 = 1.0)).kernel === :term
    @test_throws "Cholesky" site(:cholesky_corr_lkj, (arg1 = 2.0,))
end

# FlatPPL has no ordinal law: an ordered response is one categorical law per
# row, given by its category log masses at the row's location and the
# cutpoints. Each row receives the same vector, whatever its length.
@testset "flatppl_model: an ordinal response is a categorical law per row" begin
    x = [0.5, -1.0, 1.5, 0.0, -0.5, 1.0]
    yo = [1, 2, 4, 3, 1, 4]
    cumulative = @rkppl begin
        b ~ Normal(0.0, 2.0)
        c ~ Ordered(Normal(0.5, 2.0), n_cuts)
        yo .~ Ordinal.(Cumulative(), LogitLink(), b .* x, Ref(c))
    end
    bound = cumulative(; x, n_cuts = 3) | (; yo)
    out = flatppl_model(build_kernel(bound), bound)
    c = Dict(v => k for (k, v) in out.meta.sites)["c"]
    @test occursin("$(only(out.meta.observations)) ~ broadcast((e, c) -> Categorical(softmax(", out.code)
    @test occursin(", [$c])", out.code)
    @test occursin("log(-expm1((prev - t)))", out.code)
    @test !occursin("Dirac(0)", out.code)
    for n_cuts in (1, 7)
        other = cumulative(; x, n_cuts) | (; yo = min.(yo, n_cuts + 1))
        @test out.code == flatppl_model(build_kernel(other), other).code
    end
    stopping = @rkppl begin
        b ~ Normal(0.0, 1.0)
        t[1:n_cuts] .~ Normal.(0.0, 1.0)
        yo .~ Ordinal.(StoppingRatio(), ProbitLink(), b .* x, Ref(t))
    end
    bound = stopping(; x, n_cuts = 3) | (; yo)
    out = flatppl_model(build_kernel(bound), bound)
    t = Dict(v => k for (k, v) in out.meta.sites)["t"]
    @test occursin("$t ~ iid(Normal(0.0, 1.0), 3)", sized(out))
    @test occursin("totalmass(truncate(Normal(0.0, 1.0), interval(-inf, (t - v))))", out.code)
    @test count("totalmass(", out.code) == 2 && occursin("cumsum(", out.code)
    @test occursin(", [$t])", out.code)
    for n_cuts in (1, 7)
        other = stopping(; x, n_cuts) | (; yo = min.(yo, n_cuts + 1))
        @test out.code == flatppl_model(build_kernel(other), other).code
    end
    # A literal discrimination scales every cutpoint distance (BRM states an
    # omitted one as 1.0); one read from data varies by row: no draw yet.
    plan = P._bound_plan(bound)
    r = only(plan.responses)
    with(d) = P.LikelihoodSpec(r.family, r.link, r.response, r.predictor, r.scale, r.weights,
        r.evidence, r.label, r.trials, r.range; r.n_levels, r.thresholds,
        r.ordinal_structure, discrimination = d)
    lawof(d) = EXT._flatppl_ordinal_law(EXT._flatppl_ordinal_site(with(d), plan).kernel,
        "e", "c")
    @test lawof(1.0) == lawof(nothing)
    @test count("(1.5 * (t - v))", lawof(1.5)) == 2
    @test_throws "discrimination `w`" EXT._flatppl_ordinal_site(with(:w), plan)
    @test_throws "discrimination `0.0`" EXT._flatppl_ordinal_site(with(0.0), plan)
    cumulative_plan = P._bound_plan(cumulative(; x, n_cuts = 3) | (; yo))
    rc = only(cumulative_plan.responses)
    scaled = P.LikelihoodSpec(rc.family, rc.link, rc.response, rc.predictor, rc.scale,
        rc.weights, rc.evidence, rc.label, rc.trials, rc.range; rc.n_levels, rc.thresholds,
        rc.ordinal_structure, discrimination = 1.5)
    @test occursin("log(-expm1((1.5 * (prev - t))))", EXT._flatppl_ordinal_law(
        EXT._flatppl_ordinal_site(scaled, cumulative_plan).kernel, "e", "c"))
end

# A law from a caller's constructor has no FlatPPL law: each of its
# observations is the density term the lowering states for it, weighting a
# point mass at zero that the likelihood observes beside the drawn responses.
const CALLER_LPDF = RK.@kernel caller_normal_lpdf(y, mu) = begin
    value = -0.9189385332046728 - 0.5 * (y - mu) * (y - mu)
    return value
end

@testset "flatppl_model: a caller's law observes its own density term" begin
    mixed = @rkppl begin
        a ~ Normal(0.0, 1.0)
        s ~ Exponential(1.0)
        y .~ Normal.(a, s)
        z .~ LogDensity.(CALLER_LPDF, a .+ x)
    end
    bound = mixed(; x = [0.2, -0.1]) | (; y = [0.3, -0.5], z = [0.1, 0.4])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.inputs)
    y, z = "s3_y", "o_s4_z"
    @test occursin("$y ~ iid(Normal(", out.code)
    @test occursin("K_draws = kernelof(record($y = $y), ", out.code)
    @test occursin(r"K_model = functionof\(joint\(K_draws\(.+\), joint\(o_s4_z = logweighted\(\w+\(.+\), Dirac\(0\)\)\)\), ", out.code)
    @test occursin("L = likelihoodof(K_model, record($y = bound.$(var["y"]), $z = 0))", out.code)
    @test out.meta.observations == [y, z]
    @test sort(collect(values(out.meta.sites))) == ["a", "s"]
    # With no drawn response the likelihood observes the weights alone.
    caller = @rkppl begin
        a ~ Normal(0.0, 1.0)
        z .~ LogDensity.(CALLER_LPDF, a .+ x)
    end
    bound = caller(; x = [0.2, -0.1]) | (; z = [0.1, 0.4])
    out = flatppl_model(build_kernel(bound), bound)
    @test !occursin("K_draws", out.code)
    @test occursin(r"K_model = functionof\(joint\(o_s2_z = logweighted\(", out.code)
    @test out.meta.observations == ["o_s2_z"]
end

# A declaration given a value has no coordinates. The lowering states its
# density in the likelihood, so the program observes it as its density term
# and binds the value.
@testset "flatppl_model: a parameter given a value is an observation" begin
    given = @rkppl begin
        a ~ Normal(0.0, 1.0)
        s ~ Exponential(1.0)
        m ~ Normal(a, s)
        y .~ Normal.(m, s)
    end
    bound = given() | (; m = 0.4, y = [0.1, 0.2])
    built = build_kernel(bound)
    out = flatppl_model(built, bound)
    @test sort(collect(values(out.meta.sites))) == ["a", "s"]
    @test only(filter(startswith("o_"), out.meta.observations)) == "o_s4_m"
    @test occursin(r"o_s4_m = logweighted\(\w+\(.*s1_a.*s2_s.*\), Dirac\(0\)\)", out.code)
    @test 0.4 in values(out.data)
    # The value alone is an observation too.
    alone = @rkppl begin
        a ~ Normal(0.0, 1.0)
        m ~ Normal(a, 1.0)
    end
    bound = alone() | (; m = 0.4)
    out = flatppl_model(build_kernel(bound), bound)
    @test out.meta.observations == ["o_s2_m"]
    @test !occursin("K_draws", out.code)
    # So is a vector declared with elementwise priors.
    levels = @rkppl begin
        a ~ Normal(0.0, 1.0)
        b[1:3] .~ Normal.(a, 1.0)
        y .~ Normal.(b[g], 1.0)
    end
    bound = levels(; g = [1, 2, 3, 3]) | (; b = [0.2, 0.3, 0.5], y = [0.1, 0.2, 0.3, 0.4])
    out = flatppl_model(build_kernel(bound), bound)
    @test collect(values(out.meta.sites)) == ["a"]
    @test "o_s2_b" in out.meta.observations || "o_s3_b" in out.meta.observations
end

# `BetaBinomial(n, alpha, beta)` checks its shapes. One computed from the trial
# point is checked in the program, which answers NaN where Julia rejects the
# point. FlatPPL has no exceptions for the other checks: a shape that is data is
# checked while writing the program, and a site by the set the program declares.
@testset "a checked shape is computed, data or a nonnegative site" begin
    density(m) = RK.flatppl_source(build_kernel(m), m)
    generative(m) = flatppl_model(build_kernel(m), m)
    shape = @rkppl begin
        a ~ Normal(0, 1)
        y ~ D.BetaBinomial(5, exp(a), b)
    end
    shapes = @rkppl begin
        a ~ Normal(0, 1)
        y .~ D.BetaBinomial.(5, exp(a), b)
    end
    for write in (density, generative)
        # The value settles the check and stays data: the text does not hold it.
        out, other = (write(shape(; b) | (; y = 2)) for b in (1.5, 0.25))
        @test out.code == other.code
        @test 1.5 in values(out.data) && 0.25 in values(other.data)
        @test_throws "a check fails for these inputs" write(shape(; b = -1.5) | (; y = 2))
        out, other = (write(shapes(; b) | (; y = [2, 0, 5])) for b in ([0.5, 1.0, 1.5], 0.5:0.5:1.5))
        @test out.code == other.code
        @test out.data == other.data
        @test [0.5, 1.0, 1.5] in values(out.data)
    end
    positive = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1.0)
        y ~ D.BetaBinomial(5, exp(a), s)
    end
    out = generative(positive() | (; y = 2))
    @test sort(collect(values(out.meta.sites))) == ["a", "s"]
    @test occursin("model_logdensity(u) = model(u", density(positive() | (; y = 2)).code)
    # A site given a value is data.
    for write in (density, generative)
        out = write(positive() | (; y = 2, s = 1.5))
        @test 1.5 in values(out.data)
    end
    # Julia stops with an error at a negative shape, which the program could not.
    signed = @rkppl begin
        a ~ Normal(0, 1)
        s ~ Normal(2, 1)
        y ~ D.BetaBinomial(5, exp(a), s)
    end
    for write in (density, generative)
        @test_throws "could be negative" write(signed() | (; y = 2))
    end
end

@testset "a site is nonnegative by its set" begin
    m = @rkppl begin
        real ~ Normal(0, 1)
        positive ~ Exponential(1.0)
        unit ~ Beta(2.0, 2.0)
        above ~ Uniform(0.5, 2.0)
        across ~ Uniform(-0.5, 2.0)
        floored ~ truncated(Normal(0, 1), 1.0, Inf)
        below ~ truncated(Normal(0, 1), -1.0, Inf)
        p ~ Dirichlet(3, 2.0)
        y .~ Normal.(real + positive + unit + above + across + floored + below + p[1], 1.0)
    end
    layout = build_kernel(m() | (; y = [0.1, 0.2])).layout
    @test filter(n -> EXT._flatppl_nonnegative(layout, n), [e.name for e in layout.entries]) ==
        [:positive, :unit, :above, :floored, :p]
end

# A caller's law for a parameter declares its support and its own coordinates.
# The program states the support, FlatPPL chooses the coordinates, and the
# law's density weights the value.
RK.@kernel field_density(value, x, location) = begin
    return -sum((value .- location) .^ 2) / 2 - 0.1 * sum(x .* value)
end
RK.@kernel field_coordinates(u, shape, x, location) = begin
    shared::Float64 = sum(u)
    return u .+ shared
end
RK.@kernel field_inverse(value, shape, x, location) = begin
    total::Float64 = sum(value)
    return value .- total / (length(value) + 1)
end
RK.@kernel field_logjac(u, shape, x, location) = begin
    return log1p(length(u))
end
struct FieldLaw{S} end
for S in (:real, :lower_bounded)
    @eval P.sampling_geometry(::Type{FieldLaw{$(QuoteNode(S))}}, args, shape) =
        P.ParameterGeometry(shape,
            :(length($(args[1]))); support = $(QuoteNode(S)), constrain = field_coordinates,
            unconstrain = field_inverse, logjac = field_logjac)
    @eval P.sampling_distribution_graph(::Type{FieldLaw{$(QuoteNode(S))}}, args::Tuple) = field_density
end
const RealField, BoundedField = FieldLaw{:real}, FieldLaw{:lower_bounded}
RK.@kernel level_density(value, location) = begin
    return -(value - location)^2 / 2
end
struct LevelLaw end
P.sampling_geometry(::Type{LevelLaw}, args, shape) = P.ParameterGeometry(shape, 1;
    support = :real, constrain = (u, shape, a) -> 2.0 * u[1],
    unconstrain = (v, shape, a) -> [v / 2.0], logjac = (u, shape, a) -> log(2.0))
P.sampling_distribution_graph(::Type{LevelLaw}, args::Tuple) = level_density

@testset "flatppl_model: a caller's law for a parameter weights its declared support" begin
    model = @rkppl begin
        a ~ Normal(0.0, 1.0)
        w[1:3] ~ RealField(x, a)
        y .~ Normal.(w, 1.0)
    end
    bound = model(; x = [0.1, 0.2, 0.4]) | (; y = [0.3, -0.5, 0.2])
    out = flatppl_model(build_kernel(bound), bound)
    w = only(k for (k, v) in out.meta.sites if v == "w")
    @test out.meta.point[w] == "cartpow(reals, 3)"
    @test occursin("$w = elementof(cartpow(reals, 3))", sized(out))
    # The law's own coordinates do not enter the program.
    @test !occursin("log1p", out.code)
    # In a plate the site holds one value per cell.
    model = @rkppl begin
        a ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            w[i] ~ LevelLaw(a)
            y[i] ~ Normal(w[i], 1.0)
        end
    end
    bound = model() | (; y = [0.3, -0.5, 0.2])
    out = flatppl_model(build_kernel(bound), bound)
    w = only(k for (k, v) in out.meta.sites if v == "w")
    @test out.meta.point[w] == "cartpow(reals, 3)"
    # Another declared support names no FlatPPL set.
    model = @rkppl begin
        a ~ Normal(0.0, 1.0)
        w[1:3] ~ BoundedField(x, a)
        y .~ Normal.(w, 1.0)
    end
    bound = model(; x = [0.1, 0.2, 0.4]) | (; y = [0.3, -0.5, 0.2])
    @test_throws r"`w`: a caller's law with 3 coordinates and support `:lower_bounded` has no FlatPPL form" flatppl_model(build_kernel(bound), bound)
end

# A recurrence is its packed block, a value of its domain weighted by the
# density the lowering records for it; the observations read its trajectory,
# which ReactiveKernels translates as a FlatPPL `scan`.
@testset "flatppl_model: a recurrence is its packed block" begin
    walk = @rkppl begin
        phi ~ Normal(0, 0.5)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                innovation ~ Normal(0, 1)
                h[t] = phi * h[t - 1] + innovation
            end
        end
        y .~ Normal.(h, 0.3)
    end
    bound = walk(; T = 3) | (; y = [0.1, 0.2, -0.1])
    out = flatppl_model(build_kernel(bound), bound)
    var = Dict(v => k for (k, v) in out.meta.sites)
    z = var["_ppl_scan_z_h"]
    @test occursin("$z = elementof(cartpow(reals, 3))", sized(out))
    @test occursin(Regex("$z = logweighted\\(term\\d+__ppl_scan_z_h, Lebesgue\\(cartpow\\(reals, 3\\)\\)\\)"), sized(out))
    @test occursin("scan(", out.code)
    @test out.meta.point[z] == "cartpow(reals, 3)"
    # A centered recurrence is its states.
    centered = @rkppl begin
        phi ~ Normal(0, 0.5)
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:T
                h[t] ~ Normal(phi * h[t - 1], 1.0)
            end
        end
        y .~ Normal.(h, 0.3)
    end
    bound = centered(; T = 3) | (; y = [0.1, 0.2, -0.1])
    out = flatppl_model(build_kernel(bound), bound)
    h = Dict(v => k for (k, v) in out.meta.sites)["h"]
    @test occursin("$h = elementof(cartpow(reals, 3))", sized(out))
    # A recurrence whose seed packs on its own scale is a vector of its
    # blocks' sets, one vector per block.
    positive = @rkppl begin
        phi ~ Normal(0, 0.5)
        @scan begin
            h[1] ~ Exponential(1.0)
            for t in 2:T
                innovation ~ Normal(0, 1)
                h[t] = phi * h[t - 1] + innovation
            end
        end
        y .~ Normal.(h, 0.3)
    end
    bound = positive(; T = 3) | (; y = [0.1, 0.2, -0.1])
    out = flatppl_model(build_kernel(bound), bound)
    z = Dict(v => k for (k, v) in out.meta.sites)["_ppl_scan_z_h"]
    domain = "cartprod(cartpow(interval(0.0, inf), 1), cartpow(reals, 2))"
    @test out.meta.point[z] == domain
    @test occursin("$z = elementof($domain)", sized(out))
    for T in (2, 8)
        other = positive(; T) | (; y = zeros(T))
        model = flatppl_model(build_kernel(other), other)
        @test model.code == out.code
        @test model.meta.point[z] == "cartprod(cartpow(interval(0.0, inf), 1), cartpow(reals, $(T - 1)))"
    end
    # The function its term calls keeps the seed density's support check:
    # -inf where the first element is below zero.
    fn = only(match(r"^term\d+__ppl_scan_z_h\(.*\) = (t\d+)\("m, sized(out)).captures)
    @test occursin(Regex("^$fn\\(.*\\) = \\(ifelse\\(.*port\\d+\\[1\\].* <= 0.*, \\(-inf\\), ", "m"), out.code)
end

# A recurrence that draws nothing has no packed block: it is a value of the
# innovations the model draws beside it.
@testset "flatppl_model: a recurrence without draws is no site" begin
    path = @rkppl begin
        rate ~ Exponential(1.0)
        z[1:n] .~ Normal.(0.0, 1.0)
        @scan begin
            state[1] = z[1]
            for j in 2:n
                state[j] = exp(-rate * dt[j]) * state[j - 1] + z[j]
            end
        end
        y .~ Normal.(state, 0.3)
    end
    write(n) = let b = path(; n, dt = fill(0.5, n)) | (; y = sin.(1:n))
        flatppl_model(build_kernel(b), b)
    end
    small, large = write(3), write(5)
    @test sort(collect(values(small.meta.sites))) == ["rate", "z"]
    @test !startswith(only(small.meta.observations), "o_")
    @test occursin("scan(", small.code)
    @test small.code == large.code
end

@testset "flatppl_model: a plate scan weights the joint prior once" begin
    centered = @rkppl begin
        rho ~ Beta(2.0, 2.0)
        tau ~ Exponential(1.0)
        @plate for i in eachindex(y)
            @scan begin
                state[1] ~ Normal(0.0, 1.0)
                for t in 2:T
                    state[t] ~ Normal(rho * state[t - 1], tau)
                end
            end
            y[i] .~ Poisson.(exposure[i] .* exp.(state))
        end
    end
    for (n, steps) in ((2, 3), (3, 5))
        plan = centered(; T = steps, exposure = ones(n)) |
            (; y = [ones(Int, steps) for _ in 1:n])
        prior = only(plan.cell_priors)
        out = try
            flatppl_model(build_kernel(plan), plan)
        catch e
            # RK 0.2.224 cannot emit even the observation's per-cell scan.
            # Once that cut translates, a missing prior is never acceptable.
            e isa EXT._FlatPPLNoDraw && e.site === :y &&
                occursin("scan needs real scalar fields", e.reason) || rethrow()
            @test_skip "ReactiveKernels lacks per-cell scan emission"
            continue
        end
        var = Dict(v => k for (k, v) in out.meta.sites)
        seed, draw = var["_rkppl_scan_state_seed_state_1"], var["_rkppl_scan_state_draw_state"]
        @test out.meta.point[seed] == "cartpow(reals, $n)"
        @test out.meta.point[draw] == "cartpow(reals, $(n * (steps - 1)))"
        # Both blocks and both parameters participate in one weight. The
        # observed counts still have their own draw, with no density term.
        weight = "factor1_$(prior)(r.$(var["rho"]), r.$(var["tau"]), r.$seed, r.$draw)"
        @test count(weight, out.code) == 1
        @test occursin("Pi_2 = logweighted(r -> $weight, Pi_1)\nPi_prior = Pi_2", out.code)
        @test occursin("$(only(out.meta.observations)) ~ Poisson.", out.code)
        @test occursin("scan(", out.code)
    end
end

# A density on a definition weights the prior measure by a function of the
# sites the definition reads.
@testset "flatppl_model: a density on a definition weights the prior" begin
    field = @rkppl begin
        x[1:n] .~ Normal.(0, scale)
        total = sum(x)
        total ~ Normal(0, sum_scale)
        y .~ Normal.(x[g], 0.5)
    end
    bound = field(; n = 3, scale = 1.0, sum_scale = 0.5, g = [1, 2, 3, 2]) |
        (; y = [0.2, -0.3, 0.5, 0.1])
    out = flatppl_model(build_kernel(bound), bound)
    x = Dict(v => k for (k, v) in out.meta.sites)["x"]
    @test occursin("$x ~ iid(Normal(0, 1.0), 3)", sized(out)) ||
        occursin(Regex("$x ~ .*Normal"), sized(out))
    @test occursin(Regex("factor1_total\\($x\\) = "), out.code)
    @test occursin(Regex("Pi_(\\d+) = logweighted\\(r -> factor1_total\\(r\\.$x\\), Pi_\\d+\\)\nPi_prior = Pi_\\1"), out.code)

    # Exercise the plan contract even on RK versions without per-cell scans.
    # Add the scalar cell sum itself as a log weight alongside its Normal
    # density. Only the latter needs the authored density catalogue.
    tilted = P._with(bound; cell_priors = [:total])
    combined = flatppl_model(build_kernel(tilted), tilted)
    @test occursin("logweighted(r -> factor1_total(r.$x) + factor2_total(r.$x), Pi_1)",
        combined.code)
end

@testset "flatppl_model: an LKJ factor is its packed block" begin
    # Keep RKPPL's packed chart, weighted by FlatPPL's density at the
    # factor it gives plus the chart's log-Jacobian.
    m = @rkppl begin
        L ~ LKJCholesky(K, 2.0)
        s ~ Exponential(1.0)
        y .~ Normal.(L[2, 1] .+ L[3, 2] .* x, s)
    end
    x, y = [-0.5, 0.5, 1.0], [0.1, 1.3, -0.4]
    bound = m(; x, K = 3) | (; y)
    built = build_kernel(bound)
    out = flatppl_model(built, bound)
    f = only(keys(out.meta.packed))
    @test out.meta.packed[f] == (; site = "L", coordinates = ["L.1", "L.2", "L.3"])
    @test !haskey(out.meta.sites, f) && out.meta.point[f] == "cartpow(reals, 3)"
    @test occursin("$f = elementof(cartpow(reals, 3))", sized(out))
    @test occursin("lkj_$f(u) = transpose(", out.code)
    @test occursin("scan(", out.code) && occursin("weight = 0.5 * (j - i + 1)", out.code)
    @test occursin(Regex("term\\d+_L\\(u\\) = logdensityof\\(LKJCholesky\\(3, 2.0\\), " *
        "transpose\\(.*\\)\\) \\+ .*lkj_logjac\\("), sized(out))
    larger = m(; x, K = 5) | (; y)
    larger_kernel = build_kernel(larger)
    other = flatppl_model(larger_kernel, larger)
    @test other.code == out.code && other.main != out.main
    @test other.meta.point[f] == "cartpow(reals, 10)"
    density = RK.flatppl_source(built, bound)
    @test occursin("scan(", density.code)
    @test density.code == RK.flatppl_source(larger_kernel, larger).code
    # The observations read the factor, not its coordinates.
    @test occursin(Regex("~ broadcast\\(.*lkj_$f\\($f\\)"), out.code)
    @test occursin(Regex("$f = logweighted\\(term\\d+_L, Lebesgue\\(cartpow\\(reals, 3\\)\\)\\)"),
        sized(out))
    # An upper factor is read as such; the law's density reads its transpose,
    # the lower factor of the same coordinates. A shape given as data is bound.
    upper = @rkppl begin
        U ~ LKJCholesky(K, eta, 'U')
        y .~ Normal.(U[1, 2] .+ U[2, 3] .* x, 0.8)
    end
    bound = upper(; x, K = 3, eta = 1.5) | (; y)
    out = flatppl_model(build_kernel(bound), bound)
    f = only(keys(out.meta.packed))
    @test occursin("lkj_$f(u) = lkj_$(f)_upper(", out.code)
    @test occursin(Regex("logdensityof\\(LKJCholesky\\(3, bound\\.\\w+\\), transpose\\(lkj_$(f)_upper\\("),
        sized(out))
    larger = upper(; x, K = 5, eta = 1.5) | (; y)
    @test out.code == flatppl_model(build_kernel(larger), larger).code
end

@testset "flatppl_source: RKPPL's LKJ chart translates at a known size" begin
    # The chart's helpers are loops in Julia, whose lowered code
    # ReactiveKernels does not translate: before, the density stopped at
    # `_ppl_lkj_logdiagonal`.
    F = ReactiveKernelsFlatPPL
    ctx = (; name = "m", definitions = String[], emitted = Dict{Symbol,String}())
    known(k) = F.Operand(string(k), Int, nothing, (k, k))
    u = F.Operand("u", Float64, 3, nothing, false)
    ld = ReactiveKernelsFlatPPL.translate_call(ctx, P._ppl_lkj_logdiagonal, (u, known(3), known(3)))
    @test ld.n == 3 && ld.element === Float64
    @test occursin("m_lkj_logdiagonal(m_lkj_chart(u).ld", ld.code)
    L = ReactiveKernelsFlatPPL.translate_call(ctx, P._ppl_lkj_lower, (u, ld, known(3), known(3)))
    @test L isa F.MatrixOperand && (L.rows, L.cols) == (3, 3)
    w = ReactiveKernelsFlatPPL.translate_call(ctx, P._ppl_lkj_weights, (known(3), known(3)))
    @test w.code == "m_lkj_chart(zeros(3)).weight"
    @test count(contains("scan("), ctx.definitions) == 1
    @test ReactiveKernelsFlatPPL.translate_call(ctx, P._ppl_lkj_logjac, (u, w)).element === Float64
    d = ReactiveKernelsFlatPPL.translate_call(ctx, P._ppl_lkj_logdiagonal_density,
        (ld, known(3), 2.0, -0.5))
    @test occursin("sum(", last(ctx.definitions)) && occursin("ld[i]", last(ctx.definitions))
    @test occursin("indicesof(zeros(3 - 1)) .+ 1", d.code)
    # The shape of a program is a named constant, not a number.
    named = (; ctx..., constants = ["m_c1" => 2.0])
    dn = ReactiveKernelsFlatPPL.translate_call(named, P._ppl_lkj_logdiagonal_density,
        (ld, known(3), F.Operand("bound.m_c1", Float64), F.Operand("bound.m_c2", Float64)))
    @test occursin("bound.m_c1, bound.m_c2", dn.code)
    # A size not known at binding keeps the call's own translation.
    unknown = F.Operand("k", Int, nothing, nothing)
    @test ReactiveKernelsFlatPPL.translate_call(ctx, P._ppl_lkj_logdiagonal, (u, unknown, known(3))) === nothing
    @test ReactiveKernelsFlatPPL.translate_call(ctx, P._ppl_lkj_lower, (u, ld, unknown, known(3))) === nothing
    @test ReactiveKernelsFlatPPL.translate_call(ctx, P._ppl_lkj_logdiagonal_density,
        (ld, known(3), F.Operand("eta", Float64), -0.5)) === nothing
    @test ReactiveKernelsFlatPPL.translate_call(named, P._ppl_lkj_logdiagonal_density,
        (ld, known(3), F.Operand("bound.eta", Float64), -0.5)) === nothing
    m = @rkppl begin
        L ~ LKJCholesky(3, 2.0)
        y .~ Normal.(L[2, 1] .+ L[3, 2] .* x, 1.0)
    end
    bound = m(; x = [-0.5, 0.5, 1.0]) | (; y = [0.1, 1.3, -0.4])
    built = build_kernel(bound)
    @test occursin("_lkj_factor", RK.flatppl_source(built, bound; want = :L).code)
    @test occursin("_lkj_logjac", RK.flatppl_source(built, bound; want = :log_jacobian).code)
    # The whole density: before, the prior's sum over the diagonal was a loop
    # in the program itself and stopped at `a for loop`.
    @test occursin("_lkj_density", RK.flatppl_source(built, bound).code)
end

@testset "a scalar integer is a number the model is loaded with" begin
    # FlatPPL needs array sizes when it compiles. Read from `data.json`, a
    # group count stopped its compiler at `zeros requires a static size`.
    m = @rkppl begin
        a ~ Normal(0.0, 1.0)
        z[1:J] .~ Normal.(0.0, 1.0)
        y .~ Normal.(a .+ z[g], 1.0)
    end
    for J in (3, 4)
        bound = m(; J, g = [1, 2, 3, 1]) | (; y = [0.1, 1.3, -0.4, 0.2])
        built = build_kernel(bound)
        for out in (RK.flatppl_source(built, bound), flatppl_model(built, bound))
            @test !any(v -> v isa Int, values(out.data)) && "J" ∉ values(out.meta.inputs)
        end
        out = RK.flatppl_source(built, bound)
        @test occursin(r"\bn_d\d+_J = external\(integers\)", out.code)
        @test occursin(Regex("\\bn_d\\d+_J = $J\\b"), out.main)
    end
    # An observed count is data, not a size.
    count = @rkppl begin
        a ~ Normal(0.0, 1.0)
        n ~ Poisson(exp(a))
    end
    bound = count() | (; n = 3)
    out = RK.flatppl_source(build_kernel(bound), bound)
    field = only(out.meta.observations)
    @test out.data[field] == 3 && occursin("bound.$field", out.code)
end

# Each number that depends on the size of the data is an input of the model, so
# data of other sizes load the same model. Every size differs here: rows,
# coefficients, groups, categories, and the cells of a plate and their entries.
@testset "one model text serves data of any size" begin
    groups = @rkppl begin
        b[1:p] .~ Normal.(0.0, 1.0)
        s[1:J] .~ Exponential.(1.0)
        z[1:J, 1:L] .~ Normal.(0.0, 1.0)
        w ~ Dirichlet(alpha)
        k .~ Categorical.(Ref(w))
        mu = X * b .+ z[:, 1][g]
        y .~ Normal.(mu, s[g])
    end
    set(n, p, J, L, K) = groups(; X = [cos(i * j) for i in 1:n, j in 1:p], p, J, L,
        g = [mod1(i, J) for i in 1:n], alpha = fill(1.5, K)) |
        (; k = [mod1(i, K) for i in 1:n + 1], y = [sin(i) for i in 1:n])
    cells = @rkppl begin
        a ~ Normal(0.0, 1.0)
        @plate for i in eachindex(y)
            e[i] ~ Normal(a, 1.0)
            y[i] .~ Normal.(e[i], 0.5)
        end
    end
    ragged(widths) = cells() | (; y = [[sin(i + j) for j in 1:n] for (i, n) in enumerate(widths)])
    packed(b, m) = RK.flatppl_source(b, m)
    grown = (set(5, 2, 3, 2, 3), set(8, 3, 4, 5, 6))
    series = (ragged([2, 3]), ragged([1, 4, 2]))
    for (write, bounds) in Iterators.product((packed, flatppl_model), (grown, series))
        a, b = (write(build_kernel(m), m) for m in bounds)
        @test a.code == b.code
        @test a.main != b.main
        @test keys(a.data) == keys(b.data)
        # The main program passes every number the model declares.
        for out in (a, b)
            declared = [m[1] for m in eachmatch(r"^(\w+) = external"m, out.code)]
            @test all(name -> occursin(", $name = ", out.main), declared)
        end
    end
end

# `z[i] .~ Normal.(loc[i], 1)` with a number `loc[i]` is one number per index.
# The column of its empty shapes is data, as the widths of a vector latent are.
@testset "a dotted latent can be one number per index" begin
    model = @rkppl begin
        s ~ Exponential(1.0)
        @plate for i in eachindex(y)
            z[i] .~ Normal.(loc[i], 1)
            y[i] .~ Normal.(z[i], s)
        end
    end
    bounds = (model(; loc = [0.1, -0.2, 0.3]) | (; y = [[0.1, 0.4], [0.3, -0.2], [0.5, 0.6]]),
        model(; loc = [0.5, 0.0, -0.4, 0.2]) | (; y = [[0.2], [0.6, -0.1, 0.4], [0.3, 0.8], [-0.5]]))
    for write in ((b, m) -> RK.flatppl_source(b, m), flatppl_model)
        a, b = (write(build_kernel(m), m) for m in bounds)
        @test a.code == b.code
        @test keys(a.data) == keys(b.data)
        for (out, n) in ((a, 3), (b, 4))
            field = only(k for (k, v) in out.meta.inputs if v == "_rkppl_latent_z_dims")
            @test out.data[field] == zeros(Int, n)
        end
    end
end

# Data a model holds as records: a data-only helper returns a struct, a named
# tuple, or a tuple or vector of them, and a location reads its parts.
struct TableDesign
    x::Vector{Float64}
    index::Vector{Int}
    rows::Int
    label::String
end
struct ScaledFit
    geometry::NamedTuple{(:z, :width),Tuple{Vector{Float64},Int}}
    scale::Float64
end
# A package's own type gives its FlatPPL form with `translate_input`.
struct EdgeList
    edges::Vector{Pair{Int,Int}}
end
Base.getproperty(g::EdgeList, k::Symbol) = k === :from ? first.(getfield(g, :edges)) :
    k === :to ? last.(getfield(g, :edges)) : getfield(g, k)
ReactiveKernelsFlatPPL.translate_input(g::EdgeList) = (; from = g.from, to = g.to, n = length(g.edges))
table_design(x, index, n) = TableDesign(x, index, n, "unread")
nested_design(x, s) = (; x, scale = s, inner = (; unread = [NaN], n = 4))
block_design(n, s) = (; rows = n, scale = s)
two_fits(x) = [ScaledFit((; z = x, width = 3), 0.5), ScaledFit((; z = 2 .* x, width = 3), 1.5)]
two_fits_tuple(x) = Tuple(two_fits(x))
edge_list(from, to) = EdgeList(from .=> to)
indexed_location(a, d) = a .* d.x[d.index]
scaled_location(a, d) = a .* d.x .* d.scale
block_location(z, d) = vec(sum(reshape(z, :, d.rows); dims = 2)) .* d.scale
fits_location(a, fits) = a .* fits[1].geometry.z .+ fits[2].scale
edge_differences(z, g) = z[g.to] .- z[g.from]
labelled_location(a, d) = a .* ncodeunits(d.label) .+ d.x
weighted_total(z, d) = sum(z .* d.x) * d.scale
shifted_location(a, x) = a .+ x

const RECORD_X, RECORD_Y = [-0.5, 0.5, 1.0], (; y = [0.1, 1.3, -0.4])
# The packed density and the generative program of one bound model.
record_programs(m) = (built = build_kernel(m);
    (RK.flatppl_source(built, m), flatppl_model(built, m)))
record_field(out, input) = only(k for (k, v) in out.meta.inputs if v == input)

@testset "a record is bound by its parts" begin
    b = EXT._flatppl_binding(:d, table_design(RECORD_X, [3, 1, 2], 2), "bound.d1")
    @test b.domain == "cartprod(x = cartpow(reals, 3), index = cartpow(integers, 3))"
    @test b.value == Dict("x" => RECORD_X, "index" => [3, 1, 2])
    # An integer is a number: FlatPPL needs sizes when it compiles.
    @test b.text == "record(x = bound.d1.x, index = bound.d1.index, rows = 2)"
    @test first.(b.out) == ["label"]
    # A record of data alone is its field.
    b = EXT._flatppl_binding(:d, (; x = RECORD_X, s = 0.5), "bound.d1")
    @test b.text == "bound.d1" && isempty(b.out)
    # Integers alone need no data.
    b = EXT._flatppl_binding(:d, (; n = 3), "bound.d1")
    @test b.domain === nothing && b.text == "record(n = 3)"
    b = EXT._flatppl_binding(:d, two_fits(RECORD_X), "bound.d1")
    @test sort(collect(keys(b.value))) == ["v1", "v2"]
    @test b.value["v2"] == Dict("geometry" => Dict("z" => 2 .* RECORD_X), "scale" => 1.5)
    @test b.text == EXT._flatppl_binding(:d, two_fits_tuple(RECORD_X), "bound.d1").text
    @test first.(EXT._flatppl_binding(:d, nested_design(RECORD_X, 1.2), "bound.d1").out) ==
        ["inner.unread"]
end

@testset "a location reads the parts of a record" begin
    table = @rkppl begin
        d = table_design(x, index, n)
        a ~ Normal(0.0, 1.0)
        mu = indexed_location(a, d)
        y .~ Normal.(mu, 1.0)
    end
    nested = @rkppl begin
        d = nested_design(x, s)
        a ~ Normal(0.0, 1.0)
        mu = scaled_location(a, d)
        y .~ Normal.(mu, 1.0)
    end
    blocks = @rkppl begin
        d = block_design(n, s)
        z[1:6] .~ Normal.(0.0, 1.0)
        mu = block_location(z, d)
        y .~ Normal.(mu, 1.0)
    end
    fits = @rkppl begin
        d = two_fits(x)
        a ~ Normal(0.0, 1.0)
        mu = fits_location(a, d)
        y .~ Normal.(mu, 1.0)
    end
    tupled = @rkppl begin
        d = two_fits_tuple(x)
        a ~ Normal(0.0, 1.0)
        mu = fits_location(a, d)
        y .~ Normal.(mu, 1.0)
    end
    edges = @rkppl begin
        d = edge_list(from, to)
        z[1:4] .~ Normal.(0.0, 1.0)
        mu = edge_differences(z, d)
        y .~ Normal.(mu, 1.0)
    end
    x = RECORD_X
    for (bound, parts, text) in (
            (table(; x, index = [3, 1, 2], n = 2) | RECORD_Y, ["index", "x"], "rows = 2"),
            (nested(; x, s = 1.2) | RECORD_Y, ["scale", "x"], "inner = record(n = 4)"),
            (blocks(; n = 2, s = 0.7) | RECORD_Y, ["scale"], "rows = 2"),
            (fits(; x) | RECORD_Y, ["v1", "v2"], "width = 3"),
            (tupled(; x) | RECORD_Y, ["v1", "v2"], "width = 3"),
            (edges(; from = [1, 2, 3], to = [2, 3, 4]) | RECORD_Y, ["from", "to"], "n = 3"))
        for out in record_programs(bound)
            field = record_field(out, "d")
            @test sort(collect(keys(out.data[field]))) == parts
            @test occursin("bound.$field.", out.code) && occursin(text, sized(out))
        end
    end
end

@testset "a part without a FlatPPL form is refused where it is read" begin
    labelled = @rkppl begin
        d = table_design(x, index, n)
        a ~ Normal(0.0, 1.0)
        mu = labelled_location(a, d)
        y .~ Normal.(mu, 1.0)
    end
    bound = labelled(; x = RECORD_X, index = [3, 1, 2], n = 2) | RECORD_Y
    @test_throws "label" RK.flatppl_source(build_kernel(bound), bound)
    nested = @rkppl begin
        d = nested_design(x, s)
        a ~ Normal(0.0, 1.0)
        mu = scaled_location(a, d)
        y .~ Normal.(mu, 1.0)
    end
    bound = nested(; x = [NaN, 1.0, 2.0], s = 1.2) | RECORD_Y
    @test_throws r"reads `x` of input d, .* not finite" RK.flatppl_source(build_kernel(bound), bound)
end

# A joint density is cut from the program that records each density. It binds
# the same record as the other laws.
@testset "flatppl_model: a joint density reads a record" begin
    m = @rkppl begin
        d = nested_design(x, s)
        z[1:3] .~ Normal.(0.0, 1.0)
        total = weighted_total(z, d)
        total ~ Normal(0.0, 0.5)
        mu = scaled_location(z, d)
        y .~ Normal.(mu, 1.0)
    end
    bound = m(; x = RECORD_X, s = 1.2) | RECORD_Y
    out = flatppl_model(build_kernel(bound), bound)
    field = record_field(out, "d")
    @test occursin("factor1_total(", out.code)
    @test count("$field = cartprod(", out.code) == 1
end

# The rows of a location that a call computes are checked against the data.
@testset "a location computed by a call" begin
    m = @rkppl begin
        a ~ Normal(0.0, 1.0)
        mu = shifted_location(a, x)
        y .~ Normal.(mu, 1.0)
    end
    bound = m(; x = RECORD_X) | RECORD_Y
    for out in record_programs(bound)
        @test out.data[record_field(out, "x")] == RECORD_X
        @test !occursin("ifelse", out.code)
    end
end

# A class count is the logit slice's length, so the term's text is the same for
# every count. The classes are data: their range is settled while writing.
@testset "a categorical response over the rows of a logit matrix" begin
    m = @rkppl begin
        B[1:2, 1:Km1] .~ Normal.(0, 1)
        E = X * B
        y .~ CategoricalLogit.(eachrow(E))
    end
    X = [1.0 0.2; 1.0 -0.4; 1.0 0.9; 1.0 -1.3]
    term = "cat([0.0], x)[y] - logsumexp(cat([0.0], x))"
    for y in ([1, 2, 1, 2], [3, 1, 2, 3], [5, 1, 4, 2])
        bound = m(; X, Km1 = maximum(y) - 1) | (; y)
        for out in record_programs(bound)
            @test occursin(term, out.code)
            @test out.data[record_field(out, "y")] == y
        end
    end
    # Julia's density is -Inf at every point for a class beyond the logits.
    bound = m(; X, Km1 = 2) | (; y = [1, 2, 4, 3])
    @test_throws "classes from 1 to 4, outside its 3 classes" RK.flatppl_source(build_kernel(bound), bound)
end

# ReactiveKernels refuses a loop on purpose.
@traceable function looped_double(a)
    total = 0.0
    for _ in 1:2
        total += a
    end
    return total
end

@testset "flatppl_model: a response without a draw is its density or refused" begin
    # A censored response has no FlatPPL law. It is its own density term,
    # beside the drawn response.
    censored_y = @rkppl begin
        a ~ Normal(0.0, 1.0)
        w .~ Normal.(a, 1.0)
        y .~ censored.(Normal.(a .+ x, 1.0), lod, 100.0)
    end
    bound = censored_y(; x = [-0.5, 0.5], lod = [-1.0, -1.0]) | (; w = [0.1, 0.3], y = [1.2, -1.0])
    out = flatppl_model(build_kernel(bound), bound)
    @test out.meta.observations == ["s2_w", "o_s3_y"]
    @test occursin(r"o_s3_y = logweighted\(\w+\(.*s1_a.*\), Dirac\(0\)\)", out.code)
    # While ReactiveKernels does not translate the density, that response is
    # refused with ReactiveKernels' reason and why it has no draw. The drawn
    # response does not enter the refusal.
    looped = @rkppl begin
        a ~ Normal(0.0, 1.0)
        w .~ Normal.(a, 1.0)
        y .~ censored.(Normal.(looped_double(a) .+ x, 1.0), lod, 100.0)
    end
    bound = looped(; x = [-0.5, 0.5], lod = [-1.0, -1.0]) | (; w = [0.1, 0.3], y = [1.2, -1.0])
    @test_throws r"`y`: an observation density ReactiveKernels does not translate yet \(.*a for loop.*\), stated because the response has no draw: censored or bounded evidence has no FlatPPL form yet"s flatppl_model(build_kernel(bound), bound)
    prior = @rkppl begin
        a ~ Normal(0, 1)
    end
    @test_throws "observes no response" flatppl_model(build_kernel(prior()), prior())
end

end
