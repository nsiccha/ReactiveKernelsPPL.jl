using DifferentiationInterface
using Distributions
using Enzyme
using ReactiveKernels
using ReactiveKernelsPPL
using Test

# A literal range of positions reads a slice of the axis it indexes, as in
# Julia: `M[2:3, :]`, `M[:, 2:3]`, `v[2:3]`, `full[1:2]`, `v[2:end]`,
# `v[1:2:4]`, and BRM's spelling of `2:3` as a call of its `Colon_` binding
# of `Base.:(:)` (snag rkppl-literal-ra-386ee72e, ReactiveKernels todo
# 038zxa8). Each read equals its twin with the endpoints bound as data
# (`a:b`, `1:K`) and the model written in plain Julia, in value and Enzyme
# reverse gradient, in the likelihood, in a prior and as a density factor's
# value.

module LiteralRangeModels
spread(b) = [b, 2b, 3b]
const Colon_ = Base.:(:)
end

const _LR_DATA = (; y = [0.5, 1.0, 2.0, 3.0], a = 2, b = 3, K = 2, n4 = 4)
const _LR_Y2 = (; y = [0.1, 0.2], K = 2)
const _LR_BACKEND = AutoEnzyme(; mode = Enzyme.Reverse)
const _LR_COLON = GlobalRef(LiteralRangeModels, :Colon_)

function _lr_build(body, data; conditioned = (:y,))
    plan = bind_data(lower_rkppl(body, keys(data); mod = LiteralRangeModels,
        conditioned), data)
    return (; plan, built = build_kernel(plan))
end

_lr_bound(plan) = (names = sort!(collect(keys(plan.columns)));
    NamedTuple{Tuple(names)}(Tuple(plan.columns[k] for k in names)))

function _lr_kernel(m, want)
    bound = _lr_bound(m.plan)
    return Base.invokelatest(prepare, m.built.spec;
        have = (:unconstrained, keys(bound)...), want, bound)
end

_lr_value(m, want, u) = Base.invokelatest(_lr_kernel(m, want), u)

function _lr_gradient(m, u)
    prep = Base.invokelatest(prepare_ad, _lr_kernel(m, :posterior), _LR_BACKEND,
        u; active = :unconstrained)
    return Base.invokelatest(ReactiveKernels.ad_value_and_gradient!, prep,
        similar(u), u)[2]
end

function _lr_findiff(f, u; h = cbrt(eps(Float64)))
    return map(eachindex(u)) do i
        up, dn = copy(u), copy(u)
        up[i] += h
        dn[i] -= h
        (f(up) - f(dn)) / (2h)
    end
end

# The literal model equals its data-endpoint twin in every node, and both
# equal the plain-Julia `oracle` of the constrained values, in value and
# gradient.
# A `twin` of `nothing` checks against the oracle alone.
function _lr_check(literal, twin, oracle; data = _LR_DATA, conditioned = (:y,))
    lit = _lr_build(literal, data; conditioned)
    ref = twin === nothing ? nothing : _lr_build(twin, data; conditioned)
    layout = lit.built.layout
    u = [0.37 * sin(1.3 * i) - 0.2 for i in 1:layout.total]
    if ref !== nothing
        @test layout.total == ref.built.layout.total
        for node in (:prior, :likelihood, :posterior)
            @test _lr_value(lit, node, u) ≈ _lr_value(ref, node, u) rtol = 1e-12
        end
    end
    f(w) = oracle(constrain(layout, w), data)
    @test _lr_value(lit, :posterior, u) ≈ f(u) rtol = 1e-12
    g = _lr_gradient(lit, u)
    @test all(isfinite, g)
    ref === nothing || @test g ≈ _lr_gradient(ref, u) rtol = 1e-12
    @test g ≈ _lr_findiff(f, u) rtol = 1e-5 atol = 1e-7
    return lit
end

_lr_vw(nt) = sum(logpdf.(Normal(), nt.v)) + sum(logpdf.(Normal(), nt.w))
_lr_loc(nt, s, d) = sum(logpdf.(Normal.(nt.v .+ s, 1), d.y))

function _lr_matrix_model(read)
    return quote
        v[1:4] .~ Normal.(0, 1)
        w[1:3] .~ Normal.(0, 1)
        M = v * transpose(w)
        s = sum($read)
        y .~ Normal.(v .+ s, 1)
    end
end

_lr_matrix_oracle(sel) = (nt, d) ->
    _lr_vw(nt) + _lr_loc(nt, sum(sel(nt.v * transpose(nt.w))), d)

@testset "literal range slices: computed values and declared arrays" begin
    @testset "rows, columns and a block of a model matrix" begin
        _lr_check(_lr_matrix_model(:(M[2:3, :])), _lr_matrix_model(:(M[a:b, :])),
            _lr_matrix_oracle(M -> M[2:3, :]))
        _lr_check(_lr_matrix_model(:(M[:, 2:3])), _lr_matrix_model(:(M[:, a:b])),
            _lr_matrix_oracle(M -> M[:, 2:3]))
        # A block's data-endpoint twin `M[a:b, 1:K]` gathers on two axes,
        # which a read by one data column does not cover: the plain-Julia
        # oracle and finite differences are its reference.
        _lr_check(_lr_matrix_model(:(M[2:3, 1:2])), nothing,
            _lr_matrix_oracle(M -> M[2:3, 1:2]))
        block(read) = quote
            v[1:4] .~ Normal.(0, 1)
            w[1:3] .~ Normal.(0, 1)
            M = v * transpose(w)
            R = $read
            y .~ Normal.(v .+ sum(R), 1)
        end
        _lr_check(block(:(M[2:3, :])), block(:(M[a:b, :])),
            _lr_matrix_oracle(M -> M[2:3, :]))
    end

    @testset "BRM's `Colon_(2, 3)` reads as `2:3`" begin
        lit = Expr(:call, _LR_COLON, 2, 3)
        _lr_check(_lr_matrix_model(:(M[$lit, :])), _lr_matrix_model(:(M[a:b, :])),
            _lr_matrix_oracle(M -> M[2:3, :]))
        _lr_check(_lr_matrix_model(:(M[:, $lit])), _lr_matrix_model(:(M[:, a:b])),
            _lr_matrix_oracle(M -> M[:, 2:3]))
        # No observation reads `M` here, so `w` and `M` are generated
        # quantities: the density holds `v` alone.
        _lr_check(_lr_matrix_model(:(v[$lit])), _lr_matrix_model(:(v[a:b])),
            (nt, d) -> sum(logpdf.(Normal(), nt.v)) + _lr_loc(nt, sum(nt.v[2:3]), d))
    end

    @testset "a declared vector" begin
        declared(read) = quote
            v[1:4] .~ Normal.(0, 1)
            w[1:3] .~ Normal.(0, 1)
            s = sum($read) + sum(w)
            y .~ Normal.(v .+ s, 1)
        end
        oracle(sel) = (nt, d) -> _lr_vw(nt) + _lr_loc(nt, sum(sel(nt.v)) + sum(nt.w), d)
        _lr_check(declared(:(v[2:3])), declared(:(v[a:b])), oracle(v -> v[2:3]))
        _lr_check(declared(:(v[2:end])), declared(:(v[a:n4])), oracle(v -> v[2:end]))
        _lr_check(declared(:(v[1:(end - 1)])), declared(:(v[1:(n4 - 1)])),
            oracle(v -> v[1:(end - 1)]))
        _lr_check(declared(:(v[1:2:4])), declared(:(v[1:2:n4])), oracle(v -> v[1:2:4]))
        # An empty range reads no positions, as in Julia.
        _lr_check(declared(:(v[3:2])), declared(:(v[b:a])), oracle(v -> v[3:2]))
    end

    @testset "a declared matrix" begin
        matrix(read) = quote
            B[1:3, 1:2] .~ Normal.(0, 1)
            s = sum($read)
            y .~ Normal.(B[:, 1] .+ s, 1)
        end
        oracle(sel) = (nt, d) -> sum(logpdf.(Normal(), nt.B)) +
            sum(logpdf.(Normal.(nt.B[:, 1] .+ sum(sel(nt.B)), 1), d.y))
        d3 = (; y = [0.5, 1.0, 2.0], a = 2, b = 3)
        _lr_check(matrix(:(B[1:1, :])), matrix(:(B[1:(a - 1), :])), oracle(B -> B[1:1, :]);
            data = d3)
        _lr_check(matrix(:(B[2:end, 2])), matrix(:(B[a:b, 2])), oracle(B -> B[2:end, 2]);
            data = d3)
        # A literal range as the one (linear) index of a matrix reads those
        # positions in column-major order, as in Julia.
        _lr_check(matrix(:(B[2:5])), nothing, oracle(B -> B[2:5]); data = d3)
    end

    @testset "a computed vector, named and inline (todo 038zxa8)" begin
        computed(read) = quote
            b ~ Normal(0, 1)
            full = spread(b)
            d = $read
            y .~ Normal.(d, 1)
        end
        oracle = (nt, d) -> logpdf(Normal(), nt.b) +
            sum(logpdf.(Normal.(LiteralRangeModels.spread(nt.b)[1:2], 1), d.y))
        _lr_check(computed(:(full[1:2])), computed(:(full[1:K])), oracle; data = _LR_Y2)
        _lr_check(computed(:(spread(b)[1:2])), computed(:(spread(b)[1:K])), oracle;
            data = _LR_Y2)
        _lr_check(computed(:(full[2:end] .- full[2])), computed(:(full[2:(K + 1)] .- full[2])),
            (nt, d) -> logpdf(Normal(), nt.b) + sum(logpdf.(Normal.(
                LiteralRangeModels.spread(nt.b)[2:end] .- 2nt.b, 1), d.y));
            data = _LR_Y2)
    end

    # A literal range of a data vector, read where the law writes it, is the
    # range its named definition holds (todo 0vibhcu). Until 0.2.99 only the
    # named one was read ("call `:` is not in the slice-1 elementwise
    # vocabulary", or a refusal asking for a definition).
    @testset "a data vector, inside a law" begin
        z, x = cos.(1:12), sin.(1:7)
        data = (; x, z, y = 0.3 .* sin.(2 .* (1:7)))
        model(read, location, scale, definitions...) = begin
            put(ex) = ex === :R ? read :
                ex isa Expr ? Expr(ex.head, map(put, ex.args)...) : ex
            Expr(:block, :(w = z[4:10]), (:($s ~ Normal(0, 1)) for s in (:a, :c, :d))...,
                map(put, definitions)..., put(:(y .~ Normal.($location, $scale))))
        end
        oracle(location, scale) = (nt, d) -> sum(v -> logpdf(Normal(), v), values(nt)) +
            sum(logpdf.(Normal.(location(nt, d.z[4:10]), scale(nt, d.z[4:10])), d.y))
        one(nt, r) = 1.0
        inline = :(z[4:10])
        for (read, location, scale, definitions, f, g) in (
                (inline, :(a .+ c .* R), 1.0, (), (nt, r) -> nt.a .+ nt.c .* r, one),
                (inline, :(a .- R), :(exp.(c .* R)), (),
                    (nt, r) -> nt.a .- r, (nt, r) -> exp.(nt.c .* r)),
                (Expr(:ref, :z, Expr(:call, _LR_COLON, 4, 10)), :R, :(exp.(R .+ d .* x)), (),
                    (nt, r) -> r, (nt, r) -> exp.(r .+ nt.d .* x)),
                (:(z[4:(end - 2)]), :(a .+ R), :(exp.(c .* R)), (),
                    (nt, r) -> nt.a .+ r, (nt, r) -> exp.(nt.c .* r)),
                (inline, :mu, :s, (:(mu = a .+ R), :(s = exp.(c .* R))),
                    (nt, r) -> nt.a .+ r, (nt, r) -> exp.(nt.c .* r)))
            lit = _lr_check(model(read, location, scale, definitions...),
                model(:w, location, scale, definitions...), oracle(f, g); data)
            # Binding takes the slice, once: no evaluation slices again.
            @test any(==(z[4:10]), values(lit.plan.columns))
        end
        # Read whole, a slice keeps its own length, and a lazy arm that is not
        # taken reads nothing.
        _lr_check(model(inline, :(a .+ sum(q) .* x), 1.0, :(q = c .* z[4:9])), nothing,
            oracle((nt, r) -> nt.a .+ sum(nt.c .* z[4:9]) .* x, one); data)
        _lr_check(model(inline, :(a .+ q), 1.0, :(q = k > 3 ? c .* R : z[8:14])), nothing,
            oracle((nt, r) -> nt.a .+ nt.c .* r, one); data = (; data..., k = 4))
        # The program is the same whatever the data's length.
        grown = map((7, 70)) do n
            m = _lr_build(model(:(z[4:end]), :(a .+ c .* R), :(exp.(R .+ d .* x))),
                (; x = sin.(1:n), z = cos.(1:(n + 3)), y = cos.(1:n)))
            string(kernel_expr(m.plan, m.built.layout))
        end
        @test allequal(grown)
        # A range of an observation stays in the program, so a binding may
        # leave the observation absent.
        for read in (:(y[2:end]), :(y[1:6]))
            body = quote
                a ~ Normal(0, 1)
                c ~ Normal(0, 1)
                y .~ Normal.(a .+ c .* x, 1.0)
                t .~ Normal.(a .+ c .* $read, 1.0)
            end
            given = (; x, t = cos.(1:6))
            supplied = (; given..., data.y)
            range = read == :(y[2:end]) ? (2:7) : (1:6)
            _lr_check(body, nothing, (nt, d) -> sum(v -> logpdf(Normal(), v), values(nt)) +
                sum(logpdf.(Normal.(nt.a .+ nt.c .* d.x, 1.0), d.y)) +
                sum(logpdf.(Normal.(nt.a .+ nt.c .* d.y[range], 1.0), d.t));
                data = supplied, conditioned = (:y, :t))
            plan = lower_rkppl(body, supplied; conditioned = (:y, :t))
            absent = bind_data(plan, given)
            u = [0.3, -0.4]
            prior = prepare_query(build_kernel(absent), absent, :prior)
            @test Base.invokelatest(prior, u) ≈ sum(logpdf.(Normal(), u)) rtol = 1e-12
        end
        # refused: in Julia six entries beside seven rows are a
        # `DimensionMismatch`, and positions outside the vector a `BoundsError`.
        for read in (:(z[4:9]), :(z[8:14]), :(z[0:6]), :(z[8:(end + 2)])),
                (location, scale) in ((:(a .+ R), 1.0), (:(a .+ c .* x), :(exp.(c .* R))))
            @test_throws ContractValidationError _lr_build(model(read, location, scale), data)
        end
        # Julia cannot broadcast seven rows with six (todo 1xxjc0j).
        # Distinguish a mismatch inside Normal from one against y.
        bad = model(:((c .* z)[4:9]), :(a .+ x), :(exp.(R)))
        mismatch = "arguments, of sizes (7,) and (6,), do not broadcast with each other"
        @test_throws mismatch _lr_build(bad, data)
        # A purely data slice is checked earlier, as a bound column.
        short = model(:((c .* z)[4:9]), :(a .+ R), 1.0)
        mismatch = "its laws, of size (6,), do not broadcast with its left side, of size (7,)"
        @test_throws mismatch _lr_build(short, data)
    end

    @testset "in a prior" begin
        prior(read) = quote
            v[1:4] .~ Normal.(0, 1)
            z ~ Normal(sum($read), 1)
            y .~ Normal.(v .+ z, 1)
        end
        _lr_check(prior(:(v[2:3])), prior(:(v[a:b])),
            (nt, d) -> sum(logpdf.(Normal(), nt.v)) +
                logpdf(Normal(sum(nt.v[2:3]), 1), nt.z) + _lr_loc(nt, nt.z, d))
    end

    @testset "as a density factor's value" begin
        factor(read) = quote
            b ~ Normal(0, 1)
            sums = $read .* 1.0
            sums .~ Normal.(0, 2.0)
            y .~ Normal.(b, 1)
        end
        m = _lr_check(factor(:(spread(b)[1:2])), factor(:(spread(b)[1:K])),
            (nt, d) -> logpdf(Normal(), nt.b) +
                sum(logpdf.(Normal(0, 2.0), LiteralRangeModels.spread(nt.b)[1:2])) +
                sum(logpdf.(Normal(nt.b, 1), d.y)); data = _LR_Y2)
        @test only(m.plan.factors).name === :sums
    end

    @testset "refused: a literal range outside a declared axis" begin
        # refused: Julia indexing throws BoundsError for v[2:5] of a
        # 4-vector, so binding refuses it with the axis it reads (as it
        # refuses a literal position outside the axis).
        err = try
            _lr_build(quote
                v[1:4] .~ Normal.(0, 1)
                s = sum(v[2:5])
                y .~ Normal.(v .+ s, 1)
            end, _LR_DATA)
            nothing
        catch e
            e
        end
        @test err isa ContractValidationError
        @test occursin("out of bounds", sprint(showerror, err))
        @test occursin("2:5", sprint(showerror, err))
    end
end

@testset "matrix slices and ranges in law arguments" begin
    inline(read) = quote
        a ~ Normal(0, 1)
        y .~ Normal.(a .+ $read, 1.0)
    end
    named(read) = Expr(:block, :(r = $read), inline(:r).args...)
    M = reshape(sin.(1:70), 10, 7)
    data = (; M, n = 7, y = cos.(1:7))
    for (read, r) in ((:(M[4:10, 1]), M[4:10, 1]), (:(M[1, :]), M[1, :]),
            (:(M[4:end, end - 1]), M[4:end, end - 1]),
            (:(M[end, end:-1:1]), M[end, end:-1:1]),
            (:(1:7), 1:7), (:(1:n), 1:7), (:(7:-1:1), 7:-1:1))
        m = _lr_check(inline(read), named(read), (nt, d) ->
            logpdf(Normal(), nt.a) + sum(logpdf.(Normal.(nt.a .+ r, 1), d.y)); data)
        @test any(==(r), values(m.plan.columns))
    end
    for (read, r) in ((:(M[2:4, :]), M[2:4, :]), (:(M[1, 1:0]), M[1, 1:0]))
        y = zero(r)
        m = _lr_build(inline(read), (; M, y))
        @test _lr_value(m, :likelihood, [0.2]) ≈
            sum(logpdf.(Normal.(0.2 .+ r, 1), y))
    end
    for read in (:(M[4:9, 1]), :(M[5:11, 1]), :(M[1, 2:8]), :(M[0, :]), :(1:6))
        # Julia bounds and assignment broadcast checks apply at binding.
        plan = lower_rkppl(inline(read), keys(data); conditioned = (:y,))
        @test_throws ContractValidationError bind_data(plan, data)
    end
    for form in (inline, named)
        body = form(:(firstrow ? M[1, :] : M[20, :]))
        m = _lr_build(body, (; data..., firstrow = true))
        @test _lr_value(m, :likelihood, [0.2]) ≈
            sum(logpdf.(Normal.(0.2 .+ M[1, :], 1), data.y))
        @test_throws ContractValidationError bind_data(m.plan, (; data..., firstrow = false))
    end
    for read in (:(M[1, :]), :(1:n))
        programs = map((3, 21)) do n
            m = _lr_build(inline(read), (; M = ones(2, n), n, y = zeros(n)))
            @test _lr_value(m, :likelihood, [0.2]) ≈
                sum(logpdf.(Normal.(0.2 .+ (read == :(1:n) ? (1:n) : ones(n)), 1), zeros(n)))
            absent = bind_data(m.plan, (; M = ones(2, n), n))
            @test predictive_targets(m.built, absent).y.dims == (n,)
            @test prepare_query(m.built, absent, :observations)([0.2]).y.location ≈
                0.2 .+ (read == :(1:n) ? (1:n) : ones(n))
            m.built.program
        end
        @test allequal(programs)
    end
end

# Snag sum-a-part-of-a-81d664f0: an index that reads only data is as good as a
# literal, since Julia knows its value when the data are bound.
@testset "parts of a data matrix at positions given by data" begin
    M = reshape(sin.(1:12), 4, 3)
    data = (; M, A = reshape(cos.(1:24), 4, 3, 2), eta = [1.0, 2.0, 0.5, -1.0],
        y = [0.3, -0.1, 0.2, 0.7], j = 2, lo = 2, hi = 3, rows = [1, 4],
        keep = [true, false, true, true], g = [2, 1, 2, 3])
    prior(nt) = logpdf(Normal(), nt.a)
    reduced(read) = quote
        a ~ Normal(0, 1)
        w = a .* $read
        out = w .+ eta
        y .~ Normal.(out, 1.0)
    end
    inline(read) = quote
        a ~ Normal(0, 1)
        y .~ Normal.(a .* $read .+ eta, 1.0)
    end
    oracle(r) = (nt, d) -> prior(nt) + sum(logpdf.(Normal.(nt.a .* r .+ d.eta, 1), d.y))

    for (read, r) in ((:(sum(M[2:3, j])), sum(M[2:3, 2])),
            (:(sum(M[j:3, 1])), sum(M[2:3, 1])),
            (:(sum(M[2:size(M, 1), 2])), sum(M[2:4, 2])),
            (:(sum(M[2:3, [1, 2]])), sum(M[2:3, 1:2])),
            (:(sum(M[:, j])), sum(M[:, 2])),
            (:(maximum(M[lo:end, j])), maximum(M[2:4, 2])),
            (:(sum(M[rows, 1])), sum(M[[1, 4], 1])),
            (:(sum(M[keep, j + 1])), sum(M[[1, 3, 4], 3])),
            (:(sum(M[lo:hi, g[1]])), sum(M[2:3, 2])),
            (:(sum(A[2:3, j, 1])), sum(data.A[2:3, 2, 1])))
        _lr_check(reduced(read), nothing, oracle(r); data)
        @test _lr_value(_lr_build(inline(read), data), :posterior, [0.4]) ≈
            oracle(r)((; a = 0.4), data) rtol = 1e-12
    end

    # One value per observation, from names alone.
    for (read, r) in ((:(M[:, j]), M[:, 2]), (:(M[g, 1]), M[data.g, 1]))
        _lr_check(inline(read), nothing, oracle(r); data)
    end

    # A matrix computed from data reads as the data do.
    computed = quote
        a ~ Normal(0, 1)
        N = M .* 2
        y .~ Normal.(a .* sum(N[2:3, j]) .+ eta, 1.0)
    end
    _lr_check(computed, nothing, oracle(2 * sum(M[2:3, 2])); data)

    # In a prior, and in the arm of a conditional that is not taken, whose
    # positions Julia never reads.
    located = quote
        a ~ Normal(sum(M[2:3, j]), 1)
        y .~ Normal.(a .+ eta, 1.0)
    end
    _lr_check(located, nothing, (nt, d) -> logpdf(Normal(sum(M[2:3, 2]), 1), nt.a) +
        sum(logpdf.(Normal.(nt.a .+ d.eta, 1), d.y)); data)
    chosen = :(lo > 1 ? sum(M[2:3, j]) : sum(M[2:9, j]))
    _lr_check(reduced(chosen), nothing, oracle(sum(M[2:3, 2])); data)
    plan = lower_rkppl(reduced(chosen), keys(data); mod = LiteralRangeModels,
        conditioned = (:y,))
    @test_throws "BoundsError" bind_data(plan, (; data..., lo = 1))

    # Positions outside the matrix are Julia's `BoundsError`, and a part
    # shorter than the observations does not broadcast with them.
    for read in (:(sum(M[2:9, j])), :(sum(M[2:3, j + 5])))
        @test_throws "BoundsError" _lr_build(reduced(read), data)
    end
    @test_throws ContractValidationError _lr_build(inline(:(M[rows, 1])), data)

    # The rows of a product are gathered in the program: no matrix with one
    # row per observation is bound.
    product = quote
        b[1:3] .~ Normal.(0, 1)
        y .~ Normal.(M[g, :] * b .+ eta, 1.0)
    end
    m = _lr_check(product, nothing, (nt, d) -> sum(logpdf.(Normal(), nt.b)) +
        sum(logpdf.(Normal.(M[d.g, :] * nt.b .+ d.eta, 1), d.y)); data)
    @test !any(==(M[data.g, :]), values(m.plan.columns))

    # One program serves every size of the data and every position.
    programs = map(((4, 2), (40, 3))) do (n, j)
        m = _lr_build(reduced(:(sum(M[2:size(M, 1), j]))),
            (; M = ones(n, 3), j, eta = zeros(n), y = zeros(n)))
        @test _lr_value(m, :likelihood, [0.2]) ≈
            sum(logpdf.(Normal.(0.2 * (n - 1), 1), zeros(n)))
        string(kernel_expr(m.plan, m.built.layout))
    end
    @test allequal(programs)
end

# The rows of a data matrix that each observation reads, `M[g, :] * b`: one
# value per observation, wherever the product is written. `M` has one row per
# group, so its rows are not the observations.
@testset "rows of a data matrix gathered per observation" begin
    M = [1.0 2.0; 3.0 4.0]
    data = (; M, g = [2, 1, 2, 2, 1], eta = [1.0, 2.0, 0.5, 0.0, -1.0],
        y = [0.3, -0.1, 0.2, 0.4, 0.6])
    model(lines...) = Expr(:block, :(b[1:2] .~ Normal.(0, 1)), lines...)
    oracle(scale) = (nt, d) -> sum(logpdf.(Normal(), nt.b)) +
        sum(logpdf.(Normal.(scale .* (d.M[d.g, :] * nt.b) .+ d.eta, 1), d.y))
    observed = :(y .~ Normal.(r .+ eta, 1.0))
    doubled = :(M2 = M .* 2)
    for (name, scale, ast) in (
            ("in the law", 1, model(:(y .~ Normal.(M[g, :] * b .+ eta, 1.0)))),
            ("on its own line", 1, model(:(r = M[g, :] * b), observed)),
            ("with an offset", 1, model(:(r = M[g, :] * b .+ eta), :(y .~ Normal.(r, 1.0)))),
            ("as columns", 1, model(:(r = Mt[:, g]' * b), observed)),
            ("named rows", 1, model(:(G = M[g, :]), :(y .~ Normal.(G * b .+ eta, 1.0)))),
            ("computed matrix in the law", 2,
                model(doubled, :(y .~ Normal.(M2[g, :] * b .+ eta, 1.0)))),
            ("computed matrix on its own line", 2,
                model(doubled, :(r = M2[g, :] * b), observed)))
        @testset "$name" begin
            d = name == "as columns" ? (; data..., Mt = permutedims(M)) : data
            m = _lr_check(ast, nothing, oracle(scale); data = d)
            # No matrix with one row per observation is bound.
            @test !any(v -> v isa AbstractMatrix && size(v, 1) == length(d.y),
                values(m.plan.columns))
        end
    end

    # Classify named gathers independently. G and H are read only as the
    # matrix of a product, in a definition and in the law respectively.
    # K is also read inside the coefficients, so it needs its bound value.
    let P = ReactiveKernelsPPL
        det = Pair{Symbol,Any}[:G => :(M[g, :]), :H => :(M[h, :]), :K => :(M[k, :]),
            :r => :(G * b .+ K * (sum(K) .* b))]
        sample = [P.SampleStmt(:y, :(Normal.(H * b .+ r, 1.0)), true)]
        defs = Dict(P._hoist_data_gather_indices!(sample, det, Set([:M, :g, :h, :k]),
            Set(first.(det))))
        @test defs[:G] == :(M[g, :])
        @test defs[:H] == :(M[h, :])
        @test defs[:K] isa Symbol && defs[defs[:K]].args[end] == :(M[k, :])
    end

    # The coefficients may be an expression, for a declared array's rows too.
    # Its data (`s`) have one value per column, not per observation.
    scaled = (; data..., s = [0.5, 2.0])
    for (w, value) in ((:(0.5 .* b), nt -> 0.5 .* nt.b), (:(s .* b), nt -> scaled.s .* nt.b),
            (:(exp.(b)), nt -> exp.(nt.b)), (:(B * b), nt -> nt.B * nt.b))
        declared = model(:(B[1:2, 1:2] .~ Normal.(0, 1)), :(z[1:2, 1:2] .~ Normal.(0, 1)),
            :(r = M[g, :] * $w .+ z[g, :] * $w), :(y .~ Normal.(r .+ sum(B) .+ eta, 1.0)))
        _lr_check(declared, nothing, (nt, d) -> sum(logpdf.(Normal(), nt.b)) +
            sum(logpdf.(Normal(), nt.B)) + sum(logpdf.(Normal(), nt.z)) +
            sum(logpdf.(Normal.((d.M .+ nt.z)[d.g, :] * value(nt) .+ sum(nt.B) .+ d.eta, 1),
                d.y)); data = scaled)
    end

    # One program serves every number of groups and observations. Preparation
    # generates fresh local names, so check that the emitted body stays the same size.
    nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init = 0) : 1
    named = model(:(r = M[g, :] * b), observed)
    programs = map(((2, 5), (7, 40))) do (J, n)
        m = _lr_build(named, (; M = ones(J, 2), g = mod1.(1:n, J), eta = zeros(n), y = zeros(n)))
        (source = string(kernel_expr(m.plan, m.built.layout)),
            emitted_size = nodes(ReactiveKernels.code_expr(_lr_kernel(m, :posterior))))
    end
    @test allequal(map(p -> p.source, programs))
    @test allequal(map(p -> p.emitted_size, programs))

    # The index selects rows as in Julia, so a mask does too.
    kept = (; data..., M = [1.0 2.0; 3.0 4.0; 5.0 6.0], g = [true, false, true],
        eta = [1.0, 2.0], y = [0.3, -0.1])
    for ast in (named, model(:(y .~ Normal.(M[g, :] * b .+ eta, 1.0))),
            model(:(M2 = M .* 1), :(r = M2[g, :] * b), observed))
        _lr_check(ast, nothing, oracle(1); data = kept)
    end

    # A row outside the matrix, a matrix whose columns are not `b`'s, and rows
    # that are not one per observation.
    outside = _lr_build(named, (; data..., g = [2, 1, 3, 2, 1]))
    @test_throws BoundsError _lr_value(outside, :posterior, [0.3, -0.2])
    @test_throws "DimensionMismatch" _lr_build(named, (; data..., M = ones(2, 3)))
    @test_throws "DimensionMismatch" _lr_build(named, (; data..., g = [2, 1, 2]))
end
