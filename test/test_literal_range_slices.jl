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
function _lr_check(literal, twin, oracle; data = _LR_DATA)
    lit = _lr_build(literal, data)
    ref = twin === nothing ? nothing : _lr_build(twin, data)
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
