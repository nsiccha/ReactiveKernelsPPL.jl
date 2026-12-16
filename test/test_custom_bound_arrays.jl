module CustomBoundArraysTests
using Test
using LinearAlgebra
using SparseArrays
using ReactiveKernels
using ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
import Distributions as D
import Enzyme

# ── Reporter's minimal lazy matrix reproducer ─────────────────────────────

struct _MiniLazy <: AbstractMatrix{Float64}
    x::Vector{Float64}
    m::Int
end
Base.size(A::_MiniLazy) = (length(A.x), A.m)
Base.getindex(A::_MiniLazy, i::Int, j::Int) = sin(j * A.x[i])
Base.:*(A::_MiniLazy, v::AbstractVector) =
    [sum(sin(j * A.x[i]) * v[j] for j in 1:A.m) for i in eachindex(A.x)]
_make_mini(x, m) = _MiniLazy(collect(Float64, x), m)

# ── Strict zero-getindex lazy linear operator ─────────────────────────────
# Represents A[i, j] = x[i] * w[j] + c[j] in O(n + m) storage and O(n + m)
# matvec / adjoint-matvec time. Any call to `getindex` throws immediately, so
# every stage (bind_data, validation, build_kernel, prepare_query,
# prepare_sampler, Enzyme Reverse AD, entry_data, entry_kernel, frozen_values,
# and runtime-input queries) proves it never densifies or element-scans `A`.

struct _NoGetIndexOp <: AbstractMatrix{Float64}
    x::Vector{Float64}
    w::Vector{Float64}
    c::Vector{Float64}
    m::Int
end

Base.size(A::_NoGetIndexOp) = (length(A.x), A.m)
Base.getindex(::_NoGetIndexOp, ::Int, ::Int) =
    error("unexpected elementwise getindex on _NoGetIndexOp")

function LinearAlgebra.mul!(y::AbstractVector, A::_NoGetIndexOp, v::AbstractVector)
    length(v) == A.m || throw(DimensionMismatch("expected length $(A.m), got $(length(v))"))
    length(y) == length(A.x) ||
        throw(DimensionMismatch("expected output length $(length(A.x)), got $(length(y))"))
    T = promote_type(Float64, eltype(v))
    sw = zero(T)
    sc = zero(T)
    @inbounds for j in 1:A.m
        vj = v[j]
        sw += A.w[j] * vj
        sc += A.c[j] * vj
    end
    @inbounds for i in eachindex(y, A.x)
        y[i] = A.x[i] * sw + sc
    end
    return y
end

function Base.:*(A::_NoGetIndexOp, v::AbstractVector)
    T = promote_type(Float64, eltype(v))
    y = Vector{T}(undef, length(A.x))
    return LinearAlgebra.mul!(y, A, v)
end

function LinearAlgebra.mul!(y::AbstractVector, At::Adjoint{Float64,_NoGetIndexOp},
        v::AbstractVector)
    A = parent(At)
    length(v) == length(A.x) ||
        throw(DimensionMismatch("expected length $(length(A.x)), got $(length(v))"))
    length(y) == A.m || throw(DimensionMismatch("expected output length $(A.m), got $(length(y))"))
    T = promote_type(Float64, eltype(v))
    sx = zero(T)
    s1 = zero(T)
    @inbounds for i in eachindex(v, A.x)
        vi = v[i]
        sx += A.x[i] * vi
        s1 += vi
    end
    @inbounds for j in 1:A.m
        y[j] = A.w[j] * sx + A.c[j] * s1
    end
    return y
end

function Base.:*(At::Adjoint{Float64,_NoGetIndexOp}, v::AbstractVector)
    T = promote_type(Float64, eltype(v))
    y = Vector{T}(undef, size(At, 1))
    return LinearAlgebra.mul!(y, At, v)
end

function _make_no_getindex(x::AbstractVector{<:Real}, m::Int)
    xf = collect(Float64, x)
    w = [0.4 + 0.15 * j for j in 1:m]
    c = [(-1.0)^j * 0.1 * j for j in 1:m]
    return _NoGetIndexOp(xf, w, c, m)
end

_dense_ref(A::_NoGetIndexOp) =
    Float64[A.x[i] * A.w[j] + A.c[j] for i in eachindex(A.x), j in 1:A.m]

_make_count_op(x::AbstractVector{<:Real}) = _make_no_getindex(x, count(>(0.0), x) + 1)

_make_sparse_op(x::AbstractVector{<:Real}) =
    sparse(1:length(x), 1:length(x), collect(Float64, x), length(x), length(x))
_make_diag_op(x::AbstractVector{<:Real}) = Diagonal(collect(Float64, x))
_make_lower_op(X::AbstractMatrix{<:Real}) = LowerTriangular(Matrix{Float64}(X))
_make_bitvec(x::AbstractVector{<:Real}) = x .> 0.0
_make_bitmat(X::AbstractMatrix{<:Real}) = X .> 0.0
_make_dense_view(X::AbstractMatrix{<:Real}) = view(X, :, 1)
_make_dense_adj(X::AbstractMatrix{<:Real}) = X'
_make_dense_trans(X::AbstractMatrix{<:Real}) = transpose(X)
_make_range(x::AbstractVector{<:Real}) = 1:length(x)

@testset "reporter _MiniLazy reproducer stays custom through bind_data and entry_data" begin
    m_mini = @rkppl begin
        A = _make_mini(x, m)
        beta[1:m] .~ Normal.(0.0, 1.0)
        f = A * beta
        y .~ Normal.(f, 1.0)
    end
    x = [0.1, 0.4, 0.9]
    y = [0.2, 0.5, 0.8]
    b = m_mini(; x, m = 4) | (; y)
    @test typeof(b.columns[:A]) === _MiniLazy
    @test typeof(entry_data(b).A) === _MiniLazy
    built = build_kernel(b)
    u = [0.3, -0.2, 0.5, 0.1]
    q = prepare_query(built, b, (:f,))
    expected = _make_mini(x, 4) * u
    @test Base.invokelatest(q, u) ≈ expected
    ek = ReactiveKernels.prepare(entry_kernel(built, b; want = :f))
    @test Base.invokelatest(ek, u, entry_data(b)) ≈ expected
end

@testset "custom AbstractMatrix data-only definition never calls getindex through bind, query, AD, and entry_kernel" begin
    # Nonlinear-link likelihood exercises default RK preparation end-to-end
    # (including Enzyme Reverse AD and _MatMulStep -> LinearAlgebra.mul!).
    m_def = @rkppl begin
        A = _make_no_getindex(x, m)
        beta[1:m] .~ Normal.(0.0, 1.0)
        s ~ Exponential(1.0)
        f = A * beta
        y .~ Normal.(exp.(f), s)
    end
    m_dense = @rkppl begin
        beta[1:m] .~ Normal.(0.0, 1.0)
        s ~ Exponential(1.0)
        f = A * beta
        y .~ Normal.(exp.(f), s)
    end
    x = [-0.6, 0.15, 0.45, 1.1, 1.7]
    y = [0.3, -0.2, 0.8, 0.4, -0.5]
    m = 4
    b_def = m_def(; x, m) | (; y)
    @test typeof(b_def.columns[:A]) === _NoGetIndexOp
    @test typeof(entry_data(b_def).A) === _NoGetIndexOp

    op = _make_no_getindex(x, m)
    b_dense = m_dense(; A = _dense_ref(op), m) | (; y)
    b_direct = m_dense(; A = op, m) | (; y)
    @test typeof(b_direct.columns[:A]) === _NoGetIndexOp

    built_def = build_kernel(b_def)
    built_dense = build_kernel(b_dense)
    built_direct = build_kernel(b_direct)
    u = [0.35, -0.4, 0.25, 0.7, -0.15]

    qf_def = prepare_query(built_def, b_def, (:f,))
    qf_dense = prepare_query(built_dense, b_dense, (:f,))
    qf_direct = prepare_query(built_direct, b_direct, (:f,))
    @test Base.invokelatest(qf_def, u) ≈ Base.invokelatest(qf_dense, u) atol = 1e-12
    @test Base.invokelatest(qf_direct, u) ≈ Base.invokelatest(qf_dense, u) atol = 1e-12

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    s_def = prepare_sampler(built_def, b_def, u; backend)
    s_dense = prepare_sampler(built_dense, b_dense, u; backend)
    s_direct = prepare_sampler(built_direct, b_direct, u; backend)
    g_def, g_dense, g_direct = similar(u), similar(u), similar(u)
    lp_def, _ = Base.invokelatest(sampler_value_and_gradient!, s_def, g_def, u)
    lp_dense, _ = Base.invokelatest(sampler_value_and_gradient!, s_dense, g_dense, u)
    lp_direct, _ = Base.invokelatest(sampler_value_and_gradient!, s_direct, g_direct, u)
    @test lp_def ≈ lp_dense atol = 1e-12
    @test g_def ≈ g_dense atol = 1e-12
    @test lp_direct ≈ lp_dense atol = 1e-12
    @test g_direct ≈ g_dense atol = 1e-12

    # Linear-Gaussian Normal likelihood runs with default RK bound least-squares
    # statistics enabled and 0 getindex calls on the lazy operator (both from a
    # data-only definition and passed directly as data), matching the dense
    # reference where array-backed least-squares statistics apply (RK 0.2.27).
    m_lin = @rkppl begin
        A = _make_no_getindex(x, m)
        beta[1:m] .~ Normal.(0.0, 1.0)
        s ~ Exponential(1.0)
        f = A * beta
        y .~ Normal.(f, s)
    end
    m_lin_dense = @rkppl begin
        beta[1:m] .~ Normal.(0.0, 1.0)
        s ~ Exponential(1.0)
        f = A * beta
        y .~ Normal.(f, s)
    end
    b_lin = m_lin(; x, m) | (; y)
    b_lin_direct = m_lin_dense(; A = op, m) | (; y)
    b_lin_dense = m_lin_dense(; A = _dense_ref(op), m) | (; y)
    @test typeof(b_lin.columns[:A]) === _NoGetIndexOp
    @test typeof(b_lin_direct.columns[:A]) === _NoGetIndexOp
    built_lin = build_kernel(b_lin)
    built_lin_direct = build_kernel(b_lin_direct)
    built_lin_dense = build_kernel(b_lin_dense)
    s_lin = prepare_sampler(built_lin, b_lin, u; backend)
    s_lin_direct = prepare_sampler(built_lin_direct, b_lin_direct, u; backend)
    s_lin_dense = prepare_sampler(built_lin_dense, b_lin_dense, u; backend)
    g_lin, g_lin_direct, g_lin_dense = similar(u), similar(u), similar(u)
    lp_lin, _ = Base.invokelatest(sampler_value_and_gradient!, s_lin, g_lin, u)
    lp_lin_direct, _ = Base.invokelatest(sampler_value_and_gradient!, s_lin_direct, g_lin_direct, u)
    lp_lin_dense, _ = Base.invokelatest(sampler_value_and_gradient!, s_lin_dense, g_lin_dense, u)
    @test Base.invokelatest(s_lin, u) ≈ lp_lin_dense atol = 1e-12
    @test Base.invokelatest(s_lin_direct, u) ≈ lp_lin_dense atol = 1e-12
    @test lp_lin ≈ lp_lin_dense atol = 1e-12
    @test g_lin ≈ g_lin_dense atol = 1e-12
    @test lp_lin_direct ≈ lp_lin_dense atol = 1e-12
    @test g_lin_direct ≈ g_lin_dense atol = 1e-12

    # Same built entry_kernel serves a second binding with different runtime n and m.
    ek = ReactiveKernels.prepare(entry_kernel(built_def, b_def; want = :sampler))
    @test Base.invokelatest(ek, u, entry_data(b_def)) ≈ lp_dense atol = 1e-12
    x2 = [0.2, 0.5, 0.8, 1.3, 1.6, 2.0, 2.4]
    y2 = [0.1, -0.4, 0.2, 0.7, -0.1, 0.3, 0.6]
    b_def2 = m_def(; x = x2, m = 3) | (; y = y2)
    @test typeof(b_def2.columns[:A]) === _NoGetIndexOp
    u2 = [0.2, -0.3, 0.5, 0.1]
    b_dense2 = m_dense(; A = _dense_ref(_make_no_getindex(x2, 3)), m = 3) | (; y = y2)
    lp_dense2 = Base.invokelatest(prepare_query(built_dense, b_dense2, :sampler), u2)
    @test Base.invokelatest(ek, u2, entry_data(b_def2)) ≈ lp_dense2 atol = 1e-12
end

@testset "adjoint wrapper over custom operator is preserved without getindex" begin
    m_adj = @rkppl begin
        At = _make_no_getindex(x, m)'
        alpha[1:length(x)] .~ Normal.(0.0, 1.0)
        g = At * alpha
        y .~ Normal.(exp.(g), 1.0)
    end
    m_dense = @rkppl begin
        alpha[1:length(x)] .~ Normal.(0.0, 1.0)
        g = At * alpha
        y .~ Normal.(exp.(g), 1.0)
    end
    x = [0.2, -0.5, 0.8, 1.3, -0.1]
    m = 3
    y = [0.4, -0.3, 0.9]
    b_adj = m_adj(; x, m) | (; y)
    @test typeof(b_adj.columns[:At]) === Adjoint{Float64,_NoGetIndexOp}

    built_adj = build_kernel(b_adj)
    At_dense = Matrix(_dense_ref(_make_no_getindex(x, m))')
    b_dense = m_dense(; x, At = At_dense) | (; y)
    built_dense = build_kernel(b_dense)
    u = [0.1, -0.4, 0.6, -0.2, 0.3]

    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    s_adj = prepare_sampler(built_adj, b_adj, u; backend)
    s_dense = prepare_sampler(built_dense, b_dense, u; backend)
    g_adj, g_dense = similar(u), similar(u)
    lp_adj, _ = Base.invokelatest(sampler_value_and_gradient!, s_adj, g_adj, u)
    lp_dense, _ = Base.invokelatest(sampler_value_and_gradient!, s_dense, g_dense, u)
    @test lp_adj ≈ lp_dense atol = 1e-12
    @test g_adj ≈ g_dense atol = 1e-12

    # Linear-Gaussian Normal likelihood with a tall adjoint (`6 × 3`, n_obs > n_param)
    # runs with default RK bound least-squares statistics enabled and 0 getindex
    # calls on the wrapped operator, matching both dense Matrix and dense Adjoint
    # references.
    m_adj_lin = @rkppl begin
        At = _make_no_getindex(x, m)'
        alpha[1:length(x)] .~ Normal.(0.0, 1.0)
        s ~ Exponential(1.0)
        g = At * alpha
        y .~ Normal.(g, s)
    end
    m_adj_lin_dense = @rkppl begin
        alpha[1:length(x)] .~ Normal.(0.0, 1.0)
        s ~ Exponential(1.0)
        g = At * alpha
        y .~ Normal.(g, s)
    end
    x_lin = [0.25, -0.6, 1.1]
    m_lin_rows = 6
    y_lin = [0.4, -0.3, 0.9, -0.1, 0.5, -0.2]
    op_lin = _make_no_getindex(x_lin, m_lin_rows)
    b_adj_lin = m_adj_lin(; x = x_lin, m = m_lin_rows) | (; y = y_lin)
    b_adj_lin_direct = m_adj_lin_dense(; x = x_lin, At = op_lin') | (; y = y_lin)
    b_adj_lin_dense = m_adj_lin_dense(; x = x_lin, At = Matrix(_dense_ref(op_lin)')) | (; y = y_lin)
    b_adj_lin_dense_adj = m_adj_lin_dense(; x = x_lin, At = _dense_ref(op_lin)') | (; y = y_lin)
    @test typeof(b_adj_lin.columns[:At]) === Adjoint{Float64,_NoGetIndexOp}
    @test typeof(b_adj_lin_direct.columns[:At]) === Adjoint{Float64,_NoGetIndexOp}
    @test typeof(entry_data(b_adj_lin).At) === Adjoint{Float64,_NoGetIndexOp}
    @test typeof(entry_data(b_adj_lin_direct).At) === Adjoint{Float64,_NoGetIndexOp}

    built_adj_lin = build_kernel(b_adj_lin)
    built_adj_lin_direct = build_kernel(b_adj_lin_direct)
    built_adj_lin_dense = build_kernel(b_adj_lin_dense)
    built_adj_lin_dense_adj = build_kernel(b_adj_lin_dense_adj)
    u_lin = [0.2, -0.35, 0.55, -0.1]

    s_adj_lin = prepare_sampler(built_adj_lin, b_adj_lin, u_lin; backend)
    s_adj_lin_direct = prepare_sampler(built_adj_lin_direct, b_adj_lin_direct, u_lin; backend)
    s_adj_lin_dense = prepare_sampler(built_adj_lin_dense, b_adj_lin_dense, u_lin; backend)
    s_adj_lin_dense_adj = prepare_sampler(built_adj_lin_dense_adj, b_adj_lin_dense_adj, u_lin; backend)
    g_adj_lin, g_adj_lin_direct = similar(u_lin), similar(u_lin)
    g_adj_lin_dense, g_adj_lin_dense_adj = similar(u_lin), similar(u_lin)
    lp_adj_lin, _ = Base.invokelatest(sampler_value_and_gradient!, s_adj_lin, g_adj_lin, u_lin)
    lp_adj_lin_direct, _ = Base.invokelatest(sampler_value_and_gradient!, s_adj_lin_direct, g_adj_lin_direct, u_lin)
    lp_adj_lin_dense, _ = Base.invokelatest(sampler_value_and_gradient!, s_adj_lin_dense, g_adj_lin_dense, u_lin)
    lp_adj_lin_dense_adj, _ = Base.invokelatest(sampler_value_and_gradient!, s_adj_lin_dense_adj, g_adj_lin_dense_adj, u_lin)
    @test Base.invokelatest(s_adj_lin, u_lin) ≈ lp_adj_lin_dense atol = 1e-12
    @test Base.invokelatest(s_adj_lin_direct, u_lin) ≈ lp_adj_lin_dense atol = 1e-12
    @test lp_adj_lin ≈ lp_adj_lin_dense atol = 1e-12
    @test g_adj_lin ≈ g_adj_lin_dense atol = 1e-12
    @test lp_adj_lin_direct ≈ lp_adj_lin_dense atol = 1e-12
    @test g_adj_lin_direct ≈ g_adj_lin_dense atol = 1e-12
    @test lp_adj_lin ≈ lp_adj_lin_dense_adj atol = 1e-12
    @test g_adj_lin ≈ g_adj_lin_dense_adj atol = 1e-12
end

@testset "dense-backed wrappers normalize while sparse and structured matrices stay preserved" begin
    m_wrappers = @rkppl begin
        bv = _make_bitvec(x)
        bm = _make_bitmat(X)
        dv = _make_dense_view(X)
        da = _make_dense_adj(X)
        dt = _make_dense_trans(X)
        rg = _make_range(x)
        sp = _make_sparse_op(x)
        dg = _make_diag_op(x)
        lt = _make_lower_op(X)
        a ~ Normal(0.0, 1.0)
        b ~ Normal(0.0, 1.0)
        z[1:length(x)] .~ Normal.(0.0, 1.0)
        mu = a .+ b .* dv .+ sp * z .+ dg * z .+ lt * z .+ da * z .+ dt * z .+
            Float64.(bv) .+ Float64.(rg) .+ sum(Float64.(bm))
        y .~ Normal.(mu, 1.0)
    end
    x = [-0.5, 0.2, 0.8]
    X = [1.0 0.2 -0.3; 0.4 1.5 0.1; -0.2 0.3 0.9]
    y = [0.1, 0.4, -0.2]
    b = m_wrappers(; x, X) | (; y)
    @test b.columns[:bv] isa Vector{Bool}
    @test b.columns[:bm] isa Matrix{Bool}
    @test b.columns[:dv] isa Vector{Float64}
    @test b.columns[:da] isa Matrix{Float64}
    @test b.columns[:dt] isa Matrix{Float64}
    @test b.columns[:rg] isa Vector{Int}
    @test b.columns[:sp] isa SparseMatrixCSC{Float64,Int}
    @test b.columns[:dg] isa Diagonal{Float64,Vector{Float64}}
    @test b.columns[:lt] isa LowerTriangular{Float64,Matrix{Float64}}

    # Verify the normalized dense view and BitVector differentiate cleanly under Enzyme.
    built = build_kernel(b)
    u = [0.2, -0.3, 0.1, 0.4, -0.5]
    s = prepare_sampler(built, b, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
    g = similar(u)
    lp, _ = Base.invokelatest(sampler_value_and_gradient!, s, g, u)
    @test isfinite(lp) && all(isfinite, g)
end

@testset "frozen_values preserves custom AbstractMatrix without getindex" begin
    m_frozen = @rkppl begin
        A = _make_no_getindex(x, m)
        beta[axes(A, 2)] .~ Normal.(0.0, 1.0)
        f = A * beta
        y .~ Normal.(exp.(f), 1.0)
    end
    x = [-0.4, 0.3, 0.9, 1.5]
    y = [0.2, -0.1, 0.7, 0.5]
    m = 3
    fit = m_frozen(; x, m) | (; y)
    state = frozen_values(fit, :A)
    @test typeof(state.values.A) === _NoGetIndexOp
    # Omit `x` and `m` completely: only `A` reads them, and `A` is frozen.
    rebound = bind_data(fit, (; y); frozen = state)
    @test typeof(rebound.columns[:A]) === _NoGetIndexOp
    built = build_kernel(fit)
    u = [0.4, -0.2, 0.6]
    @test Base.invokelatest(prepare_query(built, rebound, (:f,)), u) ≈
        Base.invokelatest(prepare_query(built, fit, (:f,)), u)
    s1 = prepare_sampler(built, fit, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
    s2 = prepare_sampler(built, rebound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
    g1, g2 = similar(u), similar(u)
    lp1, _ = Base.invokelatest(sampler_value_and_gradient!, s1, g1, u)
    lp2, _ = Base.invokelatest(sampler_value_and_gradient!, s2, g2, u)
    @test lp2 ≈ lp1 atol = 1e-12
    @test g2 ≈ g1 atol = 1e-12
end

@testset "prepare_query with runtime inputs handles custom AbstractMatrix without getindex" begin
    m_qi = @rkppl begin
        A = _make_no_getindex(x, m)
        beta[1:m] .~ Normal.(0.0, 1.0)
        f = A * beta
        y .~ Normal.(f, 1.0)
    end
    x0 = [-0.5, 0.2, 0.7, 1.2]
    x1 = [0.9, -0.3, 0.4, -1.1]
    m = 3
    # A design without response values: `y` is conditioned without a value,
    # so `beta` keeps its coordinates and `f` stays a value of the fit. A
    # call that omits `y` observes nothing and has no coordinates.
    held(model, inputs) =
        bind_data(lower_rkppl(model, inputs; conditioned = (:y,)), inputs)
    design = held(m_qi, (; x = x0, m))
    built = build_kernel(design)
    u = [0.3, -0.5, 0.2]
    q = prepare_query(built, design, (:f,); inputs = (:x,))
    @test Base.invokelatest(q, u, x0) ≈ _make_no_getindex(x0, m) * u
    @test Base.invokelatest(q, u, x1) ≈ _make_no_getindex(x1, m) * u
    @test Base.invokelatest(q, u, x1) ==
        Base.invokelatest(prepare_query(built, held(m_qi, (; x = x1, m)), (:f,)), u)

    # Structural field change inside a custom AbstractMatrix is refused without calling getindex.
    m_qi_struct = @rkppl begin
        A = _make_count_op(x)
        beta[axes(A, 2)] .~ Normal.(0.0, 1.0)
        f = A * beta
        y .~ Normal.(f, 1.0)
    end
    d_struct = held(m_qi_struct, (; x = [-1.0, 0.5, -0.2]))
    b_struct = build_kernel(d_struct)
    q_struct = prepare_query(b_struct, d_struct, (:f,); inputs = (:x,))
    u_struct = [0.2, -0.4]
    @test Base.invokelatest(q_struct, u_struct, [-0.5, 1.5, -0.8]) ≈
        _make_count_op([-0.5, 1.5, -0.8]) * u_struct
    err = try
        Base.invokelatest(q_struct, u_struct, [0.5, 1.5, -0.8])
        nothing
    catch e
        e
    end
    @test err isa ArgumentError && occursin("`A`", sprint(showerror, err))
end

@testset "Missing-capable non-response columns are still rejected" begin
    m_vec = @rkppl begin
        a ~ Normal(0.0, 1.0)
        b ~ Normal(0.0, 1.0)
        y .~ Normal.(a .+ b .* x, 1.0)
    end
    y = [0.1, 0.2, 0.3]
    for x_miss in (Union{Missing,Float64}[1.0, missing, 2.0], Any[1.0, missing, 2.0])
        err_v = try
            m_vec(; x = x_miss) | (; y)
            nothing
        catch e
            e
        end
        @test err_v isa ContractValidationError && occursin("missing", sprint(showerror, err_v))
    end
end

end # module
