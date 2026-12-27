module CppCellLatents

using Test, Libdl, Distributions, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsCpp
import Eigen_jll

# C++ entries of a plate's joint cell latents (snag `cpp-entry-of-a-p-20574160`):
# one simplex per index, `theta[i] ~ Dirichlet(…)`, and a caller-owned
# `ParameterGeometry` whose endpoints are `@kernel` graphs. The cells read
# tables computed once per data set (every index's shape, the offsets of
# its block of the packed vector, the blocks and the packed total); the data
# entry computes them and the sampler takes them, so one source serves every
# number of indices and every shape.

const SYMMETRIC = @rkppl begin
    @plate for i in eachindex(y)
        theta[i] ~ Dirichlet(n, a)
    end
    y .~ Normal.(getindex.(theta, 1), 0.2)
end
const SHARED = @rkppl begin
    @plate for i in eachindex(y)
        theta[i] ~ Dirichlet(alpha)
    end
    y .~ Normal.(getindex.(theta, 1), 0.2)
end
# A concentration per index: the simplices have the lengths of its entries.
const RAGGED = @rkppl begin
    @plate for i in eachindex(y)
        w[i] ~ Dirichlet(alpha[i])
    end
    y .~ Normal.(getindex.(w, 1), 1)
end

module Fixtures
using ReactiveKernels, ReactiveKernelsPPL
# A simplex per index whose geometry the caller owns: Stan's simplex
# coordinates, with `@kernel` endpoints, which the program composes. Both
# read the log simplex graph RKPPL's own cell Dirichlet reads.
@kernel simplex_values(u, shape, n, a) = begin
    return exp.(ReactiveKernelsPPL._simplex_log_kernel(u))
end
@kernel simplex_logjac(u, shape, n, a) = begin
    return sum(ReactiveKernelsPPL._simplex_log_kernel(u)) + log(length(u) + 1) / 2
end
@kernel simplex_density(w, n, a) = begin
    return (a - 1) * sum(log.(w))
end
struct GraphSimplex{A}
    args::A
end
GraphSimplex(n::Real, args...) = GraphSimplex{typeof(args)}(args)
ReactiveKernelsPPL.sampling_geometry(::Type{<:GraphSimplex}, args, shape) =
    ParameterGeometry((args[1],), :($(args[1]) - 1); support = :positive,
        constrain = simplex_values,
        unconstrain = (w, shape, n, a) -> ReactiveKernelsPPL.simplex_unconstrain(w),
        logjac = simplex_logjac)
ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:GraphSimplex}, ::NTuple{2,Any}) =
    simplex_density
ReactiveKernelsPPL.sampling_logdensity(d::GraphSimplex, w) = (d.args[2] - 1) * sum(log.(w))
# The same geometry with Julia callbacks as its endpoints.
struct CallbackSimplex{A}
    args::A
end
CallbackSimplex(n::Real, args...) = CallbackSimplex{typeof(args)}(args)
ReactiveKernelsPPL.sampling_geometry(::Type{<:CallbackSimplex}, args, shape) =
    ParameterGeometry((args[1],), :($(args[1]) - 1); support = :positive,
        constrain = (u, shape, n, a) -> ReactiveKernelsPPL.simplex_constrain(u),
        unconstrain = (w, shape, n, a) -> ReactiveKernelsPPL.simplex_unconstrain(w),
        logjac = (u, shape, n, a) -> ReactiveKernelsPPL.simplex_logjac(u))
ReactiveKernelsPPL.sampling_distribution_graph(::Type{<:CallbackSimplex}, ::NTuple{2,Any}) =
    simplex_density
ReactiveKernelsPPL.sampling_logdensity(d::CallbackSimplex, w) = (d.args[2] - 1) * sum(log.(w))
end

const OWNED = @rkppl begin
    @plate for i in eachindex(y)
        theta[i] ~ Fixtures.GraphSimplex(n, a)
    end
    y .~ Normal.(getindex.(theta, 1), 0.2)
end
const CALLBACK = @rkppl begin
    @plate for i in eachindex(y)
        theta[i] ~ Fixtures.CallbackSimplex(n, a)
    end
    y .~ Normal.(getindex.(theta, 1), 0.2)
end

# Dotted cell latents (`v[i] .~ D.(args…)`): at each index an array of the
# shape its arguments broadcast to there, packed in plate order. Their tables
# are each index's dimensions, the offsets of its block and each argument's
# entries at every index, flattened; the data entry computes them too.
const DOTTED = @rkppl begin
    @plate for i in eachindex(mu)
        v[i] .~ Normal.(mu[i], 1.0)
        s[i] = sum(v[i])
    end
    y .~ Normal.(s, 1)
end
# A matrix per index, column-major, with a shared scale. Its dimensions are
# its argument's axes.
const MATRICES = @rkppl begin
    @plate for i in eachindex(A)
        M[i] .~ Normal.(A[i], 0.5)
        s[i] = sum(M[i])
    end
    y .~ Normal.(s, 1)
end
# Arguments broadcast together at each index: two arrays, whose axes combine by
# `Base.Broadcast.broadcast_shape`, and an array beside a number, whose axes
# are `()` (snag `cpp-source-axes-26eb8124`).
const BROADCAST = @rkppl begin
    @plate for i in eachindex(mu)
        v[i] .~ Normal.(mu[i], sd[i])
        s[i] = sum(v[i])
    end
    y .~ Normal.(s, 1)
end
# A correlation factor per index.
const CORRELATION = @rkppl begin
    @plate for i in eachindex(y)
        L[i] ~ LKJCholesky(K, eta)
    end
    y .~ Normal.(getindex.(L, 2, 1), 0.5)
end
const UPPER_CORRELATION = @rkppl begin
    @plate for i in eachindex(y)
        U[i] ~ LKJCholesky(K, eta, 'U')
    end
    y .~ Normal.(getindex.(U, 1, 2), 0.5)
end
const INDEXED_UPPER_CORRELATION = @rkppl begin
    @plate for i in eachindex(y)
        U[i] ~ LKJCholesky(K[i], eta[i], 'U')
    end
    y .~ Normal.(getindex.(U, 1, 2), 0.5)
end
# Multivariate rows of each index's matrix.
const SLICES = @rkppl begin
    @plate for i in eachindex(n)
        eachrow(v[i][1:n[i], 1:K]) .~ MvNormalCholesky(mu, L)
        s[i] = sum(v[i])
    end
    y .~ Normal.(s, 1)
end
# A positive family: the packed coordinates are logarithms.
const POSITIVE = @rkppl begin
    @plate for i in eachindex(mu)
        w[i] .~ LogNormal.(log.(mu[i]), 0.5)
        s[i] = sum(w[i])
    end
    y .~ Normal.(s, 1)
end
# A sized declaration: each index's extent comes from data.
const SIZED = @rkppl begin
    @plate for i in eachindex(n)
        v[i][1:n[i]] .~ Normal.(0.0, 1.0)
        s[i] = sum(v[i])
    end
    y .~ Normal.(s, 1)
end
# A response observed inside a plate over its own indices: binding holds the
# indices, and the data entry computes them from the response.
const INPLATE = @rkppl begin
    @plate for i in eachindex(y)
        theta[i] ~ Dirichlet(n, a)
        y[i] ~ Normal(theta[i][1], 0.2)
    end
end
const INPLATE_AXES = @rkppl begin
    @plate for i in axes(y, 1)
        theta[i] ~ Dirichlet(n, a)
        y[i] ~ Normal(theta[i][1], 0.2)
    end
end
const INPLATE_RAGGED = @rkppl begin
    sigma ~ Exponential(1.0)
    m ~ Normal(0.0, 1.0)
    @plate for i in eachindex(y)
        y[i] .~ Normal.(m, sigma)
    end
end
# Shapes from model arrays declared with `1:n` axes, Julia's `*` and
# concatenation: a data matrix per index times a coefficient vector built from
# a declared array and a scalar (`size(X[i], 1)` entries), a declared array of
# data extent `K` (`b[1:K]`) read whole, and a sampled array stacked on data.
const PRODUCT = @rkppl begin
    b[1:2] .~ Normal.(0.0, 1.0)
    c ~ Normal(0.0, 1.0)
    @plate for i in eachindex(X)
        v[i] .~ Normal.(X[i] * vcat(exp.(b), exp(c)), 1.0)
        s[i] = sum(v[i])
    end
    y .~ Normal.(s, 1)
end
const DECLARED = @rkppl begin
    b[1:K] .~ Normal.(0.0, 1.0)
    @plate for i in eachindex(X)
        v[i] .~ Normal.(X[i] * b, 1.0)
        s[i] = sum(v[i])
    end
    y .~ Normal.(s, 1)
end
const STACKED = @rkppl begin
    b[1:2] .~ Normal.(0.0, 1.0)
    @plate for i in eachindex(x)
        v[i] .~ Normal.([b; x[i]], 1.0)
        s[i] = sum(v[i])
    end
    y .~ Normal.(s, 1)
end

# Data sets of each program: other numbers of indices, other lengths, a
# simplex of length 1 (no coordinates) and a plate of no indices.
ys(m) = [0.1 + 0.5 * (k - 1) / max(m - 1, 1) for k in 1:m]
const CORRELATION_INPUTS = [(; K = 3, eta = 2.0, m = 2), (; K = 2, eta = 1.0, m = 4),
                            (; K = 3, eta = 2.0, m = 0)]
const CASES = (
    (:symmetric, SYMMETRIC, [(; n = 3, a = 1.5, m = 2), (; n = 4, a = 0.7, m = 5),
                             (; n = 1, a = 2.0, m = 3), (; n = 3, a = 1.5, m = 0)]),
    (:shared, SHARED, [(; alpha = [0.8, 1.5, 2.0], m = 2), (; alpha = [2.0, 1.0], m = 4)]),
    (:ragged, RAGGED, [(; alpha = [[0.8, 1.5, 2.0], [1.0, 2.0]], m = 2),
                       (; alpha = [[2.0], [1.0, 1.0, 1.0, 1.0], [0.5, 0.5]], m = 3)]),
    (:owned, OWNED, [(; n = 3, a = 1.5, m = 2), (; n = 5, a = 0.9, m = 4)]),
    (:correlation, CORRELATION, CORRELATION_INPUTS),
    (:upper_correlation, UPPER_CORRELATION, CORRELATION_INPUTS),
    (:indexed_upper_correlation, INDEXED_UPPER_CORRELATION,
        [(; K = [2, 3], eta = [1.0, 1.5], m = 2),
         (; K = [3, 2, 4], eta = [0.8, 2.0, 1.2], m = 3),
         (; K = Int[], eta = Float64[], m = 0)]),
    (:slices, SLICES,
        [(; n = [2, 0, 3], K = 2, mu = [0.1, -0.2], L = [1.0 0.0; 0.3 0.8], m = 3),
         (; n = [1], K = 3, mu = [0.0, 0.4, 0.1], L = [0.5 0.0 0.0; -0.2 1.5 0.0; 0.1 0.2 1.0], m = 1),
         (; n = Int[], K = 2, mu = [0.0, 0.0], L = [1.0 0.0; 0.0 1.0], m = 0)]),
)
# Of the dotted latents and the response inside its plate: ragged lengths, an
# index with an empty array and a plate of no indices.
const DOTTED_CASES = (
    (:dotted, DOTTED, [(; mu = [[0.1, 0.2], [0.3]], m = 2),
                       (; mu = [[0.5], Float64[], [0.1, -0.2, 0.3]], m = 3),
                       (; mu = Vector{Float64}[], m = 0)]),
    (:matrices, MATRICES, [(; A = [[1.0 2.0; 3.0 4.0], [5.0 6.0 7.0]], m = 2),
                           (; A = [reshape([0.1, 0.2, 0.3], 3, 1)], m = 1)]),
    (:broadcast_vectors, BROADCAST,
        [(; mu = [[0.1, 0.2], [0.3]], sd = [[1.0, 2.0], [0.5]], m = 2),
         (; mu = [[0.5], [0.1, -0.2], Float64[]], sd = [[1.0, 0.4, 2.0], [0.7], [0.3]], m = 3),
         (; mu = Vector{Float64}[], sd = Vector{Float64}[], m = 0)]),
    (:broadcast_matrices, BROADCAST,
        [(; mu = [[1.0 2.0; 3.0 4.0], [5.0 6.0 7.0]], sd = [fill(0.5, 2, 2), fill(2.0, 1, 3)], m = 2),
         (; mu = [[1.0 2.0]], sd = [reshape([0.5, 1.0, 1.5], 3, 1)], m = 1)]),
    (:broadcast_number, BROADCAST,
        [(; mu = [[1.0 2.0; 3.0 4.0], [5.0 6.0 7.0]], sd = [1.0, 0.5], m = 2),
         (; mu = [reshape([0.1, 0.2, 0.3], 3, 1)], sd = [2.0], m = 1)]),
    (:positive, POSITIVE, [(; mu = [[1.0, 2.0], [0.5]], m = 2), (; mu = [[3.0, 1.0, 0.2]], m = 1)]),
    (:sized, SIZED, [(; n = [2, 0, 3], m = 3), (; n = [1], m = 1), (; n = Int[], m = 0)]),
    (:inplate, INPLATE, [(; n = 3, a = 1.5, m = 3), (; n = 2, a = 0.8, m = 5),
                         (; n = 3, a = 1.5, m = 0)]),
    (:inplate_axes, INPLATE_AXES, [(; n = 3, a = 1.5, m = 3), (; n = 2, a = 0.8, m = 1)]),
    (:inplate_ragged, INPLATE_RAGGED, [(; y = [[1.0, 2.0], [0.5], [1.5, 0.2, 0.3]]),
                                       (; y = [[0.7]]),
                                       (; y = [[1.0], Float64[], [2.0, 3.0]])]),
    (:product, PRODUCT, [(; X = [[1.0 0.5 -0.2; 0.3 0.1 0.4], zeros(0, 3), [0.2 0.2 0.2]], m = 3),
                         (; X = [reshape(collect(0.1:0.1:1.2), 4, 3)], m = 1),
                         (; X = Matrix{Float64}[], m = 0)]),
    (:declared, DECLARED, [(; K = 3, X = [[1.0 0.5 -0.2; 0.3 0.1 0.4], [0.2 0.2 0.2]], m = 2),
                           (; K = 2, X = [[0.5 1.0], zeros(0, 2), [1.0 0.0; 0.0 1.0; 0.5 0.5]], m = 3)]),
    (:stacked, STACKED, [(; x = [[0.1, 0.2], Float64[], [0.3]], m = 3),
                         (; x = [[0.5, 0.4, 0.3, 0.2]], m = 1)]),
)
binding_of(model, data::NamedTuple{(:y,)}) = model() | data
binding_of(model, d) = model(; (k => v for (k, v) in pairs(d) if k !== :m)...) | (; y = ys(d.m))
point(total) = [0.4 * sin(1.3k) for k in 1:total]

# Every field of these entries' records is 8-byte words: a number is one, an
# input array its data pointer and length (a vector of vectors points to its
# entries' records), an output array its pointer, capacity and length.
words!(w, keep, x::AbstractFloat) = push!(w, reinterpret(UInt64, Float64(x)))
words!(w, keep, x::Integer) = push!(w, reinterpret(UInt64, Int64(x)))
function words!(w, keep, x::Vector{<:AbstractArray})
    inner = UInt64[]
    foreach(v -> words!(inner, keep, v), x)
    push!(keep, inner)
    push!(w, UInt64(UInt(pointer(inner))), UInt64(length(x)))
end
function words!(w, keep, x::Vector{<:Union{Number,Tuple}})
    push!(keep, x)
    push!(w, UInt64(UInt(pointer(x))), UInt64(length(x)))
end
# An input matrix is its data pointer, rows and columns.
function words!(w, keep, x::Matrix{Float64})
    push!(keep, x)
    push!(w, UInt64(UInt(pointer(x))), UInt64(size(x, 1)), UInt64(size(x, 2)))
end
# The prepared factor of a data matrix is its fields.
words!(w, keep, x::Bool) = push!(w, UInt64(x))
words!(w, keep, x::ReactiveKernelsPPL._PreparedMvNormalFactor) =
    foreach(k -> words!(w, keep, getfield(x, k)), fieldnames(typeof(x)))
function record(values)
    w, keep = UInt64[], Any[]
    foreach(v -> words!(w, keep, v), values)
    w, keep
end
const CAPACITY = 64
# Output buffers shaped like the values native binding prepares.
buffer(x::Number) = nothing
buffer(x::AbstractVector) = similar(collect(x), CAPACITY)
function outputs(prepared)
    w, buffers = UInt64[], map(buffer, prepared)
    for b in buffers
        b === nothing ? push!(w, 0) :
            push!(w, UInt64(UInt(pointer(b))), UInt64(CAPACITY), reinterpret(UInt64, Int64(-1)))
    end
    w, buffers
end
function readback(w, buffers, prepared)
    k, out = 1, Any[]
    for (b, x) in zip(buffers, prepared)
        if b === nothing
            push!(out, x isa AbstractFloat ? reinterpret(Float64, w[k]) : reinterpret(Int64, w[k]))
            k += 1
        else
            push!(out, b[1:reinterpret(Int64, w[k + 2])])
            k += 3
        end
    end
    out
end

const COMPILER = Sys.which("c++")
const BOOST = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
boost_flags() = isempty(BOOST) ? String[] : ["-isystem", BOOST]
# Factoring a covariance matrix includes Eigen.
const EIGEN = let override = get(ENV, "RK_CPP_EIGEN_INCLUDE", "")
    isempty(override) ? joinpath(Eigen_jll.artifact_dir, "include", "eigen3") : override
end
function has_boost(dir)
    COMPILER === nothing && return false
    probe = joinpath(dir, "boost.cpp")
    write(probe, "#include <boost/math/special_functions/gamma.hpp>\n")
    success(pipeline(`$COMPILER -std=c++17 -fsyntax-only $(boost_flags()) $probe`; stderr = devnull))
end
function compile(dir, label, sources; flags = String[])
    file, library = joinpath(dir, "$label.cpp"), joinpath(dir, "$label." * Libdl.dlext)
    write(file, join(sources, "\n"))
    run(`$COMPILER -std=c++17 -O1 -fPIC -shared -fno-exceptions $flags $file -o $library`)
    Libdl.dlopen(library)
end
call(f, inputs, outs) = ccall(f, Cint, (Ptr{UInt64}, Ptr{UInt64}), inputs, outs)

# The entries of `model` on each of its data sets: one source each, the cut it
# translates equal to the sampler, and, compiled, the data entry's tables and
# the sampler's value equal to native evaluation's.
function check_entries(label, model, datasets)
    bindings = [binding_of(model, d) for d in datasets]
    builts = map(build_kernel, bindings)
    names = (data = Symbol(label, :_data), sampler = Symbol(label, :_lp))
    sources = map(zip(builts, bindings)) do (built, bound)
        (data = cpp_source(built, bound; want = :data, name = names.data),
         sampler = cpp_source(built, bound; name = names.sampler))
    end
    # One source serves every data set of the program.
    @test allequal(getfield.(sources, :data))
    @test allequal(getfield.(sources, :sampler))
    header = cpp_header(first(sources).sampler) * cpp_header(first(sources).data)
    # Every field is a word (the record helpers above rely on it).
    @test !occursin(r"(?m)^\s+bool\s", header)
    for (built, bound) in zip(builts, bindings)
        u = point(built.layout.total)
        # The cut the entries translate is the sampler.
        @test prepare(entry_kernel(built, bound))(u, entry_data(bound)) ≈
            prepare_query(built, bound, :sampler)(u) rtol = 1e-13
    end
    COMPILER === nothing && (@test_skip "a C++17 compiler is needed to call the entries"; return)
    mktempdir() do dir
        data_handle = compile(dir, "$(label)_data", [first(sources).data])
        # A sampler with a matrix product includes Eigen.
        sampler = has_boost(dir) ? compile(dir, "$(label)_lp", [first(sources).sampler];
            flags = [boost_flags(); "-isystem"; EIGEN]) : nothing
        sampler === nothing && @test_skip "Boost.Math headers are needed to call this sampler"
        try
            data_entry = Libdl.dlsym(data_handle, names.data)
            for (built, bound) in zip(builts, bindings)
                raw = entry_data(bound; derived = false)
                full = entry_data(bound)
                prepared = Tuple(full[k] for k in keys(full) if !haskey(raw, k))
                # The data entry computes the tables binding computes.
                inputs, keep = record(values(raw))
                outs, buffers = outputs(prepared)
                status = GC.@preserve keep buffers call(data_entry, inputs, outs)
                @test status == 0
                computed = readback(outs, buffers, prepared)
                @test all(computed .== collect(prepared))
                sampler === nothing && continue
                # The sampler on the tables the data entry computed.
                f = Libdl.dlsym(sampler, names.sampler)
                native = prepare_query(built, bound, :sampler)
                for u in (point(built.layout.total), zeros(built.layout.total))
                    inputs, keep = record((u, values(raw)..., computed...))
                    value = [reinterpret(UInt64, NaN)]
                    @test GC.@preserve keep call(f, inputs, value) == 0
                    @test reinterpret(Float64, only(value)) ≈ native(u) rtol = 1e-12
                end
                # A point of another length: the length error, status 2.
                inputs, keep = record((zeros(built.layout.total + 1), values(raw)..., computed...))
                value = [reinterpret(UInt64, 7.0)]
                @test GC.@preserve keep call(f, inputs, value) == 2
                @test reinterpret(Float64, only(value)) == 7.0
            end
        finally
            Libdl.dlclose(data_handle)
            sampler === nothing || Libdl.dlclose(sampler)
        end
    end
end

@testset "C++ entries of joint cell latents" begin
    for (label, model, datasets) in CASES
        @testset "$label" check_entries(label, model, datasets)
    end
end

@testset "C++ entries of dotted cell latents and of a response inside its plate" begin
    for (label, model, datasets) in DOTTED_CASES
        @testset "$label" check_entries(label, model, datasets)
    end
end

# Multivariate slices outside a plate. Nothing is computed from the data, so
# there is a sampler entry alone.
const ROWS = @rkppl begin
    eachrow(v[1:n, 1:K]) .~ MvNormalCholesky(mu, L)
    near ~ Normal(sum(v), 1.0)
end
const COLUMNS = @rkppl begin
    eachcol(v[1:K, 1:n]) .~ MvNormalCholesky(mu, L)
    near ~ Normal(sum(v), 1.0)
end
const VECTOR = @rkppl begin
    v[1:K] ~ MvNormalCholesky(mu, L)
    near ~ Normal(sum(v), 1.0)
end
const COVARIANCE = @rkppl begin
    eachrow(v[1:n, 1:K]) .~ MvNormal(mu, C)
    near ~ Normal(sum(v), 1.0)
end
const STUDENT = @rkppl begin
    eachrow(v[1:n, 1:K]) .~ MvTDistCholesky(nu, mu, L)
    near ~ Normal(sum(v), 1.0)
end
# The sampler entry of one model under several bindings: one source, whose value
# is the native one for the first `length(bindings) - length(refused)` bindings.
# Julia refuses the matrix of each other one. The entry then returns the status
# in `refused` and leaves its output as it was: 11 where the matrix has no factor
# and 1 where it is no covariance or no lower factor at all.
function check_sampler(label, bindings, refused)
    accepted = length(bindings) - length(refused)
    builts = map(build_kernel, bindings)
    name = Symbol(label, :_lp)
    sources = [cpp_source(built, bound; name) for (built, bound) in zip(builts, bindings)]
    @test allequal(sources)
    mktempdir() do dir
        COMPILER !== nothing && has_boost(dir) ||
            (@test_skip "a C++17 compiler and Boost.Math are needed"; return)
        handle = compile(dir, "$label", [first(sources)];
            flags = [boost_flags(); "-isystem"; EIGEN])
        try
            entry = Libdl.dlsym(handle, name)
            for (k, (built, bound)) in enumerate(zip(builts, bindings))
                u = point(built.layout.total)
                inputs, keep = record((u, values(entry_data(built, bound))...))
                value = [reinterpret(UInt64, 7.0)]
                status = GC.@preserve keep call(entry, inputs, value)
                native = prepare_query(built, bound, :sampler)
                if k <= accepted
                    @test status == 0
                    @test reinterpret(Float64, only(value)) ≈ native(u) rtol = 1e-12
                else
                    expected = refused[k - accepted]
                    @test_throws (expected == 11 ? ReactiveKernels.FactorizationFailure :
                        Union{ArgumentError,DimensionMismatch}) native(u)
                    @test status == expected
                    @test reinterpret(Float64, only(value)) == 7.0
                end
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

# The data entry of a law with a mean per row: it factors a data matrix once per
# data set, and answers whether it could. The sampler then refuses the matrix.
function check_factor_entry(label, bindings)
    builts = map(build_kernel, bindings)
    name = Symbol(label, :_data)
    sources = [cpp_source(built, bound; name, want = :data) for (built, bound) in zip(builts, bindings)]
    @test allequal(sources)
    mktempdir() do dir
        COMPILER !== nothing && has_boost(dir) ||
            (@test_skip "a C++17 compiler and Boost.Math are needed"; return)
        handle = compile(dir, "$(label)_data", [first(sources)];
            flags = [boost_flags(); "-isystem"; EIGEN])
        try
            entry = Libdl.dlsym(handle, name)
            for (built, bound) in zip(builts, bindings)
                raw = entry_data(bound; derived = false)
                native = only(v for (k, v) in pairs(entry_data(built, bound)) if !haskey(raw, k))
                inputs, keep = record(values(raw))
                # The matrix (its data, capacity, rows and columns), its log
                # determinant and whether it is a factor.
                G = fill(NaN, CAPACITY)
                out = UInt64[UInt(pointer(G)), CAPACITY, 0, 0, 0, 0]
                @test GC.@preserve(keep, G, call(entry, inputs, out)) == 0
                rows, cols = Int(out[3]), Int(out[4])
                @test (rows, cols) == size(native.G)
                @test G[1:(rows * cols)] ≈ vec(native.G) rtol = 1e-12
                @test reinterpret(Float64, out[5]) ≈ native.logdet rtol = 1e-12
                @test out[6] % Bool == native.ready
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "C++ sampler of multivariate slices" begin
    mu, L = [0.1, -0.2], [1.0 0.0; 0.3 0.8]
    singular = [1.0 0.0; 0.3 0.0]
    # Each program, its data sets, and data whose matrix cannot be factored.
    cases = ((:rows, ROWS, [(; n = 3, mu, L), (; n = 1, mu, L)], (; n = 3, mu, L = singular)),
        (:columns, COLUMNS, [(; n = 3, mu, L), (; n = 1, mu, L)], (; n = 3, mu, L = singular)),
        (:vector, VECTOR, [(; mu, L)], (; mu, L = singular)),
        (:covariance, COVARIANCE, [(; n = 3, mu, C = [1.0 0.3; 0.3 0.7])],
            (; n = 3, mu, C = [1.0 2.0; 2.0 1.0])),
        (:student, STUDENT, [(; n = 3, nu = 5.0, mu, L), (; n = 2, nu = 2.5, mu, L)],
            (; n = 3, nu = 5.0, mu, L = singular)))
    for (label, model, datasets, rejected) in cases
        @testset "$label" begin
            bindings = [model(; K = length(d.mu), d...) | (; near = 0.1) for d in (datasets..., rejected)]
            # cpp_source documents that an empty data cut has no entry.
            @test_throws r"computes nothing from its data" cpp_source(
                build_kernel(first(bindings)), first(bindings); want = :data)
            check_sampler(label, bindings, (11,))
        end
    end
end

# One observed vector under a multivariate normal law. Its factor and the checks
# of its matrix are computed in C++ too, for a matrix that is data or a
# parameter's, and one source serves every length.
const OBSERVED = @rkppl begin
    mu[1:K] .~ Normal.(0, 1)
    y ~ MvNormal(mu, S)
end
const OBSERVED_FACTOR = @rkppl begin
    mu[1:K] .~ Normal.(0, 1)
    y ~ MvNormalCholesky(mu, S)
end
const OBSERVED_SCALED = @rkppl begin
    mu[1:K] .~ Normal.(0, 1)
    tau ~ Exponential(1)
    y ~ MvNormal(mu, tau .* S)
end
@testset "C++ sampler of an observed multivariate normal" begin
    y = [0.2, 0.1, -0.7]
    S = ([1.0 0.3; 0.3 0.8], [1.0 0.3 0.1; 0.3 0.8 -0.2; 0.1 -0.2 1.5])
    L = ([1.0 0.0; 0.3 0.9], [1.0 0.0 0.0; 0.3 0.8 0.0; 0.1 -0.2 1.5])
    indefinite, asymmetric = [1.0 2.0; 2.0 1.0], [1.0 0.2; 0.3 1.0]
    nan = [NaN 0.0; 0.0 1.0]
    cases = ((:covariance, OBSERVED, S, (indefinite => 11, asymmetric => 1, nan => 11)),
        (:factor, OBSERVED_FACTOR, L, ([1.0 0.0; 0.3 0.0] => 11, asymmetric => 1, nan => 11)),
        (:scaled, OBSERVED_SCALED, S, (indefinite => 11,)))
    for (label, model, accepted, refused) in cases
        @testset "$label" begin
            bindings = [model(; S = M, K = size(M, 1)) | (; y = y[1:size(M, 1)])
                for M in (accepted..., first.(refused)...)]
            check_sampler(label, bindings, last.(refused))
        end
    end
end

# The rows of a matrix under these laws, with one mean for all rows or a mean per
# row computed from parameters. One source serves every number of rows and columns.
const OBSERVED_ROWS = @rkppl begin
    mu[1:K] .~ Normal.(0, 1)
    eachrow(Y) .~ MvNormal(mu, S)
end
const OBSERVED_ROWS_FACTOR = @rkppl begin
    mu[1:K] .~ Normal.(0, 1)
    eachrow(Y) .~ MvNormalCholesky(mu, S)
end
const OBSERVED_MEANS = @rkppl begin
    a[1:K] .~ Normal.(0, 1)
    b[1:K] .~ Normal.(0, 1)
    M = a' .+ x .* b'
    eachrow(Y) .~ MvNormal.(eachrow(M), Ref(S))
end
const OBSERVED_MEANS_FACTOR = @rkppl begin
    a[1:K] .~ Normal.(0, 1)
    b[1:K] .~ Normal.(0, 1)
    M = a' .+ x .* b'
    eachrow(Y) .~ MvNormalCholesky.(eachrow(M), Ref(S))
end
@testset "C++ sampler of observed multivariate normal rows" begin
    S = ([1.0 0.3; 0.3 0.8], [1.0 0.3 0.1; 0.3 0.8 -0.2; 0.1 -0.2 1.5])
    L = ([1.0 0.0; 0.3 0.9], [1.0 0.0 0.0; 0.3 0.8 0.0; 0.1 -0.2 1.5])
    asymmetric = [1.0 0.2; 0.3 1.0]
    covariances = ([1.0 2.0; 2.0 1.0] => 11, asymmetric => 1)
    factors = ([1.0 0.0; 0.3 0.0] => 11, asymmetric => 1)
    Y(n, K) = [sin(i + 2j) for i in 1:n, j in 1:K]
    rows(model, n, M) = model(; K = size(M, 1), S = M) | (; Y = Y(n, size(M, 1)))
    means(model, n, M) =
        model(; K = size(M, 1), S = M, x = [0.3i - 0.5 for i in 1:n]) | (; Y = Y(n, size(M, 1)))
    cases = ((:rows, OBSERVED_ROWS, rows, S, covariances),
        (:rows_factor, OBSERVED_ROWS_FACTOR, rows, L, factors),
        (:means, OBSERVED_MEANS, means, S, covariances),
        (:means_factor, OBSERVED_MEANS_FACTOR, means, L, factors))
    for (label, model, bind, accepted, refused) in cases
        @testset "$label" begin
            bindings = [[bind(model, n, M) for M in accepted for n in (3, 1)];
                [bind(model, 3, first(r)) for r in refused]]
            check_sampler(label, bindings, last.(refused))
            bind === means && check_factor_entry(label, bindings)
        end
    end
    # A covariance of another size than the rows.
    x = [0.1, -0.4, 0.7]
    wrong = OBSERVED_MEANS(; K = 2, S = S[2], x) | (; Y = Y(3, 2))
    check_sampler(:shapes, [means(OBSERVED_MEANS, 3, S[1]), wrong], (1,))
    # A covariance per row has no translation, and the message names the law.
    each = @rkppl begin
        a[1:K] .~ Normal.(0, 1)
        M = a' .+ x .* a'
        eachrow(Y) .~ MvNormal.(eachrow(M), S)
    end
    bound = each(; K = 2, S = [S[1], 2 .* S[1], S[1]], x) | (; Y = Y(3, 2))
    @test_throws "`MvNormal`" cpp_source(build_kernel(bound), bound)
end

# An observed recurrence in each group, over groups of different lengths. It
# ends at the group's checked bound (`_observed_scan_cell_end`), which
# binding computes.
const RECURRENCE = @rkppl begin
    phi ~ Normal(0, 0.5)
    sigma ~ Exponential(1.0)
    @plate for g in eachindex(y)
        @scan begin
            y[g][1] ~ Normal(mu[g][1], sigma)
            for t in 2:length(mu[g])
                y[g][t] ~ Normal(mu[g][t] + phi * y[g][t - 1], sigma)
            end
        end
    end
end
@testset "C++ sampler of an observed recurrence in each group" begin
    series(lengths) = [[sin(g + t) for t in 1:n] for (g, n) in enumerate(lengths)]
    bindings = [RECURRENCE(; mu = 0.1 .* series(n)) | (; y = series(n)) for n in ((3, 2), (4, 1, 3))]
    builts = map(build_kernel, bindings)
    sources = [cpp_source(built, bound; name = :recurrence_lp) for (built, bound) in zip(builts, bindings)]
    @test allequal(sources)
    mktempdir() do dir
        COMPILER !== nothing && has_boost(dir) ||
            (@test_skip "a C++17 compiler and Boost.Math are needed"; return)
        handle = compile(dir, "recurrence", [first(sources)]; flags = [boost_flags(); "-isystem"; EIGEN])
        try
            entry = Libdl.dlsym(handle, :recurrence_lp)
            for (built, bound) in zip(builts, bindings)
                u = point(built.layout.total)
                inputs, keep = record((u, values(entry_data(bound))...))
                value = [reinterpret(UInt64, NaN)]
                @test GC.@preserve keep call(entry, inputs, value) == 0
                @test reinterpret(Float64, only(value)) ≈ prepare_query(built, bound, :sampler)(u) rtol = 1e-12
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

# The portable entry reports an invalid shape as status 1. Call the same
# compiled function on valid data first, keeping the input record in ABI order.
function check_shape_error(good, invalid)
    source = cpp_source(build_kernel(good), good; want = :data, name = :check_data)
    COMPILER === nothing && (@test_skip "a C++17 compiler is needed to call the data entry"; return)
    mktempdir() do dir
        handle = compile(dir, "check", [source])
        try
            full, raw = entry_data(good), entry_data(good; derived = false)
            prepared = Tuple(full[k] for k in keys(full) if !haskey(raw, k))
            entry = Libdl.dlsym(handle, :check_data)
            for (data, status) in ((raw, 0), (merge(raw, invalid), 1))
                inputs, keep = record(values(data))
                outs, buffers = outputs(prepared)
                @test GC.@preserve keep buffers call(entry, inputs, outs) == status
            end
        finally
            Libdl.dlclose(handle)
        end
    end
end

@testset "C++ data entry: per-index arguments that do not broadcast" begin
    # Lengths 2 and 3 have no common broadcast shape at the first index.
    bad = (; mu = [[0.1, 0.2], [0.3]], sd = [[1.0, 2.0, 3.0], [0.5]], m = 2)
    @test_throws ContractValidationError build_kernel(binding_of(BROADCAST, bad))
    good = binding_of(BROADCAST, (; mu = bad.mu, sd = [[1.0, 2.0], [0.5]], m = 2))
    check_shape_error(good, (; sd = bad.sd))
end

@testset "C++ data entry: a product whose inner extents differ" begin
    # The coefficient vector has three entries; matrices of two columns do not
    # multiply it, at binding or in the data entry (status 1).
    bad = (; X = [[1.0 0.5; 0.3 0.1]], m = 1)
    refusal = try
        build_kernel(binding_of(PRODUCT, bad))
        ""
    catch err
        sprint(showerror, err)
    end
    @test occursin("multiplies an array with 2 columns by one with 3 rows", refusal)
    good = binding_of(PRODUCT, (; X = [[1.0 0.5 0.2; 0.3 0.1 0.4]], m = 1))
    check_shape_error(good, (; X = bad.X))
end

@testset "C++ joint cell latents: the checks native binding makes" begin
    # A negative extent: binding refuses it; the data entry returns the
    # argument error, status 1.
    @test_throws Exception build_kernel(binding_of(SYMMETRIC, (; n = -1, a = 1.5, m = 2)))
    good = binding_of(SYMMETRIC, (; n = 3, a = 1.5, m = 2))
    check_shape_error(good, (; n = -1))
end

@testset "C++ joint cell latents: Julia callback endpoints are refused" begin
    bound = binding_of(CALLBACK, (; n = 3, a = 1.5, m = 2))
    built = build_kernel(bound)
    # The sampler calls the endpoints: refused, naming the latent.
    err = try
        cpp_source(built, bound; name = :callback_lp)
        nothing
    catch e
        e
    end
    @test err isa ContractValidationError
    @test occursin("cell latent `theta`", sprint(showerror, err))
    @test occursin("`@kernel` graphs", sprint(showerror, err))
    # The data entry calls neither, so it translates.
    @test occursin("callback_data", cpp_source(built, bound; want = :data, name = :callback_data))
    # Natively and in JAX the callbacks run.
    u = point(built.layout.total)
    owned = binding_of(OWNED, (; n = 3, a = 1.5, m = 2))
    @test prepare_query(built, bound, :sampler)(u) ≈
        prepare_query(build_kernel(owned), owned, :sampler)(u) rtol = 1e-13
end

end
