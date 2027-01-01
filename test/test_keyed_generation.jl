using Test, Random, Distributions, ReactiveKernels, ReactiveKernelsPPL, Statistics, Libdl
using ReactiveKernelsCpp
using Serialization, LinearAlgebra
import Eigen_jll

# The keyed form of the generated query (todo
# `ReactiveKernelsPPL:keyed-generated/todos/2026-12-18T00-38-21-828-0jhyh1i`,
# BRM decision `0sce9rm`): generated Normal draws inside the RK graph, from
# ReactiveKernels' counter-based random numbers. Toy data only.
module KeyedFixtures
using ReactiveKernelsPPL, Distributions

const HIERARCHY = @rkppl begin
    mu ~ Normal(0, 5)
    tau ~ Exponential(1)
    sigma ~ Exponential(1)
    theta[levels(g)] .~ Normal.(mu, tau)
    y .~ Normal.(theta[g], sigma)
    theta_new ~ Normal(mu, tau)
    @plate for j in 1:J
        yrep[j] ~ Normal(theta[j], sigma)
    end
    ynew .~ Normal.(theta[g], sigma)
    z[1:K] .~ Normal(0, 1)
    shift = theta_new .+ z
    grid[1:2, 1:K] .~ Normal.(mu, 2.0)
    spread ~ Gamma(2.0, 1.0)
    flag ~ Bernoulli(0.3)
end

# Every member draws its own ragged vector from its own key.
const MEMBERS = @rkppl begin
    @plate for i in eachindex(m)
        w[i] .~ Normal.(m[i], 1)
    end
end

# One plate, with an array declaration inside a member's submodel.
@rkppl noise(x, k) = begin
    z[1:length(x), 1:k] .~ Normal.(0, 1)
    v[1:length(x)] .~ Normal(2, 0.5)
    return z
end
@rkppl member(x, k) = begin
    group ~ noise(x, k)
    return group
end
const SIZED_MEMBERS = @rkppl begin
    @plate for i in eachindex(x)
        members[i] ~ member(x[i], widths[i])
    end
end

@rkppl effect(location, scale) = begin
    e ~ Normal(location, scale)
    return 2 * e
end

const SCOPED = @rkppl begin
    mu ~ Normal(0, 5)
    y .~ Normal.(mu, 1)
    g ~ effect(mu, 1.5)
end

@rkppl halved(location) = begin
    e ~ Normal(location, 1)
    half = e / 2
    return half + 1
end
const SCOPED_LOCAL = @rkppl begin
    mu ~ Normal(0, 5)
    y .~ Normal.(mu, 1)
    g ~ halved(mu)
end

const STANDARD = @rkppl begin
    z[1:n, 1:2] .~ Normal.(0, 1)
end
@rkppl standard_rows(rows) = begin
    z[1:rows, 1:2] .~ Normal.(0, 1)
    return z
end
const SCOPED_STANDARD = @rkppl begin
    g ~ standard_rows(n)
end

# `eachrow` blocks of multivariate normal rows (todo
# `ReactiveKernelsPPL:keyed-generated/todos/2026-12-18T01-40-37-758-1r95yuy`).
const ROWS = @rkppl begin
    eachrow(B[1:n, 1:length(mu)]) .~ MvNormalCholesky(mu, F)
    a ~ Normal(0, 1)
end
const ROW_LOCATIONS = @rkppl begin
    eachrow(B[1:n, 1:2]) .~ MvNormalCholesky.(eachrow(M), Ref(F))
end
# Fitted parameters give the row law.
const FITTED_ROWS = @rkppl begin
    mu[1:2] .~ Normal.(0, 1)
    y .~ Normal.(mu[1] .+ mu[2] .* x, 1)
    eachrow(B[1:n, 1:2]) .~ MvNormalCholesky(mu, F)
end
# Student-t rows (todo
# `ReactiveKernelsPPL:keyed-generated/todos/2026-12-18T08-08-25-187-1hdwlqq`).
const STUDENT_ROWS = @rkppl begin
    eachrow(B[1:n, 1:length(mu)]) .~ MvTDistCholesky(nu, mu, F)
end
const STUDENT_ROW_LOCATIONS = @rkppl begin
    eachrow(B[1:n, 1:2]) .~ MvTDistCholesky.(nu, eachrow(M), Ref(F))
end
const FITTED_STUDENT_ROWS = @rkppl begin
    mu[1:2] .~ Normal.(0, 1)
    y .~ Normal.(mu[1] .+ mu[2] .* x, 1)
    eachrow(B[1:n, 1:2]) .~ MvTDistCholesky(nu, mu, F)
end
const STUDENT_COVARIANCE_ROWS = @rkppl begin
    eachrow(B[1:n, 1:length(mu)]) .~ MvTDist(nu, mu, S)
end
const COLUMN_BLOCKS = @rkppl begin
    eachcol(B[1:length(mu), 1:n]) .~ MvNormalCholesky(mu, F)
end
end

const KEYED_DATA = (; J = 3, K = 4, g = [1, 1, 2, 3, 3, 3])
const KEYED_Y = [0.1, -0.2, 1.0, 2.1, 1.7, 2.4]
keyed_fit() = KeyedFixtures.HIERARCHY(; KEYED_DATA...) | (; y = KEYED_Y)
const NORMALS = (:theta_new, :yrep, :ynew, :z, :shift, :grid)

@testset "keyed draws are ReactiveKernels' random_normals stream" begin
    fit = keyed_fit()
    built = build_kernel(fit)
    q = prepare_generated(fit, NORMALS; keyed = true)
    @test keyed_sites(q) == [:theta_new => :site, :yrep => :members, :ynew => :site,
        :z => :site, :grid => :site]
    u = randn(Xoshiro(1), length(coordinate_names(built.layout)))
    c = constrain(built.layout, u)
    keys = (; theta_new = 11, yrep = [101, 102, 103], ynew = 12, z = 13, grid = 14)
    position = 5
    r = q(u, keys, position)
    # Entry j of a site is location + scale * random_normal(fold(key, position), j - 1).
    stream(key, n) = random_normals(random_fold(key, position), 0, n)
    @test r.theta_new == c.mu + c.tau * random_normal(random_fold(11, position), 0)
    @test r.yrep == [c.theta[j] + c.sigma * only(stream(keys.yrep[j], 1)) for j in 1:3]
    @test r.ynew == c.theta[KEYED_DATA.g] .+ c.sigma .* stream(12, 6)
    @test r.z == stream(13, 4)
    @test r.shift == r.theta_new .+ r.z
    @test r.grid == c.mu .+ 2.0 .* reshape(stream(14, 8), 2, 4)
    # A deep copy of the binding owns its data and prepares the same query.
    copied = deepcopy(fit)
    @test copied.columns[:y] !== fit.columns[:y]
    @test prepare_generated(copied, NORMALS; keyed = true)(u, keys, position) == r
    io = IOBuffer()
    serialize(io, fit)
    restored = deserialize(seekstart(io))
    @test prepare_generated(restored, NORMALS; keyed = true)(u, keys, position) == r
    # A submodel's site is named by its author path, as `authored_roles` lists it.
    scoped = KeyedFixtures.SCOPED() | (; y = [0.1, 0.4])
    sq = prepare_generated(scoped; keyed = true)
    @test keyed_sites(sq) == [Symbol("g.e") => :site]
    @test sq([0.3], Dict(Symbol("g.e") => 9), 2) ==
        (; g = (; e = 0.3 + 1.5 * random_normal(random_fold(9, 2), 0)))
end

# Each of a value's ReactiveKernelsPPL structs, rebuilt from its fields, as the
# plan comparisons of test_merge.jl and test_submodels_full.jl rebuild a plan.
_keyed_rebuilt(x) = x
function _keyed_rebuilt(x::T) where {T}
    (parentmodule(T) === ReactiveKernelsPPL && isstructtype(T) && fieldcount(T) > 0) ||
        return x
    return T((_keyed_rebuilt(getfield(x, f)) for f in fieldnames(T))...)
end

# The recipe a plan keeps to lower its model again is data, like the rest of
# the plan. As a closure it could not be rebuilt, and those comparisons threw
# on every plan.
@testset "a plan rebuilt from its fields keeps its keyed draws" begin
    ast = KeyedFixtures.HIERARCHY.ast
    data = (; KEYED_DATA..., y = KEYED_Y)
    plans = (; call = keyed_fit(),
        data = bind_data(lower_rkppl(ast, data; mod = KeyedFixtures, conditioned = (:y,)), data),
        names = bind_data(lower_rkppl(ast, keys(data); mod = KeyedFixtures,
            conditioned = (:y,)), data))
    built = build_kernel(keyed_fit())
    u = randn(Xoshiro(2), length(coordinate_names(built.layout)))
    draw_keys = (; theta_new = 11, yrep = [101, 102, 103], ynew = 12, z = 13, grid = 14)
    expected = prepare_generated(keyed_fit(), NORMALS; keyed = true)(u, draw_keys, 3)
    for (how, plan) in pairs(plans)
        rebuilt = _keyed_rebuilt(plan)
        @test getfield(rebuilt, :draw_source).relower isa ReactiveKernelsPPL._KeyedRelower
        @test prepare_generated(rebuilt, NORMALS; keyed = true)(u, draw_keys, 3) == expected
    end
end

@testset "keyed draws follow their law" begin
    fit = keyed_fit()
    built = build_kernel(fit)
    q = prepare_generated(fit, (:theta_new, :shift, :yrep); keyed = true)
    u = randn(Xoshiro(4), length(coordinate_names(built.layout)))
    c = constrain(built.layout, u)
    n = 20_000
    r = q(repeat(u, 1, n), (; theta_new = 21, z = 22, yrep = [31, 32, 33]), collect(1:n))
    se = c.tau / sqrt(n)
    @test abs(mean(r.theta_new) - c.mu) < 5se
    @test abs(var(r.theta_new) / c.tau^2 - 1) < 5 * sqrt(2 / n)
    # `shift = theta_new .+ z`: the correlation of a sum with a shared part.
    expected = c.tau / sqrt(c.tau^2 + 1)
    @test abs(cor(r.theta_new, r.shift[1, :]) - expected) < 5 * (1 - expected^2) / sqrt(n)
    @test abs(cor(r.shift[1, :], r.shift[2, :]) - c.tau^2 / (c.tau^2 + 1)) < 0.03
    # Members and entries are independent.
    @test abs(cor(r.yrep[1, :], r.yrep[2, :])) < 5 / sqrt(n)
    @test all(abs(mean(r.yrep[j, :]) - c.theta[j]) < 5 * c.sigma / sqrt(n) for j in 1:3)
    @test all(abs(std(r.yrep[j, :]) / c.sigma - 1) < 5 / sqrt(2n) for j in 1:3)
end

@testset "keyed streams: positions, chunks, order and members" begin
    fit = keyed_fit()
    built = build_kernel(fit)
    q = prepare_generated(fit, (:ynew, :yrep); keyed = true)
    keys = (; ynew = 3, yrep = [7, 8, 9])
    U = randn(Xoshiro(5), length(coordinate_names(built.layout)), 6)
    positions = collect(1:6)
    whole = q(U, keys, positions)
    # Each column is the draw at its own position, however the positions are split or ordered.
    @test all(whole.ynew[:, i] == q(U[:, i], keys, positions[i]).ynew for i in 1:6)
    chunks = [q(U[:, r], keys, positions[r]) for r in (1:2, 3:6)]
    @test hcat((c.ynew for c in chunks)...) == whole.ynew
    @test hcat((c.yrep for c in chunks)...) == whole.yrep
    order = [6, 2, 5, 1, 4, 3]
    @test q(U[:, order], keys, positions[order]).ynew == whole.ynew[:, order]
    # A pure function: the same key and position draw the same value.
    @test q(U[:, 1], keys, 1) == q(U[:, 1], keys, 1)
    @test q(U[:, 1], keys, 1).ynew != q(U[:, 1], keys, 2).ynew
    # A member's key draws its own member alone.
    other = q(U[:, 1], (; ynew = 3, yrep = [7, 80, 9]), 1)
    @test other.yrep[[1, 3]] == whole.yrep[[1, 3], 1] && other.yrep[2] != whole.yrep[2, 1]
    # Another member's level count does not move a member's draws, and a
    # draw that reads only data and keys is drawn by the query, not at binding.
    members(lengths) = prepare_generated(KeyedFixtures.MEMBERS(;
        m = [fill(Float64(i), n) for (i, n) in enumerate(lengths)]); keyed = true)
    long = members((4, 3))(Float64[], (; w = [41, 42]), 7).w
    short = members((0, 3))(Float64[], (; w = [41, 42]), 7).w
    @test length(long[1]) == 4 && isempty(short[1])
    @test long[2] == short[2] == 2.0 .+ random_normals(random_fold(42, 7), 0, 3)
    @test members((4, 3))(Float64[], (; w = [41, 42]), 8).w != long
end

@testset "keyed declarations keep each member's axes and stream" begin
    z, v = Symbol("members.group.z"), Symbol("members.group.v")
    keys = Dict(z => Int64[41, 42], v => Int64[101, 102])
    positions = Int64[17, 1_000_003, 5]
    U = zeros(0, length(positions))
    query(n) = prepare_generated(KeyedFixtures.SIZED_MEMBERS(;
        x = [zeros(n), zeros(2)], widths = [1, 2]), (z, v); keyed = true)
    q = query(3)
    @test keyed_sites(q) == [z => :members, v => :members]
    draws = q(U, keys, positions).members.group
    @test size(draws.z) == size(draws.v) == (2, 3)
    for (j, pos) in pairs(positions)
        single = q(Float64[], keys, pos).members.group
        @test draws.z[:, j] == single.z
        @test draws.v[:, j] == single.v
        for (i, (m, n)) in enumerate(((3, 1), (2, 2)))
            expected = random_normals(random_fold(keys[z][i], pos), 0, m * n)
            @test single.z[i] == reshape(expected, m, n)
            @test single.v[i] == 2 .+ 0.5 .* random_normals(random_fold(keys[v][i], pos), 0, m)
        end
    end
    empty_first = query(0)(U, keys, positions).members.group
    @test all(a -> size(a) == (0, 1), empty_first.z[1, :])
    @test all(isempty, empty_first.v[1, :])
    @test empty_first.z[2, :] == draws.z[2, :]
    @test empty_first.v[2, :] == draws.v[2, :]
end

@testset "a law without a keyed draw is refused by name" begin
    fit = keyed_fit()
    gamma = @test_throws ArgumentError prepare_generated(fit, (:spread,); keyed = true)
    @test occursin("`spread`", gamma.value.msg) && occursin("`Gamma`", gamma.value.msg)
    discrete = @test_throws ArgumentError prepare_generated(fit, (:flag,); keyed = true)
    @test occursin("`flag`", discrete.value.msg) && occursin("`Bernoulli`", discrete.value.msg)
    # Every generated quantity includes them.
    @test_throws ArgumentError prepare_generated(fit; keyed = true)
    # A selection that reads none of them draws.
    @test keyed_sites(prepare_generated(fit, (:theta_new,); keyed = true)) == [:theta_new => :site]
    q = prepare_generated(fit, (:theta_new,); keyed = true)
    @test_throws ArgumentError q(zeros(6), (; theta_new = [1, 2]), 1)
    @test_throws ArgumentError q(zeros(6), (;), 1)
    @test_throws ArgumentError prepare_generated(fit, (:theta_new,); keyed = true,
        with_logdensity = true)
    # The RNG form still draws every generated quantity.
    @test keys(prepare_generated(fit)(zeros(6), Xoshiro(1))) ==
        (:theta_new, :yrep, :ynew, :z, :shift, :grid, :spread, :flag)
end

@testset "a keyed kernel takes prepared data and returns selected values in query order" begin
    fit = keyed_fit()
    q = prepare_generated(fit, (:shift, :yrep); keyed = true)
    k, s, d = entry_kernel(q), entry_signature(q), entry_data(q)
    @test keys(s.data) == keys(d)
    @test length(d) > length(entry_data(q; derived = false))
    @test keys(s.keys) == Tuple(first.(keyed_sites(q))) == (:theta_new, :yrep, :z)
    @test keys(s.inputs) == Tuple(k.have_names) ==
        (:unconstrained, values(s.data)..., values(s.keys)..., s.position)
    @test values(s.outputs) == Tuple(k.want_names)
    u = randn(Xoshiro(7), length(coordinate_names(build_kernel(fit).layout)))
    stream = (; theta_new = 5, yrep = [21, 22, 23], z = 6)
    args = (u, values(d)..., values(stream)..., 9)
    @test values(s.inputs) == map(typeof, args)
    expected = q(u, stream, 9)
    @test keys(s.outputs) == keys(expected) == (:yrep, :shift)
    @test Tuple(prepare(k)(args...)) == values(expected)
end

# The fitted factor belongs to the caller. Only the standard draws come from
# the keyed graph. Build the parent by binding the actual returned KernelSpec.
function keyed_effects(q)
    draw = entry_kernel(q)
    KernelSpec(:(effects(u::Vector{Float64}, n::Int64, key::Int64, position::Int64,
                        factor::Matrix{Float64}) = begin
        z = draw(u, n, key, position)
        b = z * transpose(factor)
        return b
    end); mod = @__MODULE__, bindings = (; draw))
end

# The keyed form selects by the same rule, and its entry lists the computed
# value by its author path (snag `ReactiveKernelsPPL/snags/prepare-generate-9f8d58d8`).
@testset "a keyed selection returns the values a submodel call computes" begin
    fit = KeyedFixtures.SCOPED_LOCAL() | (; y = [0.1, 0.4])
    e, half = Symbol("g.e"), Symbol("g.half")
    q = prepare_generated(fit, (e, half); keyed = true)
    @test keyed_sites(q) == [e => :site]
    draw = q([0.3], Dict(e => 5), 2)
    @test draw.g.half == draw.g.e / 2
    @test prepare_generated(fit, (half,); keyed = true)([0.3], Dict(e => 5), 2) ==
        (; g = (; draw.g.half))
    @test keys(entry_signature(q).outputs) == (e, half)
end

@testset "one composed keyed entry for changing row counts, keys and positions" begin
    site = Symbol("g.z")
    flat = prepare_generated(KeyedFixtures.STANDARD(; n = 3), (:z,); keyed = true)
    scoped(n) = prepare_generated(KeyedFixtures.SCOPED_STANDARD(; n), (site,); keyed = true)
    q3, q5 = scoped(3), scoped(5)
    for (q, name) in ((flat, :z), (q3, site))
        k, s = entry_kernel(q), entry_signature(q)
        @test k isa KernelSpec
        @test keys(s.inputs) == Tuple(k.have_names) ==
            (:unconstrained, s.data.n, s.keys[name], s.position)
        @test values(s.inputs) == (Vector{Float64}, Int64, Int64, Int64)
        @test isempty(s.retained)
        @test keys(s.outputs) == (name,)
        @test s.outputs[name] == only(k.want_names)
        @test prepare(k)(Float64[], 3, 11, 7) == flat(Float64[], (; z = 11), 7).z
        @test !isempty(cpp_entry(k; types = s.inputs, name = :draw).source)
    end
    @test entry_signature(q3) == entry_signature(q5)
    parent = keyed_effects(q3)
    native = prepare(parent)
    source = cpp_entry(parent; name = :effects).source
    @test source == cpp_entry(keyed_effects(q5); name = :effects).source
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the composed keyed entry"
    else
        eigen = get(ENV, "RK_CPP_EIGEN_INCLUDE", "")
        isempty(eigen) && (eigen = joinpath(Eigen_jll.artifact_dir, "include", "eigen3"))
        mktempdir() do dir
            file, library = joinpath(dir, "effects.cpp"), joinpath(dir, "effects." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -ffp-contract=off -isystem $eigen $file -o $library`)
            Libdl.dlopen(library) do handle
                entry = Libdl.dlsym(handle, :effects)
                u = Float64[]
                for q in (q3, q5), (key, pos) in ((11, 7), (-5, 7), (-5, 1_000_003))
                    n = entry_data(q).n
                    F = key == 11 ? [1.5 0.0; -0.3 0.8] : [0.7 0.0; 0.2 1.1]
                    expected = q(u, Dict(site => key), pos).g.z * transpose(F)
                    @test native(u, n, key, pos, F) ≈ expected
                    out = fill(NaN, n, 2)
                    GC.@preserve u F out begin
                        inputs = Ref((pointer(u), Int64(0), n, key, pos, pointer(F), Int64(2), Int64(2)))
                        outputs = Ref((pointer(out), Int64(length(out)), Int64(-1), Int64(-1)))
                        @test ccall(entry, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), inputs, outputs) == 0
                        @test outputs[][3:4] == size(expected) == (n, 2)
                    end
                    @test out ≈ expected atol = 1e-12
                end
            end
        end
    end
end

@testset "the keyed query's C++ entry agrees with native Julia" begin
    fit = keyed_fit()
    built = build_kernel(fit)
    u = randn(Xoshiro(6), length(coordinate_names(built.layout)))
    queries = (theta_new = prepare_generated(fit, (:theta_new,); keyed = true),
        yrep = prepare_generated(fit, (:yrep,); keyed = true),
        shift = prepare_generated(fit, (:shift,); keyed = true))
    # One entry per query, translated without a source provider.
    sources = [cpp_source(q; name) for (name, q) in pairs(queries)]
    @test all(s -> occursin("D. E. Shaw Research", s), sources)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the keyed entries"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "keyed.cpp"), joinpath(dir, "keyed." * Libdl.dlext)
            write(file, join(sources, "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -ffp-contract=off $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                d = entry_data(queries.theta_new)
                @test collect(keys(d))[1:4] == [:J, :K, :g, :y]
                prepared = collect(values(d))[5:6]
                @test prepared[1] isa Int64 && prepared[2] isa Vector{Int64}
                for position in (1, 2, 1_000_003)
                    value = Ref(NaN)
                    @test ccall(Libdl.dlsym(handle, :theta_new), Cint, (Ptr{Cdouble}, Int64,
                        Int64, Int64, Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Int64, Ptr{Int64}, Int64,
                        Int64, Int64, Ref{Cdouble}),
                        u, length(u), d.J, d.K, d.g, length(d.g), d.y, length(d.y),
                        prepared[1], prepared[2], length(prepared[2]),
                        11, position, value) == 0
                    @test value[] ≈ queries.theta_new(u, (; theta_new = 11), position).theta_new atol = 1e-12
                    dy = entry_data(queries.yrep)
                    py = collect(values(dy))[5:6]
                    out, len, member_keys = fill(NaN, 3), Ref(Int64(-1)), Int64[101, 102, 103]
                    @test ccall(Libdl.dlsym(handle, :yrep), Cint, (Ptr{Cdouble}, Int64,
                        Int64, Int64, Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Int64, Ptr{Int64}, Int64,
                        Ptr{Int64}, Int64, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                        u, length(u), dy.J, dy.K, dy.g, length(dy.g), dy.y, length(dy.y),
                        py[1], py[2], length(py[2]), member_keys, 3,
                        position, out, 3, len) == 0
                    @test len[] == 3
                    @test out ≈ queries.yrep(u, (; yrep = member_keys), position).yrep atol = 1e-12
                    ds = entry_data(queries.shift)
                    ps = collect(values(ds))[5:6]
                    out, len = fill(NaN, 4), Ref(Int64(-1))
                    @test ccall(Libdl.dlsym(handle, :shift), Cint, (Ptr{Cdouble}, Int64,
                        Int64, Int64, Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Int64, Ptr{Int64}, Int64,
                        Int64, Int64, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                        u, length(u), ds.J, ds.K, ds.g, length(ds.g), ds.y, length(ds.y),
                        ps[1], ps[2], length(ps[2]), 21, 22, position, out, 4, len) == 0
                    @test len[] == 4
                    @test out ≈ queries.shift(u, (; theta_new = 21, z = 22), position).shift atol = 1e-12
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "a keyed dotted site without declared axes in C++ agrees with native Julia" begin
    # A number among the law's arguments spans one entry. Its C++ entry used to
    # take `length` of it, which does not compile (RKPPL 0.2.72).
    model = @rkppl begin
        mu ~ Normal(0, 5)
        sigma ~ Exponential(1)
        y .~ Normal.(mu, sigma)
        fresh .~ Normal.(mu .+ x, sigma)
        literal .~ Normal.(mu .+ x, 1)
        spread .~ Normal.(mu, sigma .* x)
        # A matrix argument makes the draw a matrix, a single row included.
        grid .~ Normal.(mu .+ reshape(x, 1, 3), sigma)
        rows .~ Normal.(mu .+ x, reshape(x, 1, 3))
    end
    x = [0.5, 1.0, 1.5]
    fit = model(; x) | (; y = [0.3, 1.1])
    u = unconstrain(build_kernel(fit).layout, (; mu = 0.4, sigma = 0.7))
    queries = (fresh = prepare_generated(fit, (:fresh,); keyed = true),
        literal = prepare_generated(fit, (:literal,); keyed = true),
        spread = prepare_generated(fit, (:spread,); keyed = true),
        grid = prepare_generated(fit, (:grid,); keyed = true),
        rows = prepare_generated(fit, (:rows,); keyed = true))
    z = random_normals(random_fold(5, 2), 0, 3)
    expected = (fresh = 0.4 .+ x .+ 0.7 .* z, literal = 0.4 .+ x .+ z, spread = 0.4 .+ 0.7 .* x .* z,
        grid = 0.4 .+ x' .+ 0.7 .* z',
        rows = 0.4 .+ x .+ x' .* reshape(random_normals(random_fold(5, 2), 0, 9), 3, 3))
    for (name, q) in pairs(queries)
        @test getproperty(q(u, NamedTuple{(name,)}((5,)), 2), name) ≈ expected[name]
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the keyed entries"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "dotted.cpp"), joinpath(dir, "dotted." * Libdl.dlext)
            write(file, join((cpp_source(q; name) for (name, q) in pairs(queries)), "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -ffp-contract=off $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                y = [0.3, 1.1]
                for (name, q) in pairs(queries), position in (1, 1_000_003)
                    # A matrix result has another C signature (compiled above).
                    name in (:grid, :rows) && continue
                    @test collect(Base.keys(entry_data(q))) == [:x, :y]
                    out, len = fill(NaN, 3), Ref(Int64(-1))
                    @test ccall(Libdl.dlsym(handle, name), Cint, (Ptr{Cdouble}, Int64,
                        Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Int64, Int64,
                        Ptr{Cdouble}, Int64, Ref{Int64}),
                        u, length(u), x, length(x), y, length(y), 5, position, out, 3, len) == 0
                    @test len[] == 3
                    @test out ≈ getproperty(q(u, NamedTuple{(name,)}((5,)), position), name) atol = 1e-12
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# ── eachrow blocks and RetainedRows ─────────────────────────────────────

const ROW_MU = [0.2, -0.5]
const ROW_F = [2.0 0.0; -0.9 1.2]
const ROW_FITTED = [1.25 -2.0; 0.7 1.5; 101.0 102.0]
row_stream(key, position, k) = random_normals(random_fold(key, position), 0, k)
const RR = ReactiveKernelsPPL.RetainedRows

@testset "a keyed kernel takes retained row inputs after the keys" begin
    for (model, weights) in ((KeyedFixtures.ROWS(; n = 3, mu = ROW_MU, F = ROW_F), nothing),
                             (KeyedFixtures.STUDENT_ROWS(; n = 3, mu = ROW_MU, F = ROW_F,
                                                        nu = 5.0), [0.5, 2.0, 1.3]))
        q = prepare_generated(model, (:B,); keyed = true, retained = (:B,))
        s = entry_signature(q)
        @test keys(s.inputs) ==
            (:unconstrained, values(s.data)..., s.keys.B, s.retained.B..., s.position)
        stream = Int64[11, 12, 13]
        kept = RR(ROW_FITTED, [2, missing, 1], [1]; weights)
        expected = q(Float64[], (; B = stream), 5; retained = (; B = kept)).B
        extra = weights === nothing ? () : (weights,)
        args = (Float64[], values(entry_data(q))..., stream, ROW_FITTED,
                Int64[2, 0, 1], Int64[1], extra..., 5)
        @test values(s.inputs) == map(typeof, args)
        @test prepare(entry_kernel(q))(args...) ≈ expected
    end
end

@testset "keyed eachrow rows: whole rows and the conditional law of retained columns" begin
    mu, F, S = ROW_MU, ROW_F, ROW_F * ROW_F'
    model = KeyedFixtures.ROWS(; n = 3, mu, F)
    keys = (; B = [11, 12, 13], a = 4)
    q = prepare_generated(model, (:B,); keyed = true)
    @test keyed_sites(q) == [:B => :rows]
    # A whole row is location + factor * z over the counters 0:k-1 of its key.
    B = q(Float64[], keys, 5).B
    @test B == reduce(vcat, (mu .+ F * row_stream(keys.B[i], 5, 2))' for i in 1:3)
    # Retained columns are returned exactly; the other column is drawn from
    # its conditional law with the standard normal at counter 0.
    retaining = prepare_generated(model, (:B,); keyed = true, retained = (:B,))
    @test keyed_sites(retaining) == [:B => :rows]
    rows = [2, missing, 1]
    original = deepcopy((ROW_FITTED, rows))
    for (k, j) in ((1, 2), (2, 1))
        out = retaining(Float64[], keys, 5; retained = (; B = RR(ROW_FITTED, rows, [k]))).B
        for (i, old) in enumerate(rows)
            if ismissing(old)
                @test out[i, :] == B[i, :]
            else
                @test out[i, k] === ROW_FITTED[old, k]
                m = mu[j] + S[j, k] / S[k, k] * (ROW_FITTED[old, k] - mu[k])
                v = S[j, j] - S[j, k]^2 / S[k, k]
                @test out[i, j] ≈ m + sqrt(v) * only(row_stream(keys.B[i], 5, 1))
            end
        end
    end
    @test isequal(original, (ROW_FITTED, rows))
    # A joint residual block, with the retained columns given out of order.
    factor = [1. 0 0 0; 0.5 2 0 0; 0.3 -0.8 1 0; 0.2 0.4 0.9 1]
    covariance = factor * factor'
    keep, free = [4, 2], [1, 3]
    old = [0.1 2.0 1.2 0.3]
    beta = covariance[free, keep] / covariance[keep, keep]
    C = covariance[free, free] - beta * covariance[keep, free]
    wide = KeyedFixtures.ROWS(; n = 3, mu = zeros(4), F = factor)
    qw = prepare_generated(wide, (:B,); keyed = true, retained = (:B,))
    out = qw(Float64[], keys, 2; retained = (; B = RR(old, [1, 1, 1], keep))).B
    for i in 1:3
        @test out[i, keep] == old[1, keep]
        @test out[i, free] ≈ beta * old[1, keep] + cholesky(Symmetric(C)).L * row_stream(keys.B[i], 2, 2)
    end
    # Every column retained copies the fitted row; none retained draws whole rows.
    @test qw(Float64[], keys, 2; retained = (; B = RR(old, [1, 1, 1], [3, 1, 4, 2]))).B == repeat(old, 3)
    @test qw(Float64[], keys, 2; retained = (; B = RR(old, [1, 1, 1], Int[]))).B ==
        prepare_generated(wide, (:B,); keyed = true)(Float64[], keys, 2).B
    # A broadcast law takes row i's location from row i of `M`.
    M = [0.2 -1.0; 0.1 2.0]
    located = KeyedFixtures.ROW_LOCATIONS(; n = 2, M, F)
    ql = prepare_generated(located; keyed = true, retained = (:B,))
    out = ql(Float64[], (; B = [8, 9]), 4; retained = (; B = RR(ROW_FITTED, [1, 1], [1]))).B
    @test out[:, 1] == [1.25, 1.25]
    @test out[:, 2] ≈ [M[i, 2] + S[2, 1] / S[1, 1] * (1.25 - M[i, 1]) +
        sqrt(S[2, 2] - S[2, 1]^2 / S[1, 1]) * only(row_stream([8, 9][i], 4, 1)) for i in 1:2]
    @test prepare_generated(located; keyed = true)(Float64[], (; B = [8, 9]), 4).B ==
        reduce(vcat, (M[i, :] .+ F * row_stream([8, 9][i], 4, 2))' for i in 1:2)
    # The RNG form keeps taking RetainedRows in the draw.
    rng = prepare_generated(model, (:B,))((; B = RR(ROW_FITTED, rows, [1])), Xoshiro(1)).B
    @test rng[[1, 3], 1] == ROW_FITTED[[2, 1], 1]
end

@testset "keyed eachrow rows: keys, row counts, widths and batched draws" begin
    factor = [1. 0 0 0; 0.5 2 0 0; 0.3 -0.8 1 0; 0.2 0.4 0.9 1]
    old = [0.1 2.0 1.2 0.3]
    sources = String[]
    for n in (0, 1, 37), (mu, F) in ((ROW_MU, ROW_F), (zeros(4), factor))
        q = prepare_generated(KeyedFixtures.ROWS(; n, mu, F), (:B,); keyed = true, retained = (:B,))
        k = length(mu)
        out = q(Float64[], (; B = collect(1:n)), 3; retained = (; B = RR(old[:, 1:k], ones(Int, n), [1]))).B
        @test size(out) == (n, k)
        @test all(out[:, 1] .== old[1, 1])
        # The row count and the width are data: one program, one draw call.
        @test count("_keyed_retained_mvnormal_rows", string(code_expr(q.prepared))) == 1
        push!(sources, cpp_source(q; name = :rows))
    end
    @test allequal(sources)
    # A row's draws depend on its own key alone, the retained values on none.
    q = prepare_generated(KeyedFixtures.ROWS(; n = 3, mu = zeros(4), F = factor), (:B,);
        keyed = true, retained = (:B,))
    r = (; B = RR(old, [1, missing, 1], [4, 2]))
    a = q(Float64[], (; B = [5, 6, 7]), 2; retained = r).B
    b = q(Float64[], (; B = [5, 60, 7]), 2; retained = r).B
    c = q(Float64[], (; B = [5, 6, 70]), 2; retained = r).B
    @test a[[1, 3], :] == b[[1, 3], :] && a[2, :] != b[2, :]
    @test a[1:2, :] == c[1:2, :] && a[3, [4, 2]] == c[3, [4, 2]] && a[3, [1, 3]] != c[3, [1, 3]]
    @test a == q(Float64[], (; B = [5, 6, 7]), 2; retained = r).B
    @test a[2, :] != q(Float64[], (; B = [5, 6, 7]), 3; retained = r).B[2, :]
    # Batched over posterior draws: one RetainedRows for all, or one per draw.
    F, S = ROW_F, ROW_F * ROW_F'
    fit = KeyedFixtures.FITTED_ROWS(; n = 3, x = [0.0, 1.0, 2.0], F) | (; y = [0.3, 1.1, 2.2])
    qf = prepare_generated(fit, (:B,); keyed = true, retained = (:B,))
    layout = build_kernel(fit).layout
    U = randn(Xoshiro(3), length(coordinate_names(layout)), 4)
    keys = (; B = [21, 22, 23])
    shared = RR(ROW_FITTED, [2, missing, 3], [2])
    whole = qf(U, keys, 1:4; retained = (; B = shared)).B
    @test size(whole) == (3, 2, 4)
    for s in 1:4
        single = qf(U[:, s], keys, s; retained = (; B = shared)).B
        @test whole[:, :, s] == single
        m = constrain(layout, U[:, s]).mu
        @test single[2, :] == m .+ F * row_stream(22, s, 2)
        @test single[1, 2] === ROW_FITTED[2, 2]
        @test single[1, 1] ≈ m[1] + S[1, 2] / S[2, 2] * (ROW_FITTED[2, 2] - m[2]) +
            sqrt(S[1, 1] - S[1, 2]^2 / S[2, 2]) * only(row_stream(21, s, 1))
    end
    per_draw = [RR(ROW_FITTED .+ s, [2, missing, s == 4 ? 1 : 3], [s == 3 ? 1 : 2]) for s in 1:4]
    per = qf(U, keys, 1:4; retained = (; B = per_draw)).B
    @test all(per[:, :, s] == qf(U[:, s], keys, s; retained = (; B = per_draw[s])).B for s in 1:4)
    @test_throws DimensionMismatch qf(U, keys, 1:4; retained = (; B = per_draw[1:3]))
    @test_throws DimensionMismatch qf(U, keys, 1:4; retained = (; B = [per_draw[1:3];
        RR(ROW_FITTED, [2, missing, 3], [1, 2])]))
end

# A Student-t row's independent reference: its Gamma draw is the one at the
# counter after its normals.
student_scale(key, position, k, nu) =
    sqrt((nu / 2) / random_gamma(random_fold(key, position), k, nu / 2))
student_row(key, position, nu, mu, F) =
    mu .+ student_scale(key, position, length(mu), nu) .* (F * row_stream(key, position, length(mu)))

@testset "keyed Student-t rows: whole rows and their law" begin
    mu, F = ROW_MU, ROW_F
    keys = (; B = [11, 12, 13])
    for nu in (5.0, 5, 0.7)
        q = prepare_generated(KeyedFixtures.STUDENT_ROWS(; n = 3, mu, F, nu); keyed = true)
        @test keyed_sites(q) == [:B => :rows]
        @test q(Float64[], keys, 5).B ≈
            reduce(vcat, student_row(keys.B[i], 5, nu, mu, F)' for i in 1:3) rtol = 1e-14
    end
    # A broadcast law: row i's location from `M`, and one `nu` or row i's.
    M = [0.2 -1.0; 0.1 2.0; 0.0 0.5]
    for nu in (4.0, [3.0, 8.0, 30.0])
        q = prepare_generated(KeyedFixtures.STUDENT_ROW_LOCATIONS(; n = 3, M, F, nu); keyed = true)
        @test q(Float64[], keys, 2).B ≈ reduce(vcat, student_row(keys.B[i], 2,
            nu isa Real ? nu : nu[i], M[i, :], F)' for i in 1:3) rtol = 1e-14
    end
    # The law itself: a row's squared Mahalanobis distance over k is F(k, nu),
    # which a Gaussian row, or one multiplier per entry, is not.
    n, nu = 20_000, 4.0
    q = prepare_generated(KeyedFixtures.STUDENT_ROWS(; n, mu, F, nu); keyed = true)
    B = q(Float64[], (; B = collect(1:n)), 1).B
    Z = F \ (B .- mu')'
    u = cdf.(FDist(2, nu), vec(sum(abs2, Z; dims = 1)) ./ 2)
    # Four standard errors of the empirical distribution function.
    @test all(abs(mean(<=(p), u) - p) <= 4 * sqrt(p * (1 - p) / n) for p in 0.1:0.1:0.9)
    @test all(abs(mean(<=(p), cdf.(TDist(nu), Z[j, :])) - p) <= 4 * sqrt(p * (1 - p) / n)
        for p in 0.1:0.1:0.9, j in 1:2)
end

@testset "keyed Student-t rows: retained columns at their fitted weights" begin
    mu, F, S, nu = ROW_MU, ROW_F, ROW_F * ROW_F', 5.0
    weights = [0.5, 2.0, 1.3]
    model = KeyedFixtures.STUDENT_ROWS(; n = 3, mu, F, nu)
    keys = (; B = [11, 12, 13])
    q = prepare_generated(model; keyed = true, retained = (:B,))
    whole = prepare_generated(model; keyed = true)(Float64[], keys, 5).B
    rows = [2, missing, 1]
    original = deepcopy((ROW_FITTED, rows, weights))
    for (c, j) in ((1, 2), (2, 1))
        out = q(Float64[], keys, 5; retained = (; B = RR(ROW_FITTED, rows, [c]; weights))).B
        for (i, old) in enumerate(rows)
            if ismissing(old)
                @test out[i, :] ≈ whole[i, :] rtol = 1e-14
            else
                @test out[i, c] === ROW_FITTED[old, c]
                m = mu[j] + S[j, c] / S[c, c] * (ROW_FITTED[old, c] - mu[c])
                v = weights[old] * (S[j, j] - S[j, c]^2 / S[c, c])
                @test out[i, j] ≈ m + sqrt(v) * only(row_stream(keys.B[i], 5, 1))
            end
        end
    end
    @test isequal(original, (ROW_FITTED, rows, weights))
    # Dividing the retained observation by sqrt(w) would overflow, even
    # though both the conditional mean and the residual are finite.
    extreme = RR([1.0e200 0.0], [1, 1, 1], [1]; weights = [1.0e-240])
    out = q(Float64[], keys, 5; retained = (; B = extreme)).B
    @test out[:, 1] == fill(1.0e200, 3)
    @test out[:, 2] ≈ fill(S[2, 1] / S[1, 1] * 1.0e200, 3)
    # A joint residual block at row locations, columns given out of order.
    factor = [1. 0 0 0; 0.5 2 0 0; 0.3 -0.8 1 0; 0.2 0.4 0.9 1]
    covariance = factor * factor'
    keep, free = [4, 2], [1, 3]
    old, center = [0.1 2.0 1.2 0.3], [0.3, -0.2, 0.1, 0.6]
    beta = covariance[free, keep] / covariance[keep, keep]
    C = covariance[free, free] - beta * covariance[keep, free]
    wide = prepare_generated(KeyedFixtures.STUDENT_ROWS(; n = 3, mu = center, F = factor, nu);
        keyed = true, retained = (:B,))
    out = wide(Float64[], keys, 2; retained = (; B = RR(old, [1, 1, 1], keep; weights = [1.7]))).B
    for i in 1:3
        @test out[i, keep] == old[1, keep]
        @test out[i, free] ≈ center[free] + beta * (old[1, keep] - center[keep]) +
            sqrt(1.7) * cholesky(Symmetric(C)).L * row_stream(keys.B[i], 2, 2)
    end
    # Every column retained copies the row and none retained draws it whole:
    # neither reads a weight.
    @test wide(Float64[], keys, 2; retained = (; B = RR(old, [1, 1, 1], [3, 1, 4, 2]))).B == repeat(old, 3)
    @test wide(Float64[], keys, 2; retained = (; B = RR(old, [1, 1, 1], Int[]))).B ≈
        reduce(vcat, student_row(keys.B[i], 2, nu, center, factor)' for i in 1:3) rtol = 1e-14
    # The row count and the width are data, empty and one-row blocks included.
    sources = String[]
    for n in (0, 1, 37), (m, A) in ((mu, F), (center, factor))
        qn = prepare_generated(KeyedFixtures.STUDENT_ROWS(; n, mu = m, F = A, nu); keyed = true,
            retained = (:B,))
        k = length(m)
        out = qn(Float64[], (; B = collect(1:n)), 3;
            retained = (; B = RR(old[:, 1:k], ones(Int, n), [1]; weights = [0.8]))).B
        @test size(out) == (n, k) && all(out[:, 1] .== old[1, 1])
        @test count("_keyed_retained_mvt_rows", string(code_expr(qn.prepared))) == 1
        push!(sources, cpp_source(qn; name = :rows))
    end
    @test allequal(sources)
    # A row's draws depend on its own key alone.
    r = (; B = RR(ROW_FITTED, rows, [1]; weights))
    a, b = q(Float64[], keys, 5; retained = r).B, q(Float64[], (; B = [11, 120, 13]), 5; retained = r).B
    @test a[[1, 3], :] == b[[1, 3], :] && all(a[2, :] .!= b[2, :])
    # Batched over posterior draws: one RetainedRows for all, or one per draw
    # with its own weights.
    fit = KeyedFixtures.FITTED_STUDENT_ROWS(; n = 3, x = [0.0, 1.0, 2.0], F, nu) | (; y = [0.3, 1.1, 2.2])
    qf = prepare_generated(fit, (:B,); keyed = true, retained = (:B,))
    U = randn(Xoshiro(3), length(coordinate_names(build_kernel(fit).layout)), 4)
    per_draw = [RR(ROW_FITTED .+ s, [2, missing, s == 4 ? 1 : 3], [s == 3 ? 1 : 2];
        weights = weights .* s) for s in 1:4]
    for given in (per_draw, RR(ROW_FITTED, rows, [2]; weights))
        out = qf(U, keys, 1:4; retained = (; B = given)).B
        @test all(out[:, :, s] == qf(U[:, s], keys, s;
            retained = (; B = given isa Vector ? given[s] : given)).B for s in 1:4)
    end
end

@testset "keyed Student-t rows: refused inputs" begin
    mu, F, keys = ROW_MU, ROW_F, (; B = [1, 2, 3])
    message(f) = try f(); "" catch e; sprint(showerror, e) end
    student(nu) = prepare_generated(KeyedFixtures.STUDENT_ROWS(; n = 3, mu, F, nu); keyed = true,
        retained = (:B,))
    q = student(5.0)
    call(q, r) = q(Float64[], keys, 1; retained = (; B = r))
    @test occursin("weights", message(() -> call(q, RR(ROW_FITTED, [1, 2, 3], [1]))))
    @test_throws DimensionMismatch call(q, RR(ROW_FITTED, [1, 2, 3], [1]; weights = ones(2)))
    for w in (0.0, -1.0, Inf, NaN)
        bad = RR(ROW_FITTED, [1, missing, missing], [1]; weights = [w, 1.0, 1.0])
        @test occursin("finite and positive", message(() -> call(q, bad)))
        # A weight that no row reads is not checked, as in the RNG form.
        @test all(isfinite, call(q, RR(ROW_FITTED, [2, missing, 3], [1]; weights = [w, 1.0, 1.0])).B)
    end
    whole = RR(ROW_FITTED, [missing, missing, missing], [1])
    for nu in (0.0, -1.0, Inf, NaN)
        @test occursin("degrees of freedom", message(() -> call(student(nu), whole)))
    end
    # One `nu` per row: a vector of another length is refused as it is bound,
    # and by the program, which the C++ entry runs on its caller's data.
    M = [0.2 -1.0; 0.1 2.0; 0.0 0.5]
    @test occursin("MvTDistCholesky", message(() -> prepare_generated(
        KeyedFixtures.STUDENT_ROW_LOCATIONS(; n = 3, M, F, nu = [3.0, 8.0]); keyed = true)))
    @test_throws DimensionMismatch ReactiveKernelsPPL._keyed_check_dof([3.0, 8.0], 3)
end

@testset "keyed eachrow rows: refusals name the site or the input" begin
    mu, F = ROW_MU, ROW_F
    message(f) = try f(); "" catch e; sprint(showerror, e) end
    covariance = message(() -> prepare_generated(
        KeyedFixtures.STUDENT_COVARIANCE_ROWS(; n = 3, mu, S = F * F', nu = 5.0); keyed = true))
    @test occursin("`B`", covariance) && occursin("`MvTDist`", covariance) &&
        occursin("`MvTDistCholesky`", covariance)
    @test occursin("`eachcol`", message(() ->
        prepare_generated(KeyedFixtures.COLUMN_BLOCKS(; n = 3, mu, F); keyed = true)))
    model = KeyedFixtures.ROWS(; n = 3, mu, F)
    @test occursin("RetainedRows at `a`", message(() ->
        prepare_generated(model; keyed = true, retained = (:a,))))
    @test occursin("RetainedRows at `B`", message(() ->
        prepare_generated(model, (:a,); keyed = true, retained = (:B,))))
    @test_throws ArgumentError prepare_generated(model; retained = (:B,))
    q = prepare_generated(model; keyed = true, retained = (:B,))
    keys = (; B = [1, 2, 3], a = 4)
    good = RR(ROW_FITTED, [1, 2, 3], [1])
    @test_throws ArgumentError q(Float64[], keys, 1)
    @test_throws ArgumentError q(Float64[], keys, 1; retained = (; B = good, a = good))
    @test_throws ArgumentError q(Float64[], keys, 1; retained = (; B = ROW_FITTED))
    @test_throws ArgumentError q(Float64[], keys, 1; retained = (; B = RR(ROW_FITTED, [1, 2, 3], [1]; weights = ones(3))))
    @test_throws ArgumentError q(Float64[], (; B = 1, a = 4), 1; retained = (; B = good))
    @test_throws DimensionMismatch q(Float64[], (; B = [1, 2], a = 4), 1; retained = (; B = good))
    # The checks inside the graph keep their messages.
    for (r, kind) in ((RR(ROW_FITTED, [0, 2, 3], [1]), ArgumentError),
            (RR(ROW_FITTED, [1, 2, 4], [1]), ArgumentError),
            (RR(ROW_FITTED, [1, 2, 3], [1, 1]), ArgumentError),
            (RR(ROW_FITTED, [1, 2, 3], [3]), ArgumentError),
            (RR(ROW_FITTED, [1, 2], [1]), DimensionMismatch))
        @test_throws kind q(Float64[], keys, 1; retained = (; B = r))
    end
    upper = prepare_generated(KeyedFixtures.ROWS(; n = 3, mu, F = [1.0 0.5; 0.0 1.0]); keyed = true)
    @test occursin("not lower triangular", message(() -> upper(Float64[], keys, 1)))
end

@testset "prepare_generated keeps its docstring" begin
    # The docs' `[prepare_generated](@ref)` links resolve to it. In 0.2.77 a helper
    # defined between the docstring and the method took it, and Docs.yml failed.
    # `Base.Docs.hasdoc` needs Julia 1.11; the module's docstring table does not.
    documented(name) = haskey(Base.Docs.meta(ReactiveKernelsPPL),
                              Base.Docs.Binding(ReactiveKernelsPPL, name))
    @test documented(:prepare_generated)
    @test occursin("prepare_generated(bound[, names]; keyed = true, retained = ())",
                   string(Base.Docs.doc(prepare_generated)))
    @test !documented(:_keyed_only)
end

@testset "a keyed eachrow entry in C++ agrees with native Julia" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the keyed rows entry"
    else
        model = KeyedFixtures.ROWS(; n = 3, mu = ROW_MU, F = ROW_F)
        q = prepare_generated(model, (:B,); keyed = true, retained = (:B,))
        eigen = let override = get(ENV, "RK_CPP_EIGEN_INCLUDE", "")
            isempty(override) ? joinpath(Eigen_jll.artifact_dir, "include", "eigen3") : override
        end
        mktempdir() do dir
            file, library = joinpath(dir, "rows.cpp"), joinpath(dir, "rows." * Libdl.dlext)
            write(file, cpp_source(q; name = :rows))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -ffp-contract=off -isystem $eigen $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                d = entry_data(q)
                @test collect(Base.keys(d)) == [:F, :mu, :n]
                row_keys = Int64[11, 12, 13]
                # The record entry: the inputs in `cpp_header(q)` order, each
                # vector a pointer and length, each matrix a pointer, rows and
                # columns; the output matrix a pointer, capacity, rows and columns.
                function call(position, values, rowmap, columns)
                    u, out, F, mu = Float64[], fill(NaN, 6), d.F, d.mu
                    outputs = Ref((pointer(out), Int64(6), Int64(-1), Int64(-1)))
                    entry = Libdl.dlsym(handle, :rows)
                    # The records go to `ccall` as `Ref`s, so it keeps them alive.
                    status = GC.@preserve u out F mu row_keys values rowmap columns begin
                        inputs = Ref((pointer(u), Int64(0), pointer(F), Int64(2), Int64(2),
                            pointer(mu), Int64(2), Int64(d.n), pointer(row_keys), Int64(3),
                            pointer(values), Int64(size(values, 1)), Int64(size(values, 2)),
                            pointer(rowmap), Int64(length(rowmap)), pointer(columns),
                            Int64(length(columns)), Int64(position)))
                        ccall(entry, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), inputs, outputs)
                    end
                    return status, status == 0 ? reshape(out, outputs[][3], outputs[][4]) : nothing
                end
                for (columns, rowmap) in (([1], [2, 0, 1]), ([2], [2, 0, 1]), (Int64[], [1, 2, 3]),
                        ([2, 1], [3, 1, 0])), position in (1, 7, 1_000_003)
                    status, out = call(position, ROW_FITTED, Int64.(rowmap), Int64.(columns))
                    @test status == 0
                    r = RR(ROW_FITTED, [i == 0 ? missing : i for i in rowmap], columns)
                    native = q(Float64[], (; B = row_keys), position; retained = (; B = r)).B
                    @test maximum(abs.(out .- native)) <= 1e-12
                end
                # An index outside its range is the input status.
                @test first(call(1, ROW_FITTED, Int64[2, 0, 4], Int64[1])) == 1
                @test first(call(1, ROW_FITTED, Int64[2, 0, 1], Int64[1, 1])) == 1
                @test first(call(1, ROW_FITTED, Int64[2, 0], Int64[1])) == 1
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "a keyed Student-t eachrow entry in C++ agrees with native Julia" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the keyed rows entry"
    else
        eigen = let override = get(ENV, "RK_CPP_EIGEN_INCLUDE", "")
            isempty(override) ? joinpath(Eigen_jll.artifact_dir, "include", "eigen3") : override
        end
        # `nu` below 2 takes the Gamma draw's branch for shapes below 1.
        for nu in (5.0, 0.7)
            model = KeyedFixtures.STUDENT_ROWS(; n = 3, mu = ROW_MU, F = ROW_F, nu)
            q = prepare_generated(model, (:B,); keyed = true, retained = (:B,))
            d = entry_data(q)
            @test collect(Base.keys(d)) == [:F, :mu, :n, :nu]
            mktempdir() do dir
                file, library = joinpath(dir, "rows.cpp"), joinpath(dir, "rows." * Libdl.dlext)
                write(file, cpp_source(q; name = :rows))
                run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions -ffp-contract=off -isystem $eigen $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    row_keys = Int64[11, 12, 13]
                    function call(position, values, rowmap, columns, weights)
                        u, out, F, mu = Float64[], fill(NaN, 6), d.F, d.mu
                        outputs = Ref((pointer(out), Int64(6), Int64(-1), Int64(-1)))
                        entry = Libdl.dlsym(handle, :rows)
                        status = GC.@preserve u out F mu row_keys values rowmap columns weights begin
                            inputs = Ref((pointer(u), Int64(0), pointer(F), Int64(2), Int64(2),
                                pointer(mu), Int64(2), Int64(d.n), Float64(d.nu), pointer(row_keys),
                                Int64(3), pointer(values), Int64(size(values, 1)),
                                Int64(size(values, 2)), pointer(rowmap), Int64(length(rowmap)),
                                pointer(columns), Int64(length(columns)), pointer(weights),
                                Int64(length(weights)), Int64(position)))
                            ccall(entry, Cint, (Ptr{Cvoid}, Ptr{Cvoid}), inputs, outputs)
                        end
                        return status, status == 0 ? reshape(out, outputs[][3], outputs[][4]) : nothing
                    end
                    weights = [0.5, 2.0, 1.3]
                    for (columns, rowmap) in (([1], [2, 0, 1]), ([2], [2, 0, 1]), (Int64[], [1, 2, 3]),
                            ([2, 1], [3, 1, 0])), position in (1, 7, 1_000_003)
                        status, out = call(position, ROW_FITTED, Int64.(rowmap), Int64.(columns), weights)
                        @test status == 0
                        r = RR(ROW_FITTED, [i == 0 ? missing : i for i in rowmap], columns; weights)
                        native = q(Float64[], (; B = row_keys), position; retained = (; B = r)).B
                        @test maximum(abs.(out .- native)) <= 1e-12
                    end
                    @test first(call(1, ROW_FITTED, Int64[2, 0, 1], Int64[1], [0.5, -1.0, 1.0])) == 1
                    @test first(call(1, ROW_FITTED, Int64[2, 0, 1], Int64[1], [0.5, 1.0])) == 1
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end
