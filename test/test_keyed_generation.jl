using Test, Random, Distributions, ReactiveKernels, ReactiveKernelsPPL, Statistics, Libdl
using Serialization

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

@rkppl effect(location, scale) = begin
    e ~ Normal(location, scale)
    return 2 * e
end

const SCOPED = @rkppl begin
    mu ~ Normal(0, 5)
    y .~ Normal.(mu, 1)
    g ~ effect(mu, 1.5)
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
