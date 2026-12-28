using ReactiveKernels, ReactiveKernelsPPL, Test, Libdl
using ReactiveKernelsCpp
using DifferentiationInterface, Enzyme
import Eigen_jll
using ReactiveKernels: cpp_source, cpp_header

# Dense matrix-vector products in portable C++ default to Eigen; honor
# `RK_CPP_EIGEN_INCLUDE` when set, else use `Eigen_jll`.
const CPP_EIGEN_INCLUDE = let override = get(ENV, "RK_CPP_EIGEN_INCLUDE", "")
    isempty(override) ? joinpath(Eigen_jll.artifact_dir, "include", "eigen3") : override
end

# Portable C++ of built `@rkppl` programs (snag `rkppl-portable-c-480e6ade`,
# decision `0iahc5y`): one source per program serves every data set, the
# entries take the model's own data names, and the data entry computes the
# data-only definitions in the graph.

const CPP_TOY = @rkppl begin
    sigma ~ restricted(Normal(0, 1), 0, Inf)
    rho ~ Uniform(lo, hi)
    k ~ LogNormal(0, 1)
    b[1:K] .~ Normal.(0, 1)
    lnrm = log(sum(cases) / length(cases))
    eta = lnrm .+ rho .* x .+ k .* sum(b)
    traj = exp.(eta)
    y .~ Normal.(eta, sigma)
end

const CPP_SCALAR = @rkppl begin
    sigma ~ restricted(Normal(0, 1), 0, Inf)
    mu ~ Normal(m0, 2)
    y .~ Normal.(mu, sigma)
end

cpp_toy(; n = 5, K = 3) = CPP_TOY(; x = collect(range(0.1, 2.0; length = n)),
    cases = collect(range(3.0, 6.0; length = K)), lo = 0.1, hi = 2.0, K) |
    (; y = collect(range(1.2, 4.4; length = n)))

@testset "cpp_source of a built @rkppl program: boundary and entries" begin
    bound = cpp_toy()
    built = build_kernel(bound)
    header = cpp_header(built, bound; want = :sampler, name = :toy_lp)
    # The model's own data names, sorted, after `unconstrained`; the data-only
    # definition last; no binding-internal port.
    @test occursin("int toy_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        "int64_t rk_K, const double* rk_cases_data, int64_t rk_cases_size, double rk_hi, " *
        "double rk_lo, const double* rk_x_data, int64_t rk_x_size, const double* rk_y_data, " *
        "int64_t rk_y_size, double rk_lnrm, double* rk_result_data);", header)
    @test !occursin("_rkppl_", header)
    data_header = cpp_header(built, bound; want = :data, name = :toy_data)
    @test occursin("int toy_data(int64_t rk_K, const double* rk_cases_data, int64_t rk_cases_size, " *
        "double rk_hi, double rk_lo, const double* rk_x_data, int64_t rk_x_size, " *
        "const double* rk_y_data, int64_t rk_y_size, double* rk_result_data);", data_header)
    # Several outputs are one record, its fields named by the selection.
    record = cpp_header(built, bound; want = (log_density = :sampler, traj = :traj), name = :toy_both)
    @test occursin("log_density", record) && occursin("traj", record)
    # A model that computes nothing from its data has no data entry.
    scalar = CPP_SCALAR(; m0 = 0.5) | (; y = [0.3, -0.1, 0.8])
    @test_throws ContractValidationError cpp_source(build_kernel(scalar), scalar; want = :data)
    @test occursin("double rk_m0", cpp_header(build_kernel(scalar), scalar))
    # One source serves every data set of the program.
    other = cpp_toy(; n = 7, K = 4)
    @test cpp_source(build_kernel(other), other; name = :toy_lp) ==
        cpp_source(built, bound; name = :toy_lp)
end

# A conditioned scalar declaration reads its value through
# `_conditioned_scalar_value`, the number itself: the data entry of a model
# that computes something else from its data translates beside it (before, it
# stopped at `_conditioned_scalar_value` having no C++ translation).
const CPP_SCALAR_OBSERVED = @rkppl begin
    mu ~ Normal(0, 1)
    lnrm = log(sum(cases) / length(cases))
    near ~ Normal(mu + lnrm, 1.0)
end

@testset "cpp_source of a built @rkppl program: a conditioned scalar declaration" begin
    bound = CPP_SCALAR_OBSERVED(; cases = [3.0, 4.0, 5.0]) | (; near = 0.1)
    built = build_kernel(bound)
    @test occursin("int scalar_observed_data(const double* rk_cases_data, int64_t rk_cases_size, " *
        "double rk_near, double* rk_result_data);",
        cpp_header(built, bound; want = :data, name = :scalar_observed_data))
    @test entry_data(bound).lnrm ≈ log(4.0)
    u = [0.3]
    @test prepare(entry_kernel(built, bound))(u, entry_data(bound)) ≈
        prepare_query(built, bound, :sampler)(u) rtol = 1e-13
    # Alone it computes nothing from its data, so it has no data entry.
    alone = @rkppl(begin
        mu ~ Normal(0, 1)
        near ~ Normal(mu, 1.0)
    end)() | (; near = 0.1)
    @test_throws r"computes nothing from its data" cpp_source(build_kernel(alone), alone; want = :data)
end

@testset "cpp_source of a built @rkppl program: a plate over a value computed from data" begin
    # Binding counts the cells of a plate over a data-only value
    # (`_bind_plate_extents!`); the data entry counts them from the value, so
    # the caller passes the data alone. Before, every entry refused the
    # program: "cannot compute `_rkppl_extent_rc` from the data in the graph".
    m = @rkppl begin
        rc = rate .- sum(rate) / length(rate)
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(rc)
            mu[i] = a + 0.5 * rc[i]
        end
        y .~ Normal.(mu, s)
    end
    bound = m(; rate = [1.0, 2.0, 4.5, 3.0]) | (; y = [0.1, -0.2, 0.4, 0.3])
    built = build_kernel(bound)
    data = entry_data(bound)
    @test data.rate == [1.0, 2.0, 4.5, 3.0]
    for u in ([0.0, 0.0], [0.3, -0.4])
        @test prepare(entry_kernel(built, bound))(u, data) ≈
            prepare_query(built, bound, :sampler)(u) rtol = 1e-13
    end
    @test occursin("rk_rate_data", cpp_header(built, bound))
end

@testset "cpp_source of a built @rkppl program: a plate over a value its data shape" begin
    # A value that reads a parameter (`center = a .+ x`) has the shape its
    # data give it: the data entry counts the plate's cells from those data,
    # as binding does (`_value_iterator_length`). Before, every entry refused
    # the program: "cannot compute `_rkppl_extent_center` from the data".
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
    for x in ([0.1, 0.2], [0.1, 0.2, -0.3])
        bound = m(; x, n_weeks = 2) | (; y = collect(range(-0.5, 0.5; length = 2 * length(x))))
        built = build_kernel(bound)
        data = entry_data(built, bound)
        @test data._rkppl_extent_center == length(x)
        n = built.layout.total
        for u in (zeros(n), collect(range(-0.4, 0.5; length = n)))
            @test prepare(entry_kernel(built, bound))(u, data) ≈
                prepare_query(built, bound, :sampler)(u) rtol = 1e-13
        end
    end
    # A value over the levels of a column the data compute (as BRM's
    # grouping levels are): the count reads that column.
    levels_of = @rkppl begin
        sigma ~ Exponential(1.0)
        gl = g .* 10
        b[levels(gl)] .~ Normal.(0, 1)
        center = b .+ 0.5
        @plate for s in eachindex(center)
            e[s] .~ Normal.(zeros(n_weeks), 1.0)
            week[s] = center[s] .+ e[s]
        end
        y .~ Normal.(reduce(vcat, week), sigma)
    end
    bound = levels_of(; g = [1, 2, 1], n_weeks = 2) | (; y = [0.1, 0.2, 0.3, 0.4])
    built = build_kernel(bound)
    data = entry_data(built, bound)
    @test data._rkppl_extent_center == 2
    u = collect(range(-0.4, 0.5; length = built.layout.total))
    @test prepare(entry_kernel(built, bound))(u, data) ≈
        prepare_query(built, bound, :sampler)(u) rtol = 1e-13
    # A value over rows gathered through that column (BRM's `center ~ 1 +
    # (1 | rate | stream)` reads its level positions so): one cell per row,
    # a repeated group included, not one per level.
    rows_of = @rkppl begin
        sigma ~ Exponential(1.0)
        gl = g .* 10
        b[levels(gl)] .~ Normal.(0, 1)
        center = b[gl] .+ 0.5
        @plate for s in eachindex(center)
            e[s] .~ Normal.(zeros(n_weeks), 1.0)
            week[s] = center[s] .+ e[s]
        end
        y .~ Normal.(reduce(vcat, week), sigma)
    end
    for g in ([2, 1], [2, 1, 2])
        bound = rows_of(; g, n_weeks = 2) | (; y = collect(range(-0.5, 0.5; length = 2 * length(g))))
        built = build_kernel(bound)
        data = entry_data(built, bound)
        @test data._rkppl_extent_center == length(g)
        u = collect(range(-0.4, 0.5; length = built.layout.total))
        @test prepare(entry_kernel(built, bound))(u, data) ≈
            prepare_query(built, bound, :sampler)(u) rtol = 1e-13
    end
end

# Per-element array bounds, entries picked by data positions, a data entry
# returning positions, and the binding as `plan` (snag
# `rkppl-cpp-source-b9316b01`, from EpiNow2's model). The tests bind
# `CPP_BOUNDS` with `y` pinned, so it observes nothing: the law on `total`, a
# value the model defines, is the term of the density that `p` reaches, which
# makes `p` a parameter.
const CPP_BOUNDS = @rkppl begin
    p[1:length(lo)] .~ restricted.(Flat.(), lo, hi)
    total = sum(p)
    total ~ Normal(1.0, 2.0)
    y .~ Normal.(sum(p), 1.0)
end

const CPP_GATHERS = @rkppl begin
    b[1:K] .~ Normal.(0, 1)
    picked = b[rows]
    picked .~ Normal.(0.5, 2.0)
    scored = b[1:(on != 0 ? K : 0)]
    scored .~ Normal.(0, 2.0)
    z = exp.(b)
    used = z[1:n]
    used .~ LogNormal.(0, 1)
    y .~ Normal.(sum(b), 1.0)
end

# A simplex: the Dirichlet prior checks its concentration's length and values,
# and the transform maps `length(alpha) - 1` coordinates onto the simplex.
const CPP_SIMPLEX = @rkppl begin
    w ~ Dirichlet(alpha)
    y .~ Normal.(sum(w .* x), 1.0)
end

struct CppSimplexVec
    data::Ptr{Cdouble}
    length::Int64
end
struct CppSimplexDataInputs
    alpha::CppSimplexVec
    x::CppSimplexVec
    y::CppSimplexVec
end
struct CppSimplexOutVec
    data::Ptr{Cdouble}
    capacity::Int64
    length::Int64
end
struct CppSimplexDataOutputs
    valid::Bool
    powers::CppSimplexOutVec
    normalizer::Cdouble
end

struct CppGatherInputs
    K::Int64
    n::Int64
    on::Int64
    rows::Ptr{Int64}
    rows_length::Int64
    y::Ptr{Cdouble}
    y_length::Int64
end
struct CppGatherOutputs
    scored::Ptr{Int64}
    scored_capacity::Int64
    scored_length::Int64
    used::Ptr{Int64}
    used_capacity::Int64
    used_length::Int64
end

@testset "cpp_source of a built @rkppl program: array bounds, data positions, bindings" begin
    lo, hi, y = [0.0, 0.1], [Inf, 2.0], [0.3, 0.5]
    binding = CPP_BOUNDS(; lo, hi, y)
    plan = bind_data(binding)
    built = build_kernel(plan)
    # A binding is the plan `bind_data` lowers it to.
    @test cpp_source(build_kernel(binding), binding; name = :bounds_lp) ==
        cpp_source(built, plan; name = :bounds_lp)
    @test cpp_header(build_kernel(binding), binding; name = :bounds_lp) ==
        cpp_header(built, plan; name = :bounds_lp)
    gathers = CPP_GATHERS(; K = 4, rows = [3, 1, 3], on = 1, n = 2) | (; y)
    gbuilt = build_kernel(gathers)
    alpha, sx = [1.0, 2.0, 3.0, 0.5], [0.5, 1.0, 2.0, -1.0]
    simplex = CPP_SIMPLEX(; alpha, x = sx) | (; y)
    # A simplex of data length 1 is the same program: its transform reads
    # `length(alpha) - 1` coordinates, here none, and gives `[1.0]` (snag
    # `rkppl-cpp-simple-93bbe419`; it was the constant `[1.0]` before).
    single = CPP_SIMPLEX(; alpha = [2.0], x = [0.7]) | (; y)
    @test cpp_source(build_kernel(single), single; name = :simplex_lp) ==
        cpp_source(build_kernel(simplex), simplex; name = :simplex_lp)
    @test prepare_query(build_kernel(single), single, :sampler)(Float64[]) ≈
        sum(@. -(y - 0.7)^2 / 2 - log(2π) / 2) rtol = 1e-13
    # Two positions the binding computes, `1:(on != 0 ? K : 0)` and `1:n`: the
    # data entry returns them as integer vectors in a record, and the other
    # entries take them as integer vectors.
    data_header = cpp_header(gbuilt, gathers; want = :data, name = :gathers_data)
    @test occursin("int gathers_data(const gathers_data_inputs* rk_inputs, " *
        "gathers_data_outputs* rk_outputs);", data_header)
    @test count("  int64_t* data;", data_header) == 2
    @test occursin("const int64_t* rk__rkppl_index_1_data, int64_t rk__rkppl_index_1_size, " *
        "const int64_t* rk__rkppl_index_2_data, int64_t rk__rkppl_index_2_size, double* rk_result_data);",
        cpp_header(gbuilt, gathers; name = :gathers_lp))
    bound = ReactiveKernelsPPL._query_bound(gathers)
    @test bound[:_rkppl_index_1] == 1:4 && bound[:_rkppl_index_2] == 1:2
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        unit = join((cpp_source(built, plan; name = :bounds_lp),
                     cpp_source(gbuilt, gathers; name = :gathers_lp),
                     cpp_source(gbuilt, gathers; want = :data, name = :gathers_data)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "picked.cpp"), joinpath(dir, "picked." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                bounds_lp, gathers_lp, gathers_data =
                    (Libdl.dlsym(handle, s) for s in (:bounds_lp, :gathers_lp, :gathers_data))
                value = Ref(NaN)
                bounds(u, hi) = ccall(bounds_lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                    Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                    u, length(u), hi, length(hi), lo, length(lo), y, length(y), value)
                u = [-0.3, 0.4]
                @test bounds(u, hi) == 0
                @test value[] ≈ prepare_query(built, plan, :sampler)(u) rtol = 1e-13
                # A bound of another size than the array: the dimension error.
                @test_throws DimensionMismatch ReactiveKernelsPPL._array_prior_cells([2.0], (2,))
                value[] = 7.0
                @test bounds(u, [2.0]) == 1
                @test value[] == 7.0
                # The data entry, then the density, for two data sets.
                for (K, rows, on, n) in ((4, [3, 1, 3], 1, 2), (3, [2], 0, 3))
                    b = CPP_GATHERS(; K, rows, on, n) | (; y)
                    scored, used = fill(Int64(-1), 4), fill(Int64(-1), 4)
                    inputs = Ref(CppGatherInputs(K, n, on, pointer(rows), length(rows), pointer(y), length(y)))
                    outputs = Ref(CppGatherOutputs(pointer(scored), 4, -1, pointer(used), 4, -1))
                    @test GC.@preserve rows y scored used ccall(gathers_data, Cint,
                        (Ref{CppGatherInputs}, Ref{CppGatherOutputs}), inputs, outputs) == 0
                    scored = scored[1:outputs[].scored_length]
                    used = used[1:outputs[].used_length]
                    held = ReactiveKernelsPPL._query_bound(b)
                    @test scored == held[:_rkppl_index_1] == collect(1:(on != 0 ? K : 0))
                    @test used == held[:_rkppl_index_2] == collect(1:n)
                    gather(u, rows) = ccall(gathers_lp, Cint, (Ptr{Cdouble}, Int64, Int64, Int64, Int64,
                        Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64,
                        Ref{Cdouble}), u, length(u), K, n, on, rows, length(rows), y, length(y),
                        scored, length(scored), used, length(used), value)
                    u = collect(range(-0.4, 0.5; length = K))
                    @test gather(u, rows) == 0
                    @test value[] ≈ prepare_query(build_kernel(b), b, :sampler)(u) rtol = 1e-13
                    # A position outside `b`: the bounds error.
                    value[] = 7.0
                    @test gather(u, [K + 1]) == 3
                    @test value[] == 7.0
                end
            finally
                Libdl.dlclose(handle)
            end
        end
        # A Dirichlet prior's data-only validity, normalizer (`loggamma`) and
        # powers are prepared once per data set by `want = :data`; `simplex_lp`
        # calls no `loggamma`. Boost.Math's digamma headers (`RK_CPP_BOOST_INCLUDE`)
        # are needed for `simplex_data`.
        sbuilt = build_kernel(simplex)
        source = cpp_source(sbuilt, simplex; name = :simplex_lp)
        data_source = cpp_source(sbuilt, simplex; want = :data, name = :simplex_data)
        @test count(r"loggamma\(rk_context,", source) == 0
        @test count(r"loggamma\(rk_context,", data_source) > 0
        @test keys(entry_data(simplex)) ==
            (:alpha, :x, :y, :_ppl_dirichlet_valid_w, :_ppl_dirichlet_powers_w, :_ppl_dirichlet_normalizer_w)
        @test prepare(entry_kernel(sbuilt, simplex))([0.0, 0.0, 0.0], entry_data(simplex)) ≈
            prepare_query(sbuilt, simplex, :sampler)([0.0, 0.0, 0.0]) rtol = 1e-13
        boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
        flags = isempty(boost) ? String[] : ["-isystem", boost]
        exc_source = cpp_source(sbuilt, simplex; name = :simplex_lp_exc, runtime = :exceptions)
        @test occursin("simplex_lp_exc", exc_source)
        mktempdir() do dir
            probe = joinpath(dir, "boost.cpp")
            write(probe, "#include <boost/math/special_functions/digamma.hpp>\n")
            if !success(pipeline(`$compiler -std=c++17 -fsyntax-only $flags $probe`; stderr = devnull))
                @test_skip "Boost.Math headers are needed to compile a Dirichlet entry"
                return
            end
            exc_file = joinpath(dir, "simplex_exc.cpp")
            write(exc_file, exc_source)
            @test success(pipeline(`$compiler -std=c++17 -fsyntax-only $flags $exc_file`; stderr = devnull))
            file, library = joinpath(dir, "simplex.cpp"), joinpath(dir, "simplex." * Libdl.dlext)
            write(file, join((source, data_source), "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                simplex_lp = Libdl.dlsym(handle, :simplex_lp)
                simplex_data = Libdl.dlsym(handle, :simplex_data)
                value = Ref(NaN)
                function prepare_simplex(a, x_in)
                    powers = fill(NaN, length(a))
                    in_rec = Ref(CppSimplexDataInputs(
                        CppSimplexVec(pointer(a), length(a)),
                        CppSimplexVec(pointer(x_in), length(x_in)),
                        CppSimplexVec(pointer(y), length(y))))
                    out_rec = Ref(CppSimplexDataOutputs(false,
                        CppSimplexOutVec(pointer(powers), length(powers), -1), NaN))
                    status = GC.@preserve a x_in y powers ccall(simplex_data, Cint,
                        (Ref{CppSimplexDataInputs}, Ref{CppSimplexDataOutputs}), in_rec, out_rec)
                    status, out_rec[].valid, powers[1:out_rec[].powers.length], out_rec[].normalizer
                end
                function call(u, a, x_in = sx)
                    st, valid, powers, norm = prepare_simplex(a, x_in)
                    @test st == 0
                    ccall(simplex_lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble},
                        Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                        Bool, Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                        u, length(u), a, length(a), x_in, length(x_in), y, length(y),
                        valid, powers, length(powers), norm, value)
                end
                native = prepare_query(sbuilt, simplex, :sampler)
                # The origin, inside, and far out of the transform.
                for u in ([0.0, 0.0, 0.0], [-0.3, 0.4, 1.2], [30.0, -40.0, 5.0])
                    @test call(u, alpha) == 0
                    @test value[] ≈ native(u) rtol = 1e-13
                end
                # The same entry for a simplex of length 1: no coordinates.
                @test call(Float64[], [2.0], [0.7]) == 0
                @test value[] ≈ prepare_query(build_kernel(single), single, :sampler)(Float64[]) rtol = 1e-13
                # Far out in the tail where `exp(logp)` underflows to 0, `log(exp(logp))`
                # simplifies to `logp`, so both C++ and native stay finite and match.
                @test call([-800.0, 2.0, 0.1], alpha) == 0
                @test isfinite(value[])
                @test value[] ≈ native([-800.0, 2.0, 0.1]) rtol = 1e-13
                # A concentration that is not positive: binding refuses it,
                # `simplex_data` reports `valid == false` with status 0, and
                # `simplex_lp` gives the graph's -Inf.
                negative = [1.0, -2.0, 3.0, 0.5]
                @test_throws ContractValidationError CPP_SIMPLEX(; alpha = negative, x = sx) | (; y)
                st_neg, valid_neg, _, _ = prepare_simplex(negative, sx)
                @test st_neg == 0 && !valid_neg
                @test call([0.1, 0.2, 0.3], negative) == 0
                @test value[] == -Inf
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

@testset "cpp_source of a built @rkppl program: values" begin
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        bound = cpp_toy()
        built = build_kernel(bound)
        scalar = CPP_SCALAR(; m0 = 0.5) | (; y = [0.3, -0.1, 0.8])
        unit = join((cpp_source(built, bound; want = :sampler, name = :toy_lp),
                     cpp_source(built, bound; want = :prior, name = :toy_prior),
                     cpp_source(built, bound; want = :traj, name = :toy_traj),
                     cpp_source(built, bound; want = :data, name = :toy_data),
                     cpp_source(build_kernel(scalar), scalar; name = :scalar_lp)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "toy.cpp"), joinpath(dir, "toy." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp, prior, traj, data =
                    (Libdl.dlsym(handle, s) for s in (:toy_lp, :toy_prior, :toy_traj, :toy_data))
                # The data entry, then the entries, for two data sets of
                # different sizes from the one library.
                for (n, K) in ((5, 3), (7, 4))
                    b = cpp_toy(; n, K)
                    c = b.columns
                    x, y, cases = Vector{Float64}(c[:x]), Vector{Float64}(c[:y]), Vector{Float64}(c[:cases])
                    lnrm = Ref(NaN)
                    @test ccall(data, Cint, (Int64, Ptr{Cdouble}, Int64, Cdouble, Cdouble,
                        Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                        K, cases, length(cases), 2.0, 0.1, x, n, y, n, lnrm) == 0
                    @test lnrm[] == log(sum(cases) / length(cases))
                    bb = build_kernel(b)
                    u = collect(range(-0.3, 0.4; length = 3 + K))
                    entry(f, out) = ccall(f, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64,
                        Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}),
                        u, length(u), K, cases, length(cases), 2.0, 0.1, x, n, y, n, lnrm[], out)
                    value = Ref(NaN)
                    @test entry(lp, value) == 0
                    @test value[] ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
                    @test entry(prior, value) == 0
                    @test value[] ≈ prepare_query(bb, b, :prior)(u) rtol = 1e-13
                    trajectory, count = zeros(n), Ref{Int64}(0)
                    @test ccall(traj, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64,
                        Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble,
                        Ptr{Cdouble}, Int64, Ref{Int64}),
                        u, length(u), K, cases, length(cases), 2.0, 0.1, x, n, y, n, lnrm[],
                        trajectory, n, count) == 0
                    @test count[] == n
                    @test trajectory ≈ prepare_query(bb, b, (:traj,))(u) rtol = 1e-13
                    # A point of another binding's length is the length error.
                    value[] = 7.0
                    @test ccall(lp, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64,
                        Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble,
                        Ref{Cdouble}), u, length(u) - 1, K, cases, length(cases), 2.0, 0.1,
                        x, n, y, n, lnrm[], value) == 2
                    @test value[] == 7.0
                end
                s = build_kernel(scalar)
                value = Ref(NaN)
                @test ccall(Libdl.dlsym(handle, :scalar_lp), Cint, (Ptr{Cdouble}, Int64, Cdouble,
                    Ptr{Cdouble}, Int64, Ref{Cdouble}), [-0.3, 0.4], 2, 0.5, [0.3, -0.1, 0.8], 3,
                    value) == 0
                @test value[] ≈ prepare_query(s, scalar, :sampler)([-0.3, 0.4]) rtol = 1e-13
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# The reference: native evaluation's ordinary Enzyme reverse gradient.
function cpp_native_gradient(built, bound, u)
    sampler = prepare_sampler(built, bound, u; backend = AutoEnzyme(; mode = Enzyme.Reverse))
    g = similar(u)
    value, _ = sampler_value_and_gradient!(sampler, g, u)
    value, g
end

# The entries' boundary for a Julia caller (snag `rkppl-public-cpp-a03c1520`,
# user pick on decision `1yzknqt`): `entry_data` is a binding's data as one
# record under the names `cpp_header` declares, and `entry_kernel` the cut
# `cpp_entry` translates, as a kernel of `(unconstrained, data)`.
const ENTRY_TOY = cpp_toy()
const ENTRY_BUILT = build_kernel(ENTRY_TOY)
const ENTRY_K = entry_kernel(ENTRY_BUILT, ENTRY_TOY)
const ENTRY_VG = ReactiveKernels.ad_value_and_gradient_kernel(
    ENTRY_K, AutoEnzyme(); active = :unconstrained, want = workflow_wants(:sampler))

# A kernel calling the model's entry, whose C++ translates the call.
@kernel entry_caller(u::Vector{Float64}, data) = begin
    twice = 2.0 * ENTRY_K(u, data)
end

# A kernel calling the model's value and gradient, as an online entry does.
@kernel entry_outer(u::Vector{Float64}, data) = begin
    vg = ENTRY_VG(u, data)
    value = vg[1]
    gradient = vg[2]
end

# A program with a value named like the record's default input.
const ENTRY_NAMED_DATA = @rkppl begin
    mu ~ Normal(0, 1)
    data .~ Normal.(mu, 1.0)
end

# The input record `cpp_header` declares for the toy's record entry.
struct EntryVector
    data::Ptr{Cdouble}
    length::Int64
end
struct EntryToyData
    K::Int64
    cases::EntryVector
    hi::Cdouble
    lo::Cdouble
    x::EntryVector
    y::EntryVector
    lnrm::Cdouble
end
struct EntryToyInputs
    unconstrained::EntryVector
    data::EntryToyData
end

@testset "entry_data and entry_kernel: the entries' boundary for Julia" begin
    data = entry_data(ENTRY_TOY)
    # The record's fields are the entries' inputs after `unconstrained`, in the
    # order `cpp_header` declares them (the first testset above).
    @test keys(data) == (:K, :cases, :hi, :lo, :x, :y, :lnrm)
    inputs = entry_data(ENTRY_TOY; derived = false)
    @test keys(inputs) == (:K, :cases, :hi, :lo, :x, :y)
    c = ENTRY_TOY.columns
    @test data.K == 3 && data.lo == 0.1 && data.hi == 2.0
    @test data.cases == c[:cases] && data.x == c[:x] && data.y == c[:y]
    # What binding computed from the data.
    @test data.lnrm == log(sum(c[:cases]) / length(c[:cases]))
    # A binding and the plan `bind_data` lowers it to give one record.
    binding = CPP_BOUNDS(; lo = [0.0, 0.1], hi = [Inf, 2.0], y = [0.3, 0.5])
    @test entry_data(binding) == entry_data(bind_data(binding)) ==
          (; hi = [Inf, 2.0], lo = [0.0, 0.1], y = [0.3, 0.5])
    # What the data entry prepares from a range is what it prepares from the
    # vector of its values, an array too; the range itself stays one.
    slope = @rkppl begin
        a ~ Normal(0, 1)
        y .~ Normal.(a .+ 0.5 .* x, 1.0)
    end
    records = map((1:3, [1, 2, 3], 0.0:0.5:1.0, [0.0, 0.5, 1.0])) do x
        b = slope(; x) | (; y = [0.3, -0.2, 0.9])
        built = build_kernel(b)
        d = entry_data(built, b)
        @test d.x === x
        @test prepare(entry_kernel(built, b))([0.1], d) ≈ prepare_query(built, b, :sampler)([0.1]) rtol = 1e-13
        d
    end
    for (ranged, plain) in ((records[1], records[2]), (records[3], records[4]))
        @test length(plain) == 3 && keys(ranged) == keys(plain)
        @test last(ranged) isa Vector{Float64} && last(ranged) == last(plain)
    end

    k = ENTRY_K
    @test k.have_names == [:unconstrained, :data]
    @test k.want_names == [workflow_wants(:sampler)]
    entry = prepare(k)
    data_entry = prepare(entry_kernel(ENTRY_BUILT, ENTRY_TOY; want = :data))
    traj = prepare(entry_kernel(ENTRY_BUILT, ENTRY_TOY; want = :traj))
    outer = prepare(entry_outer; have = (:u, :data), want = (:value, :gradient))
    # One kernel serves every data set of the program, as one C++ source does.
    for (n, K) in ((5, 3), (7, 4))
        b = cpp_toy(; n, K)
        bb = build_kernel(b)
        d = entry_data(b)
        u = collect(range(-0.3, 0.4; length = 3 + K))
        @test entry(u, d) ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
        @test traj(u, d) ≈ prepare_query(bb, b, (:traj,))(u) rtol = 1e-13
        # The data entry computes what binding computed.
        @test data_entry(entry_data(b; derived = false)) == d.lnrm
        value, gradient = outer(u, d)
        reference, g = cpp_native_gradient(bb, b, u)
        @test value ≈ reference rtol = 1e-13
        @test gradient ≈ g rtol = 1e-12
    end

    # The record entry's C++ value is `cpp_entry`'s.
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entry"
    else
        types = (; unconstrained = Vector{Float64}, data = typeof(data))
        source = cpp_source(k; types, name = :toy_record, runtime = :portable)
        @test occursin("toy_record_inputs", cpp_header(source))
        # One source serves every data set of the program.
        other = cpp_toy(; n = 7, K = 4)
        @test cpp_source(entry_kernel(build_kernel(other), other); types, name = :toy_record,
                         runtime = :portable) == source
        caller = cpp_source(entry_caller; have = (:u, :data), want = :twice,
                            types = (; u = Vector{Float64}, data = typeof(data)),
                            name = :toy_caller, runtime = :portable)
        mktempdir() do dir
            file, library = joinpath(dir, "record.cpp"), joinpath(dir, "record." * Libdl.dlext)
            write(file, join((source, caller), "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                u = collect(range(-0.3, 0.4; length = 6))
                vec(x) = EntryVector(pointer(x), length(x))
                call(f) = begin
                    value = Ref(NaN)
                    status = GC.@preserve u data ccall(Libdl.dlsym(handle, f), Cint,
                        (Ref{EntryToyInputs}, Ref{Cdouble}),
                        EntryToyInputs(vec(u), EntryToyData(data.K, vec(data.cases), data.hi,
                            data.lo, vec(data.x), vec(data.y), data.lnrm)), value)
                    status, value[]
                end
                status, value = call(:toy_record)
                @test status == 0
                @test value ≈ entry(u, data) rtol = 1e-13
                status, value = call(:toy_caller)
                @test status == 0
                @test value ≈ 2 * entry(u, data) rtol = 1e-13
            finally
                Libdl.dlclose(handle)
            end
        end
    end

    # refused: a value named like the record's input would be two ports of one
    # name (decision `1yzknqt`); `record` names the record another way.
    named = ENTRY_NAMED_DATA() | (; data = [0.2, -0.1])
    built = build_kernel(named)
    @test_throws ContractValidationError entry_kernel(built, named)
    renamed = entry_kernel(built, named; record = :inputs)
    @test renamed.have_names == [:unconstrained, :inputs]
    @test prepare(renamed)([0.3], entry_data(named)) ≈
          prepare_query(built, named, :sampler)([0.3]) rtol = 1e-13
    # The entries need a bound plan. Omitting all inputs fails even earlier,
    # when lowering the generated draw of rho without lo and hi.
    unbound = lower_rkppl(CPP_TOY, inputs; conditioned = (:y,))
    @test_throws ContractValidationError entry_data(unbound)
    @test_throws SurfaceLoweringError entry_data(CPP_TOY())
end

# Count likelihoods (todo `1v26o95`, decision `1s9rmz1`): native preparation
# folds each one's data-only normalizer sum, such as the sum of
# `-loggamma(y + 1)`, to one constant, so the entries take the sum as an input
# after what binding computes, and the data entry computes it once per data
# set. A Poisson, a weighted negative binomial, a Binomial plate over a sampled
# probability, and the Binomial-logit GLM (`_ppl_lchoose_`).
const CPP_COUNTS = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    phi ~ LogNormal(0, 1)
    p ~ Uniform(0, 1)
    eta = a .+ b .* x
    y .~ Poisson.(exp.(eta))
    z .~ weighted.(NegativeBinomial2.(exp.(eta), phi), w)
    m .~ Binomial.(n, p)
    k .~ Binomial.(n, logistic.(eta))
end

cpp_counts(; N = 5) = CPP_COUNTS(; x = collect(range(-1.0, 1.0; length = N)),
    w = collect(range(0.5, 1.5; length = N)), n = fill(6, N)) |
    (; y = [mod(3i, 7) for i in 1:N], z = [mod(5i, 9) for i in 1:N],
       m = [mod(i, 7) for i in 1:N], k = [mod(2i, 7) for i in 1:N])

const CPP_COUNT_SUMS = (:_ppl_lnorm_y_resp, :_ppl_lnorm_z_resp, :_ppl_lnorm_m_resp,
                        :_ppl_lchoose_k_resp)

const CPP_POISSON = @rkppl begin
    a ~ Normal(0, 1)
    y .~ Poisson.(exp.(a .+ x))
end

const COUNTS_K = entry_kernel(build_kernel(cpp_counts()), cpp_counts())
const COUNTS_VG = ReactiveKernels.ad_value_and_gradient_kernel(
    COUNTS_K, AutoEnzyme(); active = :unconstrained, want = workflow_wants(:sampler))

@kernel counts_outer(u::Vector{Float64}, data) = begin
    vg = COUNTS_VG(u, data)
    value = vg[1]
    gradient = vg[2]
end

# The data entry's records, as `cpp_header(...; want = :data)` declares them.
struct CountsArray{T}
    data::Ptr{T}
    length::Int64
end
struct CountsDataInputs
    k::CountsArray{Int64}
    m::CountsArray{Int64}
    n::CountsArray{Int64}
    w::CountsArray{Cdouble}
    x::CountsArray{Cdouble}
    y::CountsArray{Int64}
    z::CountsArray{Int64}
end
struct CountsDataOutputs
    lnorm_y::Cdouble
    lnorm_z::Cdouble
    lnorm_m::Cdouble
    lchoose_k::Cdouble
end

cpp_logfactorial(k) = sum(log, 1:k; init = 0.0)
cpp_logchoose(n, k) = cpp_logfactorial(n) - cpp_logfactorial(k) - cpp_logfactorial(n - k)

@testset "count likelihoods: the data entry computes the normalizer sums" begin
    bound = cpp_counts()
    built = build_kernel(bound)
    # Every entry takes the sums after the data, in `cpp_data_split`'s
    # deterministic order, and the data entry returns them.
    header = cpp_header(built, bound; name = :counts_lp)
    @test occursin("const int64_t* rk_z_data, int64_t rk_z_size, double rk__ppl_lnorm_y_resp, " *
        "double rk__ppl_lnorm_z_resp, double rk__ppl_lnorm_m_resp, double rk__ppl_lchoose_k_resp, " *
        "double* rk_result_data);", header)
    @test occursin("typedef struct counts_data_outputs {\n  double rk__ppl_lnorm_y_resp;\n" *
        "  double rk__ppl_lnorm_z_resp;\n  double rk__ppl_lnorm_m_resp;\n" *
        "  double rk__ppl_lchoose_k_resp;\n} counts_data_outputs;",
        cpp_header(built, bound; want = :data, name = :counts_data))
    source = cpp_source(built, bound; name = :counts_lp)
    @test !occursin("_ppl_pwn_", source)
    # No `loggamma` of the data runs per call: a Poisson entry calls none, and
    # its data entry, which computes the sum, does.
    poisson = CPP_POISSON(; x = [0.1, 0.5, -0.2]) | (; y = [1, 4, 0])
    pbuilt = build_kernel(poisson)
    loggammas(s) = count(r"loggamma\(rk_context,", s)
    @test loggammas(cpp_source(pbuilt, poisson; name = :poisson_lp)) == 0
    @test loggammas(cpp_source(pbuilt, poisson; want = :data, name = :poisson_data)) > 0
    # One source serves every data set of the program: it does not grow with
    # the data.
    other = cpp_counts(; N = 8)
    @test cpp_source(build_kernel(other), other; name = :counts_lp) == source

    # The record: the data, then the sums, at the values native preparation
    # folds them to.
    data = entry_data(bound)
    record = (:k, :m, :n, :w, :x, :y, :z, CPP_COUNT_SUMS...)
    @test keys(data) == record
    @test keys(entry_data(bound; derived = false)) == (:k, :m, :n, :w, :x, :y, :z)
    @test entry_data(built, bound) == data
    @test Tuple(data[s] for s in CPP_COUNT_SUMS) ==
        prepare_query(built, bound, CPP_COUNT_SUMS)(zeros(4))
    c = bound.columns
    @test data._ppl_lnorm_y_resp ≈ -sum(cpp_logfactorial, c[:y]) rtol = 1e-13
    @test data._ppl_lnorm_z_resp ≈ -sum(c[:w] .* cpp_logfactorial.(c[:z])) rtol = 1e-13
    @test data._ppl_lnorm_m_resp ≈ sum(cpp_logchoose.(c[:n], c[:m])) rtol = 1e-13
    @test data._ppl_lchoose_k_resp ≈ sum(cpp_logchoose.(c[:n], c[:k])) rtol = 1e-13

    # Values and gradients equal native evaluation's for several data sets,
    # one with empty responses, whose sums are zero.
    entry = prepare(COUNTS_K)
    data_entry = prepare(entry_kernel(built, bound; want = :data))
    outer = prepare(counts_outer; have = (:u, :data), want = (:value, :gradient))
    u = [0.3, -0.2, 0.4, -0.1]
    for N in (5, 8, 0)
        b = cpp_counts(; N)
        bb = build_kernel(b)
        d = entry_data(bb, b)
        # The data entry's sums are preparation's folded ones, to rounding.
        @test collect(data_entry(entry_data(b; derived = false))) ≈
            [d[s] for s in CPP_COUNT_SUMS] rtol = 1e-13
        N == 0 && @test all(iszero, (d[s] for s in CPP_COUNT_SUMS))
        @test entry(u, d) ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
        value, gradient = outer(u, d)
        reference, g = cpp_native_gradient(bb, b, u)
        @test value ≈ reference rtol = 1e-13
        @test gradient ≈ g rtol = 1e-12
    end

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        # The negative binomial's `loggamma` brings Boost.Math's digamma, whose
        # headers `RK_CPP_BOOST_INCLUDE` names when the compiler lacks them.
        boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
        flags = isempty(boost) ? String[] : ["-isystem", boost]
        unit = join((source, cpp_source(built, bound; want = :data, name = :counts_data)), "\n")
        mktempdir() do dir
            probe = joinpath(dir, "boost.cpp")
            write(probe, "#include <boost/math/special_functions/digamma.hpp>\n")
            if !success(pipeline(`$compiler -std=c++17 -fsyntax-only $flags $probe`; stderr = devnull))
                @test_skip "Boost.Math headers are needed to compile a negative binomial entry"
                return
            end
            file, library = joinpath(dir, "counts.cpp"), joinpath(dir, "counts." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $flags $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp, data_fn = Libdl.dlsym(handle, :counts_lp), Libdl.dlsym(handle, :counts_data)
                for N in (5, 8, 0)
                    b = cpp_counts(; N)
                    bb = build_kernel(b)
                    d = entry_data(bb, b)
                    arr(v) = CountsArray(pointer(v), Int64(length(v)))
                    sums = Ref(CountsDataOutputs(NaN, NaN, NaN, NaN))
                    status = GC.@preserve d ccall(data_fn, Cint,
                        (Ref{CountsDataInputs}, Ref{CountsDataOutputs}),
                        CountsDataInputs(arr(d.k), arr(d.m), arr(d.n), arr(d.w), arr(d.x),
                                         arr(d.y), arr(d.z)), sums)
                    @test status == 0
                    lnorm_y, lnorm_z, lnorm_m, lchoose_k = sums[].lnorm_y, sums[].lnorm_z,
                        sums[].lnorm_m, sums[].lchoose_k
                    @test all(isapprox.((lnorm_y, lnorm_z, lnorm_m, lchoose_k),
                        Tuple(d[s] for s in CPP_COUNT_SUMS); rtol = 1e-13, atol = 1e-12))
                    value = Ref(NaN)
                    @test ccall(lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Ptr{Int64},
                        Int64, Ptr{Int64}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                        Ptr{Int64}, Int64, Ptr{Int64}, Int64, Cdouble, Cdouble, Cdouble, Cdouble,
                        Ref{Cdouble}), u, length(u), d.k, N, d.m, N, d.n, N, d.w, N, d.x, N,
                        d.y, N, d.z, N, lnorm_y, lnorm_z, lnorm_m, lchoose_k, value) == 0
                    @test value[] ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# A law whose `observation_logdensity_split` holds splits its observations'
# `lognormalizer` off as the count laws do (`_additive_plate_stmts!`), so the
# entries take that sum too, whatever its value: the owned LogNormal's is zero,
# its `-log(v)` staying in the kernel.
const CPP_LOGNORMAL = @rkppl begin
    a ~ Normal(0, 1)
    s ~ LogNormal(0, 1)
    v .~ LogNormal.(a .+ x, s)
end

cpp_lognormal(; N = 4) = CPP_LOGNORMAL(; x = collect(range(-1.0, 1.0; length = N))) |
    (; v = [exp(0.3i - 0.5) for i in 1:N])
cpp_lognormal_logpdf(m, s, v) = -log(v) - log(s) - log(2pi) / 2 - (log(v) - m)^2 / (2s^2)

@testset "a LogNormal likelihood: the entries take its normalizer sum" begin
    bound = cpp_lognormal()
    built = build_kernel(bound)
    @test occursin("const double* rk_x_data, int64_t rk_x_size, double rk__ppl_lnorm_v_resp, " *
        "double* rk_result_data);", cpp_header(built, bound; name = :lognormal_lp))
    source = cpp_source(built, bound; name = :lognormal_lp)
    @test !occursin("_ppl_pwn_", source)
    data = entry_data(bound)
    @test keys(data) == (:v, :x, :_ppl_lnorm_v_resp)
    @test entry_data(built, bound) == data
    @test data._ppl_lnorm_v_resp ==
        only(prepare_query(built, bound, (:_ppl_lnorm_v_resp,))(zeros(2)))

    entry = prepare(entry_kernel(built, bound))
    data_entry = prepare(entry_kernel(built, bound; want = :data))
    u = [0.2, -0.3]
    posterior(b) = let a = u[1], s = exp(u[2])
        -log(2pi) / 2 - a^2 / 2 + cpp_lognormal_logpdf(0.0, 1.0, s) + u[2] +
            sum(cpp_lognormal_logpdf.(a .+ b.columns[:x], s, b.columns[:v]); init = 0.0)
    end
    for N in (4, 7, 0)
        b = cpp_lognormal(; N)
        bb = build_kernel(b)
        d = entry_data(bb, b)
        @test only(data_entry(entry_data(b; derived = false))) ≈ d._ppl_lnorm_v_resp atol = 1e-13
        @test entry(u, d) ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
        @test entry(u, d) ≈ posterior(b) rtol = 1e-12
    end

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        unit = join((source, cpp_source(built, bound; want = :data, name = :lognormal_data)), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "lognormal.cpp"), joinpath(dir, "lognormal." * Libdl.dlext)
            write(file, unit)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                lp, data_fn = Libdl.dlsym(handle, :lognormal_lp), Libdl.dlsym(handle, :lognormal_data)
                for N in (4, 7, 0)
                    b = cpp_lognormal(; N)
                    d = entry_data(build_kernel(b), b)
                    lnorm, value = Ref(NaN), Ref(NaN)
                    @test ccall(data_fn, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                        Ref{Cdouble}), d.v, N, d.x, N, lnorm) == 0
                    @test lnorm[] ≈ d._ppl_lnorm_v_resp atol = 1e-13
                    @test ccall(lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble},
                        Int64, Cdouble, Ref{Cdouble}), u, length(u), d.v, N, d.x, N, lnorm[],
                        value) == 0
                    @test value[] ≈ posterior(b) rtol = 1e-12
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# The entry of a built program as a `CppEntry`, from which ReactiveKernels
# writes the R and WebAssembly bindings (snag `rkppl-cpp-entry-0fcd19c2`): the
# cut `cpp_source` translates, translated once.
@testset "cpp_entry of a built @rkppl program: entries and bindings" begin
    bound = cpp_toy()
    built = build_kernel(bound)
    lp = cpp_entry(built, bound; name = :toy_lp, gradient = :unconstrained)
    traj = cpp_entry(built, bound; want = :traj, name = :toy_traj)
    data = cpp_entry(built, bound; want = :data, name = :toy_data)
    @test lp isa CppEntry && traj isa CppEntry && data isa CppEntry
    # Its source is `cpp_source`'s, for every kind of entry.
    @test lp.source == cpp_source(built, bound; name = :toy_lp, gradient = :unconstrained)
    @test traj.source == cpp_source(built, bound; want = :traj, name = :toy_traj)
    @test data.source == cpp_source(built, bound; want = :data, name = :toy_data)
    @test cpp_header(lp) == cpp_header(built, bound; name = :toy_lp, gradient = :unconstrained)
    # The inputs are the model's own names, as the header's, and the gradient
    # is with respect to `unconstrained`.
    @test [i.port for i in lp.inputs] == [:unconstrained, :K, :cases, :hi, :lo, :x, :y, :lnrm]
    @test first.(lp.gradient) == [:unconstrained]
    @test lp.want === :sampler && traj.want === :traj
    # A binding is the plan `bind_data` lowers it to.
    binding = CPP_BOUNDS(; lo = [0.0, 0.1], hi = [Inf, 2.0], y = [0.3, 0.5])
    @test cpp_entry(build_kernel(binding), binding; name = :bounds_lp).source ==
        cpp_entry(build_kernel(binding), bind_data(binding); name = :bounds_lp).source ==
        cpp_source(build_kernel(binding), binding; name = :bounds_lp)
    # Several outputs are a record entry, its fields named by the selection.
    both = cpp_entry(built, bound; want = (log_density = :sampler, traj = :traj), name = :toy_both)
    @test both.record.want == [:log_density, :traj]
    # `cpp_source`'s refusals.
    @test_throws r"the data entry \(`want = :data`\) .* has no gradient entry" cpp_entry(built,
        bound; want = :data, gradient = :unconstrained)
    @test_throws r"`gradient` names `x`, a data input" cpp_entry(built, bound; gradient = :x)
    scalar = CPP_SCALAR(; m0 = 0.5) | (; y = [0.3, -0.1, 0.8])
    @test_throws ContractValidationError cpp_entry(build_kernel(scalar), scalar; want = :data)

    # The bindings of one entry from `cpp_entry`'s arguments, and of several.
    @test cpp_r_bindings(built, bound; name = :toy_lp, gradient = :unconstrained) == cpp_r_bindings(lp)
    @test cpp_wasm_bindings(built, bound; want = :traj, name = :toy_traj) == cpp_wasm_bindings(traj)
    rsource = cpp_r_bindings([data, lp, traj])
    @test occursin("SEXP rk_r_toy_lp_gradient(SEXP inputs)", rsource)
    @test occursin("{\"rk_r_toy_lp_gradient\", (DL_FUNC) &rk_r_toy_lp_gradient, 1},",
        cpp_r_registration([data, lp, traj]; package = "rktoy"))
    @test occursin("[\"toy_lp\"]: { inputs: [[\"unconstrained\", \"f64\", true], [\"K\", \"i64\", false], ",
        cpp_wasm_bindings(lp).js)
    # The data entry of positions returns them in a record, whose fields are
    # the inputs of that name of the other entries.
    gathers = CPP_GATHERS(; K = 4, rows = [3, 1, 3], on = 1, n = 2) | (; y = [0.3, 0.5])
    gbuilt = build_kernel(gathers)
    gdata = cpp_entry(gbuilt, gathers; want = :data, name = :gathers_data)
    glp = cpp_entry(gbuilt, gathers; name = :gathers_lp)
    @test gdata.record.want == [:_rkppl_index_1, :_rkppl_index_2]
    @test [i.port for i in glp.inputs][end-1:end] == gdata.record.want
    @test occursin("SEXP rk_r_gathers_data(SEXP inputs)", cpp_r_bindings(gdata))

    R = Sys.which("R")
    if R === nothing
        @test_skip "R bindings need R"
    else
        # An R package of the program's value entries: the data entry, then
        # the density and the trajectory with what it returned, for two data
        # sets of different sizes; and the record of positions passed back.
        entries = [data, cpp_entry(built, bound; name = :toy_lp), traj, gdata, glp]
        rlit(v::AbstractVector) = "c(" * join(repr.(v), ", ") * ")"
        rlit(v::Integer) = string(v, "L")
        rlit(v::Real) = repr(Float64(v))
        rlist(nt) = "list(" * join(("$k = $(rlit(v))" for (k, v) in pairs(nt)), ", ") * ")"
        sets = [(; n = 5, K = 3), (; n = 7, K = 4)]
        script = IOBuffer()
        print(script, raw"""
            args <- commandArgs(trailingOnly = TRUE)
            ns <- asNamespace(args[1])
            call <- function(f, inputs) .Call(get(f, envir = ns), inputs)
            out <- function(key, x) cat(key, "|", paste(sprintf("%a", as.numeric(x)), collapse = ","), "\n", sep = "")
            fails <- function(key, expr) cat(key, "|", tryCatch({ force(expr); "NO ERROR" },
              error = function(e) conditionMessage(e)), "\n", sep = "")
            """)
        points = Dict{Int,Vector{Float64}}()
        for (i, (; n, K)) in enumerate(sets)
            c = cpp_toy(; n, K).columns
            u = points[i] = collect(range(-0.3, 0.4; length = 3 + K))
            d = (; K, cases = Vector{Float64}(c[:cases]), hi = 2.0, lo = 0.1,
                x = Vector{Float64}(c[:x]), y = Vector{Float64}(c[:y]))
            println(script, "d <- ", rlist(d))
            println(script, "lnrm <- call(\"rk_r_toy_data\", d)")
            println(script, "out(\"lnrm_$i\", lnrm)")
            println(script, "inputs <- c(list(unconstrained = $(rlit(u))), d, list(lnrm = lnrm))")
            println(script, "out(\"lp_$i\", call(\"rk_r_toy_lp\", inputs))")
            println(script, "out(\"traj_$i\", call(\"rk_r_toy_traj\", inputs))")
            println(script, "inputs\$unconstrained <- inputs\$unconstrained[-1]")
            println(script, "fails(\"lp_length_$i\", call(\"rk_r_toy_lp\", inputs))")
        end
        g = (; K = 4, n = 2, on = 1, rows = [3, 1, 3], y = [0.3, 0.5])
        ug = [-0.4, 0.1, 0.25, 0.5]
        println(script, "g <- ", rlist(g))
        println(script, "positions <- call(\"rk_r_gathers_data\", g)")
        println(script, "cat(\"positions|\", paste(names(positions), collapse = \",\"), \"\\n\", sep = \"\")")
        println(script, "out(\"index_1\", positions[[1]])")
        println(script, "out(\"index_2\", positions[[2]])")
        println(script, "out(\"gathers_lp\", call(\"rk_r_gathers_lp\", c(list(unconstrained = $(rlit(ug))), g, positions)))")
        hexes(s) = [parse(Float64, h) for h in split(s, ",")]
        mktempdir() do dir
            package, library = joinpath(dir, "rkpplbind"), joinpath(dir, "library")
            mkpath(joinpath(package, "src")); mkpath(library)
            write(joinpath(package, "DESCRIPTION"), "Package: rkpplbind\nVersion: 0.0.1\nTitle: Test\n" *
                "Description: Test.\nLicense: MIT\nAuthor: RK\nMaintainer: RK <rk@example.invalid>\n")
            write(joinpath(package, "NAMESPACE"), "useDynLib(rkpplbind, .registration = TRUE)\n")
            write(joinpath(package, "src", "Makevars"), "CXX_STD = CXX17\nPKG_CXXFLAGS = -fno-exceptions\n")
            write(joinpath(package, "src", "entries.cpp"), join(getfield.(entries, :source), "\n"))
            write(joinpath(package, "src", "bindings.c"), cpp_r_bindings(entries))
            write(joinpath(package, "src", "registration.c"), cpp_r_registration(entries; package = "rkpplbind"))
            install_log = joinpath(dir, "install.log")
            success(pipeline(Cmd(`$R CMD INSTALL --library=$library $package`; dir); stdout = install_log,
                stderr = install_log)) || error("R CMD INSTALL failed:\n" * read(install_log, String))
            file = joinpath(dir, "check.R")
            write(file, String(take!(script)))
            libraries = split(read(`Rscript --vanilla -e "cat(.libPaths(), sep='\n')"`, String), '\n'; keepempty = false)
            text = withenv("R_LIBS_USER" => join([library; libraries], ':')) do
                read(`Rscript --vanilla $file rkpplbind`, String)
            end
            t = Dict(first(p) => last(p) for p in (split(l, "|"; limit = 2) for l in split(chomp(text), "\n")))
            for (i, (; n, K)) in enumerate(sets)
                b = cpp_toy(; n, K)
                bb, u, c = build_kernel(b), points[i], b.columns
                @test only(hexes(t["lnrm_$i"])) == log(sum(c[:cases]) / length(c[:cases]))
                @test only(hexes(t["lp_$i"])) ≈ prepare_query(bb, b, :sampler)(u) rtol = 1e-13
                @test hexes(t["traj_$i"]) ≈ prepare_query(bb, b, (:traj,))(u) rtol = 1e-13
                @test t["lp_length_$i"] == "RK entry 'toy_lp' failed with status 2 (length)"
            end
            @test t["positions"] == "_rkppl_index_1,_rkppl_index_2"
            @test hexes(t["index_1"]) == 1:4 && hexes(t["index_2"]) == 1:2
            @test only(hexes(t["gathers_lp"])) ≈ prepare_query(gbuilt, gathers, :sampler)(ug) rtol = 1e-13
        end
    end
end

# A law chosen by a condition: the ternary of `test_law_branches.jl`. The
# data entry computes the condition, so the gradient entry differentiates the
# selected branch with the condition constant.
const CPP_LAW = @rkppl begin
    x ~ fam == 1 ? LogNormal(a, b) : restricted(Normal(a, b), 0, Inf)
    y .~ Normal.(x, 1.0)
end
const CPP_LAW_Y = [1.2, 0.7, 1.9]

# The scalar scale reaches Normal as a log scale. Its reciprocal can
# overflow even when the target and its derivative are finite.
const CPP_POS_SCALE = @rkppl begin
    a ~ Normal(0.0, 1.0)
    s = exp.(a)
    y .~ Normal.(0, s)
end
const CPP_NEG_SCALE = @rkppl begin
    a ~ Normal(0.0, 1.0)
    s = exp.((-).(a))
    y .~ Normal.(0, s)
end

# `gradient = :unconstrained` adds the value-and-gradient entry, which static
# Enzyme differentiates (ReactiveKernels `docs/src/cpp-gradient.md`).
@testset "cpp_source of a built @rkppl program: gradient entry" begin
    bound = cpp_toy()
    built = build_kernel(bound)
    source = cpp_source(built, bound; name = :toy_lp, gradient = :unconstrained)
    header = cpp_header(source)
    # The value entry, and beside it the gradient entry: the same inputs, the
    # value, then the derivative with respect to `unconstrained`.
    @test occursin("int toy_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        "int64_t rk_K, const double* rk_cases_data, int64_t rk_cases_size, double rk_hi, " *
        "double rk_lo, const double* rk_x_data, int64_t rk_x_size, const double* rk_y_data, " *
        "int64_t rk_y_size, double rk_lnrm, double* rk_result_data);", header)
    @test occursin("int toy_lp_gradient(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        "int64_t rk_K, const double* rk_cases_data, int64_t rk_cases_size, double rk_hi, " *
        "double rk_lo, const double* rk_x_data, int64_t rk_x_size, const double* rk_y_data, " *
        "int64_t rk_y_size, double rk_lnrm, double* rk_result_data, " *
        "double* rk_unconstrained_gradient);", header)
    @test !occursin("_rkppl_", header)
    # The packed point is active and every other input constant.
    @test occursin("enzyme_dup, rk_unconstrained_data, rk_unconstrained_gradient, " *
        "enzyme_const, rk_unconstrained_size, enzyme_const, &rk_K_input", source)
    # One source serves every data set of the program.
    other = cpp_toy(; n = 7, K = 4)
    @test cpp_source(build_kernel(other), other; name = :toy_lp, gradient = :unconstrained) == source

    # The derivative is with respect to the packed parameters, so a data
    # input, a value the data entry computes, and the data entry are refused.
    @test_throws ContractValidationError cpp_source(built, bound; gradient = :x)
    @test_throws r"`gradient` names `x`, a data input" cpp_source(built, bound; gradient = :x)
    @test_throws r"`gradient` names `lnrm`, a data input" cpp_source(built, bound;
        gradient = (:unconstrained, :lnrm))
    @test_throws ContractValidationError cpp_source(built, bound; want = :data,
        gradient = :unconstrained)
    @test_throws r"the data entry \(`want = :data`\) .* has no gradient entry" cpp_source(built,
        bound; want = :data, gradient = :unconstrained)
    # ReactiveKernels' own refusals pass through: a name no input carries (a
    # parameter), a name twice, the exception runtime, a vector WANT and
    # several WANTs.
    @test_throws r"`gradient` port `sigma` is not a HAVE input" cpp_source(built, bound;
        gradient = :sigma)
    @test_throws ArgumentError cpp_source(built, bound; gradient = (:unconstrained, :unconstrained))
    @test_throws r"needs `runtime = :portable`" cpp_source(built, bound; runtime = :exceptions,
        gradient = :unconstrained)
    @test_throws CppEmissionError cpp_source(built, bound; want = :traj, gradient = :unconstrained)
    @test_throws CppEmissionError cpp_source(built, bound; want = (:sampler, :prior),
        gradient = :unconstrained)

    scales = ((CPP_POS_SCALE, 1, :pos_scale), (CPP_NEG_SCALE, -1, :neg_scale))
    obs = [-0.3, 0.2, 1.1]
    scale_sources = map(scales) do (model, _, name)
        function emit(y)
            b = model | (; y)
            cpp_source(build_kernel(b), b; want = :sampler, name, gradient = :unconstrained)
        end
        src = emit(obs)
        @test emit(repeat(obs, 17)) == src
        @test emit(Float64[]) == src
        # Check both signatures before calling either entry through a pointer.
        args = "const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
            "const double* rk_y_data, int64_t rk_y_size, double* rk_result_data"
        h = cpp_header(src)
        occursin("int $name($args);", h) &&
            occursin("int $(name)_gradient($args, double* rk_unconstrained_gradient);", h) ||
            error("Unexpected Normal sampler signatures for $name:\n$h")
        src
    end

    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        law = CPP_LAW(; fam = 1, a = 0.5, b = 0.8) | (; y = CPP_LAW_Y)
        law_built = build_kernel(law)
        unit = join((source, cpp_source(built, bound; want = :data, name = :toy_data),
                     cpp_source(law_built, law; name = :law_lp, gradient = :unconstrained),
                     cpp_source(law_built, law; want = :data, name = :law_data), scale_sources...), "\n")
        mktempdir() do dir
            # The toy allocates `eta` and has a parameter with two finite
            # bounds, so it needs libEnzyme 105f4496 or later (RK
            # `docs/src/cpp-gradient.md`).
            handle = Libdl.dlopen(cpp_library(unit; dir))
            try
                lp, lp_gradient, data =
                    (Libdl.dlsym(handle, s) for s in (:toy_lp, :toy_lp_gradient, :toy_data))
                # Two data sets of different sizes from the one library.
                for (n, K) in ((5, 3), (7, 4))
                    b = cpp_toy(; n, K)
                    c = b.columns
                    x, y, cases = Vector{Float64}(c[:x]), Vector{Float64}(c[:y]), Vector{Float64}(c[:cases])
                    lnrm = Ref(NaN)
                    @test ccall(data, Cint, (Int64, Ptr{Cdouble}, Int64, Cdouble, Cdouble,
                        Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                        K, cases, length(cases), 2.0, 0.1, x, n, y, n, lnrm) == 0
                    toy_value(u, value) = ccall(lp, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble},
                        Int64, Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Cdouble,
                        Ref{Cdouble}), u, length(u), K, cases, length(cases), 2.0, 0.1, x, n, y, n,
                        lnrm[], value)
                    toy_gradient(u, value, du) = ccall(lp_gradient, Cint, (Ptr{Cdouble}, Int64, Int64,
                        Ptr{Cdouble}, Int64, Cdouble, Cdouble, Ptr{Cdouble}, Int64, Ptr{Cdouble},
                        Int64, Cdouble, Ref{Cdouble}, Ptr{Cdouble}), u, length(u), K, cases,
                        length(cases), 2.0, 0.1, x, n, y, n, lnrm[], value, du)
                    bb = build_kernel(b)
                    for u in (collect(range(-0.3, 0.4; length = 3 + K)),
                              collect(range(0.6, -0.5; length = 3 + K)))
                        value, du, primal = Ref(NaN), fill(NaN, length(u)), Ref(NaN)
                        @test toy_gradient(u, value, du) == 0
                        @test toy_value(u, primal) == 0
                        # The gradient entry's value is the value entry's.
                        @test value[] === primal[]
                        native_value, native_du = cpp_native_gradient(bb, b, u)
                        @test value[] ≈ native_value rtol = 1e-13
                        @test du ≈ native_du rtol = 1e-12
                    end
                    # A point of another binding's length is the length error:
                    # the value is kept and the derivatives are zero.
                    u = collect(range(-0.3, 0.4; length = 2 + K))
                    value, du = Ref(7.0), fill(7.0, length(u))
                    @test toy_gradient(u, value, du) == 2
                    @test value[] == 7.0
                    @test du == zeros(length(u))
                end

                # Use one compiled pair per spelling across all sizes. A tiny
                # residual keeps the standardized residual finite on both
                # sides of the reciprocal overflow boundary. At 1500 the
                # law uses sign and log(abs(delta)) for nonzero residuals.
                cutoff = Base.log(floatmax(Float64))
                for (model, direction, name) in scales
                    primal_lp = Libdl.dlsym(handle, name)
                    grad_lp = Libdl.dlsym(handle, Symbol(name, :_gradient))
                    for (y, ts) in ((obs, (0.25, 800.0, -800.0, 1500.0)), ([0.0], (-800.0,)),
                                    ([1e-310], (-prevfloat(cutoff), -cutoff, -nextfloat(cutoff), -720.0)),
                                    ([-1e-310], (-720.0,)),
                                    (Float64[], (-800.0,)))
                        b = model | (; y)
                        bb = build_kernel(b)
                        for t in ts
                            u = [direction * t]
                            result, value, du = Ref(NaN), Ref(NaN), [NaN]
                            @test ccall(primal_lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                                Ref{Cdouble}), u, length(u), y, length(y), result) == 0
                            @test ccall(grad_lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                                Ref{Cdouble}, Ptr{Cdouble}), u, length(u), y, length(y), value, du) == 0
                            expected, g = cpp_native_gradient(bb, b, u)
                            if y === obs && t == -800.0
                                @test expected == -Inf && only(g) == direction * Inf
                            else
                                @test isfinite(expected) && isfinite(only(g))
                            end
                            @test result[] ≈ expected rtol = 1e-13
                            @test value[] ≈ expected rtol = 1e-13
                            @test only(du) ≈ only(g) rtol = 1e-12 atol = 1e-12
                        end
                    end
                end

                law_lp_gradient, law_data = (Libdl.dlsym(handle, s) for s in (:law_lp_gradient, :law_data))
                law_gradient(u, condition, fam, value, du) = ccall(law_lp_gradient, Cint, (Ptr{Cdouble},
                    Int64, Cdouble, Cdouble, Int64, Ptr{Cdouble}, Int64, Bool, Ref{Cdouble},
                    Ptr{Cdouble}), u, length(u), 0.5, 0.8, fam, CPP_LAW_Y, length(CPP_LAW_Y),
                    condition, value, du)
                # One library differentiates either law: the data entry
                # computes the condition from `fam`.
                for fam in (0, 1)
                    b = CPP_LAW(; fam, a = 0.5, b = 0.8) | (; y = CPP_LAW_Y)
                    bb = build_kernel(b)
                    condition = Ref(false)
                    @test ccall(law_data, Cint, (Cdouble, Cdouble, Int64, Ptr{Cdouble}, Int64, Ref{Bool}),
                        0.5, 0.8, fam, CPP_LAW_Y, length(CPP_LAW_Y), condition) == 0
                    for u in ([-0.4], [0.3])
                        value, du = Ref(NaN), [NaN]
                        @test law_gradient(u, condition[], fam, value, du) == 0
                        native_value, native_du = cpp_native_gradient(bb, b, u)
                        @test value[] ≈ native_value rtol = 1e-13
                        @test du ≈ native_du rtol = 1e-12
                        # The selected law's derivative in closed form, as
                        # `test_law_branches.jl` states it.
                        x = exp(u[1])
                        prior = fam == 1 ? -1 - (u[1] - 0.5) / 0.8^2 : -(x - 0.5) / 0.8^2 * x
                        @test du[1] ≈ prior + 1 + sum((CPP_LAW_Y .- x) .* x) rtol = 1e-12
                    end
                    value, du = Ref(7.0), [7.0, 7.0]
                    @test law_gradient([0.1, 0.2], condition[], fam, value, du) == 2
                    @test value[] == 7.0 && du == [0.0, 0.0]
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# A data-only matrix that a parameter vector multiplies, as a basis times its
# coefficients: binding computes the basis (it is a kernel's array operand),
# so the entries take their inputs as a record, and so does the gradient entry
# (ReactiveKernels 0.1.564; snag `cpp-source-gradi-ca37cee2`).
@kernel cpp_rec_cos_basis(t::Vector{Float64}, m::Int64) = begin
    table = begin
        out = zeros(length(t), m)
        for j in 1:m
            for i in 1:length(t)
                out[i, j] = cos(t[i] * j)
            end
        end
        out
    end
end
@kernel cpp_rec_basis_noise(basis::Matrix{Float64}, b::AbstractVector{Float64}) = begin
    noise = basis * b
end
const CPP_REC_BASIS = @rkppl begin
    sigma ~ restricted(Normal(0, 1), 0, Inf)
    b[1:K] .~ Normal.(0, 1)
    basis = cpp_rec_cos_basis(t, K)
    eta = cpp_rec_basis_noise(basis, b)
    y .~ Normal.(eta, sigma)
end
cpp_rec_basis(; n = 4, K = 3) = CPP_REC_BASIS(; t = collect(range(0.1, 1.5; length = n)), K) |
    (; y = collect(range(1.0, -0.5; length = n)))

# The C layout of `rec_lp_inputs` (its header).
struct CppRecVector
    data::Ptr{Float64}
    length::Int64
end
struct CppRecMatrix
    data::Ptr{Float64}
    rows::Int64
    cols::Int64
end
struct CppRecInputs
    unconstrained::CppRecVector
    K::Int64
    t::CppRecVector
    y::CppRecVector
    basis::CppRecMatrix
end

@testset "cpp_source of a built @rkppl program: record gradient entry" begin
    bound = cpp_rec_basis()
    built = build_kernel(bound)
    source = cpp_source(built, bound; name = :rec_lp, gradient = :unconstrained)
    header = cpp_header(source)
    # Each entry also takes a caller's workspace (ReactiveKernels 0.1.579).
    @test occursin("int rec_lp(const rec_lp_inputs* rk_inputs, rec_lp_outputs* rk_outputs);\n" *
        "int rec_lp_ws(rk_cpp_workspace* rk_workspace, const rec_lp_inputs* rk_inputs, rec_lp_outputs* rk_outputs);\n" *
        "rk_cpp_workspace* rec_lp_workspace_new(void);\nvoid rec_lp_workspace_free(rk_cpp_workspace* rk_workspace);\n" *
        "int rec_lp_gradient(const rec_lp_inputs* rk_inputs, double* rk_result_data, " *
        "double* rk_unconstrained_gradient);\n" *
        "int rec_lp_gradient_ws(rk_cpp_workspace* rk_workspace, const rec_lp_inputs* rk_inputs, double* rk_result_data, " *
        "double* rk_unconstrained_gradient);", header)
    @test occursin("  rec_lp_inputs_rk_basis rk_basis;\n} rec_lp_inputs;", header)
    # The packed point is active; the basis and the other data are constant.
    @test occursin("enzyme_dup, rk_inputs->rk_unconstrained.data, rk_unconstrained_gradient, " *
        "enzyme_const, rk_inputs->rk_unconstrained.length, ", source)
    @test occursin("enzyme_const, rk_inputs->rk_basis.data, enzyme_const, rk_inputs->rk_basis.rows, " *
        "enzyme_const, rk_inputs->rk_basis.cols, ", source)
    @test sprint(show, cpp_entry(built, bound; name = :rec_lp, gradient = :unconstrained)) ==
        "CppEntry(:rec_lp, record ABI, gradient = (unconstrained))"
    other = cpp_rec_basis(; n = 6, K = 2)
    @test cpp_source(build_kernel(other), other; name = :rec_lp, gradient = :unconstrained) == source
    @test_throws r"`gradient` names `basis`, a data input" cpp_source(built, bound; gradient = :basis)

    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            handle = Libdl.dlopen(cpp_library(source; dir, flags = ["-isystem", CPP_EIGEN_INCLUDE]))
            try
                lp, lp_gradient = Libdl.dlsym(handle, :rec_lp), Libdl.dlsym(handle, :rec_lp_gradient)
                record(u, t, y, basis, K) = CppRecInputs(CppRecVector(pointer(u), length(u)), K,
                    CppRecVector(pointer(t), length(t)), CppRecVector(pointer(y), length(y)),
                    CppRecMatrix(pointer(basis), size(basis)...))
                rec_value(u, t, y, basis, K, value) = GC.@preserve u t y basis value ccall(lp, Cint,
                    (Ref{CppRecInputs}, Ptr{Cdouble}), record(u, t, y, basis, K), value)
                rec_gradient(u, t, y, basis, K, value, du) = GC.@preserve u t y basis value du ccall(lp_gradient,
                    Cint, (Ref{CppRecInputs}, Ptr{Cdouble}, Ptr{Cdouble}), record(u, t, y, basis, K), value, du)
                # Two data sets of different sizes from the one library.
                for (n, K) in ((4, 3), (6, 2))
                    b = cpp_rec_basis(; n, K)
                    bb, c = build_kernel(b), b.columns
                    t, y = Vector{Float64}(c[:t]), Vector{Float64}(c[:y])
                    # What binding computed, as the data entry returns it.
                    basis = Matrix{Float64}(c[:basis])
                    @test basis == [cos(t[i] * j) for i in 1:n, j in 1:K]
                    for u in (collect(range(-0.3, 0.4; length = 1 + K)),
                              collect(range(0.6, -0.5; length = 1 + K)))
                        value, du, primal = [NaN], fill(NaN, length(u)), [NaN]
                        @test rec_gradient(u, t, y, basis, K, value, du) == 0
                        @test rec_value(u, t, y, basis, K, primal) == 0
                        @test value[1] === primal[1]
                        native_value, native_du = cpp_native_gradient(bb, b, u)
                        @test value[1] ≈ native_value rtol = 1e-13
                        @test du ≈ native_du rtol = 1e-12
                    end
                    # A point of another binding's length is the length error:
                    # the value is kept and the derivatives are zero.
                    u = collect(range(-0.3, 0.4; length = K))
                    value, du = [7.0], fill(7.0, K)
                    @test rec_gradient(u, t, y, basis, K, value, du) == 2
                    @test value == [7.0] && du == zeros(K)
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# An ordered vector, `c ~ Ordered(d, n)`, is Stan's ordered transform, step for
# step as native execution: `c[1] = u[1]`, `c[i] = c[i - 1] + exp(u[i])`, with
# the log Jacobian `sum(u[2:end])`. Its length is data that the entry reads
# when it runs, so one source serves every `n`, 0 and 1 included.
const CPP_ORDERED = @rkppl begin
    c ~ Ordered(Normal(0, 2), n)
    y .~ Normal.(sum(c) + 0.5, 1.0)
end
const CPP_ORDERED_Y = [0.1, 0.2, -0.3]
cpp_ordered(n) = CPP_ORDERED(; n) | (; y = CPP_ORDERED_Y)

# The density in closed form: the element priors, the Jacobian and the
# likelihood of the ordered vector `u` maps to.
function cpp_ordered_density(u)
    normal(x, m, s) = -log(sqrt(2pi)) - log(s) - ((x - m) / s)^2 / 2
    c = isempty(u) ? Float64[] : cumsum([u[1]; exp.(u[2:end])])
    sum(normal.(c, 0, 2); init = 0.0) + sum(u[2:end]; init = 0.0) +
        sum(normal.(CPP_ORDERED_Y, sum(c; init = 0.0) + 0.5, 1); init = 0.0)
end

@testset "cpp_source of a built @rkppl program: ordered vectors" begin
    ns = (0, 1, 2, 5)
    sources = [cpp_source(build_kernel(cpp_ordered(n)), cpp_ordered(n); name = :ordered_lp,
        gradient = :unconstrained) for n in ns]
    @test allequal(sources)
    @test allequal(cpp_source(build_kernel(cpp_ordered(n)), cpp_ordered(n); name = :ordered_lp)
        for n in ns)
    @test occursin("int ordered_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        "int64_t rk_n, const double* rk_y_data, int64_t rk_y_size, double* rk_result_data);",
        cpp_header(first(sources)))
    # The origin, inside, and far out of the transform, at each length.
    points(n) = (zeros(n), [-0.7 + 0.5 * (i - 1) for i in 1:n], [3.0 * (-1)^i for i in 1:n])
    y = CPP_ORDERED_Y
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        source = cpp_source(build_kernel(cpp_ordered(0)), cpp_ordered(0); name = :ordered_lp)
        exc_source = cpp_source(build_kernel(cpp_ordered(0)), cpp_ordered(0); name = :ordered_lp_exc,
            runtime = :exceptions)
        @test occursin("ordered_lp_exc", exc_source)
        mktempdir() do dir
            exc_file = joinpath(dir, "ordered_exc.cpp")
            write(exc_file, exc_source)
            @test success(pipeline(`$compiler -std=c++17 -fsyntax-only $exc_file`; stderr = devnull))
            file, library = joinpath(dir, "ordered.cpp"), joinpath(dir, "ordered." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                ordered_lp, value = Libdl.dlsym(handle, :ordered_lp), Ref(NaN)
                call(u, n) = ccall(ordered_lp, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble},
                    Int64, Ref{Cdouble}), u, length(u), n, y, length(y), value)
                for n in ns
                    b = cpp_ordered(n)
                    native = prepare_query(build_kernel(b), b, :sampler)
                    for u in points(n)
                        @test call(u, n) == 0
                        @test value[] ≈ native(u) rtol = 1e-13
                        @test value[] ≈ cpp_ordered_density(u) rtol = 1e-13
                    end
                    # A point of another length: the length error.
                    value[] = 7.0
                    @test call(zeros(n + 1), n) == 2
                    @test value[] == 7.0
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end

    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        mktempdir() do dir
            handle = Libdl.dlopen(cpp_library(first(sources); dir))
            try
                lp_gradient = Libdl.dlsym(handle, :ordered_lp_gradient)
                gradient(u, n, value, du) = ccall(lp_gradient, Cint, (Ptr{Cdouble}, Int64, Int64,
                    Ptr{Cdouble}, Int64, Ref{Cdouble}, Ptr{Cdouble}), u, length(u), n, y, length(y),
                    value, du)
                for n in ns
                    b = cpp_ordered(n)
                    bb = build_kernel(b)
                    for u in points(n)
                        value, du = Ref(NaN), fill(NaN, n)
                        @test gradient(u, n, value, du) == 0
                        native_value, native_du = cpp_native_gradient(bb, b, u)
                        @test value[] ≈ native_value rtol = 1e-13
                        @test du ≈ native_du rtol = 1e-12
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# Scalar priors of one family, `a ~ Normal(0, 1)` beside `b ~ Normal(0, 1)` or
# `b ~ Normal(0, 2)`, share one prior whose settings are typed vector literals,
# `Float64[0.0, 0.0]`; `cpp_source` translates them from ReactiveKernels
# 0.1.573 and refused them before.
const CPP_SAME_FAMILY_X = [0.5, -1.0, 1.5, 0.0, -0.5]
const CPP_SAME_FAMILY_Y = [0.9, -1.2, 2.1, 0.3, -0.4]
const CPP_SAME_FAMILY = (
    (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        y .~ Normal.(a .+ b .* x, 1.0)
    end) => 1.0,
    (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 2)
        y .~ Normal.(a .+ b .* x, 1.0)
    end) => 2.0)
cpp_same_family(model) = model() | (; x = CPP_SAME_FAMILY_X, y = CPP_SAME_FAMILY_Y)
function cpp_same_family_density(u, sd)
    normal(x, m, s) = -log(sqrt(2pi)) - log(s) - ((x - m) / s)^2 / 2
    a, b = u
    normal(a, 0, 1) + normal(b, 0, sd) + sum(normal.(CPP_SAME_FAMILY_Y, a .+ b .* CPP_SAME_FAMILY_X, 1))
end

@testset "cpp_source of a built @rkppl program: scalar priors of one family" begin
    points = ([0.0, 0.0], [0.3, -0.7], [-2.0, 1.5])
    x, y = CPP_SAME_FAMILY_X, CPP_SAME_FAMILY_Y
    sources = [cpp_source(build_kernel(cpp_same_family(m)), cpp_same_family(m); name = :same_lp)
        for (m, _) in CPP_SAME_FAMILY]
    gradient_sources = [cpp_source(build_kernel(cpp_same_family(m)), cpp_same_family(m); name = :same_lp,
        gradient = :unconstrained) for (m, _) in CPP_SAME_FAMILY]
    for source in [sources; gradient_sources]
        @test occursin("int same_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
            "const double* rk_x_data, int64_t rk_x_size, const double* rk_y_data, int64_t rk_y_size, " *
            "double* rk_result_data);", cpp_header(source))
    end
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        for ((model, sd), source) in zip(CPP_SAME_FAMILY, sources)
            b = cpp_same_family(model)
            native = prepare_query(build_kernel(b), b, :sampler)
            mktempdir() do dir
                file, library = joinpath(dir, "same.cpp"), joinpath(dir, "same." * Libdl.dlext)
                write(file, source)
                run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    same_lp, value = Libdl.dlsym(handle, :same_lp), Ref(NaN)
                    for u in points
                        @test ccall(same_lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                            Ptr{Cdouble}, Int64, Ref{Cdouble}), u, length(u), x, length(x), y,
                            length(y), value) == 0
                        @test value[] ≈ native(u) rtol = 1e-13
                        @test value[] ≈ cpp_same_family_density(u, sd) rtol = 1e-13
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end

    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        for ((model, _), source) in zip(CPP_SAME_FAMILY, gradient_sources)
            b = cpp_same_family(model)
            bb = build_kernel(b)
            mktempdir() do dir
                handle = Libdl.dlopen(cpp_library(source; dir))
                try
                    lp_gradient = Libdl.dlsym(handle, :same_lp_gradient)
                    for u in points
                        value, du = Ref(NaN), fill(NaN, 2)
                        @test ccall(lp_gradient, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                            Ptr{Cdouble}, Int64, Ref{Cdouble}, Ptr{Cdouble}), u, length(u), x,
                            length(x), y, length(y), value, du) == 0
                        native_value, native_du = cpp_native_gradient(bb, b, u)
                        @test value[] ≈ native_value rtol = 1e-13
                        @test du ≈ native_du rtol = 1e-12
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end

# A vector literal a program defines, `v = [a, b]` or `v = Float64[a, b]`, or
# passes to a kernel, `cpp_vect_weighted([a, b], [K], [2])`, is a value of its
# own in the built graph: the call `Base.vect(a, b)` or `getindex(Float64, a,
# b)`. `cpp_source` translates it from ReactiveKernels 0.1.585, and from
# ReactiveKernelsPPL 0.1.383 the helpers such programs reach: the row count of
# the observations beside a location (`_observation_rows`), the location over
# those rows (`_ppl_rows`), and the number check of an undotted constructor's
# argument a kernel computes (`_one_distribution_argument`). It refused each
# before (snag `cpp-graph-vect-l-3c921dcf`, from EpiNow2's model).
@kernel cpp_vect_weighted(p::Vector{Float64}, k::Vector{Int64}, c::Vector{Int64}) = begin
    s = p[1] * k[1] + p[2] * c[1]
end
@kernel cpp_vect_twice(v::Vector{Float64}) = begin
    w = 2 .* v
end
const CPP_VECT_Y = [0.1, -0.4, 0.9]
const CPP_VECT = (
    (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        v = [a, b]
        y .~ Normal.(sum(v), 1)
    end) => u -> u[1] + u[2],
    (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        v = Float64[a, b]
        y .~ Normal.(sum(v), 1)
    end) => u -> u[1] + u[2],
    (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        y .~ Normal.(cpp_vect_weighted([a, b], [K], [2]), 1)
    end) => u -> 3 * u[1] + 2 * u[2])
# The location over `x`'s rows, a column of `y`'s length or a single row.
const CPP_VECT_ROWS = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    v = Float64[a, b]
    y .~ Normal.(v[1] .+ v[2] .* x, 1)
end
# `a`'s location reads a kernel's result, so it is checked to be a number.
const CPP_VECT_ONE = @rkppl begin
    b ~ Normal(0, 1)
    w = cpp_vect_twice([b, b])
    a ~ Normal(m - w[2], 1)
    y .~ Normal.(a + b, 1)
end
const CPP_VECT_VECTOR = @rkppl begin
    b ~ Normal(0, 1)
    w = cpp_vect_twice([b, b])
    a ~ Normal(m .- w, 1)
    y .~ Normal.(a + b, 1)
end
cpp_vect_normal(x, m) = -log(sqrt(2pi)) - (x - m)^2 / 2
# The C layout of the kernel-argument program's data entry (its header): the
# literals `[K]` and `[2]` are data positions it computes.
struct CppVectDataInputs
    K::Int64
    y::Ptr{Cdouble}
    y_length::Int64
end
struct CppVectDataOutputs
    k::Ptr{Int64}
    k_capacity::Int64
    k_length::Int64
    c::Ptr{Int64}
    c_capacity::Int64
    c_length::Int64
end

@testset "cpp_source of a built @rkppl program: vector literals" begin
    points = ([0.0, 0.0], [0.3, -0.7], [-2.0, 1.5])
    y = CPP_VECT_Y
    bounds = [model() | (; y) for (model, _) in CPP_VECT[1:2]]
    push!(bounds, first(CPP_VECT[3])(; K = 3) | (; y))
    rows_bound = CPP_VECT_ROWS(; x = [0.5, -1.0, 2.0]) | (; y)
    one_bound = CPP_VECT_ONE(; m = 0.4) | (; y)
    sources = [cpp_source(build_kernel(b), b; name = :vect_lp) for b in bounds]
    rows_source = cpp_source(build_kernel(rows_bound), rows_bound; name = :vect_lp)
    one_source = cpp_source(build_kernel(one_bound), one_bound; name = :vect_lp)
    signature(inputs) = "int vect_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        inputs * "const double* rk_y_data, int64_t rk_y_size, double* rk_result_data);"
    @test occursin(signature(""), cpp_header(sources[1]))
    @test occursin(signature(""), cpp_header(sources[2]))
    @test occursin("int vect_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, " *
        "int64_t rk_K, const double* rk_y_data, int64_t rk_y_size, " *
        "const int64_t* rk__rkppl_data_y_location_1_data, int64_t rk__rkppl_data_y_location_1_size, " *
        "const int64_t* rk__rkppl_data_y_location_2_data, int64_t rk__rkppl_data_y_location_2_size, " *
        "double* rk_result_data);", cpp_header(sources[3]))
    data_source = cpp_source(build_kernel(bounds[3]), bounds[3]; want = :data, name = :vect_data)
    @test occursin("int vect_data(const vect_data_inputs* rk_inputs, vect_data_outputs* rk_outputs);",
        cpp_header(data_source))
    @test occursin(signature("const double* rk_x_data, int64_t rk_x_size, "), cpp_header(rows_source))
    @test occursin(signature("double rk_m, "), cpp_header(one_source))
    # One source serves every data set, a single row of `x` included.
    single = CPP_VECT_ROWS(; x = [0.5]) | (; y)
    @test cpp_source(build_kernel(single), single; name = :vect_lp) == rows_source
    # The gradient entries of the same programs.
    for b in [bounds; rows_bound; one_bound]
        @test occursin("vect_lp_gradient", cpp_source(build_kernel(b), b; name = :vect_lp,
            gradient = :unconstrained))
    end
    # refused: `Normal` takes numbers, so Julia has no method for this
    # argument. Binding reports it, before any source (decision `0qvzfus`).
    @test_throws "Julia's `Normal` takes numbers" CPP_VECT_VECTOR(; m = 0.4) | (; y)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        mktempdir() do dir
            function vect_entry(source, file)
                path, library = joinpath(dir, file * ".cpp"), joinpath(dir, file * "." * Libdl.dlext)
                write(path, source)
                run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $path -o $library`)
                library
            end
            for (i, ((_, location), source)) in enumerate(zip(CPP_VECT, sources))
                native = prepare_query(build_kernel(bounds[i]), bounds[i], :sampler)
                handle = Libdl.dlopen(vect_entry(i == 3 ? join((source, data_source), "\n") : source, "vect$i"))
                try
                    lp, value = Libdl.dlsym(handle, :vect_lp), Ref(NaN)
                    if i == 3
                        # The data entry computes the positions `[K]` and `[2]`,
                        # as binding holds them.
                        k, c = fill(Int64(-1), 2), fill(Int64(-1), 2)
                        inputs = Ref(CppVectDataInputs(3, pointer(y), length(y)))
                        outputs = Ref(CppVectDataOutputs(pointer(k), 2, -1, pointer(c), 2, -1))
                        @test GC.@preserve y k c ccall(Libdl.dlsym(handle, :vect_data), Cint,
                            (Ref{CppVectDataInputs}, Ref{CppVectDataOutputs}), inputs, outputs) == 0
                        k, c = k[1:outputs[].k_length], c[1:outputs[].c_length]
                        held = ReactiveKernelsPPL.entry_data(bounds[3])
                        @test k == held._rkppl_data_y_location_1 == [3]
                        @test c == held._rkppl_data_y_location_2 == [2]
                    end
                    for u in points
                        status = i == 3 ?
                            ccall(lp, Cint, (Ptr{Cdouble}, Int64, Int64, Ptr{Cdouble}, Int64, Ptr{Int64},
                                Int64, Ptr{Int64}, Int64, Ref{Cdouble}), u, length(u), 3, y, length(y),
                                k, length(k), c, length(c), value) :
                            ccall(lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                                u, length(u), y, length(y), value)
                        @test status == 0
                        @test value[] ≈ native(u) rtol = 1e-13
                        @test value[] ≈ cpp_vect_normal(u[1], 0) + cpp_vect_normal(u[2], 0) +
                            sum(cpp_vect_normal.(y, location(u))) rtol = 1e-13
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
            handle = Libdl.dlopen(vect_entry(rows_source, "rows"))
            try
                lp, value = Libdl.dlsym(handle, :vect_lp), Ref(NaN)
                call(u, x) = ccall(lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                    Ref{Cdouble}), u, length(u), x, length(x), y, length(y), value)
                for x in ([0.5, -1.0, 2.0], [0.5])
                    b = CPP_VECT_ROWS(; x) | (; y)
                    native = prepare_query(build_kernel(b), b, :sampler)
                    for u in points
                        @test call(u, x) == 0
                        @test value[] ≈ native(u) rtol = 1e-13
                        @test value[] ≈ cpp_vect_normal(u[1], 0) + cpp_vect_normal(u[2], 0) +
                            sum(cpp_vect_normal.(y, u[1] .+ u[2] .* x)) rtol = 1e-13
                    end
                end
                # Two rows beside `y`'s three: the dimension error (status 1)
                # that binding them raises in Julia.
                @test_throws ContractValidationError CPP_VECT_ROWS(; x = [0.5, 1.0]) | (; y)
                @test call(points[2], [0.5, 1.0]) == 1
            finally
                Libdl.dlclose(handle)
            end
            native = prepare_query(build_kernel(one_bound), one_bound, :sampler)
            handle = Libdl.dlopen(vect_entry(one_source, "one"))
            try
                lp, value = Libdl.dlsym(handle, :vect_lp), Ref(NaN)
                for u in points
                    @test ccall(lp, Cint, (Ptr{Cdouble}, Int64, Cdouble, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                        u, length(u), 0.4, y, length(y), value) == 0
                    b, a = u
                    @test value[] ≈ native(u) rtol = 1e-13
                    @test value[] ≈ cpp_vect_normal(b, 0) + cpp_vect_normal(a, 0.4 - 2b) +
                        sum(cpp_vect_normal.(y, a + b)) rtol = 1e-13
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# Data-only arrays computed inside called kernels and nested submodels
# (snag `cpp-entry-gradie-35444b0c`, decision `07f4ibi`): `cpp_data_split`
# hoists `f.PHI` and `f.w.omega2` (pushing back `d = size(omega2, 2)` and the
# `Base.OneTo` range `axes(omega2, 1)`) into `want = :data` and `entry_data`,
# so `:sampler` and its Enzyme gradient never rebuild the basis.
@kernel cpp_hsgp_scale(m::Int64, L::Float64, kind::Int64, rho::Float64, sigma::Float64) = begin
    omega2 = [(Float64(j) * pi / (2.0 * L))^2 for j in 1:m, _ in 1:1]
    d = size(omega2, 2)
    rows = axes(omega2, 1)
    out = [kind == 1 ? sigma * sqrt(1.0 / (1.0 + rho^2 * omega2[j, 1] * Float64(d))) :
                       sigma * exp(-0.5 * rho^2 * omega2[j, 1]) for j in rows]
    return out
end
@kernel cpp_hsgp_eval(x::AbstractVector{Float64}, m::Int64, L::Float64, kind::Int64,
                      rho::Float64, sigma::Float64, beta::AbstractVector{Float64}) = begin
    PHI = [sin(Float64(j) * pi * (x[i] + L) / (2.0 * L)) for i in eachindex(x), j in 1:m]
    w = cpp_hsgp_scale(m, L, kind, rho, sigma)
    val = PHI * (w .* beta)
    return val
end
const CPP_SUBMODEL_BASIS = @rkppl begin
    rho ~ LogNormal(0, 0.5)
    sigma ~ Exponential(1.0)
    beta[1:m] .~ Normal.(0, 1)
    f = cpp_hsgp_eval(x, m, L, kind, rho, sigma, beta)
    traj = exp.(f)
    y .~ Normal.(f, 1.0)
end
const CPP_TWO_BASES = @rkppl begin
    rho ~ LogNormal(0, 0.5)
    sigma ~ Exponential(1.0)
    b1[1:m1] .~ Normal.(0, 1)
    b2[1:m2] .~ Normal.(0, 1)
    f1 = cpp_hsgp_eval(x, m1, L, 1, rho, sigma, b1)
    f2 = cpp_hsgp_eval(x, m2, L, 2, rho, sigma, b2)
    y .~ Normal.(f1 .+ f2, 1.0)
end
const CPP_PRIOR_ONLY = @rkppl begin
    a ~ Normal(0, 1)
    s ~ Exponential(1)
end
cpp_submodel_basis(; n = 5, m = 3, kind = 1, L = 1.5) =
    CPP_SUBMODEL_BASIS(; x = collect(range(-1.0, 1.0; length = n)), m, L, kind) |
    (; y = collect(range(1.0, Float64(n); length = n)))

struct CppHsgpVec
    data::Ptr{Cdouble}
    length::Int64
end
struct CppHsgpMat
    data::Ptr{Cdouble}
    rows::Int64
    cols::Int64
end
struct CppHsgpOutMat
    data::Ptr{Cdouble}
    capacity::Int64
    rows::Int64
    cols::Int64
end
struct CppHsgpDataInputs
    L::Cdouble
    kind::Int64
    m::Int64
    x::CppHsgpVec
    y::CppHsgpVec
end
struct CppHsgpDataOutputs
    PHI::CppHsgpOutMat
    omega2::CppHsgpOutMat
end
struct CppHsgpLpInputs
    unconstrained::CppHsgpVec
    L::Cdouble
    kind::Int64
    m::Int64
    x::CppHsgpVec
    y::CppHsgpVec
    PHI::CppHsgpMat
    omega2::CppHsgpMat
end

@testset "cpp_source of a built @rkppl program: data-only arrays inside called kernels" begin
    bound = cpp_submodel_basis()
    built = build_kernel(bound)
    other = cpp_submodel_basis(; n = 7, m = 4, kind = 2, L = 2.0)
    other_built = build_kernel(other)

    # `entry_data` and `want = :data` hoist both `f.PHI` and `f.w.omega2` (via
    # iterative push-back past `d = size(omega2, 2)` and `axes(omega2, 1)`),
    # without hoisting O(1) scalars or ranges.
    d = entry_data(bound)
    @test keys(d) == (:L, :kind, :m, :x, :y, Symbol("f.PHI"), Symbol("f.w.omega2"))
    @test keys(entry_data(bound; derived = false)) == (:L, :kind, :m, :x, :y)
    @test entry_data(built, bound) == d
    @test size(d[Symbol("f.PHI")]) == (5, 3)
    @test size(d[Symbol("f.w.omega2")]) == (3, 1)

    # One consistent data record feeds `:data`, `:sampler`, `:traj` and `:prior`.
    u = [0.2, -0.3, 0.4, -0.1, 0.5]
    data_k = prepare(entry_kernel(built, bound; want = :data))
    lp_k = prepare(entry_kernel(built, bound))
    traj_k = prepare(entry_kernel(built, bound; want = :traj))
    prior_k = prepare(entry_kernel(built, bound; want = :prior))
    for (b, bb, uu) in ((bound, built, u),
                        (other, other_built, [0.1, -0.2, 0.3, -0.4, 0.5, -0.1]))
        db = entry_data(bb, b)
        prep = data_k(entry_data(b; derived = false))
        @test prep[1] ≈ db[Symbol("f.PHI")] rtol = 1e-13
        @test prep[2] ≈ db[Symbol("f.w.omega2")] rtol = 1e-13
        @test lp_k(uu, db) ≈ prepare_query(bb, b, :sampler)(uu) rtol = 1e-13
        @test traj_k(uu, db) ≈ prepare_query(bb, b, (:traj,))(uu) rtol = 1e-13
        @test prior_k(uu, db) ≈ prepare_query(bb, b, :prior)(uu) rtol = 1e-13
    end

    # The emitted density takes `rk_f_PHI` and `rk_f_w_omega2` and never calls
    # `rk_cpp::sin(`; the data entry computes both and does call `rk_cpp::sin(`.
    lp_entry = cpp_entry(built, bound; name = :hsgp_lp, gradient = :unconstrained)
    data_entry = cpp_entry(built, bound; want = :data, name = :hsgp_data)
    traj_entry = cpp_entry(built, bound; want = :traj, name = :hsgp_traj)
    @test lp_entry.source == cpp_source(other_built, other; name = :hsgp_lp, gradient = :unconstrained)
    @test data_entry.source == cpp_source(other_built, other; want = :data, name = :hsgp_data)
    @test count("rk_cpp::sin(", lp_entry.source) == 0
    @test count("rk_cpp::sin(", data_entry.source) > 0
    @test occursin("rk_f_PHI", cpp_header(lp_entry))
    @test occursin("rk_f_w_omega2", cpp_header(lp_entry))
    @test data_entry.record.want == [Symbol("f.PHI"), Symbol("f.w.omega2")]
    @test lp_entry.record.have[end-1:end] == data_entry.record.want
    # Prepared internal values are already data inputs, so `have` and `gradient` refuse them.
    @test_throws r"`have` names `f\.PHI`, which comes from the data" cpp_entry(built, bound;
        have = (Symbol("f.PHI"),), want = :traj)
    @test_throws r"`gradient` names `f\.PHI`, a data input" cpp_entry(built, bound;
        gradient = Symbol("f.PHI"))

    # Distinct calls get distinct hierarchical prepared port names.
    two = CPP_TWO_BASES(; x = collect(-1.0:0.5:1.0), m1 = 2, m2 = 3, L = 1.5) |
        (; y = [1.0, 2.0, 3.0, 4.0, 5.0])
    @test keys(entry_data(two)) == (:L, :m1, :m2, :x, :y,
        Symbol("f1.PHI"), Symbol("f1.w.omega2"), Symbol("f2.PHI"), Symbol("f2.w.omega2"))

    # A prior-only model with zero data inputs translates cleanly and has no data entry.
    pbuilt = build_kernel(CPP_PRIOR_ONLY)
    @test entry_data(CPP_PRIOR_ONLY) === NamedTuple()
    @test occursin("int prior_only_lp(const double* rk_unconstrained_data, int64_t rk_unconstrained_size, double* rk_result_data);",
        cpp_header(pbuilt, CPP_PRIOR_ONLY; name = :prior_only_lp))
    @test_throws ContractValidationError cpp_source(pbuilt, CPP_PRIOR_ONLY; want = :data)

    # R and WebAssembly bindings include the prepared matrices.
    @test occursin("SEXP rk_r_hsgp_data(SEXP inputs)", cpp_r_bindings([data_entry, lp_entry, traj_entry]))
    @test occursin("rk_r_hsgp_lp_gradient", cpp_r_registration([data_entry, lp_entry, traj_entry]; package = "rkhsgp"))
    @test occursin("f.PHI", cpp_wasm_bindings(lp_entry).js)

    # Compiled C++ value + static Enzyme reverse gradient across two sizes from one binary.
    if any(isnothing, cpp_library_tools())
        @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    else
        unit = join((lp_entry.source, data_entry.source), "\n")
        mktempdir() do dir
            handle = Libdl.dlopen(cpp_library(unit; dir, flags = ["-isystem", CPP_EIGEN_INCLUDE]))
            try
                lp = Libdl.dlsym(handle, :hsgp_lp)
                lp_grad = Libdl.dlsym(handle, :hsgp_lp_gradient)
                data_fn = Libdl.dlsym(handle, :hsgp_data)
                for (n, m, kind, L, uu) in (
                        (5, 3, 1, 1.5, [0.2, -0.3, 0.4, -0.1, 0.5]),
                        (7, 4, 2, 2.0, [0.1, -0.2, 0.3, -0.4, 0.5, -0.1]))
                    b = cpp_submodel_basis(; n, m, kind, L)
                    bb = build_kernel(b)
                    db = entry_data(bb, b)
                    phi_buf = fill(NaN, n * m)
                    om_buf = fill(NaN, m)
                    din = Ref(CppHsgpDataInputs(L, kind, m,
                        CppHsgpVec(pointer(db.x), n), CppHsgpVec(pointer(db.y), n)))
                    dout = Ref(CppHsgpDataOutputs(
                        CppHsgpOutMat(pointer(phi_buf), length(phi_buf), -1, -1),
                        CppHsgpOutMat(pointer(om_buf), length(om_buf), -1, -1)))
                    @test GC.@preserve db phi_buf om_buf ccall(data_fn, Cint,
                        (Ref{CppHsgpDataInputs}, Ref{CppHsgpDataOutputs}), din, dout) == 0
                    @test (dout[].PHI.rows, dout[].PHI.cols) == (n, m)
                    @test (dout[].omega2.rows, dout[].omega2.cols) == (m, 1)
                    phi_mat = reshape(copy(phi_buf), n, m)
                    om_mat = reshape(copy(om_buf), m, 1)
                    @test phi_mat ≈ db[Symbol("f.PHI")] rtol = 1e-13
                    @test om_mat ≈ db[Symbol("f.w.omega2")] rtol = 1e-13
                    lpin(pt) = CppHsgpLpInputs(CppHsgpVec(pointer(pt), length(pt)),
                        L, kind, m, CppHsgpVec(pointer(db.x), n), CppHsgpVec(pointer(db.y), n),
                        CppHsgpMat(pointer(phi_mat), n, m), CppHsgpMat(pointer(om_mat), m, 1))
                    val, du, pval = [NaN], fill(NaN, length(uu)), [NaN]
                    @test GC.@preserve uu db phi_mat om_mat val du ccall(lp_grad, Cint,
                        (Ref{CppHsgpLpInputs}, Ptr{Cdouble}, Ptr{Cdouble}), lpin(uu), val, du) == 0
                    @test GC.@preserve uu db phi_mat om_mat pval ccall(lp, Cint,
                        (Ref{CppHsgpLpInputs}, Ptr{Cdouble}), lpin(uu), pval) == 0
                    @test val[1] === pval[1]
                    nval, ndu = cpp_native_gradient(bb, b, uu)
                    @test val[1] ≈ nval rtol = 1e-13
                    @test du ≈ ndu rtol = 1e-12
                    # Wrong packed length: status 2, value preserved, gradient zeroed.
                    bad = uu[1:end-1]
                    bval, bdu = [7.0], fill(7.0, length(bad))
                    @test GC.@preserve bad db phi_mat om_mat bval bdu ccall(lp_grad, Cint,
                        (Ref{CppHsgpLpInputs}, Ptr{Cdouble}, Ptr{Cdouble}), lpin(bad), bval, bdu) == 2
                    @test bval == [7.0] && bdu == zeros(length(bad))
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end

    R = Sys.which("R")
    if R === nothing
        @test_skip "R bindings need R"
    else
        entries = [data_entry, cpp_entry(built, bound; name = :hsgp_lp), traj_entry]
        rlit(v::AbstractVector) = "c(" * join(repr.(v), ", ") * ")"
        rlit(v::Integer) = string(v, "L")
        rlit(v::Real) = repr(Float64(v))
        rlist(nt) = "list(" * join(("$k = $(rlit(v))" for (k, v) in pairs(nt)), ", ") * ")"
        sets = ((5, 3, 1, 1.5, [0.2, -0.3, 0.4, -0.1, 0.5]),
                (7, 4, 2, 2.0, [0.1, -0.2, 0.3, -0.4, 0.5, -0.1]))
        script = IOBuffer()
        print(script, raw"""
            args <- commandArgs(trailingOnly = TRUE)
            ns <- asNamespace(args[1])
            call <- function(f, inputs) .Call(get(f, envir = ns), inputs)
            out <- function(key, x) cat(key, "|", paste(sprintf("%a", as.numeric(x)), collapse = ","), "\n", sep = "")
            """)
        for (i, (n, m, kind, L, uu)) in enumerate(sets)
            b = cpp_submodel_basis(; n, m, kind, L)
            raw = entry_data(b; derived = false)
            println(script, "d <- ", rlist(raw))
            println(script, "prep <- call(\"rk_r_hsgp_data\", d)")
            println(script, "cat(\"names_$i|\", paste(names(prep), collapse = \",\"), \"\\n\", sep = \"\")")
            println(script, "inputs <- c(list(unconstrained = $(rlit(uu))), d, prep)")
            println(script, "out(\"lp_$i\", call(\"rk_r_hsgp_lp\", inputs))")
            println(script, "out(\"traj_$i\", call(\"rk_r_hsgp_traj\", inputs))")
        end
        hexes(s) = [parse(Float64, h) for h in split(s, ",")]
        mktempdir() do dir
            package, library = joinpath(dir, "rkhsgpbind"), joinpath(dir, "library")
            mkpath(joinpath(package, "src")); mkpath(library)
            write(joinpath(package, "DESCRIPTION"), "Package: rkhsgpbind\nVersion: 0.0.1\nTitle: Test\n" *
                "Description: Test.\nLicense: MIT\nAuthor: RK\nMaintainer: RK <rk@example.invalid>\n")
            write(joinpath(package, "NAMESPACE"), "useDynLib(rkhsgpbind, .registration = TRUE)\n")
            write(joinpath(package, "src", "Makevars"), "CXX_STD = CXX17\nPKG_CXXFLAGS = -fno-exceptions -isystem $CPP_EIGEN_INCLUDE\n")
            write(joinpath(package, "src", "entries.cpp"), join(getfield.(entries, :source), "\n"))
            write(joinpath(package, "src", "bindings.c"), cpp_r_bindings(entries))
            write(joinpath(package, "src", "registration.c"), cpp_r_registration(entries; package = "rkhsgpbind"))
            install_log = joinpath(dir, "install.log")
            success(pipeline(Cmd(`$R CMD INSTALL --library=$library $package`; dir); stdout = install_log,
                stderr = install_log)) || error("R CMD INSTALL failed:\n" * read(install_log, String))
            file = joinpath(dir, "check.R")
            write(file, String(take!(script)))
            libraries = split(read(`Rscript --vanilla -e "cat(.libPaths(), sep='\n')"`, String), '\n'; keepempty = false)
            text = withenv("R_LIBS_USER" => join([library; libraries], ':')) do
                read(`Rscript --vanilla $file rkhsgpbind`, String)
            end
            t = Dict(first(p) => last(p) for p in (split(l, "|"; limit = 2) for l in split(chomp(text), "\n")))
            for (i, (n, m, kind, L, uu)) in enumerate(sets)
                b = cpp_submodel_basis(; n, m, kind, L)
                bb = build_kernel(b)
                @test t["names_$i"] == "f.PHI,f.w.omega2"
                @test only(hexes(t["lp_$i"])) ≈ prepare_query(bb, b, :sampler)(uu) rtol = 1e-13
                @test hexes(t["traj_$i"]) ≈ prepare_query(bb, b, (:traj,))(uu) rtol = 1e-13
            end
        end
    end
end

# The compiler and flags of a libc++ build, or `nothing`: wasi-sdk's libc++
# (`RK_WASI_SYSROOT` with clang++-21, as ReactiveKernels'
# `test/test_cpp_bindings.jl` compiles for wasm32), else the host's
# `clang++ -stdlib=libc++` if it has that library. libstdc++'s `<cmath>`
# brings `std::max` and the rest of `<bits/stl_algobase.h>` with it and
# libc++'s does not, so a source naming a facility of a header the portable
# runtime does not include compiles natively and fails there (snag
# `portable-cpp-std-f7843efc`: the simplex transform's `std::max`).
function cpp_libcxx()
    sysroot, clang = get(ENV, "RK_WASI_SYSROOT", ""), Sys.which("clang++-21")
    if !isempty(sysroot) && clang !== nothing
        libcxx = joinpath(sysroot, "include", "wasm32-wasip1", "noeh", "c++", "v1")
        return `$clang --target=wasm32-wasip1 --sysroot=$sysroot -nostdinc++ -isystem $libcxx -fno-exceptions -std=c++17`
    end
    clang = Sys.which("clang++")
    clang === nothing && return nothing
    compiler = `$clang -stdlib=libc++ -fno-exceptions -std=c++17`
    mktempdir() do dir
        probe = joinpath(dir, "probe.cpp")
        write(probe, "#include <cmath>\n")
        success(pipeline(`$compiler -fsyntax-only $probe`; stdout = devnull, stderr = devnull)) ? compiler : nothing
    end
end

@testset "cpp_source of a built @rkppl program: compiles against libc++" begin
    compiler = cpp_libcxx()
    if compiler === nothing
        @test_skip "a libc++ (RK_WASI_SYSROOT, or clang++ -stdlib=libc++) is needed"
    else
        toy, gathers = cpp_toy(), CPP_GATHERS(; K = 4, rows = [3, 1, 3], on = 1, n = 2) | (; y = [0.3, 0.5])
        bounds = CPP_BOUNDS(; lo = [0.0, 0.1], hi = [Inf, 2.0], y = [0.3, 0.5])
        law, same = CPP_LAW(; fam = 1, a = 0.5, b = 0.8) | (; y = CPP_LAW_Y), cpp_same_family(first(first(CPP_SAME_FAMILY)))
        vect = first(CPP_VECT[3])(; K = 3) | (; y = CPP_VECT_Y)
        rows = CPP_VECT_ROWS(; x = [0.5, -1.0, 2.0]) | (; y = CPP_VECT_Y)
        sources = [
            "toy" => cpp_source(build_kernel(toy), toy; name = :toy_lp, gradient = :unconstrained),
            "toy data" => cpp_source(build_kernel(toy), toy; want = :data, name = :toy_data),
            "bounds" => cpp_source(build_kernel(bounds), bounds; name = :bounds_lp),
            "gathers" => cpp_source(build_kernel(gathers), gathers; name = :gathers_lp),
            "gathers data" => cpp_source(build_kernel(gathers), gathers; want = :data, name = :gathers_data),
            "law" => cpp_source(build_kernel(law), law; name = :law_lp, gradient = :unconstrained),
            "record" => cpp_source(build_kernel(cpp_rec_basis()), cpp_rec_basis(); name = :rec_lp,
                gradient = :unconstrained),
            "ordered" => cpp_source(build_kernel(cpp_ordered(2)), cpp_ordered(2); name = :ordered_lp,
                gradient = :unconstrained),
            "same family" => cpp_source(build_kernel(same), same; name = :same_lp, gradient = :unconstrained),
            "vector literal" => cpp_source(build_kernel(vect), vect; name = :vect_lp, gradient = :unconstrained),
            "vector literal data" => cpp_source(build_kernel(vect), vect; want = :data, name = :vect_data),
            "vector literal rows" => cpp_source(build_kernel(rows), rows; name = :rows_lp, gradient = :unconstrained),
            "submodel basis" => cpp_source(build_kernel(cpp_submodel_basis()), cpp_submodel_basis();
                name = :hsgp_lp, gradient = :unconstrained),
            "submodel basis data" => cpp_source(build_kernel(cpp_submodel_basis()), cpp_submodel_basis();
                want = :data, name = :hsgp_data)]
        # A Dirichlet prior's data entry calls `loggamma`, which brings Boost.Math's
        # digamma; `RK_CPP_BOOST_INCLUDE` names its headers when the compiler lacks them.
        boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
        flags = ["-isystem", CPP_EIGEN_INCLUDE]
        isempty(boost) || append!(flags, ("-isystem", boost))
        mktempdir() do dir
            probe = joinpath(dir, "boost.cpp")
            write(probe, "#include <boost/math/special_functions/digamma.hpp>\n")
            if success(pipeline(`$compiler -fsyntax-only $flags $probe`; stdout = devnull, stderr = devnull))
                simplex = CPP_SIMPLEX(; alpha = [1.0, 2.0, 3.0, 0.5], x = [0.5, 1.0, 2.0, -1.0]) | (; y = [0.3, 0.5])
                sbuilt = build_kernel(simplex)
                push!(sources, "simplex" => cpp_source(sbuilt, simplex; name = :simplex_lp,
                    gradient = :unconstrained))
                push!(sources, "simplex data" => cpp_source(sbuilt, simplex; want = :data,
                    name = :simplex_data))
            else
                @test_skip "Boost.Math headers are needed to compile a Dirichlet entry against libc++"
            end
            for (label, source) in sources
                file, buildlog = joinpath(dir, "unit.cpp"), joinpath(dir, "build.log")
                write(file, source)
                compiled = success(pipeline(`$compiler -fsyntax-only $flags $file`; stdout = buildlog, stderr = buildlog))
                compiled || @info "libc++ build of the $label entry failed" log = read(buildlog, String)
                @test compiled
            end
        end
    end
end

# An interval response of `-Inf` is the event `(-Inf, hi]`, open below (snag
# rkppl-interval-c-ba649f70). Rows open below, closed, open above and certain.
const CPP_OPEN_BELOW = @rkppl begin
    a ~ Normal(0, 2); s ~ Exponential(1.0)
    y .~ interval_censored.(Normal.(a, s), hi)
end

@testset "cpp_source of an interval response open below" begin
    hi, y = [0.5, 2.0, Inf, Inf, 1.0, 0.8], [-Inf, 0.9, -Inf, 1.4, -Inf, 0.2]
    plan = CPP_OPEN_BELOW(; hi) | (; y)
    built = build_kernel(plan)
    query = prepare_query(built, plan, :sampler)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entry"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "open_below.cpp"), joinpath(dir, "open_below." * Libdl.dlext)
            write(file, cpp_source(built, plan; name = :open_below_lp))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                entry = Libdl.dlsym(handle, :open_below_lp)
                for u in ([-0.3, 0.4], [0.5, -0.2])
                    value = Ref(NaN)
                    @test ccall(entry, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                        Ptr{Cdouble}, Int64, Ref{Cdouble}), u, length(u), hi, length(hi),
                        y, length(y), value) == 0
                    @test value[] ≈ query(u) rtol = 1e-13
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

const CPP_PROBIT = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    eta = a .+ b .* x
    k .~ Binomial.(n, normcdf.(eta))
end
const CPP_PROBIT_FLAGS = @rkppl begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    y .~ Bernoulli.(normcdf.(a .+ b .* x))
end

# The entries read the predictor, as Julia does: the probability has rounded to
# one or zero at the outer points, and the count it speaks against then had the
# log density `-Inf`.
@testset "cpp_source of a probit response" begin
    x = [-1.0, 1.0]
    flags = CPP_PROBIT_FLAGS(; x) | (; y = [true, false])
    @test occursin("probit_flags_lp", cpp_source(build_kernel(flags), flags; name = :probit_flags_lp))
    n, k = [3, 3], [3, 0]
    plan = CPP_PROBIT(; x, n) | (; k)
    built = build_kernel(plan)
    query = prepare_query(built, plan, :sampler)
    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entry"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "probit.cpp"), joinpath(dir, "probit." * Libdl.dlext)
            write(file, cpp_source(built, plan; name = :probit_lp))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                entry = Libdl.dlsym(handle, :probit_lp)
                # The last input is the sum of the log binomial coefficients.
                for b in (-40.0, -9.0, 0.3, 9.0, 40.0)
                    u, value = [0.0, b], Ref(NaN)
                    @test ccall(entry, Cint, (Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Ptr{Int64}, Int64,
                        Ptr{Cdouble}, Int64, Cdouble, Ref{Cdouble}), u, length(u), k, length(k),
                        n, length(n), x, length(x), 0.0, value) == 0
                    @test isfinite(value[])
                    @test value[] ≈ query(u) rtol = 1e-13
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end

# A probability is also a value of its own: here a Normal reads `p` while the
# Bernoulli reads the predictor behind it.
const CPP_PROBABILITY_READS = (
    probit = (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        p = normcdf.(a .+ b .* x)
        q = p[rows]
        y .~ Bernoulli.(q)
        z .~ Normal.(p, 1.0)
    end),
    logit = (@rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        p = logistic.(a .+ b .* x)
        q = p[rows]
        y .~ Bernoulli.(q)
        z .~ Normal.(p, 1.0)
    end))

@testset "cpp_source of a probability read as a value ($link)" for (link, model) in pairs(CPP_PROBABILITY_READS)
    x, rows, y, z = [-1.0, 1.0], [2, 1, 2], [false, true, false], [0.6, 0.3]
    plan = model(; x, rows) | (; y, z)
    built = build_kernel(plan)
    sampler, probability = prepare_query(built, plan, :sampler), prepare_query(built, plan, (:p,))
    lp_source = cpp_source(built, plan; name = :reads_lp, gradient = :unconstrained)
    p_source = cpp_source(built, plan; want = :p, name = :reads_p)
    # One probability rounds to one at the first two points, and the zeros it
    # speaks against then had the log density `-Inf`. The last keeps both tails.
    points = ([4.0, 5.0], [0.0, 40.0], [0.2, 0.5], [0.0, -9.0])
    data = "const double* rk_unconstrained_data, int64_t rk_unconstrained_size, const int64_t* rk_rows_data, " *
        "int64_t rk_rows_size, const double* rk_x_data, int64_t rk_x_size, const bool* rk_y_data, " *
        "int64_t rk_y_size, const double* rk_z_data, int64_t rk_z_size, double* rk_result_data"
    # The entries are called through pointers below.
    @test occursin("int reads_lp($data);", cpp_header(lp_source))
    @test occursin("int reads_lp_gradient($data, double* rk_unconstrained_gradient);", cpp_header(lp_source))
    @test occursin("int reads_p($data, int64_t rk_result_capacity, int64_t* rk_result_length);", cpp_header(p_source))
    compiler, tools = Sys.which("c++"), !any(isnothing, cpp_library_tools())
    tools || @test_skip "static Enzyme needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entry"
    else
        mktempdir() do dir
            function opened(call, name, source)
                file, library = joinpath(dir, "$name.cpp"), joinpath(dir, "$name." * Libdl.dlext)
                write(file, source)
                run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
                handle = Libdl.dlopen(library)
                try
                    call(Libdl.dlsym(handle, name))
                finally
                    Libdl.dlclose(handle)
                end
            end
            opened(:reads_lp, cpp_source(built, plan; name = :reads_lp)) do entry
                for u in points
                    value = Ref(NaN)
                    @test ccall(entry, Cint, (Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Ptr{Cdouble}, Int64,
                        Ptr{Bool}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}), u, 2, rows, 3, x, 2,
                        y, 3, z, 2, value) == 0
                    @test isfinite(value[])
                    @test value[] ≈ sampler(u) rtol = 1e-13
                end
            end
            opened(:reads_p, p_source) do entry
                for u in points
                    p, n = fill(NaN, 2), Ref(Int64(0))
                    @test ccall(entry, Cint, (Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Ptr{Cdouble}, Int64,
                        Ptr{Bool}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}), u, 2,
                        rows, 3, x, 2, y, 3, z, 2, p, 2, n) == 0
                    @test n[] == 2
                    # Entry by entry: a probability of 1e-19 keeps its digits.
                    @test all(isapprox.(p, probability(u); rtol = 1e-12))
                end
            end
            if tools
                handle = Libdl.dlopen(cpp_library(lp_source; dir))
                try
                    entry = Libdl.dlsym(handle, :reads_lp_gradient)
                    for u in points
                        value, du = Ref(NaN), fill(NaN, 2)
                        @test ccall(entry, Cint, (Ptr{Cdouble}, Int64, Ptr{Int64}, Int64, Ptr{Cdouble}, Int64,
                            Ptr{Bool}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}, Ptr{Cdouble}), u, 2,
                            rows, 3, x, 2, y, 3, z, 2, value, du) == 0
                        native_value, native_du = cpp_native_gradient(built, plan, u)
                        @test value[] ≈ native_value rtol = 1e-13
                        @test all(isfinite, du)
                        @test du ≈ native_du rtol = 1e-12
                    end
                finally
                    Libdl.dlclose(handle)
                end
            end
        end
    end
end
