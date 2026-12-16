module CppLevelAxes

using Test, Libdl, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsPPL: _ppl_levels, _ppl_unique

# The first axis of a grouped effect counts labels in the fitted column.
const MATRIX_GROUP = @rkppl begin
    z[1:length(levels(g)), 1:1] .~ Normal.(0, 1)
    y .~ Normal.(sum(z), 1)
end
const GROUP = @rkppl begin
    z[1:length(levels(g))] .~ Normal.(0, 1)
    y .~ Normal.(sum(z), 1)
end
const Y = [0.25, -0.5]
binding(g) = GROUP(; g) | (; y = Y)

# Check the actual labels as well as the size. Swapping the two orders
# leaves the packed length unchanged.
@kernel labels(g::Vector{Float64}) = begin
    ordered = _ppl_levels(g)
    seen = _ppl_unique(g)
end

@testset "C++ level labels and runtime grouped axes" begin
    strings = binding(["z", "a", "z"])
    @test build_kernel(strings).layout.total == 2

    groups = (Int64[], [9], [9, -3, 9], [9, 2, -3], repeat([9, 2, -3], 200))
    cases = map(groups) do g
        b = binding(g)
        k = build_kernel(b)
        @test k.layout.total == length(unique(g))
        (; g, b, k)
    end
    sources = map(cases) do c
        cpp_entry(c.k, c.b; name = :group_lp, gradient = :unconstrained).source
    end
    @test allequal(sources)

    # Read the matrix itself to exercise both axes independently of the
    # pointwise prior, which needs RK's matrix plate translation.
    matrices = map(groups) do g
        b = MATRIX_GROUP(; g) | (; y = Y)
        cpp_source(build_kernel(b), b; want = :z, name = :group_matrix)
    end
    @test allequal(matrices)

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "C++17 compiler required"
    else
        mktempdir() do dir
            file = joinpath(dir, "labels.cpp")
            lib = joinpath(dir, "labels." * Libdl.dlext)
            function label_source(key)
                cpp_source(labels; have = (:g,), want = key, runtime = :portable, name = key)
            end
            group = cpp_source(first(cases).k, first(cases).b; name = :group_lp)
            write(file, join((group, first(matrices), label_source(:ordered), label_source(:seen)), "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $lib`)
            Libdl.dlopen(lib) do handle
                lp = Libdl.dlsym(handle, :group_lp)
                for (; g, b, k) in cases
                    u = [i / 10 for i in 1:k.layout.total]
                    value = Ref(NaN)
                    call(x) = ccall(lp, Cint, (Ptr{Cdouble}, Int64, Ptr{Int64}, Int64,
                        Ptr{Cdouble}, Int64, Ref{Cdouble}), x, length(x), g, length(g),
                        Y, length(Y), value)
                    @test call(u) == 0
                    @test value[] ≈ prepare_query(k, b, :sampler)(u) rtol = 1e-13
                    # The packed point must match the runtime layout (_ppl_check_packed).
                    @test call([u; 0.0]) == 2
                end
                for (key, f) in ((:ordered, _ppl_levels), (:seen, _ppl_unique))
                    fn = Libdl.dlsym(handle, key)
                    for g in (Float64[], [3.0, -2.0, 3.0, 0.0, -0.0, NaN, NaN])
                        saved, out, n = copy(g), similar(g), Ref{Int64}(-1)
                        @test ccall(fn, Cint, (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                            Ref{Int64}), g, length(g), out, length(out), n) == 0
                        @test isequal(g, saved)
                        @test isequal(out[1:n[]], f(saved))
                    end
                end
            end
        end
    end
end
end
