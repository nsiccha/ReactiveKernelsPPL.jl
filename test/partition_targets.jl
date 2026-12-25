# The kernels of `partition_kernels` in C++ and in JAX against the same kernels
# natively (test_jax_partition.jl). `cases` lists data sets of one program:
# `(; data, labels, points)`, a record, its units and points of its layout.
# `native` is `_native_partition(k)`, prepared once for both targets.

# What a generated C entry takes: a vector is its data and length, a tuple or
# record the struct of its fields, in the order `cpp_header` declares them.
_c_input(x::Union{Int64,Float64}) = x
_c_input(x::Vector) = (; data = pointer(x), length = Int64(length(x)))
_c_input(x::Union{Tuple,NamedTuple}) = map(_c_input, x)
# What it writes: a number, or a vector into the caller's memory.
_c_output(::Float64) = NaN
_c_output(x::Vector) = (; data = pointer(x), capacity = Int64(length(x)), length = Int64(0))
_c_entry(f, inputs::T, outputs::Base.RefValue{S}) where {T,S} =
    ccall(f, Cint, (Ref{T}, Ref{S}), Ref(inputs), outputs)
_c_gradient(f, inputs::T, value, slope) where {T} =
    ccall(f, Cint, (Ref{T}, Ref{Float64}, Ptr{Float64}), Ref(inputs), value, slope)

_native_partition(k) = (; unit = prepare(k.unit_log_density), shared = prepare(k.global_log_density),
    values = prepare(k.values), gradient = ReactiveKernels.ad_value_and_gradient_kernel(
        k.unit_log_density, AutoEnzyme(); active = :unconstrained, want = :unit_log_density))

# The library a generated source compiles to; `static` adds static Enzyme.
function _partition_library(dir, name, source, headers, static)
    file, library = joinpath(dir, "$name.cpp"), joinpath(dir, "$name." * Libdl.dlext)
    write(file, source)
    if static === nothing
        run(`c++ -std=c++17 -O1 -fPIC -shared -fno-exceptions $headers $file -o $library`)
    else
        (; plugin, clang, opt) = static
        primal, reverse, optimized = (joinpath(dir, f) for f in ("p.ll", "e.ll", "o.bc"))
        run(`$clang -std=c++17 -O2 -fPIC -fno-exceptions $headers -S -emit-llvm $file -o $primal`)
        log = joinpath(dir, "enzyme.log")
        success(pipeline(`$opt -load-pass-plugin=$plugin -passes=preserve-nvvm,enzyme -S $primal -o $reverse`;
            stderr = log)) || error("static Enzyme failed:\n" * read(log, String))
        run(`$opt -passes=default\<O2\> $reverse -o $optimized`)
        run(`$clang -shared -fPIC $optimized -o $library`)
    end
    Libdl.dlopen(library)
end

# One library per kernel serves every data set.
function _test_partition_cpp(k, native, cases, unknown)
    # A record of another program has other fields, which C would misread.
    @test all(case -> case.data isa typeof(k.data), cases) || return
    boost = get(ENV, "RK_CPP_BOOST_INCLUDE", "")
    headers = isempty(boost) ? `` : `-isystem $boost`
    # A Dirichlet's or Beta's `loggamma` needs Boost.Math's digamma header.
    probe = IOBuffer("#include <boost/math/special_functions/digamma.hpp>\n")
    if Sys.which("c++") === nothing || !success(pipeline(`c++ -std=c++17 $headers -fsyntax-only -x c++ -`;
            stdin = probe, stderr = devnull))
        @test_skip "C++ parity needs a C++17 compiler and Boost.Math's headers (RK_CPP_BOOST_INCLUDE)"
        return
    end
    tools = (; plugin = get(ENV, "RK_CPP_ENZYME_PLUGIN", ""),
        clang = Sys.which(get(ENV, "RK_CPP_ENZYME_CLANG", "clang++-21")),
        opt = Sys.which(get(ENV, "RK_CPP_ENZYME_OPT", "opt-21")))
    static = isempty(tools.plugin) || tools.clang === nothing || tools.opt === nothing ? nothing : tools
    types = (; unconstrained = Vector{Float64}, data = typeof(k.data))
    source(spec, name, types; options...) = cpp_source(spec; name, types, runtime = :portable, options...)
    mktempdir() do dir
        unit = _partition_library(dir, :unit, source(k.unit_log_density, :unit, (; types..., label = Int);
            (static === nothing ? (;) : (; gradient = :unconstrained))...), headers, static)
        shared = _partition_library(dir, :shared, source(k.global_log_density, :shared, types), headers, nothing)
        values = _partition_library(dir, :values, source(k.values, :values, types), headers, nothing)
        try
            for (; data, labels, points) in cases, u in points
                expected = Tuple(native.values(u, data))
                room = map(x -> x isa AbstractArray ? Vector{Float64}(undef, length(x)) : x, expected)
                GC.@preserve u data room begin
                    out, outs = Ref(NaN), Ref(map(_c_output, room))
                    @test _c_entry(Libdl.dlsym(shared, :shared),
                        _c_input((; unconstrained = u, data)), out) == 0
                    @test out[] ≈ native.shared(u, data) rtol = 1e-13 atol = 1e-13
                    @test _c_entry(Libdl.dlsym(values, :values),
                        _c_input((; unconstrained = u, data)), outs) == 0
                    @test all(map((r, o, e) -> isapprox(r isa Vector ? r : o, e; rtol = 1e-13),
                        room, outs[], expected))
                    for label in labels
                        inputs = _c_input((; unconstrained = u, label, data))
                        @test _c_entry(Libdl.dlsym(unit, :unit), inputs, out) == 0
                        @test out[] ≈ native.unit(u, label, data) rtol = 1e-13 atol = 1e-13
                        static === nothing && continue
                        slope = fill(NaN, length(u))
                        @test _c_gradient(Libdl.dlsym(unit, :unit_gradient), inputs, out, slope) == 0
                        value, gradient = native.gradient(u, label, data)
                        @test out[] ≈ value rtol = 1e-13 atol = 1e-13
                        @test slope ≈ gradient rtol = 1e-12 atol = 1e-12
                    end
                    @test _c_entry(Libdl.dlsym(unit, :unit),
                        _c_input((; unconstrained = u, label = unknown, data)), out) != 0
                end
            end
        finally
            foreach(Libdl.dlclose, (unit, shared, values))
        end
    end
    static === nothing &&
        @test_skip "the gradient in C++ needs RK_CPP_ENZYME_PLUGIN and LLVM 21 tools"
end

# One module per kernel serves every data set; it prepares each record once.
function _test_partition_jax(k, native, cases, unknown)
    if !rk_jax_available()
        @test_skip "set RK_JAX_PYTHON to run the kernels in JAX"
        return
    end
    types = (; unconstrained = Vector{Float64}, data = typeof(k.data))
    expected = map(cases) do (; data, labels, points)
        (; data, labels, points = Tuple((; u, unit = [native.unit(u, l, data) for l in labels],
            gradient = Tuple(native.gradient(u, l, data)[2] for l in labels),
            shared = native.shared(u, data), values = Tuple(native.values(u, data))) for u in points))
    end
    mktempdir() do dir
        for (name, spec, types, want) in (
                (:unit, k.unit_log_density, (; types..., label = Int), :unit_log_density),
                (:shared, k.global_log_density, types, :global_log_density),
                (:values, k.values, types, Tuple(k.values.want_names)))
            write(joinpath(dir, "$name.py"), jax_source(spec; name, want, types, data = (:data,)))
        end
        write(joinpath(dir, "inputs.py"), """
            import numpy as np
            unknown = $unknown
            cases = $(_rk_py_input(Tuple(expected)))
            """)
        cp(joinpath(@__DIR__, "jax_partition_kernels.py"), joinpath(dir, "run.py"))
        @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "run.py"))`;
            stdout = stdout, stderr = stderr))
    end
end
