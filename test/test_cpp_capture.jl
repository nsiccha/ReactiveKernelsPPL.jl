module CppCaptureTests
using ReactiveKernels, ReactiveKernelsPPL, Test, Libdl
using ReactiveKernelsCpp
using ReactiveKernels: cpp_source, cpp_header
import ReactiveKernels as RK

# A function a model gets through `bindings` is translated where the program
# calls it, as a module's function is: no C++ entry takes it as an input
# (snag `cpp-export-of-ca-d90ae258`). Before, every entry took it under its
# private port `##rkppl_capture_<n>_<name>`, which the C ABI refuses.

effective_lower(x) = x .- 0.5
const helper = compile_helper(:(add_one(x) = x .+ 1); mod = @__MODULE__)

# `lower` is read by a data-only definition (the data entry computes `lo`) and
# by the density.
captured(f) = RKPPLModel(quote
    lo = lower(x)
    a ~ Normal(0, 1)
    y .~ Normal.(a .+ lo .+ lower(a), 1)
end; mod = @__MODULE__, bindings = (; lower = f))
visible() = RKPPLModel(quote
    lo = effective_lower(x)
    a ~ Normal(0, 1)
    y .~ Normal.(a .+ lo .+ effective_lower(a), 1)
end; mod = @__MODULE__)

data(n) = (; x = collect(range(1.0, 2.0; length = n)), y = collect(range(0.1, 0.9; length = n)))

# Choose the inputs only after adding a result that reads both a parameter
# and a data-only definition. The same graph can also take lo directly.
@kernel summarize(a::Float64, lo::AbstractVector{Float64}) = total = sum(a .+ lo)

@testset "Full export graph and binding" begin
    plan = visible()() | data(3)
    built = build_kernel(plan)
    @test export_spec(built, plan) === built.spec
    prior = @rkppl begin
        a ~ Normal(0, 1)
    end
    prior_build = build_kernel(prior)
    @test export_spec(prior_build, prior) === prior_build.spec
    @test export_spec(prior_build, prior()) === prior_build.spec
    # As for cpp_entry, the build must describe the bound program.
    unbound = lower_rkppl(visible(), data(3); conditioned = (:y,))
    @test_throws ContractValidationError export_spec(built, unbound)
    @test_throws ContractValidationError export_spec(built, captured(effective_lower)() | data(3))

    for shift in (0.25, [0.25, 0.5, 0.75])
        model = RKPPLModel(quote
            lo = lower(x .+ shift)
            a ~ Normal(0, 1)
            y .~ Normal.(a .+ lo, 1)
        end; mod = @__MODULE__, bindings = (; lower = effective_lower, shift))
        p = model() | data(3)
        spec = export_spec(build_kernel(p), p)
        # A scalar can also appear under the name its bound copy supplies.
        raw = entry_data(p; derived = false)
        name = only(setdiff(keys(raw), (:x, :y)))
        ports = Dict(caller => input for (input, caller) in bound_value_inputs(p))
        port = get(ports, name, name)
        @test bound_inputs(p)[port] == shift
        prepared = RK.prepare(spec; have = (:x, port), want = :lo)
        x = data(3).x
        @test prepared(x, shift .* 2) ≈ effective_lower(x .+ shift .* 2)
    end
end

@testset "C++ entries bind captured functions" begin
    for (label, model, f) in (("plain function", captured(effective_lower), effective_lower),
                              ("compiled helper", captured(helper), helper))
        plan = model() | data(3)
        built = build_kernel(plan)
        control = visible()() | data(3)
        control_built = build_kernel(control)
        for want in (:data, :sampler)
            entry = cpp_entry(built, plan; want, name = :cap)
            @test !occursin("rkppl_capture", entry.source)
            @test cpp_header(entry) == cpp_header(cpp_entry(control_built, control; want, name = :cap))
        end
        @test keys(entry_data(built, plan)) == (:x, :y, :lo)
        @test keys(entry_data(plan; derived = false)) == (:x, :y)
        @test entry_data(built, plan; derived = false) == data(3)
        @test keys(entry_data(plan; derived = :binding)) == (:x, :y, :lo)

        # The kernel `cpp_entry` translates reads the data record alone.
        u = [0.3]
        k = entry_kernel(built, plan)
        @test ReactiveKernels.prepare(k)(u, entry_data(built, plan)) ≈ prepare_query(built, plan, :sampler)(u)

        spec = export_spec(built, plan)
        graph = RK.compose(spec, summarize)
        have, want = (:unconstrained, :x), :total
        RK.plan(graph; have, want)
        cut = RK.extract(graph; have, want)
        batch = RK.vectorize(cut; batched = :unconstrained)
        supplied = RK.prepare(graph; have = (:unconstrained, :lo), want)
        for n in (3, 5)
            x = data(n).x
            @test batch([0.3 -1.2], x) ≈ [sum(a .+ f(x)) for a in (0.3, -1.2)]
            @test supplied(u, x) ≈ sum(u[1] .+ x)
        end
        # Native Julia still receives the helper through the bound inputs.
        fixed = bound_inputs(plan)
        call = only(k for (k, v) in pairs(fixed) if v === f)
        @test haskey(built.spec.ports, call) && !haskey(spec.ports, call)
        native = RK.prepare(built.spec; have = (:x, call), want = :lo)
        @test native(fixed.x, f) ≈ f(fixed.x)
        reader = cpp_entry(cut; name = :cap_total, types = (Vector{Float64}, Vector{Float64}))
        @test !occursin("rkppl_capture", reader.source)

        compiler = Sys.which("c++")
        if compiler === nothing
            @test_skip "a C++17 compiler is needed to call the emitted entries"
            continue
        end
        source = join((cpp_source(built, plan; want = :data, name = :cap_data),
                       cpp_source(built, plan; want = :sampler, name = :cap_lp),
                       reader.source), "\n")
        mktempdir() do dir
            file, library = joinpath(dir, "cap.cpp"), joinpath(dir, "cap." * Libdl.dlext)
            write(file, source)
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            handle = Libdl.dlopen(library)
            try
                for n in (3, 5)
                    b = model() | data(n)
                    d = entry_data(b; derived = false)
                    lo, len = zeros(n), Ref{Int64}(0)
                    @test ccall(Libdl.dlsym(handle, :cap_data), Cint,
                        (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Int64}),
                        d.x, n, d.y, n, lo, n, len) == 0
                    @test len[] == n
                    @test lo ≈ f(d.x) rtol = 1e-14
                    @test lo ≈ entry_data(b).lo rtol = 1e-14
                    for u in ([0.3], [-1.2])
                        out = Ref(0.0)
                        @test ccall(Libdl.dlsym(handle, :cap_total), Cint,
                            (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ref{Cdouble}),
                            u, 1, d.x, n, out) == 0
                        @test out[] ≈ sum(u[1] .+ f(d.x)) rtol = 1e-12
                        @test ccall(Libdl.dlsym(handle, :cap_lp), Cint,
                            (Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64, Ptr{Cdouble}, Int64,
                             Ptr{Cdouble}, Int64, Ref{Cdouble}),
                            u, 1, d.x, n, d.y, n, lo, n, out) == 0
                        @test out[] ≈ prepare_query(build_kernel(b), b, :sampler)(u) rtol = 1e-12
                    end
                end
            finally
                Libdl.dlclose(handle)
            end
        end
    end
end
end
