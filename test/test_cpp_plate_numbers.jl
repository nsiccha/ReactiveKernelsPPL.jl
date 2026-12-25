module CppPlateNumbers

using Test, Libdl, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsCpp

# A plate's observations read a number every index shares, such as the mean of
# `y[i] ~ Normal(mu, 1)`, through `_ppl_range_values(mu, rows)`. No C++ entry of
# such a model was written: the method for a number had no recorded source (snag
# `cpp-source-of-a-a3a5f5e9`).

const Y = [0.1, -0.2, 0.4, 1.3, -0.7]
const HIT = [1, 0, 1, 1, 0]

const MODELS = (
    (:mean, Y, @rkppl begin
        mu ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(mu, 1)
        end
    end),
    (:mean_scale, Y, @rkppl begin
        mu ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(mu, s)
        end
    end),
    (:vector_mean, Y, @rkppl begin
        a ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            m[i] = a + 0.1 * i
        end
        @plate for i in eachindex(y)
            y[i] ~ Normal(m[i], s)
        end
    end),
    (:rows, Y, @rkppl begin
        mu ~ Normal(0, 1)
        @plate for i in 2:length(y)
            y[i] ~ Normal(mu, 1)
        end
    end),
    (:laplace, Y, @rkppl begin
        mu ~ Normal(0, 1)
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] ~ Laplace(mu, s)
        end
    end),
    (:link, HIT, @rkppl begin
        eta ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Bernoulli(logistic(eta))
        end
    end),
)
const WANTS = (:sampler, :likelihood)

# Status and value of the compiled `entry` at `u`. An entry also takes what
# binding computed, such as the rows a plate reads, so its own list of inputs
# gives the arguments: a vector is a pointer and a length.
function call_entry(f, entry, u, data)
    types, arguments = Any[], Any[]
    for input in entry.inputs
        x = convert(input.T, input.port === :unconstrained ? u : data[input.port])
        x isa Vector ? push!(types, Ptr{eltype(x)}, Int64) : push!(types, input.T)
        x isa Vector ? push!(arguments, x, length(x)) : push!(arguments, x)
    end
    value = Ref(NaN)
    status = @eval ccall($f, Cint, ($(types...), Ref{Cdouble}), $(arguments...), $value)
    status, value[]
end

@testset "C++ entries of a plate that reads a number" begin
    cases = map(MODELS) do (label, column, model)
        bindings = [model() | (; y = column[1:n]) for n in (3, 5)]
        builts = map(build_kernel, bindings)
        entries = map(WANTS) do want
            written = [cpp_entry(k, b; want, name = Symbol(label, :_, want))
                       for (k, b) in zip(builts, bindings)]
            # One source serves every number of observations.
            @test allequal(entry.source for entry in written)
            first(written)
        end
        (; bindings, builts, entries)
    end

    compiler = Sys.which("c++")
    if compiler === nothing
        @test_skip "a C++17 compiler is needed to call the emitted entries"
    else
        mktempdir() do dir
            file, library = joinpath(dir, "numbers.cpp"), joinpath(dir, "numbers." * Libdl.dlext)
            write(file, join((entry.source for case in cases for entry in case.entries), "\n"))
            run(`$compiler -std=c++17 -O1 -fPIC -shared -fno-exceptions $file -o $library`)
            Libdl.dlopen(library) do handle
                for (; bindings, builts, entries) in cases, (k, b) in zip(builts, bindings)
                    data, n = entry_data(k, b), k.layout.total
                    for (want, entry) in zip(WANTS, entries), u in ([0.3 - 0.2i for i in 1:n], zeros(n))
                        status, value = call_entry(Libdl.dlsym(handle, entry.name), entry, u, data)
                        @test status == 0
                        @test value ≈ prepare_query(k, b, want)(u) rtol = 1e-13
                    end
                end
            end
        end
    end
end
end
