using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme, Distributions
using DifferentiationInterface: AutoEnzyme

# Readers from ReactiveKernels.jl at 11012049e, in
# benchmark/repro_enzyme_generator_const_array_capture.jl. The installed core
# omits the repository's benchmarks. Keep the generator and collection forms
# intact because they give Enzyme different closures to differentiate.
module NativeGeneratorCaptureRepro

struct PublicPrepared{S}
    state::S
end

ordinary_reader(b, x, idx) =
    [b[idx[i], 1] + b[idx[i], 2] * x[i] for i in eachindex(idx)]

native_reader(t, b, f) =
    [b[f.idx[i], 1] + b[f.idx[i], 2] * t.state.x[i] for i in eachindex(f.idx)]

function prepared_reader(b, inputs)
    t = only(inputs)
    native_reader(t, b, only(t.state.fields))
end

typed_reader(b, x, idx) =
    eltype(b)[b[idx[i], 1] + b[idx[i], 2] * x[i] for i in eachindex(idx)]

function inline_collect_reader(b, x, idx)
    values = (b[idx[i], 1] + b[idx[i], 2] * x[i] for i in eachindex(idx))
    @inline collect(values)
end

function loop_reader(b, x, idx)
    out = similar(b, length(idx))
    for i in eachindex(idx)
        out[i] = b[idx[i], 1] + b[idx[i], 2] * x[i]
    end
    out
end

end
const _NGC = NativeGeneratorCaptureRepro

@testset "ordinary array reader native reverse boundary" begin
    u = [-0.2, 0.1, 0.3, -0.1]
    x = [-0.5, 0.0, 0.5, 1.0]
    idx = [1, 1, 2, 2]
    y = [-1.0, 0.1, 1.0, 0.4]
    inputs = [_NGC.PublicPrepared((; x, fields = ((; idx),)))]
    snapshot = deepcopy((u, x, idx, y, only(inputs).state))
    @test isequal((u, x, idx, y, only(inputs).state), snapshot)
    expected_value = -8.21400826563738
    expected_gradient = [-0.15, 1.25, 0.025, 0.975]

    for reader in (:ordinary_reader, :typed_reader, :inline_collect_reader, :loop_reader,
                   :prepared_reader)
        call = reader === :prepared_reader ? :($reader(b, inputs)) : :($reader(b, x, idx))
        body = quote
            b[1:2, 1:2] .~ Normal.(0, 1)
            out = $call
            y .~ Normal.(out, 1)
        end
        data = reader === :prepared_reader ? (; inputs, y) : (; x, idx, y)
        bound = bind_data(lower_rkppl(body, keys(data); mod = _NGC,
            conditioned = (:y,)), data)
        built = build_kernel(bound)
        sampler = prepare_sampler(built, bound, u;
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        @test sampler(u) ≈ expected_value
        for _ in 1:2
            g = zero(u)
            result = try
                sampler_value_and_gradient!(sampler, g, u)
            catch err
                err isa Enzyme.Compiler.EnzymeRuntimeActivityError || rethrow()
                println("UNSUPPORTED PPL ", reader, ": ", nameof(typeof(err)))
                nothing
            end
            if reader in (:ordinary_reader, :prepared_reader, :inline_collect_reader)
                # Valid authored Julia shape awaiting the upstream capability;
                # never an admission refusal or a substitute AD configuration.
                # RKPPL passes `b` as a reshaped view of the sampler
                # coordinates; the inline-collect control differentiates a
                # `Matrix` or a plain view but not a reshaped view
                # (Enzyme 0.13.210 and 0.13.216; decision 0lmzc6p). Enzyme's
                # dogfood repair `const_array_reshape`, which the test
                # environment carries (test/enzyme.toml), differentiates them.
                repaired = isdefined(Enzyme, :has_dogfood_repair) &&
                    Enzyme.has_dogfood_repair(:const_array_reshape)
                @test result !== nothing && result[1] ≈ expected_value &&
                    g ≈ expected_gradient broken = !repaired
            else
                @test result[1] ≈ expected_value
                @test g ≈ expected_gradient
            end
            @test isequal((u, x, idx, y, only(inputs).state), snapshot)
        end
    end
end
