module JAXCaptureTests
using ReactiveKernels, ReactiveKernelsPPL, Test
using ReactiveKernelsJAX
include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

# A module lookup under the original spelling would select this function.
transform(x) = -x
@kernel twice(x) = begin
    result = x .+ x
    return result
end
increment(x) = x .+ 1
const helper = compile_helper(:(add_one(x) = x .+ 1); mod = @__MODULE__)

function program(parent, child)
    piece = RKPPLSubmodel(:(piece(v) = begin
        z = transform(v)
        return z
    end); mod = @__MODULE__, bindings = (; transform = child))
    RKPPLModel(quote
        w = transform(x)
        s ~ piece(w)
        a ~ Normal(0, 1)
        y .~ Normal.(a .+ s, 1)
    end; mod = @__MODULE__, bindings = (; transform = parent, piece))
end

function check_density(src, built, plan, data, predictor)
    inputs = last.(ReactiveKernels.jax_data_inputs(src))
    @test Set(inputs) == Set(keys(data))
    @test occursin("UNTRANSLATED = {}", src.text)
    @test !occursin("rkppl_capture", src.text)
    if rk_jax_available()
        native = prepare_query(built, plan, :sampler)
        u = [0.25]
        args = Tuple(data[nm] for nm in inputs)
        out = rk_jax_evaluate(src, :log_density, (u, args...); prepare = true, grad = true)
        @test out.value ≈ native(u)
        @test out.grad ≈ [sum(data.y .- predictor .- u[1]) - u[1]]
    else
        @test_skip "RK_JAX_PYTHON names no Python with jax"
    end
end

@testset "JAX computes data with each definition's own bindings" begin
    model = program(twice, increment)
    other = program(helper, twice)
    for (m, offset) in ((model, 1), (other, 2), (model, 1))
        texts = String[]
        for n in (0, 3, 21)
            x = collect(1.0:n)
            data = (; x, y = x ./ 2)
            plan = m() | data
            built = build_kernel(plan)
            src = jax_source(built, plan)
            push!(texts, src.text)
            check_density(src, built, plan, data, 2 .* x .+ offset)
        end
        @test allequal(texts)
    end
end

const calls = Ref(0)
function opaque(x)
    calls[] += 1
    sum(abs2, x) + 0.5
end
@testset "JAX takes the result of an opaque helper" begin
    model = RKPPLModel(quote
        calibration = transform(x)
        scaled = x ./ calibration
        a ~ Normal(0, 1)
        y .~ Normal.(a .+ scaled, 1)
    end; mod = @__MODULE__, bindings = (; transform = opaque))
    plan = model() | (; x = [1.0, 2.0], y = [0.1, 0.2])
    built = build_kernel(plan)
    src = jax_source(built, plan)
    @test occursin("UNTRANSLATED = {\"calibration\":", src.text)
    @test Set(last.(ReactiveKernels.jax_data_inputs(src))) == Set((:x, :calibration, :y))
    @test !occursin("rkppl_capture", src.text)
    before = calls[]
    @test frozen_values(plan, :calibration).values.calibration ≈ 5.5
    @test calls[] == before
end

@testset "One helper serves both the data and the density" begin
    model = RKPPLModel(quote
        a ~ Normal(0, 1)
        w = transform.(x) .+ transform(a)
        y .~ Normal.(w, 1)
    end; mod = @__MODULE__, bindings = (; transform = increment))
    data = (; x = [1.0, 2.0], y = [0.1, 0.2])
    plan = model() | data
    built = build_kernel(plan)
    check_density(jax_source(built, plan), built, plan, data, data.x .+ 2)
    cells = (a = (location = 0.0, log_scale = 0.0, target = 0.0),)
    chart = jax_source(built, plan; cells)
    @test Set(last.(ReactiveKernels.jax_data_inputs(chart))) == Set(keys(data))
    @test !occursin("rkppl_capture", chart.text)
end

@testset "A numeric binding stays an input" begin
    function source(shift)
        model = RKPPLModel(quote
            w = transform(x .+ shift)
            a ~ Normal(0, 1)
            y .~ Normal.(w .+ a, 1)
        end; mod = @__MODULE__, bindings = (; transform = increment, shift))
        plan = model() | (; x = [1.0, 2.0], y = [0.1, 0.2])
        src = jax_source(build_kernel(plan), plan)
        inputs = last.(ReactiveKernels.jax_data_inputs(src))
        @test length(inputs) == 3
        @test bound_inputs(plan)[only(setdiff(inputs, (:x, :y)))] === shift
        src.text
    end
    @test source(2.4) == source(3.1)
    @test source([2.4, 0.0]) == source([3.1, 0.1])
end
end
