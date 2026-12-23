using ReactiveKernels, ReactiveKernelsPPL, Test
using ReactiveKernelsJAX
isdefined(@__MODULE__, :_INDEXED_MODEL) || include("indexed_value_fixture.jl")
isdefined(@__MODULE__, :rk_jax_available) ||
    include(joinpath(pkgdir(ReactiveKernels), "test", "jax_python.jl"))

# Exercise the public handoff, including an entry_data call before export.
function _indexed_export(q)
    binding = entry_data(q)
    source = jax_source(q)
    @test source isa ReactiveKernels.JAXSource
    inputs = ReactiveKernels.jax_data_inputs(source)
    raw = (; (Symbol(k) => binding[n] for (k, n) in inputs)...)
    @test only(f for f in source.functions if f.name == "indexed_value").inputs[1:2] ==
        ["x" => Vector{Float64}, "row" => Int]
    (; source, raw)
end

@testset "JAX indexed values use the prepared query's binding" begin
    rows = [[1, 2], [2, 1], [2, 2]]
    f = _indexed_fixture(4; rows)
    scalar, scalar_pb = _indexed_queries(f, :offset, 1.0)
    vector, vector_pb = _indexed_queries(f, :coefficients, zeros(2))
    empty_query, empty_pb = _indexed_queries(f, :offset, 1.0, Int[])
    f.base .= 99
    f.selected .= 1
    s, v, e = _indexed_export.((scalar, vector, empty_query))
    @test s.source.text == e.source.text
    # A changed packed dimension, plate size and base are runtime data.
    g = _indexed_fixture(512; rows=reverse(rows))
    g.base[2] = 3.125
    changed = prepare_query(g.built, g.model, indexed_value(:coefficients);
        g.base, coordinates=g.selected, locality=:error)
    more = _indexed_export(changed)
    @test more.source.text == v.source.text
    x = [0.25, -0.75]
    @test scalar(x, 1) == 1.75
    @test vector(x, 2) == [-0.5, 1.75]
    @test changed(x, 2) == [-0.5, 3.375]
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "scalar.py"), s.source)
            write(joinpath(dir, "vector.py"), v.source)
            function reference(q, pb, point, seed)
                Tuple((q(point, i), ad_pullback(pb, seed, point, i)) for i in 1:3)
            end
            cases = ((s.raw, x, 1.0, reference(scalar, scalar_pb, x, 1.0)),
                     (v.raw, x, [0.3, 0.7], reference(vector, vector_pb, x, [0.3, 0.7])),
                     (e.raw, Float64[], 1.0, reference(empty_query, empty_pb, Float64[], 1.0)))
            write(joinpath(dir, "cases.py"), """
                import numpy as np
                cases = $(_rk_py_input(cases))
                changed = $(_rk_py_input(more.raw))
                expected = $(_rk_py_input([changed(x, i) for i in eachindex(rows)]))
                """)
            cp(joinpath(@__DIR__, "jax_indexed_value.py"), joinpath(dir, "run.py"))
            @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "run.py"))`;
                stdout = stdout, stderr = stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON to run indexed query parity"
    end
end

function _check_indexed_branch(model, cases, check)
    # A legal data key that Python cannot use as a parameter name.
    m = model(; class=[1, -1]) | (; y=0.1)
    q = prepare_query(build_kernel(m), m, indexed_value(:guarded);
        base=[0.0], coordinates=[1], discrete=(; k=2), locality=:error)
    for (a, row, expected) in cases
        @test q([a], row) == expected
    end
    out = _indexed_export(q)
    if rk_jax_available()
        mktempdir() do dir
            write(joinpath(dir, "guarded.py"), out.source)
            write(joinpath(dir, "check.py"), """
                import numpy as np
                import jax
                import guarded
                raw = $(_rk_py_input(out.raw))
                cases = $(_rk_py_input(cases))
                """ * check)
            @test success(pipeline(`$RK_JAX_PYTHON $(joinpath(dir, "check.py"))`;
                stdout = stdout, stderr = stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON to run guarded indexed query parity"
    end
end

@testset "JAX indexed rows keep lazy arithmetic and fixed integer parameters" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        k ~ DiscreteUniform(1, 3)
        @plate for i in eachindex(class)
            guarded[i] = class[i] > 0 ? 1.0 / (a + k) + k : 1.0 / (a - k) + k
        end
        y ~ Normal(a + k, 1)
    end
    # The unselected arm divides by zero in both examples.
    _check_indexed_branch(model, ((2.0, 1, 2.25), (-2.0, 2, 1.75)), """
        p = guarded.prepare_data(**raw)
        run = jax.jit(jax.value_and_grad(guarded.indexed_value))
        for x, row, expected in cases:
            value, grad = run(np.array([x]), row, **p)
            np.testing.assert_allclose(value, expected)
            np.testing.assert_allclose(grad, [-1/16])
        """)
end

@testset "JAX indexed values refuse checks over unrequested rows" begin
    model = @rkppl begin
        a ~ Normal(0, 1)
        k ~ DiscreteUniform(1, 3)
        @plate for i in eachindex(class)
            guarded[i] = class[i] > 0 ? sqrt(a) + k : sqrt(-a) + k
        end
        y ~ Normal(a + k, 1)
    end
    _check_indexed_branch(model, ((4.0, 1, 4.0), (-9.0, 2, 5.0)), """
        with np.testing.assert_raises_regex(NotImplementedError, "row-local"):
            guarded.prepare_data(**raw)
        """)
end
