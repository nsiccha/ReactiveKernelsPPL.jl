using Test, ReactiveKernels, ReactiveKernelsPPL

@testset "model readers retain requested data-definition aliases" begin
    source = quote
        left = copy(raw)
        right = left
        total = scale * (sum(left) + 2sum(right))
        location ~ Normal(total, 1)
    end
    data = (;raw=[1.0,2.0],scale=2.0)
    bound = bind_data(lower_rkppl(source,data),data)
    built = build_kernel(bound)
    reader = prepare(built.spec;have=(:left,:right,:scale),want=:total)
    @test Tuple(v.name for v in inputs(reader)) == (:left,:right,:scale)
    state = frozen_values(bound, :right)
    saved = bind_data(bound, data; frozen = state)
    frozen = build_kernel(saved)
    split = prepare(frozen.spec; have = (:left, :right, :scale), want = :total)
    program = kernel_expr(saved, frozen.layout)
    for n in (0,1,7,31)
        x = Float64.(1:n)
        @test reader(x,copy(x),3.0) == 9sum(x)
        @test_throws ArgumentError reader(x,[x;1.0],3.0)
        residual = prepare(built.spec;have=(:left,:right,:scale),want=:total,
            bound=(;left=x))
        @test residual(copy(x),3.0) == 9sum(x)
        batch = vectorize(residual;batched=:scale,reuse=true,
            schedule=NativeScheduling(workers=1,chunk_size=2))
        @test batch(copy(x),[2.0,3.0]) == [6sum(x),9sum(x)]
        # A frozen alias has its own length. Both readers keep the same
        # program as their inputs shrink, disappear or grow.
        b = bind_data(saved, (; raw = x, scale = 3.0))
        expected = 3(sum(x) + 2sum(data.raw))
        @test split(x, data.raw, 3.0) == expected
        @test Base.invokelatest(prepare_query(built, b, (:total,)), [0.0]) == (expected,)
        @test ReactiveKernelsPPL._program_identity(kernel_expr(b, assign_layout(b))) ==
            ReactiveKernelsPPL._program_identity(program)
        @test x == Float64.(1:n)
    end
end
