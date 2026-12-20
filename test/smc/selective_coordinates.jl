using ReactiveKernelsPPL, Serialization, Test
using LogDensityProblems, SequentialMonteCarlo, WarmupHMC  # load the sampler extension
import ReactiveKernelsPPL as PPL

function bounded_coordinates(n, width; definition=:(m+width))
    source=quote
        m ~ Normal(0,1)
        hi = $definition
        z[1:nb] .~ Uniform.(m,hi)
        y .~ Normal.(z[block],1)
    end
    data=(;nb=n,width,block=[1],y=[0.2])
    plan=bind_data(lower_rkppl(source,data;conditioned=(:y,)),data)
    PPL._smc_coordinate_records(build_kernel(plan).layout)
end

function event_coordinates(events, width, family, orientation)
    lhs = orientation === :rows ? :(eachrow(z[1:nb,1:width])) :
        :(eachcol(z[1:width,1:nb]))
    prior = family === :simplex ? :(Dirichlet(ones(width))) :
        :(Ordered(Normal(0,1),$width))
    source = quote
        $lhs .~ $prior
        y .~ Normal.(z[1,1],1)
    end
    data=(;nb=events,width,y=[0.2])
    bound=bind_data(lower_rkppl(source,data;conditioned=(:y,)),data)
    PPL._smc_coordinate_records(build_kernel(bound).layout)
end

@testset "Independent coupled events retain their shape across growth" begin
    for family in (:simplex,:ordered), orientation in (:rows,:cols)
        old=event_coordinates(2,3,family,orientation)
        grown=event_coordinates(3,3,family,orientation)
        matched=PPL._smc_match_coordinates(old,grown)
        @test sort(filter(!iszero,matched.old))==collect(eachindex(old))
        @test length(matched.fresh)==(family===:simplex ? 2 : 3)
        @test_throws ArgumentError PPL._smc_match_coordinates(old,
            event_coordinates(2,4,family,orientation))
    end
    function lkj_coordinates(events, width, uplo)
        source=quote
            @plate for k in levels(s)
                L[k] ~ LKJCholesky($width,2.0,$uplo)
            end
            @plate for i in eachindex(y)
                y[i] ~ Normal(sum(L[block[i]]),1)
            end
        end
        data=(;s=collect(1:events),block=[1],y=[0.2])
        bound=bind_data(lower_rkppl(source,data;conditioned=(:y,)),data)
        PPL._smc_coordinate_records(build_kernel(bound).layout)
    end
    for uplo in ('L','U')
        old=lkj_coordinates(2,3,uplo)
        grown=lkj_coordinates(3,3,uplo)
        matched=PPL._smc_match_coordinates(old,grown)
        @test sort(filter(!iszero,matched.old))==collect(eachindex(old))
        @test length(matched.fresh)==3
        @test_throws ArgumentError PPL._smc_match_coordinates(old,
            lkj_coordinates(2,4,uplo))
    end
end

@testset "Carried coordinates retain their transform meaning" begin
    old=bounded_coordinates(2,2.0)
    grown=bounded_coordinates(3,2.0)
    matched=PPL._smc_match_coordinates(old,grown)
    @test matched.old==[1,2,3,0]
    @test matched.fresh==[4]
    @test_throws ArgumentError PPL._smc_match_coordinates(old,bounded_coordinates(2,3.0))
    @test_throws ArgumentError PPL._smc_match_coordinates(old,
        bounded_coordinates(2,2.0;definition=:(2m+width)))
end

@testset "Independent external scalar plates may grow" begin
    function coordinates(n)
        sampling=(;rhs=:(ScalarLaw(0,1)),broadcast=true,constructor_broadcast=true)
        entry=PPL.LayoutEntry(:external_plate,nothing,:z,
            [Symbol(:z,".",i) for i in 1:n],1,n,:external,NaN,NaN,
            Int[],PPL.LayoutEntry[],sampling)
        PPL._smc_coordinate_records(PPL.LayoutTable([entry],n))
    end
    matched=PPL._smc_match_coordinates(coordinates(2),coordinates(3))
    @test matched.old==[1,2,0]
    @test matched.fresh==[3]
end

# A captured reference is one lowering's lexical slot: a rebuilt model has its
# own, and so has a record read back from disk. The frame names what it reads.
module CapturedCoordinates
using ReactiveKernelsPPL
struct Located{T}
    location::T
end
copied(u, shape, location) = copy(u)
nojac(u, shape, location) = 0.0
ReactiveKernelsPPL.sampling_logdensity(d::Located, x) = -sum(abs2, x .- d.location)/2
ReactiveKernelsPPL.sampling_geometry(::Type{Located}, args, shape) =
    ParameterGeometry(shape, :(length($(args[1]))); support=:real,
        constrain=copied, unconstrain=copied, logjac=nojac)
double(x) = 2 .* x
triple(x) = 3 .* x
end
@testset "A rebuilt model with captured bindings keeps its coordinates" begin
    C = CapturedCoordinates
    EXT = Base.get_extension(ReactiveKernelsPPL, :ReactiveKernelsPPLSMCExt)
    plus(k) = x -> abs.(x) .+ k
    function coordinates(source, bindings; data=(; y=[0.2]))
        model = RKPPLModel(source; mod=@__MODULE__, bindings)
        plan = bind_data(lower_rkppl(model, data; conditioned=(:y,)), data)
        built = build_kernel(plan)
        (; records=PPL._smc_coordinate_records(built.layout), layout=EXT._layout(built.layout),
            program=PPL._smc_program_id(built.program))
    end
    # A signature is a copy, and a checkpoint reads it back from disk.
    function reread(records)
        io = IOBuffer()
        serialize(io, deepcopy(records))
        deserialize(seekstart(io))
    end
    carries(old, new) = all(!iszero, PPL._smc_match_coordinates(old.records, new.records).old)

    law(argument) = quote
        a[1:2] ~ Located($argument)
        y .~ Normal.(a[1] + a[2], 1)
    end
    bound = quote
        m ~ Normal(0, 1)
        top = m + plus(m)
        z ~ Uniform(m, top)
        y .~ Normal.(z, 1)
    end
    cell = quote
        @plate for i in eachindex(y)
            L[i] ~ LKJCholesky(K[i], plus(2.0))
            y[i] ~ Normal(sum(L[i]), 1)
        end
    end
    elementwise = quote
        m ~ Normal(0, 1)
        top = m .+ above.(m .* x)
        z[1:2] .~ Uniform.(m, top)
        y .~ Normal.(z, 1)
    end
    # Each build has its own closure over its own array.
    above(k) = x -> abs(x) + k[1]
    shifted(k) = x -> x .+ k
    ragged = (; K=[2, 3], y=[0.1, 0.2])
    cases = (
        "law, function and closure" =>
            () -> coordinates(law(:(f(plus(zeros(2))))), (; C.Located, f=C.double, plus=plus(1.0))),
        "law, closure over an array" =>
            () -> coordinates(law(:(shift(zeros(2)))), (; C.Located, shift=shifted([0.5, 1.0]))),
        "transform bound" => () -> coordinates(bound, (; plus=plus(1.0))),
        "elementwise transform bound" => () -> coordinates(elementwise,
            (; above=above([1.0])); data=(; x=[0.1, 0.2], y=[0.2, 0.3])),
        "plate cell argument" => () -> coordinates(cell, (; plus=plus(1.0)); data=ragged))
    @testset "$name" for (name, build) in cases
        records = build()
        @test carries(records, build())
        @test carries(reread(records), records)
        @test EXT._same(reread(records), build())
    end

    # What the frame can tell apart stays apart.
    both = (; C.Located, f=C.double, g=plus(1.0), h=plus(1.0))
    base = coordinates(law(:(f(g(h(zeros(2)))))), both)
    named = coordinates(law(:(f(g(h(zeros(2)))))), merge(both, (; f=C.triple)))
    swapped = coordinates(law(:(f(h(g(zeros(2)))))), both)
    @test_throws "changed its transform" PPL._smc_match_coordinates(base.records, named.records)
    @test_throws "changed its transform" PPL._smc_match_coordinates(base.records, swapped.records)
    # A closed-over value and another closure's type are part of the program.
    moved(g) = coordinates(law(:(f(g(h(zeros(2)))))), merge(both, (; g))).program
    @test EXT._same(base.program, moved(plus(1.0)))
    @test !EXT._same(base.program, moved(plus(2.0)))
    @test !EXT._same(base.program, moved(shifted([1.0, 1.0])))
end
