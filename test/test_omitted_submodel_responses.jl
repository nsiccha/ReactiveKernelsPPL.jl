module OmittedSubmodelResponses

using Test, Random, Distributions, ReactiveKernels, ReactiveKernelsPPL

@rkppl sensor(mu, reading) = begin
    z ~ Normal(mu, 1)
    reading ~ Normal(z, 1)
    return z
end

@rkppl measurement(mu, reading) = begin
    reading ~ Normal(mu, 1)
    return reading
end

@testset "A repeated call can return its response argument" begin
    model = @rkppl begin
        @plate for i in eachindex(x)
            members[i] ~ measurement(x[i], y[i])
            doubled[i] = 2 * members[i]
        end
    end
    data = (; x=[0.1, 0.7])
    design = bind_data(lower_rkppl(model, data; conditioned=()), data)
    q = prepare_generated(design, (:y, :doubled))
    rng = Xoshiro(23)
    y = [rand(rng, Normal(mu, 1)) for mu in data.x]
    @test q((;), Xoshiro(23)) == (; y, doubled=2 .* y)

    invalid = @rkppl begin
        @plate for i in eachindex(x)
            members[i] ~ measurement(x[i], y[1])
        end
    end
    @test_throws SurfaceLoweringError lower_rkppl(invalid, data; conditioned=())
end

@testset "An omitted response through a submodel has the inlined role" begin
    model = @rkppl begin
        member ~ sensor(mu, y)
    end
    data = (; mu=0.25)
    path = Symbol("member.z")
    for (source, kwargs) in ((model, (;)), (model.ast, (; mod=@__MODULE__)))
        lower(columns, observed) = bind_data(lower_rkppl(source, columns;
            conditioned=observed, kwargs...), columns)
        design = lower(data, ())
        @test isempty(authored_roles(design).observed)
        @test path in authored_roles(design).generated
        @test :y in authored_roles(design).generated
        @test assign_layout(design).total == 0
        rng = Xoshiro(17)
        z = rand(rng, Normal(data.mu, 1))
        @test prepare_generated(design, (path,))((;), Xoshiro(17)) == (; member=(; z))
        @test prepare_generated(design, (:y,))((;), Xoshiro(17)).y == rand(rng, Normal(z, 1))
        for columns in (data, (; data..., y=0.5))
            fit = lower(columns, (:y,))
            @test authored_roles(fit).observed == [:y]
            @test path in authored_roles(fit).fitted
            @test assign_layout(fit).total == 1
        end
    end
end

@rkppl group(g, mu, rows) = begin
    z[1:length(g)] .~ Normal.(mu, 1)
    loc = z
    @plate for j in eachindex(rows)
        rows[j] ~ Normal(loc[j], 1)
    end
    return loc
end

@testset "A selected member draw never needs the omitted response's own axis" begin
    model = @rkppl begin
        center ~ Normal(0, 1)
        @plate for i in eachindex(groups)
            members[i] ~ group(groups[i], center, outcomes[i])
        end
    end
    path = Symbol("members.z")
    for n in (2, 17, 0)
        groups = [collect(1:mod(i, 4)) for i in 1:n]
        data = (; groups)
        design = bind_data(lower_rkppl(model, data; conditioned=()), data)
        @test isempty(authored_roles(design).observed)
        @test path in authored_roles(design).generated
        @test assign_layout(design).total == 0
        q = prepare_generated(design, (path,))
        rng = Xoshiro(39)
        expected = [[rand(rng, Normal(1.75, 1)) for _ in g] for g in groups]
        @test q((; center=1.75), Xoshiro(39)) == (; members=(; z=expected))
    end
end

@rkppl readings(mu, values) = begin
    offset ~ Normal(0, 1)
    values .~ Normal.(mu .+ offset, 1)
    return offset
end

@testset "An omitted broadcast response keeps its argument name" begin
    model = @rkppl begin
        member ~ readings(x, y)
    end
    data = (; x=[0.1, -0.5])
    design = bind_data(lower_rkppl(model, data; conditioned=()), data)
    @test :y in authored_roles(design).generated
    q = prepare_generated(design, (:y,))
    rng = Xoshiro(79)
    offset = rand(rng, Normal(0, 1))
    @test q((;), Xoshiro(79)).y == [rand(rng, Normal(mu+offset, 1)) for mu in data.x]
end

@testset "Repeated local effects follow the caller's conditioning" begin
    model = @rkppl begin
        @plate for i in eachindex(x)
            members[i] ~ sensor(x[i], y[i])
        end
    end
    x = [0.0, 0.1]
    data = (; x, y=[1.0, 2.0])
    path = Symbol("members.z")
    plan(cols, names) = bind_data(lower_rkppl(model, cols; conditioned=names), cols)
    observed = plan(data, (:y,))
    heldout = plan((; x), (:y,))
    @test authored_roles(heldout) == authored_roles(observed)
    @test path in authored_roles(heldout).fitted
    @test assign_layout(heldout).total == assign_layout(observed).total == length(x)
    @test_throws SurfaceLoweringError plan(data, ())

    design = plan((; x), ())
    @test path in authored_roles(design).generated
    q = prepare_generated(design, (path,))
    rng = Xoshiro(1)
    @test q((;), Xoshiro(1)).members.z == [rand(rng, Normal(mu, 1)) for mu in x]
end

end
