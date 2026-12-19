using Test, ReactiveKernels, ReactiveKernelsPPL, Enzyme

module DensityCellLaw
using ReactiveKernelsPPL
# `Joint`'s logjac ignores the cell view. `BranchJoint`'s reads it only in a
# branch that a positive scale never takes, so its Jacobian is zero as well.
struct Joint{M,S}
    mean::M
    scale::S
end
struct BranchJoint{M,S}
    mean::M
    scale::S
end
@inline ReactiveKernelsPPL.sampling_logdensity(d::Union{Joint,BranchJoint}, x) =
    sum(-0.5log(2pi) - log(d.scale) - 0.5*((x[i] - d.mean[i])/d.scale)^2
        for i in eachindex(x); init = 0.0)
geometry(args, logjac) =
    ParameterGeometry((:(length($(args[1]))),), :(length($(args[1])));
        support = :real,
        constrain = (u, shape, args...) -> collect(u),
        unconstrain = (x, shape, args...) -> collect(x),
        logjac)
ReactiveKernelsPPL.sampling_geometry(::Type{Joint}, args, shape) =
    geometry(args, (u, shape, args...) -> 0.0)
ReactiveKernelsPPL.sampling_geometry(::Type{BranchJoint}, args, shape) =
    geometry(args, (u, shape, mean, scale) -> scale > 0 ? 0.0 : sum(u))
end

@testset "one authored joint factor per ragged cell" begin
    model = @rkppl begin
        scale ~ Exponential(1.4)
        @plate for i in eachindex(means)
            z[i] ~ DensityCellLaw.Joint(means[i], scale)
            seen[i] .~ Normal.(z[i], 1.0)
        end
    end
    emitted, reads = Int[], Int[]
    nodes(x) = x isa Expr ? 1 + sum(nodes, x.args; init = 0) : 1
    for J in (3, 103)
        means = [[0.2sin(i+j) for j in 1:mod1(i, 3)] for i in 1:J]
        # Each cell's observation reads its `z[i]`, so `z` and `scale` are
        # coordinates. The catalogue holds no event of an observation.
        seen = [fill(0.5, length(m)) for m in means]
        plan = model(; means) | (; seen)
        built = build_kernel(plan)
        u = [0.2sin(i) for i in 1:built.layout.total]
        catalogue = density_factors(built, plan)
        @test length(select_factors(catalogue; kind = :prior, site = :z)) == J
        selected = select_factors(catalogue; kind = :prior, site = :z, entries = 2)
        names = coordinate_names(built.layout)
        support = findall(n -> n in (:scale, Symbol("z.2.1"), Symbol("z.2.2")), names)
        @test factor_coordinates(selected) == findall(n -> n in
            (Symbol("z.2.1"), Symbol("z.2.2")), names)
        reference = point -> begin
            nt = constrain(built.layout, point)
            sum(-0.5log(2pi) - log(nt.scale) - 0.5*((nt.z[2][i]-means[2][i])/nt.scale)^2
                for i in eachindex(means[2]))
        end
        prior = _check_density_structure(built, plan, selected, u, support, reference)
        with_jacobian = select_factors(catalogue; site = :z, entries = 2)
        _check_density_structure(built, plan, with_jacobian, u, support, reference)

        # The Julia logjac receives a view of cell 3 and provably ignores it,
        # so its support is the scale passed beside the view (ReactiveKernels 0.2.50).
        other_jacobian = select_factors(catalogue; kind = :log_jacobian, site = :z, entries = 3)
        block = findall(n -> n in (Symbol("z.3.1"), Symbol("z.3.2"), Symbol("z.3.3")), names)
        @test factor_coordinates(other_jacobian) == block
        scale = only(findall(==(:scale), names))
        jac = _check_density_structure(built, plan, other_jacobian, u, [scale], _ -> 0.0)
        @test jac.support == factor_support(catalogue, only(other_jacobian); u0 = u)

        different_cells = select_factors(catalogue, vcat(collect(selected), collect(other_jacobian)))
        _check_density_structure(built, plan, different_cells, u, support, reference)
        push!(emitted, nodes(code_expr(prior.query)))
        recording = DensityStructureReads(u, Int[])
        prior.query(recording)
        push!(reads, length(recording.reads))
        # The events are the priors and Jacobians: with the observations'
        # densities they sum to the model's density.
        cells = constrain(built.layout, u).z
        observed = sum(-0.5log(2pi) - 0.5*(seen[i][j] - cells[i][j])^2
            for i in eachindex(seen) for j in eachindex(seen[i]))
        @test prepare_query(built, plan, select_factors(catalogue))(u) + observed ≈
            prepare_query(built, plan, :sampler)(u)
    end
    @test emitted[1] == emitted[2]
    @test reads[1] == reads[2]
end

@testset "a view read in an untaken branch stays in the factor support" begin
    model = @rkppl begin
        scale ~ Exponential(1.4)
        @plate for i in eachindex(means)
            z[i] ~ DensityCellLaw.BranchJoint(means[i], scale)
            seen[i] .~ Normal.(z[i], 1.0)
        end
    end
    means = [[0.2sin(i+j) for j in 1:mod1(i, 3)] for i in 1:3]
    plan = model(; means) | (; seen = [fill(0.5, length(m)) for m in means])
    built = build_kernel(plan)
    u = [0.2sin(i) for i in 1:built.layout.total]
    catalogue = density_factors(built, plan)
    names = coordinate_names(built.layout)
    scale = only(findall(==(:scale), names))
    block = findall(n -> n in (Symbol("z.3.1"), Symbol("z.3.2"), Symbol("z.3.3")), names)
    jacobian = select_factors(catalogue; kind = :log_jacobian, site = :z, entries = 3)
    # The support follows both arms, so it is an upper bound here: the block
    # is included although the taken arm reads only the scale.
    jac = _check_density_query(built, plan, jacobian, u, _ -> 0.0)
    @test jac.support == sort!([scale; block])
    @test jac.reads == [scale]
end

@testset "factor selections are checked against the bound program" begin
    model = @rkppl begin
        z[1:J] .~ Normal.(means, 1.7)
        seen ~ Normal(sum(z), 1.0)
    end
    means = [0.2, -0.1, 0.4]
    # The observation reads `z`, so it is a coordinate with a prior event.
    plan = model(; J = 3, means) | (; seen = 0.5)
    built = build_kernel(plan)
    catalogue = density_factors(built, plan)
    selected = select_factors(catalogue; site = :z, entries = 2)
    equivalent = model(; J = 3, means = copy(means)) | (; seen = 0.5)
    @test prepare_query(build_kernel(equivalent), equivalent, selected)(zeros(3)) ≈
        prepare_query(built, plan, selected)(zeros(3))
    changed = model(; J = 3, means = means .+ 1) | (; seen = 0.5)
    @test_throws ContractValidationError prepare_query(build_kernel(changed), changed, selected)
    malformed = FactorSelection(catalogue, [DensityFactor(:prior, :z, 4)])
    @test_throws ArgumentError prepare_query(built, plan, malformed)
    # Inventory support belongs to its original binding snapshot. Preparing
    # values against changed data must still reject a stale selection.
    support = factor_support(catalogue, only(selected))
    owned = factor_coordinates(selected)
    plan.columns[:means][2] += 1
    @test_throws ContractValidationError prepare_query(built, plan, selected)
    @test factor_support(catalogue, only(selected)) == support
    @test factor_coordinates(selected) == owned
end
