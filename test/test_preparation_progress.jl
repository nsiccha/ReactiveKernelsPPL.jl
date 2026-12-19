module PreparationProgressTests
# `progress` on sampler and derivative preparation (todo `11c5gaf`, following
# ReactiveKernels decision `0izr0l4`): a Treebars node shows RKPPL's phases, with
# ReactiveKernels' own `prepare_ad` phases nested under the derivative's; the
# default `nothing` records nothing and changes no result.
using Test, Enzyme, ReactiveKernels, ReactiveKernelsPPL
using DifferentiationInterface: AutoEnzyme
using Treebars: with_progress, render_text

const MODEL = quote
    mu ~ Normal(0, 1)
    sigma ~ Exponential(1)
    y .~ Normal.(mu, sigma)
end
const DATA = (; y = [0.1, -0.3, 0.8])
const RK_PHASES = ("build the program to differentiate", "check its type stability",
    "prepare, compile and check the derivative")

# The tree a preparation draws on a fresh node, and the preparation's result.
function traced(prepare)
    tree = Ref{Any}(nothing)
    result = with_progress(:state; description = "probe") do p
        tree[] = p
        prepare(p)
    end
    return result, render_text(tree[])
end

# The depth of `label`'s line in a rendered tree: the column of its state mark.
function depth(text, label)
    line = lines(text)[findfirst(l -> occursin(label, l), lines(text))]
    return first(findfirst(r"[·▶✓↺✗⊘]", line))
end
lines(text) = split(text, '\n')
has(text, label) = any(l -> occursin(label, l), lines(text))

@testset "sampler and derivative preparation show their phases" begin
    plan = bind_data(lower_rkppl(MODEL, DATA; conditioned = (:y,), mod = @__MODULE__), DATA)
    built = build_kernel(plan)
    u = [0.2, -0.1]
    backend = AutoEnzyme(; mode = Enzyme.Reverse)
    for nonallocating in (false, true)
        plain = prepare_sampler(built, plan, u; backend, warm = true, nonallocating)
        sampler, text = traced(p -> prepare_sampler(built, plan, u; backend, warm = true,
            nonallocating, progress = p))
        @test has(text, "prepare the density program")
        @test has(text, "prepare its gradient")
        for label in RK_PHASES
            @test has(text, label)
            @test depth(text, label) > depth(text, "prepare its gradient")
        end
        g, gp = similar(u), similar(u)
        value, _ = sampler_value_and_gradient!(plain, gp, u)
        traced_value, _ = sampler_value_and_gradient!(sampler, g, u)
        @test traced_value == value
        @test g == gp
    end
    # Without a backend there is one phase: no gradient is prepared.
    _, text = traced(p -> prepare_sampler(built, plan, u; backend = nothing, progress = p))
    @test has(text, "prepare the density program")
    @test !has(text, "prepare its gradient")
    # The form that takes the bound plan and its initial values builds the
    # graph itself and passes `progress` to the same preparation.
    sampler, text = traced(p -> prepare_sampler(plan, (; mu = 0.2, sigma = 0.9);
        backend, warm = true, progress = p))
    @test has(text, "prepare the density program")
    for label in RK_PHASES
        @test depth(text, label) > depth(text, "prepare its gradient")
    end
    plain = prepare_sampler(plan, (; mu = 0.2, sigma = 0.9); backend, warm = true)
    v = unconstrain(build_kernel(plan).layout, (; mu = 0.2, sigma = 0.9))
    g, gp = similar(v), similar(v)
    @test first(sampler_value_and_gradient!(sampler, g, v)) ==
        first(sampler_value_and_gradient!(plain, gp, v))
    @test g == gp
    plain = prepare_query_ad(prepare_ad, built, plan, :likelihood, backend, u)
    ad, text = traced(p -> prepare_query_ad(prepare_ad, built, plan, :likelihood,
        backend, u; progress = p))
    @test has(text, "prepare the query program")
    @test has(text, "prepare its derivative")
    for label in RK_PHASES
        @test depth(text, label) > depth(text, "prepare its derivative")
    end
    @test ad_value_and_gradient(ad, u) == ad_value_and_gradient(plain, u)
    catalogue = density_factors(built, plan)
    selection = select_factors(catalogue; kind = :prior)
    plain = prepare_query_ad(prepare_ad, built, plan, selection, backend, u)
    ad, text = traced(p -> prepare_query_ad(prepare_ad, built, plan, selection,
        backend, u; progress = p))
    @test has(text, "prepare the query program")
    @test has(text, "prepare its derivative")
    @test ad_value_and_gradient(ad, u) == ad_value_and_gradient(plain, u)
end
end
