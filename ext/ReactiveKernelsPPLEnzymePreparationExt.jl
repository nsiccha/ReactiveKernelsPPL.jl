module ReactiveKernelsPPLEnzymePreparationExt

using ReactiveKernelsPPL
import ReactiveKernels
using DifferentiationInterface: AutoEnzyme
using Enzyme: Reverse
using PrecompileTools: @compile_workload

_fit_backend() = AutoEnzyme(; mode = Reverse)

# Include the triggers of DI's Enzyme extension and RK's Enzyme and
# MutatingFunctions extensions so they are available during image generation.
function _prepare_workload()
    y = [0.2, -0.1, 0.4]
    backend = _fit_backend()
    mixture = @rkppl begin
        m ~ Normal(0, 3)
        z[axes(y, 1)] .~ Bernoulli(0.3)
        y .~ Normal.(m .+ 2.5 .* z, 1)
    end
    plan = mixture() | (; y)
    prepare_gibbs(build_kernel(plan), plan, [0.0]; discrete = (; z = zeros(Int, length(y))), backend)

    # SMC and ordinary samplers share this preparation. The model has the parts
    # most hierarchical models are made of, because each reaches preparation code
    # of its own: group effects with an estimated scale, a random walk read
    # through `cumsum`, an estimated noise scale, and a count response behind a
    # link function.
    hierarchical = @rkppl begin
        a ~ Normal(0, 2)
        b ~ Normal(0, 1)
        group_scale ~ Exponential(1)
        step_scale ~ Exponential(1)
        noise ~ Exponential(1)
        effect[levels(g)] .~ Normal.(0, group_scale)
        step[levels(t)] .~ Normal.(0, step_scale)
        y .~ Normal.(a .+ b .* x .+ effect[g] .+ cumsum(step)[t], noise)
        n .~ Poisson.(exp.(a .+ effect[g]))
    end
    plan = hierarchical(; x = [-0.1, 0.2, 0.7], g = [1, 2, 1], t = [1, 2, 2]) |
        (; y, n = [1, 0, 2])
    built = build_kernel(plan)
    prepare_sampler(built, plan, zeros(built.layout.total); backend)
    # Retain Julia's compiled preparation methods. Advertising the example
    # programs to RK's runtime lookup could substitute one of their generated
    # functions for a downstream image's identical body with a different type.
    owner = @__MODULE__
    if ReactiveKernels._image_target_module() === owner &&
            Base.invokelatest(isdefined, owner, ReactiveKernels._IMAGE_PROGRAMS)
        table = Base.invokelatest(getglobal, owner, ReactiveKernels._IMAGE_PROGRAMS)
        empty!(table.functions)
    end
    return nothing
end

ReactiveKernelsPPL._WORKLOADS && @compile_workload _prepare_workload()

end
