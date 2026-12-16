module ReactiveKernelsPPLOptimExt

import ReactiveKernelsPPL as PPL
import Optim, Treebars
using ReactiveKernels: prepare_ad, ad_value_and_gradient!

# Optim can request just the value during a line search. For a joint request,
# take both from a single reverse pass and negate only Optim's own buffer.
function _minimize(query, u0, solver, options, progress)
    evaluations = Ref(0)
    function fg!(F, G, u)
        if progress !== nothing
            evaluations[] += 1
            Treebars.update_progress!(progress, "evaluation $(evaluations[])")
        end
        G === nothing && return -query.prepared.kernel(u)
        value, _ = ad_value_and_gradient!(query, G, u)
        G .*= -1
        return F === nothing ? nothing : -value
    end
    return Optim.optimize(Optim.NLSolversBase.only_fg!(fg!), u0, solver, options)
end

function PPL.point_estimate(source::Union{PPL.StructuralPlan,PPL._PlanSource},
        solver::Optim.FirstOrderOptimizer; initial::NamedTuple, objective = :map,
        options = Optim.Options(; Optim.default_options(solver)...),
        backend = PPL._default_fit_backend(), progress = nothing)
    weights = PPL._point_objective(objective)
    Treebars.@progress_scope progress begin
        Treebars.@progress "prepare the model"
        plan = PPL._bound_plan(source)
        built = PPL._build_kernel_private(plan)
        layout = built.layout
        u0 = Vector{Float64}(PPL.unconstrain(layout, initial))
        discrete = PPL._point_integers(layout, initial)
        plan = PPL._fixed_integer_query(plan, layout, discrete)
        Treebars.@progress "prepare the objective"
        query = PPL.prepare_query_ad(prepare_ad, built, plan, weights, backend, u0;
            progress = __progress__)
        Treebars.@progress "optimize"
        # Cross the generated program's world-age barrier before the solver
        # makes any value-only calls.
        solution = Base.invokelatest(_minimize, query, u0, solver, options, __progress__)
        estimate = PPL.constrain(layout, Optim.minimizer(solution), PPL._discrete_args(discrete)...)
        (; estimate, logobjective = -Optim.minimum(solution), solution)
    end
end

end
