module PPLConstructionChecks
import ReactiveKernels as RK

# Test files define Julia methods and modules as part of their setup. Only
# RK's construction counter can distinguish those from a generated build,
# including an evaluated thunk which adds no method to Julia's world.
const handwritten = Ref(0)
count_generated() = RK._construction_evaluations() - handwritten[]

# The type-expression fixture explicitly exercises Julia's lowering of a
# handwritten signature. Account for that one call, keeping preparation and
# the generated models in the very same file under the suite's check.
function authored_signature(cache, def)
    before = count_generated()
    try
        RK._kernel_eval_definition(cache, def)
    finally
        handwritten[] += count_generated() - before
    end
end

function check_file!(failures, label, before)
    delta = count_generated() - before
    iszero(delta) && return
    push!(failures, label => ErrorException(
        "RK evaluated generated construction code $delta time(s) in $label"))
end
end
