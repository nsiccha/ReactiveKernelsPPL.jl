# The trial check inside the kernels a model calls.
#
# A captured `@kernel`, such as the density of `y .~ LogDensity.(f, …)`, and the
# density graph of a caller-owned law (`sampling_distribution_graph` returning a
# `KernelSpec`) reach the model's program as one value in the head of a call.
# Their distribution-parameter checks are recipes of that kernel, so the rewrite
# of the program (`trial_parameters.jl`) cannot see them. Where an argument of
# the call depends on the trial point, the program calls a copy of the kernel
# instead, in which the checks that depend on that argument are trial checks. A
# check that reads only other arguments keeps the ordinary check. The caller's
# kernel is never changed, and the program keeps naming it: the call reads
# `_trial_kernel(f, :mu)(value, mu, sigma)`, or for a law
# `_trial_distribution_endpoint(Law, (:mu, :sigma), :mu)(value, mu, sigma)`, so
# programs still compare and print by the kernel or law the caller gave.
#
# In the copy, a recipe that applies such a check is authored again from its own
# source, with the same names, module and captured values. A plate or scan keeps
# its authored loop over a copy of its cell or step kernel. Every other recipe is
# the child's own.

const _DISTRIBUTION_ENDPOINT = GlobalRef(@__MODULE__, :_sampling_distribution_endpoint)
const _TRIAL_KERNEL = GlobalRef(@__MODULE__, :_trial_kernel)
const _TRIAL_DISTRIBUTION_ENDPOINT = GlobalRef(@__MODULE__, :_trial_distribution_endpoint)

_is_distribution_endpoint(head) =
    Meta.isexpr(head, :call) && !isempty(head.args) && head.args[1] == _DISTRIBUTION_ENDPOINT

# The kernel a call head of the program names, or `nothing`.
_applied_kernel(head) = nothing
_applied_kernel(head::KernelSpec) = head
_applied_kernel(head::QuoteNode) = _applied_kernel(head.value)
function _applied_kernel(head::GlobalRef)
    binding = ReactiveKernels._global_value(head.mod, head.name)
    binding === nothing && return nothing
    value = something(binding)
    return value isa KernelSpec ? value : nothing
end
_applied_kernel(head::Expr) = _is_distribution_endpoint(head) ?
    ReactiveKernels._kernel_resolve_binding(PPLGeneratedModels, head) : nothing

# `f(args...)` or `f.(args...)` as `(f, args)`, or `nothing`.
_applied_call(ex) = Meta.isexpr(ex, :call) && !isempty(ex.args) ? (ex.args[1], ex.args[2:end]) :
    Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple) ? (ex.args[1], ex.args[2].args) :
    nothing

# The ports of `child` whose argument in a call depends on the trial point.
# `reaches` tells it for one argument. An input the call leaves to its default,
# and every input beside a splatted argument, follows any argument that does.
function _trial_ports(child::KernelSpec, args, reaches)
    names = child.have_names
    positional, keywords = Any[], Dict{Symbol,Any}()
    splat = false
    keyword!(a) = Meta.isexpr(a, :kw, 2) ? (keywords[a.args[1]] = a.args[2]) :
        a isa Symbol ? (keywords[a] = a) : (splat = true)
    for a in args
        Meta.isexpr(a, :parameters) ? foreach(keyword!, a.args) :
            Meta.isexpr(a, :kw) ? keyword!(a) :
            Meta.isexpr(a, :...) ? (splat = true) : push!(positional, a)
    end
    any(reaches, args) || return ()
    splat && return Tuple(names)
    at = 0
    return Tuple(name for name in names if begin
        haskey(keywords, name) ? reaches(keywords[name]) :
            (at += 1) <= length(positional) ? reaches(positional[at]) : true
    end)
end

# The head of a call of `child`, spelled `head`, with the arguments `args`: the
# head itself unless `child` applies a check and an argument depends on the trial
# point. Where no check reads such an argument, the copy is `child` itself.
function _trial_kernel_head(head, child::KernelSpec, args, reaches)
    ports = _trial_ports(child, args, reaches)
    (isempty(ports) || !_applies_parameter_check(child.graph)) && return head
    # RK builds a head that is one call without evaluating generated code, but
    # not a call inside that call.
    _is_distribution_endpoint(head) && return Expr(:call, _TRIAL_DISTRIBUTION_ENDPOINT,
        head.args[2:end]..., map(QuoteNode, ports)...)
    return Expr(:call, _TRIAL_KERNEL, head, map(QuoteNode, ports)...)
end

_is_trial_kernel_head(head) = Meta.isexpr(head, :call) && head.args[1] == _TRIAL_KERNEL

# Copies by the graph of their child. A build is reused only while the kernels it
# calls are the same (`kernel_revision`), so one child gives one copy.
const _TRIAL_KERNELS = WeakKeyDict{Graph,Vector{Any}}()

"""
    _trial_kernel(child, ports...) -> KernelSpec

`child` with every distribution-parameter check that depends on one of its
input ports `ports` replaced by the trial check, or `child` itself where no
check does.
"""
function _trial_kernel(child::KernelSpec, ports::Symbol...)
    graph = child.graph
    # A package image would keep the table's hashes of this session's objects.
    ReactiveKernels._image_target_module() === nothing || return _copy_trial_kernel(child, ports)
    key = (kernel_revision(child), ports)
    lock(_TRIAL_KERNELS) do
        entries = get!(() -> Any[], _TRIAL_KERNELS, graph)
        for (k, copy) in entries
            k == key && return something(copy, Some(child))
        end
        # Copies of an earlier version of the child are out of date.
        filter!(e -> first(e)[1].version == graph.version, entries)
        copy = _copy_trial_kernel(child, ports)
        # A value that held its own key would never be collected.
        push!(entries, (key, copy === child ? nothing : copy))
        return copy
    end
end

# RK resolves such a head to the copy while it builds the program.
function ReactiveKernels._kernel_resolve_graph_constructor(
        ::typeof(_trial_kernel), arguments, mod::Module)
    child = ReactiveKernels._kernel_resolve_binding(mod, first(arguments))
    child isa KernelSpec || return nothing
    return _trial_kernel(child, (a.value::Symbol for a in arguments[2:end])...)
end

# The copy of the density kernel of a caller-owned law, as one call.
_trial_distribution_endpoint(constructor, arguments::Tuple, ports::Symbol...) =
    _trial_kernel(_sampling_distribution_endpoint(constructor, arguments), ports...)
function ReactiveKernels._kernel_resolve_graph_constructor(
        ::typeof(_trial_distribution_endpoint), arguments, mod::Module)
    length(arguments) >= 2 || return nothing
    return _trial_distribution_endpoint(
        (_sampling_read_literal(a, mod) for a in arguments[1:2])...,
        (a.value::Symbol for a in arguments[3:end])...)
end

function _copy_trial_kernel(child::KernelSpec, ports)
    graph = _trial_graph(child.graph, (child.ports[name] for name in ports))
    graph === child.graph && return child
    return KernelSpec(graph, copy(child.ports), copy(child.port_order), copy(child.have_names),
        copy(child.want_names), child.call_signature)
end

# `graph` with the trial check where a check depends on one of `values`, or
# `graph` itself.
function _trial_graph(graph::Graph, values)
    root(v) = ReactiveKernels.canon_id(graph, v.id)
    reached = Set{ReactiveKernels.ValueId}(root(v) for v in values)
    while true
        before = length(reached)
        for r in graph.recipes
            any(v -> root(v) in reached, r.inputs) && union!(reached, map(root, r.outputs))
        end
        length(reached) == before && break
    end
    recipes = map(graph.recipes) do r
        trial = Bool[root(v) in reached for v in r.inputs]
        any(trial) ? _trial_recipe(r, trial) : nothing
    end
    all(isnothing, recipes) && return graph
    out = Graph(copy(graph.values), Recipe[], Dict{ReactiveKernels.ValueId,Vector{Int}}(),
        copy(graph.aliases), graph.version, nothing, copy(graph.checks))
    for (r, changed) in zip(graph.recipes, recipes)
        # A copy keeps apart the recipes the child keeps apart.
        changed isa KernelSpec ? _push_authored!(out, r, changed) :
            changed === nothing ? ReactiveKernels._push_recipe!(out, r.inputs, r.outputs, r.op,
                r.cost, r.cse_key, r.effectful, r.source) :
            ReactiveKernels._push_recipe!(out, r.inputs, r.outputs, changed.op,
                r.cost, nothing, r.effectful, changed.source)
    end
    return out
end

# Compute the outputs of `r` in `out` as `value` does, a kernel of one value over
# the inputs of `r`.
function _push_authored!(out::Graph, r::Recipe, value::KernelSpec)
    p = ReactiveKernels.plan(value)
    root(v) = ReactiveKernels.canon_id(value.graph, v.id)
    placed = Dict{ReactiveKernels.ValueId,Value}(root(v) => at for (v, at) in zip(p.have, r.inputs))
    result = root(only(p.want))
    for q in p.recipes
        outs = root(first(q.outputs)) == result ? r.outputs : map(q.outputs) do v
            placed[root(v)] = ReactiveKernels.value!(out, v.name, ReactiveKernels.valtype(v))
        end
        ReactiveKernels._push_recipe!(out, map(v -> placed[root(v)], q.inputs), outs, q.op,
            length(p.recipes) == 1 ? r.cost : q.cost, nothing, r.effectful, q.source)
    end
    return out
end

# The kernel a plan was made of: a cell, a step or a prepared child.
function _plan_kernel(p::ReactiveKernels.Plan)
    names, wants = Symbol[v.name for v in p.have], Symbol[v.name for v in p.want]
    ports = Dict{Symbol,Value}(v.name => v for v in Iterators.flatten((p.want, p.have)))
    return KernelSpec(p.graph, ports, unique!(vcat(names, wants)), names, wants, nothing)
end

# Recipe `r` with its checks of the inputs marked in `trial` as trial checks: the
# kernel of its value, or the operation and source of a loop. `nothing` where no
# check depends on them.
function _trial_recipe(r::Recipe, trial::Vector{Bool})
    r.source isa ReactiveKernels._NoKernelSource && return nothing
    names = ReactiveKernels._recipe_source_names(r)
    return _trial_operation(r.op, r.source, names, Set{Symbol}(names[trial]))
end

function _trial_operation(op, source, names, trial)
    mod = ReactiveKernels._kernel_endpoint_source_module(op)
    rewritten = _trial_child_source(source, names, trial, mod, _operation_captures(op))
    rewritten === nothing && return nothing
    value = _source_kernel(names, rewritten, mod, _operation_captures(op))
    map!(value.graph.recipes, value.graph.recipes) do r
        Recipe(r.id, r.inputs, r.outputs, _with_arm_graphs(r.op, op, names, trial), r.cost,
            r.cse_key, r.effectful, r.source)
    end
    return value
end

# RK keeps the graph of each arm of a branch, made from the arm as it was first
# written, and a plate whose condition is shared by its cells runs that graph.
# The source of a built recipe no longer gives it, so the operation `made` from
# that source takes the arm graphs of the operation `op` it stands for, with
# their own checks of the names `trial` as trial checks.
_with_arm_graphs(made, op, names, trial) = made
function _with_arm_graphs(made::ReactiveKernels._KernelSourceOp, op::ReactiveKernels._KernelSourceOp,
        names, trial)
    f = _with_arm_graphs(made.f, op.f, names, trial)
    f === made.f && return made
    return ReactiveKernels._KernelSourceOp(Val(made.token), Val(made.form), f,
        made.ignored_throws, made.call_identity, made.mod, made.source)
end
function _with_arm_graphs(made::ReactiveKernels._KernelBranch{CI,TI,EI},
        op::ReactiveKernels._KernelBranch{CI,TI,EI}, names, trial) where {CI,TI,EI}
    arm(spec::KernelSpec) = issubset(spec.have_names, names) ?
        _trial_kernel(spec, (n for n in spec.have_names if n in trial)...) : nothing
    arm(::Nothing) = nothing
    return ReactiveKernels._KernelBranch(Val(CI), Val(TI), Val(EI), made.call, made.condition,
        _with_arm_graphs(made.then_arm, op.then_arm, names, trial),
        _with_arm_graphs(made.else_arm, op.else_arm, names, trial),
        arm(op.then_spec), arm(op.else_spec))
end

# A plate cell or scan step reads its operands by position. A step's carry and
# earlier outputs follow every operand.
function _trial_operation(op::ReactiveKernels._AuthoredPlateOp{K,A}, source, names, trial) where {K,A}
    cell = _plan_kernel(op.kernel.plan)
    copy = _trial_kernel(cell, (v for (v, name) in zip(cell.have_names, names) if name in trial)...)
    copy === cell && return nothing
    kernel = ReactiveKernels._kernel_authored_plate(copy, Val(A)).kernel
    return (; op = ReactiveKernels._authored_plate_op(kernel, A, op.axis_checks),
        source = _trial_loop_source(source, names, trial, cell))
end
function _trial_operation(op::ReactiveKernels._AuthoredScanOp{K,A,I,H}, source, names, trial) where {K,A,I,H}
    step = _plan_kernel(op.kernel.plan)
    copy = _trial_kernel(step, (v for (i, v) in enumerate(step.have_names)
        if i == 1 || i > length(names) || names[i] in trial)...)
    copy === step && return nothing
    return (; op = ReactiveKernels._kernel_authored_scan(copy, Val(A), Val(I), Val(H)),
        source = _trial_loop_source(source, names, trial, step))
end

# The authored loop is what a reader is shown. Its names resolve in the module
# of its cell's recipes.
function _trial_loop_source(source, names, trial, body)
    mods = Module[ReactiveKernels._kernel_endpoint_source_module(r.op) for r in body.graph.recipes
                  if r.op isa ReactiveKernels._KernelSourceOp]
    return something(_trial_child_source(source, names, trial,
        isempty(mods) ? ReactiveKernels : first(mods), (;)), source)
end

function _operation_captures(op)
    op isa ReactiveKernels._KernelSourceOp || return (;)
    record = ReactiveKernels._source_record(op.f)
    return record === nothing ? (;) : ReactiveKernels._source_captures(record)
end

# The kernel of one value `source` over the inputs `names`, built as `@kernel`
# builds it: `KernelSpec(definition; mod, bindings)` refuses a source that Julia
# must lower itself, such as a comprehension.
function _source_kernel(names, source, mod, bindings)
    value = gensym(:checked)
    definition = Expr(:(=), Expr(:call, gensym(:recipe), names...),
        Expr(:block, Expr(:(=), value, source), Expr(:return, value)))
    return ReactiveKernels._with_kernel_names(definition, mod, bindings) do
        parts = ReactiveKernels._kernel_definition_parts(definition)
        ReactiveKernels._kernel_construct(mod,
            ReactiveKernels._kernel_stateless_definition(definition, parts, mod), bindings)
    end::KernelSpec
end

# A child's source with its checks of the names `trial` as trial checks, or
# `nothing` where no check depends on them. The rewrite of a program reads calls
# by the value they apply, so spell those first.
function _trial_child_source(source, names, trial, mod, bindings)
    bound = union!(ReactiveKernels._readable_bound_names!(Set{Symbol}(), source), names)
    _source_applies_check(source, mod, bindings, bound) || return nothing
    spelled = _spell_checks(source, mod, bindings, bound)
    rewritten = _trial_scope_rewrite(_TrialScope(copy(trial), Set{Symbol}()), spelled)
    return rewritten == spelled ? nothing : rewritten
end

_called_value(head, mod, bindings, bound) = head
_called_value(head::QuoteNode, mod, bindings, bound) = head.value
function _called_value(head::Symbol, mod, bindings, bound)
    haskey(bindings, head) && return bindings[head]
    head in bound && return nothing
    return ReactiveKernels._kernel_resolve_binding(mod, head)
end
_called_value(head::GlobalRef, mod, bindings, bound) =
    (b = ReactiveKernels._global_value(head.mod, head.name); b === nothing ? nothing : something(b))
_called_value(head::Expr, mod, bindings, bound) =
    head.head === :. && head.args[1] isa Union{Symbol,Expr,GlobalRef} && !(head.args[1] in bound) ||
    _is_distribution_endpoint(head) ? ReactiveKernels._kernel_resolve_binding(mod, head) : nothing

# `ex` with the head of each call that can hold a check spelled as the rewrite
# reads it: the check itself, `plate` and `scan`, and a kernel in place of an
# operation or prepared child that RK embedded in a lazy arm.
function _spell_checks(ex, mod, bindings, bound)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return ex
    args = Any[_spell_checks(a, mod, bindings, bound) for a in ex.args]
    if _applied_call(ex) !== nothing
        value = _called_value(ex.args[1], mod, bindings, bound)
        if value === DistributionKernelSources._checked_distribution_parameter
            args[1] = _PARAMETER_CHECK
        elseif value === ReactiveKernels.plate || value === ReactiveKernels.scan
            args[1] = GlobalRef(ReactiveKernels, nameof(value))
        elseif value isa KernelSpec
            args[1] = value
        elseif value isa Union{ReactiveKernels._KernelSourceOp,ReactiveKernels._KernelPreparedChild}
            embedded = _embedded_kernel(value, length(_applied_call(ex)[2]))
            embedded === nothing || (args[1] = embedded)
        end
    end
    return Expr(ex.head, args...)
end

# The kernel of an operation or prepared child that applies a check, else
# `nothing`: the caller keeps what it embeds.
function _embedded_kernel(op::ReactiveKernels._KernelSourceOp, count)
    op.source isa ReactiveKernels._NoKernelSource && return nothing
    names = ReactiveKernels._source_parameter_names(op, op.source, count)
    names === nothing && return nothing
    spelled = ReactiveKernels._source_symbols!(Set{Symbol}(), op.source)
    names = Symbol[ReactiveKernels._spelled_parameter_name(n, spelled) for n in names]
    _operation_applies_check(op, op.source, names) || return nothing
    return _source_kernel(names, op.source,
        ReactiveKernels._kernel_endpoint_source_module(op), _operation_captures(op))
end
function _embedded_kernel(child::ReactiveKernels._KernelPreparedChild, count)
    p = child.kernel.plan
    return _applies_parameter_check(p.graph) ? _plan_kernel(p) : nothing
end

# Whether a program, a kernel's graph or a recipe's source applies a check,
# itself or in a kernel it calls.
_applies_parameter_check(ex) = false
function _applies_parameter_check(ex::Expr)
    _is_parameter_check(ex) && return true
    call = _applied_call(ex)
    if call !== nothing
        # A law's density graph is built only once, for the rewrite.
        _is_distribution_endpoint(call[1]) && return true
        child = _applied_kernel(call[1])
        child === nothing || _applies_parameter_check(child.graph) && return true
    end
    return any(_applies_parameter_check, ex.args)
end
_applies_parameter_check(graph::Graph) = any(graph.recipes) do r
    r.op isa Union{ReactiveKernels._AuthoredPlateOp,ReactiveKernels._AuthoredScanOp} ?
        _applies_parameter_check(r.op.kernel.plan.graph) :
    r.source isa ReactiveKernels._NoKernelSource ? false :
        _operation_applies_check(r.op, r.source, ReactiveKernels._recipe_source_names(r))
end

function _operation_applies_check(op, source, names)
    bound = union!(ReactiveKernels._readable_bound_names!(Set{Symbol}(), source), names)
    return _source_applies_check(source, ReactiveKernels._kernel_endpoint_source_module(op),
        _operation_captures(op), bound)
end
function _source_applies_check(ex, mod, bindings, bound)
    ex isa Expr && !(ex.head in (:quote, :inert)) || return false
    call = _applied_call(ex)
    if call !== nothing
        value = _called_value(call[1], mod, bindings, bound)
        value === DistributionKernelSources._checked_distribution_parameter && return true
        value isa KernelSpec && _applies_parameter_check(value.graph) && return true
        value isa ReactiveKernels._KernelPreparedChild &&
            _applies_parameter_check(value.kernel.plan.graph) && return true
        if value isa ReactiveKernels._KernelSourceOp && value.source isa Expr
            names = ReactiveKernels._source_parameter_names(value, value.source, length(call[2]))
            names !== nothing && _operation_applies_check(value, value.source, names) && return true
        end
    end
    return any(a -> _source_applies_check(a, mod, bindings, bound), ex.args)
end
