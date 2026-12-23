# Distribution arguments computed from the trial point.
#
# The Distributions graph mappings check a positive or nonnegative argument
# with `DistributionKernelSources._checked_distribution_parameter`, which
# throws `DomainError`. When the argument is computed from the point a sampler
# tries, a NaN, a negative infinity or (where positivity is strict) a zero
# there says that the computer could not evaluate the argument at that point,
# not that the model or its data are wrong: `exp(a) / (1 + exp(a))` at
# `a = 800` is `Inf / Inf`, and at `a = -800` it underflows to zero, although
# the exact value lies strictly between 0 and 1. Such an argument uses RK's
# trial check, `_checked_trial_distribution_parameter`, which throws
# `ReactiveKernels.DistributionParameterFailure`, a `NumericalFailure`: the
# sampler rejects that trial (`-Inf`, gradient `NaN`). Every other failure of
# the check stays a `DomainError`, as do finite negatives at a trial point
# (decision ReactiveKernels:snag.evaluate-the-pub-0812f0b1 2026-12-21T17-21-35-222-10lkpsv,
# "reject nonfinite failures and forbidden zeros").
#
# Which argument depends on the trial point is decided here, per checked
# argument, on the program the model lowers to and before RK builds it: a
# name depends on the trial point when its value reads the packed parameter
# vector or the integer parameters, directly or through other definitions,
# plate and scan cells, loops and branches. Bound data, conditioned values,
# literals and captured values read neither. A fixed argument keeps the
# ordinary check even when another argument of the same law depends on the
# trial point (`BetaBinomial(n, f(a), 2.0)` checks only `f(a)` as a trial).
# The checks inside a kernel the program calls follow the arguments of that call
# (`trial_kernels.jl`). A direct `sampling_distribution_graph` call keeps its
# ordinary checks.

const _PARAMETER_CHECK = GlobalRef(DistributionKernelSources, :_checked_distribution_parameter)
const _TRIAL_PARAMETER_CHECK =
    GlobalRef(DistributionKernelSources, :_checked_trial_distribution_parameter)

_is_parameter_check(ex) = Meta.isexpr(ex, :call, 3) && ex.args[1] === _PARAMETER_CHECK

"""
    _trial_parameter_checks(plan, def) -> Expr

`def` with every ordinary distribution-parameter check whose argument depends
on the trial point replaced by the trial check. The trial point is the packed
parameter vector `unconstrained` and, unless they are frozen, the integer
parameters `_ppl_discrete`. A summed-out integer is not part of it.
"""
function _trial_parameter_checks(plan, def::Expr)
    _applies_parameter_check(def) || return def
    sig, body = def.args
    sig = Meta.isexpr(sig, :where) ? sig.args[1] : sig
    roots = Set{Symbol}()
    for a in sig.args[2:end]
        name = Meta.isexpr(a, :(::)) ? a.args[1] : a
        name === :unconstrained && push!(roots, name)
        name === :_ppl_discrete && !haskey(plan.frozen.values, :_ppl_discrete) &&
            push!(roots, name)
    end
    isempty(roots) && return def
    scope = _TrialScope(roots, Set{Symbol}(plan.marginalized_integers))
    return Expr(def.head, def.args[1], _trial_scope_rewrite(scope, body))
end

# The names of one scope (the program, or a cell or step) that depend on the
# trial point. `fixed` names never do: summed-out integers.
struct _TrialScope
    trial::Set{Symbol}
    fixed::Set{Symbol}
end
_TrialScope(outer::_TrialScope) = _TrialScope(copy(outer.trial), outer.fixed)

_trial_reaches(scope::_TrialScope, ex) =
    !isdisjoint(_statement_value_reads!(Set{Symbol}(), ex), scope.trial)

# Mark the scope's names to a fixed point, so that the order of statements does
# not matter, then replace its checks and those of the cells inside it.
function _trial_scope_rewrite(scope::_TrialScope, body)
    while true
        before = length(scope.trial)
        _mark_trial!(scope, body, false)
        length(scope.trial) == before && break
    end
    return _trial_rewrite(scope, body)
end

function _mark_trial_name!(scope::_TrialScope, lhs)
    if lhs isa Symbol
        lhs in scope.fixed || push!(scope.trial, lhs)
    elseif Meta.isexpr(lhs, :(::)) || Meta.isexpr(lhs, :ref) || Meta.isexpr(lhs, :.)
        # A typed name, or an element or field of a value written in place.
        _mark_trial_name!(scope, lhs.args[1])
    elseif Meta.isexpr(lhs, :tuple)
        foreach(a -> _mark_trial_name!(scope, a), lhs.args)
    end
    return scope
end

const _UPDATING_ASSIGNMENTS = (:.=, :+=, :-=, :*=, :/=, :.+=, :.-=, :.*=, :./=)

# `control`: whether a branch or loop around `ex` depends on the trial point,
# so that every name it assigns does.
function _mark_trial!(scope::_TrialScope, ex, control::Bool)
    ex isa Expr || return scope
    head = ex.head
    if head === :(=) && length(ex.args) == 2
        lhs, rhs = ex.args
        index = Meta.isexpr(lhs, :ref) ? Expr(:tuple, lhs.args[2:end]...) : nothing
        (control || _trial_reaches(scope, rhs) ||
            index !== nothing && _trial_reaches(scope, index)) &&
            _mark_trial_name!(scope, lhs)
        _mark_trial!(scope, rhs, control)
    elseif head in _UPDATING_ASSIGNMENTS && length(ex.args) == 2
        # `x .= v`, `x += v`: the old value of `x` stays part of the new one.
        (control || _trial_reaches(scope, ex.args[2])) && _mark_trial_name!(scope, ex.args[1])
        _mark_trial!(scope, ex.args[2], control)
    elseif head in (:->, :do, :function, :generator, :comprehension, :quote)
        # Its own scope: the value it gives is a read of the enclosing statement.
    elseif head === :tuple || head === :parameters
        # `(y = value,)` and keywords name fields; they assign no local.
        for a in ex.args
            _mark_trial!(scope, Meta.isexpr(a, (:(=), :kw), 2) ? a.args[2] : a, control)
        end
    elseif head === :kw
        _mark_trial!(scope, ex.args[2], control)
    elseif head in (:if, :elseif, :while)
        _mark_trial!(scope, ex.args[1], control)
        inner = control || _trial_reaches(scope, ex.args[1])
        foreach(a -> _mark_trial!(scope, a, inner), ex.args[2:end])
    elseif head === :for
        specs = Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : Any[ex.args[1]]
        inner = control
        for spec in specs
            Meta.isexpr(spec, :(=), 2) || continue
            reaches = control || _trial_reaches(scope, spec.args[2])
            reaches && _mark_trial_name!(scope, spec.args[1])
            inner |= reaches
        end
        _mark_trial!(scope, ex.args[2], inner)
    else
        foreach(a -> _mark_trial!(scope, a, control), ex.args)
    end
    return scope
end

function _trial_rewrite(scope::_TrialScope, ex)
    ex isa Expr || return ex
    if _is_parameter_check(ex)
        value = _trial_rewrite(scope, ex.args[2])
        check = _trial_reaches(scope, ex.args[2]) ? _TRIAL_PARAMETER_CHECK : _PARAMETER_CHECK
        return Expr(:call, check, value, ex.args[3])
    end
    call = _applied_call(ex)
    if call !== nothing
        child = _applied_kernel(call[1])
        if child !== nothing
            head = _trial_kernel_head(call[1], child, call[2], a -> _trial_reaches(scope, a))
            return Expr(ex.head, head, Any[_trial_rewrite(scope, a) for a in ex.args[2:end]]...)
        end
    end
    if ex.head === :do && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :->)
        call, lambda = ex.args
        cell = _trial_cell_scope(scope, call, lambda)
        return Expr(:do, _trial_rewrite(scope, call),
            Expr(:->, lambda.args[1], _trial_scope_rewrite(cell, lambda.args[2])))
    elseif ex.head === :call && any(a -> Meta.isexpr(a, :->), ex.args)
        # A function value passed to a call (`map(x -> …, xs)`): its arguments
        # come from that call's other arguments.
        args = map(ex.args) do a
            Meta.isexpr(a, :->) || return _trial_rewrite(scope, a)
            cell = _trial_cell_scope(scope, ex, a)
            Expr(:->, a.args[1], _trial_scope_rewrite(cell, a.args[2]))
        end
        return Expr(:call, args...)
    elseif ex.head === :->
        cell = _trial_cell_scope(scope, Expr(:call), ex)
        return Expr(:->, ex.args[1], _trial_scope_rewrite(cell, ex.args[2]))
    elseif ex.head in (:generator, :comprehension)
        return _trial_generator_rewrite(scope, ex)
    end
    return Expr(ex.head, Any[_trial_rewrite(scope, a) for a in ex.args]...)
end

_lambda_parameters(lambda::Expr) = (p = lambda.args[1]; Meta.isexpr(p, :tuple) ? p.args : Any[p])
function _parameter_name(p)
    Meta.isexpr(p, (:(=), :kw), 2) && (p = p.args[1])
    Meta.isexpr(p, :(::)) && (p = p.args[1])
    Meta.isexpr(p, :...) && (p = p.args[1])
    return p isa Symbol ? p : nothing
end

_is_rk_head(head, name::Symbol) = head === name || head === GlobalRef(ReactiveKernels, name)

# The scope of a cell or step body called by `call`: the enclosing names it
# reads, less its arguments, plus those of its arguments that depend on the
# trial point. A plate cell's argument `i` is the plate's operand `i`. A scan
# step's sequence arguments are its sequences, while its carry (and earlier
# outputs) follow every operand and every enclosing name the step reads.
# Arguments of other calls depend on the trial point when any operand or
# enclosing read does.
function _trial_cell_scope(outer::_TrialScope, call::Expr, lambda::Expr)
    scope = _TrialScope(outer)
    params = _lambda_parameters(lambda)
    names = map(_parameter_name, params)
    foreach(n -> n === nothing || delete!(scope.trial, n), names)
    head = Meta.isexpr(call, :call) && !isempty(call.args) ? call.args[1] : nothing
    operands = Any[a for a in (head === nothing ? Any[] : call.args[2:end])
                   if !Meta.isexpr(a, :->)]
    positional = Any[a for a in operands if !Meta.isexpr(a, (:parameters, :kw))]
    reaches(x) = _trial_reaches(outer, x)
    whole = any(reaches, operands) || _trial_reaches(outer, lambda)
    if _is_rk_head(head, :plate) && length(positional) == length(names)
        for (n, a) in zip(names, positional)
            n !== nothing && reaches(a) && push!(scope.trial, n)
        end
    elseif _is_rk_head(head, :scan) && length(names) >= length(positional) + 1
        whole && names[1] !== nothing && push!(scope.trial, names[1])
        for (k, a) in enumerate(positional)
            n = names[k + 1]
            n !== nothing && reaches(a) && push!(scope.trial, n)
        end
        for n in names[length(positional)+2:end]
            whole && n !== nothing && push!(scope.trial, n)
        end
    elseif whole
        foreach(n -> n === nothing || push!(scope.trial, n), names)
    end
    return scope
end

# `f(x) for x in xs if c`: `x` depends on the trial point when `xs` does.
function _trial_generator_rewrite(outer::_TrialScope, ex::Expr)
    ex.head === :comprehension && return Expr(:comprehension,
        Any[_trial_generator_rewrite(outer, a) for a in ex.args]...)
    Meta.isexpr(ex, :generator) || return _trial_rewrite(outer, ex)
    scope = _TrialScope(outer)
    specs = Any[]
    for spec in ex.args[2:end]
        inner = Meta.isexpr(spec, :filter) ? spec.args[2:end] : Any[spec]
        for s in inner
            Meta.isexpr(s, :(=), 2) || continue
            bound = _mark_trial_name!(_TrialScope(Set{Symbol}(), scope.fixed), s.args[1]).trial
            setdiff!(scope.trial, bound)
            _trial_reaches(outer, s.args[2]) && union!(scope.trial, bound)
        end
        push!(specs, spec)
    end
    return Expr(:generator, _trial_scope_rewrite(scope, ex.args[1]), specs...)
end
