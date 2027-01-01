# Exact finite-support elimination. The support is an RK plate axis, so data
# determine the iteration count at execution, never the emitted body count.
#
# The integer declarations `marginalize` may name: a scalar `k ~ law`, a
# declared array `z[ax] .~ law` (or `law.(…)`), and the integers of a `@plate`
# loop, `z[i] ~ law`.
function _integer_marginal_names(ast, requested)
    declarations = Set{Symbol}()
    _integer_declarations!(declarations, ast)
    return Symbol[name for name in requested if name in declarations]
end
function _integer_declarations!(names, ex)
    ex isa Expr || return names
    if Meta.isexpr(ex, :call, 3) && _symbol_in(ex.args[1], (:~, :.~))
        lhs, rhs = ex.args[2:3]
        name = lhs isa Symbol && ex.args[1] === :~ ? lhs :
            Meta.isexpr(lhs, :ref) && lhs.args[1] isa Symbol ? lhs.args[1] : nothing
        name === nothing || !_integer_law(rhs) || push!(names, name)
        return names
    end
    foreach(a -> _integer_declarations!(names, a), ex.args)
    return names
end
# A law call `f(…)` or its broadcast `f.(…)`, with the head it calls.
_law_call(ex) = Meta.isexpr(ex, :call) && !isempty(ex.args) ? (first(ex.args), ex.args[2:end]) :
    Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple) ? (ex.args[1], ex.args[2].args) :
    nothing
function _integer_law(rhs)
    call = _law_call(rhs)
    call === nothing && return false
    head, args = call
    if _symbol_in(head, (:restricted, :truncated)) && !isempty(args)
        call = _law_call(first(args))
        call === nothing && return false
        head = first(call)
    end
    family = _symbol_get(_PARAM_FAMILIES, head, nothing)
    return get(SAMPLED_SUPPORT, family, nothing) === :integer
end

function _integer_declaration(plan, name)
    for ps in (plan.parameters, plan.plate_parameters, plan.array_parameters), p in ps
        p.name === name && return p
    end
    throw(ArgumentError("marginalize(`$name`): `$name` is observed, so it has no " *
        "integer state to sum out"))
end
_integer_array_parameter(p) = p isa Union{ArrayParameter,PlateParameter}

function _integer_marginal_program(plan, def)
    names = plan.marginalized_integers
    any(n -> n in plan.conditioned, names) && throw(ArgumentError(
        "a conditioned integer parameter cannot also be marginalized"))
    declared = [_integer_declaration(plan, name) for name in names]
    foreach(p -> _check_enumerable_support(p, "marginalize"), declared)
    # Each array sums out element by element first; scalars then sum the
    # resulting program over their joint states.
    arrays = filter(_integer_array_parameter, declared)
    for p in arrays
        def = _integer_array_marginal_program(plan, p, def)
    end
    isempty(arrays) || (def = _integer_elements_record(plan, arrays, def))
    ps = filter(!_integer_array_parameter, declared)
    isempty(ps) && return _integer_array_latents(def)
    names = Symbol[p.name for p in ps]
    statements = Expr[s for s in def.args[2].args if s isa Expr && s.head !== :return]
    # Graph dependence, not source order: an assignment may precede a value
    # the planner supplies it. Keep every independent value as an outer node.
    dependent = _gibbs_dependents(statements, names)
    :log_jacobian in dependent && throw(ArgumentError(
        "marginalize cannot yet eliminate an integer that changes a continuous " *
        "parameter's transform: the same real coordinates would represent " *
        "different constrained points in different integer states"))
    outer, cell = Expr[], Expr[]
    for st in statements
        name = _assigned_name(st)
        name === :posterior && continue
        # Recover these outputs separately, conditional on one joint state.
        # In particular an existing mixture/HMM posterior must not be lost or
        # leave a second definition of the public latents port behind.
        (name in (:_ppl_predictive, :_ppl_latents) || _is_predictive_response_node(name)) && continue
        # Element posteriors of summed-out arrays that read these integers
        # are recovered the same way, one record per joint state.
        name === :_ppl_integer_elements && name in dependent && continue
        if _assigns_any(st, dependent) || name in (:prior, :likelihood, :pointwise)
            push!(cell, st)
        else
            push!(outer, st)
        end
    end
    supports = Symbol[Symbol(:_ppl_support_, n) for n in names]
    for (p, support) in zip(ps, supports)
        rhs = _integer_support_expr(p)
        isempty(intersect(_statement_value_reads!(Set{Symbol}(), rhs), dependent)) ||
            throw(ArgumentError("marginalize needs data-bounded support for `$(p.name)`"))
        push!(outer, :($support = $rhs))
    end
    # The product's rank is the number of declarations; its extents are data.
    push!(outer, :(_ppl_integer_states = collect(Iterators.product($(supports...)))))
    prefix = Expr[:($(n) = _ppl_integer_state[$i]) for (i, n) in enumerate(names)]
    push!(cell, :((; prior, likelihood, pointwise)))
    body = Expr(:block, LineNumberNode(0, :generator), prefix..., cell...)
    loop = Expr(:do, Expr(:call, :plate, :_ppl_integer_states),
        Expr(:->, Expr(:tuple, :_ppl_integer_state), body))
    push!(outer, :(_ppl_integer_scores = $loop))
    push!(outer, :(_ppl_integer_priors = plate(_ppl_integer_scores) do score
        score.prior
    end))
    push!(outer, :(_ppl_integer_weights = plate(_ppl_integer_scores) do score
        score.prior + score.likelihood
    end))
    lse = GlobalRef(LogExpFunctions, :logsumexp)
    push!(outer, :(prior = $lse(_ppl_integer_priors)))
    push!(outer, :(_ppl_integer_joint = $lse(_ppl_integer_weights)))
    push!(outer, :(likelihood = if prior == -Inf
        -Inf
    else
        _ppl_integer_joint - prior
    end))
    push!(outer, :(pointwise = $(GlobalRef(@__MODULE__, :_integer_pointwise))(
        _ppl_integer_scores, _ppl_integer_priors)))
    # The joint state table is necessary when several eliminated parameters
    # remain dependent: drawing their separate marginals would be incorrect.
    push!(outer, :(_ppl_integer_probabilities = exp.(_ppl_integer_weights .- _ppl_integer_joint)))
    # Names belong in the NamedTuple type, not symbol-valued graph leaves.
    # Numeric state columns can then be stacked by the ordinary vectorizer.
    columns = Pair{Symbol,Symbol}[]
    for (i, name) in enumerate(names)
        column = Symbol(:_ppl_integer_values_, name)
        push!(outer, :($column = plate(_ppl_integer_states) do state
            state[$i]
        end))
        push!(columns, name => column)
    end
    paths = _scope_name_paths(plan.submodel_scopes)
    values = _integer_columns_expr(_scope_namedtuple(Any[
        (get(paths, n, (n,)), v) for (n, v) in columns]))
    assigned(target) = any(st -> _assigned_name(st) === target, statements)
    # One plate over the joint states holding `target` conditional on each,
    # with the statements it needs; the result is its stacked columns.
    function conditional_columns(target)
        conditional = Symbol(target, :_conditional)
        needed = _gibbs_ancestors!(Set([target]), statements)
        selected = filter(st -> _assigns_any(st, needed) &&
            (_assigns_any(st, dependent) || _assigned_name(st) === target), statements)
        conditional_body = Expr(:block, LineNumberNode(0, :generator),
            prefix..., selected..., target)
        conditional_loop = Expr(:do, Expr(:call, :plate, :(vec(_ppl_integer_states))),
            Expr(:->, Expr(:tuple, :_ppl_integer_state), conditional_body))
        push!(outer, :($conditional = $conditional_loop))
        return Expr(:call, GlobalRef(@__MODULE__, :_integer_conditional_columns), conditional)
    end
    # Independent per-response predictive ports stay outside the state loop so
    # both whole-model `:_ppl_predictive` and selective cuts read them directly.
    predictive_nodes = [st for st in statements if _is_predictive_response_node(_assigned_name(st))]
    for st in predictive_nodes
        _assigned_name(st) in dependent || push!(outer, st)
    end
    if assigned(:_ppl_predictive)
        if :_ppl_predictive in dependent
            recovered = conditional_columns(:_ppl_predictive)
            push!(outer, :(_ppl_predictive = (;
                _integer_mixture = (; probabilities = vec(_ppl_integer_probabilities),
                    conditional = $recovered))))
        else
            push!(outer, _named_statement(statements, :_ppl_predictive))
        end
    end
    for st in predictive_nodes
        target = _assigned_name(st)
        target in dependent || continue
        recovered = conditional_columns(target)
        push!(outer, :($target = (;
            _integer_mixture = (; probabilities = vec(_ppl_integer_probabilities),
                conditional = $recovered))))
    end
    # A kernel is read in order, so the element record comes before the latent
    # record that holds it. Its columns have a trailing joint-state axis.
    if :_ppl_integer_elements in dependent
        recovered = conditional_columns(:_ppl_integer_elements)
        push!(outer, :(_ppl_integer_elements = $recovered))
    end
    record = assigned(:_ppl_integer_elements) ?
        :((; values = $values, probabilities = _ppl_integer_probabilities,
            elements = _ppl_integer_elements)) :
        :((; values = $values, probabilities = _ppl_integer_probabilities))
    latents = if assigned(:_ppl_latents)
        recovered = conditional_columns(:_ppl_latents)
        :((; parameters = $record, _conditional = $recovered))
    else
        :((; parameters = $record))
    end
    push!(outer, :(_ppl_latents = $latents))
    push!(outer, :(posterior = _ppl_integer_joint + log_jacobian))
    push!(outer, :(return posterior))
    return Expr(:(=), def.args[1], Expr(:block, outer...))
end

# ── Integer arrays: one sum per element ──────────────────────────────────
#
# An integer array `z` (a declaration `z[ax] .~ law`, or the integers of a
# `@plate` loop, `z[i] ~ law`) whose density terms each sum plate cells that
# read `z` only at their own element has conditionally independent elements:
# the structure `prepare_gibbs` draws every element from at once
# (`_gibbs_elementwise_plate`). It then sums out element by element,
# `Σ_i logsumexp_s (prior_i(s) + likelihood_i(s))`, in time linear in the
# number of elements and in the support size. Each element's plate cell
# reduces its support scores locally. Both axes have runtime lengths.
# Elements that couple (a term reading `sum(z)`, a recurrence) would need the
# joint support, exponential in the number of elements, and are refused.

_integer_array_fail(x, why) = throw(ArgumentError("marginalize(`$x`) sums an integer " *
    "array out element by element, which needs every density term that reads `$x` " *
    "to sum cells that each read `$x` only at their own element; " * why))

# The authored statement behind a generated density term, where its name says.
function _integer_array_term_label(role, term)
    name = string(term)
    m = match(r"^_ppl_lik_(.+)_resp$", name)
    m === nothing || return "the likelihood of `$(m.captures[1])`"
    m = match(r"^_ppl_prior_(.+)$", name)
    m === nothing || return "the prior of `$(m.captures[1])`"
    return "the $role term `$term`"
end

# A marginalized coordinate packs no entries in the layout. Its axes still
# come from its declaration, including an observation used only for its size.
_integer_array_axes(plan, p::ArrayParameter) = map(_array_axis_read, p.dims)
function _integer_array_axes(plan, p::PlateParameter)
    range = p.range
    range isa UnitRange && return (length(range),)
    range isa Symbol && return (:($(GlobalRef(Base, :length))($range)),)
    _plate_count_range(range) && return (_read_length(_property_read(range)),)
    range isa Expr && return (_read_length(range),)
    return (_rows_source(_value_rows(plan, p.name), _value_rows_anchors(plan, p.name)),)
end

# Inline a density plate at a single element. Independent broadcast operands
# become lanes of the outer plate. A nested gather keeps its table shared and
# uses the candidate as the index. A loop cell's explicit z[i] uses the same
# candidate. _gibbs_elementwise_plate has already proved these accesses local.
function _integer_cell_expr(ex, dependent, elementwise, localvalue, operand)
    scalar(a) = _integer_cell_expr(a, dependent, elementwise, localvalue, operand)
    if !_gibbs_reads(ex, dependent)
        return operand(ex)
    elseif ex isa Symbol
        return localvalue(ex)
    elseif _gibbs_plate_parts(ex) !== nothing
        args, lambda = ex.args[1].args[2:end], ex.args[2]
        params = lambda.args[1] isa Symbol ? (lambda.args[1],) : lambda.args[1].args
        body = lambda.args[2]
        if length(params) == 1
            for name in elementwise
                body = _substitute_expr(body, :($name[$(first(params))]), localvalue(name))
            end
        end
        for (param, arg) in zip(params, args::Vector{Any})
            body = _substitute_name(body, param, scalar(arg))
        end
        return body
    elseif ex.head === :ref
        return Expr(:ref, ex.args[1], scalar(ex.args[2]))
    elseif ex.head === :.
        # A keyword's value goes whole to each call, and reads no such cell
        # (`_gibbs_elementwise_expr`).
        return Expr(:call, ex.args[1], filter(_is_keyword_argument, ex.args[2].args)...,
            map(scalar, _broadcast_operands(ex))...)
    elseif _gibbs_callee(ex.args[1], :_ppl_range_values) || _gibbs_callee(ex.args[1], :_ppl_rows)
        return scalar(ex.args[2])
    end
    return Expr(:call, Symbol(chopprefix(string(ex.args[1]), ".")),
        map(scalar, ex.args[2:end])...)
end

# Partition score assignments at the first read of an observation operand.
# The shared table needs only columns the cell or its result actually reads.
function _integer_component_columns(scores, total, params)
    common, conditional = Expr[], Expr[]
    varying = Set(params)
    for st in scores
        name = _assigned_name(st)
        name === nothing && return (common, scores, Symbol[])
        if _gibbs_reads(st.args[2], varying)
            push!(varying, name)
            push!(conditional, st)
        else
            push!(common, st)
        end
    end
    used = _statement_value_reads!(Set{Symbol}(), Expr(:block, conditional..., total))
    columns = [n for n in _assigned_name.(common) if n in used]
    return common, conditional, columns
end

# Build only the selected cut. A density needs a scalar log-sum-exp per
# element. Recovery also needs the vector of scores on that element.
function _integer_score_plate(plan, added, table, x, roots, statements, prior, likelihood,
        dependent, elementwise, dims, support, values, value, shared; probabilities = false)
    shared = shared && !probabilities
    terms = [prior; likelihood]
    needed = _gibbs_ancestors!(Set{Symbol}(terms), statements; stop = Set{Symbol}(roots))
    index = Symbol(:_ppl_element_index_, x)
    lanes = Any[shared ? :(fill(false, $dims)) :
        :(reshape(1:$(foldl(_read_mul, dims.args)), $(dims.args...)))]
    params = Symbol[index]
    function operand(a)
        a isa Number && return a
        Meta.isexpr(a, :call, 2) && _gibbs_callee(a.args[1], :Ref) && return a.args[2]
        i = findfirst(==(a), lanes)
        if i === nothing
            push!(lanes, a)
            push!(params, Symbol(:_ppl_element_operand_, x, :_, length(lanes)))
            i = length(lanes)
        end
        return params[i]
    end
    localvalue(n) = _symbol_in(n, roots) ? value : Symbol(:_ppl_element_, x, :_, n)
    scores = Expr[]
    for st in statements
        n = _assigned_name(st)
        _symbol_in(n, needed) && _symbol_in(n, dependent) && !_symbol_in(n, roots) || continue
        flat = length(roots) > 1 && _gibbs_reads(st.args[2], Set{Symbol}(Base.tail(roots)))
        lane(a) = operand(flat && !(a isa Number) ?
            :($(GlobalRef(@__MODULE__, :_integer_shaped_operand))($a, $dims)) : a)
        rhs = _integer_cell_expr(st.args[2], dependent, elementwise, localvalue, lane)
        if Meta.isexpr(rhs, :block)
            # Keep a guard as the RHS of its own recipe. Statements in two
            # inlined plate bodies may originally have had the same local name.
            parts = Any[a for a in rhs.args if !(a isa LineNumberNode)]
            for part in parts[1:end-1]
                localname = _assigned_name(part)
                localname === nothing && continue
                fresh = Symbol(localvalue(n), :_, localname)
                parts = Any[_substitute_name(a, localname, fresh) for a in parts]
            end
            append!(scores, parts[1:end-1])
            rhs = last(parts)
        end
        push!(scores, Expr(:(=), localvalue(n), rhs))
    end
    total = _sum_terms(Any[localvalue(t) for t in terms])
    component_lanes, component_params = Any[], Symbol[]
    if shared
        # Work that depends only on the candidate (such as its prior or
        # location) belongs to a component plate shared by every observation.
        # Give that table its own port. A component plate inside an element
        # cell would compose into its scoring plate and rerun for every row.
        common, conditional, outputs = _integer_component_columns(scores, total, params)
        if !isempty(outputs) && !isempty(conditional)
            row = Symbol(:_ppl_component_, x)
            common_body = Expr(:block, common..., Expr(:tuple, outputs...))
            sizes = Expr(:tuple, dims.args..., (:(length($a)) for a in lanes[2:end])...)
            active = :($(GlobalRef(@__MODULE__, :_integer_used_support))($support, $sizes))
            components = Expr(:do, Expr(:call, :plate, active),
                Expr(:->, Expr(:tuple, value), common_body))
            push!(added, :($table = $components))
            push!(component_lanes, table)
            push!(component_params, row)
            scores = Expr[:($n = $row[$j]) for (j, n) in enumerate(outputs)]
            append!(scores, conditional)
        end
    end
    body = Expr(:block, scores..., total)
    allowed = GlobalRef(@__MODULE__, :_integer_array_allowed)
    weights = Symbol(:_ppl_element_scores_, x)
    lse = GlobalRef(LogExpFunctions, :logsumexp)
    # For the mass, iterate the element's actual support. Only a recovery
    # record needs the union axis, with zeros where this element lacks a value.
    own = GlobalRef(@__MODULE__, :_integer_element_support)
    domain = shared ? support : probabilities ? values : :($own($support, $index))
    score = probabilities ? :(if $allowed($support, $index, $value)
        $body
    else
        -Inf
    end) : body
    inner_body = probabilities ? Expr(:block, LineNumberNode(0, :generator), score) : score
    if isempty(component_lanes) || _gibbs_reads(body, Set([value]))
        pushfirst!(component_lanes, domain)
        pushfirst!(component_params, value)
    end
    inner = Expr(:do, Expr(:call, :plate, component_lanes...),
        Expr(:->, Expr(:tuple, component_params...), inner_body))
    mass = Symbol(:_ppl_element_logmass_, x)
    result = probabilities ? :(plate($weights, $values) do logweight, candidate
        $allowed($support, $index, candidate) ? exp(logweight - $mass) : 0.0
    end) : mass
    outer = Expr(:block, LineNumberNode(0, :generator), :($weights = $inner),
        :($mass = $lse($weights)), result)
    if probabilities && length(dims.args) > 1
        # A row of the probability table always corresponds to one linear
        # index. Broadcast before flattening, then restore the element axes
        # on the numeric output, including when an axis is empty.
        lanes[1] = :(1:$(foldl(_read_mul, dims.args)))
        flatten = GlobalRef(@__MODULE__, :_integer_flat_operand)
        for i in 2:length(lanes)
            lanes[i] = :($flatten($(lanes[i]), $dims))
        end
    end
    # An operand whose axes are exactly the declaration's already sets the
    # domain, even when empty or length one. Drop the redundant shape lane.
    function sets_domain(a)
        data = a isa Symbol ? get(plan.columns, a, nothing) : nothing
        return data isa AbstractArray && ndims(data) == length(dims.args) &&
            all(d -> dims.args[d] == _read_size(a, d), eachindex(dims.args))
    end
    if shared && any(sets_domain, lanes[2:end])
        popfirst!(lanes)
        popfirst!(params)
    end
    return Expr(:do, Expr(:call, :plate, lanes...), Expr(:->, Expr(:tuple, params...), outer))
end

_integer_shaped_operand(v, dims) = v
_integer_shaped_operand(v::AbstractVector, dims) = length(v) == 1 ? v : reshape(v, dims)

_integer_flat_operand(v, dims) = v
function _integer_flat_operand(v::AbstractArray, dims)
    size(v) == dims && return vec(v)
    return vec(broadcast((entry, _) -> entry, v, CartesianIndices(dims)))
end

# Only cells in a nonempty broadcast domain evaluate the shared components.
_integer_used_support(s::AbstractUnitRange, sizes) =
    0 in sizes ? (one(eltype(s)):zero(eltype(s))) : s

# Support sharing depends on argument types alone. An unknown type keeps
# the general path, which selects the actual range at each element.
function _integer_shared_support(plan, p)
    argtype(a) = _OS.type_bound(_value_metadata(plan, a, Set{Symbol}();
        data_axes = false, symbolic_data = true))
    realarg(a) = argtype(a) <: Real
    p.support_override === nothing || all(realarg, p.support_override[2:3]) || return false
    p.family === :bernoulli && return true
    p.family === :binomial && return realarg(p.args.arg1)
    p.family === :discrete_uniform && return all(realarg, (p.args.arg1, p.args.arg2))
    if p.family === :categorical
        a = p.args.arg1
        a = Meta.isexpr(a, :call, 2) && _gibbs_callee(a.args[1], :Ref) ? a.args[2] : a
        return argtype(a) <: AbstractVector{<:Real}
    end
    return false
end

# ── Single-element access analysis for integer arrays ─────────────────────
#
# A density term reading an integer array `x` leaves `x`'s elements
# conditionally independent whenever every cell of the term reads `x` at a
# single element: directly through Julia broadcasting (`y .~ Normal.(z, 1)` on
# a matrix `y`, or `z[1:1]` beside every observation), through `vec(x)`, or
# through a `x`-free data index (`y .~ Normal.(mu[z[g]], s)`, or a `@plate`
# loop reading `z[g[i]]`). Elements are coupled (and refused) only when a
# single cell reads several elements together (e.g. `sum(z)`, `z[g1] + z[g2]`,
# or a recurrence).

struct _IntegerAccess
    kind::Symbol      # :direct, :flat, or :indexed
    owner::Any        # `nothing` for :direct/:flat; element-index expr for :indexed
    exact_shape::Bool # true when shape matches `dims` / `(prod(dims),)` / `size(owner)`
end

_same_integer_access(a::_IntegerAccess, b::_IntegerAccess) =
    a.kind === b.kind && a.owner == b.owner

function _combine_integer_accesses(accs, exact::Bool)
    found = nothing
    for a in accs
        a === :free && continue
        a isa _IntegerAccess || return nothing
        if found === nothing
            found = a
        elseif !_same_integer_access(found, a)
            return nothing
        else
            found = _IntegerAccess(found.kind, found.owner, found.exact_shape && a.exact_shape)
        end
    end
    found === nothing && return :free
    return _IntegerAccess(found.kind, found.owner, exact && found.exact_shape)
end

# Linear index into a multi-axis integer array `dims` from per-axis indices.
_integer_linear_index(dims::Tuple{Vararg{Int}}, idx...) = LinearIndices(dims)[idx...]

# Analyze how each `dependent` statement reads `roots = (x, flat...)`.
function _integer_access_map(statements, roots, dependent, positions, dims)
    accesses = Dict{Symbol,_IntegerAccess}()
    accesses[first(roots)] = _IntegerAccess(:direct, nothing, true)
    for f in Base.tail(roots)
        accesses[f] = _IntegerAccess(:flat, nothing, true)
    end
    for st in statements
        name = _assigned_name(st)
        (name === nothing || _symbol_in(name, roots) || !_symbol_in(name, dependent)) && continue
        acc = _integer_access_expr(st.args[2], accesses, dependent, positions, dims)
        acc isa _IntegerAccess && (accesses[name] = acc)
    end
    return accesses
end

function _integer_access_expr(ex, accesses, dependent, positions, dims)
    free(a) = !_gibbs_reads(a, dependent)
    free(ex) && return :free
    ex isa Symbol && return get(accesses, ex, nothing)
    ex isa Expr || return nothing
    all_positions(a) = a isa Symbol ? a in positions : _gibbs_all_positions(a)
    acc_of(a) = _integer_access_expr(a, accesses, dependent, positions, dims)
    if ex.head === :ref && length(ex.args) >= 2
        return _integer_ref_access(ex.args[1], ex.args[2:end], accesses, dependent, positions, dims)
    elseif ex.head === :call && length(ex.args) == 3 &&
            _gibbs_callee(ex.args[1], :_readonly_gather)
        return _integer_ref_access(ex.args[2], Any[ex.args[3]], accesses, dependent, positions, dims)
    elseif ex.head === :. && length(ex.args) == 2 && Meta.isexpr(ex.args[2], :tuple)
        free(ex.args[1]) && all(free, _broadcast_keyword_values(ex)) || return nothing
        args = _broadcast_operands(ex)
        exact = all(a -> !free(a) || a isa Number, args)
        return _combine_integer_accesses(Any[acc_of(a) for a in args], exact)
    elseif ex.head === :call && !isempty(ex.args) && ex.args[1] isa Symbol &&
            startswith(string(ex.args[1]), ".")
        args = ex.args[2:end]
        exact = all(a -> !free(a) || a isa Number, args)
        return _combine_integer_accesses(Any[acc_of(a) for a in args], exact)
    elseif ex.head === :call && length(ex.args) == 3 &&
            _gibbs_callee(ex.args[1], :_ppl_rows)
        free(ex.args[3]) || return nothing
        a = acc_of(ex.args[2])
        return a isa _IntegerAccess ? _IntegerAccess(a.kind, a.owner, false) : nothing
    elseif ex.head === :call && length(ex.args) == 3 &&
            _gibbs_callee(ex.args[1], :_ppl_range_values)
        free(ex.args[3]) || return nothing
        a = acc_of(ex.args[2])
        a isa _IntegerAccess || return nothing
        all_positions(ex.args[3]) && return _IntegerAccess(a.kind, a.owner, false)
        a.exact_shape || return nothing
        idx = ex.args[3]
        owner = a.kind === :indexed ? Expr(:ref, a.owner, idx) : idx
        return _IntegerAccess(:indexed, owner, true)
    elseif ex.head === :call && length(ex.args) == 2 && _gibbs_callee(ex.args[1], :vec)
        a = acc_of(ex.args[2])
        a isa _IntegerAccess && a.exact_shape || return nothing
        a.kind === :direct && return _IntegerAccess(
            length(dims.args) == 1 ? :direct : :flat, nothing, true)
        a.kind === :flat && return a
        return _IntegerAccess(:indexed, :(vec($(a.owner))), true)
    elseif ex.head === :call && length(ex.args) == 3 &&
            _gibbs_callee(ex.args[1], :_one_distribution_argument)
        return acc_of(ex.args[2])
    elseif _gibbs_plate_parts(ex) !== nothing
        operands, captured = _gibbs_plate_parts(ex)
        if isempty(intersect(captured, dependent))
            return _combine_integer_accesses(Any[acc_of(a) for a in operands], false)
        end
        # A loop cell capturing `dependent` values: every read of `dependent`
        # inside the cell must index into an exact-shape value at the same
        # single element index.
        all(free, operands) || return nothing
        lam_params = ex.args[2].args[1]
        params = lam_params isa Symbol ? Symbol[lam_params] :
            Symbol[a for a in lam_params.args if a isa Symbol]
        resolved = _integer_cell_single_index(ex.args[2].args[2], params, accesses,
            dependent, dims)
        resolved === nothing && return nothing
        if length(params) == 1 && resolved === first(params) && all_positions(first(operands))
            return _IntegerAccess(:direct, nothing, false)
        end
        # Build the `dependent`-free owner expression for the plate's cells.
        used_params = _statement_value_reads!(Set{Symbol}(), resolved)
        active_idx = [i for (i, p) in enumerate(params) if p in used_params]
        if isempty(active_idx)
            return _IntegerAccess(:indexed, resolved, false)
        elseif length(active_idx) == 1 && resolved === params[only(active_idx)]
            return _IntegerAccess(:indexed, operands[only(active_idx)], false)
        end
        owner_ops = Any[operands[i] for i in active_idx]
        owner_params = Symbol[params[i] for i in active_idx]
        owner = Expr(:do, Expr(:call, :plate, owner_ops...),
            Expr(:->, Expr(:tuple, owner_params...), Expr(:block, resolved)))
        return _IntegerAccess(:indexed, owner, false)
    end
    return nothing
end

function _integer_ref_access(base, idxs, accesses, dependent, positions, dims)
    free(a) = !_gibbs_reads(a, dependent)
    acc_of(a) = _integer_access_expr(a, accesses, dependent, positions, dims)
    if free(base)
        # Gather from a `dependent`-free table (e.g. `mu[z]`, `mu[z[g]]`, `M[z, 1]`).
        if length(idxs) == 1
            return acc_of(idxs[1])
        end
        dep_pos = Int[i for i in eachindex(idxs) if !free(idxs[i])]
        length(dep_pos) == 1 || return nothing
        k = only(dep_pos)
        all(i -> i == k || idxs[i] isa Integer, eachindex(idxs)) || return nothing
        return acc_of(idxs[k])
    elseif all(free, idxs)
        # Indexing an exact-shape `dependent` array by a `dependent`-free index
        # (`z[g]`, `z[1]`, `mu[z][g]`, `z[g, 1]`).
        base_acc = acc_of(base)
        base_acc isa _IntegerAccess && base_acc.exact_shape || return nothing
        if length(idxs) == 1
            idx = idxs[1]
            if idx === :(:)
                base_acc.kind === :direct && return _IntegerAccess(
                    length(dims.args) == 1 ? :direct : :flat, nothing, true)
                base_acc.kind === :flat && return base_acc
                return _IntegerAccess(:indexed, :(vec($(base_acc.owner))), true)
            end
            owner = base_acc.kind === :indexed ? Expr(:ref, base_acc.owner, idx) : idx
            return _IntegerAccess(:indexed, owner, true)
        elseif base_acc.kind === :direct && length(idxs) == length(dims.args) &&
                all(a -> a !== :(:), idxs)
            owner = Expr(:call, GlobalRef(@__MODULE__, :_integer_linear_index),
                dims, idxs...)
            return _IntegerAccess(:indexed, owner, true)
        end
    end
    return nothing
end

# Substitute `dependent`-free local bindings into an index expression.
function _subst_local_free(ex, local_free::Dict{Symbol,Any})
    isempty(local_free) && return ex
    if ex isa Symbol
        return get(local_free, ex, ex)
    elseif ex isa Expr
        return Expr(ex.head, Any[_subst_local_free(a, local_free) for a in ex.args]...)
    end
    return ex
end

# Walk a `plate` cell body that captures `dependent` values. Returns the single
# resolved element-index expression read by every `dependent` access in the
# cell (with local `dependent`-free aliases expanded), or `nothing` if the cell
# reads several elements or reads a `dependent` array whole.
function _integer_cell_single_index(body, params, accesses, dependent, dims)
    local_free = Dict{Symbol,Any}()
    local_dep = Set{Symbol}()
    found = Ref{Any}(nothing)
    has_read = Ref{Bool}(false)
    ok = Ref{Bool}(true)
    param_set = Set{Symbol}(params)

    function record_index!(idx)
        if !has_read[]
            found[] = idx
            has_read[] = true
        elseif found[] != idx
            ok[] = false
        end
    end

    function check_expr(ex)
        ok[] || return
        if ex isa Symbol
            if _symbol_in(ex, dependent) && !(ex in local_dep) && !haskey(local_free, ex)
                ok[] = false
            end
            return
        end
        ex isa Expr || return
        if ex.head === :ref && length(ex.args) >= 2 && ex.args[1] isa Symbol &&
                _symbol_in(ex.args[1], dependent) && !(ex.args[1] in local_dep) &&
                !haskey(local_free, ex.args[1])
            v = ex.args[1]
            acc = get(accesses, v, nothing)
            if !(acc isa _IntegerAccess && acc.exact_shape)
                ok[] = false
                return
            end
            idxs = ex.args[2:end]
            for a in idxs
                if _gibbs_reads(a, dependent) || _gibbs_reads(a, local_dep)
                    ok[] = false
                    return
                end
            end
            expanded = Any[_subst_local_free(a, local_free) for a in idxs]
            if length(expanded) == 1
                idx = only(expanded)
                resolved = acc.kind === :indexed ? Expr(:ref, acc.owner, idx) : idx
                record_index!(resolved)
            elseif acc.kind === :direct && length(expanded) == length(dims.args)
                resolved = Expr(:call, GlobalRef(@__MODULE__, :_integer_linear_index),
                    dims, expanded...)
                record_index!(resolved)
            else
                ok[] = false
            end
            return
        elseif ex.head === :call && length(ex.args) == 3 &&
                _gibbs_callee(ex.args[1], :_readonly_gather) && ex.args[2] isa Symbol &&
                _symbol_in(ex.args[2], dependent) && !(ex.args[2] in local_dep) &&
                !haskey(local_free, ex.args[2])
            check_expr(Expr(:ref, ex.args[2], ex.args[3]))
            return
        elseif ex.head === :block
            for st in ex.args
                st isa LineNumberNode && continue
                ok[] || return
                lhs = _assigned_name(st)
                if lhs !== nothing
                    (lhs in param_set || _symbol_in(lhs, dependent)) && (ok[] = false; return)
                    rhs = st.args[2]
                    if _gibbs_reads(rhs, dependent) || _gibbs_reads(rhs, local_dep)
                        check_expr(rhs)
                        push!(local_dep, lhs)
                    else
                        local_free[lhs] = _subst_local_free(rhs, local_free)
                    end
                else
                    check_expr(st)
                end
            end
            return
        end
        for a in ex.args
            check_expr(a)
        end
    end

    check_expr(body)
    return ok[] && has_read[] ? found[] : nothing
end

# The plate and single-element access of a density term `term = sum(P)`, or
# `nothing` if `term` does not sum a single-element-per-cell plate.
function _integer_term_plate(plan, statements, term, accesses, dependent, positions, dims)
    plate_name = _term_plate(plan, statements, term, dependent)
    plate_name === nothing && return nothing
    pst = _named_statement(statements, plate_name)
    pst === nothing && return nothing
    _gibbs_plate_parts(pst.args[2]) === nothing && return nothing
    acc = get(accesses, plate_name, nothing)
    acc === nothing && (acc = _integer_access_expr(pst.args[2], accesses, dependent,
        positions, dims))
    acc isa _IntegerAccess || return nothing
    return plate_name, acc
end

# Structural axes of `term` as expressions matching `_integer_array_axes`,
# or `nothing` if unknown.
function _term_structural_axes(plan, p, term::Symbol)
    term === Symbol(:_ppl_prior_, p.name) && return _integer_array_axes(plan, p)
    for r in plan.responses
        _lik_name(r.label) === term || continue
        if r.range === nothing
            col = get(plan.columns, r.response, nothing)
            col isa AbstractArray || return nothing
            return Tuple(_read_size(r.response, d) for d in 1:ndims(col))
        else
            if p isa PlateParameter && p.range == r.range
                return _integer_array_axes(plan, p)
            end
            return (_read_length(_range_index_expr(r)),)
        end
    end
    for ap in plan.array_parameters
        Symbol(:_ppl_prior_, ap.name) === term && return _integer_array_axes(plan, ap)
    end
    for pp in plan.plate_parameters
        Symbol(:_ppl_prior_, pp.name) === term && return _integer_array_axes(plan, pp)
    end
    return nothing
end

# Whether every binding of this program is guaranteed to have one cell of
# `term` per element of `p`, with no broadcast repetition or data indexing.
function _structurally_one_to_one(plan, p, term::Symbol, acc::_IntegerAccess)
    acc.kind === :direct || return false
    extents = _integer_array_axes(plan, p)
    tax = _term_structural_axes(plan, p, term)
    tax === nothing && return false
    length(extents) == length(tax) || return false
    return all(eachindex(extents)) do d
        extents[d] == tax[d] || (extents[d] isa Int && extents[d] != 1)
    end
end

# Runtime shape expression of a likelihood plate (used only when the integer
# support is empty and no candidate cells were evaluated).
function _plate_shape_expr(plan, statements, plate_name::Symbol, dependent)
    for r in plan.responses
        plate_name in (_pw_name(r.label), _kernel_plate_name(r.label)) || continue
        if r.range === nothing && haskey(plan.columns, r.response)
            return :($(GlobalRef(Base, :size))($(r.response)))
        elseif r.range !== nothing
            return :((length($(_response_range_input(r.label))),))
        end
    end
    for ap in plan.array_parameters
        Symbol(:_ppl_pw_prior_, ap.name) === plate_name &&
            return Expr(:tuple, _integer_array_axes(plan, ap)...)
    end
    pst = _named_statement(statements, plate_name)
    if pst !== nothing && _gibbs_plate_parts(pst.args[2]) !== nothing
        operands, _ = _gibbs_plate_parts(pst.args[2])
        for op in operands
            !_gibbs_reads(op, dependent) && op isa Symbol && haskey(plan.columns, op) &&
                plan.columns[op] isa AbstractArray &&
                return :($(GlobalRef(Base, :size))($op))
        end
    end
    return :((0,))
end

function _integer_array_marginal_program(plan, p, def)
    x = p.name
    statements = Expr[s for s in def.args[2].args if s isa Expr && s.head !== :return]
    extents = _integer_array_axes(plan, p)
    # A multidimensional array is also read through its column-major `vec`,
    # which the layout's transform statements would have defined.
    flat = length(extents) > 1 ? (_array_flat_name(x, length(extents)),) : ()
    roots = (x, flat...)
    dependent = _gibbs_dependents(statements, roots)
    :log_jacobian in dependent && throw(ArgumentError(
        "marginalize cannot yet eliminate an integer that changes a continuous " *
        "parameter's transform: the same real coordinates would represent " *
        "different constrained points in different integer states"))
    :_ppl_latents in dependent && _integer_array_fail(x, "the observation latents " *
        "(a mixture or hidden Markov response) read `$x`, which is not supported yet")
    dims = Expr(:tuple, extents...)
    positions = _gibbs_position_names(statements, plan)
    elementwise = _gibbs_elementwise(statements, roots, dependent, positions)
    accesses = _integer_access_map(statements, roots, dependent, positions, dims)
    plates = Dict(:prior => Symbol[], :likelihood => Symbol[])
    plate_access = Dict{Symbol,_IntegerAccess}()
    kept = Dict(:prior => Any[], :likelihood => Any[])
    # A split likelihood's data-only normalizer is the same for every integer
    # state: its sum stays a likelihood term, and its cells join the response's
    # pointwise factors, so no state evaluates it.
    normalizers = Dict{Symbol,Pair{Symbol,Symbol}}()
    fast_one_to_one = true
    for role in (:prior, :likelihood)
        st = _named_statement(statements, role)
        for term in _gibbs_sum_terms(st.args[2])
            if !_gibbs_reads(term, dependent)
                push!(kept[role], term)
                continue
            end
            found = _integer_term_plate(plan, statements, term, accesses, dependent,
                positions, dims)
            found === nothing && _integer_array_fail(x, _integer_array_term_label(role, term) *
                " reads several of its elements together (as `sum($x)` or a recurrence " *
                "over `$x` does), and summing those out jointly costs exponentially many " *
                "states; keep `$x` explicit (`prepare_gibbs` updates it)")
            plate_name, acc = found
            # Keep the fused per-element fast path only when every term is
            # structurally one cell per element across every binding.
            fast_one_to_one &= _structurally_one_to_one(plan, p, term, acc) &&
                _gibbs_elementwise_plate(plan, statements, term, elementwise, dependent,
                    positions) !== nothing &&
                _one_cell_per_element(plan, p, term)
            push!(plates[role], plate_name)
            plate_access[plate_name] = acc
            r = _split_likelihood(plan, statements, term)
            if r !== nothing && plate_name === _kernel_plate_name(r.label)
                push!(kept[role], last(_gibbs_sum_terms(
                    _named_statement(statements, term).args[2])))
                normalizers[_pw_name(r.label)] = plate_name => _normalizer_plate_name(r.label)
            end
        end
    end
    # Pointwise fields holding a likelihood's cells take its sequential
    # factors, element by element, in field order.
    order = Symbol[]
    pointwise_name = Symbol(:_ppl_array_pointwise_, x)
    pointwise = _named_statement(statements, :pointwise)
    pointwise_rhs = pointwise === nothing ? nothing : _integer_array_pointwise_expr!(order,
        pointwise.args[2], plates[:likelihood], normalizers, dependent, x, pointwise_name)
    likelihoods = Symbol[order..., setdiff(plates[:likelihood], order)...]
    support, values, value = Symbol(:_ppl_support_, x), Symbol(:_ppl_support_values_, x),
        Symbol(:_ppl_support_value_, x)
    rhs = _integer_support_expr(p)
    isempty(intersect(_statement_value_reads!(Set{Symbol}(), rhs), dependent)) ||
        throw(ArgumentError("marginalize needs data-bounded support for `$x`"))
    here = @__MODULE__
    candidate = Expr[:($x = $(GlobalRef(here, :_integer_array_candidate))($support, $value, $dims))]
    foreach(f -> push!(candidate, :($f = vec($x))), flat)
    prior_term, likelihood_term = Symbol(:_ppl_array_prior_, x), Symbol(:_ppl_array_likelihood_, x)
    joint_term = Symbol(:_ppl_array_joint_, x)
    probabilities = Symbol(:_ppl_array_probabilities_, x)
    shared = _integer_shared_support(plan, p)
    checked = shared ? rhs : :($(GlobalRef(here, :_integer_checked_support))($rhs, $dims))
    added = Expr[:($support = $checked),
        :($values = $(GlobalRef(here, :_integer_array_values))($support))]
    owner_vars = Dict{Symbol,Any}()
    owner_by_expr = Dict{Any,Any}()
    if fast_one_to_one
        masses = Symbol[Symbol(:_ppl_array_mass_, x, :_, k) for k in 0:length(likelihoods)]
        score(k; kwargs...) = _integer_score_plate(plan, added, Symbol(masses[k+1], :_components),
            x, roots, statements, plates[:prior], likelihoods[1:k], dependent, elementwise,
            dims, support, values, value, shared; kwargs...)
        for k in unique([0:length(order); length(likelihoods)])
            push!(added, :($(masses[k+1]) = $(score(k))))
        end
        push!(added,
            :($prior_term::Float64 = sum($(first(masses)))),
            :($joint_term::Float64 = sum($(last(masses)))),
            :($likelihood_term::Float64 = $prior_term == -Inf ? -Inf : $joint_term - $prior_term))
        rows = Symbol(:_ppl_probability_rows_, x)
        push!(added, :($rows = $(score(length(likelihoods); probabilities = true))),
            :($probabilities = $(GlobalRef(here, :_integer_probability_columns))($rows, $values, $dims)),
            :($(Symbol(:_ppl_integer_element_, x)) = (; values = plate($values) do value
                value
            end, probabilities = $probabilities)))
        points = Expr[:(plate($(masses[k+1]), $(masses[k])) do current, previous
            previous == -Inf ? -Inf : current - previous
        end) for k in eachindex(order)]
        isempty(points) || push!(added, :($pointwise_name = ($(points...),)))
    else
        _integer_shared_marginal!(added, owner_vars, owner_by_expr, plan, x, extents, dims, flat, roots,
            statements, dependent, plates[:prior], likelihoods, order, plate_access,
            support, values, value, shared, prior_term, likelihood_term, joint_term,
            probabilities, pointwise_name)
    end
    # Values reading the array have no single value once it is summed out;
    # queries of them are refused by name. The density aggregates follow the
    # values they read.
    aggregates = (:prior, :likelihood, :pointwise, :posterior)
    out = Expr[st for st in statements if !_assigns_any(st, dependent) &&
        _assigned_name(st) ∉ aggregates]
    append!(out, added)
    if :_ppl_predictive in dependent || any(_is_predictive_response_node, dependent)
        _integer_array_predictive!(out, statements, dependent, roots, candidate, value,
            values, probabilities, dims, accesses, owner_vars, owner_by_expr)
    end
    for st in statements
        name = _assigned_name(st)
        if name === :prior
            push!(out, Expr(:(=), st.args[1], _sum_terms(Any[kept[:prior]..., prior_term])))
        elseif name === :likelihood
            terms = isempty(likelihoods) ? kept[:likelihood] :
                Any[kept[:likelihood]..., likelihood_term]
            push!(out, Expr(:(=), st.args[1], _sum_terms(terms)))
        elseif name === :pointwise
            push!(out, Expr(:(=), st.args[1], pointwise_rhs))
        end
    end
    # The posterior reads the joint mass alone: the prior mass it would add
    # and the likelihood subtract cancel, so a sampler never computes it.
    posterior = _named_statement(statements, :posterior)
    push!(out, Expr(:(=), posterior.args[1],
        _sum_terms(Any[kept[:prior]..., kept[:likelihood]..., joint_term, :log_jacobian])),
        :(return posterior))
    return Expr(:(=), def.args[1], Expr(:block, out...))
end

# Shared-element elimination: for each candidate value in the support union,
# evaluate every reading term once, sum each term's cells into their owning
# elements in O(observations + elements), then combine candidate scores per
# element with log-sum-exp. Keeps all sizes runtime and translates to JAX.
function _integer_shared_marginal!(added, owner_vars, owner_by_expr, plan, x, extents, dims, flat, roots,
        statements, dependent, prior_plates, likelihoods, order, plate_access,
        support, values, value, shared, prior_term, likelihood_term, joint_term,
        probabilities, pointwise_name)
    here = @__MODULE__
    n_elements = isempty(extents) ? 1 : foldl(_read_mul, extents)
    if shared
        mask_expr = nothing
        cand_stmt = :($x = $(GlobalRef(Base, :fill))($value, $(extents...)))
    else
        lo_name = Symbol(:_ppl_support_lo_, x)
        hi_name = Symbol(:_ppl_support_hi_, x)
        mask_name = Symbol(:_ppl_support_mask_, x)
        push!(added,
            :($lo_name = $(GlobalRef(here, :_integer_support_lo))($support, $dims)),
            :($hi_name = $(GlobalRef(here, :_integer_support_hi))($support, $dims)),
            :($mask_name = $(GlobalRef(here, :_integer_bounds_mask))($values, $lo_name, $hi_name)))
        mask_expr = mask_name
        cand_stmt = :($x = $(GlobalRef(here, :_integer_candidate_from_bounds))(
            $value, $lo_name, $hi_name))
    end
    # Bind each indexed owner once outside the candidate loop (data-only).
    owner_count = 0
    for tp in [prior_plates; likelihoods]
        acc = plate_access[tp]
        acc.kind === :indexed || continue
        if acc.owner isa Symbol || acc.owner isa Integer
            owner_vars[tp] = acc.owner
            owner_by_expr[acc.owner] = acc.owner
        else
            owner_vars[tp] = get!(owner_by_expr, acc.owner) do
                owner_count += 1
                nm = Symbol(:_ppl_owner_, x, :_, owner_count)
                push!(added, :($nm = $(acc.owner)))
                nm
            end
        end
    end
    function candidate_prefix(needed)
        prefix = Expr[cand_stmt]
        for f in flat
            _symbol_in(f, needed) && push!(prefix, :($f = vec($x)))
        end
        return prefix
    end
    function score_plate(term_plates)
        if isempty(term_plates)
            return Expr(:do, Expr(:call, :plate, values),
                Expr(:->, Expr(:tuple, value),
                    Expr(:block, LineNumberNode(0, :generator), :(zeros(Float64, $n_elements)))))
        end
        needed = _gibbs_ancestors!(Set{Symbol}(term_plates), statements; stop = Set{Symbol}(roots))
        body_stmts = Expr[st for st in statements if _assigns_any(st, needed) &&
            _assigns_any(st, dependent) && !_assigns_any(st, roots)]
        red_stmts = Expr[]
        red_names = Symbol[]
        for (i, tp) in enumerate(term_plates)
            acc = plate_access[tp]
            rn = Symbol(:_ppl_elem_score_, x, :_, i)
            rhs = if acc.kind === :direct
                :($(GlobalRef(here, :_integer_reduce_broadcast))($tp, $dims))
            elseif acc.kind === :flat
                :($(GlobalRef(here, :_integer_reduce_broadcast))($tp, ($n_elements,)))
            else
                :($(GlobalRef(here, :_integer_reduce_indexed))($tp, $(owner_vars[tp]), $n_elements))
            end
            push!(red_stmts, :($rn = $rhs))
            push!(red_names, rn)
        end
        total = length(red_names) == 1 ? only(red_names) :
            foldl((a, b) -> :($a .+ $b), red_names)
        body = Expr(:block, LineNumberNode(0, :generator), candidate_prefix(needed)...,
            body_stmts..., red_stmts..., total)
        return Expr(:do, Expr(:call, :plate, values), Expr(:->, Expr(:tuple, value), body))
    end
    prior_raw = Symbol(:_ppl_array_prior_rows_, x)
    prior_scores = Symbol(:_ppl_array_prior_scores_, x)
    prior_mass = Symbol(:_ppl_array_prior_mass_, x)
    push!(added,
        :($prior_raw = $(score_plate(prior_plates))),
        :($prior_scores = $(GlobalRef(here, :_integer_score_matrix))($prior_raw, $n_elements)),
        :($prior_mass = $(GlobalRef(here, :_integer_shared_logmass))(
            $prior_scores, $mask_expr, $n_elements)),
        :($prior_term::Float64 = sum($prior_mass)))
    if isempty(likelihoods)
        joint_scores = prior_scores
        joint_mass = prior_mass
        push!(added, :($joint_term::Float64 = $prior_term))
    else
        joint_raw = Symbol(:_ppl_array_joint_rows_, x)
        joint_scores = Symbol(:_ppl_array_joint_scores_, x)
        joint_mass = Symbol(:_ppl_array_joint_mass_, x)
        push!(added,
            :($joint_raw = $(score_plate([prior_plates; likelihoods]))),
            :($joint_scores = $(GlobalRef(here, :_integer_score_matrix))($joint_raw, $n_elements)),
            :($joint_mass = $(GlobalRef(here, :_integer_shared_logmass))(
                $joint_scores, $mask_expr, $n_elements)),
            :($joint_term::Float64 = sum($joint_mass)))
    end
    isempty(likelihoods) || push!(added,
        :($likelihood_term::Float64 = $prior_term == -Inf ? -Inf : $joint_term - $prior_term))
    push!(added,
        :($probabilities = $(GlobalRef(here, :_integer_shared_probabilities))(
            $joint_scores, $mask_expr, $joint_mass, $dims)),
        :($(Symbol(:_ppl_integer_element_, x)) = (; values = plate($values) do value
            value
        end, probabilities = $probabilities)))
    if !isempty(order)
        pw_cells = Symbol(:_ppl_array_pw_cells_, x)
        pw_stack = Symbol(:_ppl_array_pw_stack_, x)
        pw_needed = _gibbs_ancestors!(Set{Symbol}(order), statements; stop = Set{Symbol}(roots))
        pw_body_stmts = Expr[st for st in statements if _assigns_any(st, pw_needed) &&
            _assigns_any(st, dependent) && !_assigns_any(st, roots)]
        pw_body = Expr(:block, LineNumberNode(0, :generator), candidate_prefix(pw_needed)...,
            pw_body_stmts..., Expr(:tuple, order...))
        pw_loop = Expr(:do, Expr(:call, :plate, values), Expr(:->, Expr(:tuple, value), pw_body))
        owners_tuple = Expr(:tuple, (let acc = plate_access[tp]
            acc.kind === :direct ? dims :
                acc.kind === :flat ? :(($n_elements,)) : owner_vars[tp]
        end for tp in order)...)
        shapes_tuple = Expr(:tuple, (_plate_shape_expr(plan, statements, tp, dependent)
            for tp in order)...)
        push!(added,
            :($pw_cells = $pw_loop),
            :($pw_stack = $(GlobalRef(here, :_integer_pw_stack))($pw_cells, $shapes_tuple)),
            :($pointwise_name = $(GlobalRef(here, :_integer_shared_pointwise))(
                $prior_scores, $mask_expr, $n_elements, $pw_stack, $owners_tuple)))
    end
    return nothing
end

# Only the responses reading this array need conditional law columns. Keep
# the array's name on those records so a draw can reuse one set of component
# indices across all responses that read it, including after vectorization.
function _integer_array_predictive!(out, statements, dependent, roots, candidate, value,
        values, probabilities, dims, accesses = Dict{Symbol,_IntegerAccess}(),
        owner_vars = Dict{Symbol,Any}(), owner_by_expr = Dict{Any,Any}())
    x = first(roots)
    response_stmts = [st for st in statements
        if _is_predictive_response_node(_assigned_name(st)) && _assigned_name(st) in dependent]
    columns = GlobalRef(@__MODULE__, :_integer_array_law_columns)
    # Find the element access of each selected predictive response so shared
    # observations reuse one drawn element per row/group in `predictive_laws`
    # and `predictive_draws`.
    function field_owner(name::Symbol, rhs)
        law_sym = Meta.isexpr(rhs, :call) && length(rhs.args) >= 2 && rhs.args[2] isa Symbol ?
            rhs.args[2] : nothing
        acc = law_sym === nothing ? nothing : get(accesses, law_sym, nothing)
        if acc === nothing
            pw_sym = Symbol(:_ppl_pw_, name, :_resp)
            acc = get(accesses, pw_sym, nothing)
            if acc !== nothing && haskey(owner_vars, pw_sym)
                return owner_vars[pw_sym]
            end
        end
        acc === nothing && return nothing
        acc.kind === :direct && return nothing
        acc.kind === :flat && return :(collect(1:$(foldl(_read_mul, dims.args))))
        raw = get(owner_by_expr, acc.owner, acc.owner)
        return :($(GlobalRef(@__MODULE__, :_integer_predictive_owners))($raw))
    end
    for st in response_stmts
        node = _assigned_name(st)
        name = _predictive_response_name(node)
        rhs = st.args[2]
        needed = _statement_value_reads!(Set{Symbol}(), rhs)
        _gibbs_ancestors!(needed, statements; stop = Set{Symbol}(roots))
        cells = [s for s in statements if _assigns_any(s, needed) &&
            _assigns_any(s, dependent) && !_assigns_any(s, roots)]
        conditional = Symbol(:_ppl_array_laws_, x, :_, name)
        body = Expr(:block, LineNumberNode(0, :generator), candidate..., cells..., rhs)
        loop = Expr(:do, Expr(:call, :plate, values), Expr(:->, Expr(:tuple, value), body))
        push!(out, :($conditional = $columns($loop, $dims)))
        owner = field_owner(name, rhs)
        record = owner === nothing ?
            :((; probabilities = $probabilities, conditional = $conditional)) :
            :((; probabilities = $probabilities, conditional = $conditional,
                owners = $owner))
        push!(out, Expr(:(=), node, :((; _integer_element = (; $x = $record)))))
    end
    if :_ppl_predictive in dependent
        push!(out, _named_statement(statements, :_ppl_predictive))
    end
end

_integer_predictive_owners(x::AbstractArray{<:Integer}) = x
_integer_predictive_owners(x::Integer) = fill(Int(x), 1)

function _integer_array_law_columns(cells, dims)
    # Without elements there is no candidate value, so no cell to stack: the
    # empty columns come from the cells' type. Converting them to the type of
    # the stacked columns lets a reader infer one type for both.
    isempty(cells) && 0 in dims &&
        return convert(Base.promote_op(_integer_conditional_columns, typeof(cells)),
            ReactiveKernels._replicated_empty_output(eltype(cells)))
    return _integer_conditional_columns(cells)
end

# The pointwise NamedTuple with each field that holds a likelihood plate of
# the array replaced by its element-wise sequential factor; `order` collects
# those plates in field order.
function _integer_array_pointwise_expr!(order, ex, plates, normalizers, dependent, x, name)
    if Meta.isexpr(ex, :tuple) || Meta.isexpr(ex, :parameters)
        return Expr(ex.head, Any[_integer_array_pointwise_expr!(order, a, plates,
            normalizers, dependent, x, name) for a in ex.args]...)
    elseif (Meta.isexpr(ex, :(=), 2) || Meta.isexpr(ex, :kw, 2)) && ex.args[1] isa Symbol
        return Expr(ex.head, ex.args[1], _integer_array_pointwise_expr!(order, ex.args[2],
            plates, normalizers, dependent, x, name))
    elseif ex isa Symbol && haskey(normalizers, ex)
        kernel, normalizer = normalizers[ex]
        push!(order, kernel)
        return :($name[$(length(order))] .+ $normalizer)
    elseif ex isa Symbol && ex in plates
        push!(order, ex)
        return :($name[$(length(order))])
    elseif _gibbs_reads(ex, dependent)
        _integer_array_fail(x, "the pointwise value `$ex` reads it otherwise")
    end
    return ex
end

# Every summed-out array's element posteriors, keyed by author path.
function _integer_elements_record(plan, arrays, def)
    paths = _scope_name_paths(plan.submodel_scopes)
    record = _integer_columns_expr(_scope_namedtuple(Any[
        (_symbol_get(paths, p.name, (p.name,)), Symbol(:_ppl_integer_element_, p.name)) for p in arrays]))
    statements = def.args[2].args
    at = findlast(st -> Meta.isexpr(st, :return), statements)
    insert!(statements, at, :(_ppl_integer_elements = $record))
    return def
end

# With no summed-out scalar, the latent record holds the arrays' element
# posteriors beside any observation latents the program already recovers.
function _integer_array_latents(def)
    statements = def.args[2].args
    at = findfirst(st -> _assigned_name(st) === :_ppl_latents, statements)
    latents = :((; parameters = (; elements = _ppl_integer_elements)))
    if at !== nothing
        st = statements[at]
        statements[at] = Expr(:(=), :_ppl_latents_observed, st.args[2])
        latents = :((; _ppl_latents_observed..., parameters = (; elements = _ppl_integer_elements)))
    end
    insert!(statements, findlast(st -> Meta.isexpr(st, :return), statements),
        :(_ppl_latents = $latents))
    return def
end

# The values an array's cells are evaluated at: its one support, or every
# value some element's own support holds.
_integer_array_values(support::AbstractRange{<:Integer}) = support
_integer_array_values(supports::AbstractArray{<:AbstractRange}) = _gibbs_values(vec(supports))

# Validate the per-element domain once, before iterating any candidates. If
# every range is empty the union is empty and the nonempty model has zero mass.
_integer_checked_support(support::AbstractRange, dims) = support
function _integer_checked_support(supports::AbstractArray{<:AbstractRange}, dims)
    length(supports) == prod(dims) || throw(DimensionMismatch("[query] an integer array " *
        "of size $dims has $(length(supports)) element supports"))
    i = findfirst(isempty, vec(supports))
    if i !== nothing && any(!isempty, supports)
        throw(ArgumentError("[query] element $i of a marginalized integer array has an empty support"))
    end
    return supports
end

# Every element at `value`; with own supports, an element outside its own
# keeps an in-support value, so no read sees an excluded state.
_integer_array_candidate(::AbstractRange{<:Integer}, value, dims) = fill(value, dims)
function _integer_array_candidate(supports::AbstractArray{<:AbstractRange}, value, dims)
    state = Array{Int}(undef, dims)
    for (i, own) in enumerate(supports)
        state[i] = value in own ? value : first(own)
    end
    return state
end

_integer_element_support(support::AbstractRange{<:Integer}, i) = support
_integer_element_support(supports::AbstractArray{<:AbstractRange}, i) = supports[i]

_integer_array_allowed(::AbstractRange{<:Integer}, i, value) = true
_integer_array_allowed(supports::AbstractArray{<:AbstractRange}, i, value) = value in supports[i]

# Per-element support bounds as plain integer arrays (data-only). Every support
# range is a contiguous UnitRange; an empty range carries `(1, 0)` so no value
# lies in `lo:hi`.
_integer_support_lo(support::AbstractRange, dims::NTuple{R,Int}) where {R} =
    fill(isempty(support) ? 1 : Int(first(support)), dims)
_integer_support_hi(support::AbstractRange, dims::NTuple{R,Int}) where {R} =
    fill(isempty(support) ? 0 : Int(last(support)), dims)
function _integer_support_lo(supports::AbstractArray{<:AbstractRange}, dims::NTuple{R,Int}) where {R}
    out = Array{Int,R}(undef, dims)
    for (i, r) in enumerate(supports)
        @inbounds out[i] = isempty(r) ? 1 : Int(first(r))
    end
    return out
end
function _integer_support_hi(supports::AbstractArray{<:AbstractRange}, dims::NTuple{R,Int}) where {R}
    out = Array{Int,R}(undef, dims)
    for (i, r) in enumerate(supports)
        @inbounds out[i] = isempty(r) ? 0 : Int(last(r))
    end
    return out
end
function _integer_bounds_mask(values::AbstractVector{<:Integer},
        lo::AbstractArray{Int}, hi::AbstractArray{Int})
    v, n = length(values), length(lo)
    mask = Matrix{Bool}(undef, v, n)
    lo_flat, hi_flat = vec(lo), vec(hi)
    for e in 1:n
        l, h = @inbounds lo_flat[e], hi_flat[e]
        for j in 1:v
            s = @inbounds values[j]
            @inbounds mask[j, e] = l <= s <= h
        end
    end
    return mask
end
function _integer_candidate_from_bounds(value::Integer,
        lo::Array{Int,R}, hi::Array{Int,R}) where {R}
    s = Int(value)
    out = Array{Int,R}(undef, size(lo))
    for i in eachindex(lo, hi)
        l, h = @inbounds lo[i], hi[i]
        @inbounds out[i] = l <= s <= h ? s : l
    end
    return out
end

function _integer_broadcast_strides(dims::NTuple{R,Int}) where {R}
    return ntuple(Val(R)) do d
        s = 1
        for k in 1:(d - 1)
            s *= dims[k]
        end
        s
    end
end

# Sum cells broadcast from `dims` into a flat Float64 vector of length `prod(dims)`.
@traceable function _integer_reduce_broadcast(cells::AbstractArray{<:Real,M},
        dims::NTuple{R,Int}) where {M,R}
    n = prod(dims)
    n == 0 && return Float64[]
    isempty(cells) && return zeros(Float64, n)
    if M == R && size(cells) == dims
        return cells isa Array{Float64} ? vec(cells) : collect(Float64, vec(cells))
    end
    for d in 1:R
        od = dims[d]
        cd = d <= M ? size(cells, d) : 1
        od == 1 || cd == od || throw(DimensionMismatch(
            "marginalize: cells of size $(size(cells)) do not broadcast from element shape $dims"))
    end
    out = zeros(Float64, n)
    strides = _integer_broadcast_strides(dims)
    for I in CartesianIndices(cells)
        e = 1
        for d in 1:R
            if d <= M && dims[d] > 1
                e += (I[d] - 1) * strides[d]
            end
        end
        @inbounds out[e] += Float64(cells[I])
    end
    return out
end

# Sum cells into their owning elements in `1:n`.
@traceable function _integer_reduce_indexed(cells::AbstractArray{<:Real},
        owner::Integer, n::Int)
    idx = Int(owner)
    1 <= idx <= n || throw(BoundsError(1:n, idx))
    out = zeros(Float64, n)
    isempty(cells) && return out
    @inbounds out[idx] = Float64(sum(cells))
    return out
end
@traceable function _integer_reduce_indexed(cells::AbstractArray{<:Real},
        owner::AbstractArray{<:Integer}, n::Int)
    n == 0 && isempty(cells) && return Float64[]
    reduced = size(cells) == size(owner) ?
        (cells isa Array{Float64} ? vec(cells) : collect(Float64, vec(cells))) :
        _integer_reduce_broadcast(cells, size(owner))
    out = zeros(Float64, n)
    isempty(reduced) && return out
    flat_owner = vec(owner)
    for i in eachindex(reduced, flat_owner)
        idx = Int(@inbounds flat_owner[i])
        1 <= idx <= n || throw(BoundsError(1:n, idx))
        @inbounds out[idx] += reduced[i]
    end
    return out
end

@inline function _logsumexp_col(W::Matrix{Float64}, e::Int, v::Int)
    top = -Inf
    for j in 1:v
        w = @inbounds W[j, e]
        (isnan(w) || w > top) && (top = w)
    end
    isfinite(top) || return top
    acc = 0.0
    for j in 1:v
        acc += exp((@inbounds W[j, e]) - top)
    end
    return top + log(acc)
end

# Pack candidate score rows (Vector of V length-n vectors) into a plain V×n Matrix.
@traceable function _integer_score_matrix(
        scores::AbstractVector{<:AbstractVector{<:Real}}, n::Int)
    v = length(scores)
    out = Matrix{Float64}(undef, v, n)
    for j in 1:v
        col = scores[j]
        for e in 1:n
            @inbounds out[j, e] = Float64(col[e])
        end
    end
    return out
end

# Pack candidate pointwise cell tuples into a tuple of plain (V, cell_dims...) arrays.
@traceable function _integer_pw_stack(pw_cells::AbstractVector{<:Tuple}, shapes::Tuple)
    v = length(pw_cells)
    return ntuple(Val(length(shapes))) do r
        cell_dims = v == 0 ? shapes[r] : size(pw_cells[1][r])
        out = Array{Float64}(undef, v, cell_dims...)
        for j in 1:v
            arr = pw_cells[j][r]
            for I in CartesianIndices(arr)
                @inbounds out[j, I] = Float64(arr[I])
            end
        end
        return out
    end
end

# Per-element log-sum-exp across candidate score matrix (V × n).
@traceable function _integer_shared_logmass(scores::AbstractMatrix{<:Real}, mask, n::Int)
    n == 0 && return Float64[]
    v = size(scores, 1)
    v == 0 && return fill(-Inf, n)
    out = Vector{Float64}(undef, n)
    for e in 1:n
        top = -Inf
        for j in 1:v
            if mask === nothing || (@inbounds mask[j, e])
                w = Float64(@inbounds scores[j, e])
                (isnan(w) || w > top) && (top = w)
            end
        end
        if !isfinite(top)
            @inbounds out[e] = top
        else
            acc = 0.0
            for j in 1:v
                if mask === nothing || (@inbounds mask[j, e])
                    acc += exp(Float64(@inbounds scores[j, e]) - top)
                end
            end
            @inbounds out[e] = top + log(acc)
        end
    end
    return out
end

# Per-element posterior probabilities with element axes preceding the support axis.
@traceable function _integer_shared_probabilities(
        scores::AbstractMatrix{<:Real}, mask,
        mass::AbstractVector{<:Real}, dims::NTuple{R,Int}) where {R}
    v = size(scores, 1)
    n = prod(dims)
    out = zeros(Float64, n, v)
    for j in 1:v
        for e in 1:n
            if (mask === nothing || (@inbounds mask[j, e])) && isfinite(@inbounds mass[e])
                @inbounds out[e, j] = exp(Float64(scores[j, e]) - Float64(mass[e]))
            end
        end
    end
    return reshape(out, (dims..., v))
end

# Column-major vector mapping each cell of `cell_dims` to its owning element in `1:E`.
function _integer_cell_owner_vector(owner::NTuple{R,Int}, cell_dims::NTuple{M,Int}) where {R,M}
    for d in 1:R
        od = owner[d]
        cd = d <= M ? cell_dims[d] : 1
        od == 1 || cd == od || throw(DimensionMismatch(
            "marginalize: cells of size $cell_dims do not broadcast from element shape $owner"))
    end
    out = Vector{Int}(undef, prod(cell_dims))
    strides = _integer_broadcast_strides(owner)
    k = 0
    for I in CartesianIndices(cell_dims)
        k += 1
        e = 1
        for d in 1:R
            if d <= M && owner[d] > 1
                e += (I[d] - 1) * strides[d]
            end
        end
        @inbounds out[k] = e
    end
    return out
end
_integer_cell_owner_vector(owner::Integer, cell_dims::Tuple{Vararg{Int}}) =
    fill(Int(owner), prod(cell_dims))
function _integer_cell_owner_vector(owner::AbstractArray{<:Integer},
        cell_dims::NTuple{M,Int}) where {M}
    size(owner) == cell_dims && return collect(Int, vec(owner))
    odims = size(owner)
    R = ndims(owner)
    for d in 1:R
        od = odims[d]
        cd = d <= M ? cell_dims[d] : 1
        od == 1 || cd == od || throw(DimensionMismatch(
            "marginalize: cells of size $cell_dims do not broadcast from owner shape $odims"))
    end
    out = Vector{Int}(undef, prod(cell_dims))
    strides = _integer_broadcast_strides(odims)
    flat = vec(owner)
    k = 0
    for I in CartesianIndices(cell_dims)
        k += 1
        idx = 1
        for d in 1:R
            if d <= M && odims[d] > 1
                idx += (I[d] - 1) * strides[d]
            end
        end
        @inbounds out[k] = Int(flat[idx])
    end
    return out
end

# Sequential predictive log-densities in field and column-major order when
# observations may share elements of the marginalized integer array.
@traceable function _integer_shared_pointwise(
        prior_scores::AbstractMatrix{<:Real}, mask, n::Int,
        pw_stack::Tuple, owners::Tuple)
    v = size(prior_scores, 1)
    if v == 0
        return ntuple(Val(length(pw_stack))) do r
            cell_dims = Base.tail(size(pw_stack[r]))
            prod(cell_dims) == 0 ? zeros(Float64, cell_dims) : fill(-Inf, cell_dims)
        end
    end
    W = Matrix{Float64}(undef, v, n)
    prev = Vector{Float64}(undef, n)
    for e in 1:n
        for j in 1:v
            @inbounds W[j, e] = (mask === nothing || mask[j, e]) ?
                Float64(prior_scores[j, e]) : -Inf
        end
        @inbounds prev[e] = _logsumexp_col(W, e, v)
    end
    return ntuple(Val(length(pw_stack))) do r
        arr = pw_stack[r]
        cell_dims = Base.tail(size(arr))
        pw = Array{Float64}(undef, cell_dims)
        isempty(pw) && return pw
        cell_owners = _integer_cell_owner_vector(owners[r], cell_dims)
        # Owners are flat in column-major order. The stack keeps every cell
        # axis after its leading candidate axis.
        for (c, I) in enumerate(CartesianIndices(pw))
            e = @inbounds cell_owners[c]
            1 <= e <= n || throw(BoundsError(1:n, e))
            for j in 1:v
                if mask === nothing || (@inbounds mask[j, e])
                    @inbounds W[j, e] += Float64(arr[j, I])
                end
            end
            mass = _logsumexp_col(W, e, v)
            p = @inbounds prev[e]
            @inbounds pw[I] = p == -Inf ? -Inf : mass - p
            @inbounds prev[e] = mass
        end
        return pw
    end
end

# The element axes precede the support axis in a public recovery record.
@traceable function _integer_probability_columns(rows, values, element_dims)
    dims = (element_dims..., length(values))
    if isempty(rows)
        zeros(Float64, dims)
    else
        reshape(stack(vec(rows); dims = 1), dims)
    end
end

# RK's existing numeric-tree batching machinery owns the array storage. The
# final axis here selects a joint integer state; vectorization adds a draw axis.
@traceable function _integer_conditional_columns(cells)
    isempty(cells) && throw(ArgumentError(
        "[query] the integer support is empty: conditional outputs are undefined"))
    result = ReactiveKernels._replicated_output!(Ref{Any}(nothing),
        first(cells), length(cells))
    for (index, cell) in enumerate(cells)
        ReactiveKernels._replicated_store!(result, index, cell)
    end
    return result
end

_integer_columns_expr(x) = x
_integer_columns_expr(x::NamedTuple) = Expr(:tuple,
    (Expr(:(=), n, _integer_columns_expr(v)) for (n, v) in pairs(x))...)

# Marginal observations are dependent. Their pointwise terms are sequential
# predictive densities in the existing NamedTuple/column-major order. Updating
# the finite state weights yields that factorization in O(states × observations).
@traceable function _integer_pointwise(scores, prior_weights)
    isempty(scores) && throw(ArgumentError(
        "[query] the integer support is empty: pointwise conditionals are undefined"))
    weights = vec(copy(prior_weights))
    pointwise = map(vec(scores)) do score
        score.pointwise
    end
    return _integer_pointwise_value(pointwise, weights)
end

@traceable _integer_pointwise_fields(values, weights, ::Tuple{}) = ()
@traceable function _integer_pointwise_fields(values, weights, names::Tuple)
    name = first(names)
    column = map(values) do value
        getproperty(value, name)
    end
    field = _integer_pointwise_value(column, weights)
    return (field, _integer_pointwise_fields(values, weights, Base.tail(names))...)
end
@traceable function _integer_pointwise_value(
        values::AbstractArray{<:NamedTuple{names}}, weights) where {names}
    return NamedTuple{names}(_integer_pointwise_fields(values, weights, names))
end
# Pointwise leaves are Float64, as in the numeric-array method below. Their
# container type depends on the declared nesting, not on any data extent.
_integer_pointwise_type(::Type{<:Number}) = Float64
_integer_pointwise_type(::Type{<:AbstractArray{T,N}}) where {T,N} =
    Array{_integer_pointwise_type(T),N}
_integer_pointwise_type(::Type{NamedTuple{names,T}}) where {names,T} =
    NamedTuple{names,Tuple{map(_integer_pointwise_type, fieldtypes(T))...}}
@traceable function _integer_pointwise_value(values::AbstractArray{<:AbstractArray}, weights)
    template = first(values)
    result = similar(template, _integer_pointwise_type(eltype(template)))
    for i in eachindex(template)
        cells = map(values) do value
            value[i]
        end
        result[i] = _integer_pointwise_value(cells, weights)
    end
    return result
end
@traceable function _integer_pointwise_value(
        values::AbstractArray{<:AbstractArray{<:Number}}, weights)
    result = similar(first(values), Float64)
    previous = logsumexp(weights)
    for i in eachindex(result)
        for (s, value) in enumerate(values)
            weights[s] += value[i]
        end
        mass = logsumexp(weights)
        result[i] = previous == -Inf ? -Inf : mass - previous
        previous = mass
    end
    return result
end
@traceable function _integer_pointwise_value(values::AbstractArray{<:Number}, weights)
    previous = logsumexp(weights)
    for (s, value) in enumerate(values)
        weights[s] += value
    end
    mass = logsumexp(weights)
    return previous == -Inf ? -Inf : mass - previous
end
