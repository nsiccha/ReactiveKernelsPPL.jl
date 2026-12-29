# Runtime inputs: `prepare_query(…; inputs = (:x,))` prepares once and takes
# the named data values as call arguments, `q(u, x)`.
#
# A binding passes most data to the graph as it was given, but it also
# evaluates data definitions and value matrices from it (`w = f(x)`,
# `X = hcat(…)`). The graph reads those as inputs of their own, so a call
# that changes `x` evaluates them again from the call's `x`, exactly as
# binding does, and passes them beside it. Everything else the preparation
# holds stays the binding's: the call checks that what it changes keeps the
# type and size the binding gave the program.

# The program of a data-only plate column. Binding evaluates such a column's
# cell from its expression, once per row, which takes no compilation. A query
# evaluates the column on every call, which is worth compiling: the cell as the
# Julia function it is written as (`_PlateCell`) or, where binding runs the
# column's kernel, that kernel, prepared once (`_PlateKernel`). The kernel is no
# substitute for the function: it evaluates what a branch skips, and writes
# `exp(x) - 1` as `expm1(x)`.
struct _PlateCell
    cell::Any
    # The names the cell reads, then the callables it captured: the function's
    # arguments after its row's inputs.
    reads::Vector{Symbol}
    captured::Vector{Any}
end
struct _PlateKernel
    kernel::Any
    # The names the column reads, then the callables its cell captured: the
    # kernel's arguments.
    reads::Vector{Symbol}
    captured::Vector{Any}
end

# The code of a plate column's cell for `_PlateCell`. It takes the steps of
# binding's evaluation, case by case (`_eval_plate_cell`, `_eval_value_expr`), so
# every row gets the same value. Where Julia's own reading of the cell differs:
# - a name assigned in a block of a value belongs to that block, so it is renamed;
# - a broadcast finishes before the next one reads it: Julia fuses nested dots,
#   which over numbers alone passes on a tuple where `broadcast` takes its entries;
# - a function the model's module resolves, unlike one of the vocabulary, is
#   compiled apart (`_call_apart`): `@fastmath` or `@simd` in it may round
#   otherwise once compiled into the cell.
# `names` maps each name the code may read to its name in the program. `count`
# numbers the renamed ones. A form without a case here has no program. Binding's
# evaluation refuses most of these. It accepts two of them:
# - an anonymous function, but `sum(v -> v * x[i], w)` adds up in another order
#   once Julia compiles that function into the loop;
# - keywords of a dotted call, but over no entries the compiled `f.(x; k = 1)` has
#   the element type Julia infers, and binding's has `Any`.
_no_program(what) = throw(ArgumentError("[query] no program for $(repr(what))"))
function _plate_cell_code(ex, names, count)
    if Meta.isexpr(ex, :block)
        return Expr(:block, Any[_plate_cell_code(st, names, count)
            for st in ex.args if !(st isa LineNumberNode)]...)
    elseif Meta.isexpr(ex, :if)
        return Expr(:if, _value_code(ex.args[1], names, count),
            Any[_plate_cell_code(arm, names, count) for arm in ex.args[2:end]]...)
    elseif Meta.isexpr(ex, :(=), 2) && ex.args[1] isa Symbol
        value = _value_code(ex.args[2], names, count)
        names[ex.args[1]] = ex.args[1]
        return Expr(:(=), ex.args[1], value)
    end
    return _value_code(ex, names, count)
end

function _value_code(ex, names, count)
    ex isa Union{Number,String,Char,AbstractArray,QuoteNode,_SourceRef} && return ex
    ex === :(:) && return ex
    ex isa Symbol && return haskey(names, ex) ? names[ex] : _no_program(ex)
    ex isa Expr || _no_program(ex)
    code(a) = _value_code(a, names, count)
    h = ex.head
    if h === :call && _literal_power(ex)
        dotted = ex.args[1] === Symbol(".^")
        power = Any[GlobalRef(Base, :literal_pow), _callee_code(dotted ? :^ : ex.args[1]),
            code(ex.args[2]), Val(ex.args[3])]
        dotted && pushfirst!(power, GlobalRef(Base, :broadcast))
        return Expr(:call, power...)
    elseif h === :call
        keywords, positional = Any[], Any[]
        keyword!(p) = push!(keywords, Meta.isexpr(p, :kw, 2) ?
            Expr(:kw, p.args[1], code(p.args[2])) : Expr(:kw, p::Symbol, code(p)))
        for a in ex.args[2:end]
            Meta.isexpr(a, :parameters) ? foreach(keyword!, a.args) :
                Meta.isexpr(a, :kw) ? keyword!(a) : push!(positional, code(a))
        end
        _is_dotted_operator_call(ex) ||
            return _call_code(_callee_code(ex.args[1]), positional, keywords)
        isempty(keywords) || _no_program(ex)
        return _broadcast_code(_callee_code(Symbol(string(ex.args[1])[2:end])), positional)
    elseif _is_dotted_call(ex)
        return _broadcast_code(_callee_code(ex.args[1]), map(code, ex.args[2].args))
    elseif h === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode
        return Expr(:., code(ex.args[1]), ex.args[2])
    elseif h === :ref
        # `end` and `begin` belong to the innermost index.
        outside = filter(p -> !(first(p) in (:end, :begin)), names)
        inside = merge(outside, Dict(:end => :end, :begin => :begin))
        return Expr(:ref, _value_code(ex.args[1], outside, count),
            Any[_value_code(i, inside, count) for i in ex.args[2:end]]...)
    elseif h === :tuple
        fields = _named_tuple_fields(ex)
        fields === nothing && return Expr(:tuple, map(code, ex.args)...)
        return Expr(:tuple, Expr(:parameters,
            Any[Expr(:kw, first(f), code(last(f))) for f in fields]...))
    elseif h in (:if, :elseif)
        return Expr(:if, map(code, ex.args)...)
    elseif h in (:&&, :||, :vect, :curly)
        return Expr(h, map(code, ex.args)...)
    elseif h === Symbol("'") && length(ex.args) == 1
        return Expr(:call, GlobalRef(Base, :adjoint), code(ex.args[1]))
    elseif h === :block
        scope, statements = copy(names), Any[]
        for st in ex.args
            st isa LineNumberNode && continue
            if Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol
                value = _value_code(st.args[2], scope, count)
                renamed = scope[st.args[1]] = Symbol(st.args[1], "#", count[] += 1)
                push!(statements, Expr(:(=), renamed, value))
            else
                push!(statements, _value_code(st, scope, count))
            end
        end
        return Expr(:block, statements...)
    elseif h in (:generator, :flatten) || _is_comprehension(ex)
        # Julia code in binding's evaluation too, with the values it reads.
        reads = _sorted_names(_expr_value_symbols(ex))
        all(nm -> haskey(names, nm) && !(nm in (:end, :begin)), reads) || _no_program(ex)
        return Expr(:let, Expr(:block, Any[Expr(:(=), nm, names[nm]) for nm in reads]...),
            Expr(:block, _value_math_rewrite(ex)))
    end
    return _no_program(ex)
end

# The function `_eval_callee` gives.
function _callee_code(fn)
    fn isa Union{_SourceRef,ReactiveKernels.KernelSpec} && return fn
    fn isa Symbol && isdefined(PPLGeneratedModels, fn) || _no_program(fn)
    return GlobalRef(PPLGeneratedModels, fn === :logistic ? :_ppl_logistic : fn)
end
_is_model_function(f) =
    f isa _SourceRef && !(f isa GlobalRef && f.mod === PPLGeneratedModels)
function _call_code(f, positional, keywords)
    # `f(x; k)` is `Core.kwcall((; k), f, x)`. A `_call_apart` with keywords of its
    # own would be slow for every call.
    call = isempty(keywords) ? Any[f, positional...] : Any[GlobalRef(Core, :kwcall),
        Expr(:tuple, Expr(:parameters, keywords...)), f, positional...]
    return Expr(:call, _apart(f)..., call...)
end
_broadcast_code(f, args) = Expr(:call, _apart(f)..., GlobalRef(Base, :broadcast), f, args...)
_apart(f) = _is_model_function(f) ? (GlobalRef(@__MODULE__, :_call_apart),) : ()
@noinline _call_apart(f::F, args::Vararg{Any,N}) where {F,N} = f(args...)

# The program of the column `ex`. Throws where it has none.
function _plate_program(ex)
    if _is_kernel_cell(ex)
        reads = sort!(collect(Symbol, _plate_column_reads(ex)))
        spec, captured = _plate_column_kernel(ex, reads)
        return _PlateKernel(ReactiveKernels.prepare(spec), reads, captured)
    end
    lam = ex.args[2]
    formals = _plate_formals(lam)
    reads = sort!(collect(Symbol, _plate_column_reads(Expr(:do, Expr(:call, :plate), lam))))
    names = Dict{Symbol,Symbol}(nm => nm for nm in Iterators.flatten((formals, reads)))
    inputs = Dict{Symbol,Any}()
    body = _capture_reads(_plate_cell_code(lam.args[2], names, Ref(0)); inputs)
    ports = _sorted_names(keys(inputs))
    source = Expr(:->, Expr(:tuple, formals..., reads..., ports...), body)
    scope = ReactiveKernels._kernel_eval_module(PPLGeneratedModels, source)
    return _PlateCell(ReactiveKernels._constructor_source(source, scope), reads,
        Any[inputs[name] for name in ports])
end

function _plate_value(p::_PlateCell, ex, lookup, label)
    lanes, n = _plate_lanes(ex, lookup, label)
    return _plate_rows(p.cell, Tuple(lanes), (map(lookup, p.reads)..., p.captured...), n)
end
_plate_value(p::_PlateKernel, ex, lookup, label) =
    p.kernel(map(lookup, p.reads)..., p.captured...)
_plate_rows(cell::F, lanes::L, values::V, n::Int) where {F,L<:Tuple,V<:Tuple} =
    [cell(map(lane -> _plate_lane_value(lane, k), lanes)..., values...) for k in 1:n]

# A column's value by its program. Where that fails, binding's evaluation gives
# the value or names the cause: a program first evaluates every definition the
# cell names, also one that only a branch not taken reads.
function _run_plate(program, ex, lookup, label)
    try
        return _plate_value(program, ex, lookup, label)
    catch e
        e isa InterruptException && rethrow()
    end
    return _eval_plate_column(ex, lookup, label)
end

# The per-call evaluation of what a binding computes from runtime inputs.
struct _DerivedInputs
    plan::StructuralPlan
    # The ports the call's values bind to, in call order.
    ports::Vector{Symbol}
    # Value matrices reading a runtime input, in binding order.
    matrices::Vector{DesignMatrix}
    # Data definitions reading a runtime input that binding evaluates, in
    # binding order; `columns` are those it binds as graph inputs.
    names::Vector{Symbol}
    columns::Set{Symbol}
    # The graph inputs evaluated per call, in the kernel's argument order.
    passed::Vector{Symbol}
    # The binding's value of each matrix and definition above.
    templates::Dict{Symbol,Any}
    # Every other value the definitions read: the binding's.
    base::Dict{Symbol,Any}
    exprs::Dict{Symbol,Any}
    vector_defs::Set{Symbol}
    # The plate columns among the definitions a call evaluates.
    plates::Dict{Symbol,Union{_PlateCell,_PlateKernel}}
end

# `S` counts the call's arguments before the runtime inputs: the integer
# state, then the given values (`have`).
struct _InputQuery{K,S}
    kernel::K
    discrete::Bool
    given::Vector{Symbol}
    inputs::Vector{Symbol}
    # The binding's value of each input: its type and size are the program's.
    templates::Vector{Any}
    derived::_DerivedInputs
end
_InputQuery(kernel, discrete::Bool, given, inputs, templates, derived) =
    _InputQuery{typeof(kernel),discrete + length(given)}(kernel, discrete, given,
        inputs, templates, derived)

function Base.show(io::IO, q::_InputQuery)
    print(io, "prepared query with runtime inputs (",
        join(string.(q.inputs), ", "), "): call it as q(u, ",
        q.discrete ? "discrete, " : "", (string(g, ", ") for g in q.given)...,
        join(string.(q.inputs), ", "), ")")
end

function (q::_InputQuery{K,S})(u, args::Vararg{Any,N}) where {K,S,N}
    N == S + length(q.inputs) || throw(ArgumentError("[query] this query takes " *
        "the parameter vector" * (q.discrete ? ", named integer state" : "") *
        (isempty(q.given) ? "" : ", the given value" * (length(q.given) == 1 ? "" : "s") *
            " (" * _quoted_names(q.given) * ")") *
        " and $(length(q.inputs)) runtime input" *
        (length(q.inputs) == 1 ? "" : "s") * " (" * _quoted_names(q.inputs) *
        "), got $N"))
    data = ntuple(i -> args[S + i], Val(N - S))
    for i in eachindex(q.inputs)
        _same_shape(q.templates[i], data[i]) || _input_mismatch(q.inputs[i],
            q.templates[i], data[i])
    end
    return q.kernel(u, args..., _derived_values(q.derived, data)...)
end

_quoted_names(names) = join(("`$n`" for n in names), ", ", " and ")

_value_summary(v::AbstractArray) = string(typeof(v), " of size ", size(v))
_value_summary(v) = string(typeof(v), " ", repr(v))

function _input_mismatch(name, template, v)
    throw(ArgumentError("[query] runtime input `$name` must have the type " *
        "and size of the value it was bound with, " * _value_summary(template) *
        "; got " * _value_summary(v) * ". The preparation holds the program " *
        "and every extent of that binding: bind the other type or size with " *
        "`bind_data` and prepare again."))
end

# The call may change floating-point values; everything else in a value (its
# type, the size of an array, integers, Booleans, labels, ranges, and non-float
# fields of structured/custom `AbstractArray` values) is what it was bound as.
# Non-dense `AbstractArray` values compare by type, size and fields instead of
# scanning `size(a)` via elementwise `isequal`/`getindex`.
function _same_shape(a, b)
    typeof(a) === typeof(b) || return false
    a isa Union{AbstractFloat,Complex{<:AbstractFloat}} && return true
    if a isa Array
        size(a) == size(b) || return false
        eltype(a) <: Union{AbstractFloat,Complex{<:AbstractFloat}} && return true
        return all(_same_shape(x, y) for (x, y) in zip(a, b))
    end
    a isa Union{Tuple,NamedTuple} &&
        return all(_same_shape(x, y) for (x, y) in zip(a, b))
    if a isa AbstractArray && !(a isa AbstractRange)
        size(a) == size(b) || return false
        n = nfields(a)
        n > 0 && return all(i -> isdefined(a, i) == isdefined(b, i) &&
            (!isdefined(a, i) || _same_shape(getfield(a, i), getfield(b, i))), 1:n)
    end
    return isequal(a, b)
end

# Whether a re-evaluated derived value reproduces what binding bound. Avoids
# elementwise `isequal` over non-dense `AbstractArray` values (comparing type,
# size and fields instead of scanning `size(a)` via `getindex`).
function _same_derived_value(a, b)
    typeof(a) === typeof(b) || return false
    a === b && return true
    if a isa Array
        size(a) == size(b) || return false
        return isequal(a, b)
    end
    a isa Union{Tuple,NamedTuple} &&
        return all(_same_derived_value(x, y) for (x, y) in zip(a, b))
    if a isa AbstractArray && !(a isa AbstractRange)
        size(a) == size(b) || return false
        n = nfields(a)
        n > 0 && return all(i -> isdefined(a, i) == isdefined(b, i) &&
            (!isdefined(a, i) || _same_derived_value(getfield(a, i), getfield(b, i))), 1:n)
    end
    return isequal(a, b)
end

# What binding computes from the inputs `args`, evaluated in the binding's own
# order: value matrices first, then each data definition, every column one in
# its bound storage. Returns every value by name.
function _derived_memo(d::_DerivedInputs, args::Tuple)
    memo = Dict{Symbol,Any}()
    for (p, v) in zip(d.ports, args)
        memo[p] = v
    end
    for m in d.matrices
        memo[m.name] = _value_matrix(m, c -> haskey(memo, c) ? memo[c] : d.base[c])
    end
    isempty(d.names) && return memo
    lookup = _definition_lookup(d.plan, d.base, d.exprs, d.vector_defs, memo;
        d.plates)
    for nm in d.names
        v = try
            lookup(nm)
        catch e
            e isa ContractValidationError && rethrow()
            throw(ContractValidationError("[query] data definition `$nm` " *
                "failed to evaluate on the call's runtime inputs: " *
                sprint(showerror, e)))
        end
        nm in d.columns && (memo[nm] = _bound_column_value(v))
    end
    return memo
end

# The graph inputs a call evaluates, in the kernel's argument order, after
# checking that everything evaluated keeps what the preparation holds.
function _derived_values(d::_DerivedInputs, args::Tuple)
    isempty(d.templates) && return ()
    memo = _derived_memo(d, args)
    for (nm, template) in d.templates
        _same_shape(template, memo[nm]) || throw(ArgumentError(
            "[query] `$nm`, which binding computes from the runtime " *
            "input" * (length(d.ports) == 1 ? "" : "s") * ", is " *
            _value_summary(memo[nm]) * " for these values, but this " *
            "preparation was made for " * _value_summary(template) *
            ". Only floating-point values may change between calls: " *
            "what indexes, counts or sizes the program stays as bound. " *
            "Bind these values with `bind_data` and prepare again."))
    end
    return Tuple(memo[nm] for nm in d.passed)
end

# ── Preparation ──────────────────────────────────────────────────────────

# The port a data value of `plan` binds to: a number the model reads as a
# model-level value travels under its internal input (`_bound_value_input`).
function _runtime_input_port(plan::StructuralPlan, name::Symbol)
    input = _bound_value_input(name)
    return input in _bound_value_inputs(plan) ? input : name
end

# The caller's data values of a binding, by the names the caller gave them:
# supplied, and neither computed by binding nor internal.
function _runtime_input_candidates(plan::StructuralPlan)
    computed = union(_defined_names(plan), (m.name for m in plan.matrices))
    names = Symbol[]
    for (k, v) in plan.columns
        _supplied(v) || continue
        s = String(k)
        if startswith(s, "_rkppl_value_")
            push!(names, Symbol(chopprefix(s, "_rkppl_value_")))
        elseif !(k in computed) && !startswith(s, "_rkppl_") && !startswith(s, "_ppl_")
            push!(names, k)
        end
    end
    return sort!(names)
end

# Names whose values binding checks as observations, or against them: every
# value the program observes (its `pointwise` fields: graph observations and
# conditioned declarations), the observations of statistical responses
# (conditioned values, caller-owned observations, derived responses), and the
# response slots read as data (weights, trials, scales, censoring bounds,
# cutpoints).
function _observation_checked_names(built, plan::StructuralPlan)
    names = Set{Symbol}(first(f) for f in last(_program_pointwise(built, plan)))
    slot!(s) = s isa Symbol ? push!(names, s) :
        s isa ScalePredictorRef ? push!(names, s.predictor) : names
    for r in plan.responses
        push!(names, r.response)
        union!(names, r.count_columns, r.extra_responses)
        foreach(slot!, (r.weights, r.trials, r.scale, r.nu, r.zi, r.discrimination,
            r.mi_jobs, r.evidence.lower, r.evidence.upper))
        foreach(slot!, r.mixture_scales)
        foreach(slot!, r.mixture_trials)
        r.interval === nothing || foreach(slot!, r.interval)
        r.thresholds === nothing || push!(names, _threshold_name(r.thresholds))
    end
    for p in plan.external_observations
        push!(names, p.name)
    end
    for n in plan.conditioned
        push!(names, n, _conditioned_input(n))
    end
    union!(names, plan.indexed_observations, _derived_response_names(plan))
    for s in _observed_selections(plan, plan.columns)
        push!(names, s.array)
    end
    for (k, role) in plan.roles
        role in (:data, :predictor) || push!(names, k)
    end
    return names
end

# Names binding reads as factor labels and maps to level codes.
function _label_names(plan::StructuralPlan)
    names = Set{Symbol}(_label_only_columns(plan))
    for m in plan.levelmaps
        push!(names, m.column, m.source)
    end
    return names
end

# A value the call may change: a floating-point number, or a dense array whose
# entries are such values.
_float_valued(v) = v isa AbstractFloat ||
    (v isa Array && (eltype(v) <: AbstractFloat ||
        (!isempty(v) && all(_float_valued, v))))

function _refuse_input(name::Symbol, why::AbstractString)
    throw(ContractValidationError("[query] runtime input `$name`: " * why))
end

# Validate the `inputs` of `plan` and plan what each call evaluates.
function _derived_inputs(built, plan::StructuralPlan, inputs)
    isempty(inputs) && throw(ContractValidationError(
        "[query] `inputs` names no data value"))
    for name in inputs
        name isa Symbol || throw(ContractValidationError("[query] `inputs` " *
            "holds names of data values (Symbols), got $(repr(name))"))
    end
    allunique(inputs) || throw(ContractValidationError(
        "[query] `inputs` names a data value twice: " * _quoted_names(inputs)))
    candidates = _runtime_input_candidates(plan)
    observed = _observation_checked_names(built, plan)
    labels = _label_names(plan)
    ports = Symbol[]
    for name in inputs
        port = _runtime_input_port(plan, name)
        (name in observed || port in observed) && _refuse_input(name,
            "binding checks it as an observation or against one (its " *
            "support, missing entries, weights, trials or bounds), and a call " *
            "would skip those checks. Rebind to change it.")
        name in candidates || _refuse_input(name, "this binding has no data " *
            "value `$name` that a call can supply. " * (isempty(candidates) ?
            "It binds no data values." :
            "Its data values are " * _quoted_names(candidates) * ".") *
            (haskey(plan.columns, name) || name in _defined_names(plan) ?
            " `$name` is computed by binding from them: name the data values it reads." : ""))
        (name in labels || port in labels) && _refuse_input(name,
            "binding maps its labels to level codes. Rebind to change it.")
        value = plan.columns[port]
        _float_valued(value) || _refuse_input(name, "it is bound as " *
            _value_summary(value) * ". A runtime input is a floating-point " *
            "number or a dense `Array` of them: binding checks other data value by " *
            "value (indices, counts, extents, labels). Bind a value read only " *
            "as a number as floating-point (`Float64.(x)`) to supply it per call.")
        push!(ports, port)
    end
    # What binding computes from the inputs: value matrices over them, and
    # every data definition reading one of those, through other definitions.
    exprs, vector_defs = _definition_exprs(plan)
    frozen = _sorted_names(keys(plan.frozen.values))
    matrices = DesignMatrix[m for m in plan.matrices
        if m.name ∉ frozen && haskey(plan.columns, m.name) &&
            _supplied(plan.columns[m.name]) && any(c -> c in ports, m.columns)]
    roots = Set{Symbol}(ports)
    union!(roots, (m.name for m in matrices))
    affected = Set{Symbol}(nm for (nm, order) in _definition_read_orders(plan, frozen)
        if !(nm in frozen) && any(in(roots), @view order[2:end]))
    # Of those, binding evaluates the ones it binds as graph inputs and the
    # module data it evaluates for them. The graph computes the rest from
    # its inputs, as it does for every binding.
    columns = Set{Symbol}(nm for nm in affected
        if haskey(plan.columns, nm) && _supplied(plan.columns[nm]))
    names = sort!(collect(union(columns, intersect(affected, _module_data_names(plan)))))
    reached = sort!(collect(intersect(union(names, (m.name for m in matrices)), observed)))
    isempty(reached) || _refuse_input(first(inputs), "binding computes " *
        _quoted_names(reached) * " from the runtime inputs and checks " *
        (length(reached) == 1 ? "it" : "them") * " as an observation or " *
        "against one. Rebind to change " * (length(inputs) == 1 ? "it" : "them") * ".")
    replaced = union(Set{Symbol}(ports), affected, (m.name for m in matrices))
    base = Dict{Symbol,Any}(k => v for (k, v) in plan.columns if !(k in replaced))
    data = plan.data_values
    if data !== nothing
        lock(data.lock) do
            for (k, v) in data.values
                k in replaced || (base[k] = v)
            end
        end
    end
    passed = Symbol[m.name for m in matrices]
    append!(passed, (nm for nm in names if nm in columns))
    derived = _DerivedInputs(plan, ports, matrices, names, columns, passed,
        Dict{Symbol,Any}(), base, exprs, vector_defs,
        Dict{Symbol,Union{_PlateCell,_PlateKernel}}())
    # The binding's own values, evaluated again: the per-call evaluation must
    # reproduce what binding bound before it may replace it.
    memo = try
        _derived_memo(derived, Tuple(plan.columns[p] for p in ports))
    catch e
        _refuse_input(first(inputs), "binding computes values from it that " *
            "cannot be evaluated per call: " * sprint(showerror, e))
    end
    for nm in passed
        v, bound = memo[nm], plan.columns[nm]
        _same_derived_value(v, bound) || _refuse_input(
            first(inputs), "evaluating `$nm` again from the bound values gives " *
            _value_summary(v) * ", not the bound " * _value_summary(bound) *
            ", so a call could not reproduce what binding computes from it.")
    end
    for nm in Iterators.flatten((passed, names))
        derived.templates[nm] = memo[nm]
    end
    _prepare_plates!(derived, memo)
    return derived
end

# Make a program of each plate column with rows that evaluating `d` read. `memo`
# holds the values binding's evaluation gave. That evaluation stays where a
# column has no program or one that fails or gives another value, and where it
# skipped a definition the cell names, which a program would evaluate per call.
function _prepare_plates!(d::_DerivedInputs, memo::Dict{Symbol,Any})
    evaluated = sort!(collect(keys(memo)))
    lookup = _definition_lookup(d.plan, d.base, d.exprs, d.vector_defs, memo)
    known = Set{Symbol}(Iterators.flatten((evaluated, keys(d.base))))
    for nm in evaluated
        ex = get(d.exprs, nm, nothing)
        _is_plate_column_expr(ex) && !isempty(memo[nm]) || continue
        try
            program = _plate_program(ex)
            issubset(program.reads, known) &&
                _same_derived_value(_plate_value(program, ex, lookup, nm), memo[nm]) &&
                (d.plates[nm] = program)
        catch e
            e isa InterruptException && rethrow()
        end
    end
    return d
end

# Prepare `want` with the `inputs` of `plan` left as call arguments, after the
# integer state and the `given` values.
function _prepare_wants_inputs(built, plan::StructuralPlan, want, inputs;
        on_error = nothing, exemplars = nothing, given = (), extra = (;))
    derived = _derived_inputs(built, plan, Any[x for x in inputs])
    inputs = Symbol[x for x in inputs]
    runtime = (derived.ports..., derived.passed...)
    state = _has_integer_parameters(plan) ? (:_ppl_discrete,) : ()
    have = (:unconstrained, state..., given..., runtime..., keys(extra)...,
        (n for n in _query_have(plan)[2:end] if !(n in runtime) && !(n in state))...)
    full = merge(_query_bound(plan), extra)
    names = Tuple(k for k in keys(full) if !(k in runtime))
    bound = NamedTuple{names}(Tuple(full[k] for k in names))
    examples = exemplars === nothing ? nothing : (exemplars...,
        (plan.columns[p] for p in derived.ports)...,
        (derived.templates[nm] for nm in derived.passed)...)
    kernel = _absent_refusal(plan, built.spec, have, want) do
        _prepare_cached(plan, built.spec; have,
            want, bound, on_error, exemplars = examples)
    end
    return _InputQuery(kernel, _has_integer_parameters(plan) &&
        !haskey(plan.frozen.values, :_ppl_discrete), Symbol[given...], inputs,
        Any[plan.columns[p] for p in derived.ports], derived)
end
