# Native forward sampling runs at a query boundary. Its program retains ordinary
# Julia broadcasts and calls the same author bindings that the density resolved.
# The authored program a prior draw reads, as lowering expanded it.
_draw_source(ast, mod, inputs, observed, scopes) =
    (ast, _DrawSource(ast, mod, copy(inputs), copy(observed), scopes), scopes)

"""
    sampling_draw(rng, rhs)

Draw one constrained event from the constructed sampling RHS. Implement this
method on a caller-owned law alongside `sampling_logdensity`. Only the supplied
random stream may be advanced. Conditional arguments belong to the RHS object.
Loading Distributions supplies this method for its distributions.
"""
sampling_draw(rng, rhs) = throw(ArgumentError("sampling RHS $(typeof(rhs)) needs a sampling_draw method"))

function _generation_constructor(::Val{name}) where {name}
    throw(ArgumentError("no native draw constructor for `$name`; the Distributions extension supplies the supported built-in laws"))
end

# Substitute only the distribution constructor. Parameters, keywords and
# caller-owned constructors keep their Julia meaning in the defining module.
function _generation_law(rhs, mod, names, site)
    if Meta.isexpr(rhs, :if)
        # A law chosen by a condition draws from the law it selects.
        conditions, laws = _law_branches(rhs, "draw at `$site`")
        return _law_branch_expr(
            Any[_resolve_module_calls(c, mod, names, site) for c in conditions],
            Any[_generation_law(law, mod, names, site) for law in laws])
    end
    dotted = _is_dotted_call(rhs)
    if Meta.isexpr(rhs, :call) || dotted
        head = first(rhs.args)
        if head isa Symbol && _builtin_rhs_head(head)
            head in (:flat, :Flat) && _sfail("draw at `$site`: an improper flat density has no normalized conditional generator")
            head === :restricted && _sfail("draw at `$site`: a restricted density needs a normalized joint generation law")
            # Name the public package in the executable expression. Extensions
            # can provide a constructor without binding their module in Main.
            _generation_constructor(Val(head))
            ctor = :($(GlobalRef(@__MODULE__, :_generation_constructor))(Val($(QuoteNode(head)))))
            args = dotted ? rhs.args[2].args : rhs.args[2:end]
            vals = if head in (:truncated, :Ordered)
                Any[_generation_law(first(args), mod, names, site),
                    (_resolve_module_calls(a, mod, names, site) for a in args[2:end])...]
            else
                Any[_resolve_module_calls(a, mod, names, site) for a in args]
            end
            return dotted ? Expr(:., ctor, Expr(:tuple, vals...)) : Expr(:call, ctor, vals...)
        end
    end
    return _resolve_module_calls(rhs, mod, names, site)
end

# The axes on a declaration describe the output domain. Broadcast a shared
# law across the domain without constructing a copy per cell. One whole-event
# law is sampled once and checked against its declared shape.
_draw_axis(axis) = length(axis)
_draw_axis(axis::Integer) = axis
function _draw_event(rng, law, shape::Tuple)
    value = sampling_draw(rng, law)
    isempty(shape) || (value isa AbstractArray && size(value) == shape) ||
        throw(DimensionMismatch("generated event has size $(size(value)), expected $shape"))
    return value
end

function _draw_elements(rng, laws, shape::Tuple)
    if isempty(shape)
        return laws isa AbstractArray ? map(law -> sampling_draw(rng, law), laws) : sampling_draw(rng, laws)
    end
    domain = CartesianIndices(shape)
    laws isa AbstractArray || return map(_ -> sampling_draw(rng, laws), domain)
    Base.Broadcast.combine_axes(domain, laws) == axes(domain) ||
        throw(DimensionMismatch("broadcast law does not fit declared shape $shape"))
    return broadcast((_, law) -> sampling_draw(rng, law), domain, laws)
end

# Each slice is one whole vector event. The distribution arguments can be
# shared or broadcast over the slices, just as they are in the density.
function _draw_slices(rng, laws, shape::Tuple{Int,Int}, dim)
    draws = _draw_elements(rng, laws, (shape[dim],))
    width = shape[3 - dim]
    all(x -> x isa AbstractVector && length(x) == width, draws) ||
        throw(DimensionMismatch("generated vector does not match its declared slice width $width"))
    isempty(draws) && return Matrix{eltype(eltype(draws))}(undef, shape)
    return stack(draws; dims=dim)
end

# A grouping axis is the same ordered set of levels used by array layout.
function _draw_axis_expr(ex)
    ex isa Expr || return ex
    if Meta.isexpr(ex, :call, 2) && first(ex.args) === :levels
        return Expr(:call, GlobalRef(@__MODULE__, :_ppl_levels), ex.args[2])
    end
    return Expr(ex.head, map(_draw_axis_expr, ex.args)...)
end

function _draw_site(st, name, mod, names, rng)
    lhs, rhs = st.args[2], st.args[3]
    slice = Meta.isexpr(lhs, :call, 2) && lhs.args[1] in (:eachrow, :eachcol)
    target = slice ? lhs.args[2] : lhs
    target isa Symbol || Meta.isexpr(target, :ref) ||
        _sfail("generation at `$name` needs a whole event or declared array axes")
    axes = target isa Symbol ? () : target.args[2:end]
    shape = Expr(:tuple, (Expr(:call, GlobalRef(@__MODULE__, :_draw_axis),
        _resolve_module_calls(_draw_axis_expr(a), mod, names, name)) for a in axes)...)
    law = _generation_law(rhs, mod, names, name)
    if slice
        length(axes) == 2 || _sfail("generation at `$name` needs two declared matrix axes")
        dim = lhs.args[1] === :eachrow ? 1 : 2
        return Expr(:call, GlobalRef(@__MODULE__, :_draw_slices), rng, law, shape, dim)
    end
    draw = _is_broadcast_sample(st) ? :_draw_elements : :_draw_event
    return Expr(:call, GlobalRef(@__MODULE__, draw), rng, law, shape)
end

struct _NativeDrawQuery{F,D,L}
    program::F
    inputs::D
    layout::L
end

# Read one physical site or an axis from the current binding, including the
# input spelling of pinned/conditioned values and bound scalar definitions.
function _draw_input(plan, name)
    for key in (_conditioned_input(name), _bound_value_input(name), name)
        haskey(plan.columns, key) || continue
        v = plan.columns[key]
        _supplied(v) || _sfail("generation reads absent input `$name`")
        return v
    end
    _sfail("generation needs a value for `$name`")
end

_draw_second_law(name) =
    _sfail("joint generation needs one conditional law for `$name`; a second factor does not specify a draw")

# A fitted plate's column that another statement also declares. A draw that
# needs it is refused; until then it stays unread, as the plate was.
struct _DrawConflict end

function _draw_declarations(stmts, observed; cell = false, factors = Set{Symbol}())
    defs = Dict{Symbol,Any}()
    order = Symbol[]
    function declare(name, st)
        haskey(defs, name) && _draw_second_law(name)
        defs[name] = st
        push!(order, name)
    end
    for st in stmts
        st isa LineNumberNode && continue
        loop = _plate_loop(st)
        if cell && loop !== nothing
            foreach(n -> declare(n, st), _draw_plate_columns(loop))
            continue
        elseif loop !== nothing
            # A fitted plate's columns are its outputs. Its cell runs only
            # when a draw reads one, so a statement it cannot run is
            # refused then (`_draw_plate_cell`).
            for n in _draw_plate_columns(loop; strict = false)
                n in observed && continue
                if haskey(defs, n)
                    defs[n] = _DrawConflict()
                else
                    defs[n] = st
                    push!(order, n)
                end
            end
            continue
        elseif _is_sample(st) || _is_broadcast_sample(st) || Meta.isexpr(st, :(=), 2)
            name = _merge_stem(_stmt_lhs(st))
            name in observed && continue
            name in factors && !Meta.isexpr(st, :(=)) && continue
            if name isa Symbol
                # A plate above may already write it: the two declarations
                # cannot both specify the draw.
                get(defs, name, nothing) isa _DrawConflict && continue
                if !cell && haskey(defs, name) && _plate_loop(defs[name]) !== nothing
                    defs[name] = _DrawConflict()
                    continue
                end
                declare(name, st)
                continue
            end
        end
        cell && _sfail("generation cannot run the `@plate` cell statement `$st`")
    end
    return defs, order
end

# The LHS visible outside a plate loses one cell index. A nested plate
# writing x[i][j] first produces x[i] and the outer plate then produces x.
# Without `strict`, the columns of the statements a draw can run are listed
# and the others are skipped.
function _draw_plate_columns(loop; strict = true)
    index = loop.args[1].args[1]
    columns = Any[]
    for st in loop.args[2].args
        st isa LineNumberNode && continue
        inner = _plate_loop(st)
        targets = if inner !== nothing
            _draw_plate_columns(inner; strict)
        elseif _is_sample(st) || _is_broadcast_sample(st) || Meta.isexpr(st, :(=), 2)
            (_stmt_lhs(st),)
        elseif strict
            _sfail("generation cannot run the `@plate` statement `$st`")
        else
            ()
        end
        for lhs in targets
            lhs isa Symbol && continue
            target = Meta.isexpr(lhs, :call, 2) && _symbol_in(first(lhs.args), (:eachrow, :eachcol)) ?
                lhs.args[2] : lhs
            while Meta.isexpr(target, :ref) && !(length(target.args) == 2 && target.args[2] === index)
                target = target.args[1]
            end
            if !Meta.isexpr(target, :ref, 2)
                strict && _sfail("generated plate output `$lhs` needs its cell index `$index`")
                continue
            end
            push!(columns, target.args[1])
        end
    end
    return unique!(columns)
end

# The statements of a fitted plate that a draw runs. A sampled column whose
# value the draw takes from the parameters or the data is left out, so the
# cell's reads of it at its index read that value. `keep(name)` keeps the
# law of a sampled column, which a prior draw draws in the cell. Returns
# `nothing` when no statement remains.
function _draw_fitted_plate(st, keep)
    loop = _plate_loop(st)
    body = Any[]
    for s in loop.args[2].args
        if _plate_loop(s) !== nothing
            inner = _draw_fitted_plate(s, keep)
            inner === nothing || push!(body, inner)
        elseif s isa Expr && (_is_sample(s) || _is_broadcast_sample(s)) && !(_stmt_lhs(s) isa Symbol)
            keep(_merge_stem(_stmt_lhs(s))) && push!(body, s)
        else
            push!(body, s)
        end
    end
    all(s -> s isa LineNumberNode, body) && return nothing
    return Expr(:macrocall, st.args[1], st.args[2], Expr(:for, loop.args[1], Expr(:block, body...)))
end

_draw_cell_refs(ex, index, locals) = ex
function _draw_cell_refs(ex::Expr, index, locals)
    Meta.isexpr(ex, :ref, 2) && ex.args[2] === index && haskey(locals, ex.args[1]) &&
        return locals[ex.args[1]]
    ex.head === :quote && return ex
    return Expr(ex.head, (_draw_cell_refs(a, index, locals) for a in ex.args)...)
end

# Each cell reads its own entry of a column its plate defines, which
# `_draw_cell_refs` has replaced. Any other read of the column, of another
# entry or of the whole vector, is another cell's value: the cells would be a
# recurrence over the plate's index, which a `@plate` does not express.
function _check_draw_cell_reads(cell, index, columns)
    reads = intersect(_statement_value_reads!(Set{Symbol}(), cell), columns)
    isempty(reads) && return nothing
    name = minimum(reads)
    entry = nothing
    walk(e) = e isa Expr && !(e.head in (:quote, :inert)) &&
        (Meta.isexpr(e, :ref) && e.args[1] === name ? (entry = e; true) : any(walk, e.args))
    walk(cell)
    entry === nothing && _sfail("a `@plate` cell reads `$name` without an index: " *
        "the plate defines `$name` one entry per cell, so the whole vector exists " *
        "only after the loop. Read this cell's own entry as `$name[$index]`, or " *
        "use the whole `$name` below the `@plate`")
    _sfail("a `@plate` cell reads `$entry`, an entry of `$name` other than its own: " *
        "each cell reads its own entry, `$name[$index]`. A cell that reads another " *
        "cell's entry makes the cells a recurrence over `$index`, which a `@plate` " *
        "does not express: write the loop as a `@scan`, or, if computing `$name` " *
        "reads no other cell, read `$entry` in a later `@plate`")
end

_draw_rhs(st, name, mod, names, rng) = Meta.isexpr(st, :(=), 2) ?
    _resolve_module_calls(last(st.args), mod, names, name) : _draw_site(st, name, mod, names, rng)

# Construct the needed definitions in dependency order. The same traversal
# orders top-level draws and the declarations within one repeated call.
function _draw_lines(valueof, outputs, names; order=outputs)
    needed = Dict{Symbol,Tuple{Any,Vector{Symbol}}}()
    function visit(n)
        haskey(needed, n) && return
        value = valueof(n)
        # What the value reads as Julia scopes it: a closure's or a
        # generator's own variables are not reads (`v = map(v -> 2v, xs)`).
        deps = sort!(collect(intersect(_statement_value_reads!(Set{Symbol}(), value), names)); by=string)
        needed[n] = (value, deps)
        foreach(visit, deps)
    end
    foreach(visit, outputs)
    lines = Expr[]
    active = Set{Symbol}()
    function emit(n)
        n in active && _sfail("cyclic generation dependency at `$n`")
        haskey(needed, n) || return
        value, deps = pop!(needed, n)
        push!(active, n)
        foreach(emit, deps)
        push!(lines, Expr(:(=), n, value))
        delete!(active, n)
    end
    foreach(emit, order)
    return lines
end

function _draw_records(cell, captures, indices)
    T = ReactiveKernels._promote_op(cell, typeof(captures), eltype(indices))
    collect(T, Base.Generator(ReactiveKernels._PackedComprehensionElement(cell, captures), indices))
end

# Draw a record in one invocation of the cell. Only columns read outside
# this plate leave the cell. Selecting another local projects that same row.
function _draw_plate_values(defs, declaration_order, outputs, mod, names, rng, cells)
    expressions = Dict{Symbol,Expr}()
    for plate in unique(defs[n] for n in declaration_order if _plate_loop(defs[n]) !== nothing)
        columns = _draw_plate_columns(_plate_loop(plate))
        outside = Set{Symbol}(outputs)
        for st in values(defs)
            st === plate || _statement_value_reads!(outside, st)
        end
        exports = filter(in(outside), columns)
        isempty(exports) && continue
        cell = _draw_plate_cell(plate, exports, mod, names, rng, cells)
        _draw_plate_records!(expressions, cell, exports, cells)
    end
    return expressions
end

# The record cell of one plate that returns the columns `exports`: its body,
# the enclosing names it reads, and the indices it runs over. A nested
# plate's cell is added to `cells`.
function _draw_plate_cell(plate, exports, mod, names, rng, cells)
    loop = _plate_loop(plate)
    index, domain = loop.args[1].args
    columns = _draw_plate_columns(loop)
    locals = Dict(n => gensym(n) for n in columns)
    cell = _draw_cell_refs(loop.args[2], index, locals)
    _check_draw_cell_reads(cell, index, columns)
    cell_defs, order = _draw_declarations(cell.args, (); cell=true)
    projected = [locals[n] for n in exports]
    cell_names = union(names, keys(cell_defs), (index,))
    nested = _draw_plate_values(cell_defs, order, projected, mod, cell_names, rng, cells)
    lines = _draw_lines(projected, union(keys(cell_defs), keys(nested)); order) do n
        haskey(nested, n) && return nested[n]
        _draw_rhs(cell_defs[n], n, mod, cell_names, rng)
    end
    body = Expr(:block, lines..., Expr(:tuple, projected...))
    reads = _closure_reads(Expr(:->, index, body))
    captures = sort!(collect(intersect(reads, union(names, (rng,), first.(cells)))); by=string)
    indices = _resolve_module_calls(_draw_axis_expr(domain), mod, names, :plate)
    return (; index, body, captures, indices)
end

# The expression drawing a cell's records, and each exported column of it.
# The cell's program is compiled with the others once the query is complete.
function _draw_plate_records!(expressions, cell, exports, cells)
    # The ordinary RK comprehension cell gives empty domains their
    # inferred element type. Pack the captures just as wide RK cells do.
    env = gensym(:captures)
    bindings = [Expr(:(=), n, Expr(:ref, env, k)) for (k, n) in enumerate(cell.captures)]
    program = Expr(:->, Expr(:tuple, env, cell.index), Expr(:block, bindings..., cell.body))
    handle = gensym(:cell)
    push!(cells, handle => program)
    rows = gensym(:records)
    expressions[rows] = Expr(:call, GlobalRef(@__MODULE__, :_draw_records),
        handle, Expr(:tuple, cell.captures...), cell.indices)
    for (k, n) in enumerate(exports)
        field = Expr(:call, Expr(:curly, GlobalRef(ReactiveKernels, :_PackIndex), k))
        expressions[n] = Expr(:call, GlobalRef(Base, :map), field, rows)
    end
    return expressions
end

function _prepare_prior(plan::StructuralPlan)
    isbound(plan) || _sfail("bind the model inputs before preparing a draw")
    src = plan.draw_source
    src === nothing && _sfail("native generation needs the sampling declarations of an authored RKPPL program")
    layout = assign_layout(plan)
    observed = union(src.observed, plan.conditioned, (r.response for r in plan.responses))
    # A factor on a computed value changes the joint law, even when every
    # individual declaration can be sampled.
    any(p -> p.name ∉ observed, plan.factors) &&
        _sfail("the prior has a density factor on a computed value; supply a normalized joint generation law")
    fitted, order = _draw_declarations(src.model.args, observed;
        factors = Set(p.name for p in plan.factors))
    # The columns of each plate that its cell gives a draw: its definitions
    # and its unobserved sampled columns.
    keep = n -> n ∉ observed
    fitted_plates = Dict{Symbol,Any}()
    for st in unique(objectid, [st for st in Base.values(fitted) if st isa Expr && _plate_loop(st) !== nothing])
        kept = _draw_fitted_plate(st, keep)
        kept === nothing && continue
        for n in _draw_plate_columns(_plate_loop(kept); strict = false)
            fitted[n] === st && (fitted_plates[n] = kept)
        end
    end
    sites = Set(e.name for e in layout.entries)
    names = _collect_binders!(union(keys(fitted), src.inputs, sites), src.model)
    outputs = [n for n in order if n in sites]
    for n in sites
        haskey(fitted, n) || _sfail("prior site `$n` needs an explicit sampling declaration with a generation law")
    end
    rng = gensym(:rng)
    data = gensym(:inputs)
    inputs = Symbol[]
    cells = Pair{Symbol,Any}[]
    plates = Dict{Symbol,Expr}()
    function valueof(n, inputs, fitted_column)
        if haskey(plates, n)
            plates[n]
        elseif n in observed || !haskey(fitted, n)
            push!(inputs, n)
            Expr(:call, GlobalRef(Base, :getproperty), data, QuoteNode(n))
        elseif haskey(fitted_plates, n)
            fitted_column(n)
        else
            st = fitted[n]
            st isa _DrawConflict && _draw_second_law(n)
            _plate_loop(st) === nothing ||
                _sfail("generation reads `$n`, which its `@plate` does not define")
            _draw_rhs(st, n, src.mod, names, rng)
        end
    end
    # Find the plate columns the draw reads. Each one stands for what its own
    # cell reads; one cell per plate then computes all of them.
    probe = _draw_lines(outputs, union(names, keys(plates))) do n
        valueof(n, Symbol[], n -> begin
            cell = _draw_plate_cell(fitted_plates[n], [n], src.mod, names, rng, Pair{Symbol,Any}[])
            Expr(:call, GlobalRef(@__MODULE__, :_draw_records),
                Expr(:tuple, cell.captures...), cell.indices)
        end)
    end
    needed = Set{Symbol}(first(line.args) for line in probe)
    for plate in unique(objectid, collect(Base.values(fitted_plates)))
        columns = filter(n -> n in needed && fitted_plates[n] === plate,
            _draw_plate_columns(_plate_loop(plate)))
        isempty(columns) && continue
        cell = _draw_plate_cell(plate, columns, src.mod, names, rng, cells)
        _draw_plate_records!(plates, cell, columns, cells)
    end
    lines = _draw_lines(outputs, union(names, keys(plates))) do n
        valueof(n, inputs, n -> error("internal: plate column `$n` has no cell"))
    end
    result = Expr(:tuple, Expr(:parameters, (Expr(:kw, n, n) for n in outputs)...))
    values = NamedTuple{Tuple(inputs)}(Tuple(_draw_input(plan, n) for n in inputs))
    bundle = data
    if !isempty(cells)
        bundle = gensym(:bindings)
        values = (; data=values, cells=Tuple(
            ReactiveKernels._ArrayFunction(ReactiveKernels.compile(last(cell))) for cell in cells))
        pushfirst!(lines,
            Expr(:(=), data, Expr(:., bundle, QuoteNode(:data))),
            (Expr(:(=), first(cell), Expr(:ref, Expr(:., bundle, QuoteNode(:cells)), k))
             for (k, cell) in enumerate(cells))...)
    end
    expr = Expr(:->, Expr(:tuple, rng, bundle), Expr(:block, lines..., result))
    compiled = ReactiveKernels.compile(expr)
    program = isempty(cells) ? compiled : ReactiveKernels._ArrayFunction(compiled)
    return _NativeDrawQuery{typeof(program),typeof(values),typeof(layout)}(program, values, layout)
end

"""
    prepare_prior(bound)

Prepare native joint prior generation from a bound authored model. Calling
`q(rng)` returns one constrained parameter NamedTuple. `q(rng, count)` returns
a vector of independent joint realizations. Both use a private copy of the
explicit stream. Pass a draw to `unconstrain(target_layout, draw)` for replay
on a compatible design. Each stochastic dependency is evaluated once.
"""
prepare_prior(plan::StructuralPlan) = Base.invokelatest(_prepare_prior, plan)
prepare_prior(bound::RKPPLBoundModel) = prepare_prior(bind_data(bound))

function _prior_draw(q, rng)
    flat = q.program(rng, q.inputs)
    return _scoped_draw_values(q.layout, collect(pairs(flat)))
end
(q::_NativeDrawQuery)(rng) = Base.invokelatest(_prior_draw, q, copy(rng))
function (q::_NativeDrawQuery)(rng, count::Integer)
    count >= 0 || throw(ArgumentError("draw count must be nonnegative"))
    stream = copy(rng)
    return Base.invokelatest(map, _ -> _prior_draw(q, stream), 1:count)
end
function ReactiveKernels.code_expr(q::_NativeDrawQuery)
    f = q.program
    return ReactiveKernels._program_expression(f isa ReactiveKernels._ArrayFunction ? f.native : f)
end
