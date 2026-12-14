# Native forward sampling runs at a query boundary. Its program retains ordinary
# Julia broadcasts and calls the same author bindings that the density resolved.
# ── Roles by activity analysis ──────────────────────────────────────────
# Which unobserved sampled sites the sampler fits follows from the program, as
# in StanBlocks, never from an annotation. An observation is a sampled site the
# caller conditioned on. A likelihood term is an observation's law, a density
# factor, or a statement this analysis does not read. A site whose value
# reaches a likelihood term is a parameter. A site that reaches none is a
# generated quantity: it has no coordinate and no density, and a query draws
# it from the values it reads. A definition that reads a generated quantity is
# generated with it. With no likelihood term nothing is sampled.
#
# The analysis runs once per lowering, on the expanded authored program and
# before any other lowering step, in time linear in the program: one traversal
# lists what each statement writes and reads, one reachability from the
# likelihood terms marks the fitted statements, and one closure from the
# unreached sites marks the generated ones. The fitted program is the authored
# one without its generated statements, so the density and its gradient
# compute nothing of them.

# One top-level statement or one statement of a `@plate` cell.
struct _ActivityStatement
    raw::Any               # the statement, compared by identity
    kind::Symbol           # :sample, :term or :define
    outputs::Vector{Any}   # model names (Symbol) or cell locals ((plate, Symbol))
    reads::Vector{Any}     # the same keys, with the enclosing plates' domains
end

# A cell's loop variable and bare names belong to its plate. The arrays it
# writes by index are the model's.
struct _ActivityScope
    id::Int
    locals::Set{Symbol}
    domain::Vector{Any}
    parent::Union{Nothing,_ActivityScope}
end

_activity_key(::Nothing, name::Symbol) = name
function _activity_key(scope::_ActivityScope, name::Symbol)
    while scope !== nothing
        name in scope.locals && return (scope.id, name)
        scope = scope.parent
    end
    return name
end

function _activity_cell_locals(index::Symbol, cell::Expr)
    locals = Set{Symbol}((index,))
    for st in cell.args
        st isa Expr && !_is_block_macro(st) || continue
        st = _unwrap_trivia(st)
        st isa Expr || continue
        if _is_sample(st) || _is_broadcast_sample(st)
            st.args[2] isa Symbol && push!(locals, st.args[2])
        elseif Meta.isexpr(st, :(=), 2)
            lhs = st.args[1]
            Meta.isexpr(lhs, :(::), 2) && (lhs = lhs.args[1])
            lhs isa Symbol && push!(locals, lhs)
            Meta.isexpr(lhs, :tuple) && union!(locals, (a for a in lhs.args if a isa Symbol))
        end
    end
    return locals
end

# An unnormalized restriction's mass is a density factor on whatever its law
# and bounds read. Over the model's inputs alone that mass is a constant.
function _moving_restriction(rhs, written, key)
    restricted(e) = e isa Expr && (((Meta.isexpr(e, :call) || _is_dotted_call(e)) &&
        first(e.args) === :restricted) || any(restricted, e.args))
    restricted(rhs) || return false
    return any(r -> key(r) in written, _statement_value_reads!(Set{Symbol}(), rhs))
end

function _activity_statements!(out, st, scope, ctx)
    loop = _plate_loop(st)
    if loop !== nothing
        index, domain = loop.args[1].args
        reads = scope === nothing ? Any[] : copy(scope.domain)
        for r in _statement_value_reads!(Set{Symbol}(), domain)
            push!(reads, _activity_key(scope, r))
        end
        id = (ctx.plates[] += 1)
        inner = _ActivityScope(id, _activity_cell_locals(index, loop.args[2]), reads, scope)
        foreach(s -> _activity_statements!(out, s, inner, ctx), loop.args[2].args)
        return out
    end
    st isa Expr || return out
    body = _is_block_macro(st) ? st : _unwrap_trivia(st)
    key = n -> _activity_key(scope, n)
    domain = scope === nothing ? () : scope.domain
    if body isa Expr && (_is_sample(body) || _is_broadcast_sample(body))
        lhs = body.args[2]
        names = _sampled_lhs_names!(Set{Symbol}(), lhs)
        if !isempty(names)
            outputs = Any[key(n) for n in names]
            reads = Any[key(r) for r in _statement_value_reads!(Set{Symbol}(), body)]
            # A law on an observation, on a value another statement already
            # gives, or on an input is a term of the density, and so is a
            # restriction whose mass moves. A term reads the value it scores.
            term = any(k -> k in ctx.observed || k in ctx.inputs || k in ctx.written, outputs) ||
                _moving_restriction(body.args[3], ctx.written, key)
            term || filter!(r -> !(r in outputs), reads)
            append!(reads, domain)
            union!(ctx.written, outputs)
            push!(out, _ActivityStatement(st, term ? :term : :sample, outputs, reads))
            return out
        end
    elseif Meta.isexpr(body, :(=), 2)
        lhs = body.args[1]
        Meta.isexpr(lhs, :(::), 2) && (lhs = lhs.args[1])
        names = _collect_lhs_binders!(Set{Symbol}(), lhs)
        if !isempty(names)
            outputs = Any[key(n) for n in names]
            reads = Any[key(r) for r in _statement_value_reads!(Set{Symbol}(), body.args[2])]
            # An indexed write reads its index expressions.
            for r in _statement_value_reads!(Set{Symbol}(), lhs)
                k = key(r)
                k in outputs || push!(reads, k)
            end
            append!(reads, domain)
            union!(ctx.written, outputs)
            push!(out, _ActivityStatement(st, :define, outputs, reads))
            return out
        end
    end
    # A statement this analysis does not read (a recurrence, a marginalized
    # latent, another macro) keeps everything it writes and reads.
    outputs = Any[key(n) for n in _collect_binders!(Set{Symbol}(), body)]
    reads = Any[key(r) for r in _statement_value_reads!(Set{Symbol}(), body)]
    append!(reads, outputs)
    append!(reads, domain)
    union!(ctx.written, outputs)
    push!(out, _ActivityStatement(st, :term, outputs, reads))
    return out
end

# The statements of `ast` and, for each, whether it is generated. `inputs` are
# the names the caller supplies and `observed` those it conditions on.
function _activity_roles(ast::Expr, inputs, observed)
    ctx = (; inputs, observed, written = Set{Any}(), plates = Ref(0))
    statements = _ActivityStatement[]
    foreach(st -> _activity_statements!(statements, st, nothing, ctx), ast.args)
    writers = Dict{Any,Vector{Int}}()
    readers = Dict{Any,Vector{Int}}()
    for (k, s) in enumerate(statements)
        foreach(o -> push!(get!(() -> Int[], writers, o), k), s.outputs)
        foreach(r -> push!(get!(() -> Int[], readers, r), k), s.reads)
    end
    # Every statement a likelihood term reads, through any chain of values.
    fitted = falses(length(statements))
    queue = Int[k for (k, s) in enumerate(statements) if s.kind === :term]
    while !isempty(queue)
        k = pop!(queue)
        fitted[k] && continue
        fitted[k] = true
        for r in statements[k].reads, w in get(writers, r, ())
            fitted[w] || push!(queue, w)
        end
    end
    # The unreached sites are drawn. A definition that reads a draw, or that
    # writes a name a generated statement writes, is generated with it.
    generated = falses(length(statements))
    queue = Int[k for (k, s) in enumerate(statements) if s.kind === :sample && !fitted[k]]
    while !isempty(queue)
        k = pop!(queue)
        generated[k] && continue
        generated[k] = true
        for o in statements[k].outputs, users in (get(readers, o, ()), get(writers, o, ())), j in users
            fitted[j] || generated[j] || statements[j].kind !== :define || push!(queue, j)
        end
    end
    return statements, generated
end

# The program without the statements in `removed`. A plate whose cell keeps
# no statement is removed with them.
function _without_statements(st, removed::Base.IdSet)
    st in removed && return nothing
    loop = _plate_loop(st)
    loop === nothing && return st
    body = Any[]
    changed = false
    for s in loop.args[2].args
        kept = _without_statements(s, removed)
        kept === nothing ? (changed = true) : push!(body, kept)
        kept === s || (changed = true)
    end
    changed || return st
    all(s -> s isa LineNumberNode, body) && return nothing
    return Expr(:macrocall, st.args[1], st.args[2],
        Expr(:for, loop.args[1], Expr(:block, body...)))
end

# The authored program a draw reads, as lowering expanded it, and the program
# the sampler fits: the authored one without its generated quantities.
# `omitted` are the responses a model call leaves without a value. Such a
# response is no observation. One that is generated is neither an input nor
# an observation afterwards, and is removed from both sets.
function _draw_source(ast, mod, inputs, observed, scopes; omitted = Set{Symbol}())
    statements, generated = _activity_roles(ast, setdiff(inputs, omitted), setdiff(observed, omitted))
    removed = Base.IdSet{Any}()
    names = Symbol[]
    sites = Symbol[]
    for (k, s) in enumerate(statements)
        generated[k] || continue
        push!(removed, s.raw)
        for out in s.outputs
            out isa Symbol || continue
            out in names || push!(names, out)
            s.kind === :sample && !(out in sites) && push!(sites, out)
        end
    end
    fitted = ast
    fitted_scopes = scopes
    if !isempty(removed)
        fitted = Expr(:block)
        for st in ast.args
            kept = _without_statements(st, removed)
            kept === nothing || push!(fitted.args, kept)
        end
        fitted_scopes = filter(s -> s.binding ∉ names, scopes)
        setdiff!(inputs, intersect(omitted, sites))
        setdiff!(observed, intersect(omitted, sites))
    end
    source = _DrawSource(ast, mod, copy(inputs), copy(observed), scopes, names, sites)
    return fitted, source, fitted_scopes
end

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

struct _NativeDrawQuery{Role,F,D,L}
    program::F
    inputs::D
    layout::L
    paths::Dict{Symbol,Tuple{Vararg{Symbol}}}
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

# A native draw of the authored program. `:prior` draws every unobserved
# sampled site jointly: the sampler's parameters and the sampled generated
# quantities. `:generated` draws the generated quantities that activity
# analysis found (`_draw_source`) at a supplied parameter draw.
function _prepare_draw(plan::StructuralPlan, ::Val{R}) where {R}
    isbound(plan) || _sfail("bind the model inputs before preparing a draw")
    src = plan.draw_source
    src === nothing && _sfail("native generation needs the sampling declarations of an authored RKPPL program")
    layout = assign_layout(plan)
    prior = R === :prior
    observed = union(src.observed, plan.conditioned, (r.response for r in plan.responses))
    # A factor on a computed value changes the joint law, even when every
    # individual declaration can be sampled.
    prior && any(p -> p.name ∉ observed, plan.factors) &&
        _sfail("the prior has a density factor on a computed value; supply a normalized joint generation law")
    fitted, order = _draw_declarations(src.model.args, observed;
        factors = Set(p.name for p in plan.factors))
    parameters = Set(e.name for e in layout.entries)
    drawn = Set(src.generated_sites)
    # The sampled columns each plate's cell draws: in a prior draw every
    # unobserved one, at a parameter draw the generated ones. The others are
    # read from the parameters.
    keep = prior ? (n -> n ∉ observed) : (n -> n in drawn)
    fitted_plates = Dict{Symbol,Any}()
    for st in unique(objectid, [st for st in Base.values(fitted) if st isa Expr && _plate_loop(st) !== nothing])
        kept = _draw_fitted_plate(st, keep)
        kept === nothing && continue
        for n in _draw_plate_columns(_plate_loop(kept); strict = false)
            fitted[n] === st && (fitted_plates[n] = kept)
        end
    end
    sites = union(parameters, drawn)
    names = _collect_binders!(union(keys(fitted), src.inputs, sites), src.model)
    # A submodel's private locals are reached through the binding of its
    # call; a repeated submodel returning a local directly can use the same
    # identifier for its return and for that local.
    paths = _scope_name_paths(src.scopes)
    roots = Set(s.binding for s in src.scopes if length(s.path) == 1)
    outputs = prior ? [n for n in order if n in sites] :
        [n for n in src.generated if !haskey(paths, n) || n in roots]
    for n in (prior ? sites : drawn)
        haskey(fitted, n) || _sfail("prior site `$n` needs an explicit sampling declaration with a generation law")
    end
    rng = gensym(:rng)
    data = gensym(:inputs)
    params = gensym(:parameters)
    inputs = Symbol[]
    cells = Pair{Symbol,Any}[]
    plates = Dict{Symbol,Expr}()
    function valueof(n, inputs, fitted_column)
        if haskey(plates, n)
            plates[n]
        elseif !prior && n in parameters
            Expr(:call, GlobalRef(Base, :getproperty), params, QuoteNode(n))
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
    arguments = prior ? Expr(:tuple, rng, bundle) : Expr(:tuple, rng, bundle, params)
    expr = Expr(:->, arguments, Expr(:block, lines..., result))
    compiled = ReactiveKernels.compile(expr)
    program = isempty(cells) ? compiled : ReactiveKernels._ArrayFunction(compiled)
    merge!(paths, layout.name_paths)
    return _NativeDrawQuery{R,typeof(program),typeof(values),typeof(layout)}(
        program, values, layout, paths)
end

"""
    prepare_prior(bound)

Prepare native joint prior generation from a bound authored model. Calling
`q(rng)` returns one constrained NamedTuple of every unobserved sampled site:
the sampler's parameters and the sampled generated quantities. `q(rng, count)`
returns a vector of independent joint realizations. Both use a private copy of
the explicit stream. Pass a draw to `unconstrain(target_layout, draw)` for
replay on a compatible design. Each stochastic dependency is evaluated once.
"""
prepare_prior(plan::StructuralPlan) = Base.invokelatest(_prepare_draw, plan, Val(:prior))
prepare_prior(bound::RKPPLBoundModel) = prepare_prior(bind_data(bound))

"""
    prepare_generated(bound)

Prepare the model's generated quantities as a native query. A generated
quantity is an unobserved sampled site whose value reaches no observation and
no density factor, or a definition that reads such a site. The model's
activity analysis finds them when it lowers: no annotation marks them. They
add no sampler coordinate and no density, and the density and its gradient
compute nothing of them.

Call `q(u, rng)` with packed sampler coordinates, or `q(draw, rng)` with
their constrained NamedTuple. It returns every generated quantity under its
authored name, drawn in dependency order and once per `@plate` cell, using a
copy of the RNG. A model with nothing observed has no coordinates: call
`q(Float64[], rng)`, or use [`prepare_prior`](@ref).
"""
prepare_generated(plan::StructuralPlan) = Base.invokelatest(_prepare_draw, plan, Val(:generated))
prepare_generated(bound::RKPPLBoundModel) = prepare_generated(bind_data(bound))

_draw_values(q, flat) = isempty(q.paths) ? flat :
    _scope_namedtuple(Any[(get(q.paths, name, (name,)), value) for (name, value) in pairs(flat)])

_prior_draw(q, rng) = _draw_values(q, q.program(rng, q.inputs))
(q::_NativeDrawQuery{:prior})(rng) = Base.invokelatest(_prior_draw, q, copy(rng))
function (q::_NativeDrawQuery{:prior})(rng, count::Integer)
    count >= 0 || throw(ArgumentError("draw count must be nonnegative"))
    stream = copy(rng)
    return Base.invokelatest(map, _ -> _prior_draw(q, stream), 1:count)
end
(q::_NativeDrawQuery{:generated})(u::AbstractVector, rng) = q(constrain(q.layout, u), rng)
(q::_NativeDrawQuery{:generated})(draw::NamedTuple, rng) = _draw_values(q,
    Base.invokelatest(q.program, copy(rng), q.inputs, _flat_draw_values(q.layout, draw)))

function ReactiveKernels.code_expr(q::_NativeDrawQuery)
    f = q.program
    return ReactiveKernels._program_expression(f isa ReactiveKernels._ArrayFunction ? f.native : f)
end
