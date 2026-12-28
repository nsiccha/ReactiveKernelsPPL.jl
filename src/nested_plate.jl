# A repeated submodel has an outer substitution for its arguments and values.
# Give each inner loop its own binders first, so a subject index can shadow a
# model argument (including the argument used to compute the loop's domain).
function _scope_cell_plate(st, taken, scoped)
    loop = _plate_loop(st)
    loop === nothing && return st
    index, domain = loop.args[1].args
    names = Set{Symbol}([index])
    for cell in loop.args[2].args
        Meta.isexpr(cell, :(=), 2) && cell.args[1] isa Symbol && push!(names, cell.args[1])
    end
    rename = Dict(name => _cell_scan_fresh!(taken, name) for name in sort!(collect(names)))
    union!(scoped, values(rename))
    return Expr(:macrocall, st.args[1:2]..., Expr(:for,
        Expr(:(=), rename[index::Symbol], domain), _hsubst(loop.args[2], rename)))
end

# Preserve the inner iterator when a plate cell builds an indexed column.
# Each such column holds the results of a native RK plate for that outer
# index. A dotted observation consumes the resulting columns at both levels.
# A definition that an inner cell reads through its inverse link is split
# first (`_split_linked_definitions`), and the program is expanded again.
function _expand_nested_plates(ast, data, mod::Module; array_entries = Set{Symbol}())
    definitions = _symbol_dict(Any, (st.args[1] => st.args[2] for st in ast.args
        if Meta.isexpr(st, :(=), 2) && st.args[1] isa Symbol))
    model = (; links = _LinkDefinitions(definitions, _plate_link_definitions(ast.args, mod)),
        linked_defs = Set{Symbol}(),
        arrays = _array_entry_values!(copy(array_entries), definitions))
    nested = Set{Symbol}()
    observation_names = Dict{Symbol,Symbol}()
    taken = nothing
    statements = Any[]
    observed = Dict{Symbol,Any}()
    for st in ast.args
        loop = _plate_loop(st)
        if loop !== nothing && Meta.isexpr(loop.args[1], :(=), 2) &&
                any(c -> _plate_loop(c) !== nothing ||
                    _entry_observation(c, loop.args[1].args[1], data), loop.args[2].args)
            outer = loop.args[1].args[1]
            _claim_observed_entries!(observed, loop.args[2].args, outer, data)
            if any(c -> _entry_observation(c, outer, data), loop.args[2].args)
                isnothing(taken) && (taken = union(data, _expr_names(ast)))
                loop = Expr(:for, loop.args[1], Expr(:block, (_entry_observation(c, outer, data) ?
                    _entry_observation_plate(c, taken) : c for c in loop.args[2].args)...))
            end
        end
        if loop === nothing || !any(c -> _plate_loop(c) !== nothing, loop.args[2].args)
            push!(statements, st)
            continue
        end
        isnothing(taken) && (taken = union(data, _expr_names(ast)))
        outer = loop.args[1].args[1]
        cells = Any[]
        for cell in loop.args[2].args
            inner = _plate_loop(cell)
            if inner === nothing
                push!(cells, cell)
            else
                _expand_nested_cells!(cells, nested, observation_names, inner, outer, data, taken,
                    mod, model)
            end
        end
        push!(statements, Expr(:macrocall, st.args[1:2]...,
            Expr(:for, loop.args[1], Expr(:block, cells...))))
    end
    if !isempty(model.linked_defs)
        split = _split_linked_definitions(ast, model.linked_defs, mod, data)
        split == ast || return _expand_nested_plates(split, data, mod; array_entries)
    end
    return Expr(:block, statements...), nested, observation_names
end

# One entry of the loop index's observed array, `y[i][k] ~ D(…)` or
# `y[i][k] .~ D.(…)` in a `@plate for i in …` cell (`y` bound data, `k` one
# index), observes that entry, as the Julia loop body does. It is the same
# statement as the one-iteration loop `for t in k:k; y[i][t] ~ D(…); end`
# and lowers as that inner plate (`_expand_nested_cells!`): the response
# keeps its name and each cell's other entries stay unread. Anything else
# (a latent entry, a range of entries) is refused by `_desugar_cell_sample`.
function _entry_observation(st, outer, data)
    outer isa Symbol && st isa Expr && (_is_sample(st) || _is_broadcast_sample(st)) ||
        return false
    lhs = st.args[2]
    Meta.isexpr(lhs, :ref, 2) && Meta.isexpr(lhs.args[1], :ref, 2) || return false
    group = lhs.args[1]
    return group.args[1] isa Symbol && group.args[2] === outer &&
        _symbol_in(group.args[1], data) && _entry_index(lhs.args[2], group) !== nothing
end

function _entry_observation_plate(st, taken)
    st = _entry_shared_law(st)
    lhs = st.args[2]
    group = lhs.args[1]
    index = _entry_index(lhs.args[2], group)
    entry = _cell_scan_fresh!(taken, Symbol(:_rkppl_entry_, group.args[1]))
    return Expr(:macrocall, Symbol("@plate"), LineNumberNode(0, :rkppl_entry),
        Expr(:for, Expr(:(=), entry, Expr(:call, :(:), index, index)),
            Expr(:block, Expr(:call, st.args[1], Expr(:ref, group, entry), st.args[3]))))
end

# Each response is observed by one statement (single assignment, as at
# model level): a cell's entry observation or inner plate selects a column
# of its own, all reported as the response's `:pointwise` entry, so a second
# statement on the same data would observe it twice. Names both statements.
function _claim_observed_entries!(observed, cells, outer, data)
    claim!(name::Symbol, at) = if haskey(observed, name)
        _sfail("single assignment: `$name` is observed by " *
            "`$(string(observed[name]))` and again by `$(string(at))`; observe " *
            "its entries in one statement, an inner loop `@plate for t in ks; " *
            "$name[$outer][t] ~ D(…); end` whose law reads each entry's " *
            "arguments by `t`")
    else
        observed[name] = at
    end
    response(lhs) = Meta.isexpr(lhs, :ref, 2) && lhs.args[1] isa Symbol &&
        lhs.args[2] === outer && _symbol_in(lhs.args[1], data) ? lhs.args[1] : nothing
    sample(c) = c isa Expr && (_is_sample(c) || _is_broadcast_sample(c))
    for c in cells
        inner = _plate_loop(c)
        if inner !== nothing
            for s in inner.args[2].args
                sample(s) && Meta.isexpr(s.args[2], :ref, 2) || continue
                name = response(s.args[2].args[1])
                name === nothing || claim!(name, s)
            end
        elseif sample(c)
            lhs = c.args[2]
            name = response(Meta.isexpr(lhs, :ref, 2) && Meta.isexpr(lhs.args[1], :ref) ?
                lhs.args[1] : lhs)
            name === nothing || claim!(name, c)
        end
    end
    return observed
end

# `y[e][j] .~ D(args…)` with an undotted constructor scores the values of
# entry `j` under the one law `D(args…)`, shared by all of them (decision
# `07s60xs`), so `args` must be numbers. The nested broadcast evaluates
# each entry's law from that entry's arguments; with those checked numbers
# (`_one_distribution_argument`, named after the authored statement) the
# per-entry law is `D.(args…)`, the same law. Checking the selected column
# instead would read every entry's arguments as one value.
function _entry_shared_law(st)
    _is_broadcast_sample(st) && !_external_rhs(st.args[3]) || return st
    parts = _constructor_parts(st.args[3])
    (parts === nothing || parts.dotted) && return st
    checked = _check_cell_distributions(st)
    return Expr(:call, :.~, checked.args[2], _dotted_spelling(checked.args[3]))
end

# One index of the cell's array `group`: a number or an expression naming
# one (`k`, `k[i]`, `end - 1`), with `begin` and `end` indexing `group` as
# Julia does. A colon, range, vector or tuple names several entries and
# returns `nothing`; those are an inner plate over them.
function _entry_index(k, group)
    k isa Bool && return nothing
    k isa Integer && return k
    k === :(:) && return nothing
    k isa Symbol && return _entry_bounds(k, group)
    k isa Expr || return nothing
    (k.head in (:vect, :tuple, :vcat, :hcat, :ncat, :comprehension, :generator, :...) ||
        Meta.isexpr(k, :call) && _symbol_in(k.args[1], (:(:), :.., :UnitRange, :range))) &&
        return nothing
    return _entry_bounds(k, group)
end

# `begin`/`end` outside a nested `[]` index the cell's array.
_entry_bounds(ex, group) =
    ex === :end ? Expr(:call, GlobalRef(Base, :lastindex), group) :
    ex === :begin ? Expr(:call, GlobalRef(Base, :firstindex), group) :
    ex isa Expr && !Meta.isexpr(ex, :ref) ?
        Expr(ex.head, (_entry_bounds(a, group) for a in ex.args)...) : ex

function _expand_nested_cells!(cells, nested, observation_names, loop, outer, data, taken,
        mod::Module, model)
    index, domain = loop.args[1].args
    locals = Pair{Symbol,Any}[]
    outer_locals = Set{Symbol}(c.args[1] for c in cells
        if Meta.isexpr(c, :(=), 2) && c.args[1] isa Symbol)
    outputs = Set{Symbol}()
    function column(rhs)
        needed = _needed_cell_locals(locals, rhs)
        body = Expr(:block, LineNumberNode(0, :rkppl_plate),
            (Expr(:(=), n, v) for (n, v) in needed)..., rhs)
        return Expr(:do, Expr(:call, GlobalRef(ReactiveKernels, :plate), domain), Expr(:->, Expr(:tuple, index), body))
    end
    for st in loop.args[2].args
        st isa LineNumberNode && continue
        if Meta.isexpr(st, :(=), 2)
            lhs, rhs = st.args
            if lhs isa Symbol
                push!(locals, lhs => rhs)
            elseif Meta.isexpr(lhs, :ref, 2) && lhs.args[2] === index &&
                    Meta.isexpr(lhs.args[1], :ref, 2) && lhs.args[1].args[2] === outer
                push!(cells, Expr(:(=), lhs.args[1], column(rhs)))
                push!(outputs, lhs.args[1].args[1])
            else
                _sfail("nested plate output must designate both iterations, got $(repr(lhs))")
            end
        elseif _is_sample(st) || _is_broadcast_sample(st)
            st = _entry_shared_law(st)
            lhs, law = st.args[2:3]
            (Meta.isexpr(lhs, :ref, 2) && lhs.args[2] === index &&
                Meta.isexpr(lhs.args[1], :ref, 2) && lhs.args[1].args[2] === outer &&
                _symbol_in(lhs.args[1].args[1], data)) || _sfail(
                    "nested plate draw $(repr(lhs)) has no packed parameter layout")
            group = lhs.args[1]
            # The whole subject axis can retain its existing response column.
            # Any other iterator selects the response in precisely the same
            # order as its argument columns, including repetitions and an
            # empty domain. Observing the original group here would broadcast
            # a singleton selected law onto subjects the author never read.
            if domain != Expr(:call, :eachindex, group) &&
                    domain != Expr(:call, :axes, group, 1)
                selected = _cell_scan_fresh!(taken, Symbol(group.args[1], :_selected))
                observation_names[selected] = group.args[1]
                group = Expr(:ref, selected, outer)
                push!(cells, Expr(:(=), group, column(lhs)))
            end
            response = group.args[1]
            arg(value) = begin
                value isa Union{Number,QuoteNode,_SourceRef} && return value
                if Meta.isexpr(value, :ref, 2) && value.args[2] === index &&
                        Meta.isexpr(value.args[1], :ref, 2) && value.args[1].args[2] === outer &&
                        value.args[1].args[1] in outputs
                    return value.args[1]
                end
                name = _cell_scan_fresh!(taken, Symbol(response, :_argument))
                ref = Expr(:ref, name, outer)
                push!(cells, Expr(:(=), ref, column(value)))
                return ref
            end
            # A location read through an inverse link by a name or an index
            # (`p[g[i][j]]`, `p[i]`) is the link over the column of its
            # argument, as the link written in the law is.
            function location(value, head, position, _)
                if position isa Int && position == _symbol_get(_LINK_SLOTS, head, 0)
                    linked = _cell_preserve_link(value, _link_names(head),
                        _is_broadcast_sample(st), locals,
                        union(outer_locals, first.(locals)), index, Set{Symbol}(), mod, arg;
                        force_dotted = true, column = true, model)
                    linked === nothing || return linked
                    linked = _enclosing_cell_link!(cells, value, _link_names(head),
                        _is_broadcast_sample(st), locals, index, taken, mod, model)
                    linked === nothing || return Expr(:., linked.head,
                        Expr(:tuple, arg(linked.arg)))
                end
                return arg(value)
            end
            lifted = if _external_rhs(law) && (_is_dotted_call(law) || Meta.isexpr(law, :call))
                args = _is_dotted_call(law) ? law.args[2].args : law.args[2:end]
                Expr(:., first(law.args), Expr(:tuple, map(arg, args)...))
            else
                _map_rhs_arguments(location, law)
            end
            if _is_broadcast_sample(st)
                push!(nested, response)
            elseif Meta.isexpr(lifted, :call)
                # One law per inner index: the constructor is broadcast over
                # the columns, and so is a link written in it
                # (`Bernoulli(logistic(eta[g[i][j]]))`).
                lifted = Expr(:., lifted.args[1], Expr(:tuple,
                    (Meta.isexpr(a, :call, 2) && _symbol_haskey(_BERNOULLI_LINKS, a.args[1]) ?
                        Expr(:., a.args[1], Expr(:tuple, a.args[2])) : a
                    for a in lifted.args[2:end])...))
            end
            push!(cells, Expr(:call, :.~, group, lifted))
        else
            _sfail("unsupported nested plate statement $(repr(st))")
        end
    end
end

# The inverse link of a location that an inner cell reads through a name of the
# enclosing cell: `q = p[groups[i]]` read as `q[j]`, or `q = logistic(eta[i])`
# read as `q`. The enclosing cell gives the link's argument a name as well
# (`logit_q = eta[groups[i]]`), so it is gathered once for all inner cells, and
# the inner cell reads that name as it read `q`. `cells` holds the enclosing
# cell's statements so far.
function _enclosing_cell_link!(cells, value, link_names, broadcast::Bool, locals, index,
        taken, mod::Module, model)
    outer = Pair{Symbol,Any}[c.args[1] => c.args[2] for c in cells
        if Meta.isexpr(c, :(=), 2) && c.args[1] isa Symbol]
    # The names in sight where the enclosing cell defines a value. A name of a
    # cell is a value of it, not the module's function of that name.
    outer_names = Set{Symbol}(first.(outer))
    _, read, aliased = _cell_alias_link(value, locals, mod,
        union(outer_names, first.(locals)))
    name = _indexed_base(read)
    # The inner loop's own names shadow the enclosing cell's.
    name isa Symbol && name in outer_names && allunique(first.(outer)) &&
        name !== index && !any(l -> first(l) === name, locals) &&
        (!aliased || allunique(first.(locals))) || return nothing
    link, definition, _ = _cell_alias_link(name, outer, mod, outer_names)
    # The link's name and argument as two values, not as one `(; head, arg)`:
    # Julia forgets the field types where the branches join, and a lookup of a
    # name of unknown type is invalidated by a package's `==` with a Symbol.
    head, linked = if link === nothing
        # The entries this inner cell reads in the model value, `p[groups[i]][j]`.
        entries = _cell_entry_link(_reindexed(read, definition), link_names, broadcast,
            outer_names, mod, model)
        entries === nothing && return nothing
        entries.head, _reindexed(definition, _indexed_base(entries.arg))
    else
        # An undotted link is one number, unless it is the `exp` of a matrix.
        haskey(link_names, link.head) && (link.dotted || read === name &&
            !(broadcast && link.head === :exp)) || return nothing
        link.head, link.arg
    end
    k = findfirst(c -> last(c) == linked, outer)
    argument = if k === nothing
        fresh = _cell_scan_fresh!(taken, Symbol(_LINK_ARGUMENT_PREFIXES[head], :_, name))
        push!(cells, Expr(:(=), fresh, linked))
        fresh
    else
        first(outer[k])
    end
    return (; head, arg = _reindexed(read, argument))
end
