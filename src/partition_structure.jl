# The model structure the partition samplers (`partition_smc`,
# `partition_gibbs`, ReactiveKernelsPPLSMCExt) read, and their docstrings.
# Included after surface.jl and generation.jl, whose model types and
# authored-program readers it uses; the law itself is partitions.jl's.

# ── The structure the particle samplers read ───────────────────────────────
#
# The samplers read the model's sampling declarations (the authored program a
# binding records for native generation): the partition `z ~
# ChineseRestaurantProcess(alpha, n)`, the per-cluster arrays sized by
# `nclusters(z)` (`mu[1:nclusters(z)] .~ Normal(0, s0)`, directly or through a
# definition `K = nclusters(z)`), the observations (each observed with `.~`,
# one entry per partition label) and every other sampled parameter, which is
# shared by all clusters. No other parameter may read the partition or a
# cluster array, which have no value until a particle holds a partition. What
# an observation's law reads of them is `_PartitionRead`'s.

struct _ClusterArray
    name::Symbol
    head::Symbol           # the law's constructor name (`:Normal`, `:Dirichlet`)
    args::Vector{Any}      # its positional arguments, as authored
    orientation::Symbol    # :vector, :rows, or :cols
end

struct _PartitionObservation
    name::Symbol
    head::Symbol                       # the law's constructor name
    constructor::Any                   # the law's constructor, as authored
    args::Vector{Any}                  # the law's arguments, as authored
    cell_index::Union{Nothing,Symbol}  # `@plate` index, or `nothing` for top-level `.~`
end

struct _PartitionStructure
    partition::Symbol
    concentration::Any
    count::Any
    clusters::Vector{_ClusterArray}
    observations::Vector{_PartitionObservation}
    shared::Vector{Symbol}
    definitions::Dict{Symbol,Any}
    dependent::Set{Symbol}     # the partition, the cluster arrays and the definitions reading them
    from_clusters::Set{Symbol} # the definitions that read a cluster array
    mod::Module
end

_law_head(rhs) = Meta.isexpr(rhs, :call) ? rhs.args[1] :
    _is_dotted_call(rhs) ? rhs.args[1] : nothing
_head_name(head::GlobalRef) = head.name
_head_name(head::Symbol) = head
_head_name(head) = :other
_law_args(rhs) = Meta.isexpr(rhs, :call) ? Any[rhs.args[2:end]...] :
    _is_dotted_call(rhs) ? Any[rhs.args[2].args...] : Any[]
_is_partition_law(rhs, mod::Module, names = ()) =
    (h = _law_head(rhs)) !== nothing && _holds_partition(_head_value(h, mod, names))

_is_one_to_partition(axis, reads_partition) =
    Meta.isexpr(axis, :call, 3) && axis.args[1] === :(:) && axis.args[2] == 1 &&
    reads_partition(axis.args[3])

function _cluster_orientation(lhs, name::Symbol, reads_partition)
    if Meta.isexpr(lhs, :ref, 2) && lhs.args[1] === name
        return _is_one_to_partition(lhs.args[2], reads_partition) ? :vector : nothing
    end
    if Meta.isexpr(lhs, :call, 2) && _symbol_in(lhs.args[1], (:eachrow, :eachcol)) &&
            Meta.isexpr(lhs.args[2], :ref, 3) && lhs.args[2].args[1] === name
        a1, a2 = lhs.args[2].args[2], lhs.args[2].args[3]
        if lhs.args[1] === :eachrow
            return _is_one_to_partition(a1, reads_partition) && !reads_partition(a2) ?
                :rows : nothing
        else
            return !reads_partition(a1) && _is_one_to_partition(a2, reads_partition) ?
                :cols : nothing
        end
    end
    return nothing
end

function _plate_partition_observation(loop::Expr, name::Symbol, reads_clusters)
    index = loop.args[1].args[1]
    index isa Symbol || _sfail("observation `$name`: `@plate` loop needs a symbol index")
    found = nothing
    for st in loop.args[2].args
        st isa LineNumberNode && continue
        (_plate_loop(st) !== nothing || _scan_statement(st) !== nothing) && _sfail(
            "observation `$name`: nested `@plate` or `@scan` inside a partition " *
            "observation plate is not supported")
        Meta.isexpr(st, :(=), 2) && _sfail("observation `$name`: `@plate` observation " *
            "cells for the partition samplers hold sampling statements only; got `$st`")
        _is_sample(st) || _sfail("observation `$name`: `@plate` observation cells for " *
            "the partition samplers hold sampling statements only; got `$st`")
        lhs = st.args[2]
        if Meta.isexpr(lhs, :ref, 2) && lhs.args[1] === name && lhs.args[2] === index
            law = st.args[3]
            Meta.isexpr(law, :call) && !isempty(law.args) || _sfail(
                "observation `$name` in `@plate` needs `$name[$index] ~ Law(...)`; got `$st`")
            any(reads_clusters, _law_args(law)) || _sfail("observation `$name` reads no " *
                "cluster array; every observation of a partition model reads its cluster")
            found = _PartitionObservation(name, _head_name(_law_head(law)),
                _law_head(law), _law_args(law), index)
        end
    end
    found === nothing && _sfail("observation `$name` in `@plate` needs " *
        "`$name[$index] ~ Law(...)` reading its cluster's parameters")
    return found
end

# `joint` is for weights of complete partitions, where a definition may combine
# the cluster arrays.
function _partition_structure(plan::StructuralPlan, partition::Symbol, observed;
        joint::Bool = false)
    src = plan.draw_source
    src === nothing && _sfail("the particle samplers need the sampling declarations " *
        "of an authored RKPPL program")
    # The observed partition's own definition of its labels
    # (`_observed_partition_definitions`) is the samplers' to supply.
    statements = filter(st -> !(Meta.isexpr(st, :(=), 2) && st.args[1] === partition),
        src.model.args)
    stmts, order = _draw_declarations(statements, ())
    haskey(stmts, partition) || _sfail("the model declares no partition `$partition`")
    st = stmts[partition]
    rhs = st isa Expr && _is_sample(st) ? st.args[3] : nothing
    (rhs !== nothing && st.args[2] === partition &&
        _is_partition_law(rhs, src.mod, union(order, src.inputs)) &&
        length(_law_args(rhs)) == 2) || _sfail(
        "the particle samplers need the partition declared as " *
        "`$partition ~ ChineseRestaurantProcess(alpha, n)`; got `$st`")
    concentration, count = _law_args(rhs)
    definitions = Dict{Symbol,Any}(n => s.args[2] for (n, s) in stmts
        if s isa Expr && Meta.isexpr(s, :(=), 2))
    # Whether name `n` is one of `targets` or a definition reading one.
    function reads(n::Symbol, targets, seen = Set{Symbol}())
        n in targets && return true
        (haskey(definitions, n) && n ∉ seen) || return false
        push!(seen, n)
        return any(m -> reads(m, targets, seen), _value_symbols(definitions[n]))
    end
    reads_partition(ex) = any(m -> reads(m, (partition,)), _value_symbols(ex))
    clusters = _ClusterArray[]
    for n in order
        s = stmts[n]
        s isa Expr && _is_broadcast_sample(s) || continue
        orientation = _cluster_orientation(s.args[2], n, reads_partition)
        orientation === nothing && continue
        law = s.args[3]
        h = _law_head(law)
        h === nothing && _sfail("cluster array `$n` needs one law per cluster, " *
            "`$(s.args[2]) .~ Normal(0, s0)`; got `$s`")
        any(reads_partition, _law_args(law)) && _sfail("the law of cluster array `$n` " *
            "reads the partition; cluster parameters are independent draws from one base law")
        push!(clusters, _ClusterArray(n, _head_name(h), _law_args(law), orientation))
    end
    isempty(clusters) && _sfail("no array is sized by the partition: declare the " *
        "per-cluster parameters as `mu[1:nclusters($partition)] .~ Normal(0, s0)`")
    names = Set{Symbol}(c.name for c in clusters)
    reads_clusters(ex) = any(m -> reads(m, union(names, (partition,))), _value_symbols(ex))
    observations = _PartitionObservation[]
    shared = Symbol[]
    for n in order
        n === partition && continue
        n in names && continue
        s = stmts[n]
        s isa Expr || _sfail("the particle samplers read top-level declarations; " *
            "`$n` is declared inside a block they do not read")
        if Meta.isexpr(s, :(=), 2)
            joint || !any(m -> m in names, _value_symbols(s.args[2])) || _sfail(
                "definition `$n` reads a cluster array; the particle samplers read the " *
                "cluster arrays only in the observations, as `$(first(names))[$partition]`. " *
                "Pass `proposal = :joint` to weight complete partitions, where a " *
                "definition may combine the clusters")
            continue
        end
        if n in observed
            loop = _plate_loop(s)
            if loop !== nothing
                push!(observations, _plate_partition_observation(loop, n, reads_clusters))
            else
                _is_broadcast_sample(s) && s.args[2] === n || _sfail("observation `$n` " *
                    "needs one entry per label, `$n .~ Normal.(mu[$partition], s)`; got `$s`")
                law = s.args[3]
                _is_dotted_call(law) || _sfail("observation `$n` needs a broadcast law " *
                    "reading its cluster's parameters, `$n .~ Normal.(mu[$partition], s)`; got `$s`")
                any(reads_clusters, _law_args(law)) || _sfail("observation `$n` reads no " *
                    "cluster array; every observation of a partition model reads its cluster")
                push!(observations, _PartitionObservation(n, _head_name(_law_head(law)),
                    _law_head(law), _law_args(law), nothing))
            end
        else
            (_plate_loop(s) !== nothing || _scan_statement(s) !== nothing) && _sfail(
                "the particle samplers read top-level declarations for shared parameters; " *
                "`$n` is declared inside a block they do not read")
            reads_clusters(s.args[3]) && _sfail("parameter `$n` reads the partition or a " *
                "cluster array; only observations may")
            push!(shared, n)
        end
    end
    isempty(observations) && _sfail("the model observes nothing that reads the partition")
    from_clusters = Set{Symbol}(n for n in keys(definitions) if reads(n, names))
    dependent = union(names, (partition,), from_clusters,
        (n for n in keys(definitions) if reads(n, (partition,))))
    return _PartitionStructure(partition, concentration, count, clusters, observations,
        shared, definitions, dependent, from_clusters, src.mod)
end

# The name of a model's partition: its one `z ~ ChineseRestaurantProcess(…)`.
function _partition_name(m::RKPPLModel)
    names = Symbol[]
    declared = _statement_names(m.ast)
    for raw in m.ast.args
        raw isa Expr && !_is_block_macro(raw) || continue
        st = _unwrap_trivia(raw)
        _is_sample(st) && st.args[2] isa Symbol &&
            _is_partition_law(st.args[3], m.mod, declared) && push!(names, st.args[2])
    end
    length(names) == 1 || throw(ArgumentError("the partition samplers need one partition " *
        "`z ~ ChineseRestaurantProcess(alpha, length(y))`; the model declares " *
        (isempty(names) ? "none" : join(("`$n`" for n in names), ", "))))
    return only(names)
end

# The data a prefix of the observations slices: the observations, and every
# bound array with one row per observation that their laws read by row, directly
# or through definitions. An array read at other positions (`sd[z]`, by label)
# keeps its entries.
function _per_observation_names(plan::StructuralPlan, s::_PartitionStructure, n::Int)
    names = Symbol[o.name for o in s.observations]
    seen = Set{Symbol}(names)
    function visit(ex, index)
        for m in _value_symbols(_read_by_row(ex, index))
            m in seen && continue
            push!(seen, m)
            if haskey(s.definitions, m)
                visit(s.definitions[m], nothing)
            elseif _holds_bound_value(plan, plan.columns, m)
                v = _bound_value(plan, plan.columns, m)
                v isa AbstractArray && ndims(v) >= 1 && size(v, 1) == n && push!(names, m)
            end
        end
    end
    foreach(o -> foreach(a -> visit(a, o.cell_index), o.args), s.observations)
    return names
end

# `ex` without the arrays it reads at positions other than its own row: the
# indexed array of `sd[z]`, and the one a broadcast shares by `Ref`.
function _read_by_row(ex, index)
    ex isa Expr || return ex
    Meta.isexpr(ex, :call, 2) && ex.args[1] === :Ref && return nothing
    rows = Any[_read_by_row(a, index) for a in ex.args]
    Meta.isexpr(ex, :ref) && length(ex.args) > 1 && ex.args[2] !== :(:) &&
        (index === nothing || ex.args[2] !== index) && return Expr(:tuple, rows[2:end]...)
    return Expr(ex.head, rows...)
end

# ── What a law reads of the partition ──────────────────────────────────────
#
# Row `i` of an observation's law may read its own label (`mu[z]`, `sd[z]`),
# the number of clusters (`nclusters(z)`) and rows of data. Anything else
# (`sum(z)`, `mu[z] .- sum(mu)`) couples the row to other rows' labels or to
# other clusters' parameters, which a later label can still change.

struct _PartitionRead
    cluster::Bool   # the parameters of the row's own cluster
    label::Bool     # the row's own label, other than to find those
    count::Bool     # the number of clusters
    rows::Bool      # values that differ between the rows of one cluster
    coupled::Any    # an expression reading other rows or clusters, or `nothing`
end
_PartitionRead(; cluster = false, label = false, count = false, rows = false, coupled = nothing) =
    _PartitionRead(cluster, label, count, rows, coupled)
_join(a::_PartitionRead, b::_PartitionRead) = _PartitionRead(a.cluster || b.cluster,
    a.label || b.label, a.count || b.count, a.rows || b.rows,
    a.coupled === nothing ? b.coupled : a.coupled)
_join(reads) = reduce(_join, reads; init = _PartitionRead())
_reads_partition(r::_PartitionRead) = r.label || r.count || r.coupled !== nothing
# One value for the whole partition, and not one per row's label.
_one_value(r::_PartitionRead) = !r.cluster && !r.label && r.coupled === nothing

# `isnumber(ex)` says whether an expression that reads no cluster array is a
# number, and not one value per row.
struct _PartitionReader{F}
    structure::_PartitionStructure
    isnumber::F
end

_depends(r::_PartitionReader, ex) = any(in(r.structure.dependent), _value_symbols(ex))
function _depends_on_clusters(r::_PartitionReader, ex)
    s = r.structure
    return any(m -> m in s.from_clusters || any(c -> c.name === m, s.clusters), _value_symbols(ex))
end
_is_number(r::_PartitionReader, ex) = ex isa Number || _is_endpoint_position(ex) ||
    (!_depends_on_clusters(r, ex) && r.isnumber(ex))
function _callee(r::_PartitionReader, f)
    f isa Symbol && haskey(r.structure.definitions, f) && return nothing
    return _callee_binding(f, r.structure.mod)
end

# Whether `ex` names the labels themselves, directly or as `g = z`.
function _is_partition(r::_PartitionReader, ex)
    s = r.structure
    while ex isa Symbol && ex !== s.partition && haskey(s.definitions, ex)
        ex = s.definitions[ex]
    end
    return ex === s.partition
end

# A call's function and arguments, keyword values included, and whether it is
# broadcast; `nothing` for another expression.
function _call_parts(ex)
    dotted = _is_dotted_call(ex)
    dotted || (Meta.isexpr(ex, :call) && !isempty(ex.args)) || return nothing
    f = ex.args[1]
    args = Any[]
    for a in (dotted ? ex.args[2].args : ex.args[2:end])
        for v in (Meta.isexpr(a, :parameters) ? a.args : (a,))
            push!(args, Meta.isexpr(v, :kw, 2) ? v.args[2] : v)
        end
    end
    f isa Symbol && !dotted && (op = _undotted_operator(f)) !== nothing &&
        return (; f = op, args, dotted = true)
    return (; f, args, dotted)
end

# The arguments of a call whose entry `i` reads entry `i` of each, or `nothing`.
function _entrywise_arguments(r::_PartitionReader, call)
    (; f, args, dotted) = call
    f isa Expr && _depends(r, f) && return nothing
    dotted && return args
    g = _callee(r, f)
    (g === (+) || g === (-)) && return args
    g === (*) && count(a -> !_is_number(r, a), args) <= 1 && return args
    g === (/) && length(args) == 2 && _is_number(r, args[2]) && return args
    any(f -> f === g, (collect, copy, vec, float, identity)) && length(args) == 1 && return args
    g === map && length(args) >= 2 && !_depends(r, args[1]) && return args[2:end]
    return nothing
end

# An array whose entry `k` along `axis` (of `ndims`) reads only cluster `k`'s
# parameters: a cluster array, its rows or columns, or an entrywise function of
# such arrays and numbers. `nothing` for another expression.
function _clusterwise(r::_PartitionReader, ex)
    s = r.structure
    i = findfirst(c -> c.name === ex, s.clusters)
    i === nothing || return (; ndims = s.clusters[i].orientation === :vector ? 1 : 2,
        axis = s.clusters[i].orientation === :cols ? 2 : 1, read = _PartitionRead())
    call = _call_parts(ex)
    call === nothing && return nothing
    g = call.dotted ? nothing : _callee(r, call.f)
    if (g === eachrow || g === eachcol) && length(call.args) == 1
        inner = _clusterwise(r, only(call.args))
        inner !== nothing && inner.ndims == 2 && inner.axis == (g === eachrow ? 1 : 2) &&
            return (; ndims = 1, axis = 1, inner.read)
        return nothing
    end
    args = _entrywise_arguments(r, call)
    args === nothing && return nothing
    read = _PartitionRead()
    for a in args
        if _depends_on_clusters(r, a)
            part = _clusterwise(r, a)
            part !== nothing && part.ndims == 1 || return nothing
            read = _join(read, part.read)
        elseif _shared_by_rows(r, a) === nothing
            _is_number(r, a) || return nothing
            read = _join(read, _vector_read(r, a))
        end
    end
    return (; ndims = 1, axis = 1, read)
end

# The value `Ref(x)` shares with every row of a broadcast, or `nothing`.
function _shared_by_rows(r::_PartitionReader, ex)
    Meta.isexpr(ex, :call, 2) && _callee(r, ex.args[1]) === Ref && return Some(ex.args[2])
    Meta.isexpr(ex, :tuple, 1) && return Some(ex.args[1])
    return nothing
end

# What row `i` of `A[index...]` reads. `read(a)` is an index's own read and
# `islabel(a)` whether it is the row's label itself.
function _gather_read(r::_PartitionReader, ex, A, index, read, islabel)
    coupled = _PartitionRead(coupled = ex)
    if _depends_on_clusters(r, A)
        array = _clusterwise(r, A)
        array !== nothing && length(index) == array.ndims && islabel(index[array.axis]) ||
            return coupled
        others = (read(a) for (d, a) in enumerate(index) if d != array.axis && a !== :(:))
        return _join((_PartitionRead(cluster = true), array.read, others...))
    end
    from = _depends(r, A) ? _vector_read(r, A) : _PartitionRead()
    _one_value(from) || return coupled
    return _join((_PartitionRead(count = from.count), (read(a) for a in index if a !== :(:))...))
end

# What row `i` of the array expression `ex` reads.
function _vector_read(r::_PartitionReader, ex)
    s = r.structure
    _is_partition(r, ex) && return _PartitionRead(label = true)
    Meta.isexpr(ex, :kw, 2) && return _vector_read(r, ex.args[2])
    Meta.isexpr(ex, :parameters) && return _join(_vector_read(r, a) for a in ex.args)
    _depends(r, ex) || return _PartitionRead(rows = !_is_number(r, ex))
    ex isa Symbol && haskey(s.definitions, ex) && return _vector_read(r, s.definitions[ex])
    coupled = _PartitionRead(coupled = ex)
    ex isa Expr || return coupled
    label(a) = _is_partition(r, a)
    if Meta.isexpr(ex, :ref) && any(a -> _depends(r, a), ex.args[2:end])
        # One index has one position per row; the others are numbers.
        index = ex.args[2:end]
        any(a -> a === :(:), index) && return coupled
        count(a -> !_is_number(r, a), index) <= 1 || return coupled
        return _gather_read(r, ex, ex.args[1], index, a -> _vector_read(r, a), label)
    end
    call = _call_parts(ex)
    if call !== nothing
        g = _callee(r, call.f)
        args = call.args
        !call.dotted && g === nclusters && length(args) == 1 && _is_partition(r, only(args)) &&
            return _PartitionRead(count = true)
        if !call.dotted && (g === eachrow || g === eachcol) && length(args) == 1 &&
                Meta.isexpr(only(args), :ref, 3)
            # The rows `eachrow(P[z, :])` or columns `eachcol(P[:, z])`.
            A, a, b = only(args).args
            across = g === eachrow ? b : a
            across === :(:) && return _gather_read(r, ex, A, Any[a, b],
                a -> _vector_read(r, a), label)
        end
        if call.dotted && g === getindex && length(args) >= 2
            A = _shared_by_rows(r, args[1])
            A === nothing || return _gather_read(r, ex, something(A), args[2:end],
                a -> _vector_read(r, a), label)
        end
        if g === map && !call.dotted && length(args) == 2 && Meta.isexpr(args[1], :->, 2) &&
                args[1].args[1] isa Symbol && _is_partition(r, args[2])
            return _cell_read(r, args[1].args[2], (; index = nothing, label = args[1].args[1]))
        end
        entries = _entrywise_arguments(r, call)
        entries === nothing || return _join(_entry_read(r, a) for a in entries)
    elseif Meta.isexpr(ex, :comprehension, 1) && Meta.isexpr(only(ex.args), :generator, 2) &&
            Meta.isexpr(only(ex.args).args[2], :(=), 2) && only(ex.args).args[2].args[1] isa Symbol
        # One entry per label, or per row in order.
        body, clause = only(ex.args).args
        name, range = clause.args
        _is_partition(r, range) &&
            return _cell_read(r, body, (; index = nothing, label = name))
        rows = _call_parts(range)
        if rows !== nothing && (_callee(r, rows.f) === eachindex ||
                (rows.f === :(:) && length(rows.args) == 2 && rows.args[1] == 1))
            return _cell_read(r, body, (; index = name, label = nothing))
        end
        return coupled
    elseif ex.head in (:if, :elseif)
        return _join(_vector_read(r, a) for a in ex.args)
    end
    # Any function of the number of clusters is one value for the partition.
    parts = call !== nothing ? call.args : ex.args
    value = _join(_vector_read(r, a) for a in parts if a isa Union{Symbol,Expr} && a !== :(:))
    return _one_value(value) ? _PartitionRead(count = true, rows = !_is_number(r, ex)) : coupled
end

# An argument of a broadcast: one value per row, or one that `Ref` shares.
function _entry_read(r::_PartitionReader, ex)
    x = _shared_by_rows(r, ex)
    x === nothing && return _vector_read(r, ex)
    _depends(r, something(x)) || return _PartitionRead()
    read = _vector_read(r, something(x))
    return _one_value(read) ? _PartitionRead(count = read.count) : _PartitionRead(coupled = ex)
end

# What the expression `ex` of one row reads, in a `@plate` cell at
# `cell.index` or where `cell.label` names the row's label.
function _cell_read(r::_PartitionReader, ex, cell)
    s = r.structure
    islabel(a) = (cell.label !== nothing && a === cell.label) || (cell.index !== nothing &&
        Meta.isexpr(a, :ref, 2) && a.args[2] === cell.index && _is_partition(r, a.args[1]))
    islabel(ex) && return _PartitionRead(label = true)
    symbols = _value_symbols(ex)
    _depends(r, ex) || (cell.label !== nothing && cell.label in symbols) ||
        return _PartitionRead(rows = cell.index !== nothing && cell.index in symbols)
    coupled = _PartitionRead(coupled = ex)
    read(a) = _cell_read(r, a, cell)
    if ex isa Symbol
        ex !== s.partition && haskey(s.definitions, ex) || return coupled
        value = _vector_read(r, ex)
        return _one_value(value) ? _PartitionRead(count = value.count) : coupled
    end
    call = _call_parts(ex)
    g = call === nothing || call.dotted ? nothing : _callee(r, call.f)
    g === nclusters && length(call.args) == 1 && _is_partition(r, only(call.args)) &&
        return _PartitionRead(count = true)
    if Meta.isexpr(ex, :ref) || ((g === getindex || g === view) && length(call.args) >= 2)
        A, index... = Meta.isexpr(ex, :ref) ? ex.args : call.args
        if cell.index !== nothing && length(index) == 1 && only(index) === cell.index
            # Row `i` of a value with one entry per row (`s = sd[z]`, `s[i]`).
            value = _vector_read(r, A)
            return value.coupled === nothing ?
                _join(value, _PartitionRead(rows = _one_value(value))) : coupled
        end
        return _gather_read(r, ex, A, index, read, islabel)
    end
    # Any other expression of the row's own values, unless it rebinds a name.
    any(n -> n === cell.index || n === cell.label || n in s.dependent, _rebound_names(ex)) &&
        return coupled
    parts = call !== nothing ? call.args :
        ex.head in (:(=), :kw, :->) ? ex.args[2:end] : ex.args
    call !== nothing && call.f isa Expr && (parts = Any[call.f; parts])
    value = _join(read(a) for a in parts if a isa Union{Symbol,Expr} && a !== :(:))
    # `sum(z)`, not the bare `z`, is what couples the row.
    return value.coupled isa Symbol ? coupled : value
end

function _rebound_names(ex::Expr)
    ex.head === :-> && return _value_symbols(ex.args[1])
    clauses = ex.head === :generator ? ex.args[2:end] :
        ex.head === :let ? (Meta.isexpr(ex.args[1], :block) ? ex.args[1].args : ex.args[1:1]) : ()
    return union(Set{Symbol}(), (_value_symbols(c.args[1]) for c in clauses
        if Meta.isexpr(c, :(=), 2))...)
end

_argument_read(r::_PartitionReader, ex, ::Nothing) = _vector_read(r, ex)
_argument_read(r::_PartitionReader, ex, index::Symbol) =
    _cell_read(r, ex, (; index, label = nothing))

# What one row of an observation's law reads, its constructor included.
function _observation_read(r::_PartitionReader, o::_PartitionObservation)
    law = o.constructor isa Expr && _depends(r, o.constructor) ?
        _PartitionRead(coupled = o.constructor) : _PartitionRead()
    return _join((law, (_argument_read(r, a, o.cell_index) for a in o.args)...))
end

# A cluster's parameters are drawn one cluster at a time, so a cluster array's
# law may read another one only at the same cluster (`sqrt.(s2 ./ kappa0)`).
function _check_cluster_laws(r::_PartitionReader)
    for c in r.structure.clusters, a in c.args
        _depends_on_clusters(r, a) || continue
        law = _clusterwise(r, a)
        law !== nothing && law.ndims == 1 && !_reads_partition(law.read) || _sfail(
            "the law of cluster array `$(c.name)` reads other clusters in `$a`; cluster " *
            "parameters are independent draws from one base law")
    end
    return nothing
end

"""
    partition_smc(rng, binding, observations; proposal = :sequential,
                  particles = 1000, candidates = 3, moves = 2, stepsize = 0.25,
                  max_tree_depth = 8, ess_threshold = 0.5, backend = nothing)

Sequential Monte Carlo over the observations of a model whose labels are a
partition `z ~ ChineseRestaurantProcess(alpha, length(y))`, with no bound on the
number of clusters. `binding` is the model with its inputs (`dpmm(; s0, s)`) and
`observations` a `NamedTuple` of the observed arrays, one entry per label
(`(; y)`); the sampler conditions `z` itself.

Each particle holds a partition of the observations seen so far. Observation
`p` joins an existing cluster or opens a new one, drawn from its exact
conditional given the particle, and the particle's weight grows by that
observation's predictive density. Conjugate cluster laws are integrated out
exactly: `Normal` means with a `Normal` observation of known scale,
`Normal`–`InverseGamma` (cluster means and variances), `Beta`–`Bernoulli`,
`Beta`–`Binomial`, `Gamma`–`Poisson` and `Dirichlet`–`Categorical`. Other cluster
parameters are carried by the particles: a new cluster takes one of
`candidates` draws from its base law. Shared parameters (`alpha` and every
other parameter that is not per cluster) start from the prior, and after each
resampling `moves` NUTS transitions (fixed kernel, unit metric, `max_tree_depth`)
move every particle's shared and cluster parameters given its partition, with
the step size adapted between resamplings towards a mean acceptance of 0.8.
`backend` is the gradient backend of these moves, as for
[`prepare_sampler`](@ref); a model with conjugate clusters and no shared
parameters needs none. Particles are resampled when their relative effective
sample size falls below `ess_threshold`.

Beside its cluster's parameters, an observation's law may read its own label,
as `Normal.(mu[z], sd[z])` does for data `sd` with one entry per possible
cluster, and a cluster is weighed at its own label. The known scale of `Normal`
means may also read the number of clusters, `Normal.(mu[z], s * nclusters(z))`:
opening a cluster then also counts the change in the density of the earlier
observations. Any other law that a later label can change for earlier
observations, such as one that reads `sum(z)` or `mu[z] .- sum(mu)`, cannot be
weighed one observation at a time. It is refused unless `proposal = :joint`.

`proposal = :joint` draws each particle's complete partition and shared
parameters from their prior and weighs them once, by the density of all
observations at the actual labels. Conjugate clusters are integrated out.
Others average the density over `candidates` draws of all cluster parameters.
It samples every model that `:sequential` does and the ones above, in time
linear in the number of observations for each particle. The observations do
not guide the draws, so it needs many more particles as their number grows.
`ess` then holds one entry, the relative effective sample size of these
weights, which shows whether there were enough. Nothing is resampled or moved,
so `moves`, `stepsize`, `max_tree_depth`, `ess_threshold` and `backend` are
unused.

Returns `(; partitions, parameters, weights, logevidence, ess, resampled,
stepsize)`: each particle's labels and constrained parameter values (conjugate
cluster parameters drawn from their exact conditional), the normalized weights,
the log evidence estimate, the relative effective sample size at each step and
whether it resampled after each step but the last. Load `SequentialMonteCarlo`, `WarmupHMC`,
`LogDensityProblems`, `Random` and `Distributions`.
"""
function partition_smc end

"""
    partition_gibbs(rng, binding, observations; proposal = :sequential,
                    sweeps = 1000, warmup = 200, particles = 32, candidates = 3,
                    moves = 1, stepsize = 0.25, max_tree_depth = 8,
                    backend = nothing, init = nothing)

Particle Gibbs for a model with a partition `z ~ ChineseRestaurantProcess(alpha,
length(y))` (see [`partition_smc`](@ref) for `binding`, `observations` and the
particle model). Each sweep draws a new partition by conditional SMC with
`particles` particles and the current partition as reference, at fixed shared
parameters, then takes `moves` NUTS transitions of the shared and cluster
parameters given the new partition. The step size adapts during the `warmup`
sweeps and stays fixed after them, so every retained sweep leaves the posterior
invariant. `init = (; partition, shared and cluster values...)` sets the start;
by default a single-particle pass from prior shared values.

With `proposal = :joint`, for the laws that [`partition_smc`](@ref) cannot weigh
one observation at a time, each sweep instead keeps one of the current partition
and `particles - 1` complete partitions drawn from their prior, in proportion to
the density of all observations. The moves are the same. With many observations
few of these draws are kept and the chain moves slowly between partitions, which
more `particles` improve.

Returns `(; partitions, parameters, stepsize, acceptance)`: the labels and
constrained parameter values of each retained sweep (conjugate cluster
parameters drawn from their exact conditional). Load `SequentialMonteCarlo`,
`WarmupHMC`, `LogDensityProblems`, `Random` and `Distributions`.
"""
function partition_gibbs end
