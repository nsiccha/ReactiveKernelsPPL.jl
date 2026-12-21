# ── Keyed generated quantities ─────────────────────────────────────────
#
# `prepare_generated(bound, names; keyed = true)` draws Normal sites and
# multivariate Gaussian and Student-t rows inside the RK graph. It uses
# ReactiveKernels' counter-based draws (RK `docs/src/random.md`), batches
# over posterior draws and translates to C++ and JAX.
#
# Lowering the binding's model again under a keyed request rewrites each
# needed generated `~` or `.~` into a definition that reads the
# site's key and the draw's position, keeps the generated definitions the
# selection reads, and leaves out every other generated statement
# (`_keyed_program`). A key and the position are definitions of their own,
# which the query takes as given values (`have`), as a cut does: they stay
# inputs of the native query and of the C++ entry, and nothing computes them
# from the data.

# The draws of one site at one position are standard normals at the counters
# 0, 1, ... of the site's key folded with the position, in column-major order.
@traceable _keyed_normal(key, position, location, scale) =
    location + scale * random_normal(random_fold(key, position), 0)
@traceable _keyed_normal_vector(key, position, n, location, scale) =
    location .+ scale .* random_normals(random_fold(key, position), 0, n)
@traceable _keyed_normal_matrix(key, position, m, n, location, scale) =
    location .+ scale .* reshape(random_normals(random_fold(key, position), 0, m * n), m, n)
# A dotted law without declared axes draws one entry per law of its
# broadcast, as `_draw_elements` does, or one value for a single law.
@traceable _keyed_normal_like(key, position, location::Real, scale::Real) =
    _keyed_normal(key, position, location, scale)
@traceable function _keyed_normal_like(key, position, location, scale)
    n = max(_keyed_count(location), _keyed_count(scale))
    return location .+ scale .* random_normals(random_fold(key, position), 0, n)
end
# The entries a broadcast operand spans: one for a number, whose `length`
# the C++ entry has no translation of.
@traceable _keyed_count(x::Real) = 1
@traceable _keyed_count(x) = length(x)

# The rows of `eachrow(B[1:n, 1:k]) .~ MvNormalCholesky(location, factor)`,
# one key per row. `location` is one vector, or a matrix holding row `i`'s in
# its row `i` (`MvNormalCholesky.(eachrow(M), Ref(F))`). A row drawn whole
# is `location + factor * z`, with `z` the standard normals at the counters
# `0:k-1` of its key folded with the position.
@traceable function _keyed_row_laws(keys, n, k, location, factor)
    length(keys) == n || throw(DimensionMismatch("a keyed `eachrow` draw takes one \
        key per row: $n rows, $(length(keys)) keys"))
    if location isa AbstractMatrix
        size(location, 1) == n && size(location, 2) == k || throw(DimensionMismatch(
            "MvNormalCholesky or MvTDistCholesky rows have $n rows of length $k, but their locations \
            have size ($(size(location, 1)), $(size(location, 2)))"))
    else
        length(location) == k || throw(DimensionMismatch("MvNormalCholesky or \
            MvTDistCholesky slices have length $k, but the location has length $(length(location))"))
    end
    _keyed_check_factor(factor, k)
    return nothing
end
# The checks `_cholesky_factor_logdet` makes of a row law's factor, with its
# messages, written as throws that every backend translates.
@traceable function _keyed_check_factor(F, k)
    size(F, 1) == k && size(F, 2) == k || throw(DimensionMismatch("MvNormalCholesky or \
        MvTDistCholesky slices have length $k, but the factor has size \
        ($(size(F, 1)), $(size(F, 2)))"))
    for i in 1:k
        for j in 1:k
            f = F[i, j]
            isfinite(f) || throw(_FactorizationFailure(
                "MvNormalCholesky or MvTDistCholesky factor has a non-finite entry"))
            j == i && !(f > 0) && throw(_FactorizationFailure(
                "MvNormalCholesky or MvTDistCholesky factor has a nonpositive diagonal entry"))
            j > i && f != 0 && throw(ArgumentError(
                "MvNormalCholesky or MvTDistCholesky factor is not lower triangular"))
        end
    end
    return nothing
end
@traceable _keyed_row_value(x::Real, i) = x
@traceable _keyed_row_value(x, i) = x[i]

@traceable function _keyed_mvnormal_rows(keys, position, n, k, location, factor)
    _keyed_row_laws(keys, n, k, location, factor)
    return _keyed_rows(keys, position, n, k, location, factor, 1.0)
end
@traceable function _keyed_rows(keys, position, n, k, location, factor, scales)
    rows = zeros(n, k)
    for i in 1:n
        mean = location isa AbstractMatrix ? location[i, :] : location
        z = random_normals(random_fold(keys[i], position), 0, k)
        x = mean .+ _keyed_row_value(scales, i) .* (factor * z)
        for j in 1:k
            rows[i, j] = x[j]
        end
    end
    return rows
end

# The same rows with part of some retained (`RetainedRows`): row `i` keeps
# `values[rows[i], columns]` exactly and draws its other columns, in
# increasing order, conditional on them, or is drawn whole when `rows[i]`
# is 0. With the retained columns ordered first, the lower Cholesky factor
# `L` of the reordered scale matrix standardizes them (its leading block),
# shifts the conditional mean (its lower left block) and colors the
# independent residual, standard normals at the counters `0:k-m-1` (its
# trailing block), as `_row_drawer` draws them from an RNG.
@traceable function _keyed_retained_mvnormal_rows(keys, position, n, k, location, factor,
        values, rows, columns)
    _keyed_row_laws(keys, n, k, location, factor)
    _keyed_check_retained(n, k, values, rows)
    return _keyed_conditional_rows(keys, position, n, k, location, factor, values, rows, columns, 1.0)
end
@traceable function _keyed_check_retained(n, k, values, rows)
    length(rows) == n && size(values, 2) == k || throw(DimensionMismatch(
        "RetainedRows needs $n row indices and a matrix with $k columns"))
    fitted = size(values, 1)
    for i in 1:n
        (rows[i] >= 0) & (rows[i] <= fitted) || throw(ArgumentError(
            "RetainedRows row indices must name fitted rows or be missing"))
    end
    return nothing
end
@traceable function _keyed_conditional_rows(keys, position, n, k, location, factor,
        values, rows, columns, scales)
    m = length(columns)
    retained = zeros(Int64, k)
    order = zeros(Int64, k)
    for a in 1:m
        c = columns[a]
        (c >= 1) & (c <= k) && retained[c] == 0 || throw(ArgumentError(
            "RetainedRows needs distinct column indices in 1:$k"))
        retained[c] = 1
        order[a] = c
    end
    free = m
    for j in 1:k
        if retained[j] == 0
            free += 1
            order[free] = j
        end
    end
    fresh = order[m+1:k]
    scale = factor * transpose(factor)
    L = ReactiveKernels._cholesky_lower([scale[order[a], order[b]] for a in 1:k, b in 1:k],
        _FactorizationFailure("MvNormalCholesky or MvTDistCholesky rows' scale matrix is not positive definite"))
    leading = L[1:m, 1:m]
    shift = L[m+1:k, 1:m]
    residual = L[m+1:k, m+1:k]
    draws = zeros(n, k)
    for i in 1:n
        mean = location isa AbstractMatrix ? location[i, :] : location
        stream = random_fold(keys[i], position)
        s = _keyed_row_value(scales, i)
        if (rows[i] == 0) | (m == 0)
            x = mean .+ s .* (factor * random_normals(stream, 0, k))
            for j in 1:k
                draws[i, j] = x[j]
            end
        else
            kept = values[rows[i], :][columns]
            for a in 1:m
                draws[i, columns[a]] = kept[a]
            end
            if m < k
                standard = LinearAlgebra.LowerTriangular(leading) \ (kept .- mean[columns])
                # The common scale cancels from the regression. Scaling only
                # the noise avoids dividing retained values by a tiny scale.
                x = mean[fresh] .+ shift * standard .+
                    s .* (residual * random_normals(stream, 0, k - m))
                for b in 1:(k - m)
                    draws[i, fresh[b]] = x[b]
                end
            end
        end
    end
    return draws
end

# The rows of `eachrow(B[1:n, 1:k]) .~ MvTDistCholesky(nu, location, factor)`,
# one key per row: `location + s * (factor * z)`, where `z` is the same as for
# a Gaussian row and `s^2 = (nu / 2) / g` is the variance multiplier. `g` is the
# Gamma(`nu / 2`, 1) draw at the counter `k` of the row's key folded with the
# position, the first counter its normals leave. `nu` is one number, or a
# vector holding row `i`'s in entry `i`.
@traceable _keyed_t_scale(stream, k, nu) = sqrt((nu / 2) / random_gamma(stream, k, nu / 2))
@traceable function _keyed_check_dof(nu::Real, n)
    (nu > 0) & (nu < Inf) || throw(ArgumentError(
        "MvTDist or MvTDistCholesky degrees of freedom nu must be positive and finite"))
    return nothing
end
@traceable function _keyed_check_dof(nu, n)
    length(nu) == n || throw(DimensionMismatch(
        "MvTDistCholesky rows have $n rows, but $(length(nu)) degrees of freedom"))
    for i in 1:n
        _keyed_check_dof(nu[i], n)
    end
    return nothing
end
@traceable function _keyed_mvt_rows(keys, position, n, k, nu, location, factor)
    _keyed_row_laws(keys, n, k, location, factor)
    _keyed_check_dof(nu, n)
    scales = zeros(n)
    for i in 1:n
        scales[i] = _keyed_t_scale(random_fold(keys[i], position), k, _keyed_row_value(nu, i))
    end
    return _keyed_rows(keys, position, n, k, location, factor, scales)
end

# Given its variance multiplier, a Student-t row is Gaussian.
# A partially retained row's multiplier is the fitted `weights[rows[i]]`, and
# it reads no Gamma draw; a row drawn whole draws its own, as above; a row
# retained whole has nothing to draw.
@traceable function _keyed_retained_mvt_rows(keys, position, n, k, nu, location, factor,
        values, rows, columns, weights)
    _keyed_row_laws(keys, n, k, location, factor)
    _keyed_check_dof(nu, n)
    _keyed_check_retained(n, k, values, rows)
    fitted = size(values, 1)
    length(weights) == fitted || throw(DimensionMismatch(
        "RetainedRows needs one weight per fitted row"))
    m = length(columns)
    scales = ones(n)
    for i in 1:n
        r = rows[i]
        if (r == 0) | (m == 0)
            scales[i] = _keyed_t_scale(random_fold(keys[i], position), k, _keyed_row_value(nu, i))
        elseif m < k
            w = weights[r]
            (w > 0) & (w < Inf) || throw(ArgumentError(
                "RetainedRows weights of partially retained rows must be finite and positive"))
            scales[i] = sqrt(w)
        end
    end
    return _keyed_conditional_rows(keys, position, n, k, location, factor, values, rows, columns, scales)
end

# The given values' definitions. The query supplies each, so their values
# only type the program.
_keyed_key() = 0
_keyed_member_keys() = Int[]
_keyed_position() = 0
_keyed_retained_values() = zeros(0, 0)
_keyed_retained_rows() = Int[]
_keyed_retained_columns() = Int[]
_keyed_retained_weights() = zeros(0)

const _KEYED_GIVEN = (:_keyed_key, :_keyed_member_keys, :_keyed_position,
    :_keyed_retained_values, :_keyed_retained_rows, :_keyed_retained_columns,
    :_keyed_retained_weights)
_keyed_given_head(f::Symbol) = f in _KEYED_GIVEN
_keyed_given_head(f::GlobalRef) = f.mod === @__MODULE__() && f.name in _KEYED_GIVEN
_keyed_given_head(f::Expr) = Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode &&
    f.args[2].value isa Symbol && f.args[2].value in _KEYED_GIVEN
_keyed_given_head(f) = false
# A definition of a given value of a keyed query: a call of one of the
# functions above, which read nothing.
_keyed_given(ex) = Meta.isexpr(ex, :call, 1) && _keyed_given_head(ex.args[1])

const _KEYED_POSITION = :_rkppl_position
_keyed_port(prefix, site::Symbol) = Symbol(prefix, replace(String(site), '.' => "__"))

# A site the keyed form draws: its authored name, its name in the program,
# the given value holding its key or keys, how it is keyed (`:site`, one
# key; `:members`, one per member of its plate; `:rows`, one per row of an
# `eachrow` block), whether it retains rows (`RetainedRows`) and whether its
# rows are Student-t ones, which retain with their weights.
const _KeyedSite = NamedTuple{(:site, :name, :port, :kind, :retained, :student),
    Tuple{Symbol,Symbol,Symbol,Symbol,Bool,Bool}}

# The given values holding a retaining site's `RetainedRows` and the functions
# that define them, in the order the query and the C++ entry take them.
_keyed_retained_definitions(site::Symbol, student::Bool) = (
    _keyed_port("_rkppl_retained_values_", site) => :_keyed_retained_values,
    _keyed_port("_rkppl_retained_rows_", site) => :_keyed_retained_rows,
    _keyed_port("_rkppl_retained_columns_", site) => :_keyed_retained_columns,
    (student ? (_keyed_port("_rkppl_retained_weights_", site) => :_keyed_retained_weights,) : ())...)
_keyed_retained_ports(site::Symbol, student::Bool) =
    map(first, _keyed_retained_definitions(site, student))
_keyed_retained_ports(s::_KeyedSite) = _keyed_retained_ports(s.site, s.student)

# A keyed lowering in progress: the generated quantities asked for and the
# sites that retain rows, by the names `authored_roles` lists, and what
# `_draw_source` records of the sites it keys, in statement order.
mutable struct _KeyedRequest
    selection::Union{Nothing,Vector{Symbol}}
    retained::Vector{Symbol}
    sites::Vector{_KeyedSite}
    outputs::Vector{Symbol}
    applied::Int
end
_KeyedRequest(selection, retained) = _KeyedRequest(selection, retained, _KeyedSite[], Symbol[], 0)

const _KEYED_LOWERING = :_rkppl_keyed_lowering
_keyed_request() = get(task_local_storage(), _KEYED_LOWERING, nothing)::Union{Nothing,_KeyedRequest}

# How to lower a plan's model again: `r()` returns the unbound plan, lowered as
# the original call lowered it. `source` is the captured `RKPPLModel`, lowered
# with its data columns `data`, or the program `lower_rkppl` lowered, with the
# data columns or the data names the call gave. The recipe is data, not a
# closure, like the rest of the plan: code that rebuilds a plan field by field
# rebuilds it too. A deep copy of the plan copies the recipe as it copies the
# plan's other code: the modules the source resolves in are shared, and the
# data the call captured are copied with the plan's own, so a copy still owns
# its data (`deepcopy` itself refuses a module).
struct _KeyedRelower
    source::Any
    data::Any
    mod::Module
    conditioned::Any
    frozen::Union{FrozenValues,Nothing}
end
(r::_KeyedRelower)() = _keyed_relower(r.source, r)
_keyed_relower(m::RKPPLModel, r::_KeyedRelower) =
    first(_lower_model(m, r.data; r.conditioned, r.frozen))
_keyed_relower(ast, r::_KeyedRelower) =
    lower_rkppl(ast, r.data; r.mod, r.conditioned, r.frozen)
Base.deepcopy_internal(r::_KeyedRelower, stackdict::IdDict) =
    ReactiveKernels._deepcopy_code_fields(r, stackdict)

# Keep a lowering's recipe with its draws, so that a keyed query can lower the
# same model again. A keyed lowering records none.
function _with_keyed_lowering(plan::StructuralPlan, relower::_KeyedRelower)
    src = getfield(plan, :draw_source)
    (src === nothing || _keyed_request() !== nothing) && return plan
    return _with(plan; draw_source = _DrawSource(src.model, src.mod, src.inputs, src.observed,
        src.scopes, src.generated, src.generated_sites, src.generated_readers, src.draws,
        src.fitted, src.unreached, src.scoped_edits, src.bindings, relower))
end

# The model a recipe lowers again, without the original's builds: a keyed
# lowering shares none of its caches, and the plan does not keep them alive.
_keyed_model(m::RKPPLModel) = RKPPLModel(m.ast, m.mod, m.fixed, m.rewrites, m.conditioned,
    m.documentation, m.marginalized, m.chains, m.marginal_values, _ModelBuilds(), m.bindings)

# The refusal of a site the keyed form does not draw, by its name and law.
_keyed_refusal(site, reason) = throw(ArgumentError("keyed draw at `$site`: $reason; " *
    "`prepare_generated(bound, names)` draws it from an RNG"))

_keyed_law_name(rhs) =
    Meta.isexpr(rhs, :if) ? "a conditional law" :
    (Meta.isexpr(rhs, :call) || _is_dotted_call(rhs)) ?
        "`" * sprint(Base.show_unquoted, first(rhs.args)) * "`" :
    "`" * sprint(Base.show_unquoted, rhs) * "`"

# `(location, scale)` of a `Normal` law, dotted or not, or a refusal.
function _keyed_normal_arguments(rhs, site)
    dotted = _is_dotted_call(rhs)
    ok = (Meta.isexpr(rhs, :call) || dotted) && first(rhs.args) === :Normal
    ok || _keyed_refusal(site, "$(_keyed_law_name(rhs)) has no ReactiveKernels draw; " *
        "the keyed form draws `Normal` laws")
    args = dotted ? rhs.args[2].args : rhs.args[2:end]
    any(a -> Meta.isexpr(a, (:parameters, :kw)), args) && _keyed_refusal(site,
        "`Normal` takes its location and scale by position in the keyed form")
    length(args) <= 2 || _keyed_refusal(site, "`Normal` takes a location and a scale")
    location = length(args) >= 1 ? args[1] : 0.0
    scale = length(args) == 2 ? args[2] : 1.0
    return location, scale
end

# The definition drawing the generated sample `st` at `site` (its name `name`)
# from `key`, at the position the program reads. `index` is the loop variable
# of the one plate the statement is in, or `nothing`.
function _keyed_definition(st, name::Symbol, site::Symbol, key, index)
    body = _unwrap_trivia(st)
    lhs, rhs = body.args[2], body.args[3]
    location, scale = _keyed_normal_arguments(rhs, site)
    broadcast = _is_broadcast_sample(body)
    # A submodel's declared z[1:m, 1:n] becomes z[i][1:m, 1:n] in a
    # plate. The outer ranges size the draw. Only z[i] is assigned.
    sized = broadcast && (index === nothing ? Meta.isexpr(lhs, :ref) : _cell_sized_lhs(lhs))
    target = sized ? lhs.args[1] : lhs
    drawkey = if index === nothing
        target === name || _keyed_refusal(site,
            "the keyed form draws a whole `Normal` event or a declared vector or matrix of them")
        key
    else
        Meta.isexpr(target, :ref, 2) && target.args[1] === name && target.args[2] === index ||
            _keyed_refusal(site, "the keyed form draws `$name[$index]` of a plate's cell, " *
                "one entry per member")
        Expr(:ref, key, index)
    end
    draw(f, dims...) = Expr(:(=), target, Expr(:call, GlobalRef(@__MODULE__, f),
        drawkey, _KEYED_POSITION, dims..., location, scale))
    sized || return draw(broadcast ? :_keyed_normal_like : :_keyed_normal)
    axes = lhs.args[2:end]
    lengths = Any[Expr(:call, :length, a) for a in axes]
    length(axes) == 1 && return draw(:_keyed_normal_vector, lengths...)
    length(axes) == 2 && return draw(:_keyed_normal_matrix, lengths...)
    _keyed_refusal(site, "the keyed form draws vectors and matrices of `Normal` entries, " *
        "not arrays of $(length(axes)) axes")
end

# The row law of an `eachrow` block and its arguments, `(location, factor)` of
# `MvNormalCholesky` or `(nu, location, factor)` of `MvTDistCholesky`, or a
# refusal. A broadcast law takes row `i`'s location from `eachrow(M)` and one
# factor, `Ref(F)`; the helper reads a matrix location row by row, and a
# vector `nu` entry by entry.
function _keyed_row_arguments(rhs, site)
    dotted = _is_dotted_call(rhs)
    head = (Meta.isexpr(rhs, :call) || dotted) ? first(rhs.args) : nothing
    _symbol_in(head, (:MvNormalCholesky, :MvTDistCholesky)) || _keyed_refusal(site,
        "$(_keyed_law_name(rhs)) has no ReactiveKernels draw; the keyed form draws " *
        "`eachrow` blocks of `MvNormalCholesky` or `MvTDistCholesky` rows")
    student = head === :MvTDistCholesky
    takes = student ? "its degrees of freedom, a location and a factor" : "a location and a factor"
    args = dotted ? rhs.args[2].args : rhs.args[2:end]
    any(a -> Meta.isexpr(a, (:parameters, :kw)), args) && _keyed_refusal(site,
        "`$head` takes $takes by position in the keyed form")
    length(args) == (student ? 3 : 2) || _keyed_refusal(site, "`$head` takes $takes")
    dotted || return student, args
    wrapped(a, f) = Meta.isexpr(a, :call, 2) && a.args[1] === f
    location, factor = args[end-1:end]
    wrapped(location, :eachrow) || wrapped(location, :Ref) || _keyed_refusal(site,
        "a broadcast `$head` row law takes its locations as `eachrow(M)` or `Ref(mu)`")
    wrapped(factor, :Ref) || _keyed_refusal(site,
        "a broadcast `$head` row law takes one factor, `Ref(F)`")
    nu = Any[wrapped(a, :Ref) ? a.args[2] : a for a in args[1:end-2]]
    return student, Any[nu..., location.args[2], factor.args[2]]
end

# The definition drawing the `eachrow` block `st` of the matrix `name`, one
# key per row in `port`, retaining rows when `retained`, and whether its rows
# are Student-t ones.
function _keyed_rows_definition(st, name::Symbol, site::Symbol, port, retained::Bool)
    body = _unwrap_trivia(st)
    lhs, rhs = body.args[2], body.args[3]
    lhs.args[1] === :eachrow || _keyed_refusal(site,
        "the keyed form draws `eachrow` blocks, not `eachcol`")
    target = lhs.args[2]
    Meta.isexpr(target, :ref, 3) && target.args[1] === name || _keyed_refusal(site,
        "the keyed form draws `eachrow` of a declared matrix `$name[rows, columns]`")
    student, law = _keyed_row_arguments(rhs, site)
    lengths = Any[Expr(:call, :length, a) for a in target.args[2:3]]
    args = Any[port, _KEYED_POSITION, lengths..., law...]
    retained && append!(args, _keyed_retained_ports(site, student))
    helper = student ? (retained ? :_keyed_retained_mvt_rows : :_keyed_mvt_rows) :
        (retained ? :_keyed_retained_mvnormal_rows : :_keyed_mvnormal_rows)
    return Expr(:(=), name, Expr(:call, GlobalRef(@__MODULE__, helper), args...)), student
end

# The plates that enclose each statement, outermost first.
function _keyed_plates!(out::IdDict{Any,Any}, st, loops::Tuple)
    loop = _plate_loop(st)
    loop === nothing && return (out[st] = loops; out)
    foreach(s -> _keyed_plates!(out, s, (loops..., loop)), loop.args[2].args)
    return out
end

# The fitted program of a keyed lowering: `ast` with each generated `Normal`
# sample that the request's outputs read as a keyed definition, the generated
# definitions they read, and no other generated statement; the given values'
# definitions come first. Records the keyed sites and outputs in `request`.
# Returns the program and the generated names it keeps.
function _keyed_program(request::_KeyedRequest, roles, ast::Expr, source::_DrawSource)
    request.applied += 1
    paths = _scope_name_paths(source.scopes)
    outputs = _generated_outputs(source, request.selection)
    append!(request.outputs, outputs)
    statements = roles.statements
    writers = Dict{_ActivityKey,Vector{Int}}()
    for (k, s) in enumerate(statements)
        roles.generated[k] || continue
        foreach(o -> push!(get!(() -> Int[], writers, o), k), s.outputs)
    end
    # Every generated statement the outputs read, through any chain of values.
    needed = falses(length(statements))
    wanted = Set{Symbol}(outputs)
    queue = Int[k for (k, s) in enumerate(statements)
        if roles.generated[k] && any(o -> o isa Symbol && o in wanted, s.outputs)]
    followed = Set{_ActivityKey}()
    while !isempty(queue)
        k = pop!(queue)
        needed[k] && continue
        needed[k] = true
        for r in statements[k].reads
            r in followed && continue
            push!(followed, r)
            foreach(w -> needed[w] || push!(queue, w), get(writers, r, ()))
        end
    end
    plates = IdDict{Any,Any}()
    foreach(st -> _keyed_plates!(plates, st, ()), ast.args)
    replacement = IdDict{Any,Any}()
    given = Expr[]
    kept = Set{Symbol}()
    for (k, s) in enumerate(statements)
        roles.generated[k] || continue
        if !needed[k]
            replacement[s.raw] = nothing
            continue
        end
        foreach(o -> o isa Symbol && push!(kept, o), s.outputs)
        s.kind === :sample || continue
        name = only(o for o in s.outputs if o isa Symbol)
        site = _draw_site_name(paths, name)
        _scan_statement(s.raw) === nothing || _keyed_refusal(site,
            "the keyed form does not draw a recurrence's sites yet")
        loops = get(plates, s.raw, ())
        length(loops) <= 1 || _keyed_refusal(site,
            "the keyed form draws inside one `@plate`, not nested plates")
        lhs = _unwrap_trivia(s.raw).args[2]
        slices = Meta.isexpr(lhs, :call, 2) && _symbol_in(lhs.args[1], (:eachrow, :eachcol))
        retained = site in request.retained
        retained && !slices && throw(ArgumentError(
            "RetainedRows at `$site` needs a generated eachrow declaration"))
        slices && !isempty(loops) && _keyed_refusal(site,
            "the keyed form draws `eachrow` blocks outside plates")
        kind = slices ? :rows : isempty(loops) ? :site : :members
        port = _keyed_port(kind === :site ? "_rkppl_key_" :
            kind === :members ? "_rkppl_member_keys_" : "_rkppl_row_keys_", site)
        definition, student = slices ?
            _keyed_rows_definition(s.raw, name, site, port, retained) :
            (_keyed_definition(s.raw, name, site, port,
                kind === :members ? first(loops).args[1].args[1] : nothing), false)
        definitions = (port => kind === :site ? :_keyed_key : :_keyed_member_keys,
            (retained ? _keyed_retained_definitions(site, student) : ())...)
        for (p, _) in definitions
            _mentions_symbol(ast, p) && _sfail("keyed draw at `$site`: the internal name " *
                "$p is already used by the model")
        end
        replacement[s.raw] = definition
        push!(request.sites, (; site, name, port, kind, retained, student))
        for (p, f) in definitions
            push!(given, Expr(:(=), p, Expr(:call, GlobalRef(@__MODULE__, f))))
        end
    end
    _mentions_symbol(ast, _KEYED_POSITION) && _sfail("the keyed form's internal name " *
        "$(_KEYED_POSITION) is already used by the model")
    pushfirst!(given, Expr(:(=), _KEYED_POSITION,
        Expr(:call, GlobalRef(@__MODULE__, :_keyed_position))))
    fitted = _map_program(st -> haskey(replacement, st) ? replacement[st] : st, ast)
    return Expr(:block, given..., fitted.args...), kept
end

# ── The query ──────────────────────────────────────────────────────────

struct _KeyedDrawQuery{K}
    # The keyed binding: the same model, data and coordinates as the binding
    # the query was prepared from, with the selection's draws in its graph.
    plan::StructuralPlan
    built::NamedTuple
    prepared::K
    # The sites in key order.
    sites::Vector{_KeyedSite}
    # The generated quantities returned, by their graph names, and the author
    # paths of submodel locals among them.
    want::Tuple
    paths::Dict{Symbol,Tuple{Vararg{Symbol}}}
    # The program vectorized over posterior draws, for each set of retained
    # values that varies with them.
    batched::Dict{Tuple{Vararg{Symbol}},Any}
end

# The given values of a keyed entry, in the order the query and the C++ entry
# take them: the sites' keys, each retaining site's `RetainedRows` (values,
# rows, columns and a Student-t site's weights), then the position.
_keyed_have(sites) = (Symbol[s.port for s in sites]...,
    (p for s in sites if s.retained for p in _keyed_retained_ports(s))..., _KEYED_POSITION)
_keyed_have(q::_KeyedDrawQuery) = _keyed_have(q.sites)

"""
    keyed_sites(q) -> Vector{Pair{Symbol,Symbol}}

The sites a keyed generated query ([`prepare_generated`](@ref) with
`keyed = true`) draws, in the order its C++ entry takes their keys: each
`site => :site` takes one `Int64` key, each `site => :members`, a site
directly inside one `@plate`, takes a vector of `Int64` keys indexed by the
plate's index, and each `site => :rows`, an `eachrow` block of
`MvNormalCholesky` or `MvTDistCholesky` rows, takes a vector of `Int64` keys,
one per row.
`site` is the name `authored_roles` lists.
"""
keyed_sites(q::_KeyedDrawQuery) = [s.site => s.kind for s in q.sites]

function _prepare_keyed(plan::StructuralPlan, selection, with_logdensity::Bool, retained)
    with_logdensity && throw(ArgumentError("a keyed generated query has no " *
        "`with_logdensity`; the RNG form scores its draws"))
    isbound(plan) || _sfail("bind the model inputs before preparing a draw")
    src = plan.draw_source
    src === nothing && _sfail("native generation needs the sampling declarations of an authored RKPPL program")
    relower = src.relower
    relower === nothing && throw(ArgumentError("this binding has no keyed generated " *
        "query: lower the model with `lower_rkppl` or a model call"))
    # Refuse an unknown name before lowering again.
    _generated_outputs(src, selection, plan)
    request = _KeyedRequest(selection === nothing ? nothing : collect(Symbol, selection),
        unique!(collect(Symbol, retained)))
    # The keyed program names its generated values from its own source, so its
    # types never meet the fitted program's (`ReactiveKernels._kernel_gensym`).
    keyed = ReactiveKernels._with_kernel_names(
            Expr(:block, QuoteNode(:_rkppl_keyed), src.model)) do
        task_local_storage(_KEYED_LOWERING, request) do
            relower()
        end
    end::StructuralPlan
    request.applied == 1 || error("a keyed lowering rewrote $(request.applied) programs")
    for name in request.retained
        any(s -> s.site === name, request.sites) || throw(ArgumentError("RetainedRows at " *
            "`$name` needs a generated eachrow declaration that the query draws"))
    end
    # The same data, under the names the caller bound them by. A captured
    # callable is a typed port, not data: the keyed lowering has its own
    # (`_capture_arguments`), from the bindings it lowered with.
    frozen = plan.frozen
    ports = _capture_arguments(plan)
    columns = Dict{Symbol,Any}(k => v for (k, v) in pairs(entry_data(plan; derived = false))
        if !haskey(frozen.values, k) && !haskey(ports, k))
    bound = bind_data(keyed, columns; frozen, response_cell_ranks = _binding_cell_ranks(plan))
    built = build_kernel(bound)
    original = coordinate_names(assign_layout(plan))
    coordinate_names(built.layout) == original || error("the keyed program's coordinates " *
        "differ from the binding's")
    want = Tuple(request.outputs)
    have = (_query_have(bound)..., _keyed_have(request.sites)...)
    prepared = _prepare_cached(bound, built.spec; have, want, bound = _query_bound(bound))
    return _KeyedDrawQuery(bound, built, prepared, request.sites, want,
        _scope_name_paths(src.scopes), Dict{Tuple{Vararg{Symbol}},Any}())
end

_keyed_value(s, keys) = haskey(keys, s.site) ? keys[s.site] : throw(ArgumentError(
    "the keyed query needs a key for `$(s.site)`" * _keyed_per(s)))
_keyed_per(s) = s.kind === :members ? ", one per member" : s.kind === :rows ? ", one per row" : ""
_keyed_argument(s, key::Integer) = s.kind === :site ? Int64(key) : throw(ArgumentError(
    "`$(s.site)` is drawn per " * (s.kind === :members ? "member of its plate" : "row") *
    ": give a vector of keys"))
_keyed_argument(s, keys::AbstractVector{<:Integer}) = s.kind === :site ?
    throw(ArgumentError("`$(s.site)` is drawn once: give one key")) : Vector{Int64}(keys)
_keyed_argument(s, key) = throw(ArgumentError("the key of `$(s.site)` is an integer" *
    (s.kind === :members ? " per member" : s.kind === :rows ? " per row" : "") *
    ", got $(typeof(key))"))

# A retaining site's `RetainedRows` as the entry takes it: the values, the row
# map with 0 for a new row, the retained columns and a Student-t site's weights.
# Without weights a Student-t site passes ones, which the program reads for no
# row: that takes a call that retains no row in part.
function _keyed_retained_argument(s, r)
    r isa RetainedRows || throw(ArgumentError("the keyed query retains rows of " *
        "`$(s.site)`: give a `RetainedRows`, got $(typeof(r))"))
    s.student || r.weights === nothing ||
        throw(ArgumentError("RetainedRows weights apply only to Student-t rows"))
    index(i) = i isa Integer && !(i isa Bool) && i >= 1
    all(i -> ismissing(i) || index(i), r.rows) || throw(ArgumentError(
        "RetainedRows row indices must name fitted rows or be missing"))
    all(index, r.columns) || throw(ArgumentError("RetainedRows column indices are positive integers"))
    r.values isa AbstractMatrix{<:Real} || throw(ArgumentError(
        "RetainedRows values at `$(s.site)` are a real matrix"))
    args = Any[Matrix{Float64}(r.values), Int64[ismissing(i) ? 0 : Int64(i) for i in r.rows],
        Vector{Int64}(r.columns)]
    s.student || return args
    fitted, width = size(r.values)
    if r.weights === nothing
        0 < length(r.columns) < width && !all(ismissing, r.rows) && throw(ArgumentError(
            "partially retained Student-t rows need fitted variance weights: give " *
            "`$(s.site)`'s RetainedRows its `weights`"))
        return push!(args, ones(fitted))
    end
    r.weights isa AbstractVector{<:Real} && length(r.weights) == fitted ||
        throw(DimensionMismatch("RetainedRows needs one weight per fitted row"))
    return push!(args, Vector{Float64}(r.weights))
end
# For draws batched over the columns of `U`: one `RetainedRows` for all, or a
# vector of them, one per column, each input stacked along a trailing axis.
function _keyed_retained_argument(s, r::AbstractVector, draws::Integer)
    length(r) == draws || throw(DimensionMismatch("the keyed query takes one " *
        "RetainedRows per column of draws at `$(s.site)`: $draws columns, $(length(r)) RetainedRows"))
    draws > 0 || throw(ArgumentError("the keyed query stacks RetainedRows at `$(s.site)` " *
        "over at least one column of draws"))
    parts = [_keyed_retained_argument(s, x) for x in r]
    for k in eachindex(first(parts))
        allequal(size(p[k]) for p in parts) || throw(DimensionMismatch("the RetainedRows " *
            "at `$(s.site)` of every column of draws have the same sizes"))
    end
    return Any[stack(p[k] for p in parts) for k in eachindex(first(parts))]
end
_keyed_retained_argument(s, r, draws::Integer) = _keyed_retained_argument(s, r)

# The given values after `unconstrained`, as `_keyed_have` orders them but the
# position, and the retaining sites' ports that vary over `draws` columns.
function _keyed_arguments(q, keys, retained, draws = nothing)
    for name in _keyed_names(retained)
        any(s -> s.site === name && s.retained, q.sites) || throw(ArgumentError(
            "RetainedRows at `$name`: this query does not retain its rows; prepare it with " *
            "`retained = (:$name,)`"))
    end
    args = Any[_keyed_argument(s, _keyed_value(s, keys)) for s in q.sites]
    varying = Symbol[]
    for s in q.sites
        s.retained || continue
        haskey(retained, s.site) || throw(ArgumentError("the keyed query retains rows of " *
            "`$(s.site)`: give its `RetainedRows` in `retained`"))
        r = retained[s.site]
        append!(args, draws === nothing ? _keyed_retained_argument(s, r) :
            _keyed_retained_argument(s, r, draws))
        draws !== nothing && r isa AbstractVector && append!(varying, _keyed_retained_ports(s))
    end
    return args, varying
end
_keyed_names(x::NamedTuple) = keys(x)
_keyed_names(x::AbstractDict) = keys(x)
_keyed_names(x) = throw(ArgumentError("`retained` maps site names to `RetainedRows`, got $(typeof(x))"))

function _keyed_result(q::_KeyedDrawQuery, values)
    flat = values isa NamedTuple ? values : NamedTuple{q.want}(values isa Tuple ? values : (values,))
    return isempty(q.paths) ? flat :
        _scope_namedtuple(Any[(get(q.paths, n, (n,)), v) for (n, v) in pairs(flat)])
end

function (q::_KeyedDrawQuery)(u::AbstractVector{<:Real}, keys, position::Integer;
        retained = (;))
    args, _ = _keyed_arguments(q, keys, retained)
    values = q.prepared(Vector{Float64}(u), args..., Int64(position))
    return _keyed_result(q, values)
end

# ── Entry kernel and C++ ──────────────────────────────────────────────
# A keyed query's entry is the cut of its program at the keys and the
# position (`have`): it takes `unconstrained`, the data and what the data
# entry prepares, then the keys in `keyed_sites` order, each retaining site's
# values, rows, columns and Student-t weights, and the position.

_keyed_wants(q::_KeyedDrawQuery) =
    NamedTuple{Tuple(_keyed_port("", _draw_site_name(q.paths, n)) for n in q.want)}(q.want)

"""
    entry_kernel(q) -> KernelSpec

The graph for one draw of a keyed generated query (`prepare_generated` with
`keyed = true`). Call it from a kernel or with `prepare`. Pass the packed
unconstrained vector, each value of `entry_data(q)` separately in order,
the keys in [`keyed_sites`](@ref) order, any retained row inputs and the
absolute draw position. These are the arguments of `cpp_entry(q)` in Julia.
One selection returns its value directly. Several return their values in
the query's output order, with no submodel nesting.

For `z[1:n, 1:2] .~ Normal.(0, 1)` alone, call the kernel as
`k(u, n, key, position)`. See [`entry_signature`](@ref) for the port names
and input types, including for dotted sites.
"""
entry_kernel(q::_KeyedDrawQuery) =
    _entry_kernel(q.built, q.plan, _keyed_wants(q), _keyed_have(q), nothing)

"""
    entry_signature(q) -> NamedTuple

The ordered ports of [`entry_kernel`](@ref) for one keyed draw. `inputs`
maps input ports to Julia types, starting with `unconstrained`. Pass it as
`types` to `cpp_entry` on the kernel. The other fields identify the ports
without requiring a caller to construct their names:

- `data` maps each field of `entry_data(q)` to its input port.
- `keys` maps each authored site in `keyed_sites(q)` to its key port.
- `retained` maps each retaining site to a tuple of input ports for its
  values, row map (0 for a new row), columns and, for Student-t rows, weights.
- `position` names the final input, the absolute draw position.
- `outputs` maps the selected authored names to result ports in order.

For a submodel site use its full name, e.g. `s.keys[Symbol("g.z")]` for
`s = entry_signature(q)`.
"""
function entry_signature(q::_KeyedDrawQuery)
    ReactiveKernels._translate_in_latest_world(NamedTuple) do
        built, split, inputs = _entry_split(q.built, q.plan, "entry_signature")
        want = _keyed_wants(q)
        given = _entry_given(split.varying, inputs, split.prepared, want, _keyed_have(q))
        _, have, wants, p = _entry_selection(q.plan, split, inputs, want, given)
        types = _entry_input_types(built, q.plan, split, have, given, p)
        (; inputs = NamedTuple{have}(Tuple(types)),
           data = (; _entry_fields(inputs, have, given)...),
           keys = (; (s.site => s.port for s in q.sites)...),
           retained = (; (s.site => _keyed_retained_ports(s) for s in q.sites if s.retained)...),
           position = _KEYED_POSITION,
           outputs = (; (_draw_site_name(q.paths, n) => port
                         for (n, (port, _)) in zip(q.want, wants))...))
    end
end

ReactiveKernels.cpp_source(q::_KeyedDrawQuery; name = :generated, runtime = :portable) =
    ReactiveKernels.cpp_source(q.built, q.plan; want = _keyed_wants(q), name, runtime,
        have = _keyed_have(q))
ReactiveKernels.cpp_header(q::_KeyedDrawQuery; kwargs...) =
    ReactiveKernels.cpp_header(ReactiveKernels.cpp_source(q; kwargs...))
ReactiveKernels.cpp_entry(q::_KeyedDrawQuery; name = :generated) =
    ReactiveKernels.cpp_entry(q.built, q.plan; want = _keyed_wants(q), name,
        have = _keyed_have(q))
entry_data(q::_KeyedDrawQuery; kwargs...) = entry_data(q.built, q.plan; kwargs...)

# ── JAX ────────────────────────────────────────────────────────────────
# A keyed query's JAX module is the same cut in Python: `prepare_data` from
# the raw data, then `generated(unconstrained, <keyed_sites' keys>, <retained
# values, rows, columns and weights>, position, **prepared)`.

"""
    jax_source(q; doc = nothing) -> JAXSource

The JAX module of the keyed generated query `q` ([`prepare_generated`](@ref)
with `keyed = true`). `prepare_data(**raw)` prepares the data as for
`jax_source(built, plan)`. `generated(u, given..., **prepared)` returns a
dict of the values `q` returns, nested by submodel as `q`'s named tuple is.
`given` is the keys in [`keyed_sites`](@ref) order, `Int64` scalars or
vectors, then each retaining site's values, row map (0 for a new row),
columns and, for Student-t rows, weights, then the position. The constant
`KEYED_SITES` lists the sites and their kinds in that order. A plate member
site of ragged lengths, such as
`w[i] .~ Normal.(m[i], 1)`, returns its members as the rows of a padded
matrix, with their lengths under `w_lengths`. The draws are ReactiveKernels'
counter-based ones, equal to `q`'s to rounding. The module needs JAX's
64-bit mode, which it turns on.

JAX traces each draw at a static length: a site's length is an input's
length, a literal, or what `prepare_data` computes from the data. A site
whose length the program computes at run time, such as from a parameter,
has no JAX translation, and is refused by name.
"""
function ReactiveKernels.jax_source(q::_KeyedDrawQuery; doc = nothing)
    entries = _keyed_jax_entries(q, q.want)
    ReactiveKernels._translate_in_latest_world(ReactiveKernels.JAXSource) do
        try
            _keyed_jax_module(q, entries, doc)
        catch e
            e isa ReactiveKernels.JAXEmissionError || rethrow()
            # Name the sites that fail on their own. Keep the backend's
            # reason: even a statically sized draw can have an unsupported
            # output representation.
            failing = [s for s in q.sites if !_keyed_jax_translates(q, s.name)]
            isempty(failing) && rethrow()
            throw(ReactiveKernels.JAXEmissionError("keyed draw at " *
                join(("`" * string(s.site) * "`" for s in failing), ", ") * ": " * e.message *
                ". For draws whose length the program computes at run time, use " *
                "`cpp_source(q)` or the native query. JAX draws only at a static length."))
        end
    end
end

_keyed_jax_module(q, entries, doc) = ReactiveKernels._jax_with_float_type(Float64) do
    _jax_module_of(q.built, q.plan; values = (), doc, float_type = Float64,
        cut = _keyed_have(q), entries)
end

function _keyed_jax_translates(q, name)
    try
        _keyed_jax_module(q, _keyed_jax_entries(q, (name,)), nothing)
        true
    catch e
        e isa ReactiveKernels.JAXEmissionError || rethrow()
        false
    end
end

# The `generated` function of the values `want` (graph names), nested by
# author path as the native query returns them, with its docstring and the
# module's `KEYED_SITES`.
function _keyed_jax_entries(q, want)
    wants = _scope_namedtuple(Any[(get(q.paths, n, (n,)), n) for n in want])
    docs(over) = (generated = "The keyed generated quantities" * over *
        " Returns a dict of the values, a submodel's nested under its name. Entry `j` " *
        "(column-major, from 1) of a `Normal` site is `location + scale * z`, `z` the " *
        "standard normal at counter `j - 1` of `random_fold(key, position)`; each plate " *
        "member and each `eachrow` row draws from its own key, a row as " *
        "`location + factor * z` with `z` at counters `0:k-1`, and a Student-t row with " *
        "its deviation times `sqrt((nu / 2) / g)`, `g` the Gamma(`nu / 2`, 1) draw at counter `k`.",)
    given = " `given` is the keys of `KEYED_SITES`' sites in order (an `Int64`, or a " *
        "vector of them for a site of kind `members` or `rows`), then each retaining " *
        "site's values, row map, columns and Student-t weights, then the position; " *
        "`INPUTS` names them."
    (functions = (generated = wants,), docs, given,
     constants = (KEYED_SITES = [String(s.site) => String(s.kind) for s in q.sites],))
end

# Posterior draws as the columns of `U`, each at its own position: the
# program vectorized over the coordinates, the position and the retained
# rows given per draw, once per such set of ports.
function (q::_KeyedDrawQuery)(U::AbstractMatrix{<:Real}, keys,
        positions::AbstractVector{<:Integer}; retained = (;))
    size(U, 2) == length(positions) || throw(DimensionMismatch("the keyed query takes " *
        "one position per column of draws: $(size(U, 2)) columns, $(length(positions)) positions"))
    args, varying = _keyed_arguments(q, keys, retained, size(U, 2))
    batch = get!(q.batched, Tuple(varying)) do
        ReactiveKernels.vectorize(q.prepared; batched = (:unconstrained, varying..., _KEYED_POSITION))
    end
    values = batch(Matrix{Float64}(U), args..., Vector{Int64}(positions))
    return _keyed_result(q, values)
end
