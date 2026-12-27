# Vector-valued constructor arguments retain their Julia broadcast boundary.
# Reuse the whole-event density path for observed built-in laws, independently
# of whether their arguments are data, definitions, or sampled values.

# Expression-only normalization for a constructor known to return one law.
# Cells and scans can use it for latent as well as observed statements: it
# never rewrites to LogDensity or changes `~` into `.~`. An outer Ref shares
# a law only in a broadcasting statement; a Ref operand shares its value
# inside a dotted constructor in either statement role.
function _shared_vector_constructor(rhs; broadcast::Bool=false)
    heads = (:Categorical, :MvNormal, :MvNormalCholesky, :Dirichlet)
    if broadcast && _is_ref_call(rhs)
        inner = _shared_vector_constructor(rhs.args[2])
        Meta.isexpr(inner, :call) && !isempty(inner.args) &&
            _symbol_in(inner.args[1], heads) && return inner
        return rhs
    end
    _is_dotted_call(rhs) && _symbol_in(rhs.args[1], heads) || return rhs
    args = rhs.args[2].args
    all(a -> a isa Number || _is_ref_call(a), args) || return rhs
    return Expr(:call, rhs.args[1],
        (a isa Number ? a : a.args[2] for a in args)...)
end

function _vector_observation_rhs(rhs; broadcast::Bool, simplex_parameters=Set{Symbol}(),
        count_columns::Bool=false)
    rhs = _shared_vector_constructor(rhs; broadcast)
    if _is_ref_call(rhs)
        # Ref shares the resulting law, not each of its constructor inputs.
        # Only a plain constructor is necessarily one law here.
        (!broadcast || _is_dotted_call(rhs.args[2])) && return nothing
        return _vector_observation_rhs(rhs.args[2]; broadcast, simplex_parameters,
            count_columns)
    end
    dotted = _is_dotted_call(rhs)
    (dotted || Meta.isexpr(rhs, :call)) && !isempty(rhs.args) || return nothing
    head = rhs.args[1]
    _symbol_in(head, (:Categorical, :MvNormal, :MvNormalCholesky, :Multinomial,
        :ChineseRestaurantProcess)) || return nothing
    args = dotted ? rhs.args[2].args : rhs.args[2:end]
    law = GlobalRef(@__MODULE__, :LogDensity)
    head === :Multinomial && return _multinomial_observation_rhs(law, args;
        dotted, broadcast, simplex_parameters, count_columns)
    head === :ChineseRestaurantProcess && return _crp_observation_rhs(law, args;
        dotted, broadcast)
    if _symbol_in(head, (:MvNormal, :MvNormalCholesky)) && !dotted
        constructor = head === :MvNormal ? :_ppl_mvnormal_observation :
            :_ppl_mvnormal_cholesky_observation
        # This constructor is a shared argument to the outer density, so it
        # runs before the observation plate, including an empty plate. The
        # matrix is factored by a call of its own, which reads no mean.
        if length(args) == 2 && !any(a -> Meta.isexpr(a, (:parameters, :kw, :...)), args)
            factored = head === :MvNormal ? :_ppl_factored_covariance :
                :_ppl_factored_cholesky
            args = Any[args[1], Expr(:call, GlobalRef(@__MODULE__, factored), args[2])]
        end
        constructed = Expr(:call, GlobalRef(@__MODULE__, constructor), args...)
        return Expr(:call, law, GlobalRef(@__MODULE__, :_ppl_preconstructed_logdensity), constructed)
    end
    if head === :Categorical && !dotted
        # Construct and check a shared law before iterating its observations,
        # including an empty observation collection. Ref(p) makes the dotted
        # constructor scalar; it never iterates the entries of p.
        # Retain the existing simplex-response metadata and predictive path.
        # Explicit Ref spells the same shared law on that path.
        if broadcast && length(args) == 1 && only(args) in simplex_parameters
            return Expr(:call, :Categorical, args...)
        end
        probabilities = Expr(:call, GlobalRef(@__MODULE__, :_ppl_categorical_probabilities), args...)
        return Expr(:call, law, GlobalRef(@__MODULE__, :_ppl_categorical_logdensity), probabilities)
    end
    if head === :Categorical
        # Materialize the constructor broadcast before broadcasting its laws
        # over observations. Scalar-valued arguments construct one checked law
        # even when the observations are empty; empty arrays construct none.
        probabilities = Expr(:call,
            GlobalRef(@__MODULE__, :_ppl_categorical_broadcast_probabilities), args...)
        return Expr(:., law, Expr(:tuple,
            GlobalRef(@__MODULE__, :_ppl_categorical_logdensity), probabilities))
    end
    density = head === :MvNormal ? :_ppl_mvnormal_logdensity :
        :_ppl_mvnormal_cholesky_logdensity
    f = GlobalRef(@__MODULE__, density)
    return dotted ? Expr(:., law, Expr(:tuple, f, args...)) :
        Expr(:call, law, f, args...)
end

# Observed Multinomial counts take RK's owned `multinomial` law, whose graph
# composes in the observation plate: rows of a count matrix
# (`eachrow(C) .~ Multinomial.(N, Ref(p))`), count columns, and a whole count
# vector (`c ~ Multinomial(N, p)`), with probabilities that are data, a
# definition, a sampled simplex or computed in the statement. The structural
# shared-simplex response keeps count columns over a declared Dirichlet
# simplex, `eachrow(hcat(c1, ...)) .~ Multinomial.(N, Ref(s))`, with its
# simplex metadata and prediction.
const _MULTINOMIAL_LOGDENSITY =
    GlobalRef(DistributionKernelSources, :multinomial_logdensity)

function _multinomial_observation_rhs(law, args; dotted::Bool, broadcast::Bool,
        simplex_parameters, count_columns::Bool)
    dotted && broadcast && count_columns && length(args) == 2 &&
        _is_ref_call(args[2]) && args[2].args[2] isa Symbol &&
        args[2].args[2] in simplex_parameters && return nothing
    length(args) == 2 && !any(a -> Meta.isexpr(a, (:parameters, :kw)), args) ||
        _sfail("`Multinomial` takes the trials and one probability vector: " *
            "observe count rows with `eachrow(C) .~ Multinomial.(N, Ref(p))`, " *
            "count columns with `eachrow(hcat(c1, c2, ...)) .~ " *
            "Multinomial.(N, Ref(p))` and one count vector with " *
            "`c ~ Multinomial(N, p)`; got $(length(args)) argument(s)")
    dotted && return Expr(:., law, Expr(:tuple, _MULTINOMIAL_LOGDENSITY, args...))
    # One law. Under `.~` every observed count vector shares it, as Julia
    # broadcasts a distribution as a scalar: its arguments are spelled
    # shared, `Ref(a)`, as an authored dotted call shares them.
    broadcast && return Expr(:., law, Expr(:tuple, _MULTINOMIAL_LOGDENSITY,
        (Expr(:call, :Ref, a) for a in args)...))
    return Expr(:call, law, _MULTINOMIAL_LOGDENSITY, args...)
end

# Observed ChineseRestaurantProcess partitions take RK's owned
# `chinese_restaurant_process` law, whose graph composes directly so native
# Enzyme, JAX, C++ and JS evaluate it without a `sampling_logdensity` callback.
const _CRP_LOGDENSITY =
    GlobalRef(DistributionKernelSources, :chinese_restaurant_process_logdensity)

function _crp_observation_rhs(law, args; dotted::Bool, broadcast::Bool)
    length(args) == 2 && !any(a -> Meta.isexpr(a, (:parameters, :kw)), args) ||
        _sfail("`ChineseRestaurantProcess` takes the concentration and the " *
            "number of observations: `z ~ ChineseRestaurantProcess(alpha, n)`; " *
            "got $(length(args)) argument(s)")
    dotted && return Expr(:., law, Expr(:tuple, _CRP_LOGDENSITY, args...))
    broadcast && return Expr(:., law, Expr(:tuple, _CRP_LOGDENSITY,
        (Expr(:call, :Ref, a) for a in args)...))
    return Expr(:call, law, _CRP_LOGDENSITY, args...)
end

_ppl_categorical_probabilities(n::Integer) =
    DistributionKernelSources._checked_categorical_probabilities(n)
_ppl_categorical_probabilities(p::Real) =
    DistributionKernelSources._checked_categorical_probabilities(p)
_ppl_categorical_probabilities(p::Real, ps::Real...) =
    DistributionKernelSources._checked_categorical_probabilities([p, ps...])

function _is_mv_ref_expr(x)
    Meta.isexpr(x, :call, 2) || return false
    h = x.args[1]
    h === :Ref && return true
    h isa GlobalRef && isdefined(h.mod, h.name) && isconst(h.mod, h.name) &&
        getglobal(h.mod, h.name) === Ref && return true
    return false
end

@inline _ppl_preconstructed_logdensity(value, law) = sampling_logdensity(law, value)

# One multivariate normal law for every observation: its mean and the factor of
# its matrix, both checked where the law is made. So its density cannot fail, and
# it calls the function without those checks: `_ppl_preconstructed_logdensity`
# stays outside `_fallible_entries`.
struct _PreparedMvNormalLaw{M<:AbstractVector,P<:_PreparedMvNormalFactor}
    mean::M
    factor::P
end
@traceable @inline _ppl_preconstructed_logdensity(value, law::_PreparedMvNormalLaw) =
    _ppl_mvnormal_prepared_logdensity("MvNormalCholesky", "factor", value, law.mean, law.factor)

# The matrix of one shared law beside its factor. Factoring reads the matrix
# alone, so partial evaluation does it once per binding for a data matrix. A
# value that is no matrix is returned as it is, for the constructor to refuse.
struct _FactoredMvNormalMatrix{S<:AbstractMatrix,P<:_PreparedMvNormalFactor}
    matrix::S
    factor::P
end
@traceable _factored_mvnormal_matrix(S, cholesky::Val) = _FactoredMvNormalMatrix(S,
    _try_prepare_mvnormal_factor(S, size(S, 1), cholesky))
@traceable _ppl_factored_covariance(S::AbstractMatrix{<:Real}) = _factored_mvnormal_matrix(S, Val(false))
_ppl_factored_covariance(S) = S
@traceable _ppl_factored_cholesky(F::AbstractMatrix{<:Real}) = _factored_mvnormal_matrix(F, Val(true))
_ppl_factored_cholesky(F) = F

@traceable @inline function _factored_mvnormal_observation(mu, S::_FactoredMvNormalMatrix, cholesky::Val)
    k = length(mu)
    if !(S.factor.ready && size(S.factor.G, 1) == k)
        _throw_unprepared_mvnormal(S.matrix, k, cholesky)
    end
    return _PreparedMvNormalLaw(mu, S.factor)
end
@traceable _ppl_mvnormal_observation(mu::AbstractVector{<:Real}, S::_FactoredMvNormalMatrix) =
    _factored_mvnormal_observation(mu, S, Val(false))
@traceable _ppl_mvnormal_cholesky_observation(mu::AbstractVector{<:Real}, F::_FactoredMvNormalMatrix) =
    _factored_mvnormal_observation(mu, F, Val(true))
# A constructor call whose arguments are not two plain ones (a splat) passes the
# matrix itself.
_ppl_mvnormal_observation(mu::AbstractVector{<:Real}, S::AbstractMatrix{<:Real}) =
    _ppl_mvnormal_observation(mu, _ppl_factored_covariance(S))
_ppl_mvnormal_cholesky_observation(mu::AbstractVector{<:Real}, F::AbstractMatrix{<:Real}) =
    _ppl_mvnormal_cholesky_observation(mu, _ppl_factored_cholesky(F))
_ppl_mvnormal_observation(mu, S) = throw(ArgumentError(
    "MvNormal needs a numeric mean vector and covariance matrix"))
_ppl_mvnormal_cholesky_observation(mu, F) = throw(ArgumentError(
    "MvNormalCholesky needs a numeric mean vector and lower Cholesky factor"))

# Extract only broadcast axes and element vector width from a mean lane so
# active floating-point mean entries never flow into covariance preparation.
# Width codes: `>= 0` = element vector length, `-1` = non-vector element,
# `-2` = empty collection (no active element to inspect).
@inline _mv_active_width(x::Base.RowSlices, present) = size(parent(x), 2)
@inline _mv_active_width(x::Base.ColumnSlices, present) = size(parent(x), 1)
@inline _mv_active_width(x::AbstractArray{<:Number}, present) = -1
@inline _mv_active_width(x::Number, present) = -1
@inline _mv_active_width(x::Base.RefValue{<:AbstractVector}, present) = length(x[])
@inline _mv_active_width(x::Base.RefValue, present) = -1
function _mv_active_width(x::AbstractArray, present)
    isempty(x) && return -2
    if present !== nothing && axes(x) == axes(present)
        idx = findfirst(present)
        idx === nothing && return -2
        v = x[idx]
        return v isa AbstractVector ? length(v) : -1
    end
    v = first(x)
    return v isa AbstractVector ? length(v) : -1
end
_mv_active_width(x, present) = x isa AbstractVector ? length(x) : -1

@inline _ppl_broadcast_shape_and_width(mu) =
    (axes(Base.broadcastable(mu)), _mv_active_width(mu, nothing))
@inline _ppl_broadcast_shape_and_width(mu, present) =
    (axes(Base.broadcastable(mu)), _mv_active_width(mu, present))
@inline _ppl_shared_shape_and_width(mu) =
    ((), mu isa AbstractVector ? length(mu) : -1)
@inline _ppl_broadcast_present_info(present) =
    (axes(Base.broadcastable(present)), any(present))

@inline function _mv_has_active_cell(bshape::Tuple, pres_info)
    any(isempty, bshape) && return false
    pres_info === nothing && return true
    return pres_info[2]
end

@noinline _broadcast_mvnormal_shape_error(family, matrix) =
    throw(ArgumentError("$family observes one vector per cell from a mean " *
        "vector and a $matrix (bind the response as one vector per index)"))

# A covariance or Cholesky factor every cell shares is prepared outside the
# observation plate in two steps, so that a data matrix is factored once per
# binding (snag `data-factor-inve-fecbbcfa`):
#
# - `_ppl_factor_*` factors the matrix. It reads the observations, the matrix
#   and the presence mask. Partial evaluation runs it once per binding where
#   those are data, whatever the mean reads.
# - `_ppl_prepare_*` checks the mean's shape against them and raises the error
#   of a matrix that has no factor. It runs in every evaluation whose mean is
#   computed from parameters, and only passes the factor on.
#
# Both receive pure-integer `(axes, width)` tuples of the observations and means
# (and optional `(axes, has_any)` of a presence mask), so no `RowSlices` or array
# pointer enters them alongside active parameters. When the broadcast domain is
# empty (or every lane is absent), the matrix is not checked and the prepared
# factor is not `ready`, matching Julia's dotted constructor semantics
# (`MvNormal.(eachrow(M), Ref(S))` constructs zero laws on zero rows).

# Whether the broadcast over `lanes`' axes, and the presence mask's, has a cell.
_mv_active(lanes, pres_info) = _mv_has_active_cell(
    Base.Broadcast.broadcast_shape(lanes..., (pres_info === nothing ? () : (pres_info[1],))...),
    pres_info)

# The axes and the one matrix of a covariance argument that every cell shares:
# a matrix or a `Ref` of one, or an array holding one. An array of any other
# length has a matrix per cell, which the cell factors.
@inline _shared_mvnormal_axes(S::AbstractMatrix{<:Real}) = ()
@inline _shared_mvnormal_axes(S::Base.RefValue) = ()
@inline _shared_mvnormal_axes(S::AbstractArray{<:AbstractMatrix}) = axes(S)
@inline _shared_mvnormal_matrix(S::AbstractMatrix{<:Real}) = S
@inline _shared_mvnormal_matrix(S::Base.RefValue) = S[]
@inline _shared_mvnormal_matrix(S::AbstractArray{<:AbstractMatrix}) = first(S)
@inline _mvnormal_matrix_shared(S) = true
@inline _mvnormal_matrix_shared(S::AbstractArray{<:AbstractMatrix}) = length(S) == 1
@inline _mvnormal_matrix_eltype(S::AbstractMatrix{<:Real}) = eltype(S)
@inline _mvnormal_matrix_eltype(S) = eltype(eltype(S))

const _MvNormalMatrixLane = Union{Base.RefValue{<:AbstractMatrix{<:Real}},
    AbstractArray{<:AbstractMatrix{<:Real}}}

function _factor_mvnormal_shared(obs_sw::Tuple, S, pres_info, cholesky::Val)
    _mvnormal_matrix_shared(S) &&
        _mv_active((first(obs_sw), _shared_mvnormal_axes(S)), pres_info) ||
        return _empty_prepared_mvnormal_factor(_mvnormal_matrix_eltype(S))
    return _try_prepare_mvnormal_factor(_shared_mvnormal_matrix(S), last(obs_sw), cholesky)
end

@inline function _prepare_mvnormal_shared(obs_sw::Tuple, mu_sw::Tuple, S,
        factor::_PreparedMvNormalFactor, pres_info, cholesky::Val)
    _mv_active((first(obs_sw), first(mu_sw), _shared_mvnormal_axes(S)), pres_info) &&
        _mvnormal_matrix_shared(S) ||
        return _PreparedMvNormalFactor(factor.G, factor.logdet, false)
    _check_mvnormal_shared(last(obs_sw), last(mu_sw), _shared_mvnormal_matrix(S), factor, cholesky)
    return factor
end

# The one matrix every cell reads, for observations and means of the given
# widths: the widths, its size, and whether it has a factor, in this order.
@inline function _check_mvnormal_shared(obs_width, mu_width, S, factor,
        ::Val{cholesky}) where {cholesky}
    family = cholesky ? "MvNormalCholesky" : "MvNormal"
    matrix = cholesky ? "factor" : "covariance"
    (obs_width < 0 || mu_width < 0) &&
        _broadcast_mvnormal_shape_error(family,
            cholesky ? "lower Cholesky factor" : "covariance matrix")
    mu_width == obs_width || throw(DimensionMismatch("$family observes a vector of " *
        "length $obs_width, but its mean has length $mu_width"))
    size(S) == (obs_width, obs_width) || throw(DimensionMismatch("$family observes a vector of " *
        "length $obs_width, but its $matrix has size $(size(S))"))
    factor.ready || _throw_unprepared_mvnormal(S, obs_width, Val(cholesky))
    return nothing
end

# `Ref(S)`: the program reads the matrix itself. A value that is no numeric
# matrix has no factor and stays as it is, for the cell's density to refuse.
_ppl_factor_mvnormal_shared(obs_sw::Tuple, S::AbstractMatrix{<:Real}, pres_info = nothing) =
    _factor_mvnormal_shared(obs_sw, S, pres_info, Val(false))
_ppl_factor_mvnormal_shared(obs_sw::Tuple, S, pres_info = nothing) = nothing
_ppl_factor_mvnormal_cholesky_shared(obs_sw::Tuple, F::AbstractMatrix{<:Real},
        pres_info = nothing) =
    _factor_mvnormal_shared(obs_sw, F, pres_info, Val(true))
_ppl_factor_mvnormal_cholesky_shared(obs_sw::Tuple, F, pres_info = nothing) = nothing

@inline _ppl_prepare_mvnormal_shared(obs_sw::Tuple, mu_sw::Tuple, S::AbstractMatrix{<:Real},
        factor, pres_info = nothing) =
    _prepare_mvnormal_shared(obs_sw, mu_sw, S, factor, pres_info, Val(false))
_ppl_prepare_mvnormal_shared(obs_sw::Tuple, mu_sw::Tuple, S, factor, pres_info = nothing) = S
@inline _ppl_prepare_mvnormal_cholesky_shared(obs_sw::Tuple, mu_sw::Tuple,
        F::AbstractMatrix{<:Real}, factor, pres_info = nothing) =
    _prepare_mvnormal_shared(obs_sw, mu_sw, F, factor, pres_info, Val(true))
_ppl_prepare_mvnormal_cholesky_shared(obs_sw::Tuple, mu_sw::Tuple, F, factor,
        pres_info = nothing) = F

# A covariance argument that broadcasts: the program reads the whole argument.
_ppl_factor_mvnormal_broadcast_cov(obs_sw::Tuple, cov::_MvNormalMatrixLane,
        pres_info = nothing) =
    _factor_mvnormal_shared(obs_sw, cov, pres_info, Val(false))
_ppl_factor_mvnormal_broadcast_cov(obs_sw::Tuple, cov, pres_info = nothing) =
    _empty_prepared_mvnormal_factor(Float64)
_ppl_factor_mvnormal_cholesky_broadcast_cov(obs_sw::Tuple, cov::_MvNormalMatrixLane,
        pres_info = nothing) =
    _factor_mvnormal_shared(obs_sw, cov, pres_info, Val(true))
_ppl_factor_mvnormal_cholesky_broadcast_cov(obs_sw::Tuple, cov, pres_info = nothing) =
    _empty_prepared_mvnormal_factor(Float64)

@inline _ppl_prepare_mvnormal_broadcast_cov(obs_sw::Tuple, mu_sw::Tuple,
        cov::_MvNormalMatrixLane, factor, pres_info = nothing) =
    _prepare_mvnormal_shared(obs_sw, mu_sw, cov, factor, pres_info, Val(false))
_ppl_prepare_mvnormal_broadcast_cov(obs_sw::Tuple, mu_sw::Tuple, cov, factor,
        pres_info = nothing) = factor
@inline _ppl_prepare_mvnormal_cholesky_broadcast_cov(obs_sw::Tuple, mu_sw::Tuple,
        cov::_MvNormalMatrixLane, factor, pres_info = nothing) =
    _prepare_mvnormal_shared(obs_sw, mu_sw, cov, factor, pres_info, Val(true))
_ppl_prepare_mvnormal_cholesky_broadcast_cov(obs_sw::Tuple, mu_sw::Tuple, cov, factor,
        pres_info = nothing) = factor

# This is the constructor broadcast itself. A vector of numeric probabilities
# therefore calls Categorical on numbers; it cannot silently become one law.
function _ppl_categorical_broadcast_probabilities(args...)
    probabilities = _ppl_categorical_probabilities.(args...)
    # A broadcast over numbers constructs one law. Keep its probability
    # vector scalar to the subsequent broadcast over declared variates.
    return probabilities isa AbstractVector{<:Real} ? Ref(probabilities) : probabilities
end
_categorical_broadcast_argument(a) = Meta.isexpr(a, :call) && length(a.args) >= 2 &&
    a.args[1] === GlobalRef(@__MODULE__, :_ppl_categorical_broadcast_probabilities)
