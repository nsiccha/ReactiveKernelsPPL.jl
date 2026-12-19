# Destination forms of RKPPL's own array-valued helpers. A non-allocating
# kernel (`ReactiveKernels.prepare_nonallocating`, which the sampler prepares
# by default: `prepare_sampler(...; nonallocating = :auto)`) keeps a buffer for
# a step only when a registered `MutatingFunctions.apply!!` method fills it.
# Each method below receives the step's previous result, writes the new one
# into its storage with the loops the ordinary helper runs, so values are
# bitwise unchanged, and falls back to the ordinary helper when the shape
# changed.

# The `MvNormal` covariance's lower Cholesky factor and the slices' solved
# margins, the two arrays its density builds.
@inline function MutatingFunctions.apply!!(F::Matrix{Float64},
        ::typeof(_covariance_cholesky), Sigma::AbstractMatrix{Float64}, k::Int)
    size(F) == (k, k) && !Base.mightalias(F, Sigma) ||
        return _covariance_cholesky(Sigma, k)
    _covariance_cholesky!(F, Sigma, k)
end

@inline function MutatingFunctions.apply!!(Z::Matrix{Float64},
        ::typeof(_lower_solve_rows), X::AbstractMatrix{Float64},
        F::AbstractMatrix{Float64})
    size(Z) == reverse(size(X)) && !Base.mightalias(Z, X) &&
        !Base.mightalias(Z, F) || return _lower_solve_rows(X, F)
    _lower_solve_rows!(Z, X, F)
end

@inline function MutatingFunctions.apply!!(G::Matrix{Float64},
        ::typeof(_ppl_mvn_cholesky_inv_row), scales::AbstractVector{Float64},
        corr::AbstractMatrix{Float64})
    k = length(scales)
    size(G) == (k, k) && !Base.mightalias(G, corr) ||
        return _ppl_mvn_cholesky_inv_row(scales, corr)
    _ppl_mvn_cholesky_inv_row!(G, scales, corr)
end

@inline function MutatingFunctions.apply!!(G::Matrix{Float64},
        ::typeof(_ppl_mvn_cholesky_inv_col), scales::AbstractVector{Float64},
        corr::AbstractMatrix{Float64})
    k = length(scales)
    size(G) == (k, k) && !Base.mightalias(G, corr) ||
        return _ppl_mvn_cholesky_inv_col(scales, corr)
    _ppl_mvn_cholesky_inv_col!(G, scales, corr)
end

@inline function MutatingFunctions.apply!!(G::Matrix{Float64},
        ::typeof(_ppl_mvn_cholesky_inv_scalar), scale::Float64,
        corr::AbstractMatrix{Float64})
    k = size(corr, 1)
    size(G) == (k, k) && !Base.mightalias(G, corr) ||
        return _ppl_mvn_cholesky_inv_scalar(scale, corr)
    _ppl_mvn_cholesky_inv_scalar!(G, scale, corr)
end

@inline function MutatingFunctions.apply!!(G::Matrix{Float64},
        ::typeof(_ppl_mvn_cholesky_inv_unit), corr::AbstractMatrix{Float64})
    k = size(corr, 1)
    size(G) == (k, k) && !Base.mightalias(G, corr) ||
        return _ppl_mvn_cholesky_inv_unit(corr)
    _ppl_mvn_cholesky_inv_unit!(G, corr)
end
