"""
    ReactiveKernelsPPL

A probabilistic language on ReactiveKernels. A model, written with
[`@rkppl`](@ref) or lowered by an emitter such as BayesianRegressionModels, is a
typed [`StructuralPlan`](@ref) (`src/contract.jl`). [`build_kernel`](@ref)
generates one ordinary `@kernel` program from it: the packed unconstrained
layout, the transforms, the values computed from data, and the density with its
prior, likelihood and pointwise terms. Queries, samplers and the JAX, C++ and
JavaScript exports read that program; the Wren translation reads the model.

ReactiveKernels owns the general numerical and compiler machinery and never
depends on this package.
"""
module ReactiveKernelsPPL

using ReactiveKernels
using ReactiveKernels: rk_expm_rule, rk_symmetric_eigvals_rule,
    rk_symmetric_eigvecs_rule
using ReactiveKernels: _history_generator_env, _history_interval,
    _history_range_interval, _history_proves_earlier, _history_is_earlier,
    _history_is_slice, _history_lag_form, _history_foreach_read,
    _history_statement_reads, _history_has_reads, _history_fold_closure
# In construction code, Base calls on heterogeneous values (for example
# map over Expr.args) can record dependencies on methods such as similar
# for an unknown result type. A package adding one then invalidates lowering
# and binding. Use a typed collection for a known result or a generator for
# splatted arguments. When the runtime type or a package's own method matters,
# _untyped(f)(args...) dispatches f at run time, preserving those methods
# without tying the surrounding construction code to the method table.
using ReactiveKernels: _symbol_in, _symbol_haskey, _symbol_get, _untyped, _symbol_dict
# `append!(out, rows)`, `rows[i:j]` and `sort!(rows)` copy through a pointer when
# `rows` holds a struct or tuple type of this package inline, and Base then
# reads that type's alignment through a `convert` to a pointer type that it
# cannot type. A package that adds a `convert` to its own pointer type (LLVM,
# StaticArrays) invalidates the caller. `_push_each!(out, rows)` appends one
# element at a time and reads no alignment.
using ReactiveKernels: _push_each!
# `convert(T, x)` for a value inference cannot type. Written directly, or left
# to a declared return type, a typed field or a default constructor, it records
# a dependency on the few `convert` methods that match an abstract argument,
# and a package that adds one for a type of its own then invalidates the
# caller with everything compiled on it: StaticArrays' `convert` from a
# `SizedArray` to an `Array`, and CategoricalArrays' and LLVM's `convert` to a
# `String`, were the first failed call of 1,053 of the 1,189 cached instances a
# large model's environment dropped from this package's image when it loaded.
# A value that already has the type is returned as it is; any other is
# converted by the method found at run time, so it converts and fails as
# `convert` does.
_converted(::Type{T}, x::T) where {T} = x
_converted(::Type{T}, @nospecialize(x)) where {T} = _untyped(convert)(T, x)::T
# `summary(x)` for the value a refusal names. Packages add `summary` methods
# for their own types (AbstractFFTs for a plan), and a direct call on a value
# inference cannot type would discard the cached code of every function that
# can refuse, binding's entry among them.
_summary(@nospecialize(x)) = _untyped(summary)(x)::AbstractString
# The constructor argument `name` as the field `name` of `T` holds it. A
# constructor that takes untyped arguments writes its array and string fields
# this way; `new` converts the others itself.
macro _as_field(T, name::Symbol)
    :(_converted(fieldtype($(esc(T)), $(QuoteNode(name))), $(esc(name))))
end
using Compat: @compat
import DataAPI
import LinearAlgebra
import SpecialFunctions
using SpecialFunctions: erfc, loggamma
import LogExpFunctions
using LogExpFunctions: logaddexp, log1pexp, logit, logsumexp
import Statistics
using Statistics: mean, std, var
using SparseArrays: sparsevec
using PrecompileTools: @setup_workload, @compile_workload
using Preferences: @load_preference
import MutatingFunctions
import Treebars

export ColumnRef, ParamName, ColumnData
export LikelihoodFamily, GaussianFam, BernoulliLogitFam, PoissonLogFam,
    BinomialLogitFam, NegativeBinomial2Fam, GammaLogFam,
    BernoulliProbitFam, BernoulliCloglogFam, BinomialProbitFam,
    BinomialCloglogFam, BinomialProbFam, BetaLogitFam, BetaShapeFam, CategoricalLogitFam,
    OrderedLogisticFam, OrdinalFam, MultinomialFam, CategoricalFam,
    MvNormalCholeskyFam, CensoredAddpropnormalFam, MixtureFam, StudentTFam, HurdlePoissonFam,
    ZeroInflatedPoissonFam, InverseGaussianFam, BetaBinomial2Fam, VonMisesFam,
    NegativeBinomialFam, ExponentialLogFam, LogNormalFam, WeibullFam,
    GammaValueFam, WeibullValueFam, CauchyFam,
    ZeroInflatedBinomialFam
# Public but not exported: BayesianRegressionModels exports its own `LogitLink`,
# `ProbitLink` and `CloglogLink` (GLM.jl exports all five value names), and two
# exports of one name leave it undefined in every module that loads both. The
# whole enum moves together so the rule is one line: import what you name
# (snag rkppl-exports-lo-be4414db).
@compat public LinkFunction, IdentityLink, LogitLink, LogLink, ProbitLink, CloglogLink
export TermKind, InterceptTerm, ContinuousTerm, FactorTerm, OffsetTerm, LatentTerm,
    ScanSummandTerm, MatrixTerm,
    ComposedTerm
export ResponseEvidence, LikelihoodSpec, TermSpec, PredictorSpec
export ScalePredictorRef, MixtureComplementWeights, TrialsValue
export PopulationPrior, SampledParameter, PlateParameter, VectorParameter, AssignmentSpec, VectorAssignmentSpec, ArrayParameter
export LevelMap
export DesignMatrix
export StructuralPlan, SubmodelScope
export prepare_prior, prepare_generated, keyed_sites, authored_roles, generated_sampled_sites,
    generated_dependents, sampling_draw
@compat public RetainedRows
export ContractValidationError, validate_plan, validate_structure, validate_data
export topological_order, isbound, bind_data, bound_inputs, bound_value_inputs, COLUMN_ROLES
export FrozenValues, frozen_values, LoweringCache
export admitted_families, admitted_terms, admitted_functions, admitted_elementwise
export supports_term
export block_name
export build_kernel, program_matches, kernel_expr, KernelBuildCache
export jax_source
export flatppl_model, write_flatppl
export entry_data, entry_kernel, entry_signature, export_spec, partition_kernels
export model_view, RKPPLModelView
export DesignShape, DesignBlock, design_shape, coefficient_priors
export LayoutTable, LayoutEntry, assign_layout, coordinate_names, coordinate_identities,
    parameter_metadata
export constrain, unconstrain, logjac, support_of
export ordered_constrain, ordered_unconstrain, ordered_logjac
export simplex_constrain, simplex_unconstrain, simplex_logjac
export lkj_chol_constrain, lkj_chol_unconstrain, lkj_chol_logjac,
    lkj_chol_constrain_hyperspherical, lkj_chol_unconstrain_hyperspherical,
    lkj_chol_logjac_hyperspherical
export lkj_logconst, lkj_corr_cholesky_logpdf
export positive_bijector, unit_bijector, interval_bijector, floored_bijector,
    upper_bijector, BIJECTORS
export coordinate_read, block_read, transform_statements, jacobian_term
export design_name, offset_name, design_recipe, offset_recipe
export preprocessing_recipes
export PPL_NODES, WORKFLOW_WANTS, workflow_wants
export authored_values
export prepare_query, prepare_sampler, SamplerQuery, sampler_value_and_gradient!,
    sampler_value_gradient_and_retained!
# Public but not exported: BayesianRegressionModels exports a different
# `adaptive_centering_problem`, and two exports of one name leave it undefined
# in every module that loads both (snag rkppl-export-ada-38f23f30).
@compat public adaptive_centering_problem
# Distributions exports its own fit.
@compat public fit, WarmupFit, point_estimate
export QueryAD, prepare_query_ad, indexed_value
export DensityFactor, DensityFactors, FactorSelection, density_factors, select_factors,
    factor_coordinates, factor_support, FactorQueryAD
export prepare_cell_query, CellQuery, prepare_cell_sampler, CellSampler, cell_value_and_gradient!
export prepare_partition, PartitionQuery, prepare_partition_sampler, PartitionSampler,
    partition_value_and_gradient!, partition_batch_value_and_gradient!, partition_labels
# `partition_footprint(s::PartitionSampler, label)` extends ReactiveKernels'
# function; its name is ReactiveKernels' export.
export prepare_slices, SliceSampler, slice_labels, slice_coordinates,
    slice_value_and_gradient!, slice_problem, SliceProblem
export prepare_joined_windows, JoinedWindows, joined_coordinates, joined_point,
    window_points, joined_value_and_gradient!, joined_problem, JoinedWindowsProblem
export prepare_compact_cell_sampler, CompactCellSampler, prepare_compact_cell_ad, CompactCellAD
export prepare_cell_factors, CellFactors, cell_reductions, reduction_rows,
    prepare_cell_factor_query, CellFactorQuery, prepare_cell_factor_ad, CellFactorAD
export prepare_cell_pullback, CellPullback, cell_pullback!,
    prepare_cell_accumulator, CellAccumulator, accumulate_cell!
export with_cell_batch, CellBatch
export prepare_predictive, PredictiveQuery, PredictiveLaws, predictive_laws, predictive_draws!,
    predictive_draws, predictive_node, predictive_targets
export prepare_discrete_latents, DiscreteLatentQuery, discrete_latents_node,
    discrete_latent_draws
export restore_draws
export prepare_gibbs, GibbsProblem, initialize_gibbs, gibbs_step!, gibbs_draws
export prepare_coordinate_conditional, CoordinateConditional, coordinate_state, CoordinateState,
    coordinate_logdensity, set_coordinate!, refresh_products!, coordinate_slice_step!,
    coordinate_slice_sweep!
export prepare_smc, smc, initialize_smc, update_smc, smc_step, smc_checkpoint, resume_smc,
    rescore_smc_checkpoint
export SMCReference, SMCOptions, SMCNonfiniteError, SMCDegeneracyError, rejuvenate_smc, pool_smc
export SMCTuningSchedule, SMCTuningPartial, tune_smc, smc_reference, rescore_smc_tuning_checkpoint
export SMCCarriedReference, carry_smc, prepare_smc_window
export smc_parameters
export smc_window_coordinates, smc_recover
export prepare_filter, initialize_filter, filter_step, filter_stream,
    filter_checkpoint, resume_filter, filter_parameter_names, filter_parameters
export prepare_filter_smc, tune_filter_smc, initialize_filter_smc
export sampling_logdensity, sampling_geometry, sampling_fragment, LogDensity, ParameterGeometry
export ChineseRestaurantProcess, nclusters, partition_smc, partition_gibbs
export sampling_distribution_graph
export observation_logdensity_split
export RKPPLModel, RKPPLBoundModel, RKPPLSubmodel, lower_rkppl, condition, @rkppl, SurfaceLoweringError
export marginalize, prepare_marginalized_latents, MarginalizedLatentQuery,
    marginalized_latent_draws, markov_chains
export RKPPLDocumentation, rkppl_documentation
export ScanSpec, ScanStep, ScanSetup, parse_scan_block
export rk_expm
export rk_symmetric_eigvals, rk_symmetric_eigvecs
# Public but not exported: BayesianRegressionModels has its own `rkppl_model`
# family of names, and short names such as `to_wren` belong to whoever loads
# both languages.
@compat public from_wren, to_wren, rkppl_source, wren_source, TranslationError
@compat public model_text

include("documentation.jl")
include("setup_code.jl")
import ReactiveKernelsDistributionKernels: DistributionKernelSources
include("capture.jl")
include(_setup_code, "contract.jl")
include("structural_cache.jl")
include("frozen.jl")
include("sampling.jl")
include("partitions.jl")
# The general numerical callables and rule graphs are owned by RK proper;
# existing PPL-qualified names import those same bindings for compatibility.
include("design.jl")
include("bijectors.jl")
include("mv_slices.jl")
include("layout.jl")
include("discrete_parameters.jl")
include("parameter_metadata.jl")
include("preprocessing.jl")
include(_setup_code, "generator.jl")
include("trial_parameters.jl")
include("trial_kernels.jl")
include("arrays.jl")
include("ad_backends.jl")
include("query.jl")
include("numerical_failure.jl")
include("query_inputs.jl")
include("centering.jl")
include("chart.jl")
include("structure.jl")
include("cell_factors.jl")
include("cell_shared.jl")
include("cell_batch.jl")
include("density_factors.jl")
include("slices.jl")
include("windows.jl")
include("predictive.jl")
include("observation_parameters.jl")
include("discrete_latents.jl")
include("smc.jl")
include("smc_projection.jl")
include("smc_coordinates.jl")
include("filter.jl")
include("filter_smc.jl")
include("display.jl")
include("authored_values.jl")
include("distribution_defaults.jl")
include("lowering_cache.jl")
include(_setup_code, "surface.jl")
include("statement_writes.jl")
include("model_text.jl")
include("fit.jl")
include("vector_observations.jl")
include("generation.jl")
include("keyed_generation.jl")
include("partition_structure.jl")
include("julia_shapes.jl")
include("scan.jl")
include("cell_scan.jl")
include("cell_latent.jl")
include("cell_lkj.jl")
include("observed_scan.jl")
include("predictive_series.jl")
include("nested_plate.jl")
include("marginalize.jl")
include("marginalize_discrete.jl")
include("gibbs.jl")
include("gibbs_coordinates.jl")
include("marginalize_vector.jl")
include("merged_observations.jl")
include("chains.jl")
# After the scan lowerings: it translates their helpers.
include("emission.jl")
include("entries.jl")
include("partition_events.jl")
include("partition_kernels.jl")
include("mutating.jl")
include("translation.jl")

_finish_setup_code!()
include("precompile.jl")

end # module ReactiveKernelsPPL
