# The FlatPPL programs of built models, and the translations of the package's own functions.
# They load with `ReactiveKernelsFlatPPL`, so that a change to that printer leaves
# ReactiveKernelsPPL itself compiled. An extension cannot read another one's names.
module ReactiveKernelsPPLFlatPPLExt

import ReactiveKernels
import ReactiveKernelsFlatPPL
using ReactiveKernelsFlatPPL: input_parts, is_field_name, translate_input
import ReactiveKernelsDistributionKernels: DistributionKernelSources, flatppl_law
import ReactiveKernelsPPL
using ReactiveKernelsPPL
using ReactiveKernelsPPL:
    CloglogLink, IdentityLink, LinkFunction, LogLink, LogitLink, MixtureWeightRows,
    MixtureWeightValue, PPLGeneratedModels, ProbitLink, _DensitySite, _PRIOR_ENDPOINTS,
    _VECTOR_ELEMENT_FAMILIES, _bound_design_shape, _composed_needs_rows,
    _computed_thresholds, _conditioned_scalar_value, _cpp_entry_plan, _definition_exprs,
    _definition_lookup, _density_factor_spec, _entry_build, _find_definition,
    _folded_values, _group_thresholds, _identity_location_value, _is_bare_param_location,
    _is_noncentered_scan, _is_ordered_parameter, _is_plate_column_expr, _is_upper_lkj,
    _law_coordinate, _legacy_predictor, _lik_name, _location_node, _location_scale_law,
    _module_data_names, _observation_rows, _observed_scan_cell_end,
    _one_distribution_argument,
    _population_endpoint_args, _ppl_broadcast_shape_and_width,
    _ppl_categorical_logit_logdensity, _ppl_cell_blocks,
    _ppl_cell_latent_block, _ppl_cell_latent_shapes, _ppl_cell_latent_size,
    _ppl_factor_mvnormal_cholesky_shared, _ppl_factor_mvnormal_shared,
    _ppl_factored_cholesky, _ppl_factored_covariance,
    _ppl_lkj_logdiagonal, _ppl_lkj_logdiagonal_logprior,
    _ppl_lkj_logdiagonal_density, _ppl_lkj_logjac, _ppl_lkj_lower, _ppl_lkj_upper,
    _ppl_lkj_weights, _ppl_mvnormal_cholesky_logdensity,
    _ppl_mvnormal_cholesky_observation, _ppl_mvnormal_logdensity,
    _ppl_mvnormal_observation, _ppl_preconstructed_logdensity,
    _ppl_prepare_mvnormal_cholesky_shared, _ppl_prepare_mvnormal_shared,
    _ppl_range_values, _ppl_rows, _ppl_shared_shape_and_width, _prior_endpoint,
    _PreparedMvNormalLaw, _resolve_scan,
    _scan_innovation_name, _scan_latent_size, _scan_length, _vector_constrained_size, _with,
    _with_unviewed_coordinates,
    block_name, coefficient_prior_specs

include("flatppl_entry.jl")
include("flatppl_model.jl")

end
