# The JAX modules of built programs, and the translations of the package's own functions.
# They load with `ReactiveKernelsJAX`, so that a change to that printer leaves
# ReactiveKernelsPPL itself compiled. An extension cannot read another one's names:
# what both this one and its sibling need is in `src/entries.jl`.
module ReactiveKernelsPPLJAXExt

import LinearAlgebra
import ReactiveKernels
import ReactiveKernelsJAX
using ReactiveKernelsPPL
using ReactiveKernelsPPL:
    FactorizationFailure, PPLGeneratedModels, _Absent, _AbsentNumber, _CapturedRef, _IndexedValueQuery,
    _KeyedDrawQuery, _PlanSource, _absent_refusal, _argument_value_calls,
    _array_axis_read, _axis_extent_input, _binding_build, _binding_value, _binomial_support,
    _bound_array_value, _bound_extent_indices, _bound_plan, _bound_value,
    _callee_kernel_def, _callee_model_spec, _capture_callees, _categorical_support,
    _chart_pack_cells, _chart_program, _chart_value, _check_built_program,
    _cholesky_factor_logdet, _constrained_values, _covariance_cholesky, _data_boundary,
    _declared_type, _definition_reads, _discrete_uniform_support, _entry_type,
    _expr_value_symbols, _folded_values, _given_values,
    _guard_missing_observation_argument, _hold_data_definitions!, _holds_bound_value,
    _indexed_input_names, _indexed_source_plan, _integer_array_values,
    _integer_bounds_mask, _integer_candidate_from_bounds, _integer_checked_support,
    _integer_conditional_columns, _integer_flat_operand, _integer_linear_index,
    _integer_plate_count, _integer_pw_stack, _integer_reduce_broadcast, _integer_reduce_indexed,
    _integer_score_matrix, _integer_shared_logmass, _integer_shared_pointwise,
    _integer_shared_probabilities, _integer_support_hi, _integer_support_lo,
    _integer_used_support, _integer_value, _is_bound_value_call, _is_presence_read,
    _jax_partition_ownership, _jax_with_structure, _keyed_have, _lower_solve_rows,
    _lower_solve_rows_arrays, _observation_rows,
    _observed_mask_name, _observed_scan_cell_bound, _observed_scan_cell_end,
    _observed_scan_margins,
    _observed_scan_values, _one_distribution_argument, _partition_events,
    _plate_count_range, _plate_count_read, _plate_extent_input, _plate_observation_extent,
    _ppl_broadcast_present_info, _ppl_broadcast_shape_and_width, _ppl_cell_blocks,
    _ppl_cell_declared_axes, _ppl_cell_hcat_axes, _ppl_cell_index_axes,
    _ppl_cell_joint_checked, _ppl_cell_joint_constrain, _ppl_cell_joint_endpoints,
    _ppl_cell_joint_logjac, _ppl_cell_joint_offsets, _ppl_cell_joint_shapes,
    _ppl_cell_latent_axes, _ppl_cell_latent_block, _ppl_cell_latent_call_axes,
    _ppl_cell_latent_dims, _ppl_cell_latent_entries, _ppl_cell_latent_flatten,
    _ppl_cell_latent_offsets, _ppl_cell_latent_shapes, _ppl_cell_number_entries,
    _ppl_cell_product_axes, _ppl_cell_scan_nsteps, _ppl_cell_scan_position,
    _ppl_cell_vcat_axes, _ppl_check_packed, _ppl_factor_mvnormal_broadcast_cov,
    _ppl_factor_mvnormal_cholesky_broadcast_cov, _ppl_factor_mvnormal_cholesky_shared,
    _ppl_factor_mvnormal_shared, _ppl_factored_cholesky, _ppl_factored_covariance,
    _ppl_levels, _ppl_lkj_logdiagonal,
    _ppl_lkj_logdiagonal_logprior, _ppl_lkj_logjac,
    _ppl_lkj_lower, _ppl_lkj_upper, _ppl_lkj_weights,
    _ppl_mvn_cholesky_inv_col, _ppl_mvn_cholesky_inv_row, _ppl_mvn_cholesky_inv_scalar,
    _ppl_mvn_cholesky_inv_unit, _ppl_mvn_cholesky_logdet_scalar,
    _ppl_mvn_cholesky_logdet_unit, _ppl_mvn_cholesky_logdet_vec,
    _ppl_mvn_matrix_pointwise, _ppl_mvn_matrix_sum, _ppl_mvnormal_broadcast_sum,
    _ppl_mvnormal_cholesky_broadcast_sum, _ppl_mvnormal_cholesky_logdensity,
    _ppl_mvnormal_cholesky_observation, _ppl_mvnormal_logdensity,
    _ppl_mvnormal_observation, _ppl_preconstructed_logdensity,
    _ppl_prepare_mvnormal_broadcast_cov, _ppl_prepare_mvnormal_cholesky_broadcast_cov,
    _ppl_prepare_mvnormal_cholesky_shared, _ppl_prepare_mvnormal_shared,
    _ppl_range_values, _ppl_rows, _ppl_shared_shape_and_width, _ppl_unique, _ppl_values,
    _query_bound, _query_have, _range_index_expr,
    _refuse_integer_conditional_values, _rkppl_fill_missing, _rkppl_marginal_event_rows,
    _rkppl_marginal_event_steps, _rkppl_marginal_row_events, _rkppl_marginal_step_ends,
    _rkppl_merged_identity, _rkppl_merged_rest_parts, _rkppl_merged_rest_rows,
    _rkppl_merged_rows, _rkppl_presence, _sampling_read_literal, _scope_namedtuple,
    _solved_rows_logpdf, _solved_rows_logpdf_arrays, _solved_rows_mvt_logpdf,
    _solved_rows_mvt_logpdf_arrays,
    _splice_capture, _structure_readout, _unit_bucket, _value_extent_read, _value_symbols,
    logsumexp

include("jax_models.jl")
include("jax_indexed_value.jl")
include("jax_partition.jl")
include("jax_keyed.jl")

end
