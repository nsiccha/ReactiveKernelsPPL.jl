# The C++ entries of built programs, and the translations of the package's own functions.
# They load with `ReactiveKernelsCpp`, so that a change to that printer leaves
# ReactiveKernelsPPL itself compiled. An extension cannot read another one's names:
# what both this one and its sibling need is in `src/entries.jl`.
module ReactiveKernelsPPLCppExt

import LinearAlgebra
import ReactiveKernels
import ReactiveKernelsCpp
using ReactiveKernels: @traceable
using ReactiveKernelsPPL
using ReactiveKernelsPPL:
    PPLGeneratedModels, _KeyedDrawQuery, _PlanSource, _arg_rows, _array_prior_cells_mismatch,
    _bound_array_value, _bound_plan, _bound_value, _check_slice_vector_arg,
    _conditioned_scalar_value, _cpp_entry_plan, _empty_prepared_mvnormal_factor,
    _keyed_have, _keyed_wants,
    _lower_solve_rows, _mv_acc_type, _observation_rows, _observed_scan_cell_end,
    _one_distribution_argument, _ppl_broadcast_shape_and_width, _ppl_cell_blocks,
    _ppl_cell_declared_axes, _ppl_cell_hcat_axes, _ppl_cell_joint_checked,
    _ppl_cell_joint_offsets, _ppl_cell_joint_shapes, _ppl_cell_latent_axes,
    _ppl_cell_latent_block, _ppl_cell_latent_dims, _ppl_cell_latent_entries,
    _ppl_cell_latent_flatten, _ppl_cell_latent_offsets, _ppl_cell_latent_shapes,
    _ppl_cell_latent_size, _ppl_cell_product_axes, _ppl_cell_scan_position,
    _ppl_cell_vcat_axes, _ppl_check_packed, _ppl_factor_mvnormal_broadcast_cov,
    _ppl_factor_mvnormal_cholesky_broadcast_cov, _ppl_factor_mvnormal_cholesky_shared,
    _ppl_factor_mvnormal_shared, _ppl_levels, _ppl_prepare_mvnormal_broadcast_cov,
    _ppl_prepare_mvnormal_cholesky_broadcast_cov, _ppl_prepare_mvnormal_cholesky_shared,
    _ppl_prepare_mvnormal_shared, _ppl_rows, _ppl_shared_shape_and_width, _row_of,
    _slice_count, _slice_length, _slice_rows, _solved_rows_logpdf,
    _solved_rows_mvt_logpdf, _throw_unprepared_mvnormal, _try_covariance_factor,
    _try_prepare_mvnormal_factor

include("cpp_models.jl")

end
