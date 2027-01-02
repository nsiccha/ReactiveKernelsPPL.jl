# Every test file, in execution order. Later files reuse helper functions,
# constants and modules that earlier files define at top level.
const _PPL_TEST_FILES = (
    "test_generated_dependents.jl",
    "test_kept_sites.jl",
    "test_object_draws.jl",
    "test_mixed_hcat.jl",
    "test_plate_law_shapes.jl",
    "test_external_predictive.jl",
    "test_centering_metadata.jl",
    "test_point_estimate.jl",
    "test_warmuphmc_fit.jl",
    "test_plate_chart.jl",
    "test_covariance_cholesky.jl",
    "test_cell_dirichlet.jl",
    "test_cell_lkj.jl",
    "test_jax_cell_lkj.jl",
    "test_jax_lkj_chol_constrain.jl",
    "test_cell_lkj_slices.jl",
    "test_data_definition_cuts.jl",
    "test_alias_runtime_inputs.jl",
    "test_bound_data_aliases.jl",
    "test_definition_writes.jl",
    "test_input_names.jl",
    "test_plate_local_names.jl",
    "test_plate_data_locals.jl",
    "test_repeated_data_definitions.jl",
    # These extension tests are self-contained modules and can run without
    # loading the helper definitions of the other package tests.
    "test_wren_broadcast.jl",
    "test_wren_likelihood_terms.jl",
    "test_runtime_observation_ranges.jl",
    "test_runtime_latent_plates.jl",
    "test_wren_followup_ad.jl",
    "test_wren_translation.jl",
    "test_wren_export_coverage.jl",
    "test_marginalize_bound_plan.jl",
    # These scalar-broadcast regressions have their own fixtures and helpers.
    "test_dotted_tilde_constructors.jl",
    "test_array_prior_broadcast_shapes.jl",
    "test_stratified_laws.jl",
    "test_stratified_locality.jl",
    "test_scoped_plate_overrides.jl",
    "test_scalar_sampling_spellings.jl",
    "test_constructor_argument_values.jl",
    "test_observed_scalar_slices.jl",
    "test_definition_arithmetic.jl",
    "test_definition_chains.jl",
    "test_preparation_progress.jl",
    "test_categorical_matrix_columns.jl",
    "test_changelog.jl",
    "test_sources.jl",
    "test_parse_hygiene.jl",
    "test_macro_dependencies.jl",
    "test_host_draw_queries.jl",
    "test_generation.jl",
    "test_keyed_generation.jl",
    "test_keyed_jax.jl",
    "test_activity_roles.jl",
    "test_contract.jl",
    "test_layout.jl",
    "test_integer_parameters.jl",
    "test_integer_normal_compatibility.jl",
    "test_integer_outputs.jl",
    "test_integer_structure.jl",
    "test_integer_gathers.jl",
    "test_integer_plates.jl",
    "test_count_parameters.jl",
    "test_latent_trials.jl",
    "test_gibbs.jl",
    "test_gibbs_coordinates.jl",
    "test_gibbs_slice.jl",
    "test_integer_array_marginal.jl",
    "test_integer_shared_marginal.jl",
    "test_dirichlet_process_mixture.jl",
    "test_chinese_restaurant_process.jl",
    "test_parameter_metadata.jl",
    "test_host_transform_numbers.jl",
    "test_preprocessing.jl",
    "test_generator.jl",
    "test_bernoulli_arithmetic_tails.jl",
    "test_identifiability_admission.jl",
    "test_empty_domains.jl",
    "test_semantics.jl",
    "test_ordinal_scale.jl",
    "test_vscale.jl",
    "test_distributional_links.jl",
    "test_link_coordinates.jl",
    "test_auxiliary_data.jl",
    "test_probability_values.jl",
    "test_distributional_primary.jl",
    "test_location_scale_responses.jl",
    "test_location_scale_numeric_evidence.jl",
    "test_distributional_boundaries.jl",
    "test_distributional_combinations.jl",
    "test_distributional_means.jl",
    "test_distributional_count_tails.jl",
    "test_unit_parameter_tails.jl",
    "test_positive_student_prior.jl",
    "test_distributional_broadcasts.jl",
    "test_query.jl",
    "test_alternative_producers.jl",
    "test_authored_values.jl",
    "test_density_factors.jl",
    "test_cell_submodel_factors.jl",
    "test_cell_submodel_indices.jl",
    "test_density_factor_binding.jl",
    "test_density_factor_constants.jl",
    "test_density_factor_structures.jl",
    "test_density_factor_cells.jl",
    "test_density_factor_coefficients.jl",
    "test_density_factor_preparation.jl",
    "test_density_factor_overlay_views.jl",
    "test_jax_source.jl",
    "test_jax_matrix_cells.jl",
    "test_cpp_source.jl",
    "test_flatppl.jl",
    "test_flatppl_packed.jl",
    "test_cpp_level_axes.jl",
    "test_cpp_plate_numbers.jl",
    "test_cpp_cell_latents.jl",
    "test_cut_given_values.jl",
    "test_cpp_capture.jl",
    "test_law_branches.jl",
    "test_jax_plate_layout.jl",
    "test_jax_compact_observations.jl",
    "test_jax_cell_verdicts.jl",
    "test_jax_partition.jl",
    "test_backends.jl",
    "test_jax_capture.jl",
    "test_jax_world_age.jl",
    "test_program_check_world_age.jl",
    "test_generated_construction.jl",
    "test_integer_jax.jl",
    "test_integer_marginal_jax.jl",
    "test_integer_shared_marginal_jax.jl",
    "test_js_query.jl",
    "test_jax_module_doc.jl",
    "test_jax_runtime_checks.jl",
    "test_jax_submodel_functions.jl",
    "test_jax_named_helpers.jl",
    "test_jax_law_forms.jl",
    "test_law_values.jl",
    "test_jax_scoped_functions.jl",
    "test_jax_outputs.jl",
    "test_jax_student_t.jl",
    "test_jax_logit_complement.jl",
    "test_chart.jl",
    "test_jax_chart.jl",
    "test_jax_structure.jl",
    "test_derived_affine_fusion.jl",
    "test_scalar_prior_packing.jl",
    "test_query_derivatives.jl",
    "test_indexed_value.jl",
    "test_jax_indexed_value.jl",
    "test_observation_parameters.jl",
    "test_query_barrier.jl",
    "test_query_inputs.jl",
    "test_sampler_logdensity.jl",
    "test_sampler_numerical_failure.jl",
    "test_gradient_backends.jl",
    "test_truncated_invalid_parameters.jl",
    "test_sampler_direct_calls.jl",
    "test_trial_parameter_rejection.jl",
    "test_model_view.jl",
    "test_model_text.jl",
    "test_emitted_names.jl",
    "test_distribution_names.jl",
    "test_native_generator_capture.jl",
    "test_native_matrix_cell_reverse.jl",
    "test_owned_density_rules.jl",
    "test_lognormal_statistics_reverse.jl",
    "test_concurrent_build.jl",
    "test_fresh_module.jl",
    "test_fresh_constructors.jl",
    "test_precompiled_build.jl",
    "test_enzyme_cached_construction.jl",
    "test_construction_invalidation.jl",
    "test_program_identity.jl",
    "test_program_matches.jl",
    "test_preparation_identity.jl",
    "test_bound_statistics_runtime.jl",
    "test_latest_native_source.jl",
    "test_surface.jl",
    "test_documentation.jl",
    "test_bound_model_entry_points.jl",
    "test_affine_parameters.jl",
    "test_affine_signs.jl",
    "test_strict_declarations.jl",
    "test_matrix_data.jl",
    "test_lkj_jacobian.jl",
    "test_correlated.jl",
    "test_joint_evidence.jl",
    "test_submodel_keywords.jl",
    "test_catalogue_names.jl",
    "test_retired_constructs.jl",
    "test_gp_binding.jl",
    "test_me.jl",
    "test_mi.jl",
    "test_scalar_mi_families.jl",
    "test_mixture.jl",
    "test_mixture_components.jl",
    "test_mixture_value_components.jl",
    "test_response_combinations.jl",
    "test_bare_location.jl",
    "test_student_evidence.jl",
    "test_mixture_complement.jl",
    "test_mixture_shared_scales.jl",
    "test_mixture_weight_rows.jl",
    "test_mixture_logsumexp.jl",
    "test_occupancy.jl",
    "test_composed.jl",
    "test_values_compose.jl",
    "test_fallback.jl",
    "test_combos.jl",
    "test_type_stability.jl",
    "test_sb_parity.jl",
    "test_hurdle.jl",
    "test_zip.jl",
    "test_zib.jl",
    "test_count_normalizers.jl",
    "test_guarded_normalizers.jl",
    "test_bound_response_scale.jl",
    "test_trials_values.jl",
    "test_inversegaussian.jl",
    "test_bernoulli_links.jl",
    "test_vonmises.jl",
    "test_betabinomial2.jl",
    "test_betakappa.jl",
    "test_nb1.jl",
    "test_exponential.jl",
    "test_weibull.jl",
    "test_weibull_preparation.jl",
    "test_interval.jl",
    "test_interval_tails.jl",
    "test_gamma_tails.jl",
    "test_varying_values.jl",
    "test_evidence_families.jl",
    "test_evidence_compositions.jl",
    "test_evidence_packed_plate.jl",
    "test_evidence_edgecases.jl",
    "test_owned_evidence_tails.jl",
    "test_ordinal_interval_tails.jl",
    "test_evidence_native_ad.jl",
    "test_lognormal.jl",
    "test_leveled_k_invariance.jl",
    "test_corpus.jl",
    "test_submodels_full.jl",
    "test_nested_subject_plate.jl",
    "test_nested_observation_selections.jl",
    "test_cell_entry_observations.jl",
    "test_mixture_selected_keywords.jl",
    "test_mixture_builtin_numeric_ports.jl",
    "test_gaussian_constructor_domains.jl",
    "test_repeated_observed_arguments.jl",
    "test_omitted_submodel_responses.jl",
    "test_nested_broadcast_replanning.jl",
    "test_scoped_submodels.jl",
    "test_submodel_return_values.jl",
    "test_submodel_broadcasts.jl",
    "test_submodel_return_have_ports.jl",
    "test_qualified_submodels.jl",
    "test_nested_submodel_free_names.jl",
    "test_external_sampling.jl",
    "test_vector_broadcast.jl",
    "test_vector_broadcast_ad.jl",
    "test_data_argument_storage.jl",
    "test_custom_bound_arrays.jl",
    "test_external_geometry_derivatives.jl",
    "test_dirichlet_multinomial_adapter.jl",
    "test_dirichlet_multinomial_graph.jl",
    "test_multinomial_count_laws.jl",
    "test_distribution_graph_mapping.jl",
    "test_discrete_graph_mapping.jl",
    "test_external_argument_sharing.jl",
    "test_graph_density.jl",
    "test_owned_density_graph.jl",
    "test_graph_geometry.jl",
    "test_graph_geometry_constructors.jl",
    "test_geometry_properties.jl",
    "test_whole_event_mixture.jl",
    "test_whole_event_invariants.jl",
    "test_whole_event_occupancy.jl",
    "test_hidden_markov.jl",
    "test_icar.jl",
    "test_model_level_hcat.jl",
    "test_computed_row_products.jl",
    "test_whole_vector_products.jl",
    "test_names.jl",
    "test_plates.jl",
    "test_plate_categorical.jl",
    "test_categorical_logit_slices.jl",
    "test_cell_mvnormal.jl",
    "test_indexed_response_families.jl",
    "test_multi_axes.jl",
    "test_latent_plate_axes.jl",
    "test_response_value_contracts.jl",
    "test_latent_prior_inputs.jl",
    "test_latent_prior_guarded_gathers.jl",
    "test_latent_prior_selection.jl",
    "test_matrix_ir.jl",
    "test_array_values.jl",
    "test_bound_array_extents.jl",
    "test_sampled_value_indexing.jl",
    "test_computed_gather_indices.jl",
    "test_lkj_values.jl",
    "test_lkj_tails.jl",
    "test_covariance_values.jl",
    "test_grouping_values.jl",

    "test_retained_lkj.jl",
    "test_array_slices.jl",
    "test_mvt_slices.jl",
    "test_mv_slices_reverse.jl",
    "test_array_axis_gathers.jl",
    "test_array_data_values.jl",
    "test_whole_value_audit.jl",
    "test_array_prior_data.jl",
    "test_multivariate_prior_values.jl",
    "test_shared_array_location.jl",
    "test_ordinal_explicit.jl",
    "test_data_cutpoints.jl",
    "test_computed_thresholds.jl",
    "test_capability_shapes.jl",
    "test_capability_scan_priors.jl",
    "test_capability_arguments.jl",
    "test_capability_binomial_edges.jl",
    "test_capability_pointwise_boundaries.jl",
    "test_capability_cells.jl",
    "test_capability_ordinal_levels.jl",
    "test_capability_categorical_levels.jl",
    "test_capability_stream_latents.jl",
    "test_capability_ranges.jl",
    "test_missing_observations.jl",
    "test_missing_categorical_labels.jl",
    "test_plate_response_values.jl",
    "test_latent_reductions.jl",
    "test_capability_ranged_ordinals.jl",
    "test_capability_repeated_pd.jl",
    "test_capability_packed_tensor.jl",
    "test_ordinal_observed_surface.jl",
    "test_value_locations.jl",
    "test_declared_array_locations.jl",
    "test_matrix_values.jl",
    "test_row_gather_columns.jl",
    "test_cell_gather_columns.jl",
    "test_live_matrix_axes.jl",
    "test_computed_matrix_values.jl",
    "test_named_matrix_products.jl",
    "test_named_matrix_discrimination.jl",
    "test_named_matrix_addition.jl",
    "test_report.jl",
    "test_sweep_appends.jl",
    "test_scan.jl",
    "test_scan_capabilities.jl",
    "test_scan_bound_expressions.jl",
    "test_scan_linked_families.jl",
    "test_scan_recurrence_capabilities.jl",
    "test_scan_history.jl",
    "test_scan_window_sums.jl",
    "test_scan_window_sums_jax.jl",
    "test_stochastic_cell_scan.jl",
    "test_cell_scan_tuple_carry.jl",
    "test_cell_composed_reads.jl",
    "test_plate_ranges.jl",
    "test_cell_namedtuple_fields.jl",
    "test_cell_vector_latents.jl",
    "test_cell_julia_broadcast.jl",
    "test_sized_submodel_latents.jl",
    "test_cell_latent_extent.jl",
    "test_cell_latent_shapes.jl",
    "test_cell_joint_latents.jl",
    "test_cell_slice_latents.jl",
    "test_observed_scan.jl",
    "test_observed_scan_factors.jl",
    "test_observed_scan_margins.jl",
    "test_marginalized_scan.jl",
    "test_marginalized_constructor_guards.jl",
    "test_merged_observations.jl",
    "test_merge.jl",
    "test_definition_level_reads.jl",
    "test_rewrites.jl",
    "test_varying_centered.jl",
    "test_prior_vocab.jl",
    "test_distribution_defaults.jl",
    "test_distribution_defaults_plate.jl",
    "test_boolean_response_values.jl",
    "test_integer_count_widths.jl",
    "test_parameter_priors.jl",
    "test_dirichlet_data_size.jl",
    "test_restricted_priors.jl",
    "test_elementwise_bounds.jl",
    "test_expression_arguments.jl",
    "test_inline_latent_values.jl",
    "test_prior_observation_audit.jl",
    "test_positive_priors.jl",
    "test_derived_response.jl",
    "test_array_literals.jl",
    "test_deterministic_factors.jl",
    "test_vector_density_factors.jl",
    "test_literal_range_slices.jl",
    "test_julia_syntax.jl",
    "test_predictor_value_dependencies.jl",
    "test_sweep_replicate.jl",
    "test_sweep_failclosed.jl",
    "test_functions_as_values.jl",
    "test_runtime_capture.jl",
    "test_lambda_arguments.jl",
    "test_kernel_composition.jl",
    "test_destructuring.jl",
    "test_completed_covariate_kernel.jl",
    "test_bound_reader_index_cache.jl",
    "test_data_values.jl",
    "test_observation_shapes.jl",
    "test_array_definition_gathers.jl",
    "test_whole_value_gathers.jl",
    "test_inline_gathered_values.jl",
    "test_gathered_assignment_order.jl",
    "test_level_position_gathers.jl",
    "test_plate_cells.jl",
    "test_level_scalar_arguments.jl",
    "test_array_cell_rows.jl",
    "test_cell_broadcast_arrays.jl",
    "test_plate_link_folding.jl",
    "test_gathered_link_folding.jl",
    "test_inverse_link_aliases.jl",
    "test_cell_index_gathers.jl",
    "test_dotted_cell_gather_footprints.jl",
    "test_cell_composed_gathers.jl",
    "test_plate_cell_arrays.jl",
    "test_vector_plate_outputs.jl",
    "test_invariant_plate_outputs.jl",
    "test_plate_column_compositions.jl",
    "test_named_model_level_locations.jl",
    "test_plate_cell_once.jl",
    "test_cell_value_cuts.jl",
    "test_cell_binding.jl",
    "test_index_endpoints.jl",
    "test_value_positions.jl",
    "test_base_value_names.jl",
    "test_lazy_branch_values.jl",
    "test_reduction_calls.jl",
    "test_dotted_keywords.jl",
    "test_cell_call_index.jl",
    "test_cell_matrix_entries.jl",
    "test_rebinding_rows.jl",
    "test_rebinding_preparation.jl",
    "test_structural_cache.jl",
    "test_absent_observations.jl",
    "test_frozen_definitions.jl",
    "test_frozen_matrices.jl",
    "test_lowering_cache.jl",
    "test_bound_data_reuse.jl",
    "test_bind_time_normalizers.jl",
    "test_duplicate_cells.jl",
    "test_predictive_draws.jl",
    "test_absent_plate_shapes.jl",
    "test_discrete_latents.jl",
    "test_design_product_values.jl",
    "test_native_plain_plate_emission.jl",
    "test_pointwise_arithmetic_emission.jl",
    "test_value_metadata.jl",
    "test_native_forward_batch_ad.jl",
    "test_sampler_retained.jl",
    "test_ad_cost_profile.jl",
    "test_shared_value_closures.jl",
    "test_inline_call_values.jl",
    "test_inline_scalar_reads.jl",
    "test_inline_computed_reads.jl",
    "test_authored_names.jl",
    "test_generated_name_hygiene.jl",
    "test_cell_query.jl",
    "test_cell_helpers.jl",
    "test_cell_position_maps.jl",
    "test_branch_cell_footprints.jl",
    "test_partition_labels.jl",
    "test_partition_prefix.jl",
    "test_partition_prefix_strict.jl",
    "test_partition_prefix_branches.jl",
    "test_partition_prefix_checked_calls.jl",
    "test_readonly_cell_slices.jl",
    "test_batched_field_plates.jl",
    "test_partition_batch.jl",
    "test_partition_local_storage.jl",
    "test_partition_plan_sharing.jl",
    "test_partition_guarded_fill.jl",
    "test_partition_value_call.jl",
    "test_shared_value_queries.jl",
    "test_shared_value_lifecycle.jl",
    "test_shared_prefix_world_age.jl",
    "test_scalar_partition_reads.jl",
    "test_partition_by.jl",
    "test_partition_selected_cells.jl",
    "test_slices.jl",
    "test_joined_windows.jl",
    "test_cell_kernel_design.jl",
    "test_cell_type_branches.jl",
    "test_cell_tuple_geometry.jl",
    "test_query_footprints.jl",
    "test_row_methods.jl",
    "test_cell_joint_footprints.jl",
    "test_cell_vector_latent_footprints.jl",
    "test_compact_cell_derivatives.jl",
    "test_cell_factors.jl",
    "test_cell_factor_values.jl",
    "test_cell_factor_rows.jl",
    "test_cell_factor_ragged.jl",
    "test_cell_factor_array_add.jl",
    "test_cell_factor_typed.jl",
    "test_cell_shared.jl",
    "test_cell_factor_axes.jl",
    "test_cell_factor_producers.jl",
    "test_cell_factor_cell_reads.jl",
    "test_cell_factor_nested.jl",
    "test_cell_batch.jl",
    "test_logistic_values.jl",
    "test_plate_reverse.jl",
    "test_density_kernel_reductions.jl",
    # Moved from ReactiveKernels.jl at the split; each is self-contained.
    "test_ppl_nonallocating_sampler.jl",
    "test_ppl_design_product_nonallocating_ad.jl",
    "test_ppl_jax_ode_rejection.jl",
    "test_setup_code.jl",
)

include("sharding.jl")
# Before the packages load: a run that ends while they compile has named its files.
_print_queued_files(_PPL_TEST_FILES, ENV)

using ReactiveKernelsPPL
# The back ends the tests ask for code; their extensions hold this package's translations.
using ReactiveKernelsCpp, ReactiveKernelsJAX, ReactiveKernelsJS
# The link enum is public but not exported. Importing it here keeps its values
# printing unqualified in every file's output and golden.
using ReactiveKernelsPPL: LinkFunction, IdentityLink, LogitLink, LogLink, ProbitLink,
    CloglogLink
using Test
# What most files load, so that the first one does not wait for it.
import DifferentiationInterface, Distributions, Enzyme
include("constructor_checks.jl")
include("setup_code_calls.jl")
include("processes.jl")

const _PPL_TEST_FAILURES = _run_ppl_test_files(_PPL_TEST_FILES, ENV)

# Whether a program of these files calls unoptimized setup code. Named files
# (`RKPPL_TEST_FILES`) are short runs, and test_setup_code.jl has its own programs.
if isempty(get(ENV, "RKPPL_TEST_FILES", ""))
    try
        @testset "finished programs call no setup code" begin
            marks = SetupCodeCalls.missing_marks()
            foreach(mark -> println("missing_marks: ", mark), marks)
            @test isempty(marks)
        end
    catch err
        push!(_PPL_TEST_FAILURES, "setup_code_calls.jl" => err)
    end
end

@testset "package skeleton" begin
    @test isdefined(ReactiveKernelsPPL, :ReactiveKernels)
    # The version is checked against CHANGELOG.md (test_changelog.jl).
end

# A loop over cases with a failing first case, evaluated as `_run_ppl_test_files`
# evaluates a file: outside every test set. Inside "test-file shards" its
# failure would count against this run.
const _PPL_LOOP_FIXTURE = let failures = Pair{String,Any}[], m = Module(:LoopFixture)
    Core.eval(m, :(using Test))
    Core.eval(m, :(const ran = Int[]))
    loop = :(@testset "case $n" for n in 1:3
        push!(ran, n)
        @test n > 1
    end)
    redirect_stdout(() -> Core.eval(m, _continuing_tests(failures, "loop")(loop)), devnull)
    (; failures, ran = Core.eval(m, :ran))
end

# The `TEST_FILE` lines of a run of `names`, without their first word and seconds.
function _ppl_progress(names, env, dir; minutes = Dict{String,Float64}())
    log = joinpath(dir, "log")
    open(log; write = true) do io
        redirect_stdout(io) do
            _print_queued_files(names, env; minutes)
            _run_ppl_test_files(names, env; dir)
        end
    end
    return replace.(filter(startswith("TEST_FILE "), readlines(log)), "TEST_FILE " => "",
        r"(passed|failed) (\S+) \d+\.\d s$" => s"\1 \2 in s")
end

# Whether the time of a file with these tests is reported as the whole file's,
# evaluated outside every test set as above.
const _PPL_SCOPE_FIXTURE = mktempdir() do dir
    env = Dict("RK_JAX_PYTHON" => touch(joinpath(dir, "python")))
    map(["whole" => "@testset \"a\" begin @test true end",
            "failed" => "@testset \"a\" begin @test false end",
            "broken" => "@testset \"a\" begin @test_broken false end",
            "skipped" => "@test_skip false",
            "nested" => "@testset \"a\" begin @testset \"b\" begin @test_skip false end end",
            "loop" => "@testset \"case \$i\" for i in 1:2; @test_skip i end",
            "earlier" => "@testset \"a\" begin @test_skip false end\n@test true",
            "failed and skipped" => "@testset \"a\" begin @test false; @test_skip false end",
            ]) do (name, tests)
        write(joinpath(dir, "tests.jl"), tests)
        name => ("scope test/tests.jl full" in _ppl_progress(("tests.jl",), env, dir))
    end
end

# The `@test…` calls `ex` runs when it is evaluated: those outside the
# definitions of functions and macros and outside quoted code.
_evaluated_tests(_) = Expr[]
function _evaluated_tests(ex::Expr)
    _is_test_macrocall(ex) && return Expr[ex]
    Meta.isexpr(ex, (:function, :macro, :quote)) && return Expr[]
    Meta.isexpr(ex, :(=)) && Meta.isexpr(ex.args[1], (:call, :where)) && return Expr[]
    return reduce(vcat, map(_evaluated_tests, ex.args); init = Expr[])
end

@testset "test-file shards" begin
    # Each file belongs to exactly one shard for every shard count.
    minutes = _ppl_file_minutes()
    for n in 1:8
        shards = [last(_ppl_test_plan(_PPL_TEST_FILES, Dict("RKPPL_TEST_SHARD" => "$k/$n");
            minutes)) for k in 1:n]
        @test sort!(reduce(vcat, shards)) == collect(eachindex(_PPL_TEST_FILES))
    end
    @test all(v -> v isa Float64 && v >= 0, values(minutes))
    @test issubset(keys(minutes), _PPL_TEST_FILES)
    # Longest first, each to the least-loaded shard; an unlisted file weighs
    # the median measurement.
    @test _ppl_shard_assignment(("a.jl", "b.jl", "c.jl", "d.jl"), 2,
        Dict("a.jl" => 5.0, "b.jl" => 3.0, "c.jl" => 2.0, "d.jl" => 2.0)) == [1, 2, 2, 1]
    @test _ppl_shard_assignment(("a.jl", "b.jl", "c.jl"), 2,
        Dict("a.jl" => 5.0, "x.jl" => 4.0)) == [1, 2, 2]
    @test _ppl_test_shard("") === nothing
    @test _ppl_test_shard("3/8") == (3, 8)
    # refused: a malformed or out-of-range spec selects no partition of the files
    @test_throws ErrorException _ppl_test_shard("9/8")
    @test_throws ErrorException _ppl_test_shard("3")

    files = ("a.jl", "b.jl", "c.jl", "d.jl")
    plan(env...) = _ppl_test_plan(files, Dict{String,String}(env...))
    @test plan() == (collect(files), [1, 2, 3, 4])
    @test plan("RKPPL_TEST_FILES" => "d.jl, a.jl") == (collect(files), [1, 4])
    # refused: each setting names files that cannot be run as asked
    @test_throws ErrorException plan("RKPPL_TEST_FILES" => "e.jl")
    @test_throws ErrorException plan("RKPPL_TEST_FILES" => "a.jl,")
    @test_throws ErrorException plan("RKPPL_TEST_FILES" => "a.jl", "RKPPL_TEST_SHARD" => "1/2")

    stripped = _without_tests(Meta.parseall("""
        f() = 1
        @testset "dropped" begin end
        module StrippedModule
        g() = 2
        Test.@test false
        end
        isdefined(@__MODULE__, :StrippedModule) || include("nested.jl")
        if haskey(ENV, "NOT_SET")
            h() = 3
            @testset "dropped too" begin end
        elseif false
            @test false
        else
            @test false
        end
        """))
    code(exs) = filter(ex -> !(ex isa LineNumberNode), exs)
    body = code(stripped.args)
    @test Meta.isexpr(body[1], :(=)) && body[1].args[1] == :(f())
    @test body[2] === nothing
    module_body = code(body[3].args[3].args)
    @test Meta.isexpr(module_body[1], :(=)) && module_body[1].args[1] == :(g())
    @test module_body[2] === nothing
    @test body[4].args[2].args[1:2] == [:include, _without_tests]
    # An `if` keeps its condition and its definitions.
    branch = code(body[5].args[2].args)
    @test Meta.isexpr(body[5], :if) && body[5].args[1] == :(haskey(ENV, "NOT_SET"))
    @test Meta.isexpr(branch[1], :(=)) && branch[1].args[1] == :(h())
    @test branch[2] === nothing
    @test isempty(_evaluated_tests(body[5]))
    # No file runs a test when it was not selected.
    @test filter(_PPL_TEST_FILES) do file
        text = read(joinpath(@__DIR__, file), String)
        !isempty(_evaluated_tests(_without_tests(Meta.parseall(text; filename = file))))
    end == ()

    # A thrown top-level test is recorded and the include continues.
    failures = Pair{String,Any}[]
    m = Module()
    Core.eval(m, :(macro test_boom() :(throw(ErrorException("boom"))) end))
    continuing = _continuing_tests(failures, "fixture")
    for ex in code(Meta.parseall("""
            @test_boom
            after = 1
            """).args)
        Core.eval(m, continuing(ex))
    end
    @test failures == ["fixture" => ErrorException("boom")]
    @test m.after == 1
    # A test set runs in its module, and calls the local function defined last
    # before the call, as in a file included directly.
    for ex in code(Meta.parseall("""
            module LocalFunctions
            using Test
            const called = Int[]
            @testset "one name twice" begin
                f() = 1
                push!(called, f())
                f() = 2
                push!(called, f())
            end
            end
            """).args)
        Core.eval(m, continuing(ex))
    end
    @test Core.eval(m, :(LocalFunctions.called)) == [1, 2]
    @test length(failures) == 1
    # A failing case does not end the loop over the others.
    @test _PPL_LOOP_FIXTURE.ran == [1, 2, 3]
    @test first.(_PPL_LOOP_FIXTURE.failures) == ["loop"]

    # A file that was not selected and does not load fails the run only with a
    # selected one, and is then listed beside it.
    mktempdir() do dir
        write(joinpath(dir, "absent.jl"), "using NoSuchPackageOfRKPPL\n")
        write(joinpath(dir, "passes.jl"), "nothing\n")
        write(joinpath(dir, "fails.jl"), "error(\"not as expected\")\n")
        names = ("absent.jl", "passes.jl", "fails.jl")
        failed(selected) = redirect_stdout(devnull) do
            env = Dict{String,String}(selected)
            [last(split(label)) for (label, _) in _run_ppl_test_files(names, env; dir)]
        end
        @test failed(["RKPPL_TEST_FILES" => "passes.jl"]) == []
        @test failed(["RKPPL_TEST_FILES" => "absent.jl"]) == ["absent.jl"]
        @test failed(["RKPPL_TEST_FILES" => "passes.jl,fails.jl"]) == ["fails.jl", "absent.jl"]
        @test failed([]) == ["absent.jl", "fails.jl"]
        # The progress of a run: its selected files alone, each when it ends.
        jax = joinpath(dir, "python")
        touch(jax)
        env = Dict("RKPPL_TEST_FILES" => "passes.jl,fails.jl", "RK_JAX_PYTHON" => jax)
        @test _ppl_progress(names, env, dir; minutes = Dict("fails.jl" => 0.25)) == [
            "queued test/passes.jl", "queued test/fails.jl 15.0 s",
            "start test/passes.jl", "scope test/passes.jl full", "passed test/passes.jl in s",
            "start test/fails.jl", "scope test/fails.jl full", "failed test/fails.jl in s"]
        # The time of a file that left tests out is not the time of the whole file.
        without_jax = Dict("RKPPL_TEST_FILES" => "passes.jl")
        @test _ppl_progress(names, without_jax, dir) == ["queued test/passes.jl",
            "start test/passes.jl", "passed test/passes.jl in s"]
        @test _PPL_SCOPE_FIXTURE == ["whole" => true, "failed" => true, "broken" => true,
            "skipped" => false, "nested" => false, "loop" => false, "earlier" => false,
            "failed and skipped" => false]
    end
    # Several processes at once: files that fail on a running time run alone
    # afterwards, and a process that fails, is killed or ends without the result
    # of a file fails the run.
    weights = Dict("a" => 3.0, "b" => 2.0, "c" => 1.0, "d" => 1.0)
    @test _ppl_process_parts(["a", "b", "timed", "c", "d"], 3; minutes = weights,
        timed = ("timed",)) ==
        ([["a"], ["b"], ["c", "d"]], ["timed"])
    @test issubset(_PPL_TIMED_FILES, _PPL_TEST_FILES)
    mktempdir() do dir
        stub = joinpath(dir, "stub.jl")
        write(stub, """
            name = ENV["RKPPL_TEST_FILES"]
            name == "killed" && ccall(:kill, Cint, (Cint, Cint), getpid(), 9)
            name == "quits" || println("TEST_FILE passed test/", name, " 0.1 s")
            exit(name == "fails" ? 3 : 0)
            """)
        problems = redirect_stdout(devnull) do
            _ppl_run_processes(`$(Base.julia_cmd()) --startup-file=no $stub`,
                ["passes", "fails", "killed", "quits"], 4; minutes = weights, timed = ())
        end
        @test Dict(problems) == Dict("fails" => "exit code 3", "killed" => "stopped by signal 9",
            "quits" => "no result for quits")
        # The script as CI starts it, beside a `runtests.jl` that fails one file.
        for name in ("processes.jl", "sharding.jl", "shard_minutes.toml")
            cp(joinpath(@__DIR__, name), joinpath(dir, name))
        end
        foreach(name -> touch(joinpath(dir, name)), ("test_a.jl", "test_b.jl"))
        # Each process runs the script again, as this test does in every group:
        # the inner run must leave the logs of the outer one alone.
        write(joinpath(dir, "runtests.jl"), """
            name = ENV["RKPPL_TEST_FILES"]
            name == ENV["FAILS"] && exit(3)
            haskey(ENV, "INNER") || run(addenv(`\$(Base.julia_cmd()) --startup-file=no \$(joinpath(@__DIR__, "processes.jl")) 1`,
                "INNER" => "1", "FAILS" => ""))
            println("TEST_FILE passed test/", name, " 0.1 s")
            """)
        script = `$(Base.julia_cmd()) --startup-file=no $(joinpath(dir, "processes.jl")) 2`
        for (fails, code) in ("" => 0, "test_b.jl" => 1)
            log = joinpath(dir, "script.log")
            process = run(pipeline(ignorestatus(addenv(script, "FAILS" => fails,
                "RKPPL_TEST_FILES" => "test_a.jl,test_b.jl",
                "RKPPL_TEST_LOGS" => joinpath(dir, "logs"))); stdout = log, stderr = log))
            @test process.exitcode == code
            @test occursin("TEST_FILE passed test/test_a.jl", read(log, String))
            @test occursin("in the process of test_b.jl: exit code 3", read(log, String)) == (code == 1)
        end
    end
    @test _throw_ppl_test_failures(Pair{String,Any}[]) === nothing
    @test_throws ErrorException redirect_stdout(() -> _throw_ppl_test_failures(failures), devnull)

    # A construction failure supplements an existing test failure. Simulate
    # one increment without actually evaluating a generated definition.
    before = PPLConstructionChecks.count_generated()
    PPLConstructionChecks.check_file!(failures, "clean", before)
    @test length(failures) == 1
    PPLConstructionChecks.check_file!(failures, "model", before - 1)
    @test first.(failures) == ["fixture", "model"]
    @test occursin("construction code", sprint(showerror, last(failures).second))
end

_throw_ppl_test_failures(_PPL_TEST_FAILURES)
