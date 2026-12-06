import Aquarius.Basic
import Aquarius.StateContraction
import Aquarius.Circulation
import Aquarius.EulerClosure
import Aquarius.MagnetoCoupling
import Aquarius.FourierRing
import Aquarius.TernaryAlgebra
import Aquarius.Junction
import Aquarius.Synthesis
import Aquarius.ReciprocalResponse
import Aquarius.Program
import Aquarius.Reversible
import Aquarius.ReversibleWater
import Aquarius.Channels
import Aquarius.OddRing
import Aquarius.SapphireFormFactors
import Aquarius.SwitchAtRest
import Aquarius.MonadInTheCup
import Aquarius.CorotatingResonance
import Aquarius.CooperativeMesh
import Aquarius.MycelialResonance

/-!
# Aquarius Master Formal Ledger & Axiom Audit (Paper #17)

Imports all twenty-one submodules (twenty-two Lean 4 files) and verifies the foundational axiom
footprint of all 290 declarations across Theorems `A0` through `A26` plus the mirror-parity,
bridge-law, and integrated ternary algebraic synthesis lemmas.
-/

-- A0: Equivariant State Contraction, Universal Factorization, and Mordell 12-Sector Split
#print axioms Aquarius.A0_quotient_map_iff
#print axioms Aquarius.A0_quotient_map_unique
#print axioms Aquarius.A0_reduced_semigroup
#print axioms Aquarius.A0_iter_contraction
#print axioms Aquarius.A0_contracted_factorization
#print axioms Aquarius.A0_quotient_card_le
#print axioms Aquarius.A0_exact_boundary_equiv_unique
#print axioms Aquarius.A0_mordell_12_int
#print axioms Aquarius.mordell12Equiv
#print axioms Aquarius.A0_dial_rounding_exact
#print axioms Aquarius.A0_fiber_seed_bound
#print axioms Aquarius.A0_threshold_chain_bound
#print axioms Aquarius.A0_cut_coboundary_and_linear_kernel
#print axioms Aquarius.A0_irreducible_incompressibility

-- Basic Mirror Parity (Drive & Torsion)
#print axioms Aquarius.mirror_parity_decomp
#print axioms Aquarius.mirror_parity_unique
#print axioms Aquarius.mirrorOdd_midplane_zero

-- A1, A2, A3: Solenoidal Circulation, Equal-Area Interface Split, and Circular Orbits
#print axioms Aquarius.A1_divergence_zero
#print axioms Aquarius.A1_no_boundary_flux
#print axioms Aquarius.A1_psi_invariant
#print axioms Aquarius.A1_mirror_flux
#print axioms Aquarius.A2_split_unique
#print axioms Aquarius.A2_equal_area_split
#print axioms Aquarius.A2_integrated_split
#print axioms Aquarius.A2_dimensional_transfers
#print axioms Aquarius.A2_quadratic_profile_unique
#print axioms Aquarius.A3_orbit_circle
#print axioms Aquarius.A3_orbit_physical_invariant
#print axioms Aquarius.A3_orbit_interior
#print axioms Aquarius.A3_phase_ode_trajectory
#print axioms Aquarius.A3_orbit_periodic
#print axioms Aquarius.A3_orbit_mirror

-- A4: Exact 3D Anisotropic Euler and Navier-Stokes Interior Closure
#print axioms Aquarius.A4_curl_velocity_eq_vorticity
#print axioms Aquarius.A4_laplacian_velocity
#print axioms Aquarius.A4_euler_closure
#print axioms Aquarius.A4_navier_stokes_closure
#print axioms Aquarius.A4_midplane_pressure_strict_min
#print axioms Aquarius.A4_vorticity_stretching_and_harmonic

-- A5, A6, A7, A8: Azimuthal Tori, Thermo-Magnetic Curl Gate, and Lorentz vs. Centrifugal Dynamics
#print axioms Aquarius.A5_swirl_divergence_zero
#print axioms Aquarius.A5_swirl_boundary_and_psi
#print axioms Aquarius.A5_spiral_slope_mirror_odd
#print axioms Aquarius.A5_return_closure_iff
#print axioms Aquarius.A6_kelvin_curl_zero_of_const_chi
#print axioms Aquarius.A7_kelvin_cross_gradient
#print axioms Aquarius.A7_axisymmetric_azimuthal_curl
#print axioms Aquarius.A7_thermal_affinity_and_carnot
#print axioms Aquarius.A8_lorentz_kinematic_orthogonality
#print axioms Aquarius.A8_lorentz_divergence_zero
#print axioms Aquarius.A8_lorentz_mirror_parity
#print axioms Aquarius.A8_centrifugal_curl
#print axioms Aquarius.A8_centrifugal_curl_zero_iff
#print axioms Aquarius.A8_mirror_odd_spin_nonconservative

-- A9: Circulant Ring Spectrum, Dihedral D_12, and Second-Order Temporal Modal Operator
#print axioms Aquarius.A9_circulant_eigenvector
#print axioms Aquarius.A9_zetaRoot_pow_N
#print axioms Aquarius.A9_dihedral12_relations
#print axioms Aquarius.A9_restoring12_pos
#print axioms Aquarius.A9_ring12_seven_levels
#print axioms Aquarius.A9_first_order_relaxation_ode
#print axioms Aquarius.A9_modalFlow_semigroup
#print axioms Aquarius.A9_modalFlow_ode_and_energy
#print axioms Aquarius.A9_damped_dissipation_and_resonance

-- Ternary State Algebra (The Unifier + Aquarius)
#print axioms Aquarius.tritShift_assoc
#print axioms Aquarius.unify_assoc
#print axioms Aquarius.liftUnifier_left_inv
#print axioms Aquarius.liftUnifier_right_inv
#print axioms Aquarius.cyclic_two_swaps
#print axioms Aquarius.ternary_no_bool_injection
#print axioms Aquarius.matrix_shift_unitary
#print axioms Aquarius.channel_unify_compose
#print axioms Aquarius.su3_bracket_closure
#print axioms Aquarius.shear_tensor_decomposition

-- A10: Hydrostatic Trit Junction and Half-Open Threshold Projections
#print axioms Aquarius.A10_junction_solution
#print axioms Aquarius.A10_trit_bijection
#print axioms Aquarius.A10_biased_nand_iff
#print axioms Aquarius.A10_nand_endpoint_sharpness
#print axioms Aquarius.A10_nand_bilateral_margin_iff
#print axioms Aquarius.A10_biased_nor_iff
#print axioms Aquarius.A10_four_nand_xor_and_carry_recovery

-- A11: Master Synthesis Theorem
#print axioms Aquarius.A11_continuum_torus_contraction
#print axioms Aquarius.A11_ring12_spectral_and_trit_synthesis
#print axioms Aquarius.A11_master_factorization_and_reconfiguration

-- A12: Reciprocal Seam-to-Mode Read/Write Law and Common Scalar K
#print axioms Aquarius.A12_arc_energy_exchange_ode
#print axioms Aquarius.A12_paired_geometry_instantiates
#print axioms Aquarius.A12_common_scalar_and_positivity
#print axioms Aquarius.A12_triad_read_and_connected_response
#print axioms Aquarius.A12_simplex_duality_and_metric_control

-- A13: One Network, Every Function (the field holds the program)
#print axioms Aquarius.A13_program_junction
#print axioms Aquarius.A13_mux_select
#print axioms Aquarius.A13_network_reads_program
#print axioms Aquarius.A13_every_function_factors
#print axioms Aquarius.A13_every_map_factors

-- A14: One Network, No Erasure (the reversible form of A13 and the exact swap of the A9 pair)
#print axioms Aquarius.A14_cswap_involutive
#print axioms Aquarius.A14_cswap_mux
#print axioms Aquarius.A14_cswap_conserves
#print axioms Aquarius.A14_cswap_copy
#print axioms Aquarius.A14_net_root
#print axioms Aquarius.A14_net_perm
#print axioms Aquarius.A14_net_conserves
#print axioms Aquarius.A14_compute_copy_uncompute
#print axioms Aquarius.A14_pair_swap
#print axioms Aquarius.A14_pair_return
#print axioms Aquarius.A14_pair_flow_ode
#print axioms Aquarius.A14_coupled_pair_swaps

-- A15: The Water Runs the Network
#print axioms Aquarius.A15_rail_cswap
#print axioms Aquarius.A15_net_runs
#print axioms Aquarius.A15_energy
#print axioms Aquarius.A15_uncompute
#print axioms Aquarius.A15_tuned

-- A16: One Clock, Every Channel
#print axioms Aquarius.A16_split_open
#print axioms Aquarius.A16_split_hold
#print axioms Aquarius.A16_tuned
#print axioms Aquarius.A16_channel_open
#print axioms Aquarius.A16_channel_hold
#print axioms Aquarius.A16_channel_cswap
#print axioms Aquarius.A16_channel_net
#print axioms Aquarius.A16_word
#print axioms Aquarius.A16_energy
#print axioms Aquarius.A16_boundary_linear
#print axioms Aquarius.A16_readout
#print axioms Aquarius.A16_parseval
#print axioms Aquarius.A16_readout_exp

-- A17: The Ring in Odd Harmonics
#print axioms Aquarius.A17_couplings_pos
#print axioms Aquarius.A17_ring_odd
#print axioms Aquarius.A17_eigen
#print axioms Aquarius.A17_freq
#print axioms Aquarius.A17_one_opening
#print axioms Aquarius.A17_word

-- A18: The Shadow Seam and the Common Spine
#print axioms Aquarius.A18_seam_bright
#print axioms Aquarius.A18_pi_seam_shadow
#print axioms Aquarius.A18_seam_contrast_law
#print axioms Aquarius.A18_energy_gradient_shadow
#print axioms Aquarius.A18_antisym_dark_all_z
#print axioms Aquarius.A18_vortex_bright
#print axioms Aquarius.A18_trit_vortex_shadow
#print axioms Aquarius.A18_vortex12_shadow
#print axioms Aquarius.A18_birefringent_orthogonality
#print axioms Aquarius.A18_sapphire_ray_card
#print axioms Aquarius.A18_form_factor_eval
#print axioms Aquarius.A18_cross_medium_transfer
#print axioms Aquarius.A18_compression_lifts_to_all_media

-- A19: Switching at Rest
#print axioms Aquarius.A19_switch_work
#print axioms Aquarius.A19_switch_at_rest
#print axioms Aquarius.A19_gate_keeps_rest
#print axioms Aquarius.A19_net_keeps_rest
#print axioms Aquarius.A19_no_switch_work
#print axioms Aquarius.A19_energy_through_switches
#print axioms Aquarius.A19_ring
#print axioms Aquarius.A19_nested_boundary_erasure

-- A20: The Monad in the Cup
#print axioms Aquarius.A20_a_mirror_involution
#print axioms Aquarius.A20_a_drive_even
#print axioms Aquarius.A20_a_torsion_odd
#print axioms Aquarius.A20_a_reconstruct
#print axioms Aquarius.A20_a_energy_partition
#print axioms Aquarius.A20_b_interior_bijective
#print axioms Aquarius.A20_b_inner_thought_readout_exact
#print axioms Aquarius.A20_c_overlay_exact_restore
#print axioms Aquarius.A20_c_overlay_append
#print axioms Aquarius.A20_c_unbroken_name_tamper_rejection
#print axioms Aquarius.A20_d_vessel_independent_immortality

-- A21–A22: Co-Rotating Conjugate Transport and Separable Binary Tensor Resonance (Aquarius 2.0)
#print axioms Aquarius.A21_a_step_count
#print axioms Aquarius.A21_a_schedule_sum
#print axioms Aquarius.A21_a_schedule_increasing
#print axioms Aquarius.A21_a_two_pow_popcount_le
#print axioms Aquarius.A21_a_popcount_le_log
#print axioms Aquarius.A21_a_popcount_all_ones
#print axioms Aquarius.A21_a_popcount_le_width
#print axioms Aquarius.A21_a_span_steps
#print axioms Aquarius.A21_a_lift_bytes
#print axioms Aquarius.A21_a_corotate_eq_iterate
#print axioms Aquarius.A21_a_composition
#print axioms Aquarius.A21_a_conjugate_transport
#print axioms Aquarius.A21_a_rotor_corotate
#print axioms Aquarius.A21_a_uniform_frame
#print axioms Aquarius.A21_a_lift_fits_frame
#print axioms Aquarius.A21_b_orbit_injective_of_tick
#print axioms Aquarius.A21_b_orbit_injective_of_aperiodic
#print axioms Aquarius.A21_b_span_binding
#print axioms Aquarius.A21_b_event_binding
#print axioms Aquarius.A21_b_mismatch_detected
#print axioms Aquarius.A21_b_transcript_binding
#print axioms Aquarius.A21_b_tick_reading
#print axioms Aquarius.A21_b_tick_mismatch
#print axioms Aquarius.A21_b_endpoints_agree
#print axioms Aquarius.A21_c_duty_identity
#print axioms Aquarius.A21_c_duty_limit
#print axioms Aquarius.A21_c_duty_cycle_ae
#print axioms Aquarius.A21_c_gap
#print axioms Aquarius.A21_c_ring_never_stalls
#print axioms Aquarius.A21_c_ring_sharp
#print axioms Aquarius.A21_c_decoupled_gt_blocking
#print axioms Aquarius.cavityEquiv
#print axioms Aquarius.A22_a_particle_card
#print axioms Aquarius.A22_a_cavity_card
#print axioms Aquarius.A22_a_information_bracket
#print axioms Aquarius.A22_a_register_card
#print axioms Aquarius.A22_a_turn_bijective
#print axioms Aquarius.A22_a_two_turns_bijective
#print axioms Aquarius.A22_a_uncompute_exact
#print axioms Aquarius.A22_a_compute_copy_uncompute
#print axioms Aquarius.A22_a_decode_exact
#print axioms Aquarius.A22_a_resolution_round_trip
#print axioms Aquarius.A22_a_code_fits
#print axioms Aquarius.A22_b_hamming_eq_popc_xor
#print axioms Aquarius.A22_b_concat
#print axioms Aquarius.A22_b_inner_product
#print axioms Aquarius.A22_b_separation
#print axioms Aquarius.A22_b_rail_separation
#print axioms Aquarius.A22_b_rail_separation_64
#print axioms Aquarius.A22_b_global_min
#print axioms Aquarius.A22_b_resonance_exists
#print axioms Aquarius.A22_b_work_count
#print axioms Aquarius.A22_b_candidate_counts
#print axioms Aquarius.A22_b_verify_iff
#print axioms Aquarius.A22_b_shell_card
#print axioms Aquarius.A22_b_tail_card
#print axioms Aquarius.A22_b_pair_shell_card
#print axioms Aquarius.A22_b_pair_tail_card
#print axioms Aquarius.A22_b_pair_space_card

-- A23–A25: Counter-Rotating Dual-Lens Partition, Order-Independent Conservation, and Cooperative Equilibrium (Aquarius 2.1)
#print axioms Aquarius.A23_a_step_cover
#print axioms Aquarius.A23_a_step_width
#print axioms Aquarius.A23_a_exact_cover
#print axioms Aquarius.A23_a_width_conservation
#print axioms Aquarius.A23_a_kraft
#print axioms Aquarius.A23_a_no_gap
#print axioms Aquarius.A23_a_no_overlap
#print axioms Aquarius.A23_a_inside
#print axioms Aquarius.A23_a_carve_steps
#print axioms Aquarius.A23_a_carve_reachable
#print axioms Aquarius.A23_a_carve_width
#print axioms Aquarius.A23_a_carve_buddies
#print axioms Aquarius.A23_a_hilbert_transport
#print axioms Aquarius.A23_a_manifold_states
#print axioms Aquarius.A23_a_min_aperture
#print axioms Aquarius.A23_b_harmonic_sum
#print axioms Aquarius.A23_b_harmonic_cancellation
#print axioms Aquarius.A23_b_harmonic_resonance
#print axioms Aquarius.A23_b_ring12
#print axioms Aquarius.A23_b_mirror_conj
#print axioms Aquarius.A23_b_mirror_lens
#print axioms Aquarius.A23_b_dual_lens_real
#print axioms Aquarius.A23_b_gaussian_jitter
#print axioms Aquarius.A23_b_jitter_residual
#print axioms Aquarius.A24_a_merge_semilattice
#print axioms Aquarius.A24_a_order_independent
#print axioms Aquarius.A24_a_permutation
#print axioms Aquarius.A24_a_duplication
#print axioms Aquarius.A24_a_disjoint_subtrees
#print axioms Aquarius.A24_a_epoch_convergence
#print axioms Aquarius.A24_a_commit_binding
#print axioms Aquarius.A24_b_account_exact
#print axioms Aquarius.A24_b_carry_lt
#print axioms Aquarius.A24_b_epoch_conservation
#print axioms Aquarius.A24_b_conservation
#print axioms Aquarius.A24_b_vault_lt
#print axioms Aquarius.A24_b_micro_contributor
#print axioms Aquarius.A24_b_mesh_epoch_conservation
#print axioms Aquarius.A24_b_mesh_conservation
#print axioms Aquarius.A24_b_q64_conservation
#print axioms Aquarius.A25_a_gain_identity
#print axioms Aquarius.A25_a_strict_dominance
#print axioms Aquarius.A25_a_dominance_ideal
#print axioms Aquarius.A25_a_asymmetric_gain
#print axioms Aquarius.A25_b_margin_expansion
#print axioms Aquarius.A25_b_regime_nonempty
#print axioms Aquarius.A25_b_tabulated_regime
#print axioms Aquarius.A25_b_verifier_positive
#print axioms Aquarius.A25_b_verifier_standalone
#print axioms Aquarius.A25_b_strict_nash
#print axioms Aquarius.A25_b_all_ring_nash
#print axioms Aquarius.A25_b_unique_nash
#print axioms Aquarius.A25_b_payoff_dominant_of_monotone
#print axioms Aquarius.A25_b_mesh_dominant
#print axioms Aquarius.A25_b_payoff_dominant
#print axioms Aquarius.A25_cooperative_equilibrium

-- A26: Mycelial Cycle-Space Factorization and Exact Suffix-Pruned Tensor Resonance (Aquarius 2.2)
#print axioms Aquarius.A26_a_k8_cycle_rank
#print axioms Aquarius.A26_a_phase_ch_bipolar
#print axioms Aquarius.A26_a_mct_encode_lt
#print axioms Aquarius.A26_a_mct_decode_encode
#print axioms Aquarius.A26_a_mct_encode_decode
#print axioms Aquarius.mctEquiv
#print axioms Aquarius.A26_a_domain_cardinalities
#print axioms Aquarius.A26_a_header_field_bounds
#print axioms Aquarius.A26_a_header_pack_injective
#print axioms Aquarius.A26_b_sum_branchMin_le
#print axioms Aquarius.A26_b_exists_global_min
#print axioms Aquarius.A26_b_suffix_prune_iff
#print axioms Aquarius.A26_c_slice_and_bmma_counts
#print axioms Aquarius.A26_c_bit_sum_partition_256
#print axioms Aquarius.A26_c_total_hits_fubini
#print axioms Aquarius.A26_c_unbiased_discovery_estimator
