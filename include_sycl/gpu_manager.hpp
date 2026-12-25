/*
 * GANSU: GPU Accelerated Numerical Simulation Utility
 *
 * Copyright (c) 2025-2026, Mitsuru Ikei
 * Copyright (c) 2025-2026, Hiroshima University and Fujitsu Limited
 * All rights reserved.
 *
 * This software is licensed under the BSD 3-Clause License.
 * You may obtain a copy of the license in the LICENSE file
 * located in the root directory of this source tree or at:
 * https://opensource.org/licenses/BSD-3-Clause
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */


#pragma once

#ifdef GANSU_CPU_ONLY
#include "cuda_compat.hpp"
#else
#include <sycl/sycl.hpp>
#endif
#include <iostream>
#include <stdexcept>

#include "types.hpp"
#include "profiler.hpp"
#include "gpu_kernels.hpp"
#include "utils.hpp" // THROW_EXCEPTION

namespace gansu::gpu{

// ============================================================================
// GPU availability detection (runtime)
// ============================================================================

/// Call once at startup to detect GPU availability.
void initialize_gpu();

/// Returns true if a CUDA-capable GPU is available.
bool gpu_available();

/// Force CPU-only mode (disable GPU even if available).
void disable_gpu();

/// Re-enable GPU detection (reset and re-detect).
void enable_gpu();


// prototype declarations
void invertSqrtElements(real_t* d_vectors, const size_t size, const double threshold=1e-6);
void invertElements(real_t* d_vectors, const size_t size);
sycl::event transposeMatrix(sycl::queue& q, real_t* d_matrix, const int size,const std::vector<sycl::event>& deps = {});
void transposeMatrixInPlace(real_t* d_matrix, const int size);
void makeDiagonalMatrix(const real_t* d_vector, real_t* d_matrix, const int size);
real_t computeMatrixTrace(const real_t* d_matrix, const int size);
int eigenDecomposition(const real_t* d_matrix, real_t* d_eigenvalues, real_t* d_eigenvectors, const int size);
sycl::event eigenDecomposition(sycl::queue& workq, const real_t *d_matrix, real_t *d_eigenvalues, real_t *d_eigenvectors, const int size, const std::vector<sycl::event>& deps = {});
int eigenDecompositionNonSymmetric(const real_t* d_matrix, real_t* d_eigenvalues, real_t* d_eigenvectors, const int size);
int partialEigenDecomposition(const real_t* d_matrix, real_t* d_eigenvalues, real_t* d_eigenvectors, const int size, const int num_eigenvalues);
void matrixMatrixProduct(const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, const int size, const bool transpose_A = false, const bool transpose_B = false, const bool accumulate=false);
sycl::event matrixMatrixProduct(sycl::queue& q, const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, const int size, const bool transpose_A = false, const bool transpose_B = false, const bool accumulate=false, const std::vector<sycl::event>& deps = {});
void matrixMatrixProductRect(const double* d_A, const double* d_B, double* d_C, const int M, const int N, const int K, const bool transpose_A = false, const bool transpose_B = false, const bool accumulate = false, const double alpha = 1.0);
void matrixMatrixProductBatched(const double* d_A, const double* d_B, double* d_C, const int M, const int N, const int K, const long long strideA, const long long strideB, const long long strideC, const int batchCount, const bool transpose_A = false, const bool transpose_B = false, const bool accumulate = false, const double alpha = 1.0);
sycl::event weightedMatrixSum(sycl::queue& q, const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, const double weight_A, const double weight_B, const int size);
sycl::event matrixAddition(sycl::queue& q, const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, const int size);
sycl::event matrixSubtraction(sycl::queue& q, const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, const int size);
double innerProduct(const double* d_vector_A, const double* d_vector_B, double* result, const int size);
void invertMatrix(double* d_A, const int N);
void choleskyDecomposition(double* d_A, const int N);

//void computeCoreHamiltonianMatrix(const std::vector<ShellTypeInfo>& shell_type_infos, Atom* d_atoms, PrimitiveShell* d_primitive_shells, real_t* d_boys_grid, real_t* d_cgto_normalization_factors, real_t* d_overlap_matrix, real_t* d_core_hamiltonian_matrix, const int num_atoms, const int num_basis, const bool verbose=false);
void computeCoreHamiltonianMatrix(const std::vector<ShellTypeInfo>& shell_type_infos, Atom* d_atoms, PrimitiveShell* d_primitive_shells, real_t* d_boys_grid, real_t* d_cgto_normalization_factors, real_t* d_overlap_matrix, real_t* d_core_hamiltonian_matrix, const int num_atoms, const int num_basis, const std::string int1e_method, const bool verbose=false);
void computeCoefficientMatrix(const real_t* d_fock_matrix, const real_t* d_transform_matrix, real_t* d_coefficient_matrix, const int num_basis, real_t* d_orbital_energies=nullptr);

//void computeERIMatrix(const std::vector<ShellTypeInfo>& shell_type_infos, const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors, real_t* d_eri_matrix, const real_t schwarz_screening_threshold,  const int num_basis, const bool verbose=false);
void computeERIMatrix(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors,  real_t* d_eri_matrix, const real_t* d_schwarz_upper_bound_factors, const real_t schwarz_screening_threshold, const int num_basis, const bool verbose) ;

/// Direct MP2 half-transformation: H(mu,nu,la,i) = sum_sigma (mu nu|la sigma) C(sigma,i)
/// d_half must be pre-zeroed, shape (nao, nao, nao, block_occ).
void computeHalfTransformedERI(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors, real_t* d_half, const real_t* d_schwarz_upper_bound_factors, const real_t schwarz_screening_threshold, const int num_basis, const real_t* d_C, int i_start, int block_occ);

void computeTwoCenterERIs(const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos, const PrimitiveShell* d_auxiliary_primitive_shells, const real_t* d_auxiliary_cgto_normalization_factors, real_t* d_two_center_eri, const int num_auxiliary_basis, const real_t* d_boys_grid, const real_t* d_auxiliary_schwarz_upper_bound_factors, const real_t schwarz_screening_threshold, const bool verbose=false);
void computeThreeCenterERIs(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const PrimitiveShell* d_primitive_shells, const real_t* d_cgto_normalization_factors, const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos, const PrimitiveShell* d_auxiliary_primitive_shells, const real_t* d_auxiliary_cgto_normalization_factors, real_t* d_three_center_eri, const size_t2* d_primitive_shell_pair_indices, const int num_basis, const int num_auxiliary_basis, const real_t* d_boys_grid, const real_t* d_schwarz_upper_bound_factors, const real_t* d_auxiliary_schwarz_upper_bound_factors, const real_t schwarz_screening_threshold, const bool verbose=false);

/// Compute 3-center ERIs for a single auxiliary shell type into a chunk buffer.
/// Uses pointer-offset trick: output is written to d_chunk[r - aux_basis_offset, μ, ν].
/// @param aux_type_index Which auxiliary shell type to compute (index into auxiliary_shell_type_infos)
/// @param aux_basis_offset Subtracted from c->basis_index for local indexing into d_chunk
/// @param nfunc_chunk Number of auxiliary basis functions in this chunk (size of leading dim)
void computeThreeCenterERIs_for_aux_type(sycl::queue& workq,
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells,
    const real_t* d_cgto_normalization_factors,
    const ShellTypeInfo& aux_shell_info,
    int aux_type_angular_momentum,
    const PrimitiveShell* d_auxiliary_primitive_shells,
    const real_t* d_auxiliary_cgto_normalization_factors,
    real_t* d_chunk,
    const size_t2* d_primitive_shell_pair_indices,
    const int num_basis,
    const int num_auxiliary_basis,
    const real_t* d_boys_grid,
    const real_t* d_schwarz_upper_bound_factors,
    const real_t* d_auxiliary_schwarz_upper_bound_factors,
    const real_t schwarz_screening_threshold,
    size_t aux_basis_offset,
    int nfunc_chunk);


void computeDensityMatrix_RHF(const real_t* d_coefficient_matrix, real_t* d_density_matrix, const int num_electron, const int num_basis);
void computeDensityMatrix_UHF(const real_t* d_coefficient_matrix, real_t* d_density_matrix, const int num_electron, const int num_basis);
void computeDensityMatrix_ROHF(const real_t* d_coefficient_matrix, real_t* d_density_matrix_closed, real_t* d_density_matrix_open, real_t* d_density_matrix, const int num_closed, const int num_open, const int num_basis);

void computeFockMatrix_RHF(const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const real_t* d_eri, real_t* d_fock_matrix, const int num_basis);
void computeFockMatrix_UHF(const real_t* d_density_matrix_a, const real_t* d_density_matrix_b, const real_t* d_core_hamiltonian_matrix, const real_t* d_eri, real_t* d_fock_matrix_a, real_t* d_fock_matrix_b, const int num_basis);
void computeFockMatrix_ROHF(const real_t* d_density_matrix_closed, const real_t* d_density_matrix_open, const real_t* d_core_hamiltonian_matrix, const real_t* d_coefficient_matrix, const real_t* d_overlap_matrix, const real_t* d_eri, const ROHF_ParameterSet ROH_parameters, real_t* d_fock_matrix_closed, real_t* d_fock_matrix_open, real_t* d_fock_matrix, const int num_closed, const int num_open, const int num_basis);

real_t computeEnergy_RHF(const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const real_t* d_fock_matrix, const int num_basis);
real_t computeEnergy_UHF(const real_t* d_density_matrix_a, const real_t* d_density_matrix_b, const real_t* d_core_hamiltonian_matrix, const real_t* d_fock_matrix_a, const real_t* d_fock_matrix_b, const int num_basis);
real_t computeEnergy_ROHF(const real_t* d_density_matrix_closed, const real_t* d_density_matrix_open, const real_t* d_core_hamiltonian_matrix, const real_t* d_fock_matrix_closed, const real_t* d_fock_matrix_open, const int num_basis);

real_t computeOptimalDampingFactor_RHF(const real_t* d_fock_matrix, const real_t* d_prev_fock_matrix, const real_t* d_density_matrix, const real_t* d_prev_density_matrix, const int num_basis);
real_t computeOptimalDampingFactor_ROHF(const real_t* d_fock_matrix, const real_t* d_prev_fock_matrix, const real_t* d_density_matrix, const real_t* d_prev_density_matrix, const int num_basis);
real_t computeOptimalDampingFactor_UHF(const real_t* d_fock_matrix_a, const real_t* d_prev_fock_matrix_a, const real_t* d_density_matrix_a, const real_t* d_prev_density_matrix_a, const real_t* d_fock_matrix_b, const real_t* d_prev_fock_matrix_b, const real_t* d_density_matrix_b, const real_t* d_prev_density_matrix_b, const int num_basis);
void damping(real_t* d_matrix_new, real_t* d_matrix_old, const real_t alpha, int num_basis);

void computeDIISErrorMatrix(const real_t* d_overlap_matrix, const real_t* d_transform_matrix, const real_t* d_fock_matrix, const real_t* d_density_matrix, real_t* d_diis_error_matrix, const int num_basis, const bool is_include_transform = false);
void computeFockMatrixDIIS(real_t* d_error_matrices, real_t* d_fock_matrices, real_t* d_new_fock_matrix, const int num_prev, const int num_basis);

void computeInitialCoefficientMatrix_GWH(const real_t* d_core_hamiltonian_matrix, const real_t* d_overlap_matrix, const real_t* d_transform_matrix, real_t* d_coefficient_matrix, const int num_basis);

void compute_RI_IntermediateMatrixB(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const PrimitiveShell* d_primitive_shells, const real_t* d_cgto_normalization_factors, const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos, const PrimitiveShell* d_auxiliary_primitive_shells, const real_t* d_auxiliary_cgto_normalization_factors, real_t* d_intermediate_matrix_B, const size_t2* d_primitive_shell_pair_indices, const real_t* d_schwarz_upper_bound_factors, const real_t* d_auxiliary_schwarz_upper_bound_factors, const real_t schwarz_screening_threshold, const int num_basis, const int num_auxiliary_basis, const real_t* d_boys_grid, const bool verbose);
void computeIntermediateMatrixB(const real_t* d_three_center_eri, const real_t* d_two_center_eri, real_t* d_intermediate_matrix_B, const int num_basis, const int num_auxiliary_basis);
//void computeFockMatrix_RI_RHF(const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const real_t* d_intermediate_matrix_B, real_t* d_fock_matrix, const int num_basis, const int num_auxiliary_basis, real_t* d_J, real_t* d_K, real_t* d_W, real_t* d_T, real_t* d_V);
void computeFockMatrix_RI_RHF_with_density_matrix(const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const real_t* d_intermediate_matrix_B, real_t* d_fock_matrix, const int num_basis, const int num_auxiliary_basis, real_t* d_J, real_t* d_K, real_t* d_W, real_t* d_T, real_t* d_V);
void computeFockMatrix_RI_RHF_with_coefficient_matrix(const real_t* d_coefficient_matrix, const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const real_t* d_intermediate_matrix_B, real_t* d_fock_matrix, const int num_basis, const int num_auxiliary_basis, const int num_occ, real_t* d_J, real_t* d_K, real_t* d_W, real_t* d_X, real_t* d_X_packed);
void computeFockMatrix_RI_UHF(const real_t* d_density_matrix_a, const real_t* d_density_matrix_b, const real_t* d_core_hamiltonian_matrix, const real_t* d_intermediate_matrix_B, real_t* d_fock_matrix_a, real_t* d_fock_matrix_b, const int num_basis, const int num_auxiliary_basis);
void computeFockMatrix_RI_ROHF(const real_t* d_density_matrix_closed, const real_t* d_density_matrix_open, const real_t* d_core_hamiltonian_matrix, const real_t* d_coefficient_matrix, const real_t* d_overlap_matrix, const real_t* d_intermediate_matrix_B, const ROHF_ParameterSet ROH_parameters, real_t* d_fock_matrix_closed, real_t* d_fock_matrix_open, real_t* d_fock_matrix, const int num_closed, const int num_open, const int num_basis, const int num_auxiliary_basis);
//void computeFockMatrix_Direct_RHF(const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const PrimitiveShell* d_primitive_shells, const sycl::int2* d_primitive_shell_pair_indices, const real_t* d_cgto_normalization_factors, const real_t* d_boys_grid, const real_t* d_schwarz_upper_bound_factors, const real_t  schwarz_screening_threshold, real_t* d_fock_matrix, const int num_basis, std::vector<int*>& d_global_counters, std::vector<int*>& d_min_skipped_columns, real_t* d_fock_matrix_replicas, const int num_fock_replicas, const int verbose);
void computeFockMatrix_Direct_RHF(const real_t* d_density_matrix, real_t* d_density_matrix_diff, real_t* d_density_matrix_diff_shell, const real_t* d_core_hamiltonian_matrix, const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const PrimitiveShell* d_primitive_shells, const sycl::int2* d_primitive_shell_pair_indices, const real_t* d_cgto_nomalization_factors, const real_t* d_boys_grid, const real_t* d_schwarz_upper_bound_factors, const real_t  schwarz_screening_threshold, real_t* d_fock_matrix, real_t* d_fock_matrix_prev, const int num_basis, std::vector<int*>& d_global_counters, std::vector<int*>& d_min_skipped_columns, real_t* d_fock_matrix_replicas, const int num_fock_replicas, const int verbose, bool& is_first_call);


std::vector<double> computeSkeletonHessian_RHF(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const Atom* d_atoms, const real_t* d_density_matrix, const real_t* d_coefficient_matrix, const real_t* d_orbital_energies, const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors, const int num_atoms, const int num_basis, const int num_electron, const bool verbose);

std::vector<double> computeEnergyGradient_RHF(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const Atom* d_atoms, const real_t* d_density_matrix, const real_t* d_coefficient_matrix, const real_t* d_orbital_energies, const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors, const int num_atoms, const int num_basis, const int num_electron, const bool verbose);

/// Generalized gradient: separate densities for 1-electron, overlap (W), and 2-electron terms.
/// d_density_1el: for kinetic + nuclear attraction derivatives
/// d_W_matrix_ext: for overlap derivative (pass nullptr to compute HF W internally)
/// d_density_2el: for ERI derivative (Coulomb + Exchange)
std::vector<double> computeEnergyGradient_general(
    const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const Atom* d_atoms,
    const real_t* d_density_1el, const real_t* d_W_matrix_ext, const real_t* d_density_2el,
    const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors,
    const int num_atoms, const int num_basis, const bool verbose,
    const real_t* d_gamma_4idx = nullptr);  // optional 4-index 2-PDM correction for MP2

std::vector<double> computeEnergyGradient_UHF(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const Atom* d_atoms, const real_t* d_density_matrix_a, const real_t* d_density_matrix_b, const real_t* d_coefficient_matrix_a, const real_t* d_coefficient_matrix_b, const real_t* d_orbital_energies_a, const real_t* d_orbital_energies_b, const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors, const int num_atoms, const int num_basis, const int num_alpha, const int num_beta, const bool verbose);
// void computeEnergyGradient_ROHF(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const Atom* d_atoms, const real_t* d_density_matrix, const real_t* d_coefficient_matrix, const real_t* d_orbital_energies, const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors, const int num_atoms, const int num_basis, const int num_electron, const bool verbose);


size_t makeShellPairTypeInfo(const std::vector<ShellTypeInfo>& shell_type_infos, std::vector<ShellPairTypeInfo>& shell_pair_type_infos);
void computeSchwarzUpperBounds(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors, real_t* d_upper_bound_factors, const bool verbose);
void computeAuxiliarySchwarzUpperBounds(const std::vector<ShellTypeInfo>& shell_aux_type_infos, const PrimitiveShell* d_primitive_shells_aux, const real_t* d_boys_grid, const real_t* d_cgto_aux_normalization_factors, real_t* d_upper_bound_factors_aux, const bool verbose);


void computeMullikenPopulation_RHF(const real_t* d_density_matrix, const real_t* overlap_matrix, real_t* mulliken_population_basis, const int num_basis);
void computeMullikenPopulation_UHF(const real_t* d_density_matrix_a, const real_t* d_density_matrix_b, const real_t* overlap_matrix, real_t* mulliken_population_basis, const int num_basis);

void computeDensityOverlapMatrix(const real_t* d_density_matrix, const real_t* overlap_matrix, real_t* result_matrix, const int num_basis); // for Mayer bond order


void computeSqrtOverlapDensitySqrtOverlapMatrix(const real_t* d_density_matrix, const real_t* overlap_matrix, real_t* result_matrix, const int num_basis); // for Wiberg bond order (RHF, ROHF)

void constructERIHash(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors, const real_t* d_schwarz_upper_bound_factors, real_t schwarz_screening_threshold, unsigned long long* d_hash_keys, real_t* d_hash_values, size_t hash_capacity_mask, const int num_basis, const bool verbose);
void computeFockMatrix_Hash_RHF(const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const unsigned long long* d_coo_keys, const real_t* d_coo_values, size_t num_entries, real_t* d_fock_matrix, const int num_basis, const int verbose);
/*
void computeFockMatrix_Hash_Indexed_RHF(const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const unsigned long long* d_hash_keys, const real_t* d_hash_values, const size_t* d_nonzero_indices, size_t num_nonzero, real_t* d_fock_matrix, const int num_basis, const int verbose);
*/
void computeFockMatrix_Hash_FullScan_RHF(const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const unsigned long long* d_hash_keys, const real_t* d_hash_values, size_t hash_capacity, real_t* d_fock_matrix, const int num_basis, const int verbose);



void computeFockMatrix_RI_Direct_RHF(const real_t* d_density_matrix, const real_t* d_coefficient_matrix, const real_t* d_L_inv,  real_t* d_decomposed_two_center_eris, const real_t* d_core_hamiltonian_matrix,  real_t* d_fock_matrix,  real_t* d_coefficient_matrix_prev, real_t* h_Z_tensor_prev, const std::vector<ShellTypeInfo>& shell_type_infos,  const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,  const PrimitiveShell* h_primitive_shells,  const PrimitiveShell* d_primitive_shells,  const real_t* d_cgto_normalization_factors,  const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,  const PrimitiveShell* d_auxiliary_primitive_shells,  const real_t* d_auxiliary_cgto_normalization_factors,  const size_t2* d_primitive_shell_pair_indices, const int num_basis, const int num_auxiliary_basis, const int num_electrons, const int num_primitive_shells, const real_t* d_boys_grid, const double schwarz_screening_threshold,  const real_t* d_schwarz_upper_bound_factors, const real_t* d_auxiliary_schwarz_upper_bound_factors,const bool verbose);
void computeInverseByDtrsm(real_t* two_center_eris, real_t* two_center_eris_inverse, int num_auxiliary_basis);

/// Solve L * X = B in place (B is overwritten with X). L is row x row lower triangular, B is row x col.
void solve_lower_triangular(double* d_A, double* d_B, int row, int col);

/// Semi-Direct RI Fock build (RHF): computes 3-center ERIs ONCE per iteration into temporary B, then BLAS-only J/K.
void computeFockMatrix_RI_Direct_v2(
    const real_t* d_density_matrix, const real_t* d_coefficient_matrix,
    const real_t* d_two_center_eris_cholesky,  // L (Cholesky factor, row-major)
    const real_t* d_L_inv,                     // L^{-1} (precomputed, row-major)
    const real_t* d_core_hamiltonian_matrix, real_t* d_fock_matrix,
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells, const real_t* d_cgto_normalization_factors,
    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,
    const PrimitiveShell* d_auxiliary_primitive_shells, const real_t* d_auxiliary_cgto_normalization_factors,
    const size_t2* d_primitive_shell_pair_indices,
    int num_basis, int num_auxiliary_basis, int num_occ,
    const real_t* d_boys_grid,
    double schwarz_screening_threshold,
    const real_t* d_schwarz_upper_bound_factors, const real_t* d_auxiliary_schwarz_upper_bound_factors,
    bool verbose);

/// Semi-Direct RI Fock build (UHF): same B computation, J uses D_total, K computed per spin.
void computeFockMatrix_RI_SemiDirect_UHF(
    const real_t* d_density_matrix_a, const real_t* d_density_matrix_b,
    const real_t* d_coefficient_matrix_a, const real_t* d_coefficient_matrix_b,
    const real_t* d_two_center_eris_cholesky,
    const real_t* d_core_hamiltonian_matrix,
    real_t* d_fock_matrix_a, real_t* d_fock_matrix_b,
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells, const real_t* d_cgto_normalization_factors,
    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,
    const PrimitiveShell* d_auxiliary_primitive_shells, const real_t* d_auxiliary_cgto_normalization_factors,
    const size_t2* d_primitive_shell_pair_indices,
    int num_basis, int num_auxiliary_basis, int num_occ_a, int num_occ_b,
    const real_t* d_boys_grid,
    double schwarz_screening_threshold,
    const real_t* d_schwarz_upper_bound_factors, const real_t* d_auxiliary_schwarz_upper_bound_factors,
    bool verbose);

void computeInitialFockMatrix_RI_Direct_RHF(const real_t* d_density_matrix, const real_t* d_C, const real_t* d_L_inv,  const real_t* d_core_hamiltonian_matrix,  real_t* d_fock_matrix,  const std::vector<ShellTypeInfo>& shell_type_infos,  const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,  const PrimitiveShell* h_primitive_shells,  const PrimitiveShell* d_primitive_shells,  const real_t* d_cgto_normalization_factors,  const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,  const PrimitiveShell* d_auxiliary_primitive_shells,  const real_t* d_auxiliary_cgto_normalization_factors,  const size_t2* d_primitive_shell_pair_indices, size_t2* h_primitive_shell_pair_indices_for_SAD_K_computation, const size_t2* d_primitive_shell_pair_indices_for_SAD_K_computation, const int num_basis, const int num_auxiliary_basis, const int num_electrons, const int num_primitive_shells, const real_t* d_boys_grid, const double schwarz_screening_threshold,  const real_t* d_schwarz_upper_bound_factors, const real_t* d_auxiliary_schwarz_upper_bound_factors, const bool verbose, real_t* d_decomposed_two_center_eris);

void computeSchwarzUpperBounds_for_SAD_K_computation(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors, real_t* d_upper_bound_factors, ShellPairSorter* d_upper_bound_factors_for_SAD_K_computation, const size_t num_primitive_shells, const bool verbose);




/**
 * @brief class for managing syclSOLVER.
 * @details This class provides methods for eigenvalue decomposition using syclSOLVER.
 * @details This class has a handle a parameter for syclSOLVER that are created in the constructor and destroyed in the destructor.
 */
class GPUHandle {
public:
    // Public accessor for thread-local SYCL queue
    static sycl::queue& syclqueue() { return instance().queue_; }
    static sycl::queue& profqueue() { return instance().profqueue_; }

    static void flush() {
        auto& inst = instance();
        inst.queue_.wait_and_throw();
        inst.profqueue_.wait_and_throw();
    }

private:
    sycl::queue queue_;
    sycl::queue profqueue_;

    // Private constructor initializes the SYCL queue
    GPUHandle() {
        if (!gpu_available()) return; // CPU-only mode: no handles needed

        try {
            auto dev = sycl::device{sycl::default_selector_v};            

            queue_ = sycl::queue(dev, sycl::property::queue::in_order{});
//            queue_ = sycl::queue(dev);
            profqueue_ = sycl::queue(dev, sycl::property_list{
                sycl::property::queue::enable_profiling{}
                ,sycl::property::queue::in_order{}
            });
//Debug
//        const auto& dev = queue_.get_device();
        const auto& ctx = queue_.get_context();

        std::cout << "[SYCL Init] Device: " << dev.get_info<sycl::info::device::name>() << "\n"
                  << "[SYCL Init] Vendor: " << dev.get_info<sycl::info::device::vendor>() << "\n"
                  << "[SYCL Init] Driver: " << dev.get_info<sycl::info::device::driver_version>() << "\n"
                  << "[SYCL Init] Type: " << (dev.is_gpu() ? "GPU" : dev.is_cpu() ? "CPU" : "Other") << "\n"
//                  << "[SYCL Init] Queue: in_order = true\n"
                  << "[SYCL Init] Queue: in_order = "
                  << (queue_.has_property<sycl::property::queue::in_order>() ? "true" : "false") << "\n"
                  << "[SYCL Init] USM support: "
                  << (dev.has(sycl::aspect::usm_device_allocations) ? "device" : "")
                  << (dev.has(sycl::aspect::usm_host_allocations) ? ", host" : "")
                  << (dev.has(sycl::aspect::usm_shared_allocations) ? ", shared" : "")
                  << "\n";
//
        } catch (const sycl::exception& exc) {
            std::cerr << "SYCL Exception: " << exc.what()
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl;
            throw std::runtime_error("Failed to initialize SYCL queue");
        }
    }

    // Destructor (optional cleanup if needed)
    ~GPUHandle() = default;

    // Disable copy and assignment
    GPUHandle(const GPUHandle&) = delete;
    GPUHandle& operator=(const GPUHandle&) = delete;

    // Thread-local singleton instance
    static GPUHandle& instance() {
        thread_local GPUHandle instance;
        return instance;
    }
};

inline void require_fp64(const sycl::queue& q)
{
    if (!q.get_device().has(sycl::aspect::fp64)) {
        throw std::runtime_error("FP64 not supported on selected SYCL device");
    }
}



} // namespace gansu::gpu
