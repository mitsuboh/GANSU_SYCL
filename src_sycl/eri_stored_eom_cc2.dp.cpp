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

/**
 * @file eri_stored_eom_cc2.cu
 * @brief EOM-CC2 excited state calculation using stored ERIs
 *
 * Workflow:
 *   1. Transform AO ERIs to MO ERIs
 *   2. Extract ERI blocks needed by CC2 solver
 *   3. Solve CC2 ground state amplitudes (T1, T2) iteratively
 *   4. Build EOM-CC2 operator using CC2 amplitudes
 *   5. Solve eigenvalue problem (Schur complement in singles space)
 *
 * EOM-CC2 has diagonal M22 (unlike EOM-MP2), so:
 *   - Full Davidson works (no null space)
 *   - Schur complement is EXACT (not approximate)
 *   - Default solver: Schur (operates in smaller singles space)
 */

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <iomanip>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>

#include "rhf.hpp"
#include "cc2_solver.hpp"
#include "eom_cc2_operator.hpp"
#include "eom_mp2_schur_operator.hpp"
#include "davidson_solver.hpp"
#include "device_host_memory.hpp"
#include "gpu_manager.hpp"
#include "utils.hpp"
#include "profiler.hpp"
#include "oscillator_strength.hpp"

namespace gansu {

// Forward declarations
void transform_ao_eri_to_mo_eri_full(
    const double* d_eri_ao, const double* d_C, int nao, double* d_eri_mo);

// Reuse EOM-MP2 kernels for ERI block extraction and D1/D2 computation
SYCL_EXTERNAL extern void
eom_mp2_extract_eri_ovov_kernel(const sycl::nd_item<1>, const real_t *, real_t *, int, int, int);
SYCL_EXTERNAL extern void
eom_mp2_extract_eri_vvov_kernel(const sycl::nd_item<1>, const real_t *, real_t *, int, int, int);
SYCL_EXTERNAL extern void
eom_mp2_extract_eri_ooov_kernel(const sycl::nd_item<1>, const real_t *, real_t *, int, int, int);
SYCL_EXTERNAL extern void
eom_mp2_extract_eri_oovv_kernel(const sycl::nd_item<1>, const real_t *, real_t *, int, int, int, int, int);
SYCL_EXTERNAL extern void
eom_mp2_extract_eri_ovvo_kernel(const sycl::nd_item<1>, const real_t *, real_t *, int, int, int);
SYCL_EXTERNAL extern void
eom_mp2_extract_eri_vvvv_kernel(const sycl::nd_item<1>, const real_t *, real_t *, int, int, int, int, int);
SYCL_EXTERNAL extern void
eom_mp2_extract_eri_oooo_kernel(const sycl::nd_item<1>, const real_t *, real_t *, int, int,
                                int); // (d_eri_mo, d_out, nocc, nao, O)
SYCL_EXTERNAL extern void eom_mp2_compute_D1_kernel(const sycl::nd_item<1>, const real_t *, real_t *,
                                                    int, int);
SYCL_EXTERNAL extern void eom_mp2_extract_fock_kernel(const sycl::nd_item<1>, const real_t *, real_t *,
                                                      real_t *, int, int);
extern void eom_cc2_compute_D2_kernel(const sycl::nd_item<1>,
    const real_t*, real_t*, int, int);

// Standard D2 = ε_a + ε_b - ε_i - ε_j for CC2 solver (T2 initialization/update)
// Distinct from M22 diagonal = 3*(ε_b - ε_j) used by Schur complement
SYCL_EXTERNAL void
cc2_standard_D2_kernel(const sycl::nd_item<1> item, const real_t *__restrict__ d_orbital_energies,
                       real_t *__restrict__ d_D2, int nocc, int nvir) {
    const int idx = item.get_global_linear_id();
    if (idx >= nocc * nocc * nvir * nvir) return;
    int i = idx / (nocc * nvir * nvir);
    int rem = idx % (nocc * nvir * nvir);
    int j = rem / (nvir * nvir);
    rem %= (nvir * nvir);
    int a = rem / nvir;
    int b = rem % nvir;
    d_D2[idx] = d_orbital_energies[a + nocc] + d_orbital_energies[b + nocc]
              - d_orbital_energies[i] - d_orbital_energies[j];
}


// GPU kernel for trimming MO ERI (defined in eri_stored.cu)
SYCL_EXTERNAL void trim_eri_frozen_core_kernel(const sycl::nd_item<1>& item,
                                            const real_t* __restrict__ eri_full,
                                            real_t* __restrict__ eri_trimmed,
                                            int N_full, int na_active, int offset);

static void compute_eom_cc2_impl(RHF& rhf, const real_t* d_eri_ao, int n_states, real_t* d_eri_mo_precomputed = nullptr) {
    PROFILE_FUNCTION();

    const int num_frozen = rhf.get_num_frozen_core();
    sycl::queue& workq = gpu::GPUHandle::syclqueue();

    const int num_basis = rhf.get_num_basis();
    const int full_occ = rhf.get_num_electrons() / 2;
    const int num_occ = full_occ - num_frozen;   // active occupied
    const int num_vir = num_basis - full_occ;
    const int na_active = num_occ + num_vir;
    const int singles_dim = num_occ * num_vir;
    const int doubles_dim = num_occ * num_occ * num_vir * num_vir;

    DeviceHostMatrix<real_t>& coefficient_matrix = rhf.get_coefficient_matrix();
    const real_t* d_C = coefficient_matrix.device_ptr();

    std::cout << "\n---- EOM-CC2 excited states ---- "
              << "nocc=" << num_occ;
    if (num_frozen > 0) std::cout << " (frozen=" << num_frozen << ")";
    std::cout << ", nvir=" << num_vir
              << ", singles=" << singles_dim << ", doubles=" << doubles_dim
              << ", nstates=" << n_states << std::endl;

    if (n_states > singles_dim) {
        std::cout << "Warning: Requested " << n_states << " states but singles dimension is "
                  << singles_dim << ". Reducing to " << singles_dim << "." << std::endl;
        n_states = singles_dim;
    }

    // Step 1: Transform AO ERIs to MO ERIs
    real_t* d_eri_mo;
    bool free_eri_mo;
    if (d_eri_mo_precomputed) {
        d_eri_mo = d_eri_mo_precomputed;
        free_eri_mo = false;
    } else {
        d_eri_mo = tracked_syclMalloc<real_t>((size_t)num_basis * num_basis * num_basis * num_basis, workq);
        transform_ao_eri_to_mo_eri_full(d_eri_ao, d_C, num_basis, d_eri_mo);
        free_eri_mo = true;
    }

    // Step 2: For frozen core, trim ERI and shift epsilon
    DeviceHostMemory<real_t>& orbital_energies = rhf.get_orbital_energies();
    const real_t* d_orbital_energies = orbital_energies.device_ptr();

    real_t* d_eri_trimmed = d_eri_mo;
    bool free_eri_trimmed = false;
    const real_t* d_eps_shifted = d_orbital_energies;

    if (num_frozen > 0) {
        const size_t na4 = (size_t)na_active * na_active * na_active * na_active;
        d_eri_trimmed = tracked_syclMalloc<real_t>(na4, workq);
        free_eri_trimmed = true;

        if (!gpu::gpu_available()) {
            const size_t N = num_basis;
            #pragma omp parallel for collapse(2)
            for (int p = 0; p < na_active; p++)
                for (int q = 0; q < na_active; q++)
                    for (int r = 0; r < na_active; r++)
                        for (int s = 0; s < na_active; s++) {
                            size_t src = ((size_t)(num_frozen+p)*N + (num_frozen+q))*N*N
                                       + (size_t)(num_frozen+r)*N + (num_frozen+s);
                            size_t dst = ((size_t)p*na_active*na_active + (size_t)q*na_active + r)*(size_t)na_active + s;
                            d_eri_trimmed[dst] = d_eri_mo[src];
                        }
        } else {
            int thr = 256;
            int blk = (int)((na4 + thr - 1) / thr);

//            trim_eri_frozen_core_kernel<<<blk, thr>>>(d_eri_mo, d_eri_trimmed,
//                                                       num_basis, na_active, num_frozen);
//            cudaDeviceSynchronize();
            workq.parallel_for(
                sycl::nd_range<1>(blk * thr, thr),
                [=](sycl::nd_item<1> item) {
                    trim_eri_frozen_core_kernel(item, d_eri_mo, d_eri_trimmed,
                                                num_basis, na_active, num_frozen);
                });
            workq.wait_and_throw();
        }
        d_eps_shifted = d_orbital_energies + num_frozen;
    }

    // Extract ERI sub-blocks from (possibly trimmed) MO ERI
    int threads = 256;
    int blocks;

    // OVOV
    size_t ovov_size = (size_t)num_occ * num_vir * num_occ * num_vir;
    real_t* d_eri_ovov = nullptr;
    d_eri_ovov = tracked_syclMalloc<real_t>(ovov_size, workq);
    blocks = (ovov_size + threads - 1) / threads;
    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item) {
            eom_mp2_extract_eri_ovov_kernel(item, d_eri_trimmed, d_eri_ovov, num_occ,
                                            num_vir, na_active);
        });

    // VVOV
    size_t vvov_size = (size_t)num_vir * num_vir * num_occ * num_vir;
    real_t* d_eri_vvov = nullptr;
    d_eri_vvov = tracked_syclMalloc<real_t>(vvov_size, workq);
    blocks = (vvov_size + threads - 1) / threads;
    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item) {
            eom_mp2_extract_eri_vvov_kernel(item, d_eri_trimmed, d_eri_vvov, num_occ,
                                            num_vir, na_active);
        });

    // OOOV
    size_t ooov_size = (size_t)num_occ * num_occ * num_occ * num_vir;
    real_t* d_eri_ooov = nullptr;
    d_eri_ooov = tracked_syclMalloc<real_t>(ooov_size, workq);
    blocks = (ooov_size + threads - 1) / threads;
    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item) {
            eom_mp2_extract_eri_ooov_kernel(item, d_eri_trimmed, d_eri_ooov, num_occ,
                                            num_vir, na_active);
        });

    // OOVV
    size_t oovv_size = (size_t)num_occ * num_occ * num_vir * num_vir;
    real_t* d_eri_oovv = nullptr;
    d_eri_oovv = tracked_syclMalloc<real_t>(oovv_size, workq);
    blocks = (oovv_size + threads - 1) / threads;
    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item) {
            eom_mp2_extract_eri_oovv_kernel(item, d_eri_trimmed, d_eri_oovv, num_occ,
                                            num_vir, na_active, 0, -1);
        });

    // OVVO
    size_t ovvo_size = (size_t)num_occ * num_vir * num_vir * num_occ;
    real_t* d_eri_ovvo = nullptr;
    d_eri_ovvo = tracked_syclMalloc<real_t>(ovvo_size, workq);
    blocks = (ovvo_size + threads - 1) / threads;
    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item) {
            eom_mp2_extract_eri_ovvo_kernel(item, d_eri_trimmed, d_eri_ovvo, num_occ,
                                            num_vir, na_active);
        });

    // VVVV (for CC2 T2 dressed integrals)
    size_t vvvv_size = (size_t)num_vir * num_vir * num_vir * num_vir;
    real_t* d_eri_vvvv = nullptr;
    d_eri_vvvv = tracked_syclMalloc<real_t>(vvvv_size, workq);
    blocks = (vvvv_size + threads - 1) / threads;
    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item) {
            eom_mp2_extract_eri_vvvv_kernel(item, d_eri_trimmed, d_eri_vvvv, num_occ,
                                            num_vir, na_active, 0, -1);
        });

    // OOOO (for CC2 T2 dressed integrals)
    size_t oooo_size = (size_t)num_occ * num_occ * num_occ * num_occ;
    real_t* d_eri_oooo = nullptr;
    d_eri_oooo = tracked_syclMalloc<real_t>(oooo_size, workq);
    blocks = (oooo_size + threads - 1) / threads;
    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item) {
            eom_mp2_extract_eri_oooo_kernel(item, d_eri_trimmed, d_eri_oooo, num_occ,
                                            na_active, 0);
        });

    // D1, D2, Fock
    real_t* d_D1 = nullptr;
    d_D1 = tracked_syclMalloc<real_t>((size_t)singles_dim, workq);
    blocks = (singles_dim + threads - 1) / threads;
    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item) {
            eom_mp2_compute_D1_kernel(item, d_eps_shifted, d_D1, num_occ,
                                      num_vir);
        });

    real_t* d_D2 = nullptr;
    d_D2 = tracked_syclMalloc<real_t>((size_t)doubles_dim, workq);
    blocks = (doubles_dim + threads - 1) / threads;
    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item) {
            cc2_standard_D2_kernel(item, d_eps_shifted, d_D2, num_occ, num_vir);
        });

    real_t* d_f_oo = nullptr;
    real_t* d_f_vv = nullptr;
    d_f_oo = tracked_syclMalloc<real_t>((size_t)num_occ, workq);
    d_f_vv = tracked_syclMalloc<real_t>((size_t)num_vir, workq);
    blocks = (num_basis + threads - 1) / threads;
    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item) {
            eom_mp2_extract_fock_kernel(item, d_eps_shifted, d_f_oo, d_f_vv,
                                        num_occ, num_vir);
        });

    workq.wait_and_throw();

    // Step 3: Solve CC2 ground state amplitudes
    Timer cc2_timer;
    CC2Result cc2 = solve_cc2(
        d_eri_ovov, d_eri_vvov, d_eri_ooov, d_eri_oovv, d_eri_ovvo,
        d_eri_vvvv, d_eri_oooo,
        d_f_oo, d_f_vv, d_D1, d_D2,
        num_occ, num_vir);

    std::cout << "  CC2 solver time: " << std::fixed << std::setprecision(3)
              << cc2_timer.elapsed_seconds() << " s" << std::endl;

    // Store CC2 correlation energy
    rhf.set_post_hf_energy(cc2.cc2_energy);

    // Free CC2 solver ERI blocks (EOM-CC2 operator will extract its own)
    tracked_syclFree(d_eri_ovov);
    tracked_syclFree(d_eri_vvov);
    tracked_syclFree(d_eri_ooov);
    tracked_syclFree(d_eri_oovv);
    tracked_syclFree(d_eri_ovvo);
    tracked_syclFree(d_eri_vvvv);
    tracked_syclFree(d_eri_oooo);
    tracked_syclFree(d_D1);
    tracked_syclFree(d_D2);
    tracked_syclFree(d_f_oo);
    tracked_syclFree(d_f_vv);

    // Step 4: Build EOM-CC2 operator (takes ownership of T1, T2)
    EOMCC2Operator eom_cc2_op(d_eri_trimmed, d_eps_shifted,
                              cc2.d_t1, cc2.d_t2,
                              num_occ, num_vir, na_active);

    // Free MO ERIs
    if (free_eri_trimmed) tracked_syclFree(d_eri_trimmed);
    if (free_eri_mo) tracked_syclFree(d_eri_mo);
    d_eri_mo = nullptr;

    // Step 5: Solve EOM-CC2 eigenvalue problem
    // M22 is exactly diagonal → Schur complement is EXACT at each ω.
    // M_eff(ω) = M11 + M12 · (ωI - M22)⁻¹ · M21
    Timer solve_timer;

    std::string solver_mode = rhf.get_eom_cc2_solver();

    // Auto solver selection: schur_static is the fastest default.
    // For higher accuracy, use --eom_cc2_solver schur_omega (exact for CC2 since M22 is diagonal).
    if (solver_mode == "auto") {
        solver_mode = "schur_static";
        std::cout << "  Auto solver: schur_static" << std::endl;
    }

    std::cout << "\n  EOM-CC2 solver=" << solver_mode
              << ", singles=" << singles_dim << ", doubles=" << doubles_dim
              << ", nstates=" << n_states << std::endl;

    std::vector<real_t> excitation_energies;
    std::vector<real_t> h_eigenvectors;

    if (solver_mode == "full") {
        // ---- Full Davidson in singles+doubles space ----
        // M22 is diagonal so no null space issues, but uses more memory
        int total_dim = eom_cc2_op.dimension();
        std::cout << "  Solving with full Davidson (dim=" << total_dim << ")..." << std::endl;

        DavidsonConfig config;
        config.num_eigenvalues = n_states;
        config.convergence_threshold = 1e-6;
        config.max_subspace_size = std::min(total_dim, std::max(200, 20 * n_states));
        config.max_iterations = 500;
        config.use_preconditioner = true;
        config.symmetric = false;
        config.min_eigenvalue = 0.01;
        config.verbose = 2;

        DavidsonSolver solver(eom_cc2_op, config);
        bool converged = solver.solve();

        if (!converged) {
            std::cout << "  Warning: Davidson did not fully converge" << std::endl;
        }

        const auto& eigenvalues = solver.get_eigenvalues();

        // Filter out spurious near-zero eigenvalues (ground state in EOM)
        std::vector<real_t> h_full_evecs((size_t)n_states * total_dim);
        solver.copy_eigenvectors_to_host(h_full_evecs.data());

        for (int k = 0; k < n_states; k++) {
            if (eigenvalues[k] < 0.01) continue;
            excitation_energies.push_back(eigenvalues[k]);
            h_eigenvectors.insert(h_eigenvectors.end(),
                                  &h_full_evecs[k * total_dim],
                                  &h_full_evecs[k * total_dim + singles_dim]);
        }
        n_states = static_cast<int>(excitation_energies.size());

    } else if (solver_mode == "schur_static") {
        // ---- Schur complement with ω=0 (approximate but fast) ----
        std::cout << "  Solving with Schur complement (ω=0, dim=" << singles_dim << ")..." << std::endl;

        EOMMP2SchurOperator schur_op(eom_cc2_op);
        schur_op.set_omega(0.0);

        DavidsonConfig config;
        config.num_eigenvalues = n_states;
        config.convergence_threshold = 1e-6;
        config.max_subspace_size = std::min(singles_dim, std::max(100, 10 * n_states));
        config.max_iterations = 500;
        config.use_preconditioner = true;
        config.symmetric = false;
        config.verbose = 2;

        DavidsonSolver solver(schur_op, config);
        bool converged = solver.solve();

        if (!converged) {
            std::cout << "  Warning: Davidson did not fully converge" << std::endl;
        }

        const auto& eigenvalues = solver.get_eigenvalues();
        excitation_energies.resize(n_states);
        h_eigenvectors.resize((size_t)n_states * singles_dim);
        solver.copy_eigenvectors_to_host(h_eigenvectors.data());

        for (int k = 0; k < n_states; k++) {
            excitation_energies[k] = eigenvalues[k];
        }

    } else {
        // ---- schur_omega (default): ω-dependent Schur complement iteration ----
        // M22 is exactly diagonal → Schur complement is EXACT at each ω.
        // Self-consistent iteration: solve with ω=0, then iterate ω = eigenvalue until convergence.
        if (solver_mode != "schur_omega") {
            std::cout << "  Warning: Unknown eom_cc2_solver '" << solver_mode
                      << "', using schur_omega" << std::endl;
        }

        std::cout << "  Solving with frequency-dependent Schur complement (dim="
                  << singles_dim << ")..." << std::endl;

        EOMMP2SchurOperator schur_op(eom_cc2_op);

        DavidsonConfig config;
        config.num_eigenvalues = n_states;
        config.convergence_threshold = 1e-6;
        config.max_subspace_size = std::min(singles_dim, std::max(100, 10 * n_states));
        config.max_iterations = 500;
        config.use_preconditioner = true;
        config.symmetric = false;
        config.verbose = 2;

        const int max_omega_iter = 20;
        const real_t omega_tol = 1e-6;

        excitation_energies.resize(n_states, 0.0);
        h_eigenvectors.resize((size_t)n_states * singles_dim);

        // Iteration 0: ω = 0
        schur_op.set_omega(0.0);
        {
            DavidsonSolver solver(schur_op, config);
            solver.solve();
            const auto& eigenvalues = solver.get_eigenvalues();
            solver.copy_eigenvectors_to_host(h_eigenvectors.data());
            for (int k = 0; k < n_states; k++) {
                excitation_energies[k] = eigenvalues[k];
            }
        }

        std::cout << "  ω-iteration  0: ω=0.000000";
        for (int k = 0; k < std::min(n_states, 5); k++) {
            std::cout << std::fixed << std::setprecision(6)
                      << "  E" << k+1 << "=" << excitation_energies[k];
        }
        std::cout << std::endl;

        // Subsequent iterations: use lowest eigenvalue as ω
        for (int omega_iter = 1; omega_iter <= max_omega_iter; omega_iter++) {
            std::vector<real_t> prev_energies = excitation_energies;

            real_t omega = prev_energies[0];
            schur_op.set_omega(omega);

            DavidsonConfig iter_config = config;
            iter_config.verbose = 0;

            DavidsonSolver solver(schur_op, iter_config);
            solver.solve();
            const auto& eigenvalues = solver.get_eigenvalues();
            solver.copy_eigenvectors_to_host(h_eigenvectors.data());
            for (int k = 0; k < n_states; k++) {
                excitation_energies[k] = eigenvalues[k];
            }

            real_t max_change = 0.0;
            for (int k = 0; k < n_states; k++) {
                max_change = std::max(max_change,
                                      std::abs(excitation_energies[k] - prev_energies[k]));
            }

            std::cout << "  ω-iteration " << std::setw(2) << omega_iter
                      << ": ω=" << std::fixed << std::setprecision(6) << omega;
            for (int k = 0; k < std::min(n_states, 5); k++) {
                std::cout << "  E" << k+1 << "=" << excitation_energies[k];
            }
            std::cout << "  Δmax=" << std::scientific << std::setprecision(2)
                      << max_change << std::endl;

            if (max_change < omega_tol) {
                std::cout << "  ω-iteration converged after " << omega_iter
                          << " iterations" << std::endl;
                break;
            }

            if (omega_iter == max_omega_iter) {
                std::cout << "  Warning: ω-iteration did not converge (Δmax="
                          << std::scientific << max_change << ")" << std::endl;
            }
        }
    }

    std::cout << "  EOM-CC2 time: " << std::fixed << std::setprecision(3)
              << solve_timer.elapsed_seconds() << " s" << std::endl;

    rhf.set_excitation_energies(excitation_energies);

    // Step 6: Print results with oscillator strengths
    coefficient_matrix.toHost();
    const auto& prim_shells = rhf.get_primitive_shells();
    const auto& cgto_norms = rhf.get_cgto_normalization_factors();
    const_cast<DeviceHostMemory<PrimitiveShell>&>(prim_shells).toHost();
    const_cast<DeviceHostMemory<real_t>&>(cgto_norms).toHost();

    auto es_result = compute_excited_state_properties(
        "EOM-CC2",
        prim_shells.host_ptr(), prim_shells.size(),
        cgto_norms.host_ptr(),
        rhf.get_shell_type_infos(),
        coefficient_matrix.host_ptr(),
        excitation_energies, h_eigenvectors.data(),
        n_states, num_basis, num_occ, num_vir,
        num_frozen, full_occ);
    rhf.set_oscillator_strengths(es_result.oscillator_strengths);
    rhf.set_excited_state_report(es_result.report);
}

void ERI_Stored_RHF::compute_eom_cc2(int n_states) {
    compute_eom_cc2_impl(rhf_, eri_matrix_.device_ptr(), n_states);
}

void ERI_RI_RHF::compute_eom_cc2(int n_states) {
    real_t* d_mo_eri = build_mo_eri(rhf_.get_coefficient_matrix().device_ptr(), rhf_.get_num_basis());
    compute_eom_cc2_impl(rhf_, nullptr, n_states, d_mo_eri);
    tracked_syclFree(d_mo_eri);
}

void ERI_Direct_RHF::compute_eom_cc2(int n_states) {
    real_t* d_mo_eri = build_mo_eri(rhf_.get_coefficient_matrix().device_ptr(), rhf_.get_num_basis());
    compute_eom_cc2_impl(rhf_, nullptr, n_states, d_mo_eri);
    tracked_syclFree(d_mo_eri);
}

void ERI_Hash_RHF::compute_eom_cc2(int n_states) {
    real_t* d_mo_eri = build_mo_eri(rhf_.get_coefficient_matrix().device_ptr(), rhf_.get_num_basis());
    compute_eom_cc2_impl(rhf_, nullptr, n_states, d_mo_eri);
    tracked_syclFree(d_mo_eri);
}

// Note: EOM-CC2 requires oooo+vvvv for M21 (σ2 kernel) even in schur_omega mode,
// so half-transform sub-block construction provides limited memory savings.
// Using build_mo_eri for simplicity.

} // namespace gansu
