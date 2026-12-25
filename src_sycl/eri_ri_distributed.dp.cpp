/*
 * GANSU: GPU Accelerated Numerical Simulation Utility
 *
 * Copyright (c) 2025-2026, Mitsuru Ikei
 * Copyright (c) 2025-2026, Hiroshima University and Fujitsu Limited
 * All rights reserved.
 *
 * This software is licensed under the BSD 3-Clause License.
 */

/**
 * @file eri_ri_distributed.cu
 * @brief Distributed RI-HF Fock build across multiple GPUs
 *
 * Distributed B construction (no full B on any single GPU):
 *   1. GPU 0: 2c2e → Cholesky → L⁻¹ → broadcast L⁻¹ to all GPUs
 *   2. For each aux shell type c (chunked, small memory):
 *      - All GPUs: compute 3c2e chunk for shell type c
 *      - All GPUs: B_local[P_local] += L⁻¹[P_local, Q_c] × 3c_chunk  (DGEMM)
 *   3. Result: each GPU holds B_local [naux_local × nbas²]
 *
 * Memory per GPU: B_local + L⁻¹ + 3c_chunk (one shell type)
 * Limit (4×H200): ~2700 basis functions
 */

#ifdef GANSU_MULTI_GPU

#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
//#include <dpct/dpct.hpp>
#include "rhf.hpp"
#include "multi_gpu_manager.hpp"
#include "xccl_comm.hpp"
#include "device_host_memory.hpp"
#include "gpu_manager.hpp"
#include "ri_adc2_schur_distributed_operator.hpp"
#include "sos_laplace_adc2_distributed_operator.hpp"
#include "davidson_solver.hpp"
#include "oscillator_strength.hpp"
#include <iostream>
#include <iomanip>
#include <algorithm>
//#include <dpct/blas_utils.hpp>

#include <cmath>

#ifndef GANSU_CPU_ONLY
#endif

namespace gansu {

// Forward declarations from gpu_manager.cu
namespace gpu {
    void computeTwoCenterERIs(
        const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,
        const PrimitiveShell* d_auxiliary_primitive_shells,
        const real_t* d_auxiliary_cgto_normalization_factors,
        real_t* d_two_center_eri,
        const int num_auxiliary_basis,
        const real_t* d_boys_grid,
        const real_t* d_auxiliary_schwarz_upper_bound_factors,
        const real_t schwarz_screening_threshold,
        const bool verbose);

    void choleskyDecomposition(real_t* d_A, int n);

    void computeThreeCenterERIs(
        const std::vector<ShellTypeInfo>& shell_type_infos,
        const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
        const PrimitiveShell* d_primitive_shells,
        const real_t* d_cgto_normalization_factors,
        const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,
        const PrimitiveShell* d_auxiliary_primitive_shells,
        const real_t* d_auxiliary_cgto_normalization_factors,
        real_t* d_three_center_eri,
        const size_t2* d_primitive_shell_pair_indices,
        const int num_basis,
        const int num_auxiliary_basis,
        const real_t* d_boys_grid,
        const real_t* d_schwarz_upper_bound_factors,
        const real_t* d_auxiliary_schwarz_upper_bound_factors,
        const real_t schwarz_screening_threshold,
        const bool verbose);

    void computeThreeCenterERIs_for_aux_type(sycl::queue& workq,
        const std::vector<ShellTypeInfo> &shell_type_infos,
        const std::vector<ShellPairTypeInfo> &shell_pair_type_infos,
        const PrimitiveShell *d_primitive_shells,
        const real_t *d_cgto_normalization_factors,
        const ShellTypeInfo &aux_shell_info, int aux_type_angular_momentum,
        const PrimitiveShell *d_auxiliary_primitive_shells,
        const real_t *d_auxiliary_cgto_normalization_factors, real_t *d_chunk,
        const size_t2 *d_primitive_shell_pair_indices, const int num_basis,
        const int num_auxiliary_basis, const real_t *d_boys_grid,
        const real_t *d_schwarz_upper_bound_factors,
        const real_t *d_auxiliary_schwarz_upper_bound_factors,
        const real_t schwarz_screening_threshold, size_t aux_basis_offset,
        int nfunc_chunk);
}

// ============================================================
//  Kernels
// ============================================================

void distributed_fock_assemble_kernel(sycl::nd_item<1> item,
    const double* __restrict__ H,
    const double* __restrict__ J,
    const double* __restrict__ K,
    double* __restrict__ F, int n)
{
    const size_t idx = item.get_global_linear_id();
    if (idx >= n * n) return;
    F[idx] = H[idx] + J[idx] - 0.5 * K[idx];
}

void distributed_J_accumulate_kernel(sycl::nd_item<1> item,
    double* __restrict__ J,
    const double* __restrict__ B_local,
    const double* __restrict__ W_local,
    int nbas, int naux_local)
{
    const size_t idx = item.get_global_linear_id();
    int nbas2 = nbas * nbas;
    if (idx >= nbas2) return;
    double val = 0.0;
    for (int p = 0; p < naux_local; p++)
        val += W_local[p] * B_local[(size_t)p * nbas2 + idx];
    J[idx] = val;
}

void distributed_pack_X_kernel(sycl::nd_item<1> item,
    const double* __restrict__ X,
    double* __restrict__ X_packed,
    int nbas, int naux_local, int nocc)
{
    const size_t idx = item.get_global_linear_id();
    if (idx >= naux_local * nbas * nocc) return;
    int i = idx % nocc;
    int mu = (idx / nocc) % nbas;
    int P = idx / (nocc * nbas);
    X_packed[(size_t)mu * naux_local * nocc + P * nocc + i] = X[idx];
}

// ============================================================
//  Constructor / Destructor
// ============================================================
ERI_RI_Distributed_RHF::ERI_RI_Distributed_RHF(RHF& rhf, const Molecular& auxiliary_molecular)
    : ERI_RI_RHF(rhf, auxiliary_molecular, LightweightTag{})
{
    auto& mgr = MultiGpuManager::instance();
    num_gpus_ = mgr.num_devices();

    naux_local_.resize(num_gpus_);
    P_start_.resize(num_gpus_);
    for (int d = 0; d < num_gpus_; d++) {
        auto [start, end] = aux_partition(num_auxiliary_basis_, num_gpus_, d);
        P_start_[d] = start;
        naux_local_[d] = (int)(end - start);
    }

    d_B_local_.resize(num_gpus_, nullptr);
    d_W_local_.resize(num_gpus_, nullptr);
    d_J_local_.resize(num_gpus_, nullptr);
    d_K_local_.resize(num_gpus_, nullptr);
    d_X_local_.resize(num_gpus_, nullptr);
    d_X_packed_local_.resize(num_gpus_, nullptr);

    std::cout << "[RI-Distributed] " << num_gpus_ << " GPUs, naux=" << num_auxiliary_basis_;
    for (int d = 0; d < num_gpus_; d++)
        std::cout << " [" << d << "]:" << naux_local_[d];
    std::cout << std::endl;
}

ERI_RI_Distributed_RHF::~ERI_RI_Distributed_RHF() {
    free_host_partitions();
    free_chunked_workspace();
    free_per_device_workspace();
    free_per_gpu_data();
    if (d_cached_L_inv_) {
//        MultiGpuManager::DeviceGuard guard(0);
        tracked_syclFree(d_cached_L_inv_);
        d_cached_L_inv_ = nullptr;
    }
}

void ERI_RI_Distributed_RHF::allocate_chunked_workspace() {
    if (!chunked_ws_.empty()) return;  // already allocated

    auto& mgr = MultiGpuManager::instance();
    const int nbas = num_basis_;
    const int nocc = num_occ_;
    const size_t nbas2 = (size_t)nbas * nbas;
    const bool has_C = rhf_.get_hasMatrixC();

    // Determine N_rows from free memory.
    // Budget: B_row (N_rows × nbas²) + 3c_chunk (max_nfunc × nbas²) + X + Xp + W
//    size_t free_mem = 0, total_mem = 0;
//    { dpct::select_device(0); cudaMemGetInfo(&free_mem, &total_mem); }
    // -------------------------------------------------------
    // Determine memory budget.
    // Use the minimum budget across all GPUs.
    // -------------------------------------------------------
    size_t free_mem = std::numeric_limits<size_t>::max();

    for (int d = 0; d < num_gpus_; ++d) {
        const auto& dev = mgr.device(d);
        const size_t total_mem = dev.get_info<sycl::info::device::global_mem_size>();

        // Conservative fallback estimate, not actual free memory.
        size_t device_budget = total_mem / 2;
        free_mem = std::min(free_mem, device_budget);
    }

    const size_t reserved = nbas2 * 3 * sizeof(double) + 512ULL * 1024 * 1024;  // J,K,D + margin
    const size_t available = (free_mem > reserved) ? free_mem - reserved : 512ULL * 1024 * 1024;

    // 3c_chunk is the biggest fixed cost (per aux type)
    const size_t chunk_3c_bytes = (size_t)max_nfunc_chunk_ * nbas2 * sizeof(double);
    const size_t remaining = (available > chunk_3c_bytes) ? available - chunk_3c_bytes : available / 2;

    const size_t bytes_per_row = nbas2 * sizeof(double)
                               + (has_C ? 2 * (size_t)nbas * nocc * sizeof(double) : 2 * nbas2 * sizeof(double))
                               + sizeof(double);
    int max_rows = (bytes_per_row > 0) ? (int)(remaining / bytes_per_row) : num_auxiliary_basis_;
    int max_naux_local = 0;
    for (int d = 0; d < num_gpus_; d++)
        if (naux_local_[d] > max_naux_local) max_naux_local = naux_local_[d];
    chunked_N_rows_ = std::max(1, std::min(max_rows, max_naux_local));

    // If 3c_chunk alone exceeds available memory, fall back to stored RI build + scatter
    if (chunk_3c_bytes > available * 9 / 10) {
        std::cout << "[RI-Dist] 3c chunk too large for chunked Fock. "
                  << "Falling back to B_local build + standard Fock." << std::endl;
        distributed_build_B();
        // Use stored RI Fock path (coefficient or density-matrix based)
        if (has_C) {
            // Delegate to the stored RI coefficient-based Fock build (below this function)
            // by breaking out and letting compute_fock_matrix handle it
        }
        // NOTE: For this fallback, we set scattered_ and return to compute_fock_matrix
        // which will proceed with the stored RI J/K build.
        return;
    }

    chunked_ws_.resize(num_gpus_);
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        auto& w = chunked_ws_[d];
        // J/K accumulators (used by AllReduce)
        if (!d_J_local_[d]) d_J_local_[d] = sycl::malloc_device<real_t>(nbas2, q);
        if (!d_K_local_[d]) d_K_local_[d] = sycl::malloc_device<real_t>(nbas2, q);
        w.d_B_row = sycl::malloc_device<real_t>((size_t)chunked_N_rows_ * nbas2, q);
        w.d_3c_chunk = sycl::malloc_device<real_t>((size_t)max_nfunc_chunk_ * nbas2, q);
        w.d_W = sycl::malloc_device<real_t>(chunked_N_rows_, q);
        if (has_C) {
            w.d_X = sycl::malloc_device<real_t>((size_t)chunked_N_rows_ * nbas * nocc, q);
            w.d_Xp = sycl::malloc_device<real_t>((size_t)chunked_N_rows_ * nbas * nocc, q);
        } else {
            w.d_X = sycl::malloc_device<real_t>((size_t)chunked_N_rows_ * nbas2, q);
            w.d_Xp = sycl::malloc_device<real_t>((size_t)chunked_N_rows_ * nbas2, q);
        }
        if (d > 0) {
            w.d_D = sycl::malloc_device<real_t>(nbas2, q);
            if (has_C) w.d_C = sycl::malloc_device<real_t>(nbas2, q);
        }
        // Check allocation results.
        if (!d_J_local_[d] || !d_K_local_[d] || !w.d_B_row || !w.d_3c_chunk ||
            !w.d_W || !w.d_X || !w.d_Xp || (d > 0 && (!w.d_D || (has_C && !w.d_C)))) {
            throw std::runtime_error(
                "allocate_chunked_workspace: SYCL allocation failed"
            );
        }
    }

    int total_sub = 0;
    for (int d = 0; d < num_gpus_; d++)
        total_sub += (naux_local_[d] + chunked_N_rows_ - 1) / chunked_N_rows_;
    std::cout << "[RI-Dist] Chunked Fock: max_rows=" << chunked_N_rows_
              << ", " << total_sub << " sub-chunk(s) across " << num_gpus_ << " GPU(s)" << std::endl;
}

void ERI_RI_Distributed_RHF::free_chunked_workspace() {
    if (chunked_ws_.empty()) return;

    auto& mgr = MultiGpuManager::instance();
    mgr.sync_all();

    for (int d = 0; d < (int)chunked_ws_.size(); d++) {
        auto& q = mgr.compute_stream(d);
        auto& w = chunked_ws_[d];
        if (w.d_B_row) sycl::free(w.d_B_row, q);
        if (w.d_3c_chunk) sycl::free(w.d_3c_chunk, q);
        if (w.d_W) sycl::free(w.d_W, q);
        if (w.d_X) sycl::free(w.d_X, q);
        if (w.d_Xp) sycl::free(w.d_Xp, q);
        if (w.d_D) sycl::free(w.d_D, q);
        if (w.d_C) sycl::free(w.d_C, q);
    }
    chunked_ws_.clear();
}

void ERI_RI_Distributed_RHF::replicate_data_to_gpus() {
    if (per_gpu_data_ready_) return;
    auto& mgr = MultiGpuManager::instance();

    const int naux = num_auxiliary_basis_;
    const size_t nbas2 = (size_t)num_basis_ * num_basis_;
    per_gpu_data_.resize(num_gpus_);

    const size_t n_pshells = hf_.get_primitive_shells().size();
    const size_t n_aux_pshells = auxiliary_primitive_shells_.size();
    const size_t n_cgto = hf_.get_cgto_normalization_factors().size();
    const size_t n_aux_cgto = auxiliary_cgto_normalization_factors_.size();
    const size_t n_boys = hf_.get_boys_grid().size();
    const size_t n_shell_pairs = num_persistent_shell_pairs_;
    const size_t n_schwarz = schwarz_upper_bound_factors.size();
    const size_t n_aux_schwarz = auxiliary_schwarz_upper_bound_factors.size();

    mgr.compute_stream(0).wait_and_throw();

    for (int d = 0; d < num_gpus_; d++) {
//        MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        auto& g = per_gpu_data_[d];
        if (d == 0) {
            g.d_L_inv = d_cached_L_inv_;
            g.d_pshells = const_cast<PrimitiveShell*>(hf_.get_primitive_shells().device_ptr());
            g.d_cgto_norms = const_cast<real_t*>(hf_.get_cgto_normalization_factors().device_ptr());
            g.d_aux_pshells = auxiliary_primitive_shells_.device_ptr();
            g.d_aux_cgto_norms = auxiliary_cgto_normalization_factors_.device_ptr();
            g.d_shell_pairs = d_persistent_shell_pair_indices_;
            g.d_schwarz = schwarz_upper_bound_factors.device_ptr();
            g.d_aux_schwarz = auxiliary_schwarz_upper_bound_factors.device_ptr();
            g.d_boys = const_cast<real_t*>(hf_.get_boys_grid().device_ptr());
        } else {
            g.d_L_inv = sycl::malloc_device<real_t>((size_t)naux * naux, q);
            g.d_pshells = sycl::malloc_device<PrimitiveShell>(n_pshells, q);
            g.d_cgto_norms = sycl::malloc_device<real_t>(n_cgto, q);
            g.d_aux_pshells = sycl::malloc_device<PrimitiveShell>(n_aux_pshells, q);
            g.d_aux_cgto_norms = sycl::malloc_device<real_t>(n_aux_cgto, q);
            g.d_shell_pairs = sycl::malloc_device<size_t2>(num_persistent_shell_pairs_, q);
            g.d_schwarz = sycl::malloc_device<real_t>(schwarz_upper_bound_factors.size(), q);
            g.d_aux_schwarz = sycl::malloc_device<real_t>(auxiliary_schwarz_upper_bound_factors.size(), q);
            g.d_boys = sycl::malloc_device<real_t>(n_boys, q);

            if (!g.d_L_inv || !g.d_pshells || !g.d_cgto_norms ||
                !g.d_aux_pshells || !g.d_aux_cgto_norms ||
                !g.d_shell_pairs || !g.d_schwarz ||
                !g.d_aux_schwarz || !g.d_boys) {
                throw std::runtime_error(
                    "replicate_data_to_gpus: SYCL allocation failed"
                );
            }
            // GPU 0 -> GPU d
            // xccl::transfer uses host staging.
            nccl::transfer(d_cached_L_inv_, 0, g.d_L_inv, d, (size_t)naux * naux);
            nccl::transfer(hf_.get_primitive_shells().device_ptr(), 0, g.d_pshells, d, n_pshells);
            nccl::transfer(hf_.get_cgto_normalization_factors().device_ptr(), 0, g.d_cgto_norms, d, n_cgto);
            nccl::transfer(auxiliary_primitive_shells_.device_ptr(), 0, g.d_aux_pshells, d, n_aux_pshells);
            nccl::transfer(auxiliary_cgto_normalization_factors_.device_ptr(), 0, g.d_aux_cgto_norms, d, n_aux_cgto);
            nccl::transfer( d_persistent_shell_pair_indices_, 0, g.d_shell_pairs, d, n_shell_pairs);
            nccl::transfer( schwarz_upper_bound_factors.device_ptr(), 0, g.d_schwarz, d, n_schwarz);
            nccl::transfer( auxiliary_schwarz_upper_bound_factors.device_ptr(), 0, g.d_aux_schwarz, d, n_aux_schwarz);
            nccl::transfer( hf_.get_boys_grid().device_ptr(), 0, g.d_boys, d, n_boys);
        }
        // Pre-allocate chunk buffer (max aux type size) on every GPU
        g.d_chunk = sycl::malloc_device<real_t>((size_t)max_nfunc_chunk_ * nbas2, q);
        if (!g.d_chunk)
            throw std::runtime_error("d_chunk allocation failed");
    }
    mgr.sync_all();
    per_gpu_data_ready_ = true;
}

void ERI_RI_Distributed_RHF::free_per_gpu_data() {
    if (per_gpu_data_.empty()) return;

    auto& mgr = MultiGpuManager::instance();
    mgr.sync_all();

    for (int d = 0; d < (int)per_gpu_data_.size(); d++) {
//        MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        auto& g = per_gpu_data_[d];
        if (g.d_chunk) {
          sycl::free(g.d_chunk, q);
          g.d_chunk = nullptr;
        }
        if (d == 0) continue;  // GPU 0 data is borrowed, not owned
        if (g.d_L_inv) sycl::free(g.d_L_inv, q);
        if (g.d_pshells) sycl::free(g.d_pshells, q);
        if (g.d_cgto_norms)
            sycl::free(g.d_cgto_norms, q);
        if (g.d_aux_pshells)
            sycl::free(g.d_aux_pshells, q);
        if (g.d_aux_cgto_norms)
            sycl::free(g.d_aux_cgto_norms, q);
        if (g.d_shell_pairs)
            sycl::free(g.d_shell_pairs, q);
        if (g.d_schwarz) sycl::free(g.d_schwarz, q);
        if (g.d_aux_schwarz)
            sycl::free(g.d_aux_schwarz, q);
        if (g.d_boys) sycl::free(g.d_boys, q);
    }
    per_gpu_data_.clear();
    per_gpu_data_ready_ = false;
}

void ERI_RI_Distributed_RHF::allocate_per_device_workspace() {
    auto& mgr = MultiGpuManager::instance();
//    if (d_J_local_[0]) return;
    const size_t nbas2 = (size_t)num_basis_ * num_basis_;
    for (int d = 0; d < num_gpus_; d++) {
//        MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        const int nl = naux_local_[d];
        if (!d_W_local_[d])
            d_W_local_[d] = sycl::malloc_device<double>(nl, q);
        if (!d_J_local_[d])
            d_J_local_[d] = sycl::malloc_device<double>(nbas2, q);
        if (!d_K_local_[d])
            d_K_local_[d] = sycl::malloc_device<double>(nbas2, q);
        if (!d_X_local_[d])
            d_X_local_[d] = sycl::malloc_device<double>( (size_t)nl * num_basis_ * num_occ_, q);
        if (!d_X_packed_local_[d])
            d_X_packed_local_[d] = sycl::malloc_device<double>( (size_t)num_basis_ * nl * num_occ_, q);
        if ((nl > 0 && (!d_W_local_[d] || !d_X_local_[d] || !d_X_packed_local_[d])) ||
                        !d_J_local_[d] || !d_K_local_[d]) {
            throw std::runtime_error(
                "allocate_per_device_workspace: SYCL allocation failed");
        }
    }
}

void ERI_RI_Distributed_RHF::free_per_device_workspace() {
    auto& mgr = MultiGpuManager::instance();
    mgr.sync_all();
    for (int d = 0; d < num_gpus_; d++) {
//        MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        if (d_B_local_[d]) {
          sycl::free(d_B_local_[d], q);
          d_B_local_[d] = nullptr;
        }
        if (d_W_local_[d]) {
          sycl::free(d_W_local_[d], q);
          d_W_local_[d] = nullptr;
        }
        if (d_J_local_[d]) {
          sycl::free(d_J_local_[d], q);
          d_J_local_[d] = nullptr;
        }
        if (d_K_local_[d]) {
          sycl::free(d_K_local_[d], q);
          d_K_local_[d] = nullptr;
        }
        if (d_X_local_[d]) {
          sycl::free(d_X_local_[d], q);
          d_X_local_[d] = nullptr;
        }
        if (d_X_packed_local_[d]) {
          sycl::free(d_X_packed_local_[d], q);
          d_X_packed_local_[d] = nullptr;
        }
    }
}

// ============================================================
//  Compute per-auxiliary-shell-type basis function ranges
// ============================================================
void ERI_RI_Distributed_RHF::compute_aux_type_ranges() {
    const auto& aux_types = auxiliary_shell_type_infos_;
    const int n_aux_types = (int)aux_types.size();
    const int nbas = num_basis_;
    const size_t nbas2 = (size_t)nbas * nbas;

    // Determine max batch size: free memory minus B_local and workspace
    auto& mgr = MultiGpuManager::instance();

    // Determine memory budget across all GPUs.
    size_t available_for_chunk = std::numeric_limits<size_t>::max();
    const size_t overhead_bytes = 2ULL * 1024 * 1024 * 1024;

    for (int d = 0; d < num_gpus_; d++) {
        const auto& dev = mgr.device(d);
        const size_t total_mem = dev.get_info<sycl::info::device::global_mem_size>();

        // Conservative estimate, not actual free memory.
        const size_t memory_budget = total_mem / 2;
        const size_t B_local_bytes = (size_t)naux_local_[d] * nbas2 * sizeof(real_t);
        const size_t used = B_local_bytes + overhead_bytes;
        const size_t available = (memory_budget > used) ? memory_budget - used : 0;

        available_for_chunk = std::min(available_for_chunk, available);
    }

    // Calculate maximum batch size.
    const size_t bytes_per_func = nbas2 * sizeof(real_t);

    if (bytes_per_func == 0)
        throw std::runtime_error(
            "compute_aux_type_ranges: invalid basis size");
    if (available_for_chunk < bytes_per_func)
        throw std::runtime_error(
            "compute_aux_type_ranges: insufficient GPU memory budget");

    const size_t max_batch_size = available_for_chunk / bytes_per_func;

    const int max_batch_nfunc = static_cast<int>(
        std::min(max_batch_size, (size_t)std::numeric_limits<int>::max())
    );

    // Sort auxiliary primitives by basis_index within each type (on host).
    // This ensures consecutive primitives have contiguous basis_index → efficient batching.
    // (Replaces Schwarz sort order for the purpose of 3c2e chunking.)
    PrimitiveShell* h_aux = auxiliary_primitive_shells_.host_ptr();
    for (int c = 0; c < n_aux_types; c++) {
        const size_t start = aux_types[c].start_index;
        const size_t count = aux_types[c].count;
        std::sort(h_aux + start, h_aux + start + count,
            [](const PrimitiveShell& a, const PrimitiveShell& b) {
                return a.basis_index < b.basis_index;
            });
    }
    // Upload sorted order to device
    auxiliary_primitive_shells_.toDevice();

    // Build batches: split each aux type into chunks of max_batch_nfunc basis functions
    aux_batches_.clear();
    for (int c = 0; c < n_aux_types; c++) {
        const size_t type_start = aux_types[c].start_index;
        const size_t type_count = aux_types[c].count;
        if (type_count == 0) continue; //suggestion by CP
        const int L = h_aux[type_start].shell_type;
        const int n_cart = (L + 1) * (L + 2) / 2;
        if (max_batch_nfunc < n_cart) {
            throw std::runtime_error(
                "compute_aux_type_ranges: batch size smaller than shell size");
        }

        // Primitives are now sorted by basis_index within this type.
        // Split into batches where each batch covers at most max_batch_nfunc basis functions.
        size_t batch_prim_start = 0;
        while (batch_prim_start < type_count) {
            const size_t first_basis = h_aux[type_start + batch_prim_start].basis_index;
            const size_t max_basis = first_basis + max_batch_nfunc - n_cart;

            // Find how many primitives fit in this batch
            size_t batch_prim_end = batch_prim_start;
            while (batch_prim_end < type_count &&
                   h_aux[type_start + batch_prim_end].basis_index <= max_basis) {
                batch_prim_end++;
            }
            if (batch_prim_end == batch_prim_start) batch_prim_end++;  // at least 1

            // Compute actual nfunc for this batch
            const size_t last_basis = h_aux[type_start + batch_prim_end - 1].basis_index;
            const int batch_nfunc = (int)(last_basis - first_basis) + n_cart;
            const int batch_count = (int)(batch_prim_end - batch_prim_start);

            AuxBatch batch;
            batch.shell_info.start_index = (int)(type_start + batch_prim_start);
            batch.shell_info.count = batch_count;
            batch.basis_start = first_basis;
            batch.nfunc = batch_nfunc;
            batch.angular_momentum = L;
            aux_batches_.push_back(batch);

            batch_prim_start = batch_prim_end;
        }
    }

    // Compute max_nfunc_chunk_ across all batches
    max_nfunc_chunk_ = 0;
    for (const auto& b : aux_batches_)
        if (b.nfunc > max_nfunc_chunk_) max_nfunc_chunk_ = b.nfunc;

    std::cout << "[RI-Dist] Aux batches: " << aux_batches_.size() << " (max_nfunc=" << max_nfunc_chunk_
              << ", limit=" << max_batch_nfunc << ")" << std::endl;
}

// ============================================================
//  Precomputation: Schwarz + shell pairs + 2c2e/Cholesky
//  Then distributed B build (no full B on any single GPU)
// ============================================================
void ERI_RI_Distributed_RHF::precomputation() {
    const int naux = num_auxiliary_basis_;
    const int nbas = num_basis_;

    auto& mgr = MultiGpuManager::instance();
    auto& q0 = mgr.compute_stream(0);

    // Step 1: Schwarz + shell pairs + aux Schwarz (skip full B build)
    precompute_schwarz_and_shell_pairs();

    std::cout << "[RI-Dist] Skipped full B build (lightweight constructor)" << std::endl;

    // Step 2: Compute auxiliary type ranges for chunked 3c2e
    auxiliary_primitive_shells_.toHost();
    compute_aux_type_ranges();

    // Step 3: Compute and cache L⁻¹ on GPU 0
    {
        const real_t schwarz_threshold = hf_.get_schwarz_screening_threshold();
        const size_t naux2 = (size_t)naux * naux;

        real_t* d_two_center_eri = tracked_syclMalloc<real_t>(naux2, q0);
        if (!d_two_center_eri) {
            throw std::runtime_error(
            "precomputation: d_two_center_eri allocation failed");
        }
        q0.memset(d_two_center_eri, 0, naux2 * sizeof(real_t)).wait_and_throw();
    
        gpu::computeTwoCenterERIs(
            auxiliary_shell_type_infos_,
            auxiliary_primitive_shells_.device_ptr(),
            auxiliary_cgto_normalization_factors_.device_ptr(),
            d_two_center_eri, naux,
            hf_.get_boys_grid().device_ptr(),
            auxiliary_schwarz_upper_bound_factors.device_ptr(),
            schwarz_threshold, false);

        // Ensure two-center integrals are complete.
        mgr.sync_all();

        gpu::choleskyDecomposition(d_two_center_eri, naux);
        mgr.sync_all();

        d_cached_L_inv_ = tracked_syclMalloc<real_t>((size_t)naux * naux, q0);

        if (!d_cached_L_inv_) {
            tracked_syclFree(d_two_center_eri);
            throw std::runtime_error(
                "precomputation: d_cached_L_inv_ allocation failed");
        }

        gpu::computeInverseByDtrsm(d_two_center_eri, d_cached_L_inv_, naux);
        mgr.sync_all();
    
        tracked_syclFree(d_two_center_eri);
        std::cout << "[RI-Dist] Cached L^-1 on GPU 0 ("
                  << naux2 * sizeof(real_t) / (1024 * 1024) << " MB)" << std::flush << std::endl;
    
    }

    // Step 4: Build B based on storage mode
    if (storage_mode_ == StorageMode::GPU_Resident) {
        const size_t nbas2_local = (size_t)nbas * nbas;
        const size_t B_local_bytes = (size_t)naux_local_[0] * nbas2_local * sizeof(real_t);
    
        // GPU 0 memory budget (50% of total memory)
        const size_t total_mem =
            mgr.device(0).get_info<sycl::info::device::global_mem_size>();
        const size_t free_check = total_mem / 2;
        const size_t overhead = 4ULL * 1024 * 1024 * 1024;
    
        if (B_local_bytes > free_check || overhead > free_check - B_local_bytes) {
            std::cout << "[RI] Auto-switching to out-of-core (B_local=" << B_local_bytes / (1024 * 1024)
                      << " MB, GPU 0 budget=" << free_check / (1024 * 1024) << " MB)" << std::endl;
            storage_mode_ = StorageMode::OutOfCore;
        }
    }

    switch (storage_mode_) {
    case StorageMode::GPU_Resident:
        distributed_build_B();
        break;
    case StorageMode::OutOfCore:
        build_out_of_core_B();
        break;
    case StorageMode::OnTheFly:
        // B rebuilt per iteration in compute_fock_matrix
        break;
    }
}

// ============================================================
//  Distributed B build: each GPU independently computes B_local
//  via chunked 3c2e + L⁻¹ DGEMM (no full B needed after first Fock)
// ============================================================
void ERI_RI_Distributed_RHF::distributed_build_B() {
    if (scattered_) return;

    const int naux = num_auxiliary_basis_;
    const int nbas = num_basis_;
    const size_t nbas2 = (size_t)nbas * nbas;
    auto& mgr = MultiGpuManager::instance();

    const std::vector<ShellTypeInfo>& shell_type_infos = hf_.get_shell_type_infos();
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos = hf_.get_shell_pair_type_infos();
    const real_t schwarz_screening_threshold = hf_.get_schwarz_screening_threshold();
    const int n_aux_types = (int)auxiliary_shell_type_infos_.size();

    // Batch sizing in compute_aux_type_ranges() ensures chunks fit alongside B_local.
    std::cout << "[RI-Dist] Building B_local on " << num_gpus_ << " GPUs (chunked 3c2e + L^-1 DGEMM)..." << std::endl;

    // ---- Step 1: Replicate data to all GPUs ----
    replicate_data_to_gpus();

    // ---- Step 2: Allocate B_local on each GPU and zero-initialize ----
    for (int d = 0; d < num_gpus_; d++) {
        if (naux_local_[d] == 0) continue;
        auto& q = mgr.compute_stream(d);
//        MultiGpuManager::DeviceGuard guard(d);
        size_t local_size = (size_t)naux_local_[d] * nbas2;
        if (!d_B_local_[d])
            d_B_local_[d] = sycl::malloc_device<real_t>(local_size, q);
        if (!d_B_local_[d])
            throw std::runtime_error("distributed_build_B: B_local allocation failed");
        q.memset(d_B_local_[d], 0, local_size * sizeof(real_t));
    }

    // ---- Step 3: Chunked 3c2e + DGEMM — all GPUs launch concurrently ----
    for (const auto& batch : aux_batches_) {
        const size_t Q_c_start = batch.basis_start;
        const int nfunc_c = batch.nfunc;

        // Launch on all GPUs (non-blocking)
        for (int d = 0; d < num_gpus_; d++) {
            if (naux_local_[d] == 0) continue;
            auto& q = mgr.compute_stream(d);
//            MultiGpuManager::DeviceGuard guard(d);
            auto& g = per_gpu_data_[d];

            // Zero pre-allocated chunk buffer
            q.memset(g.d_chunk, 0, (size_t)nfunc_c * nbas2 * sizeof(real_t));

            // Compute 3c2e for this batch (async)
            gpu::computeThreeCenterERIs_for_aux_type(q,
                shell_type_infos, shell_pair_type_infos,
                g.d_pshells, g.d_cgto_norms,
                batch.shell_info, batch.angular_momentum,
                g.d_aux_pshells, g.d_aux_cgto_norms,
                g.d_chunk, g.d_shell_pairs,
                nbas, naux, g.d_boys,
                g.d_schwarz, g.d_aux_schwarz,
                schwarz_screening_threshold,
                Q_c_start, nfunc_c);

            // DGEMM on the same stream: B_local += L⁻¹_rows × chunk
            const double one = 1.0;
            oneapi::mkl::blas::column_major::gemm(
                q, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
                (int)nbas2, naux_local_[d],
                nfunc_c, one, g.d_chunk, (int)nbas2,
                &g.d_L_inv[P_start_[d] * naux + Q_c_start], naux, one,
                d_B_local_[d], (int)nbas2);
        }

        // Sync all GPUs before next aux type (chunk reused)
        mgr.sync_all();
    }

    // ---- Step 4: Cleanup ----
    // In stored mode, free replicated data + cached L⁻¹ (no longer needed).
    // In direct mode, keep them for per-iteration rebuilds.
    if (storage_mode_ != StorageMode::OnTheFly) {
        free_per_gpu_data();
        if (d_cached_L_inv_) {
//            MultiGpuManager::DeviceGuard guard(0);
            tracked_syclFree(d_cached_L_inv_);
            d_cached_L_inv_ = nullptr;
        }
    }

    // Release intermediate_matrix_B_ dummy from lightweight constructor
    {
//         MultiGpuManager::DeviceGuard guard(0);
         intermediate_matrix_B_.release();
    }

    scattered_ = true;
    allocate_per_device_workspace();

    for (int d = 0; d < num_gpus_; d++) {
        double mb = (double)naux_local_[d] * nbas2 * sizeof(double) / (1024.0 * 1024.0);
        std::cout << "  [GPU " << d << "] B_local: " << std::fixed << std::setprecision(1)
                  << mb << " MB (" << naux_local_[d] << " aux)" << std::endl;
    }
    std::cout << "[RI-Dist] B distributed to " << num_gpus_ << " GPUs (independent build)" << std::endl;
}

// ============================================================
//  Distributed Fock build
// ============================================================
void ERI_RI_Distributed_RHF::compute_fock_matrix() {
    // OnTheFly: rebuild B per iteration (semi_direct_ri / direct_ri)
    if (storage_mode_ == StorageMode::OnTheFly) {
        chunked_fock_build();
        return;
    }
    // OutOfCore: B stored on host, streamed to GPU per iteration
    if (storage_mode_ == StorageMode::OutOfCore) {
        out_of_core_fock_build();
        return;
    }
    // GPU_Resident: B on GPU(s)
    if (!scattered_) distributed_build_B();

    // Density-matrix-based Fock (before coefficient matrix is available, e.g. SAD guess)
    if (!rhf_.get_hasMatrixC()) {
        const int nbas = num_basis_;
        const size_t nbas2 = (size_t)nbas * nbas;
        const int threads = 256;
        auto& mgr = MultiGpuManager::instance();
        const real_t* d_D_gpu0 = rhf_.get_density_matrix().device_ptr();
        const real_t* d_H_gpu0 = rhf_.get_core_hamiltonian_matrix().device_ptr();

        // Replicate D to all GPUs
        std::vector<real_t*> d_D(num_gpus_, nullptr);

        // Ensure source data is ready
        mgr.compute_stream(0).wait_and_throw();

        for (int d = 0; d < num_gpus_; d++) {
            auto& q = mgr.compute_stream(d);
//            MultiGpuManager::DeviceGuard guard(d);
            if (d == 0) { d_D[d] = const_cast<real_t*>(d_D_gpu0); }
            else {
                d_D[d] = sycl::malloc_device<real_t>(nbas2, q);
                if (!d_D[d]) throw std::runtime_error("D allocation failed");
                nccl::transfer(d_D_gpu0, 0, d_D[d], d, nbas2);
            }
        }

        // ---- Distributed J build (same as coefficient-based path) ----
        for (int d = 0; d < num_gpus_; d++) {
//            MultiGpuManager::DeviceGuard guard(d);
            auto& q = mgr.compute_stream(d);
            int nl = naux_local_[d];
            const double one = 1.0, zero = 0.0;
            oneapi::mkl::blas::column_major::gemv(
                q, oneapi::mkl::transpose::trans, (int)nbas2,
                nl, one, d_B_local_[d], (int)nbas2, d_D[d], 1, zero,
                d_W_local_[d], 1);
            int blk = ((int)nbas2 + threads - 1) / threads;
            {
                gpu::require_fp64(q);

                q.submit([&](sycl::handler &cgh) {
                        auto d_J_local__d_ct0 = d_J_local_[d];
                        const double *d_B_local__d_ct1 = d_B_local_[d];
                        const double *d_W_local__d_ct2 = d_W_local_[d];

                        cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                        [=](sycl::nd_item<1> item) {
                            distributed_J_accumulate_kernel(item,
                                    d_J_local__d_ct0, d_B_local__d_ct1,
                                    d_W_local__d_ct2, nbas, nl);
                            });
                    });
            }
        }
        mgr.sync_all();

        {
            std::vector<const real_t*> src(num_gpus_);
            std::vector<real_t*> dst(num_gpus_);
        
            for (int d = 0; d < num_gpus_; d++) {
                src[d] = d_J_local_[d];
                dst[d] = d_J_local_[d];
            }
        
            nccl::all_reduce_sum(src, dst, nbas2);
        }

        // ---- Distributed K build (density-matrix based) ----
        // T_P[μν] = Σ_λ D^T[μλ] × B_P[λν],  K_local = Σ_P T_P^T × B_P, then AllReduce
        for (int d = 0; d < num_gpus_; d++) {
//            MultiGpuManager::DeviceGuard guard(d);
//            dpct::blas::descriptor_ptr handle = mgr.cublas(d);
//            handle->set_queue(mgr.compute_stream(d));
            auto& q = mgr.compute_stream(d);
            int nl = naux_local_[d];
            const double one = 1.0, zero = 0.0;
            q.memset(d_K_local_[d], 0, nbas2 * sizeof(double));

            // Allocate T and V temporaries
            real_t *d_T = nullptr, *d_V = nullptr;
            d_T = sycl::malloc_device<real_t>((size_t)nl * nbas2, q);
            d_V = sycl::malloc_device<real_t>((size_t)nl * nbas2, q);

            // T_P = D^T × B_P  (batched: naux_local batches of [nbas×nbas] × [nbas×nbas])
            oneapi::mkl::blas::column_major::gemm_batch(
                q, oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans, nbas, nbas, nbas, one, d_D[d],
                nbas, 0LL, d_B_local_[d], nbas, (long long)nbas2, zero, d_T,
                nbas, (long long)nbas2, nl);

            // V_P = T_P^T × B_P
            oneapi::mkl::blas::column_major::gemm_batch(
                q, oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans, nbas, nbas, nbas, one, d_T,
                nbas, (long long)nbas2, d_B_local_[d], nbas, (long long)nbas2,
                zero, d_V, nbas, (long long)nbas2, nl);

            // K_local = Σ_P V_P  (= V × ones, using DGEMV on [nbas² × nl] col-major)
            {
                real_t* d_ones = nullptr;
                d_ones = (real_t *)sycl::malloc_device(
                    nl * sizeof(double), q);
                // Fill with 1.0
                std::vector<double> ones(nl, 1.0);
                q.memcpy(d_ones, ones.data(), nl * sizeof(double)).wait();
                oneapi::mkl::blas::column_major::gemv(
                    q, oneapi::mkl::transpose::nontrans,
                    (int)nbas2, nl, one, d_V, (int)nbas2, d_ones, 1, zero,
                    d_K_local_[d], 1).wait_and_throw();
                sycl::free(d_ones, q);
            }
            q.wait_and_throw();
            sycl::free(d_T, q);
            sycl::free(d_V, q);
        }
        mgr.sync_all();

        {
            std::vector<const real_t*> src(num_gpus_);
            std::vector<real_t*> dst(num_gpus_);
        
            for (int d = 0; d < num_gpus_; d++) {
                src[d] = d_K_local_[d];
                dst[d] = d_K_local_[d];
            }
        
            nccl::all_reduce_sum(src, dst, nbas2);
        }

        // ---- Fock assembly on GPU 0 ----
        {
//            MultiGpuManager::DeviceGuard guard(0);
            auto& q0 = mgr.compute_stream(0);
            q0.wait_and_throw();
            
            int blk = ((int)nbas2 + threads - 1) / threads;
            {
                gpu::require_fp64(q0);

                q0.submit([&](sycl::handler &cgh) {
                    const double *d_J_local__ct1 = d_J_local_[0];
                    const double *d_K_local__ct2 = d_K_local_[0];
                    auto rhf__get_fock_matrix_device_ptr_ct3 =
                        rhf_.get_fock_matrix().device_ptr();

                    cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        distributed_fock_assemble_kernel(item,
                                d_H_gpu0, d_J_local__ct1, d_K_local__ct2,
                                rhf__get_fock_matrix_device_ptr_ct3, nbas);
                        });
                });
            }
            q0.wait_and_throw();
        }
        for (int d = 1; d < num_gpus_; d++) {
//            MultiGpuManager::DeviceGuard guard(d);
            auto& q = mgr.compute_stream(d);
            sycl::free(d_D[d], q);
        }
        return;
    }

    const int nbas = num_basis_;
    const int nocc = num_occ_;
    const size_t nbas2 = (size_t)nbas * nbas;
    const int threads = 256;
    auto& mgr = MultiGpuManager::instance();

    const real_t* d_D_gpu0 = rhf_.get_density_matrix().device_ptr();
    const real_t* d_C_gpu0 = rhf_.get_coefficient_matrix().device_ptr();
    const real_t* d_H_gpu0 = rhf_.get_core_hamiltonian_matrix().device_ptr();

    // Replicate D and C to all GPUs
    std::vector<real_t*> d_D(num_gpus_, nullptr);
    std::vector<real_t*> d_C(num_gpus_, nullptr);
    mgr.compute_stream(0).wait_and_throw();
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
//        MultiGpuManager::DeviceGuard guard(d);
        if (d == 0) {
            d_D[d] = const_cast<real_t*>(d_D_gpu0);
            d_C[d] = const_cast<real_t*>(d_C_gpu0);
        } else {
            d_D[d] = sycl::malloc_device<real_t>(nbas2, q);
            d_C[d] = sycl::malloc_device<real_t>(nbas2, q);
            if (!d_D[d] || !d_C[d])
                throw std::runtime_error("D/C allocation failed");

            nccl::transfer(d_D_gpu0, 0, d_D[d], d, nbas2);
            nccl::transfer(d_C_gpu0, 0, d_C[d], d, nbas2);
        }
    }

    // ---- J build ----
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
//        MultiGpuManager::DeviceGuard guard(d);
        int nl = naux_local_[d];
        const double one = 1.0, zero = 0.0;

        // W_local[P] = Σ_{μν} B_local[P,μν] × D[μν]
        // B_local as [nbas² × nl] col-major: cublasDgemv(OP_T, nbas², nl, ...)
        oneapi::mkl::blas::column_major::gemv(
            q, oneapi::mkl::transpose::trans, (int)nbas2, nl,
            one, d_B_local_[d], (int)nbas2, d_D[d], 1, zero, d_W_local_[d], 1);

        int blk = ((int)nbas2 + threads - 1) / threads;
        {
            gpu::require_fp64(q);

            q.submit([&](sycl::handler &cgh) {
                    auto d_J_local__d_ct0 = d_J_local_[d];
                    const double *d_B_local__d_ct1 = d_B_local_[d];
                    const double *d_W_local__d_ct2 = d_W_local_[d];

                    cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        distributed_J_accumulate_kernel(item,
                                d_J_local__d_ct0, d_B_local__d_ct1,
                                d_W_local__d_ct2, nbas, nl);
                        });
                });
        }
    }
    mgr.sync_all();


    {
        std::vector<const real_t*> src(num_gpus_);
        std::vector<real_t*> dst(num_gpus_);
    
        for (int d = 0; d < num_gpus_; d++) {
            src[d] = d_J_local_[d];
            dst[d] = d_J_local_[d];
        }
    
        nccl::all_reduce_sum(src, dst, nbas2);
    }

    // ---- K build ----
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
//        MultiGpuManager::DeviceGuard guard(d);
        int nl = naux_local_[d];
        const double one = 1.0, zero = 0.0, two = 2.0;

        q.memset(d_K_local_[d], 0, nbas2 * sizeof(real_t));
        oneapi::mkl::blas::column_major::gemm_batch(
            q, oneapi::mkl::transpose::nontrans,
            oneapi::mkl::transpose::nontrans, nocc, nbas, nbas, one, d_C[d],
            nbas, 0LL, d_B_local_[d], nbas, (long long)nbas2, zero,
            d_X_local_[d], nocc, (long long)(nbas * nocc), nl);

        int total_xpack = nl * nbas * nocc;
        int blk = (total_xpack + threads - 1) / threads;
        {
            gpu::require_fp64(q);

            q.submit([&](sycl::handler &cgh) {
                    const double *d_X_local__d_ct0 = d_X_local_[d];
                    auto d_X_packed_local__d_ct1 = d_X_packed_local_[d];

                    cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        distributed_pack_X_kernel(item, d_X_local__d_ct0,
                                                      d_X_packed_local__d_ct1,
                                                      nbas, nl, nocc);
                        });
                });
        }

        size_t nl_nocc = (size_t)nl * nocc;
        oneapi::mkl::blas::column_major::gemm(
            q, oneapi::mkl::transpose::trans,
            oneapi::mkl::transpose::nontrans, nbas, nbas, (int)nl_nocc, two,
            d_X_packed_local_[d], (int)nl_nocc, d_X_packed_local_[d],
            (int)nl_nocc, zero, d_K_local_[d], nbas);
    }
    mgr.sync_all();

    {
        std::vector<const real_t*> src(num_gpus_);
        std::vector<real_t*> dst(num_gpus_);

        for (int d = 0; d < num_gpus_; d++) {
            src[d] = d_K_local_[d];
            dst[d] = d_K_local_[d];
        }
        nccl::all_reduce_sum(src, dst, nbas2);
    }

    // ---- Fock assembly on GPU 0 ----
    {
//        MultiGpuManager::DeviceGuard guard(0);
        auto& q0 = mgr.compute_stream(0);
        q0.wait_and_throw();
        real_t* d_F = rhf_.get_fock_matrix().device_ptr();
        int blk = ((int)nbas2 + threads - 1) / threads;
        {
            gpu::require_fp64(q0);

            q0.submit([&](sycl::handler &cgh) {
                const double *d_J_local__ct1 = d_J_local_[0];
                const double *d_K_local__ct2 = d_K_local_[0];

                cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                [=](sycl::nd_item<1> item) {
                    distributed_fock_assemble_kernel(item,
                            d_H_gpu0, d_J_local__ct1, d_K_local__ct2, d_F,
                            nbas);
                    });
            });
        }
        q0.wait_and_throw();
    }

    for (int d = 1; d < num_gpus_; d++) {
//        MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        sycl::free(d_D[d], q);
        sycl::free(d_C[d], q);
    }
}

// ============================================================
//  Out-of-core B: build partitions to pinned host memory (once).
//  If full B fits on GPU, keep it there instead (no transfer overhead).
// ============================================================
void ERI_RI_Distributed_RHF::free_host_partitions() {
    auto& mgr = MultiGpuManager::instance();
    auto& q0 = mgr.compute_stream(0);

    mgr.sync_all();
    for (auto& p : host_partitions_) {
        if (p.h_B) {
          sycl::free(p.h_B, q); p.h_B = nullptr;
        }
    }
    host_partitions_.clear();
    out_of_core_ready_ = false;
}

void ERI_RI_Distributed_RHF::build_out_of_core_B() {
    if (out_of_core_ready_) return;

    const int naux = num_auxiliary_basis_;
    const int nbas = num_basis_;
    const size_t nbas2 = (size_t)nbas * nbas;
    auto& mgr = MultiGpuManager::instance();
    auto& q0 = mgr.compute_stream(0);

    const std::vector<ShellTypeInfo>& shell_type_infos = hf_.get_shell_type_infos();
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos = hf_.get_shell_pair_type_infos();
    const real_t schwarz_screening_threshold = hf_.get_schwarz_screening_threshold();

    replicate_data_to_gpus();

    // Determine partition size: fit B_partition + 3c_chunk + workspace on GPU 0
    const size_t total_mem = mgr.device(0).get_info<sycl::info::device::global_mem_size>();

    // Conservative estimate, not actual free memory.
    const size_t free_mem = total_mem / 2;

    const size_t reserved = 512ULL * 1024 * 1024;
    const size_t chunk_3c_bytes = (size_t)max_nfunc_chunk_ * nbas2 * sizeof(real_t);
    const size_t available = (free_mem > reserved + chunk_3c_bytes) ? free_mem - reserved - chunk_3c_bytes : free_mem / 3;

    int max_rows = std::max(1, (int)(available / (nbas2 * sizeof(real_t))));
    max_rows = std::min(max_rows, naux);


    // Check if full B fits on GPU (no out-of-core needed)
    const bool fits_on_gpu = ((size_t)naux * nbas2 * sizeof(real_t) + chunk_3c_bytes + reserved < free_mem);

    if (fits_on_gpu) {
        // Full B fits on GPU — use optimized compute_RI_IntermediateMatrixB (parallel streams)
        std::cout << "[RI-Dist] Full B fits on GPU (" << naux * nbas2 * sizeof(real_t) / (1024*1024)
                  << " MB). Building with optimized path." << std::endl;

        real_t* d_B_full = nullptr;
        d_B_full = tracked_syclMalloc<real_t>((size_t)naux * nbas2, q0);
        q0.memset(d_B_full, 0, (size_t)naux * nbas2 * sizeof(real_t));

        gpu::compute_RI_IntermediateMatrixB(
            shell_type_infos, shell_pair_type_infos,
            hf_.get_primitive_shells().device_ptr(),
            hf_.get_cgto_normalization_factors().device_ptr(),
            auxiliary_shell_type_infos_,
            auxiliary_primitive_shells_.device_ptr(),
            auxiliary_cgto_normalization_factors_.device_ptr(),
            d_B_full, d_persistent_shell_pair_indices_,
            schwarz_upper_bound_factors.device_ptr(),
            auxiliary_schwarz_upper_bound_factors.device_ptr(),
            schwarz_screening_threshold,
            nbas, naux,
            hf_.get_boys_grid().device_ptr(), false);

        d_B_local_[0] = d_B_full;
        naux_local_[0] = naux;
        P_start_[0] = 0;
        host_partitions_.resize(1);
        host_partitions_[0] = {nullptr, 0, naux};
        out_of_core_ready_ = true;
        std::cout << "[RI-Dist] Out-of-core B ready (GPU-resident)" << std::endl;
        return;
    }

    const int n_partitions = (naux + max_rows - 1) / max_rows;
    std::cout << "[RI-Dist] Out-of-core B: " << n_partitions << " partition(s), "
              << max_rows << " rows each" << std::endl;

    // Allocate host partitions
    host_partitions_.resize(n_partitions);
    for (int k = 0; k < n_partitions; k++) {
        auto& q = mgr.compute_stream(0);
        const int P_start = k * max_rows;
        const int P_count = std::min(max_rows, naux - P_start);
        host_partitions_[k].P_start = P_start;
        host_partitions_[k].nrows = P_count;
        if (fits_on_gpu) {
            host_partitions_[k].h_B = nullptr;  // will use GPU-resident B
        } else {
            host_partitions_[k].h_B = sycl::malloc_host<real_t>(
                (size_t)P_count * nbas2, q);
        }
    }

    // Build each partition: 3c2e + L⁻¹ DGEMM on GPU 0, then copy to host
//    dpct::select_device(0);
    auto& g = per_gpu_data_[0];

    // GPU buffers (reused per partition)
    real_t* d_B_row = nullptr;
    real_t* d_3c_chunk = nullptr;
    if (fits_on_gpu) {
        // Allocate full B on GPU
        d_B_row = sycl::malloc_device<real_t>((size_t)naux * nbas2, q0);
        q0.memset(d_B_row, 0, (size_t)naux * nbas2 * sizeof(real_t));
    } else {
        d_B_row = sycl::malloc_device<real_t>((size_t)max_rows * nbas2, q0);
    }
    d_3c_chunk = sycl::malloc_device<real_t>((size_t)max_nfunc_chunk_ * nbas2, q0);

    // Use default stream — operations are ordered, no explicit sync between batches needed
//    dpct::blas::descriptor_ptr h0 = gpu::GPUHandle::cublas();

    for (int k = 0; k < n_partitions; k++) {
        const int P_start = host_partitions_[k].P_start;
        const int P_count = host_partitions_[k].nrows;
        real_t* d_B_dest = fits_on_gpu ? (d_B_row + (size_t)P_start * nbas2) : d_B_row;

        if (!fits_on_gpu)
            q0.memset(d_B_dest, 0, (size_t)P_count * nbas2 * sizeof(real_t));

        for (const auto& batch : aux_batches_) {
            q0.memset(d_3c_chunk, 0, (size_t)batch.nfunc * nbas2 * sizeof(real_t));

            gpu::computeThreeCenterERIs_for_aux_type(q0,
                shell_type_infos, shell_pair_type_infos, g.d_pshells,
                g.d_cgto_norms, batch.shell_info, batch.angular_momentum,
                g.d_aux_pshells, g.d_aux_cgto_norms, d_3c_chunk,
                g.d_shell_pairs, nbas, naux, g.d_boys, g.d_schwarz,
                g.d_aux_schwarz, schwarz_screening_threshold, batch.basis_start,
                batch.nfunc, q0);

            const double one_val = 1.0;
            oneapi::mkl::blas::column_major::gemm(
                q0, oneapi::mkl::transpose::nontrans,
                oneapi::mkl::transpose::nontrans, (int)nbas2, P_count,
                batch.nfunc, one_val, d_3c_chunk, (int)nbas2,
                &g.d_L_inv[P_start * naux + batch.basis_start], naux, one_val,
                d_B_dest, (int)nbas2);
        }
        q0.wait_and_throw();

        // Copy partition to host (unless GPU-resident)
        if (!fits_on_gpu) {
//            dpct::get_current_device().queues_wait_and_throw();
            q0.memcpy(host_partitions_[k].h_B, d_B_dest, (size_t)P_count * nbas2 * sizeof(real_t));
            q0.wait_and_throw();
        }
    }

    q0.wait_and_throw();
    }
    sycl::free(d_3c_chunk, q0);

    if (fits_on_gpu) {
        // Keep d_B_row as the single GPU-resident partition
        // Store pointer in first partition's h_B (repurposed as device pointer flag)
        // Actually, store in d_B_local_[0] for the stored RI J/K path
        d_B_local_[0] = d_B_row;
        naux_local_[0] = naux;
        P_start_[0] = 0;
    } else {
        sycl::free(d_B_row, q0);
    }

    out_of_core_ready_ = true;
    std::cout << "[RI-Dist] Out-of-core B ready ("
              << (fits_on_gpu ? "GPU-resident" : "host-streamed") << ")" << std::endl;
}

void ERI_RI_Distributed_RHF::out_of_core_fock_build() {
    const int naux = num_auxiliary_basis_;
    const int nbas = num_basis_;
    const int nocc = num_occ_;
    const size_t nbas2 = (size_t)nbas * nbas;
    const int threads = 256;
    const bool has_C = rhf_.get_hasMatrixC();

    /*
    DPCT1093:11: The "0" device may be not the one intended for use. Adjust the
    selected device if needed.
    */
//    dpct::select_device(0);
//    dpct::blas::descriptor_ptr handle = gpu::GPUHandle::cublas();
//    handle->set_queue(0); // ensure cuBLAS uses default stream for
                          // synchronization with transfer
    auto& mgr = MultiGpuManager::instance();
    auto& q = mgr.compute_stream(0);

    const real_t* d_D = rhf_.get_density_matrix().device_ptr();
    const real_t* d_C = has_C ? rhf_.get_coefficient_matrix().device_ptr() : nullptr;
    const real_t* d_H = rhf_.get_core_hamiltonian_matrix().device_ptr();

    const bool fits_on_gpu = (host_partitions_[0].h_B == nullptr);
    const int n_part = (int)host_partitions_.size();

    // Allocate J/K accumulators + workspace (cached across iterations)
    if (chunked_ws_.empty()) {
        int max_part_rows = 0;
        for (const auto& p : host_partitions_)
            if (p.nrows > max_part_rows) max_part_rows = p.nrows;
        chunked_N_rows_ = max_part_rows;

        chunked_ws_.resize(1);
        auto& w = chunked_ws_[0];
        if (!d_J_local_[0]) d_J_local_[0] =
            sycl::malloc_device<double>(nbas2, q);
        if (!d_K_local_[0]) d_K_local_[0] =
            sycl::malloc_device<double>(nbas2, q);
        if (!fits_on_gpu)
            w.d_B_row = sycl::malloc_device<double>((size_t)max_part_rows * nbas2, q);
        w.d_W = sycl::malloc_device<double>(max_part_rows,q);
        if (has_C) {
            w.d_X = sycl::malloc_device<double>((size_t)max_part_rows * nbas * nocc, q);
            w.d_Xp = sycl::malloc_device<double>((size_t)max_part_rows * nbas * nocc, q);
        }
    }
    auto& ws = chunked_ws_[0];
    q.memset(d_J_local_[0], 0, nbas2 * sizeof(double));
    q.memset(d_K_local_[0], 0, nbas2 * sizeof(double));

    for (const auto& part : host_partitions_) {
        const int P_count = part.nrows;

        real_t* d_B;
        if (fits_on_gpu) {
            d_B = d_B_local_[0] + (size_t)part.P_start * nbas2;
        } else {
            d_B = ws.d_B_row;
            q.memcpy(d_B, part.h_B, (size_t)P_count * nbas2 * sizeof(double)).wait();
        }

        const double one = 1.0, zero = 0.0, two = 2.0;
        oneapi::mkl::blas::column_major::gemv(
            q, oneapi::mkl::transpose::trans, (int)nbas2,
            P_count, one, d_B, (int)nbas2, d_D, 1, zero, ws.d_W, 1);
        oneapi::mkl::blas::column_major::gemv(
            q, oneapi::mkl::transpose::nontrans, (int)nbas2,
            P_count, one, d_B, (int)nbas2, ws.d_W, 1, one, d_J_local_[0], 1);

        if (has_C) {
            oneapi::mkl::blas::column_major::gemm_batch(
                q, oneapi::mkl::transpose::nontrans,
                oneapi::mkl::transpose::nontrans, nocc, nbas, nbas, one, d_C,
                nbas, 0LL, d_B, nbas, (long long)nbas2, zero, ws.d_X, nocc,
                (long long)(nbas * nocc), P_count);
            int total = P_count * nbas * nocc;
            {
                gpu::require_fp64(q);
                real_t* d_X = ws.d_X;
                real_t* d_Xp = ws.d_Xp;
                q.parallel_for(sycl::nd_range<1>(((total + threads - 1) / threads) * threads, threads),
                [=](sycl::nd_item<1> item) {
                    distributed_pack_X_kernel(item, d_X, d_Xp, nbas,
                                                  P_count, nocc);
                    });
            }
            size_t pc = (size_t)P_count * nocc;
            oneapi::mkl::blas::column_major::gemm(
                q, oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans, nbas, nbas, (int)pc, two,
                ws.d_Xp, (int)pc, ws.d_Xp, (int)pc, one, d_K_local_[0], nbas);
        } else {
            oneapi::mkl::blas::column_major::gemm_batch(
                q, oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans, nbas, nbas, nbas, one, d_D,
                nbas, 0LL, d_B, nbas, (long long)nbas2, zero, ws.d_X, nbas,
                (long long)nbas2, P_count);
            oneapi::mkl::blas::column_major::gemm_batch(
                q, oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans, nbas, nbas, nbas, one, ws.d_X,
                nbas, (long long)nbas2, d_B, nbas, (long long)nbas2, zero,
                ws.d_Xp, nbas, (long long)nbas2, P_count);
            std::vector<double> ones(P_count, 1.0);
            q.memcpy(ws.d_W, ones.data(), P_count * sizeof(double)).wait_and_throw();
            oneapi::mkl::blas::column_major::gemv(
                q, oneapi::mkl::transpose::nontrans,
                (int)nbas2, P_count, one, ws.d_Xp, (int)nbas2, ws.d_W, 1, one,
                d_K_local_[0], 1);
        }
    }

    // ---- Fock assembly ----
    {
        int blk = ((int)nbas2 + threads - 1) / threads;
        {
            gpu::require_fp64(q);

            q.submit([&](sycl::handler &cgh) {
                const double *d_J_local__ct1 = d_J_local_[0];
                const double *d_K_local__ct2 = d_K_local_[0];
                auto rhf__get_fock_matrix_device_ptr_ct3 =
                    rhf_.get_fock_matrix().device_ptr();

                cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                [=](sycl::nd_item<1> item) {
                    distributed_fock_assemble_kernel(item,
                            d_H, d_J_local__ct1, d_K_local__ct2,
                            rhf__get_fock_matrix_device_ptr_ct3, nbas);
                    });
            });
        }
        q.wait_and_throw();
    }
}

// ============================================================
//  Chunked Fock build: partition B by rows (P-index), build each
//  row-partition from 3c2e + L⁻¹ DGEMM, compute J/K contribution,
//  then discard.  J and K decompose perfectly by row partition.
//
//  Memory: B_row_chunk (N_rows × nbas²) + X workspace per chunk.
//  N_rows auto-determined from free GPU memory.
// ============================================================
void ERI_RI_Distributed_RHF::chunked_fock_build() try {
    const int naux = num_auxiliary_basis_;
    const int nbas = num_basis_;
    const int nocc = num_occ_;
    const size_t nbas2 = (size_t)nbas * nbas;
    const int threads = 256;
    auto& mgr = MultiGpuManager::instance();

    const std::vector<ShellTypeInfo>& shell_type_infos = hf_.get_shell_type_infos();
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos = hf_.get_shell_pair_type_infos();
    const real_t schwarz_screening_threshold = hf_.get_schwarz_screening_threshold();
    const bool has_C = rhf_.get_hasMatrixC();

    // ---- One-time setup (cached across iterations) ----
    replicate_data_to_gpus();
    allocate_chunked_workspace();

    const int N_rows = chunked_N_rows_;

    // ---- Replicate D/C to all GPUs (copy into cached buffers) ----
    const real_t* d_D_gpu0 = rhf_.get_density_matrix().device_ptr();
    const real_t* d_C_gpu0 = has_C ? rhf_.get_coefficient_matrix().device_ptr() : nullptr;
    const real_t* d_H_gpu0 = rhf_.get_core_hamiltonian_matrix().device_ptr();

    // Ensure source data is ready on GPU 0.
    mgr.compute_stream(0).wait_and_throw();

    for (int d = 1; d < num_gpus_; d++) {
        auto& w = chunked_ws_[d];

        nccl::transfer(d_D_gpu0, 0, w.d_D, d, nbas2);
        if (has_C && w.d_C) {
            nccl::transfer(d_C_gpu0, 0, w.d_C, d, nbas2);
        }
    }

    // D/C pointer per GPU (GPU 0 uses originals)
    std::vector<real_t*> d_D(num_gpus_), d_C(num_gpus_);
    d_D[0] = const_cast<real_t*>(d_D_gpu0);
    d_C[0] = has_C ? const_cast<real_t*>(d_C_gpu0) : nullptr;
    for (int d = 1; d < num_gpus_; d++) {
        d_D[d] = chunked_ws_[d].d_D;
        d_C[d] = chunked_ws_[d].d_C;
    }

    // ---- Zero J/K ----
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        q.memset( d_J_local_[d], 0, nbas2 * sizeof(double));
        q.memset( d_K_local_[d], 0, nbas2 * sizeof(double));
    }

    // ---- Main loop: each GPU handles its fixed naux_local rows ----
    // Within each GPU, sub-chunk if naux_local > N_rows.
    // All GPUs run concurrently (async launch, sync at end).
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        auto& g = per_gpu_data_[d];
        auto& w = chunked_ws_[d];

        const int gpu_P_start = (int)P_start_[d];  // global start row for this GPU
        const int gpu_P_total = naux_local_[d];     // total rows for this GPU
        const int n_sub = (gpu_P_total + N_rows - 1) / N_rows;

        for (int sub = 0; sub < n_sub; sub++) {
            const int local_offset = sub * N_rows;
            const int P_start_global = gpu_P_start + local_offset;
            const int P_count = std::min(N_rows, gpu_P_total - local_offset);

            // Zero B_row
            q.memset(w.d_B_row, 0, (size_t)P_count * nbas2 * sizeof(double));

            // Build B_row by accumulating over aux batches:
            for (const auto& batch : aux_batches_) {
                const size_t Q_c_start = batch.basis_start;
                const int nfunc_c = batch.nfunc;

                q.memset(w.d_3c_chunk, 0, (size_t)nfunc_c * nbas2 * sizeof(double));

                gpu::computeThreeCenterERIs_for_aux_type(q,
                    shell_type_infos, shell_pair_type_infos,
                    g.d_pshells, g.d_cgto_norms,
                    batch.shell_info, batch.angular_momentum,
                    g.d_aux_pshells, g.d_aux_cgto_norms,
                    w.d_3c_chunk, g.d_shell_pairs,
                    nbas, naux, g.d_boys,
                    g.d_schwarz, g.d_aux_schwarz,
                    schwarz_screening_threshold,
                    Q_c_start, nfunc_c, q);

                const double one = 1.0;
                oneapi::mkl::blas::column_major::gemm(
                    q, oneapi::mkl::transpose::nontrans,
                    oneapi::mkl::transpose::nontrans, (int)nbas2, P_count,
                    nfunc_c, one, w.d_3c_chunk, (int)nbas2,
                    &g.d_L_inv[P_start_global * naux + Q_c_start], naux, one,
                    w.d_B_row, (int)nbas2);
            }

            // ---- J contribution ----
            const double one = 1.0, zero = 0.0, two = 2.0;
            oneapi::mkl::blas::column_major::gemv(
                q, oneapi::mkl::transpose::trans, (int)nbas2,
                P_count, one, w.d_B_row, (int)nbas2, d_D[d], 1, zero, w.d_W, 1);
            oneapi::mkl::blas::column_major::gemv(
                q, oneapi::mkl::transpose::nontrans,
                (int)nbas2, P_count, one, w.d_B_row, (int)nbas2, w.d_W, 1, one,
                d_J_local_[d], 1);

            // ---- K contribution ----
            if (has_C) {
                oneapi::mkl::blas::column_major::gemm_batch(
                    q, oneapi::mkl::transpose::nontrans,
                    oneapi::mkl::transpose::nontrans, nocc, nbas, nbas, one,
                    d_C[d], nbas, 0LL, w.d_B_row, nbas, (long long)nbas2, zero,
                    w.d_X, nocc, (long long)(nbas * nocc), P_count);

                int total = P_count * nbas * nocc;
                int blk = (total + threads - 1) / threads;
                {
                    gpu::require_fp64(q);

                    const real_t* d_X = w.d_X;
                    real_t* d_Xp = w.d_Xp;

                    q.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        distributed_pack_X_kernel(item, d_X, d_Xp, nbas,
                                                      P_count, nocc);
                        });
                }

                size_t pc_nocc = (size_t)P_count * nocc;
                oneapi::mkl::blas::column_major::gemm(
                    q, oneapi::mkl::transpose::trans,
                    oneapi::mkl::transpose::nontrans, nbas, nbas, (int)pc_nocc,
                    two, w.d_Xp, (int)pc_nocc, w.d_Xp, (int)pc_nocc, one,
                    d_K_local_[d], nbas);
            } else {
                oneapi::mkl::blas::column_major::gemm_batch(
                    q, oneapi::mkl::transpose::trans,
                    oneapi::mkl::transpose::nontrans, nbas, nbas, nbas, one,
                    d_D[d], nbas, 0LL, w.d_B_row, nbas, (long long)nbas2, zero,
                    w.d_X, nbas, (long long)nbas2, P_count);
                oneapi::mkl::blas::column_major::gemm_batch(
                    q, oneapi::mkl::transpose::trans,
                    oneapi::mkl::transpose::nontrans, nbas, nbas, nbas, one,
                    w.d_X, nbas, (long long)nbas2, w.d_B_row, nbas,
                    (long long)nbas2, zero, w.d_Xp, nbas, (long long)nbas2,
                    P_count);

                // K_local += Σ V_p via DGEMV with ones
                real_t* d_ones = w.d_W;  // reuse W buffer (P_count <= N_rows)
                std::vector<double> ones_vec(P_count, 1.0);

                q.memcpy(d_ones, ones_vec.data(), (size_t)P_count * sizeof(real_t)
                ).wait_and_throw();

                oneapi::mkl::blas::column_major::gemv(
                    q, oneapi::mkl::transpose::nontrans,
                    (int)nbas2, P_count, one, w.d_Xp, (int)nbas2, d_ones, 1,
                    one, d_K_local_[d], 1);
            }
        }  // sub-chunk loop
    }  // GPU loop
    mgr.sync_all();

    // ---- AllReduce J/K across GPUs ----
    if (num_gpus_ > 1) {
        std::vector<const real_t*> src(num_gpus_);
        std::vector<real_t*> dst(num_gpus_);

        // AllReduce J
        for (int d = 0; d < num_gpus_; d++) {
            src[d] = d_J_local_[d];
            dst[d] = d_J_local_[d];
        }

        nccl::all_reduce_sum(src, dst, nbas2);

        // AllReduce K
        for (int d = 0; d < num_gpus_; d++) {
            src[d] = d_K_local_[d];
            dst[d] = d_K_local_[d];
        }
    
        nccl::all_reduce_sum(src, dst, nbas2);
    }

    // ---- Fock assembly on GPU 0 ----
    {
        auto& q0 = mgr.compute_stream(0);
        int blk = ((int)nbas2 + threads - 1) / threads;
        {
        gpu::require_fp64(q0);
        q0.submit([&](sycl::handler &cgh) {
            const double *d_J = d_J_local_[0];
            const double *d_K = d_K_local_[0];
            real_t* d_F = rhf_.get_fock_matrix().device_ptr();
 
                cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                [=](sycl::nd_item<1> item) {
                    distributed_fock_assemble_kernel(item, 
                            d_H_gpu0, d_J, d_K,
                            d_F, nbas);
                    });
            });
        }
        q0.wait_and_throw();
    }

}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ============================================================
//  Semi-Direct RI Distributed
// ============================================================

// Forward declaration from gpu_manager.cu
namespace gpu {
    void computeFockMatrix_RI_Direct_v2(
        const real_t* d_density_matrix, const real_t* d_coefficient_matrix,
        const real_t* d_two_center_eris_cholesky, const real_t* d_L_inv,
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
}

ERI_RI_SemiDirect_Distributed_RHF::ERI_RI_SemiDirect_Distributed_RHF(
    RHF& rhf, const Molecular& auxiliary_molecular)
    : ERI_RI_SemiDirect_RHF(rhf, auxiliary_molecular)
{
    auto& mgr = MultiGpuManager::instance();
    num_gpus_ = mgr.num_devices();
    naux_local_.resize(num_gpus_);
    P_start_.resize(num_gpus_);
    for (int d = 0; d < num_gpus_; d++) {
        auto [start, end] = aux_partition(num_auxiliary_basis_, num_gpus_, d);
        P_start_[d] = start;
        naux_local_[d] = (int)(end - start);
    }
    std::cout << "[Semi-Direct-RI-Dist] " << num_gpus_ << " GPUs, naux=" << num_auxiliary_basis_ << std::endl;
}

ERI_RI_SemiDirect_Distributed_RHF::~ERI_RI_SemiDirect_Distributed_RHF() = default;

void ERI_RI_SemiDirect_Distributed_RHF::compute_fock_matrix() {
    // Before coefficient matrix is available: use precomputed B for density-matrix Fock
    if (!rhf_.get_hasMatrixC()) {
        /*
        DPCT1093:23: The "0" device may be not the one intended for use. Adjust
        the selected device if needed.
        */
//        dpct::select_device(0);
        auto& q = MultiGpuManager::instance().compute_stream(0);
        const size_t nbas2 = (size_t)num_basis_ * num_basis_;
        const DeviceHostMatrix<real_t>& density_matrix = rhf_.get_density_matrix();
        const DeviceHostMatrix<real_t>& core_hamiltonian_matrix = rhf_.get_core_hamiltonian_matrix();
        DeviceHostMatrix<real_t>& fock_matrix = rhf_.get_fock_matrix();

        // Allocate temporary workspace
        real_t *dJ, *dK, *dW, *dT, *dV;
        dJ = tracked_syclMalloc<real_t>(nbas2, q);
        dK = tracked_syclMalloc<real_t>(nbas2, q);
        dW = tracked_syclMalloc<real_t>(num_auxiliary_basis_, q);
        dT = tracked_syclMalloc<real_t>(nbas2, q);
        dV = tracked_syclMalloc<real_t>(nbas2, q);

        gpu::computeFockMatrix_RI_RHF_with_density_matrix(
            density_matrix.device_ptr(), core_hamiltonian_matrix.device_ptr(),
            intermediate_matrix_B_cpu_.device_ptr(), fock_matrix.device_ptr(),
            num_basis_, num_auxiliary_basis_, dJ, dK, dW, dT, dV);
        q.wait_and_throw();
        tracked_syclFree(dJ); tracked_syclFree(dK);
        tracked_syclFree(dW); tracked_syclFree(dT); tracked_syclFree(dV);
        return;
    }

    // Strategy: GPU 0 runs existing computeFockMatrix_RI_Direct_v2 (builds temp B, computes J/K).
    // This works because Semi-Direct allocates/frees B each iteration.
    // For multi-GPU: after GPU 0 computes the full B internally, we intercept
    // and use the distributed J/K build.
    //
    // Simpler approach for now: just call the single-GPU path on GPU 0.
    // The multi-GPU benefit comes from future optimization where B is distributed.
    // For now, this acts as a correct baseline that validates the factory wiring.

    // Actually, let's do the proper distribution:
    // 1. GPU 0: compute 3c2e → B (using existing code)
    // 2. Scatter B_local to all GPUs
    // 3. Distributed J/K + AllReduce

    const int nbas = num_basis_;
    const int naux = num_auxiliary_basis_;
    const int nocc = rhf_.get_num_electrons() / 2;
    const size_t nbas2 = (size_t)nbas * nbas;
    const int threads = 256;
    auto& mgr = MultiGpuManager::instance();
    auto& q0 = mgr.compute_stream(0);

    // Step 1: Compute full B on GPU 0 using existing Semi-Direct path
    real_t* d_B_full = nullptr;
    {
//        MultiGpuManager::DeviceGuard guard(0);
        d_B_full = tracked_syclMalloc<real_t>((size_t)naux * nbas2, q0);
        q0.memset(d_B_full, 0, (size_t)naux * nbas2 * sizeof(real_t));

        // Compute 3c2e using existing function
        gpu::computeThreeCenterERIs(
            hf_.get_shell_type_infos(), hf_.get_shell_pair_type_infos(),
            hf_.get_primitive_shells().device_ptr(),
            hf_.get_cgto_normalization_factors().device_ptr(),
            auxiliary_shell_type_infos_, auxiliary_primitive_shells_.device_ptr(),
            auxiliary_cgto_normalization_factors_.device_ptr(),
            d_B_full, primitive_shell_pair_indices.device_ptr(),
            nbas, naux, hf_.get_boys_grid().device_ptr(),
            schwarz_upper_bound_factors.device_ptr(),
            auxiliary_schwarz_upper_bound_factors.device_ptr(),
            hf_.get_schwarz_screening_threshold(), false);

        // B = L⁻¹ × 3c2e via trsm
//        dpct::blas::descriptor_ptr h0 = gpu::GPUHandle::cublas();
        const double one = 1.0;
        oneapi::mkl::blas::column_major::trsm(
            q0, oneapi::mkl::side::right, oneapi::mkl::uplo::upper,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::diag::nonunit,
            (int)nbas2, naux, one, two_center_eris.device_ptr(), naux, d_B_full,
            (int)nbas2);
    }
    q0.wait_and_throw();

    // Step 2: Scatter B_local to all GPUs
    std::vector<real_t*> d_B_local(num_gpus_, nullptr);
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        size_t local_size = (size_t)naux_local_[d] * nbas2;
        size_t offset = P_start_[d] * nbas2;
//        MultiGpuManager::DeviceGuard guard(d);
        d_B_local[d] = sycl::malloc_device<double>(local_size, q);
        if(d == 0){
            q.memcpy(d_B_local[d], d_B_full + offset, local_size * sizeof(double)).wait_and_throw();
        } else {
            nccl::transfer( d_B_full + offset, 0, d_B_local[d], d, local_size);
        }
    }
    { //MultiGpuManager::DeviceGuard guard(0);
      tracked_syclFree(d_B_full); }

    // Step 3: Replicate D, C
    const real_t* d_D0 = rhf_.get_density_matrix().device_ptr();
    const real_t* d_C0 = rhf_.get_coefficient_matrix().device_ptr();
    const real_t* d_H0 = rhf_.get_core_hamiltonian_matrix().device_ptr();
    std::vector<real_t*> d_D(num_gpus_, nullptr);
    std::vector<real_t*> d_C(num_gpus_, nullptr);

    d_D[0] = const_cast<real_t*>(d_D0);
    d_C[0] = const_cast<real_t*>(d_C0);

    q0.wait_and_throw();

    for (int d = 1; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);

        d_D[d] = sycl::malloc_device<real_t>(nbas2, q);
        d_C[d] = sycl::malloc_device<real_t>(nbas2, q);
        nccl::transfer(d_D0, 0, d_D[d], d, nbas2);
        nccl::transfer(d_C0, 0, d_C[d], d, nbas2);
    }

    // Step 4: Distributed J build
    std::vector<real_t*> d_J_local(num_gpus_), d_K_local(num_gpus_), d_W_local(num_gpus_);
    for (int d = 0; d < num_gpus_; d++) {
        //MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        int nl = naux_local_[d];
        d_W_local[d] = sycl::malloc_device<double>(nl, q);
        d_J_local[d] = sycl::malloc_device<double>(nbas2, q);
        d_K_local[d] = sycl::malloc_device<double>(nbas2, q);
        q.memset(d_J_local[d], 0, nbas2 * sizeof(real_t));
        q.memset(d_K_local[d], 0, nbas2 * sizeof(real_t));
//        dpct::blas::descriptor_ptr handle = mgr.cublas(d);
//        handle->set_queue(mgr.compute_stream(d));
        const double one = 1.0, zero = 0.0;
        oneapi::mkl::blas::column_major::gemv(
            q, oneapi::mkl::transpose::trans, (int)nbas2, nl,
            one, d_B_local[d], (int)nbas2, d_D[d], 1, zero, d_W_local[d], 1);
        int blk = ((int)nbas2 + threads - 1) / threads;
        {
            gpu::require_fp64(q);
            q.submit([&](sycl::handler &cgh) {
                    auto d_J_local_d_ct0 = d_J_local[d];
                    const double *d_B_local_d_ct1 = d_B_local[d];
                    const double *d_W_local_d_ct2 = d_W_local[d];
 
                    cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        distributed_J_accumulate_kernel(item,
                                d_J_local_d_ct0, d_B_local_d_ct1,
                                d_W_local_d_ct2, nbas, nl);
                    });
            });
        }
    }

    mgr.sync_all();

    if (num_gpus_ > 1) {
        std::vector<const real_t*> src(num_gpus_);
        std::vector<real_t*> dst(num_gpus_);

        for (int d = 0; d < num_gpus_; d++) {
            src[d] = d_J_local[d];
            dst[d] = d_J_local[d];
        }

        nccl::all_reduce_sum(src, dst, nbas2);
    }

    // Step 5: Distributed K build
    for (int d = 0; d < num_gpus_; d++) {
        //MultiGpuManager::DeviceGuard guard(d);
//        dpct::blas::descriptor_ptr handle = mgr.cublas(d);
//        handle->set_queue(mgr.compute_stream(d));
        auto& q = mgr.compute_stream(d);
        int nl = naux_local_[d];
        const double one = 1.0, zero = 0.0, two = 2.0;
        q.memset(d_K_local[d], 0, nbas2 * sizeof(double));
        real_t* d_X = nullptr; real_t* d_Xp = nullptr;
        d_X = sycl::malloc_device<real_t>((size_t)nl * nbas * nocc, q);
        d_Xp = sycl::malloc_device<real_t>((size_t)nl * nbas * nocc, q);
        oneapi::mkl::blas::column_major::gemm_batch(
            q, oneapi::mkl::transpose::nontrans,
            oneapi::mkl::transpose::nontrans, nocc, nbas, nbas, one, d_C[d],
            nbas, 0LL, d_B_local[d], nbas, (long long)nbas2, zero, d_X, nocc,
            (long long)(nbas * nocc), nl);
        int total = nl * nbas * nocc;
        {
            gpu::require_fp64(q);
            q.parallel_for(
                sycl::nd_range<1>(((total + threads - 1) / threads) * threads, threads),
                [=](sycl::nd_item<1> item) {
                    distributed_pack_X_kernel(item, d_X, d_Xp, nbas, nl, nocc);
                });
        }
        oneapi::mkl::blas::column_major::gemm(
            q, oneapi::mkl::transpose::trans,
            oneapi::mkl::transpose::nontrans, nbas, nbas, nl * nocc, two, d_Xp,
            nl * nocc, d_Xp, nl * nocc, zero, d_K_local[d], nbas);
        q.wait_and_throw();
        sycl::free(d_X, q);
            sycl::free(d_Xp, q);
    }
    mgr.sync_all();

    if (num_gpus_ > 1) {
        std::vector<const real_t*> src(num_gpus_);
        std::vector<real_t*> dst(num_gpus_);

        for (int d = 0; d < num_gpus_; d++) {
            src[d] = d_K_local[d];
            dst[d] = d_K_local[d];
        }
        nccl::all_reduce_sum(src, dst, nbas2);
}

    // Step 6: Fock assembly on GPU 0
    { //MultiGpuManager::DeviceGuard guard(0);
      auto& q0 = mgr.compute_stream(0);
      int blk = ((int)nbas2 + threads - 1) / threads;
        {
            gpu::require_fp64(q0);

            q0.submit([&](sycl::handler &cgh) {
                const double *d_J = d_J_local[0];
                const double *d_K = d_K_local[0];
                real_t* d_F = rhf_.get_fock_matrix().device_ptr();

                cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                [=](sycl::nd_item<1> item) {
                    distributed_fock_assemble_kernel(item, d_H0, d_J, d_K, d_F, nbas);
                });
            });
        }
        q0.wait_and_throw(); }

    // Cleanup
    for (int d = 0; d < num_gpus_; d++) {
        //MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        sycl::free(d_B_local[d], q);
            sycl::free(d_W_local[d], q);
            sycl::free(d_J_local[d], q);
            sycl::free(d_K_local[d], q);
        if (d > 0) {
          sycl::free(d_D[d], q);
          sycl::free(d_C[d], q);
        }
    }
}

// ============================================================
//  Distributed RI-ADC(2) Schur complement
// ============================================================

void ERI_RI_Distributed_RHF::compute_sos_adc2(int n_states) {
    const int nocc = rhf_.get_num_electrons() / 2 - rhf_.get_num_frozen_core();
    const int nvir = rhf_.get_num_basis() - rhf_.get_num_electrons() / 2;
    const int singles_dim = nocc * nvir;

    std::cout << "\n---- Distributed RI-ADC(2) Schur ----"
              << " nocc=" << nocc << ", nvir=" << nvir
              << ", num_gpus=" << num_gpus_
              << ", singles=" << singles_dim
              << ", nstates=" << n_states << std::endl;

    if (rhf_.get_num_frozen_core() != 0) {
        std::cerr << "[Distributed ADC(2)] Error: frozen core not yet supported." << std::endl;
        return;
    }

    auto& mgr = MultiGpuManager::instance();
    auto& q0 = mgr.compute_stream(0);
    real_t* d_C = rhf_.get_coefficient_matrix().device_ptr();  // on GPU 0
    const int nbas = num_basis_;

    // --- Step 1: Build MO-transformed B blocks on each GPU ---
    Timer setup_timer;
    std::vector<real_t*> d_B_ia_local(num_gpus_, nullptr);
    std::vector<real_t*> d_B_ab_local(num_gpus_, nullptr);
    std::vector<real_t*> d_B_ij_local(num_gpus_, nullptr);

    q0.wait_and_throw();
    for (int d = 0; d < num_gpus_; d++) {
        //MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);

        // Need C on this GPU
        real_t* d_C_dev = d_C;
        if (d > 0) {
            d_C_dev = sycl::malloc_device<real_t>((size_t)nbas * nbas, q);
            nccl::transfer( d_C, 0, d_C_dev, d, (size_t)nbas * nbas);
        }

        d_B_ia_local[d] = build_B_ia_local(d_B_local_[d], naux_local_[d],
                                           d_C_dev, nbas, nocc, nvir);
        d_B_ab_local[d] = build_B_ab_local(d_B_local_[d], naux_local_[d],
                                           d_C_dev, nbas, nocc, nvir);
        d_B_ij_local[d] = build_B_ij_local(d_B_local_[d], naux_local_[d],
                                           d_C_dev, nbas, nocc, nvir);

        if (d > 0) {
            q.wait_and_throw();
            sycl::free(d_C_dev, q);
        }
    }
    mgr.sync_all();

    std::cout << "  B-block build time: " << std::fixed << std::setprecision(3)
              << setup_timer.elapsed_seconds() << " s" << std::endl;

    // --- Step 2: Build M11 (distributed) ---
    Timer m11_timer;
    real_t* d_M11 = nullptr;
    {
        //MultiGpuManager::DeviceGuard guard(0);
        d_M11 = tracked_syclMalloc<real_t>((size_t)singles_dim * singles_dim, q0);
    }
    RIADC2SchurDistributedOperator::build_M11_distributed(
        d_M11, num_gpus_,
        d_B_ia_local, d_B_ab_local, d_B_ij_local,
        naux_local_,
        rhf_.get_orbital_energies().device_ptr(),
        nocc, nvir);
    std::cout << "  M11 build time: " << std::fixed << std::setprecision(3)
              << m11_timer.elapsed_seconds() << " s" << std::endl;

    // --- Step 3: Davidson + omega iteration ---
    std::vector<double> eigenvalues;
    std::vector<real_t> h_eigenvectors((size_t)n_states * singles_dim, 0.0);
    {
        Timer dav_timer;
        std::cout << "\n  --- Distributed RI-ADC(2) Schur Davidson ---" << std::endl;

        RIADC2SchurDistributedOperator op(
            num_gpus_,
            d_B_ia_local, d_B_ab_local, d_B_ij_local,
            naux_local_, d_M11,
            rhf_.get_orbital_energies().device_ptr(),
            nocc, nvir);

        DavidsonConfig dav_config;
        dav_config.num_eigenvalues = n_states;
        dav_config.convergence_threshold = 1e-6;
        dav_config.max_subspace_size = std::min(singles_dim, std::max(30, 4 * n_states));
        dav_config.max_iterations = 200;
        dav_config.use_preconditioner = true;
        dav_config.symmetric = true;
        dav_config.verbose = 1;

        // Initial solve (omega=0)
        op.set_omega(0.0);
        {
            DavidsonSolver solver(op, dav_config);
            solver.solve();
            eigenvalues.resize(n_states);
            const auto& evals = solver.get_eigenvalues();
            for (int k = 0; k < n_states && k < (int)evals.size(); k++)
                eigenvalues[k] = evals[k];
        }

        std::cout << "  [Dist] Initial (omega=0):";
        for (int k = 0; k < n_states; k++)
            std::cout << " " << std::fixed << std::setprecision(6) << eigenvalues[k];
        std::cout << std::endl;

        // Per-root omega iteration
        const double omega_thr = 1e-8;
        const int max_omega_iter = 15;

        for (int root = 0; root < n_states; root++) {
            double omega = eigenvalues[root];
            bool converged = false;

            for (int iter = 0; iter < max_omega_iter; iter++) {
                op.set_omega(omega);
                DavidsonSolver solver(op, dav_config);
                solver.solve();

                const auto& evals = solver.get_eigenvalues();
                double omega_new = (root < (int)evals.size()) ? evals[root] : omega;
                double delta = std::abs(omega_new - omega);

                std::cout << "  [Dist] Root " << root + 1 << " iter " << std::setw(2) << iter + 1
                          << ": omega=" << std::fixed << std::setprecision(8) << omega_new
                          << ", d_omega=" << std::scientific << std::setprecision(2) << delta
                          << std::defaultfloat << std::endl;

                if (delta < omega_thr) {
                    eigenvalues[root] = omega_new;
                    solver.copy_eigenvectors_to_host(h_eigenvectors.data());
                    converged = true;
                    std::cout << "  [Dist] Root " << root + 1 << ": converged in "
                              << iter + 1 << " iterations" << std::endl;
                    break;
                }
                omega = omega_new;
                if (iter == max_omega_iter - 1)
                    solver.copy_eigenvectors_to_host(h_eigenvectors.data());
            }
            if (!converged) {
                eigenvalues[root] = omega;
                std::cout << "  [Dist] Root " << root + 1 << ": NOT converged after "
                          << max_omega_iter << " iterations" << std::endl;
            }
        }

        std::cout << "  [Dist] Davidson time: " << std::fixed << std::setprecision(3)
                  << dav_timer.elapsed_seconds() << " s" << std::endl;
    }

    // --- Step 4: Excited state properties ---
    {
        //MultiGpuManager::DeviceGuard guard(0);
        mgr.sync_all();
        tracked_syclFree(d_M11);
    }

    rhf_.set_excitation_energies(eigenvalues);

    rhf_.get_coefficient_matrix().toHost();
    const auto& prim_shells = rhf_.get_primitive_shells();
    const auto& cgto_norms = rhf_.get_cgto_normalization_factors();
    const_cast<DeviceHostMemory<PrimitiveShell>&>(prim_shells).toHost();
    const_cast<DeviceHostMemory<real_t>&>(cgto_norms).toHost();

    auto es_result = compute_excited_state_properties(
        "Distributed-RI-ADC(2)",
        prim_shells.host_ptr(), prim_shells.size(),
        cgto_norms.host_ptr(),
        rhf_.get_shell_type_infos(),
        rhf_.get_coefficient_matrix().host_ptr(),
        eigenvalues, h_eigenvectors.data(),
        n_states, rhf_.get_num_basis(), nocc, nvir);
    rhf_.set_oscillator_strengths(es_result.oscillator_strengths);
    rhf_.set_excited_state_report(es_result.report);

    // Cleanup MO-transformed B blocks
    for (int d = 0; d < num_gpus_; d++) {
        //MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        sycl::free(d_B_ia_local[d], q);
        sycl::free(d_B_ab_local[d], q);
        sycl::free(d_B_ij_local[d], q);
    }
}

// ============================================================
//  Distributed SOS-Laplace-ADC(2) — O(N⁴) with Laplace-point parallelism
// ============================================================

void ERI_RI_Distributed_RHF::compute_sos_laplace_adc2(int n_states) {
    const int nocc = rhf_.get_num_electrons() / 2 - rhf_.get_num_frozen_core();
    const int nvir = rhf_.get_num_basis() - rhf_.get_num_electrons() / 2;
    const int singles_dim = nocc * nvir;
    const int naux_total = num_auxiliary_basis_;

    std::cout << "\n---- Distributed SOS-Laplace-ADC(2) ----"
              << " nocc=" << nocc << ", nvir=" << nvir
              << ", naux=" << naux_total
              << ", num_gpus=" << num_gpus_
              << ", singles=" << singles_dim
              << ", nstates=" << n_states << std::endl;

    if (rhf_.get_num_frozen_core() != 0) {
        std::cerr << "[SOS-Laplace-ADC(2)] Error: frozen core not yet supported." << std::endl;
        return;
    }

    auto& mgr = MultiGpuManager::instance();
    auto& q0 = mgr.compute_stream(0);
    real_t* d_C = rhf_.get_coefficient_matrix().device_ptr();
    const int nbas = num_basis_;

    // --- Step 1: Build B_ia on each GPU ---
    Timer setup_timer;
    std::vector<real_t*> d_B_ia_local(num_gpus_, nullptr);
    // Also build B_ab, B_ij for M11 (then free them)
    std::vector<real_t*> d_B_ab_local(num_gpus_, nullptr);
    std::vector<real_t*> d_B_ij_local(num_gpus_, nullptr);

    for (int d = 0; d < num_gpus_; d++) {
        //MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        real_t* d_C_dev = d_C;
        if (d > 0) {
            d_C_dev = sycl::malloc_device<real_t>((size_t)nbas * nbas, q);
            nccl::transfer( d_C, 0, d_C_dev, d, (size_t)nbas * nbas);
        }
        d_B_ia_local[d] = build_B_ia_local(d_B_local_[d], naux_local_[d],
                                           d_C_dev, nbas, nocc, nvir);
        d_B_ab_local[d] = build_B_ab_local(d_B_local_[d], naux_local_[d],
                                           d_C_dev, nbas, nocc, nvir);
        d_B_ij_local[d] = build_B_ij_local(d_B_local_[d], naux_local_[d],
                                           d_C_dev, nbas, nocc, nvir);
        if (d > 0) {
            q.wait_and_throw();
            sycl::free(d_C_dev, q);
        }
    }
    mgr.sync_all();

    std::cout << "  B-block build time: " << std::fixed << std::setprecision(3)
              << setup_timer.elapsed_seconds() << " s" << std::endl;

    // --- Step 2: Build M11 distributed ---
    Timer m11_timer;
    real_t* d_M11 = nullptr;
    {
        //MultiGpuManager::DeviceGuard guard(0);
        d_M11 = tracked_syclMalloc<real_t>((size_t)singles_dim * singles_dim, q0);
    }
    RIADC2SchurDistributedOperator::build_M11_distributed(
        d_M11, num_gpus_,
        d_B_ia_local, d_B_ab_local, d_B_ij_local,
        naux_local_,
        rhf_.get_orbital_energies().device_ptr(),
        nocc, nvir);
    std::cout << "  M11 build time: " << std::fixed << std::setprecision(3)
              << m11_timer.elapsed_seconds() << " s" << std::endl;

    // Free B_ab, B_ij (not needed for SOS-Laplace sigma)
    for (int d = 0; d < num_gpus_; d++) {
        //MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        sycl::free(d_B_ab_local[d], q);
        sycl::free(d_B_ij_local[d], q);
    }

    // --- Step 3: Davidson + omega iteration ---
    std::vector<double> eigenvalues;
    std::vector<real_t> h_eigenvectors((size_t)n_states * singles_dim, 0.0);
    {
        Timer dav_timer;
        std::cout << "\n  --- Distributed SOS-Laplace-ADC(2) Davidson ---" << std::endl;

        SOSLaplaceADC2DistributedOperator op(
            num_gpus_, d_B_ia_local, naux_local_,
            d_M11, rhf_.get_orbital_energies().device_ptr(),
            nocc, nvir, naux_total);

        DavidsonConfig dav_config;
        dav_config.num_eigenvalues = n_states;
        dav_config.convergence_threshold = 1e-6;
        dav_config.max_subspace_size = std::min(singles_dim, std::max(30, 4 * n_states));
        dav_config.max_iterations = 200;
        dav_config.use_preconditioner = true;
        dav_config.symmetric = true;
        dav_config.verbose = 1;

        op.set_omega(0.0);
        op.update_laplace_quadrature();
        {
            DavidsonSolver solver(op, dav_config);
            solver.solve();
            eigenvalues.resize(n_states);
            const auto& evals = solver.get_eigenvalues();
            for (int k = 0; k < n_states && k < (int)evals.size(); k++)
                eigenvalues[k] = evals[k];
        }

        std::cout << "  [SOS-LT] Initial (omega=0):";
        for (int k = 0; k < n_states; k++)
            std::cout << " " << std::fixed << std::setprecision(6) << eigenvalues[k];
        std::cout << std::endl;

        const double omega_thr = 1e-8;
        const int max_omega_iter = 15;

        for (int root = 0; root < n_states; root++) {
            double omega = eigenvalues[root];
            bool converged = false;
            for (int iter = 0; iter < max_omega_iter; iter++) {
                op.set_omega(omega);
                op.update_laplace_quadrature();
                DavidsonSolver solver(op, dav_config);
                solver.solve();
                const auto& evals = solver.get_eigenvalues();
                double omega_new = (root < (int)evals.size()) ? evals[root] : omega;
                double delta = std::abs(omega_new - omega);
                std::cout << "  [SOS-LT] Root " << root + 1 << " iter " << std::setw(2) << iter + 1
                          << ": omega=" << std::fixed << std::setprecision(8) << omega_new
                          << ", d_omega=" << std::scientific << std::setprecision(2) << delta
                          << std::defaultfloat << std::endl;
                if (delta < omega_thr) {
                    eigenvalues[root] = omega_new;
                    solver.copy_eigenvectors_to_host(h_eigenvectors.data());
                    converged = true;
                    std::cout << "  [SOS-LT] Root " << root + 1 << ": converged in "
                              << iter + 1 << " iterations" << std::endl;
                    break;
                }
                omega = omega_new;
                if (iter == max_omega_iter - 1)
                    solver.copy_eigenvectors_to_host(h_eigenvectors.data());
            }
            if (!converged) {
                eigenvalues[root] = omega;
                std::cout << "  [SOS-LT] Root " << root + 1 << ": NOT converged after "
                          << max_omega_iter << " iterations" << std::endl;
            }
        }
        std::cout << "  [SOS-LT] Davidson time: " << std::fixed << std::setprecision(3)
                  << dav_timer.elapsed_seconds() << " s" << std::endl;
    }

    // --- Step 4: Excited state properties ---
    {
//        MultiGpuManager::DeviceGuard guard(0);
        mgr.sync_all();
        tracked_syclFree(d_M11);
    }

    rhf_.set_excitation_energies(eigenvalues);
    rhf_.get_coefficient_matrix().toHost();
    const auto& prim_shells = rhf_.get_primitive_shells();
    const auto& cgto_norms = rhf_.get_cgto_normalization_factors();
    const_cast<DeviceHostMemory<PrimitiveShell>&>(prim_shells).toHost();
    const_cast<DeviceHostMemory<real_t>&>(cgto_norms).toHost();

    auto es_result = compute_excited_state_properties(
        "Distributed-SOS-Laplace-ADC(2)",
        prim_shells.host_ptr(), prim_shells.size(),
        cgto_norms.host_ptr(),
        rhf_.get_shell_type_infos(),
        rhf_.get_coefficient_matrix().host_ptr(),
        eigenvalues, h_eigenvectors.data(),
        n_states, rhf_.get_num_basis(), nocc, nvir);
    rhf_.set_oscillator_strengths(es_result.oscillator_strengths);
    rhf_.set_excited_state_report(es_result.report);

    // Cleanup
    for (int d = 0; d < num_gpus_; d++) {
//        MultiGpuManager::DeviceGuard guard(d);
        auto& q = mgr.compute_stream(d);
        sycl::free(d_B_ia_local[d], q);
    }
}

// ============================================================
//  build_B_*_local: MO-transform B_local for distributed ADC(2)
// ============================================================

// Forward declaration from eri_ri.cu (no-handle overload)
sycl::event transform_intermediate_matrix(sycl::queue& q,int norbs, int nocc, int nvir, int naux,
                                   double* d_C, double* d_B, double* d_tmp);

real_t* ERI_RI_Distributed_RHF::build_B_ia_local(
    const real_t* d_B_ao, int naux_local,
    real_t* d_C, int nbas, int nocc, int nvir, int d)
{
    auto& q = MultiGpuManager::instance().compute_stream(d);
    const size_t B_ao_size = (size_t)naux_local * nbas * nbas;

    // Copy AO-basis B (transform is destructive)
    real_t* d_B_copy = nullptr;
    d_B_copy = tracked_syclMalloc<real_t>(B_ao_size, q);
    q.memcpy(d_B_copy, d_B_ao, B_ao_size * sizeof(real_t)).wait_and_throw();

    // Workspace for intermediate result
    real_t* d_tmp = nullptr;
    d_tmp = tracked_syclMalloc<real_t>((size_t)nbas * nvir * naux_local, q);

    // nu→a, then mu→i: B^P_{mu,nu} → B^P_{i,a}
    sycl::event e = transform_intermediate_matrix(q, nbas, nocc, nvir, naux_local, d_C, d_B_copy, d_tmp);
    e.wait_and_throw();
//    transform_intermediate_matrix(nbas, nocc, nvir, naux_local, d_C, d_B_copy, d_tmp);
//    q.wait_and_throw().
    tracked_syclFree(d_tmp);
    return d_B_copy;  // [ov × naux_local] col-major
}

real_t* ERI_RI_Distributed_RHF::build_B_ab_local(
    const real_t* d_B_ao, int naux_local,
    real_t* d_C, int nbas, int nocc, int nvir, int d)
{
//    dpct::blas::descriptor_ptr handle = gpu::GPUHandle::cublas();
    auto& q = MultiGpuManager::instance().compute_stream(d);
    const double alpha = 1.0, beta = 0.0;
    const size_t vv = (size_t)nvir * nvir;

    // Copy AO-basis B
    const size_t B_ao_size = (size_t)naux_local * nbas * nbas;
    real_t* d_B_ao_copy = nullptr;
    d_B_ao_copy = tracked_syclMalloc<real_t>(B_ao_size, q);
    q.memcpy(d_B_ao_copy, d_B_ao, B_ao_size * sizeof(real_t)).wait_and_throw();

    // Step 1: nu→a (virtual): B^P_{mu,a} = sum_nu C_{nu,nocc+a} * B^P_{mu,nu}
    real_t* d_B_mu_a = nullptr;
    d_B_mu_a = tracked_syclMalloc<real_t>((size_t)nbas * nvir * naux_local, q);
    q.memset(d_B_mu_a, 0, (size_t)nbas * nvir * naux_local * sizeof(real_t));

    sycl::event e = oneapi::mkl::blas::column_major::gemm(
        q, oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::nontrans, nvir, naux_local * nbas, nbas, alpha,
        &d_C[nocc], nbas, d_B_ao_copy, nbas, beta, d_B_mu_a, nvir);
    e.wait_and_throw();
    tracked_syclFree(d_B_ao_copy);

    // Step 2: Transpose [nvir × naux_local*nbas] → [naux_local*nbas × nvir]
    real_t* d_B_transposed = nullptr;
    d_B_transposed = tracked_syclMalloc<real_t>((size_t)nbas * nvir * naux_local, q);
    {
        oneapi::mkl::blas::column_major::omatcopy(
            q, oneapi::mkl::transpose::trans,
            nvir, naux_local * nbas, alpha,
            d_B_mu_a, nvir, d_B_transposed, naux_local * nbas);
    }

    // Step 3: mu→b (virtual): B^P_{b,a} = sum_mu C_{mu,nocc+b} * B^P_{mu,a}
//    q.memset(d_B_mu_a, 0, (size_t)nbas * nbas * naux_local * sizeof(real_t));
    oneapi::mkl::blas::column_major::gemm(
        q, oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::nontrans, nvir, naux_local * nvir, nbas, alpha,
        &d_C[nocc], nbas, d_B_transposed, nbas, beta, d_B_mu_a, nvir);

    // Step 4: Transpose to get [vv × naux_local] col-major layout
    {
        oneapi::mkl::blas::column_major::omatcopy(
            q, oneapi::mkl::transpose::trans,
            naux_local * nvir, nvir, alpha,
            d_B_mu_a, naux_local * nvir, d_B_transposed, nvir);
    }
    // d_B_transposed[P*vv + b*nvir + a] = B^P_{b,a}

    q.wait_and_throw();
    tracked_syclFree(d_B_mu_a);
    return d_B_transposed;  // [vv × naux_local] col-major
}

real_t* ERI_RI_Distributed_RHF::build_B_ij_local(
    const real_t* d_B_ao, int naux_local,
    real_t* d_C, int nbas, int nocc, int nvir, int d)
{
//    dpct::blas::descriptor_ptr handle = gpu::GPUHandle::cublas();
    auto& q = MultiGpuManager::instance().compute_stream(d);
    const double alpha = 1.0, beta = 0.0;
    const size_t oo = (size_t)nocc * nocc;

    // Copy AO-basis B
    const size_t B_ao_size = (size_t)naux_local * nbas * nbas;
    real_t* d_B_ao_copy = nullptr;
    d_B_ao_copy = tracked_syclMalloc<real_t>(B_ao_size, q);
    q.memcpy(d_B_ao_copy, d_B_ao, B_ao_size * sizeof(real_t)).wait_and_throw();

    // Step 1: nu→j (occupied): B^P_{mu,j} = sum_nu C_{nu,j} * B^P_{mu,nu}
    real_t* d_B_mu_j = nullptr;
    d_B_mu_j = tracked_syclMalloc<real_t>((size_t)nbas * nocc * naux_local, q);
    q.memset(d_B_mu_j, 0, (size_t)nbas * nocc * naux_local * sizeof(real_t));

    sycl::event e = oneapi::mkl::blas::column_major::gemm(
        q, oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::nontrans, nocc, naux_local * nbas, nbas, alpha,
        d_C, nbas, d_B_ao_copy, nbas, beta, d_B_mu_j, nocc);
    e.wait_and_throw();
    tracked_syclFree(d_B_ao_copy);

    // Step 2: Transpose [nocc × naux_local*nbas] → [naux_local*nbas × nocc]
    real_t* d_B_transposed = nullptr;
    d_B_transposed = tracked_syclMalloc<real_t>((size_t)nbas * nocc * naux_local, q);
    {
        oneapi::mkl::blas::column_major::omatcopy(
            q, oneapi::mkl::transpose::trans, nocc, naux_local * nbas,
            alpha, d_B_mu_j, nocc, d_B_transposed, naux_local * nbas);
    }

    // Step 3: mu→i (occupied): B^P_{i,j} = sum_mu C_{mu,i} * B^P_{mu,j}
//    q.memset(d_B_mu_j, 0, (size_t)nbas * nbas * naux_local * sizeof(real_t));
    oneapi::mkl::blas::column_major::gemm(
        q, oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::nontrans, nocc, naux_local * nocc, nbas, alpha,
        d_C, nbas, d_B_transposed, nbas, beta, d_B_mu_j, nocc);

    // Step 4: Transpose to get [oo × naux_local] col-major layout
    {
        sycl::event e2 = oneapi::mkl::blas::column_major::omatcopy(
            q, oneapi::mkl::transpose::trans, naux_local * nocc, nocc,
            alpha, d_B_mu_j, naux_local * nocc, d_B_transposed, nocc);

        e2.wait_and_throw();
    }
    // d_B_transposed[P*oo + i*nocc + j] = B^P_{i,j}

    tracked_syclFree(d_B_mu_j);
    return d_B_transposed;  // [oo × naux_local] col-major
}

} // namespace gansu

#endif // GANSU_MULTI_GPU
