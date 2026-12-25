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
 * @file sos_laplace_adc2_distributed_operator.cu
 * @brief Multi-GPU SOS-Laplace-ADC(2) — Laplace-point-parallel sigma
 *
 * Each GPU holds the full B_ia (AllGathered from local pieces).
 * The Laplace τ loop is partitioned across GPUs: each GPU
 * computes sigma contributions for its assigned τ points,
 * then AllReduce(sigma_schur) [ov doubles].
 */

#ifdef GANSU_MULTI_GPU

#include "sos_laplace_adc2_distributed_operator.hpp"
#include "multi_gpu_manager.hpp"
#include "nccl_comm.hpp"
#include "gpu_manager.hpp"
#include "device_host_memory.hpp"
#include "laplace_quadrature.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>

#ifndef GANSU_CPU_ONLY
#include <sycl/sycl.hpp>
#include <oneapi/mkl/blas.hpp>
#endif

namespace gansu {

// ============================================================
//  Kernels (same as sos_laplace_adc2_operator.cu)
// ============================================================

void dist_sos_scale_B_kernel(sycl::nd_item<1> item,
    const real_t* __restrict__ d_B,
    real_t* __restrict__ d_C,
    const real_t* __restrict__ d_eps_occ,
    const real_t* __restrict__ d_eps_vir,
    int nocc, int nvir, int naux, double t_half)
{
    const size_t idx = item.get_global_linear_id();
    size_t ov = (size_t)nocc * nvir;
    if (idx >= ov * naux) return;
    size_t P = idx / ov;
    size_t ia = idx % ov;
    int i = (int)(ia / nvir);
    int a = (int)(ia % nvir);
    double scale = exp(-t_half * (d_eps_vir[a] - d_eps_occ[i]));
    d_C[idx] = d_B[idx] * scale;
}

void dist_sos_scale_by_trial_kernel(sycl::nd_item<1> item,
    const real_t* __restrict__ d_B_scaled,
    const real_t* __restrict__ d_x,
    real_t* __restrict__ d_F,
    int nov, int naux)
{
    const size_t idx = item.get_global_linear_id();
    if (idx >= (size_t)nov * naux) return;
    size_t ia = idx % nov;
    d_F[idx] = d_B_scaled[idx] * d_x[ia];
}

void dist_sos_rowdot_kernel(sycl::nd_item<1> item,
    const real_t* __restrict__ d_A,
    const real_t* __restrict__ d_B,
    real_t* __restrict__ d_sigma,
    double scale_factor,
    int nov, int naux)
{
    const size_t ia = item.get_global_linear_id();
    if (ia >= nov) return;
    double sum = 0.0;
    for (int P = 0; P < naux; P++)
        sum += d_A[(size_t)P * nov + ia] * d_B[(size_t)P * nov + ia];
    d_sigma[ia] += scale_factor * sum;
}

// ============================================================
//  Constructor / Destructor
// ============================================================

SOSLaplaceADC2DistributedOperator::SOSLaplaceADC2DistributedOperator(
    int num_gpus,
    const std::vector<real_t*>& d_B_ia_local,
    const std::vector<int>& naux_local,
    const real_t* d_M11,
    const real_t* d_orbital_energies,
    int nocc, int nvir, int naux_total,
    double c_os, int n_laplace)
    : num_gpus_(num_gpus), nocc_(nocc), nvir_(nvir), naux_(naux_total),
      ov_(nocc * nvir), c_os_(c_os), n_laplace_(n_laplace)
{
    // Read orbital energies from GPU 0
    auto& mgr = MultiGpuManager::instance();
    auto& q0 = mgr.compute_stream(0);
    std::vector<real_t> eps(static_cast<size_t>(nocc_) + nvir_);
    q0.memcpy(eps.data(), d_orbital_energies,
              eps.size() * sizeof(real_t)).wait_and_throw();
    eps_occ_.assign(eps.begin(), eps.begin() + nocc_);
    eps_vir_.assign(eps.begin() + nocc_, eps.end());

    // GPU 0 allocations
    {
        d_M11_ = tracked_syclMalloc<real_t>((size_t)ov_ * ov_, q0);
        q0.memcpy(d_M11_, d_M11,
              static_cast<size_t>(ov_) * ov_ * sizeof(real_t)).wait_and_throw();
        d_D1_ = tracked_syclMalloc<real_t>(ov_, q0);
        d_diagonal_ = tracked_syclMalloc<real_t>(ov_, q0);
    }
    compute_D1();
    compute_diagonal();

    allocate_workspace();
    allgather_B_ia(d_B_ia_local, naux_local);
    update_laplace_quadrature();

    std::cout << "[SOS-LT-ADC(2)-Distributed] Initialized: nocc=" << nocc
              << " nvir=" << nvir << " naux=" << naux_total
              << " num_gpus=" << num_gpus << " n_laplace=" << n_laplace
              << " c_os=" << c_os << std::endl;
}

SOSLaplaceADC2DistributedOperator::~SOSLaplaceADC2DistributedOperator() {
    free_workspace();
    tracked_syclFree(d_M11_);
    tracked_syclFree(d_D1_);
    tracked_syclFree(d_diagonal_);
}

// ============================================================
//  Workspace
// ============================================================

void SOSLaplaceADC2DistributedOperator::allocate_workspace() {
    auto& mgr = MultiGpuManager::instance();
    ws_.resize(num_gpus_);
    size_t ov_aux = (size_t)ov_ * naux_;
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        auto& w = ws_[d];
        w.d_B_ia_full = sycl::malloc_device<real_t>(ov_aux ,q);
        w.d_x = sycl::malloc_device<real_t>(ov_ ,q);
        w.d_B_scaled = sycl::malloc_device<real_t>(ov_aux ,q);
        w.d_F = sycl::malloc_device<real_t>(ov_aux ,q);
        w.d_X_PQ = sycl::malloc_device<real_t>((size_t)naux_ * naux_ ,q);
        w.d_temp = sycl::malloc_device<real_t>(ov_aux ,q);
        w.d_sigma_local = sycl::malloc_device<real_t>(ov_ ,q);
        w.d_eps_occ = sycl::malloc_device<real_t>(nocc_ ,q);
        w.d_eps_vir = sycl::malloc_device<real_t>(nvir_ ,q);
        q.memcpy(w.d_eps_occ, eps_occ_.data(), nocc_ * sizeof(double)).wait_and_throw();
        q.memcpy(w.d_eps_vir, eps_vir_.data(), nvir_ * sizeof(double)).wait_and_throw();
    }
}

void SOSLaplaceADC2DistributedOperator::free_workspace() {
    auto& mgr = MultiGpuManager::instance();
    mgr.sync_all();

    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        auto& w = ws_[d];
        sycl::free(w.d_B_ia_full, q);
        sycl::free(w.d_x, q);
        sycl::free(w.d_B_scaled, q);
        sycl::free(w.d_F, q);
        sycl::free(w.d_X_PQ, q);
        sycl::free(w.d_temp, q);
        sycl::free(w.d_sigma_local, q);
        sycl::free(w.d_eps_occ, q);
        sycl::free(w.d_eps_vir, q);
        w = {};
    }
    ws_.clear();
}

// ============================================================
//  AllGather B_ia_local → B_ia_full on each GPU
// ============================================================

void SOSLaplaceADC2DistributedOperator::allgather_B_ia(
    const std::vector<real_t*>& d_B_ia_local,
    const std::vector<int>& naux_local)
{
    // Compute P_start for each GPU
    auto& mgr = MultiGpuManager::instance();
    mgr.sync_all();
    std::vector<size_t> P_start(num_gpus_ + 1, 0);
    for (int d = 0; d < num_gpus_; d++)
        P_start[d + 1] = P_start[d] + naux_local[d];

    // Each GPU receives all pieces
    for (int d_dst = 0; d_dst < num_gpus_; d_dst++) {
        for (int d_src = 0; d_src < num_gpus_; d_src++) {
            size_t offset = P_start[d_src] * ov_;
            size_t count = (size_t)naux_local[d_src] * ov_;

            if (count == 0) continue;

            nccl::transfer(
                d_B_ia_local[d_src], d_src,
                ws_[d_dst].d_B_ia_full + offset, d_dst,
                count);
        }
    }

    mgr.sync_all();
    std::cout << "[SOS-LT-ADC(2)-Distributed] AllGather B_ia complete ("
              << (double)ov_ * naux_ * sizeof(real_t) / (1024.0 * 1024.0)
              << " MB/GPU)" << std::endl;
}

// ============================================================
//  D1, diagonal, preconditioner, Laplace quadrature
// ============================================================

void SOSLaplaceADC2DistributedOperator::compute_D1() {
    auto& q0 = MultiGpuManager::instance().compute_stream(0);
    std::vector<double> D1(ov_);
    for (int i = 0; i < nocc_; i++)
        for (int a = 0; a < nvir_; a++)
            D1[i * nvir_ + a] = eps_vir_[a] - eps_occ_[i];
    q0.memcpy(d_D1_, D1.data(), ov_ * sizeof(double)).wait_and_throw();
}

void SOSLaplaceADC2DistributedOperator::compute_diagonal() {
    auto& q0 = MultiGpuManager::instance().compute_stream(0);
    q0.memcpy(d_diagonal_, d_D1_, ov_ * sizeof(double)).wait_and_throw();
}

void SOSLaplaceADC2DistributedOperator::apply_preconditioner(
    const real_t* d_input, real_t* d_output) const
{
    auto& q0 = MultiGpuManager::instance().compute_stream(0);
    std::vector<double> D1(ov_), input(ov_);
    q0.memcpy(D1.data(), d_D1_, ov_ * sizeof(double)).wait_and_throw();
    q0.memcpy(input.data(), d_input, ov_ * sizeof(double)).wait_and_throw();
    for (int ia = 0; ia < ov_; ia++) {
        double denom = D1[ia] - omega_;
        if (std::abs(denom) < 1e-10) denom = (denom >= 0) ? 1e-10 : -1e-10;
        input[ia] /= denom;
    }
    q0.memcpy(d_output, input.data(), ov_ * sizeof(double)).wait_and_throw();
}

void SOSLaplaceADC2DistributedOperator::set_omega(real_t omega) {
    omega_ = omega;
}

void SOSLaplaceADC2DistributedOperator::update_laplace_quadrature() {
    double Delta_min = 2.0 * eps_vir_[0] - 2.0 * eps_occ_[nocc_ - 1];
    double Delta_max = 2.0 * eps_vir_[nvir_ - 1] - 2.0 * eps_occ_[0];
    double x_min = Delta_min - omega_;
    double x_max = Delta_max - omega_;
    if (x_min < 1e-4) {
        std::cerr << "[SOS-LT-ADC(2)-Dist] Warning: omega=" << omega_
                  << " near threshold Delta_min=" << Delta_min << std::endl;
        x_min = 1e-4;
    }
    if (x_max < x_min + 0.1) x_max = x_min + 10.0;
    auto quad = generate_laplace_quadrature(x_min, x_max, n_laplace_);
    laplace_t_.resize(quad.num_points);
    laplace_w_.resize(quad.num_points);
    for (int k = 0; k < quad.num_points; k++) {
        laplace_t_[k] = quad.points[k];
        laplace_w_[k] = quad.weights[k];
    }
}

// ============================================================
//  apply() — Laplace-point-parallel sigma build
// ============================================================

void SOSLaplaceADC2DistributedOperator::apply(
    const real_t* d_input, real_t* d_output) const
{
    auto& mgr = MultiGpuManager::instance();
    auto& q0 = mgr.compute_stream(0);
    const double one = 1.0, zero = 0.0;
    const int threads = 256;
    const int n_tau = (int)laplace_t_.size();
    const size_t ov_bytes = (size_t)ov_ * sizeof(real_t);

    // Step 1: σ = M11 · x  (GPU 0)
    {
        oneapi::mkl::blas::column_major::gemv(
            q0, oneapi::mkl::transpose::nontrans,
            ov_, ov_, one, d_M11_, ov_, d_input, 1,
            zero, d_output, 1).wait_and_throw();
    }

    // Broadcast x + zero sigma_local on each GPU
    std::vector<real_t> x_host(ov_);
    q0.memcpy(x_host.data(), d_input, ov_bytes).wait_and_throw();
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        q.memcpy(ws_[d].d_x, x_host.data(), ov_bytes).wait_and_throw();
        q.memset(ws_[d].d_sigma_local, 0, ov_bytes).wait_and_throw();
    }

    // Step 2: Distribute Laplace points across GPUs
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        auto& w = ws_[d];

        // This GPU handles τ points: k = d, d+num_gpus, d+2*num_gpus, ...
        for (int k = d; k < n_tau; k += num_gpus_) {
            double t = laplace_t_[k];
            double wt = laplace_w_[k];
            double t_half = t / 2.0;
            double prefactor = -c_os_ * wt * std::exp(omega_ * t);

            size_t total = (size_t)ov_ * naux_;

            // Scale B → B̃
            {
                int blk = (int)((total + threads - 1) / threads);
                q.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                     [=](sycl::nd_item<1> item) {
                        dist_sos_scale_B_kernel(item,
                            w.d_B_ia_full, w.d_B_scaled, w.d_eps_occ, w.d_eps_vir,
                            nocc_, nvir_, naux_, t_half);
                });
            }

            // F = B̃ × x (element-wise)
            {
                int blk = (int)((total + threads - 1) / threads);
                q.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                     [=](sycl::nd_item<1> item) {
                        dist_sos_scale_by_trial_kernel(item,
                        w.d_B_scaled, w.d_x, w.d_F, ov_, naux_);
                });
            }

            // X = F^T · B̃  [naux × naux]
            oneapi::mkl::blas::column_major::gemm(
                q, oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans,
                naux_, naux_, ov_, one,
                w.d_F, ov_, w.d_B_scaled, ov_,
                zero, w.d_X_PQ, naux_).wait_and_throw();

            // temp = B̃ · X  [ov × naux]
            oneapi::mkl::blas::column_major::gemm(
                q, oneapi::mkl::transpose::nontrans,
                oneapi::mkl::transpose::nontrans,
                ov_, naux_, naux_, one,
                w.d_B_scaled, ov_, w.d_X_PQ, naux_,
                zero, w.d_temp, ov_).wait_and_throw();

            // σ_local += prefactor × rowdot(B̃, temp)
            {
                int blk = (ov_ + threads - 1) / threads;
                q.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                     [=](sycl::nd_item<1> item) {
                        dist_sos_rowdot_kernel(item,
                          w.d_B_scaled, w.d_temp, w.d_sigma_local,
                          prefactor, ov_, naux_);
                });
            }
        }
    }

    // Step 3: AllReduce sigma_local → GPU 0

    mgr.sync_all();

    std::vector<const real_t*> sendbufs(num_gpus_);
    std::vector<real_t*> recvbufs(num_gpus_);

    for (int d = 0; d < num_gpus_; d++) {
        sendbufs[d] = ws_[d].d_sigma_local;
        recvbufs[d] = ws_[d].d_sigma_local;
    }

    nccl::all_reduce_sum(sendbufs, recvbufs, (size_t)ov_);

    // Step 4: σ += sigma_schur (GPU 0)
    {
        oneapi::mkl::blas::column_major::axpy(
            q0, ov_, one, ws_[0].d_sigma_local, 1,
            d_output, 1).wait_and_throw();
    }
}

} // namespace gansu

#endif // GANSU_MULTI_GPU
