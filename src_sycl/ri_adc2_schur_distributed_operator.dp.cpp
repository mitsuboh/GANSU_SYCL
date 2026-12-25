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
 * @file ri_adc2_schur_distributed_operator.cu
 * @brief Multi-GPU distributed RI-ADC(2) Schur complement operator
 *
 * See ri_adc2_schur_distributed_operator.hpp for algorithm overview.
 */

#ifdef GANSU_MULTI_GPU

#include "ri_adc2_schur_distributed_operator.hpp"
#include "multi_gpu_manager.hpp"
#include "nccl_comm.hpp"
#include "gpu_manager.hpp"
#include "device_host_memory.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <oneapi/mkl.hpp>

#ifndef GANSU_CPU_ONLY
#include <sycl/sycl.hpp>
#endif

namespace gansu {

// ============================================================
//  Forward declarations of M11 kernels from ri_adc2_schur_operator.cu
//  (__global__ functions have external linkage in CUDA)
// ============================================================

SYCL_EXTERNAL void ri_adc2_build_cis_kernel(sycl::nd_item<1> item,
    const double* __restrict__ ovov, const double* __restrict__ oovv,
    const double* __restrict__ eps, double* __restrict__ M11,
    int nocc, int nvir);

SYCL_EXTERNAL void ri_adc2_build_t2_kernel(sycl::nd_item<1> item,
    const double* __restrict__ ovov, const double* __restrict__ eps,
    double* __restrict__ t2, int nocc, int nvir);

SYCL_EXTERNAL void ri_adc2_ovov_to_4d_kernel(sycl::nd_item<1> item,
    const double* __restrict__ ovov_matrix, double* __restrict__ ovov_4d,
    int nocc, int nvir);

SYCL_EXTERNAL void ri_adc2_add_self_energy_kernel(sycl::nd_item<1> item,
    const double* __restrict__ sigma_oo, const double* __restrict__ sigma_vv,
    double* __restrict__ M11, int nocc, int nvir);

SYCL_EXTERNAL void ri_m11_ISR_kernel(sycl::nd_item<1> item,
    const real_t* __restrict__ d_t2, const real_t* __restrict__ d_eri_ovov,
    real_t* __restrict__ d_ISR_corr, int nocc, int nvir);

SYCL_EXTERNAL void ri_m11_sigma_oo_kernel(sycl::nd_item<1> item,
    const real_t* __restrict__ d_t2, const real_t* __restrict__ d_eri_ovov,
    real_t* __restrict__ d_sigma_oo, int nocc, int nvir);

SYCL_EXTERNAL void ri_m11_sigma_vv_kernel(sycl::nd_item<1> item,
    const real_t* __restrict__ d_t2, const real_t* __restrict__ d_eri_ovov,
    real_t* __restrict__ d_sigma_vv, int nocc, int nvir);

// ============================================================
//  Kernels (same as ri_adc2_schur_operator.cu, duplicated for
//  link independence under GANSU_MULTI_GPU guard)
// ============================================================

void dist_adc2_weight_all_kernel(sycl::nd_item<1> item,
    const double* __restrict__ R_all,
    double* __restrict__ W_all,
    const double* __restrict__ eps_occ,
    const double* __restrict__ eps_vir,
    double omega_J, int nocc, int nvir)
{
    const size_t idx = item.get_global_linear_id();
    int ov = nocc * nvir;
    if (idx >= ov * nvir) return;
    int ic = idx % ov;
    int D = idx / ov;
    int I = ic / nvir;
    int C = ic % nvir;
    double denom = omega_J + eps_occ[I] - eps_vir[C] - eps_vir[D];
    if (fabs(denom) < 1e-12) denom = (denom >= 0.0) ? 1e-12 : -1e-12;
    W_all[idx] = R_all[idx] / denom;
}

void dist_adc2_group_A_all_kernel(sycl::nd_item<1> item,
    const double* __restrict__ eri_vvov,
    const double* __restrict__ W_all,
    double* __restrict__ sigma,
    int nocc, int nvir)
{
    const size_t idx = item.get_global_linear_id();
    int ov = nocc * nvir;
    if (idx >= ov) return;
    int I = idx / nvir;
    int E = idx % nvir;
    int vv = nvir * nvir;

    double coul = 0.0, xc = 0.0;
    for (int D = 0; D < nvir; D++) {
        for (int C = 0; C < nvir; C++) {
            double w = W_all[(I * nvir + C) + D * ov];
            coul += eri_vvov[E * nvir + C + D * vv] * w;
            xc   += eri_vvov[D * nvir + E + C * vv] * w;
        }
    }
    sigma[idx] += 2.0 * coul - xc;
}

void dist_adc2_group_B_all_kernel(sycl::nd_item<1> item,
    const double* __restrict__ ooov1_all,
    const double* __restrict__ ooov2_all,
    const double* __restrict__ W_all,
    double* __restrict__ sigma,
    int nocc, int nvir)
{
    const size_t idx = item.get_global_linear_id();
    int ov = nocc * nvir;
    int oo = nocc * nocc;
    if (idx >= ov) return;
    int K = idx / nvir;
    int E = idx % nvir;

    double val = 0.0;
    for (int I = 0; I < nocc; I++) {
        for (int D = 0; D < nvir; D++) {
            double jk_id = ooov1_all[K + (size_t)(I * nvir + D) * nocc];
            double ik_jd = ooov2_all[(I * nocc + K) + (size_t)D * oo];
            double w = W_all[(I * nvir + E) + (size_t)D * ov];
            val += (jk_id - 2.0 * ik_jd) * w;
        }
    }
    sigma[idx] += val;
}

// ============================================================
//  Constructor / Destructor
// ============================================================

RIADC2SchurDistributedOperator::RIADC2SchurDistributedOperator(
    int num_gpus,
    const std::vector<real_t*>& d_B_ia_local,
    const std::vector<real_t*>& d_B_ab_local,
    const std::vector<real_t*>& d_B_ij_local,
    const std::vector<int>& naux_local,
    const real_t* d_M11,
    const real_t* d_orbital_energies,
    int nocc, int nvir)
    : num_gpus_(num_gpus), nocc_(nocc), nvir_(nvir),
      ov_(nocc * nvir), vv_(nvir * nvir), oo_(nocc * nocc),
      naux_local_(naux_local)
{
    // Store RI block pointers (not owned)
    d_B_ia_local_.resize(num_gpus);
    d_B_ab_local_.resize(num_gpus);
    d_B_ij_local_.resize(num_gpus);
    for (int d = 0; d < num_gpus; d++) {
        d_B_ia_local_[d] = d_B_ia_local[d];
        d_B_ab_local_[d] = d_B_ab_local[d];
        d_B_ij_local_[d] = d_B_ij_local[d];
    }

    // Read orbital energies from GPU 0
    auto& mgr = MultiGpuManager::instance();
    auto& q = mgr.compute_stream(0);

    std::vector<double> eps(nocc + nvir);

    q.memcpy(eps.data(), d_orbital_energies,
             (nocc + nvir) * sizeof(double)).wait();

    eps_occ_.assign(eps.begin(), eps.begin() + nocc);
    eps_vir_.assign(eps.begin() + nocc, eps.end());

    // GPU 0 allocations
    {
        d_M11_ = gansu::tracked_syclMalloc<real_t>( (size_t)ov_ * ov_, q);
        q.memcpy(d_M11_, d_M11, (size_t)ov_ * ov_ * sizeof(real_t)).wait();
        d_eps_occ_dev_ = gansu::tracked_syclMalloc<real_t>( nocc, q);
        d_eps_vir_dev_ = gansu::tracked_syclMalloc<real_t>( nvir, q);
        q.memcpy(d_eps_occ_dev_, eps_occ_.data(), nocc * sizeof(real_t)).wait();
        q.memcpy(d_eps_vir_dev_, eps_vir_.data(), nvir * sizeof(real_t)).wait();
        d_D1_ = gansu::tracked_syclMalloc<real_t>(ov_, q);
        d_diagonal_ = gansu::tracked_syclMalloc<real_t>(ov_, q);
        d_W_all_ = gansu::tracked_syclMalloc<real_t>( (size_t)ov_ * nvir, q);
    }


    compute_D1();
    compute_diagonal();
    allocate_workspace();

    std::cout << "[RI-ADC(2)-Schur-Distributed] Initialized: nocc=" << nocc
              << " nvir=" << nvir << " num_gpus=" << num_gpus << " naux_local=[";
    for (int d = 0; d < num_gpus; d++) {
        if (d) std::cout << ",";
        std::cout << naux_local[d];
    }
    std::cout << "]" << std::endl;
}

RIADC2SchurDistributedOperator::~RIADC2SchurDistributedOperator() {
    free_workspace();
    tracked_syclFree(d_M11_);
    tracked_syclFree(d_D1_);
    tracked_syclFree(d_diagonal_);
    tracked_syclFree(d_W_all_);
    tracked_syclFree(d_eps_occ_dev_);
    tracked_syclFree(d_eps_vir_dev_);
}

// ============================================================
//  Workspace management
// ============================================================

void RIADC2SchurDistributedOperator::allocate_workspace() {
    auto& mgr = MultiGpuManager::instance();
    ws_.resize(num_gpus_);
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        auto& w = ws_[d];
        int nl = naux_local_[d];

        w.d_x = sycl::malloc_device<real_t>(ov_, q);
        w.d_phi = sycl::malloc_device<real_t>((size_t)nvir_ * nocc_ * nl, q);
        w.d_psi = sycl::malloc_device<real_t>((size_t)nvir_ * nocc_ * nl, q);
        w.d_alpha = sycl::malloc_device<real_t>((size_t)ov_ * nl, q);
        w.d_beta = sycl::malloc_device<real_t>((size_t)nvir_ * nl, q);

        // Buffers for partial -> AllReduced intermediates
        w.d_eri_vvov = sycl::malloc_device<real_t>((size_t)vv_ * nvir_, q);
        w.d_R_all = sycl::malloc_device<real_t>((size_t)ov_ * nvir_, q);
        w.d_ooov1 = sycl::malloc_device<real_t>((size_t)nocc_ * ov_, q);
        w.d_ooov2 = sycl::malloc_device<real_t>((size_t)oo_ * nvir_, q);
    }
}

void RIADC2SchurDistributedOperator::free_workspace() {
    auto& mgr = MultiGpuManager::instance();
    mgr.sync_all();
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        auto& w = ws_[d];
        sycl::free(w.d_x, q);
        sycl::free(w.d_phi, q);
        sycl::free(w.d_psi, q);
        sycl::free(w.d_alpha, q);
        sycl::free(w.d_beta, q);
        sycl::free(w.d_eri_vvov, q);
        sycl::free(w.d_R_all, q);
        sycl::free(w.d_ooov1, q);
        sycl::free(w.d_ooov2, q);
        w = {};
    }
    ws_.clear();
}

// ============================================================
//  D1, diagonal, preconditioner
// ============================================================

void RIADC2SchurDistributedOperator::compute_D1() {
    auto& q = MultiGpuManager::instance().compute_stream(0);
    std::vector<double> D1(ov_);
    for (int i = 0; i < nocc_; i++)
        for (int a = 0; a < nvir_; a++)
            D1[i * nvir_ + a] = eps_vir_[a] - eps_occ_[i];
    q.memcpy(d_D1_, D1.data(), ov_ * sizeof(real_t)).wait();
}

void RIADC2SchurDistributedOperator::compute_diagonal() {
    auto& q = MultiGpuManager::instance().compute_stream(0);
    q.memcpy(d_diagonal_, d_D1_, ov_ * sizeof(real_t)).wait();
}

void RIADC2SchurDistributedOperator::apply_preconditioner(
    const real_t* d_input, real_t* d_output) const
{
    auto& q = MultiGpuManager::instance().compute_stream(0);
    std::vector<double> D1(ov_), input(ov_);
    q.memcpy(D1.data(), d_D1_, ov_ * sizeof(real_t)).wait();
    q.memcpy(input.data(), d_input, ov_ * sizeof(real_t)).wait();
    for (int ia = 0; ia < ov_; ia++) {
        double denom = D1[ia] - omega_;
        if (std::abs(denom) < 1e-10) denom = (denom >= 0) ? 1e-10 : -1e-10;
        input[ia] /= denom;
    }
    q.memcpy(d_output, input.data(), ov_ * sizeof(real_t)).wait();
}

// ============================================================
//  apply() — distributed sigma build
// ============================================================

void RIADC2SchurDistributedOperator::apply(
    const real_t* d_input, real_t* d_output) const
{
    auto& mgr = MultiGpuManager::instance();
    const double one = 1.0, zero = 0.0, neg_one = -1.0;
    const int threads = 256;

    // -----------------------------------------------------------
    //  Step 0: σ = M11 · x   (GPU 0)
    // -----------------------------------------------------------
    {
        auto& q = mgr.compute_stream(0);
        oneapi::mkl::blas::column_major::gemv(q, oneapi::mkl::transpose::nontrans,
            ov_, ov_, one, d_M11_, ov_, d_input, 1, zero, d_output, 1).wait();
    }

    // -----------------------------------------------------------
    //  Broadcast x to all GPUs
    // -----------------------------------------------------------
    // TODO::This sycl version does not communicate data directly between GPUs 
    {
        auto& q0 = mgr.compute_stream(0);
        const size_t bytes = (size_t)ov_ * sizeof(real_t);
        std::vector<real_t> x_host(ov_);
        q0.memcpy(x_host.data(), d_input, bytes).wait();

        for (int d = 0; d < num_gpus_; d++) {
            auto& q = mgr.compute_stream(d);
            q.memcpy(ws_[d].d_x, x_host.data(), bytes).wait();
       }
    }

    // -----------------------------------------------------------
    //  Steps 1-2: phi, psi, alpha on each GPU (local P slices)
    // -----------------------------------------------------------
    for (int d = 0; d < num_gpus_; d++) {
        auto& q = mgr.compute_stream(d);
        int nl = naux_local_[d];
        auto& w = ws_[d];

        // phi^P[C,I] = Σ_F B_ab^P[C,F] × x[F,I]  (naux_local batches)
        oneapi::mkl::blas::column_major::gemm_batch(q,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            nvir_, nocc_, nvir_,
            one,
            d_B_ab_local_[d], nvir_, (int64_t)vv_,
            w.d_x, nvir_, 0LL,
            zero,
            w.d_phi, nvir_, (int64_t)nvir_ * nocc_,
            nl
        ).wait();

        // psi^P[C,I] = Σ_L x[C,L] × B_ij^P[L,I]^T  (naux_local batches)
        oneapi::mkl::blas::column_major::gemm_batch(q,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
            nvir_, nocc_, nocc_,
            one,
            w.d_x, nvir_, 0LL,
            d_B_ij_local_[d], nocc_, (int64_t)oo_,
            zero,
            w.d_psi, nvir_, (int64_t)nvir_ * nocc_,
            nl
        ).wait();

        // alpha = phi - psi  [ov × naux_local]
        {
            size_t total = (size_t)ov_ * nl;
        
            real_t* phi = w.d_phi;
            real_t* psi = w.d_psi;
            real_t* alpha = w.d_alpha;

            q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
                size_t i = idx[0];
                alpha[i] = phi[i] - psi[i];
            }).wait();
        }
    }

    // -----------------------------------------------------------
    //  J loop
    // -----------------------------------------------------------
    const int lda_phi = nvir_ * nocc_;

    for (int J = 0; J < nocc_; J++) {

        // ---- Phase 1: partial DGEMMs on all GPUs ----
        for (int d = 0; d < num_gpus_; d++) {
            auto& q = mgr.compute_stream(d);
            int nl = naux_local_[d];
            auto& w = ws_[d];

            // b_J on this GPU: row J of B_ia_local, stride = ov_
            const real_t* b_J = &d_B_ia_local_[d][J * nvir_];

            // eri_vvov = B_ab_local × b_J^T  [vv × nvir]  (partial over P)
            oneapi::mkl::blas::column_major::gemm(q,
                oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
                vv_, nvir_, nl,
                one, d_B_ab_local_[d], vv_,
                b_J, ov_,
                zero, w.d_eri_vvov, vv_
            ).wait();

            // beta_J = phi_J - psi_J  [nvir × naux_local]
            {
                size_t total = (size_t)nvir_ * nl;

                const real_t* phi = w.d_phi;
                const real_t* psi = w.d_psi;
                real_t* beta = w.d_beta;
                int nv = nvir_;

                q.parallel_for(sycl::range<1>(total), [=](sycl::id<1> idx) {
                    size_t i = idx[0];
                    size_t a = i % nv;
                    size_t p = i / nv;
                    size_t src = (size_t)J * nv + a + p * lda_phi;
                    beta[i] = phi[src] - psi[src];
                }).wait();
            }

            // R = alpha × b_J^T  [ov × nvir]  (partial)
            oneapi::mkl::blas::column_major::gemm(q,
                oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
                ov_, nvir_, nl,
                one, w.d_alpha, ov_,
                b_J, ov_,
                zero, w.d_R_all, ov_
            ).wait();

            // R += B_ia_local × beta_J^T  [ov × nvir]  (partial)
            oneapi::mkl::blas::column_major::gemm(q,
                oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
                ov_, nvir_, nl,
                one, d_B_ia_local_[d], ov_,
                w.d_beta, nvir_,
                one, w.d_R_all, ov_
            ).wait();
        }

        // ---- AllReduce eri_vvov and R_all ----
        mgr.sync_all();
        nccl::group_start();
        for (int d = 0; d < num_gpus_; d++) {
            nccl::all_reduce(ws_[d].d_eri_vvov, ws_[d].d_eri_vvov,
                             (size_t)vv_ * nvir_, ncclSum, d, mgr.comm_stream(d));
            nccl::all_reduce(ws_[d].d_R_all, ws_[d].d_R_all,
                             (size_t)ov_ * nvir_, ncclSum, d, mgr.comm_stream(d));
        }
        nccl::group_end();
        mgr.sync_all();

        // ---- Weight + Group A on GPU 0 ----
        {
            auto& q = mgr.compute_stream(0);
            double omega_J = omega_ + eps_occ_[J];
            int total = ov_ * nvir_;
            int blk = (total + threads - 1) / threads;

            {
                gpu::require_fp64(q);

                q.submit([&](sycl::handler &cgh) {
                    const double *ws__d_R_all_ct0 = ws_[0].d_R_all;
                    auto d_W_all__ct1 = d_W_all_;
                    const double *d_eps_occ_dev__ct2 = d_eps_occ_dev_;
                    const double *d_eps_vir_dev__ct3 = d_eps_vir_dev_;
                    auto nocc__ct5 = nocc_;
                    auto nvir__ct6 = nvir_;

                    cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        dist_adc2_weight_all_kernel(item, 
                            ws__d_R_all_ct0, d_W_all__ct1,
                            d_eps_occ_dev__ct2, d_eps_vir_dev__ct3, omega_J,
                            nocc__ct5, nvir__ct6);
                    });
                });
            }

            blk = (ov_ + threads - 1) / threads;
            {
                gpu::require_fp64(q);

                q.submit([&](sycl::handler &cgh) {
                    const double *ws__d_eri_vvov_ct0 = ws_[0].d_eri_vvov;
                    const double *d_W_all__ct1 = d_W_all_;
                    auto nocc__ct3 = nocc_;
                    auto nvir__ct4 = nvir_;

                    cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        dist_adc2_group_A_all_kernel(item, ws__d_eri_vvov_ct0,
                                                     d_W_all__ct1, d_output,
                                                     nocc__ct3, nvir__ct4);
                        });
                });
            }
        }

        // ---- Phase 2: OOOV partial DGEMMs on all GPUs ----
        for (int d = 0; d < num_gpus_; d++) {
            auto& q = mgr.compute_stream(d);
            int nl = naux_local_[d];
            auto& w = ws_[d];

            const real_t* b_J = &d_B_ia_local_[d][J * nvir_];
            const real_t* b_ij_J = &d_B_ij_local_[d][J * nocc_];

            // ooov1[K, I*nvir+D] = b_ij_J × B_ia^T  [nocc × ov]  (partial)
	    oneapi::mkl::blas::column_major::gemm(
		q, oneapi::mkl::transpose::nontrans,
                oneapi::mkl::transpose::trans, nocc_, ov_, nl, one, b_ij_J, oo_,
                d_B_ia_local_[d], ov_, zero, w.d_ooov1, nocc_);

            // ooov2[I*nocc+K, D] = B_ij × b_J^T  [oo × nvir]  (partial)
            oneapi::mkl::blas::column_major::gemm(
                q, oneapi::mkl::transpose::nontrans,
                oneapi::mkl::transpose::trans, oo_, nvir_, nl, one,
                d_B_ij_local_[d], oo_, b_J, ov_, zero, w.d_ooov2, oo_);
        }

        // ---- AllReduce ooov1 and ooov2 ----
        mgr.sync_all();
        nccl::group_start();
        for (int d = 0; d < num_gpus_; d++) {
            nccl::all_reduce(ws_[d].d_ooov1, ws_[d].d_ooov1,
                             (size_t)nocc_ * ov_, ncclSum, d, mgr.comm_stream(d));
            nccl::all_reduce(ws_[d].d_ooov2, ws_[d].d_ooov2,
                             (size_t)oo_ * nvir_, ncclSum, d, mgr.comm_stream(d));
        }
        nccl::group_end();
        mgr.sync_all();

        // ---- Group B on GPU 0 ----
        {
            auto& q0 = mgr.compute_stream(0);
            int blk = (ov_ + threads - 1) / threads;
            {
                gpu::require_fp64(q);

                q.submit([&](sycl::handler &cgh) {
                    const double *ws__d_ooov1_ct0 = ws_[0].d_ooov1;
                    const double *ws__d_ooov2_ct1 = ws_[0].d_ooov2;
                    const double *d_W_all__ct2 = d_W_all_;
                    auto nocc__ct4 = nocc_;
                    auto nvir__ct5 = nvir_;

                    cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        dist_adc2_group_B_all_kernel(item,
                            ws__d_ooov1_ct0, ws__d_ooov2_ct1, d_W_all__ct2,
                            d_output, nocc__ct4, nvir__ct5);
                    });
                });
            }
        }

    } // J loop
}


// ============================================================
//  build_M11_distributed — distributed OVOV/OOVV + GPU 0 kernels
// ============================================================

void RIADC2SchurDistributedOperator::build_M11_distributed(
    real_t* d_M11_out,
    int num_gpus,
    const std::vector<real_t*>& d_B_ia_local,
    const std::vector<real_t*>& d_B_ab_local,
    const std::vector<real_t*>& d_B_ij_local,
    const std::vector<int>& naux_local,
    const real_t* d_orbital_energies,
    int nocc, int nvir)
{
    auto& mgr = MultiGpuManager::instance();
    auto& q0 = mgr.compute_stream(0);
    const int ov = nocc * nvir;
    const int vv = nvir * nvir;
    const int oo = nocc * nocc;
    const int dd = nocc * nocc * nvir * nvir;
    const size_t matrix_size = (size_t)ov * ov;
    const double one = 1.0, zero = 0.0;
    const int threads = 256;

    // --- Per-GPU workspace for partial OVOV and OOVV ---
    std::vector<real_t*> d_ovov(num_gpus, nullptr);
    std::vector<real_t*> d_oovv(num_gpus, nullptr);

    for (int d = 0; d < num_gpus; d++) {
        d_ovov[d] =
            (double *)sycl::malloc_device(matrix_size * sizeof(real_t), q0);
        d_oovv[d] = (double *)sycl::malloc_device(
            (size_t)oo * vv * sizeof(real_t), q0);
    }

    // --- Step 1-2: Partial DGEMM on each GPU ---
    for (int d = 0; d < num_gpus; d++) {
        auto& q = mgr.compute_stream(d);
        int nl = naux_local[d];

        // OVOV_partial = B_ia_local × B_ia_local^T  [ov × ov], K=naux_local
        oneapi::mkl::blas::column_major::gemm(
            q, oneapi::mkl::transpose::nontrans,
            oneapi::mkl::transpose::trans, ov, ov, nl, one, d_B_ia_local[d], ov,
            d_B_ia_local[d], ov, zero, d_ovov[d], ov);

        // OOVV_partial = B_ij_local × B_ab_local^T  [oo × vv], K=naux_local
        oneapi::mkl::blas::column_major::gemm(
            q, oneapi::mkl::transpose::nontrans,
            oneapi::mkl::transpose::trans, oo, vv, nl, one, d_B_ij_local[d], oo,
            d_B_ab_local[d], vv, zero, d_oovv[d], oo);
    }

    // --- AllReduce OVOV and OOVV ---
    mgr.sync_all();
    nccl::group_start();
    for (int d = 0; d < num_gpus; d++) {
        nccl::all_reduce(d_ovov[d], d_ovov[d], matrix_size,
                         ncclSum, d, mgr.comm_stream(d));
        nccl::all_reduce(d_oovv[d], d_oovv[d], (size_t)oo * vv,
                         ncclSum, d, mgr.comm_stream(d));
    }
    nccl::group_end();
    mgr.sync_all();

    // --- Steps 3-9: kernel work on GPU 0 (identical to single-GPU) ---
    {
        auto& q0 = mgr.compute_stream(0);

        // Step 3: CIS matrix
        {
            int blocks = ((int)matrix_size + threads - 1) / threads;
            {
                gpu::require_fp64(q0);

                q0.submit([&](sycl::handler &cgh) {
                    const double *d_ovov_ct0 = d_ovov[0];
                    const double *d_oovv_ct1 = d_oovv[0];

                    cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                        [=](sycl::nd_item<1> item) {
                            ri_adc2_build_cis_kernel(item, d_ovov_ct0, d_oovv_ct1,
                                                     d_orbital_energies,
                                                     d_M11_out, nocc, nvir);
                        });
                });
            }
        }

        // Free OOVV (no longer needed); free non-GPU-0 OVOV
        for (int d = 1; d < num_gpus; d++) {
            auto& q = mgr.compute_stream(d);
            sycl::free(d_oovv[d], q);
            sycl::free(d_ovov[d], q);
        }
        { // GPU 0
            sycl::free(d_oovv[0], q0);
        }

        // Step 4: Convert OVOV [ov×ov] → 4D layout
        real_t* d_ovov_4d = tracked_syclMalloc<real_t>(matrix_size, q0);
        {
            int blocks = ((int)matrix_size + threads - 1) / threads;
            {
                gpu::require_fp64(q0);

                q.submit([&](sycl::handler &cgh) {
                    const double *d_ovov_ct0 = d_ovov[0];

                    cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                        [=](sycl::nd_item<1> item) {
                            ri_adc2_ovov_to_4d_kernel(item, d_ovov_ct0, d_ovov_4d,
                                                      nocc, nvir);
                        });
                });
            }
        }

        // Step 5: Build T2 (reuse AllReduced OVOV — no second DGEMM needed)
        real_t* d_t2 = tracked_syclMalloc<real_t>((size_t)dd, q0);
        {
            int blocks = (dd + threads - 1) / threads;
            {
                gpu::require_fp64(q0);

                q.submit([&](sycl::handler &cgh) {
                    const double *d_ovov_ct0 = d_ovov[0];

                    cgh.parallel_for(sycl::nd_range<1>(blk * threads, threads),
                        [=](sycl::nd_item<1> item) {
                            ri_adc2_build_t2_kernel(item, d_ovov_ct0,
                                                    d_orbital_energies, d_t2,
                                                    nocc, nvir);
                        });
                });
            }
        }
        sycl::free(d_ovov[0], q0); // OVOV no longer needed

        // Step 6: ISR correction
        real_t* d_ISR_corr = tracked_syclMalloc<real_t>(matrix_size, q0);
        {
            int blocks = ((int)matrix_size + threads - 1) / threads;
            q0.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                [=](sycl::nd_item<1> item) {
                    ri_m11_ISR_kernel(item, d_t2, d_ovov_4d, d_ISR_corr, nocc, nvir);
                });
            q0.wait_and_throw();
        }
        oneapi::mkl::blas::column_major::axpy(q0, (int)matrix_size,
                                              one, d_ISR_corr, 1, d_M11_out, 1);
        tracked_syclFree(d_ISR_corr);

        // Step 7: Σ_oo
        real_t* d_sigma_oo = tracked_syclMalloc<real_t>((size_t)oo, q0);
        {
            int blocks = (oo + threads - 1) / threads;
            q0.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                [=](sycl::nd_item<1> item) {
                    ri_m11_sigma_oo_kernel(item, d_t2, d_ovov_4d, d_sigma_oo, nocc,
                                           nvir);
                });
            q0.wait_and_throw();
        }

        // Step 8: Σ_vv
        real_t* d_sigma_vv = tracked_syclMalloc<real_t>((size_t)vv, q0);
        {
            int blocks = (vv + threads - 1) / threads;
            q0.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                [=](sycl::nd_item<1> item) {
                    ri_m11_sigma_vv_kernel(item, d_t2, d_ovov_4d, d_sigma_vv, nocc,
                                           nvir);
                });
            q0.wait_and_throw();
        }

        // Step 9: Add Σ corrections
        {
            int blocks = ((int)matrix_size + threads - 1) / threads;
            {
                gpu::require_fp64(q0);

                q0.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        ri_adc2_add_self_energy_kernel(ite, d_sigma_oo, d_sigma_vv,
                                                       d_M11_out, nocc, nvir);
                    });
            }
        }

        tracked_syclFree(d_sigma_oo);
        tracked_syclFree(d_sigma_vv);
        tracked_syclFree(d_t2);
        tracked_syclFree(d_ovov_4d);
    }

    std::cout << "[RI-ADC(2)] M11 built from distributed RI ("
              << num_gpus << " GPUs)" << std::endl;
}

} // namespace gansu

#endif // GANSU_MULTI_GPU
