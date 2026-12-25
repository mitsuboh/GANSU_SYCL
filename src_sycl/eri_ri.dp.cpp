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

#include <sycl/sycl.hpp>
#include <algorithm>

#include <cstdlib>  // std::getenv
#include <string>   // std::string
#include <fstream>
#include <iomanip>

//#include <omp.h>

#include "rhf.hpp"
#include "device_host_memory.hpp"
#include "int3c2e.hpp"
#include "laplace_quadrature.hpp"
#include "ri_adc2_schur_operator.hpp"
#include "sos_laplace_adc2_operator.hpp"
#include "adc2_operator.hpp"
#include "davidson_solver.hpp"
#include "oscillator_strength.hpp"
#include "profiler.hpp"
#include <oneapi/mkl.hpp>
#include <oneapi/mkl/lapack.hpp>


#include <cmath>
#include "eri_stored.hpp"

namespace gansu{

// Forward declarations of stored-path helpers defined in eri_stored.cu.
// These are used as CPU fallbacks by the RI-based post-HF methods.
double mp2_from_full_moeri(
    const double* d_eri_mo, const double* d_C, const double* d_eps,
    int nao, int occ, int frozen = 0);


// // #threads = M * Mvir * Maux

void nu2a_(sycl::nd_item<1> item, int norbs, int nocc, int nvir, int naux, double* d_C, double* d_B_p_mu_nu, double* d_B_p_mu_a)
{
    long long seq = item.get_global_id(0);
    if (seq >= (long long)norbs * nvir * naux) {
        return;
    }

    const int p = seq / (norbs * nvir);
    seq %= (norbs * nvir);

    const int a = seq % nvir;
    const int mu = seq / nvir;

    double tmp = 0.0;
    for (int nu = 0; nu < norbs; ++nu) {
        tmp += d_C[norbs * nu + (a + nocc)] * d_B_p_mu_nu[p*(norbs*norbs) + mu*norbs + nu];
    }
    d_B_p_mu_a[p*(norbs*nvir) + mu*nvir + a] = tmp;
}


// #threads = Mocc * Mvir * Maux

void mu2i_(sycl::nd_item<1> item, int norbs, int nocc, int nvir, int naux, double* d_C, double* d_B_p_mu_a, double* d_B_p_i_a)
{
    long long seq = item.get_global_id(0);
    if (seq >= (long long)nocc * nvir * naux) {
        return;
    }

    const int p = seq / (nocc * nvir);
    seq %= (nocc * nvir);

    const int a = seq % nvir;
    const int i = seq / nvir;

    double tmp = 0.0;
    for (int mu = 0; mu < norbs; ++mu) {
        tmp += d_C[norbs * mu + i] * d_B_p_mu_a[p*(norbs*nvir) + mu*nvir + a];
    }
    d_B_p_i_a[p*(nocc*nvir) + i*nvir + a] = tmp;
}

// void nu2a_dgemm(short norbs, short nocc, short nvir, short naux, double *d_C,
//                 double *d_B_p_mu_nu, double *d_B_p_mu_a,
//                 dpct::blas::descriptor_ptr &handle) {

// 転置カーネル（CUDA の cublasDgeam(CUBLAS_OP_T) 相当）
inline sycl::event transpose_matrix(sycl::queue& workq,
                             double* d_out, const double* d_in,
                             int rows_in, int cols_in,
                             int lda_in, int lda_out,
                             const std::vector<sycl::event>& deps = {})
{
    return workq.submit([&](sycl::handler& h) {
        if (!deps.empty()) h.depends_on(deps);
        h.parallel_for(
            sycl::range<2>(static_cast<size_t>(rows_in),
                           static_cast<size_t>(cols_in)),
            [=](sycl::id<2> idx) {
                int i = static_cast<int>(idx[0]); // row
                int j = static_cast<int>(idx[1]); // col
                d_out[j + i * lda_out] = d_in[i + j * lda_in];
            }
        );
    });
}


sycl::event nu2a_dgemm(sycl::queue& workq,
                int norbs, int nocc, int nvir, int naux,
                double* d_C, double* d_B_p_mu_nu, double* d_B_p_mu_a)
{
    const double alpha = 1.0;
    const double beta  = 0.0;

    sycl::event ev0 = workq.memset(d_B_p_mu_a, 0, naux * (size_t)norbs * nvir * sizeof(double));

    return oneapi::mkl::blas::column_major::gemm(
        workq,
        oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::nontrans,
        nvir, naux * norbs, norbs,
        alpha,
        d_C + nocc, norbs,
        d_B_p_mu_nu, norbs,
        beta,
        d_B_p_mu_a, nvir,
        {ev0}
    );
}

sycl::event mu2i_dgemm(sycl::queue& workq,
                int norbs, int nocc, int nvir, int naux,
                double* d_C, double* d_B_p_mu_a, double* d_B_p_i_a)
{
    const double alpha = 1.0;
    const double beta  = 0.0;

    // cudaMemset(d_B_p_i_a, 0, norbs * nvir * naux)
    sycl::event e0 = workq.memset(d_B_p_i_a, 0, norbs * (size_t)nvir * naux * sizeof(double));

    // --- 1回目の転置: CUDA の geam #1 と同じ ---
    int row = naux * norbs;
    int col = nvir;
    // A: (col × row), lda = col
    // C: (row × col), ldc = row
    auto e1 = transpose_matrix(workq,
                         d_B_p_i_a, d_B_p_mu_a,
                         col, row,
                         col, row, {e0});

    // cudaMemset(d_B_p_mu_a, 0, norbs * norbs * naux)
    auto e2 = workq.submit([&](sycl::handler& h) {
        h.depends_on(e1);
        h.memset(d_B_p_mu_a, 0, naux * (size_t)nocc * norbs * sizeof(double));
    });
    // GEMM: CUDA の cublasDgemm と 1:1
    auto e3 = oneapi::mkl::blas::column_major::gemm(
        workq,
        oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::nontrans,
        nocc, naux * nvir, norbs,
        alpha,
        d_C, norbs,
        d_B_p_i_a, norbs,
        beta,
        d_B_p_mu_a, nocc, {e2}
    );
    // --- 2回目の転置: CUDA の geam #2 と同じ ---
    
    int row2 = naux * nocc;
    int col2 = nvir;
    // A: (row × col), lda = row
    // C: (col × row), ldc = col
    auto e4 = transpose_matrix(workq,
                     d_B_p_i_a, d_B_p_mu_a,
                     row2, col2,
                     row2, col2,{e3});
    
    return e4;
}

/*
void nu2a_dgemm(sycl::queue& workq, int norbs, int nocc, int nvir, int naux, double* d_C, double* d_B_p_mu_nu, double* d_B_p_mu_a) {
//    sycl::queue& workq = gpu::GPUHandle::syclqueue();

    // if(col_A != row_B) throw exception("行数と列数が不一致\n");

    const double alpha = 1.0;
    const double beta = 0.0;

//    workq.memset(d_B_p_mu_a, 0, norbs * norbs * naux * sizeof(double)).wait();
    workq.memset(d_B_p_mu_a, 0, norbs * (size_t)nvir * naux * sizeof(double)).wait();

    oneapi::mkl::blas::column_major::gemm(
        workq,
        oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
        nvir, naux * norbs, norbs,
        alpha,
        d_C + nocc, norbs,
        d_B_p_mu_nu, norbs,
        beta,
        d_B_p_mu_a, nvir  
    ).wait();

    // cublasDestroy(handle);
}

void mu2i_dgemm(sycl::queue& workq, int norbs, int nocc, int nvir, int naux, double* d_C, double* d_B_p_mu_a, double* d_B_p_i_a) {
    const double alpha = 1.0;
    const double beta  = 0.0;

    int row = naux * norbs;
    int col = nvir;

    // (pμ,a) → (p,a,μ)
    oneapi::mkl::blas::column_major::omatcopy(
        workq,
        oneapi::mkl::transpose::trans,
        row, col,
        alpha,
        d_B_p_mu_a, row,
        d_B_p_i_a, col
    ).wait();

    // GEMM
//    workq.memset(d_B_p_mu_a, 0, norbs * norbs * naux * sizeof(double)).wait();
    workq.memset(d_B_p_mu_a, 0, norbs * (size_t)nvir * naux * sizeof(double)).wait();

    oneapi::mkl::blas::column_major::gemm(
        workq,
        oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
        nocc, naux * nvir, norbs,
        alpha,
        d_C, norbs,
        d_B_p_i_a, norbs,
        beta,
        d_B_p_mu_a, nocc
    ).wait();

    // (p,i,a) → (p,μ,a)
    oneapi::mkl::blas::column_major::omatcopy(
        workq,
        oneapi::mkl::transpose::trans,
        col, naux * nocc,
        alpha,
        d_B_p_mu_a, col,
        d_B_p_i_a, naux * nocc
    ).wait();
}
*/
    
sycl::event transform_intermediate_matrix(sycl::queue& workq, int norbs, int nocc, int nvir, int naux, double *d_C, double *d_B, double *d_tmp) {
    sycl::event e1 = nu2a_dgemm(workq, norbs, nocc, nvir, naux, d_C, d_B, d_tmp);
    e1.wait();
    sycl::event e2 = mu2i_dgemm(workq, norbs, nocc, nvir, naux, d_C, d_tmp, d_B);
    return e2;
}





void nu2a_dgemm( int norbs, int nocc, int nvir, int naux, double* d_C, double* d_B_p_mu_nu, double* d_B_p_mu_a){

    sycl::queue& workq = gpu::GPUHandle::syclqueue();

    const double alpha = 1.0;
    const double beta  = 0.0;

    workq.memset( d_B_p_mu_a, 0,
        norbs * (size_t)nvir * naux * sizeof(double)
//        norbs * norbs * naux * sizeof(double) // bug?
    ).wait();

    // 仮想 MO ブロックの先頭
    double* d_C_vir = d_C + nocc * norbs;
//    double* d_C_vir = d_C + nocc // bug?

    oneapi::mkl::blas::column_major::gemm(
        workq,
        oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::nontrans,
        nvir, naux * norbs, norbs,
        alpha,
        d_C_vir, norbs,
        d_B_p_mu_nu, norbs,
        beta,
        d_B_p_mu_a, nvir
    ).wait();
}

void mu2i_dgemm(int norbs, int nocc, int nvir, int naux, double* d_C, double* d_B_p_mu_a, double* d_B_p_i_a){

    sycl::queue& workq = gpu::GPUHandle::syclqueue();

    const double alpha = 1.0;
    const double beta  = 0.0;

    double* d_B_mu_pa = sycl::malloc_device<double>(norbs * naux * (size_t)nvir, workq);
    workq.memset( d_B_mu_pa, 0, norbs * (size_t)nvir * naux * sizeof(double)).wait();

    oneapi::mkl::blas::column_major::omatcopy(
        workq,
        oneapi::mkl::transpose::trans,
        naux * norbs, nvir,
        alpha,
        d_B_p_mu_a, naux * norbs,
        d_B_mu_pa, norbs
    ).wait();

    double* d_C_occ = d_C;

    oneapi::mkl::blas::column_major::gemm(
        workq,
        oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
        nocc, naux * nvir, norbs,
        alpha,
        d_C_occ, norbs,
        d_B_mu_pa, norbs,
        beta,
        d_B_p_i_a, nocc
    ).wait();

    sycl::free(d_B_mu_pa, workq);
}





void transform_intermediate_matrix(int norbs, int nocc, int nvir, int naux, double* d_C, double* d_B, double* d_tmp){
    nu2a_dgemm(norbs, nocc, nvir, naux, d_C, d_B, d_tmp);
    mu2i_dgemm(norbs, nocc, nvir, naux, d_C, d_tmp, d_B);
}








inline size_t2 index1to2_upper_wo_trace(const uint64_t index, const int n){
    size_t r2 = (2.0 * n - 1.0 -
                 sycl::sqrt((2.0 * n - 1.0) * (2.0 * n - 1.0) - 8.0 * index)) /
                2.0;
    size_t r1 = (r2*r2 - (2.0*n - 3.0)*r2 + 2.0*index) / 2.0 + 1.0;

    return {r2,r1};
}



/*
inline uint64_t calc_i(uint64_t id, int s, int k) {   // s:nocc_stride, k: nocc_block
    return ((uint64_t)1.0 + sycl::sqrt(1.0 + 4.0 * (2.0 * id + s * (s - 1)))) /
           2.0;
}



inline uint64_t calc_exclusive_prefix_num_j(int i, int s){
    return (i*(i-1) - s*(s-1)) / 2.0;
}


inline uint64_t calc_j(uint64_t id, int i, int s){
    return id - calc_exclusive_prefix_num_j(i,s);
}
/**/

inline uint64_t calc_i(uint64_t id, int s, int k) {   // s:nocc_stride, k: nocc_block
    return ((uint64_t)1.0 + sycl::sqrt(1.0 + 4.0*(2.0*id + (size_t)s*(s-1)))) / 2.0;
}


inline uint64_t calc_exclusive_prefix_num_j(int i, int s){
    return ((size_t)i*(i-1) - (size_t)s*(s-1)) / 2.0;
}
 
inline uint64_t calc_j(uint64_t id, int i, int s){
    return id - calc_exclusive_prefix_num_j(i,s);
}



struct energy_kernel1 {};
struct energy_kernel2 {};
struct energy_kernel3 {};
struct energy_kernel4 {};


template <typename Term>
void ri_rmp2_kernel_body(
    sycl::nd_item<1> item,
    int nocc,
    int nocc_block,
    int nvir,
    int i,
    int naux,
    double* d_iajb,
    double* d_eps,
    double* d_energy,
    sycl::local_accessor<double, 1> sh_tmp
 );


// i>j, a>b

//void calc_RI_RMP2_energy_kernel1(int nocc, int nocc_block, int nvir, int nocc_stride, int naux, double* d_iajb, double* d_eps, double* energy,
//                                 double *sh_tmp){
template <>
void ri_rmp2_kernel_body<energy_kernel1>(sycl::nd_item<1> item, int nocc, int nocc_block, int nvir, int nocc_stride, int naux,
                                        double* d_iajb, double* d_eps, double* d_energy, sycl::local_accessor<double, 1> sh_tmp)
{
    size_t tid = item.get_global_linear_id();
    size_t lid = item.get_local_id(0);
    size_t total_threads = ((size_t)nocc_block * nocc_stride + nocc_block*(nocc_block-1)/2) * nvir*(nvir-1)/2;

//    if (tid >= total_threads) return; ==> shm_tmp[0] =0
    sh_tmp[lid] = 0.0;
    item.barrier(sycl::access::fence_space::local_space);

    double val = 0.0;

    if (tid  < total_threads){
        size_t id = tid;

        size_t2 ab = index1to2_upper_wo_trace(id % (nvir * (nvir-1) / 2), nvir);
        id /= (nvir * (nvir-1) / 2);

        const size_t i = calc_i(id, nocc_stride, nocc_block); // full-rangeの値が出てくる(0~kでなく、stride~stride+k)
        const size_t j = calc_j(id, i, nocc_stride);

        if(i < nocc){
            double iajb = d_iajb[(i-nocc_stride)*(size_t)nvir*nocc*nvir + (size_t)ab.x*nocc*nvir + j*nvir + ab.y];
            double ibja = d_iajb[(i-nocc_stride)*(size_t)nvir*nocc*nvir + (size_t)ab.y*nocc*nvir + j*nvir + ab.x];        
            val = 4.0 * ((iajb-ibja)*(iajb-ibja) + iajb*ibja) / (d_eps[i] + d_eps[j] - d_eps[ab.x+nocc] - d_eps[ab.y+nocc]);
        }
    }

    size_t group_size = item.get_local_range().size();

    sh_tmp[lid] = val;
    item.barrier(sycl::access::fence_space::local_space);

    if (lid == 0) {
        double block_sum = 0.0;
        for (size_t i = 0; i < group_size; ++i) {
            block_sum += sh_tmp[i];
        }
    // device-wide reduction
        gpu::atomic_add(d_energy, block_sum);
    }

}

// i>j, a

//void calc_RI_RMP2_energy_kernel2(int nocc, int nocc_block, int nvir, int nocc_stride, int naux, double* d_iajb, double* d_eps, double* energy,
//                                 double *sh_tmp){
template <>
void ri_rmp2_kernel_body<energy_kernel2>(sycl::nd_item<1> item, int nocc, int nocc_block, int nvir, int nocc_stride, int naux,
                                        double* d_iajb, double* d_eps, double* d_energy, sycl::local_accessor<double, 1> sh_tmp)
{
    size_t tid = item.get_global_linear_id();
    size_t lid = item.get_local_id(0);
    size_t total_threads = ((size_t)nocc_block * nocc_stride + nocc_block*(nocc_block-1)/2) * nvir;

//    if (tid >= total_threads) return;
    sh_tmp[0] = 0.0;
    item.barrier(sycl::access::fence_space::local_space);

    double val = 0.0;

    if (tid  < total_threads){
        size_t id = tid;

        const size_t a = id % nvir;
        id /= nvir;

        const size_t i = calc_i(id, nocc_stride, nocc_block); // full-rangeの値が出てくる(0~kでなく、stride~stride+k)
        const size_t j = calc_j(id, i, nocc_stride);

        if(i < nocc){
            double iaja = d_iajb[(i-nocc_stride)*(size_t)nvir*nocc*nvir + a*(size_t)nocc*nvir + j*nvir + a];     
            val = 2.0*iaja*iaja / (d_eps[i] + d_eps[j] - 2.0*d_eps[a+nocc]);
        }
    }

    size_t group_size = item.get_local_range().size();

    sh_tmp[lid] = val;
    item.barrier(sycl::access::fence_space::local_space);

    if (lid == 0) {
        double block_sum = 0.0;
        for (size_t i = 0; i < group_size; ++i) {
            block_sum += sh_tmp[i];
        }
    // device-wide reduction
        gpu::atomic_add(d_energy, block_sum);
    }

}


// i, a>b

//void calc_RI_RMP2_energy_kernel3(int nocc, int nocc_block, int nvir, int nocc_stride, int naux, double* d_iajb, double* d_eps, double* energy,
//                                 double *sh_tmp){
template <>
void ri_rmp2_kernel_body<energy_kernel3>(sycl::nd_item<1> item, int nocc, int nocc_block, int nvir, int nocc_stride, int naux,
                                        double* d_iajb, double* d_eps, double* d_energy, sycl::local_accessor<double, 1> sh_tmp)
{
    size_t tid = item.get_global_linear_id();
    size_t lid = item.get_local_id(0);
    size_t total_threads = (uint64_t)nocc_block * nvir * (nvir - 1.0) / 2;
//    if (tid >= total_threads) return;

    sh_tmp[0] = 0.0;
    item.barrier(sycl::access::fence_space::local_space);

    double val = 0.0;

    if (tid  < total_threads){
        size_t id = tid;

        size_t2 ab = index1to2_upper_wo_trace(id % (nvir * (nvir-1) / 2), nvir);
        const size_t a = ab.x, b = ab.y;

        const size_t i = id / (nvir * (nvir-1) / 2);  // このiは0~k-1

        if((i + nocc_stride) < nocc){
            double iaib = d_iajb[i*(size_t)nvir*nocc*nvir + a*(size_t)nocc*nvir + (i+nocc_stride)*nvir + b];     
            val = 2.0*iaib*iaib / (2.0*d_eps[i+nocc_stride] - d_eps[a+nocc] - d_eps[b+nocc]);
        }
    }

    size_t group_size = item.get_local_range().size();

    sh_tmp[lid] = val;
    item.barrier(sycl::access::fence_space::local_space);

    if (lid == 0) {
        double block_sum = 0.0;
        for (size_t i = 0; i < group_size; ++i) {
            block_sum += sh_tmp[i];
        }
    // device-wide reduction
        gpu::atomic_add(d_energy, block_sum);
    }

}

// i, a

//void calc_RI_RMP2_energy_kernel4(int nocc, int nocc_block, int nvir, int nocc_stride, int naux, double* d_iajb, double* d_eps, double* energy,
//                                 double *sh_tmp){
template <>
void ri_rmp2_kernel_body<energy_kernel4>(sycl::nd_item<1> item, int nocc, int nocc_block, int nvir, int nocc_stride, int naux,
                                        double* d_iajb, double* d_eps, double* d_energy, sycl::local_accessor<double, 1> sh_tmp)
{
    size_t tid = item.get_global_linear_id();
    size_t lid = item.get_local_id(0);
    size_t total_threads = (uint64_t)nocc_block * nvir;
//    if (tid >= total_threads) return;

    sh_tmp[0] = 0.0;
    item.barrier(sycl::access::fence_space::local_space);

    double val = 0.0;

    if (tid  < total_threads){
        size_t id = tid;
        const size_t a = id % nvir;
        const size_t i = id / nvir;  // このiは0~k-1

        if((i + nocc_stride) < nocc){
            double iaia = d_iajb[i*nvir*nocc*(size_t)nvir + a*(size_t)nocc*nvir + (i+nocc_stride)*nvir + a];     
            val = 0.5*iaia*iaia / (d_eps[i+nocc_stride] - d_eps[a+nocc]);
        }
    }

    size_t group_size = item.get_local_range().size();

    sh_tmp[lid] = val;
    item.barrier(sycl::access::fence_space::local_space);

    if (lid == 0) {
        double block_sum = 0.0;
        for (size_t i = 0; i < group_size; ++i) {
            block_sum += sh_tmp[i];
        }
    // device-wide reduction
        gpu::atomic_add(d_energy, block_sum);
    }
}


/*
int search_maximum_k(int mocc, int mvir) {
    size_t free_mem_bytes, total_mem_bytes;
*/
/*
    dpct::get_current_device().get_memory_info(free_mem_bytes, total_mem_bytes);

    return std::min(free_mem_bytes/(mocc * mvir * mvir * sizeof(double)), (size_t)mocc);    
}
*/
int search_maximum_k(sycl::queue& workq, int mocc, int mvir) {
    if (mocc <= 0 || mvir <= 0) return 0;

    size_t total_mem = workq.get_device().get_info<sycl::info::device::global_mem_size>();
    size_t usable_mem = total_mem * 7 / 10;

    const size_t bytes_per_k = static_cast<size_t>(mocc) * static_cast<size_t>(mvir)
                             * static_cast<size_t>(mvir) * sizeof(double);

    size_t max_k = std::min( usable_mem / bytes_per_k, static_cast<size_t>(mocc));

    return static_cast<int>(max_k);
}

/*
void search_k_and_syclmalloc_4cERI(sycl::queue& workq, int mocc, int mvir, int &k, double **d_iajb) {
    k = search_maximum_k(workq, mocc, mvir);

    while (true) {
        try {
//            *d_iajb = sycl::malloc_device<double>(k * mvir * mocc * mvir, workq);
            *d_iajb = tracked_syclMalloc<double>(k * mvir * mocc * mvir, workq);
            break; // 成功したらループ脱出
        } catch (sycl::exception const &exc) {
            std::cerr << "malloc_device failed for k=" << k << ": " << exc.what() << "\n";
            k = int(k * 0.9); // 減らして再試行
            if (k == 0) {
                std::cerr << "Allocation failed completely.\n";
                std::exit(1);
            }
        }
    }
}
*/
/*
void search_k_and_syclmalloc_4cERI( sycl::queue& workq, int mocc, int mvir, int &k, double **d_iajb) {
    k = std::max(1, (int)(search_maximum_k(workq, mocc, mvir) * 0.7));
    int iter = 0;
    const int max_iter = 50;

    while (k > 0 && iter++ < max_iter) {
        try {
            size_t nelems = (size_t)k * (size_t)mvir * (size_t)mocc * (size_t)mvir;
            *d_iajb = tracked_syclMalloc<double>(nelems, workq);
            break;
        } catch (sycl::exception const &exc) {
            std::cerr << "malloc failed for k=" << k << ": " << exc.what() << "\n";
            int new_k = (int)(k * 0.9);
            if (new_k == k) new_k--;  // 必ず減らす
            k = new_k;
        }
    }
    if (k <= 0) {
        throw std::runtime_error("Allocation failed completely.");
    }
}
*/

void search_k_and_syclmalloc_4cERI( sycl::queue& workq, int mocc, int mvir, int &k, double **d_iajb) {
    k = (int)(search_maximum_k(workq, mocc, mvir) * 0.9);

    try {
        size_t nelems = (size_t)k * (size_t)mvir * (size_t)mocc * (size_t)mvir;
        *d_iajb = tracked_syclMalloc<double>(nelems, workq);
    } catch (sycl::exception const &exc) {
        std::cerr << "Failed to allocate device memory for d_iajb matrix: "  << exc.what() << "\n";
    }

    printf("k = %d\n",k);
}


/*
void search_k_and_cudamalloc_4cERI(int mocc, int mvir, int &k, double **d_iajb,
                                   dpct::queue_ptr &stream) try {
    k = search_maximime_k(mocc, mvir);
    // k = (int)(k*mvir / 32) * 32;
    // k = 10;

    while (cudaMallocAsync((void **)d_iajb,
                           sizeof(double) * k * mvir * mocc * mvir,
                           stream) != 0) {
        k *= 0.9;
    }

    // printf("k = %d\n",k);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
*/

template <typename Term>
struct ri_rmp2;

template <typename Term>
sycl::event launch_ri_rmp2_kernel(sycl::queue &workq, size_t num_blocks, int num_threads, int nocc,
int nocc_block, int nvir, int i, int naux, double* d_iajb, double* d_eps, double* d_energy, sycl::event dep_ev)
{
    size_t global_size = num_blocks * num_threads;

    return workq.submit([&](sycl::handler &h){
        sycl::local_accessor<double, 1> sh_tmp(num_threads, h);
        h.depends_on(dep_ev); 
        h.parallel_for<ri_rmp2<Term>>(sycl::nd_range<1>(global_size, num_threads),
            [=](sycl::nd_item<1> item){
               ri_rmp2_kernel_body<Term>(item, nocc, nocc_block, nvir, i,
               naux, d_iajb, d_eps, d_energy, sh_tmp);
            });
    });
}


real_t ERI_RI_RHF::compute_mp2_energy() {
    PROFILE_FUNCTION();

    const int nocc = rhf_.get_num_electrons() / 2;
    const int nvir = rhf_.get_num_basis() - nocc;
    DeviceHostMatrix<real_t>& coefficient_matrix = rhf_.get_coefficient_matrix();
    DeviceHostMemory<real_t>& orbital_energies = rhf_.get_orbital_energies();

//    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    sycl::queue workq{sycl::property::queue::enable_profiling{}};

    real_t *d_C = coefficient_matrix.device_ptr();
    real_t *d_eps = orbital_energies.device_ptr();
    const int num_auxiliary_basis = num_auxiliary_basis_;

    // === CPU fallback: build full MO ERI from B and use stored MP2 ===
    if (!gpu::gpu_available()) {
        real_t* d_mo_eri = build_mo_eri(d_C, num_basis_);
        real_t E = mp2_from_full_moeri(d_mo_eri, d_C, d_eps, num_basis_, nocc);
        tracked_syclFree(d_mo_eri);
        return E;
    }

    // Copy B matrix to avoid in-place destruction of intermediate_matrix_B_
    const size_t B_size = (size_t)num_auxiliary_basis * num_basis_ * num_basis_;
    real_t* d_B_copy = tracked_syclMalloc<real_t>(B_size, workq);
    workq.memcpy(d_B_copy, intermediate_matrix_B_.device_ptr(), B_size * sizeof(real_t)).wait();
    real_t *d_intermediate_matrix_B = d_B_copy;
    // 中間バッファ
//    real_t* d_tmp = sycl::malloc_device<real_t>(num_auxiliary_basis * num_basis_ * num_basis_, workq);
//    real_t* d_tmp = sycl::malloc_device<real_t>(num_basis_ * nvir * num_auxiliary_basis, workq);
    real_t* d_tmp = tracked_syclMalloc<real_t>(num_basis_ * (size_t)nvir * num_auxiliary_basis, workq);

    // エネルギー用スカラー
    real_t* d_energy = tracked_syclMalloc<real_t>(1, workq);
    real_t zero = 0.0;
    workq.memcpy(d_energy, &zero, sizeof(real_t)).wait();

    double *d_iajb = nullptr;
    int nocc_block;

    // CUDA版 search_k_and_cudamalloc_4cERI に相当
    search_k_and_syclmalloc_4cERI(workq, nocc, nvir, nocc_block, &d_iajb);

    // intermediate matrix 変換
    auto e_trans = transform_intermediate_matrix(workq, num_basis_, nocc, nvir, num_auxiliary_basis, d_C, d_intermediate_matrix_B, d_tmp);
    e_trans.wait();
    tracked_syclFree(d_tmp);

//    const int num_threads = 1024;
    size_t max_wg = workq.get_device().get_info<sycl::info::device::max_work_group_size>();
    size_t num_threads  = std::min<size_t>(1024, max_wg);   
    size_t num_blocks_1 = 0;
    size_t num_blocks_2 = 0;
    size_t num_blocks_3 = ((size_t)(nocc_block * (size_t)nvir * (nvir - 1.0) / 2) + num_threads - 1) / num_threads;
    size_t num_blocks_4 = ((size_t)(nocc_block * (size_t)nvir) + num_threads - 1) / num_threads;
    sycl::event last_event;
    auto start_event = workq.submit([&](sycl::handler& h) {
        h.single_task([=]() {});
    });
    // niter: ブロックごとのループ回数
    int niter = (nocc + nocc_block - 1) / nocc_block;

    for(int i = 0; i < nocc; i += nocc_block) {
        int curr_block = std::min(nocc_block, nocc - i);

        // GEMM: d_iajb = B * C^T 相当
        auto gemm_ev = oneapi::mkl::blas::column_major::gemm(
            workq,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
            nocc * nvir, curr_block * nvir, num_auxiliary_basis,
            1.0,                      // alpha
            d_intermediate_matrix_B, nocc * nvir,
//d_intermediate_matrix_B + i * (nocc * nvir), nocc * nvir,
            &d_intermediate_matrix_B[i * nvir], nocc * nvir,
            0.0,                     // beta
            d_iajb, nocc * nvir
        );

    size_t num_blocks_1 =
        (((size_t)(nocc_block * i + (size_t)nocc_block * (nocc_block - 1) / 2)
          * (size_t)nvir * (nvir - 1) / 2)
         + num_threads - 1) / num_threads;

    size_t num_blocks_2 =
        (((size_t)(nocc_block * i + (size_t)nocc_block * (nocc_block - 1) / 2)
          * (size_t)nvir)
         + num_threads - 1) / num_threads;

        // RI-RMP2 カーネル呼び出し相当
        auto e1 = launch_ri_rmp2_kernel<energy_kernel1>(
            workq, num_blocks_1, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy, gemm_ev
        );

        auto e2 = launch_ri_rmp2_kernel<energy_kernel2>(
            workq, num_blocks_2, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy, gemm_ev
        );

        auto e3 = launch_ri_rmp2_kernel<energy_kernel3>(
            workq, num_blocks_3, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy, gemm_ev
        );

        auto e4 = launch_ri_rmp2_kernel<energy_kernel4>(
            workq, num_blocks_4, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy, gemm_ev
        );

        last_event = e4;
    }

    auto end_event = workq.submit([&](sycl::handler& h) {
        h.depends_on(last_event);
        h.single_task([=]() {});
    });

    end_event.wait();

    // ホストにコピーして取得
    real_t energy;
    workq.memcpy(&energy, d_energy, sizeof(real_t)).wait();
    tracked_syclFree(d_iajb);
    tracked_syclFree(d_B_copy);
    tracked_syclFree(d_energy);

    printf("RMP2_energy: %.10f\n", energy);
    printf("RMP2_total_energy: %.10f\n", rhf_.get_total_energy() + energy);
    printf("(nocc, nvir, naux) = (%d, %d, %d)\n", nocc, nvir, num_auxiliary_basis);

    auto start = start_event.get_profiling_info< sycl::info::event_profiling::command_start>();
    auto end = end_event.get_profiling_info< sycl::info::event_profiling::command_end>();
    double time_sec = (end - start) * 1e-9;
    std::cout << "Execution time: " << std::setprecision(15) << time_sec << " [s]" << std::endl;
    return energy;
}

// ============================================================
//  Laplace-transformed MP2 from B_ia^P
//  E_os via Laplace: ||C(t)^T C(t)||_F^2 per quadrature point
//  E_ss via Laplace: sum_{ij} ||C_i(t)^T C_j(t)||_F^2 per point
// ============================================================

// GPU kernel: scale B_ia^P → C_ia^P(t) = B_ia^P * exp(-t * (eps[nocc+a] - eps[i]) / 2)
void laplace_scale_B_kernel(const sycl::nd_item<1>& item,
    const real_t* __restrict__ d_B,
    real_t* __restrict__ d_C,
    const real_t* __restrict__ d_eps,
    int nocc, int nvir, int naux, double t_half)
{
    size_t idx = item.get_global_linear_id();
    size_t ov = (size_t)nocc * nvir;
    if (idx >= ov * naux) return;

    size_t P = idx / ov;
    size_t ia = idx % ov;
    int i = (int)(ia / nvir);
    int a = (int)(ia % nvir);

    double scale = exp(-t_half * (d_eps[nocc + a] - d_eps[i]));
    d_C[idx] = d_B[idx] * scale;
}

// Compute LT-MP2 spin components: E_os and E_ss
// d_B: B_ia^P in column-major [nocc*nvir, naux] (after MO transform)
// Returns {E_os, E_ss}
static std::pair<real_t, real_t> compute_lt_mp2_spin_components(sycl::queue& workq,
    real_t* d_B, int naux, int nocc, int nvir, const real_t* d_eps,
    int n_laplace_points)
{
    const size_t ov = static_cast<size_t>(nocc) * nvir;
    const size_t nx = static_cast<size_t>(naux) * naux;
    const size_t total = ov * naux;

    // Determine denominator range for quadrature
    std::vector<double> h_eps(nocc + nvir);
    workq.memcpy(h_eps.data(), d_eps, (nocc + nvir) * sizeof(double)).wait();

    double eps_min = h_eps[nocc] - h_eps[nocc - 1]; // HOMO-LUMO gap
    double eps_max = h_eps[nocc + nvir - 1] - h_eps[0]; // max denominator
    if (eps_min < 1e-6) eps_min = 1e-6; // safety

    auto quad = generate_laplace_quadrature(eps_min, eps_max, n_laplace_points);

    std::cout << "  LT-MP2: " << quad.num_points << " quadrature points, "
              << "eps_range=[" << std::scientific << std::setprecision(3)
              << eps_min << ", " << eps_max << "]" << std::defaultfloat << std::endl;

    // Allocate scaled B matrix C(t)
    real_t* d_C = tracked_syclMalloc<real_t>(total, workq);

    // Allocate X = C^T C for OS term [naux × naux]
    real_t* d_X = tracked_syclMalloc<real_t>(nx, workq);

    // Allocate N^{ij} and its transpose for exchange [naux × naux]
    real_t* d_Nij = tracked_syclMalloc<real_t>(nx, workq);
    real_t* d_Nij_T = tracked_syclMalloc<real_t>(nx, workq);

//    cublasHandle_t handle;
//    cublasCreate(&handle);
    // Shared memory for DOT results
    real_t *d_X_norm_sq = sycl::malloc_shared<real_t>(1, workq);
    real_t *d_trN2 = sycl::malloc_shared<real_t>(1, workq);

    const double alpha = 1.0, beta = 0.0;

    double E_os_total = 0.0, E_ss_total = 0.0;
    constexpr size_t threads = 256;
    const size_t blocks = (total + threads - 1) / threads;

    for (int k = 0; k < quad.num_points; k++) {
        double t = quad.points[k];
        double w = quad.weights[k];
        double t_half = t / 2.0;

        // Scale B → C(t): C_ia^P = B_ia^P * exp(-t/2 * (eps_a - eps_i))
        {
//            laplace_scale_B_kernel<<<blocks, threads>>>(d_B, d_C, d_eps, nocc, nvir, naux, t_half);
            workq.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(blocks * threads), sycl::range<1>(threads)),
                    [=](sycl::nd_item<1> item) {
                        laplace_scale_B_kernel(item, d_B, d_C, d_eps, nocc, nvir, naux, t_half); });
            });
            workq.wait();
        }

        // === Opposite-spin (Coulomb): X = C^T C, E_os = ||X||_F^2 ===
        // C is col-major [ov, naux], so X = C^T C is [naux, naux]
//        cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
//                    naux, naux, (int)ov,
//                    &alpha, d_C, (int)ov, d_C, (int)ov,
//                    &beta, d_X, naux);
         oneapi::mkl::blas::column_major::gemm(workq,
             oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
             naux, naux, (int64_t)ov,
             alpha, d_C, (int64_t)ov, d_C, (int64_t)ov,
             beta, d_X, (int64_t)naux);

        // ||X||_F^2 = dot(X, X)
//        double X_norm_sq = 0.0;
//        cublasDdot(handle, naux * naux, d_X, 1, d_X, 1, &X_norm_sq);
//        E_os_total -= w * X_norm_sq;
        *d_X_norm_sq = 0.0;

        oneapi::mkl::blas::column_major::dot(workq,
            (int64_t)(naux * naux), d_X, 1, d_X, 1, d_X_norm_sq);

        workq.wait();

        E_os_total -= w * (*d_X_norm_sq);

        // === Same-spin (exchange): Σ_{ij} ||C_i^T C_j||_F^2 ===
        // C_i is a [nvir, naux] submatrix: C[i*nvir:(i+1)*nvir, :]
        // N^{ij} = C_i^T C_j is [naux, naux]
        // E_ex = Σ_{ij} ||N^{ij}||_F^2
        double E_ex_t = 0.0;

        for (int i = 0; i < nocc; i++) {
            for (int j = 0; j < nocc; j++) {

                const real_t* d_Ci = d_C + (size_t)i * nvir;
                const real_t* d_Cj = d_C + (size_t)j * nvir;

                // Nij = Ci^T * Cj
                oneapi::mkl::blas::column_major::gemm(workq,
                    oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                    naux, naux, nvir,
                    alpha, d_Ci, (std::int64_t)ov, d_Cj, (std::int64_t)ov,
                    beta, d_Nij, (std::int64_t)naux);

                workq.wait();

                // ----------------------------------
                // Nij_T = Nij^T
                // Column-major transpose
                // ----------------------------------

                workq.parallel_for(sycl::range<1>(nx),
                    [=](sycl::id<1> idx) {
                        const size_t p = idx[0];
                        const size_t row = p % static_cast<size_t>(naux);
                        const size_t col = p / static_cast<size_t>(naux);

                        d_Nij_T[p] =d_Nij[col + row * static_cast<size_t>(naux)];
                    }
                );

                workq.wait();

                // ----------------------------------
                // Tr(Nij^2)
                // = dot(Nij, Nij^T)
                // ----------------------------------

                *d_trN2 = real_t(0);

                oneapi::mkl::blas::column_major::dot( workq,
                    static_cast<int64_t>(nx), d_Nij, 1, d_Nij_T, 1, d_trN2
                );

                workq.wait();

                E_ex_t += static_cast<double>(*d_trN2);
            }
        }

        // E_ss = E_os - E_exchange (for closed-shell RHF)
        // Standard MP2: E = 2*E_os - E_exchange, so E_ss = E_os - E_exchange
        double E_os_t = -(*d_X_norm_sq);
        double E_ex_t_neg = -E_ex_t;
        double E_ss_t = E_os_t - E_ex_t_neg; // = -X_norm_sq + E_ex_t

        E_ss_total += w * E_ss_t;
    }

    sycl::free(d_X_norm_sq, workq);
    sycl::free(d_trN2, workq);

//    cublasDestroy(handle);
    tracked_syclFree(d_C);
    tracked_syclFree(d_X);
    tracked_syclFree(d_Nij);
    tracked_syclFree(d_Nij_T);

    std::cout << "  LT-MP2: E_os = " << std::setprecision(12) << E_os_total
              << "  E_ss = " << E_ss_total
              << "  E_MP2 = " << (E_os_total + E_ss_total) << std::endl;

    return {E_os_total, E_ss_total};
}

// LT-SOS-MP2: E_os only via Laplace — no exchange loop, DGEMM only
static real_t compute_lt_sos_mp2_energy_from_B(sycl::queue& workq,
    real_t* d_B, int naux, int nocc, int nvir, const real_t* d_eps,
    int n_laplace_points)
{
//    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const size_t ov = (size_t)nocc * nvir;
    const size_t total = ov * naux;
    const size_t nx = static_cast<size_t>(naux) * naux;

    std::vector<real_t> h_eps(nocc + nvir);
    workq.memcpy(h_eps.data(), d_eps, (nocc + nvir) * sizeof(real_t)).wait();

    double eps_min = h_eps[nocc] - h_eps[nocc - 1];
    double eps_max = h_eps[nocc + nvir - 1] - h_eps[0];
    if (eps_min < 1e-6) eps_min = 1e-6;

    auto quad = generate_laplace_quadrature(eps_min, eps_max, n_laplace_points);

    std::cout << "  LT-SOS-MP2: " << quad.num_points << " quadrature points" << std::endl;

    real_t* d_C = tracked_syclMalloc<real_t>(total, workq);
    real_t* d_X = tracked_syclMalloc<real_t>(nx, workq);

//    cublasHandle_t handle;
//    cublasCreate(&handle);
    const real_t alpha = 1.0, beta = 0.0;

    double E_os = 0.0;
    constexpr size_t threads = 256;
    const size_t blocks = (int)((total + threads - 1) / threads);
    double *d_X_norm_sq = sycl::malloc_shared<real_t>(1, workq);

    for (int k = 0; k < quad.num_points; k++) {
        const double t_half = quad.points[k] / 2.0;
        const double w = quad.weights[k];

        // Scale B → C(t)
//        laplace_scale_B_kernel<<<blocks, threads>>>(d_B, d_C, d_eps, nocc, nvir, naux, t_half);
        workq.submit([&](sycl::handler& cgh) {
            cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(blocks * threads), sycl::range<1>(threads)),
                [=](sycl::nd_item<1> item) {
                    laplace_scale_B_kernel(item, d_B, d_C, d_eps, nocc, nvir, naux, t_half); });
        });

        // X = C^T C [naux × naux]
//        cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
//                    naux, naux, (int)ov,
//                    &alpha, d_C, (int)ov, d_C, (int)ov,
//                    &beta, d_X, naux);
        oneapi::mkl::blas::column_major::gemm(workq,
            oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
            naux, naux, (int64_t)ov,
            alpha, d_C, (int64_t)ov, d_C, (int64_t)ov,
            beta, d_X, (int64_t)naux);

        // E_os(t) = ||X||_F^2
//        double X_norm_sq = 0.0;
//        cublasDdot(handle, naux * naux, d_X, 1, d_X, 1, &X_norm_sq);
//        E_os -= w * X_norm_sq;
        *d_X_norm_sq = 0.0;

        oneapi::mkl::blas::column_major::dot(workq,
            (int64_t)(naux * naux), d_X, 1, d_X, 1, d_X_norm_sq);

        workq.wait();
        E_os -= w * (*d_X_norm_sq);
    }
    sycl::free(d_X_norm_sq, workq);

//    cublasDestroy(handle);
    tracked_syclFree(d_C);
    tracked_syclFree(d_X);

    real_t E_SOS = 1.3 * E_os;
    std::cout << "  LT-SOS-MP2: E_os = " << std::setprecision(12) << E_os
              << "  SOS-MP2 (1.3*E_os) = " << E_SOS << std::endl;
    return E_SOS;
}

// Helper: copy B, transform AO→MO, return B_ia^P on device (caller must free)
real_t* ERI_RI_RHF::build_B_ia() {
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const int nocc = rhf_.get_num_electrons() / 2;
    const int nvir = rhf_.get_num_basis() - nocc;
    real_t* d_C = rhf_.get_coefficient_matrix().device_ptr();
    const int naux = num_auxiliary_basis_;

    const size_t B_size = (size_t)naux * num_basis_ * num_basis_;
    real_t* d_B_copy = tracked_syclMalloc<real_t>(B_size, workq);
    workq.memcpy(d_B_copy, intermediate_matrix_B_.device_ptr(), B_size * sizeof(real_t)).wait();

    real_t* d_tmp = tracked_syclMalloc<real_t>(num_basis_ * (size_t)nvir * naux, workq);
    auto e_trans = transform_intermediate_matrix(workq, num_basis_, nocc, nvir, naux, d_C, d_B_copy, d_tmp);
    e_trans.wait();
    tracked_syclFree(d_tmp);

    return d_B_copy;  // now contains B_ia^P [nocc*nvir, naux] col-major
}

// Helper: build B_ab^P (VV block) on device. Caller must free.
// Layout: [nvir*nvir × naux] col-major: element B^P_{a,b} at P*vv + a*nvir + b
real_t* ERI_RI_RHF::build_B_ab() {
    const int nocc = rhf_.get_num_electrons() / 2;
    const int nvir = rhf_.get_num_basis() - nocc;
    real_t* d_C = rhf_.get_coefficient_matrix().device_ptr();
    const int naux = num_auxiliary_basis_;
    const int nbas = num_basis_;
    const size_t vv = (size_t)nvir * nvir;

    sycl::queue& workq = gpu::GPUHandle::syclqueue();

//    cublasHandle_t handle = gpu::GPUHandle::cublas();
    const double alpha = 1.0, beta = 0.0;

    // Copy AO-basis B
    const size_t B_ao_size = (size_t)naux * nbas * nbas;
    real_t* d_B_ao = nullptr;
    d_B_ao = tracked_syclMalloc<real_t>(B_ao_size, workq);
    workq.memcpy(d_B_ao, intermediate_matrix_B_.device_ptr(), B_ao_size * sizeof(real_t));

    // Step 1: ν→a (same as nu2a_dgemm)
    // B^P_{μ,a} = Σ_ν C_{ν,nocc+a} × B^P_{μ,ν}
    // Layout: [nvir × naux*nbas] col-major
    real_t* d_B_mu_a = nullptr;
    d_B_mu_a = tracked_syclMalloc<real_t>((size_t)nbas * nvir * naux, workq);
    workq.memset(d_B_mu_a, 0, (size_t)nbas * nvir * naux * sizeof(real_t)).wait();

    oneapi::mkl::blas::column_major::gemm(workq,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            nvir, naux * nbas, nbas,
            alpha, d_C + nocc, nbas,
            d_B_ao, nbas,
            beta, d_B_mu_a, nvir);
//    cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
//                nvir, naux * nbas, nbas,
//                &alpha, &d_C[nocc], nbas,
//                d_B_ao, nbas,
//                &beta, d_B_mu_a, nvir);
    tracked_syclFree(d_B_ao);

    // Step 2: Transpose [nvir × naux*nbas] → [naux*nbas × nvir]
    real_t* d_B_transposed = nullptr;
    d_B_transposed = tracked_syclMalloc<real_t>((size_t)nbas * nvir * naux, workq);
    {
        int row = naux * nbas, col = nvir;

        transpose_matrix(workq,
                d_B_transposed, d_B_mu_a,
                col, row,
                col, row
        ).wait();
    }

//        cublasDgeam(handle, CUBLAS_OP_T, CUBLAS_OP_N,
//                    row, col,
//                    &alpha, d_B_mu_a, col,
//                    &beta, nullptr, (row >= col) ? row : col,
//                    d_B_transposed, row);

    // Step 3: μ→b (virtual): B^P_{b,a} = Σ_μ C_{μ,nocc+b} × B^P_{μ,a}
    // DGEMM: [nvir × nbas] × [nbas × naux*nvir] → [nvir × naux*nvir]
    workq.memset(d_B_mu_a, 0, (size_t)nbas * nbas * naux * sizeof(real_t)).wait();

    oneapi::mkl::blas::column_major::gemm(workq,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            nvir, naux * nvir, nbas,
            alpha, d_C + nocc, nbas,
            d_B_transposed, nbas,
            beta, d_B_mu_a, nvir);
//    cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
//                nvir, naux * nvir, nbas,
//                &alpha, &d_C[nocc], nbas,
//                d_B_transposed, nbas,
//                &beta, d_B_mu_a, nvir);

    // Step 4: Transpose [nvir × naux*nvir] → [naux*nvir × nvir]
    // Then reinterpret as [vv × naux] col-major: B^P_{b,a} at P*vv + b*nvir + a
    // Wait — the DGEMM output is [nvir_b × naux*nvir_a] col-major.
    // Element: d_B_mu_a[b + (P + a*naux)*nvir] = B^P_{b,a}... actually:
    // batch = P + a*naux? Let me check: ldb=nbas for the input, output has ldc=nvir.
    // d_B_mu_a[b + batch*nvir] where batch = P*nvir/... hmm.
    // Actually the DGEMM n=naux*nvir means the result has columns indexed by
    // (batch) = 0..naux*nvir-1, but the mapping of batch→(P,a) depends on the input layout.
    //
    // Input B (d_B_transposed): element B[μ, P+a*naux] = B^P_{μ,a}  (from step 2 transpose)
    // Wait, need to re-derive. After step 2 transpose:
    // d_B_transposed[(P*nbas+μ) + a*(naux*nbas)] = B^P_{μ,a}
    // In DGEMM with ldb=nbas: B[μ, batch] = d_B_transposed[μ + batch*nbas]
    //   batch*nbas = P*nbas + a*naux*nbas → batch = P + a*naux
    //   So n = naux*nvir with batch = a*naux + P
    //
    // DGEMM output: d_B_mu_a[b + batch*nvir] = Σ_μ C_{μ,b}^vir × B^P_{μ,a}
    //   = B^P_{b,a} where batch = a*naux + P
    //   d_B_mu_a[b + (a*naux + P)*nvir] = B^P_{b,a}
    //
    // We want: result[P*vv + b*nvir + a]
    // Current: result[b + a*naux*nvir + P*nvir]
    // These differ. Need a final transpose/reshape.
    //
    // Alternative: transpose to get [naux*nvir × nvir] and reinterpret.

    {
        int row = naux * nvir, col = nvir;

        transpose_matrix( workq,
                d_B_transposed, d_B_mu_a,
                row, col,
                row, col
        ).wait();

//        cublasDgeam(handle, CUBLAS_OP_T, CUBLAS_OP_N,
//                    col, row,
//                    &alpha, d_B_mu_a, row,
//                    &beta, nullptr, (row >= col) ? row : col,
//                    d_B_transposed, col);
    }
    // After transpose: d_B_transposed[a + (P*nvir+b)*nvir]... hmm.
    // cublasDgeam(T, _, col=nvir, row=naux*nvir): output [col × row] = [nvir × naux*nvir]
    // input A^T: A is [nvir × naux*nvir] (the d_B_mu_a), so A^T is [naux*nvir × nvir].
    // The call transposes to [col × row] = [nvir × naux*nvir]:
    // d_B_transposed[a + (P*nvir+b)*nvir]?? No:
    // geam output C[i,j] = A^T[i,j] = A[j,i]
    // With m=col=nvir, n=row=naux*nvir:
    // C[i, j] = A[j, i], C is [nvir × naux*nvir] with ldc=nvir
    // C[a, P*nvir+b] = A[P*nvir+b, a] = d_B_mu_a[(P*nvir+b) + a*(naux*nvir)]
    //                = d_B_mu_a[P*nvir + b + a*naux*nvir]
    // But d_B_mu_a[idx] where idx = b + (a*naux+P)*nvir = b + a*naux*nvir + P*nvir ✓
    // So C[a, P*nvir+b] = B^P_{b,a}
    // And d_B_transposed[a + (P*nvir+b)*nvir] = B^P_{b,a}
    //
    // We want: d_result[P*vv + b*nvir + a] = B^P_{b,a}
    // Current: d_B_transposed[a + P*nvir*nvir + b*nvir] = d_B_transposed[P*vv + b*nvir + a] ✓ !!

    tracked_syclFree(d_B_mu_a);
    return d_B_transposed;  // B_ab^P [vv × naux] col-major: B^P_{a,b} at P*vv + a*nvir + b
}

// Helper: build B_ij^P (OO block) on device. Caller must free.
// Layout: [nocc*nocc × naux] col-major: element B^P_{i,j} at P*oo + i*nocc + j
real_t* ERI_RI_RHF::build_B_ij() {
    const int nocc = rhf_.get_num_electrons() / 2;
    const int nvir = rhf_.get_num_basis() - nocc;
    real_t* d_C = rhf_.get_coefficient_matrix().device_ptr();
    const int naux = num_auxiliary_basis_;
    const int nbas = num_basis_;
    const size_t oo = (size_t)nocc * nocc;

    sycl::queue& workq = gpu::GPUHandle::syclqueue();

//    cublasHandle_t handle = gpu::GPUHandle::cublas();
    const double alpha = 1.0, beta = 0.0;

    // Copy AO-basis B
    const size_t B_ao_size = (size_t)naux * nbas * nbas;
    real_t* d_B_ao = nullptr;
    d_B_ao = tracked_syclMalloc<real_t>(B_ao_size, workq);
    workq.memcpy(d_B_ao, intermediate_matrix_B_.device_ptr(), B_ao_size * sizeof(real_t)).wait();

    // Step 1: ν→j (occupied): B^P_{μ,j} = Σ_ν C_{ν,j} × B^P_{μ,ν}
    // Like nu2a but with C_occ (m=nocc, no offset)
    real_t* d_B_mu_j = nullptr;
    d_B_mu_j = tracked_syclMalloc<real_t>((size_t)nbas * nocc * naux, workq);
    workq.memset(d_B_mu_j, 0, (size_t)nbas * nocc * naux * sizeof(real_t)).wait();

    oneapi::mkl::blas::column_major::gemm(workq,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
                nocc, naux * nbas, nbas,
                alpha, d_C, nbas,      // C_occ: no offset
                d_B_ao, nbas,
                beta, d_B_mu_j, nocc);
//    cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
//                nocc, naux * nbas, nbas,
//                &alpha, d_C, nbas,      // C_occ: no offset
//                d_B_ao, nbas,
//                &beta, d_B_mu_j, nocc);
    tracked_syclFree(d_B_ao);

    // Step 2: Transpose [nocc × naux*nbas] → [naux*nbas × nocc]
    real_t* d_B_transposed = nullptr;
    d_B_transposed = tracked_syclMalloc<real_t>((size_t)nbas * nocc * naux, workq);
    {
        int row = naux * nbas, col = nocc;

        transpose_matrix(workq,
                d_B_transposed, d_B_mu_j,
                col, row,
                col, row
        ).wait();
//        cublasDgeam(handle, CUBLAS_OP_T, CUBLAS_OP_N,
//                    row, col,
//                    &alpha, d_B_mu_j, col,
//                    &beta, nullptr, (row >= col) ? row : col,
//                    d_B_transposed, row);
    }

    // Step 3: μ→i (occupied): B^P_{i,j} = Σ_μ C_{μ,i} × B^P_{μ,j}
    workq.memset(d_B_mu_j, 0, (size_t)nbas * nbas * naux * sizeof(real_t)).wait();

    oneapi::mkl::blas::column_major::gemm(workq,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            nocc, naux * nocc, nbas,
            alpha, d_C, nbas,
            d_B_transposed, nbas,
            beta, d_B_mu_j, nocc);
//    cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
//                nocc, naux * nocc, nbas,
//                &alpha, d_C, nbas,
//                d_B_transposed, nbas,
//                &beta, d_B_mu_j, nocc);

    // Step 4: Transpose [nocc × naux*nocc] → [nocc × naux*nocc] reshaped
    {
        int row = naux * nocc, col = nocc;
        transpose_matrix(workq,
                d_B_transposed, d_B_mu_j,
                col, row,
                col, row
        ).wait();
//        cublasDgeam(handle, CUBLAS_OP_T, CUBLAS_OP_N,
//                    col, row,
//                    &alpha, d_B_mu_j, row,
//                    &beta, nullptr, (row >= col) ? row : col,
//                    d_B_transposed, col);
    }
    // d_B_transposed[P*oo + i*nocc + j] = B^P_{i,j}

    tracked_syclFree(d_B_mu_j);
    return d_B_transposed;  // B_ij^P [oo × naux] col-major
}

real_t ERI_RI_RHF::compute_lt_sos_mp2_energy() {
    PROFILE_FUNCTION();
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const int nocc = rhf_.get_num_electrons() / 2;
    const int nvir = rhf_.get_num_basis() - nocc;
    real_t* d_B_ia = build_B_ia();
    real_t E_SOS = compute_lt_sos_mp2_energy_from_B( workq, 
                                                     d_B_ia, num_auxiliary_basis_, nocc, nvir,
                                                     rhf_.get_orbital_energies().device_ptr(), 30);
    tracked_syclFree(d_B_ia);
    return E_SOS;
}

real_t ERI_RI_RHF::compute_lt_mp2_energy() {
    PROFILE_FUNCTION();
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const int nocc = rhf_.get_num_electrons() / 2;
    const int nvir = rhf_.get_num_basis() - nocc;
    real_t* d_B_ia = build_B_ia();
    auto [E_os, E_ss] = compute_lt_mp2_spin_components( workq,
                                                        d_B_ia, num_auxiliary_basis_, nocc, nvir,
                                                        rhf_.get_orbital_energies().device_ptr(), 30);
    tracked_syclFree(d_B_ia);
    return E_os + E_ss;
}

real_t ERI_RI_RHF::compute_scs_mp2_energy() {
    PROFILE_FUNCTION();
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const int nocc = rhf_.get_num_electrons() / 2;
    const int nvir = rhf_.get_num_basis() - nocc;
    real_t* d_B_ia = build_B_ia();
    auto [E_os, E_ss] = compute_lt_mp2_spin_components(workq,
                                                       d_B_ia, num_auxiliary_basis_, nocc, nvir,
                                                        rhf_.get_orbital_energies().device_ptr(), 30);
    tracked_syclFree(d_B_ia);
    real_t E_SCS = (6.0/5.0) * E_os + (1.0/3.0) * E_ss;
    std::cout << "  RI-SCS-MP2 (c_os=6/5, c_ss=1/3): " << std::setprecision(12) << E_SCS << std::endl;
    return E_SCS;
}

real_t ERI_RI_RHF::compute_sos_mp2_energy() {
    PROFILE_FUNCTION();
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const int nocc = rhf_.get_num_electrons() / 2;
    const int nvir = rhf_.get_num_basis() - nocc;
    real_t* d_B_ia = build_B_ia();
    auto [E_os, E_ss] = compute_lt_mp2_spin_components(workq,
                                                       d_B_ia, num_auxiliary_basis_, nocc, nvir,
                                                        rhf_.get_orbital_energies().device_ptr(), 30);
    tracked_syclFree(d_B_ia);
    real_t E_SOS = 1.3 * E_os;
    std::cout << "  RI-SOS-MP2 (c_os=1.3): " << std::setprecision(12) << E_SOS << std::endl;
    return E_SOS;
}

// ============================================================
//  Common RI-MP2 computation from a given B matrix pointer.
//  Used by Stored RI, Semi-Direct RI, and Direct RI.
// ============================================================
real_t compute_ri_mp2_from_B(
    real_t* d_B, int num_basis, int num_auxiliary_basis,
    int nocc, int nvir, real_t* d_C, real_t* d_eps)
{
//    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    sycl::queue workq{sycl::property::queue::enable_profiling{}};
    // MO transform: B(Q,μν) → B(Q,ia)
    real_t* d_tmp = tracked_syclMalloc<real_t>(num_basis * (size_t)nvir * num_auxiliary_basis, workq);
    auto e_trans = transform_intermediate_matrix(workq, num_basis, nocc, nvir, num_auxiliary_basis, d_C, d_B, d_tmp);
    e_trans.wait();
    tracked_syclFree(d_tmp);


    // Allocate energy accumulator
    double *d_energy = tracked_syclMalloc<double>(1, workq);
    workq.memset(d_energy, 0, sizeof(double));

//    const int num_threads = 1024;
    size_t max_wg = workq.get_device().get_info<sycl::info::device::max_work_group_size>();
    size_t num_threads  = std::min<size_t>(1024, max_wg);

//    std::vector<sycl::queue> queues;
//    queues.reserve(4);
//    for(int i = 0; i < 4; i++) queues.push_back(gpu::GPUHandle::syclqueue()); 

    double *d_iajb = nullptr;
    int nocc_block = 0;

    search_k_and_syclmalloc_4cERI(workq, nocc, nvir, nocc_block, &d_iajb);
    size_t num_blocks_1 = 0;
    size_t num_blocks_2 = 0;
    size_t num_blocks_3 = ((size_t)(nocc_block * (size_t)nvir * (nvir - 1.0) / 2) + num_threads - 1) / num_threads;
    size_t num_blocks_4 = ((size_t)(nocc_block * (size_t)nvir) + num_threads - 1) / num_threads;

    int niter = ((double)nocc + nocc_block - 1) / nocc_block;
    sycl::event prev_done;
    sycl::event gemm_ev;
    sycl::event gemm_dep;

/*
    cudaEvent_t events[2];
    for (int i = 0; i < 2; i++) cudaEventCreate(&events[i]);
    cudaEvent_t *events_for_sync = new cudaEvent_t[niter * 4];
    for(int i = 0; i < niter * 4; i++) cudaEventCreate(&events_for_sync[i]);

    std::vector<KernelPair> num_blocks_list{
        {calc_RI_RMP2_energy_kernel1, 0},
        {calc_RI_RMP2_energy_kernel2, 0},
        {calc_RI_RMP2_energy_kernel3, num_blocks_3},
        {calc_RI_RMP2_energy_kernel4, num_blocks_4}};
*/
    const double alpha = 1.0, beta = 0.0;

//    cudaDeviceSynchronize();
//    cudaEventRecord(events[0], streams[0]);

    for(int i = 0; i < nocc; i += nocc_block) {
        int blk = std::min(nocc_block, nocc - i);

        gemm_dep = prev_done;
        if (i == 0) {
            gemm_dep = workq.submit([&](sycl::handler& h) {
                h.single_task([=]() {});
            });
        }

        gemm_ev =
            oneapi::mkl::blas::column_major::gemm(workq, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
                nocc * nvir,
                blk * nvir,
                num_auxiliary_basis,
                alpha, d_B, nocc * nvir,
                d_B + i * nvir, nocc * nvir,
                beta, d_iajb, nocc * nvir,{gemm_dep});

        num_blocks_1 = (((size_t)(nocc_block*i + (size_t)nocc_block*(nocc_block-1)/2) * nvir*(nvir-1)/2) + num_threads - 1) / num_threads;
        num_blocks_2 = (((size_t)(nocc_block*i + (size_t)nocc_block*(nocc_block-1)/2) * nvir) + num_threads - 1) / num_threads;

        auto e1 = launch_ri_rmp2_kernel<energy_kernel1>(
            workq, num_blocks_1, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy,
            gemm_ev);

        auto e2 = launch_ri_rmp2_kernel<energy_kernel2>(
            workq, num_blocks_2, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy,
            gemm_ev);

        auto e3 = launch_ri_rmp2_kernel<energy_kernel3>(
            workq, num_blocks_3, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy,
            gemm_ev);

        auto e4 = launch_ri_rmp2_kernel<energy_kernel4>(
            workq, num_blocks_4, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy,
            gemm_ev);

        prev_done =
            workq.submit([&](sycl::handler& h) {
                h.depends_on({e1, e2, e3, e4});
                h.single_task([=]() {});
            });
    }

    prev_done.wait();
//    cudaEventRecord(events[1], streams[0]);
//    cudaEventSynchronize(events[1]);

    tracked_syclFree(d_iajb);
//    cublasDestroy(handle);

    double energy;
    workq.memcpy(&energy, d_energy, sizeof(double)).wait();
    tracked_syclFree(d_energy);

//    for (int i = 0; i < 4; i++) cudaStreamDestroy(streams[i]);
//    for (int i = 0; i < niter * 4; i++) cudaEventDestroy(events_for_sync[i]);
//    for (int i = 0; i < 2; i++) cudaEventDestroy(events[i]);
//    delete[] events_for_sync;

    return energy;
}

// ============================================================
//  Build temporary B matrix for Semi-Direct/Direct RI
//  Uses the same 3-center + L^{-1} logic as computeFockMatrix_RI_Direct_v2
// ============================================================
static inline int calcIdx_triangular_local(int a, int b, int N) {
    return a * N - a * (a + 1) / 2 + b;
}

static real_t* build_temporary_B_matrix(
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells,
    const real_t* d_cgto_normalization_factors,
    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,
    const PrimitiveShell* d_auxiliary_primitive_shells,
    const real_t* d_auxiliary_cgto_normalization_factors,
    const size_t2* d_primitive_shell_pair_indices,
    const real_t* d_schwarz_upper_bound_factors,
    const real_t* d_auxiliary_schwarz_upper_bound_factors,
    const real_t* d_two_center_eris_cholesky,
    double schwarz_screening_threshold,
    int num_basis, int num_auxiliary_basis,
    const real_t* d_boys_grid)
{
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const int nao = num_basis;
    const int naux = num_auxiliary_basis;
    const size_t nao2 = (size_t)nao * nao;
    const double one = 1.0;

    // Step 1: Compute raw 3-center ERIs
    real_t* d_B = tracked_syclMalloc<real_t>((size_t)naux * nao2, workq);
    workq.memset(d_B, 0, (size_t)naux * nao2 * sizeof(real_t));

    {
        const int threads_per_block = 128;
        const int shell_type_count = shell_type_infos.size();
        const int auxiliary_shell_type_count = auxiliary_shell_type_infos.size();

        for (int s0 = 0; s0 < shell_type_count; ++s0) {
            for (int s1 = s0; s1 < shell_type_count; ++s1) {
                for (int s2 = 0; s2 < auxiliary_shell_type_count; ++s2) {
                    const ShellTypeInfo shell_s0 = shell_type_infos[s0];
                    const ShellTypeInfo shell_s1 = shell_type_infos[s1];
                    const ShellTypeInfo shell_s2 = auxiliary_shell_type_infos[s2];

                    const int64_t num_tasks = ((s0 == s1)
                        ? ((int64_t)shell_s0.count * (shell_s0.count + 1) / 2)
                        : ((int64_t)shell_s0.count * shell_s1.count))
                        * (int64_t)shell_s2.count;
                    const int num_blocks = (int)((num_tasks + threads_per_block - 1) / threads_per_block);
                    const int pair_idx = calcIdx_triangular_local(s0, s1, shell_type_count);

                    ShellTypeInfo shell_s0_nooff = shell_s0;  shell_s0_nooff.start_index = 0;
                    ShellTypeInfo shell_s1_nooff = shell_s1;  shell_s1_nooff.start_index = 0;

                    workq.submit([&](sycl::handler& cgh){
                      const size_t shell_pair_index = shell_pair_type_infos[pair_idx].start_index;
                      const size_t2* dp_ind = &d_primitive_shell_pair_indices[shell_pair_index];
                      const double* schwarz_bound = &d_schwarz_upper_bound_factors[shell_pair_index];
                      cgh.parallel_for(sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                        [=](sycl::nd_item<1> item) {
                          gpu::launch_3center_kernel(item,
                             s0, s1, s2,
                             d_B, d_primitive_shells,
                             d_auxiliary_primitive_shells, d_cgto_normalization_factors,
                             d_auxiliary_cgto_normalization_factors,
                             shell_s0_nooff, shell_s1_nooff, shell_s2,
                             num_tasks, nao,
                             dp_ind,
                             schwarz_bound,
                             d_auxiliary_schwarz_upper_bound_factors,
                             schwarz_screening_threshold, naux, d_boys_grid);
                       });
                     });
/*
                    gpu::get_3center_kernel(s0, s1, s2)<<<num_blocks, threads_per_block>>>(
                        d_B, d_primitive_shells, d_auxiliary_primitive_shells,
                        d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors,
                        shell_s0_nooff, shell_s1_nooff, shell_s2,
                        num_tasks, nao,
                        &d_primitive_shell_pair_indices[shell_pair_type_infos[pair_idx].start_index],
                        &d_schwarz_upper_bound_factors[shell_pair_type_infos[pair_idx].start_index],
                        d_auxiliary_schwarz_upper_bound_factors,
                        schwarz_screening_threshold, naux, d_boys_grid);
*/
                }
            }
        }
        workq.wait();
    }

    // Step 2: B = L^{-1} × raw_3center (via DTRSM)
    oneapi::mkl::blas::column_major::trsm(workq, oneapi::mkl::side::right, oneapi::mkl::uplo::upper,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::diag::nonunit,
            nao2, naux, one, d_two_center_eris_cholesky, naux, d_B, nao2);
//    cublasHandle_t handle = gpu::GPUHandle::cublas();
//    cublasDtrsm(handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
//                nao2, naux, &one, d_two_center_eris_cholesky, naux, d_B, nao2);
    return d_B;
}

// ============================================================
//  Semi-Direct RI MP2
// ============================================================
real_t ERI_RI_SemiDirect_RHF::compute_mp2_energy() {
    PROFILE_FUNCTION();
    const int nocc = rhf_.get_num_electrons() / 2;
    const int nvir = num_basis_ - nocc;
    real_t* d_C = rhf_.get_coefficient_matrix().device_ptr();
    real_t* d_eps = rhf_.get_orbital_energies().device_ptr();

    // === CPU fallback: use stored B matrix cached in ERI_RI_Direct precomputation ===
    if (!gpu::gpu_available()) {
        real_t* d_mo_eri = build_mo_eri(d_C, num_basis_);
        real_t E = mp2_from_full_moeri(d_mo_eri, d_C, d_eps, num_basis_, nocc);
        tracked_syclFree(d_mo_eri);
        return E;
    }

    std::cout << "  [Semi-Direct RI-MP2] Building temporary B matrix..." << std::endl;

    real_t* d_B = build_temporary_B_matrix(
        hf_.get_shell_type_infos(), hf_.get_shell_pair_type_infos(),
        hf_.get_primitive_shells().device_ptr(), hf_.get_cgto_normalization_factors().device_ptr(),
        auxiliary_shell_type_infos_, auxiliary_primitive_shells_.device_ptr(),
        auxiliary_cgto_normalization_factors_.device_ptr(),
        primitive_shell_pair_indices.device_ptr(),
        schwarz_upper_bound_factors.device_ptr(),
        auxiliary_schwarz_upper_bound_factors.device_ptr(),
        two_center_eris.device_ptr(),  // Cholesky factor L
        rhf_.get_schwarz_screening_threshold(),
        num_basis_, num_auxiliary_basis_,
        hf_.get_boys_grid().device_ptr());

    real_t energy = compute_ri_mp2_from_B(d_B, num_basis_, num_auxiliary_basis_, nocc, nvir, d_C, d_eps);
    tracked_syclFree(d_B);

    std::cout << "h_E: " << std::setprecision(12) << energy << std::endl;
    return energy;
}

// ============================================================
//  Direct RI MP2 (same as Semi-Direct for MP2 — both build B temporarily)
// ============================================================
real_t ERI_RI_Direct_RHF::compute_mp2_energy() {
    PROFILE_FUNCTION();
    const int nocc = rhf_.get_num_electrons() / 2;
    const int nvir = num_basis_ - nocc;
    real_t* d_C = rhf_.get_coefficient_matrix().device_ptr();
    real_t* d_eps = rhf_.get_orbital_energies().device_ptr();

    // === CPU fallback: use stored B matrix cached in ERI_RI_Direct precomputation ===
    if (!gpu::gpu_available()) {
        real_t* d_mo_eri = build_mo_eri(d_C, num_basis_);
        real_t E = mp2_from_full_moeri(d_mo_eri, d_C, d_eps, num_basis_, nocc);
        tracked_syclFree(d_mo_eri);
        return E;
    }

    std::cout << "  [Direct RI-MP2] Building temporary B matrix..." << std::endl;

    real_t* d_B = build_temporary_B_matrix(
        hf_.get_shell_type_infos(), hf_.get_shell_pair_type_infos(),
        hf_.get_primitive_shells().device_ptr(), hf_.get_cgto_normalization_factors().device_ptr(),
        auxiliary_shell_type_infos_, auxiliary_primitive_shells_.device_ptr(),
        auxiliary_cgto_normalization_factors_.device_ptr(),
        primitive_shell_pair_indices.device_ptr(),
        schwarz_upper_bound_factors.device_ptr(),
        auxiliary_schwarz_upper_bound_factors.device_ptr(),
        two_center_eris.device_ptr(),  // Cholesky factor L
        rhf_.get_schwarz_screening_threshold(),
        num_basis_, num_auxiliary_basis_,
        hf_.get_boys_grid().device_ptr());

    real_t energy = compute_ri_mp2_from_B(d_B, num_basis_, num_auxiliary_basis_, nocc, nvir, d_C, d_eps);
    tracked_syclFree(d_B);

    std::cout << "h_E: " << std::setprecision(12) << energy << std::endl;
    return energy;
}

// ============================================================
//  SOS-ADC(2) via Laplace transform + RI
// ============================================================
void ERI_RI_RHF::compute_sos_adc2(int n_states) {
    const int nocc = rhf_.get_num_electrons() / 2 - rhf_.get_num_frozen_core();
    const int nvir = rhf_.get_num_basis() - rhf_.get_num_electrons() / 2;
    const int singles_dim = nocc * nvir;

    sycl::queue& workq = gpu::GPUHandle::syclqueue();

    std::cout << "\n---- SOS-ADC(2) Laplace ---- "
              << "nocc=" << nocc << ", nvir=" << nvir
              << ", naux=" << num_auxiliary_basis_
              << ", singles=" << singles_dim
              << ", nstates=" << n_states << std::endl;

    // build_B_ia() uses full occupied space (no frozen core subtraction).
    // Assert frozen_core == 0 to avoid dimension mismatch.
    if (rhf_.get_num_frozen_core() != 0) {
        std::cerr << "[SOS-ADC(2)] Error: frozen core not yet supported in SOS-Laplace path." << std::endl;
        return;
    }

    // Build B_ia^P on device [ov × naux] col-major
    Timer setup_timer;
    real_t* d_B_ia = build_B_ia();
    real_t* d_B_ab = build_B_ab();
    real_t* d_B_ij = build_B_ij();
    std::cout << "  B-block build time: " << std::fixed << std::setprecision(3)
              << setup_timer.elapsed_seconds() << " s" << std::endl;

    // --- Build M11 from RI (no nao⁴ MO-ERI needed) ---
    Timer m11_timer;
    real_t* d_M11_from_adc2 = nullptr;
    d_M11_from_adc2 = tracked_syclMalloc<real_t>((size_t)singles_dim * singles_dim,workq);
    RIADC2SchurOperator::build_M11_from_RI(
        d_M11_from_adc2, d_B_ia, d_B_ab, d_B_ij,
        rhf_.get_orbital_energies().device_ptr(), nocc, nvir, num_auxiliary_basis_);
    std::cout << "  M11 build time: " << std::fixed << std::setprecision(3)
              << m11_timer.elapsed_seconds() << " s" << std::endl;

    // ============================================================
    //  RI-ADC(2) exact Schur + Davidson + omega-iteration
    // ============================================================
    std::vector<double> sos_eigenvalues;
    std::vector<real_t> h_sos_eigenvectors((size_t)n_states * singles_dim, 0.0);
    {
        Timer ri_timer;
        std::cout << "\n  --- RI-ADC(2) Schur Davidson ---" << std::endl;

        RIADC2SchurOperator ri_op(
            d_B_ia, d_B_ab, d_B_ij, d_M11_from_adc2,
            rhf_.get_orbital_energies().device_ptr(),
            nocc, nvir, num_auxiliary_basis_);

        DavidsonConfig dav_config;
        dav_config.num_eigenvalues = n_states;
        dav_config.convergence_threshold = 1e-6;
        dav_config.max_subspace_size = std::min(singles_dim, std::max(30, 4 * n_states));
        dav_config.max_iterations = 200;
        dav_config.use_preconditioner = true;
        dav_config.symmetric = true;
        dav_config.verbose = 1;

        // Initial Davidson solve (omega=0)
        ri_op.set_omega(0.0);
        {
            DavidsonSolver init_solver(ri_op, dav_config);
            init_solver.solve();
            sos_eigenvalues.resize(n_states);
            const auto& evals = init_solver.get_eigenvalues();
            for (int k = 0; k < n_states && k < (int)evals.size(); k++)
                sos_eigenvalues[k] = evals[k];
        }

        std::cout << "  [RI] Initial (omega=0):";
        for (int k = 0; k < n_states; k++)
            std::cout << " " << std::fixed << std::setprecision(6) << sos_eigenvalues[k];
        std::cout << std::endl;

        // Per-root omega-iteration
        const double omega_thr = 1e-8;
        const int max_omega_iter = 15;

        for (int root = 0; root < n_states; root++) {
            double omega = sos_eigenvalues[root];
            bool converged = false;

            for (int iter = 0; iter < max_omega_iter; iter++) {
                ri_op.set_omega(omega);

                DavidsonSolver solver(ri_op, dav_config);
                solver.solve();

                const auto& evals = solver.get_eigenvalues();
                double omega_new = (root < (int)evals.size()) ? evals[root] : omega;
                double delta = std::abs(omega_new - omega);

                std::cout << "  [RI] Root " << root + 1 << " iter " << std::setw(2) << iter + 1
                          << ": omega=" << std::fixed << std::setprecision(8) << omega_new
                          << ", d_omega=" << std::scientific << std::setprecision(2) << delta
                          << std::defaultfloat << std::endl;

                if (delta < omega_thr) {
                    sos_eigenvalues[root] = omega_new;
                    solver.copy_eigenvectors_to_host(h_sos_eigenvectors.data());
                    converged = true;
                    std::cout << "  [RI] Root " << root + 1 << ": converged in "
                              << iter + 1 << " iterations" << std::endl;
                    break;
                }
                omega = omega_new;
                if (iter == max_omega_iter - 1)
                    solver.copy_eigenvectors_to_host(h_sos_eigenvectors.data());
            }
            if (!converged) {
                sos_eigenvalues[root] = omega;
                std::cout << "  [RI] Root " << root + 1 << ": NOT converged after "
                          << max_omega_iter << " iterations" << std::endl;
            }
        }

        std::cout << "  [RI] RI-ADC(2) Schur time: " << std::fixed << std::setprecision(3)
                  << ri_timer.elapsed_seconds() << " s" << std::endl;
    }

    tracked_syclFree(d_M11_from_adc2);

    // ============================================================
    //  Store results and compute oscillator strengths
    // ============================================================
    rhf_.set_excitation_energies(sos_eigenvalues);

    rhf_.get_coefficient_matrix().toHost();
    const auto& prim_shells = rhf_.get_primitive_shells();
    const auto& cgto_norms = rhf_.get_cgto_normalization_factors();
    const_cast<DeviceHostMemory<PrimitiveShell>&>(prim_shells).toHost();
    const_cast<DeviceHostMemory<real_t>&>(cgto_norms).toHost();

    auto es_result = compute_excited_state_properties(
        "RI-ADC(2)",
        prim_shells.host_ptr(), prim_shells.size(),
        cgto_norms.host_ptr(),
        rhf_.get_shell_type_infos(),
        rhf_.get_coefficient_matrix().host_ptr(),
        sos_eigenvalues, h_sos_eigenvectors.data(),
        n_states, rhf_.get_num_basis(), nocc, nvir);
    rhf_.set_oscillator_strengths(es_result.oscillator_strengths);
    rhf_.set_excited_state_report(es_result.report);

    tracked_syclFree(d_B_ab);
    tracked_syclFree(d_B_ij);
    tracked_syclFree(d_B_ia);
}

void ERI_RI_RHF::compute_sos_laplace_adc2(int n_states) {
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const int nocc = rhf_.get_num_electrons() / 2 - rhf_.get_num_frozen_core();
    const int nvir = rhf_.get_num_basis() - rhf_.get_num_electrons() / 2;
    const int singles_dim = nocc * nvir;

    std::cout << "\n---- SOS-Laplace-ADC(2) ----"
              << " nocc=" << nocc << ", nvir=" << nvir
              << ", naux=" << num_auxiliary_basis_
              << ", singles=" << singles_dim
              << ", nstates=" << n_states << std::endl;

    if (rhf_.get_num_frozen_core() != 0) {
        std::cerr << "[SOS-Laplace-ADC(2)] Error: frozen core not yet supported." << std::endl;
        return;
    }

    // Build B blocks and M11
    Timer setup_timer;
    real_t* d_B_ia = build_B_ia();
    real_t* d_B_ab = build_B_ab();
    real_t* d_B_ij = build_B_ij();
    std::cout << "  B-block build time: " << std::fixed << std::setprecision(3)
              << setup_timer.elapsed_seconds() << " s" << std::endl;

    Timer m11_timer;
    real_t* d_M11 = nullptr;
    d_M11 = tracked_syclMalloc<real_t>((size_t)singles_dim * singles_dim, workq);
    RIADC2SchurOperator::build_M11_from_RI(
        d_M11, d_B_ia, d_B_ab, d_B_ij,
        rhf_.get_orbital_energies().device_ptr(), nocc, nvir, num_auxiliary_basis_);
    std::cout << "  M11 build time: " << std::fixed << std::setprecision(3)
              << m11_timer.elapsed_seconds() << " s" << std::endl;

    tracked_syclFree(d_B_ab);
    tracked_syclFree(d_B_ij);

    // Davidson + omega iteration with SOS-Laplace operator
    std::vector<double> eigenvalues;
    std::vector<real_t> h_eigenvectors((size_t)n_states * singles_dim, 0.0);
    {
        Timer dav_timer;
        std::cout << "\n  --- SOS-Laplace-ADC(2) Davidson ---" << std::endl;

        SOSLaplaceADC2Operator op(
            d_B_ia, d_M11,
            rhf_.get_orbital_energies().device_ptr(),
            nocc, nvir, num_auxiliary_basis_);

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
                    break;
                }
                omega = omega_new;
                if (iter == max_omega_iter - 1)
                    solver.copy_eigenvectors_to_host(h_eigenvectors.data());
            }
            if (!converged)
                eigenvalues[root] = omega;
        }
        std::cout << "  [SOS-LT] Davidson time: " << std::fixed << std::setprecision(3)
                  << dav_timer.elapsed_seconds() << " s" << std::endl;
    }

    tracked_syclFree(d_M11);

    rhf_.set_excitation_energies(eigenvalues);
    rhf_.get_coefficient_matrix().toHost();
    const auto& prim_shells = rhf_.get_primitive_shells();
    const auto& cgto_norms = rhf_.get_cgto_normalization_factors();
    const_cast<DeviceHostMemory<PrimitiveShell>&>(prim_shells).toHost();
    const_cast<DeviceHostMemory<real_t>&>(cgto_norms).toHost();

    auto es_result = compute_excited_state_properties(
        "SOS-Laplace-ADC(2)",
        prim_shells.host_ptr(), prim_shells.size(),
        cgto_norms.host_ptr(),
        rhf_.get_shell_type_infos(),
        rhf_.get_coefficient_matrix().host_ptr(),
        eigenvalues, h_eigenvectors.data(),
        n_states, rhf_.get_num_basis(), nocc, nvir);
    rhf_.set_oscillator_strengths(es_result.oscillator_strengths);
    rhf_.set_excited_state_report(es_result.report);

    tracked_syclFree(d_B_ia);
}

} // namespace gansu
