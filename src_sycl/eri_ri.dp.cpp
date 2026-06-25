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
#include <oneapi/mkl.hpp>
#include <oneapi/mkl/lapack.hpp>


#include <cmath>
#include "eri_stored.hpp"

namespace gansu{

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
        atomic_add(d_energy, block_sum);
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
        atomic_add(d_energy, block_sum);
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
        atomic_add(d_energy, block_sum);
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
        atomic_add(d_energy, block_sum);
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

    std::vector<sycl::queue> queues;
    queues.reserve(4);
    for(int i = 0; i < 4; i++) queues.push_back(gpu::GPUHandle::syclqueue()); 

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
            queues[0], num_blocks_1, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy,
            gemm_ev);

        auto e2 = launch_ri_rmp2_kernel<energy_kernel2>(
            queues[1], num_blocks_2, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy,
            gemm_ev);

        auto e3 = launch_ri_rmp2_kernel<energy_kernel3>(
            queues[2], num_blocks_3, num_threads,
            nocc, nocc_block, nvir, i, num_auxiliary_basis,
            d_iajb, d_eps, d_energy,
            gemm_ev);

        auto e4 = launch_ri_rmp2_kernel<energy_kernel4>(
            queues[3], num_blocks_4, num_threads,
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

} // namespace gansu
