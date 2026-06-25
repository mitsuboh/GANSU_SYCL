/*
 * GANSU: GPU Accelerated Numerical Simulation Utility
 * Generalized half-transformation for MP3
 *
 * Builds any MO ERI block (pq|rs) from AO ERI via:
 *   Step 1: H(μ,ν,λ,s) = Σ_σ (μν|λσ) × C_s(σ,s)     ← on-the-fly or Hash
 *   Step 2: K(p,ν,λ,s) = Σ_μ C_p(μ,p) × H(μ,ν,λ,s)  ← DGEMM
 *   Step 3: L(p,q,λ,s) = Σ_ν C_q(ν,q) × K(p,ν,λ,s)  ← DGEMM
 *   Step 4: V(p,q,r,s) = Σ_λ C_r(λ,r) × L(p,q,λ,s)  ← DGEMM
 *
 * C_p, C_q, C_r, C_s can be C_occ or C_vir (or any subblock).
 * n_p, n_q, n_r, n_s are their respective dimensions.
 */

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
//#include <dpct/dpct.hpp>
#include "rhf.hpp"
#include "device_host_memory.hpp"
#include "gpu_manager.hpp"
//#include <dpct/blas_utils.hpp>
#include <oneapi/mkl/blas.hpp>

#include <cmath>

namespace gansu {

// Forward declarations for Hash half-transform kernels
SYCL_EXTERNAL void hash_half_transform_compact_kernel(sycl::nd_item<1> item,
    const unsigned long long *g_coo_keys, const double *g_coo_values,
    size_t num_entries, const double *g_C, double *g_half, int nao, int j_start,
    int block_j);
SYCL_EXTERNAL void hash_half_transform_indexed_kernel(sycl::nd_item<1> item,
    const unsigned long long *g_hash_keys, const double *g_hash_values,
    const size_t *g_nonzero_indices, size_t num_nonzero, const double *g_C,
    double *g_half, int nao, int j_start, int block_j);
SYCL_EXTERNAL void hash_half_transform_fullscan_kernel(sycl::nd_item<1> item,
    const unsigned long long *g_hash_keys, const double *g_hash_values,
    size_t hash_capacity, const double *g_C, double *g_half, int nao,
    int j_start, int block_j);

/**
 * Build a general MO ERI block using half-transformation.
 *
 * @param d_result Output: (n_p, n_q, n_r, n_s) tensor, row-major
 *                 Layout: result[p * n_q*n_r*n_s + q * n_r*n_s + r * n_s + s]
 *                 The 4th index (s) is the one contracted in Step 1.
 * @param d_C     Full MO coefficient matrix [nao × nao], row-major
 * @param p_start, n_p  Range for index p in C  (Step 2 contraction)
 * @param q_start, n_q  Range for index q in C  (Step 3 contraction)
 * @param r_start, n_r  Range for index r in C  (Step 4 contraction)
 * @param s_start, n_s  Range for index s in C  (Step 1 contraction)
 * @param nao     Total number of AOs
 * @param block_s Block size for s-index loop
 *
 * Step 1 source: one of Direct (on-the-fly), Hash, or pre-computed.
 * This function handles Steps 2-4 DGEMM chain. The caller provides Step 1 (d_half).
 */
void half_transform_steps234(
    const real_t* d_half,  // H(μ, ν*λ*bs) from Step 1, size nao * nao * nao * bs
    const real_t* d_C,     // Full C matrix [nao × nao]
    real_t* d_result,      // Output block, size n_p * n_q * n_r * bs
    real_t* d_Ki,          // Workspace: nao * nao * bs
    real_t* d_Li,          // Workspace: n_q * nao * bs
    int nao, int bs,       // bs = actual block size for this iteration
    int p_start, int n_p,
    int q_start, int n_q,
    int r_start, int n_r)
{
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const double alpha = 1.0, beta_zero = 0.0;

    const size_t M_nao2bs = (size_t)nao * nao * bs;
    const size_t M_naobs = (size_t)nao * bs;

    for (int p = 0; p < n_p; p++) {
        // Step 2: K_p(ν, λ*bs) = Σ_μ C(μ, p+p_start) × H(μ, ν*λ*bs)
        oneapi::mkl::blas::column_major::gemm(workq,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
            M_nao2bs, 1, nao,
            alpha,
            d_half, M_nao2bs,
            d_C + (p_start + p), nao,
            beta_zero,
            d_Ki, M_nao2bs).wait();

        // Step 3: L_p(q, λ*bs) = Σ_ν C(ν, q+q_start) × K_p(ν, λ*bs)
        oneapi::mkl::blas::column_major::gemm(workq,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
            M_naobs, n_q, nao,
            alpha,
            d_Ki, M_naobs,
            d_C + q_start, nao,
            beta_zero,
            d_Li, M_naobs);

        // Step 4: V_p(q, r, bs) = Σ_λ C(λ, r+r_start) × L_p(q, λ*bs)
        for (int q = 0; q < n_q; q++) {
            oneapi::mkl::blas::column_major::gemm(workq,
                oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
                bs, n_r, nao,
                alpha,
                d_Li + (size_t)q * nao * bs, bs,
                d_C + r_start, nao,
                beta_zero,
                d_result + (size_t)p * n_q * n_r * bs + (size_t)q * n_r * bs, bs);
        }
        workq.wait();
    }
}

/**
 * Complete generalized half-transformation for Direct SCF (on-the-fly AO ERI).
 * Builds MO ERI block (pq|rs) where p,q,r indices are arbitrary MO ranges.
 * The s-index is looped in blocks, with AO ERI half-transformed on-the-fly.
 */
void build_mo_block_direct(
    real_t* d_result,   // Output: (n_p, n_q, n_r, n_s) row-major
    const HF& hf,
    const real_t* d_C, const real_t* d_eps,
    int nao, int p_start, int n_p, int q_start, int n_q,
    int r_start, int n_r, int s_start, int n_s,
    int block_s,
    const real_t* d_schwarz)
{
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const size_t nao3 = (size_t)nao * nao * nao;
    real_t* d_half = tracked_syclMalloc<real_t>(nao3 * block_s, workq);
    real_t* d_Ki = tracked_syclMalloc<real_t>((size_t)nao * nao * block_s, workq);
    real_t* d_Li = tracked_syclMalloc<real_t>((size_t)n_q * nao * block_s, workq);

    for (int s_blk = 0; s_blk < n_s; s_blk += block_s) {
        int bs = std::min(block_s, n_s - s_blk);
        int s_abs = s_start + s_blk;

        // Step 1: H(μ,ν,λ,s) = Σ_σ (μν|λσ) × C(σ, s_abs+ss) — on-the-fly
        workq.memset(d_half, 0, nao3 * bs * sizeof(real_t));
        gpu::computeHalfTransformedERI(
            hf.get_shell_type_infos(), hf.get_shell_pair_type_infos(),
            hf.get_primitive_shells().device_ptr(),
            hf.get_boys_grid().device_ptr(),
            hf.get_cgto_normalization_factors().device_ptr(),
            d_half, d_schwarz,
            hf.get_schwarz_screening_threshold(),
            nao, d_C, s_abs, bs);

        // Steps 2-4
        half_transform_steps234(
            d_half, d_C,
            d_result + (size_t)s_blk,  // offset into the s-dimension
            d_Ki, d_Li,
            nao, bs, p_start, n_p, q_start, n_q, r_start, n_r);
    }

    tracked_syclFree(d_half);
    tracked_syclFree(d_Ki);
    tracked_syclFree(d_Li);
}

/**
 * Complete generalized half-transformation for Hash ERI.
 * Same as Direct but Step 1 reads from Hash table.
 */
void build_mo_block_hash(
    real_t* d_result,
    const real_t* d_C,
    int nao, int p_start, int n_p, int q_start, int n_q,
    int r_start, int n_r, int s_start, int n_s,
    int block_s,
    // Hash data
    const unsigned long long* d_coo_keys, const real_t* d_coo_values, size_t num_entries,
    const unsigned long long* d_hash_keys, const real_t* d_hash_values,
    const size_t* d_nonzero_indices, size_t num_nonzero,
    size_t hash_capacity_mask,
    HashFockMethod method)
{
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const size_t nao3 = (size_t)nao * nao * nao;
    real_t* d_half = tracked_syclMalloc<real_t>(nao3 * block_s, workq);
    real_t* d_Ki = tracked_syclMalloc<real_t>((size_t)nao * nao * block_s, workq);
    real_t* d_Li = tracked_syclMalloc<real_t>((size_t)n_q * nao * block_s, workq);

    for (int s_blk = 0; s_blk < n_s; s_blk += block_s) {
        int bs = std::min(block_s, n_s - s_blk);
        int s_abs = s_start + s_blk;

        // Step 1: H from Hash
        workq.memset(d_half, 0, nao3 * bs * sizeof(real_t));
        {
            const int threads = 256;
            if (method == HashFockMethod::Compact) {
                const int blocks = ((int)num_entries + threads - 1) / threads;
                {
                    gpu::require_fp64(workq);

                    workq.parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(blocks * threads),
                                  sycl::range<1>(threads)),
                        [=](sycl::nd_item<1> item) {
                            hash_half_transform_compact_kernel(item, 
                                d_coo_keys, d_coo_values, num_entries, d_C,
                                d_half, nao, s_abs, bs);
                        });
                }
            } else if (method == HashFockMethod::Indexed) {
                const int blocks = ((int)num_nonzero + threads - 1) / threads;
                {
                    gpu::require_fp64(workq);

                    workq.parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(blocks * threads),
                                  sycl::range<1>(threads)),
                        [=](sycl::nd_item<1> item) {
                            hash_half_transform_indexed_kernel(item,
                                d_hash_keys, d_hash_values, d_nonzero_indices,
                                num_nonzero, d_C, d_half, nao, s_abs, bs);
                        });
                }
            } else {
                const size_t capacity = hash_capacity_mask + 1;
                const int blocks = ((int)capacity + threads - 1) / threads;
                {
                    gpu::require_fp64(workq);

                    workq.parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(blocks * threads),
                                  sycl::range<1>(threads)),
                        [=](sycl::nd_item<1> item) {
                            hash_half_transform_fullscan_kernel(item,
                                d_hash_keys, d_hash_values, capacity, d_C,
                                d_half, nao, s_abs, bs);
                        });
                }
            }
            workq.wait_and_throw();
        }

        // Steps 2-4
        half_transform_steps234(
            d_half, d_C,
            d_result + (size_t)s_blk,
            d_Ki, d_Li,
            nao, bs, p_start, n_p, q_start, n_q, r_start, n_r);
    }

    tracked_syclFree(d_half);
    tracked_syclFree(d_Ki);
    tracked_syclFree(d_Li);
}

// ============================================================
//  Kernels for half-transform-based MP3
// ============================================================

/**
 * Scatter s-block from temporary buffer to correct positions in full 4D tensor.
 * src layout: src[p * n_q*n_r*bs + q * n_r*bs + r * bs + s_local]
 * dst layout: dst[p * n_q*n_r*n_s + q * n_r*n_s + r * n_s + (s_blk + s_local)]
 */
SYCL_EXTERNAL void scatter_s_block_kernel(const sycl::nd_item<1> item,
                                          const double *__restrict__ src,
                                          double *__restrict__ dst, int n_p,
                                          int n_q, int n_r, int n_s, int s_blk,
                                          int bs)
{
    const size_t total = (size_t)n_p * n_q * n_r * bs;
    const size_t gid = item.get_global_linear_id();
    if (gid >= total) return;

    size_t t = gid;
    const int s_local = t % bs; t /= bs;
    const int r = t % n_r; t /= n_r;
    const int q = t % n_q; t /= n_q;
    const int p = (int)t;

    const size_t dst_idx = (size_t)p * n_q * n_r * n_s + (size_t)q * n_r * n_s + (size_t)r * n_s + (s_blk + s_local);
    dst[dst_idx] = src[gid];
}

/**
 * Permute 4D tensor: out[i,j,k,l] = in[i,k,j,l]  (swap indices 1↔2)
 * Used to convert (ij|kl) → oooo[i,j,k,l] = (ik|jl)
 *             and (ab|cd) → vvvv[a,b,c,d] = (ac|bd)
 */
void permute_swap12_kernel(const sycl::nd_item<1> item,
    const double* __restrict__ in, double* __restrict__ out,
    int n0, int n1, int n2, int n3)
{
    const size_t total = (size_t)n0 * n1 * n2 * n3;
    const size_t gid = item.get_global_linear_id();
    if (gid >= total) return;

    // Decode gid → (i, j, k, l) in output layout
    size_t t = gid;
    const int l = t % n3; t /= n3;
    const int k = t % n2; t /= n2;
    const int j = t % n1; t /= n1;
    const int i = (int)t;

    // out[i,j,k,l] = in[i,k,j,l]  (swap j↔k, i.e. indices 1↔2)
    const size_t in_idx = (size_t)i * n2 * n1 * n3 + (size_t)k * n1 * n3 + (size_t)j * n3 + l;
    out[gid] = in[in_idx];
}

/**
 * Build s_ovov and t_ovov from ovov block V(i,a,j,b) = (ia|jb)
 * ovov layout: [i * nvir*nocc*nvir + a*nocc*nvir + j*nvir + b]  (a,b are 0-based in vir)
 *
 * s_ovov[i,a,j,b] = (ia|jb) / (eps_i + eps_j - eps_a - eps_b)
 * t_ovov[i,a,j,b] = (2*(ia|jb) - (ib|ja)) / (eps_i + eps_j - eps_a - eps_b)
 */
void build_st_ovov_from_block(const sycl::nd_item<1> item,
    const double* __restrict__ V_ovov,   // (ia|jb) size nocc*nvir*nocc*nvir
    const double* __restrict__ eps,
    double* __restrict__ s_ovov,
    double* __restrict__ t_ovov,
    int nocc, int nvir)
{
    const size_t total = (size_t)nocc * nvir * nocc * nvir;
    const size_t gid = item.get_global_linear_id();
    if (gid >= total) return;

    size_t t = gid;
    const int b = t % nvir; t /= nvir;
    const int j = t % nocc; t /= nocc;
    const int a = t % nvir; t /= nvir;
    const int i = (int)t;

    const double eps_ijab = eps[i] + eps[j] - eps[nocc + a] - eps[nocc + b];
    const double iajb = V_ovov[gid];
    // (ib|ja) = V_ovov[i * nvir*nocc*nvir + b * nocc*nvir + j * nvir + a]
    const double ibja = V_ovov[(size_t)i * nvir * nocc * nvir + (size_t)b * nocc * nvir + (size_t)j * nvir + a];

    s_ovov[gid] = iajb / eps_ijab;
    t_ovov[gid] = (2.0 * iajb - ibja) / eps_ijab;
}

/**
 * Compute MP2 energy from ovov block V(i,a,j,b) = (ia|jb)
 * E_MP2 = Σ_{iajb} (ia|jb) * (2*(ia|jb) - (ib|ja)) / (eps_i + eps_j - eps_a - eps_b)
 */
void mp2_from_ovov_block_kernel(const sycl::nd_item<1> item,
    const double* __restrict__ V_ovov,
    const double* __restrict__ eps,
    int nocc, int nvir, double* __restrict__ E_out)
{
    const size_t total = (size_t)nocc * nvir * nocc * nvir;
    const size_t gid = item.get_global_linear_id();

    double val = 0.0;
    if (gid < total) {
        size_t t = gid;
        const int b = t % nvir; t /= nvir;
        const int j = t % nocc; t /= nocc;
        const int a = t % nvir; t /= nvir;
        const int i = (int)t;

        const double denom = eps[i] + eps[j] - eps[nocc + a] - eps[nocc + b];
        const double iajb = V_ovov[gid];
        const double ibja = V_ovov[(size_t)i * nvir * nocc * nvir + (size_t)b * nocc * nvir + (size_t)j * nvir + a];
        val = iajb * (2.0 * iajb - ibja) / denom;
    }
    auto grp = item.get_group();

    double group_sum = sycl::reduce_over_group( grp, val, sycl::plus<double>());

    if (item.get_local_linear_id() == 0) {
        sycl::atomic_ref< double, sycl::memory_order::relaxed, sycl::memory_scope::device,
            sycl::access::address_space::global_space> E(*E_out);
        E.fetch_add(group_sum);
    }
}

/**
 * Contract tensors for MP3 energy using sub-blocks instead of full MO ERI.
 *
 * Replaces contract_iajb_tensors which reads from g_int2e (full nao^4).
 * Instead reads (ia|jb) from V_ovov and (ij|ab) from V_oovv.
 *
 * V_ovov layout: [i*nvir*nocc*nvir + a*nocc*nvir + j*nvir + b]  (a,b 0-based in vir)
 * V_oovv layout: [i*nocc*nvir*nvir + j*nvir*nvir + a*nvir + b]  (a,b 0-based in vir)
 */
void contract_iajb_tensors_blocks(const sycl::nd_item<1> item,
    int nocc, int nvir,
    const double* __restrict__ V_ovov,  // (ia|jb), size nocc*nvir*nocc*nvir
    const double* __restrict__ V_oovv,  // (ij|ab), size nocc*nocc*nvir*nvir
    const double* __restrict__ s_ovov,  // ovov layout
    const double* __restrict__ mm1,     // oovv layout
    const double* __restrict__ mm2,     // vvoo layout
    const double* __restrict__ mm3,     // ovov layout
    const double* __restrict__ mm4,     // ovov layout
    double* __restrict__ E_3rd)
{
    const long long total = (long long)nocc * nocc * nvir * nvir;
    const long long ijab = (long long)(item.get_global_linear_id());
    if (ijab >= total) return;

    const int ij = ijab / (nvir * nvir);
    const int ab = ijab % (nvir * nvir);
    const int i = ij / nocc;
    const int j = ij % nocc;
    const int a = ab / nvir;  // 0-based in vir
    const int b = ab % nvir;  // 0-based in vir

    // ovov index: i*nvir*nocc*nvir + a*nocc*nvir + j*nvir + b
    const size_t idx_ovov_iajb = (size_t)i * nvir * nocc * nvir + (size_t)a * nocc * nvir + (size_t)j * nvir + b;
    const double s_iajb = s_ovov[idx_ovov_iajb];
    const double e_iajb = V_ovov[idx_ovov_iajb]; // (ia|jb)

    // oovv index: i*nocc*nvir*nvir + j*nvir*nvir + a*nvir + b
    const size_t idx_oovv_ijab = (size_t)i * nocc * nvir * nvir + (size_t)j * nvir * nvir + (size_t)a * nvir + b;
    const double e_ijab = V_oovv[idx_oovv_ijab]; // (ij|ab)

    // vvoo index: a*nvir*nocc*nocc + b*nocc*nocc + i*nocc + j  (a,b 0-based)
    const size_t idx_vvoo_abij = (size_t)a * nvir * nocc * nocc + (size_t)b * nocc * nocc + (size_t)i * nocc + j;

    double energy = 0.0;
    energy += s_iajb * (mm1[idx_oovv_ijab] + mm2[idx_vvoo_abij]);
    energy += (2.0 * e_iajb - e_ijab) * mm3[idx_ovov_iajb];
    energy += (-3.0) * e_ijab * mm4[idx_ovov_iajb];

    auto grp = item.get_group();

    double group_sum = sycl::reduce_over_group( grp, energy, sycl::plus<double>());

    if (item.get_local_linear_id() == 0) {
        sycl::atomic_ref< double, sycl::memory_order::relaxed, sycl::memory_scope::device,
            sycl::access::address_space::global_space> E(*E_3rd);
        E.fetch_add(group_sum);
    }
}

/**
 * kalb2klab for 0-based vir indices: ovov → oovv
 * Input ovov: [k*nvir*nocc*nvir + a*nocc*nvir + l*nvir + b]
 * Output oovv: [k*nocc*nvir*nvir + l*nvir*nvir + a*nvir + b]
 */
void kalb2klab_block(const sycl::nd_item<1> item,
    const double* __restrict__ t_ovov, double* __restrict__ t_oovv,
    int nocc, int nvir)
{
    const size_t total = (size_t)nocc * nvir * nocc * nvir;
    const size_t gid = item.get_global_linear_id();
    if (gid >= total) return;

    size_t t = gid;
    const int b = t % nvir; t /= nvir;
    const int l = t % nocc; t /= nocc;
    const int a = t % nvir; t /= nvir;
    const int k = (int)t;

    t_oovv[(size_t)k * nocc * nvir * nvir + (size_t)l * nvir * nvir + (size_t)a * nvir + b]
        = t_ovov[(size_t)k * nvir * nocc * nvir + (size_t)a * nocc * nvir + (size_t)l * nvir + b];
}

/**
 * icjd2cdij for 0-based vir indices: ovov → vvoo
 * Input ovov: [i*nvir*nocc*nvir + c*nocc*nvir + j*nvir + d]
 * Output vvoo: [c*nvir*nocc*nocc + d*nocc*nocc + i*nocc + j]
 */
void icjd2cdij_block(const sycl::nd_item<1> item,
    const double* __restrict__ t_ovov, double* __restrict__ t_vvoo,
    int nocc, int nvir)
{
    const size_t total = (size_t)nocc * nvir * nocc * nvir;
    const size_t gid = item.get_global_linear_id();
    if (gid >= total) return;

    size_t t = gid;
    const int d = t % nvir; t /= nvir;
    const int j = t % nocc; t /= nocc;
    const int c = t % nvir; t /= nvir;
    const int i = (int)t;

    t_vvoo[(size_t)c * nvir * nocc * nocc + (size_t)d * nocc * nocc + (size_t)i * nocc + j]
        = t_ovov[(size_t)i * nvir * nocc * nvir + (size_t)c * nocc * nvir + (size_t)j * nvir + d];
}

/**
 * kaic2iakc for 0-based vir indices: ovov → ovov (permutation)
 * Input ovov: [k*nvir*nocc*nvir + a*nocc*nvir + i*nvir + c]
 * Output ovov: [i*nvir*nocc*nvir + a*nocc*nvir + k*nvir + c]
 */
void kaic2iakc_block(const sycl::nd_item<1> item,
    const double* __restrict__ in, double* __restrict__ out,
    int nocc, int nvir)
{
    const size_t total = (size_t)nocc * nvir * nocc * nvir;
    const size_t gid = item.get_global_linear_id();
    if (gid >= total) return;

    size_t t = gid;
    const int c = t % nvir; t /= nvir;
    const int i = t % nocc; t /= nocc;
    const int a = t % nvir; t /= nvir;
    const int k = (int)t;

    out[(size_t)i * nvir * nocc * nvir + (size_t)a * nocc * nvir + (size_t)k * nvir + c]
        = in[gid];
}

/**
 * kbjc2kcjb for 0-based vir indices: ovov → ovov (permutation)
 * Input ovov: [k*nvir*nocc*nvir + b*nocc*nvir + j*nvir + c]
 * Output ovov: [k*nvir*nocc*nvir + c*nocc*nvir + j*nvir + b]
 */
void kbjc2kcjb_block(const sycl::nd_item<1> item,
    const double* __restrict__ in, double* __restrict__ out,
    int nocc, int nvir)
{
    const size_t total = (size_t)nocc * nvir * nocc * nvir;
    const size_t gid = item.get_global_linear_id();
    if (gid >= total) return;

    size_t t = gid;
    const int c = t % nvir; t /= nvir;
    const int j = t % nocc; t /= nocc;
    const int b = t % nvir; t /= nvir;
    const int k = (int)t;

    out[(size_t)k * nvir * nocc * nvir + (size_t)c * nocc * nvir + (size_t)j * nvir + b]
        = in[gid];
}


// ============================================================
//  Gather kernels for streaming DGEMM
// ============================================================

/**
 * Gather t_oovv columns for l in [l_blk, l_blk+bs).
 * t_oovv layout: t_oovv[(k*nocc + l)*nvir² + ab]  (column-major, lda=nvir²)
 * Output: t_slice[(k*bs + l_local)*nvir² + ab]     (contiguous, lda=nvir²)
 */
void gather_for_l_block_kernel(const sycl::nd_item<1> item,
    const double* __restrict__ t_oovv, double* __restrict__ t_slice,
    int nocc, int nvir2, int l_blk, int bs)
{
    const size_t total = (size_t)nocc * bs * nvir2;
    const size_t gid = item.get_global_linear_id();
    if (gid >= total) return;

    size_t t = gid;
    const int ab = t % nvir2; t /= nvir2;
    const int l_local = t % bs; t /= bs;
    const int k = (int)t;

    // src: kl = k*nocc + l_blk + l_local
    t_slice[gid] = t_oovv[(size_t)(k * nocc + l_blk + l_local) * nvir2 + ab];
}

/**
 * Gather t_vvoo columns for d in [d_blk, d_blk+bs).
 * t_vvoo layout: t_vvoo[(c*nvir + d)*nocc² + ij]  (column-major, lda=nocc²)
 * Output: t_slice[(c*bs + d_local)*nocc² + ij]     (contiguous, lda=nocc²)
 */
void gather_for_d_block_kernel(const sycl::nd_item<1> item,
    const double* __restrict__ t_vvoo, double* __restrict__ t_slice,
    int nvir, int nocc2, int d_blk, int bs)
{
    const size_t total = (size_t)nvir * bs * nocc2;
    const size_t gid = item.get_global_linear_id();
    if (gid >= total) return;

    size_t t = gid;
    const int ij = t % nocc2; t /= nocc2;
    const int d_local = t % bs; t /= bs;
    const int c = (int)t;

    // src: cd = c*nvir + d_blk + d_local
    t_slice[gid] = t_vvoo[(size_t)(c * nvir + d_blk + d_local) * nocc2 + ij];
}


// ============================================================
//  Streaming MP3 energy via half-transformation
//  Avoids materializing oooo (nocc⁴) and vvvv (nvir⁴).
//  Only ovov and oovv (nocc²×nvir² each) are fully stored.
// ============================================================

/**
 * Streaming MP3: compute MP3 energy without full oooo/vvvv tensors.
 *
 * Pass 0 (s∈vir): Build ovov + oovv
 * Compute: s_ovov, t_ovov, mm3, t_oovv
 * Pass 1 (s∈occ): Stream oooo blocks → accumulate mm1
 * Compute: t_vvoo (overwrite t_oovv buffer)
 * Pass 2 (s∈vir): Stream vvvv blocks → accumulate mm2
 * Compute: mm4
 * Final: MP2 + contraction → E_MP3
 */
template <typename Step1Func>
real_t mp3_half_transform_impl(
    RHF& rhf, Step1Func step1_func, int block_s)
{
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const int nao = rhf.get_num_basis();
    const int nocc = rhf.get_num_electrons() / 2;
    const int nvir = nao - nocc;
    const real_t* d_C = rhf.get_coefficient_matrix().device_ptr();
    const real_t* d_eps = rhf.get_orbital_energies().device_ptr();

    std::cout << "  [Half-Transform MP3] nao=" << nao << " nocc=" << nocc << " nvir=" << nvir
              << " block_s=" << block_s << std::endl;

    const size_t nao3 = (size_t)nao * nao * nao;
    const size_t num_ovov = (size_t)nocc * nvir * nocc * nvir;
    const size_t num_oovv = (size_t)nocc * nocc * nvir * nvir;

    const int num_oo = nocc * nocc;
    const int num_vv = nvir * nvir;
    const int num_ov = nocc * nvir;
//    constexpr int num_threads_per_block = 32 * 32;
    constexpr int num_threads_per_block = 16 * 16;
    constexpr int scatter_threads = 256;
//    dpct::dim3 threads_2d(32, 32);

//    dpct::blas::descriptor_ptr handle = gpu::GPUHandle::cublas();
    const double alpha = 1.0, beta_zero = 0.0, beta_one = 1.0;

    // ============================================================
    //  Allocate persistent tensors: ovov, oovv, s/t_ovov, mm1-4
    //  NO oooo (nocc⁴) or vvvv (nvir⁴) — these are streamed
    // ============================================================
    real_t* d_ovov = tracked_syclMalloc<real_t>(num_ovov, workq);   // (ia|jb)
    real_t* d_oovv = tracked_syclMalloc<real_t>(num_ovov, workq);    // (ij|ab)
    real_t* d_s_ovov = tracked_syclMalloc<real_t>(num_ovov, workq);
    real_t* d_t_ovov = tracked_syclMalloc<real_t>(num_ovov, workq);
    real_t* d_t_perm = tracked_syclMalloc<real_t>(num_ovov, workq);  // t_oovv → t_vvoo → mm4 workspace
    real_t* d_mm1 = tracked_syclMalloc<real_t>(num_ovov, workq);     // oovv layout
    real_t* d_mm2 = tracked_syclMalloc<real_t>(num_ovov, workq);     // vvoo layout
    real_t* d_mm3 = tracked_syclMalloc<real_t>(num_ovov, workq);     // ovov layout
    real_t* d_mm4 = tracked_syclMalloc<real_t>(num_ovov, workq);     // ovov layout

    workq.memset(d_ovov, 0, num_ovov * sizeof(real_t));
    workq.memset(d_oovv, 0, num_oovv * sizeof(real_t));

    // ============================================================
    //  Half-transform workspace
    // ============================================================
    const int max_dim = std::max(nocc, nvir);
    const size_t max_block_elems = (size_t)max_dim * max_dim * max_dim * block_s;

    real_t* d_half = tracked_syclMalloc<real_t>(nao3 * block_s, workq);
    real_t* d_Ki = tracked_syclMalloc<real_t>((size_t)nao * nao3 * block_s, workq);
    real_t* d_Li = tracked_syclMalloc<real_t>((size_t)max_dim * nao3 * block_s, workq);
    real_t* d_tmp_block = tracked_syclMalloc<real_t>(max_block_elems, workq);   // raw Steps 2-4 output
    real_t* d_perm_block = tracked_syclMalloc<real_t>(max_block_elems, workq);  // permuted block (for streaming DGEMM)
    const size_t gather_size = (size_t)std::max(num_vv * nocc, num_oo * nvir) * block_s;
    real_t* d_gather_slice = tracked_syclMalloc<real_t>(gather_size, workq); // gathered t columns


    // Helper: Steps 2-4 → scatter to full tensor
    auto build_and_scatter = [&](real_t* d_dst, int n_p, int n_q, int n_r, int n_s,
                                  int s_blk, int bs,
                                  int p_start, int q_start, int r_start) {
        half_transform_steps234(d_half, d_C, d_tmp_block,
            d_Ki, d_Li, nao, bs, p_start, n_p, q_start, n_q, r_start, n_r);
        const size_t block_total = (size_t)n_p * n_q * n_r * bs;
        {
            gpu::require_fp64(workq);

            workq.parallel_for(
                sycl::nd_range<1>(((block_total + scatter_threads - 1) / scatter_threads) * scatter_threads,
                    scatter_threads),
                [=](sycl::nd_item<1> item) {
                    scatter_s_block_kernel(item, d_tmp_block, d_dst, n_p, n_q, n_r,
                                           n_s, s_blk, bs);
                });
        }
    };

    // ============================================================
    //  Pass 0 (s ∈ vir): Build ovov + oovv
    // ============================================================
    std::cout << "  [Pass 0] Building ovov, oovv..." << std::flush;
    for (int s_blk = 0; s_blk < nvir; s_blk += block_s) {
        int bs = std::min(block_s, nvir - s_blk);
        workq.memset(d_half, 0, nao3 * bs * sizeof(real_t));
        step1_func(d_half, nao, d_C, nocc + s_blk, bs);

        build_and_scatter(d_ovov, nocc, nvir, nocc, nvir, s_blk, bs, 0, nocc, 0);
        build_and_scatter(d_oovv, nocc, nocc, nvir, nvir, s_blk, bs, 0, 0, nocc);
    }
    std::cout << " done" << std::endl;

    // ============================================================
    //  Compute MP2 energy from ovov
    // ============================================================
    real_t* d_E_mp2 = tracked_syclMalloc<real_t>(1, workq);
    workq.memset(d_E_mp2, 0, sizeof(real_t));
    {
        gpu::require_fp64(workq);

        workq.parallel_for(
                sycl::nd_range<1>(((num_ovov + 255) / 256) * 256, 256),
                [=](sycl::nd_item<1> item) {
                        mp2_from_ovov_block_kernel(item, d_ovov, d_eps, nocc, nvir,
                                                   d_E_mp2);
             });
    }
    real_t h_E_mp2 = 0.0;
    workq.memcpy(&h_E_mp2, d_E_mp2, sizeof(real_t)).wait();
    tracked_syclFree(d_E_mp2);
    std::cout << "  [Half-Transform MP3] MP2 energy: " << std::setprecision(12) << h_E_mp2 << std::endl;

    // ============================================================
    //  Build s_ovov, t_ovov, mm3
    // ============================================================
    {
        const size_t num_blocks_ovov = (num_ovov + num_threads_per_block - 1) / num_threads_per_block;
        {
            gpu::require_fp64(workq);

            workq.parallel_for(
                    sycl::nd_range<1>(((num_ovov + 255) / 256) * 256, 256),
                    [=](sycl::nd_item<1> item) {
                        build_st_ovov_from_block(item, d_ovov, d_eps, d_s_ovov, d_t_ovov,
                                                 nocc, nvir);
                });
        }
        workq.wait_and_throw();

        // mm3 = t_ovov^T * t_ovov

        oneapi::mkl::blas::column_major::gemm(workq, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::trans,
            num_ov, num_ov, num_ov, alpha, d_t_ovov, num_ov, d_t_ovov, num_ov, beta_zero, d_mm3, num_ov);

        // t_oovv = kalb2klab(t_ovov) → d_t_perm
        {
            gpu::require_fp64(workq);

            workq.parallel_for(
                sycl::nd_range<1>(num_blocks_ovov * num_threads_per_block, num_threads_per_block),
                [=](sycl::nd_item<1> item) {
                     kalb2klab_block(item, d_t_ovov, d_t_perm, nocc, nvir);
            });
        }
        workq.wait_and_throw();
    }

    // ============================================================
    //  Pass 1 (s ∈ occ): Stream oooo blocks → accumulate mm1
    //  mm1[ab, ij] += t_oovv_slice[ab, k*bs+l_local] * oooo_perm[k*bs+l_local, ij]
    // ============================================================
    std::cout << "  [Pass 1] Streaming oooo → mm1..." << std::flush;
    workq.memset(d_mm1, 0, num_oovv * sizeof(real_t));
    for (int s_blk = 0; s_blk < nocc; s_blk += block_s) {
        int bs = std::min(block_s, nocc - s_blk);

        workq.memset(d_half, 0, nao3 * bs * sizeof(real_t));
        step1_func(d_half, nao, d_C, s_blk, bs);

        // Steps 2-4: raw oooo block (ij|k,l_local)
        half_transform_steps234(d_half, d_C, d_tmp_block,
            d_Ki, d_Li, nao, bs, 0, nocc, 0, nocc, 0, nocc);

        // Permute swap12: (ij|kl) → (ik|jl)
        {
            const size_t total = (size_t)nocc * nocc * nocc * bs;
            {
                gpu::require_fp64(workq);

                workq.parallel_for(
                        sycl::nd_range<1>(((total + 255) / 256) * 256, 256),
                        [=](sycl::nd_item<1> item) {
                            permute_swap12_kernel(item, d_tmp_block, d_perm_block, nocc,
                                              nocc, nocc, bs);
                    });
            }
        }

        // Gather t_oovv columns for l ∈ [s_blk, s_blk+bs)
        {
            const size_t total = (size_t)nocc * bs * num_vv;
            {
                gpu::require_fp64(workq);

                workq.parallel_for(
                        sycl::nd_range<1>(((total + 255) / 256) * 256, 256),
                        [=](sycl::nd_item<1> item) {
                            gather_for_l_block_kernel(item, d_t_perm, d_gather_slice,
                                                      nocc, num_vv, s_blk, bs);
                    });
            }
        }
        workq.wait_and_throw();

        // mm1 += t_oovv_slice * oooo_perm_block
        oneapi::mkl::blas::column_major::gemm(workq, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            num_vv, num_oo, nocc * bs,
            alpha, d_gather_slice, num_vv, d_perm_block, nocc * bs,
            beta_one, d_mm1, num_vv);
 
    }
    std::cout << " done" << std::endl;

    // ============================================================
    //  Compute t_vvoo (overwrite d_t_perm; t_oovv no longer needed)
    // ============================================================
    {
        const size_t num_blocks_ovov = (num_ovov + num_threads_per_block - 1) / num_threads_per_block;
        /*
        DPCT1049:457: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        {
            gpu::require_fp64(workq);

            workq.parallel_for(
                sycl::nd_range<1>(num_blocks_ovov * num_threads_per_block, num_threads_per_block),
                [=](sycl::nd_item<1> item) {
                    icjd2cdij_block(item, d_t_ovov, d_t_perm, nocc, nvir);
            });
        }
        workq.wait_and_throw();
    }

    // ============================================================
    //  Pass 2 (s ∈ vir): Stream vvvv blocks → accumulate mm2
    //  mm2[ij, ab] += t_vvoo_slice[ij, c*bs+d_local] * vvvv_perm[c*bs+d_local, ab]
    // ============================================================
    std::cout << "  [Pass 2] Streaming vvvv → mm2..." << std::flush;
    workq.memset(d_mm2, 0, num_oovv * sizeof(real_t));
    for (int s_blk = 0; s_blk < nvir; s_blk += block_s) {
        int bs = std::min(block_s, nvir - s_blk);

        // Recompute Step 1 for s ∈ vir (same as Pass 0, but only vvvv block needed)
        workq.memset(d_half, 0, nao3 * bs * sizeof(real_t));
        step1_func(d_half, nao, d_C, nocc + s_blk, bs);

        // Steps 2-4: raw vvvv block (ab|c,d_local)
        half_transform_steps234(d_half, d_C, d_tmp_block,
            d_Ki, d_Li, nao, bs, nocc, nvir, nocc, nvir, nocc, nvir);

        // Permute swap12: (ab|cd) → (ac|bd)
        {
            const size_t total = (size_t)nvir * nvir * nvir * bs;
            {
                gpu::require_fp64(workq);

                workq.parallel_for(
                    sycl::nd_range<1>(((total + 255) / 256) * 256, 256),
                    [=](sycl::nd_item<1> item) {
                        permute_swap12_kernel(item, d_tmp_block, d_perm_block, nvir,
                                              nvir, nvir, bs);
                });
            }
        }

        // Gather t_vvoo columns for d ∈ [s_blk, s_blk+bs)
        {
            const size_t total = (size_t)nvir * bs * num_oo;
            {
                gpu::require_fp64(workq);

                workq.parallel_for(
                    sycl::nd_range<1>(((total + 255) / 256) * 256, 256),
                    [=](sycl::nd_item<1> item) {
                        gather_for_d_block_kernel(item, d_t_perm, d_gather_slice,
                                                  nvir, num_oo, s_blk, bs);
                });
            }
        }
        workq.wait_and_throw();

        // mm2 += t_vvoo_slice * vvvv_perm_block
        oneapi::mkl::blas::column_major::gemm(workq, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            num_oo, num_vv, nvir * bs,
            alpha, d_gather_slice, num_oo, d_perm_block, nvir * bs,
            beta_one, d_mm2, num_oo);
    }
    std::cout << " done" << std::endl;

    // ============================================================
    //  mm4 = s_ovov(kbjc→kcjb) * s_ovov(kaic→iakc)
    //  Reuse d_t_ovov and d_t_perm as workspace
    // ============================================================
    {
        const size_t num_blocks_ovov = (num_ovov + num_threads_per_block - 1) / num_threads_per_block;
        {
            gpu::require_fp64(workq);

            workq.parallel_for(
                sycl::nd_range<1>(num_blocks_ovov * num_threads_per_block, num_threads_per_block),
                [=](sycl::nd_item<1> item) {
                    kaic2iakc_block(item, d_s_ovov, d_t_ovov, nocc, nvir);
                });
        }

        {
            gpu::require_fp64(workq);

            workq.parallel_for(
                sycl::nd_range<1>(num_blocks_ovov * num_threads_per_block, num_threads_per_block),
                [=](sycl::nd_item<1> item) {
                    kbjc2kcjb_block(item, d_s_ovov, d_t_perm, nocc, nvir);
                });
        }
        workq.wait_and_throw();
        oneapi::mkl::blas::column_major::gemm(workq, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            num_ov, num_ov, num_ov, alpha, d_t_perm, num_ov, d_t_ovov, num_ov, beta_zero, d_mm4, num_ov);
    }

    // --- Free half-transform workspace ---
    tracked_syclFree(d_half);
    tracked_syclFree(d_Ki);
    tracked_syclFree(d_Li);
    tracked_syclFree(d_tmp_block);
    tracked_syclFree(d_perm_block);
    tracked_syclFree(d_gather_slice);

    // ============================================================
    //  Final contraction: 3 MP3 terms
    // ============================================================
    real_t* d_E_3rd = tracked_syclMalloc<real_t>(1, workq);
    workq.memset(d_E_3rd, 0, sizeof(real_t));

    {
        const size_t num_blocks = (num_oovv + num_threads_per_block - 1) / num_threads_per_block;
        {
            gpu::require_fp64(workq);

            workq.submit([&](sycl::handler &cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(num_blocks * num_threads_per_block, num_threads_per_block),
                    [=](sycl::nd_item<1> item) {
                        contract_iajb_tensors_blocks(item,
                            nocc, nvir, d_ovov, d_oovv, d_s_ovov, d_mm1,
                            d_mm2, d_mm3, d_mm4, d_E_3rd);
                    });
             });
        }
        workq.wait_and_throw();
    }

    real_t h_E_3rd = 0.0;
    workq.memcpy(&h_E_3rd, d_E_3rd, sizeof(real_t)).wait();
    std::cout << "  [Half-Transform MP3] 3rd perturbation energy: " << std::setprecision(12) << h_E_3rd << std::endl;

    real_t E_MP3 = h_E_mp2 + h_E_3rd;
    std::cout << "MP3 energy: " << E_MP3 << " Hartree" << std::endl;

    // --- Cleanup ---
    tracked_syclFree(d_ovov);
    tracked_syclFree(d_oovv);
    tracked_syclFree(d_s_ovov);
    tracked_syclFree(d_t_ovov);
    tracked_syclFree(d_t_perm);
    tracked_syclFree(d_mm1);
    tracked_syclFree(d_mm2);
    tracked_syclFree(d_mm3);
    tracked_syclFree(d_mm4);
    tracked_syclFree(d_E_3rd);

    return E_MP3;
}


// ============================================================
//  Direct SCF version
// ============================================================
real_t mp3_half_transform_direct(
    RHF& rhf, const HF& hf, int block_s)
{
    // Compute Schwarz factors
    DeviceHostMemory<real_t> schwarz_unsorted(hf.get_num_primitive_shell_pairs());
    gpu::computeSchwarzUpperBounds(
        hf.get_shell_type_infos(), hf.get_shell_pair_type_infos(),
        hf.get_primitive_shells().device_ptr(),
        hf.get_boys_grid().device_ptr(),
        hf.get_cgto_normalization_factors().device_ptr(),
        schwarz_unsorted.device_ptr(), false);

    const auto& shell_type_infos = hf.get_shell_type_infos();
    const auto& shell_pair_type_infos = hf.get_shell_pair_type_infos();
    const auto* d_primitive_shells = hf.get_primitive_shells().device_ptr();
    const auto* d_boys_grid = hf.get_boys_grid().device_ptr();
    const auto* d_cgto_norm = hf.get_cgto_normalization_factors().device_ptr();
    const auto* d_schwarz = schwarz_unsorted.device_ptr();
    const real_t schwarz_thresh = hf.get_schwarz_screening_threshold();

    auto step1 = [&](real_t* d_half, int nao, const real_t* d_C, int s_abs, int bs) {
        gpu::computeHalfTransformedERI(
            shell_type_infos, shell_pair_type_infos,
            d_primitive_shells, d_boys_grid, d_cgto_norm,
            d_half, d_schwarz, schwarz_thresh,
            nao, d_C, s_abs, bs);
    };

    return mp3_half_transform_impl(rhf, step1, block_s);
}


// ============================================================
//  Hash ERI version
// ============================================================
real_t mp3_half_transform_hash(RHF &rhf, const unsigned long long *d_coo_keys,
                               const real_t *d_coo_values, size_t num_entries,
                               const unsigned long long *d_hash_keys,
                               const real_t *d_hash_values,
                               const size_t *d_nonzero_indices,
                               size_t num_nonzero, size_t hash_capacity_mask,
                               HashFockMethod method, int block_s) try {
    auto step1 = [&](real_t* d_half, int nao, const real_t* d_C, int s_abs, int bs) {
        sycl::queue& workq = gpu::GPUHandle::syclqueue();
        const int threads = 256;
        if (method == HashFockMethod::Compact) {
            const int blocks = ((int)num_entries + threads - 1) / threads;
            {
                gpu::require_fp64(workq);

                workq.parallel_for(
                    sycl::nd_range<1>(blocks * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        hash_half_transform_compact_kernel(item,
                            d_coo_keys, d_coo_values, num_entries, d_C, d_half,
                            nao, s_abs, bs);
                    });
            }
        } else if (method == HashFockMethod::Indexed) {
            const int blocks = ((int)num_nonzero + threads - 1) / threads;
            {
                gpu::require_fp64(workq);

                workq.parallel_for(
                    sycl::nd_range<1>(blocks * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        hash_half_transform_indexed_kernel(item,
                            d_hash_keys, d_hash_values, d_nonzero_indices,
                            num_nonzero, d_C, d_half, nao, s_abs, bs);
                    });
            }
        } else {
            const size_t capacity = hash_capacity_mask + 1;
            const int blocks = ((int)capacity + threads - 1) / threads;
            {
                gpu::require_fp64(workq);

                workq.parallel_for(
                    sycl::nd_range<1>(blocks * threads, threads),
                    [=](sycl::nd_item<1> item) {
                        hash_half_transform_fullscan_kernel(item,
                            d_hash_keys, d_hash_values, capacity, d_C, d_half,
                            nao, s_abs, bs);
                    });
            }
        }
        workq.wait_and_throw();
    };

    return mp3_half_transform_impl(rhf, step1, block_s);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

} // namespace gansu
