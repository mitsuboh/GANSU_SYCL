/*
 * GANSU: GPU Accelerated Numerical Simulation Utility
 *
 * CIS operator using OVOV/OOVV sub-blocks from half-transformation.
 * No full MO ERI (nao⁴) needed.
 *
 * Singlet: σ(ia) = (ε_a - ε_i) r(ia) + Σ_{jb} [2(ia|jb) - (ij|ab)] r(jb)
 * Triplet: σ(ia) = (ε_a - ε_i) r(ia) - Σ_{jb} (ij|ab) r(jb)
 */

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
//#include <dpct/dpct.hpp>
#include "cis_operator_jk.hpp"
#include "device_host_memory.hpp"

namespace gansu {

void cis_ht_diagonal_kernel(const sycl::nd_item<1> item,
    const real_t* __restrict__ d_eps, real_t* __restrict__ d_diag,
    int nocc, int nvir)
{
    int idx = item.get_global_linear_id();
    if (idx >= nocc * nvir) return;
    int i = idx / nvir;
    int a = idx % nvir;
    d_diag[idx] = d_eps[nocc + a] - d_eps[i];
}

void cis_ht_precond_kernel(const sycl::nd_item<1> item,
    const real_t* __restrict__ d_diag,
    const real_t* __restrict__ d_input,
    real_t* __restrict__ d_output,
    int dim)
{
    int idx = item.get_global_linear_id();
    if (idx >= dim) return;
    real_t dval = d_diag[idx];
    d_output[idx] = (sycl::fabs(dval) > 1e-12) ? d_input[idx] / dval : 0.0;
}

/**
 * CIS sigma vector kernel using OVOV and OOVV sub-blocks.
 *
 * Singlet: σ(ia) = diag(ia)*r(ia) + Σ_{jb} [2*(ia|jb) - (ij|ab)] r(jb)
 * Triplet: σ(ia) = diag(ia)*r(ia) - Σ_{jb} (ij|ab) r(jb)
 *
 * ovov layout: [i*nvir*nocc*nvir + a*nocc*nvir + j*nvir + b]  (a,b 0-based in vir)
 * oovv layout: [i*nocc*nvir*nvir + j*nvir*nvir + a*nvir + b]  (a,b 0-based in vir)
 * r layout:    [j*nvir + b]
 */
void cis_ht_sigma_kernel(const sycl::nd_item<1> item,
    const real_t* __restrict__ d_ovov,
    const real_t* __restrict__ d_oovv,
    const real_t* __restrict__ d_diag,
    const real_t* __restrict__ d_r,
    real_t* __restrict__ d_sigma,
    int nocc, int nvir, bool is_triplet)
{
    const int dim = nocc * nvir;
    const int ia = item.get_global_linear_id();
    if (ia >= dim) return;

    const int i = ia / nvir;
    const int a = ia % nvir;

    real_t sigma_val = d_diag[ia] * d_r[ia];

    for (int j = 0; j < nocc; j++) {
        for (int b = 0; b < nvir; b++) {
            const int jb = j * nvir + b;
            const real_t r_jb = d_r[jb];

            // Exchange: (ij|ab)
            const real_t oovv_ijab = d_oovv[(size_t)i * nocc * nvir * nvir
                                          + (size_t)j * nvir * nvir
                                          + (size_t)a * nvir + b];
            sigma_val -= oovv_ijab * r_jb;

            if (!is_triplet) {
                // Coulomb: 2(ia|jb)
                const real_t ovov_iajb = d_ovov[(size_t)i * nvir * nocc * nvir
                                              + (size_t)a * nocc * nvir
                                              + (size_t)j * nvir + b];
                sigma_val += 2.0 * ovov_iajb * r_jb;
            }
        }
    }

    d_sigma[ia] = sigma_val;
}


// ========================================================================

CISOperator_HalfTransform::CISOperator_HalfTransform(
    const real_t* d_ovov, const real_t* d_oovv,
    const real_t* d_orbital_energies,
    int nocc, int nvir, bool is_triplet)
    : d_ovov_(d_ovov), d_oovv_(d_oovv),
      nocc_(nocc), nvir_(nvir), dim_(nocc * nvir),
      is_triplet_(is_triplet),
      d_diagonal_(nullptr), d_work_(nullptr)
{
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    d_diagonal_ = tracked_syclMalloc<real_t>(dim_, workq);
    d_work_ = tracked_syclMalloc<real_t>(dim_, workq);

    build_diagonal(d_orbital_energies);
}

CISOperator_HalfTransform::~CISOperator_HalfTransform() {
    if (d_diagonal_) tracked_syclFree(d_diagonal_);
    if (d_work_) tracked_syclFree(d_work_);
}

void CISOperator_HalfTransform::build_diagonal(const real_t* d_orbital_energies) {
    int threads = 256, blocks = (dim_ + threads - 1) / threads;
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    workq.submit([&](sycl::handler &cgh) {
        auto d_diagonal__ct1 = d_diagonal_;
        auto nocc__ct2 = nocc_;
        auto nvir__ct3 = nvir_;

        cgh.parallel_for(
            sycl::nd_range<1>(blocks * threads, threads),
            [=](sycl::nd_item<1> item) {
                 cis_ht_diagonal_kernel(item, d_orbital_energies,
                                        d_diagonal__ct1, nocc__ct2,
                                        nvir__ct3);
             });
    });
    workq.wait_and_throw();
}

void CISOperator_HalfTransform::apply(const real_t* d_input, real_t* d_output) const {
    int threads = 256, blocks = (dim_ + threads - 1) / threads;
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    workq.submit([&](sycl::handler &cgh) {
        auto d_ovov__ct0 = d_ovov_;
        auto d_oovv__ct1 = d_oovv_;
        const real_t *d_diagonal__ct2 = d_diagonal_;
        auto nocc__ct5 = nocc_;
        auto nvir__ct6 = nvir_;
        auto is_triplet__ct7 = is_triplet_;

        cgh.parallel_for(
            sycl::nd_range<1>(blocks * threads, threads),
            [=](sycl::nd_item<1> item) {
                cis_ht_sigma_kernel(item, d_ovov__ct0, d_oovv__ct1,
                                 d_diagonal__ct2, d_input,
                                 d_output, nocc__ct5, nvir__ct6,
                                 is_triplet__ct7);
         });
    });
    workq.wait_and_throw();
}

void CISOperator_HalfTransform::apply_preconditioner(const real_t* d_input, real_t* d_output) const {
    int threads = 256, blocks = (dim_ + threads - 1) / threads;
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    workq.submit([&](sycl::handler &cgh) {
        const real_t *d_diagonal__ct0 = d_diagonal_;
        auto dim__ct3 = dim_;

        cgh.parallel_for(
            sycl::nd_range<1>(blocks * threads, threads),
            [=](sycl::nd_item<1> item) {
                cis_ht_precond_kernel(item, d_diagonal__ct0, d_input,
                                       d_output, dim__ct3);
            });
    });
}

} // namespace gansu
