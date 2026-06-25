/*
 * GANSU: GPU Accelerated Numerical Simulation Utility
 *
 * Copyright (c) 2025-2026, Hiroshima University and Fujitsu Limited
 * All rights reserved.
 *
 * This software is licensed under the BSD 3-Clause License.
 * SPDX-License-Identifier: BSD-3-Clause
 */

// Template-specialized Rys ERI kernels + dispatch function.
// Compiled as a separate static library to isolate long template
// compilation from gpu_manager.cu.

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
//#include <dpct/dpct.hpp>
#include "int2e.hpp"
#include "rys_eri_specialized.hpp"
#include <cstdlib>
#include <string>

namespace gansu::gpu {

// --- Environment variable toggle ---
static bool use_md_kernel() {
    static int cached = -1;
    if (cached < 0) {
        const char* env = std::getenv("GANSU_ERI_KERNEL");
        cached = (env && std::string(env) == "md") ? 1 : 0;
    }
    return cached == 1;
}

// --- ERI kernel dispatch ---
eri_kernel_t get_eri_kernel(int a, int b, int c, int d) {
    // Canonical ordering
    if (a > b) { int t=a; a=b; b=t; }
    if (c > d) { int t=c; c=d; d=t; }
    if (a > c || (a == c && b > d)) { int t=a; a=c; c=t; t=b; b=d; d=t; }

    // S/P specialized kernels (always used)
    if (a == 0 && b == 0 && c == 0 && d == 0) return ssss2e_wrapper;
    else if (a == 0 && b == 0 && c == 0 && d == 1) return sssp2e_wrapper;
    else if (a == 0 && b == 0 && c == 1 && d == 1) return sspp2e_wrapper;
    else if (a == 0 && b == 1 && c == 0 && d == 1) return spsp2e_wrapper;
    else if (a == 0 && b == 1 && c == 1 && d == 1) return sppp2e_wrapper;
    else if (a == 1 && b == 1 && c == 1 && d == 1) return pppp2e_wrapper;

    // Legacy MD kernel
    else if (use_md_kernel()) return MD_1T1SP_wrapper;

    // Template-specialized Rys kernels
    else {
        eri_kernel_t spec = get_rys_kernel_specialized(a, b, c, d);
        return spec ? spec : RysERI_wrapper;
    }
}

 inline void launch_eri_kernel(sycl::nd_item<1> item, int a, int b, int c, int d,
 real_t* g_int2e, const PrimitiveShell* g_shell, const real_t* g_cgto_normalization_factors,
     const ShellTypeInfo shell_s0, const ShellTypeInfo shell_s1, const ShellTypeInfo shell_s2, const ShellTypeInfo shell_s3, // s0=s1=s2     =s3
     const size_t num_threads, const real_t swartz_screening_threshold, const real_t* g_upper_bound_factors,
     const int num_basis, const real_t* g_boys_grid, const size_t head_bra, const size_t head_ket, bool use_md)
 {
     if(a>b) std::swap(a, b);
     if(c>d) std::swap(c, d);
     if(a>c || (a==c && b>d)){
         std::swap(a, c);
         std::swap(b, d);
     }
 
     // S/P specialized kernels (always used)
     if (a == 0 && b == 0 && c == 0 && d == 0) ssss2e( item,
     g_int2e, g_shell, g_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
     num_threads, swartz_screening_threshold, g_upper_bound_factors,
     num_basis, g_boys_grid, head_bra, head_ket);
     else if (a == 0 && b == 0 && c == 0 && d == 1) sssp2e( item,
     g_int2e, g_shell, g_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
     num_threads, swartz_screening_threshold, g_upper_bound_factors,
     num_basis, g_boys_grid, head_bra, head_ket);
     else if (a == 0 && b == 0 && c == 1 && d == 1) sspp2e( item,
     g_int2e, g_shell, g_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
     num_threads, swartz_screening_threshold, g_upper_bound_factors,
     num_basis, g_boys_grid, head_bra, head_ket);
     else if (a == 0 && b == 1 && c == 0 && d == 1) spsp2e( item,
     g_int2e, g_shell, g_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
     num_threads, swartz_screening_threshold, g_upper_bound_factors,
     num_basis, g_boys_grid, head_bra, head_ket);
     else if (a == 0 && b == 1 && c == 1 && d == 1) sppp2e( item,
     g_int2e, g_shell, g_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
     num_threads, swartz_screening_threshold, g_upper_bound_factors,
     num_basis, g_boys_grid, head_bra, head_ket);
     else if (a == 1 && b == 1 && c == 1 && d == 1) pppp2e( item,
     g_int2e, g_shell, g_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
     num_threads, swartz_screening_threshold, g_upper_bound_factors,
     num_basis, g_boys_grid, head_bra, head_ket);
     // D+ shells: Rys quadrature or McMurchie-Davidson
     else {
         if (use_md){
             MD_1T1SP( item,
             g_int2e, g_shell, g_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
             num_threads, swartz_screening_threshold, g_upper_bound_factors,
             num_basis, g_boys_grid, head_bra, head_ket);
         } else {
             if (! dispatch_rys_specialized( item, a, b, c, d,
             g_int2e, g_shell, g_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
             num_threads, swartz_screening_threshold, g_upper_bound_factors,
             num_basis, g_boys_grid, head_bra, head_ket)){
                 RysERI( item,
                 g_int2e, g_shell, g_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
                 num_threads, swartz_screening_threshold, g_upper_bound_factors,
                 num_basis, g_boys_grid, head_bra, head_ket);
             }
         }
     }
 }

} // namespace gansu::gpu
