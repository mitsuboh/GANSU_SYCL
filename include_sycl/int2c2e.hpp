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
 * @file int2c2e.hpp This file contains the functions for computing the two-center two-electron repulsion integrals.
 */


#ifndef INT2C2E_CPP
#define INT2C2E_CPP

#define N_ORBITAL_TYPE_AUX 5

#include <sycl/sycl.hpp>
//#include <dpct/dpct.hpp>
#include <stdexcept>
#include "rys_quadrature.hpp"
#include "boys.hpp"
#include "types.hpp"
#include "utils_cuda.hpp"
#include "parameters.h"
#include "compile_flag.hpp"
#include "Et_functions.hpp"
#include "int2e.hpp"

namespace gansu::gpu{


    // 順序合わせたやつ
constexpr int loop_to_ang_RI[7][28][3] =
    {{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
     {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
     {{2, 0, 0}, {0, 2, 0}, {0, 0, 2}, {1, 1, 0}, {1, 0, 1}, {0, 1, 1},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
     {{3, 0, 0}, {0, 3, 0}, {0, 0, 3}, {2, 1, 0}, {2, 0, 1}, {0, 2, 1},
      {1, 2, 0}, {0, 1, 2}, {1, 0, 2}, {1, 1, 1}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
     {{4, 0, 0}, {0, 4, 0}, {0, 0, 4}, {3, 1, 0}, {3, 0, 1}, {0, 3, 1},
      {1, 3, 0}, {0, 1, 3}, {1, 0, 3}, {2, 2, 0}, {2, 0, 2}, {0, 2, 2},
      {2, 1, 1}, {1, 2, 1}, {1, 1, 2}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
     {{5, 0, 0}, {4, 1, 0}, {3, 2, 0}, {2, 3, 0}, {1, 4, 0}, {0, 5, 0},
      {4, 0, 1}, {3, 1, 1}, {2, 2, 1}, {1, 3, 1}, {0, 4, 1}, {3, 0, 2},
      {2, 1, 2}, {1, 2, 2}, {0, 3, 2}, {2, 0, 3}, {1, 1, 3}, {0, 2, 3},
      {1, 0, 4}, {0, 1, 4}, {0, 0, 5}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0},
      {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}},
     {{6, 0, 0}, {5, 1, 0}, {4, 2, 0}, {3, 3, 0}, {2, 4, 0}, {1, 5, 0},
      {0, 6, 0}, {5, 0, 1}, {4, 1, 1}, {3, 2, 1}, {2, 3, 1}, {1, 4, 1},
      {0, 5, 1}, {4, 0, 2}, {3, 1, 2}, {2, 2, 2}, {1, 3, 2}, {0, 4, 2},
      {3, 0, 3}, {2, 1, 3}, {1, 2, 3}, {0, 3, 3}, {2, 0, 4}, {1, 1, 4},
      {0, 2, 4}, {1, 0, 5}, {0, 1, 5}, {0, 0, 6}}};


    __inline__ double calcNormsWOFact2_2center(double alpha, double gamma, int ang1, int ang2){
        return sycl::pow(2.0, ang1 + ang2) * sycl::pow(2.0 / M_PI, 1.5) *
               sycl::pow(alpha, (2.0 * ang1 + 3.0) / 4.0) *
               sycl::pow(gamma, (2.0 * ang2 + 3.0) / 4.0);
    }
    

    __inline__ void addToResult_2center(double res, double *g_result, int p, int r, int nAux, bool is_prim_id_not_equal, const real_t* d_auxiliary_cgto_normalization_factors){
        res *= d_auxiliary_cgto_normalization_factors[p] * d_auxiliary_cgto_normalization_factors[r];

        double* addr = &g_result[p * nAux + r];
        sycl::atomic_ref<double, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> 
            atomic_val(*addr);
        atomic_val.fetch_add(res);

        double* addr2 = &g_result[r * nAux + p];
        if (is_prim_id_not_equal)
        {
        sycl::atomic_ref<double, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> 
            atomic_val2(*addr2);
        atomic_val2.fetch_add(res);
        }
    }
 
/*
SYCL_EXTERNAL void
calc_ss_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (s|s) */
inline void calc_ss_gpu(const sycl::nd_item<1>& item_ct1, real_t* g_result, const PrimitiveShell* g_pshell_aux, const real_t* d_auxiliary_cgto_normalization_factors, ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs, const double* g_upper_bound_factors, const double schwarz_screening_threshold, int num_auxiliary_basis, const double* g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
//        const size_t idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
//                       item_ct1.get_local_id(2);
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                const size_t2 ab = index1to2(idx, true);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                // printf("[s|s] %d: %d %d\n", threadIdx.x, (int)primitive_index_a, (int)primitive_index_b);

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[1];
                getIncrementalBoys(0, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 0, 0) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_ss.txt"
        }
}

/*
SYCL_EXTERNAL void
calc_sp_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (s|p) */
inline void calc_sp_gpu(const sycl::nd_item<1>& item_ct1, real_t* g_result, const PrimitiveShell* g_pshell_aux, const real_t* d_auxiliary_cgto_normalization_factors, ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs, const double* g_upper_bound_factors, const double schwarz_screening_threshold, int num_auxiliary_basis, const double* g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                size_t2 ab = index1to2(idx, false, shell_s1.count);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                // printf("[s|p] %d: %d %d\n", threadIdx.x, (int)primitive_index_a, (int)primitive_index_b);
                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[2];
                getIncrementalBoys(1, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 0, 1) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_sp.txt"
        }
}


/*
SYCL_EXTERNAL void
calc_sd_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (s|d) */
inline void calc_sd_gpu(const sycl::nd_item<1>& item_ct1, real_t* g_result, const PrimitiveShell* g_pshell_aux, const real_t* d_auxiliary_cgto_normalization_factors, ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs, const double* g_upper_bound_factors, const double schwarz_screening_threshold, int num_auxiliary_basis, const double* g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                size_t2 ab = index1to2(idx, false, shell_s1.count);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                // printf("[s|d] %d: %d %d\n", threadIdx.x, (int)primitive_index_a, (int)primitive_index_b);

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[3];
                getIncrementalBoys(2, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 0, 2) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_sd.txt"
        }
}

/*
SYCL_EXTERNAL void
calc_sf_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (s|f) */
/*
DPCT1110:97: The total declared local variable size in device function
calc_sf_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_sf_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                size_t2 ab = index1to2(idx, false, shell_s1.count);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[4];
                getIncrementalBoys(3, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 0, 3) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_sf.txt"
        }
}


/*
SYCL_EXTERNAL void
calc_pp_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (p|p) */
inline void calc_pp_gpu(const sycl::nd_item<1>& item_ct1, real_t* g_result, const PrimitiveShell* g_pshell_aux, const real_t* d_auxiliary_cgto_normalization_factors, ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs, const double* g_upper_bound_factors, const double schwarz_screening_threshold, int num_auxiliary_basis, const double* g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                const size_t2 ab = index1to2(idx, true);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                // printf("[p|p] %d: %d %d\n", threadIdx.x, (int)primitive_index_a, (int)primitive_index_b);

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[3];
                getIncrementalBoys(2, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 1, 1) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);
                #include "../src/integral_RI/int2c2e/orig_pp.txt"
        }
}

/*
SYCL_EXTERNAL void
calc_pd_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (p|d) */
/*
DPCT1110:98: The total declared local variable size in device function
calc_pd_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_pd_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                size_t2 ab = index1to2(idx, false, shell_s1.count);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                // printf("[p|d] %d: %d %d\n", threadIdx.x, (int)primitive_index_a, (int)primitive_index_b);

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[4];
                getIncrementalBoys(3, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 1, 2) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_pd.txt"
        }
}


/*
SYCL_EXTERNAL void
calc_pf_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (p|f) */
/*
DPCT1110:99: The total declared local variable size in device function
calc_pf_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_pf_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                size_t2 ab = index1to2(idx, false, shell_s1.count);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[5];
                getIncrementalBoys(4, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);

                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 1, 3) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_pf.txt"
        }
}


/*
SYCL_EXTERNAL void
calc_dd_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (d|d) */
/*
DPCT1110:100: The total declared local variable size in device function
calc_dd_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_dd_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                const size_t2 ab = index1to2(idx, true);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                // printf("[d|d] %d: %d %d\n", threadIdx.x, (int)primitive_index_a, (int)primitive_index_b);

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[5];
                getIncrementalBoys(4, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 2, 2) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_dd.txt"
        }
}

/*
SYCL_EXTERNAL void
calc_df_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (d|f) */
/*
DPCT1110:101: The total declared local variable size in device function
calc_df_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_df_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                size_t2 ab = index1to2(idx, false, shell_s1.count);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[6];
                getIncrementalBoys(5, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 2, 3) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_df.txt"
        }
}


/*
SYCL_EXTERNAL void
calc_ff_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (f|f) */
/*
DPCT1110:102: The total declared local variable size in device function
calc_ff_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_ff_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                const size_t2 ab = index1to2(idx, true);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[7];
                getIncrementalBoys(6, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 3, 3) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_ff.txt"
        }
}



#if defined(COMPUTE_G_AUX)
/*
SYCL_EXTERNAL void
calc_sg_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (s|g) */
/*
DPCT1110:6: The total declared local variable size in device function
calc_sg_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_sg_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();
//        uint64_t idx = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
//                       item_ct1.get_local_id(2);

        if(idx < num_shell_pairs){
                size_t2 ab = index1to2(idx, false, shell_s1.count);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[5];
                getIncrementalBoys(4, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 0, 4) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_sg.txt"
        }
}

/*
SYCL_EXTERNAL void
calc_pg_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (p|g) */
/*
DPCT1110:7: The total declared local variable size in device function
calc_pg_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_pg_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                size_t2 ab = index1to2(idx, false, shell_s1.count);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[6];
                getIncrementalBoys(5, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 1, 4) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_pg.txt"
        }
}

/*
SYCL_EXTERNAL void
calc_dg_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (d|g) */
/*
DPCT1110:8: The total declared local variable size in device function
calc_dg_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_dg_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                size_t2 ab = index1to2(idx, false, shell_s1.count);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[7];
                getIncrementalBoys(6, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 2, 4) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_dg.txt"
        }
}

/*
SYCL_EXTERNAL void
calc_fg_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (f|g) */
/*
DPCT1110:9: The total declared local variable size in device function
calc_fg_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_fg_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                size_t2 ab = index1to2(idx, false, shell_s1.count);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[8];
                getIncrementalBoys(7, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 3, 4) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_fg.txt"
        }
}

/*
SYCL_EXTERNAL void
calc_gg_gpu(real_t *g_result, const PrimitiveShell *g_pshell_aux,
            const real_t *d_auxiliary_cgto_normalization_factors,
            ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs,
            const double *g_upper_bound_factors,
            const double schwarz_screening_threshold, int num_auxiliary_basis,
            const double *g_boys_grid);
*/
/* (g|g) */
/*
DPCT1110:10: The total declared local variable size in device function
calc_gg_gpu exceeds 128 bytes and may cause high register pressure. Consult with
your hardware vendor to find the total register size available and adjust the
code, or use smaller sub-group size to avoid high register pressure.
*/
inline void calc_gg_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {
//        auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
        const size_t idx = item_ct1.get_global_linear_id();

        if(idx < num_shell_pairs){
                const size_t2 ab = index1to2(idx, true);
        const size_t primitive_index_a = ab.x+shell_s0.start_index;
        const size_t primitive_index_b = ab.y+shell_s1.start_index;
        // screening (suzuki)
            if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;

        const PrimitiveShell *a = &g_pshell_aux[primitive_index_a];
        const PrimitiveShell *b = &g_pshell_aux[primitive_index_b];

                double sum_exponent = a->exponent + b->exponent;

                double Rab[3] = {(a->coordinate.x - b->coordinate.x), (a->coordinate.y - b->coordinate.y), (a->coordinate.z - b->coordinate.z)};

                double Boys[9];
                getIncrementalBoys(8, a->exponent*b->exponent/sum_exponent * ((Rab[0])*(Rab[0]) + (Rab[1])*(Rab[1]) + (Rab[2])*(Rab[2])), g_boys_grid, Boys);
                double coefAndNorm =
                    a->coefficient * b->coefficient *
                    calcNormsWOFact2_2center(a->exponent, b->exponent, 4, 4) *
                    TWO_TIMES_PI_TO_THE_2_POINT_5_TH_POWER /
                    (a->exponent * b->exponent * sycl::sqrt(sum_exponent));
                bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);

                #include "../src/integral_RI/int2c2e/orig_gg.txt"
        }
}

#else
inline void calc_sg_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {}

inline void calc_pg_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {}

inline void calc_dg_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {}

inline void calc_fg_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {}

inline void calc_gg_gpu(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                 const real_t *d_auxiliary_cgto_normalization_factors,
                 ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                 int num_shell_pairs, const double *g_upper_bound_factors,
                 const double schwarz_screening_threshold,
                 int num_auxiliary_basis, const double *g_boys_grid) {}


#endif

/*
DPCT1110:103: The total declared local variable size in device function
MD_int2c2e_1T1SP exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
inline void MD_int2c2e_1T1SP(const sycl::nd_item<1>& item_ct1, real_t *g_result, const PrimitiveShell *g_pshell_aux,
                      const real_t *d_auxiliary_cgto_normalization_factors,
                      ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
                      int num_shell_pairs, const double *g_upper_bound_factors,
                      const double schwarz_screening_threshold,
                      int num_auxiliary_basis, const double *g_boys_grid){
//                      dpct::accessor<int, dpct::constant, 3> loop_to_ang_RI,
//                      dpct::accessor<int, dpct::constant, 2> tuv_list,
//                      double (*MD_EtArray[])(double, double, double, double,
//                                             double) *
//                          *MD_EtArray) {
//auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
{
    // 通し番号indexの計算
//    const size_t id = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
//                      item_ct1.get_local_id(2);
    const size_t id = item_ct1.get_global_linear_id();

    if (id >= num_shell_pairs) return;

    const double size_Rmid=1377;

    //使い捨ての中間体R_mid
    double R_mid[3*1377];

    //解を格納する配列R
    double R[2925];

    //thread内で結果を保持するメモリ
    double thread_val=0.0;

        size_t2 ab = index1to2(id, (shell_s0.start_index == shell_s1.start_index), shell_s1.count);
    // Obtain primitive shells [ab|c]
    const size_t primitive_index_a = ab.x + shell_s0.start_index;
    const size_t primitive_index_b = ab.y + shell_s1.start_index;

        // screening
        if (g_upper_bound_factors[primitive_index_a] * g_upper_bound_factors[primitive_index_b] < schwarz_screening_threshold) return;


    const PrimitiveShell a = g_pshell_aux[primitive_index_a];
    const PrimitiveShell b = g_pshell_aux[primitive_index_b];





    // Obtain basis index (ij|k)
    const size_t size_a = a.basis_index;
    const size_t size_b = b.basis_index;

    bool is_prim_id_not_equal = (primitive_index_a != primitive_index_b);


    //使用データを取得，レジスタに書き込み

    //指数部
    const double alpha = a.exponent;
    const double beta  = b.exponent;
    const double xi = alpha * beta / (alpha + beta);

    //係数部
    const double coef_a = a.coefficient;
    const double coef_b = b.coefficient;


    //座標
    const double pos_A[3] = {a.coordinate.x, a.coordinate.y, a.coordinate.z};
    const double pos_B[3] = {b.coordinate.x, b.coordinate.y, b.coordinate.z};


    //角運動量の総和
    const int orbital_A = a.shell_type;
    const int orbital_B = b.shell_type;


    //軌道間距離の二乗
    const double dist = ((pos_A[0]-pos_B[0])*(pos_A[0]-pos_B[0]) + (pos_A[1]-pos_B[1])*(pos_A[1]-pos_B[1]) + (pos_A[2]-pos_B[2])*(pos_A[2]-pos_B[2]));


    const int K = orbital_A + orbital_B;

    double Boys[25];
    getIncrementalBoys(K, xi*dist, g_boys_grid, Boys);

    //Boys関数の値を計算(Single)
    for(int i=0; i <= K; i++){
        Boys[i] *= (right2left_binary_woif((-2*xi), i));
    }

    //各ERIを計算
    //事前計算⇒実際のERI計算の順に実行
    //p軌道の場合lmn_aが0:px, 1:py, 2:pz軌道のように対応付け
    //d以上はconstant配列のloop_to_angを参照



    double Norm_A, Norm_B;
    double Norm;

    int t,u,v;
    int t_max;
    int u_max;
    int v_max;
    int tau_max;
    int nu_max;
    int phi_max;


    // 方位量子数l,m,nの値をループ変数から導出
    for(int lmn_a=0; lmn_a<comb_max(orbital_A); lmn_a++){
        int l1=loop_to_ang[orbital_A][lmn_a][0]; int m1=loop_to_ang[orbital_A][lmn_a][1]; int n1=loop_to_ang[orbital_A][lmn_a][2];
        Norm_A = calcNorm(alpha, l1, m1, n1);


        for(int lmn_b=0; lmn_b<comb_max(orbital_B); lmn_b++){
            int l2=loop_to_ang[orbital_B][lmn_b][0]; int m2=loop_to_ang[orbital_B][lmn_b][1]; int n2=loop_to_ang[orbital_B][lmn_b][2];
            Norm_B = calcNorm(beta, l2, m2, n2);


                        Norm = Norm_A * Norm_B;
                        // 前回のループの計算結果をクリア
                        thread_val=0.0;
                        // 事前計算部
                        //初期値：Boysとして計算済
                        //Step 0: Boys関数評価
                        R[0]=Boys[0];
                        for(int i=0; i <= K; i++){
                                R_mid[i]=Boys[i];
                        }

                        // ループ変数の設定
                        t_max = l1+1;
                        u_max = m1+1;
                        v_max = n1+1;
                        tau_max = l2+1;
                        nu_max = m2+1;
                        phi_max = n2+1;

                        for(int k=1; k <= K; k++){//Step 1~Kの計算
                                // t+u+v=kとなる全ペアに対して適切な計算
                                // 0~K-kまでそれぞれ必要⇒ループでやる


                                for(int z=0; z<=(K+1)*comb_max(k); z++){

                                        int i = z/comb_max(k);

                                        if(i <= K-k){
                                                t=tuv_list[(k*(k+1)*(k+2))/6 + z%comb_max(k)][0];
                                                u=tuv_list[(k*(k+1)*(k+2))/6 + z%comb_max(k)][1];
                                                v=tuv_list[(k*(k+1)*(k+2))/6 + z%comb_max(k)][2];

                                                if((t <= (t_max+tau_max-2)) && (u <= (u_max+nu_max-2)) && (v <= (v_max+phi_max-2))){
                                                        if(t >= 1){
                                                                R_mid[calc_Idx_Rmid(k,u,v,i,comb_max(k),size_Rmid)] = (pos_A[0] - pos_B[0])*R_mid[calc_Idx_Rmid(k-1,u,v,i+1,comb_max(k-1),size_Rmid)] + (t-1)*R_mid[calc_Idx_Rmid(k-2,u,v,i+1,comb_max(k-2),size_Rmid)];
                                                        }
                                                        else if(u >= 1){
                                                                R_mid[calc_Idx_Rmid(k,u,v,i,comb_max(k),size_Rmid)] = (pos_A[1] - pos_B[1])*R_mid[calc_Idx_Rmid(k-1,u-1,v,i+1,comb_max(k-1),size_Rmid)] + (u-1)*R_mid[calc_Idx_Rmid(k-2,u-2,v,i+1,comb_max(k-2),size_Rmid)];
                                                        }
                                                        else{
                                                                R_mid[calc_Idx_Rmid(k,u,v,i,comb_max(k),size_Rmid)] = (pos_A[2] - pos_B[2])*R_mid[calc_Idx_Rmid(k-1,u,v-1,i+1,comb_max(k-1),size_Rmid)] + (v-1)*R_mid[calc_Idx_Rmid(k-2,u,v-2,i+1,comb_max(k-2),size_Rmid)];
                                                        }
                                                }
                                        }
                                }//step kの全計算が終了


                                        //必要な結果を配列Rに書き込み
                                        for(int i=0; i<=comb_max(k); i++){
                                                R[static_cast<int>(k*(k+1)*(k+2)/6) + i] = R_mid[(k%3)*static_cast<int>(size_Rmid) + i];
                                        }

                                }
                                //事前計算完了


                                // ERI計算部
                                double my_val = 0.0;
                                // ERI計算部
                                double Et, Eu, Ev, Etau, Enu, Ephi;
                                for(int t=0; t<l1+1; t++){
                                        Et = MD_Et_NonRecursion(l1, 0, t, alpha,
                                                                0.0, 0.0);
                                        for(int u=0; u<m1+1; u++){
                                                Eu = MD_Et_NonRecursion(
                                                    m1, 0, u, alpha, 0.0, 0.0);
                                                for(int v=0; v<n1+1; v++){
                                                        Ev = MD_Et_NonRecursion(
                                                            n1, 0, v, alpha,
                                                            0.0, 0.0);
                                                        for(int tau=0; tau<l2+1; tau++){
                                                                Etau = MD_Et_NonRecursion(
                                                                    l2, 0, tau,
                                                                    beta, 0.0,
                                                                    0.0);
                                                                for(int nu=0; nu<m2+1; nu++){
                                                                        Enu = MD_Et_NonRecursion(
                                                                            m2,
                                                                            0,
                                                                            nu,
                                                                            beta,
                                                                            0.0,
                                                                            0.0);
                                                                        for(int phi=0; phi<n2+1; phi++){
                                                                                Ephi = MD_Et_NonRecursion(
                                                                                    n2,
                                                                                    0,
                                                                                    phi,
                                                                                    beta,
                                                                                    0.0,
                                                                                    0.0);
                                                                                int k=t+u+v+tau+nu+phi;
                                                                                my_val +=  Et * Eu * Ev * Etau * Enu * Ephi * (1 - 2*((tau+nu+phi)&1)) * R[k*(k+1)*(k+2)/6 + calc_Idx_Rmid(k,u+nu,v+phi,0,0,0)];
                                                                                // my_val +=  Et * Eu * Ev * Etau * Enu * Ephi * (1 - 2*((tau+nu+phi)&1)) * R_GPU_Recursion(0, t+tau, u+nu, v+phi, P, Q, Boys);
                                                                        }
                                                                }
                                                        }
                                                }
                                        }
                                }
                                thread_val = my_val * 2 * M_PI_2_5 /
                                             (alpha * beta *
                                              sycl::sqrt((alpha + beta))) *
                                             coef_a * coef_b;

                                // 書き込み部

                                // Global Memoryへ書き込み
                                // 汎用カーネルでは全要素判定(case1)
                                addToResult_2center(
                                        Norm*thread_val,
                                        g_result,
                                        size_a+lmn_a, size_b+lmn_b,
                                        num_auxiliary_basis,
                                        is_prim_id_not_equal,
                                        d_auxiliary_cgto_normalization_factors
                                );

            }
        }
    }
    return;
}

//SYCL_EXTERNAL
//void Rys_int2c2e(const sycl::nd_item<1>& item_ct1, real_t* g_result, const PrimitiveShell* g_pshell_aux, const real_t* d_auxiliary_cgto_normalization_factors, ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, int num_shell_pairs, const double* g_upper_bound_factors, const double schwarz_screening_threshold, int num_auxiliary_basis, const double* g_boys_grid);

// --- VRR for 2-center: I(a) only, no ket ---
// For 2-center (A|B), both are single functions.
// VRR builds I(a_total) where a_total = la + lb.
// Then TRR splits into I(la, lb).
//
// But actually, (A|B) has the same structure as a 4-center ERI
// with the bra being function A and ket being function B.
// rho = alpha*beta/(alpha+beta), T = rho * |A-B|^2
// VRR builds I(a, c) where a = 0..la, c = 0..lb
inline 
void vrr_1d_2c(int a_max, int c_max,
               double C00, double D00,
               double B10, double B01, double B00,
               double* __restrict__ I) {
    const int cs = c_max + 1;
    I[0] = 1.0;
    if (a_max > 0) {
        I[cs] = C00;
        for (int a = 1; a < a_max; a++)
            I[(a+1)*cs] = C00*I[a*cs] + a*B10*I[(a-1)*cs];
    }
    for (int c = 0; c < c_max; c++) {
        double cB01 = c * B01;
        I[c+1] = D00*I[c] + ((c > 0) ? cB01*I[c-1] : 0.0);
        for (int a = 1; a <= a_max; a++)
            I[a*cs+c+1] = D00*I[a*cs+c]
                        + ((c > 0) ? cB01*I[a*cs+c-1] : 0.0)
                        + a*B00*I[(a-1)*cs+c];
    }
}

// ============================================================
//  Rys 2-center ERI kernel: (A|B) over auxiliary basis
//
//  Structure mirrors MD_int2c2e_1T1SP:
//  - Each function is a single Gaussian (no bra/ket pairing)
//  - A at alpha, center A_pos; B at beta, center B_pos
//  - rho = alpha*beta/(alpha+beta), T = rho*|A-B|^2
//  - No TRR needed: VRR directly builds I(la, lb) using
//    "bra" = A, "ket" = B
// ============================================================
inline
void Rys_int2c2e(const sycl::nd_item<1>& item,
    real_t* g_result,
    const PrimitiveShell* g_pshell_aux,
    const real_t* d_auxiliary_cgto_normalization_factors,
    ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
    int num_shell_pairs,
    const double* g_upper_bound_factors,
    const double schwarz_screening_threshold,
    int num_auxiliary_basis,
    const double* g_boys_grid)
{
    const size_t id = item.get_global_linear_id(); 
    if (id >= num_shell_pairs) return;

    // Thread mapping (same as MD_int2c2e_1T1SP)
    size_t2 ab = index1to2(id, (shell_s0.start_index == shell_s1.start_index), shell_s1.count);
    const size_t pidx_a = ab.x + shell_s0.start_index;
    const size_t pidx_b = ab.y + shell_s1.start_index;

    // Screening
    if (g_upper_bound_factors[pidx_a] * g_upper_bound_factors[pidx_b]
        < schwarz_screening_threshold) return;

    const PrimitiveShell sa = g_pshell_aux[pidx_a];
    const PrimitiveShell sb = g_pshell_aux[pidx_b];

    const size_t base_a = sa.basis_index, base_b = sb.basis_index;
    const bool is_prim_id_not_equal = (pidx_a != pidx_b);

    const double alpha = sa.exponent, beta = sb.exponent;
    const double rho = alpha * beta / (alpha + beta);

    const double Ax = sa.coordinate.x, Ay = sa.coordinate.y, Az = sa.coordinate.z;
    const double Bx = sb.coordinate.x, By = sb.coordinate.y, Bz = sb.coordinate.z;

    const double ABx = Ax-Bx, ABy = Ay-By, ABz = Az-Bz;
    const double AB2 = ABx*ABx + ABy*ABy + ABz*ABz;
    const double T = rho * AB2;

    const int la = sa.shell_type, lb = sb.shell_type;
    const int L = la + lb;

    // Prefactor: 2*pi^(5/2) / (alpha*beta*sqrt(alpha+beta))
    // No K_AB/K_CD pairing exponential: both functions are single Gaussians
    // The overlap factor is implicit in the Rys quadrature via VRR
    const double prefactor = 2.0 * M_PI_2_5 /
                             (alpha * beta * sycl::sqrt(alpha + beta)) *
                             sa.coefficient * sb.coefficient;

    // Rys roots/weights
    const int N = L / 2 + 1;
    double rys_roots[9], rys_weights[9];
    computeRysRootsAndWeights(N, T, g_boys_grid, rys_roots, rys_weights);

    // VRR dimensions: a = 0..la, c = 0..lb (no TRR needed)
    const int cs = lb + 1;
    double Ix[81], Iy[81], Iz[81]; // max (4+1)*(4+1) = 25 for g-shell

    const int na = comb_max(la), nb = comb_max(lb);

    // Component loop
    for (int ia = 0; ia < na; ia++) {
        const int ax = loop_to_ang[la][ia][0], ay = loop_to_ang[la][ia][1], az = loop_to_ang[la][ia][2];
        const double Norm_A = calcNorm(alpha, ax, ay, az);

        for (int ib = 0; ib < nb; ib++) {
            const int bx = loop_to_ang[lb][ib][0], by = loop_to_ang[lb][ib][1], bz = loop_to_ang[lb][ib][2];
            const double Norm_B = calcNorm(beta, bx, by, bz);

            double eri_value = 0.0;

            for (int n = 0; n < N; n++) {
                const double t2 = rys_roots[n];
                const double wn = rys_weights[n];
                const double u = rho * t2;
                const double u_over_a = u / alpha;
                const double u_over_b = u / beta;

                const double B00 = t2 / (2.0*(alpha + beta));
                const double B10 = (1.0 - u_over_a) / (2.0*alpha);
                const double B01 = (1.0 - u_over_b) / (2.0*beta);

                // For 2-center: "P" is a dummy (single function A)
                // C00 = u_over_a * (B - A)  [shift from A toward B]
                // D00 = u_over_b * (A - B)  [shift from B toward A]
                const double C00x = u_over_a * (Bx - Ax);
                const double C00y = u_over_a * (By - Ay);
                const double C00z = u_over_a * (Bz - Az);
                const double D00x = u_over_b * (Ax - Bx);
                const double D00y = u_over_b * (Ay - By);
                const double D00z = u_over_b * (Az - Bz);

                vrr_1d_2c(la, lb, C00x, D00x, B10, B01, B00, Ix);
                vrr_1d_2c(la, lb, C00y, D00y, B10, B01, B00, Iy);
                vrr_1d_2c(la, lb, C00z, D00z, B10, B01, B00, Iz);

                // Direct access: I(ax, bx) from VRR
                double Ix_val = Ix[ax * cs + bx];
                double Iy_val = Iy[ay * cs + by];
                double Iz_val = Iz[az * cs + bz];

                eri_value += wn * Ix_val * Iy_val * Iz_val;
            }

            addToResult_2center(
                Norm_A * Norm_B * prefactor * eri_value,
                g_result,
                base_a + ia, base_b + ib,
                num_auxiliary_basis,
                is_prim_id_not_equal,
                d_auxiliary_cgto_normalization_factors);
        }
    }
}


    
SYCL_EXTERNAL
inline void launch_2center_kernel(const sycl::nd_item<1>& item_ct1, int a, int b,
                                  real_t* out,
                                  const PrimitiveShell* primitives,
                                  const real_t* coord,
                                  ShellTypeInfo a_info,
                                  ShellTypeInfo b_info,
                                  int num_shell_pairs,
                                  const double *g_u_b_factors,
                                  const double schwarz_scrn_th,
                                  int num_auxiliary_basis,
                                  const real_t* boys_table)
{
    constexpr int N = N_ORBITAL_TYPE_AUX;

    // Fallback to Rys quadrature for shell types beyond specialized kernels
    if (a >= N || b >= N) {
        Rys_int2c2e(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs, g_u_b_factors, schwarz_scrn_th, b, boys_table);
        return;
    }
#if !defined(COMPUTE_G_AUX)
    if (a >= 4 || b >= 4) {
        // printf("Caution: calling generic int2c2e kernel.\n");
//        MD_int2c2e_1T1SP(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs, g_u_b_factors, schwarz_scrn_th, b, boys_table);
        Rys_int2c2e(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs, g_u_b_factors, schwarz_scrn_th, b, boys_table);
        return;
     }
#endif

        int index = a * N - (a * (a - 1)) / 2 + (b - a);  // 上三角インデックス

        switch (index) {
            case 0:  calc_ss_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 1:  calc_sp_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 2:  calc_sd_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 3:  calc_sf_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 4:  calc_sg_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 5:  calc_pp_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 6:  calc_pd_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 7:  calc_pf_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 8:  calc_pg_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 9:  calc_dd_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 10: calc_df_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 11: calc_dg_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 12: calc_ff_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 13: calc_fg_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            case 14: calc_gg_gpu(item_ct1, out, primitives, coord, a_info, b_info, num_shell_pairs,
                     g_u_b_factors, schwarz_scrn_th, num_auxiliary_basis, boys_table); break;
            default: ;
//                throw std::runtime_error("Invalid 2center index.");
        }
//    } else {
//        throw std::runtime_error("Invalid call for 2center eri.");
}
} // namespace gansu::gpu
 
 #endif
