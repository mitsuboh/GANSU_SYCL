# 
# GANSU: GPU Accelerated Numerical Simulation Utility
# 
# Copyright (c) 2025-2026, Hiroshima University and Fujitsu Limited
# All rights reserved.
# 
# This software is licensed under the BSD 3-Clause License.
# You may obtain a copy of the license in the LICENSE file
# located in the root directory of this source tree or at:
# https://opensource.org/licenses/BSD-3-Clause
#  
# SPDX-License-Identifier: BSD-3-Clause
# 
cmake_minimum_required(VERSION 3.31)
project(GANSU LANGUAGES CXX)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ENABLE_GPU "Build with SYCL GPU support" ON)
option(ENABLE_MULTI_GPU "Build with multi-GPU support (requires NCCL)" OFF)

# SYCL を有効化
#add_compile_options(-fsycl -g -O0)
add_compile_options(-g -O0)

if(ENABLE_GPU)
    add_link_options(-fsycl)
else()
    add_compile_definitions(GANSU_CPU_ONLY)
endif()

# --- Include directories ---
include_directories(include_sycl /usr/include/eigen3)

# Uncomment the following line if f- or g-orbital basis functions are present.
# add_definitions(-DENABLE_F_INT1E)
# add_definitions(-DENABLE_G_INT1E)
# add_definitions(-DINT1E_MAX_L=4)

# --- 静的ライブラリ ---
add_library(int1e STATIC src_sycl/int1e.dp.cpp)
add_library(int2e STATIC src_sycl/int2e.dp.cpp)
add_library(int2e_hash STATIC src_sycl/int2e_hash.dp.cpp)
add_library(int2c2e STATIC src_sycl/int2c2e.dp.cpp)
add_library(int3c2e STATIC src_sycl/int3c2e.dp.cpp)
add_library(int2e_direct STATIC src_sycl/int2e_direct.dp.cpp)
add_library(rys_eri STATIC src_sycl/rys_eri.dp.cpp)
add_library(rys_eri_direct STATIC src_sycl/rys_eri_direct.dp.cpp)
add_library(rys_eri_mp2 STATIC src_sycl/rys_eri_mp2.dp.cpp)
add_library(rys_int3c2e STATIC src_sycl/rys_int3c2e.dp.cpp)
add_library(rys_int2c2e STATIC src_sycl/rys_int2c2e.dp.cpp)
add_library(grad_w STATIC src_sycl/grad/grad_w.dp.cpp)
add_library(grad_s STATIC src_sycl/grad/grad_s.dp.cpp)
add_library(grad_k STATIC src_sycl/grad/grad_k.dp.cpp)
add_library(grad_v STATIC src_sycl/grad/grad_v.dp.cpp)
add_library(grad_g STATIC src_sycl/grad/grad_g.dp.cpp)
add_library(rys_grad_g STATIC src_sycl/grad/rys_grad_g.dp.cpp)
add_library(rys_hessian_g STATIC src_sycl/grad/rys_hessian_g.dp.cpp)
add_library(hessian_s STATIC src_sycl/grad/hessian_s.dp.cpp)
add_library(hessian_k STATIC src_sycl/grad/hessian_k.dp.cpp)
add_library(hessian_v STATIC src_sycl/grad/hessian_v.dp.cpp)
add_library(hessian_w STATIC src_sycl/grad/hessian_w.dp.cpp)


if(ENABLE_GPU)
# ここで「SYCL コンパイル」をターゲット単位で指定
target_compile_options(int1e PRIVATE -fsycl)
target_compile_options(int2e PRIVATE -fsycl)
target_compile_options(int2e_hash PRIVATE -fsycl)
target_compile_options(int2c2e PRIVATE -fsycl)
target_compile_options(int3c2e PRIVATE -fsycl)
target_compile_options(int2e_direct PRIVATE -fsycl)
target_compile_options(rys_eri PRIVATE -fsycl)
target_compile_options(rys_eri_direct PRIVATE -fsycl)
target_compile_options(rys_eri_mp2 PRIVATE -fsycl)
target_compile_options(rys_int3c2e PRIVATE -fsycl)
target_compile_options(rys_int2c2e PRIVATE -fsycl)
target_compile_options(grad_w PRIVATE -fsycl)
target_compile_options(grad_s PRIVATE -fsycl)
target_compile_options(grad_k PRIVATE -fsycl)
target_compile_options(grad_v PRIVATE -fsycl)
target_compile_options(grad_g PRIVATE -fsycl)
target_compile_options(rys_grad_g PRIVATE -fsycl)
target_compile_options(rys_hessian_g PRIVATE -fsycl)
target_compile_options(hessian_s PRIVATE -fsycl)
target_compile_options(hessian_k PRIVATE -fsycl)
target_compile_options(hessian_v PRIVATE -fsycl)
target_compile_options(hessian_w PRIVATE -fsycl)
endif()

# --- oneAPI MKL ---
find_package(MKL CONFIG REQUIRED)

# --- GANSU ライブラリ ---
set(SOURCES
    src_sycl/basis_set.cpp
    src_sycl/parseXYZ.cpp
    src_sycl/hf.dp.cpp
    src_sycl/rhf.dp.cpp
    src_sycl/uhf.dp.cpp
    src_sycl/rohf.dp.cpp
    src_sycl/gpu_manager.dp.cpp
    src_sycl/gpu_kernels.dp.cpp
    src_sycl/profiler.dp.cpp
    src_sycl/parameter_manager.cpp
    src_sycl/eri.dp.cpp
    src_sycl/eri_ri.dp.cpp
    src_sycl/eri_ri_posthf.dp.cpp
    src_sycl/eri_stored.dp.cpp
    src_sycl/eri_stored_fci.dp.cpp
    src_sycl/eri_stored_cis.dp.cpp
    src_sycl/cis_operator.dp.cpp
    src_sycl/cis_operator_ri.dp.cpp
    src_sycl/cis_operator_jk.dp.cpp
    src_sycl/hash_half_transform.dp.cpp
    src_sycl/half_transform_mp3.dp.cpp
    src_sycl/eri_ri_hash.dp.cpp
    src_sycl/eri_stored_adc2.dp.cpp
    src_sycl/adc2_operator.dp.cpp
    src_sycl/adc2_full_operator.dp.cpp
    src_sycl/adc2x_operator.dp.cpp
    src_sycl/eri_stored_adc2x.dp.cpp
    src_sycl/eom_mp2_operator.dp.cpp
    src_sycl/eom_mp2_schur_operator.dp.cpp
    src_sycl/eri_stored_eom_mp2.dp.cpp
    src_sycl/ccsd_lambda.dp.cpp
    src_sycl/ccsd_lambda_gpu.dp.cpp
    src_sycl/progress.dp.cpp
    src_sycl/cc2_solver.dp.cpp
    src_sycl/eom_cc2_operator.dp.cpp
    src_sycl/eri_stored_cc2.dp.cpp
    src_sycl/eom_cc2_operator.dp.cpp
    src_sycl/eri_stored_eom_cc2.dp.cpp
    src_sycl/eom_ccsd_operator.dp.cpp
    src_sycl/eri_stored_eom_ccsd.dp.cpp
    src_sycl/oscillator_strength.dp.cpp
    src_sycl/eri_stored_mp4.dp.cpp
    src_sycl/cphf_solver.dp.cpp
    src_sycl/eri_stored_ump.dp.cpp
    src_sycl/davidson_solver.dp.cpp
    src_sycl/fci.dp.cpp
    src_sycl/test_operators.dp.cpp
    src_sycl/utils.cpp
    src_sycl/ecp_integrals.cpp
    src_sycl/ecp_integrals_gpu.dp.cpp
    src_sycl/sos_laplace_adc2_operator.dp.cpp
    src_sycl/ri_adc2_schur_operator.dp.cpp
    src_sycl/ri_adc2_schur_distributed_operator.dp.cpp
    src_sycl/sos_laplace_adc2_distributed_operator.dp.cpp
    src_sycl/multi_gpu_manager.dp.cpp
    src_sycl/eri_ri_distributed.dp.cpp
)

add_library(gansu STATIC ${SOURCES})
set_target_properties(gansu PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)
target_compile_definitions(gansu PRIVATE PROFILE_ENABLED CONSOLE_COLOR_ENABLED)
if(ENABLE_GPU)
target_compile_options(gansu PRIVATE -fsycl)
endif()

# target_link_libraries(gansu PRIVATE int1e int2e int2c2e int3c2e MKL::MKL_SYCL)
target_link_libraries(gansu PRIVATE int1e int2e int2e_hash int2c2e int3c2e int2e_direct
        rys_eri
        rys_eri_direct
        rys_eri_mp2
        MKL::MKL_SYCL
        rys_int3c2e
        rys_int2c2e
        grad_w
        grad_s
        grad_k
        grad_v
        grad_g
        rys_grad_g
        rys_hessian_g
        hessian_s
        hessian_k
        hessian_v
        hessian_w
        )

if(ENABLE_GPU)
#    target_link_libraries(gansu cublas cusolver ${CUDA_LIBRARIES})
    # Delay-load cuBLAS/cuSOLVER DLLs (Windows only) so binary runs without GPU
#    if(WIN32)
#        target_link_options(gansu PUBLIC /DELAYLOAD:cublas64_12.dll /DELAYLOAD:cusolver64_11.dll)
#        target_link_libraries(gansu delayimp)
#    endif()
    # Multi-GPU support (NCCL)
    if(ENABLE_MULTI_GPU)
        find_library(NCCL_LIBRARY nccl HINTS ${CUDAToolkit_LIBRARY_DIR} ${CUDA_TOOLKIT_ROOT_DIR}/lib64)
        if(NCCL_LIBRARY)
            target_compile_definitions(gansu PUBLIC GANSU_MULTI_GPU)
            target_link_libraries(gansu ${NCCL_LIBRARY})
            message(STATUS "Multi-GPU enabled: NCCL found at ${NCCL_LIBRARY}")
        else()
            message(WARNING "ENABLE_MULTI_GPU is ON but NCCL not found. Multi-GPU disabled.")
        endif()
    endif()
endif()


# ============================================================================
# Shared library for C API / Python binding
# ============================================================================

set(API_SOURCE src_sycl/gansu_api.dp.cpp)

add_library(gansu_shared SHARED ${API_SOURCE})
target_compile_definitions(gansu_shared PRIVATE
    PROFILE_ENABLED
    CONSOLE_COLOR_ENABLED
)

if(ENABLE_GPU)
    target_compile_options(gansu_shared PRIVATE -fsycl)
endif()

target_link_libraries(gansu_shared
    gansu
)

set_target_properties(gansu_shared PROPERTIES
    OUTPUT_NAME "gansu"
    POSITION_INDEPENDENT_CODE ON
)

# --- 実行ファイル ---
set(MAIN_SOURCE src_sycl/HF_main.dp.cpp)

add_executable(gansu_cli ${MAIN_SOURCE})
set_target_properties(gansu_cli PROPERTIES OUTPUT_NAME "gansu")
target_compile_definitions(gansu_cli PRIVATE PROFILE_ENABLED)
target_compile_definitions(gansu_cli PRIVATE CONSOLE_COLOR_ENABLED)
if(ENABLE_GPU)
target_compile_options(gansu_cli PRIVATE -fsycl)
endif()
target_link_libraries(gansu_cli gansu)

# Legacy name (backward compatibility)
add_executable(HF_main ${MAIN_SOURCE})
target_compile_definitions(HF_main PRIVATE PROFILE_ENABLED CONSOLE_COLOR_ENABLED)

if(ENABLE_GPU)
target_compile_options(HF_main PRIVATE -fsycl)
endif()

target_link_libraries(HF_main PRIVATE gansu)

# --- TBB が必要なら ---
# find_package(TBB REQUIRED)
# target_link_libraries(gansu PRIVATE TBB::tbb)


# Add test directory (optional, can be enabled/disabled)
option(BUILD_TESTS "Build the test suite" OFF)
if(BUILD_TESTS)
    add_subdirectory(test_sycl)
endif()

# GANSU-UI (Web UI) is maintained as a separate project under ui/.
# To build and run the UI, see ui/README.md.
