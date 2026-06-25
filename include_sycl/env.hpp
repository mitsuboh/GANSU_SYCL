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
 * @file env.hpp
 * @brief Display the environment information (e.g., versions of CUDA, cuBLAS, and cuSOLVER)
 */

#pragma once

#include <iostream>

#ifdef GANSU_CPU_ONLY
#include "cuda_compat.hpp"
#else
#include <sycl/sycl.hpp>
#endif


//#include <mkl.h>


namespace gansu{

/**
 * @brief Display the environment information
 */
inline void display_env_info(){
#ifdef GANSU_CPU_ONLY
    std::cout << "GANSU CPU-only build (no GPU)" << std::endl;
#else
    // SYCL Platform Version
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    auto platform = workq.get_device().get_platform();
    std::cout << "Platform name: " << platform.get_info<sycl::info::platform::name>() << std::endl;
    std::cout << "Platform version: " << platform.get_info<sycl::info::platform::version>() << std::endl;

    // cuBLAS Version
    // MKL Version
/*
    MKLVersion ver;
    mkl_get_version(&ver);
    std::cout << "MKL Version: " << ver.MajorVersion << "." << ver.MinorVersion << "." << ver.UpdateVersion << std::endl ;
*/
#endif
}


} // namespace gansu
