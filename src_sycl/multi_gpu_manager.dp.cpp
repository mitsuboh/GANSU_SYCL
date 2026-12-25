/*
 * GANSU: GPU Accelerated Numerical Simulation Utility
 *
 * Copyright (c) 2025-2026, Mitsuru Ikei
 * Copyright (c) 2025-2026, Hiroshima University and Fujitsu Limited
 * All rights reserved.
 *
 * This software is licensed under the BSD 3-Clause License.
 */

#include "multi_gpu_manager.hpp"
#include "gpu_manager.hpp"
#include <iostream>
#include <algorithm>


namespace gansu {

void MultiGpuManager::initialize(int requested_devices) {
    if (initialized_) return;

#ifdef GANSU_CPU_ONLY
    (void)requested_devices;
    num_devices_ = 0;
    initialized_ = true;
    std::cout << "[MultiGPU] CPU-only mode." << std::endl;
#else
    // Enumerate available SYCL GPU devices.
    std::vector<sycl::device> available =
        sycl::device::get_devices( sycl::info::device_type::gpu);

    if (available.empty()) {
        num_devices_ = 0;
        initialized_ = true;

        std::cout << "[MultiGPU] No SYCL GPU devices found." << std::endl;
        return;
    }

    // Determine number of devices.
    int count = requested_devices;

    if (count == -1) count = static_cast<int>(available.size());

    if (count <= 0 || count > static_cast<int>(available.size())) {
        throw std::runtime_error( "MultiGpuManager: invalid number of GPU devices");
    }

    try {
        devices_.reserve(count);
        contexts_.reserve(count);
        compute_queues_.reserve(count);
        comm_queues_.reserve(count);

        for (int d = 0; d < count; ++d) {
            const sycl::device& dev = available[d];

            // Create context.
            if (d == 0 &&
                dev != gpu::GPUHandle::syclqueue().get_device()) {
                throw std::runtime_error(
                    "MultiGpuManager: GPU 0 device mismatch");
            }

            sycl::context ctx = (d == 0)
                    ? gpu::GPUHandle::syclqueue().get_context()
                    : sycl::context(dev);

            // Create compute queue.
            sycl::queue compute_q(ctx, dev, sycl::property_list{ sycl::property::queue::in_order{} });

            // Create communication queue.
            sycl::queue comm_q(ctx, dev, sycl::property_list{ sycl::property::queue::in_order{} });
            devices_.push_back(dev);
            contexts_.push_back(std::move(ctx));
            compute_queues_.push_back(std::move(compute_q));
            comm_queues_.push_back(std::move(comm_q));

            std::cout << "[MultiGPU] GPU " << d << ": " << dev.get_info<
                    sycl::info::device::name>() << std::endl;
        }

        num_devices_ = count;
        initialized_ = true;
        std::cout
            << "[MultiGPU] Initialized: " << num_devices_
            << " device(s)" << std::endl;
    }
    catch (...) {
        // Clean up partially initialized resources.
        compute_queues_.clear();
        comm_queues_.clear();
        contexts_.clear();
        devices_.clear();
        num_devices_ = 0;
        initialized_ = false;
        throw;
    }

#endif
}


void MultiGpuManager::finalize() {

#ifndef GANSU_CPU_ONLY
    // Wait for all compute queues.
    for (auto& q : compute_queues_) {
        try {
            q.wait_and_throw();
        }
        catch (const sycl::exception& e) {
            std::cerr << "[MultiGPU] Compute queue error: " << e.what() << std::endl;
        }
    }

    // Wait for all communication queues.
    for (auto& q : comm_queues_) {
        try {
            q.wait_and_throw();
        }
        catch (const sycl::exception& e) {
            std::cerr << "[MultiGPU] Communication queue error: " << e.what() << std::endl;
        }
    }

    // Release resources.
    compute_queues_.clear();
    comm_queues_.clear();
    contexts_.clear();
    devices_.clear();

#endif

    num_devices_ = 0;
    initialized_ = false;
}


void MultiGpuManager::sync_all() {

#ifndef GANSU_CPU_ONLY
    for (int d = 0; d < num_devices_; ++d) {
        compute_queues_[d].wait_and_throw();
        comm_queues_[d].wait_and_throw();
    }
#endif
}

} // namespace gansu

