/*
 * GANSU: GPU Accelerated Numerical Simulation Utility
 *
 * Copyright (c) 2025-2026, Mitsuru Ikei
 * Copyright (c) 2025-2026, Hiroshima University and Fujitsu Limited
 * All rights reserved.
 *
 * This software is licensed under the BSD 3-Clause License.
 */

#pragma once

#include <thread>
#include <exception>
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef GANSU_CPU_ONLY
#include <sycl/sycl.hpp>
#endif

namespace gansu {

/**
 * @brief Compute the [start, end) range for a given device
 *        in an auxiliary-axis partition.
 */
inline std::pair<size_t, size_t>
aux_partition(size_t global_size, int num_devices, int device_id) {
    if (num_devices <= 0)
        throw std::invalid_argument("num_devices must be positive");

    if (device_id < 0 || device_id >= num_devices)
        throw std::out_of_range("invalid device_id");

    const size_t ndev = static_cast<size_t>(num_devices);
    const size_t did  = static_cast<size_t>(device_id);

    const size_t base = global_size / ndev;
    const size_t remainder = global_size % ndev;

    const size_t start =
        did * base + std::min(did, remainder);

    const size_t local_size =
        base + (did < remainder ? 1 : 0);

    return {start, start + local_size};
}


class MultiGpuManager {
public:

    static MultiGpuManager& instance() {
        static MultiGpuManager mgr;
        return mgr;
    }

    /**
     * @brief Initialize SYCL GPU resources.
     *
     * Each GPU gets its own:
     *   - sycl::device
     *   - sycl::context
     *   - compute stream (queue)
     *   - communication stream (queue)
     *
     * num_devices = -1 means all available GPU devices.
     */
    void initialize(int num_devices = -1);

    /**
     * @brief Finalize and release all resources.
     */
    void finalize();


    /// Number of active GPU devices.
    int num_devices() const { return num_devices_; }

    /// Whether multiple GPUs are active.
    bool is_distributed() const { return num_devices_ > 1; }


#ifndef GANSU_CPU_ONLY

    /// SYCL device for GPU d.
    const sycl::device& device(int d) const { return devices_.at(d); }

    /// SYCL context for GPU d.
    const sycl::context& context(int d) const { return contexts_.at(d); }

    /// Compute queue for GPU d.
    sycl::queue& compute_stream(int d) { return compute_queues_.at(d); }
    const sycl::queue& compute_stream(int d) const { return compute_queues_.at(d); }

    /// Communication queue for GPU d.
    sycl::queue& comm_stream(int d) { return comm_queues_.at(d); }
    const sycl::queue& comm_stream(int d) const { return comm_queues_.at(d); }

    // GPU ごとのスレッド並列実行
    template <typename Func>
    void parallel_for_devices(Func&& func) {

        std::vector<std::thread> threads;
        std::vector<std::exception_ptr> errors(num_devices_);

        threads.reserve(num_devices_);

        try {
            for (int d = 0; d < num_devices_; ++d) {
                threads.emplace_back([&, d]() {
                    try {
                        func(d, compute_stream(d), comm_stream(d));
                    }
                    catch (...) {
                        errors[d] = std::current_exception();
                    }
                });
            }
        }
        catch (...) {
            for (auto& t : threads) {
                if (t.joinable())
                    t.join();
            }
            throw;
        }
        for (auto& t : threads)
            t.join();
        for (const auto& e : errors) {
            if (e)
                std::rethrow_exception(e);
        }
    }

#endif


    /**
     * @brief Synchronize all GPU queues.
     */
    void sync_all();

    ~MultiGpuManager() { finalize(); }

private:
    MultiGpuManager() = default;
    MultiGpuManager(const MultiGpuManager&) = delete;
    MultiGpuManager& operator=(const MultiGpuManager&) = delete;

    bool initialized_ = false;
    int num_devices_ = 0;

#ifndef GANSU_CPU_ONLY
    std::vector<sycl::device> devices_;
    std::vector<sycl::context> contexts_;

    std::vector<sycl::queue> compute_queues_;
    std::vector<sycl::queue> comm_queues_;
#endif
};

} // namespace gansu

