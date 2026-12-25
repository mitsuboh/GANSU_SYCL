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

#ifdef GANSU_MULTI_GPU

#include "multi_gpu_manager.hpp"
#include <sycl/sycl.hpp>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstddef>
#include <limits>
#include <type_traits>

#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <utility>

namespace detail {

template<typename T>
struct P2PMailbox {
    std::mutex mutex;
    std::condition_variable cv;

    std::map<std::pair<int, int>,
             std::deque<std::vector<T>>> messages;
};

template<typename T>
P2PMailbox<T>& p2p_mailbox()
{
    static P2PMailbox<T> mailbox;
    return mailbox;
}

} // namespace detail

namespace gansu::nccl {

/**
 * @brief AllReduce SUM across all GPUs.
 *
 * All GPU buffers must belong to their corresponding
 * MultiGpuManager device contexts.
 *
 * Supports in-place operation.
 *
 * This implementation uses host memory for reduction.
 * The operation is synchronous.
 *
 * All preceding writes to sendbufs must have completed
 * before calling this function.
 */
template<typename T>
void all_reduce_sum(
    const std::vector<const T*>& sendbufs,
    const std::vector<T*>& recvbufs,
    size_t count)
{
    static_assert(
        std::is_arithmetic_v<T> && !std::is_same_v<T, bool>,
        "AllReduce SUM requires a numeric type"
    );

    auto& mgr = MultiGpuManager::instance();
    const int ndev = mgr.num_devices();

    if (ndev <= 0)
        throw std::runtime_error( "AllReduce: no GPU devices");

    if (sendbufs.size() != static_cast<size_t>(ndev) ||
        recvbufs.size() != static_cast<size_t>(ndev)) {
        throw std::invalid_argument( "AllReduce: invalid buffer count");
    }
    if (count == 0) return;
    if (count > std::numeric_limits<size_t>::max() / sizeof(T))
        throw std::overflow_error("AllReduce: buffer size overflow");
    for (int d = 0; d < ndev; ++d) {
        if (!sendbufs[d] || !recvbufs[d])
            throw std::invalid_argument( "AllReduce: null buffer pointer");
    }

    const size_t bytes = count * sizeof(T);

    std::vector<T> sum(count, T{});
    std::vector<T> tmp(count);

    // ---------------------------------------------
    // Phase 1: Copy partial results to host and sum
    // ---------------------------------------------
    for (int d = 0; d < ndev; ++d) {
        auto& q = mgr.comm_stream(d);

        q.memcpy( tmp.data(), sendbufs[d], bytes).wait_and_throw();
        for (size_t i = 0; i < count; ++i) {
            sum[i] += tmp[i];
        }
    }

    // ---------------------------------------------
    // Phase 2: Broadcast sum to all GPUs
    // ---------------------------------------------
    for (int d = 0; d < ndev; ++d) {
        auto& q = mgr.comm_stream(d);

        q.memcpy(recvbufs[d], sum.data(), bytes).wait_and_throw();
    }
}

/**
 * @brief Broadcast data from root GPU to all GPUs.
 *
 * Uses host memory as an intermediate buffer.
 * This operation is synchronous.
 *
 * All preceding writes to the root buffer must be completed
 * before calling this function.
 */
template<typename T>
void broadcast(const std::vector<T*>& bufs, size_t count, int root)
{
    auto& mgr = MultiGpuManager::instance();
    const int ndev = mgr.num_devices();

    if (ndev <= 0) throw std::runtime_error("Broadcast: no GPU devices");
    if (root < 0 || root >= ndev) throw std::out_of_range("Broadcast: invalid root");
    if (bufs.size() != static_cast<size_t>(ndev))
        throw std::invalid_argument("Broadcast: invalid buffer count");
    if (count == 0) return;
    if (count > std::numeric_limits<size_t>::max() / sizeof(T))
        throw std::overflow_error("Broadcast: buffer size overflow");
    for (int d = 0; d < ndev; ++d) {
        if (!bufs[d]) throw std::invalid_argument("Broadcast: null buffer pointer");
    }
    const size_t bytes = count * sizeof(T);
    std::vector<T> host(count);

    // Root GPU -> Host
    {
        auto& q = mgr.comm_stream(root);
        q.memcpy( host.data(), bufs[root], bytes).wait_and_throw();
    }

    // Host -> Other GPUs
    for (int d = 0; d < ndev; ++d) {
        if (d == root) continue;
        auto& q = mgr.comm_stream(d);
        q.memcpy( bufs[d], host.data(), bytes).wait_and_throw();
    }
}


/**
 * @brief Transfer data between GPUs.
 *
 * Uses host memory for transfers between different GPUs.
 * This operation is synchronous.
 */
template<typename T>
void transfer(const T* sendbuf, int src_device, T* recvbuf, int dst_device, size_t count)
{
    auto& mgr = MultiGpuManager::instance();
    const int ndev = mgr.num_devices();

    if (src_device < 0 || src_device >= ndev ||
        dst_device < 0 || dst_device >= ndev)
        throw std::out_of_range("Transfer: invalid device ID");
    if (count == 0) return;
    if (!sendbuf || !recvbuf)
        throw std::invalid_argument("Transfer: null buffer pointer");
    if (count > std::numeric_limits<size_t>::max() / sizeof(T))
        throw std::overflow_error("Transfer: buffer size overflow");

    const size_t bytes = count * sizeof(T);
    auto& src_q = mgr.comm_stream(src_device);
    auto& dst_q = mgr.comm_stream(dst_device);

    // Same device
    if (src_device == dst_device) {
        if (sendbuf != recvbuf)
            dst_q.memcpy(recvbuf, sendbuf, bytes).wait_and_throw();
        return;
    }

    // Different devices: GPU -> Host -> GPU
    std::vector<T> host(count);
    src_q.memcpy( host.data(), sendbuf, bytes).wait_and_throw();
    dst_q.memcpy( recvbuf, host.data(), bytes).wait_and_throw();
}

/**
 * @brief Point-to-point send.
 */
template<typename T>
void send(const T* sendbuf, size_t count,
          int peer, int device_id, sycl::queue& stream)
{
    static_assert(std::is_trivially_copyable_v<T>);

    if (count == 0) return;

    std::vector<T> host(count);

    stream.wait_and_throw();
    stream.memcpy(host.data(), sendbuf,
                  count * sizeof(T)).wait_and_throw();

    auto& box = detail::p2p_mailbox<T>();

    {
        std::lock_guard<std::mutex> lock(box.mutex);
        box.messages[{device_id, peer}].push_back(
            std::move(host));
    }

    box.cv.notify_all();
}

/**
 * @brief Point-to-point recv.
 */
template<typename T>
void recv(T* recvbuf, size_t count,
          int peer, int device_id, sycl::queue& stream)
{
    static_assert(std::is_trivially_copyable_v<T>);

    if (count == 0) return;

    auto& box = detail::p2p_mailbox<T>();
    std::vector<T> host;

    {
        std::unique_lock<std::mutex> lock(box.mutex);
        const auto key = std::make_pair(peer, device_id);

        box.cv.wait(lock, [&] {
            auto it = box.messages.find(key);
            return it != box.messages.end() &&
                   !it->second.empty();
        });

        auto& messages = box.messages.at(key);

        host = std::move(messages.front());
        messages.pop_front();

        if (messages.empty())
            box.messages.erase(key);
    }

    if (host.size() != count)
        throw std::runtime_error("XCCL recv: count mismatch");

    stream.wait_and_throw();
    stream.memcpy(recvbuf, host.data(),
                  count * sizeof(T)).wait_and_throw();
}

/**
 * @brief Group start for batched NCCL operations.
 */
//inline void group_start() { detail::check(ncclGroupStart(), "ncclGroupStart"); }
//inline void group_end()   { detail::check(ncclGroupEnd(),   "ncclGroupEnd"); }

} // namespace gansu::nccl

#endif // GANSU_MULTI_GPU
