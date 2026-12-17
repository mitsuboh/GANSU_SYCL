#pragma once

#include <sycl/sycl.hpp>

namespace gansu::gpu {

template<typename T>
inline T atomic_add(T* addr, T value) noexcept
{
    sycl::atomic_ref<
        T,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>
        atom(*addr);

    return atom.fetch_add(value);
}

template<typename T>
inline T atomic_add(T* base, int idx, T value) noexcept
{
    return atomic_add(&base[idx], value);
}

template <typename T>
inline T atomic_min(T* addr, T value) noexcept
{
    sycl::atomic_ref<
        T,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>
        atom(*addr);

    return atom.fetch_min(value);
}

template<typename T>
inline T atomic_min(T* base, int idx, T value) noexcept
{
    return atomic_min(&base[idx], value);
}

template <typename T>
inline T atomic_load(const T* addr) noexcept
{
    sycl::atomic_ref<
        T,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>
        atom(const_cast<T&>(*addr));

    return atom.load();
}

template<typename T>
inline T atomic_load(const T* base, int idx) noexcept
{
    return atomic_load(&base[idx]);
}

template <typename T>
inline T atomic_max(T* addr, T value) noexcept
{
    sycl::atomic_ref<
        T,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>
        atom(*addr);

    return atom.fetch_max(value);
}

template <typename T>
inline T atomic_add_local(T* addr, T value) noexcept {
    sycl::atomic_ref<T,
        sycl::memory_order::relaxed,
        sycl::memory_scope::work_group,
        sycl::access::address_space::local_space>
        atom(*addr);

    return atom.fetch_add(value);
}

template <typename T>
inline void atomic_max_fp_local(T* addr, T value) {
    sycl::atomic_ref<
        T,
        sycl::memory_order::relaxed,
        sycl::memory_scope::work_group,
        sycl::access::address_space::local_space>
        atom(*addr);

    T old = atom.load();
    while (old < value &&
           !atom.compare_exchange_strong(old, value)) {}
}

template <typename T>
inline void atomic_max_fp_global(T* addr, T value) {
    sycl::atomic_ref<
        T,
        sycl::memory_order::relaxed,
        sycl::memory_scope::device,
        sycl::access::address_space::global_space>
        atom(*addr);

    T old = atom.load();
    while (old < value &&
           !atom.compare_exchange_strong(old, value)) {}
}

}
