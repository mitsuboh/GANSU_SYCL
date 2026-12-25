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
 * @file device_host_memory.hpp
 * 
 */


#pragma once

#ifdef GANSU_CPU_ONLY
#include "cuda_compat.hpp"
#else
 #include <sycl/sycl.hpp>
#endif
#include <iostream>
#include <stdexcept>
#include <cstring>
#include <mutex>
#include <iomanip>
#include <sstream>
#include <unordered_map>

#include "gpu_manager.hpp"
#include "utils.hpp" // THROW_EXCEPTION

// Forward declaration for gpu_available() — avoids circular include with gpu_manager.hpp
namespace gansu::gpu { bool gpu_available(); }

/**
 * @brief Safe memcpy that works in both GPU and CPU modes.
 *
 * When GPU is not available, device_ptr is actually a host pointer (from calloc),
 * so CUDA's cudaMemcpy would fail. This transparently falls back to std::memcpy.
 *
 * All code should call cudaMemcpy as usual — the macro below redirects it here
 * so no source changes are needed in individual .cu files.
 */
/*
namespace gansu::detail {
    // Store pointers to the real CUDA functions before macro override.
    // In CPU-only builds, these point to the stubs in cuda_compat.hpp.
    inline auto real_cudaMemcpy = ::cudaMemcpy;
    inline auto real_cudaMemcpyAsync = ::cudaMemcpyAsync;
    inline auto real_cudaMemset = ::cudaMemset;
}
*/

/**
 * @brief Safe memcpy/memset that work in both GPU and CPU fallback modes.
 *
 * When GPU is not available, device_ptr is actually a host pointer (from calloc),
 * so CUDA's cudaMemcpy would fail on those addresses. These wrappers transparently
 * fall back to std::memcpy/std::memset.
 *
 * The macros below redirect all existing cudaMemcpy/cudaMemset calls through these
 * wrappers, so no per-file source changes are needed.
 */
inline void gansu_memcpy(void* dst, const void* src, size_t count) {
    if (gansu::gpu::gpu_available()) {
        sycl::queue& workq = gansu::gpu::GPUHandle::syclqueue();
        workq.memcpy(dst, src, count).wait();
    } else {
        std::memcpy(dst, src, count);
    }
}

inline sycl::event gansu_memcpy_async(void* dst, const void* src, size_t count) {
    if (gansu::gpu::gpu_available()) {
        sycl::queue& workq = gansu::gpu::GPUHandle::syclqueue();
        return workq.memcpy(dst, src, count);
    } else {
        std::memcpy(dst, src, count);
        return {};
    }
}

inline void gansu_memset(void* ptr, int value, size_t count) {
    if (gansu::gpu::gpu_available()) {
        sycl::queue& workq = gansu::gpu::GPUHandle::syclqueue();
        workq.memset(ptr, value, count).wait();
    } else {
        std::memset(ptr, value, count);
    }
}

inline void gansu_memGetInfo(size_t* free, size_t* total) {
    if (gansu::gpu::gpu_available()) {
        sycl::queue& workq = gansu::gpu::GPUHandle::syclqueue();

        auto mem = workq.get_device().get_info<sycl::info::device::global_mem_size>();
        if (free)  *free  = mem;
        if (total) *total = mem;
    } else {
        constexpr size_t host_mem = 64ull * 1024 * 1024 * 1024;
        if (free)  *free  = host_mem;
        if (total) *total = host_mem;
    }
}

// Override CUDA memory functions globally so all existing code is safe in CPU mode.
// real_cudaMemcpy etc. captured above still point to the originals.
/*
#define cudaMemcpy gansu_memcpy
#define cudaMemcpyAsync gansu_memcpy_async
#define cudaMemset gansu_memset
#define cudaMemGetInfo gansu_memGetInfo
*/

namespace gansu{


/**
 * @brief Global (type-independent) GPU memory tracker.
 *
 * CudaMemoryManager<T> tracks memory per type T, so allocations of different types
 * (e.g., unsigned long long vs double) are counted separately. This global tracker
 * aggregates all allocations regardless of type to report correct total/peak memory.
 */
struct GlobalGpuMemoryTracker {
    inline static size_t current_bytes_ = 0;
    inline static size_t total_bytes_ = 0;
    inline static size_t peak_bytes_ = 0;
    inline static std::mutex mutex_;

    static void track_allocation(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        current_bytes_ += bytes;
        total_bytes_ += bytes;
        if (current_bytes_ > peak_bytes_) peak_bytes_ = current_bytes_;
    }
    static void track_deallocation(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (current_bytes_ >= bytes) current_bytes_ -= bytes;
    }
    static size_t get_current() { std::lock_guard<std::mutex> lock(mutex_); return current_bytes_; }
    static size_t get_peak() { std::lock_guard<std::mutex> lock(mutex_); return peak_bytes_; }
    static size_t get_total() { std::lock_guard<std::mutex> lock(mutex_); return total_bytes_; }
};


/**
 * @brief Base class for managing CUDA memory.
 *
 * This class provides a unified interface for managing CUDA device and host memory.
 * It also tracks memory statistics across all instances.
 *
 * @tparam T The type of elements stored in the memory.
 */
template <typename T>
class SyclMemoryManager {
protected:
    T* device_ptr_;   ///< Pointer to the device memory
    T* host_ptr_;     ///< Pointer to the host memory
    size_t size_;     ///< Number of elements in the memory
    size_t device_bytes_; ///< Number of bytes allocated on device for this instance
    size_t host_bytes_;   ///< Number of bytes allocated on host for this instance

    sycl::queue* owning_queue_;

    // Static members for memory statistics (shared across all instances)
    inline static size_t current_allocated_bytes_ = 0;  ///< Current total allocated device memory
    inline static size_t total_allocated_bytes_ = 0;    ///< Cumulative total allocated device memory
    inline static size_t peak_allocated_bytes_ = 0;     ///< Peak device memory usage
    inline static std::mutex memory_stats_mutex_;       ///< Mutex for thread-safe statistics

public:
    /**
     * @brief Gets the owning SYCL queue.
     */
    sycl::queue& queue() {
        return *owning_queue_;
    }

    const sycl::queue& queue() const {
        return *owning_queue_;
    }

    /**
     * @brief Constructs a SyclMemoryManager with the given size.
     *
     * This constructor initializes the memory manager without allocating memory.
     *
     * @param size The number of elements in the memory.
     */
    SyclMemoryManager(size_t size)
        : device_ptr_(nullptr), host_ptr_(nullptr), size_(size),
          device_bytes_(0), host_bytes_(0), owning_queue_(nullptr) {}

    /**
     * @brief Virtual destructor that ensures proper memory cleanup.
     *
     * Frees the allocated device and host memory if they exist and updates statistics.
     */
    virtual ~SyclMemoryManager() {
        try {
            if (gpu::gpu_available()) {
                if (device_ptr_) {
                    sycl::free(device_ptr_, *owning_queue_);
                    track_deallocation(device_bytes_);
                }
                if (host_ptr_) {
                    sycl::free(host_ptr_, *owning_queue_);
                }
            } else {
                // CPU mode: device_ptr_ == host_ptr_, free once
                if (host_ptr_) {
                    std::free(host_ptr_);
                }
                // Don't free device_ptr_ separately (same pointer)
            }
            device_ptr_ = nullptr;
            host_ptr_ = nullptr;
        } catch (sycl::exception& e) {
            std::cerr << "SYCL free failed: " << e.what() << std::endl;
        }
    }

    /**
     * @brief Release all allocated memory early (before destructor).
     * Safe to call multiple times; subsequent calls are no-ops.
     */
    void release() {
        if (gpu::gpu_available()) {
            if (device_ptr_) {
                sycl::free(device_ptr_, *owning_queue_); track_deallocation(device_bytes_); }
            if (host_ptr_) sycl::free(host_ptr_, *owning_queue_);
        } else {
            if (host_ptr_) std::free(host_ptr_);
        }
        device_ptr_ = nullptr;
        host_ptr_ = nullptr;
        size_ = 0;
        device_bytes_ = 0;
        host_bytes_ = 0;
    }

    /**
     * @brief Allocates memory on the device.
     * 
     * This method must be implemented by derived classes.
     */
    virtual void allocate() = 0;

    /**
     * @brief Gets the number of elements in the memory.
     * @return The number of elements.
     */
    size_t size() const { return size_; }

    /**
     * @brief Gets a pointer to the device memory.
     * @return Pointer to the device memory.
     */
    T* device_ptr() { return device_ptr_; }

    /**
     * @brief Gets a constant pointer to the device memory.
     * @return Constant pointer to the device memory.
     */
    const T* device_ptr() const { return device_ptr_; }

    /**
     * @brief Gets a pointer to the host memory.
     * @return Pointer to the host memory.
     */
    T* host_ptr() { return host_ptr_; }

    /**
     * @brief Gets a constant pointer to the host memory.
     * @return Constant pointer to the host memory.
     */
    const T* host_ptr() const { return host_ptr_; }

    /**
     * @brief Copies data from the host to the device memory.
     *
     * This method must be implemented by derived classes if needed.
     */
    virtual void toDevice() = 0;

    /**
     * @brief Copies data from the device to the host memory.
     *
     * This method must be implemented by derived classes if needed.
     */
    virtual void toHost() = 0;

    /**
     * @brief Reports memory statistics for all SyclMemoryManager instances.
     *
     * Prints current, total, and peak device memory usage.
     */
    static void report_memory_statistics() {
        std::cout << std::endl;
        std::cout << "[Device Memory Statistics]" << std::endl;
        std::cout << "Current allocated: " << format_bytes(GlobalGpuMemoryTracker::get_current()) << std::endl;
        std::cout << "Total allocated: " << format_bytes(GlobalGpuMemoryTracker::get_total()) << std::endl;
        std::cout << "Peak usage: " << format_bytes(GlobalGpuMemoryTracker::get_peak()) << std::endl;
    }

    /**
     * @brief Resets memory statistics to zero.
     *
     * Useful for tracking memory usage for specific code sections.
     */
    static void reset_memory_statistics() {
        std::lock_guard<std::mutex> lock(memory_stats_mutex_);
        current_allocated_bytes_ = 0;
        total_allocated_bytes_ = 0;
        peak_allocated_bytes_ = 0;
    }

    /**
     * @brief Gets the current allocated device memory in bytes.
     * @return Current allocated bytes.
     */
    static size_t get_current_allocated_bytes() {
        std::lock_guard<std::mutex> lock(memory_stats_mutex_);
        return current_allocated_bytes_;
    }

    /**
     * @brief Gets the total allocated device memory in bytes.
     * @return Total allocated bytes (cumulative).
     */
    static size_t get_total_allocated_bytes() {
        std::lock_guard<std::mutex> lock(memory_stats_mutex_);
        return total_allocated_bytes_;
    }

    /**
     * @brief Gets the peak device memory usage in bytes.
     * @return Peak allocated bytes.
     */
    static size_t get_peak_allocated_bytes() {
        return GlobalGpuMemoryTracker::get_peak();
    }

    /**
     * @brief Updates memory statistics when memory is allocated.
     * @param bytes Number of bytes allocated.
     */
    static void track_allocation(size_t bytes) {
        std::lock_guard<std::mutex> lock(memory_stats_mutex_);
        current_allocated_bytes_ += bytes;
        total_allocated_bytes_ += bytes;
        if (current_allocated_bytes_ > peak_allocated_bytes_) {
            peak_allocated_bytes_ = current_allocated_bytes_;
        }
        GlobalGpuMemoryTracker::track_allocation(bytes);
    }

    /**
     * @brief Updates memory statistics when memory is deallocated.
     * @param bytes Number of bytes deallocated.
     */
    static void track_deallocation(size_t bytes) {
        std::lock_guard<std::mutex> lock(memory_stats_mutex_);
        if (current_allocated_bytes_ >= bytes) {
            current_allocated_bytes_ -= bytes;
        }
        GlobalGpuMemoryTracker::track_deallocation(bytes);
    }

    /**
     * @brief Formats bytes into human-readable string (B, KB, MB, GB).
     * @param bytes Number of bytes to format.
     * @return Formatted string.
     */
    static std::string format_bytes(size_t bytes) {
        const char* units[] = {"B", "KB", "MB", "GB", "TB"};
        int unit_index = 0;
        double size = static_cast<double>(bytes);

        while (size >= 1024.0 && unit_index < 4) {
            size /= 1024.0;
            unit_index++;
        }

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2) << size << " " << units[unit_index];
        return oss.str();
    }

protected:
};

template <typename T>
class DeviceHostMemory : public SyclMemoryManager<T> {
public:
    DeviceHostMemory(size_t size, bool allocate_host_memory_in_advance = false)
        : SyclMemoryManager<T>(size),
          allocate_host_memory_in_advance(allocate_host_memory_in_advance) {
        allocate();
    }

    DeviceHostMemory(const std::vector<T>& vec)
        : SyclMemoryManager<T>(vec.size()),
          allocate_host_memory_in_advance(true) {
        allocate();
        std::copy(vec.begin(), vec.end(), this->host_ptr_);
    }

    void allocate() override {
    if (!gpu::gpu_available()) {
        // CPU mode: single allocation, device_ptr == host_ptr
        this->host_bytes_ = this->size_ * sizeof(T);
        this->device_bytes_ = this->host_bytes_;
        this->host_ptr_ = static_cast<T*>(std::calloc(this->size_, sizeof(T)));
        if (!this->host_ptr_) {
            THROW_EXCEPTION("Failed to allocate host memory (CPU mode)");
        }
        this->device_ptr_ = this->host_ptr_; // Same pointer
        this->track_allocation(this->device_bytes_);
        return;
    }

        // GPU mode: separate host and device allocations
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    this->owning_queue_ = &workq;

    this->host_bytes_   = this->size_ * sizeof(T);
    this->device_bytes_ = this->size_ * sizeof(T);
    // Handle zero-size allocation
    if (this->size_ == 0) {
        this->host_ptr_ = nullptr;
        this->device_ptr_ = nullptr;
        this->owning_queue_ = nullptr;
        return;
    }

    if (allocate_host_memory_in_advance) {
        try {
            this->host_ptr_ = static_cast<T*>(sycl::malloc_host(this->host_bytes_, workq));
            if (!this->host_ptr_) {
                THROW_EXCEPTION("sycl::malloc_host returned nullptr");
            }
            memset(this->host_ptr_, 0, this->host_bytes_);
        } catch (sycl::exception const &exc) {
            this->host_ptr_ = nullptr;
            this->owning_queue_ = nullptr;
            std::string error_msg = "Failed to allocate host memory: " + std::string(exc.what());
                THROW_EXCEPTION(error_msg);
        }
    }

    try {
        this->device_ptr_ = static_cast<T*>(sycl::malloc_device(this->device_bytes_, workq));
        if (!this->device_ptr_) {
            // free host memory if allocated
            if (this->host_ptr_) {
                sycl::free(this->host_ptr_, workq);
                this->host_ptr_ = nullptr;
            }
            this->owning_queue_ = nullptr;
            THROW_EXCEPTION("sycl::malloc_device returned nullptr");
        }

        // Zero-initialize device memory (required by kernels that use atomicAdd)
        workq.memset(this->device_ptr_, 0, this->device_bytes_).wait();

    } catch (sycl::exception const &exc) {
        // free host memory if allocated
        if (this->host_ptr_) {
            sycl::free(this->host_ptr_, workq);
            this->host_ptr_ = nullptr;
        }
        this->owning_queue_ = nullptr;

        // Get current memory statistics for error message
        size_t current_mem = this->get_current_allocated_bytes();
        size_t total_mem = workq.get_device().get_info<sycl::info::device::global_mem_size>();

        std::ostringstream error_msg;
        error_msg << "sycl::malloc_device failed\n"
                  << "  Attempted to allocate: " << this->format_bytes(this->device_bytes_) << "\n"
                  << "  Current allocated:     " << this->format_bytes(current_mem) << "\n"
                  << "  Total would be:        " << this->format_bytes(current_mem + this->device_bytes_) << "\n"
                  << "  Device total memory:   " << this->format_bytes(total_mem) << "\n"
                  << "  SYCL exception:        " << exc.what() << "\n"
                  << "  Note: SYCL cannot report free memory; failure may be due to fragmentation.";

        THROW_EXCEPTION(error_msg.str());
    }

        // Track successful allocation
        this->track_allocation(this->device_bytes_);
    }

    void toDevice() override {
        if (!gpu::gpu_available()) return; // CPU mode: no-op (same pointer)
        if (!this->owning_queue_) {
            THROW_EXCEPTION("toDevice() called before allocate(): owning_queue_ is null");
        }
        sycl::queue& workq = *this->owning_queue_;

        if (!this->device_ptr_) {
            allocate();
        }

        if (!this->host_ptr_) {
            THROW_EXCEPTION("toDevice() called but host_ptr_ is null");
        }

        try {
            workq.memcpy(this->device_ptr_, this->host_ptr_, this->device_bytes_).wait();
        } catch (sycl::exception const& exc) {
            std::ostringstream oss;
            oss << "toDevice() memcpy failed: " << exc.what();
            THROW_EXCEPTION(oss.str());
       }
    }

    void toHost() override {
        if (!gpu::gpu_available()) return; // CPU mode: no-op (same pointer)
        if (!this->owning_queue_) {
           THROW_EXCEPTION("toHost() called before allocate(): owning_queue_ is null");
        }
        sycl::queue& workq = *this->owning_queue_;

        if (!this->host_ptr_) {
            this->host_bytes_ = this->size_ * sizeof(T);
            try {
                this->host_ptr_ = static_cast<T*>(sycl::malloc_host(this->host_bytes_, workq));
                if (!this->host_ptr_) {
                    THROW_EXCEPTION("sycl::malloc_host returned nullptr");
                }
            } catch (sycl::exception const &exc) {
                std::string error_msg = "Failed to allocate host memory: " + std::string(exc.what());
                THROW_EXCEPTION(error_msg);
            }
        }

        if (!this->device_ptr_) {
            THROW_EXCEPTION("toHost() called but device_ptr_ is null");
        }

        try {
            workq.memcpy(this->host_ptr_, this->device_ptr_, this->host_bytes_).wait();
        } catch (sycl::exception const& exc) {
            std::ostringstream oss;
            oss << "toHost() memcpy failed: " << exc.what();
            THROW_EXCEPTION(oss.str());
        }
    }
/*    catch (sycl::exception const &exc) {
      std::cerr << exc.what() << "Exception caught at file:" << __FILE__
                << ", line:" << __LINE__ << std::endl;
      std::exit(1);
    }
*/
    T& operator[](size_t index) {
        if (index >= this->size_) {
            THROW_EXCEPTION("Index out of bounds");
        }
        return this->host_ptr_[index];
    }

    const T& operator[](size_t index) const {
        if (index >= this->size_) {
            THROW_EXCEPTION("Index out of bounds");
        }
        return this->host_ptr_[index];
    }


private:
    bool allocate_host_memory_in_advance;
};



/**
 * @brief DeviceHostMatrix class for 2D array management using CUDA memory.
 *
 * This class manages a 2D array stored as a 1D contiguous array and utilizes
 * `DeviceHostMemory` for efficient memory management.
 *
 * @tparam T The type of elements stored in the matrix.
 * @details This class is a simple 2D matrix class that uses a 1D array to store
 */
template <typename T>
class DeviceHostMatrix {
private:
    size_t rows_; ///< Number of rows in the matrix
    size_t cols_; ///< Number of columns in the matrix
    DeviceHostMemory<T> memory_manager_; ///< Memory manager for underlying data

public:
    /**
     * @brief Constructs a Matrix with the given dimensions.
     *
     * The memory manager is responsible for allocating memory and managing data.
     *
     * @param rows Number of rows in the matrix.
     * @param cols Number of columns in the matrix.
     * @param allocate_host_memory_in_advance Allocate host memory in advance
     */
    DeviceHostMatrix(size_t rows, size_t cols, bool allocate_host_memory_in_advance=false)
        : rows_(rows), cols_(cols), memory_manager_(rows * cols, allocate_host_memory_in_advance) {
        if (rows == 0 || cols == 0) {
            THROW_EXCEPTION("Matrix dimensions must be greater than zero.");
        }
        // Note: memory_manager_.allocate() is called automatically in DeviceHostMemory constructor
    }

    /**
     * @brief Accesses an element of the matrix (host-side).
     *
     * Bounds checking is performed to ensure valid access.
     *
     * @param row Row index (0-based).
     * @param col Column index (0-based).
     * @return Reference to the element at the given position.
     * @throws std::out_of_range If the indices are out of bounds.
     */
    T& operator()(size_t row, size_t col) {
        if (row >= rows_ || col >= cols_) {
            THROW_EXCEPTION("Matrix indices are out of bounds.");
        }
        return memory_manager_.host_ptr()[row * cols_ + col];
    }

    /**
     * @brief Const version of the element access operator (host-side).
     *
     * @param row Row index (0-based).
     * @param col Column index (0-based).
     * @return Const reference to the element at the given position.
     */
    const T& operator()(size_t row, size_t col) const {
        if (row >= rows_ || col >= cols_) {
            THROW_EXCEPTION("Matrix indices are out of bounds.");
        }
        return memory_manager_.host_ptr()[row * cols_ + col];
    }

    

    /**
     * @brief Copies data from the host to the device memory.
     */
    void toDevice() {
        memory_manager_.toDevice();
    }

    /**
     * @brief Copies data from the device to the host memory.
     */
    void toHost() {
        memory_manager_.toHost();
    }

//Ikei DEBUG
    void zero() {
        T* h_ptr = memory_manager_.host_ptr();
        T* d_ptr = memory_manager_.device_ptr();
        if (h_ptr) {
            std::fill(h_ptr, h_ptr + rows_ * cols_, T(0));
        }
        if (d_ptr) {
            sycl::queue& q = memory_manager_.queue();
//            sycl::queue& q = gpu::GPUHandle::syclqueue();
            q.memset(d_ptr, 0, sizeof(T) * rows_ * cols_).wait();
        }
    }

    /**
     * @brief Gets the number of rows in the matrix.
     * @return Number of rows.
     */
    size_t rows() const { return rows_; }

    /**
     * @brief Gets the number of columns in the matrix.
     * @return Number of columns.
     */
    size_t cols() const { return cols_; }

    /**
     * @brief Gets the device pointer to the matrix data.
     * @return Pointer to the device memory.
     */
    T* device_ptr() { return memory_manager_.device_ptr(); }

    /// Release all memory early (before destructor).
    void release() { memory_manager_.release(); rows_ = 0; cols_ = 0; }

    /**
     * @brief Gets the const device pointer to the matrix data.
     * @return Const pointer to the device memory.
     */
    const T* device_ptr() const { return memory_manager_.device_ptr(); }

    /**
     * @brief Gets the host pointer to the matrix data.
     * @return Pointer to the host memory.
     */
    T* host_ptr() { return memory_manager_.host_ptr(); }

    /**
     * @brief Gets the const host pointer to the matrix data.
     * @return Const pointer to the host memory.
     */
    const T* host_ptr() const { return memory_manager_.host_ptr(); }

    /**
     * @brief Copy constructor (deleted).
     */
    DeviceHostMatrix(const DeviceHostMatrix&) = delete;

    /**
     * @brief Move constructor (deleted).
     */
    DeviceHostMatrix(DeviceHostMatrix&&) = delete;

    /**
     * @brief Copy assignment operator (deleted).
     */
    DeviceHostMatrix& operator=(const DeviceHostMatrix&) = delete;

    /**
     * @brief Move assignment operator (deleted).
     */
    DeviceHostMatrix& operator=(DeviceHostMatrix&&) = delete;

    /**
     * @brief Destructor.
     */
    ~DeviceHostMatrix() = default;


};

/**
 * @brief Sort the ERI indexes
 * @param i Index i
 * @param j Index j
 * @param k Index k
 * @param l Index l
 * @return Tuple of sorted indexes
 * @details This function sorts the ERI indexes (i,j,k,l) as unique indexes for (ij|kl).
 * @details \f$ i \le j,  k \le l, (i,j) \le (k, l) \f$ (dictionary order)
 */
 inline std::tuple<int, int, int, int> sort_eri_indexes(int i, int j, int k, int l){
    if(i > j) std::swap(i, j);
    if(k > l) std::swap(k, l);
    if(!(i<k or (i==k and j<=l))){
        std::swap(i, k);
        std::swap(j, l);
    }
    return std::make_tuple(i,j,k,l);
}

/**
 * @brief Get 1D index of 4D ERI indexes
 * @param i Index i
 * @param j Index j
 * @param k Index k
 * @param l Index l
 * @param num_basis Number of basis functions
 * @return 1D index
 * @details This function returns the 1D index of the 4D ERI indexes (ij|kl).
 */
inline int eri_1D_index(const int i, const int j, const int k, const int l, const int num_basis){
    auto get_index_2to1 = [](int const i, const int j, const int n){
        return j - static_cast<int>(i*(i-2*n+1)/2);
    };
    const auto [a,b,c,d] = sort_eri_indexes(i,j,k,l);
    const int bra = get_index_2to1(a, b, num_basis);
    const int ket = get_index_2to1(c, d, num_basis);
    return get_index_2to1(bra, ket, static_cast<int>(num_basis*(num_basis+1)/2));
}


/**
 * @brief DeviceHostERIMatrix class for ERI array management using CUDA memory.
 *
 * This class manages an ERI array stored as a 1D contiguous array and utilizes
 * `DeviceHostMemory` for efficient memory management.
 *
 * @tparam T The type of elements stored in the matrix.
 * @details This class is an ERI matrix class that uses a 1D array to store
 * @details Each element of the ERI matrix is a 4D indexed element of the electron repulsion integral (ij|kl) where i,j,k,l are the indices of the basis functions
 * @details The symmetry of the ERI matrix is exploited to reduce the number of elements stored in the matrix using (ij|kl) = (ji|kl) = (ij|lk) = (ji|lk) = (kl|ij) = (kl|ji) = (lk|ij) = (lk|ji)
 * @details Within the ERI matrix, the following conditions are satisfied: i <= j, k <= l, (i,j) <= (k,l)
            (i,j) <= (k,l) means that if i<k or (i==k and j<=l)
 */
 template <typename T>
 class DeviceHostERIMatrix {
 private:
    size_t num_basis_; ///< Number of basis functions in the ERI matrix
    size_t size_; ///< Number of elements in the ERI matrix
    DeviceHostMemory<T> memory_manager_; ///< Memory manager for underlying data
 
 public:
    /**
     * @brief Constructs a Matrix with the given dimensions.
     *
     * The memory manager is responsible for allocating memory and managing data.
     *
     * @param num_basis Number of basis functions
     */
    DeviceHostERIMatrix(size_t num_basis)
       : num_basis_(num_basis), 
         size_(static_cast<int>(num_basis*(num_basis+1)*(num_basis*num_basis+num_basis+2)/8)),
         memory_manager_(size_, false) // do not allocate host memory in advance
    {
        memory_manager_.allocate(); // Allocate memory via the provided manager
    }

    /**
     * @brief compute the size of the ERI matrix
     * @return size of the ERI matrix
     */
    size_t size() const { return size_; }
 
     /**
      * @brief Accesses an element of the ERI matrix by 4D index (host-side).
      *
      * Bounds checking is performed to ensure valid access.
      *
      * @param i index of (ij|kl).
      * @param j index of (ij|kl).
      * @param k index of (ij|kl).
      * @param l index of (ij|kl).
      * @return Reference to the element at the given position.
      * @throws std::out_of_range If the indices are out of bounds.
      */
     T& operator()(size_t i, size_t j, size_t k, size_t l) {
        auto index = get_eri_1D_index(i, j, k, l);
        if(index >= size_){
            THROW_EXCEPTION("ERI indices are out of bounds.");
        }

        return memory_manager_.host_ptr()[index];
     }
     
    /**
     * @brief Accesses an element of the ERI matrix by 1D index (host-side).        
     * @param index 1D index of the ERI matrix
     * @return Reference to the element at the given position.
     * @throws std::out_of_range If the index is out of bounds.
     */
    T& operator[](size_t index) {
        if (index >= size_) {
            THROW_EXCEPTION("ERI index is out of bounds.");
        }
        return memory_manager_.host_ptr()[index];
    }

    /**
     * @brief Const version of the element access operator by 4D index(host-side).
     * @param i index of (ij|kl).
     * @param j index of (ij|kl).
     * @param k index of (ij|kl).
     * @param l index of (ij|kl).
     * @return Const reference to the element at the given position.
     * @throws std::out_of_range If the indices are out of bounds.
     */
    const T& operator()(size_t i, size_t j, size_t k, size_t l) const {
        auto index = get_eri_1D_index(i, j, k, l);
        if(index >= size_){
            THROW_EXCEPTION("ERI indices are out of bounds.");
        }
        return memory_manager_.host_ptr()[index];
    }

    /**
     * @brief Const version of the element access operator by 1D index (host-side).
     * @param index 1D index of the ERI matrix
     * @return Const reference to the element at the given position.
     * @throws std::out_of_range If the index is out of bounds.
     */
    const T& operator[](size_t index) const {
        if (index >= size_) {
            THROW_EXCEPTION("ERI index is out of bounds.");
        }
        return memory_manager_.host_ptr()[index];
    }

 
     /**
      * @brief Copies data from the host to the device memory.
      */
     void toDevice() {
         memory_manager_.toDevice();
     }
 
     /**
      * @brief Copies data from the device to the host memory.
      */
     void toHost() {
         memory_manager_.toHost();
     }
 
     /**
      * @brief Gets the device pointer to the matrix data.
      * @return Pointer to the device memory.
      */
     T* device_ptr() { return memory_manager_.device_ptr(); }
 
     /**
      * @brief Gets the const device pointer to the matrix data.
      * @return Const pointer to the device memory.
      */
     const T* device_ptr() const { return memory_manager_.device_ptr(); }
 
     /**
      * @brief Gets the host pointer to the matrix data.
      * @return Pointer to the host memory.
      */
     T* host_ptr() { return memory_manager_.host_ptr(); }
 
     /**
      * @brief Gets the const host pointer to the matrix data.
      * @return Const pointer to the host memory.
      */
     const T* host_ptr() const { return memory_manager_.host_ptr(); }
 
     /**
      * @brief Copy constructor (deleted).
      */
      DeviceHostERIMatrix(const DeviceHostERIMatrix&) = delete;
 
     /**
      * @brief Move constructor (deleted).
      */
      DeviceHostERIMatrix(DeviceHostERIMatrix&&) = delete;
 
     /**
      * @brief Copy assignment operator (deleted).
      */
      DeviceHostERIMatrix& operator=(const DeviceHostERIMatrix&) = delete;
 
     /**
      * @brief Move assignment operator (deleted).
      */
      DeviceHostERIMatrix& operator=(DeviceHostERIMatrix&&) = delete;
 
     /**
      * @brief Destructor.
      */
     ~DeviceHostERIMatrix() = default;
 
protected:
    /**
     * @brief Get 1D index of 4D ERI indexes
     * @param i Index i
     * @param j Index j
     * @param k Index k
     * @param l Index l
     * @return 1D index
     * @details This function returns the 1D index of the 4D ERI indexes (i,j,k,l).
     */
    int get_eri_1D_index(const int i, const int j, const int k, const int l) const{
        return eri_1D_index(i, j, k, l, num_basis_);
    }

 };
 

// ========== Memory Tracking Wrapper Functions ==========

/**
 * @brief Global map to track allocated memory sizes
 *
 * This map stores the size of each allocated memory block, keyed by the pointer address.
 * This is necessary because cudaFree doesn't provide size information.
 */
//inline std::unordered_map<void*, size_t> g_allocated_memory_map;
inline std::unordered_map<void*, std::pair<size_t, sycl::queue*>> g_allocated_memory_map;
inline std::mutex g_allocated_memory_map_mutex;

/**
 * @brief Wrapper for cudaMalloc with memory statistics tracking.
 *
 * This function allocates device memory and automatically tracks the allocation
 * in the global memory statistics.
 *
 * @tparam T The type of the pointer
 * @param ptr Pointer to the device pointer
 * @param size Number of bytes to allocate
 * @return cudaError_t Error code from cudaMalloc
 */
template <typename T = void>
inline auto tracked_syclMalloc(size_t n, sycl::queue& q) {
    void* raw = nullptr;
    size_t size = 0;
    if (!gpu::gpu_available()) {
        // CPU mode: use calloc (zero-initialized, matching cudaMemset behavior)
        raw = static_cast<T*>(std::calloc(1, size));
        if (!raw) {
            throw std::runtime_error("tracked_syclMalloc: CPU calloc failed (size=" + std::to_string(size) + ")");
        }
        { std::lock_guard<std::mutex> lock(g_allocated_memory_map_mutex);
          g_allocated_memory_map[raw] =  {size, &q}; }
        SyclMemoryManager<T>::track_allocation(size);
    }

    try {
        if constexpr (std::is_same_v<T, void>) {
            // Byte-based allocation (default)
            size = n;
            raw = sycl::malloc_device(size, q);
        }
        else {
            // Element-based allocation
            size = n * sizeof(T);
            raw = sycl::malloc_device<T>(n, q);
        }
        if (!raw) throw std::bad_alloc();
        // Zero-initialize device memory to prevent stale data contamination
        q.memset(raw, 0, size).wait();

        {
            std::lock_guard<std::mutex> lock(g_allocated_memory_map_mutex);
            g_allocated_memory_map[raw] = {size, &q};
        }

        SyclMemoryManager<void>::track_allocation(size);

    } catch (const std::exception& exc) {
        // Print detailed error message and throw exception to prevent use of null pointer
        size_t current_mem = GlobalGpuMemoryTracker::get_current();
        std::ostringstream oss;
        oss << "tracked_syclMalloc failed: " << exc.what() << "\n"
            << "  Attempted to allocate: " << SyclMemoryManager<T>::format_bytes(size) << "\n"
            << "  Current allocated (global): " << SyclMemoryManager<T>::format_bytes(current_mem) << "\n"
            << "  Total would be:             " << SyclMemoryManager<T>::format_bytes(current_mem + size);
        throw std::runtime_error(oss.str());
    }

    if constexpr (std::is_same_v<T, void>)
        return raw;                 // returns void*
    else
        return static_cast<T*>(raw); // returns T*
}

/**
 * @brief Wrapper for cudaFree with memory statistics tracking.
 *
 * This function frees device memory and automatically updates the global
 * memory statistics.
 *
 * @param ptr Pointer to the device memory to free
 * @return cudaError_t Error code from cudaFree
 */
template <typename T>
inline void tracked_syclFree(T* ptr) {
    if (ptr == nullptr) {
        return;
    }

    // Get the size of the allocation
    size_t size = 0;
    sycl::queue* owning_queue = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_allocated_memory_map_mutex);
        auto it = g_allocated_memory_map.find(ptr);
        if (it != g_allocated_memory_map.end()) {
            size = it->second.first;
            owning_queue = it->second.second;
            g_allocated_memory_map.erase(it);
        }
    }

    if (!owning_queue) {
        std::cerr << "tracked_syclFree error: owning_queue is null\n";
        return;
    }
    // Free the memory
    try {

    if (!gpu::gpu_available()) {
        // CPU mode: memory was allocated with calloc
        std::free(ptr);
    } else {
        sycl::free(ptr, *owning_queue);
    }

        // Update statistics if free was successful and size was tracked
        if (size > 0) {
            GlobalGpuMemoryTracker::track_deallocation(size);
        }

    } catch (sycl::exception const& exc) {
        std::cerr << "tracked_syclFree failed: " << exc.what() << "\n";
    }
}

inline void syclMemGetInfo(size_t* free_mem, size_t* total_mem, sycl::queue& workq)
{
    if (!free_mem || !total_mem) {
        throw std::runtime_error("syclMemGetInfo: null pointer");
    }

    *total_mem = workq.get_device() .get_info<sycl::info::device::global_mem_size>();
    size_t used_mem = 0;
    {
        std::lock_guard<std::mutex> lock(g_allocated_memory_map_mutex);
        for (const auto& [ptr, info] : g_allocated_memory_map) {
            used_mem += info.first;  // size
        }
    }
    *free_mem = (*total_mem > used_mem) ? (*total_mem - used_mem) : 0;
}


} // namespace gansu::gpu
