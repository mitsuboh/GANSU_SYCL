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

#include <cmath>
#include <cstdio>
#include "gpu_manager.hpp"
#include "int1e.hpp"
#include "int2e.hpp"
#include "utils.hpp" // THROW_EXCEPTION
#include "int2c2e.hpp"
#include "int3c2e.hpp"
#include "int2e_direct.hpp"
#include "rys_eri_direct.hpp"
#include "device_host_memory.hpp" // For tracked_gansu::tracked_syclMalloc/tracked_syclFree
#include "gpu_kernels.hpp"
#include "progress.hpp"
#include "rys_eri.hpp"
#include "rys_eri_mp2.hpp"

#include "gradients.hpp"
#include "rys_grad_g.hpp"
#include "rys_hessian_g.hpp"

#include <vector>    // std::vector
#include <tuple>     // std::tuple
#include <algorithm> // std::reverse, std::sort
#include <numeric>   // std::iota
#include <fstream>
#include <sstream>
#include <thread>
#ifndef GANSU_CPU_ONLY
#include <sycl/sycl.hpp>
#include <oneapi/mkl.hpp>
#include <oneapi/mkl/lapack.hpp>
#endif

#include <Eigen/Dense>
#include "cpu_integrals.hpp"


namespace gansu::gpu{

// ============================================================================
// GPU availability detection (SYCL replacement for CUDA version)
// ============================================================================
static bool g_gpu_available   = false;
static bool g_gpu_initialized = false;

static sycl::queue g_gpu_queue;

void initialize_gpu() {
    if (g_gpu_initialized) return;
    g_gpu_initialized = true;

#ifdef GANSU_CPU_ONLY
    g_gpu_available   = false;
#else
    try {
        // Find all GPU devices
        auto gpu_devices = sycl::device::get_devices(sycl::info::device_type::gpu);
        int device_count = static_cast<int>(gpu_devices.size());

        if (device_count > 0) {
            // Select first GPU
            sycl::device dev = gpu_devices[0];
            // Create queue
            g_gpu_queue = sycl::queue(dev);
            g_gpu_available = true;
            std::cout << "GPU detected: " << dev.get_info<sycl::info::device::name>() << std::endl;
            std::cout << "Vendor: " << dev.get_info<sycl::info::device::vendor>() << std::endl;
            std::cout << "Driver: " << dev.get_info<sycl::info::device::driver_version>() << std::endl;
        }
        else {
            g_gpu_available = false;
            std::cout << "No GPU detected. " << "Using CPU (Eigen + OpenMP) backend." << std::endl;
        }
    }
    catch (const sycl::exception& e) {
        g_gpu_available   = false;
        g_gpu_initialized = false;
        std::cerr << "SYCL exception during GPU initialization: " << e.what() << std::endl;
    }
#endif
}

bool gpu_available() {
    if (!g_gpu_initialized) initialize_gpu();
    return g_gpu_available;
}

void disable_gpu() {
    g_gpu_available   = false;
    g_gpu_initialized = true;
    std::cout << "GPU disabled by user. " << "Using CPU (Eigen + OpenMP) backend." << std::endl;
}

void enable_gpu() {
    g_gpu_initialized = false; // Reset so initialize_gpu() re-detects
    initialize_gpu();
}

inline sycl::event transposeMatrix(sycl::queue& q, const real_t* A, real_t* B, int size, const std::vector<sycl::event>& deps = {}) {
    return q.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(
            sycl::range<2>(size, size),
            [=](sycl::id<2> idx) {
                int i = idx[0];
                int j = idx[1];
                B[j * size + i] = A[i * size + j];
            }
        );
    });
}

/**
 * @brief Performs eigenvalue decomposition on a symmetric matrix.
 * 
 * This function computes the eigenvalues and eigenvectors of the matrix, using the cuSOLVER library.
 *
 * @param d_matrix Device pointer to the input symmetric matrix.
 * @param d_eigenvalues Device pointer to store the eigenvalues.
 * @param d_eigenvectors Device pointer to store the eigenvectors.
 * @param size Size of the matrix (size x size).
 * @return Error status (0 if successful).
 * @details Since the eigenvectors are stored in the same memory as the input matrix, the input matrix is copied to a temporary matrix before.
 */
int eigenDecomposition(const real_t *d_matrix, real_t *d_eigenvalues, real_t *d_eigenvectors, const int size)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path ===
        // Symmetric matrix: column-major and row-major are equivalent
        Eigen::Map<const Eigen::MatrixXd> A(d_matrix, size, size);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(A);
        if (solver.info() != Eigen::Success) return -1;

        // Copy eigenvalues
        Eigen::Map<Eigen::VectorXd>(d_eigenvalues, size) = solver.eigenvalues();

        // Store eigenvectors to match GPU convention:
        // GPU: cuSOLVER stores eigenvectors in columns (col-major), then transposeInPlace
        //   → result in row-major flat memory: d[i*N+j] = component i of eigenvector j
        //   → i.e., eigenvector j is in COLUMN j (when read as row-major)
        // To match: store V directly (not V^T) into RowMajor map
        using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<RowMajorMatrixXd> evecs(d_eigenvectors, size, size);
        evecs = solver.eigenvectors(); // column j = eigenvector j (matches GPU after transpose)

        return 0;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    try {

        sycl::queue& workq = GPUHandle::syclqueue();

        size_t matrix_elems = static_cast<size_t>(size) * size;

        //-----------------------------------------
        // scratchpad size
        //-----------------------------------------
        size_t scratch_size =
            oneapi::mkl::lapack::syevd_scratchpad_size<real_t>(workq, oneapi::mkl::job::vec, oneapi::mkl::uplo::upper, size, size);

        //-----------------------------------------
        // device memory allocation
        //-----------------------------------------
        real_t* d_temp = nullptr;
        real_t* d_workspace = nullptr;

        try {
            d_temp = tracked_syclMalloc<real_t>(matrix_elems, workq);
            d_workspace = tracked_syclMalloc<real_t>(scratch_size, workq);
        } catch (sycl::exception const& e) {
            std::cerr << "Device memory allocation failed: " << e.what() << std::endl;
            if (d_temp) tracked_syclFree(d_temp);
            if (d_workspace) tracked_syclFree(d_workspace);
            return -1;
        }

        //-----------------------------------------
        // copy matrix (because syevd overwrites)
        //-----------------------------------------
        auto ev_copy = workq.memcpy(d_temp, d_matrix, matrix_elems * sizeof(real_t));

        //-----------------------------------------
        // eigen decomposition
        //-----------------------------------------
        auto ev_eig = oneapi::mkl::lapack::syevd( workq, oneapi::mkl::job::vec, oneapi::mkl::uplo::upper, size,
                d_temp, size, d_eigenvalues, d_workspace, scratch_size, {ev_copy});

        //-----------------------------------------
        // transpose column-major -> row-major
        //-----------------------------------------
//        auto ev_trans = oneapi::mkl::blas::row_major::omatcopy( workq, oneapi::mkl::transpose::trans, size, size,
//                static_cast<real_t>(1.0), d_temp, size, d_eigenvectors, size, {ev_eig});
        auto ev_trans = transposeMatrix(workq, d_temp, d_eigenvectors, size, {ev_eig});


        //-----------------------------------------
        // wait final event
        //-----------------------------------------
        ev_trans.wait_and_throw();

        //-----------------------------------------
        // free memory
        //-----------------------------------------
        tracked_syclFree(d_temp);
        tracked_syclFree(d_workspace);

        return 0;
    }
    catch (oneapi::mkl::lapack::exception const& e) {
        std::cerr << "oneMKL LAPACK error: " << e.what() << std::endl;
        return -2;
    }
    catch (sycl::exception const& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        return -3;
    }
    catch (std::exception const& e) {
        std::cerr << "Standard exception: " << e.what() << std::endl;
        return -4;
    }
#endif // !GANSU_CPU_ONLY
}

sycl::event eigenDecomposition(sycl::queue& workq, const real_t *d_matrix, real_t *d_eigenvalues, real_t *d_eigenvectors, const int size, const std::vector<sycl::event>& deps)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path ===
        // Symmetric matrix: column-major and row-major are equivalent
        Eigen::Map<const Eigen::MatrixXd> A(d_matrix, size, size);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(A);
        if (solver.info() != Eigen::Success) return sycl::event{};

        // Copy eigenvalues
        Eigen::Map<Eigen::VectorXd>(d_eigenvalues, size) = solver.eigenvalues();

        // Store eigenvectors to match GPU convention:
        // GPU: cuSOLVER stores eigenvectors in columns (col-major), then transposeInPlace
        //   → result in row-major flat memory: d[i*N+j] = component i of eigenvector j
        //   → i.e., eigenvector j is in COLUMN j (when read as row-major)
        // To match: store V directly (not V^T) into RowMajor map
        using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<RowMajorMatrixXd> evecs(d_eigenvectors, size, size);
        evecs = solver.eigenvectors(); // column j = eigenvector j (matches GPU after transpose)

        return sycl::event{};
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    try{
        size_t matrix_elems = static_cast<size_t>(size) * size;

        //-----------------------------------------
        // scratchpad size
        //-----------------------------------------
        size_t scratch_size =
            oneapi::mkl::lapack::syevd_scratchpad_size<real_t>(workq, oneapi::mkl::job::vec, oneapi::mkl::uplo::upper, size, size);

        //-----------------------------------------
        // device memory allocation
        //-----------------------------------------
        real_t* d_temp = nullptr;
        real_t* d_workspace = nullptr;

        d_temp = tracked_syclMalloc<real_t>(matrix_elems, workq);
        d_workspace = tracked_syclMalloc<real_t>(scratch_size, workq);

        //-----------------------------------------
        // copy matrix (because syevd overwrites)
        //-----------------------------------------
        auto ev_copy = workq.memcpy(d_temp, d_matrix, matrix_elems * sizeof(real_t), deps);

        //-----------------------------------------
        // eigen decomposition
        //-----------------------------------------
        auto ev_eig = oneapi::mkl::lapack::syevd( workq, oneapi::mkl::job::vec, oneapi::mkl::uplo::upper, size,
                d_temp, size, d_eigenvalues, d_workspace, scratch_size, {ev_copy});

        //-----------------------------------------
        // transpose column-major -> row-major
        //-----------------------------------------
//        auto ev_trans = oneapi::mkl::blas::row_major::omatcopy( workq, oneapi::mkl::transpose::trans, size, size,
//                static_cast<real_t>(1.0), d_temp, size, d_eigenvectors, size, {ev_eig});
        auto ev_trans = transposeMatrix(workq, d_temp, d_eigenvectors, size, {ev_eig});


        //-----------------------------------------
        // wait final event
        //-----------------------------------------
        ev_trans.wait_and_throw();

        //-----------------------------------------
        // free memory
        //-----------------------------------------
        tracked_syclFree(d_temp);
        tracked_syclFree(d_workspace);

        return ev_trans;
    }
    catch (oneapi::mkl::lapack::exception const& e) {
        std::cerr << "oneMKL LAPACK error: " << e.what() << std::endl;
        return sycl::event{};
    }
    catch (sycl::exception const& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        return sycl::event{};
    }
    catch (std::exception const& e) {
        std::cerr << "Standard exception: " << e.what() << std::endl;
        return sycl::event{};
    }
#endif // !GANSU_CPU_ONLY
}

/*
// LAPACK dgeev: non-symmetric eigenvalue decomposition (Fortran interface)
extern "C" {
    void dgeev_(const char* jobvl, const char* jobvr, const int* n,
                double* a, const int* lda, double* wr, double* wi,
                double* vl, const int* ldvl, double* vr, const int* ldvr,
                double* work, const int* lwork, int* info);
}
*/

/**
 * @brief Eigenvalue decomposition of a general (non-symmetric) matrix
 *
 * Uses Eigen::EigenSolver (replaces LAPACK dgeev, removing LAPACK dependency).
 * Eigenvalues are sorted by real part (ascending).
 * Eigenvectors stored in the same transposed layout as eigenDecomposition
 * (eigenvector i at stride=size, offset=i).
 *
 * @param d_matrix Input matrix (column-major, n×n) — not modified
 * @param d_eigenvalues Output real parts of eigenvalues (sorted ascending) [size]
 * @param d_eigenvectors Output right eigenvectors [size × size], transposed layout
 * @param size Matrix dimension
 * @return 0 if successful
 */
int eigenDecompositionNonSymmetric(const real_t* d_matrix, real_t* d_eigenvalues, real_t* d_eigenvectors, const int size) {
    sycl::queue& workq = GPUHandle::syclqueue();
    // Copy matrix to host for Eigen
    std::vector<real_t> h_A((size_t)size * size);
    workq.memcpy(h_A.data(), d_matrix, (size_t)size * size * sizeof(real_t)).wait();

    // Eigen EigenSolver (replaces LAPACK dgeev)
    Eigen::Map<Eigen::MatrixXd> A(h_A.data(), size, size);
    Eigen::EigenSolver<Eigen::MatrixXd> solver(A);
    if (solver.info() != Eigen::Success) {
        return -1;
    }

    // Filter: keep only eigenvalues with negligible imaginary part
    double imag_threshold = 1e-6;
    std::vector<int> real_indices;
    real_indices.reserve(size);
    for (int i = 0; i < size; i++) {
        if (std::abs(solver.eigenvalues()(i).imag()) < imag_threshold) {
            real_indices.push_back(i);
        }
    }

    // Sort real eigenvalues by real part (ascending)
    std::sort(real_indices.begin(), real_indices.end(),
              [&solver](int a, int b) {
                  return solver.eigenvalues()(a).real() < solver.eigenvalues()(b).real();
              });

    int n_real = (int)real_indices.size();

    // Build sorted eigenvalue array and reordered eigenvector matrix
    // Output layout: transposed, eigenvector i at stride=size, offset=i
    std::vector<real_t> h_sorted_evals(size, 1e30);
    std::vector<real_t> h_sorted_evecs((size_t)size * size, 0.0);

    for (int i = 0; i < n_real; i++) {
        int orig = real_indices[i];
        h_sorted_evals[i] = solver.eigenvalues()(orig).real();
        // Eigen eigenvectors: column orig = eigenvector orig
        // Transposed output: row i = eigenvector i
        // Column-major element (i, j) = h_sorted_evecs[i + j*size]
        for (int j = 0; j < size; j++) {
            h_sorted_evecs[i + j * size] = solver.eigenvectors()(j, orig).real();
        }
    }

    // Copy sorted results to device (or host in CPU mode)
    workq.memcpy(d_eigenvalues, h_sorted_evals.data(),
               size * sizeof(real_t)).wait();
    workq.memcpy(d_eigenvectors, h_sorted_evecs.data(),
               (size_t)size * size * sizeof(real_t)).wait();

    return 0;
}

/**
 * @brief Compute only the k smallest eigenvalues/eigenvectors of a symmetric matrix
 *
 * Uses cusolverDnXsyevdx with index range [1, num_eigenvalues].
 * Much faster than full eigenDecomposition when k << n.
 *
 * @param d_matrix Input symmetric matrix (column-major, n×n)
 * @param d_eigenvalues Output eigenvalues (size: num_eigenvalues)
 * @param d_eigenvectors Output eigenvectors (row-major after transpose, n×n buffer required)
 * @param size Matrix dimension n
 * @param num_eigenvalues Number of smallest eigenvalues to compute (k)
 * @return 0 if successful
 */
int partialEigenDecomposition(const real_t* d_matrix, real_t* d_eigenvalues, real_t* d_eigenvectors, const int size, const int num_eigenvalues) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path (compute all, keep k smallest) ===
        Eigen::Map<const Eigen::MatrixXd> A(d_matrix, size, size);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(A);
        if (solver.info() != Eigen::Success) return -1;

        // Eigenvalues are ascending by default in Eigen
        Eigen::Map<Eigen::VectorXd>(d_eigenvalues, num_eigenvalues) = solver.eigenvalues().head(num_eigenvalues);

        // Store eigenvectors (same convention as eigenDecomposition: column j = eigvec j)
        using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<RowMajorMatrixXd> evecs(d_eigenvectors, size, size);
        evecs = solver.eigenvectors(); // NOT transpose

        return 0;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
//    cusolverDnHandle_t cusolverHandle = GPUHandle::cusolver();
//    cusolverDnParams_t cusolverParams = GPUHandle::cusolverParams();
    sycl::queue& workq = GPUHandle::syclqueue();

    size_t workspaceInBytesOnDevice;
    size_t workspaceInBytesOnHost;
    real_t* d_workspace = nullptr;
//    real_t* h_workspace = nullptr;

    // Copy input matrix (will be overwritten with eigenvectors)
    real_t* d_temp_matrix;
    d_temp_matrix = gansu::tracked_syclMalloc<real_t>((size_t)size * size, workq);
    workq.memcpy(d_temp_matrix, d_matrix, (size_t)size * size * sizeof(real_t)).wait();

    // Index range: 1-based, compute eigenvalues il..iu
    int64_t il = 1;
    int64_t iu = num_eigenvalues;
    real_t vl = 0.0, vu = 0.0;  // unused for RANGE_I
    int64_t h_meig = 0;

    // Query workspace size
/*
    cusolverDnXsyevdx_bufferSize(
        cusolverHandle, cusolverParams,
        CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_UPPER,
        size, CUDA_R_64F, d_temp_matrix,
        size, &vl, &vu, il, iu, &h_meig,
        CUDA_R_64F, d_eigenvalues,
        CUDA_R_64F,
        &workspaceInBytesOnDevice, &workspaceInBytesOnHost
    );

    gansu::tracked_cudaMalloc(&d_workspace, workspaceInBytesOnDevice);
    cudaMallocHost(&h_workspace, workspaceInBytesOnHost);
*/
// Note SYCL does not support partial eigen api syevr, syevx and syevdx.o
//
    std::int64_t scratchpad_size =
    oneapi::mkl::lapack::syevd_scratchpad_size<real_t>(workq,
        oneapi::mkl::job::vec,
        oneapi::mkl::uplo::upper,
        size,
        size);

    d_workspace = tracked_syclMalloc<real_t>(scratchpad_size, workq);
/*
    int* d_info;
    d_info = gansu::tracked_syclMalloc<int>(1, workq);

    // Compute partial eigendecomposition
    cusolverDnXsyevdx(
        cusolverHandle, cusolverParams,
        CUSOLVER_EIG_MODE_VECTOR, CUSOLVER_EIG_RANGE_I, CUBLAS_FILL_MODE_UPPER,
        size, CUDA_R_64F, d_temp_matrix,
        size, &vl, &vu, il, iu, &h_meig,
        CUDA_R_64F, d_eigenvalues,
        CUDA_R_64F,
        d_workspace, workspaceInBytesOnDevice,
        h_workspace, workspaceInBytesOnHost,
        d_info
    );
*/
    oneapi::mkl::lapack::syevd(workq,
        oneapi::mkl::job::vec, oneapi::mkl::uplo::upper,
        size, d_temp_matrix,
        size, d_eigenvalues,
        d_workspace,
        scratchpad_size);

    workq.wait_and_throw();

    // Copy eigenvectors: first h_meig columns of d_temp_matrix → d_eigenvectors
    // Store as full n×n to maintain same layout as eigenDecomposition
    workq.memcpy(d_eigenvectors, d_temp_matrix, (size_t)size * size * sizeof(real_t)).wait();

    // Transpose eigenvectors (same convention as eigenDecomposition)
    transposeMatrixInPlace(d_eigenvectors, size);

    int h_info_val;
//    workq.memcpy(&h_info_val, d_info, sizeof(int)).wait();

    gansu::tracked_syclFree(d_temp_matrix);
    gansu::tracked_syclFree(d_workspace);

//    cudaFreeHost(h_workspace);
//    gansu::tracked_cudaFree(d_info);

    return h_info_val;
#endif // !GANSU_CPU_ONLY
}


/**
 * @brief Computes the product of a matrix and a matrix using cuBLAS.
 * 
 * This function computes the product of a matrix and a matrix using cuBLAS.
 * 
 * @param d_matrix_A Device pointer to the N x N matrix stored by row-major order
 * @param d_matrix_B Device pointer to the N x N matrix stored by row-major order
 * @param d_matrix_C Device pointer to store the result stored by row-major order
 * @param size Size of the matrix (size x size)
 * @param transpose_A Flag to transpose matrix A, default is false
 * @param transpose_B Flag to transpose matrix B, default is false
 * @param initialize_C_to_zero Flag to initialize the matrix C to zero before the computation, default is true. If false, the matrix C is added to the product.
 * @details The matrix product is computed as \f$ C += AB \f$.
 * @details If the flag initialize_C_to_zero is true, the matrix C is initialized to zero before the computation.
 */
void matrixMatrixProduct(const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, const int size, const bool transpose_A, const bool transpose_B, const bool accumulate){
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path (row-major storage) ===
        using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<const RowMajorMatrixXd> A(d_matrix_A, size, size);
        Eigen::Map<const RowMajorMatrixXd> B(d_matrix_B, size, size);
        Eigen::Map<RowMajorMatrixXd> C(d_matrix_C, size, size);

        if (accumulate) {
            if (transpose_A && transpose_B) C.noalias() += A.transpose() * B.transpose();
            else if (transpose_A)           C.noalias() += A.transpose() * B;
            else if (transpose_B)           C.noalias() += A * B.transpose();
            else                            C.noalias() += A * B;
        } else {
            if (transpose_A && transpose_B) C.noalias() = A.transpose() * B.transpose();
            else if (transpose_A)           C.noalias() = A.transpose() * B;
            else if (transpose_B)           C.noalias() = A * B.transpose();
            else                            C.noalias() = A * B;
        }
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    //cublasManager cublas;
    sycl::queue& workq = GPUHandle::syclqueue();
    sycl::event ev;

    const real_t alpha = 1.0;
    real_t beta = 0.0;

    if (!accumulate){
        workq.memset(d_matrix_C, 0, size * size * sizeof(real_t)).wait();
        // beta = 0.0 for initialization
        beta = 0.0; // redundant, but for clarity
    }else{
        // beta = 1.0 for accumulation
        beta = 1.0;
    }

    const oneapi::mkl::transpose transA =
        (transpose_A) ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    const oneapi::mkl::transpose transB =
        (transpose_B) ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
/*
    const oneapi::mkl::transpose transA =
        (transpose_A) ? CUBLAS_OP_T : CUBLAS_OP_N;
    const oneapi::mkl::transpose transB =
        (transpose_B) ? CUBLAS_OP_T : CUBLAS_OP_N;
*/
    // Perform matrix matrix multipication
try {
     ev = oneapi::mkl::blas::column_major::gemm(
        workq,
        transB, transA,
        size, size, size,
        alpha,
        d_matrix_B, size,
        d_matrix_A, size,
        beta,
        d_matrix_C, size
    );
 // 実際の実行完了を待つ
    ev.wait_and_throw();
}
catch (oneapi::mkl::lapack::invalid_argument const& e) {
    std::cerr << "Invalid argument in gemm: " << e.what() << std::endl;
}
catch (sycl::exception const& e) {
    std::cerr << "SYCL exception during gemm: " << e.what() << std::endl;
}
#endif // !GANSU_CPU_ONLY
}

sycl::event matrixMatrixProduct(sycl::queue& workq, const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, const int size, const bool transpose_A, const bool transpose_B, const bool accumulate, const std::vector<sycl::event>& deps)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path (row-major storage) ===
        using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<const RowMajorMatrixXd> A(d_matrix_A, size, size);
        Eigen::Map<const RowMajorMatrixXd> B(d_matrix_B, size, size);
        Eigen::Map<RowMajorMatrixXd> C(d_matrix_C, size, size);

        if (accumulate) {
            if (transpose_A && transpose_B) C.noalias() += A.transpose() * B.transpose();
            else if (transpose_A)           C.noalias() += A.transpose() * B;
            else if (transpose_B)           C.noalias() += A * B.transpose();
            else                            C.noalias() += A * B;
        } else {
            if (transpose_A && transpose_B) C.noalias() = A.transpose() * B.transpose();
            else if (transpose_A)           C.noalias() = A.transpose() * B;
            else if (transpose_B)           C.noalias() = A * B.transpose();
            else                            C.noalias() = A * B;
        }
        return sycl::event{};
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    //cublasManager cublas;
    const real_t alpha = 1.0;
    real_t beta = 0.0;

    if (!accumulate){
        workq.memset(d_matrix_C, 0, size * size * sizeof(real_t)).wait();
        // beta = 0.0 for initialization
        beta = 0.0; // redundant, but for clarity
    }else{
        // beta = 1.0 for accumulation
        beta = 1.0;
    }

    const oneapi::mkl::transpose transA =
        (transpose_A) ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    const oneapi::mkl::transpose transB =
        (transpose_B) ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;

    // Perform matrix matrix multipication
    return oneapi::mkl::blas::column_major::gemm(
        workq,
        transB, transA,
        size, size, size,
        alpha,
        d_matrix_B, size,
        d_matrix_A, size,
        beta,
        d_matrix_C, size,
        deps
    );

#endif // !GANSU_CPU_ONLY
}

/**
 * @brief Computes the product of two rectangular matrices using cuBLAS.
 *
 * Computes C = alpha * op(A) * op(B) + beta * C
 * where op(X) = X if transpose=false, X^T if transpose=true.
 *
 * @param d_A  Row-major matrix. Without transpose: M×K. With transpose: K×M.
 * @param d_B  Row-major matrix. Without transpose: K×N. With transpose: N×K.
 * @param d_C  Row-major output matrix M×N.
 * @param M    Number of rows of op(A) and C.
 * @param N    Number of columns of op(B) and C.
 * @param K    Number of columns of op(A) / rows of op(B).
 * @param transpose_A  If true, A is K×M and transposed.
 * @param transpose_B  If true, B is N×K and transposed.
 * @param accumulate   If true, C += alpha*op(A)*op(B). If false, C = alpha*op(A)*op(B).
 * @param alpha        Scalar multiplier (default 1.0).
 */
void matrixMatrixProductRect(const double* d_A, const double* d_B, double* d_C,
    const int M, const int N, const int K,
    const bool transpose_A, const bool transpose_B, const bool accumulate, const double alpha)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path ===
        // A stored row-major: without transpose shape M×K, with transpose K×M
        const int rowsA = transpose_A ? K : M;
        const int colsA = transpose_A ? M : K;
        const int rowsB = transpose_B ? N : K;
        const int colsB = transpose_B ? K : N;

        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> A(d_A, rowsA, colsA);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> B(d_B, rowsB, colsB);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> C(d_C, M, N);

        if (accumulate) {
            if (transpose_A && transpose_B) C.noalias() += alpha * A.transpose() * B.transpose();
            else if (transpose_A)           C.noalias() += alpha * A.transpose() * B;
            else if (transpose_B)           C.noalias() += alpha * A * B.transpose();
            else                            C.noalias() += alpha * A * B;
        } else {
            if (transpose_A && transpose_B) C.noalias() = alpha * A.transpose() * B.transpose();
            else if (transpose_A)           C.noalias() = alpha * A.transpose() * B;
            else if (transpose_B)           C.noalias() = alpha * A * B.transpose();
            else                            C.noalias() = alpha * A * B;
        }
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    auto dev = workq.get_device();

    double beta = accumulate ? 1.0 : 0.0;

    // cuBLAS uses column-major. For row-major A(M×K), cuBLAS sees it as
    // column-major A'(K×M). So we compute C' = B' * A' to get row-major C.
    // Row-major op(A)[M×K]: stored as M×K. cuBLAS sees K×M column-major.
    // Row-major op(B)[K×N]: stored as K×N. cuBLAS sees N×K column-major.
    // We want row-major C[M×N]: cuBLAS sees N×M column-major.
    // cuBLAS call: C' = B' * A' → (N×M) = (N×K) * (K×M)

    // Leading dimensions in memory (row-major storage):
    // A stored as (transpose_A ? K×M : M×K) → lda = (transpose_A ? M : K)
    // B stored as (transpose_B ? N×K : K×N) → ldb = (transpose_B ? K : N)
    int lda = transpose_A ? M : K;  // physical row width of A
    int ldb = transpose_B ? K : N;  // physical row width of B
    int ldc = N;                    // physical row width of C

    // cuBLAS sees row-major as column-major transposed.
    // For row-major A[M×K] without transpose:
    //   cuBLAS sees col-major A'[K×M], which is A^T in cuBLAS notation → CUBLAS_OP_T to undo
    //   But we need op(A)=A, so cuBLAS must apply T to get A from A'.
    // For row-major A[K×M] with transpose:
    //   cuBLAS sees col-major A'[M×K], which is A^T in cuBLAS notation → CUBLAS_OP_N gives A^T
    //
    // Simpler approach: C = op(A)*op(B) in row-major
    // ↔ C^T = op(B)^T * op(A)^T in col-major
    // ↔ cuBLAS(C^T[N×M]) = cuBLAS_op_B * cuBLAS_op_A
    //
    // For cuBLAS: we call cublasDgemm with:
    //   op_cuB = transpose_B ? CUBLAS_OP_T : CUBLAS_OP_N  (for B in C^T = B^T * A^T)
    //   op_cuA = transpose_A ? CUBLAS_OP_T : CUBLAS_OP_N  (for A in C^T = B^T * A^T)
    //   But row-major→col-major already gives transpose, so we need to invert:
    //   cuBLAS_opB for B^T in col-major: if transpose_B=false, B is K×N row-major = N×K col-major,
    //     we need B^T[N×K] col-major → CUBLAS_OP_T on the N×K col-major → gives K×N which is wrong.
    //
    // Let me use the standard row-major trick directly:
    // C[M×N] = op(A)[M×K] * op(B)[K×N]  in row-major
    // Equivalent to: C_col[N×M] = op(B)_col[N×K] * op(A)_col[K×M] in col-major
    //
    // A is stored row-major. Without transpose: shape M×K, col-major view: K×M.
    //   op(A) in row-major = A[M×K]. In col-major: we see A'[K×M].
    //   For op(A)_col[K×M] we need CUBLAS_OP_N on A' → gives K×M. ✓
    //   → cuBLAS_opA = transpose_A ? CUBLAS_OP_T : CUBLAS_OP_N
    //
    // Similarly: cuBLAS_opB = transpose_B ? CUBLAS_OP_T : CUBLAS_OP_N

    const oneapi::mkl::transpose syOpB = transpose_B ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    const oneapi::mkl::transpose syOpA = transpose_A ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans; 

    auto ev = oneapi::mkl::blas::column_major::gemm(
        workq,
        syOpB, syOpA,
        N, M, K,
        alpha,
        d_B, ldb,
        d_A, lda,
        beta,
        d_C, ldc
    );
    ev.wait();
#endif // !GANSU_CPU_ONLY
}

void matrixMatrixProductBatched( const double* d_A, const double* d_B, double* d_C,
    const int M, const int N, const int K,
    const long long strideA, const long long strideB, const long long strideC,
    const int batchCount,
    const bool transpose_A, const bool transpose_B,
    const bool accumulate, const double alpha)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path ===
        #pragma omp parallel for
        for (int i = 0; i < batchCount; i++) {
            const double* Ai = d_A + i * strideA;
            const double* Bi = d_B + i * strideB;
            double* Ci = d_C + i * strideC;

            const int rowsA = transpose_A ? K : M;
            const int colsA = transpose_A ? M : K;
            const int rowsB = transpose_B ? N : K;
            const int colsB = transpose_B ? K : N;

            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> A(Ai, rowsA, colsA);
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> B(Bi, rowsB, colsB);
            Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> C(Ci, M, N);

            if (accumulate) {
                if (transpose_A && transpose_B) C.noalias() += alpha * A.transpose() * B.transpose();
                else if (transpose_A)           C.noalias() += alpha * A.transpose() * B;
                else if (transpose_B)           C.noalias() += alpha * A * B.transpose();
                else                            C.noalias() += alpha * A * B;
            } else {
                if (transpose_A && transpose_B) C.noalias() = alpha * A.transpose() * B.transpose();
                else if (transpose_A)           C.noalias() = alpha * A.transpose() * B;
                else if (transpose_B)           C.noalias() = alpha * A * B.transpose();
                else                            C.noalias() = alpha * A * B;
            }
        }
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    sycl::queue& workq = gpu::GPUHandle::syclqueue();

    double beta = accumulate ? 1.0 : 0.0;

    int lda = transpose_A ? K : N;  // A: M×K or K×M（row-major）
    int ldb = transpose_B ? N : K;  // B: K×N or N×K
    int ldc = N;                    // C: M×N

    // Row-major → col-major: C^T = op(B)^T * op(A)^T
    const oneapi::mkl::transpose syOpA = transpose_A ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    const oneapi::mkl::transpose syOpB = transpose_B ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;

    oneapi::mkl::blas::column_major::gemm_batch(
        workq,
        syOpB, syOpA,
        N, M, K,
        alpha,
        d_B, ldb, strideB,
        d_A, lda, strideA,
        beta,
        d_C, ldc, strideC,
        batchCount
    );
#endif // !GANSU_CPU_ONLY
}

/**
 * @brief Computes the weighted sum of two matrices using cuBLAS.
 * @param d_matrix_A Device pointer to the size x size matrix
 * @param d_matrix_B Device pointer to the size x size matrix
 * @param d_matrix_C Device pointer to store the result
 * @param weight_A Weight of the matrix A
 * @param weight_B Weight of the matrix B
 * @param size Size of the matrix (size x size)
 * @details The matrix weighted sum is computed as \f$ C = \alpha A + \beta B \f$.

void weightedMatrixSum(sycl::queue& q, const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, double weight_A, double weight_B, int size) {
    const double alpha = weight_A;
    const double beta  = weight_B;
    const size_t n = size * size;

    auto ev_copy = q.memcpy(d_matrix_C, d_matrix_B, sizeof(double) * n);
    auto ev_scal = oneapi::mkl::blas::column_major::scal( q, n, beta, d_matrix_C, 1, {ev_copy});
    auto ev_axpy = oneapi::mkl::blas::column_major::axpy( q, n, alpha, d_matrix_A, 1, d_matrix_C, 1, {ev_scal});
    ev_axpy.wait();
}
*/
sycl::event weightedMatrixSum(sycl::queue& q, const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, double weight_A, double weight_B, int size) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path ===
        const size_t n = (size_t)size * size;
        #pragma omp parallel for
        for (size_t i = 0; i < n; i++) {
            d_matrix_C[i] = weight_A * d_matrix_A[i] + weight_B * d_matrix_B[i];
        }
        return sycl::event{}; 
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    const size_t n = size * size;
    return q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        d_matrix_C[i] = weight_A * d_matrix_A[i] + weight_B * d_matrix_B[i];
    });
#endif // !GANSU_CPU_ONLY
}

/*
void weightedMatrixSum(const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, const double weight_A, const double weight_B, const int size) {
    //cublasManager cublas;
   sycl::queue& workq = GPUHandle::syclqueue();
    sycl::event ev;

    const real_t alpha = weight_A;
    const real_t beta = weight_B;

    // Perform weighted matrix sum
try {
     ev = oneapi::mkl::blas::column_major::omatadd(
        workq,
        oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
        size, size,
        alpha, d_matrix_A, size,
// May be "dpct::get_value(&alpha, q_ct1)"
        beta, d_matrix_B, size,
        d_matrix_C, size
    );
    ev.wait_and_throw();
}
catch (oneapi::mkl::lapack::invalid_argument const& e) {
    std::cerr << "Invalid argument in omatadd: " << e.what() << std::endl;
}
catch (sycl::exception const& e) {
    std::cerr << "SYCL exception during omatadd: " << e.what() << std::endl;
}
}
*/

/**
* @brief Computes the addition of two matrices using cuBLAS.
* @param d_matrix_A Device pointer to the size x size matrix
* @param d_matrix_B Device pointer to the size x size matrix
* @param d_matrix_C Device pointer to store the result
* @param size Size of the matrix (size x size)
* @details The matrix subtraction is computed as \f$ C = A + B \f$.
*/
sycl::event matrixAddition(sycl::queue& q, const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, const int size) {
   return weightedMatrixSum(q, d_matrix_A, d_matrix_B, d_matrix_C, 1.0, 1.0, size);
}


/**
 * @brief Computes the subtraction of two matrices using cuBLAS.
 * @param d_matrix_A Device pointer to the size x size matrix
 * @param d_matrix_B Device pointer to the size x size matrix
 * @param d_matrix_C Device pointer to store the result
 * @param size Size of the matrix (size x size)
 * @details The matrix subtraction is computed as \f$ C = A - B \f$.
 */
sycl::event matrixSubtraction(sycl::queue& q, const double* d_matrix_A, const double* d_matrix_B, double* d_matrix_C, const int size) {
    return weightedMatrixSum(q, d_matrix_A, d_matrix_B, d_matrix_C, 1.0, -1.0, size);
}

sycl::event matrixSubtractionInPlace(sycl::queue& q, const double* d_matrix_A, double* d_matrix_B, double* d_matrix_C, const int size){
    return weightedMatrixSum(q, d_matrix_A, d_matrix_B, d_matrix_C, 1.0, -1.0, size);
}

/**
 * @brief Computes the inner product of two vectors using cuBLAS.
 * @param d_vector_A Device pointer to the vector A
 * @param d_vector_B Device pointer to the vector B
 * @param size Size of the vector
 * @return The inner product of the two vectors
 * @details The inner product is computed as \f$ result = \sum_{i=1}^{size} A_i B_i \f$.
 */
double innerProduct(const double* d_vector_A, const double* d_vector_B, const int size) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path ===
        return Eigen::Map<const Eigen::VectorXd>(d_vector_A, size).dot(
               Eigen::Map<const Eigen::VectorXd>(d_vector_B, size));
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    //cublasManager cublas;
    sycl::queue& workq = GPUHandle::syclqueue();

    real_t result;
    real_t * d_result = tracked_syclMalloc<real_t>(1, workq);
    oneapi::mkl::blas::column_major::dot(
        workq,
        size,
        d_vector_A, 1,
        d_vector_B, 1,
        d_result
    );
    workq.memcpy(&result, d_result, sizeof(real_t)).wait();
    tracked_syclFree(d_result);
/*
    cublasDdot(
        cublasHandle,
        size,
        d_vector_A, 1,
        d_vector_B, 1,
        &result
    );
*/
    return result;
#endif // !GANSU_CPU_ONLY
}


/**
 * @brief Computes the inverse of the square root of the vector.
 * 
 * This function computes the inverse of the square root of each value of the vector.
 * 
 * @param d_vectors Device pointer to the vector.
 * @param size Number of the vector.
 */
void invertSqrtElements(real_t* d_vectors, const size_t size, const double threshold) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        #pragma omp parallel for
        for (size_t i = 0; i < size; i++) {
            d_vectors[i] = (d_vectors[i] < threshold) ? 0.0 : 1.0 / std::sqrt(d_vectors[i]);
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
    sycl::queue& workq = GPUHandle::syclqueue();
    size_t blockSize = 256;
    size_t numBlocks = (size + blockSize - 1) / blockSize;
    /*
    DPCT1049:56: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    {
        workq.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(numBlocks) * sycl::range<1>(blockSize), sycl::range<1>(blockSize)),
            [=](sycl::nd_item<1> item_ct1) {
//                inverseSqrt_kernel(item_ct1, d_vectors, size, threshold);

    const size_t idx = item_ct1.get_global_id(0);
    if (idx < size) {
        double value = d_vectors[idx];
        if (value < threshold) {
            d_vectors[idx] = 0.0; // Avoid division by zero
        }else{
            /*
            DPCT1013:275: The rounding mode could not be specified and the
            generated code may have different accuracy than the original code.
            Verify the correctness. SYCL math built-in function rounding mode is
            aligned with OpenCL C 1.2 standard.
            */
            d_vectors[idx] = 1.0 / sycl::sqrt(value);
        }
    }
            }).wait();
    }
#endif
}

void sqrtElements(real_t* d_vectors, const size_t size) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // Match the GPU sqrt_kernel behaviour: clamp values below `threshold`
        // to `threshold` before taking the square root.  Callers always pass
        // eigenvalues of positive-semidefinite matrices (overlap, density,
        // ...), so a slightly negative value is just floating-point noise.
        // Without the clamp std::sqrt would produce NaN.
        const double threshold = 1e-8;
        #pragma omp parallel for
        for (size_t i = 0; i < size; i++) {
            double v = d_vectors[i];
            if (v < threshold) v = threshold;
            d_vectors[i] = std::sqrt(v);
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
    sycl::queue& workq = GPUHandle::syclqueue();
    size_t blockSize = 256;
    size_t numBlocks = (size + blockSize - 1) / blockSize;
    {
      workq.parallel_for(
          sycl::nd_range<1>(sycl::range<1>(numBlocks) * sycl::range<1>(blockSize), sycl::range<1>(blockSize)),
          [=](sycl::nd_item<1> item_ct1) {
//              sqrt_kernel(item_ct1, d_vectors, size, 0.);
          const double threshold = 0.;

    const size_t idx = item_ct1.get_global_id(0);
    if (idx < size) {
        double value = d_vectors[idx];
        if (value < threshold) {
//            d_eigenvalues[idx] = 0.0; // Avoid division by zero
            d_vectors[idx] = threshold; // Avoid division by zero
        }else{
            d_vectors[idx] = sycl::sqrt(value);
        }
    }

          }).wait();
    }
#endif
}

/**
 * @brief Transpose a matrix in place.
 * @param d_matrix Device pointer to the matrix
 * @param size Size of the matrix (size x size)
 * @details This function transposes a matrix in place using shared memory.
 * @details The size of the matrix is size x size.
 */
 void transposeMatrixInPlace(real_t* d_matrix, const int size) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // In-place transpose using Eigen
        Eigen::Map<Eigen::MatrixXd> M(d_matrix, size, size);
        M.transposeInPlace();
        return;
#ifndef GANSU_CPU_ONLY
    }
    sycl::queue& workq = GPUHandle::syclqueue();
    sycl::range<2> blockSize(WARP_SIZE, WARP_SIZE);
    sycl::range<2> gridSize((size + WARP_SIZE - 1) / WARP_SIZE,
                        (size + WARP_SIZE - 1) / WARP_SIZE);
    /*
    DPCT1049:57: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
try {
    auto event = workq.submit([&](sycl::handler& cgh){
    sycl::local_accessor<real_t, 2> s_src(blockSize, cgh);
    sycl::local_accessor<real_t, 2> s_dst(blockSize, cgh);

    cgh.parallel_for(
//    dpct::get_in_order_queue().parallel_for(
        sycl::nd_range<2>(gridSize * blockSize, blockSize),
        [=](sycl::nd_item<2> item_ct1) {
//            transposeMatrixInPlace_kernel(d_matrix, size, s_src, s_dst);

    const size_t xid = item_ct1.get_global_id(0);
    const size_t yid = item_ct1.get_global_id(1);
    const int l_xid = item_ct1.get_local_id(0);
    const int l_yid = item_ct1.get_local_id(1);
    const int b_xid = item_ct1.get_group(0);
    const int b_yid = item_ct1.get_group(1);

    bool in_bounds = (xid < size) && (yid < size);
    bool do_work = in_bounds && !(b_xid < b_yid || xid < yid);

    item_ct1.barrier(sycl::access::fence_space::local_space);

    if (do_work) {
    //__shared__ real_t s_src[WARP_SIZE][WARP_SIZE];
    //__shared__ real_t s_dst[WARP_SIZE][WARP_SIZE];

    s_src[l_yid][l_xid] = d_matrix[yid * size + xid];
    s_dst[l_yid][l_xid] = d_matrix[xid * size + yid];
    }

    item_ct1.barrier(sycl::access::fence_space::local_space);

    if (do_work) {
    d_matrix[yid * size + xid] = s_dst[l_yid][l_xid];
    d_matrix[xid * size + yid] = s_src[l_yid][l_xid];
    }

    });
    });
    event.wait_and_throw();
}
catch (sycl::exception const& e) {
    std::cerr << "transposeMatrixInPlace SYCL exception: " << e.what() << std::endl;
}
catch (std::exception const& e) {
    std::cerr << "transposeMatrixInPlace Other exception: " << e.what() << std::endl;
}
#endif
}

void makeDiagonalMatrix(const real_t* d_vector, real_t* d_matrix, const int size) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        std::memset(d_matrix, 0, (size_t)size * size * sizeof(real_t));
        for (int i = 0; i < size; i++) {
            d_matrix[i * size + i] = d_vector[i]; // row-major: diagonal at (i, i)
        }
        return;
#ifndef GANSU_CPU_ONLY
    }    
    //cublasManager cublas;
    sycl::queue& workq = GPUHandle::syclqueue();

    workq.memset(d_matrix, 0, size * size * sizeof(real_t)).wait();

    oneapi::mkl::blas::column_major::copy(workq, size, d_vector, 1, d_matrix, size + 1).wait();
#endif
}

 real_t computeMatrixTrace(const real_t *d_matrix, const int size) try {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        real_t trace = 0.0;
        for (int i = 0; i < size; i++) {
            trace += d_matrix[i * size + i];
        }
        return trace;
#ifndef GANSU_CPU_ONLY
    }
    sycl::queue& workq = GPUHandle::syclqueue();

    real_t zero = 0;
    real_t* d_trace = tracked_syclMalloc<real_t>(1,workq);
    workq.memset(d_trace, 0, sizeof(real_t)).wait();

    real_t h_trace = 0.0;

//    void getMatrixTrace(queue& q, const float* d_matrix, float* d_trace, int num_basis) {
    workq.submit([&](sycl::handler& cgh) {
        auto red = sycl::reduction(d_trace, sycl::plus<>());
        cgh.parallel_for(sycl::range<1>(size), red, [=](sycl::id<1> i, auto& sum) {
            int idx = i[0];
            sum += d_matrix[idx * size + idx];
        });
    }).wait();

    workq.memcpy(&h_trace, d_trace, sizeof(real_t)).wait();
    tracked_syclFree(d_trace);

    return h_trace;
#endif
}
 catch (sycl::exception const &exc) {
   std::cerr << exc.what() << "Exception caught at file:" << __FILE__
             << ", line:" << __LINE__ << std::endl;
   std::exit(1);
}

/*
real_t computeMatrixTrace(const real_t* d_matrix, const int size) {
    sycl::queue& workq = GPUHandle::syclqueue();

    real_t h_trace = 0.0;

//    void getMatrixTrace(queue& q, const float* d_matrix, float* d_trace, int num_basis) {
    workq.submit([&](sycl::handler& cgh) {
        auto red = sycl::reduction(&h_trace, sycl::plus<real_t>());
        const int num_threads_per_block = 1024;
        const int num_blocks = (size + num_threads_per_block - 1) / num_threads_per_block;
        const int total_threads = num_blocks * num_threads_per_block;

        cgh.parallel_for(
            sycl::range<1>(total_threads), red,
            [=](sycl::id<1> idx, auto& sum) {
                int tid = idx[0];
                if (tid < size) {
                    sum += d_matrix[tid * size + tid];
                }
            });
    }).wait();

    return h_trace;
}
*/

template<Int1eMethod METHOD, int IDX>
sycl::event submit_overlap_kernel(sycl::queue& workq, sycl::nd_range<1> launch_range,
    real_t* d_overlap_matrix, real_t* d_core_hamiltonian_matrix,
    PrimitiveShell* d_primitive_shells, real_t* d_cgto_normalization_factors,
    ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, size_t num_shell_pairs, int num_basis)
//    const std::vector<sycl::event>& deps = {})
{
    return workq.submit([&](sycl::handler& cgh){
//        if (!deps.empty()) cgh.depends_on(deps);
        cgh.parallel_for(
            launch_range,
            [=](sycl::nd_item<1> item_ct1)
            {
                launch_overlap_kinetic_kernel<METHOD,IDX>(
                    item_ct1, d_overlap_matrix, d_core_hamiltonian_matrix, d_primitive_shells,
                    d_cgto_normalization_factors, shell_s0, shell_s1, num_shell_pairs, num_basis);
            });
    });
}

template<Int1eMethod METHOD, int IDX>
sycl::event submit_nuclear_kernel(sycl::queue& workq, sycl::nd_range<1> launch_range, 
    real_t* g_nucattr, PrimitiveShell* g_shell, const real_t* g_cgto_normalization_factors,
    Atom* g_atom, const int num_atoms, ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
    size_t num_threads, int num_basis, const real_t* g_boys_grid,
    const sycl::event& dep)
{
    return workq.submit([&](sycl::handler& cgh){
        cgh.depends_on(dep);
        cgh.parallel_for(
            launch_range,
            [=](sycl::nd_item<1> item_ct1)
            {
                launch_nuclear_attraction_kernel<METHOD, IDX>(
                    item_ct1, g_nucattr, g_shell, g_cgto_normalization_factors,
                    g_atom, num_atoms, shell_s0, shell_s1,
                    num_threads, num_basis, g_boys_grid);
            });
    });
}

#define DISPATCH_CASE(IDX)                                            \
case IDX: {                                                           \
    auto e1 = submit_overlap_kernel<METHOD, IDX>(                          \
             workq, launch_range,                                     \
             d_overlap_matrix,                                        \
             d_core_hamiltonian_matrix,                               \
             d_primitive_shells,                                      \
             d_cgto_normalization_factors,                            \
             shell_s0, shell_s1,                                      \
             num_shell_pairs, num_basis);                             \
                                                                      \
    return  submit_nuclear_kernel<METHOD, IDX>(                          \
             workq, launch_range,                                     \
             d_core_hamiltonian_matrix,                               \
             d_primitive_shells,                                      \
             d_cgto_normalization_factors,                            \
             d_atoms, num_atoms,                                      \
             shell_s0, shell_s1,                                      \
             num_shell_pairs, num_basis,                              \
             d_boys_grid, e1);                                      \
}

template<Int1eMethod METHOD>
sycl::event dispatch_pair_idx(sycl::queue& workq, sycl::nd_range<1> launch_range,
    real_t* d_overlap_matrix, real_t* d_core_hamiltonian_matrix, PrimitiveShell* d_primitive_shells,
    real_t* d_cgto_normalization_factors, Atom* d_atoms, int num_atoms,
    ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, size_t num_shell_pairs,
    int num_basis, real_t* d_boys_grid, int idx)
//    const std::vector<sycl::event>& deps = {})
{
//    sycl::event e1, e2;
    switch(idx)
    {
/*    case 0: e1 = submit_overlap_kernel<METHOD,0>(workq, launch_range,
                         d_overlap_matrix,
                         d_core_hamiltonian_matrix, d_primitive_shells,
                         d_cgto_normalization_factors, shell_s0, shell_s1,
                         num_shell_pairs, num_basis);

            e2 = submit_nuclear_kernel<METHOD,0>(workq, launch_range,
                         d_core_hamiltonian_matrix, d_primitive_shells,
                         d_cgto_normalization_factors, d_atoms, num_atoms, shell_s0,
                         shell_s1, num_shell_pairs, num_basis, d_boys_grid, e1);
            break;
*/
    DISPATCH_CASE(0); DISPATCH_CASE(1);
    DISPATCH_CASE(2); DISPATCH_CASE(3);
    DISPATCH_CASE(4); DISPATCH_CASE(5);
    DISPATCH_CASE(6); DISPATCH_CASE(7);
    DISPATCH_CASE(8); DISPATCH_CASE(9);
    DISPATCH_CASE(10); DISPATCH_CASE(11);
    DISPATCH_CASE(12); DISPATCH_CASE(13);
    DISPATCH_CASE(14);
    default: {
    auto e1 = workq.submit([&](sycl::handler& cgh){
//        if (!deps.empty()) cgh.depends_on(deps);
        cgh.parallel_for(
            launch_range,
            [=](sycl::nd_item<1> item_ct1)
            {
                compute_kinetic_energy_integral(item_ct1,
                    d_overlap_matrix, d_core_hamiltonian_matrix, d_primitive_shells,
                    d_cgto_normalization_factors, shell_s0, shell_s1, num_shell_pairs, num_basis);  
         });
    });
    return workq.submit([&](sycl::handler& cgh){
        cgh.depends_on(e1);
        cgh.parallel_for(
            launch_range,
            [=](sycl::nd_item<1> item_ct1)
            {
                compute_nuclear_attraction_integral(item_ct1,
                    d_core_hamiltonian_matrix, d_primitive_shells,
                    d_cgto_normalization_factors, d_atoms, num_atoms, shell_s0, shell_s1,
                    num_shell_pairs, num_basis, d_boys_grid);
            });
    });
    }

    }
}

/**
 * @brief Compute Core Hamiltonian Matrix (one electron integrals)
 * @param shell_type_infos Information of the shell types
 * @param d_primitive_shells Device pointer to the primitive shells
 * @param d_boys_grid Device pointer to the grid values of the Boys function
 * @param d_cgto_normalization_factors Device pointer to the normalization factors of the contracted Gaussian-type orbitals
 * @param d_overlap_matrix Device pointer to the overlap matrix to store the result
 * @param d_core_hamiltonian_matrix Device pointer to the core Hamiltonian matrix to store the result
 * @param num_atoms Number of atoms
 * @param num_basis Number of basis functions
 * @details This function computes the core Hamiltonian matrix and the overlap matrix.
 */
void computeCoreHamiltonianMatrix(
    const std::vector<ShellTypeInfo> &shell_type_infos, Atom *d_atoms,
    PrimitiveShell *d_primitive_shells, real_t *d_boys_grid,
    real_t *d_cgto_normalization_factors, real_t *d_overlap_matrix,
    real_t *d_core_hamiltonian_matrix, const int num_atoms, const int num_basis,
    const std::string int1e_method,
    const bool verbose) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path: use Obara-Saika/McMurchie-Davidson integral engine ===
        gansu::cpu::computeCoreHamiltonianMatrix(
            shell_type_infos, d_atoms, d_primitive_shells,
            d_cgto_normalization_factors,
            d_overlap_matrix, d_core_hamiltonian_matrix,
            num_atoms, num_basis);

        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    sycl::queue& workq = GPUHandle::syclqueue();


    Int1eMethod method;

    if(int1e_method == "md") method = int1e_md;
    else if(int1e_method == "os") method = int1e_os;
    else method = method = int1e_hybrid;

    // compute the core Hamiltonian matrix
    const int threads_per_block = 128; // the number of threads per block

    const int shell_type_count = shell_type_infos.size();

    workq.memset(d_overlap_matrix, 0, sizeof(real_t) * num_basis * num_basis) .wait();
    workq.memset(d_core_hamiltonian_matrix, 0, sizeof(real_t) * num_basis * num_basis) .wait();

    // Call the kernel functions from (s0|s1),... (e.g. (f|f), (d|f), (d|d), (s|d), (p|d), (d|d) for s, p, d, f shells)
    std::vector<sycl::event> evs_nuclear = {};
    sycl::event e1, ev_nuclear;

    for (int s0 = shell_type_count-1; s0 >= 0; s0--) {
        for (int s1 = shell_type_count-1; s1 >= s0; s1--) {
            const ShellTypeInfo shell_s0 = shell_type_infos[s0];
            const ShellTypeInfo shell_s1 = shell_type_infos[s1];
            const int idx = s1*(s1+1)/2 + s0;

            const int num_shell_pairs = (s0==s1) ? (shell_s0.count*(shell_s0.count+1)/2) : (shell_s0.count*shell_s1.count); // the number of pairs of primitive shells = the number of threads
            const int num_blocks = (num_shell_pairs + threads_per_block - 1) / threads_per_block; // the number of blocks

            if(verbose){
                std::cout << "(" << shell_type_to_shell_name(s0) << "|" << shell_type_to_shell_name(s1) << "): ";
                std::cout << "|" << shell_type_to_shell_name(s0) << "|=" << shell_s0.count << ", ";
                std::cout << "|" << shell_type_to_shell_name(s1) << "|=" << shell_s1.count << ", ";
                std::cout << "|[a|b]|=" << num_shell_pairs << ", ";
                std::cout << "num_blocks: " << num_blocks << std::endl;
            }

            int index = (2*(shell_type_count-1)-s0+1)*s0 / 2 + s1;
            // printf("(s0,s1) = (%d, %d), idx = %d\n", s0, s1, index);


            // call the kernel functions
    sycl::range<1> blocks(num_blocks);
    sycl::range<1> threads(threads_per_block);
    sycl::nd_range<1> launch_range(blocks * threads, threads);


//launch_overlap_kinetic_kernel( int a, int b, real_t* g_overlap, real_t* g_kinetic, const PrimitiveShell *g_shell, const real_t* g_cgto_normalization_factors, const ShellTypeInfo shell_s0, const ShellTypeInfo shell_s1, const size_t num_threads, const int num_basis)

            switch(method)
            {
            case int1e_md:
                 ev_nuclear = dispatch_pair_idx<int1e_md>(workq,
                     launch_range, d_overlap_matrix, d_core_hamiltonian_matrix,
                     d_primitive_shells, d_cgto_normalization_factors, d_atoms, num_atoms,
                     shell_s0, shell_s1, num_shell_pairs, num_basis, d_boys_grid,
//                     idx, evs_nuclear);
                     idx);
                  break;

            case int1e_os:
                 ev_nuclear = dispatch_pair_idx<int1e_os>(workq,
                     launch_range, d_overlap_matrix, d_core_hamiltonian_matrix,
                     d_primitive_shells, d_cgto_normalization_factors, d_atoms, num_atoms,
                     shell_s0, shell_s1, num_shell_pairs, num_basis, d_boys_grid,
//                     idx, evs_nuclear);
                     idx);
                  break;

            case int1e_hybrid:
                 ev_nuclear = dispatch_pair_idx<int1e_hybrid>(workq,
                     launch_range, d_overlap_matrix, d_core_hamiltonian_matrix,
                     d_primitive_shells, d_cgto_normalization_factors, d_atoms, num_atoms,
                     shell_s0, shell_s1, num_shell_pairs, num_basis, d_boys_grid,
//                     idx, evs_nuclear);
                     idx);
                  break;
            }
            evs_nuclear.push_back(ev_nuclear);
        }
    }
//    work_dev.queues_wait_and_throw();

    const size_t threads = static_cast<size_t>(num_basis) * num_basis;
    sycl::event ev_symS = workq.submit([&](sycl::handler& cgh){
    cgh.depends_on(evs_nuclear);  
    cgh.parallel_for(sycl::range<1>(threads),
                       [=](sycl::id<1> item) {
                           matrixSymmetrization(item, d_overlap_matrix, num_basis);
                       });
    });
    sycl::event ev_symH = workq.submit([&](sycl::handler& cgh){
    cgh.depends_on(ev_symS);
    cgh.parallel_for(sycl::range<1>(threads),
                       [=](sycl::id<1> item) {
                           matrixSymmetrization(item, d_core_hamiltonian_matrix,
                                                 num_basis);
                       });
    });
    ev_symH.wait();
#endif // !GANSU_CPU_ONLY
}

/**
 * @brief Compute Core Hamiltonian Matrix (one electron integrals)
 * @param shell_type_infos Information of the shell types
 * @param d_primitive_shells Device pointer to the primitive shells
 * @param d_boys_grid Device pointer to the grid values of the Boys function
 * @param d_cgto_normalization_factors Device pointer to the normalization factors of the contracted Gaussian-type orbitals
 * @param d_overlap_matrix Device pointer to the overlap matrix to store the result
 * @param d_core_hamiltonian_matrix Device pointer to the core Hamiltonian matrix to store the result
 * @param num_atoms Number of atoms
 * @param num_basis Number of basis functions
 * @details This function computes the core Hamiltonian matrix and the overlap matrix.
 */
/*
void computeCoreHamiltonianMatrix(
    const std::vector<ShellTypeInfo> &shell_type_infos, Atom *d_atoms,
    PrimitiveShell *d_primitive_shells, real_t *d_boys_grid,
    real_t *d_cgto_normalization_factors, real_t *d_overlap_matrix,
    real_t *d_core_hamiltonian_matrix, const int num_atoms, const int num_basis,
    const std::string int1e_method,
    const bool verbose) try {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path: use Obara-Saika/McMurchie-Davidson integral engine ===
        gansu::cpu::computeCoreHamiltonianMatrix(
            shell_type_infos, d_atoms, d_primitive_shells,
            d_cgto_normalization_factors,
            d_overlap_matrix, d_core_hamiltonian_matrix,
            num_atoms, num_basis);

        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    sycl::queue& workq = GPUHandle::syclqueue();

    Int1eMethod method;

    if(int1e_method == "md") method = int1e_md;
    else if(int1e_method == "os") method = int1e_os;
    else method = method = int1e_hybrid;

    // compute the core Hamiltonian matrix
    const int threads_per_block = 128; // the number of threads per block

    const int shell_type_count = shell_type_infos.size();

    workq.memset(d_overlap_matrix, 0, sizeof(real_t) * num_basis * num_basis)
        .wait();
    workq
        .memset(d_core_hamiltonian_matrix, 0,
                sizeof(real_t) * num_basis * num_basis)
        .wait();

    // Call the kernel functions from (s0|s1),... (e.g. (f|f), (d|f), (d|d), (s|d), (p|d), (d|d) for s, p, d, f shells)
    for (int s0 = shell_type_count-1; s0 >= 0; s0--) {
        for (int s1 = shell_type_count-1; s1 >= s0; s1--) {
            const ShellTypeInfo shell_s0 = shell_type_infos[s0];
            const ShellTypeInfo shell_s1 = shell_type_infos[s1];

            const int num_shell_pairs = (s0==s1) ? (shell_s0.count*(shell_s0.count+1)/2) : (shell_s0.count*shell_s1.count); // the number of pairs of primitive shells = the number of threads
            const int num_blocks = (num_shell_pairs + threads_per_block - 1) / threads_per_block; // the number of blocks

            if(verbose){
                std::cout << "(" << shell_type_to_shell_name(s0) << "|" << shell_type_to_shell_name(s1) << "): ";
                std::cout << "|" << shell_type_to_shell_name(s0) << "|=" << shell_s0.count << ", ";
                std::cout << "|" << shell_type_to_shell_name(s1) << "|=" << shell_s1.count << ", ";
                std::cout << "|[a|b]|=" << num_shell_pairs << ", ";
                std::cout << "num_blocks: " << num_blocks << std::endl;
            }

            int index = (2*(shell_type_count-1)-s0+1)*s0 / 2 + s1;
            // printf("(s0,s1) = (%d, %d), idx = %d\n", s0, s1, index);


            // call the kernel functions
//    dpct::dim3 blocks(num_blocks,1,1);
//    dpct::dim3 threads(threads_per_block,1,1);
    sycl::range<1> blocks(num_blocks);
    sycl::range<1> threads(threads_per_block);


//launch_overlap_kinetic_kernel( int a, int b, real_t* g_overlap, real_t* g_kinetic, const PrimitiveShell *g_shell, const real_t* g_cgto_normalization_factors, const ShellTypeInfo shell_s0, const ShellTypeInfo shell_s1, const size_t num_threads, const int num_basis)
            workq.submit([&](sycl::handler& cgh){
//            sycl::event e1 = streams[index].submit([&](sycl::handler& cgh){
            cgh.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                       [=](sycl::nd_item<1> item_ct1) {
                launch_overlap_kinetic_kernel( item_ct1,
                    s0, s1, method, d_overlap_matrix,
                    d_core_hamiltonian_matrix, d_primitive_shells,
                    d_cgto_normalization_factors, shell_s0, shell_s1,
                    num_shell_pairs, num_basis);
            });
            });
            workq.submit([&](sycl::handler& cgh){
//            cgh.depends_on(e1); //明示的依存
            cgh.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                       [=](sycl::nd_item<1> item_ct1) {
                launch_nuclear_attraction_kernel( item_ct1,
                    s0, s1, method, d_core_hamiltonian_matrix, d_primitive_shells,
                    d_cgto_normalization_factors, d_atoms, num_atoms, shell_s0,
                    shell_s1, num_shell_pairs, num_basis, d_boys_grid);
            });
            });
        }
    }
//    work_dev.queues_wait_and_throw();
    workq.wait();

    const size_t threads = static_cast<size_t>(num_basis) * num_basis;
    workq.submit([&](sycl::handler& cgh){
    cgh.parallel_for(sycl::range<1>(threads),
                       [=](sycl::id<1> item) {
                           matrixSymmetrization(item, d_overlap_matrix, num_basis);
                       });
    });
    workq.submit([&](sycl::handler& cgh){
    cgh.parallel_for(sycl::range<1>(threads),
                       [=](sycl::id<1> item) {
                           matrixSymmetrization(item, d_core_hamiltonian_matrix,
                                                 num_basis);
                       });
    });

#endif // !GANSU_CPU_ONLY
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
*/

int get_index_2to1_horizontal(int i, int j, const int n)
{
    if (i > j) std::swap(i, j);
    return j - static_cast<int>(i * (i - 2 * n + 1) / 2);
}

size_t makeShellPairTypeInfo(const std::vector<ShellTypeInfo>& shell_type_infos, std::vector<ShellPairTypeInfo>& shell_pair_type_infos)
{
    // Make shell-pair type infos: 
    const int shell_type_count = shell_type_infos.size();

    size_t num_primitive_shell_pairs = 0;
    for (int s0 = 0; s0 < shell_type_count; ++s0) {
        for (int s1 = s0; s1 < shell_type_count; ++s1) {
            const ShellTypeInfo shell_s0 = shell_type_infos[s0];
            const ShellTypeInfo shell_s1 = shell_type_infos[s1];
            const size_t num_bra = (s0 == s1) ? shell_s0.count * (shell_s0.count + 1) / 2 : shell_s0.count * shell_s1.count;
            shell_pair_type_infos[get_index_2to1_horizontal(s0, s1, shell_type_count)] = {num_bra, num_primitive_shell_pairs};
            num_primitive_shell_pairs += num_bra;
        }
    }

    return num_primitive_shell_pairs;
}

template<int IDX>
sycl::event submit_eri_kernel(sycl::queue& workq, sycl::nd_range<1> launch_range,
    real_t* d_eri_matrix, const PrimitiveShell* d_primitive_shells, const real_t* d_cgto_normalization_factors,
    const ShellTypeInfo shell_s0, const ShellTypeInfo shell_s1, const ShellTypeInfo shell_s2,
    const ShellTypeInfo shell_s3, // s0=s1=s2=s3
    const size_t num_braket, const real_t schwarz_screening_threshold, const real_t* d_schwarz_upper_bound_factors,
    const int num_basis, const real_t* d_boys_grid, const size_t head_bra, const size_t head_ket, bool use_md)
{
    return workq.submit([&](sycl::handler& cgh){
        cgh.parallel_for(launch_range,
            [=](sycl::nd_item<1> item_ct1) {
            launch_eri_kernel<IDX>(item_ct1,
              d_eri_matrix, d_primitive_shells,
              d_cgto_normalization_factors, shell_s0, shell_s1, shell_s2,
              shell_s3, num_braket, schwarz_screening_threshold,
              d_schwarz_upper_bound_factors, num_basis, d_boys_grid, head_bra,
              head_ket, use_md);
        });
    });
}

#define ERI_CASE(IDX) \
case IDX: {\
    auto ev = submit_eri_kernel<IDX>( \
        workq, launch_range, \
        d_eri_matrix, d_primitive_shells, \
        d_cgto_normalization_factors, \
        shell_s0, shell_s1, shell_s2, shell_s3, \
        num_braket, schwarz_screening_threshold, \
        d_schwarz_upper_bound_factors, \
        num_basis, d_boys_grid, \
        head_bra, head_ket, use_md); \
    break; \
}

void computeERIMatrix(
    const std::vector<ShellTypeInfo> &shell_type_infos,
    const std::vector<ShellPairTypeInfo> &shell_pair_type_infos,
    const PrimitiveShell *d_primitive_shells, const real_t *d_boys_grid,
    const real_t *d_cgto_normalization_factors, real_t *d_eri_matrix,
    const real_t *d_schwarz_upper_bound_factors,
    const real_t schwarz_screening_threshold, const int num_basis,
    const bool verbose) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path: McMurchie-Davidson ERI engine ===
        gansu::cpu::computeERIMatrix(
            shell_type_infos, d_primitive_shells, d_cgto_normalization_factors,
            d_eri_matrix, num_basis);

        return;
#ifndef GANSU_CPU_ONLY
    }
 
    // === GPU path ===
    sycl::queue& workq = GPUHandle::syclqueue();

    // Zero-initialize ERI matrix (kernels use atomicAdd)
    //cudaMemset(d_eri_matrix, 0, (size_t)num_basis * num_basis * num_basis * num_basis * sizeof(real_t));
    {
        const size_t bytes = sizeof(real_t) * static_cast<size_t>(num_basis) * num_basis * num_basis * num_basis;
        workq.memset(d_eri_matrix, 0, bytes).wait();
    }

    // compute the electron repulsion integrals
    const int threads_per_block = 256; // the number of threads per block
    const int shell_type_count = shell_type_infos.size();

    // Call the kernel functions from (ss|ss),... (e.g. (ss|ss), (ss|sp), (ss|pp), (sp|sp), (sp|pp), (pp|pp) for s and p shells)

    // list shell-quadruples for sorted shell-type (s0, s1, s2, s3)
    std::vector<std::tuple<int, int, int, int>> shell_quadruples;
    for (int a = 0; a < shell_type_count; ++a) {
        for (int b = a; b < shell_type_count; ++b) {
            for (int c = 0; c < shell_type_count; ++c) {
                for (int d = c; d < shell_type_count; ++d) {
                    if (a < c || (a == c && b <= d)) {
                        shell_quadruples.emplace_back(a, b, c, d);
                    }
                }
            }
        }
    }
    // reverse the order of the shell_quadruples to make it sorted by (s0, s1, s2, s3)
    std::reverse(shell_quadruples.begin(), shell_quadruples.end());


    // make multi stream
    const int num_kernels = shell_quadruples.size();

    // environment variable
    bool use_md = use_md_kernel();

    // for-loop for sorted shell-type (s0, s1, s2, s3)
    for(const auto& quadruple: shell_quadruples) {
        int s0, s1, s2, s3;
        std::tie(s0, s1, s2, s3) = quadruple;

        const ShellTypeInfo shell_s0 = shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = shell_type_infos[s1];
        const ShellTypeInfo shell_s2 = shell_type_infos[s2];
        const ShellTypeInfo shell_s3 = shell_type_infos[s3];

        const size_t num_bra = (s0==s1) ? shell_s0.count*(shell_s0.count+1)/2 : shell_s0.count*shell_s1.count;
        const size_t num_ket = (s2==s3) ? shell_s2.count*(shell_s2.count+1)/2 : shell_s2.count*shell_s3.count;
        const size_t num_braket = ((s0==s2) && (s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket; // equal to the number of threads
        const int num_blocks = (num_braket + threads_per_block - 1) / threads_per_block; // the number of blocks

        const size_t head_bra = shell_pair_type_infos[get_index_2to1_horizontal(s0, s1, shell_type_count)].start_index;
        const size_t head_ket = shell_pair_type_infos[get_index_2to1_horizontal(s2, s3, shell_type_count)].start_index;

      sycl::range<1> blocks(num_blocks);
      sycl::range<1> threads(threads_per_block);
      sycl::nd_range<1> launch_range(blocks * threads, threads);

        switch(eri_idx(s0,s1,s2,s3))
        {
            ERI_CASE(0); ERI_CASE(1);
            ERI_CASE(2); ERI_CASE(3);
            ERI_CASE(4); ERI_CASE(5);

            default:
                auto ev = submit_eri_kernel<6>(workq, launch_range,
                d_eri_matrix, d_primitive_shells, d_cgto_normalization_factors,
                shell_s0, shell_s1, shell_s2, shell_s3,
                num_braket, schwarz_screening_threshold, d_schwarz_upper_bound_factors,
                num_basis, d_boys_grid, head_bra, head_ket, use_md);
            break;        
        }

        if(verbose){
            std::cout << "(" << shell_type_to_shell_name(s0) << shell_type_to_shell_name(s1) << "|" << shell_type_to_shell_name(s2) << shell_type_to_shell_name(s3) << "): ";
            std::cout << "|" << shell_type_to_shell_name(s0) << "|=" << shell_s0.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s1) << "|=" << shell_s1.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s2) << "|=" << shell_s1.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s3) << "|=" << shell_s1.count << ", ";
            std::cout << "|bra|= " << num_bra << ", " ;
            std::cout << "|ket|= " << num_ket << ", " ;
            std::cout << "|braket|= " << num_braket << ", " ;
            std::cout << "num_blocks: " << num_blocks << std::endl;
        }
    }

    workq.wait();

#endif // !GANSU_CPU_ONLY
}


// ============================================================
//  Direct MP2: Half-transform AO ERI with MO coefficients
//  H(mu,nu,la,i) = sum_sigma (mu nu | la sigma) * C(sigma, i)
//  Uses RysERI_half_transform kernel for all shell types.
//  TODO: GPU最適化 — s/p特化カーネルを使えば高速化可能
// ============================================================
void computeHalfTransformedERI(
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells,
    const real_t* d_boys_grid,
    const real_t* d_cgto_normalization_factors,
    real_t* d_half,
    const real_t* d_schwarz_upper_bound_factors,
    const real_t schwarz_screening_threshold,
    const int num_basis,
    const real_t* d_C,
    int i_start,
    int block_occ)
{
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    const int threads_per_block = 256;
    const int shell_type_count = shell_type_infos.size();

    // Generate shell quadruples (same as computeERIMatrix)
    std::vector<std::tuple<int, int, int, int>> shell_quadruples;
    for (int a = 0; a < shell_type_count; ++a)
        for (int b = a; b < shell_type_count; ++b)
            for (int c = 0; c < shell_type_count; ++c)
                for (int d = c; d < shell_type_count; ++d)
                    if (a < c || (a == c && b <= d))
                        shell_quadruples.emplace_back(a, b, c, d);
    std::reverse(shell_quadruples.begin(), shell_quadruples.end());

    std::vector<sycl::event> evs;
    evs.reserve(shell_quadruples.size());

    for (const auto& quadruple : shell_quadruples) {
        int s0, s1, s2, s3;
        std::tie(s0, s1, s2, s3) = quadruple;

        const ShellTypeInfo ss0 = shell_type_infos[s0];
        const ShellTypeInfo ss1 = shell_type_infos[s1];
        const ShellTypeInfo ss2 = shell_type_infos[s2];
        const ShellTypeInfo ss3 = shell_type_infos[s3];

        const size_t num_bra = (s0 == s1) ? ss0.count*(ss0.count+1)/2 : ss0.count*ss1.count;
        const size_t num_ket = (s2 == s3) ? ss2.count*(ss2.count+1)/2 : ss2.count*ss3.count;
        const size_t num_braket = ((s0 == s2) && (s1 == s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket;
        const int num_blocks = (num_braket + threads_per_block - 1) / threads_per_block;

        const size_t head_bra = shell_pair_type_infos[get_index_2to1_horizontal(s0, s1, shell_type_count)].start_index;
        const size_t head_ket = shell_pair_type_infos[get_index_2to1_horizontal(s2, s3, shell_type_count)].start_index;

        evs.push_back(
            workq.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<1>((size_t)num_blocks * threads_per_block, threads_per_block),
                    [=](sycl::nd_item<1> item) {
                        RysERI_half_transform(
                            item,
                            d_half, d_C, i_start, block_occ,
                            d_primitive_shells, d_cgto_normalization_factors,
                            ss0, ss1, ss2, ss3,
                            num_braket, schwarz_screening_threshold,
                            d_schwarz_upper_bound_factors,
                            num_basis, d_boys_grid,
                            head_bra, head_ket);
                    });
            })
        );
    }

    sycl::event::wait(evs);
}

void computeCoefficientMatrix(const real_t *d_fock_matrix,
                              const real_t *d_transform_matrix,
                              real_t *d_coefficient_matrix, const int num_basis,
                              real_t *d_orbital_energies) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation: reuse building blocks (same logic as GPU path) ===
        {
            const int N = num_basis;
            // Allocate temporaries
            std::vector<real_t> tempMatrix(N * N);
            std::vector<real_t> tempSymFock(N * N);
            std::vector<real_t> tempEigenvectors(N * N);
            std::vector<real_t> tempEigenvalues(N);

            // F' = X^T * F * X
            matrixMatrixProduct(d_transform_matrix, d_fock_matrix, tempMatrix.data(), N, true, false);
            matrixMatrixProduct(tempMatrix.data(), d_transform_matrix, tempSymFock.data(), N, false, false);

            // Diagonalize F'
            real_t* eigenval_ptr = (d_orbital_energies != nullptr) ? d_orbital_energies : tempEigenvalues.data();
            eigenDecomposition(tempSymFock.data(), eigenval_ptr, tempEigenvectors.data(), N);

            // C = X * C'  (C' is transposed eigenvectors from eigenDecomposition)
            matrixMatrixProduct(d_transform_matrix, tempEigenvectors.data(), d_coefficient_matrix, N, false, false);
         }
        return;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
//  dpct::device_ext &dev_ct1 = dpct::get_current_device();
//  sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    sycl::queue& workq = GPUHandle::syclqueue();
    // allocate temporary memory
    real_t* d_tempMatrix = nullptr;
    real_t* d_tempSymFockMatrix = nullptr;
    real_t* d_tempEigenvectors = nullptr;
    real_t* d_tempEigenvalues = nullptr; // if d_orbital_energies is nullptr, the eigenvalues are stored in d_tempEigenvalues

    d_tempMatrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    d_tempSymFockMatrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    d_tempEigenvectors = tracked_syclMalloc<real_t>( num_basis * num_basis, workq);

    if (d_orbital_energies == nullptr){
        d_tempEigenvalues = tracked_syclMalloc<real_t>(num_basis, workq);
    } else {
        d_tempEigenvalues = d_orbital_energies;
    }

    // calculate the coefficient matrix using the eigenvectors of the Fock matrix by solving the generalized eigenvalue problem FC = SCE
    // symmetrize the Fock matrix F' = X^T F X
    // temp = X^T F
    sycl::event ev1 = matrixMatrixProduct(workq,
        d_transform_matrix, d_fock_matrix, d_tempMatrix, num_basis,
        true, // transpose the transformation matrix X
        false
    );
    // F' = temp X
    sycl::event ev2 = matrixMatrixProduct(workq,
        d_tempMatrix, d_transform_matrix, d_tempSymFockMatrix, num_basis,
        false, false,
        false, {ev1}
    );

    // diagonalize the symmetrized Fock matrix F'C' = C'E
    sycl::event ev3 = eigenDecomposition(workq, d_tempSymFockMatrix, d_tempEigenvalues, d_tempEigenvectors, num_basis, {ev2});


    // obtain the coefficient matrix from the eigenvectors C = X C'
    sycl::event ev4 = matrixMatrixProduct(workq,
        d_transform_matrix, d_tempEigenvectors, d_coefficient_matrix, num_basis,
        false, false,
        false, {ev3}
    );
    ev4.wait();

    // free the temporary memory
    tracked_syclFree(d_tempMatrix);
    tracked_syclFree(d_tempSymFockMatrix);
    tracked_syclFree(d_tempEigenvectors);

    if (d_orbital_energies == nullptr){
            tracked_syclFree(d_tempEigenvalues);
    }
#endif
}

/**
 * @brief Computes the coefficient matrix from the Fock matrix and the transformation matrix.
 * @param d_fock_matrix Device pointer to the Fock matrix
 * @param d_transform_matrix Device pointer to the transformation matrix
 * @param d_coefficient_matrix Device pointer to store the coefficient matrix
 * @param num_basis Number of basis functions
 * @param d_orbital_energies Device pointer to store the orbital energies, default is nullptr. If nullptr, the orbital energies are stored in the temporary memory allcated inside, otherwise, the orbital energies are stored in the given device memory.
 * @details This function computes the coefficient matrix using the eigenvectors of the Fock matrix by solving the generalized eigenvalue problem \f$FC = SCE \f$.
 * @details To transform the generalized eigenvalue problem to the standard eigenvalue problem \f$FC = CE \f$, the transformation matrix.
 */
/*
void computeCoefficientMatrix(const real_t *d_fock_matrix,
                              const real_t *d_transform_matrix,
                              real_t *d_coefficient_matrix, const int num_basis,
                              real_t *d_orbital_energies) try {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation: reuse building blocks (same logic as GPU path) ===
        {
            const int N = num_basis;
            // Allocate temporaries
            std::vector<real_t> tempMatrix(N * N);
            std::vector<real_t> tempSymFock(N * N);
            std::vector<real_t> tempEigenvectors(N * N);
            std::vector<real_t> tempEigenvalues(N);

            // F' = X^T * F * X
            matrixMatrixProduct(d_transform_matrix, d_fock_matrix, tempMatrix.data(), N, true, false);
            matrixMatrixProduct(tempMatrix.data(), d_transform_matrix, tempSymFock.data(), N, false, false);

            // Diagonalize F'
            real_t* eigenval_ptr = (d_orbital_energies != nullptr) ? d_orbital_energies : tempEigenvalues.data();
            eigenDecomposition(tempSymFock.data(), eigenval_ptr, tempEigenvectors.data(), N);

            // C = X * C'  (C' is transposed eigenvectors from eigenDecomposition)
            matrixMatrixProduct(d_transform_matrix, tempEigenvectors.data(), d_coefficient_matrix, N, false, false);
         }
        return;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
//  dpct::device_ext &dev_ct1 = dpct::get_current_device();
//  sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    sycl::queue& workq = GPUHandle::syclqueue();
    // allocate temporary memory
    real_t* d_tempMatrix = nullptr;
    real_t* d_tempSymFockMatrix = nullptr;
    real_t* d_tempEigenvectors = nullptr;
    real_t* d_tempEigenvalues = nullptr; // if d_orbital_energies is nullptr, the eigenvalues are stored in d_tempEigenvalues

    try {
        d_tempMatrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        if (e.code() == sycl::errc::memory_allocation) {
            std::cerr << "Failed to allocate device memory for temporary matrix " << std::endl;
        }
    }

    try {
        d_tempSymFockMatrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        if (e.code() == sycl::errc::memory_allocation) {
            std::cerr << "Failed to allocate device memory for temporary symmetrized Fock matrix " << std::endl;
        }
    }

    try {
        d_tempEigenvectors = tracked_syclMalloc<real_t>( num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        if (e.code() == sycl::errc::memory_allocation) {
            std::cerr << "Failed to allocate device memory for temporary temporary eigenvectors " << std::endl;
        }
    }

    if (d_orbital_energies == nullptr){
        try {
            d_tempEigenvalues = tracked_syclMalloc<real_t>(num_basis, workq);
        }
        catch (sycl::exception const& e) {
            std::cerr << "SYCL exception: " << e.what() << std::endl;
            if (e.code() == sycl::errc::memory_allocation) {
                std::cerr << "Failed to allocate device memory for temporary temporary eigenvalues " << std::endl;
            }
        }
    } else {
        d_tempEigenvalues = d_orbital_energies;
    }


    // calculate the coefficient matrix using the eigenvectors of the Fock matrix by solving the generalized eigenvalue problem FC = SCE
    // symmetrize the Fock matrix F' = X^T F X
    // temp = X^T F
    matrixMatrixProduct(
        d_transform_matrix, d_fock_matrix, d_tempMatrix, num_basis,
        true, // transpose the transformation matrix X
        false
    );
    // F' = temp X
    matrixMatrixProduct(
        d_tempMatrix, d_transform_matrix, d_tempSymFockMatrix, num_basis,
        false,
        false
    );
//Ikei
//workq.wait();


    // diagonalize the symmetrized Fock matrix F'C' = C'E
    eigenDecomposition(d_tempSymFockMatrix, d_tempEigenvalues, d_tempEigenvectors, num_basis);


    // obtain the coefficient matrix from the eigenvectors C = X C'
    matrixMatrixProduct(
        d_transform_matrix, d_tempEigenvectors, d_coefficient_matrix, num_basis,
        false,
        false
    );

    // free the temporary memory
    tracked_syclFree(d_tempMatrix);
    tracked_syclFree(d_tempSymFockMatrix);
    tracked_syclFree(d_tempEigenvectors);

    if (d_orbital_energies == nullptr){
            tracked_syclFree(d_tempEigenvalues);
    }
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
*/

/**
 * @brief Compute the density matrix for the restricted Hartree-Fock method.
 * @param d_coefficient_matrix Device pointer to the coefficient matrix
 * @param d_density_matrix Device pointer to store the density matrix
 * @param num_electron Number of electrons
 * @param num_basis Number of basis functions
 * @details This function computes the density matrix, each of orbitals has zero or two electrons, using the coefficient matrix.
 * @details Electrons are allocated from the lowest energy orbitals, two by two.
 * @details The density matrix is given by \f$ D_{\mu\nu} = 2 \sum_{i=1}^{N/2} C_{\mu i} C_{\nu i} \f$.
 */
void computeDensityMatrix_RHF(const real_t* d_coefficient_matrix, real_t* d_density_matrix, const int num_electron, const int num_basis) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // D(i,j) = 2 * sum_{k=0}^{nocc-1} C(i,k) * C(j,k) [C stored as (nao x nao), C(AO_i, MO_k)]
        const int nocc = num_electron / 2;
        #pragma omp parallel for collapse(2)
        for (int i = 0; i < num_basis; i++) {
            for (int j = 0; j < num_basis; j++) {
                double val = 0.0;
                for (int k = 0; k < nocc; k++) {
                    val += d_coefficient_matrix[i * num_basis + k] * d_coefficient_matrix[j * num_basis + k];
                }
                d_density_matrix[i * num_basis + j] = 2.0 * val;
            }
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
    size_t threads_per_block = 256;
    size_t num_blocks = (num_basis * num_basis + threads_per_block - 1) / threads_per_block;
    /*
    DPCT1049:5: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    sycl::queue& workq = GPUHandle::syclqueue();
    sycl::range<1> blocks(num_blocks);
    sycl::range<1> threads(threads_per_block);

    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
                       [=](sycl::nd_item<1> item_ct1) {
            computeDensityMatrix_RHF_kernel(item_ct1, d_coefficient_matrix,
                                            d_density_matrix, num_electron,
                                            num_basis);
        });
#endif
}


/**
 * @brief Compute the density matrix (alpha or beta spin) for the unrestricted Hartree-Fock method.
 * @param d_coefficient_matrix Device pointer to the coefficient matrix for the alpha spin or beta spin
 * @param d_density_matrix Device pointer to store the density matrix for the alpha spin or beta spin
 * @param num_spin Number of electrons for the alpha spin or beta spin
 * @param num_basis Number of basis functions
 * @details This function computes the density matrix, each of orbitals has zero or one electoron using the coefficient matrix.
 * @details Electrons are allocated from the lowest energy orbitals, one by one.
 * @details The density matrix is given by \f$ D_{\mu\nu} = \sum_{i=1}^{N} C_{\mu i} C_{\nu i} \f$.
 */
void computeDensityMatrix_UHF(const real_t* d_coefficient_matrix, real_t* d_density_matrix, const int num_electron, const int num_basis) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // D(i,j) = sum_{k=0}^{nspin-1} C(i,k) * C(j,k) [C(AO_i, MO_k)]
        #pragma omp parallel for collapse(2)
        for (int i = 0; i < num_basis; i++) {
            for (int j = 0; j < num_basis; j++) {
                double val = 0.0;
                for (int k = 0; k < num_electron; k++) {
                    val += d_coefficient_matrix[i * num_basis + k] * d_coefficient_matrix[j * num_basis + k];
                }
                d_density_matrix[i * num_basis + j] = val;
            }
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
    size_t threads_per_block = 256;
    size_t num_blocks = (num_basis * num_basis + threads_per_block - 1) / threads_per_block;
    /*
    DPCT1049:6: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    sycl::queue& workq = GPUHandle::syclqueue();
    sycl::range<1> blocks(num_blocks);
    sycl::range<1> threads(threads_per_block);

    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
                       [=](sycl::nd_item<1> item_ct1) {
            computeDensityMatrix_UHF_kernel(item_ct1, d_coefficient_matrix,
                                            d_density_matrix, num_electron,
                                            num_basis);
        });
#endif
}


/**
 * @brief Compute the density matrix (open- or closed-shell) for the ROHF method.
 * @param d_coefficient_matrix Device pointer to the coefficient matrix for the alpha spin or beta spin
 * @param d_density_matrix_closed Device pointer to store the density matrix for the closed-shell orbitals
 * @param d_density_matrix_open Device pointer to store the density matrix for the open-shell orbitals
 * @param d_density_matrix Device pointer to store the density matrix (sum of the closed- and open-shell orbitals)
 * @param num_closed Number of closed-shell orbitals
 * @param num_open Number of open-shell orbitals
 * @details This function computes the density matrix, each of orbitals has two (closed), one (open), zero (virtual) electoron using the coefficient matrix.
 * @details Electrons are allocated from the lowest energy orbitals.
 */
void computeDensityMatrix_ROHF(const real_t* d_coefficient_matrix, real_t* d_density_matrix_closed, real_t* d_density_matrix_open, real_t* d_density_matrix, const int num_closed, const int num_open, const int num_basis) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        // D_closed(i,j) = 2 * sum_{k=0}^{num_closed-1} C(i,k)*C(j,k)
        // D_open(i,j)   = sum_{k=num_closed}^{num_closed+num_open-1} C(i,k)*C(j,k)
        // D(i,j) = D_closed(i,j) + D_open(i,j)
        // Note: C is stored row-major as (nao x nao), C(i,k) = d_coefficient_matrix[i*N+k]
        const int N = num_basis;
        #pragma omp parallel for collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                double sum_closed = 0.0;
                for (int k = 0; k < num_closed; k++) {
                    sum_closed += d_coefficient_matrix[i * N + k] * d_coefficient_matrix[j * N + k];
                }
                sum_closed *= 2.0; // closed shell (2 electrons per orbital)

                double sum_open = 0.0;
                for (int k = num_closed; k < num_closed + num_open; k++) {
                    sum_open += d_coefficient_matrix[i * N + k] * d_coefficient_matrix[j * N + k];
                }

                const size_t idx = (size_t)i * N + j;
                d_density_matrix_closed[idx] = sum_closed;
                d_density_matrix_open[idx] = sum_open;
                d_density_matrix[idx] = sum_closed + sum_open;
            }
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
    size_t threads_per_block = 256;
    size_t num_blocks = (num_basis * num_basis + threads_per_block - 1) / threads_per_block;
    /*
    DPCT1049:7: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    sycl::queue& workq = GPUHandle::syclqueue();
    sycl::range<1> blocks(num_blocks);
    sycl::range<1> threads(threads_per_block);

    workq.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
                       [=](sycl::nd_item<1> item_ct1) {
            computeDensityMatrix_ROHF_kernel(item_ct1,
                d_coefficient_matrix, d_density_matrix_closed,
                d_density_matrix_open, d_density_matrix, num_closed, num_open,
                num_basis);
        });
#endif
}


/**
 * @brief Compute the Fock matrix for the restricted Hartree-Fock method.
 * @param d_density_matrix Device pointer to the density matrix
 * @param core_hamiltonian Device pointer to the core Hamiltonian matrix
 * @param d_eri Device pointer to the electron repulsion integrals
 * @param d_fock_matrix Device pointer to store the Fock matrix
 * @param num_basis Number of basis functions
 * @details This function computes the Fock matrix using the density matrix, core Hamiltonian matrix, and electron repulsion integrals.
 * @details The Fock matrix is given by \f$ F_{\mu\nu} = H_{\mu\nu} + \sum_{\lambda\sigma} D_{\lambda\sigma} ((\mu\nu|\lambda\sigma) - {1 \over 2}(\nu\sigma|\mu\lambda)) \f$.
 */
void computeFockMatrix_RHF(const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const real_t* d_eri, real_t* d_fock_matrix, const int num_basis) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // F(mu,nu) = H(mu,nu) + sum_{k,l} D(k,l) * [(mu nu|k l) - 0.5*(mu k|nu l)]
        // D already includes factor 2 for RHF, so this gives F = H + 2J - K
        // ERI stored as 4D tensor: eri[mu*N^3 + nu*N^2 + la*N + si]
        const int N = num_basis;
        #pragma omp parallel for collapse(2)
        for (int mu = 0; mu < N; mu++) {
            for (int nu = 0; nu < N; nu++) {
                double G = 0.0;
                for (int la = 0; la < N; la++) {
                    for (int si = 0; si < N; si++) {
                        double D_ls = d_density_matrix[la * N + si];
                        size_t idx_J = (size_t)mu*N*N*N + nu*N*N + la*N + si;
                        size_t idx_K = (size_t)mu*N*N*N + la*N*N + nu*N + si;
                        G += D_ls * (d_eri[idx_J] - 0.5 * d_eri[idx_K]);
                    }
                }
                d_fock_matrix[mu * N + nu] = d_core_hamiltonian_matrix[mu * N + nu] + G;
            }
        }
        return;
#ifndef GANSU_CPU_ONLY
    }

    sycl::queue& workq = GPUHandle::syclqueue();
    const int warpsPerBlock = (num_basis + WARP_SIZE - 1) / WARP_SIZE;
    const int threadsPerBlock = WARP_SIZE * warpsPerBlock;
    if (threadsPerBlock > 1024) {
        THROW_EXCEPTION("Too many contracted Gauss-type orbitals.");
    }
    const int num_blocks = num_basis * num_basis;

    sycl::range<1> blocks(static_cast<size_t>(num_blocks));
    sycl::range<1> threads(static_cast<size_t>(threadsPerBlock));
    workq.submit([&](sycl::handler& cgh){
    cgh.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item_ct1) {
            computeFockMatrix_RHF_kernel(item_ct1, d_density_matrix,
                                         d_core_hamiltonian_matrix, d_eri,
                                         d_fock_matrix, num_basis);
        });
        });
#endif
}


/**
 * @brief Compute the Fock matrix for the unrestricted Hartree-Fock method.
 * @param d_density_matrix_a Device pointer to the density matrix for the alpha spin
 * @param d_density_matrix_b Device pointer to the density matrix for the beta spin
 * @param core_hamiltonian Device pointer to the core Hamiltonian matrix
 * @param d_eri Device pointer to the electron repulsion integrals
 * @param d_fock_matrix_a Device pointer to store the Fock matrix for the alpha spin
 * @param d_fock_matrix_b Device pointer to store the Fock matrix for the beta spin
 * @param num_basis Number of basis functions
 * @details This function computes the Fock matrix (alpha and beta spins) using the density matrix, core Hamiltonian matrix, and electron repulsion integrals.
 * @details The Fock matrix is given by 
 *          \f$ F_{\mu\nu}^\alpha = H_{\mu\nu} + \sum_{\lambda\sigma} (D_{\lambda\sigma}^\alpha + D_{\lambda\sigma}^\beta) (\mu\nu|\lambda\sigma) - D_{\lambda\sigma}^\alpha (\nu\sigma|\mu\lambda) \f$.
 *          \f$ F_{\mu\nu}^\beta  = H_{\mu\nu} + \sum_{\lambda\sigma} (D_{\lambda\sigma}^\alpha + D_{\lambda\sigma}^\beta) (\mu\nu|\lambda\sigma) - D_{\lambda\sigma}^\beta  (\nu\sigma|\mu\lambda) \f$.
 */
void computeFockMatrix_UHF(const real_t* d_density_matrix_a, const real_t* d_density_matrix_b, const real_t* d_core_hamiltonian_matrix, const real_t* d_eri, real_t* d_fock_matrix_a, real_t* d_fock_matrix_b, const int num_basis) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        // F_a(i,j) = H(i,j) + sum_{k,l} (D_a(k,l)+D_b(k,l))*(ij|kl) - D_a(k,l)*(ik|jl)
        // F_b(i,j) = H(i,j) + sum_{k,l} (D_a(k,l)+D_b(k,l))*(ij|kl) - D_b(k,l)*(ik|jl)
        // ERI stored with 8-fold symmetry via get_1d_index
        const int N = num_basis;
        #pragma omp parallel for collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                double Ga = 0.0;
                double Gb = 0.0;
                for (int k = 0; k < N; k++) {
                    for (int l = 0; l < N; l++) {
                        double Da_kl = d_density_matrix_a[k * N + l];
                        double Db_kl = d_density_matrix_b[k * N + l];
                        double Dt_kl = Da_kl + Db_kl;
                        double eri_J = d_eri[(size_t)i*N*N*N + j*N*N + k*N + l];
                        double eri_K = d_eri[(size_t)i*N*N*N + k*N*N + j*N + l];
                        Ga += Dt_kl * eri_J - Da_kl * eri_K;
                        Gb += Dt_kl * eri_J - Db_kl * eri_K;
                    }
                }
                d_fock_matrix_a[i * N + j] = d_core_hamiltonian_matrix[i * N + j] + Ga;
                d_fock_matrix_b[i * N + j] = d_core_hamiltonian_matrix[i * N + j] + Gb;
            }
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
    const int warpsPerBlock = (num_basis + WARP_SIZE - 1) / WARP_SIZE;
    const int threadsPerBlock = WARP_SIZE * warpsPerBlock;
    if (threadsPerBlock > 1024) {
        THROW_EXCEPTION("Too many contracted Gauss-type orbitals.");
    }
    const int num_blocks = num_basis * num_basis;
    //const int num_blocks = num_basis * (num_basis + 1) / 2;
//    dpct::dim3 blocks(num_blocks);
//    dpct::dim3 threads(WARP_SIZE, warpsPerBlock);

    const sycl::range<1> blocks (static_cast<size_t>(num_blocks));
    const sycl::range<1> threads(static_cast<size_t>(threadsPerBlock));
    /*
    DPCT1049:9: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    sycl::queue& workq = GPUHandle::syclqueue();
    workq.submit([&](sycl::handler& cgh){
//    dpct::get_default_queue().submit([&](sycl::handler& cgh){
    sycl::local_accessor<real_t, 1> s_Fa_ij(sycl::range<1>(threadsPerBlock), cgh);
    sycl::local_accessor<real_t, 1> s_Fb_ij(sycl::range<1>(threadsPerBlock), cgh);
    cgh.parallel_for(
        sycl::nd_range<1>(blocks * threads, threads),
        [=](sycl::nd_item<1> item_ct1) {
            computeFockMatrix_UHF_kernel(item_ct1, d_density_matrix_a, d_density_matrix_b,
                                         d_core_hamiltonian_matrix, d_eri,
                                         d_fock_matrix_a, d_fock_matrix_b,
                                         num_basis,
                        s_Fa_ij, s_Fb_ij);
        });
    });
#endif
}


/**
 * @brief Compute the Fock matrix for the ROHF method.
 * @param d_density_matrix_closed Device pointer to the density matrix for the closed-shell orbitals
 * @param d_density_matrix_open Device pointer to the density matrix for the open-shell orbitals
 * @param core_hamiltonian Device pointer to the core Hamiltonian matrix
 * @param d_eri Device pointer to the electron repulsion integrals
 * @param d_fock_matrix_closed Device pointer to store the Fock matrix for the closed-shell orbitals
 * @param d_fock_matrix_open Device pointer to store the Fock matrix for the open-shell orbitals
 * @param d_fock_matrix Device pointer to store the unified Fock matrix
 * @details This function computes the Fock matrix using the density matrix, core Hamiltonian matrix, and electron repulsion integrals.
 */
void computeFockMatrix_ROHF(
    const real_t *d_density_matrix_closed, const real_t *d_density_matrix_open,
    const real_t *d_core_hamiltonian_matrix, const real_t *d_coefficient_matrix,
    const real_t *d_overlap_matrix, const real_t *d_eri,
    const ROHF_ParameterSet ROH_parameters, real_t *d_fock_matrix_closed,
    real_t *d_fock_matrix_open, real_t *d_fock_matrix, const int num_closed,
    const int num_open, const int num_basis) try {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        const int N = num_basis;

        // Step 1: Build F_closed and F_open in AO basis
        // F_closed(i,j) = H(i,j) + J_closed - 0.5*K_closed + J_open - 0.5*K_open
        // F_open(i,j)   = 0.5*(H(i,j) + J_closed - 0.5*K_closed + J_open - K_open)
        #pragma omp parallel for collapse(2)
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                double J_closed = 0.0, J_open = 0.0, K_closed = 0.0, K_open = 0.0;
                for (int k = 0; k < N; k++) {
                    for (int l = 0; l < N; l++) {
                        double Dc_kl = d_density_matrix_closed[k * N + l];
                        double Do_kl = d_density_matrix_open[k * N + l];
                        double eri_J = d_eri[(size_t)i*N*N*N + j*N*N + k*N + l];
                        double eri_K = d_eri[(size_t)i*N*N*N + k*N*N + j*N + l];
                        J_closed += Dc_kl * eri_J;
                        J_open   += Do_kl * eri_J;
                        K_closed += Dc_kl * eri_K;
                        K_open   += Do_kl * eri_K;
                    }
                }
                double H_ij = d_core_hamiltonian_matrix[i * N + j];
                d_fock_matrix_closed[i * N + j] = H_ij + J_closed - 0.5 * K_closed + J_open - 0.5 * K_open;
                d_fock_matrix_open[i * N + j]   = 0.5 * (H_ij + J_closed - 0.5 * K_closed + J_open - K_open);
            }
        }

        // Step 2-4: Reuse building blocks (same logic as GPU path)
        {
            std::vector<real_t> temp1(N * N), temp2(N * N);
            std::vector<real_t> F_MO_closed(N * N), F_MO_open(N * N), R_MO(N * N, 0.0);

            // F_MO_closed = C^T * F_closed * C
            matrixMatrixProduct(d_coefficient_matrix, d_fock_matrix_closed, temp1.data(), N, true, false);
            matrixMatrixProduct(temp1.data(), d_coefficient_matrix, F_MO_closed.data(), N);

            // F_MO_open = C^T * F_open * C
            matrixMatrixProduct(d_coefficient_matrix, d_fock_matrix_open, temp1.data(), N, true, false);
            matrixMatrixProduct(temp1.data(), d_coefficient_matrix, F_MO_open.data(), N);

            // Step 3: Build unified Fock matrix R_MO (same as computeUnifiedFockMatrix_ROHF_kernel)
            const auto Acc = ROH_parameters.Acc, Bcc = ROH_parameters.Bcc;
            const auto Aoo = ROH_parameters.Aoo, Boo = ROH_parameters.Boo;
            const auto Avv = ROH_parameters.Avv, Bvv = ROH_parameters.Bvv;

            for (int i = 0; i < N; i++) {
                for (int j = i; j < N; j++) {
                    enum { CLOSED, OPEN, VIRTUAL } si, sj;
                    si = (i < num_closed) ? CLOSED : (i < num_closed + num_open) ? OPEN : VIRTUAL;
                    sj = (j < num_closed) ? CLOSED : (j < num_closed + num_open) ? OPEN : VIRTUAL;

                    double fc = F_MO_closed[i * N + j], fo = F_MO_open[i * N + j];
                    double d = 0.0;
                    if      (si == CLOSED && sj == CLOSED)  d = 2.0 * (Acc * fo + Bcc * (fc - fo));
                    else if (si == CLOSED && sj == OPEN)    d = 2.0 * (fc - fo);
                    else if (si == CLOSED && sj == VIRTUAL)  d = fc;
                    else if (si == OPEN   && sj == OPEN)    d = 2.0 * (Aoo * fo + Boo * (fc - fo));
                    else if (si == OPEN   && sj == VIRTUAL)  d = 2.0 * fo;
                    else if (si == VIRTUAL && sj == VIRTUAL) d = 2.0 * (Avv * fo + Bvv * (fc - fo));

                    R_MO[i * N + j] = d;
                    if (i != j) R_MO[j * N + i] = d;
                 }
             }

            // Step 4: F = S * C * R_MO * C^T * S
            matrixMatrixProduct(d_overlap_matrix, d_coefficient_matrix, temp1.data(), N);
            matrixMatrixProduct(temp1.data(), R_MO.data(), temp2.data(), N);
            matrixMatrixProduct(temp2.data(), d_coefficient_matrix, temp1.data(), N, false, true);
            matrixMatrixProduct(temp1.data(), d_overlap_matrix, d_fock_matrix, N);
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
	//  dpct::device_ext &dev_ct1 = dpct::get_current_device();
	//  sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    sycl::queue& workq = GPUHandle::syclqueue();
    real_t* d_temp_F_MO_closed = nullptr; // Fock matrix for the closed-shell MO
    real_t* d_temp_F_MO_open = nullptr; // Fock matrix for the open-shell MO
    real_t* d_temp_R_MO = nullptr; /// unified Fock matrix R_MO
    real_t* d_temp_matrix1 = nullptr;
    real_t* d_temp_matrix2 = nullptr;

    try {
        d_temp_F_MO_closed = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        if (e.code() == sycl::errc::memory_allocation) {
            std::cerr << "Failed to allocate device memory for temporary Fock matrix for closed-shell orbitals " << std::endl;
        }
    }

    try {
        d_temp_F_MO_open = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        if (e.code() == sycl::errc::memory_allocation) {
            std::cerr << "Failed to allocate device memory for temporary Fock matrix for open-shell orbitals " << std::endl;
        }
    }

    try {
        d_temp_R_MO = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        if (e.code() == sycl::errc::memory_allocation) {
            std::cerr << "Failed to allocate device memory for temporary unified Fock matrix " << std::endl;
        }
    }

    try {
        d_temp_matrix1 = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        if (e.code() == sycl::errc::memory_allocation) {
            std::cerr << "Failed to allocate device memory for temporary matrix 1" << std::endl;
        }
    }

    try {
        d_temp_matrix2 = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        std::cerr << "SYCL exception: " << e.what() << std::endl;
        if (e.code() == sycl::errc::memory_allocation) {
            std::cerr << "Failed to allocate device memory for temporary matrix 2" << std::endl;
        }
    }


    { // compute the Fock matrices for the closed- and open-shell orbitals
        const int warpsPerBlock = (num_basis + WARP_SIZE - 1) / WARP_SIZE;
        const int threadsPerBlock = WARP_SIZE * warpsPerBlock;
        if (threadsPerBlock > 1024) {
            THROW_EXCEPTION("Too many contracted Gauss-type orbitals.");
        }
        const int num_blocks = num_basis * num_basis;
        //const int num_blocks = num_basis * (num_basis + 1) / 2;
//        dpct::dim3 blocks(num_blocks);
//        dpct::dim3 threads(WARP_SIZE, warpsPerBlock);
        const sycl::range<1> blocks (static_cast<size_t>(num_blocks));
        const sycl::range<1> threads(static_cast<size_t>(threadsPerBlock));
        /*
        DPCT1049:10: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
//    sycl::queue& workq = GPUHandle::syclqueue();
        workq.submit([&](sycl::handler& cgh){
//      dpct::get_default_queue().submit([&](sycl::handler& cgh){
        sycl::local_accessor<real_t, 1> s_J_closed_ij(sycl::range<1>(1), cgh);
        sycl::local_accessor<real_t, 1> s_J_open_ij(sycl::range<1>(1), cgh);
        sycl::local_accessor<real_t, 1> s_K_closed_ij(sycl::range<1>(1), cgh);
        sycl::local_accessor<real_t, 1> s_K_open_ij(sycl::range<1>(1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(blocks * threads, threads),
            [=](sycl::nd_item<1> item_ct1) {
                computeFockMatrix_ROHF_kernel(item_ct1,
                    d_density_matrix_closed, d_density_matrix_open,
                    d_core_hamiltonian_matrix, d_eri, d_fock_matrix_closed,
                    d_fock_matrix_open, num_basis,
                    s_J_closed_ij, s_J_open_ij,
                    s_K_closed_ij, s_K_open_ij);
            });
        });
    }

    { // Transforms the Fock matrices from AO to the MO
        // F_MO_closed = C^T F_AO_closed C
        matrixMatrixProduct(d_coefficient_matrix, d_fock_matrix_closed, d_temp_matrix1, num_basis, true, false);
        matrixMatrixProduct(d_temp_matrix1, d_coefficient_matrix, d_temp_F_MO_closed, num_basis, false, false);

        // F_MO_open = C F_AO_open C
        matrixMatrixProduct(d_coefficient_matrix, d_fock_matrix_open, d_temp_matrix1, num_basis, true, false);
        matrixMatrixProduct(d_temp_matrix1, d_coefficient_matrix, d_temp_F_MO_open, num_basis, false, false);
    }

    { // compute the unified Fock matrix R_MO
        const size_t num_elements = num_basis * (num_basis+1) / 2;
        const size_t threads_per_block = 256;
        const size_t num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;
        const sycl::range<1> blocks (static_cast<size_t>(num_blocks));
        const sycl::range<1> threads(static_cast<size_t>(threads_per_block));
        workq.parallel_for(
            sycl::nd_range<1>(blocks * threads, threads),
            [=](sycl::nd_item<1> item_ct1) {
                computeUnifiedFockMatrix_ROHF_kernel(item_ct1,
                    d_temp_F_MO_closed, d_temp_F_MO_open, ROH_parameters,
                    d_temp_R_MO, num_closed, num_open, num_basis);
            });
    }

    { // Transform the unified Fock matrix from MO to AO by F_AO = S*C*R_MO*C^T*S
        // temp1 = S*C
        matrixMatrixProduct(d_overlap_matrix, d_coefficient_matrix, d_temp_matrix1, num_basis, false, false);
        // temp2 = temp1 * R_MO
        matrixMatrixProduct(d_temp_matrix1, d_temp_R_MO, d_temp_matrix2, num_basis, false, false);
        // temp1 = temp2 * C^T
        matrixMatrixProduct(d_temp_matrix2, d_coefficient_matrix, d_temp_matrix1, num_basis, false, true);
        // temp2 = temp1 * S
        matrixMatrixProduct(d_temp_matrix1, d_overlap_matrix, d_fock_matrix, num_basis, false, false);
    }

    // free the temporary memory
    tracked_syclFree(d_temp_F_MO_closed);
    tracked_syclFree(d_temp_F_MO_open);
    tracked_syclFree(d_temp_R_MO);
    tracked_syclFree(d_temp_matrix1);
    tracked_syclFree(d_temp_matrix2);
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

/**
 * @brief Compute the energy for the restricted HF.
 * @param d_density_matrix Device pointer to the density matrix
 * @param d_core_hamiltonian_matrix Device pointer to the core Hamiltonian matrix
 * @param d_fock_matrix Device pointer to the Fock matrix
 * @param num_basis Number of basis functions
 * @return Energy
 */
real_t computeEnergy_RHF(const real_t* d_density_matrix, const real_t* d_core_hamiltonian_matrix, const real_t* d_fock_matrix, const int num_basis) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        // E = 0.5 * sum_{mu,nu} D(mu,nu) * [H(mu,nu) + F(mu,nu)]
        const int N = num_basis;
        double energy = 0.0;
        #pragma omp parallel for reduction(+:energy)
        for (int idx = 0; idx < N * N; idx++) {
            energy += d_density_matrix[idx] * (d_core_hamiltonian_matrix[idx] + d_fock_matrix[idx]);
        }
        return 0.5 * energy;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
    real_t energy = 0.0;
    energy += innerProduct(d_density_matrix, d_core_hamiltonian_matrix, num_basis * num_basis);
    energy += innerProduct(d_density_matrix, d_fock_matrix,             num_basis * num_basis);
    energy *= 0.5;

    return energy;
#endif
}

/**
 * @brief Compute the energy for the unrestricted HF.
 * @param d_density_matrix_a Device pointer to the density matrix for the alpha spin
 * @param d_density_matrix_b Device pointer to the density matrix for the beta spin
 * @param d_core_hamiltonian_matrix Device pointer to the core Hamiltonian matrix
 * @param d_fock_matrix_a Device pointer to the Fock matrix for the alpha spin
 * @param d_fock_matrix_b Device pointer to the Fock matrix for the beta spin
 * @param num_basis Number of basis functions
 * @return Energy
 */
real_t computeEnergy_UHF(const real_t* d_density_matrix_a, const real_t* d_density_matrix_b, const real_t* d_core_hamiltonian_matrix, const real_t* d_fock_matrix_a, const real_t* d_fock_matrix_b, const int num_basis) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        // E = 0.5 * sum_{mu,nu} [D_a(mu,nu)*(H+F_a) + D_b(mu,nu)*(H+F_b)]
        const int N = num_basis;
        double energy = 0.0;
        #pragma omp parallel for reduction(+:energy)
        for (int idx = 0; idx < N * N; idx++) {
            energy += d_density_matrix_a[idx] * (d_core_hamiltonian_matrix[idx] + d_fock_matrix_a[idx])
                    + d_density_matrix_b[idx] * (d_core_hamiltonian_matrix[idx] + d_fock_matrix_b[idx]);
        }
        return 0.5 * energy;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
    real_t energy = 0.0;

    energy += innerProduct(d_density_matrix_a, d_core_hamiltonian_matrix, num_basis * num_basis);
    energy += innerProduct(d_density_matrix_a, d_fock_matrix_a,           num_basis * num_basis);
    
    energy += innerProduct(d_density_matrix_b, d_core_hamiltonian_matrix, num_basis * num_basis);
    energy += innerProduct(d_density_matrix_b, d_fock_matrix_b,           num_basis * num_basis);
    
    return 0.5 * energy;
#endif
}


/**
 * @brief Compute the energy for the ROHF method.
 * @param d_density_matrix_closed Device pointer to the density matrix for the closed orbitals
 * @param d_density_matrix_open Device pointer to the density matrix for the open orbitals
 * @param d_core_hamiltonian_matrix Device pointer to the core Hamiltonian matrix
 * @param d_fock_matrix_closed Device pointer to the Fock matrix for the closed orbitals
 * @param d_fock_matrix_open Device pointer to the Fock matrix for the open orbitals
 * @param num_basis Number of basis functions
 * @return Energy
*/
real_t computeEnergy_ROHF(const real_t* d_density_matrix_closed, const real_t* d_density_matrix_open, const real_t* d_core_hamiltonian_matrix, const real_t* d_fock_matrix_closed, const real_t* d_fock_matrix_open, const int num_basis) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        // E = 0.5 * sum [D_closed*(H+F_closed) + D_open*(H + 2*F_open)]
        const int N = num_basis;
        double energy = 0.0;
        #pragma omp parallel for reduction(+:energy)
        for (int idx = 0; idx < N * N; idx++) {
            energy += d_density_matrix_closed[idx] * (d_core_hamiltonian_matrix[idx] + d_fock_matrix_closed[idx])
                    + d_density_matrix_open[idx]   * (d_core_hamiltonian_matrix[idx] + 2.0 * d_fock_matrix_open[idx]);
        }
        return 0.5 * energy;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
    real_t energy = 0.0;

    energy +=       innerProduct(d_density_matrix_closed, d_core_hamiltonian_matrix, num_basis * num_basis);
    energy +=       innerProduct(d_density_matrix_closed, d_fock_matrix_closed,      num_basis * num_basis);

    energy +=       innerProduct(d_density_matrix_open, d_core_hamiltonian_matrix,   num_basis * num_basis);
    energy += 2.0 * innerProduct(d_density_matrix_open, d_fock_matrix_open,          num_basis * num_basis); // Note: factor 2.0 only here

    return 0.5 * energy;
#endif
}




/**
 * @brief Compute the optimal damping factor for RHF.
 * @param d_fock_matrix Device pointer to the Fock matrix
 * @param d_prev_fock_matrix Device pointer to the previous Fock matrix
 * @param d_density_matrix Device pointer to the density matrix
 * @param d_prev_density_matrix Device pointer to the previous density matrix
 * @param num_basis Number of basis functions
 * @return Optimal damping factor
 * @details This function computes the optimal damping factor for the restricted Hartree-Fock method.
 * @details The damping factor is given as follows:
 * @details \f$ s = \mathrm{Tr}[F_{\mathrm{old}}(D_{\mathrm{new}} - D_{\mathrm{old}})] \f$
 * @details \f$ c = \mathrm{Tr}[(F_{\mathrm{new}} - F_{\mathrm{old}})(D_{\mathrm{new}} - D_{\mathrm{old}})] \f$
 * @details \f$ \alpha = 1 \f$ if \f$ c \le - \frac{s}{2} \f$, otherwise \f$ \alpha = -\frac{s}{2c} \f$
 */
real_t computeOptimalDampingFactor_RHF(const real_t *d_fock_matrix,
                                       const real_t *d_prev_fock_matrix,
                                       const real_t *d_density_matrix,
                                       const real_t *d_prev_density_matrix,
                                       const int num_basis) try {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        // s = Tr[F_old * (D_new - D_old)]
        // c = Tr[(F_new - F_old) * (D_new - D_old)]
        // alpha = 1 if c <= -s/2, else alpha = -s/(2c)
        const int N = num_basis;
        Eigen::Map<const Eigen::MatrixXd> F_new(d_fock_matrix, N, N);
        Eigen::Map<const Eigen::MatrixXd> F_old(d_prev_fock_matrix, N, N);
        Eigen::Map<const Eigen::MatrixXd> D_new(d_density_matrix, N, N);
        Eigen::Map<const Eigen::MatrixXd> D_old(d_prev_density_matrix, N, N);

        Eigen::MatrixXd dD = D_new - D_old;
        Eigen::MatrixXd dF = F_new - F_old;

        double s = (F_old * dD).trace();
        double c = (dF * dD).trace();

        real_t alpha;
        if (c <= -s / 2.0) {
            alpha = 1.0;
        } else {
            alpha = -0.5 * s / c;
        }
        return alpha;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
    sycl::queue& workq = GPUHandle::syclqueue();
    // allocate temporary memory
    real_t* d_tempDiffFockMatrix = nullptr;
    real_t* d_tempDiffDensityMatrix = nullptr;
    real_t* d_tempMatrix = nullptr;

    d_tempDiffFockMatrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    d_tempDiffDensityMatrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    d_tempMatrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);

    // calculate the difference between the Fock matrices
    // \f$ F_{\mathrm{diff}} = F_{\mathrm{new}} - F_{\mathrm{old}}  \f$
    matrixSubtraction(workq, d_fock_matrix, d_prev_fock_matrix, d_tempDiffFockMatrix, num_basis);

    // calculate the difference between the density matrices
    // \f$D_{\mathrm{diff}} = D_{\mathrm{new}} - D_{\mathrm{old}} \f$
    matrixSubtraction(workq, d_density_matrix, d_prev_density_matrix, d_tempDiffDensityMatrix, num_basis);

    // calculate the trace of the product of the difference matrices
    // \f$ s = \mathrm{Tr}[F_{\mathrm{old}}(D_{\mathrm{new}} - D_{\mathrm{old}})] \f$
    real_t s = 0.0;
    matrixMatrixProduct(d_prev_fock_matrix, d_tempDiffDensityMatrix, d_tempMatrix,
        num_basis, false, false);

    s = computeMatrixTrace(d_tempMatrix, num_basis);

    // \f$ c = \mathrm{Tr}[(F_{\mathrm{new}} - F_{\mathrm{old}})(D_{\mathrm{new}} - D_{\mathrm{old}})] \f$
    real_t c = 0.0;
    matrixMatrixProduct(d_tempDiffFockMatrix, d_tempDiffDensityMatrix, d_tempMatrix,
        num_basis, false, false);

    c = computeMatrixTrace(d_tempMatrix, num_basis);

    real_t alpha;
    //std::cout << "s = " << s << ", c = " << c << std::endl;
    if (c <= -s/2.0) {
        alpha = 1.0;
    } else {
        alpha = -0.5 * s / c;
    }

    // free the temporary memory
    tracked_syclFree(d_tempDiffFockMatrix);
    tracked_syclFree(d_tempDiffDensityMatrix);
    tracked_syclFree(d_tempMatrix);

    return alpha;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

/**
 * @brief Compute the optimal damping factor for ROHF.
 * @param d_fock_matrix Device pointer to the Fock matrix
 * @param d_prev_fock_matrix Device pointer to the previous Fock matrix
 * @param d_density_matrix Device pointer to the density matrix
 * @param d_prev_density_matrix Device pointer to the previous density matrix
 * @param num_basis Number of basis functions
 * @return Optimal damping factor
 * @details This function just calls the function computeOptimalDampingFactor_RHF.
 */
 real_t computeOptimalDampingFactor_ROHF(const real_t* d_fock_matrix, const real_t* d_prev_fock_matrix, const real_t* d_density_matrix, const real_t* d_prev_density_matrix, const int num_basis) {
    return computeOptimalDampingFactor_RHF(d_fock_matrix, d_prev_fock_matrix, d_density_matrix, d_prev_density_matrix, num_basis);
 }

real_t computeOptimalDampingFactor_UHF(
    const real_t* d_fock_matrix_a, const real_t* d_prev_fock_matrix_a,
    const real_t* d_density_matrix_a, const real_t* d_prev_density_matrix_a,
    const real_t* d_fock_matrix_b, const real_t* d_prev_fock_matrix_b,
    const real_t* d_density_matrix_b, const real_t* d_prev_density_matrix_b,
    const int num_basis) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        const int N = num_basis;
        Eigen::Map<const Eigen::MatrixXd> Fa_new(d_fock_matrix_a, N, N);
        Eigen::Map<const Eigen::MatrixXd> Fa_old(d_prev_fock_matrix_a, N, N);
        Eigen::Map<const Eigen::MatrixXd> Da_new(d_density_matrix_a, N, N);
        Eigen::Map<const Eigen::MatrixXd> Da_old(d_prev_density_matrix_a, N, N);
        Eigen::Map<const Eigen::MatrixXd> Fb_new(d_fock_matrix_b, N, N);
        Eigen::Map<const Eigen::MatrixXd> Fb_old(d_prev_fock_matrix_b, N, N);
        Eigen::Map<const Eigen::MatrixXd> Db_new(d_density_matrix_b, N, N);
        Eigen::Map<const Eigen::MatrixXd> Db_old(d_prev_density_matrix_b, N, N);

        Eigen::MatrixXd dDa = Da_new - Da_old;
        Eigen::MatrixXd dFa = Fa_new - Fa_old;
        Eigen::MatrixXd dDb = Db_new - Db_old;
        Eigen::MatrixXd dFb = Fb_new - Fb_old;

        double s = (Fa_old * dDa).trace() + (Fb_old * dDb).trace();
        double c = (dFa * dDa).trace() + (dFb * dDb).trace();

        real_t alpha;
        if (c <= -s / 2.0) {
            alpha = 1.0;
        } else if (c == 0.0) {
            alpha = 1.0;
        } else {
            alpha = -0.5 * s / c;
        }
        return alpha;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
    sycl::queue& workq = GPUHandle::syclqueue();
    real_t* d_tempDiffFockMatrix = nullptr;
    real_t* d_tempDiffDensityMatrix = nullptr;
    real_t* d_tempMatrix = nullptr;

    d_tempDiffFockMatrix = gansu::tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    d_tempDiffDensityMatrix = gansu::tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    d_tempMatrix = gansu::tracked_syclMalloc<real_t>(num_basis * num_basis, workq);

    real_t s = 0.0;
    real_t c = 0.0;

    matrixSubtraction(workq, d_fock_matrix_a, d_prev_fock_matrix_a, d_tempDiffFockMatrix, num_basis);
    matrixSubtraction(workq, d_density_matrix_a, d_prev_density_matrix_a, d_tempDiffDensityMatrix, num_basis);
    matrixMatrixProduct(d_prev_fock_matrix_a, d_tempDiffDensityMatrix, d_tempMatrix, num_basis, false, false);
    s += computeMatrixTrace(d_tempMatrix, num_basis);
    matrixMatrixProduct(d_tempDiffFockMatrix, d_tempDiffDensityMatrix, d_tempMatrix, num_basis, false, false);
    c += computeMatrixTrace(d_tempMatrix, num_basis);

    matrixSubtraction(workq, d_fock_matrix_b, d_prev_fock_matrix_b, d_tempDiffFockMatrix, num_basis);
    matrixSubtraction(workq, d_density_matrix_b, d_prev_density_matrix_b, d_tempDiffDensityMatrix, num_basis);
    matrixMatrixProduct(d_prev_fock_matrix_b, d_tempDiffDensityMatrix, d_tempMatrix, num_basis, false, false);
    s += computeMatrixTrace(d_tempMatrix, num_basis);
    matrixMatrixProduct(d_tempDiffFockMatrix, d_tempDiffDensityMatrix, d_tempMatrix, num_basis, false, false);
    c += computeMatrixTrace(d_tempMatrix, num_basis);

    real_t alpha;
    if (c <= -s/2.0) {
        alpha = 1.0;
    } else if (c == 0.0) {
        alpha = 1.0;
    } else {
        alpha = -0.5 * s / c;
    }

    gansu::tracked_syclFree(d_tempDiffFockMatrix);
    gansu::tracked_syclFree(d_tempDiffDensityMatrix);
    gansu::tracked_syclFree(d_tempMatrix);

    return alpha;
#endif
}


/**
 * @brief Update the Fock/density matrix using the damping factor.
 * @param d_matrix_old Device pointer to the previous Fock matrix
 * @param d_matrix_new Device pointer to the current Fock matrix
 * @param alpha Damping factor
 * @details This function updates the Fock matrix using the damping factor.
 * @details The updated Fock matrix is given by \f$ F_{\mathrm{new}} = (1-\alpha)F_{\mathrm{old}} + \alpha F_{\mathrm{new}} \f$.
 * @details The current Fock matrix is overwritten with the updated Fock matrix. \f$ F_{\mathrm{old}} = F_{\mathrm{new}} \f$
 */
void damping(real_t *d_matrix_old, real_t *d_matrix_new, const real_t alpha, int num_basis) try {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        // d_matrix_new = alpha * d_matrix_new + (1-alpha) * d_matrix_old
        // then copy to d_matrix_old as well
        const size_t n = (size_t)num_basis * num_basis;
        #pragma omp parallel for
        for (size_t i = 0; i < n; i++) {
            double val = (1.0 - alpha) * d_matrix_old[i] + alpha * d_matrix_new[i];
            d_matrix_old[i] = val;
            d_matrix_new[i] = val;
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
    sycl::queue& workq = GPUHandle::syclqueue();
    real_t* d_tempMatrix;

try {
    d_tempMatrix = tracked_syclMalloc<real_t>( num_basis * num_basis, workq);
}
catch (sycl::exception const& e) {
    std::cerr << "SYCL exception: " << e.what() << std::endl;
    if (e.code() == sycl::errc::memory_allocation) {
        std::cerr << "Failed to allocate device memory for temporary matrix " << std::endl;
    }
}

    auto ev = weightedMatrixSum(workq, d_matrix_old, d_matrix_new, d_tempMatrix, 1.0-alpha, alpha, num_basis);

    workq.memcpy(d_matrix_old, d_tempMatrix, num_basis * num_basis * sizeof(real_t));
    workq.memcpy(d_matrix_new, d_tempMatrix, num_basis * num_basis * sizeof(real_t)).wait();

    tracked_syclFree(d_tempMatrix);
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

/**
 * @brief Compute the DIIS error matrix for RHF, UHF, ROHF.
 * @param d_overlap_matrix Device pointer to the overlap matrix
 * @param d_transform_matrix Device pointer to the transformation matrix
 * @param d_fock_matrix Device pointer to the Fock matrix
 * @param d_density_matrix Device pointer to the density matrix
 * @param d_diis_error_matrix Device pointer to store the DIIS error matrix
 * @param num_basis Number of basis functions
 * @details This function computes the DIIS error matrix.
 * @details The DIIS error matrix is given by \f$ E = FPS - SPF \f$.
 */
void computeDIISErrorMatrix(const real_t *d_overlap_matrix,
                            const real_t *d_transform_matrix,
                            const real_t *d_fock_matrix,
                            const real_t *d_density_matrix,
                            real_t *d_diis_error_matrix, const int num_basis,
                            const bool is_include_transform) try {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation (row-major) ===
        // DIIS error = FDS - SDF, optionally transformed: X(FDS-SDF)X^T
        using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        const int N = num_basis;
        Eigen::Map<const RowMajorMatrixXd> F(d_fock_matrix, N, N);
        Eigen::Map<const RowMajorMatrixXd> D(d_density_matrix, N, N);
        Eigen::Map<const RowMajorMatrixXd> S(d_overlap_matrix, N, N);
        Eigen::Map<RowMajorMatrixXd> E(d_diis_error_matrix, N, N);

        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> FDS = F * D * S;
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> SDF = S * D * F;

        E = FDS - SDF;

        if (is_include_transform) {
            Eigen::Map<const RowMajorMatrixXd> X(d_transform_matrix, N, N);
            E = (X * E * X.transpose()).eval();
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
//  dpct::device_ext &dev_ct1 = dpct::get_current_device();
//  sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    sycl::queue& workq = GPUHandle::syclqueue();
    real_t* d_tempFPS;
    real_t* d_tempSPF;
    real_t* d_tempMatrix1;

    try {
        d_tempFPS = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string(
                "Failed to allocate device memory for temporary FPS matrix: ") +
            std::string(e.what()));
    }

    try {
        d_tempSPF = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string(
                "Failed to allocate device memory for temporary SPF matrix: ") +
            std::string(e.what()));
    }

    try {
        d_tempMatrix1 = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string(
                "Failed to allocate device memory for temporary matrix 1: ") +
            std::string(e.what()));
    }

    // tempFPS = FPS
    matrixMatrixProduct(d_fock_matrix, d_density_matrix, d_tempMatrix1, num_basis, false, false);
    matrixMatrixProduct(d_tempMatrix1, d_overlap_matrix, d_tempFPS, num_basis, false, false);

    // tempSPF = SPF
    matrixMatrixProduct(d_overlap_matrix, d_density_matrix, d_tempMatrix1, num_basis, false, false);
    matrixMatrixProduct(d_tempMatrix1, d_fock_matrix, d_tempSPF, num_basis, false, false);

    // DIIS error matrix = FPS - SPF
    matrixSubtraction(workq, d_tempFPS, d_tempSPF, d_diis_error_matrix, num_basis);

    if(is_include_transform){
        // tempSPF = X(FPS-SPF)
        matrixMatrixProduct(d_transform_matrix, d_diis_error_matrix, d_tempFPS, num_basis, false, false);

        // DIIS error matrix = X(FPS-SPF)X^T
        matrixMatrixProduct(d_tempFPS, d_transform_matrix, d_diis_error_matrix, num_basis, false, true);
    }

    tracked_syclFree(d_tempMatrix1);
    tracked_syclFree(d_tempFPS);
    tracked_syclFree(d_tempSPF);
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

/**
 * @brief Compute the Fock matrix by DIIS for RHF, UHF, ROHF.
 * @param d_error_matrices Device pointer to the error matrices
 * @param d_fock_matrices Device pointer to the Fock matrices
 * @param d_new_fock_matrix Device pointer to store the new Fock matrix
 * @param num_prev Number of previous Fock matrices
 * @param num_basis Number of basis functions
 * @details This function computes the Fock matrix by DIIS.
 */
void computeFockMatrixDIIS(real_t *d_error_matrices, real_t *d_fock_matrices,
                           real_t *d_new_fock_matrix, const int num_prev,
                           const int num_basis) try {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        const int num_size = num_prev + 1;
        const size_t nn = (size_t)num_basis * num_basis;

        // Build DIIS matrix B(i,j) = <e_i | e_j>, with Lagrange row/column
        Eigen::MatrixXd B(num_size, num_size);
        for (int i = 0; i < num_prev; i++) {
            for (int j = i; j < num_prev; j++) {
                double e = Eigen::Map<const Eigen::VectorXd>(&d_error_matrices[i * nn], nn).dot(
                           Eigen::Map<const Eigen::VectorXd>(&d_error_matrices[j * nn], nn));
                B(i, j) = e;
                B(j, i) = e;
            }
            B(i, num_prev) = -1.0;
            B(num_prev, i) = -1.0;
        }
        B(num_prev, num_prev) = 0.0;

        // RHS: [0, 0, ..., -1]
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(num_size);
        rhs(num_prev) = -1.0;

        // Solve B * c = rhs
        Eigen::VectorXd c = B.colPivHouseholderQr().solve(rhs);

        // F_new = sum_i c_i * F_i (element-wise weighted sum, layout-independent)
        std::memset(d_new_fock_matrix, 0, nn * sizeof(real_t));
        for (int i = 0; i < num_prev; i++) {
            const double ci = c(i);
            const real_t* Fi = &d_fock_matrices[i * nn];
            for (size_t k = 0; k < nn; k++) {
                d_new_fock_matrix[k] += ci * Fi[k];
            }
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
    sycl::queue& workq = GPUHandle::syclqueue();
    if (num_prev <= 1){
        THROW_EXCEPTION("DIIS requires at least two previous Fock matrices.");
    }

    const int num_size = num_prev + 1;
    const int lda = num_size;

    // Create the DIIS matrix
    real_t* d_DIIS_matrix;
    real_t* h_DIIS_matrix = new real_t[num_size * num_size];
    if (h_DIIS_matrix == nullptr) {
        THROW_EXCEPTION("Failed to allocate host memory for DIIS matrix.");
    }

    try {
        d_DIIS_matrix = tracked_syclMalloc<real_t>(num_size * num_size, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for DIIS matrix: ") +
            std::string(e.what()));
    }

    for (int i = 0; i < num_prev; i++){
        for (int j = i; j < num_prev; j++){
            real_t e = innerProduct(&d_error_matrices[i*num_basis*num_basis], &d_error_matrices[j*num_basis*num_basis], num_basis * num_basis);
            h_DIIS_matrix[i * num_size + j] = e;
            h_DIIS_matrix[j * num_size + i] = e;
        }
        h_DIIS_matrix[i * num_size + num_prev] = -1.0;
        h_DIIS_matrix[num_prev * num_size + i] = -1.0;
    }
    h_DIIS_matrix[num_prev * num_size + num_prev] = 0.0;

    workq
        .memcpy(d_DIIS_matrix, h_DIIS_matrix,
                num_size * num_size * sizeof(real_t))
        .wait();

    // Create the right-hand side vector
    real_t* h_DIIS_rhs = new real_t[num_size];
    if (h_DIIS_rhs == nullptr) {
        THROW_EXCEPTION("Failed to allocate host memory for DIIS right-hand side vector.");
    }
    real_t* d_DIIS_rhs;
    try {
        d_DIIS_rhs = tracked_syclMalloc<real_t>(num_size, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(std::string("Failed to allocate device memory for DIIS "
                                    "right-hand side vector: ") +
            std::string(e.what()));
    }

    for (int i = 0; i < num_prev; i++){
        h_DIIS_rhs[i] = 0.0;
    }
    h_DIIS_rhs[num_prev] = -1.0;

    workq.memcpy(d_DIIS_rhs, h_DIIS_rhs, num_size * sizeof(real_t)).wait();

    // Solve the linear equation on the device
//    GPUHandle syclsolver;

    // get the workspace size
    std::int64_t work_size_getrf
              = oneapi::mkl::lapack::getrf_scratchpad_size<real_t>(workq, num_size, num_size, lda);
/*    int work_size;
    cusolverDnDgetrf_bufferSize(cusolver.cusolverHandle, num_size, num_size, d_DIIS_matrix, num_size, &work_size);
*/
    std::int64_t work_size_getrs
              = oneapi::mkl::lapack::getrs_scratchpad_size<real_t>(workq, oneapi::mkl::transpose::nontrans,
        num_size, 1, lda, num_size);

    std::int64_t work_size = std::max(work_size_getrf, work_size_getrs);

    // allocate the workspace
    real_t* d_work;
    try {
        d_work = tracked_syclMalloc<real_t>(work_size, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for workspace: ") +
            std::string(e.what()));
    }

    // pivot array and info
    int64_t* d_pivot = nullptr;
    int64_t* d_info = nullptr;
    try {
        d_pivot = tracked_syclMalloc<int64_t>(num_size, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for pivot array: ") +
            std::string(e.what()));
    }
    try {
        d_info = tracked_syclMalloc<int64_t>(1,workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for info array: ") +
            std::string(e.what()));
    }

    // LU factorization
    try {
        oneapi::mkl::lapack::getrf(workq, num_size, num_size, d_DIIS_matrix, lda, d_pivot, d_work, work_size).wait();
    } catch (sycl::exception const& e) {
        std::cerr << "SYCL exception during getrf: " << e.what() << std::endl;
        std::exit(1);
    }
//    cusolverDnDgetrf(cusolver.cusolverHandle, num_size, num_size, d_DIIS_matrix, num_size, d_work, d_pivot, d_info);

    // solve the linear equation
    try {
        oneapi::mkl::lapack::getrs(workq, oneapi::mkl::transpose::nontrans, num_size, 1, d_DIIS_matrix, lda, d_pivot, d_DIIS_rhs, num_size, d_work, work_size).wait();
    } catch (sycl::exception const& e) {                                                                                     std::cerr << "SYCL exception during getrs: " << e.what() << std::endl;
        std::exit(1);
    }
//    cusolverDnDgetrs(cusolver.cusolverHandle, CUBLAS_OP_N, num_size, 1, d_DIIS_matrix, num_size, d_pivot, d_DIIS_rhs, num_size, d_info);

    // copy the result to the host
    workq.memcpy(h_DIIS_rhs, d_DIIS_rhs, num_size * sizeof(real_t)).wait();

    // compute the DIIS Fock matrix (\f$ F_{\mathrm{new}} = \sum_{i=1}^{N} c_i F_i \f$)
    // F = c_1 F_1 + c_2 F_2

    workq.memcpy(d_new_fock_matrix, &d_fock_matrices[0 * num_basis * num_basis], num_basis * num_basis * sizeof(real_t)).wait();
    oneapi::mkl::blas::column_major::scal( workq, num_basis * num_basis, h_DIIS_rhs[0], d_new_fock_matrix, 1).wait();

    for (int i = 1; i < num_prev; ++i) {
        oneapi::mkl::blas::column_major::axpy( workq, num_basis * num_basis, h_DIIS_rhs[i], &d_fock_matrices[i * num_basis * num_basis], 1, d_new_fock_matrix, 1).wait();
    }


    // free the memory
    tracked_syclFree(d_DIIS_matrix);
    tracked_syclFree(d_DIIS_rhs);
    tracked_syclFree(d_work);
    tracked_syclFree(d_pivot);
    tracked_syclFree(d_info);

    delete[] h_DIIS_matrix;
    delete[] h_DIIS_rhs;
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

/**
 * @brief Computes the coefficient matrix from the Fock matrix and the transformation matrix.
 * @param d_fock_matrix Device pointer to the Fock matrix
 * @param d_overlap_matrix Device pointer to the overlap matrix
 * @param d_transform_matrix Device pointer to the transformation matrix
 * @param d_coefficient_matrix Device pointer to store the coefficient matrix
 * @param num_basis Number of basis functions
 * @details This function computes the coefficient matrix using the eigenvectors of the Fock matrix by solving the generalized eigenvalue problem \f$FC = SCE \f$.
 * @details To transform the generalized eigenvalue problem to the standard eigenvalue problem \f$FC = CE \f$, the transformation matrix.
 */
 void computeInitialCoefficientMatrix_GWH(
     const real_t *d_core_hamiltonian_matrix, const real_t *d_overlap_matrix,
     const real_t *d_transform_matrix, real_t *d_coefficient_matrix,
     const int num_basis) try {
     const real_t cx = 1.75;

#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU implementation ===
        // GWH initial Fock: F(p,q) = cx * S(p,q) * (H(p,p) + H(q,q)) / 2
        const int N = num_basis;
        real_t* h_temp_FockMatrix = new real_t[N * N];
        #pragma omp parallel for collapse(2)
        for (int p = 0; p < N; p++) {
            for (int q = 0; q < N; q++) {
                h_temp_FockMatrix[p * N + q] = cx * d_overlap_matrix[p * N + q]
                    * (d_core_hamiltonian_matrix[p * N + p] + d_core_hamiltonian_matrix[q * N + q]) / 2.0;
            }
        }

        // Diagonalize the Fock matrix (computeCoefficientMatrix has its own CPU path)
        computeCoefficientMatrix(h_temp_FockMatrix, d_transform_matrix, d_coefficient_matrix, num_basis);

        delete[] h_temp_FockMatrix;
        return;
#ifndef GANSU_CPU_ONLY
    }
    // === GPU path (existing code) ===
//  dpct::device_ext &dev_ct1 = dpct::get_current_device();
//  sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    sycl::queue& workq = GPUHandle::syclqueue();

    // allocate temporary memory
    real_t* d_temp_FockMatrix = nullptr;
    real_t* h_temp_FockMatrix = new real_t[num_basis * num_basis];
    try {
        d_temp_FockMatrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for temporary Fock matrix: ") +
            std::string(e.what()));
    }

    // Compute the initial Fock matrix
    size_t threads_per_block = 256;
    size_t num_blocks = (num_basis * num_basis + threads_per_block - 1) / threads_per_block;
    /*
    DPCT1049:11: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    workq.parallel_for(
        sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
        [=](sycl::nd_item<1> item_ct1) {
            computeInitialFockMatrix_GWH_kernel(item_ct1,
                d_core_hamiltonian_matrix, d_overlap_matrix, d_temp_FockMatrix,
                num_basis, cx);
        });

    // Diagonalize the Fock matrix
    computeCoefficientMatrix(d_temp_FockMatrix, d_transform_matrix, d_coefficient_matrix, num_basis);

    // free the temporary memory
    tracked_syclFree(d_temp_FockMatrix);
#endif
}
 catch (sycl::exception const &exc) {
   std::cerr << exc.what() << "Exception caught at file:" << __FILE__
             << ", line:" << __LINE__ << std::endl;
   std::exit(1);
 }

/**
 * @brief Computes the inverse of an N x N matrix stored in device memory.
 * 
 * This function overwrites the input matrix with its inverse using LU decomposition.
 * The original matrix is destroyed in the process.
 * 
 * @param d_A Pointer to the N x N matrix in device memory (input).
 * @param N The size of the matrix (number of rows/columns).
 */
void invertMatrix(double *d_A, const int N) try {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path ===
        Eigen::Map<Eigen::MatrixXd> A(d_A, N, N);
        A = A.inverse().eval();
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    sycl::queue& workq = GPUHandle::syclqueue();
    int64_t *d_ipiv;
    real_t *d_work;
            // Leading dimension
    int lda = N;

    // Pivot indices
    d_ipiv = tracked_syclMalloc<int64_t>(N, workq);

    // Scratchpad size
    int64_t lwork_rf = oneapi::mkl::lapack::getrf_scratchpad_size<real_t>( workq, N, N, lda);
    real_t *d_work_rf = tracked_syclMalloc<real_t>(lwork_rf, workq);

    // LU Decomposition
    oneapi::mkl::lapack::getrf( workq, N, N, d_A, N, d_ipiv, d_work_rf, lwork_rf).wait();

    tracked_syclFree(d_work_rf);

    // Inversion scratchpad size
    int64_t lwork_ri = oneapi::mkl::lapack::getri_scratchpad_size<real_t>( workq, N, lda);
    real_t *d_work_ri = tracked_syclMalloc<real_t>(lwork_ri, workq);

    // Inverse computation
    oneapi::mkl::lapack::getri( workq, N, d_A, lda, d_ipiv, d_work_ri, lwork_ri).wait();

    workq.wait_and_throw();

    tracked_syclFree(d_ipiv);
    tracked_syclFree(d_work_ri);
#endif // !GANSU_CPU_ONLY
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

/**
 * @brief Performs Cholesky decomposition on an N x N symmetric positive definite matrix in device memory.
 *
 * The input matrix is overwritten with the result. The decomposition produces a lower triangular
 * matrix L such that A = L * L^T.
 *
 * @param d_A Pointer to the N x N matrix in device memory (input/output).
 * @param N The size of the matrix (number of rows/columns).
 */
void choleskyDecomposition(double *d_A, const int N) try {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === Eigen CPU path (row-major) ===
        // GPU does Cholesky with UPPER fill on row-major data, then zeros upper triangle.
        // Row-major UPPER Cholesky = column-major LOWER Cholesky on the transposed matrix.
        // For symmetric A, this yields L such that A = L * L^T (L is lower triangular).
        using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<RowMajorMatrixXd> A(d_A, N, N);
        Eigen::LLT<Eigen::MatrixXd> llt(A);  // Eigen computes col-major L from A
        Eigen::MatrixXd L = llt.matrixL();
        // Store back as row-major, zero upper triangle
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                A(i, j) = (i >= j) ? L(i, j) : 0.0;
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    sycl::queue& workq = GPUHandle::syclqueue();

    std::int64_t lwork;
    real_t *d_work = nullptr;

    // Get workspace size
try {
    lwork = oneapi::mkl::lapack::potrf_scratchpad_size<real_t>( workq,
        oneapi::mkl::uplo::upper, N, N);
}
catch (oneapi::mkl::lapack::invalid_argument const& e) {
    std::cerr << "Invalid argument in potrf_scratchpad_size: "
              << e.what() << std::endl;
    return;
}

    // workspace allocation
try {
    d_work = tracked_syclMalloc<real_t>(lwork, workq);
}
catch (sycl::exception const& e) {
    std::cerr << "SYCL exception: " << e.what() << std::endl;
    if (e.code() == sycl::errc::memory_allocation) {
        std::cerr << "Failed to allocate device memory for workspace " << std::endl;
    }
    return;
}

    // Save a copy of A before Cholesky (potrf destroys input on failure)
    double* d_A_backup;
    d_A_backup = gansu::tracked_syclMalloc<double>((size_t)N * N, workq);
    workq.memcpy(d_A_backup, d_A, (size_t)N * N * sizeof(double)).wait();

    // Attempt Cholesky decomposition
bool potrf_failed = false;
std::int64_t info = 0;
try {
    auto ev = oneapi::mkl::lapack::potrf(workq,
        oneapi::mkl::uplo::upper, N, d_A, N, d_work, lwork);
    ev.wait_and_throw();
}
catch (oneapi::mkl::lapack::exception const& e) {
    potrf_failed = true;
    info = e.info();
}
catch (sycl::exception const& e) {
    potrf_failed = true;
    info = -1;
    std::cerr << "SYCL exception during potrf: " << e.what() << std::endl;
}


    if (potrf_failed) {
        // Cholesky failed — regularize with diagonal shift and retry
        std::cerr << "[RI] Cholesky failed (info=" << info
                  << "). Applying diagonal regularization." << std::endl;

        // Restore original matrix
        workq.memcpy(d_A, d_A_backup, (size_t)N * N * sizeof(double)).wait();

        // Find max diagonal element for relative shift
        std::vector<double> diag(N);
        std::vector<double> A_host((size_t)N * N);
        workq.memcpy(A_host.data(), d_A, (size_t)N * N * sizeof(double)).wait();
        double max_diag = 0.0;
        for (int i = 0; i < N; i++) {
            diag[i] = A_host[i * N + i];
            if (diag[i] > max_diag) max_diag = diag[i];
        }

        // Add shift: A' = A + ε*I, ε = 1e-8 * max_diag
        double shift = 1e-8 * max_diag;
        for (int i = 0; i < N; i++)
            A_host[i * N + i] += shift;
        workq.memcpy(d_A, A_host.data(), (size_t)N * N * sizeof(double)).wait();

        std::cerr << "[RI] Diagonal shift = " << shift << " (max_diag = " << max_diag << ")" << std::endl;

        // Retry Cholesky
//        cusolverDnDpotrf_bufferSize(cusolverHandle, CUBLAS_FILL_MODE_UPPER, N, d_A, N, &lwork);
        // Get workspace size
        try {
            lwork = oneapi::mkl::lapack::potrf_scratchpad_size<real_t>( workq,
                oneapi::mkl::uplo::upper, N, N);
        }
        catch (oneapi::mkl::lapack::invalid_argument const& e) {
            std::cerr << "Invalid argument in potrf_scratchpad_size: "
                      << e.what() << std::endl;
            return;
        }

        // workspace allocation
        gansu::tracked_syclFree(d_work);
        try {
        d_work = tracked_syclMalloc<real_t>(lwork, workq);
        }
        catch (sycl::exception const& e) {
            std::cerr << "SYCL exception: " << e.what() << std::endl;
            if (e.code() == sycl::errc::memory_allocation) {
                std::cerr << "Failed to allocate device memory for workspace " << std::endl;
            }
            return;
        }

        potrf_failed = false;
        info = 0;
        try {
            auto ev = oneapi::mkl::lapack::potrf(workq,
                oneapi::mkl::uplo::upper, N, d_A, N, d_work, lwork);
            ev.wait_and_throw();
        }
        catch (oneapi::mkl::lapack::exception const& e) {
            potrf_failed = true;
            info = e.info();
        }
        catch (sycl::exception const& e) {
            potrf_failed = true;
            info = -1;
            std::cerr << "SYCL exception during potrf: " << e.what() << std::endl;
        }

        if (potrf_failed) {
            // Still failing — try larger shift
            std::cerr << "[RI] Retry failed (info=" << info << "). Trying larger shift." << std::endl;
            workq.memcpy(d_A, d_A_backup, (size_t)N * N * sizeof(double)).wait();
            workq.memcpy(A_host.data(), d_A, (size_t)N * N * sizeof(double)).wait();
            shift = 1e-6 * max_diag;
            for (int i = 0; i < N; i++)
                A_host[i * N + i] += shift;
            workq.memcpy(d_A, A_host.data(), (size_t)N * N * sizeof(double)).wait();
            std::cerr << "[RI] Diagonal shift = " << shift << std::endl;

            info = 0;
            potrf_failed = false;
            try {
                auto ev = oneapi::mkl::lapack::potrf(workq,
                    oneapi::mkl::uplo::upper, N, d_A, N, d_work, lwork);
                ev.wait_and_throw();
            }
            catch (oneapi::mkl::lapack::exception const& e) {
                potrf_failed = true;
                info = e.info();
            }
            catch (sycl::exception const& e) {
                potrf_failed = true;
                info = -1;
                std::cerr << "SYCL exception during potrf: " << e.what() << std::endl;
            }

            if (potrf_failed) {
                std::cerr << "[RI] ERROR: Cholesky still failed after regularization." << std::endl;
            }
        }

        if (info == 0) {
            std::cerr << "[RI] Cholesky succeeded after regularization." << std::endl;
        }
    }

    gansu::tracked_syclFree(d_A_backup);

try{
    // Set zero to the upper triangular part
    const int num_threads = 256;
    const int num_blocks = (N * N + num_threads - 1) / num_threads;

    workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                       [=](sycl::nd_item<1> item_ct1) {
                           setZeroUpperTriangle(item_ct1, d_A, N);
                       }).wait();

    // Cleanup
    tracked_syclFree(d_work);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}
#endif // !GANSU_CPU_ONLY
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}


/**
 * @brief Solve the equation AX = B for X, where A is a lower triangular matrix.
 * The input matrix B is overwritten with the result X. 
 * @param d_A Pointer to the row x row lower triangular matrix in device memory.
 * @param d_B Pointer to the row x col matrix in device memory (input/output).
 * @param row The number of rows.
 * @param row The number of columns.
 */
void solve_lower_triangular(double* d_A, double* d_B, int row, int col) {
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path: solve L * X = B for X using Eigen ===
        // d_A is row-major lower triangular (row x row), d_B is row-major (row x col)
        // After solving, result overwrites d_B.
        {
            using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
            Eigen::Map<RowMajorMatrixXd> A(d_A, row, row);
            Eigen::Map<RowMajorMatrixXd> B(d_B, row, col);

            // A is lower triangular in row-major. Eigen's triangularView<Lower> works on the mapped matrix.
            // Solve L * X = B → X = L^{-1} * B
            Eigen::MatrixXd X = A.triangularView<Eigen::Lower>().solve(B);

            // Copy result back to d_B (row-major)
            B = X;
        }
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    try {
        sycl::queue& workq = GPUHandle::syclqueue();

        // 1. 転置用バッファを用意
        double* d_A_tmp = tracked_syclMalloc<double>(row * row, workq);

        // 転置 A → d_A_tmp
        auto ev_trans = oneapi::mkl::blas::column_major::omatcopy(
            workq,
            oneapi::mkl::transpose::trans,  // 転置
            row, row,
            1.0,                           // スケーリング
            d_A, row,
            d_A_tmp, row
        );
        ev_trans.wait_and_throw();

        // 2. 一時バッファ d_tmp を用意
        double* d_tmp = tracked_syclMalloc<double>(row * col, workq);

        // ゼロ初期化バッファ（nullptr 回避用）
        double* d_zero = tracked_syclMalloc<double>(row * col, workq);
        workq.fill(d_zero, 0.0, row * col).wait();

        const double alpha = 1.0;
        const double beta = 0.0;

        // 3. d_B を column-major に転置して d_tmp にコピー
        auto ev_copy = oneapi::mkl::blas::column_major::omatadd(
            workq,
            oneapi::mkl::transpose::trans,  // B^T
            oneapi::mkl::transpose::nontrans,
            row, col,
            alpha, d_B, col,
            beta, d_zero, row,
            d_tmp, row
        );
        ev_copy.wait_and_throw();

        // 4. TRSM: solve d_A_tmp * X = d_tmp
        auto ev_trsm = oneapi::mkl::blas::column_major::trsm(
            workq,
            oneapi::mkl::side::left,
            oneapi::mkl::uplo::lower,
            oneapi::mkl::transpose::nontrans,
            oneapi::mkl::diag::nonunit,
            row, col,
            alpha,
            d_A_tmp, row,
            d_tmp, row
        );
        ev_trsm.wait_and_throw();

        // 5. 結果を再び row-major に転置して d_B に書き戻す
        auto ev_back = oneapi::mkl::blas::column_major::omatadd(
            workq,
            oneapi::mkl::transpose::trans,  // X^T → row-major
            oneapi::mkl::transpose::nontrans,
            col, row,
            alpha,
            d_tmp, row,
            beta,
            d_zero, col,
            d_B, col
        );
        ev_back.wait_and_throw();

        // 6. 一時メモリ解放
        tracked_syclFree(d_A_tmp);
        tracked_syclFree(d_tmp);
        tracked_syclFree(d_zero);
    }
    catch (sycl::exception const& exc) {
        std::cerr << "SYCL exception caught in solve_lower_triangular: " 
                  << exc.what() << std::endl;
        std::exit(1);
    }
#endif // !GANSU_CPU_ONLY
}


inline void writeMatrixToFile(std::string filename, double* array, size_t size) {
    std::ofstream outFile(filename);
    if (!outFile) 
        throw std::runtime_error("ファイルを書き込み用に開けませんでした");
    
    for (size_t i = 0; i < size; i++) {
        outFile << std::fixed << std::setprecision(15) << array[i] << "\n";
    }
}

/**
 * @brief Compute the intermediate matrix B for the RI approximation.
 * @param shell_type_infos Information about the basis functions
 * @param d_primitive_shells Pointer to the primitive shells in device memory
 * @param d_cgto_normalization_factors Pointer to the normalization factors of the CGTOs in device memory
 * @param auxiliary_shell_type_infos Information about the auxiliary basis functions
 * @param d_auxiliary_primitive_shells Pointer to the primitive shells of the auxiliary basis functions in device memory
 * @param d_auxiliary_cgto_normalization_factors Pointer to the normalization factors of the auxiliary CGTOs in device memory
 * @param d_intermediate_matrix_B Pointer to the intermediate matrix B in device memory
 * @param num_basis Number of basis functions
 * @param num_auxiliary_basis Number of auxiliary basis functions
 * @param d_boyst_grid The grid values of the precomputed Boys function
 * @param verbose Whether to print additional information
 * @details This function computes the intermediate matrix B for the RI approximation.
 * @details (1) \f$ A_{pq} = (p|q) \f$. (two-center ERIs)
 * @details (2) \f$ A^{-1} = LL^T \f$. (Cholesky decomposition)
 * @details (3) \f$ B_{\mu\nu}^p = \sum_{q}^{M_\textrm{aux}} (\mu\nu|q)L_{qp}.
 */
void compute_RI_IntermediateMatrixB(
    const std::vector<ShellTypeInfo> &shell_type_infos,
    const std::vector<ShellPairTypeInfo> &shell_pair_type_infos,
    const PrimitiveShell *d_primitive_shells,
    const real_t *d_cgto_normalization_factors,
    const std::vector<ShellTypeInfo> &auxiliary_shell_type_infos,
    const PrimitiveShell *d_auxiliary_primitive_shells,
    const real_t *d_auxiliary_cgto_normalization_factors,
    real_t *d_intermediate_matrix_B,
    const size_t2 *d_primitive_shell_pair_indices,
    const real_t *d_schwarz_upper_bound_factors,
    const real_t *d_auxiliary_schwarz_upper_bound_factors,
    const real_t schwarz_screening_threshold, const int num_basis,
    const int num_auxiliary_basis, const real_t *d_boys_grid,
    const bool verbose) try {
//  dpct::device_ext &dev_ct1 = dpct::get_current_device();
//  sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    sycl::queue& workq = GPUHandle::syclqueue();

    // Allocate device memory for the two-center ERIs
    real_t* d_two_center_eri;
    try {
        d_two_center_eri = tracked_syclMalloc<real_t>(num_auxiliary_basis * num_auxiliary_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for two-center ERIs: ") +
            std::string(e.what()));
    }
    workq
        .memset(d_two_center_eri, 0.0,
                num_auxiliary_basis * num_auxiliary_basis * sizeof(real_t))
        .wait();

    // Compute the two-center ERIs of the auxiliary basis functions
    gansu::report_progress("integrals_ri", 0, 0, nullptr);  // 2-center start
    std::cout << "[RI] Computing 2-center ERIs (Naux=" << num_auxiliary_basis << ")..." << std::endl;
    computeTwoCenterERIs(
        auxiliary_shell_type_infos,
        d_auxiliary_primitive_shells,
        d_auxiliary_cgto_normalization_factors,
        d_two_center_eri,
        num_auxiliary_basis,
        d_boys_grid,
        d_auxiliary_schwarz_upper_bound_factors,
        schwarz_screening_threshold,
        verbose);
    std::cout << "[RI] 2-center ERIs done." << std::endl;

    // // Compute the inverse of the two-center ERI matrix (it is overwritten with its inverse)
    // invertMatrix(d_two_center_eri, num_auxiliary_basis);

    // Cholesky decomposition of the inverse of the two-center ERI matrix (it is overwritten with the result)
    gansu::report_progress("integrals_ri", 1, 0, nullptr);  // Cholesky
    std::cout << "[RI] Cholesky decomposition..." << std::endl;
    choleskyDecomposition(d_two_center_eri, num_auxiliary_basis);

    // Allocate device memory for the three-center ERIs
    real_t* d_three_center_eri;
    try {
        d_three_center_eri = tracked_syclMalloc<real_t>((size_t)num_basis * (size_t)num_basis * (size_t)num_auxiliary_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for three-center ERIs: ") +
            std::string(e.what()));
    }
    workq
        .memset(d_three_center_eri, 0.0,
                (size_t)num_basis * (size_t)num_basis * (size_t)num_auxiliary_basis * sizeof(real_t))
        .wait();

    // Compute the three-center ERIs of the auxiliary basis functions and the basis functions
    gansu::report_progress("integrals_ri", 2, 0, nullptr);  // 3-center start
    std::cout << "[RI] Computing 3-center ERIs (Naux=" << num_auxiliary_basis << ", Nbasis=" << num_basis << ")..." << std::endl;
    computeThreeCenterERIs(
        shell_type_infos,
        shell_pair_type_infos,
        d_primitive_shells,
        d_cgto_normalization_factors,
        auxiliary_shell_type_infos,
        d_auxiliary_primitive_shells,
        d_auxiliary_cgto_normalization_factors,
        d_three_center_eri,
        d_primitive_shell_pair_indices,
        num_basis,
        num_auxiliary_basis,
        d_boys_grid,
        d_schwarz_upper_bound_factors,
        d_auxiliary_schwarz_upper_bound_factors,
        schwarz_screening_threshold,
        verbose);
    std::cout << "[RI] 3-center ERIs done." << std::endl;

    // Compute the intermediate matrix B
    gansu::report_progress("integrals_ri", 3, 0, nullptr);  // B matrix
    std::cout << "[RI] Building B matrix (L^-1 * 3c-ERI)..." << std::endl;
    solve_lower_triangular(d_two_center_eri, d_three_center_eri, num_auxiliary_basis, num_basis*num_basis);
    workq.memcpy(d_intermediate_matrix_B, d_three_center_eri,
                 sizeof(real_t) * num_auxiliary_basis * num_basis * num_basis);
    std::cout << "[RI] B matrix done." << std::endl;
    gansu::report_progress("integrals_ri", 4, 0, nullptr);  // RI done

    tracked_syclFree(d_two_center_eri);
    tracked_syclFree(d_three_center_eri);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void computeIntermediateMatrixB(
    const real_t* d_three_center_eri,
    const real_t* d_two_center_eri,
    real_t* d_intermediate_matrix_B,
    const int num_basis,
    const int num_auxiliary_basis)
{
    // B_{\mu\nu}^p = \sum_{q}^{M_\textrm{aux}} (\mu\nu|q)L_{qp}
    // B[p][\mu][\nu] = \sum_{q}^{M_\textrm{aux}} T[q][\mu][\nu] * L[q][p]

#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path ===
        gansu::cpu::computeRIIntermediateMatrixB_cpu(
            d_three_center_eri, d_two_center_eri, d_intermediate_matrix_B,
            num_basis, num_auxiliary_basis);
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    const int num_threads = 256;
    const int num_blocks = (num_auxiliary_basis * num_basis * num_basis + num_threads - 1) / num_threads;
    sycl::queue& workq = GPUHandle::syclqueue();
    workq.parallel_for(
        sycl::nd_range<1>(num_blocks * num_threads, num_threads),
        [=](sycl::nd_item<1> item_ct1) {
            computeRIIntermediateMatrixB_kernel(item_ct1,
                d_three_center_eri, d_two_center_eri, d_intermediate_matrix_B,
                num_basis, num_auxiliary_basis);
        });
#endif // !GANSU_CPU_ONLY
}




//* With density matrix
//void computeFockMatrix_RI_RHF_with_density_matrix(
//    const real_t *d_density_matrix, const real_t *d_core_hamiltonian_matrix,
//    const real_t *d_intermediate_matrix_B, real_t *d_fock_matrix,
//    const int num_basis, const int num_auxiliary_basis, real_t *d_J,
//    real_t *d_K, real_t *d_W, real_t *d_T, real_t *d_V) {
void computeFockMatrix_RI_RHF_with_density_matrix(
    const real_t* d_density_matrix,
    const real_t* d_core_hamiltonian_matrix,
    const real_t* d_intermediate_matrix_B,
    real_t* d_fock_matrix,
    const int num_basis,
    const int num_auxiliary_basis,
    real_t* d_J,
    real_t* d_K,
    real_t* d_W,
    real_t* d_T,
    real_t* d_V){
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path ===
        {
            const size_t nao = num_basis;
            const size_t nao2 = nao * nao;
            const size_t naux = num_auxiliary_basis;

            // W[P] = sum_{mu nu} B[P][mu][nu] * D[mu][nu]  (contract B with density)
            for (size_t P = 0; P < naux; P++) {
                double sum = 0.0;
                for (size_t ij = 0; ij < nao2; ij++) {
                    sum += d_intermediate_matrix_B[P * nao2 + ij] * d_density_matrix[ij];
                }
                d_W[P] = sum;
            }

            // J = sum_P W[P] * B[P]
            gansu::cpu::weighted_sum_matrices_cpu(d_J, d_intermediate_matrix_B, d_W, num_basis, num_auxiliary_basis);

            // K: T[P] = D^T * B[P], V[P] = T[P]^T * B[P], K = sum_P V[P]
            // T[P][mu][nu] = sum_la D[la][mu] * B[P][la][nu]  (D^T * B[P])
            for (size_t P = 0; P < naux; P++) {
                const real_t* Bp = d_intermediate_matrix_B + P * nao2;
                real_t* Tp = d_T + P * nao2;
                for (size_t mu = 0; mu < nao; mu++) {
                    for (size_t nu = 0; nu < nao; nu++) {
                        double sum = 0.0;
                        for (size_t la = 0; la < nao; la++) {
                            sum += d_density_matrix[la * nao + mu] * Bp[la * nao + nu];
                        }
                        Tp[mu * nao + nu] = sum;
                    }
                }
            }
            // V[P][mu][nu] = sum_la T[P][la][mu] * B[P][la][nu]  (T[P]^T * B[P])
            for (size_t P = 0; P < naux; P++) {
                const real_t* Tp = d_T + P * nao2;
                const real_t* Bp = d_intermediate_matrix_B + P * nao2;
                real_t* Vp = d_V + P * nao2;
                for (size_t mu = 0; mu < nao; mu++) {
                    for (size_t nu = 0; nu < nao; nu++) {
                        double sum = 0.0;
                        for (size_t la = 0; la < nao; la++) {
                            sum += Tp[la * nao + mu] * Bp[la * nao + nu];
                        }
                        Vp[mu * nao + nu] = sum;
                    }
                }
            }
            gansu::cpu::sum_matrices_cpu(d_K, d_V, num_basis, num_auxiliary_basis);

            // F = H + J - 0.5*K
            gansu::cpu::computeFockMatrix_RI_RHF_cpu(d_core_hamiltonian_matrix, d_J, d_K, d_fock_matrix, num_basis);
        }
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    sycl::queue& workq = GPUHandle::syclqueue();
    //cublasManager cublas;
//    dpct::blas::descriptor_ptr cublasHandle = GPUHandle::cublas();

    // the following is used in the two kernels. So, if necessary, it should be changed for each kernel.
    const int num_threads = 256;
    const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;

    double alpha = 1.0;
    double beta = 0.0;

    ////////////////////////////////// compute J-matrix //////////////////////////////////
//    cublasDgemv(cublasHandle, CUBLAS_OP_T, num_basis*num_basis, num_auxiliary_basis, &alpha, d_intermediate_matrix_B, num_basis*num_basis, d_density_matrix, 1, &beta, d_W, 1);
    oneapi::mkl::blas::column_major::gemv(
        workq,
        oneapi::mkl::transpose::trans,
        num_basis * num_basis,          // rows of B
        num_auxiliary_basis,            // cols of B
        alpha,
        d_intermediate_matrix_B, num_basis * num_basis,
        d_density_matrix, 1,
        beta,
        d_W, 1
    );
    // J = sum(W[i] * B[i])
    workq.parallel_for(
            sycl::nd_range<1>(num_blocks * num_threads, num_threads),
            [=](sycl::nd_item<1> item) {
                   weighted_sum_matrices_kernel( item,
                       d_J, d_intermediate_matrix_B, d_W, num_basis,
                       num_auxiliary_basis, false);
             });

    ////////////////////////////////// compute K-matrix //////////////////////////////////
    oneapi::mkl::blas::column_major::gemm_batch(
        workq,
        oneapi::mkl::transpose::trans,   // A = D^T
        oneapi::mkl::transpose::nontrans,
        num_basis, num_basis, num_basis,
        alpha,
        d_density_matrix, num_basis, 0,
        d_intermediate_matrix_B, num_basis, num_basis*num_basis,
        beta,
        d_T, num_basis, num_basis*num_basis,
        num_auxiliary_basis
    );
/*
    cublasDgemmStridedBatched(
        cublasHandle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        num_basis, num_basis, num_basis,
        &alpha,
        d_density_matrix, num_basis, 0,
        d_intermediate_matrix_B, num_basis, num_basis*num_basis,
        &beta,
        d_T, num_basis, num_basis*num_basis,
        num_auxiliary_basis
    );
    cublasDgemmStridedBatched(
        cublasHandle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        num_basis, num_basis, num_basis,
        &alpha,
        d_T, num_basis, num_basis*num_basis,
        d_intermediate_matrix_B, num_basis, num_basis*num_basis,
        &beta,
        d_V, num_basis, num_basis*num_basis,
        num_auxiliary_basis
    );
*/
    oneapi::mkl::blas::column_major::gemm_batch(
        workq,
        oneapi::mkl::transpose::trans,   // A = D^T
        oneapi::mkl::transpose::nontrans,
        num_basis, num_basis, num_basis,
        alpha,
        d_T, num_basis, num_basis*num_basis,
        d_intermediate_matrix_B, num_basis, num_basis*num_basis,
        beta,
        d_V, num_basis, num_basis*num_basis,
        num_auxiliary_basis
    );
    // K = sum(V^p)
    workq.parallel_for(
            sycl::nd_range<1>(num_blocks * num_threads, num_threads),
            [=](sycl::nd_item<1> item) {
                       sum_matrices_kernel(item, d_K, d_V, num_basis,
                                       num_auxiliary_basis, false);
                   });

    ////////////////////////////////// compute Fock matrix //////////////////////////////////
    // F = H + J - (1/2)*K
    workq.parallel_for(
            sycl::nd_range<1>(num_blocks * num_threads, num_threads),
            [=](sycl::nd_item<1> item) {
                   computeFockMatrix_RI_RHF_kernel(item, 
                       d_core_hamiltonian_matrix, d_J, d_K,
                       d_fock_matrix, num_basis);
             });
    workq.wait_and_throw();
#endif // !GANSU_CPU_ONLY
}
/**/






//* With coefficient matrix
void packThreeDimensionalTensorX(const sycl::nd_item<1>& item_ct1,
    const real_t* d_X_in, real_t* d_X_out,
    const int num_basis, const int num_auxiliary_basis, const int num_occ)
{
    const size_t idx = item_ct1.get_global_linear_id();
    const size_t total_size = (size_t)num_auxiliary_basis * num_basis * num_occ;

    if (idx >= total_size) {
        return;
    }

    const int p = idx / (num_basis * num_occ);
    const int mu = (idx % (num_basis * num_occ)) / num_occ;
    const int k = (idx % (num_basis * num_occ)) % num_occ;

    d_X_out[((size_t)num_auxiliary_basis * num_occ) * mu + num_occ * p + k] = d_X_in[idx];
}


void computeFockMatrix_RI_RHF_with_coefficient_matrix(
    const real_t* d_coefficient_matrix,
    const real_t* d_density_matrix,
    const real_t* d_core_hamiltonian_matrix,
    const real_t* d_intermediate_matrix_B,
    real_t* d_fock_matrix,
    const int num_basis,
    const int num_auxiliary_basis,
    const int num_occ,
    real_t* d_J,
    real_t* d_K,
    real_t* d_W,
    real_t* d_X,
    real_t* d_X_packed)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path ===
        {
            const size_t nao = num_basis;
            const size_t nao2 = nao * nao;
            const size_t naux = num_auxiliary_basis;
            const size_t nocc = num_occ;

            // W[P] = sum_{mu nu} B[P][mu][nu] * D[mu][nu]
            for (size_t P = 0; P < naux; P++) {
                double sum = 0.0;
                for (size_t ij = 0; ij < nao2; ij++) {
                    sum += d_intermediate_matrix_B[P * nao2 + ij] * d_density_matrix[ij];
                }
                d_W[P] = sum;
            }

            // J = sum_P W[P] * B[P]
            gansu::cpu::weighted_sum_matrices_cpu(d_J, d_intermediate_matrix_B, d_W, num_basis, num_auxiliary_basis);

            // K via coefficient matrix:
            // GANSU stores C row-major with C[AO=row, MO=col], i.e.,
            // d_coefficient_matrix[nu * nao + i] = C[nu, i].
            // GPU cublas computes X[P, mu, i] = sum_nu C[nu, i] * B[P, mu, nu]
            // (i.e., X[P] = B[P] * C_occ) and stores it at
            // d_X[P*nao*nocc + mu*nocc + i].
            std::memset(d_K, 0, nao2 * sizeof(real_t));
            for (size_t P = 0; P < naux; P++) {
                const real_t* Bp = d_intermediate_matrix_B + P * nao2;
                real_t* Xp = d_X + P * nao * nocc;
                for (size_t mu = 0; mu < nao; mu++) {
                    for (size_t i = 0; i < nocc; i++) {
                        double sum = 0.0;
                        for (size_t nu = 0; nu < nao; nu++) {
                            // C[nu, i] * B[P, mu, nu]
                            sum += d_coefficient_matrix[nu * nao + i] * Bp[mu * nao + nu];
                        }
                        Xp[mu * nocc + i] = sum;
                    }
                }
           }

            // Pack X: X_packed[mu][P*nocc+k] = X[P*nao*nocc + mu*nocc + k]
            gansu::cpu::packThreeDimensionalTensorX_cpu(d_X, d_X_packed, num_basis, num_auxiliary_basis, num_occ);

            // K = 2 * X_packed^T * X_packed:  (nao x nao) = (nao x naux*nocc)^T * (nao x naux*nocc)
            // Row-major: X_packed[mu][j] where j = P*nocc+k, dimensions (nao x naux*nocc)
            // K[mu][nu] = 2 * sum_j X_packed[mu][j] * X_packed[nu][j]
            const size_t naux_nocc = naux * nocc;
            for (size_t mu = 0; mu < nao; mu++) {
                for (size_t nu = 0; nu < nao; nu++) {
                    double sum = 0.0;
                    for (size_t j = 0; j < naux_nocc; j++) {
                        sum += d_X_packed[mu * naux_nocc + j] * d_X_packed[nu * naux_nocc + j];
                    }
                    d_K[mu * nao + nu] = 2.0 * sum;
                }
            }

            // F = H + J - 0.5*K
            gansu::cpu::computeFockMatrix_RI_RHF_cpu(d_core_hamiltonian_matrix, d_J, d_K, d_fock_matrix, num_basis);
        }
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    sycl::queue& workq = GPUHandle::syclqueue();

    double alpha = 1.0;
    double beta = 0.0;
    const int num_threads = 256;
    const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;

    ////////////////////////////////// compute J-matrix //////////////////////////////////
    oneapi::mkl::blas::column_major::gemv(
        workq,
        oneapi::mkl::transpose::trans,
        num_basis * num_basis,          // rows of B
        num_auxiliary_basis,            // cols of B
        alpha,
        d_intermediate_matrix_B, num_basis * num_basis,
        d_density_matrix, 1,
        beta,
        d_W, 1
    );
    // J = sum(W[i] * B[i])
    workq.parallel_for(
            sycl::nd_range<1>(num_blocks * num_threads, num_threads),
            [=](sycl::nd_item<1> item) {
                   weighted_sum_matrices_kernel( item,
                       d_J, d_intermediate_matrix_B, d_W, num_basis,
                       num_auxiliary_basis, false);
             });

    ////////////////////////////////// compute K-matrix //////////////////////////////////
    workq.memset(d_K, 0, sizeof(real_t) * num_basis * num_basis).wait();
    oneapi::mkl::blas::column_major::gemm_batch(
        workq,
        oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::nontrans,
        num_occ, num_basis, num_basis,
        alpha,
        d_coefficient_matrix, num_basis, 0,
        d_intermediate_matrix_B, num_basis, num_basis*num_basis,
        beta,
        d_X, num_occ, num_basis * num_occ,
        num_auxiliary_basis
    );
/*
    cublasDgemmStridedBatched(
        cublasHandle,
        CUBLAS_OP_N, CUBLAS_OP_N,
        num_occ, num_basis, num_basis,
        &alpha,
        d_coefficient_matrix, num_basis, 0,
        d_intermediate_matrix_B, num_basis, num_basis * num_basis,
        &beta,
        d_X, num_occ, num_basis * num_occ,
        num_auxiliary_basis
    );
*/
    workq.parallel_for(
        sycl::nd_range<1>(((num_auxiliary_basis * num_basis * num_occ + num_threads - 1) /
                    num_threads) * num_threads, num_threads),
        [=](sycl::nd_item<1> item) {
            packThreeDimensionalTensorX(item, d_X, d_X_packed, num_basis,
                                        num_auxiliary_basis, num_occ);
        });
    alpha = 2.0;
    oneapi::mkl::blas::column_major::gemm(
        workq,
        oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
        num_basis, num_basis, num_occ * num_auxiliary_basis,
        alpha,
        d_X_packed, num_occ * num_auxiliary_basis,
        d_X_packed, num_occ * num_auxiliary_basis,
        beta,
        d_K, num_basis
    );
/*
    cublasDgemm(
        cublasHandle,
        CUBLAS_OP_T, CUBLAS_OP_N,
        num_basis, num_basis, num_occ * num_auxiliary_basis,
        &alpha,
        d_X_packed, num_occ * num_auxiliary_basis,
        d_X_packed, num_occ * num_auxiliary_basis,
        &beta,
        d_K, num_basis
    );
*/

    ////////////////////////////////// compute Fock matrix //////////////////////////////////
    // F = H + J - (1/2)*K
    workq.parallel_for(
            sycl::nd_range<1>(num_blocks * num_threads, num_threads),
            [=](sycl::nd_item<1> item) {
                   computeFockMatrix_RI_RHF_kernel(item, 
                           d_core_hamiltonian_matrix, d_J, d_K,
                           d_fock_matrix, num_basis);
                   });
    workq.wait_and_throw();
#endif // !GANSU_CPU_ONLY
}








void computeFockMatrix_RI_RHF(const real_t *d_density_matrix,
                              const real_t *d_core_hamiltonian_matrix,
                              const real_t *d_intermediate_matrix_B,
                              real_t *d_fock_matrix, const int num_basis,
                              const int num_auxiliary_basis,
                              real_t* d_J, real_t* d_K, real_t* d_W,
                              real_t* d_T, real_t* d_V) try {
    sycl::queue& workq = GPUHandle::syclqueue();
//    dpct::device_ext &dev_ct1 = dpct::get_current_device();
//    sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    //cublasManager cublas;
//    dpct::blas::descriptor_ptr cublasHandle = GPUHandle::cublas();

    // the following is used in the two kernels. So, if necessary, it should be changed for each kernel.
    const int num_threads = 256;
    const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;

    real_t alpha = 1.0;
    real_t beta = 0.0;

    ////////////////////////////////// compute J-matrix //////////////////////////////////
    oneapi::mkl::blas::column_major::gemv(workq, oneapi::mkl::transpose::trans, num_basis*num_basis,
                            num_auxiliary_basis, alpha, d_intermediate_matrix_B,
                            num_basis*num_basis, d_density_matrix, 1, beta, d_W, 1);
//    cublasDgemv(cublasHandle, CUBLAS_OP_T, num_basis*num_basis, num_auxiliary_basis, &alpha, d_intermediate_matrix_B, num_basis*num_basis, d_density_matrix, 1, &beta, d_W, 1);

    // J = sum(W[i] * B[i])
    workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                       [=](sycl::nd_item<1> item_ct1) {
                           weighted_sum_matrices_kernel(item_ct1, 
                               d_J, d_intermediate_matrix_B, d_W, num_basis,
                               num_auxiliary_basis, false);
                       });


    ////////////////////////////////// compute K-matrix //////////////////////////////////

    oneapi::mkl::blas::column_major::gemm_batch(
        workq,
        oneapi::mkl::transpose::trans,      // D^T
        oneapi::mkl::transpose::nontrans,   // B_i
        num_basis, num_basis, num_basis,
        alpha,
        d_density_matrix, num_basis, 0,     // strideA = 0
        d_intermediate_matrix_B, num_basis, num_basis*num_basis,
        beta,
        d_T, num_basis, num_basis*num_basis,
        num_auxiliary_basis
    );

    oneapi::mkl::blas::column_major::gemm_batch(
        workq,
        oneapi::mkl::transpose::trans,      // T_i^T
        oneapi::mkl::transpose::nontrans,   // B_i
        num_basis, num_basis, num_basis,
        alpha,
        d_T, num_basis, num_basis*num_basis,
        d_intermediate_matrix_B, num_basis, num_basis*num_basis,
        beta,
        d_V, num_basis, num_basis*num_basis,
        num_auxiliary_basis
    );

    // K = sum(V^p)
    workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                       [=](sycl::nd_item<1> item_ct1) {
                           sum_matrices_kernel(item_ct1, d_K, d_V, num_basis,
                                               num_auxiliary_basis, false);
                       });

    ////////////////////////////////// compute Fock matrix //////////////////////////////////

    // F = H + J - (1/2)*K
    workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                       [=](sycl::nd_item<1> item_ct1) {
                           computeFockMatrix_RI_RHF_kernel(item_ct1,
                               d_core_hamiltonian_matrix, d_J, d_K,
                               d_fock_matrix, num_basis);
                       });
    workq.wait_and_throw();

}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void computeFockMatrix_RI_UHF(const real_t *d_density_matrix_a,
                              const real_t *d_density_matrix_b,
                              const real_t *d_core_hamiltonian_matrix,
                              const real_t *d_intermediate_matrix_B,
                              real_t *d_fock_matrix_a, real_t *d_fock_matrix_b,
                              const int num_basis,
                              const int num_auxiliary_basis) try {
//    dpct::device_ext &dev_ct1 = dpct::get_current_device();
//    sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    //cublasManager cublas;
//    dpct::blas::descriptor_ptr cublasHandle = GPUHandle::cublas();
     sycl::queue& workq = GPUHandle::syclqueue();

    const size_t nao2 = (size_t)num_basis * num_basis;

    ////////////////////////////////// compute J-matrix //////////////////////////////////
    real_t* d_J = nullptr;
    real_t* d_density_matrix = nullptr;
    try {
        d_J = tracked_syclMalloc<real_t>(nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for J matrix: ") +
            std::string(e.what()));
    }
    try {
        d_density_matrix = tracked_syclMalloc<real_t>(nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for density matrix: ") +
            std::string(e.what()));
    }

    // D = D_a + D_b
    matrixAddition(workq, d_density_matrix_a, d_density_matrix_b, d_density_matrix, num_basis);

    // W = B D (Matrix(M_aux x M^2 matrix) * Vector (M^2 x 1) )
    real_t* d_W = nullptr;
    try {
        d_W = tracked_syclMalloc<real_t>(num_auxiliary_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for W vector: ") +
            std::string(e.what()));
    }

#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path for J-matrix ===
        for (int P = 0; P < num_auxiliary_basis; P++) {
            double sum = 0.0;
            for (size_t ij = 0; ij < nao2; ij++) {
                sum += d_intermediate_matrix_B[P * nao2 + ij] * d_density_matrix[ij];
            }
            d_W[P] = sum;
        }
        gansu::cpu::weighted_sum_matrices_cpu(d_J, d_intermediate_matrix_B, d_W, num_basis, num_auxiliary_basis);
#ifndef GANSU_CPU_ONLY
    } else {
        // === GPU path for J-matrix ===
        const int num_threads = 256;
        const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;
        real_t alpha = 1.0;
        real_t beta = 0.0;

        oneapi::mkl::blas::column_major::gemv(workq, oneapi::mkl::transpose::trans, num_basis*num_basis,
                                num_auxiliary_basis, alpha, d_intermediate_matrix_B,
                                num_basis*num_basis, d_density_matrix, 1, beta, d_W, 1);
//       cublasDgemv(cublasHandle, CUBLAS_OP_T, num_basis*num_basis, num_auxiliary_basis, &alpha, d_intermediate_matrix_B, num_basis*num_basis, d_density_matrix, 1, &beta, d_W, 1);
        workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                           [=](sycl::nd_item<1> item_ct1) {
                               weighted_sum_matrices_kernel(item_ct1,
                                   d_J, d_intermediate_matrix_B, d_W, num_basis,
                                   num_auxiliary_basis, false);
                           });

    }
#endif

    // free the memory
    tracked_syclFree(d_W);
    tracked_syclFree(d_density_matrix);

    ////////////////////////////////// compute K-matrix //////////////////////////////////
    real_t* d_T = nullptr;
    real_t* d_V = nullptr;
    try {
        d_T = tracked_syclMalloc<real_t>(num_auxiliary_basis * nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for T matrix: ") +
            std::string(e.what()));
    }
    try {
        d_V = tracked_syclMalloc<real_t>(num_auxiliary_basis * nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for V matrix: ") +
            std::string(e.what()));
    }

    ////////////// compute Ka-matrix //////////////
    real_t* d_Ka = nullptr;
    try {
        d_Ka = tracked_syclMalloc<real_t>(nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for Ka matrix: ") +
            std::string(e.what()));
    }

    // T^p = B^p Da^T (matrixMatrixProduct already has CPU fallback)
    for(int p=0; p<num_auxiliary_basis; p++){
        matrixMatrixProduct(&d_intermediate_matrix_B[p*num_basis*num_basis], d_density_matrix_a, &d_T[p*nao2], num_basis, false, true);
    }

    // V^p = B^p (T^p)^T
    for(int p=0; p<num_auxiliary_basis; p++){
        matrixMatrixProduct(&d_intermediate_matrix_B[p*num_basis*num_basis], &d_T[p*nao2], &d_V[p*num_basis*num_basis], num_basis, false, true);
    }

    // Ka = sum(V^p)
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        gansu::cpu::sum_matrices_cpu(d_Ka, d_V, num_basis, num_auxiliary_basis);
#ifndef GANSU_CPU_ONLY
    } else {
        const int num_threads = 256;
        const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;
        workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                           [=](sycl::nd_item<1> item_ct1) {
                               sum_matrices_kernel(item_ct1, d_Ka, d_V, num_basis,
                                                   num_auxiliary_basis, false);
                           });
    }
#endif

    ////////////// compute Kb-matrix //////////////
    real_t* d_Kb = nullptr;
    try {
        d_Kb = tracked_syclMalloc<real_t>(nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for Kb matrix: ") +
            std::string(e.what()));
    }

    // T^p = B^p Da^T
    // Note: cublasDgemmBatched should be used?
    for(int p=0; p<num_auxiliary_basis; p++){
        matrixMatrixProduct(&d_intermediate_matrix_B[p*nao2], d_density_matrix_b, &d_T[p*num_basis*num_basis], num_basis, false, true);
    }

    // V^p = B^p (T^p)^T
    // Note: cublasDgemmBatched should be used?
    for(int p=0; p<num_auxiliary_basis; p++){
        matrixMatrixProduct(&d_intermediate_matrix_B[p*nao2], &d_T[p*num_basis*num_basis], &d_V[p*num_basis*num_basis], num_basis, false, true);
    }

    // Kb = sum(V^p)
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        gansu::cpu::sum_matrices_cpu(d_Kb, d_V, num_basis, num_auxiliary_basis);
#ifndef GANSU_CPU_ONLY
    } else {
        const int num_threads = 256;
        const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;
        workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                           [=](sycl::nd_item<1> item_ct1) {
                              sum_matrices_kernel(item_ct1, d_Kb, d_V, num_basis,
                                                   num_auxiliary_basis, false);
                           });
    }
#endif

    // free the memory
    tracked_syclFree(d_T);
    tracked_syclFree(d_V);

    ////////////////////////////////// compute Fock matrix //////////////////////////////////

    // F_a = H + J - K_a
    // F_b = H + J - K_b
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        gansu::cpu::computeFockMatrix_RI_UHF_cpu(d_core_hamiltonian_matrix, d_J, d_Ka, d_fock_matrix_a, num_basis);
        gansu::cpu::computeFockMatrix_RI_UHF_cpu(d_core_hamiltonian_matrix, d_J, d_Kb, d_fock_matrix_b, num_basis);
#ifndef GANSU_CPU_ONLY
    } else {
        const int num_threads = 256;
        const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;
        workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                           [=](sycl::nd_item<1> item_ct1) {
                               computeFockMatrix_RI_UHF_kernel(item_ct1, 
                                   d_core_hamiltonian_matrix, d_J, d_Ka,
                                   d_fock_matrix_a, num_basis);
                           });
        workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                           [=](sycl::nd_item<1> item_ct1) {
                               computeFockMatrix_RI_UHF_kernel(item_ct1,
                                   d_core_hamiltonian_matrix, d_J, d_Kb,
                                   d_fock_matrix_b, num_basis);
                           });
    }
#endif

    // free the memory
    tracked_syclFree(d_J);
    tracked_syclFree(d_Ka);
    tracked_syclFree(d_Kb);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void computeFockMatrix_RI_ROHF(
    const real_t *d_density_matrix_closed, const real_t *d_density_matrix_open,
    const real_t *d_core_hamiltonian_matrix, const real_t *d_coefficient_matrix,
    const real_t *d_overlap_matrix, const real_t *d_intermediate_matrix_B,
    const ROHF_ParameterSet ROH_parameters, real_t *d_fock_matrix_closed,
    real_t *d_fock_matrix_open, real_t *d_fock_matrix, const int num_closed,
    const int num_open, const int num_basis,
    const int num_auxiliary_basis) try {
//    dpct::device_ext &dev_ct1 = dpct::get_current_device();
//    sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    sycl::queue& workq = GPUHandle::syclqueue();
    //cublasManager cublas;
//    dpct::blas::descriptor_ptr cublasHandle = GPUHandle::cublas();
    const size_t nao2 = (size_t)num_basis * num_basis;

    real_t* d_temp_F_MO_closed = nullptr;
    real_t* d_temp_F_MO_open = nullptr;
    real_t* d_temp_R_MO = nullptr;
    real_t* d_temp_matrix1 = nullptr;
    real_t* d_temp_matrix2 = nullptr;
    try {
        d_temp_F_MO_closed = tracked_syclMalloc<real_t>(nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for closed-shell Fock matrix: ") +
            std::string(e.what()));
    }
    try {
        d_temp_F_MO_open = tracked_syclMalloc<real_t>(nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for open-shell Fock matrix: ") +
            std::string(e.what()));
    }
    try {
        d_temp_R_MO = tracked_syclMalloc<real_t>(nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for unified Fock matrix: ") +
            std::string(e.what()));
    }
    try {
        d_temp_matrix1 = tracked_syclMalloc<real_t>(nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for temporary matrix 1: ") +
            std::string(e.what()));
    }
    try {
        d_temp_matrix2 = tracked_syclMalloc<real_t>(nao2, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for temporary matrix 2: ") +
            std::string(e.what()));
    }

    {// compute the Fock matrices for the closed- and open-shell orbitals using RI approximation


        ////////////////////////////////// compute J-matrix //////////////////////////////////
        real_t* d_J = nullptr;
        real_t* d_density_matrix = nullptr;
        try {
            d_J = tracked_syclMalloc<real_t>(nao2, workq);
        }
        catch (sycl::exception const& e) {
            THROW_EXCEPTION(
                std::string("Failed to allocate device memory for J matrix: ") +
                std::string(e.what()));
        }
        try {
            d_density_matrix = tracked_syclMalloc<real_t>(nao2, workq);
        }
        catch (sycl::exception const& e) {
            THROW_EXCEPTION(
                std::string("Failed to allocate device memory for density matrix: ") +
                std::string(e.what()));
        }

        // D = D_closed + D_open
        matrixAddition(workq, d_density_matrix_closed, d_density_matrix_open, d_density_matrix, num_basis);

        // W = B D (Matrix(M_aux x M^2 matrix) * Vector (M^2 x 1) )
        real_t* d_W = nullptr;
        try {
            d_W = tracked_syclMalloc<real_t>(num_auxiliary_basis, workq);
        }
        catch (sycl::exception const& e) {
            THROW_EXCEPTION(
                std::string("Failed to allocate device memory for W vector: ") +
                std::string(e.what()));
        }

#ifndef GANSU_CPU_ONLY
        if (!gpu_available()) {
#endif
            // === CPU path for J ===
            for (int P = 0; P < num_auxiliary_basis; P++) {
                double sum = 0.0;
                for (size_t ij = 0; ij < nao2; ij++) {
                    sum += d_intermediate_matrix_B[P * nao2 + ij] * d_density_matrix[ij];
                }
                d_W[P] = sum;
            }
            gansu::cpu::weighted_sum_matrices_cpu(d_J, d_intermediate_matrix_B, d_W, num_basis, num_auxiliary_basis);
#ifndef GANSU_CPU_ONLY
        } else {
            // === GPU path for J ===
            const int num_threads = 256;
            const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;

            double alpha = 1.0;
            double beta = 0.0;

            oneapi::mkl::blas::column_major::gemv(workq, oneapi::mkl::transpose::trans, num_basis*num_basis,
                                num_auxiliary_basis, alpha, d_intermediate_matrix_B,
                                num_basis*num_basis, d_density_matrix, 1, beta, d_W, 1);
//            cublasDgemv(cublasHandle, CUBLAS_OP_T, num_basis*num_basis, num_auxiliary_basis, &alpha, d_intermediate_matrix_B, num_basis*num_basis, d_density_matrix, 1, &beta, d_W, 1);

            // J = sum(W[i] * B[i])
            workq.parallel_for(
               sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                [=](sycl::nd_item<1> item_ct1) {
                    weighted_sum_matrices_kernel(item_ct1, d_J, d_intermediate_matrix_B, d_W,
                                                 num_basis, num_auxiliary_basis,
                                                 false);
                });

        }
#endif

        tracked_syclFree(d_W);

        ////////////////////////////////// compute Kclosed-matrix //////////////////////////////////
        real_t* d_T = nullptr;
        real_t* d_V = nullptr;
        try {
            d_T = tracked_syclMalloc<real_t>(num_auxiliary_basis * nao2, workq);
        }
        catch (sycl::exception const& e) {
            THROW_EXCEPTION(
                std::string("Failed to allocate device memory for T matrix: ") +
                std::string(e.what()));
        }
        try {
            d_V = tracked_syclMalloc<real_t>(num_auxiliary_basis * nao2, workq);
        }
        catch (sycl::exception const& e) {
            THROW_EXCEPTION(
                std::string("Failed to allocate device memory for V matrix: ") +
                std::string(e.what()));
        }

        real_t* d_Kclosed = nullptr;
        try {
            d_Kclosed = tracked_syclMalloc<real_t>(nao2, workq);
        }
        catch (sycl::exception const& e) {
            THROW_EXCEPTION(
                std::string("Failed to allocate device memory for Kclosed matrix: ") +
                std::string(e.what()));
        }

        for(int p=0; p<num_auxiliary_basis; p++){
            matrixMatrixProduct(&d_intermediate_matrix_B[p*nao2], d_density_matrix, &d_T[p*nao2], num_basis, false, true);
        }

        // V^p = B^p (T^p)^T
        for(int p=0; p<num_auxiliary_basis; p++){
            matrixMatrixProduct(&d_intermediate_matrix_B[p*num_basis*num_basis], &d_T[p*num_basis*num_basis], &d_V[p*num_basis*num_basis], num_basis, false, true);
        }

        // Kclosed = sum(V^p)
#ifndef GANSU_CPU_ONLY
        if (!gpu_available()) {
#endif
            gansu::cpu::sum_matrices_cpu(d_Kclosed, d_V, num_basis, num_auxiliary_basis);
#ifndef GANSU_CPU_ONLY
        } else {
            const int num_threads = 256;
            const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;
            workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                [=](sycl::nd_item<1> item_ct1) {
                    sum_matrices_kernel(item_ct1, d_Kclosed, d_V, num_basis,
                                        num_auxiliary_basis, false);
                });
        }
#endif

        ////////////// compute Kopen-matrix //////////////
        real_t* d_Kopen = nullptr;
        try {
            d_Kopen = tracked_syclMalloc<real_t>(nao2, workq);
        }
        catch (sycl::exception const& e) {
            THROW_EXCEPTION(
                std::string("Failed to allocate device memory for Kopen matrix: ") +
                std::string(e.what()));
        }

        // D = 0.5*D_closed + D_open
        weightedMatrixSum(workq, d_density_matrix_closed, d_density_matrix_open, d_density_matrix, 0.5, 1.0, num_basis);

        for(int p=0; p<num_auxiliary_basis; p++){
            matrixMatrixProduct(&d_intermediate_matrix_B[p*nao2], d_density_matrix, &d_T[p*nao2], num_basis, false, true);
        }

        for(int p=0; p<num_auxiliary_basis; p++){
            matrixMatrixProduct(&d_intermediate_matrix_B[p*nao2], &d_T[p*nao2], &d_V[p*num_basis*num_basis], num_basis, false, true);
        }
        // Kopen = sum(V^p)
#ifndef GANSU_CPU_ONLY
        if (!gpu_available()) {
#endif
            gansu::cpu::sum_matrices_cpu(d_Kopen, d_V, num_basis, num_auxiliary_basis);
#ifndef GANSU_CPU_ONLY
        } else {
            const int num_threads = 256;
            const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;
            workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                [=](sycl::nd_item<1> item_ct1) {
                    sum_matrices_kernel(item_ct1, d_Kopen, d_V, num_basis,
                                        num_auxiliary_basis, false);
                });

        }
#endif

        tracked_syclFree(d_T);
        tracked_syclFree(d_V);

        ////////////////////////////////// compute Fock matrix //////////////////////////////////

        // Fclosed = H + J - 0.5*Kclosed
        // Fopen = 0.5*(H + J - Kopen)
#ifndef GANSU_CPU_ONLY
        if (!gpu_available()) {
#endif
            gansu::cpu::computeFockMatrix_RI_ROHF_cpu(d_core_hamiltonian_matrix, d_J, d_Kclosed, d_Kopen, d_fock_matrix_closed, d_fock_matrix_open, num_basis);
#ifndef GANSU_CPU_ONLY
        } else {
            const int num_threads = 256;
            const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;
            workq.parallel_for(sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                [=](sycl::nd_item<1> item_ct1) {
                    computeFockMatrix_RI_ROHF_kernel(item_ct1,
                        d_core_hamiltonian_matrix, d_J, d_Kclosed, d_Kopen,
                        d_fock_matrix_closed, d_fock_matrix_open, num_basis);
                });
        }
#endif

        tracked_syclFree(d_J);
        tracked_syclFree(d_Kclosed);
        tracked_syclFree(d_Kopen);
        tracked_syclFree(d_density_matrix);
    }

    { // Transforms the Fock matrices from AO to the MO (matrixMatrixProduct has CPU fallback)
        matrixMatrixProduct(d_coefficient_matrix, d_fock_matrix_closed, d_temp_matrix1, num_basis, true, false);
        matrixMatrixProduct(d_temp_matrix1, d_coefficient_matrix, d_temp_F_MO_closed, num_basis, false, false);

        matrixMatrixProduct(d_coefficient_matrix, d_fock_matrix_open, d_temp_matrix1, num_basis, true, false);
        matrixMatrixProduct(d_temp_matrix1, d_coefficient_matrix, d_temp_F_MO_open, num_basis, false, false);
    }

    { // compute the unified Fock matrix R_MO
#ifndef GANSU_CPU_ONLY
        if (!gpu_available()) {
#endif
            // === CPU path: unified Fock matrix ===
            const int N = num_basis;
            const auto Acc = ROH_parameters.Acc, Bcc = ROH_parameters.Bcc;
            const auto Aoo = ROH_parameters.Aoo, Boo = ROH_parameters.Boo;
            const auto Avv = ROH_parameters.Avv, Bvv = ROH_parameters.Bvv;
            for (int i = 0; i < N; i++) {
                for (int j = i; j < N; j++) {
                    enum { CLOSED, OPEN, VIRTUAL };
                    int si = (i < num_closed) ? CLOSED : ((i < num_closed + num_open) ? OPEN : VIRTUAL);
                    int sj = (j < num_closed) ? CLOSED : ((j < num_closed + num_open) ? OPEN : VIRTUAL);
                    real_t Fc = d_temp_F_MO_closed[i * N + j];
                    real_t Fo = d_temp_F_MO_open[i * N + j];
                    real_t d = 0.0;
                    if      (si == CLOSED && sj == CLOSED)  d = 2.0 * (Acc * Fo + Bcc * (Fc - Fo));
                    else if (si == CLOSED && sj == OPEN)    d = 2.0 * (Fc - Fo);
                    else if (si == CLOSED && sj == VIRTUAL)  d = Fc;
                    else if (si == OPEN && sj == OPEN)      d = 2.0 * (Aoo * Fo + Boo * (Fc - Fo));
                    else if (si == OPEN && sj == VIRTUAL)    d = 2.0 * Fo;
                    else if (si == VIRTUAL && sj == VIRTUAL) d = 2.0 * (Avv * Fo + Bvv * (Fc - Fo));
                    d_temp_R_MO[i * N + j] = d;
                    if (i != j) d_temp_R_MO[j * N + i] = d;
                }
            }
#ifndef GANSU_CPU_ONLY
        } else {
            // === GPU path: unified Fock matrix ===
            const size_t num_elements = num_basis * (num_basis+1) / 2;
            const size_t threads_per_block = 256;
            const size_t num_blocks = (num_elements + threads_per_block - 1) / threads_per_block;
            workq.parallel_for(
                sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                [=](sycl::nd_item<1> item_ct1) {
                    computeUnifiedFockMatrix_ROHF_kernel(item_ct1,
                        d_temp_F_MO_closed, d_temp_F_MO_open, ROH_parameters,
                        d_temp_R_MO, num_closed, num_open, num_basis);
                });
        }
        }
#endif

    { // Transform the unified Fock matrix from MO to AO by F_AO = S*C*R_MO*C^T*S
        // temp1 = S*C
        matrixMatrixProduct(d_overlap_matrix, d_coefficient_matrix, d_temp_matrix1, num_basis, false, false);
        // temp2 = temp1 * R_MO
        matrixMatrixProduct(d_temp_matrix1, d_temp_R_MO, d_temp_matrix2, num_basis, false, false);
        // temp1 = temp2 * C^T
        matrixMatrixProduct(d_temp_matrix2, d_coefficient_matrix, d_temp_matrix1, num_basis, false, true);
        // temp2 = temp1 * S
        matrixMatrixProduct(d_temp_matrix1, d_overlap_matrix, d_fock_matrix, num_basis, false, false);
    }

    // free the temporary memory
    tracked_syclFree(d_temp_F_MO_closed);
    tracked_syclFree(d_temp_F_MO_open);
    tracked_syclFree(d_temp_R_MO);
    tracked_syclFree(d_temp_matrix1);
    tracked_syclFree(d_temp_matrix2);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

template <int S0, int S1>
void submit_2center_kernel(sycl::queue& workq,
    int num_blocks, int threads_per_block,
    real_t* d_two_center_eri,
    const PrimitiveShell* d_auxiliary_primitive_shells,
    const real_t* d_auxiliary_cgto_normalization_factors,
    ShellTypeInfo shell_s0, ShellTypeInfo shell_s1,
    int num_shell_pairs,
    const double* d_auxiliary_schwarz_upper_bound_factors,
    double schwarz_screening_threshold,
    int num_auxiliary_basis,
    const real_t* d_boys_grid)
{
    workq.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item) {
                gpu::launch_2center_kernel<S0, S1>(
                    item,
                    d_two_center_eri,
                    d_auxiliary_primitive_shells,
                    d_auxiliary_cgto_normalization_factors,
                    shell_s0, shell_s1, num_shell_pairs,
                    d_auxiliary_schwarz_upper_bound_factors,
                    schwarz_screening_threshold,
                    num_auxiliary_basis, d_boys_grid);
            });
    });
}

#define SUBMIT_2CENTER(S0, S1)                                      \
    submit_2center_kernel<S0, S1>(                                  \
        workq, num_blocks, threads_per_block,                       \
        d_two_center_eri,                                           \
        d_auxiliary_primitive_shells,                               \
        d_auxiliary_cgto_normalization_factors,                     \
        shell_s0, shell_s1, num_shell_pairs,                         \
        d_auxiliary_schwarz_upper_bound_factors,                    \
        schwarz_screening_threshold,                                \
        num_auxiliary_basis, d_boys_grid)

inline void submit_2center_rys(
    sycl::queue& workq,
    int num_blocks,
    int threads_per_block,
    real_t* d_two_center_eri,
    const PrimitiveShell* d_auxiliary_primitive_shells,
    const real_t* d_auxiliary_cgto_normalization_factors,
    ShellTypeInfo shell_s0,
    ShellTypeInfo shell_s1,
    int num_shell_pairs,
    const double* d_auxiliary_schwarz_upper_bound_factors,
    double schwarz_screening_threshold,
    int num_auxiliary_basis,
    const real_t* d_boys_grid,
    int s1)
{
    workq.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(
                num_blocks * threads_per_block,
                threads_per_block),
            [=](sycl::nd_item<1> item_ct1) {
                gpu::Rys_int2c2e(
                    item_ct1,
                    d_two_center_eri,
                    d_auxiliary_primitive_shells,
                    d_auxiliary_cgto_normalization_factors,
                    shell_s0, shell_s1, num_shell_pairs,
                    d_auxiliary_schwarz_upper_bound_factors,
                    schwarz_screening_threshold,
                    s1, d_boys_grid);
            });
    });
}

#define SUBMIT_2CENTER_RYS()                                      \
    submit_2center_rys(                                           \
        workq, num_blocks, threads_per_block,                     \
        d_two_center_eri,                                         \
        d_auxiliary_primitive_shells,                             \
        d_auxiliary_cgto_normalization_factors,                   \
        shell_s0, shell_s1, num_shell_pairs,                       \
        d_auxiliary_schwarz_upper_bound_factors,                  \
        schwarz_screening_threshold,                              \
        num_auxiliary_basis, d_boys_grid, s1)

void computeTwoCenterERIs(
    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,
    const PrimitiveShell* d_auxiliary_primitive_shells,
    const real_t* d_auxiliary_cgto_normalization_factors,
    real_t* d_two_center_eri,
    const int num_auxiliary_basis,
    const real_t* d_boys_grid,
    const real_t* d_auxiliary_schwarz_upper_bound_factors,
    const real_t schwarz_screening_threshold,
    const bool verbose)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path ===
        std::cout << "[CPU RI] Computing 2-center ERIs... Naux=" << num_auxiliary_basis << std::endl;
        gansu::cpu::computeTwoCenterERIs(
            auxiliary_shell_type_infos,
            d_auxiliary_primitive_shells,
            d_auxiliary_cgto_normalization_factors,
            d_two_center_eri,
            num_auxiliary_basis);
        std::cout << "[CPU RI] 2-center ERIs done" << std::endl;
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    sycl::queue &workq = GPUHandle::syclqueue();
    const int threads_per_block = 128;
    const int auxiliary_shell_type_count = auxiliary_shell_type_infos.size();


    std::vector<std::pair<int, int>> shell_pairs;

    // a <= b の2つ組を作る
    for (int a = 0; a < auxiliary_shell_type_count; ++a) {
        for (int b = a; b < auxiliary_shell_type_count; ++b) {
            shell_pairs.emplace_back(a, b);
        }
    }

    // (a + b) の降順にソート
    std::sort(shell_pairs.begin(), shell_pairs.end(),
        [](const auto& lhs, const auto& rhs) {
            return (lhs.first + lhs.second) > (rhs.first + rhs.second);  // 降順
        });

    // make multi stream
    const int num_kernels = shell_pairs.size();

    // for-loop for sorted shell-type (s0, s1)
    for(const auto& pair: shell_pairs) {
        int s0, s1;
        std::tie(s0, s1) = pair;

        const ShellTypeInfo shell_s0 = auxiliary_shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = auxiliary_shell_type_infos[s1];

        const int num_shell_pairs = (s0==s1) ? (shell_s0.count*(shell_s0.count+1)/2) : (shell_s0.count*shell_s1.count); // the number of pairs of primitive shells = the number of threads
        const int num_blocks = (num_shell_pairs + threads_per_block - 1) / threads_per_block; // the number of blocks
//        sycl::range<3> blocks(1, 1, num_blocks);
//        sycl::range<3> threads(1, 1, threads_per_block);


        // real_t*, PrimitiveShell*, real_t*, ShellTypeInfo, ShellTypeInfo, int, int
        bool use_rys = (s0 >= N_ORBITAL_TYPE_AUX || s1 >= N_ORBITAL_TYPE_AUX);

#if !defined(COMPUTE_G_AUX)
        use_rys = use_rys || (s0 >= 4 || s1 >= 4);
#endif
        if (use_rys) {
            SUBMIT_2CENTER_RYS();
        }
        else {
        switch (s0) {
        case 0:
            switch (s1) {
            case 0: SUBMIT_2CENTER(0, 0); break;
            case 1: SUBMIT_2CENTER(0, 1); break;
            case 2: SUBMIT_2CENTER(0, 2); break;
            case 3: SUBMIT_2CENTER(0, 3); break;
            case 4: SUBMIT_2CENTER(0, 4); break;
            default:
                throw std::runtime_error("Invalid s1 for s0=0");
            }
            break;
        
        case 1:
            switch (s1) {
            case 1: SUBMIT_2CENTER(1, 1); break;
            case 2: SUBMIT_2CENTER(1, 2); break;
            case 3: SUBMIT_2CENTER(1, 3); break;
            case 4: SUBMIT_2CENTER(1, 4); break;
            default:
                throw std::runtime_error("Invalid s1 for s0=1");
            }
            break;

        case 2:
            switch (s1) {
            case 2: SUBMIT_2CENTER(2, 2); break;
            case 3: SUBMIT_2CENTER(2, 3); break;
            case 4: SUBMIT_2CENTER(2, 4); break;
            default:
                throw std::runtime_error("Invalid s1 for s0=2");
            }
            break;

        case 3:
            switch (s1) {
            case 3: SUBMIT_2CENTER(3, 3); break;
            case 4: SUBMIT_2CENTER(3, 4); break;
            default:
                throw std::runtime_error("Invalid s1 for s0=3");
            }
            break;

        case 4:
            switch (s1) {
            case 4: SUBMIT_2CENTER(4, 4); break;
            default:
                throw std::runtime_error("Invalid s1 for s0=4");
            }
            break;

        default:
            throw std::runtime_error("Invalid s0");
        }
        }
/*
            workq.submit([&](sycl::handler& cgh){
            cgh.parallel_for(sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                       [=](sycl::nd_item<1> item_ct1) {
                gpu::launch_2center_kernel(item_ct1,
                    s0, s1, d_two_center_eri,
                    d_auxiliary_primitive_shells, d_auxiliary_cgto_normalization_factors,
                    shell_s0, shell_s1, num_shell_pairs,
                    d_auxiliary_schwarz_upper_bound_factors, 
                    schwarz_screening_threshold, num_auxiliary_basis, d_boys_grid);
            });
            });
*/

        if(verbose){
            std::cout << "(" << shell_type_to_shell_name(s0) << "|" << shell_type_to_shell_name(s1) << "): ";
            std::cout << "|" << shell_type_to_shell_name(s0) << "|=" << shell_s0.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s1) << "|=" << shell_s1.count << ", ";
            std::cout << "|[a|b]|=" << num_shell_pairs << ", ";
            std::cout << "num_blocks: " << num_blocks << std::endl;
        }
    }

    workq.wait(); 
#endif // !GANSU_CPU_ONLY
}

inline int calcIdx_triangular_(int a, int b, int N){
    return (int)(a*N - (a*(a-1))/2) + (b-a);
}


inline bool use_rys_3center(int s0, int s1, int s2)
{
    bool use_rys = (s0 >= N_ORBITAL_TYPE_BASIS || s1 >= N_ORBITAL_TYPE_BASIS || s2 >= N_ORBITAL_TYPE_AUX);
#if !defined(COMPUTE_D_BASIS)
    use_rys = use_rys || (s0 >= 2 || s1 >= 2);
#endif
#if !defined(COMPUTE_G_AUX)
    use_rys = use_rys || (s2 >= 4);
#endif
    return use_rys;
}

template<int s0, int s1, int s2>
sycl::event  submit_3center_kernel(
    sycl::queue& workq, int num_blocks, int threads_per_block,
    real_t* d_three_center_eri,
    const PrimitiveShell* d_shell,
    const PrimitiveShell* d_shell_aux, const real_t* d_cgto_normalization_factors,
    const real_t* d_auxiliary_cgto_normalization_factors,
    ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, ShellTypeInfo shell_s2,
    int64_t num_tasks, int num_basis,
    const size_t2* dp_ind, const double* schwarz_bound,
    const double* d_auxiliary_schwarz_upper_bound_factors,
    double schwarz_screening_threshold,
    int num_auxiliary_basis,
    const double* d_boys_grid)
{
    return workq.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                   [=](sycl::nd_item<1> item) {
            gpu::launch_3center_kernel<s0, s1, s2>(item,
                d_three_center_eri, d_shell,
                d_shell_aux, d_cgto_normalization_factors,
                d_auxiliary_cgto_normalization_factors, shell_s0, shell_s1, shell_s2,
                num_tasks, num_basis, dp_ind, schwarz_bound,
                d_auxiliary_schwarz_upper_bound_factors, 
                schwarz_screening_threshold, num_auxiliary_basis, d_boys_grid);
        });
        });
}


#define SUBMIT_3CENTER(S0, S1, S2)                                  \
    submit_3center_kernel<S0, S1, S2>(                              \
        workq, num_blocks, threads_per_block,                       \
        d_three_center_eri,                                         \
        d_primitive_shells,                                        \
        d_auxiliary_primitive_shells,                              \
        d_cgto_normalization_factors,                               \
        d_auxiliary_cgto_normalization_factors,                     \
        shell_s0, shell_s1, shell_s2,                               \
        num_tasks, num_basis,                                       \
        dp_ind, schwarz_bound,                                      \
        d_auxiliary_schwarz_upper_bound_factors,                    \
        schwarz_screening_threshold,                                \
        num_auxiliary_basis, d_boys_grid)

sycl::event submit_3c_rys(
    sycl::queue& workq, int num_blocks, int threads_per_block,
    real_t* d_three_center_eri,
    const PrimitiveShell* d_shell,
    const PrimitiveShell* d_shell_aux, const real_t* d_cgto_normalization_factors,
    const real_t* d_auxiliary_cgto_normalization_factors,
    ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, ShellTypeInfo shell_s2,
    int64_t num_tasks, int num_basis,
    const size_t2* dp_ind, const double* schwarz_bound,
    const double* d_auxiliary_schwarz_upper_bound_factors,
    double schwarz_screening_threshold,
    int num_auxiliary_basis,
    const double* d_boys_grid)
{
    return workq.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item) {
                Rys_int3c2e( item,
                    d_three_center_eri, d_shell,
                    d_shell_aux, d_cgto_normalization_factors,
                    d_auxiliary_cgto_normalization_factors, shell_s0, shell_s1, shell_s2,
                    num_tasks, num_basis, dp_ind, schwarz_bound,
                    d_auxiliary_schwarz_upper_bound_factors,
                    schwarz_screening_threshold, num_auxiliary_basis, d_boys_grid);
            });
    });
}

#define SUBMIT_3CENTER_RYS()                                      \
    submit_3c_rys(                                                \
        workq, num_blocks, threads_per_block,                     \
        d_three_center_eri,                                       \
        d_primitive_shells,                                       \
        d_auxiliary_primitive_shells,                             \
        d_cgto_normalization_factors,                             \
        d_auxiliary_cgto_normalization_factors,                   \
        shell_s0, shell_s1, shell_s2,                             \
        num_tasks, num_basis,                                     \
        dp_ind, schwarz_bound,                                    \
        d_auxiliary_schwarz_upper_bound_factors,                  \
        schwarz_screening_threshold,                              \
        num_auxiliary_basis, d_boys_grid)

sycl::event submit_3center(
    sycl::queue& workq,
    int s0, int s1, int s2,
    int num_blocks,
    int threads_per_block,
    real_t* d_three_center_eri,
    const PrimitiveShell* d_primitive_shells,
    const PrimitiveShell* d_auxiliary_primitive_shells,
    const real_t* d_cgto_normalization_factors,
    const real_t* d_auxiliary_cgto_normalization_factors,
    ShellTypeInfo shell_s0,
    ShellTypeInfo shell_s1,
    ShellTypeInfo shell_s2,
    int64_t num_tasks,
    int num_basis,
    const size_t2* dp_ind,
    const double* schwarz_bound,
    const double* d_auxiliary_schwarz_upper_bound_factors,
    double schwarz_screening_threshold,
    int num_auxiliary_basis,
    const double* d_boys_grid)
{
    // 共通の起動引数
#define SUBMIT_3CENTER_LOCAL(S0, S1, S2)                         \
    submit_3center_kernel<S0, S1, S2>(                           \
        workq, num_blocks, threads_per_block,                    \
        d_three_center_eri,                                      \
        d_primitive_shells,                                      \
        d_auxiliary_primitive_shells,                            \
        d_cgto_normalization_factors,                            \
        d_auxiliary_cgto_normalization_factors,                  \
        shell_s0, shell_s1, shell_s2,                            \
        num_tasks, num_basis,                                    \
        dp_ind, schwarz_bound,                                   \
        d_auxiliary_schwarz_upper_bound_factors,                 \
        schwarz_screening_threshold,                             \
        num_auxiliary_basis, d_boys_grid)

    if (use_rys_3center(s0, s1, s2)) {
        return submit_3c_rys(
            workq, num_blocks, threads_per_block,
            d_three_center_eri,
            d_primitive_shells,
            d_auxiliary_primitive_shells,
            d_cgto_normalization_factors,
            d_auxiliary_cgto_normalization_factors,
            shell_s0, shell_s1, shell_s2,
            num_tasks, num_basis,
            dp_ind, schwarz_bound,
            d_auxiliary_schwarz_upper_bound_factors,
            schwarz_screening_threshold,
            num_auxiliary_basis, d_boys_grid);
    }

    // s0, s1, s2 は実行時変数なのでテンプレートを選択する
    switch (s0) {
    case 0:
        switch (s1) {
        case 0:
            switch (s2) {
            case 0: return SUBMIT_3CENTER_LOCAL(0, 0, 0);
            case 1: return SUBMIT_3CENTER_LOCAL(0, 0, 1);
            case 2: return SUBMIT_3CENTER_LOCAL(0, 0, 2);
            case 3: return SUBMIT_3CENTER_LOCAL(0, 0, 3);
            case 4: return SUBMIT_3CENTER_LOCAL(0, 0, 4);
            }
            break;

        case 1:
            switch (s2) {
            case 0: return SUBMIT_3CENTER_LOCAL(0, 1, 0);
            case 1: return SUBMIT_3CENTER_LOCAL(0, 1, 1);
            case 2: return SUBMIT_3CENTER_LOCAL(0, 1, 2);
            case 3: return SUBMIT_3CENTER_LOCAL(0, 1, 3);
            case 4: return SUBMIT_3CENTER_LOCAL(0, 1, 4);
            }
            break;

        case 2:
            switch (s2) {
            case 0: return SUBMIT_3CENTER_LOCAL(0, 2, 0);
            case 1: return SUBMIT_3CENTER_LOCAL(0, 2, 1);
            case 2: return SUBMIT_3CENTER_LOCAL(0, 2, 2);
            case 3: return SUBMIT_3CENTER_LOCAL(0, 2, 3);
            case 4: return SUBMIT_3CENTER_LOCAL(0, 2, 4);
            }
            break;
        }
        break;

    case 1:
        switch (s1) {
        case 1:
            switch (s2) {
            case 0: return SUBMIT_3CENTER_LOCAL(1, 1, 0);
            case 1: return SUBMIT_3CENTER_LOCAL(1, 1, 1);
            case 2: return SUBMIT_3CENTER_LOCAL(1, 1, 2);
            case 3: return SUBMIT_3CENTER_LOCAL(1, 1, 3);
            case 4: return SUBMIT_3CENTER_LOCAL(1, 1, 4);
            }
            break;

        case 2:
            switch (s2) {
            case 0: return SUBMIT_3CENTER_LOCAL(1, 2, 0);
            case 1: return SUBMIT_3CENTER_LOCAL(1, 2, 1);
            case 2: return SUBMIT_3CENTER_LOCAL(1, 2, 2);
            case 3: return SUBMIT_3CENTER_LOCAL(1, 2, 3);
            case 4: return SUBMIT_3CENTER_LOCAL(1, 2, 4);
            }
            break;
        }
        break;

    case 2:
        if (s1 == 2) {
            switch (s2) {
            case 0: return SUBMIT_3CENTER_LOCAL(2, 2, 0);
            case 1: return SUBMIT_3CENTER_LOCAL(2, 2, 1);
            case 2: return SUBMIT_3CENTER_LOCAL(2, 2, 2);
            case 3: return SUBMIT_3CENTER_LOCAL(2, 2, 3);
            case 4: return SUBMIT_3CENTER_LOCAL(2, 2, 4);
            }
        }
        break;
    }

#undef SUBMIT_3CENTER_LOCAL

    throw std::runtime_error(
        "submit_3center: unsupported shell combination");
}

void computeThreeCenterERIs(
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells,
    const real_t* d_cgto_normalization_factors,
    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,
    const PrimitiveShell* d_auxiliary_primitive_shells,
    const real_t* d_auxiliary_cgto_normalization_factors,
    real_t* d_three_center_eri,
    const size_t2* d_primitive_shell_pair_indices,
    const int num_basis,
    const int num_auxiliary_basis,
    const real_t* d_boys_grid,
    const real_t* d_schwarz_upper_bound_factors,
    const real_t* d_auxiliary_schwarz_upper_bound_factors,
    const real_t schwarz_screening_threshold,
    const bool verbose)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path ===
        std::cout << "[CPU RI] Computing 3-center ERIs... Naux=" << num_auxiliary_basis << " Nbasis=" << num_basis << std::endl;
        gansu::cpu::computeThreeCenterERIs(
            shell_type_infos,
            d_primitive_shells,
            d_cgto_normalization_factors,
            auxiliary_shell_type_infos,
            d_auxiliary_primitive_shells,
            d_auxiliary_cgto_normalization_factors,
            d_three_center_eri,
            num_basis,
            num_auxiliary_basis);
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    const int threads_per_block = 128;
    const int shell_type_count = shell_type_infos.size();
    const int auxiliary_shell_type_count = auxiliary_shell_type_infos.size();


    // Call the kernel functions from (ss|s),... (e.g. (ss|s), (ss|p), (sp|s), (sp|p), (pp|s), (pp|p) for s and p shells)

    // list shell-triples for sorted shell-type (s0, s1, s2)
    std::vector<std::tuple<int, int, int>> shell_triples;
    for (int a = 0; a < shell_type_count; ++a) {
        for (int b = a; b < shell_type_count; ++b) {
            for (int c = 0; c < auxiliary_shell_type_count; ++c) {
                shell_triples.emplace_back(a, b, c);
            }
        }
    }
    // sort by sum (a + b + c) in descending order
    std::sort(shell_triples.begin(), shell_triples.end(),
        [](const auto& lhs, const auto& rhs) {
            int sum_lhs = std::get<0>(lhs) + std::get<1>(lhs) + std::get<2>(lhs);
            int sum_rhs = std::get<0>(rhs) + std::get<1>(rhs) + std::get<2>(rhs);
            return sum_lhs > sum_rhs;  // 降順
        });


    // make multi stream
    sycl::queue& workq = GPUHandle::syclqueue();
    std::vector<sycl::event> events;
    events.reserve(shell_triples.size());

    // for-loop for sorted shell-type (s0, s1, s2, s3)
    for(const auto& triple: shell_triples) {
        int s0, s1, s2;
        std::tie(s0, s1, s2) = triple;

        const ShellTypeInfo shell_s0 = shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = shell_type_infos[s1];
        const ShellTypeInfo shell_s2 = auxiliary_shell_type_infos[s2];

        const size_t num_tasks = ( (s0==s1) ? ((size_t)shell_s0.count*(shell_s0.count+1)/2) : ((size_t)shell_s0     .count*shell_s1.count) ) * (size_t)shell_s2.count; // the number of pairs of primitive shells = the number of t     hreads
        const size_t num_blocks = (num_tasks + threads_per_block - 1) / threads_per_block; // the number of blo     cks
        const size_t shell_pair_index = shell_pair_type_infos[calcIdx_triangular_(s0, s1, shell_type_count)].start_index;
        const size_t2* dp_ind = &d_primitive_shell_pair_indices[shell_pair_index];
        const double* schwarz_bound = &d_schwarz_upper_bound_factors[shell_pair_index];

        sycl::event ev = submit_3center(
            workq,
            s0, s1, s2,
            num_blocks,
            threads_per_block,
            d_three_center_eri,
            d_primitive_shells,
            d_auxiliary_primitive_shells,
            d_cgto_normalization_factors,
            d_auxiliary_cgto_normalization_factors,
            shell_s0, shell_s1, shell_s2,
            num_tasks,
            num_basis,
            dp_ind,
            schwarz_bound,
            d_auxiliary_schwarz_upper_bound_factors,
            schwarz_screening_threshold,
            num_auxiliary_basis,
            d_boys_grid);

/*
            workq.submit([&](sycl::handler& cgh){
            const size_t shell_pair_index = shell_pair_type_infos[calcIdx_triangular_(s0, s1, shell_type_count)].start_index;
            const size_t2* dp_ind = &d_primitive_shell_pair_indices[shell_pair_index];
            const double* schwarz_bound = &d_schwarz_upper_bound_factors[shell_pair_index];
            cgh.parallel_for(sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                       [=](sycl::nd_item<1> item) {
                gpu::launch_3center_kernel( item,
                    s0, s1, s2,
                    d_three_center_eri, d_primitive_shells,
                    d_auxiliary_primitive_shells, d_cgto_normalization_factors,
                    d_auxiliary_cgto_normalization_factors, shell_s0, shell_s1, shell_s2,
                    num_tasks, num_basis, dp_ind, schwarz_bound,
                    d_auxiliary_schwarz_upper_bound_factors, 
                    schwarz_screening_threshold, num_auxiliary_basis, d_boys_grid);
            });
            });
*/

        events.push_back(ev);

        if(verbose){
            std::cout << "(" << shell_type_to_shell_name(s0) << shell_type_to_shell_name(s1) << "|" << shell_type_to_shell_name(s2)<< "): ";
            std::cout << "|" << shell_type_to_shell_name(s0) << "|=" << shell_s0.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s1) << "|=" << shell_s1.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s2) << "|=" << shell_s2.count << ", ";
            std::cout << "|[ab|c]|=" << num_tasks << ", ";
            std::cout << "num_blocks: " << num_blocks << std::endl;
        }

    }

    // syncronize streams
    for (auto& ev : events) ev.wait();

#endif // !GANSU_CPU_ONLY
}

template<int IDX>
sycl::event submit_schwarz_kernel(sycl::queue& workq, sycl::nd_range<1> launch_range,
    const PrimitiveShell* d_primitive_shells, const real_t* d_cgto_normalization_factors,
    const ShellTypeInfo shell_s0, const ShellTypeInfo shell_s1,
    const size_t head, const size_t num_bra, const real_t* d_boys_grid,
    real_t* d_upper_bound_factors)
{
    return workq.submit([&](sycl::handler& cgh){
            cgh.parallel_for(launch_range,
                [=](sycl::nd_item<1> item_ct1) {
                launch_schwarz_kernel<IDX>(item_ct1,
                    d_primitive_shells, d_cgto_normalization_factors,
                    shell_s0, shell_s1, head, num_bra, d_boys_grid,
                    d_upper_bound_factors);
            });
            });
}

/**
 * @brief Compute 3-center ERIs for a single auxiliary shell type into a chunk buffer.
 *
 * Uses pointer-offset trick: the kernel writes to g_result[r * nbas² + ...] where r = c->basis_index.
 * By passing (d_chunk - aux_basis_offset * nbas²) as the output pointer, the actual writes
 * land at d_chunk[(r - aux_basis_offset) * nbas² + ...], giving a compact [nfunc_chunk × nbas²] output.
 */
void computeThreeCenterERIs_for_aux_type(sycl::queue& workq,
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells,
    const real_t* d_cgto_normalization_factors,
    const ShellTypeInfo& aux_shell_info,
    int aux_type_angular_momentum,
    const PrimitiveShell* d_auxiliary_primitive_shells,
    const real_t* d_auxiliary_cgto_normalization_factors,
    real_t* d_chunk,
    const size_t2* d_primitive_shell_pair_indices,
    const int num_basis,
    const int num_auxiliary_basis,
    const real_t* d_boys_grid,
    const real_t* d_schwarz_upper_bound_factors,
    const real_t* d_auxiliary_schwarz_upper_bound_factors,
    const real_t schwarz_screening_threshold,
    size_t aux_basis_offset,
    int nfunc_chunk)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) return;

    const int threads_per_block = 128;
    const int shell_type_count = shell_type_infos.size();

    // Apply pointer offset so kernel writes land in the compact chunk buffer
    real_t* d_output_shifted = d_chunk - (size_t)aux_basis_offset * (size_t)num_basis * (size_t)num_basis;

    const int s2 = aux_type_angular_momentum;
    const ShellTypeInfo shell_s2 = aux_shell_info;

    std::vector<sycl::event> events;
    events.reserve(shell_type_count * (shell_type_count + 1) / 2);

    // Launch all kernels on the provided stream (caller manages synchronization)
    for (int s0 = 0; s0 < shell_type_count; ++s0) {
        for (int s1 = s0; s1 < shell_type_count; ++s1) {

            const ShellTypeInfo shell_s0 = shell_type_infos[s0];
            const ShellTypeInfo shell_s1 = shell_type_infos[s1];

            const size_t num_tasks =
            ((s0 == s1)
                ? ((size_t)shell_s0.count * (shell_s0.count + 1) / 2)
                : ((size_t)shell_s0.count * shell_s1.count))
            * (size_t)shell_s2.count;

            if (num_tasks == 0) continue;

            const size_t num_blocks = (num_tasks + threads_per_block - 1) / threads_per_block;
            const int pair_idx = calcIdx_triangular_(s0, s1, shell_type_count);
            const size_t start_index = shell_pair_type_infos[pair_idx].start_index;
            const size_t2* dp_ind = &d_primitive_shell_pair_indices[start_index];
            const double* schwarz_bound = &d_schwarz_upper_bound_factors[start_index];

            sycl::event ev = submit_3center(
                workq, s0, s1, s2,
                num_blocks, threads_per_block,
                d_output_shifted, d_primitive_shells, d_auxiliary_primitive_shells,
                d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors,
                shell_s0, shell_s1, shell_s2, num_tasks, num_basis,
                dp_ind, schwarz_bound, d_auxiliary_schwarz_upper_bound_factors,
                schwarz_screening_threshold, num_auxiliary_basis, d_boys_grid);

            events.push_back(ev);
        }
    }

    for (auto& ev : events) {
        ev.wait_and_throw();
    }

#endif // !GANSU_CPU_ONLY
}


/**
 * @brief Compute the Schwarz upper bounds for the shell pairs.
 * @param shell_type_infos Information about the basis functions
 * @param shell_pair_type_infos Information about the shell pairs
 * @param d_primitive_shells Pointer to the primitive shells in device memory
 * @param d_boys_grid Pointer to the precomputed grid values of the Boys function in device memory
 * @param d_cgto_normalization_factors Pointer to the normalization factors of the CGTOs in device memory
 * @param d_upper_bound_factors Pointer to store the upper bound factors in device memory to be stored
 * @param verbose Whether to print additional information
 * @details This function computes the Schwarz upper bounds for the shell pairs.
 */
void computeSchwarzUpperBounds(
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells,
    const real_t* d_boys_grid,
    const real_t* d_cgto_normalization_factors,
    real_t* d_upper_bound_factors,
    const bool verbose)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path ===
        // Fill all Schwarz bounds with 1.0 (no screening) since CPU stored ERI
        // computes all integrals. The bounds are still needed for shell pair sorting.
        {
            size_t total_pairs = 0;
            for (const auto& sp : shell_pair_type_infos) {
                total_pairs += sp.count;
            }
            for (size_t i = 0; i < total_pairs; i++) {
                d_upper_bound_factors[i] = 1.0;
            }
        }
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    sycl::queue& workq = GPUHandle::syclqueue();
    const int threads_per_block = 256; // the number of threads per block
    const int shell_type_count = shell_type_infos.size();
    sycl::range<1> threads(threads_per_block);

    for (int s0 = 0; s0 < shell_type_count; ++s0) {
        for (int s1 = s0; s1 < shell_type_count; ++s1) {
            const ShellTypeInfo shell_s0 = shell_type_infos[s0];
            const ShellTypeInfo shell_s1 = shell_type_infos[s1];
            const size_t head = shell_pair_type_infos[get_index_2to1_horizontal(s0, s1, shell_type_count)].start_index;
            const size_t num_bra = shell_pair_type_infos[get_index_2to1_horizontal(s0, s1, shell_type_count)].count;
            const size_t num_blocks = (num_bra + threads_per_block - 1) / threads_per_block; // the number of blocks
//    dpct::dim3 blocks(num_blocks,1,1);
//    dpct::dim3 threads(threads_per_block,1,1);
            sycl::range<1> blocks(num_blocks);
            sycl::nd_range<1> launch_range(blocks * threads, threads);

            switch(schwarz_idx(s0, s1))
            {
                case 0:
                    submit_schwarz_kernel<0>(workq, launch_range,
                    d_primitive_shells, d_cgto_normalization_factors,
                    shell_s0, shell_s1, head, num_bra, d_boys_grid,
                    d_upper_bound_factors);
                    break;

                case 1:
                    submit_schwarz_kernel<1>(workq, launch_range,
                    d_primitive_shells, d_cgto_normalization_factors,
                    shell_s0, shell_s1, head, num_bra, d_boys_grid,
                    d_upper_bound_factors);
                    break;

                case 2:
                    submit_schwarz_kernel<2>(workq, launch_range,
                    d_primitive_shells, d_cgto_normalization_factors,
                    shell_s0, shell_s1, head, num_bra, d_boys_grid,
                    d_upper_bound_factors);
                    break;

                default:
                    submit_schwarz_kernel<3>(workq, launch_range,
                    d_primitive_shells, d_cgto_normalization_factors,
                    shell_s0, shell_s1, head, num_bra, d_boys_grid,
                    d_upper_bound_factors);
                    break;
            }
        }
    }
#endif // !GANSU_CPU_ONLY
}

/**
 * @brief Compute the Schwarz upper bounds for the shell pairs.
 * @param shell_aux_type_infos Information about the auxiliary primitive shells
 * @param d_primitive_shells_aux Pointer to the auxiliary primitive shells in device memory
 * @param d_boys_grid Pointer to the precomputed grid values of the Boys function in device memory
 * @param d_cgto_aux_normalization_factors Pointer to the normalization factors of the auxiliary CGTOs in device memory
 * @param d_upper_bound_factors_aux Pointer to store the upper bound factors in device memory to be stored
 * @param verbose Whether to print additional information
 * @details This function computes the Schwarz upper bounds for the shell pairs.
 */
void computeAuxiliarySchwarzUpperBounds(
    const std::vector<ShellTypeInfo>& shell_aux_type_infos,
    const PrimitiveShell* d_primitive_shells_aux,
    const real_t* d_boys_grid,
    const real_t* d_cgto_aux_normalization_factors,
    real_t* d_upper_bound_factors_aux,
    const bool verbose)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path ===
        {
            int num_aux = 0;
            for (const auto& sti : shell_aux_type_infos) num_aux += sti.count;
            // For CPU fallback, fill with 1.0 (no screening)
            // Proper computation would use gansu::cpu::computeAuxiliarySchwarzUpperBounds
            // but the auxiliary Schwarz bounds are only used for screening optimization.
            for (int i = 0; i < num_aux; i++) {
                d_upper_bound_factors_aux[i] = 1.0;
            }
        }
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
    const int threads_per_block = 256; // the number of threads per block
    const int shell_type_count = shell_aux_type_infos.size();

    for (int s0 = 0; s0 < shell_type_count; ++s0) {
        const ShellTypeInfo shell_s0 = shell_aux_type_infos[s0];
        const size_t head = shell_s0.start_index;
        const size_t num_bra = shell_s0.count;
        const size_t num_blocks = (num_bra + threads_per_block - 1) / threads_per_block; // the number of blocks
        sycl::queue& workq = GPUHandle::syclqueue();
        sycl::range<1> blocks(num_blocks);
        sycl::range<1> threads(threads_per_block);

            workq.submit([&](sycl::handler& cgh){
            cgh.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                       [=](sycl::nd_item<1> item_ct1) {
                launch_schwarz_aux_kernel( item_ct1,
                    s0, 
                    d_primitive_shells_aux, d_cgto_aux_normalization_factors,
                    shell_s0, head, num_bra, d_boys_grid, d_upper_bound_factors_aux);
            });
            });
    }
#endif // !GANSU_CPU_ONLY
}



void checkMatrixSum(const real_t* d_matrix, const size_t num_basis)
{
    const size_t n = num_basis * num_basis;
    const size_t bytes = sizeof(real_t) * n;
    sycl::queue& workq = GPUHandle::syclqueue();
    real_t* h_matrix = sycl::malloc_host<real_t>(n, workq);
    workq.memcpy(h_matrix, d_matrix, bytes).wait();

    real_t matrix_sum = 0.0;
    for (int i = 0; i < num_basis * num_basis; ++i) {
        matrix_sum += h_matrix[i];
    }
    printf("sum of matrix: %.12lf\n", matrix_sum);
    sycl::free(h_matrix, workq);
}


/*
__global__ void initializeMinSkippedColumns(
    int* g_min_skipped_column, int num_bra_groups, int num_ket_groups)
{
    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < num_bra_groups) g_min_skipped_column[idx] = num_ket_groups;
}
*/

inline void initializeMinSkippedColumns( sycl::queue& workq,
    int* min_skipped_column, int num_bra_groups, int num_ket_groups)
{
    workq.parallel_for(
        sycl::range<1>(num_bra_groups),
        [=](sycl::id<1> idx) {
            min_skipped_column[idx] = num_ket_groups;
        });
}

/*
__global__ void computeFockMatrix_DFT_kernel(const double* d_core_hamiltonian_matrix, double* d_Fock_matrix, const int num_basis) {
    size_t id = threadIdx.x + blockIdx.x * blockDim.x;
    if (id >= num_basis * num_basis) return;

    d_Fock_matrix[id] = d_core_hamiltonian_matrix[id] + d_Fock_matrix[id];
}
*/

void computeFockMatrix_DFT_kernel( sycl::queue& workq,
                 const double* d_core_hamiltonian_matrix, double* d_Fock_matrix, const int num_basis) 
{
    const size_t N = static_cast<size_t>(num_basis) * num_basis;

    workq.parallel_for(
        sycl::range<1>(N),
        [=](sycl::id<1> idx) {
            size_t id = idx[0];
            d_Fock_matrix[id] = d_core_hamiltonian_matrix[id] + d_Fock_matrix[id];
        });
}

/*
void computeFockMatrix_Direct_RHF(
    const real_t* d_density_matrix,
    const real_t* d_core_hamiltonian_matrix,
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells,
    const sycl::int2* d_primitive_shell_pair_indices,
    const real_t* d_cgto_normalization_factors,
    const real_t* d_boys_grid,
    const real_t* d_schwarz_upper_bound_factors,
    const real_t schwarz_screening_threshold,
    real_t* d_fock_matrix,
    const int num_basis,
    std::vector<int*>& d_global_counters,
    std::vector<int*>& d_min_skipped_columns,
    real_t* d_fock_matrix_replicas,
    const int num_fock_replicas,
    const int verbose)
{
    // compute the electron repulsion integrals
    sycl::queue& main_q = GPUHandle::syclqueue();
    const int num_threads_per_block = 256;
    const int shell_type_count = static_cast<int>(shell_type_infos.size());

    //cudaMemset(d_fock_matrix, 0.0, sizeof(real_t) * num_basis * num_basis);
    {
        const size_t bytes = sizeof(real_t) * static_cast<size_t>(num_basis) * num_basis * num_fock_replicas;
        main_q.memset(d_fock_matrix_replicas, 0, bytes).wait();
    }

    // list shell-quadruples for sorted shell-type (s0, s1, s2, s3)
    std::vector<std::tuple<int, int, int, int>> shell_quadruples;
    for (int a = 0; a < shell_type_count; ++a) {
        for (int b = a; b < shell_type_count; ++b) {
            for (int c = 0; c < shell_type_count; ++c) {
                for (int d = c; d < shell_type_count; ++d) {
                    if (a < c || (a == c && b <= d)) {
                        shell_quadruples.emplace_back(a, b, c, d);
                    }
                }
            }
        }
    }
    // reverse the order of the shell_quadruples to make it sorted by (s0, s1, s2, s3)
    // e.g. (pp|pp), (sp|pp), (sp|sp), (ss|pp), (ss|sp), (ss|ss) for s and p shells
    //std::reverse(shell_quadruples.begin(), shell_quadruples.end());

    // make multi stream
    const int num_kernels = static_cast<int>(shell_quadruples.size());
    // main_q と同じ device/context を使って複数 queue を作る
    std::vector<sycl::queue> queues;
    queues.reserve(num_kernels);
    auto dev = main_q.get_device();
    auto ctx = main_q.get_context();

    for (int i = 0; i < num_kernels; ++i) {
        queues.emplace_back(ctx, dev);
    }

    // for-loop for sorted shell-type (s0, s1, s2, s3)
    int kernel_idx = 0;
    const int task_group_size = 16;
    const int num_cuda_blocks = 256;
    for (const auto& quadruple: shell_quadruples) {
        int s0, s1, s2, s3;
        std::tie(s0, s1, s2, s3) = quadruple;

        const ShellTypeInfo shell_s0 = shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = shell_type_infos[s1];
        const ShellTypeInfo shell_s2 = shell_type_infos[s2];
        const ShellTypeInfo shell_s3 = shell_type_infos[s3];

        const size_t num_bra = (s0==s1) ? shell_s0.count*(shell_s0.count+1)/2 : shell_s0.count*shell_s1.count;
        const size_t num_ket = (s2==s3) ? shell_s2.count*(shell_s2.count+1)/2 : shell_s2.count*shell_s3.count;
        //std::cout << "num_bra: " << num_bra << ", num_ket: " << num_ket << std::endl;
        const size_t num_braket = ((s0==s2) && (s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket; // equal to the number of threads
        const size_t num_blocks = (num_braket + num_threads_per_block - 1) / num_threads_per_block; // the number of blocks
        //std::cout << "num_braket: " << num_braket << std::endl;

        const size_t head_bra = shell_pair_type_infos[get_index_2to1_horizontal(s0, s1, shell_type_count)].start_index;
        const size_t head_ket = shell_pair_type_infos[get_index_2to1_horizontal(s2, s3, shell_type_count)].start_index;
        //std::cout << "head_bra: " << head_bra << ", head_ket: " << head_ket << std::endl;

        auto& workq = queues[kernel_idx];

        if (s0 <= 1 && s1 <= 1 && s2 <= 1 && s3 <= 1) {
            // initialzie global counters and minimum skipped columns for dynamic screening
            const int num_bra_groups =
                static_cast<int>((num_bra + task_group_size - 1) / task_group_size);
            const int num_ket_groups =
                static_cast<int>((num_ket + task_group_size - 1) / task_group_size);
            const int num_init_blocks =
                static_cast<int>((num_bra_groups + num_threads_per_block - 1) / num_threads_per_block);
            //cudaMemset(d_global_counters[kernel_idx], 0, sizeof(int) * num_bra_groups);
            workq.memset(d_global_counters[kernel_idx], 0,
                     sizeof(int) * static_cast<size_t>(num_bra_groups));
            initializeMinSkippedColumns(workq, d_min_skipped_columns[kernel_idx],
                     num_bra_groups, num_ket_groups);

            //gpu::get_eri_kernel_direct(s0, s1, s2, s3)<<<num_blocks, num_threads_per_block, 0, streams[kernel_idx]>>>
            //    (d_fock_matrix_replicas, d_primitive_shells, d_primitive_shell_pair_indices,
            //     d_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
            //     num_braket, schwarz_screening_threshold, d_schwarz_upper_bound_factors,
            //     num_basis, d_boys_grid, d_density_matrix, head_bra, head_ket, num_fock_replicas);

            if (!((s0==0 && s1==0 && s2==0 && s3==0) || (s0==0 && s1==0 && s2==0 && s3==1) || (s0==0 && s1==0 && s2==1 && s3==1) ||
                (s0==0 && s1==1 && s2==0 && s3==1) || (s0==0 && s1==1 && s2==1 && s3==1) || (s0==1 && s1==1 && s2==1 && s3==1))) {
                std::cerr << "Invalid shell type: " << s0 << "," << s1 << "," << s2 << "," << s3 << "\n";
                std::exit(1);
            }

            int* d_global_counter = d_global_counters[kernel_idx];
            int* d_min_skipped_column = d_min_skipped_columns[kernel_idx];

            int s_ket_group_idx = 0;
            bool s_significant_flag = false;

            workq.submit([&](sycl::handler& cgh) {

                sycl::local_accessor<int, 1> s_ket_group_idx(sycl::range<1>(1), cgh);
                sycl::local_accessor<bool, 1> s_significant_flag(sycl::range<1>(1), cgh);

                cgh.parallel_for(sycl::nd_range<1>(num_cuda_blocks * num_threads_per_block, num_threads_per_block),
                [=](sycl::nd_item<1> item) {
                    launch_eri_kernel_dynamic( item,
                    s0, s1, s2, s3,
                    d_fock_matrix_replicas,
                    d_primitive_shells,
                    d_primitive_shell_pair_indices,
                    d_cgto_normalization_factors,
                    shell_s0, shell_s1, shell_s2, shell_s3,
                    schwarz_screening_threshold,
                    d_schwarz_upper_bound_factors,
                    num_basis,
                    d_boys_grid,
                    d_density_matrix,
                    d_global_counter,
                    d_min_skipped_column,
                    head_bra, head_ket,
                    num_bra, num_ket,
                    num_fock_replicas,
                    s_ket_group_idx,
                    s_significant_flag);
                });
            });
        }
        else {
            workq.submit([&](sycl::handler& cgh) {
                cgh.parallel_for( sycl::nd_range<1>(num_blocks * num_threads_per_block, num_threads_per_block),
                [=](sycl::nd_item<1> item) {

      // CUDA: blockIdx.x * blockDim.x + threadIdx.x
      //      int tid = item.get_global_linear_id();

// This is old  ==>                  launch_MD_direct_SCF_1T1SP(
                    RysERI_direct(
                    item,
                    d_fock_matrix_replicas,
                    d_density_matrix,
                    d_primitive_shells,
                    num_fock_replicas,
                    d_cgto_normalization_factors,
                    shell_s0, shell_s1, shell_s2, shell_s3,
                    num_braket,
                    schwarz_screening_threshold,
                    d_schwarz_upper_bound_factors,
                    d_primitive_shell_pair_indices,
                    num_basis,
                    d_boys_grid,
                    head_bra,
                    head_ket);
                });
            });
        }
        kernel_idx++;

        if (verbose) {
            std::cout << "(" << shell_type_to_shell_name(s0) << shell_type_to_shell_name(s1) << "|"
                      << shell_type_to_shell_name(s2) << shell_type_to_shell_name(s3) << "): ";
            std::cout << "|" << shell_type_to_shell_name(s0) << "|=" << shell_s0.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s1) << "|=" << shell_s1.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s2) << "|=" << shell_s2.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s3) << "|=" << shell_s3.count << ", ";
            std::cout << "|bra|= " << num_bra << ", ";
            std::cout << "|ket|= " << num_ket << ", ";
            std::cout << "|braket|= " << num_braket << ", ";
            std::cout << "num_blocks: " << num_blocks << std::endl;
        }

    }

    // syncronize streams
    for (auto& q : queues) {
        q.wait();
    }

    const int num_utm_elements = num_basis * (num_basis + 1) / 2;
    const int num_blocks = (num_utm_elements + num_threads_per_block - 1) / num_threads_per_block;

    main_q.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(num_blocks * num_threads_per_block, num_threads_per_block),
            [=](sycl::nd_item<1> item) {
                composeFockMatrix(
                    item,
                    d_fock_matrix,
                    d_fock_matrix_replicas,
                    d_core_hamiltonian_matrix,
                    num_basis,
                    num_fock_replicas
                );
            }
        );
    });

*//*
    launch_composeFockMatrix_sycl(
        main_q,
        d_fock_matrix,
        d_fock_matrix_replicas,
        d_core_hamiltonian_matrix,
        num_basis,
        num_fock_replicas,
        num_threads_per_block);
*//*
    main_q.wait();
}

*/







void densityMatrixDifferenceShellPairsKernel(sycl::nd_item<1> item,
    real_t *g_density_matrix_diff_shell, const real_t *g_density_matrix_diff,
    const PrimitiveShell *g_primitive_shells,
    const sycl::int2 *g_primitive_shell_pair_indices,
    const int num_primitive_shells, const int num_basis)
{
    const size_t serial = item.get_global_linear_id();

    if (serial >= (num_primitive_shells * (num_primitive_shells + 1) / 2)) {
        return;
    }
    //const int shell_index_a = serial / num_primitive_shells;
    //const int shell_index_b = serial % num_primitive_shells;
    const sycl::int2 shell_pair_index = g_primitive_shell_pair_indices[serial];
    const int shell_index_a = shell_pair_index.x();
    const int shell_index_b = shell_pair_index.y();
    const PrimitiveShell a = g_primitive_shells[shell_index_a];
    const PrimitiveShell b = g_primitive_shells[shell_index_b];

    const int shell_size_a = (a.shell_type == 0) ? 1 : 3;
    const int shell_size_b = (b.shell_type == 0) ? 1 : 3;

    //real_t diff_abs;
    real_t max_value = 0.0;
    for (int i = 0; i < shell_size_a; ++i) {
        for (int j = 0; j < shell_size_b; ++j) {
            const int mu = a.basis_index + i;
            const int nu = b.basis_index + j;
            //diff_abs = fabs(g_density_matrix_diff[num_basis * mu + nu]);
            //if (diff_abs > max_value) {
            //    max_value = diff_abs;
            //}
            //const real_t density_diff = g_density_matrix_diff[(mu < nu) ? (num_basis * mu + nu) : (num_basis * nu + mu)];
            const real_t density_diff = g_density_matrix_diff[num_basis * mu + nu];
            max_value = sycl::fmax(max_value, sycl::fabs(density_diff));
        }
    }
    g_density_matrix_diff_shell[num_primitive_shells * shell_index_a + shell_index_b] = max_value;
    if (shell_index_a != shell_index_b) {
        g_density_matrix_diff_shell[num_primitive_shells * shell_index_b + shell_index_a] = max_value;
    }
}

void makeDensityMatrixDifferenceShellPairs(
    real_t *d_density_matrix_diff_shell, const real_t *d_density_matrix_diff,
    const PrimitiveShell *d_primitive_shells,
    const sycl::int2 *d_primitive_shell_pair_indices,
    const int num_primitive_shells, const int num_basis)
{
    const int threads_per_block = 256;
    const int num_primitive_shell_pairs = num_primitive_shells * (num_primitive_shells + 1) / 2;
    const int num_blocks = (num_primitive_shell_pairs + threads_per_block - 1) / threads_per_block;
    sycl::queue& workq = gpu::GPUHandle::syclqueue();
    workq.parallel_for(
        sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
        [=](sycl::nd_item<1> item) {
            densityMatrixDifferenceShellPairsKernel( item,
                d_density_matrix_diff_shell, d_density_matrix_diff,
                d_primitive_shells, d_primitive_shell_pair_indices,
                num_primitive_shells, num_basis);
        });
    workq.wait_and_throw();
}

template<eri_kernel_kind kind>
sycl::event submit_eri_kernel(sycl::queue& workq,
    const sycl::event& ev_init, int num_cuda_blocks, int num_threads_per_block,
    real_t* d_fock_matrix_replicas,
    const PrimitiveShell* d_primitive_shells, const sycl::int2* d_primitive_shell_pair_indices,
    const real_t* d_cgto_normalization_factors,
    const ShellTypeInfo shell_s0, const ShellTypeInfo shell_s1, const ShellTypeInfo shell_s2,
    const ShellTypeInfo shell_s3,
    const real_t schwarz_screening_threshold,
    const real_t* d_schwarz_upper_bound_factors,
    const int num_basis, const int num_primitive_shells, const real_t* d_boys_grid,
    const real_t* d_density_matrix_diff, const real_t* d_density_matrix_diff_shell,
    int* d_global_counter, int* d_min_skipped_column,
    const size_t head_bra, const size_t head_ket, const size_t num_bra, const size_t num_ket,
    const int num_fock_replicas)
{
    return workq.submit([&](sycl::handler& cgh) {
        cgh.depends_on(ev_init);
        sycl::local_accessor<int, 1> s_ket_group_idx(sycl::range<1>(1), cgh);
        sycl::local_accessor<bool, 1> s_significant_flag(sycl::range<1>(1), cgh);
        sycl::local_accessor<real_t, 1> s_schwarz_upper_bound(sycl::range<1>(1), cgh);

        cgh.parallel_for(sycl::nd_range<1>( num_cuda_blocks * num_threads_per_block, num_threads_per_block),
            [=](sycl::nd_item<1> item) {
                launch_eri_kernel_dynamic<kind>(item,
                    d_fock_matrix_replicas, d_primitive_shells, d_primitive_shell_pair_indices,
                    d_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, shell_s3,
                    schwarz_screening_threshold, d_schwarz_upper_bound_factors,
                    num_basis, num_primitive_shells, d_boys_grid, d_density_matrix_diff,
                    d_density_matrix_diff_shell, d_global_counter, d_min_skipped_column,
                    head_bra, head_ket, num_bra, num_ket, num_fock_replicas, s_ket_group_idx,
                    s_significant_flag, s_schwarz_upper_bound
                );
            });
    });
}

void computeFockMatrix_Direct_RHF(
    const real_t *d_density_matrix, real_t *d_density_matrix_diff,
    real_t *d_density_matrix_diff_shell,
    const real_t *d_core_hamiltonian_matrix,
    const std::vector<ShellTypeInfo> &shell_type_infos,
    const std::vector<ShellPairTypeInfo> &shell_pair_type_infos,
    const PrimitiveShell *d_primitive_shells,
    const sycl::int2 *d_primitive_shell_pair_indices,
    const real_t *d_cgto_normalization_factors, const real_t *d_boys_grid,
    const real_t *d_schwarz_upper_bound_factors,
    const real_t schwarz_screening_threshold, real_t *d_fock_matrix,
    real_t *d_fock_matrix_prev, const int num_basis,
    std::vector<int *> &d_global_counters,
    std::vector<int *> &d_min_skipped_columns, real_t *d_fock_matrix_replicas,
    const int num_fock_replicas, const int verbose, bool &is_first_call) try {
    sycl::queue& main_q = GPUHandle::syclqueue();
    if (is_first_call) {
        main_q.memset(d_fock_matrix_prev, 0, sizeof(real_t) * num_basis * num_basis) .wait();
        main_q.memset(d_density_matrix_diff, 0, sizeof(real_t) * num_basis * num_basis) .wait();
    }
    // D_diff = D_new - D_old
    matrixSubtractionInPlace(main_q, d_density_matrix, d_density_matrix_diff, d_density_matrix_diff, num_basis);
    int num_primitive_shells = 0;
    for (const auto& x : shell_type_infos) {
        num_primitive_shells += x.count;
    }
    makeDensityMatrixDifferenceShellPairs(d_density_matrix_diff_shell, d_density_matrix_diff, d_primitive_shells, d_primitive_shell_pair_indices, num_primitive_shells, num_basis);
    main_q.wait_and_throw();

    // compute the electron repulsion integrals
    const int num_threads_per_block = 256;
    const int shell_type_count = shell_type_infos.size();
    main_q.memset(d_fock_matrix_replicas, 0, sizeof(real_t) * num_basis * num_basis * num_fock_replicas).wait();

    // list shell-quadruples for sorted shell-type (s0, s1, s2, s3)
    std::vector<std::tuple<int, int, int, int>> shell_quadruples;
    for (int a = 0; a < shell_type_count; ++a) {
        for (int b = a; b < shell_type_count; ++b) {
            for (int c = 0; c < shell_type_count; ++c) {
                for (int d = c; d < shell_type_count; ++d) {
                    if (a < c || (a == c && b <= d)) {
                        shell_quadruples.emplace_back(a, b, c, d);
                    }
                }
            }
        }
    }
    // reverse the order of the shell_quadruples to make it sorted by (s0, s1, s2, s3)
    // e.g. (pp|pp), (sp|pp), (sp|sp), (ss|pp), (ss|sp), (ss|ss) for s and p shells
    //std::reverse(shell_quadruples.begin(), shell_quadruples.end());

    // make multi stream
    const int num_kernels = static_cast<int>(shell_quadruples.size());

    std::vector<sycl::event> kernel_events;
    kernel_events.reserve(num_kernels);

    // for-loop for sorted shell-type (s0, s1, s2, s3)
    int kernel_idx = 0;
    const int task_group_size = 16;
//    const int num_cuda_blocks = 256;
    for (const auto& quadruple: shell_quadruples) {
        int s0, s1, s2, s3;
        std::tie(s0, s1, s2, s3) = quadruple;


        const ShellTypeInfo shell_s0 = shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = shell_type_infos[s1];
        const ShellTypeInfo shell_s2 = shell_type_infos[s2];
        const ShellTypeInfo shell_s3 = shell_type_infos[s3];

        const size_t num_bra = (s0==s1) ? shell_s0.count*(shell_s0.count+1)/2 : shell_s0.count*shell_s1.count;
        const size_t num_ket = (s2==s3) ? shell_s2.count*(shell_s2.count+1)/2 : shell_s2.count*shell_s3.count;
        const size_t num_braket = ((s0==s2) && (s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket; // equal to the number of threads
        const size_t num_blocks = (num_braket + num_threads_per_block - 1) / num_threads_per_block; // the number of blocks
        const size_t head_bra = shell_pair_type_infos[get_index_2to1_horizontal(s0, s1, shell_type_count)].start_index;
        const size_t head_ket = shell_pair_type_infos[get_index_2to1_horizontal(s2, s3, shell_type_count)].start_index;

        if (s0 <= 1 && s1 <= 1 && s2 <= 1 && s3 <= 1) {
            // initialzie global counters and minimum skipped columns for dynamic screening
//            const int num_bra_groups = (num_bra + task_group_size - 1) / task_group_size;
            const int num_bra_groups = (num_bra + task_group_size - 1) / task_group_size;
            const int num_cuda_blocks = num_bra_groups;
            const int num_ket_groups = (num_ket + task_group_size - 1) / task_group_size;
            const int num_init_blocks = (num_bra_groups + num_threads_per_block - 1) / num_threads_per_block;
            //cudaMemset(d_global_counters[kernel_idx], 0, sizeof(int) * num_bra_groups);

            sycl::event ev_mem = main_q.memset(d_global_counters[kernel_idx], 0,
                                        sizeof(int) * num_bra_groups);

            sycl::event ev_init = main_q.submit([&](sycl::handler& cgh) {
                auto min_skipped = d_min_skipped_columns[kernel_idx];
                cgh.depends_on(ev_mem);
                cgh.parallel_for(
                    sycl::range<1>(num_bra_groups),
                    [=](sycl::id<1> idx) {
                        min_skipped[idx] = num_ket_groups;
                    });

            });

            auto kind = select_eri_kernel(s0, s1, s2, s3);
            auto d_global_counter = d_global_counters[kernel_idx];
            auto d_min_skipped_column = d_min_skipped_columns[kernel_idx];
            sycl::event ev_kernel;

#define SUBMIT_ERI(KIND)                                      \
    submit_eri_kernel<eri_kernel_kind::KIND>(                  \
        main_q, ev_init,                                      \
        num_cuda_blocks, num_threads_per_block,                \
        d_fock_matrix_replicas,                               \
        d_primitive_shells,                                   \
        d_primitive_shell_pair_indices,                       \
        d_cgto_normalization_factors,                         \
        shell_s0, shell_s1, shell_s2, shell_s3,                \
        schwarz_screening_threshold,                          \
        d_schwarz_upper_bound_factors,                        \
        num_basis, num_primitive_shells,                       \
        d_boys_grid,                                          \
        d_density_matrix_diff,                                \
        d_density_matrix_diff_shell,                          \
        d_global_counter,                                     \
        d_min_skipped_column,                                 \
        head_bra, head_ket,                                   \
        num_bra, num_ket,                                     \
        num_fock_replicas)

            switch (kind){
            case eri_kernel_kind::ssss:
                ev_kernel = SUBMIT_ERI(ssss);
               break;
            case eri_kernel_kind::sssp:
                ev_kernel = SUBMIT_ERI(sssp);
               break;
            case eri_kernel_kind::sspp:
                ev_kernel = SUBMIT_ERI(sspp);
               break;
            case eri_kernel_kind::spsp:
                ev_kernel = SUBMIT_ERI(spsp);
               break;
            case eri_kernel_kind::sppp:
                ev_kernel = SUBMIT_ERI(sppp);
               break;
            case eri_kernel_kind::pppp:
                ev_kernel = SUBMIT_ERI(pppp);
               break;
            }

#undef SUBMIT_ERI
            kernel_events.push_back(ev_kernel);

        }
        else {

        sycl::event ev_kernel =
            main_q.submit([&](sycl::handler& cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(num_blocks * num_threads_per_block,
                                      num_threads_per_block),
                    [=](sycl::nd_item<1> item) {
                    RysERI_direct(
                        item,
                        d_fock_matrix_replicas,
d_density_matrix_diff,
                        d_primitive_shells,
                        num_fock_replicas,
                        d_cgto_normalization_factors,
                        shell_s0, shell_s1, shell_s2, shell_s3,
                        num_braket,
                        schwarz_screening_threshold,
                        d_schwarz_upper_bound_factors,
                        d_primitive_shell_pair_indices,
                        num_basis,
                        d_boys_grid,
                        head_bra,
                        head_ket);
                    });
            });

            kernel_events.push_back(ev_kernel);
        }
        kernel_idx++;

        if (verbose) {
            std::cout << "(" << shell_type_to_shell_name(s0) << shell_type_to_shell_name(s1) << "|" << shell_type_to_shell_name(s2) << shell_type_to_shell_name(s3) << "): ";
            std::cout << "|" << shell_type_to_shell_name(s0) << "|=" << shell_s0.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s1) << "|=" << shell_s1.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s2) << "|=" << shell_s1.count << ", ";
            std::cout << "|" << shell_type_to_shell_name(s3) << "|=" << shell_s1.count << ", ";
            std::cout << "|bra|= " << num_bra << ", " ;
            std::cout << "|ket|= " << num_ket << ", " ;
            std::cout << "|braket|= " << num_braket << ", " ;
            std::cout << "num_blocks: " << num_blocks << std::endl;
        }
    }
    // syncronize streams
    main_q.wait_and_throw();

    // syncronize streams
    for (auto& ev : kernel_events) {
        ev.wait();
    }

    const int num_blocks_fock = ((num_basis * (num_basis + 1) / 2) + num_threads_per_block - 1) / num_threads_per_block;
    //composeFockMatrix<<<num_blocks_fock, num_threads_per_block>>>(d_fock_matrix, d_fock_matrix_replicas, d_core_hamiltonian_matrix, num_basis, num_fock_replicas, is_first_call);
    sycl::event ev_comp =
        main_q.submit([&](sycl::handler& cgh) {
            cgh.depends_on(kernel_events);

            cgh.parallel_for(
               sycl::nd_range<1>(num_blocks_fock * num_threads_per_block,
                                 num_threads_per_block),
                [=](sycl::nd_item<1> item) {
                    composeFockMatrix(item, d_fock_matrix_prev, d_fock_matrix_replicas,
                        d_core_hamiltonian_matrix, num_basis,
                        num_fock_replicas, is_first_call);
                });
        });
    ev_comp.wait();

    main_q.memcpy(d_fock_matrix, d_fock_matrix_prev,
                  sizeof(real_t) * num_basis * num_basis).wait();

    main_q.memcpy(d_density_matrix_diff, d_density_matrix,
                 sizeof(real_t) * num_basis * num_basis).wait();

    if (is_first_call) {
        is_first_call = false;
    }

}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}















void computeMullikenPopulation_RHF(const real_t *d_density_matrix,
                                   const real_t *d_overlap_matrix,
                                   real_t *mulliken_population_basis,
                                   const int num_basis)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path ===
        // population[i] = (D * S)[i, i] = sum_k D[i, k] * S[k, i]
        const int N = num_basis;
        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            double sum = 0.0;
            for (int k = 0; k < N; k++) {
                sum += d_density_matrix[i * N + k] * d_overlap_matrix[k * N + i];
            }
            mulliken_population_basis[i] = sum;
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
 
    // === GPU path ===
//  dpct::device_ext &dev_ct1 = dpct::get_current_device();
//  sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    sycl::queue& workq = GPUHandle::syclqueue();

    real_t* d_mulliken_population = nullptr;
    try {
        d_mulliken_population = tracked_syclMalloc<real_t>(num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for Mulliken population: ") +
            std::string(e.what()));
    }

    // Compute the diagonal elements of the product of the density matrix and the overlap matrix
    const size_t threads_per_block = 256;
    const size_t num_blocks = (num_basis + threads_per_block - 1) / threads_per_block;
    workq.parallel_for(
            sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item_ct1) {
            compute_diagonal_of_product(item_ct1, d_density_matrix, d_overlap_matrix,
                                        d_mulliken_population, num_basis);
        });

    // Copy the result to the host
    workq
        .memcpy(mulliken_population_basis, d_mulliken_population,
                num_basis * sizeof(real_t))
        .wait();

    // Free the memory for the temporary matrix
    tracked_syclFree(d_mulliken_population);
#endif // !GANSU_CPU_ONLY
}

void computeMullikenPopulation_UHF(const real_t *d_density_matrix_a,
                                   const real_t *d_density_matrix_b,
                                   const real_t *overlap_matrix,
                                   real_t *mulliken_population_basis,
                                   const int num_basis)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path ===
        // population[i] = ((D_a + D_b) * S)[i, i]
        const int N = num_basis;
        #pragma omp parallel for
        for (int i = 0; i < N; i++) {
            double sum = 0.0;
            for (int k = 0; k < N; k++) {
                double a_plus_b = d_density_matrix_a[i * N + k] + d_density_matrix_b[i * N + k];
                sum += a_plus_b * overlap_matrix[k * N + i];
            }
            mulliken_population_basis[i] = sum;
        }
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
//  dpct::device_ext &dev_ct1 = dpct::get_current_device();
//  sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    sycl::queue& workq = GPUHandle::syclqueue();

    real_t* d_mulliken_population = nullptr;
    try {
        d_mulliken_population = tracked_syclMalloc<real_t>(num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for Mulliken population: ") +
            std::string(e.what()));
    }

    // Compute the diagonal elements of the product of the density matrix and the overlap matrix
    const size_t threads_per_block = 256;
    const size_t num_blocks = (num_basis + threads_per_block - 1) / threads_per_block;
    workq.parallel_for(
        sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
        [=](sycl::nd_item<1> item_ct1) {
            compute_diagonal_of_product_sum(item_ct1, d_density_matrix_a,
                                            d_density_matrix_b, overlap_matrix,
                                            d_mulliken_population, num_basis);
        });

    // Copy the result to the host
    workq
        .memcpy(mulliken_population_basis, d_mulliken_population,
                num_basis * sizeof(real_t))
        .wait();

    // Free the memory for the temporary matrix
    tracked_syclFree(d_mulliken_population);
#endif // !GANSU_CPU_ONLY
}

void computeDensityOverlapMatrix(const real_t* d_density_matrix,
				const real_t* d_overlap_matrix,
				real_t* result_matrix,
				const int num_basis) try {
//  dpct::device_ext &dev_ct1 = dpct::get_current_device();
//  sycl::queue &q_ct1 = dev_ct1.in_order_queue();
    sycl::queue& workq = GPUHandle::syclqueue();

    real_t* d_result_matrix = nullptr;
    try {
        d_result_matrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for Density-Overlap-Matrix: ") +
            std::string(e.what()));
    }

    // result_matrix = D * S
    matrixMatrixProduct(d_density_matrix, d_overlap_matrix, d_result_matrix, num_basis, false, false);

    // Data transfer to host
    workq
        .memcpy(result_matrix, d_result_matrix,
                num_basis * num_basis * sizeof(real_t))
        .wait();

    // Free the memory for the temporary matrix
    tracked_syclFree(d_result_matrix);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

void computeSqrtOverlapDensitySqrtOverlapMatrix(
        const real_t* d_density_matrix,
        const real_t* d_sqrt_overlap_matrix,
        real_t* result_matrix,
        const int num_basis) try {
    sycl::queue& workq = GPUHandle::syclqueue();

    real_t* d_eigval = nullptr;
    try {
        d_eigval = tracked_syclMalloc<real_t>(num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for eigen values: ") +
            std::string(e.what()));
    }

    real_t* d_eigvec = nullptr;
    try {
        d_eigvec = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for eigen vectors: ") +
            std::string(e.what()));
    }
    gpu::eigenDecomposition(d_sqrt_overlap_matrix, d_eigval, d_eigvec, num_basis);


    // Compute diag(eigval)^(1/2)
    gpu::sqrtElements(d_eigval, num_basis);


    // Make diag(eigval)^(1/2) matrix
    real_t* d_sqrt_eigval_matrix = nullptr;
    try {
        d_sqrt_eigval_matrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for sqrt eigen value matrix: ") +
            std::string(e.what()));
    }
    gpu::makeDiagonalMatrix(d_eigval, d_sqrt_eigval_matrix, num_basis);

    // temp_matrix = U * diag(eigval)^(1/2) * U^T
    real_t* d_temp_matrix = nullptr;
    try {
        d_temp_matrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for temporary matrix: ") +
            std::string(e.what()));
    }
    // temp_matrix = U * diag(eigval)^(1/2)
    gpu::matrixMatrixProduct(d_eigvec, d_sqrt_eigval_matrix, d_temp_matrix, num_basis, false, false);
    // S_sqrt = temp_matrix * U^T
    real_t* d_S_sqrt = nullptr;
    try {
        d_S_sqrt = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for S_sqrt matrix: ") +
            std::string(e.what()));
    }
    gpu::matrixMatrixProduct(d_temp_matrix, d_eigvec, d_S_sqrt, num_basis, false, true);

    // result_matrix = S^(1/2) * D * S^(1/2)
    real_t* d_result_matrix = nullptr;
    try {
        d_result_matrix = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for result matrix: ") +
            std::string(e.what()));
    }
    gpu::matrixMatrixProduct(d_S_sqrt, d_density_matrix, d_temp_matrix, num_basis, false, false);
    gpu::matrixMatrixProduct(d_temp_matrix, d_S_sqrt, d_result_matrix, num_basis, false, false);

    // Data transfer to host
    workq
        .memcpy(result_matrix, d_result_matrix,
                num_basis * num_basis * sizeof(real_t))
        .wait();

    // Free the memory for the temporary matrices
    tracked_syclFree(d_eigval);
    tracked_syclFree(d_eigvec);
    tracked_syclFree(d_sqrt_eigval_matrix);
    tracked_syclFree(d_temp_matrix);
    tracked_syclFree(d_S_sqrt);
    tracked_syclFree(d_result_matrix);

}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}




void constructERIHash(
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells,
    const real_t* d_boys_grid,
    const real_t* d_cgto_normalization_factors,
    const real_t* d_schwarz_upper_bound_factors,
    real_t schwarz_screening_threshold,
    unsigned long long* d_hash_keys,
    real_t* d_hash_values,
    size_t hash_capacity_mask,
    int num_basis,
    bool verbose)
{
    sycl::queue& workq = GPUHandle::syclqueue();
    const int threads_per_block = 256;
    const int shell_type_count  = shell_type_infos.size();

    std::vector<std::tuple<int,int,int,int>> shell_quadruples;
    for (int a = 0; a < shell_type_count; ++a)
        for (int b = a; b < shell_type_count; ++b)
            for (int c = 0; c < shell_type_count; ++c)
                for (int d = c; d < shell_type_count; ++d)
                    if (a < c || (a == c && b <= d))
                        shell_quadruples.emplace_back(a,b,c,d);

    std::vector<sycl::event> events;
    events.reserve(shell_quadruples.size());

    for (auto&& quad : shell_quadruples) {
        int s0, s1, s2, s3;
        std::tie(s0,s1,s2,s3) = quad;

        ShellTypeInfo shell_s0 = shell_type_infos[s0];
        ShellTypeInfo shell_s1 = shell_type_infos[s1];
        ShellTypeInfo shell_s2 = shell_type_infos[s2];
        ShellTypeInfo shell_s3 = shell_type_infos[s3];

        size_t num_bra = (s0==s1) ? shell_s0.count * (shell_s0.count + 1) / 2 : shell_s0.count * shell_s1.count;
        size_t num_ket = (s2==s3) ? shell_s2.count * (shell_s2.count + 1) / 2 : shell_s2.count * shell_s3.count;
        size_t num_braket = ((s0==s2) && (s1==s3)) ? num_bra * (num_bra + 1) / 2 : num_bra * num_ket;

        size_t num_blocks = (num_braket + threads_per_block - 1) / threads_per_block;
        size_t global     = num_blocks * threads_per_block;
        size_t local      = threads_per_block;

        size_t head_bra = shell_pair_type_infos[get_index_2to1_horizontal(s0, s1, shell_type_count)].start_index;
        size_t head_ket = shell_pair_type_infos[get_index_2to1_horizontal(s2, s3, shell_type_count)].start_index;

        int a = s0, b = s1, c = s2, d = s3;
        if (a > b) std::swap(a,b);
        if (c > d) std::swap(c,d);
        if (a > c || (a == c && b > d)) {
            std::swap(a,c);
            std::swap(b,d);
        }


        if (a==0 && b==0 && c==0 && d==0) {
            events.push_back(
                workq.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(global, local),
                        [=](sycl::nd_item<1> item) {
                            ssss2e_hash(
                                item,
                                d_hash_keys,
                                d_hash_values,
                                hash_capacity_mask,                 // unused
                                d_primitive_shells,
                                d_cgto_normalization_factors,
                                shell_s0, shell_s1, shell_s2, shell_s3,
                                num_braket,
                                schwarz_screening_threshold,
                                d_schwarz_upper_bound_factors,
                                num_basis,
                                d_boys_grid,
                                head_bra,
                                head_ket,
                                hash_capacity_mask);                // capacity_mask
                        });
                }));
        }
        else if (a==0 && b==0 && c==0 && d==1) {
            events.push_back(
                workq.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(global, local),
                        [=](sycl::nd_item<1> item) {
                            sssp2e_hash(
                                item,
                                d_hash_keys,
                                d_hash_values,
                                hash_capacity_mask,
                                d_primitive_shells,
                                d_cgto_normalization_factors,
                                shell_s0, shell_s1, shell_s2, shell_s3,
                                num_braket,
                                schwarz_screening_threshold,
                                d_schwarz_upper_bound_factors,
                                num_basis,
                                d_boys_grid,
                                head_bra,
                                head_ket,
                                hash_capacity_mask);
                        });
                }));
        }
        else if (a==0 && b==0 && c==1 && d==1) {
            events.push_back(
                workq.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(global, local),
                        [=](sycl::nd_item<1> item) {
                            sspp2e_hash(
                                item,
                                d_hash_keys,
                                d_hash_values,
                                hash_capacity_mask,
                                d_primitive_shells,
                                d_cgto_normalization_factors,
                                shell_s0, shell_s1, shell_s2, shell_s3,
                                num_braket,
                                schwarz_screening_threshold,
                                d_schwarz_upper_bound_factors,
                                num_basis,
                                d_boys_grid,
                                head_bra,
                                head_ket,
                                hash_capacity_mask);
                        });
                }));
        }
        else if (a==0 && b==1 && c==0 && d==1) {
            events.push_back(
                workq.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(global, local),
                        [=](sycl::nd_item<1> item) {
                            spsp2e_hash(
                                item,
                                d_hash_keys,
                                d_hash_values,
                                hash_capacity_mask,
                                d_primitive_shells,
                                d_cgto_normalization_factors,
                                shell_s0, shell_s1, shell_s2, shell_s3,
                                num_braket,
                                schwarz_screening_threshold,
                                d_schwarz_upper_bound_factors,
                                num_basis,
                                d_boys_grid,
                                head_bra,
                                head_ket,
                                hash_capacity_mask);
                        });
                }));
        }
        else if (a==0 && b==1 && c==1 && d==1) {
            events.push_back(
                workq.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(global, local),
                        [=](sycl::nd_item<1> item) {
                            sppp2e_hash(
                                item,
                                d_hash_keys,
                                d_hash_values,
                                hash_capacity_mask,
                                d_primitive_shells,
                                d_cgto_normalization_factors,
                                shell_s0, shell_s1, shell_s2, shell_s3,
                                num_braket,
                                schwarz_screening_threshold,
                                d_schwarz_upper_bound_factors,
                                num_basis,
                                d_boys_grid,
                                head_bra,
                                head_ket,
                                hash_capacity_mask);
                        });
                }));
        }
        else if (a==1 && b==1 && c==1 && d==1) {
            events.push_back(
                workq.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(global, local),
                        [=](sycl::nd_item<1> item) {
                            pppp2e_hash(
                                item,
                                d_hash_keys,
                                d_hash_values,
                                hash_capacity_mask,
                                d_primitive_shells,
                                d_cgto_normalization_factors,
                                shell_s0, shell_s1, shell_s2, shell_s3,
                                num_braket,
                                schwarz_screening_threshold,
                                d_schwarz_upper_bound_factors,
                                num_basis,
                                d_boys_grid,
                                head_bra,
                                head_ket,
                                hash_capacity_mask);
                        });
                }));
        }
        else {
            events.push_back(
                workq.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(global, local),
                        [=](sycl::nd_item<1> item) {
                            RysERI_Hash(
                                item,
                                d_hash_keys,
                                d_hash_values,
                                hash_capacity_mask,
                                d_primitive_shells,
                                d_cgto_normalization_factors,
                                shell_s0, shell_s1, shell_s2, shell_s3,
                                num_braket,
                                schwarz_screening_threshold,
                                d_schwarz_upper_bound_factors,
                                num_basis,
                                d_boys_grid,
                                head_bra,
                                head_ket,
                                hash_capacity_mask);
                        });
                }));
        }
    }

    sycl::event::wait(events);
}


// constructERICOO is deprecated — use constructERIHash instead


void computeFockMatrix_Hash_RHF(
    const real_t* d_density_matrix,
    const real_t* d_core_hamiltonian_matrix,
    const unsigned long long* d_coo_keys,
    const real_t* d_coo_values,
    size_t num_entries,
    real_t* d_fock_matrix,
    const int num_basis,
    const int verbose)
{
    sycl::queue& workq = GPUHandle::syclqueue();
    const int matrix_size = num_basis * num_basis;
    const int threads_per_block = 256;
    const int num_fock_replicas = 8;

    // Allocate and zero Fock replicas
    real_t* d_fock_replicas = gansu::tracked_syclMalloc<real_t>(matrix_size * num_fock_replicas, workq);
    workq.memset(d_fock_replicas, 0, matrix_size * num_fock_replicas * sizeof(real_t));

    // Push ERI contributions into replicas
    const int num_blocks = (num_entries + threads_per_block - 1) / threads_per_block;
    workq.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item) {
                computeFockMatrix_COO_Push_RHF_kernel(item,
                d_density_matrix, d_coo_keys, d_coo_values,
                num_entries, d_fock_replicas, num_basis,
                num_fock_replicas);
            });
    });

    // Sum replicas + add core Hamiltonian into final Fock matrix
    workq.memset(d_fock_matrix, 0, matrix_size * sizeof(real_t));
    const int num_utm = num_basis * (num_basis + 1) / 2;
    const int num_blocks_compose = (num_utm + threads_per_block - 1) / threads_per_block;
    workq.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(num_blocks_compose * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item) {
                composeFockMatrix(item, 
                d_fock_matrix, d_fock_replicas, d_core_hamiltonian_matrix,
                num_basis, num_fock_replicas, true);
            });
    });

    gansu::tracked_syclFree(d_fock_replicas);
}

void computeFockMatrix_Hash_FullScan_RHF(
    const real_t* d_density_matrix,
    const real_t* d_core_hamiltonian_matrix,
    const unsigned long long* d_hash_keys,
    const real_t* d_hash_values,
    size_t hash_capacity,
    real_t* d_fock_matrix,
    const int num_basis,
    const int verbose)
{
    sycl::queue& workq = GPUHandle::syclqueue();
    const int matrix_size = num_basis * num_basis;
    const int threads_per_block = 256;
    const int num_fock_replicas = 8;

    real_t* d_fock_replicas = gansu::tracked_syclMalloc<real_t>(matrix_size * num_fock_replicas, workq);
    workq.memset(d_fock_replicas, 0, matrix_size * num_fock_replicas * sizeof(real_t));

    const size_t num_blocks = (hash_capacity + threads_per_block - 1) / threads_per_block;
    workq.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item) {
                computeFockMatrix_Hash_Push_RHF_kernel(item,
                d_density_matrix, d_hash_keys, d_hash_values, hash_capacity,
                d_fock_replicas, num_basis, num_fock_replicas);
            });
    });

    workq.memset(d_fock_matrix, 0, matrix_size * sizeof(real_t));
    const int num_utm = num_basis * (num_basis + 1) / 2;
    const int num_blocks_compose = (num_utm + threads_per_block - 1) / threads_per_block;
    workq.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(num_blocks_compose * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item) {
                composeFockMatrix(item,
                d_fock_matrix, d_fock_replicas, d_core_hamiltonian_matrix,
                num_basis, num_fock_replicas, true);
            });
    });

    gansu::tracked_syclFree(d_fock_replicas);
}






// before = |after - before|
inline void calcDiffMatrix(sycl::nd_item<1> item, const real_t* d_matrix_after, real_t* d_matrix_before, int size) {
    const size_t id = item.get_global_linear_id();
    if (id >= size * size) return;

    d_matrix_before[id] = d_matrix_after[id] - d_matrix_before[id];
}

inline void makeIdentityMatrix(sycl::nd_item<1> item_ct1, real_t* d_I, int size) {
    const size_t id = item_ct1.get_global_linear_id();
    if (id >= size * size) return;

    int row = id % size;
    int col = id / size;
    d_I[id] = (row == col) ? 1.0 : 0.0;
}

void computeInverseByDtrsm(real_t* two_center_eris, real_t* two_center_eris_inverse, int num_auxiliary_basis){
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU path ===
        // two_center_eris holds the Cholesky factor L (row-major, lower triangular).
        // We want two_center_eris_inverse = L^{-1} (row-major).
        // Derivation: the GPU does cublasDtrsm in col-major with UPPER fill, which
        // treats two_center_eris (row-major lower) as col-major upper (= L^T in math).
        // The result X_cm = (L^T)^{-1} = (L^{-1})^T, so X_rm[i,j] = X_cm[j,i] = L^{-1}[i,j].
        using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<RowMajorMatrixXd> L(two_center_eris, num_auxiliary_basis, num_auxiliary_basis);
        Eigen::Map<RowMajorMatrixXd> Linv(two_center_eris_inverse, num_auxiliary_basis, num_auxiliary_basis);
        Eigen::MatrixXd I = Eigen::MatrixXd::Identity(num_auxiliary_basis, num_auxiliary_basis);
        Linv = L.triangularView<Eigen::Lower>().solve(I);
        return;
#ifndef GANSU_CPU_ONLY
    }

    // === GPU path ===
//    cublasHandle_t cublasHandle = GPUHandle::cublas();
    sycl::queue& q_ct1 = gpu::GPUHandle::syclqueue();
    size_t max_wg = q_ct1.get_device().get_info<sycl::info::device::max_work_group_size>();
    size_t num_threads  = std::min<size_t>(1024, max_wg);
//    const int num_threads = 1024;
    size_t num_blocks = (num_auxiliary_basis * num_auxiliary_basis + num_threads - 1) / num_threads;

//    size_t threads_per_block = 256;
//    size_t num_blocks = (size * size + threads_per_block - 1) / threads_per_block;

    q_ct1.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(num_blocks * num_threads, num_threads),
            [=](sycl::nd_item<1> item_ct1) {
                makeIdentityMatrix(item_ct1, two_center_eris_inverse, num_auxiliary_basis);
            }
        );
    });
    q_ct1.wait();

    const real_t alpha = 1.0;
    oneapi::mkl::blas::column_major::trsm(
        q_ct1,
        oneapi::mkl::side::left,
        oneapi::mkl::uplo::upper,
        oneapi::mkl::transpose::nontrans,
        oneapi::mkl::diag::nonunit,
        num_auxiliary_basis,
        num_auxiliary_basis,
        alpha,
        two_center_eris,
        num_auxiliary_basis,
        two_center_eris_inverse,
        num_auxiliary_basis
    );
    q_ct1.wait();
/*
    cublasDtrsm(
        cublasHandle,
        CUBLAS_SIDE_LEFT,        
        CUBLAS_FILL_MODE_UPPER, 
        CUBLAS_OP_N,            
        CUBLAS_DIAG_NON_UNIT,   
        num_auxiliary_basis,                   
        num_auxiliary_basis,                   
        &alpha,
        two_center_eris, num_auxiliary_basis,                  
        two_center_eris_inverse, num_auxiliary_basis                  
    );
*/
#endif // !GANSU_CPU_ONLY
}



template<int S0, int S1, int S2>
void submit_c_kernel(
    sycl::queue& workq, int num_blocks, int threads_per_block,
    real_t* d_c, const real_t* d_density_matrix, const PrimitiveShell* d_shell,
    const PrimitiveShell* d_shell_aux, const real_t* d_cgto_normalization_factors,
    const real_t* d_auxiliary_cgto_normalization_factors,
    ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, ShellTypeInfo shell_s2,
    int64_t num_tasks, int num_basis,
    const size_t2* d_primitive_shell_pair_indices,
    const double* d_schwarz_upper_bound_factors,
    const double* d_auxiliary_schwarz_upper_bound_factors,
    double schwarz_screening_threshold,
    int num_auxiliary_basis,
    const double* d_boys_grid)
{
    workq.submit([&](sycl::handler& cgh) {

        cgh.parallel_for(
            sycl::nd_range<1>(
                num_blocks * threads_per_block,
                threads_per_block
            ),
            [=](sycl::nd_item<1> item) {

                launch_c_kernel<S0, S1, S2>(item,
                    d_c, d_density_matrix, d_shell, d_shell_aux, d_cgto_normalization_factors,
                    d_auxiliary_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, num_tasks,
                    num_basis, d_primitive_shell_pair_indices, d_schwarz_upper_bound_factors,
                    d_auxiliary_schwarz_upper_bound_factors, schwarz_screening_threshold, num_auxiliary_basis,
                    d_boys_grid
                );
            }
        );
    });
}

#define SUBMIT_C_KERNEL(A, B, C) \
    submit_c_kernel<A, B, C>( \
        streams[stream_id++], \
        num_blocks, threads_per_block, \
        d_c, d_density_matrix, \
        d_primitive_shells, \
        d_auxiliary_primitive_shells, \
        d_cgto_normalization_factors, \
        d_auxiliary_cgto_normalization_factors, \
        shell_s0, shell_s1, shell_s2, \
        num_tasks, num_basis, \
        &d_primitive_shell_pair_indices[start_index], \
        &d_schwarz_upper_bound_factors[start_index], \
        d_auxiliary_schwarz_upper_bound_factors, \
        schwarz_screening_threshold, \
        num_auxiliary_basis, d_boys_grid)


void compute_RI_Direct_c_array(
    const std::vector<ShellTypeInfo>& shell_type_infos, 
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, 
    const PrimitiveShell* d_primitive_shells, 
    const real_t* d_cgto_normalization_factors, 
    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos, 
    const PrimitiveShell* d_auxiliary_primitive_shells, 
    const real_t* d_auxiliary_cgto_normalization_factors, 
    real_t* d_c, 
    const real_t* d_density_matrix,
    const size_t2* d_primitive_shell_pair_indices,
    const int num_basis,
    const int num_auxiliary_basis,
    const real_t* d_boys_grid,
    const double schwarz_screening_threshold, 
    const real_t* d_schwarz_upper_bound_factors,
    const real_t* d_auxiliary_schwarz_upper_bound_factors,
    const bool verbose)
{
const int threads_per_block = 128;
    const int shell_type_count = shell_type_infos.size();
    const int auxiliary_shell_type_count = auxiliary_shell_type_infos.size();


    // Call the kernel functions from (ss|s),... (e.g. (ss|s), (ss|p), (sp|s), (sp|p), (pp|s), (pp|p) for s and p shells)

    // list shell-triples for sorted shell-type (s0, s1, s2)
    std::vector<std::tuple<int, int, int>> shell_triples;
    for (int a = 0; a < shell_type_count; ++a) {
        for (int b = a; b < shell_type_count; ++b) {
            for (int c = 0; c < auxiliary_shell_type_count; ++c) {
                shell_triples.emplace_back(a, b, c);
            }
        }
    }
    // sort by sum (a + b + c) in descending order
    std::sort(shell_triples.begin(), shell_triples.end(),
        [](const auto& lhs, const auto& rhs) {
            int sum_lhs = std::get<0>(lhs) + std::get<1>(lhs) + std::get<2>(lhs);
            int sum_rhs = std::get<0>(rhs) + std::get<1>(rhs) + std::get<2>(rhs);
            return sum_lhs > sum_rhs;  // 降順
        });


    // make multi stream
    const int num_kernels = shell_triples.size();
    std::vector<sycl::queue> streams;
    streams.reserve(num_kernels);
    for (int i = 0; i < num_kernels; i++) {
        streams.emplace_back(GPUHandle::syclqueue());
    }


    // for-loop for sorted shell-type (s0, s1, s2, s3)
    int stream_id = 0;
    for(const auto& triple: shell_triples) {
        int s0, s1, s2;
        std::tie(s0, s1, s2) = triple;

        const ShellTypeInfo shell_s0 = shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = shell_type_infos[s1];
        const ShellTypeInfo shell_s2 = auxiliary_shell_type_infos[s2];

        const int num_tasks = ( (s0==s1) ? (shell_s0.count*(shell_s0.count+1)/2) : (shell_s0.count*shell_s1.count) ) * shell_s2.count; // the number of pairs of primitive shells = the number of threads
        const int num_blocks = (num_tasks + threads_per_block - 1) / threads_per_block; // the number of blocks

        const int pair_index = calcIdx_triangular_(s0, s1, shell_type_count);
        const size_t start_index = shell_pair_type_infos[pair_index].start_index;
/*
        streams[stream_id++].submit([&](sycl::handler& cgh){
        cgh.parallel_for(sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item_ct1) {
            launch_c_kernel( item_ct1, s0, s1, s2, d_c, d_density_matrix, d_primitive_shells, d_auxiliary_primitive_shells,
            d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors,shell_s0, shell_s1, shell_s2,num_tasks, num_basis,
            &d_primitive_shell_pair_indices[start_index],
            &d_schwarz_upper_bound_factors[start_index],
            d_auxiliary_schwarz_upper_bound_factors,schwarz_screening_threshold,num_auxiliary_basis,d_boys_grid);
        });
        });
*/
        if(s0==0 && s1==0 && s2==0) SUBMIT_C_KERNEL(0, 0, 0);
        else if(s0==0 && s1==0 && s2==1) SUBMIT_C_KERNEL(0, 0, 1);
        else if(s0==0 && s1==0 && s2==2) SUBMIT_C_KERNEL(0, 0, 2);
        else if(s0==0 && s1==0 && s2==3) SUBMIT_C_KERNEL(0, 0, 3);
        else if(s0==0 && s1==1 && s2==0) SUBMIT_C_KERNEL(0, 1, 0);
        else if(s0==0 && s1==1 && s2==1) SUBMIT_C_KERNEL(0, 1, 1);
        else if(s0==0 && s1==1 && s2==2) SUBMIT_C_KERNEL(0, 1, 2);
        else if(s0==0 && s1==1 && s2==3) SUBMIT_C_KERNEL(0, 1, 3);
        else if(s0==1 && s1==1 && s2==0) SUBMIT_C_KERNEL(1, 1, 0);
        else if(s0==1 && s1==1 && s2==1) SUBMIT_C_KERNEL(1, 1, 1);
        else if(s0==1 && s1==1 && s2==2) SUBMIT_C_KERNEL(1, 1, 2);
        else if(s0==1 && s1==1 && s2==3) SUBMIT_C_KERNEL(1, 1, 3);
        #if defined(COMPUTE_D_BASIS)
        else if(s0==0 && s1==2 && s2==0) SUBMIT_C_KERNEL(0, 2, 0);
        else if(s0==0 && s1==2 && s2==1) SUBMIT_C_KERNEL(0, 2, 1);
        else if(s0==0 && s1==2 && s2==2) SUBMIT_C_KERNEL(0, 2, 2);
        else if(s0==0 && s1==2 && s2==3) SUBMIT_C_KERNEL(0, 2, 0);
        else if(s0==1 && s1==2 && s2==0) SUBMIT_C_KERNEL(1, 2, 1);
        else if(s0==1 && s1==2 && s2==1) SUBMIT_C_KERNEL(1, 2, 2);
        else if(s0==1 && s1==2 && s2==2) SUBMIT_C_KERNEL(1, 2, 0);
        else if(s0==1 && s1==2 && s2==3) SUBMIT_C_KERNEL(1, 2, 1);
        else if(s0==2 && s1==2 && s2==0) SUBMIT_C_KERNEL(2, 2, 2);
        else if(s0==2 && s1==2 && s2==1) SUBMIT_C_KERNEL(2, 2, 0);
        else if(s0==2 && s1==2 && s2==2) SUBMIT_C_KERNEL(2, 2, 1);
        else if(s0==2 && s1==2 && s2==3) SUBMIT_C_KERNEL(2, 2, 2);
        #endif
        else SUBMIT_C_KERNEL(3, 3, 3);

/*
        direct_ri_c_J_kernel_t c_kernel;

        if(s0==0 && s1==0 && s2==0) c_kernel = compute_RI_Direct_c_kernel_sss;
        else if(s0==0 && s1==0 && s2==1) c_kernel = compute_RI_Direct_c_kernel_ssp;
        else if(s0==0 && s1==0 && s2==2) c_kernel = compute_RI_Direct_c_kernel_ssd;
        else if(s0==0 && s1==0 && s2==3) c_kernel = compute_RI_Direct_c_kernel_ssf;
        else if(s0==0 && s1==1 && s2==0) c_kernel = compute_RI_Direct_c_kernel_sps;
        else if(s0==0 && s1==1 && s2==1) c_kernel = compute_RI_Direct_c_kernel_spp;
        else if(s0==0 && s1==1 && s2==2) c_kernel = compute_RI_Direct_c_kernel_spd;
        else if(s0==0 && s1==1 && s2==3) c_kernel = compute_RI_Direct_c_kernel_spf;
        else if(s0==1 && s1==1 && s2==0) c_kernel = compute_RI_Direct_c_kernel_pps;
        else if(s0==1 && s1==1 && s2==1) c_kernel = compute_RI_Direct_c_kernel_ppp;
        else if(s0==1 && s1==1 && s2==2) c_kernel = compute_RI_Direct_c_kernel_ppd;
        else if(s0==1 && s1==1 && s2==3) c_kernel = compute_RI_Direct_c_kernel_ppf;
        #if defined(COMPUTE_D_BASIS)
        else if(s0==0 && s1==2 && s2==0) c_kernel = compute_RI_Direct_c_kernel_sds;
        else if(s0==0 && s1==2 && s2==1) c_kernel = compute_RI_Direct_c_kernel_sdp;
        else if(s0==0 && s1==2 && s2==2) c_kernel = compute_RI_Direct_c_kernel_sdd;
        else if(s0==0 && s1==2 && s2==3) c_kernel = compute_RI_Direct_c_kernel_sdf;
        else if(s0==1 && s1==2 && s2==0) c_kernel = compute_RI_Direct_c_kernel_pds;
        else if(s0==1 && s1==2 && s2==1) c_kernel = compute_RI_Direct_c_kernel_pdp;
        else if(s0==1 && s1==2 && s2==2) c_kernel = compute_RI_Direct_c_kernel_pdd;
        else if(s0==1 && s1==2 && s2==3) c_kernel = compute_RI_Direct_c_kernel_pdf;
        else if(s0==2 && s1==2 && s2==0) c_kernel = compute_RI_Direct_c_kernel_dds;
        else if(s0==2 && s1==2 && s2==1) c_kernel = compute_RI_Direct_c_kernel_ddp;
        else if(s0==2 && s1==2 && s2==2) c_kernel = compute_RI_Direct_c_kernel_ddd;
        else if(s0==2 && s1==2 && s2==3) c_kernel = compute_RI_Direct_c_kernel_ddf;
        #endif
        else c_kernel = compute_RI_Direct_c_kernel;

        // c_kernel = compute_RI_Direct_c_kernel;


        c_kernel<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(d_c, d_density_matrix, d_primitive_shells, d_auxiliary_primitive_shells, 
                                                                                d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors, 
                                                                                shell_s0, shell_s1, shell_s2, 
                                                                                num_tasks, num_basis, 
                                                                                &d_primitive_shell_pair_indices[shell_pair_type_infos[calcIdx_triangular_(s0, s1, shell_type_count)].start_index],
                                                                                &d_schwarz_upper_bound_factors[shell_pair_type_infos[calcIdx_triangular_(s0, s1, shell_type_count)].start_index],
                                                                                d_auxiliary_schwarz_upper_bound_factors,
                                                                                schwarz_screening_threshold,
                                                                                num_auxiliary_basis,
                                                                                d_boys_grid);
*/
    }
    // syncronize streams
    for (int i = 0; i <num_kernels ; i++) {
        streams[i].wait_and_throw();
    }
/*
    // syncronize streams
    cudaDeviceSynchronize();

    // destory streams
    for (int i = 0; i < num_kernels; i++) {
        cudaStreamDestroy(streams[i]);
    }
*/
}


template<int S0, int S1, int S2>
void submit_J_kernel(
    sycl::queue& workq, int num_blocks, int threads_per_block,
    real_t* d_J, const real_t* d_t, const PrimitiveShell* d_pshell,
    const PrimitiveShell* d_pshell_aux, const real_t* d_cgto_normalization_factors,
    const real_t* d_auxiliary_cgto_normalization_factors,
    ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, ShellTypeInfo shell_s2,
    int64_t num_tasks, int num_basis,
    const size_t2* d_primitive_shell_pair_indices,
    const double* d_upper_bound_factors,
    const double* d_auxiliary_upper_bound_factors,
    const double schwarz_screening_threshold,
    int num_auxiliary_basis, const double* d_boys_grid)    
{
        workq.submit([&](sycl::handler& cgh){
        cgh.parallel_for(sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item) {
            launch_J_kernel<S0,S1,S2>(item,
                d_J, d_t, d_pshell, d_pshell_aux,
                d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors,
                shell_s0, shell_s1, shell_s2, num_tasks, num_basis,
                d_primitive_shell_pair_indices,
                d_upper_bound_factors,
                d_auxiliary_upper_bound_factors, schwarz_screening_threshold, num_auxiliary_basis,
                d_boys_grid);
        });
        });
}

#define SUBMIT_J_KERNEL(A, B, C) \
    submit_J_kernel<A, B, C>( \
        streams[stream_id++], \
        num_blocks, threads_per_block, \
        d_J, d_t, \
        d_primitive_shells, \
        d_auxiliary_primitive_shells, \
        d_cgto_normalization_factors, \
        d_auxiliary_cgto_normalization_factors, \
        shell_s0, shell_s1, shell_s2, \
        num_tasks, num_basis, \
        &d_primitive_shell_pair_indices[start_index], \
        &d_schwarz_upper_bound_factors[start_index], \
        d_auxiliary_schwarz_upper_bound_factors, \
        schwarz_screening_threshold, \
        num_auxiliary_basis, d_boys_grid)



void compute_RI_Direct_J_matrix(
    const std::vector<ShellTypeInfo>& shell_type_infos, 
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, 
    const PrimitiveShell* d_primitive_shells, 
    const real_t* d_cgto_normalization_factors, 
    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos, 
    const PrimitiveShell* d_auxiliary_primitive_shells, 
    const real_t* d_auxiliary_cgto_normalization_factors, 
    real_t* d_J, 
    const real_t* d_t,
    const size_t2* d_primitive_shell_pair_indices,
    const int num_basis,
    const int num_auxiliary_basis,
    const real_t* d_boys_grid,
    const double schwarz_screening_threshold, 
    const real_t* d_schwarz_upper_bound_factors,
    const real_t* d_auxiliary_schwarz_upper_bound_factors,
    const bool verbose)
{
const int threads_per_block = 128;
    const int shell_type_count = shell_type_infos.size();
    const int auxiliary_shell_type_count = auxiliary_shell_type_infos.size();


    // Call the kernel functions from (ss|s),... (e.g. (ss|s), (ss|p), (sp|s), (sp|p), (pp|s), (pp|p) for s and p shells)

    // list shell-triples for sorted shell-type (s0, s1, s2)
    std::vector<std::tuple<int, int, int>> shell_triples;
    for (int a = 0; a < shell_type_count; ++a) {
        for (int b = a; b < shell_type_count; ++b) {
            for (int c = 0; c < auxiliary_shell_type_count; ++c) {
                shell_triples.emplace_back(a, b, c);
            }
        }
    }
    // sort by sum (a + b + c) in descending order
    std::sort(shell_triples.begin(), shell_triples.end(),
        [](const auto& lhs, const auto& rhs) {
            int sum_lhs = std::get<0>(lhs) + std::get<1>(lhs) + std::get<2>(lhs);
            int sum_rhs = std::get<0>(rhs) + std::get<1>(rhs) + std::get<2>(rhs);
            return sum_lhs > sum_rhs;  // 降順
        });


    // make multi stream
    const int num_kernels = shell_triples.size();
//    std::vector<cudaStream_t> streams(num_kernels);
    std::vector<sycl::queue> streams;
    streams.reserve(num_kernels);
    for (int i = 0; i < num_kernels; i++) {
        streams.emplace_back(GPUHandle::syclqueue());
    }

    // for-loop for sorted shell-type (s0, s1, s2, s3)
    int stream_id = 0;
    for(const auto& triple: shell_triples) {
        int s0, s1, s2;
        std::tie(s0, s1, s2) = triple;

        const ShellTypeInfo shell_s0 = shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = shell_type_infos[s1];
        const ShellTypeInfo shell_s2 = auxiliary_shell_type_infos[s2];

        const int num_tasks = ( (s0==s1) ? (shell_s0.count*(shell_s0.count+1)/2) : (shell_s0.count*shell_s1.count) ) * shell_s2.count; // the number of pairs of primitive shells = the number of threads
        const int num_blocks = (num_tasks + threads_per_block - 1) / threads_per_block; // the number of blocks

        const int pair_index = calcIdx_triangular_(s0, s1, shell_type_count);
        const size_t start_index = shell_pair_type_infos[pair_index].start_index;
/*
        streams[stream_id++].submit([&](sycl::handler& cgh){
        cgh.parallel_for(sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item_ct1) {
            launch_J_kernel( item_ct1, s0, s1, s2, d_J, d_t, d_primitive_shells, d_auxiliary_primitive_shells,
            d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, num_tasks, num_basis,
            &d_primitive_shell_pair_indices[start_index],
            &d_schwarz_upper_bound_factors[start_index],
            d_auxiliary_schwarz_upper_bound_factors, schwarz_screening_threshold, num_auxiliary_basis, d_boys_grid);
        });
        });
*/

        if(s0==0 && s1==0 && s2==0) SUBMIT_J_KERNEL(0, 0, 0);
        else if(s0==0 && s1==0 && s2==1) SUBMIT_J_KERNEL(0, 0, 1);
        else if(s0==0 && s1==0 && s2==2) SUBMIT_J_KERNEL(0, 0, 2);
        else if(s0==0 && s1==0 && s2==3) SUBMIT_J_KERNEL(0, 0, 3);
        else if(s0==0 && s1==1 && s2==0) SUBMIT_J_KERNEL(0, 1, 0);
        else if(s0==0 && s1==1 && s2==1) SUBMIT_J_KERNEL(0, 1, 1);
        else if(s0==0 && s1==1 && s2==2) SUBMIT_J_KERNEL(0, 1, 2);
        else if(s0==0 && s1==1 && s2==3) SUBMIT_J_KERNEL(0, 1, 3);
        else if(s0==1 && s1==1 && s2==0) SUBMIT_J_KERNEL(1, 1, 0);
        else if(s0==1 && s1==1 && s2==1) SUBMIT_J_KERNEL(1, 1, 1);
        else if(s0==1 && s1==1 && s2==2) SUBMIT_J_KERNEL(1, 1, 2);
        else if(s0==1 && s1==1 && s2==3) SUBMIT_J_KERNEL(1, 1, 3);
        #if defined(COMPUTE_D_BASIS)
        else if(s0==0 && s1==2 && s2==0) SUBMIT_J_KERNEL(0, 2, 0);
        else if(s0==0 && s1==2 && s2==1) SUBMIT_J_KERNEL(0, 2, 1);
        else if(s0==0 && s1==2 && s2==2) SUBMIT_J_KERNEL(0, 2, 2);
        else if(s0==0 && s1==2 && s2==3) SUBMIT_J_KERNEL(0, 2, 0);
        else if(s0==1 && s1==2 && s2==0) SUBMIT_J_KERNEL(1, 2, 1);
        else if(s0==1 && s1==2 && s2==1) SUBMIT_J_KERNEL(1, 2, 2);
        else if(s0==1 && s1==2 && s2==2) SUBMIT_J_KERNEL(1, 2, 0);
        else if(s0==1 && s1==2 && s2==3) SUBMIT_J_KERNEL(1, 2, 1);
        else if(s0==2 && s1==2 && s2==0) SUBMIT_J_KERNEL(2, 2, 2);
        else if(s0==2 && s1==2 && s2==1) SUBMIT_J_KERNEL(2, 2, 0);
        else if(s0==2 && s1==2 && s2==2) SUBMIT_J_KERNEL(2, 2, 1);
        else if(s0==2 && s1==2 && s2==3) SUBMIT_J_KERNEL(2, 2, 2);
        #endif
        else SUBMIT_J_KERNEL(3, 3, 3);

/*        
        direct_ri_c_J_kernel_t J_kernel;

        if(s0==0 && s1==0 && s2==0) J_kernel = compute_RI_Direct_J_kernel_sss;
        else if(s0==0 && s1==0 && s2==1) J_kernel = compute_RI_Direct_J_kernel_ssp;
        else if(s0==0 && s1==0 && s2==2) J_kernel = compute_RI_Direct_J_kernel_ssd;
        else if(s0==0 && s1==0 && s2==3) J_kernel = compute_RI_Direct_J_kernel_ssf;
        else if(s0==0 && s1==1 && s2==0) J_kernel = compute_RI_Direct_J_kernel_sps;
        else if(s0==0 && s1==1 && s2==1) J_kernel = compute_RI_Direct_J_kernel_spp;
        else if(s0==0 && s1==1 && s2==2) J_kernel = compute_RI_Direct_J_kernel_spd;
        else if(s0==0 && s1==1 && s2==3) J_kernel = compute_RI_Direct_J_kernel_spf;
        else if(s0==1 && s1==1 && s2==0) J_kernel = compute_RI_Direct_J_kernel_pps;
        else if(s0==1 && s1==1 && s2==1) J_kernel = compute_RI_Direct_J_kernel_ppp;
        else if(s0==1 && s1==1 && s2==2) J_kernel = compute_RI_Direct_J_kernel_ppd;
        else if(s0==1 && s1==1 && s2==3) J_kernel = compute_RI_Direct_J_kernel_ppf;
        #if defined(COMPUTE_D_BASIS)
        else if(s0==0 && s1==2 && s2==0) J_kernel = compute_RI_Direct_J_kernel_sds;
        else if(s0==0 && s1==2 && s2==1) J_kernel = compute_RI_Direct_J_kernel_sdp;
        else if(s0==0 && s1==2 && s2==2) J_kernel = compute_RI_Direct_J_kernel_sdd;
        else if(s0==0 && s1==2 && s2==3) J_kernel = compute_RI_Direct_J_kernel_sdf;
        else if(s0==1 && s1==2 && s2==0) J_kernel = compute_RI_Direct_J_kernel_pds;
        else if(s0==1 && s1==2 && s2==1) J_kernel = compute_RI_Direct_J_kernel_pdp;
        else if(s0==1 && s1==2 && s2==2) J_kernel = compute_RI_Direct_J_kernel_pdd;
        else if(s0==1 && s1==2 && s2==3) J_kernel = compute_RI_Direct_J_kernel_pdf;
        else if(s0==2 && s1==2 && s2==0) J_kernel = compute_RI_Direct_J_kernel_dds;
        else if(s0==2 && s1==2 && s2==1) J_kernel = compute_RI_Direct_J_kernel_ddp;
        else if(s0==2 && s1==2 && s2==2) J_kernel = compute_RI_Direct_J_kernel_ddd;
        else if(s0==2 && s1==2 && s2==3) J_kernel = compute_RI_Direct_J_kernel_ddf;
        #endif
        else J_kernel = compute_RI_Direct_J_kernel;

        // J_kernel = compute_RI_Direct_J_kernel;

        J_kernel<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(d_J, d_t, d_primitive_shells, d_auxiliary_primitive_shells, 
                                                                                d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors, 
                                                                                shell_s0, shell_s1, shell_s2, 
                                                                                num_tasks, num_basis, 
                                                                                &d_primitive_shell_pair_indices[shell_pair_type_infos[calcIdx_triangular_(s0, s1, shell_type_count)].start_index],
                                                                                &d_schwarz_upper_bound_factors[shell_pair_type_infos[calcIdx_triangular_(s0, s1, shell_type_count)].start_index],
                                                                                d_auxiliary_schwarz_upper_bound_factors,
                                                                                schwarz_screening_threshold,
                                                                                num_auxiliary_basis,
                                                                                d_boys_grid);
*/
    }
    // syncronize streams
    for (int i = 0; i <num_kernels ; i++) {
        streams[i].wait();
    }
/*
    // syncronize streams
    cudaDeviceSynchronize();

    // destory streams
    for (int i = 0; i < num_kernels; i++) {
        cudaStreamDestroy(streams[i]);
    }
*/
}

template<int S0, int S1, int S2>
void submit_W_kernel(
    sycl::queue& workq, int num_blocks, int threads_per_block,
    real_t* d_W_diff, real_t * d_coeff_diff_iter,
    const PrimitiveShell* d_pshell,
    const PrimitiveShell* d_pshell_aux, const real_t* d_cgto_normalization_factors,
    const real_t* d_auxiliary_cgto_normalization_factors,
    ShellTypeInfo shell_s0, ShellTypeInfo shell_s1, ShellTypeInfo shell_s2,
    int64_t num_tasks, int num_basis,
    const size_t2* d_pair_indices,
    const double* d_schwarz_factors,
    const double* d_auxiliary_upper_bound_factors,
    const double schwarz_screening_threshold,
    int num_auxiliary_basis, 
    int iter, const double* d_boys_grid)    
{
        workq.submit([&](sycl::handler& cgh){

//auto d_W_diff_sycl        = d_W_diff;
//auto d_coeff_diff_iter = &d_coefficient_matrix_diff[iter * num_basis];
//auto d_pshell = d_primitive_shells;
//auto d_pshell_aux = d_auxiliary_primitive_shells;
//auto d_cgto_norm          = d_cgto_normalization_factors;
//auto d_aux_cgto_norm      = d_auxiliary_cgto_normalization_factors;
//auto d_pair_indices       = &d_primitive_shell_pair_indices[start_index];
//auto d_schwarz_factors    = &d_schwarz_upper_bound_factors[start_index];
//auto d_aux_schwarz        = d_auxiliary_schwarz_upper_bound_factors;
//auto boys_grid            = d_boys_grid;
        cgh.parallel_for(sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
            [=](sycl::nd_item<1> item) {
            launch_W_kernel<S0,S1,S2>(item,
                 d_W_diff, d_coeff_diff_iter, d_pshell, d_pshell_aux, d_cgto_normalization_factors,
                 d_auxiliary_cgto_normalization_factors,
                 shell_s0, shell_s1, shell_s2,
                 num_tasks, num_basis, d_pair_indices, d_schwarz_factors,
                 d_auxiliary_upper_bound_factors, schwarz_screening_threshold, num_auxiliary_basis,
                 iter, d_boys_grid);
        });
        });
}

#define SUBMIT_W_KERNEL(A, B, C) \
    submit_W_kernel<A, B, C>( \
        workq, \
        num_blocks, threads_per_block, \
        d_W_diff, d_coeff_diff_iter, \
        d_primitive_shells, \
        d_auxiliary_primitive_shells, \
        d_cgto_normalization_factors, \
        d_auxiliary_cgto_normalization_factors, \
        shell_s0, shell_s1, shell_s2, \
        num_tasks, num_basis, \
        &d_primitive_shell_pair_indices[start_index], \
        &d_schwarz_upper_bound_factors[start_index], \
        d_auxiliary_schwarz_upper_bound_factors, \
        schwarz_screening_threshold, \
        num_auxiliary_basis, iter, d_boys_grid)






void computeFockMatrix_RI_Direct_RHF(const real_t* d_density_matrix, const real_t* d_coefficient_matrix,
                                    const real_t* d_L_inv, 
                                    real_t* d_decomposed_two_center_eris,
                                    const real_t* d_core_hamiltonian_matrix, 
                                    real_t* d_fock_matrix, 
                                    real_t* d_coefficient_matrix_prev,
                                    real_t* h_Z_tensor_prev,
                                    const std::vector<ShellTypeInfo>& shell_type_infos, 
                                    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, 
                                    const PrimitiveShell* h_primitive_shells, 
                                    const PrimitiveShell* d_primitive_shells, 
                                    const real_t* d_cgto_normalization_factors, 
                                    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos, 
                                    const PrimitiveShell* d_auxiliary_primitive_shells, 
                                    const real_t* d_auxiliary_cgto_normalization_factors, 
                                    const size_t2* d_primitive_shell_pair_indices,
                                    const int num_basis,
                                    const int num_auxiliary_basis,
                                    const int num_electrons,
                                    const int num_primitive_shells,
                                    const real_t* d_boys_grid,
                                    const double schwarz_screening_threshold, 
                                    const real_t* d_schwarz_upper_bound_factors,
                                    const real_t* d_auxiliary_schwarz_upper_bound_factors,
                                    const bool verbose){


    //cublasManager cublas;
//    cublasHandle_t cublasHandle = GPUHandle::cublas();
    sycl::queue& workq = GPUHandle::syclqueue();


//    cudaError_t err;

    // the following is used in the two kernels. So, if necessary, it should be changed for each kernel.
    const int num_threads = 256;
    const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;


    ////////////////////////////////// compute J-matrix //////////////////////////////////
    real_t* d_J = nullptr;
    try {
        d_J = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for J matrix: ") +
            std::string(e.what()));
    }
    workq.memset(d_J, 0.0, sizeof(real_t) * num_basis * num_basis).wait();

    // compute c_q = \sum_{a b} D_{a b} (q|ab)
    real_t* d_c = nullptr;
    try {
        d_c = tracked_syclMalloc<real_t>(num_auxiliary_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for  device memory for c vector:") +
            std::string(e.what()));
    }
    workq.memset(d_c, 0.0, sizeof(real_t) * num_auxiliary_basis).wait();

/*
    ////////////////////////////////// compute J-matrix //////////////////////////////////
    real_t* d_J = nullptr;
    err = cudaMalloc(&d_J, sizeof(real_t)*num_basis*num_basis);
    if (err != cudaSuccess) {
        THROW_EXCEPTION(std::string("Failed to allocate device memory for J matrix: ") + std::string(cudaGetErrorString(err)));
    }
    cudaMemset(d_J, 0.0, sizeof(real_t)*num_basis*num_basis);



    // compute c_q = \sum_{a b} D_{a b} (q|ab)
    real_t *d_c = nullptr;
    err = cudaMalloc(&d_c, sizeof(real_t)*num_auxiliary_basis);
    if (err != cudaSuccess) {
        THROW_EXCEPTION(std::string("Failed to allocate device memory for c vector: ") + std::string(cudaGetErrorString(err)));
    }
    cudaMemset(d_c, 0.0, sizeof(real_t)*num_auxiliary_basis);
*/

    // cublas関数ように、column-majorにしておく
    transposeMatrixInPlace(d_decomposed_two_center_eris, num_auxiliary_basis);

    // cを求める
    compute_RI_Direct_c_array(shell_type_infos,
                              shell_pair_type_infos,
                              d_primitive_shells,
                              d_cgto_normalization_factors,
                              auxiliary_shell_type_infos,
                              d_auxiliary_primitive_shells,
                              d_auxiliary_cgto_normalization_factors,
                              d_c,
                              d_density_matrix,
                              d_primitive_shell_pair_indices,
                              num_basis,
                              num_auxiliary_basis,
                              d_boys_grid,
                              schwarz_screening_threshold,
                              d_schwarz_upper_bound_factors,
                              d_auxiliary_schwarz_upper_bound_factors,
                              verbose);
//    cudaDeviceSynchronize();
workq.wait_and_throw();

    // Ly=cをyについて解く   
    oneapi::mkl::blas::column_major::trsv(
        workq,
        oneapi::mkl::uplo::lower,
        oneapi::mkl::transpose::nontrans,
        oneapi::mkl::diag::nonunit,
        num_auxiliary_basis,
        d_decomposed_two_center_eris, num_auxiliary_basis,
        d_c, 1
    );

    // L^T t = y をtについて解く
    oneapi::mkl::blas::column_major::trsv(
        workq,
        oneapi::mkl::uplo::lower,
        oneapi::mkl::transpose::trans,
        oneapi::mkl::diag::nonunit,
        num_auxiliary_basis,
        d_decomposed_two_center_eris, num_auxiliary_basis,
        d_c, 1
    );

/*
    // Ly=cをyについて解く   
    cublasDtrsv(
        cublasHandle,
        CUBLAS_FILL_MODE_LOWER, 
        CUBLAS_OP_N,            
        CUBLAS_DIAG_NON_UNIT,   
        num_auxiliary_basis,                   
        d_decomposed_two_center_eris, num_auxiliary_basis,                  
        d_c, 1               
    );

    // L^T t = y をtについて解く
    cublasDtrsv(
        cublasHandle,       
        CUBLAS_FILL_MODE_LOWER, 
        CUBLAS_OP_T,            
        CUBLAS_DIAG_NON_UNIT,   
        num_auxiliary_basis,                                     
        d_decomposed_two_center_eris, num_auxiliary_basis,                  
        d_c, 1                
    );
*/


    // Jmu nu = ()
    compute_RI_Direct_J_matrix(shell_type_infos,
                              shell_pair_type_infos,
                              d_primitive_shells,
                              d_cgto_normalization_factors,
                              auxiliary_shell_type_infos,
                              d_auxiliary_primitive_shells,
                              d_auxiliary_cgto_normalization_factors,
                              d_J,
                              d_c,
                              d_primitive_shell_pair_indices,
                              num_basis,
                              num_auxiliary_basis,
                              d_boys_grid,
                              schwarz_screening_threshold,
                              d_schwarz_upper_bound_factors,
                              d_auxiliary_schwarz_upper_bound_factors,
                              verbose);
//    cudaDeviceSynchronize();
workq.wait_and_throw();

//    cudaFree(d_c);
    tracked_syclFree(d_c);


    transposeMatrixInPlace(d_decomposed_two_center_eris, num_auxiliary_basis);


    ////////////////////////////////// compute K-matrix //////////////////////////////////
    real_t* d_K = nullptr;
    try {
        d_K = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for K vector:") +
            std::string(e.what()));
    }
    workq.memset(d_K, 0.0, sizeof(real_t) * num_basis * num_basis).wait();
/*
    real_t* d_K = nullptr;
    err = cudaMalloc(&d_K, sizeof(real_t)*num_basis*num_basis);
    if (err != cudaSuccess) {
        THROW_EXCEPTION(std::string("Failed to allocate device memory for K matrix: ") + std::string(cudaGetErrorString(err)));
    }
    cudaMemset(d_K, 0.0, sizeof(real_t)*num_basis*num_basis);
*/

    real_t* d_Z = nullptr;
    try {
        d_Z = tracked_syclMalloc<real_t>(num_basis * num_auxiliary_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for Z vector:") +
            std::string(e.what()));
    }


    real_t* d_Z_prev = nullptr;
    try {
        d_Z_prev = tracked_syclMalloc<real_t>(num_basis * num_auxiliary_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for Z_prev matrix:") +
            std::string(e.what()));
    }


    real_t* d_W_diff = nullptr;
    try {
        d_W_diff = tracked_syclMalloc<real_t>(num_basis * num_auxiliary_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for W matrix:") +
            std::string(e.what()));
    }



    //Cとの差分を求める
//    real_t* d_coefficient_matrix_diff;
//    cudaMalloc((void**)&d_coefficient_matrix_diff, sizeof(real_t) * num_basis * num_basis);
//    cudaMemcpy(d_coefficient_matrix_diff, d_coefficient_matrix_prev, sizeof(real_t) * num_basis * num_basis, cudaMemcpyDeviceToDevice);
    real_t* d_coefficient_matrix_diff = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    workq.memcpy(d_coefficient_matrix_diff, d_coefficient_matrix_prev, sizeof(real_t) * num_basis * num_basis).wait_and_throw();

//    calcDiffMatrix<<< ((num_basis * num_basis) + 1024 - 1) / 1024, 1024>>>(d_coefficient_matrix, d_coefficient_matrix_diff, num_basis); //d_coefficient_matrix_diff = |C_new - C_prev|

    size_t total = num_basis * num_basis;
    size_t local_size  = 1024;  // blockDim.x
    size_t global_size = ((total + local_size - 1) / local_size) * local_size;
    
    auto d_matrix_after = d_coefficient_matrix;
    auto d_matrix_before = d_coefficient_matrix_diff;
    workq.parallel_for(
        sycl::nd_range<1>(global_size, local_size),
        [=](sycl::nd_item<1> item) {
            const size_t id = item.get_global_linear_id();
            if (id < total) d_matrix_before[id] = d_matrix_after[id] - d_matrix_before[id];
        }
    );
    
    
    transposeMatrixInPlace(d_coefficient_matrix_diff, num_basis);
    transposeMatrixInPlace(d_coefficient_matrix_prev, num_basis);



    const double alpha = 1.0, gamma = 2.0;

    const int row = num_basis, col = num_auxiliary_basis;


//    cudaStream_t stream_main, stream_sub;
//    cudaStreamCreateWithFlags(&stream_main, cudaStreamNonBlocking);
//    cudaStreamCreateWithFlags(&stream_sub, cudaStreamNonBlocking);
//    sycl::queue queue_main{sycl::gpu_selector_v};
//    sycl::queue queue_sub{sycl::gpu_selector_v};




    const int threads_per_block = 128;
    const int shell_type_count = shell_type_infos.size();
    const int auxiliary_shell_type_count = auxiliary_shell_type_infos.size();

    // list shell-triples for sorted shell-type (s0, s1, s2)
    std::vector<std::tuple<int, int, int>> shell_triples;
    for (int a = 0; a < shell_type_count; ++a) {
        for (int b = a; b < shell_type_count; ++b) {
            for (int c = 0; c < auxiliary_shell_type_count; ++c) {
                shell_triples.emplace_back(a, b, c);
            }
        }
    }
    // sort by sum (a + b + c) in descending order
    std::sort(shell_triples.begin(), shell_triples.end(),
        [](const auto& lhs, const auto& rhs) {
            int sum_lhs = std::get<0>(lhs) + std::get<1>(lhs) + std::get<2>(lhs);
            int sum_rhs = std::get<0>(rhs) + std::get<1>(rhs) + std::get<2>(rhs);
            return sum_lhs > sum_rhs;  // 降順
        });


    // make multi stream
    const int num_kernels = shell_triples.size();
//    std::vector<cudaStream_t> streams(num_kernels);
//    for(auto& stream : streams) cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    std::vector<sycl::queue> workqs;
    workqs.reserve(num_kernels);

    for (int i = 0; i < num_kernels; i++) {
        workqs.emplace_back(GPUHandle::syclqueue());
//        workqs.emplace_back(
//            sycl::gpu_selector_v,
//            sycl::property_list{
//                sycl::property::queue::in_order(false)   // 非同期実行（CUDA の NonBlocking）
//            }
//        );
    }


//    cublasSetStream(cublasHandle, stream_main);
//    sycl::queue& mainq = workqs[0];
    for(int iter = 0; iter < num_electrons/2; iter++) {
//        mainq.memset(d_W_diff, 0.0, sizeof(real_t) * num_basis * num_auxiliary_basis).wait();
        workq.memset(d_W_diff, 0.0, sizeof(real_t) * num_basis * num_auxiliary_basis).wait();
//        cudaMemset(d_W_diff, 0.0, sizeof(real_t)*num_basis*num_auxiliary_basis);
        
        // d_schwarz_upper_bound_factors
//        cudaDeviceSynchronize();

        // for-loop for sorted shell-type (s0, s1, s2, s3)
        int stream_id = 0;
        for(const auto& triple: shell_triples) {
            int s0, s1, s2;
            std::tie(s0, s1, s2) = triple;


            int bra_id = calcIdx_triangular_(s0, s1, shell_type_count);



            const ShellTypeInfo shell_s0 = shell_type_infos[s0];
            const ShellTypeInfo shell_s1 = shell_type_infos[s1];
            const ShellTypeInfo shell_s2 = auxiliary_shell_type_infos[s2];

            const int num_tasks = ( (s0==s1) ? (shell_s0.count*(shell_s0.count+1)/2) : (shell_s0.count*shell_s1.count) ) * shell_s2.count; // the number of pairs of primitive shells = the number of threads
            const int num_blocks = (num_tasks + threads_per_block - 1) / threads_per_block; // the number of blocks
            const size_t start_index = shell_pair_type_infos[bra_id].start_index;

//auto d_W_diff_sycl        = d_W_diff;
auto d_coeff_diff_iter = &d_coefficient_matrix_diff[iter * num_basis];
auto d_pshell = d_primitive_shells;
auto d_pshell_aux = d_auxiliary_primitive_shells;
//auto d_cgto_norm          = d_cgto_normalization_factors;
//auto d_aux_cgto_norm      = d_auxiliary_cgto_normalization_factors;
auto d_pair_indices       = &d_primitive_shell_pair_indices[start_index];
auto d_schwarz_factors    = &d_schwarz_upper_bound_factors[start_index];
//auto d_aux_schwarz        = d_auxiliary_schwarz_upper_bound_factors;
auto boys_grid            = d_boys_grid;
/*
            workq.parallel_for(
                sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                [=](sycl::nd_item<1> item) {
                    launch_W_kernel(item, s0, s1, s2,
                    d_W_diff, d_coeff_diff_iter, d_pshell, d_pshell_aux, d_cgto_normalization_factors,
                    d_auxiliary_cgto_normalization_factors, shell_s0, shell_s1, shell_s2,
                    num_tasks, num_basis, d_pair_indices, d_schwarz_factors,
                    d_auxiliary_schwarz_upper_bound_factors, schwarz_screening_threshold, num_auxiliary_basis,
                    iter, boys_grid);
                }
            );
*/
            if(s0==0 && s1==0 && s2==0) SUBMIT_W_KERNEL(0, 0, 0);
            else if(s0==0 && s1==0 && s2==1) SUBMIT_W_KERNEL(0, 0, 1);
            else if(s0==0 && s1==0 && s2==2) SUBMIT_W_KERNEL(0, 0, 2);
            else if(s0==0 && s1==0 && s2==3) SUBMIT_W_KERNEL(0, 0, 3);
            else if(s0==0 && s1==1 && s2==0) SUBMIT_W_KERNEL(0, 1, 0);
            else if(s0==0 && s1==1 && s2==1) SUBMIT_W_KERNEL(0, 1, 1);
            else if(s0==0 && s1==1 && s2==2) SUBMIT_W_KERNEL(0, 1, 2);
            else if(s0==0 && s1==1 && s2==3) SUBMIT_W_KERNEL(0, 1, 3);
            else if(s0==1 && s1==1 && s2==0) SUBMIT_W_KERNEL(1, 1, 0);
            else if(s0==1 && s1==1 && s2==1) SUBMIT_W_KERNEL(1, 1, 1);
            else if(s0==1 && s1==1 && s2==2) SUBMIT_W_KERNEL(1, 1, 2);
            else if(s0==1 && s1==1 && s2==3) SUBMIT_W_KERNEL(1, 1, 3);
            #if defined(COMPUTE_D_BASIS)            
            else if(s0==0 && s1==2 && s2==0) SUBMIT_W_KERNEL(0, 2, 0);
            else if(s0==0 && s1==2 && s2==1) SUBMIT_W_KERNEL(0, 2, 1);
            else if(s0==0 && s1==2 && s2==2) SUBMIT_W_KERNEL(0, 2, 2);
            else if(s0==0 && s1==2 && s2==3) SUBMIT_W_KERNEL(0, 2, 3);
            else if(s0==1 && s1==2 && s2==0) SUBMIT_W_KERNEL(1, 2, 0);
            else if(s0==1 && s1==2 && s2==1) SUBMIT_W_KERNEL(1, 2, 1);
            else if(s0==1 && s1==2 && s2==2) SUBMIT_W_KERNEL(1, 2, 2);
            else if(s0==1 && s1==2 && s2==3) SUBMIT_W_KERNEL(1, 2, 3);
            else if(s0==2 && s1==2 && s2==0) SUBMIT_W_KERNEL(1, 2, 0);
            else if(s0==2 && s1==2 && s2==1) SUBMIT_W_KERNEL(2, 2, 1);
            else if(s0==2 && s1==2 && s2==2) SUBMIT_W_KERNEL(2, 2, 2);
            else if(s0==2 && s1==2 && s2==3) SUBMIT_W_KERNEL(2, 2, 3);
            #endif
            else SUBMIT_W_KERNEL(3, 3, 3);
            // W_kernel = compute_RI_Direct_W_kernel;


/*            
            direct_ri_w_kernel_t W_kernel;

            if(s0==0 && s1==0 && s2==0) W_kernel = compute_RI_Direct_W_kernel_sss;
            else if(s0==0 && s1==0 && s2==1) W_kernel = compute_RI_Direct_W_kernel_ssp;
            else if(s0==0 && s1==0 && s2==2) W_kernel = compute_RI_Direct_W_kernel_ssd;
            else if(s0==0 && s1==0 && s2==3) W_kernel = compute_RI_Direct_W_kernel_ssf;
            else if(s0==0 && s1==1 && s2==0) W_kernel = compute_RI_Direct_W_kernel_sps;
            else if(s0==0 && s1==1 && s2==1) W_kernel = compute_RI_Direct_W_kernel_spp;
            else if(s0==0 && s1==1 && s2==2) W_kernel = compute_RI_Direct_W_kernel_spd;
            else if(s0==0 && s1==1 && s2==3) W_kernel = compute_RI_Direct_W_kernel_spf;
            else if(s0==1 && s1==1 && s2==0) W_kernel = compute_RI_Direct_W_kernel_pps;
            else if(s0==1 && s1==1 && s2==1) W_kernel = compute_RI_Direct_W_kernel_ppp;
            else if(s0==1 && s1==1 && s2==2) W_kernel = compute_RI_Direct_W_kernel_ppd;
            else if(s0==1 && s1==1 && s2==3) W_kernel = compute_RI_Direct_W_kernel_ppf;
            #if defined(COMPUTE_D_BASIS)            
            else if(s0==0 && s1==2 && s2==0) W_kernel = compute_RI_Direct_W_kernel_sds;
            else if(s0==0 && s1==2 && s2==1) W_kernel = compute_RI_Direct_W_kernel_sdp;
            else if(s0==0 && s1==2 && s2==2) W_kernel = compute_RI_Direct_W_kernel_sdd;
            else if(s0==0 && s1==2 && s2==3) W_kernel = compute_RI_Direct_W_kernel_sdf;
            else if(s0==1 && s1==2 && s2==0) W_kernel = compute_RI_Direct_W_kernel_pds;
            else if(s0==1 && s1==2 && s2==1) W_kernel = compute_RI_Direct_W_kernel_pdp;
            else if(s0==1 && s1==2 && s2==2) W_kernel = compute_RI_Direct_W_kernel_pdd;
            else if(s0==1 && s1==2 && s2==3) W_kernel = compute_RI_Direct_W_kernel_pdf;
            else if(s0==2 && s1==2 && s2==0) W_kernel = compute_RI_Direct_W_kernel_dds;
            else if(s0==2 && s1==2 && s2==1) W_kernel = compute_RI_Direct_W_kernel_ddp;
            else if(s0==2 && s1==2 && s2==2) W_kernel = compute_RI_Direct_W_kernel_ddd;
            else if(s0==2 && s1==2 && s2==3) W_kernel = compute_RI_Direct_W_kernel_ddf;
            #endif
            else W_kernel = compute_RI_Direct_W_kernel;
            // W_kernel = compute_RI_Direct_W_kernel;

            W_kernel<<<num_blocks, threads_per_block, 0, streams[stream_id]>>>(d_W_diff, &d_coefficient_matrix_diff[iter * num_basis], d_primitive_shells, d_auxiliary_primitive_shells, 
                                                                                                    d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors, 
                                                                                                    shell_s0, shell_s1, shell_s2, 
                                                                                                    num_tasks, num_basis, 
                                                                                                    &d_primitive_shell_pair_indices[shell_pair_type_infos[bra_id].start_index],
                                                                                                    &d_schwarz_upper_bound_factors[shell_pair_type_infos[bra_id].start_index],
                                                                                                    d_auxiliary_schwarz_upper_bound_factors,
                                                                                                    schwarz_screening_threshold,
                                                                                                    num_auxiliary_basis,
                                                                                                    iter,
                                                                                                    d_boys_grid);
*/
            stream_id++;
        }


//        cudaMemcpyAsync(d_Z_prev, &h_Z_tensor_prev[(size_t)iter * num_basis * num_auxiliary_basis], sizeof(real_t) * num_basis * num_auxiliary_basis, cudaMemcpyHostToDevice, stream_sub);

        workq.memcpy(d_Z_prev, &h_Z_tensor_prev[(size_t)iter * num_basis * num_auxiliary_basis],
            sizeof(real_t) * num_basis * num_auxiliary_basis
        ).wait_and_throw();

//        cudaDeviceSynchronize();


        oneapi::mkl::blas::column_major::gemm(
            workq,
            oneapi::mkl::transpose::trans,      // CUBLAS_OP_T
            oneapi::mkl::transpose::nontrans,   // CUBLAS_OP_N
            num_auxiliary_basis,                // M
            num_basis,                          // N
            num_auxiliary_basis,                // K
            alpha,
            d_L_inv,  num_auxiliary_basis,      // A, lda
            d_W_diff, num_auxiliary_basis,      // B, ldb
            alpha,
            d_Z_prev, num_auxiliary_basis       // C, ldc
        );

        workq.wait_and_throw();

        oneapi::mkl::blas::column_major::gemm(
            workq,
            oneapi::mkl::transpose::trans,      // CUBLAS_OP_T
            oneapi::mkl::transpose::nontrans,   // CUBLAS_OP_N
            row,                                // M
            row,                                // N
            col,                                // K
            gamma,
            d_Z_prev, col,                      // A, lda
            d_Z_prev, col,                      // B, ldb
            alpha,
            d_K, row                            // C, ldc
        );

/*
        cublasDgemm(
            cublasHandle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            num_auxiliary_basis,
            num_basis,
            num_auxiliary_basis,
            &alpha,
            d_L_inv, num_auxiliary_basis,
            d_W_diff, num_auxiliary_basis,
            &alpha,
            d_Z_prev, num_auxiliary_basis
        );
        




        cudaDeviceSynchronize();




        cublasDgemm(
            cublasHandle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            row,
            row,
            col,
            &gamma,
            d_Z_prev, col,
            d_Z_prev, col,
            &alpha,
            d_K, row
        );

*/

        workq.memcpy(&h_Z_tensor_prev[(size_t)iter * num_basis * num_auxiliary_basis], d_Z_prev,
            sizeof(real_t) * num_basis * num_auxiliary_basis
        ).wait_and_throw();

//        cudaMemcpyAsync(&h_Z_tensor_prev[(size_t)iter * num_basis * num_auxiliary_basis], d_Z_prev, sizeof(real_t) * num_basis*num_auxiliary_basis, cudaMemcpyDeviceToHost, stream_sub);
        
//        cudaDeviceSynchronize();
    }
// Device-to-device memcpy（非同期）
        workq.memcpy(
            d_coefficient_matrix_prev,
            d_coefficient_matrix,
            sizeof(real_t) * num_basis * num_basis
        );

// Fock 行列カーネル（CUDA kernel → SYCL parallel_for）
        workq.parallel_for(
            sycl::nd_range<1>(num_blocks * num_threads, num_threads),
            [=](sycl::nd_item<1> item) {
                computeFockMatrix_RI_RHF_kernel(item,
                      d_core_hamiltonian_matrix, d_J, d_K,
                      d_fock_matrix, num_basis);
            }
        );

// cudaDeviceSynchronize() 相当
//        workq.wait();
        workq.wait_and_throw();

// メモリ解放（cudaFree → sycl::free）
        tracked_syclFree(d_J);
        tracked_syclFree(d_K);
        tracked_syclFree(d_Z);
        tracked_syclFree(d_W_diff);
        tracked_syclFree(d_Z_prev);
        tracked_syclFree(d_coefficient_matrix_diff);


/*
    cublasSetStream(cublasHandle, 0);
  


    for(auto& stream : streams) cudaStreamDestroy(stream);


    cudaMemcpyAsync(d_coefficient_matrix_prev, d_coefficient_matrix, sizeof(real_t) * num_basis * num_basis, cudaMemcpyDeviceToDevice, stream_sub);
    // cudaMemcpyAsync(d_K_matrix_prev, d_K, sizeof(real_t) * num_basis * num_basis, cudaMemcpyDeviceToDevice, stream_sub);

    // ////////////////////////////////// compute Fock matrix //////////////////////////////////

    // // F = H + J - (1/2)*K
    computeFockMatrix_RI_RHF_kernel<<<num_blocks, num_threads, 0, stream_main>>>(d_core_hamiltonian_matrix, d_J, d_K, d_fock_matrix, num_basis);

    cudaDeviceSynchronize();

    cudaStreamDestroy(stream_main);
    cudaStreamDestroy(stream_sub);
    
    // free the memory
    cudaFree(d_J);
    cudaFree(d_K);
    cudaFree(d_Z);
    cudaFree(d_W_diff);
    cudaFree(d_Z_prev);  

    cudaFree(d_coefficient_matrix_diff);
*/
}

// ============================================================
//  RI-Direct Fock build v2: BLAS-only J/K construction.
//  Computes raw 3-center ERIs ONCE, then B via L-solve,
//  then J and K entirely via DGEMM.
//
//  1. (μν|Q) via get_3center_kernel (default stream, int types for kernel args)
//  2. B = L^{-1} × (μν|Q) via solve_lower_triangular
//  3. J: W = B·D, J = B^T·W  (cublasDgemv)
//  4. X_q = C^T·B_q           (cublasDgemmStridedBatched)
//  5. K = 2·X_packed^T·X_packed (cublasDgemm)
//  6. F = H + J - K/2
// ============================================================
void computeFockMatrix_RI_Direct_v2(
    const real_t* d_density_matrix, const real_t* d_coefficient_matrix,
    const real_t* d_two_center_eris_cholesky,  // L (Cholesky factor, row-major)
    const real_t* d_L_inv_precomputed,         // L^{-1} (precomputed, row-major) — kept for API compat
    const real_t* d_core_hamiltonian_matrix, real_t* d_fock_matrix,
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells, const real_t* d_cgto_normalization_factors,
    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,
    const PrimitiveShell* d_auxiliary_primitive_shells, const real_t* d_auxiliary_cgto_normalization_factors,
    const size_t2* d_primitive_shell_pair_indices,
    int num_basis, int num_auxiliary_basis, int num_occ,
    const real_t* d_boys_grid,
    double schwarz_screening_threshold,
    const real_t* d_schwarz_upper_bound_factors, const real_t* d_auxiliary_schwarz_upper_bound_factors,
    bool verbose)
{
    sycl::queue& workq = GPUHandle::syclqueue();
    const int nao = num_basis;
    const int naux = num_auxiliary_basis;
    const size_t nao2 = (size_t)nao * nao;
    const double one = 1.0, zero = 0.0, two = 2.0;

    // -----------------------------------------------
    // Step 1: Compute raw 3-center ERIs (μν|Q) → d_B
    // -----------------------------------------------
    real_t* d_B = gansu::tracked_syclMalloc<real_t>((size_t)naux * nao2, workq);

    {
        const int threads_per_block = 128;
        const int shell_type_count = shell_type_infos.size();
        const int auxiliary_shell_type_count = auxiliary_shell_type_infos.size();
        std::vector<sycl::event> events;

        for (int s0 = 0; s0 < shell_type_count; ++s0) {
            for (int s1 = s0; s1 < shell_type_count; ++s1) {
                for (int s2 = 0; s2 < auxiliary_shell_type_count; ++s2) {
                    const ShellTypeInfo shell_s0 = shell_type_infos[s0];
                    const ShellTypeInfo shell_s1 = shell_type_infos[s1];
                    const ShellTypeInfo shell_s2 = auxiliary_shell_type_infos[s2];

                    const int64_t num_tasks = ((s0 == s1)
                        ? ((int64_t)shell_s0.count * (shell_s0.count + 1) / 2)
                        : ((int64_t)shell_s0.count * shell_s1.count))
                        * (int64_t)shell_s2.count;
                    const int num_blocks = (int)((num_tasks + threads_per_block - 1) / threads_per_block);

                    const int pair_idx = calcIdx_triangular_(s0, s1, shell_type_count);

                    // 3-center kernels add start_index to pair indices internally.
                    // Direct RI's pair indices are absolute, so pass start_index=0 for bra.
                    ShellTypeInfo shell_s0_nooff = shell_s0;  shell_s0_nooff.start_index = 0;
                    ShellTypeInfo shell_s1_nooff = shell_s1;  shell_s1_nooff.start_index = 0;
                    const size_t shell_pair_index = shell_pair_type_infos[pair_idx].start_index;
                    const size_t2* dp_ind = &d_primitive_shell_pair_indices[shell_pair_index];
                    const double* schwarz_bound = &d_schwarz_upper_bound_factors[shell_pair_index];

                    sycl::event ev = submit_3center(
                        workq, s0, s1, s2,
                        num_blocks, threads_per_block,
                        d_B, d_primitive_shells, d_auxiliary_primitive_shells,
                        d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors,
                        shell_s0_nooff, shell_s1_nooff, shell_s2, num_tasks, num_basis,
                        dp_ind, schwarz_bound, d_auxiliary_schwarz_upper_bound_factors,
                        schwarz_screening_threshold, naux, d_boys_grid);
                    events.push_back(ev);
                }
            }
        }
        sycl::event::wait_and_throw(events);
    }

    // -----------------------------------------------
    // Step 2: B = L^{-1} × I  (in-place, no temporary)
    //   Row-major L viewed as col-major = L^T (upper triangular).
    //   Row-major B (naux, nao²) viewed as col-major = B' (nao², naux).
    //   Solve X' × L^T = B'  via cublasDtrsm(RIGHT, UPPER)  →  X_rm = L^{-1} × I_rm
    // -----------------------------------------------
//    real_t* d_L_copy = gansu::tracked_syclMalloc<real_t>((size_t)naux * naux, workq);
//    workq.memcpy(d_L_copy, d_two_center_eris_cholesky, (size_t)naux * naux * sizeof(real_t)).wait();
//    solve_lower_triangular(d_L_copy, d_B, naux, nao2);
//    gansu::tracked_syclFree(d_L_copy);
    auto e_tr = oneapi::mkl::blas::column_major::trsm(workq, oneapi::mkl::side::right, oneapi::mkl::uplo::upper,
        oneapi::mkl::transpose::nontrans, oneapi::mkl::diag::nonunit,
        nao2, naux, one, d_two_center_eris_cholesky, naux, d_B, nao2);
    e_tr.wait();
//    cublasDtrsm(handle, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
//                nao2, naux, &one, d_two_center_eris_cholesky, naux, d_B, nao2);

    // -----------------------------------------------
    // Step 3: J via cublasDgemv
    // -----------------------------------------------
    real_t* d_J = gansu::tracked_syclMalloc<real_t>(nao2, workq);
    real_t* d_W = gansu::tracked_syclMalloc<real_t>(naux, workq);

    auto e1 = oneapi::mkl::blas::column_major::gemv(workq,
        oneapi::mkl::transpose::trans, nao2, naux, one, d_B, nao2, d_density_matrix, 1, zero, d_W, 1);
    auto e2 = oneapi::mkl::blas::column_major::gemv(workq,
        oneapi::mkl::transpose::nontrans, nao2, naux, one, d_B, nao2, d_W, 1, zero, d_J, 1, {e1});
    e2.wait();
    gansu::tracked_syclFree(d_W);

    // -----------------------------------------------
    // Step 4-5: K via chunked auxiliary loop
    //   Process B in chunks along naux to avoid allocating full X (naux×nao×nocc).
    //   For each chunk: X_chunk = B_chunk × C, pack, K += 2·X_packed^T·X_packed.
    //   Peak memory: B + 2·chunk·nao·nocc (instead of B + naux·nao·nocc).
    // -----------------------------------------------
//    real_t* d_X_packed = gansu::tracked_syclMalloc<real_t>((size_t)naux * nao * num_occ, workq);
//
//    {
//        const size_t total = (size_t)naux * nao * num_occ;
//        const int th = 256;
//        const int bl = (total + th - 1) / th;
//        workq.parallel_for(sycl::nd_range<1>(bl * th, th),
//            [=](sycl::nd_item<1> item) {
//                packThreeDimensionalTensorX(item, d_X, d_X_packed, nao, naux, num_occ);
//        });
//    }
//    gansu::tracked_syclFree(d_X);
//
    real_t* d_K = gansu::tracked_syclMalloc<real_t>(nao2, workq);
    workq.memset(d_K, 0, nao2 * sizeof(real_t));

    const int aux_chunk = std::min(naux, 64);  // tunable; 64 balances memory vs launch overhead
    const size_t chunk_elems = (size_t)aux_chunk * nao * num_occ;

    real_t* d_X_chunk = gansu::tracked_syclMalloc<real_t>(chunk_elems, workq);
    real_t* d_X_packed_chunk = gansu::tracked_syclMalloc<real_t>(chunk_elems, workq);

    for (int q_start = 0; q_start < naux; q_start += aux_chunk) {
        const int actual = std::min(aux_chunk, naux - q_start);

        // X_chunk_q(i,ν) = Σ_μ C(μ,i) B_q(μ,ν) for q in [q_start, q_start+actual)
        oneapi::mkl::blas::column_major::gemm_batch(workq,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            num_occ, nao, nao,
            one,
            d_coefficient_matrix, nao, 0,
            d_B + (size_t)q_start * nao2, nao, (int64_t)nao * nao,
            zero,
            d_X_chunk, num_occ, (int64_t)nao * num_occ,
            actual);
//        cublasDgemmStridedBatched(handle,
//            CUBLAS_OP_N, CUBLAS_OP_N,
//            num_occ, nao, nao,
//            &one,
//            d_coefficient_matrix, nao, 0,
//            &d_B[(size_t)q_start * nao2], nao, (long long)nao * nao,
//            &zero,
//            d_X_chunk, num_occ, (long long)nao * num_occ,
//            actual);

        // Pack: X_chunk(q,ν,i) → X_packed(ν, q·nocc+i)
        {
            const size_t total = (size_t)actual * nao * num_occ;
            const int th = 256;
            const int bl = (total + th - 1) / th;
            workq.parallel_for(sycl::nd_range<1>(bl * th, th),
                [=](sycl::nd_item<1> item) {
                    packThreeDimensionalTensorX(item, d_X_chunk, d_X_packed_chunk, nao, actual, num_occ);
            });
        }
//        {
//            const size_t total = (size_t)actual * nao * num_occ;
//            const int th = 256;
//            const int bl = (total + th - 1) / th;
//            packThreeDimensionalTensorX<<<bl, th>>>(d_X_chunk, d_X_packed_chunk, nao, actual, num_occ);
//        }

        // K += 2·X_packed_chunk^T·X_packed_chunk
        auto e_K = oneapi::mkl::blas::column_major::gemm(workq,
            oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
            nao, nao, actual * num_occ,
            two, d_X_packed_chunk, actual * num_occ,
            d_X_packed_chunk, actual * num_occ,
            one, d_K, nao);  // beta=1: accumulate

        e_K.wait();
//        cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
//                    nao, nao, actual * num_occ,
//                    &two, d_X_packed_chunk, actual * num_occ,
//                    d_X_packed_chunk, actual * num_occ,
//                    &one, d_K, nao);  // beta=1: accumulate
    }

    gansu::tracked_syclFree(d_X_chunk);
    gansu::tracked_syclFree(d_X_packed_chunk);
    gansu::tracked_syclFree(d_B);

    // -----------------------------------------------
    // Step 6: F = H + J - K/2
    // -----------------------------------------------
    {
        const int th = 256;
        const int bl = (nao2 + th - 1) / th;
        workq.parallel_for(sycl::nd_range<1>(bl * th, th),
            [=](sycl::nd_item<1> item) {
                computeFockMatrix_RI_RHF_kernel(item, d_core_hamiltonian_matrix, d_J, d_K, d_fock_matrix, nao);
        });
        workq.wait();
    }

    gansu::tracked_syclFree(d_J);
    gansu::tracked_syclFree(d_K);
}

// ============================================================
//  Semi-Direct RI Fock build (UHF)
//  Same B computation as RHF.
//  J uses D_total = D_alpha + D_beta.
//  K_alpha and K_beta computed separately from C_alpha, C_beta.
//  F_alpha = H + J - K_alpha,  F_beta = H + J - K_beta  (no 1/2 factor)
// ============================================================
void computeFockMatrix_RI_SemiDirect_UHF(
    const real_t* d_density_matrix_a, const real_t* d_density_matrix_b,
    const real_t* d_coefficient_matrix_a, const real_t* d_coefficient_matrix_b,
    const real_t* d_two_center_eris_cholesky,
    const real_t* d_core_hamiltonian_matrix,
    real_t* d_fock_matrix_a, real_t* d_fock_matrix_b,
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells, const real_t* d_cgto_normalization_factors,
    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos,
    const PrimitiveShell* d_auxiliary_primitive_shells, const real_t* d_auxiliary_cgto_normalization_factors,
    const size_t2* d_primitive_shell_pair_indices,
    int num_basis, int num_auxiliary_basis, int num_occ_a, int num_occ_b,
    const real_t* d_boys_grid,
    double schwarz_screening_threshold,
    const real_t* d_schwarz_upper_bound_factors, const real_t* d_auxiliary_schwarz_upper_bound_factors,
    bool verbose)
{
    sycl::queue& workq = GPUHandle::syclqueue();
    const int nao = num_basis;
    const int naux = num_auxiliary_basis;
    const size_t nao2 = (size_t)nao * nao;
    const double one = 1.0, zero = 0.0;

    // ========== Step 1: Compute B = L^{-1} × (μν|Q) ==========
    real_t* d_B = gansu::tracked_syclMalloc<real_t>((size_t)naux * nao2, workq);

    {
        const int threads_per_block = 128;
        const int shell_type_count = shell_type_infos.size();
        const int auxiliary_shell_type_count = auxiliary_shell_type_infos.size();
        std::vector<sycl::event> events;

        for (int s0 = 0; s0 < shell_type_count; ++s0) {
            for (int s1 = s0; s1 < shell_type_count; ++s1) {
                for (int s2 = 0; s2 < auxiliary_shell_type_count; ++s2) {
                    const ShellTypeInfo shell_s0 = shell_type_infos[s0];
                    const ShellTypeInfo shell_s1 = shell_type_infos[s1];
                    const ShellTypeInfo shell_s2 = auxiliary_shell_type_infos[s2];

                    const int64_t num_tasks = ((s0 == s1)
                        ? ((int64_t)shell_s0.count * (shell_s0.count + 1) / 2)
                        : ((int64_t)shell_s0.count * shell_s1.count))
                        * (int64_t)shell_s2.count;
                    const int num_blocks = (int)((num_tasks + threads_per_block - 1) / threads_per_block);
                    const int pair_idx = calcIdx_triangular_(s0, s1, shell_type_count);

                    ShellTypeInfo shell_s0_nooff = shell_s0;  shell_s0_nooff.start_index = 0;
                    ShellTypeInfo shell_s1_nooff = shell_s1;  shell_s1_nooff.start_index = 0;
                    const size_t shell_pair_index = shell_pair_type_infos[pair_idx].start_index;
                    const size_t2* dp_ind = &d_primitive_shell_pair_indices[shell_pair_index];
                    const double* schwarz_bound = &d_schwarz_upper_bound_factors[shell_pair_index];

                    sycl::event ev = submit_3center(
                        workq, s0, s1, s2,
                        num_blocks, threads_per_block,
                        d_B, d_primitive_shells, d_auxiliary_primitive_shells,
                        d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors,
                        shell_s0_nooff, shell_s1_nooff, shell_s2,
                        num_tasks, nao, dp_ind, schwarz_bound,
                        d_auxiliary_schwarz_upper_bound_factors,
                        schwarz_screening_threshold, naux, d_boys_grid);

                    events.push_back(ev);

/*
                    workq.submit([&](sycl::handler& cgh){
                    const size_t shell_pair_index = shell_pair_type_infos[pair_idx].start_index;
                    const size_t2* dp_ind = &d_primitive_shell_pair_indices[shell_pair_index];
                    const double* schwarz_bound = &d_schwarz_upper_bound_factors[shell_pair_index];
                    cgh.parallel_for(sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                              [=](sycl::nd_item<1> item) {
                        gpu::launch_3center_kernel(item,
                            s0, s1, s2,
                            d_B, d_primitive_shells, d_auxiliary_primitive_shells,
                            d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors,
                            shell_s0_nooff, shell_s1_nooff, shell_s2,
                            num_tasks, nao, dp_ind, schwarz_bound,
                            d_auxiliary_schwarz_upper_bound_factors, 
                            schwarz_screening_threshold, naux, d_boys_grid);
                    });
                    });
*/
                }
            }
        }
        sycl::event::wait_and_throw(events);
    }

    oneapi::mkl::blas::column_major::trsm(workq, oneapi::mkl::side::right, oneapi::mkl::uplo::upper,
            oneapi::mkl::transpose::nontrans, oneapi::mkl::diag::nonunit,
            nao2, naux, one, d_two_center_eris_cholesky, naux, d_B, nao2);

    // ========== Step 2: J from D_total ==========
    // D_total = D_alpha + D_beta
    real_t* d_D_total = gansu::tracked_syclMalloc<real_t>(nao2, workq);
    matrixAddition(workq, d_density_matrix_a, d_density_matrix_b, d_D_total, nao);

    real_t* d_J = gansu::tracked_syclMalloc<real_t>(nao2, workq);
    real_t* d_W = gansu::tracked_syclMalloc<real_t>(naux, workq);
    auto e1 = oneapi::mkl::blas::column_major::gemv(workq, oneapi::mkl::transpose::trans, nao2, naux,
        one, d_B, nao2, d_D_total, 1, zero, d_W, 1);
    auto e2 =oneapi::mkl::blas::column_major::gemv(workq, oneapi::mkl::transpose::nontrans, nao2, naux,
        one, d_B, nao2, d_W, 1, zero, d_J, 1);
    e2.wait();
    gansu::tracked_syclFree(d_W);
    gansu::tracked_syclFree(d_D_total);

    // ========== Step 3: K_alpha and K_beta via chunked auxiliary loop ==========
    // Helper lambda: compute K from B and C_occ
    // UHF K has NO factor of 2 (per-spin density, not total)
    const int aux_chunk = std::min(naux, 64);

    auto compute_K_from_B = [&](const real_t* d_C, int nocc, real_t* d_K) {
        if (nocc == 0) { workq.memset(d_K, 0, nao2 * sizeof(real_t)); return; }
        workq.memset(d_K, 0, nao2 * sizeof(real_t));
        const size_t chunk_elems = (size_t)aux_chunk * nao * nocc;
        real_t* d_X_chunk = gansu::tracked_syclMalloc<real_t>(chunk_elems, workq);
        real_t* d_X_packed_chunk = gansu::tracked_syclMalloc<real_t>(chunk_elems, workq);
        sycl::event prev;

        for (int q_start = 0; q_start < naux; q_start += aux_chunk) {
            const int actual = std::min(aux_chunk, naux - q_start);
            sycl::event e1, e2, e3;

            e1 = oneapi::mkl::blas::column_major::gemm_batch(workq,
                oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
                nocc, nao, nao,
                one, d_C, nao, 0,
                d_B + (size_t)q_start * nao2, nao, (int64_t)nao * nao,
                zero, d_X_chunk, nocc, (int64_t)nao * nocc,
                actual);

            {
                const size_t total = (size_t)actual * nao * nocc;
                const int th = 256;
                const int bl = (total + th - 1) / th;

                e2 = workq.submit([&](sycl::handler& h) {
                    h.depends_on(e1);
                    h.parallel_for(sycl::nd_range<1>(bl * th, th),
                    [=](sycl::nd_item<1> item) {
                        packThreeDimensionalTensorX(item, d_X_chunk, d_X_packed_chunk, nao, actual, nocc);
                    });
                });
            }

            e3 = oneapi::mkl::blas::column_major::gemm( workq,
                oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                nao, nao, actual * nocc,
                one, d_X_packed_chunk, actual * nocc,
                d_X_packed_chunk, actual * nocc,
                one, d_K, nao, {e2});
            prev = e3;
        }
        prev.wait();
        gansu::tracked_syclFree(d_X_chunk);
        gansu::tracked_syclFree(d_X_packed_chunk);
    };

    real_t* d_Ka = gansu::tracked_syclMalloc<real_t>(nao2, workq);
    real_t* d_Kb = gansu::tracked_syclMalloc<real_t>(nao2, workq);

    compute_K_from_B(d_coefficient_matrix_a, num_occ_a, d_Ka);
    compute_K_from_B(d_coefficient_matrix_b, num_occ_b, d_Kb);

    gansu::tracked_syclFree(d_B);

    // ========== Step 4: F = H + J - K ==========
    {
        const int th = 256;
        const int bl = (nao2 + th - 1) / th;
        workq.parallel_for(sycl::nd_range<1>(bl * th, th),
            [=](sycl::nd_item<1> item) {
                computeFockMatrix_RI_UHF_kernel(item, d_core_hamiltonian_matrix, d_J, d_Ka, d_fock_matrix_a, nao);
            });
//        computeFockMatrix_RI_UHF_kernel<<<bl, th>>>(d_core_hamiltonian_matrix, d_J, d_Ka, d_fock_matrix_a, nao);
        workq.parallel_for(sycl::nd_range<1>(bl * th, th),
            [=](sycl::nd_item<1> item) {
                computeFockMatrix_RI_UHF_kernel(item, d_core_hamiltonian_matrix, d_J, d_Kb, d_fock_matrix_b, nao);
            });
//        computeFockMatrix_RI_UHF_kernel<<<bl, th>>>(d_core_hamiltonian_matrix, d_J, d_Kb, d_fock_matrix_b, nao);
        workq.wait();
    }

    gansu::tracked_syclFree(d_J);
    gansu::tracked_syclFree(d_Ka);
    gansu::tracked_syclFree(d_Kb);
}


/// @brief Check the validity and contents of the W matrix.
/// @param label 
/// @param W_matrix 
/// @param num_basis 
void print_W_Matrix(const char* label, const real_t* W_matrix, int num_basis){
    std::cout << "=== " << label << " ===" << std::endl;
    std::cout << "[\n";
    for(int i=0; i<num_basis; i++) {
        for(int j=0; j<num_basis; j++){
            if (j == 0) std::cout <<  "  [";

            std::cout << std::right << std::setfill(' ') << std::setw(10) << std::fixed << std::setprecision(6) << W_matrix[i*num_basis + j];

            if (j != num_basis - 1) std::cout << ",";
        }
        std::cout << "]\n";
    }
    std::cout << "]\n\n";
}


/// @brief Check the validity and contents of the Gradient Matrix.
/// @param label 
/// @param grad 
/// @param num_atoms 
void printGradientMatrix(const char* label, const double* grad, int num_atoms) {
    std::cout << std::setfill(' '); 
    std::cout << "=== " << label << " ===" << std::endl;
    std::cout << "[\n";

    double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;

    for (int i = 0; i < num_atoms; ++i) {
        std::cout << "  [" 
                  << std::setw(14) << std::fixed << std::setprecision(8) << grad[3*i + 0] << ", "
                  << std::setw(14) << std::fixed << std::setprecision(8) << grad[3*i + 1] << ", "
                  << std::setw(14) << std::fixed << std::setprecision(8) << grad[3*i + 2] << " ]";
        if (i != num_atoms - 1) std::cout << ",";
        std::cout << "\n";
        sum_x += grad[3*i + 0];
        sum_y += grad[3*i + 1];
        sum_z += grad[3*i + 2];
    }
    std::cout << "]\n";

    std::cout << std::fixed << std::setprecision(8) << "(x, y, z) = (" << sum_x << ", " << sum_y << ", " << sum_z << ")" << std::endl;

    const double tol = 1e-8;
    std::cout << "Check if sums are zero: " << ((std::fabs(sum_x) < tol && std::fabs(sum_y) < tol && std::fabs(sum_z) < tol) ? "YES" : "NO") << std::endl << std::endl;
}


// 核座標微分をGPUで実装する前処理(重なり部分の係数Wの計算)
void compute_W(real_t* d_W_matrix, const real_t* d_coefficient_matrix, const real_t* d_orbital_energies, const int num_basis, const int num_electron)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        compute_W_Matrix_cpu(d_W_matrix, d_coefficient_matrix, d_orbital_energies, num_electron, num_basis);
        return;
#ifndef GANSU_CPU_ONLY
    }
    const int threads_per_block = 128;
    const int blocks = (num_basis*num_basis + threads_per_block - 1) / threads_per_block;
    sycl::queue& workq = GPUHandle::syclqueue();
        workq.parallel_for(
        sycl::nd_range<1>(blocks * threads_per_block, threads_per_block),
        [=](sycl::nd_item<1> item_ct1) {
            compute_W_Matrix_kernel(item_ct1, d_W_matrix, d_coefficient_matrix,
                                    d_orbital_energies, num_electron,
                                    num_basis);
        });
#endif
}




// 各分子積分の微分を同時に計算
void computeMolucularGradients(
    double *d_grad_total, double *d_grad_N, double *d_grad_S, double *d_grad_K,
    double *d_grad_V, double *d_grad_G, real_t *d_W_matrix,
    const std::vector<ShellTypeInfo> &shell_type_infos,
    const std::vector<ShellPairTypeInfo> &shell_pair_type_infos,
    const Atom *d_atoms, const real_t *d_density_matrix,
    const real_t *d_coefficient_matrix, const real_t *d_orbital_energies,
    const PrimitiveShell *d_primitive_shells, const real_t *d_boys_grid,
    const real_t *d_cgto_normalization_factors, const int num_atoms,
    const int num_basis, const int num_electron, const bool verbose) 
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU analytic-gradient path ===
        // We mirror the GPU dispatch but without CUDA streams or cuBLAS:
        //   - 2-electron grad: enumerate every (s0,s1,s2,s3) shell quartet and
        //     call Rys_compute_gradients_two_electron_cpu.
        //   - 1-electron grads: enumerate (s0,s1) and call the overlap/kinetic/
        //     nuclear CPU launchers.
        //   - Nuclear repulsion: a single call.
        //   - Final sum into d_grad_total via Eigen-style add.
        const int shell_type_count = shell_type_infos.size();

        // Generate shell quadruples (same ordering as GPU path).
        std::vector<std::tuple<int,int,int,int>> shell_quadruples;
        for (int a = 0; a < shell_type_count; ++a)
            for (int b = a; b < shell_type_count; ++b)
                for (int c = 0; c < shell_type_count; ++c)
                    for (int d = c; d < shell_type_count; ++d)
                        if (a < c || (a == c && b <= d))
                            shell_quadruples.emplace_back(a, b, c, d);
        std::reverse(shell_quadruples.begin(), shell_quadruples.end());

        // 2-electron gradient over every shell-type quartet.
        for (const auto& quad : shell_quadruples) {
            int s0, s1, s2, s3;
            std::tie(s0, s1, s2, s3) = quad;
            const ShellTypeInfo ss0 = shell_type_infos[s0];
            const ShellTypeInfo ss1 = shell_type_infos[s1];
            const ShellTypeInfo ss2 = shell_type_infos[s2];
            const ShellTypeInfo ss3 = shell_type_infos[s3];
            const size_t num_bra = (s0==s1) ? ss0.count*(ss0.count+1)/2 : ss0.count*ss1.count;
            const size_t num_ket = (s2==s3) ? ss2.count*(ss2.count+1)/2 : ss2.count*ss3.count;
            const size_t num_braket = ((s0==s2)&&(s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket;
            Rys_compute_gradients_two_electron_cpu(
                d_grad_G, d_density_matrix, d_primitive_shells, d_cgto_normalization_factors,
                ss0, ss1, ss2, ss3, num_braket, num_basis, d_boys_grid);
        }

        // 1-electron gradients (overlap, kinetic, nuclear) over every shell-type pair.
        for (int s0 = shell_type_count-1; s0 >= 0; s0--) {
            for (int s1 = shell_type_count-1; s1 >= s0; s1--) {
                const ShellTypeInfo ss0 = shell_type_infos[s0];
                const ShellTypeInfo ss1 = shell_type_infos[s1];
                const size_t num_pairs = (s0==s1) ? (size_t)ss0.count*(ss0.count+1)/2 : (size_t)ss0.count*ss1.count;
                compute_gradients_overlap_cpu(
                    d_grad_S, d_W_matrix, d_primitive_shells, d_cgto_normalization_factors,
                    num_basis, ss0, ss1, num_pairs);
                compute_gradients_kinetic_cpu(
                    d_grad_K, d_density_matrix, d_primitive_shells, d_cgto_normalization_factors,
                    num_basis, ss0, ss1, num_pairs);
                compute_gradients_nuclear_cpu(
                    d_grad_V, d_density_matrix, d_primitive_shells, d_cgto_normalization_factors,
                    d_atoms, num_atoms, num_basis, ss0, ss1, num_pairs, d_boys_grid);
            }
        }

        // Nuclear repulsion gradient (just A-A pairs, no streams).
        compute_nuclear_repulsion_gradient_cpu(d_grad_N, d_atoms, num_atoms);

        // Total = N + S + K + V + G  (host accumulate, no cuBLAS).
        const int n3 = 3 * num_atoms;
        for (int i = 0; i < n3; i++) {
            d_grad_total[i] = d_grad_N[i] + d_grad_S[i] + d_grad_K[i]
                            + d_grad_V[i] + d_grad_G[i];
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
#endif

//  dpct::device_ext &dev_ct1 = dpct::get_current_device();
    sycl::queue& workq = GPUHandle::syclqueue();
    // block size, thread sizeの指定
    const int threads_per_block = 128;
    const int shell_type_count = shell_type_infos.size();

    // 2電子部分の微分の前処理
    std::vector<std::tuple<int, int, int, int>> shell_quadruples;
    for (int a = 0; a < shell_type_count; ++a) {
        for (int b = a; b < shell_type_count; ++b) {
            for (int c = 0; c < shell_type_count; ++c) {
                for (int d = c; d < shell_type_count; ++d) {
                    if (a < c || (a == c && b <= d)) {
                        shell_quadruples.emplace_back(a, b, c, d);
                    }
                }
            }
        }
    }
    std::reverse(shell_quadruples.begin(), shell_quadruples.end());

    // multi streamの作成
    int stream_id = 0;
    const int num_kernels = shell_quadruples.size() + 3*((shell_type_count)*(shell_type_count+1)/2) + 1;
    std::vector<sycl::queue> streams;
    streams.reserve(num_kernels);
    for(int i=0; i<num_kernels; i++) {
        streams.emplace_back(GPUHandle::syclqueue());
    }
    

    // 2電子部分の微分
    for(const auto& quadruple: shell_quadruples) {
        int s0, s1, s2, s3;
        std::tie(s0, s1, s2, s3) = quadruple;

        const ShellTypeInfo shell_s0 = shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = shell_type_infos[s1];
        const ShellTypeInfo shell_s2 = shell_type_infos[s2];
        const ShellTypeInfo shell_s3 = shell_type_infos[s3];

        const size_t num_bra = (s0==s1) ? shell_s0.count*(shell_s0.count+1)/2 : shell_s0.count*shell_s1.count;
        const size_t num_ket = (s2==s3) ? shell_s2.count*(shell_s2.count+1)/2 : shell_s2.count*shell_s3.count;
        const size_t num_braket = ((s0==s2) && (s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket; // equal to the number of threads
        const int num_blocks = (num_braket + threads_per_block - 1) / threads_per_block; // the number of blocks

        sycl::range<1> blocks(num_blocks);
        sycl::range<1> threads(threads_per_block);

        streams[stream_id++].submit([&](sycl::handler& cgh){
            cgh.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                     [=](sycl::nd_item<1> item_ct1) {
                compute_gradients_two_electron(item_ct1,
                    d_grad_G, d_density_matrix,
                    d_primitive_shells, d_cgto_normalization_factors, shell_s0,
                    shell_s1, shell_s2, shell_s3, num_braket, num_basis, d_boys_grid);
            });
        });
    }

    // 1電子部分の微分
    for (int s0 = shell_type_count-1; s0 >= 0; s0--) {
        for (int s1 = shell_type_count-1; s1 >= s0; s1--) {
            const ShellTypeInfo shell_s0 = shell_type_infos[s0];
            const ShellTypeInfo shell_s1 = shell_type_infos[s1];

            const int num_shell_pairs = (s0==s1) ? (shell_s0.count*(shell_s0.count+1)/2) : (shell_s0.count*shell_s1.count); // the number of pairs of primitive shells = the number of threads
            const int num_blocks = (num_shell_pairs + threads_per_block - 1) / threads_per_block; // the number of blocks

            sycl::range<1> blocks(num_blocks);
            sycl::range<1> threads(threads_per_block);

            streams[stream_id++].submit([&](sycl::handler& cgh){
                cgh.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                         [=](sycl::nd_item<1> item_ct1) {
                    compute_gradients_overlap(item_ct1,
                        d_grad_S, d_W_matrix, d_primitive_shells,
                        d_cgto_normalization_factors, num_basis,
                        shell_s0, shell_s1, num_shell_pairs);
                });
            });

            streams[stream_id++].submit([&](sycl::handler& cgh){
                cgh.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                         [=](sycl::nd_item<1> item_ct1) {
                    compute_gradients_kinetic(item_ct1,
                        d_grad_K, d_density_matrix,
                        d_primitive_shells, d_cgto_normalization_factors, num_basis,
                        shell_s0, shell_s1, num_shell_pairs);
                });
            });

            streams[stream_id++].submit([&](sycl::handler& cgh){
                cgh.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                         [=](sycl::nd_item<1> item_ct1) {
                    compute_gradients_nuclear(item_ct1,
                        d_grad_V, d_density_matrix,
                        d_primitive_shells, d_cgto_normalization_factors, d_atoms,
                        num_atoms, num_basis, shell_s0, shell_s1, num_shell_pairs,
                        d_boys_grid);
                });
            });
        }
    }

    const int NR_blocks = (num_atoms * num_atoms + threads_per_block - 1) / threads_per_block;
    streams[stream_id++].parallel_for(
        sycl::nd_range<1>(NR_blocks * threads_per_block, threads_per_block),
        [=](sycl::nd_item<1> item_ct1) {
            compute_nuclear_repulsion_gradient_kernel(item_ct1, d_grad_N, d_atoms,
                                                      num_atoms);
        });


    // destory streams
    for(auto &s : streams) {
        s.wait();
    }

    // 微分の影響を合計
    const double alpha = 1.0;

    workq.memcpy(d_grad_total, d_grad_N, sizeof(double) * 3 * num_atoms).wait();

    oneapi::mkl::blas::column_major::axpy( workq, 3*num_atoms, alpha, d_grad_S, 1, d_grad_total, 1);
    oneapi::mkl::blas::column_major::axpy( workq, 3*num_atoms, alpha, d_grad_K, 1, d_grad_total, 1);
    oneapi::mkl::blas::column_major::axpy( workq, 3*num_atoms, alpha, d_grad_V, 1, d_grad_total, 1);
    oneapi::mkl::blas::column_major::axpy( workq, 3*num_atoms, alpha, d_grad_G, 1, d_grad_total, 1);
    workq.wait();
}


// エネルギー微分を計算する関数
std::vector<double> computeEnergyGradient_RHF(const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
                                const Atom* d_atoms, const real_t* d_density_matrix, const real_t* d_coefficient_matrix, const real_t* d_orbital_energies,
                                const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors,
                                const int num_atoms, const int num_basis, const int num_electron, const bool verbose)
{
    sycl::queue& workq = GPUHandle::syclqueue();
    const int n = 3*num_atoms;
    const size_t wmat_bytes = num_basis * num_basis * sizeof(real_t);
    const size_t gradients_bytes = n * sizeof(double);

    // Working buffers (host or device depending on gpu_available()).
    real_t* d_W_matrix = nullptr;
    double* d_grad_N = nullptr;
    double* d_grad_S = nullptr;
    double* d_grad_K = nullptr;
    double* d_grad_V = nullptr;
    double* d_grad_G = nullptr;
    double* d_grad_total = nullptr;

    d_W_matrix   = tracked_syclMalloc<real_t>(num_basis * num_basis, workq);
    d_grad_N     = tracked_syclMalloc<double>(3 * num_atoms, workq);
    d_grad_S     = tracked_syclMalloc<double>(3 * num_atoms, workq);
    d_grad_K     = tracked_syclMalloc<double>(3 * num_atoms, workq);
    d_grad_V     = tracked_syclMalloc<double>(3 * num_atoms, workq);
    d_grad_G     = tracked_syclMalloc<double>(3 * num_atoms, workq);
    d_grad_total = tracked_syclMalloc<double>(3 * num_atoms, workq);

    workq.memset(d_W_matrix, 0, wmat_bytes);
    workq.memset(d_grad_N, 0, gradients_bytes);
    workq.memset(d_grad_S, 0, gradients_bytes);
    workq.memset(d_grad_K, 0, gradients_bytes);
    workq.memset(d_grad_V, 0, gradients_bytes);
    workq.memset(d_grad_G, 0, gradients_bytes);
    workq.memset(d_grad_total, 0, gradients_bytes);

    workq.wait();
#ifndef GANSU_CPU_ONLY
    if (gpu_available()) {
        // GPU only: bump device stack so the recursive Et helpers fit.
        size_t stackSize = 64 * 1024;
//        cudaDeviceSetLimit(cudaLimitStackSize, stackSize);
    }
#endif

    // Overlap weighting matrix (W) precomputation — branches inside on gpu_available().
    compute_W(d_W_matrix, d_coefficient_matrix, d_orbital_energies, num_basis, num_electron);

    // 1- and 2-electron gradient — branches inside on gpu_available().
    computeMolucularGradients(d_grad_total, d_grad_N, d_grad_S, d_grad_K, d_grad_V, d_grad_G, d_W_matrix,
                              shell_type_infos, shell_pair_type_infos, d_atoms,
                              d_density_matrix, d_coefficient_matrix, d_orbital_energies, d_primitive_shells,
                              d_boys_grid, d_cgto_normalization_factors, num_atoms, num_basis, num_electron, verbose);

/*                              
    // CPU側へ結果コピー
    workq.memcpy(grad_total, d_grad_total, gradients_bytes).wait();

    // ---- std::vector に詰め替え ----
    std::vector<double> gradient(grad_total, grad_total + n);
*/
    // Copy back into a std::vector.  In CPU mode this is a memcpy via the
    // gansu_memcpy stub; in GPU mode it's a real DeviceToHost copy.
    std::vector<double> gradient(n);
    workq.memcpy(gradient.data(), d_grad_total, gradients_bytes).wait();

    tracked_syclFree(d_W_matrix);
    tracked_syclFree(d_grad_N);
    tracked_syclFree(d_grad_S);
    tracked_syclFree(d_grad_K);
    tracked_syclFree(d_grad_V);
    tracked_syclFree(d_grad_G);
    tracked_syclFree(d_grad_total);

    return gradient;
}
// Generalized gradient: separate densities for 1-electron (kinetic+nuclear), overlap (W), and 2-electron terms.
std::vector<double> computeEnergyGradient_general(
    const std::vector<ShellTypeInfo>& shell_type_infos, const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const Atom* d_atoms,
    const real_t* d_density_1el, const real_t* d_W_matrix_ext, const real_t* d_density_2el,
    const PrimitiveShell* d_primitive_shells, const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors,
    const int num_atoms, const int num_basis, const bool verbose,
    const real_t* d_gamma_4idx)
{
    sycl::queue& workq = GPUHandle::syclqueue();
    const int n = 3 * num_atoms;
    const size_t gradients_bytes = n * sizeof(double);

#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU analytic-gradient path (separated densities, optional 4-index 2-PDM) ===
        std::vector<double> grad_N(n, 0.0), grad_S(n, 0.0), grad_K(n, 0.0),
                            grad_V(n, 0.0), grad_G(n, 0.0);
        const int shell_type_count = shell_type_infos.size();

        // Shell quadruples in the same canonical order as the GPU path.
        std::vector<std::tuple<int,int,int,int>> shell_quadruples;
        for (int a = 0; a < shell_type_count; ++a)
            for (int b = a; b < shell_type_count; ++b)
                for (int c = 0; c < shell_type_count; ++c)
                    for (int d = c; d < shell_type_count; ++d)
                        if (a < c || (a == c && b <= d))
                            shell_quadruples.emplace_back(a, b, c, d);
        std::reverse(shell_quadruples.begin(), shell_quadruples.end());

        // 2-electron derivative — pick 2pdm or plain RHF flavour.
        for (const auto& quad : shell_quadruples) {
            int s0, s1, s2, s3;
            std::tie(s0, s1, s2, s3) = quad;
            const ShellTypeInfo ss0 = shell_type_infos[s0];
            const ShellTypeInfo ss1 = shell_type_infos[s1];
            const ShellTypeInfo ss2 = shell_type_infos[s2];
            const ShellTypeInfo ss3 = shell_type_infos[s3];
            const size_t num_bra = (s0==s1) ? ss0.count*(ss0.count+1)/2 : ss0.count*ss1.count;
            const size_t num_ket = (s2==s3) ? ss2.count*(ss2.count+1)/2 : ss2.count*ss3.count;
            const size_t num_braket = ((s0==s2)&&(s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket;
            if (d_gamma_4idx != nullptr) {
                Rys_compute_gradients_two_electron_2pdm_cpu(
                    grad_G.data(), d_density_2el, d_primitive_shells, d_cgto_normalization_factors,
                    ss0, ss1, ss2, ss3, num_braket, num_basis, d_boys_grid, d_gamma_4idx);
            } else {
                Rys_compute_gradients_two_electron_cpu(
                    grad_G.data(), d_density_2el, d_primitive_shells, d_cgto_normalization_factors,
                    ss0, ss1, ss2, ss3, num_braket, num_basis, d_boys_grid);
            }
        }

        // 1-electron derivatives.
        for (int s0 = shell_type_count-1; s0 >= 0; s0--) {
            for (int s1 = shell_type_count-1; s1 >= s0; s1--) {
                const ShellTypeInfo ss0 = shell_type_infos[s0];
                const ShellTypeInfo ss1 = shell_type_infos[s1];
                const size_t num_pairs = (s0==s1) ? (size_t)ss0.count*(ss0.count+1)/2 : (size_t)ss0.count*ss1.count;
                compute_gradients_overlap_cpu(
                    grad_S.data(), d_W_matrix_ext, d_primitive_shells, d_cgto_normalization_factors,
                    num_basis, ss0, ss1, num_pairs);
                compute_gradients_kinetic_cpu(
                    grad_K.data(), d_density_1el, d_primitive_shells, d_cgto_normalization_factors,
                    num_basis, ss0, ss1, num_pairs);
                compute_gradients_nuclear_cpu(
                    grad_V.data(), d_density_1el, d_primitive_shells, d_cgto_normalization_factors,
                    d_atoms, num_atoms, num_basis, ss0, ss1, num_pairs, d_boys_grid);
            }
        }

        compute_nuclear_repulsion_gradient_cpu(grad_N.data(), d_atoms, num_atoms);

        std::vector<double> total(n);
        for (int i = 0; i < n; i++) {
            total[i] = grad_N[i] + grad_S[i] + grad_K[i] + grad_V[i] + grad_G[i];
        }
        return total;
#ifndef GANSU_CPU_ONLY
    }
#endif
 
    double* grad_total = sycl::malloc_host<double>(n, workq);

    double* d_grad_N     = sycl::malloc_device<double>(n, workq);
    double* d_grad_S     = sycl::malloc_device<double>(n, workq);
    double* d_grad_K     = sycl::malloc_device<double>(n, workq);
    double* d_grad_V     = sycl::malloc_device<double>(n, workq);
    double* d_grad_G     = sycl::malloc_device<double>(n, workq);
    double* d_grad_total = sycl::malloc_device<double>(n, workq);

    workq.memset(d_grad_N,     0, gradients_bytes);
    workq.memset(d_grad_S,     0, gradients_bytes);
    workq.memset(d_grad_K,     0, gradients_bytes);
    workq.memset(d_grad_V,     0, gradients_bytes);
    workq.memset(d_grad_G,     0, gradients_bytes);
    workq.memset(d_grad_total, 0, gradients_bytes);

    size_t stackSize = 64 * 1024;
//    cudaDeviceSetLimit(cudaLimitStackSize, stackSize);

    // Same kernel dispatch as computeMolucularGradients, but with separate densities:
    // - ERI derivative uses d_density_2el
    // - Kinetic/Nuclear uses d_density_1el
    // - Overlap uses d_W_matrix_ext
    const int threads_per_block = 128;
    const int shell_type_count = shell_type_infos.size();

    std::vector<std::tuple<int, int, int, int>> shell_quadruples;
    for (int a = 0; a < shell_type_count; ++a)
        for (int b = a; b < shell_type_count; ++b)
            for (int c = 0; c < shell_type_count; ++c)
                for (int d = c; d < shell_type_count; ++d)
                    if (a < c || (a == c && b <= d))
                        shell_quadruples.emplace_back(a, b, c, d);
    std::reverse(shell_quadruples.begin(), shell_quadruples.end());
/*
    int stream_id = 0;
    const int num_kernels = shell_quadruples.size() + 3*((shell_type_count)*(shell_type_count+1)/2) + 1;
    std::vector<cudaStream_t> streams(num_kernels);
    for (int i = 0; i < num_kernels; i++) cudaStreamCreate(&streams[i]);
*/

    // 2-electron derivatives (uses d_density_2el, optionally with 4-index 2-PDM correction)
    for (const auto& quadruple : shell_quadruples) {
        int s0, s1, s2, s3;
        std::tie(s0, s1, s2, s3) = quadruple;
        const ShellTypeInfo shell_s0 = shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = shell_type_infos[s1];
        const ShellTypeInfo shell_s2 = shell_type_infos[s2];
        const ShellTypeInfo shell_s3 = shell_type_infos[s3];
        const size_t num_bra = (s0==s1) ? shell_s0.count*(shell_s0.count+1)/2 : shell_s0.count*shell_s1.count;
        const size_t num_ket = (s2==s3) ? shell_s2.count*(shell_s2.count+1)/2 : shell_s2.count*shell_s3.count;
        const size_t num_braket = ((s0==s2)&&(s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket;
        const int num_blocks = (num_braket + threads_per_block - 1) / threads_per_block;
        if (d_gamma_4idx != nullptr) {
            workq.parallel_for(
                sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                [=](sycl::nd_item<1> item) {
                    Rys_compute_gradients_two_electron_2pdm(item,
                        d_grad_G, d_density_2el, d_primitive_shells, d_cgto_normalization_factors,
                        shell_s0, shell_s1, shell_s2, shell_s3, num_braket, num_basis, d_boys_grid, d_gamma_4idx);
            });
//            get_compute_gradients_repulsion_2pdm()<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(
//                d_grad_G, d_density_2el, d_primitive_shells, d_cgto_normalization_factors,
//                shell_s0, shell_s1, shell_s2, shell_s3, num_braket, num_basis, d_boys_grid, d_gamma_4idx);
        } else {
            workq.parallel_for(
                sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                [=](sycl::nd_item<1> item) {
                    Rys_compute_gradients_two_electron(item,
                        d_grad_G, d_density_2el, d_primitive_shells, d_cgto_normalization_factors,
                        shell_s0, shell_s1, shell_s2, shell_s3, num_braket, num_basis, d_boys_grid);
            });
//            get_compute_gradients_repulsion()<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(
//                d_grad_G, d_density_2el, d_primitive_shells, d_cgto_normalization_factors,
//                shell_s0, shell_s1, shell_s2, shell_s3, num_braket, num_basis, d_boys_grid);
        }
    }

    // 1-electron derivatives (overlap uses W, kinetic/nuclear use d_density_1el)
    for (int s0 = shell_type_count-1; s0 >= 0; s0--) {
        for (int s1 = shell_type_count-1; s1 >= s0; s1--) {
            const ShellTypeInfo shell_s0 = shell_type_infos[s0];
            const ShellTypeInfo shell_s1 = shell_type_infos[s1];
            const int num_shell_pairs = (s0==s1) ? (shell_s0.count*(shell_s0.count+1)/2) : (shell_s0.count*shell_s1.count);
            const int num_blocks = (num_shell_pairs + threads_per_block - 1) / threads_per_block;
            workq.parallel_for(
                sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                [=](sycl::nd_item<1> item) {
                    compute_gradients_overlap(item,
                        d_grad_S, d_W_matrix_ext, d_primitive_shells, d_cgto_normalization_factors,
                        num_basis, shell_s0, shell_s1, num_shell_pairs);
            });
            workq.parallel_for(
                sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                [=](sycl::nd_item<1> item) {
                    compute_gradients_kinetic(item,
                        d_grad_K, d_density_1el, d_primitive_shells, d_cgto_normalization_factors,
                        num_basis, shell_s0, shell_s1, num_shell_pairs);
            });
            workq.parallel_for(
                sycl::nd_range<1>(num_blocks * threads_per_block, threads_per_block),
                [=](sycl::nd_item<1> item) {
                    compute_gradients_nuclear(item,
                        d_grad_V, d_density_1el, d_primitive_shells, d_cgto_normalization_factors,
                        d_atoms, num_atoms, num_basis, shell_s0, shell_s1, num_shell_pairs, d_boys_grid);
            });
//            get_compute_gradients_overlap()<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(
//                d_grad_S, d_W_matrix_ext, d_primitive_shells, d_cgto_normalization_factors, num_basis, shell_s0, shell_s1, num_shell_pairs);
//            get_compute_gradients_kinetic()<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(
//                d_grad_K, d_density_1el, d_primitive_shells, d_cgto_normalization_factors, num_basis, shell_s0, shell_s1, num_shell_pairs);
//            get_compute_gradients_nuclear()<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(
//                d_grad_V, d_density_1el, d_primitive_shells, d_cgto_normalization_factors, d_atoms, num_atoms, num_basis, shell_s0, shell_s1, num_shell_pairs, d_boys_grid);
        }
    }

    const int NR_blocks = (num_atoms * num_atoms + threads_per_block - 1) / threads_per_block;
    workq.parallel_for(
        sycl::nd_range<1>(NR_blocks * threads_per_block, threads_per_block),
        [=](sycl::nd_item<1> item) {
            compute_nuclear_repulsion_gradient_kernel(item, d_grad_N, d_atoms, num_atoms);
    });
//    compute_nuclear_repulsion_gradient_kernel<<<NR_blocks, threads_per_block, 0, streams[stream_id]>>>(d_grad_N, d_atoms, num_atoms);

    workq.wait();
//    cudaDeviceSynchronize();
//    for (int i = 0; i < num_kernels; i++) cudaStreamDestroy(streams[i]);

//    cublasHandle_t handle;
//    cublasCreate(&handle);
    const double alpha = 1.0;
    workq.memcpy(d_grad_total, d_grad_N, gradients_bytes).wait();
    oneapi::mkl::blas::column_major::axpy(workq, n, alpha, d_grad_S, 1, d_grad_total, 1);
    oneapi::mkl::blas::column_major::axpy(workq, n, alpha, d_grad_K, 1, d_grad_total, 1);
    oneapi::mkl::blas::column_major::axpy(workq, n, alpha, d_grad_V, 1, d_grad_total, 1);
    oneapi::mkl::blas::column_major::axpy(workq, n, alpha, d_grad_G, 1, d_grad_total, 1);
//    cublasDaxpy(handle, n, &alpha, d_grad_S, 1, d_grad_total, 1);
//    cublasDaxpy(handle, n, &alpha, d_grad_K, 1, d_grad_total, 1);
//    cublasDaxpy(handle, n, &alpha, d_grad_V, 1, d_grad_total, 1);
//    cublasDaxpy(handle, n, &alpha, d_grad_G, 1, d_grad_total, 1);
//    cublasDestroy(handle);
    workq.wait();

    workq.memcpy(grad_total, d_grad_total, gradients_bytes).wait();
    std::vector<double> gradient(grad_total, grad_total + n);

    sycl::free(d_grad_N, workq); sycl::free(d_grad_S, workq); sycl::free(d_grad_K, workq);
    sycl::free(d_grad_V, workq); sycl::free(d_grad_G, workq); sycl::free(d_grad_total, workq);
    sycl::free(grad_total, workq);

    return gradient;
}


 // UHF版: 各分子積分の微分を同時に計算
void computeMolucularGradients_UHF(
    double *d_grad_total, double *d_grad_N, double *d_grad_S, double *d_grad_K,
    double *d_grad_V, double *d_grad_G,
    real_t *d_W_total, const real_t *d_D_total,
    const std::vector<ShellTypeInfo> &shell_type_infos,
    const std::vector<ShellPairTypeInfo> &shell_pair_type_infos,
    const Atom *d_atoms,
    const real_t *d_density_matrix_a, const real_t *d_density_matrix_b,
    const PrimitiveShell *d_primitive_shells,
    const real_t *d_boys_grid,
    const real_t *d_cgto_normalization_factors,
    const int num_atoms, const int num_basis, const bool verbose)
{
#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU analytic-gradient path (UHF) ===
        const int shell_type_count = shell_type_infos.size();

        std::vector<std::tuple<int,int,int,int>> shell_quadruples;
        for (int a = 0; a < shell_type_count; ++a)
            for (int b = a; b < shell_type_count; ++b)
                for (int c = 0; c < shell_type_count; ++c)
                    for (int d = c; d < shell_type_count; ++d)
                        if (a < c || (a == c && b <= d))
                            shell_quadruples.emplace_back(a, b, c, d);
        std::reverse(shell_quadruples.begin(), shell_quadruples.end());

        for (const auto& quad : shell_quadruples) {
            int s0, s1, s2, s3;
            std::tie(s0, s1, s2, s3) = quad;
            const ShellTypeInfo ss0 = shell_type_infos[s0];
            const ShellTypeInfo ss1 = shell_type_infos[s1];
            const ShellTypeInfo ss2 = shell_type_infos[s2];
            const ShellTypeInfo ss3 = shell_type_infos[s3];
            const size_t num_bra = (s0==s1) ? ss0.count*(ss0.count+1)/2 : ss0.count*ss1.count;
            const size_t num_ket = (s2==s3) ? ss2.count*(ss2.count+1)/2 : ss2.count*ss3.count;
            const size_t num_braket = ((s0==s2)&&(s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket;
            Rys_compute_gradients_two_electron_uhf_cpu(
                d_grad_G, d_density_matrix_a, d_density_matrix_b,
                d_primitive_shells, d_cgto_normalization_factors,
                ss0, ss1, ss2, ss3, num_braket, num_basis, d_boys_grid);
        }

        for (int s0 = shell_type_count-1; s0 >= 0; s0--) {
            for (int s1 = shell_type_count-1; s1 >= s0; s1--) {
                const ShellTypeInfo ss0 = shell_type_infos[s0];
                const ShellTypeInfo ss1 = shell_type_infos[s1];
                const size_t num_pairs = (s0==s1) ? (size_t)ss0.count*(ss0.count+1)/2 : (size_t)ss0.count*ss1.count;
                compute_gradients_overlap_cpu(
                    d_grad_S, d_W_total, d_primitive_shells, d_cgto_normalization_factors,
                    num_basis, ss0, ss1, num_pairs);
                compute_gradients_kinetic_cpu(
                    d_grad_K, d_D_total, d_primitive_shells, d_cgto_normalization_factors,
                    num_basis, ss0, ss1, num_pairs);
                compute_gradients_nuclear_cpu(
                    d_grad_V, d_D_total, d_primitive_shells, d_cgto_normalization_factors,
                    d_atoms, num_atoms, num_basis, ss0, ss1, num_pairs, d_boys_grid);
            }
        }

        compute_nuclear_repulsion_gradient_cpu(d_grad_N, d_atoms, num_atoms);

        const int n3 = 3 * num_atoms;
        for (int i = 0; i < n3; i++) {
            d_grad_total[i] = d_grad_N[i] + d_grad_S[i] + d_grad_K[i]
                            + d_grad_V[i] + d_grad_G[i];
        }
        return;
#ifndef GANSU_CPU_ONLY
    }
#endif

    sycl::queue &workq = GPUHandle::syclqueue();

    const int threads_per_block = 128;
    const int shell_type_count  = shell_type_infos.size();

    // ---- 2電子部分の前処理 ----
    std::vector<std::tuple<int,int,int,int>> shell_quadruples;
    for (int a = 0; a < shell_type_count; ++a) {
        for (int b = a; b < shell_type_count; ++b) {
            for (int c = 0; c < shell_type_count; ++c) {
                for (int d = c; d < shell_type_count; ++d) {
                    if (a < c || (a == c && b <= d)) {
                        shell_quadruples.emplace_back(a, b, c, d);
                    }
                }
            }
        }
    }
    std::reverse(shell_quadruples.begin(), shell_quadruples.end());

    // ---- multi stream 相当 queue 群 ----
    int stream_id = 0;
    const int num_kernels =
        static_cast<int>(shell_quadruples.size()) +
        3 * (shell_type_count * (shell_type_count + 1) / 2) +
        1;

    std::vector<sycl::queue> streams;
    streams.reserve(num_kernels);
    for (int i = 0; i < num_kernels; ++i) {
        streams.emplace_back(GPUHandle::syclqueue());
    }

    // ---- 2電子部分 (UHF: α/β 密度行列を別々に渡す) ----
    for (const auto &quadruple : shell_quadruples) {
        int s0, s1, s2, s3;
        std::tie(s0, s1, s2, s3) = quadruple;

        const ShellTypeInfo shell_s0 = shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = shell_type_infos[s1];
        const ShellTypeInfo shell_s2 = shell_type_infos[s2];
        const ShellTypeInfo shell_s3 = shell_type_infos[s3];

        const size_t num_bra = (s0 == s1)
            ? shell_s0.count * (shell_s0.count + 1) / 2
            : shell_s0.count * shell_s1.count;
        const size_t num_ket = (s2 == s3)
            ? shell_s2.count * (shell_s2.count + 1) / 2
            : shell_s2.count * shell_s3.count;
        const size_t num_braket =
            ((s0 == s2) && (s1 == s3))
                ? num_bra * (num_bra + 1) / 2
                : num_bra * num_ket;
        const int num_blocks =
            (static_cast<int>(num_braket) + threads_per_block - 1) /
            threads_per_block;

        sycl::range<1> blocks(num_blocks);
        sycl::range<1> threads(threads_per_block);

        streams[stream_id++].submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<1>(blocks * threads, threads),
                [=](sycl::nd_item<1> item_ct1) {
                    compute_gradients_two_electron_uhf(
                        item_ct1,
                        d_grad_G,
                        d_density_matrix_a,
                        d_density_matrix_b,
                        d_primitive_shells,
                        d_cgto_normalization_factors,
                        shell_s0, shell_s1, shell_s2, shell_s3,
                        num_braket,
                        num_basis,
                        d_boys_grid);
                });
        });
    }

    // ---- 1電子部分 (RHF カーネルを D_total, W_total で再利用) ----
    for (int s0 = shell_type_count - 1; s0 >= 0; --s0) {
        for (int s1 = shell_type_count - 1; s1 >= s0; --s1) {
            const ShellTypeInfo shell_s0 = shell_type_infos[s0];
            const ShellTypeInfo shell_s1 = shell_type_infos[s1];

            const int num_shell_pairs =
                (s0 == s1)
                    ? (shell_s0.count * (shell_s0.count + 1) / 2)
                    : (shell_s0.count * shell_s1.count);
            const int num_blocks =
                (num_shell_pairs + threads_per_block - 1) /
                threads_per_block;

            sycl::range<1> blocks(num_blocks);
            sycl::range<1> threads(threads_per_block);

            // overlap (W_total)
            streams[stream_id++].submit([&](sycl::handler &cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(blocks * threads, threads),
                    [=](sycl::nd_item<1> item_ct1) {
                        compute_gradients_overlap(
                            item_ct1,
                            d_grad_S,
                            d_W_total,
                            d_primitive_shells,
                            d_cgto_normalization_factors,
                            num_basis,
                            shell_s0, shell_s1,
                            num_shell_pairs);
                    });
            });

            // kinetic (D_total)
            streams[stream_id++].submit([&](sycl::handler &cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(blocks * threads, threads),
                    [=](sycl::nd_item<1> item_ct1) {
                        compute_gradients_kinetic(
                            item_ct1,
                            d_grad_K,
                            d_D_total,
                            d_primitive_shells,
                            d_cgto_normalization_factors,
                            num_basis,
                            shell_s0, shell_s1,
                            num_shell_pairs);
                    });
            });

            // nuclear (D_total)
            streams[stream_id++].submit([&](sycl::handler &cgh) {
                cgh.parallel_for(
                    sycl::nd_range<1>(blocks * threads, threads),
                    [=](sycl::nd_item<1> item_ct1) {
                        compute_gradients_nuclear(
                            item_ct1,
                            d_grad_V,
                            d_D_total,
                            d_primitive_shells,
                            d_cgto_normalization_factors,
                            d_atoms,
                            num_atoms,
                            num_basis,
                            shell_s0, shell_s1,
                            num_shell_pairs,
                            d_boys_grid);
                    });
            });
        }
    }

    // ---- 核間反発 ----
    const int NR_blocks =
        (num_atoms * num_atoms + threads_per_block - 1) /
        threads_per_block;

    streams[stream_id++].submit([&](sycl::handler &cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(NR_blocks * threads_per_block,
                              threads_per_block),
            [=](sycl::nd_item<1> item_ct1) {
                compute_nuclear_repulsion_gradient_kernel(
                    item_ct1,
                    d_grad_N,
                    d_atoms,
                    num_atoms);
            });
    });

    // ---- 全 stream 完了待ち（cudaDeviceSynchronize 相当）----
    for (auto &s : streams) {
        s.wait();
    }

    // ---- 微分の影響を合計（cuBLAS → oneMKL）----
    const int n      = 3 * num_atoms;
    const double alpha = 1.0;

    workq.memcpy(d_grad_total, d_grad_N, sizeof(double) * n).wait();

    oneapi::mkl::blas::column_major::axpy( workq, n, alpha, d_grad_S, 1, d_grad_total, 1);
    oneapi::mkl::blas::column_major::axpy( workq, n, alpha, d_grad_K, 1, d_grad_total, 1);
    oneapi::mkl::blas::column_major::axpy( workq, n, alpha, d_grad_V, 1, d_grad_total, 1);
    oneapi::mkl::blas::column_major::axpy( workq, n, alpha, d_grad_G, 1, d_grad_total, 1);

    workq.wait();
}


std::vector<double> computeEnergyGradient_UHF(
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const Atom* d_atoms,
    const real_t* d_density_matrix_a, const real_t* d_density_matrix_b,
    const real_t* d_coefficient_matrix_a, const real_t* d_coefficient_matrix_b,
    const real_t* d_orbital_energies_a, const real_t* d_orbital_energies_b,
    const PrimitiveShell* d_primitive_shells,
    const real_t* d_boys_grid, const real_t* d_cgto_normalization_factors,
    const int num_atoms, const int num_basis,
    const int num_alpha, const int num_beta,
    const bool verbose)
{
    sycl::queue& workq = GPUHandle::syclqueue();

    const int n = 3 * num_atoms;
    const size_t mat_elems       = static_cast<size_t>(num_basis) * num_basis;
    const size_t mat_bytes       = mat_elems * sizeof(real_t);
    const size_t gradients_bytes = static_cast<size_t>(n) * sizeof(double);
/*
    // CPU pinned
    double* grad_total = sycl::malloc_host<double>(n, workq);
*/
    // GPU
    // Working buffers (host or device depending on gpu_available()).
    real_t* d_W_a      = tracked_syclMalloc<real_t>(mat_elems, workq);
    real_t* d_W_b      = tracked_syclMalloc<real_t>(mat_elems, workq);
    real_t* d_W_total  = tracked_syclMalloc<real_t>(mat_elems, workq);
    real_t* d_D_total  = tracked_syclMalloc<real_t>(mat_elems, workq);
    double* d_grad_N   = tracked_syclMalloc<double>(n, workq);
    double* d_grad_S   = tracked_syclMalloc<double>(n, workq);
    double* d_grad_K   = tracked_syclMalloc<double>(n, workq);
    double* d_grad_V   = tracked_syclMalloc<double>(n, workq);
    double* d_grad_G   = tracked_syclMalloc<double>(n, workq);
    double* d_grad_total = tracked_syclMalloc<double>(n, workq);

    workq.memset(d_W_a,     0, mat_bytes);
    workq.memset(d_W_b,     0, mat_bytes);
    workq.memset(d_W_total, 0, mat_bytes);
    workq.memset(d_D_total, 0, mat_bytes);
    workq.memset(d_grad_N,  0, gradients_bytes);
    workq.memset(d_grad_S,  0, gradients_bytes);
    workq.memset(d_grad_K,  0, gradients_bytes);
    workq.memset(d_grad_V,  0, gradients_bytes);
    workq.memset(d_grad_G,  0, gradients_bytes);
    workq.memset(d_grad_total,0, gradients_bytes);
    workq.wait();

    // D_total = Da + Db.  cublas on GPU, plain loop on CPU.
#ifndef GANSU_CPU_ONLY
    if (gpu_available()) {
        workq.memcpy(d_D_total, d_density_matrix_a, mat_bytes).wait();
        workq.parallel_for(sycl::range<1>(mat_elems), [=](sycl::id<1> idx) {
            auto i = idx[0];
            d_D_total[i] += d_density_matrix_b[i];
        });
    } else
#endif
    {
        const size_t N2 = (size_t)num_basis * num_basis;
        for (size_t k = 0; k < N2; k++) {
            d_D_total[k] = d_density_matrix_a[k] + d_density_matrix_b[k];
        }
    }

    // W_a, W_b — branches inside compute_W on gpu_available().
    compute_W(d_W_a, d_coefficient_matrix_a, d_orbital_energies_a, num_basis, 2 * num_alpha);
    compute_W(d_W_b, d_coefficient_matrix_b, d_orbital_energies_b, num_basis, 2 * num_beta);

    // W_total = 0.5 * (W_a + W_b).
#ifndef GANSU_CPU_ONLY
    if (gpu_available()) {
        workq.memcpy(d_W_total, d_W_a, mat_bytes).wait();
        workq.parallel_for(sycl::range<1>(mat_elems), [=](sycl::id<1> idx) {
            auto i = idx[0];
            d_W_total[i] = static_cast<real_t>(0.5) * d_W_total[i]
                         + static_cast<real_t>(0.5) * d_W_b[i];
        });
    } else
#endif
    {
        const size_t N2 = (size_t)num_basis * num_basis;
        for (size_t k = 0; k < N2; k++) {
            d_W_total[k] = 0.5 * (d_W_a[k] + d_W_b[k]);
        }
    }

    // 各分子積分の微分を同時に計算 — branches inside on gpu_available().
    computeMolucularGradients_UHF(
        d_grad_total, d_grad_N, d_grad_S, d_grad_K, d_grad_V, d_grad_G,
        d_W_total, d_D_total,
        shell_type_infos, shell_pair_type_infos, d_atoms,
        d_density_matrix_a, d_density_matrix_b,
        d_primitive_shells, d_boys_grid, d_cgto_normalization_factors,
        num_atoms, num_basis, verbose);

    std::vector<double> gradient(n);
    workq.memcpy(gradient.data(), d_grad_total, gradients_bytes).wait();

    // free
    tracked_syclFree(d_W_a);
    tracked_syclFree(d_W_b);
    tracked_syclFree(d_W_total);
    tracked_syclFree(d_D_total);
    tracked_syclFree(d_grad_N);
    tracked_syclFree(d_grad_S);
    tracked_syclFree(d_grad_K);
    tracked_syclFree(d_grad_V);
    tracked_syclFree(d_grad_G);
    tracked_syclFree(d_grad_total);

    return gradient;
}



void compute_RI_Direct_Z_matrix(
    const std::vector<ShellTypeInfo>& shell_type_infos, 
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, 
    const PrimitiveShell* d_primitive_shells, 
    const real_t* d_cgto_normalization_factors, 
    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos, 
    const PrimitiveShell* d_auxiliary_primitive_shells, 
    const real_t* d_auxiliary_cgto_normalization_factors, 
    real_t* d_Z, 
    const real_t* d_C,
    const real_t* d_L_inv,
    const size_t2* d_primitive_shell_pair_indices,
    const int num_basis,
    const int num_auxiliary_basis,
    const real_t* d_boys_grid,
    const double schwarz_screening_threshold, 
    const real_t* d_schwarz_upper_bound_factors,
    const real_t* d_auxiliary_schwarz_upper_bound_factors,
    int iter,
    const bool verbose)
{
const int threads_per_block = 128;
    const int shell_type_count = shell_type_infos.size();
    const int auxiliary_shell_type_count = auxiliary_shell_type_infos.size();


    // Call the kernel functions from (ss|s),... (e.g. (ss|s), (ss|p), (sp|s), (sp|p), (pp|s), (pp|p) for s and p shells)

    // list shell-triples for sorted shell-type (s0, s1, s2)
    std::vector<std::tuple<int, int, int>> shell_triples;
    for (int a = 0; a < shell_type_count; ++a) {
        for (int b = a; b < shell_type_count; ++b) {
            for (int c = 0; c < auxiliary_shell_type_count; ++c) {
                shell_triples.emplace_back(a, b, c);
            }
        }
    }
    // sort by sum (a + b + c) in descending order
    std::sort(shell_triples.begin(), shell_triples.end(),
        [](const auto& lhs, const auto& rhs) {
            int sum_lhs = std::get<0>(lhs) + std::get<1>(lhs) + std::get<2>(lhs);
            int sum_rhs = std::get<0>(rhs) + std::get<1>(rhs) + std::get<2>(rhs);
            return sum_lhs > sum_rhs;  // 降順
        });


    // make multi stream
    const int num_kernels = shell_triples.size();
//    std::vector<cudaStream_t> streams(num_kernels);
    std::vector<sycl::queue> streams;
    streams.reserve(num_kernels);
    for(int i=0; i<num_kernels; i++) {
        streams.emplace_back(GPUHandle::syclqueue());
    }
    

    // for-loop for sorted shell-type (s0, s1, s2, s3)
    int stream_id = 0;
    for(const auto& triple: shell_triples) {
        int s0, s1, s2;
        std::tie(s0, s1, s2) = triple;

        const ShellTypeInfo shell_s0 = shell_type_infos[s0];
        const ShellTypeInfo shell_s1 = shell_type_infos[s1];
        const ShellTypeInfo shell_s2 = auxiliary_shell_type_infos[s2];

        const int num_tasks = ( (s0==s1) ? (shell_s0.count*(shell_s0.count+1)/2) : (shell_s0.count*shell_s1.count) ) * shell_s2.count; // the number of pairs of primitive shells = the number of threads
        const int num_blocks = (num_tasks + threads_per_block - 1) / threads_per_block; // the number of blocks
        const size_t start_index = shell_pair_type_infos[calcIdx_triangular_(s0, s1, shell_type_count)].start_index;

        sycl::range<1> blocks(num_blocks);
        sycl::range<1> threads(threads_per_block);

//        compute_RI_Direct_Z_kernel<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(d_Z, d_C, d_L_inv, d_primitive_shells, d_auxiliary_primitive_shells, d_cgto_normalization_factors, d_auxiliary_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, num_tasks, num_basis, &d_primitive_shell_pair_indices[shell_pair_type_infos[calcIdx_triangular_(s0, s1, shell_type_count)].start_index], &d_schwarz_upper_bound_factors[shell_pair_type_infos[calcIdx_triangular_(s0, s1, shell_type_count)].start_index], d_auxiliary_schwarz_upper_bound_factors, schwarz_screening_threshold, num_auxiliary_basis, iter, d_boys_grid);
        streams[stream_id].submit([&](sycl::handler& cgh){

            auto d_pshell = d_primitive_shells;
            auto d_pshell_aux = d_auxiliary_primitive_shells;
            auto d_pair_indices       = &d_primitive_shell_pair_indices[start_index];
            auto d_schwarz_factors    = &d_schwarz_upper_bound_factors[start_index];

            cgh.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                     [=](sycl::nd_item<1> item_ct1) {
                compute_RI_Direct_Z_kernel(item_ct1,
                    d_Z, d_C, d_L_inv, d_pshell, d_pshell_aux, d_cgto_normalization_factors,
                    d_auxiliary_cgto_normalization_factors, shell_s0, shell_s1, shell_s2, num_tasks, num_basis,
                    d_pair_indices, d_schwarz_factors,
                    d_auxiliary_schwarz_upper_bound_factors, schwarz_screening_threshold, num_auxiliary_basis, iter, d_boys_grid);
            });
        });
    }

    // syncronize streams
    for (int i = 0; i <num_kernels ; i++) {
        streams[i].wait();
    }
/*
    cudaDeviceSynchronize();

    // destory streams
    for (int i = 0; i < num_kernels; i++) {
        cudaStreamDestroy(streams[i]);
    }
*/
}


inline void addMatrix(sycl::nd_item<1> item_ct1, real_t* d_K, real_t* d_K_iter, int num_elements) {
    const size_t id = item_ct1.get_global_linear_id();
    if (id >= num_elements) return;

    d_K[id] += 2.0*d_K_iter[id];
}


void computeInitialFockMatrix_RI_Direct_RHF(const real_t* d_density_matrix, const real_t* d_C,
                                    const real_t* d_L_inv, 
                                    const real_t* d_core_hamiltonian_matrix, 
                                    real_t* d_fock_matrix, 
                                    const std::vector<ShellTypeInfo>& shell_type_infos, 
                                    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos, 
                                    const PrimitiveShell* h_primitive_shells, 
                                    const PrimitiveShell* d_primitive_shells, 
                                    const real_t* d_cgto_normalization_factors, 
                                    const std::vector<ShellTypeInfo>& auxiliary_shell_type_infos, 
                                    const PrimitiveShell* d_auxiliary_primitive_shells, 
                                    const real_t* d_auxiliary_cgto_normalization_factors, 
                                    const size_t2* d_primitive_shell_pair_indices,
                                    size_t2* h_primitive_shell_pair_indices_for_SAD_K_computation,
                                    const size_t2* d_primitive_shell_pair_indices_for_SAD_K_computation,
                                    const int num_basis,
                                    const int num_auxiliary_basis,
                                    const int num_electrons,
                                    const int num_primitive_shells,
                                    const real_t* d_boys_grid,
                                    const double schwarz_screening_threshold, 
                                    const real_t* d_schwarz_upper_bound_factors,
                                    const real_t* d_auxiliary_schwarz_upper_bound_factors,
                                    const bool verbose,
                                    real_t* d_decomposed_two_center_eris){
    //cublasManager cublas;
//    cublasHandle_t cublasHandle = GPUHandle::cublas();
    sycl::queue& workq = GPUHandle::syclqueue();



//    cudaError_t err;

    // the following is used in the two kernels. So, if necessary, it should be changed for each kernel.
    const int num_threads = 256;
    const int num_blocks = (num_basis * num_basis + num_threads - 1) / num_threads;

    ////////////////////////////////// compute J-matrix //////////////////////////////////
    real_t* d_J = nullptr;
    try {
        d_J = sycl::malloc_device<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for J matrix: ") +
            std::string(e.what()));
    }
    workq.memset(d_J, 0.0, sizeof(real_t) * num_basis * num_basis).wait();
/*
    real_t* d_J = nullptr;
    err = cudaMalloc(&d_J, sizeof(real_t)*num_basis*num_basis);
    if (err != cudaSuccess) {
        THROW_EXCEPTION(std::string("Failed to allocate device memory for J matrix: ") + std::string(cudaGetErrorString(err)));
    }
    cudaMemset(d_J, 0.0, sizeof(real_t)*num_basis*num_basis);
*/

    // compute c_q = \sum_{a b} D_{a b} (q|ab)
    real_t *d_c = nullptr;
    try {
        d_c = sycl::malloc_device<real_t>(num_auxiliary_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for c vector: ") +
            std::string(e.what()));
    }
    workq.memset(d_c, 0.0, sizeof(real_t) * num_auxiliary_basis).wait();


    // cublas関数ように、column-majorにしておく
    transposeMatrixInPlace(d_decomposed_two_center_eris, num_auxiliary_basis);


    // cを求める
    compute_RI_Direct_c_array(shell_type_infos,
                              shell_pair_type_infos,
                              d_primitive_shells,
                              d_cgto_normalization_factors,
                              auxiliary_shell_type_infos,
                              d_auxiliary_primitive_shells,
                              d_auxiliary_cgto_normalization_factors,
                              d_c,
                              d_density_matrix,
                              d_primitive_shell_pair_indices,
                              num_basis,
                              num_auxiliary_basis,
                              d_boys_grid,
                              schwarz_screening_threshold,
                              d_schwarz_upper_bound_factors,
                              d_auxiliary_schwarz_upper_bound_factors,
                              verbose);
//    cudaDeviceSynchronize();





    // Ly=cをyについて解く   
    oneapi::mkl::blas::column_major::trsv(
        workq,
        oneapi::mkl::uplo::lower,
        oneapi::mkl::transpose::nontrans,
        oneapi::mkl::diag::nonunit,
        num_auxiliary_basis,
        d_decomposed_two_center_eris, num_auxiliary_basis,
        d_c, 1
    );

    // L^T t = y をtについて解く
    oneapi::mkl::blas::column_major::trsv(
        workq,
        oneapi::mkl::uplo::lower,
        oneapi::mkl::transpose::trans,
        oneapi::mkl::diag::nonunit,
        num_auxiliary_basis,
        d_decomposed_two_center_eris, num_auxiliary_basis,
        d_c, 1
    );



    // Jmu nu = ()
    compute_RI_Direct_J_matrix(shell_type_infos,
                              shell_pair_type_infos,
                              d_primitive_shells,
                              d_cgto_normalization_factors,
                              auxiliary_shell_type_infos,
                              d_auxiliary_primitive_shells,
                              d_auxiliary_cgto_normalization_factors,
                              d_J,
                              d_c,
                              d_primitive_shell_pair_indices,
                              num_basis,
                              num_auxiliary_basis,
                              d_boys_grid,
                              schwarz_screening_threshold,
                              d_schwarz_upper_bound_factors,
                              d_auxiliary_schwarz_upper_bound_factors,
                              verbose);
//    cudaDeviceSynchronize();

//    cudaFree(d_c);
    tracked_syclFree(d_c);


    transposeMatrixInPlace(d_decomposed_two_center_eris, num_auxiliary_basis);



    ////////////////////////////////// compute K-matrix //////////////////////////////////
    real_t* d_K = nullptr;
    try {
        d_K = sycl::malloc_device<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for K matrix:") +
            std::string(e.what()));
    }
    workq.memset(d_K, 0.0, sizeof(real_t) * num_basis * num_basis).wait();

    real_t* d_K_iter = nullptr;
    try {
        d_K_iter = sycl::malloc_device<real_t>(num_basis * num_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for K matrix:") +
            std::string(e.what()));
    }

    real_t* d_Z = nullptr;
    try {
        d_Z = sycl::malloc_device<real_t>(num_basis * num_auxiliary_basis, workq);
    }
    catch (sycl::exception const& e) {
        THROW_EXCEPTION(
            std::string("Failed to allocate device memory for Z matrix:") +
            std::string(e.what()));
    }

    const double alpha = 1.0, beta = 0.0;

    const int row = num_basis, col = num_auxiliary_basis;

    for(int iter = 0; iter < num_electrons/2; iter++) {
        // printf("Iter [%d / %d]-----------------\n",iter, num_electrons/2);
//        cudaMemset(d_Z, 0.0, sizeof(real_t)*num_basis*num_auxiliary_basis);
        workq.memset(d_Z, 0.0, sizeof(real_t) * num_basis * num_auxiliary_basis).wait();

        // printf("    3-center\n");
        compute_RI_Direct_Z_matrix(shell_type_infos,
                        shell_pair_type_infos,
                        d_primitive_shells,
                        d_cgto_normalization_factors,
                        auxiliary_shell_type_infos,
                        d_auxiliary_primitive_shells,
                        d_auxiliary_cgto_normalization_factors,
                        d_Z,
                        d_C,
                        d_L_inv,
                        d_primitive_shell_pair_indices,
                        num_basis,
                        num_auxiliary_basis,
                        d_boys_grid,
                        schwarz_screening_threshold,
                        d_schwarz_upper_bound_factors,
                        d_auxiliary_schwarz_upper_bound_factors,
                        iter,
                        verbose);

        // cudaDeviceSynchronize();
    
        // printf("    DGEMM\n");
        oneapi::mkl::blas::column_major::gemm(
            workq,
            oneapi::mkl::transpose::trans,
            oneapi::mkl::transpose::nontrans,
            row, row, col,
            alpha,
            d_Z, col,
            d_Z, col,
            beta,
            d_K_iter, row
        );
/*
        cublasDgemm(
            cublasHandle,
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            row,
            row,
            col,
            &alpha,
            d_Z, col,
            d_Z, col,
            &beta,
            d_K_iter, row
        );
*/
        // printf("    Add\n");
        workq.submit([&](sycl::handler& cgh) {
           cgh.parallel_for(
                sycl::nd_range<1>(num_blocks * num_threads, num_threads),
                [=](sycl::nd_item<1> item_ct1) {
                    addMatrix(item_ct1, d_K, d_K_iter, num_basis*num_basis);
                }
            );
        });
//        addMatrix<<< num_blocks, num_threads >>>(d_K, d_K_iter, num_basis*num_basis);
        // addMatrix<<< num_blocks, num_threads >>>(d_K, d_Z, num_basis, num_auxiliary_basis);
        workq.wait();
        // cudaDeviceSynchronize();
    }



    // ////////////////////////////////// compute Fock matrix //////////////////////////////////

    // // F = H + J - (1/2)*K
//    computeFockMatrix_RI_RHF_kernel<<<num_blocks, num_threads>>>(d_core_hamiltonian_matrix, d_J, d_K, d_fock_matrix, num_basis);
    workq.parallel_for(
        sycl::nd_range<1>(num_blocks * num_threads, num_threads),
        [=](sycl::nd_item<1> item) {
            computeFockMatrix_RI_RHF_kernel(item,
                  d_core_hamiltonian_matrix, d_J, d_K,
                  d_fock_matrix, num_basis);
        }
    );
    // cudaMemcpy(d_fock_matrix, d_J, sizeof(real_t)*num_basis*num_basis, cudaMemcpyDeviceToDevice);

    // free the memory
//    cudaFree(d_J);
//    cudaFree(d_K);
//    cudaFree(d_K_iter);
//    cudaFree(d_Z);
    sycl::free(d_J, workq);
    sycl::free(d_K, workq);
    sycl::free(d_K_iter, workq);
    sycl::free(d_Z, workq);
}







void computeSchwarzUpperBounds_for_SAD_K_computation(
    const std::vector<ShellTypeInfo>& shell_type_infos, 
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const PrimitiveShell* d_primitive_shells, 
    const real_t* d_boys_grid, 
    const real_t* d_cgto_normalization_factors, 
    real_t* d_upper_bound_factors, 
    ShellPairSorter* d_upper_bound_factors_for_SAD_K_computation, 
    const size_t num_primitive_shells, 
    const bool verbose)
{
    const int threads_per_block = 256; // the number of threads per block
    const int shell_type_count = shell_type_infos.size();
    sycl::queue& workq = GPUHandle::syclqueue();
    sycl::range<1> threads(threads_per_block);

    for (int s0 = 0; s0 < shell_type_count; ++s0) {
        for (int s1 = s0; s1 < shell_type_count; ++s1) {
            const ShellTypeInfo shell_s0 = shell_type_infos[s0];
            const ShellTypeInfo shell_s1 = shell_type_infos[s1];
            const size_t head = shell_pair_type_infos[get_index_2to1_horizontal(s0, s1, shell_type_count)].start_index;
            const size_t num_bra = shell_pair_type_infos[get_index_2to1_horizontal(s0, s1, shell_type_count)].count;
            const size_t num_blocks = (num_bra + threads_per_block - 1) / threads_per_block; // the number of blocks

//            gpu::get_schwarz_upper_bound_factors_general_for_SAD_K_computation<<<num_blocks, threads_per_block>>>(d_primitive_shells, d_cgto_normalization_factors, shell_s0, shell_s1, head, num_bra, num_primitive_shells, d_boys_grid, d_upper_bound_factors, d_upper_bound_factors_for_SAD_K_computation);
            sycl::range<1> blocks(num_blocks);

            workq.submit([&](sycl::handler& cgh){
            cgh.parallel_for(sycl::nd_range<1>(blocks * threads, threads),
                       [=](sycl::nd_item<1> item_ct1) {
                get_schwarz_upper_bound_factors_general_for_SAD_K_computation( item_ct1,
                    d_primitive_shells, d_cgto_normalization_factors,
                    shell_s0, shell_s1, head, num_bra, num_primitive_shells,
                    d_boys_grid, d_upper_bound_factors,
                    d_upper_bound_factors_for_SAD_K_computation);
            });
            });
        }
    }
}

// Skeleton Hessian (without CPHF response term)
// H_skel = d²V_nn/dRdR + D·(d²T/dRdR + d²V/dRdR) - W·d²S/dRdR + d²G/dRdR
std::vector<double> computeSkeletonHessian_RHF(
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const Atom* d_atoms,
    const real_t* d_density_matrix,
    const real_t* d_coefficient_matrix,
    const real_t* d_orbital_energies,
    const PrimitiveShell* d_primitive_shells,
    const real_t* d_boys_grid,
    const real_t* d_cgto_normalization_factors,
    int num_atoms, int num_basis, int num_electron, bool verbose)
{
    const int ndim = 3 * num_atoms;

#ifndef GANSU_CPU_ONLY
    if (!gpu_available()) {
#endif
        // === CPU analytic Hessian ===
        std::vector<double> hessian(ndim * ndim, 0.0);
        const int shell_type_count = shell_type_infos.size();

        // W matrix
        const size_t wmat_bytes = num_basis * num_basis * sizeof(real_t);
        std::vector<real_t> W(num_basis * num_basis, 0.0);
        compute_W_Matrix_cpu(W.data(), d_coefficient_matrix, d_orbital_energies, num_electron, num_basis);

        // Shell quadruples (2-electron)
        std::vector<std::tuple<int,int,int,int>> shell_quadruples;
        for (int a = 0; a < shell_type_count; ++a)
            for (int b = a; b < shell_type_count; ++b)
                for (int c = 0; c < shell_type_count; ++c)
                    for (int d = c; d < shell_type_count; ++d)
                        if (a < c || (a == c && b <= d))
                            shell_quadruples.emplace_back(a, b, c, d);
        std::reverse(shell_quadruples.begin(), shell_quadruples.end());

        for (const auto& quad : shell_quadruples) {
            int s0, s1, s2, s3;
            std::tie(s0, s1, s2, s3) = quad;
            const ShellTypeInfo ss0 = shell_type_infos[s0], ss1 = shell_type_infos[s1];
            const ShellTypeInfo ss2 = shell_type_infos[s2], ss3 = shell_type_infos[s3];
            const size_t num_bra = (s0==s1) ? ss0.count*(ss0.count+1)/2 : ss0.count*ss1.count;
            const size_t num_ket = (s2==s3) ? ss2.count*(ss2.count+1)/2 : ss2.count*ss3.count;
            const size_t num_braket = ((s0==s2)&&(s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket;
            Rys_compute_hessian_two_electron_cpu(
                hessian.data(), d_density_matrix, d_primitive_shells, d_cgto_normalization_factors,
                ss0, ss1, ss2, ss3, num_braket, num_basis, num_atoms, d_boys_grid);
        }

        // 1-electron Hessian
        for (int s0 = shell_type_count-1; s0 >= 0; s0--) {
            for (int s1 = shell_type_count-1; s1 >= s0; s1--) {
                const ShellTypeInfo ss0 = shell_type_infos[s0], ss1 = shell_type_infos[s1];
                const size_t num_pairs = (s0==s1) ? (size_t)ss0.count*(ss0.count+1)/2 : (size_t)ss0.count*ss1.count;
                compute_hessian_overlap_cpu(
                    hessian.data(), W.data(), d_primitive_shells, d_cgto_normalization_factors,
                    num_basis, num_atoms, ss0, ss1, num_pairs);
                compute_hessian_kinetic_cpu(
                    hessian.data(), d_density_matrix, d_primitive_shells, d_cgto_normalization_factors,
                    num_basis, num_atoms, ss0, ss1, num_pairs);
                compute_hessian_nuclear_attraction_cpu(
                    hessian.data(), d_density_matrix, d_primitive_shells, d_cgto_normalization_factors,
                    d_atoms, num_basis, num_atoms, ss0, ss1, num_pairs, d_boys_grid);
            }
        }

        // Nuclear repulsion Hessian
        compute_hessian_nuclear_repulsion_cpu(hessian.data(), d_atoms, num_atoms);

        return hessian;
#ifndef GANSU_CPU_ONLY
    }
#endif

    // === GPU path ===
    const size_t hess_bytes = ndim * ndim * sizeof(double);
    const int threads_per_block = 128;
    const int shell_type_count = shell_type_infos.size();
    sycl::queue& workq = GPUHandle::syclqueue();

    double* d_hessian = static_cast<double*>(sycl::malloc_device(hess_bytes, workq));
    workq.memset(d_hessian, 0, hess_bytes).wait();

    real_t* d_W_matrix = static_cast<real_t*>(
        sycl::malloc_device(num_basis * (size_t)num_basis * sizeof(real_t), workq));
    workq.memset(d_W_matrix, 0, num_basis * (size_t)num_basis * sizeof(real_t)).wait();
    compute_W(d_W_matrix, d_coefficient_matrix, d_orbital_energies, num_basis, num_electron);

    // --- 2-electron Hessian ---
    std::vector<std::tuple<int,int,int,int>> shell_quadruples;
    for (int a = 0; a < shell_type_count; ++a)
        for (int b = a; b < shell_type_count; ++b)
            for (int c = 0; c < shell_type_count; ++c)
                for (int d = c; d < shell_type_count; ++d)
                    if (a < c || (a == c && b <= d))
                        shell_quadruples.emplace_back(a,b,c,d);
    std::reverse(shell_quadruples.begin(), shell_quadruples.end());

    std::vector<sycl::event> events;

    for (auto [s0, s1, s2, s3] : shell_quadruples) {
        const ShellTypeInfo ss0 = shell_type_infos[s0];
        const ShellTypeInfo ss1 = shell_type_infos[s1];
        const ShellTypeInfo ss2 = shell_type_infos[s2];
        const ShellTypeInfo ss3 = shell_type_infos[s3];

        size_t num_bra  = (s0==s1) ? ss0.count*(ss0.count+1)/2 : ss0.count*ss1.count;
        size_t num_ket  = (s2==s3) ? ss2.count*(ss2.count+1)/2 : ss2.count*ss3.count;
        size_t num_braket = ((s0==s2)&&(s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket;
        size_t global_size = ((num_braket + threads_per_block - 1) / threads_per_block) * threads_per_block;

        events.push_back(
            workq.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<1>(global_size, threads_per_block),
                    [=](sycl::nd_item<1> item) {
                        Rys_compute_hessian_two_electron(item,
                            d_hessian, d_density_matrix,
                            d_primitive_shells, d_cgto_normalization_factors,
                            ss0, ss1, ss2, ss3,
                            num_braket, num_basis, num_atoms, d_boys_grid);
                    }
                );
            })
        );
    }

    // --- 1-electron Hessian ---
    for (int s0 = shell_type_count-1; s0 >= 0; --s0) {
        for (int s1 = shell_type_count-1; s1 >= s0; --s1) {
            const ShellTypeInfo ss0 = shell_type_infos[s0];
            const ShellTypeInfo ss1 = shell_type_infos[s1];
            int num_pairs = (s0==s1) ? ss0.count*(ss0.count+1)/2 : ss0.count*ss1.count;
            size_t global_size = ((num_pairs + threads_per_block - 1) / threads_per_block) * threads_per_block;

            // overlap
            events.push_back(
                workq.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(global_size, threads_per_block),
                        [=](sycl::nd_item<1> item) {
                            compute_hessian_overlap(item,
                                d_hessian, d_W_matrix,
                                d_primitive_shells, d_cgto_normalization_factors,
                                num_basis, num_atoms, ss0, ss1, num_pairs);
                        }
                    );
                })
            );

            // kinetic
            events.push_back(
                workq.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(global_size, threads_per_block),
                        [=](sycl::nd_item<1> item) {
                            compute_hessian_kinetic(item,
                                d_hessian, d_density_matrix,
                                d_primitive_shells, d_cgto_normalization_factors,
                                num_basis, num_atoms, ss0, ss1, num_pairs);
                        }
                    );
                })
            );

            // nuclear attraction
            events.push_back(
                workq.submit([&](sycl::handler& h) {
                    h.parallel_for(
                        sycl::nd_range<1>(global_size, threads_per_block),
                        [=](sycl::nd_item<1> item) {
                            compute_hessian_nuclear_attraction(item,
                                d_hessian, d_density_matrix,
                                d_primitive_shells, d_cgto_normalization_factors,
                                d_atoms, num_basis, num_atoms,
                                ss0, ss1, num_pairs, d_boys_grid);
                        }
                    );
                })
            );
        }
    }

    // --- Nuclear repulsion Hessian ---
    {
        int num_pairs = num_atoms * (num_atoms + 1) / 2;
        size_t global_size = ((num_pairs + threads_per_block - 1) / threads_per_block)
                             * threads_per_block;

        events.push_back(
            workq.submit([&](sycl::handler& h) {
                h.parallel_for(
                    sycl::nd_range<1>(global_size, threads_per_block),
                    [=](sycl::nd_item<1> item) {
                        compute_hessian_nuclear_repulsion(item,
                             d_hessian, d_atoms, num_atoms);
                    }
                );
            })
        );
    }

    // 全部終わるのを待つ
    sycl::event::wait(events);

    // ホストへコピー
    std::vector<double> hessian(ndim * ndim);
    workq.memcpy(hessian.data(), d_hessian, hess_bytes).wait();

    sycl::free(d_hessian, workq);
    sycl::free(d_W_matrix, workq);

    return hessian;
}

/*
std::vector<double> computeSkeletonHessian_RHF(
    const std::vector<ShellTypeInfo>& shell_type_infos,
    const std::vector<ShellPairTypeInfo>& shell_pair_type_infos,
    const Atom* d_atoms,
    const real_t* d_density_matrix,
    const real_t* d_coefficient_matrix,
    const real_t* d_orbital_energies,
    const PrimitiveShell* d_primitive_shells,
    const real_t* d_boys_grid,
    const real_t* d_cgto_normalization_factors,
    const int num_atoms, const int num_basis, const int num_electron, const bool verbose)
{
    const int ndim = 3 * num_atoms;
    const size_t hess_bytes = ndim * ndim * sizeof(double);
    const int threads_per_block = 128;
    const int shell_type_count = shell_type_infos.size();

    // Allocate Hessian on GPU
    double* d_hessian = nullptr;
    cudaMalloc(&d_hessian, hess_bytes);
    cudaMemset(d_hessian, 0, hess_bytes);

    // W matrix for overlap Hessian
    const size_t wmat_bytes = num_basis * num_basis * sizeof(real_t);
    real_t* d_W_matrix = nullptr;
    cudaMalloc(&d_W_matrix, wmat_bytes);
    cudaMemset(d_W_matrix, 0, wmat_bytes);
    compute_W(d_W_matrix, d_coefficient_matrix, d_orbital_energies, num_basis, num_electron);

    // Stack size for complex kernels
    size_t stackSize = 64 * 1024;
    cudaDeviceSetLimit(cudaLimitStackSize, stackSize);

    // --- 2-electron Hessian ---
    std::vector<std::tuple<int, int, int, int>> shell_quadruples;
    for (int a = 0; a < shell_type_count; ++a)
        for (int b = a; b < shell_type_count; ++b)
            for (int c = 0; c < shell_type_count; ++c)
                for (int d = c; d < shell_type_count; ++d)
                    if (a < c || (a == c && b <= d))
                        shell_quadruples.emplace_back(a, b, c, d);
    std::reverse(shell_quadruples.begin(), shell_quadruples.end());

    int stream_id = 0;
    const int num_kernels = shell_quadruples.size() + 3*((shell_type_count)*(shell_type_count+1)/2) + 1;
    std::vector<cudaStream_t> streams(num_kernels);
    for (int i = 0; i < num_kernels; i++)
        cudaStreamCreate(&streams[i]);

    for (const auto& quadruple : shell_quadruples) {
        int s0, s1, s2, s3;
        std::tie(s0, s1, s2, s3) = quadruple;
        const ShellTypeInfo ss0 = shell_type_infos[s0], ss1 = shell_type_infos[s1];
        const ShellTypeInfo ss2 = shell_type_infos[s2], ss3 = shell_type_infos[s3];
        const size_t num_bra = (s0==s1) ? ss0.count*(ss0.count+1)/2 : ss0.count*ss1.count;
        const size_t num_ket = (s2==s3) ? ss2.count*(ss2.count+1)/2 : ss2.count*ss3.count;
        const size_t num_braket = ((s0==s2)&&(s1==s3)) ? num_bra*(num_bra+1)/2 : num_bra*num_ket;
        const int num_blocks = (num_braket + threads_per_block - 1) / threads_per_block;

        Rys_compute_hessian_two_electron<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(
            d_hessian, d_density_matrix, d_primitive_shells, d_cgto_normalization_factors,
            ss0, ss1, ss2, ss3, num_braket, num_basis, num_atoms, d_boys_grid);
    }

    // --- 1-electron Hessian ---
    for (int s0 = shell_type_count-1; s0 >= 0; s0--) {
        for (int s1 = shell_type_count-1; s1 >= s0; s1--) {
            const ShellTypeInfo ss0 = shell_type_infos[s0], ss1 = shell_type_infos[s1];
            const int num_pairs = (s0==s1) ? (ss0.count*(ss0.count+1)/2) : (ss0.count*ss1.count);
            const int num_blocks = (num_pairs + threads_per_block - 1) / threads_per_block;

            compute_hessian_overlap<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(
                d_hessian, d_W_matrix, d_primitive_shells, d_cgto_normalization_factors,
                num_basis, num_atoms, ss0, ss1, num_pairs);
            compute_hessian_kinetic<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(
                d_hessian, d_density_matrix, d_primitive_shells, d_cgto_normalization_factors,
                num_basis, num_atoms, ss0, ss1, num_pairs);
            compute_hessian_nuclear_attraction<<<num_blocks, threads_per_block, 0, streams[stream_id++]>>>(
                d_hessian, d_density_matrix, d_primitive_shells, d_cgto_normalization_factors,
                d_atoms, num_basis, num_atoms, ss0, ss1, num_pairs, d_boys_grid);
        }
    }

    // --- Nuclear repulsion Hessian ---
    const int num_pairs = num_atoms * (num_atoms + 1) / 2;
    const int NR_blocks = (num_pairs + threads_per_block - 1) / threads_per_block;
    compute_hessian_nuclear_repulsion<<<NR_blocks, threads_per_block, 0, streams[stream_id]>>>(
        d_hessian, d_atoms, num_atoms);

    cudaDeviceSynchronize();

    for (int i = 0; i < num_kernels; i++)
        cudaStreamDestroy(streams[i]);

    // Copy to host
    std::vector<double> hessian(ndim * ndim);
    cudaMemcpy(hessian.data(), d_hessian, hess_bytes, cudaMemcpyDeviceToHost);

    cudaFree(d_hessian);
    cudaFree(d_W_matrix);

    return hessian;
}
*/
} // namespace gansu::gpu
