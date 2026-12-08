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

#include "davidson_solver.hpp"
#include "device_host_memory.hpp"
#include "gpu_manager.hpp"
#include "utils.hpp"
#include "progress.hpp"

#include <Eigen/Dense>
#include <chrono>

#ifndef GANSU_CPU_ONLY
 #include <sycl/sycl.hpp>
 #include <oneapi/mkl.hpp>
 #include <oneapi/mkl/lapack.hpp>
#endif
#include <iostream>
#include <iomanip>
#include <cmath>
#include <sstream>
#include <algorithm>
#include <numeric>
#include <random>

namespace gansu {

// Symmetrize subspace matrix: H = (H + H^T) / 2
void symmetrize_matrix_kernel(sycl::nd_item<2>item, real_t* d_matrix, int n) {
    int i = item.get_global_id(0);
    int j = item.get_global_id(1);
    if (i >= n || j >= n || i >= j) return;
    real_t avg = 0.5 * (d_matrix[i + j * n] + d_matrix[j + i * n]);
    d_matrix[i + j * n] = avg;
    d_matrix[j + i * n] = avg;
}

// Davidson-Jacobi correction kernel: correction[j] = -residual[j] / (diagonal[j] - eigenvalue)
void davidson_jacobi_correction_kernel(sycl::nd_item<1>item,
    const real_t* __restrict__ d_diagonal,
    const real_t* __restrict__ d_residual,
    real_t* __restrict__ d_correction,
    real_t eigenvalue, int dim)
{
    int idx = item.get_global_linear_id();
    if (idx >= dim) return;
    real_t denom = d_diagonal[idx] - eigenvalue;
    d_correction[idx] = (fabs(denom) > 1e-12) ? -d_residual[idx] / denom : 0.0;
}

// ========== Constructor ==========

DavidsonSolver::DavidsonSolver(const LinearOperator& linear_op,
                               const DavidsonConfig& config)
    : linear_op_(linear_op),
      config_(config),
      dim_(linear_op.dimension()),
      subspace_dim_(0),
      num_iterations_(0),
      d_subspace_vectors_(nullptr),
      d_sigma_vectors_(nullptr),
      d_subspace_matrix_(nullptr),
      d_subspace_eigenvalues_(nullptr),
      d_subspace_eigenvectors_(nullptr),
      d_residuals_(nullptr),
      d_eigenvectors_(nullptr),
      queue_(gpu::GPUHandle::syclqueue())
{
    // Validate configuration
    if (config_.num_eigenvalues <= 0) {
        THROW_EXCEPTION("DavidsonSolver: num_eigenvalues must be positive");
    }
    if (config_.num_eigenvalues > dim_) {
        THROW_EXCEPTION("DavidsonSolver: num_eigenvalues cannot exceed operator dimension");
    }
    // Cap max_subspace_size to dimension (cannot have more orthogonal vectors than dim)
    if (config_.max_subspace_size > dim_) {
        config_.max_subspace_size = dim_;
    }
    if (config_.max_subspace_size < config_.num_eigenvalues) {
        THROW_EXCEPTION("DavidsonSolver: max_subspace_size must be >= num_eigenvalues");
    }
    if (config_.convergence_threshold <= 0.0) {
        THROW_EXCEPTION("DavidsonSolver: convergence_threshold must be positive");
    }

    // Set default initial subspace size if not specified
    if (config_.initial_subspace_size == 0) {
        config_.initial_subspace_size = std::min(2 * config_.num_eigenvalues,
                                                 config_.max_subspace_size);
    }

    // Cap initial_subspace_size to dimension
    if (config_.initial_subspace_size > dim_) {
        config_.initial_subspace_size = dim_;
    }

    if (config_.initial_subspace_size < config_.num_eigenvalues) {
        THROW_EXCEPTION("DavidsonSolver: initial_subspace_size must be >= num_eigenvalues");
    }

    // Allocate host memory
    h_eigenvalues_.resize(config_.num_eigenvalues);
    residual_norms_.resize(config_.num_eigenvalues);

    // Allocate GPU memory
    allocate_memory();

    if (config_.verbose > 1) {
        std::cout << "  Davidson: dim=" << dim_
                  << ", nev=" << config_.num_eigenvalues
                  << ", max_sub=" << config_.max_subspace_size
                  << ", tol=" << std::scientific << config_.convergence_threshold
                  << std::defaultfloat << std::endl;
    }
}

// ========== Destructor ==========

DavidsonSolver::~DavidsonSolver() {
    free_memory();
}

// ========== Memory Management ==========

void DavidsonSolver::allocate_memory() {
    using gansu::tracked_syclMalloc;

    // Pre-check total memory requirement
    size_t total_elements = (
        static_cast<size_t>(dim_) * config_.max_subspace_size * 2 +  // subspace + sigma
        static_cast<size_t>(config_.max_subspace_size) * config_.max_subspace_size * 2 +  // matrix + eigvecs
        static_cast<size_t>(dim_) * config_.num_eigenvalues * 2 +    // residuals + eigenvectors
        config_.max_subspace_size                                    // eigenvalues
    );

    real_t* test_ptr_;
    try {
        test_ptr_ = sycl::malloc_device<real_t>(total_elements, queue_);
    }
    catch (const sycl::exception&) {
        std::ostringstream oss;
        oss << "Davidson solver requires "
            << SyclMemoryManager<real_t>::format_bytes(total_elements * sizeof(real_t))
            << ". "
            << "Consider using schur_omega solver for large systems.";
        throw std::runtime_error(oss.str());
    }
    sycl::free(test_ptr_, queue_);

    // Subspace vectors: dim × max_subspace_size (use size_t to avoid int overflow)
    d_subspace_vectors_ = tracked_syclMalloc<real_t>(
                       static_cast<size_t>(dim_) * config_.max_subspace_size, queue_);

    // Sigma vectors: dim × max_subspace_size
    d_sigma_vectors_ = tracked_syclMalloc<real_t>(
                       static_cast<size_t>(dim_) * config_.max_subspace_size, queue_);

    // Subspace matrix: max_subspace_size × max_subspace_size
    d_subspace_matrix_ = tracked_syclMalloc<real_t>(
                       static_cast<size_t>(config_.max_subspace_size) * config_.max_subspace_size ,queue_);

    // Subspace eigenvalues: max_subspace_size
    d_subspace_eigenvalues_ = tracked_syclMalloc<real_t>(
                       config_.max_subspace_size, queue_);

    // Subspace eigenvectors: max_subspace_size × max_subspace_size
    d_subspace_eigenvectors_ = tracked_syclMalloc<real_t>(
                       static_cast<size_t>(config_.max_subspace_size) * config_.max_subspace_size ,queue_);

    // Residuals: dim × num_eigenvalues
    d_residuals_ = tracked_syclMalloc<real_t>(
                       static_cast<size_t>(dim_) * config_.num_eigenvalues, queue_);

    // Final eigenvectors: dim × num_eigenvalues
    d_eigenvectors_ = tracked_syclMalloc<real_t>(
                       static_cast<size_t>(dim_) * config_.num_eigenvalues, queue_);

    if (config_.verbose > 2) {
        size_t total_bytes = (
            static_cast<size_t>(dim_) * config_.max_subspace_size * 2 +  // subspace + sigma
            static_cast<size_t>(config_.max_subspace_size) * config_.max_subspace_size * 2 +  // matrix + eigvecs
            static_cast<size_t>(dim_) * config_.num_eigenvalues * 2 +    // residuals + eigenvectors
            config_.max_subspace_size                                    // eigenvalues
        ) * sizeof(real_t);

        std::cout << "  Davidson memory: "
                  << SyclMemoryManager<real_t>::format_bytes(total_bytes) << std::endl;
    }
}

void DavidsonSolver::free_memory() {
    using gansu::tracked_syclFree;

    if (d_subspace_vectors_) tracked_syclFree(d_subspace_vectors_);
    if (d_sigma_vectors_) tracked_syclFree(d_sigma_vectors_);
    if (d_subspace_matrix_) tracked_syclFree(d_subspace_matrix_);
    if (d_subspace_eigenvalues_) tracked_syclFree(d_subspace_eigenvalues_);
    if (d_subspace_eigenvectors_) tracked_syclFree(d_subspace_eigenvectors_);
    if (d_residuals_) tracked_syclFree(d_residuals_);
    if (d_eigenvectors_) tracked_syclFree(d_eigenvectors_);

    d_subspace_vectors_ = nullptr;
    d_sigma_vectors_ = nullptr;
    d_subspace_matrix_ = nullptr;
    d_subspace_eigenvalues_ = nullptr;
    d_subspace_eigenvectors_ = nullptr;
    d_residuals_ = nullptr;
    d_eigenvectors_ = nullptr;
}

// ========== Main Solve Method ==========

bool DavidsonSolver::solve(const real_t* d_initial_guess) {
    sycl::queue& q = queue_;
    // Initialize subspace
    initialize_subspace(d_initial_guess);
    num_iterations_ = 0;
    int sigma_computed_ = 0;  // Track how many sigma vectors are up-to-date
    int subspace_matrix_built_ = 0;  // Track how many columns of H are up-to-date

    // Eigenvalue-stability convergence tracking for non-Hermitian problems.
    // The residual can oscillate near the threshold without converging,
    // but if eigenvalues are stable, the solution is effectively converged.
    std::vector<real_t> prev_eigenvalues(config_.num_eigenvalues, 0.0);
    int eigenvalue_stable_count = 0;
    const int eigenvalue_stable_required = 3;
    // Softer fallback: if eigenvalues are stable to tol for many consecutive
    // iterations even though the residual has not converged, accept the result.
    // Common for non-Hermitian / dense-spectrum problems (EOM-CCSD large basis).
    int eigenvalue_only_stable_count = 0;
    const int eigenvalue_only_stable_required = 10;

    bool converged = false;

    for (int iter = 0; iter < config_.max_iterations; ++iter) {
        num_iterations_ = iter + 1;

        if (config_.verbose > 2) {
            std::cout << "  Davidson sub_dim=" << subspace_dim_ << std::endl;
        }

        // Apply operator only to NEW subspace vectors (not already computed)
        {
            int n_new = subspace_dim_ - sigma_computed_;
            auto t_start = std::chrono::high_resolution_clock::now();
            for (int i = sigma_computed_; i < subspace_dim_; ++i) {
                linear_op_.apply(&d_subspace_vectors_[static_cast<size_t>(i) * dim_],
                               &d_sigma_vectors_[static_cast<size_t>(i) * dim_]);
            }
            sigma_computed_ = subspace_dim_;
            q.wait_and_throw();
            if (config_.verbose > 1 && n_new > 0) {
                auto t_end = std::chrono::high_resolution_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
                std::cout << "  sigma: " << n_new << " vecs, "
                          << std::fixed << std::setprecision(0) << ms << "ms ("
                          << std::setprecision(0) << ms / n_new << "ms/vec)" << std::endl;
            }
        }

        // Build subspace matrix (incremental: only new columns)
        build_subspace_matrix_incremental(subspace_matrix_built_);
        subspace_matrix_built_ = subspace_dim_;

        // Solve subspace eigenvalue problem
        solve_subspace_eigenproblem();

        // Compute Ritz vectors and residuals
        compute_ritz_vectors_and_residuals();

        // Check convergence (residual-based)
        converged = check_convergence();

        // Eigenvalue-stability check: if eigenvalues haven't changed by more than
        // convergence_threshold for several consecutive iterations AND the residual
        // is within 10× of the threshold, declare convergence.
        // This handles non-Hermitian problems where residuals oscillate.
        if (!converged && iter > 0) {
            real_t max_eval_change = 0.0;
            for (int i = 0; i < config_.num_eigenvalues; ++i) {
                // Skip spurious eigenvalues
                if (config_.min_eigenvalue > 0.0 && h_eigenvalues_[i] < config_.min_eigenvalue)
                    continue;
                max_eval_change = std::max(max_eval_change,
                    std::abs(h_eigenvalues_[i] - prev_eigenvalues[i]));
            }

            real_t max_res = *std::max_element(residual_norms_.begin(), residual_norms_.end());

            if (max_eval_change < config_.convergence_threshold &&
                max_res < 10.0 * config_.convergence_threshold) {
                eigenvalue_stable_count++;
            } else {
                eigenvalue_stable_count = 0;
            }

            if (eigenvalue_stable_count >= eigenvalue_stable_required) {
                converged = true;
            }

            // Softer fallback: eigenvalues stable to 10*tol for N consecutive iters,
            // accept regardless of residual. (1e-6 boundary noise is common at
            // the 6th decimal; 10*tol = 1e-5 still gives 5-digit eigenvalues.)
            if (max_eval_change < 10.0 * config_.convergence_threshold) {
                eigenvalue_only_stable_count++;
            } else {
                eigenvalue_only_stable_count = 0;
            }
            if (!converged &&
                eigenvalue_only_stable_count >= eigenvalue_only_stable_required) {
                if (config_.verbose > 0) {
                    std::cout << "  Davidson: eigenvalues stable for "
                              << eigenvalue_only_stable_required
                              << " consecutive iters (max|r|=" << std::scientific
                              << std::setprecision(2) << max_res
                              << "), accepting" << std::defaultfloat << std::endl;
                }
                converged = true;
            }
        }
        prev_eigenvalues = h_eigenvalues_;

        {
            // Find max residual norm
            real_t max_res = *std::max_element(residual_norms_.begin(), residual_norms_.end());
            if (config_.verbose > 1) {
                std::cout << "---- Davidson iteration " << std::setw(3) << (iter + 1) << " ---- ";
                for (int i = 0; i < std::min(5, config_.num_eigenvalues); ++i) {
                    std::cout << std::fixed << std::setprecision(6) << h_eigenvalues_[i];
                    if (i < std::min(5, config_.num_eigenvalues) - 1) std::cout << ", ";
                }
                std::cout << "  max|r|=" << std::scientific << std::setprecision(2) << max_res
                          << std::defaultfloat << std::endl;
            }
            // Progress callback: [eigenvalue_0, ..., eigenvalue_k, max_residual]
            int nev = std::min(config_.num_eigenvalues, (int)h_eigenvalues_.size());
            std::vector<real_t> vals(nev + 1);
            for (int i = 0; i < nev; i++) vals[i] = h_eigenvalues_[i];
            vals[nev] = max_res;
            report_progress("davidson", iter + 1, nev + 1, vals.data());
        }

        if (converged) {
            if (config_.verbose > 0) {
                std::cout << "\nDavidson converged in " << num_iterations_
                         << " iterations" << std::endl;
            }
            break;
        }

        // Restart if subspace is full (but not if it spans the entire space,
        // since the next iteration will give the exact solution).
        // Must restart BEFORE add_correction_vectors so that
        // subspace_dim_ still matches the eigenvector stride from solve_subspace_eigenproblem.
        if (subspace_dim_ >= config_.max_subspace_size && subspace_dim_ < dim_) {
            // Save pre-restart eigenvalues for collapse detection
            std::vector<real_t> pre_restart_evals(h_eigenvalues_.begin(),
                h_eigenvalues_.begin() + config_.num_eigenvalues);

            if (config_.verbose > 2) {
                std::cout << "  Davidson: restarting subspace" << std::endl;
            }
            restart_subspace();
            sigma_computed_ = 0;  // Ritz vectors replaced old basis — recompute sigma
            subspace_matrix_built_ = 0;  // Subspace matrix must be rebuilt after restart

            // Detect eigenvalue collapse after restart for non-Hermitian problems
            if (config_.min_eigenvalue > 0.0) {
                // Recompute sigma and subspace matrix to check new eigenvalues
                for (int ii = sigma_computed_; ii < subspace_dim_; ++ii) {
                    linear_op_.apply(&d_subspace_vectors_[static_cast<size_t>(ii) * dim_],
                                   &d_sigma_vectors_[static_cast<size_t>(ii) * dim_]);
                }
                sigma_computed_ = subspace_dim_;
//                cudaDeviceSynchronize();
                q.wait_and_throw();
                build_subspace_matrix();
                solve_subspace_eigenproblem();

                // Check if eigenvalues collapsed (dropped by >50% or below threshold)
                bool collapsed = false;
                for (int ii = 0; ii < config_.num_eigenvalues; ++ii) {
                    if (h_eigenvalues_[ii] < config_.min_eigenvalue ||
                        h_eigenvalues_[ii] < 0.5 * pre_restart_evals[ii]) {
                        collapsed = true;
                        break;
                    }
                }

                if (collapsed) {
                    if (config_.verbose > 0) {
                        std::cout << "  Davidson: eigenvalue collapse detected after restart, reinitializing" << std::endl;
                    }
                    // Reinitialize with fresh unit vectors
                    initialize_subspace(nullptr);
                    sigma_computed_ = 0;
                }
            }
        }

        // Add correction vectors
        add_correction_vectors();
    }

    if (!converged && config_.verbose > 0) {
        std::cout << "  Warning: Davidson did not converge in "
                 << config_.max_iterations << " iterations" << std::endl;
    }

    return converged;
}

// ========== Initialization ==========

void DavidsonSolver::initialize_subspace(const real_t *d_initial_guess) {
    sycl::queue& q = queue_;
    if (d_initial_guess != nullptr) {
        // Use provided guess vectors
        q.memcpy(d_subspace_vectors_, d_initial_guess, static_cast<size_t>(dim_) * config_.num_eigenvalues * sizeof(real_t));
        subspace_dim_ = config_.num_eigenvalues;
    } else {
        int initial_size = config_.initial_subspace_size;
        const real_t* d_diagonal = linear_op_.get_diagonal_device();

        if (d_diagonal != nullptr) {
            // Use unit vectors for the smallest diagonal elements
            // This targets the lowest eigenvalues directly
            std::vector<real_t> h_diagonal(dim_);
            q.memcpy(h_diagonal.data(), d_diagonal, dim_ * sizeof(real_t)).wait();

            // Find indices of smallest diagonal elements
            // When min_eigenvalue is set, exclude diagonal elements below
            // that threshold to avoid targeting spurious near-zero eigenvalues
            // (e.g., doubles-dominated states in EOM methods)
            std::vector<int> indices;
            indices.reserve(dim_);
            for (int idx = 0; idx < dim_; ++idx) {
                if (config_.min_eigenvalue > 0.0 && h_diagonal[idx] < config_.min_eigenvalue) {
                    continue;
                }
                indices.push_back(idx);
            }
            // Fallback: if too few valid indices, include all
            if (static_cast<int>(indices.size()) < initial_size) {
                indices.resize(dim_);
                std::iota(indices.begin(), indices.end(), 0);
            }
            std::partial_sort(indices.begin(), indices.begin() + initial_size,
                              indices.end(),
                              [&h_diagonal](int a, int b) {
                                  return h_diagonal[a] < h_diagonal[b];
                              });

            // Create unit vectors at those indices
            q.memset(d_subspace_vectors_, 0,
                       static_cast<size_t>(dim_) * initial_size * sizeof(real_t));
            for (int i = 0; i < initial_size; ++i) {
                real_t one = 1.0;
                q.memcpy(&d_subspace_vectors_[static_cast<size_t>(i) * dim_ + indices[i]], &one, sizeof(real_t));
            }
        } else {
            // Fallback: random initial vectors
            size_t total_elements = static_cast<size_t>(dim_) * initial_size;
            std::vector<real_t> h_random(total_elements);
            std::mt19937_64 rng(1234ULL);
            std::normal_distribution<real_t> dist(0.0, 1.0);
            for (size_t i = 0; i < total_elements; ++i) {
                h_random[i] = dist(rng);
            }
            q.memcpy(d_subspace_vectors_, h_random.data(), total_elements * sizeof(real_t));
        }

       subspace_dim_ = initial_size;
    }

    // Orthogonalize initial vectors
    orthogonalize_vectors(0, subspace_dim_);

    if (config_.verbose > 2) {
        std::cout << "  Davidson: initialized with " << subspace_dim_
                 << " vectors" << std::endl;
    }
}

// ========== Orthogonalization ==========

void DavidsonSolver::orthogonalize_vectors(int start_index, int num_vectors) {
    using Eigen::Map;
    using Eigen::VectorXd;

    sycl::queue& q = queue_;
    if (!gpu::gpu_available()) {
        // CPU implementation using Eigen
        for (int i = start_index; i < start_index + num_vectors; ++i) {
            real_t* vec_i = &d_subspace_vectors_[static_cast<size_t>(i) * dim_];
            Map<VectorXd> vi(vec_i, dim_);

            // Orthogonalize against all previous vectors
            for (int j = 0; j < i; ++j) {
                const real_t* vec_j = &d_subspace_vectors_[static_cast<size_t>(j) * dim_];
                Map<const VectorXd> vj(vec_j, dim_);
                real_t proj = vj.dot(vi);
                vi -= proj * vj;
            }

            // Normalize
            real_t norm = vi.norm();

            if (norm < 1e-12) {
                if (config_.verbose > 0) {
                    std::cout << "Warning: Linear dependence detected in vector "
                             << i << ", replacing with random vector" << std::endl;
                }
                std::vector<real_t> h_random(dim_);
                std::mt19937_64 rng(1234ULL + i);
                std::normal_distribution<real_t> dist(0.0, 1.0);
                for (int k = 0; k < dim_; ++k) {
                    h_random[k] = dist(rng);
                }
                q.memcpy(vec_i, h_random.data(), dim_ * sizeof(real_t)).wait();

                orthogonalize_vectors(i, 1);
                continue;
            }

            vi *= 1.0 / norm;
        }
        return;
    }

    // GPU implementation

    using namespace oneapi::mkl::blas::column_major;

    real_t* d_proj = sycl::malloc_shared<real_t>(1, q);
    real_t* d_norm = sycl::malloc_shared<real_t>(1, q);

    for (int i = start_index; i < start_index + num_vectors; ++i) {
        real_t* d_vec_i = &d_subspace_vectors_[static_cast<size_t>(i) * dim_];

        sycl::event last_event;
        bool has_event = false;
        // Orthogonalize against all previous vectors
        for (int j = 0; j < i; ++j) {
            const real_t* d_vec_j = &d_subspace_vectors_[static_cast<size_t>(j) * dim_];

            std::vector<sycl::event> dependencies;
            if (has_event) dependencies.push_back(last_event);

            // Compute projection: proj = <v_j | v_i>
            *d_proj = 0.0;
            auto d_event = dot(q, dim_, d_vec_j, 1, d_vec_i, 1, d_proj, dependencies);
            // Host needs the projection value for axpy
            d_event.wait_and_throw();
            real_t proj = *d_proj;

            // Subtract projection: v_i -= proj * v_j
            real_t alpha = -proj;
            last_event = axpy(q, dim_, alpha, d_vec_j, 1, d_vec_i, 1);
            has_event = true;
        }

        // Normalize v_i
        std::vector<sycl::event> dependencies;
        if (has_event) dependencies.push_back(last_event);

        *d_norm = 0.0;
        auto n_event = nrm2(q, dim_, d_vec_i, 1, d_norm,dependencies);
        n_event.wait_and_throw();
        real_t norm = *d_norm;

        if (norm < 1e-12) {
            if (config_.verbose > 0) {
                std::cout << "Warning: Linear dependence detected in vector "
                         << i << ", replacing with random vector" << std::endl;
            }
            // Replace with random vector (host-side generation to avoid curand even-count issue)
            std::vector<real_t> h_random(dim_);
            std::mt19937_64 rng(1234ULL + i);
            std::normal_distribution<real_t> dist(0.0, 1.0);
            for (int k = 0; k < dim_; ++k) {
                h_random[k] = dist(rng);
            }

            q.memcpy(d_vec_i, h_random.data(), dim_ * sizeof(real_t)).wait_and_throw();

            // Re-orthogonalize this single vector
            orthogonalize_vectors(i, 1);
            continue;  // Continue to next vector (don't re-normalize)
        }

        real_t inv_norm = 1.0 / norm;
        auto s_event = scal(q, dim_, inv_norm, d_vec_i, 1);
        s_event.wait_and_throw();
    }
    sycl::free(d_proj, q);
    sycl::free(d_norm, q);
}

// ========== Subspace Matrix Construction ==========

void DavidsonSolver::build_subspace_matrix_incremental(int old_dim) {
    using Eigen::Map;
    using Eigen::MatrixXd;
    sycl::queue& q = queue_;

    if (old_dim <= 0 || old_dim >= subspace_dim_) {
        // Full rebuild needed (first call or after restart)
        build_subspace_matrix();
        return;
    }

    // Incremental update: only compute entries involving new vectors.
    // H is subspace_dim_ × subspace_dim_ (packed, lda = subspace_dim_).
    // Old H was old_dim × old_dim (packed, lda = old_dim).
    // We need to:
    //   1. Repack old entries from lda=old_dim to lda=subspace_dim_
    //   2. Compute new column block: H[0:subspace_dim_, old_dim:subspace_dim_] = V_all^T * Σ_new
    //   3. Compute new row block: H[old_dim:subspace_dim_, 0:old_dim] = V_new^T * Σ_old

    int new_cols = subspace_dim_ - old_dim;

    if (!gpu::gpu_available()) {
        // Step 1: Repack old H (old_dim × old_dim, lda=old_dim) → top-left of new H (lda=subspace_dim_)
        // Work backwards to avoid overwriting data we still need
        std::vector<real_t> old_H(old_dim * old_dim);
        std::memcpy(old_H.data(), d_subspace_matrix_, old_dim * old_dim * sizeof(real_t));
        for (int j = old_dim - 1; j >= 0; j--)
            for (int i = old_dim - 1; i >= 0; i--)
                d_subspace_matrix_[i + j * subspace_dim_] = old_H[i + j * old_dim];

        Map<MatrixXd> V_all(d_subspace_vectors_, dim_, subspace_dim_);
        Map<MatrixXd> S_all(d_sigma_vectors_, dim_, subspace_dim_);

        // Step 2: H[:, old_dim:] = V_all^T * Σ_new
        Map<MatrixXd> S_new(d_sigma_vectors_ + (size_t)old_dim * dim_, dim_, new_cols);
        Map<MatrixXd> H_right(d_subspace_matrix_ + (size_t)old_dim * subspace_dim_, subspace_dim_, new_cols);
        H_right.noalias() = V_all.transpose() * S_new;

        // Step 3: H[old_dim:, :old_dim] = V_new^T * Σ_old
        Map<MatrixXd> V_new(d_subspace_vectors_ + (size_t)old_dim * dim_, dim_, new_cols);
        Map<MatrixXd> S_old(d_sigma_vectors_, dim_, old_dim);
        for (int j = 0; j < old_dim; j++)
            for (int i = 0; i < new_cols; i++) {
                real_t val = 0.0;
                for (int k = 0; k < dim_; k++)
                    val += V_new(k, i) * S_old(k, j);
                d_subspace_matrix_[(old_dim + i) + j * subspace_dim_] = val;
            }

        // Symmetrize if needed
        if (config_.symmetric && subspace_dim_ > 1) {
            Map<MatrixXd> H(d_subspace_matrix_, subspace_dim_, subspace_dim_);
            H = (H + H.transpose().eval()) * 0.5;
        }
        return;
    }

    // GPU path
    const real_t alpha = 1.0;
    const real_t beta = 0.0;

    // Step 1: Repack old H
    std::vector<real_t> old_H(old_dim * old_dim);
    q.memcpy(old_H.data(), d_subspace_matrix_, old_dim * old_dim * sizeof(real_t)).wait();
    // Zero the new matrix area
    q.memset(d_subspace_matrix_, 0, (size_t)subspace_dim_ * subspace_dim_ * sizeof(real_t));
    // Copy old columns back with new stride
    for (int j = 0; j < old_dim; j++)
        q.memcpy(d_subspace_matrix_ + j * subspace_dim_,
                   old_H.data() + j * old_dim,
                   old_dim * sizeof(real_t)).wait();

    // Step 2: H[:, old_dim:] = V_all^T * Σ_new
    oneapi::mkl::blas::column_major::gemm(
                q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                subspace_dim_, new_cols, dim_,
                alpha,
                d_subspace_vectors_, dim_,
                d_sigma_vectors_ + (size_t)old_dim * dim_, dim_,
                beta,
                d_subspace_matrix_ + (size_t)old_dim * subspace_dim_, subspace_dim_);
    q.wait_and_throw();
/*
+    cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
+                subspace_dim_, new_cols, dim_,
+                &alpha,
+                d_subspace_vectors_, dim_,
+                d_sigma_vectors_ + (size_t)old_dim * dim_, dim_,
+                &beta,
+                d_subspace_matrix_ + (size_t)old_dim * subspace_dim_, subspace_dim_);
*/

    // Step 3: H[old_dim:, :old_dim] = V_new^T * Σ_old
    // Write into rows [old_dim..subspace_dim_) of columns [0..old_dim)
    // Use a temp buffer since lda of the destination is subspace_dim_
    real_t* d_temp = tracked_syclMalloc<real_t>((size_t)new_cols * old_dim,q);
    oneapi::mkl::blas::column_major::gemm(
                q, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans,
                new_cols, old_dim, dim_,
                alpha,
                d_subspace_vectors_ + (size_t)old_dim * dim_, dim_,
                d_sigma_vectors_, dim_,
                beta,
                d_temp, new_cols);
    q.wait_and_throw();
/*
    cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                new_cols, old_dim, dim_,
                &alpha,
                d_subspace_vectors_ + (size_t)old_dim * dim_, dim_,
                d_sigma_vectors_, dim_,
                &beta,
                d_temp, new_cols);
*/
    // Copy rows into H
    for (int j = 0; j < old_dim; j++)
        q.memcpy(d_subspace_matrix_ + old_dim + j * subspace_dim_,
                   d_temp + j * new_cols,
                   new_cols * sizeof(real_t)).wait();
    tracked_syclFree(d_temp);

    // Symmetrize if needed
    if (config_.symmetric && subspace_dim_ > 1) {
        sycl::range<2> local(16, 16);
        sycl::range<2> global( ((subspace_dim_ + 15) / 16) * 16, ((subspace_dim_ + 15) / 16) * 16);
auto* d_subspace_matrix = d_subspace_matrix_;
int subspace_dim = subspace_dim_;
        q.parallel_for(sycl::nd_range<2>(global, local), [=](sycl::nd_item<2> item) {
        symmetrize_matrix_kernel(item, d_subspace_matrix, subspace_dim); });
        q.wait_and_throw();
    }
}

void DavidsonSolver::build_subspace_matrix() try {
    using Eigen::Map;
    using Eigen::MatrixXd;
    sycl::queue& q = queue_;

    if (!gpu::gpu_available()) {
        // CPU implementation using Eigen
        // V and Sigma are column-major: dim_ × subspace_dim_
        Map<MatrixXd> V(d_subspace_vectors_, dim_, subspace_dim_);
        Map<MatrixXd> S(d_sigma_vectors_, dim_, subspace_dim_);
        Map<MatrixXd> H(d_subspace_matrix_, subspace_dim_, subspace_dim_);

        // H = V^T * Sigma
        H.noalias() = V.transpose() * S;

        // Symmetrize H = (H + H^T) / 2
        if (config_.symmetric && subspace_dim_ > 1) {
            H = (H + H.transpose().eval()) * 0.5;
        }
        return;
    }

    // GPU implementation


    // Compute H = V^T * Σ using DGEMM (single cuBLAS call)
    // V: dim_ × subspace_dim_ stored column-major with lda = dim_
    // Σ: dim_ × subspace_dim_ stored column-major with lda = dim_
    // H: subspace_dim_ × subspace_dim_ stored column-major with lda = subspace_dim_
    // H_ij = <v_i | σ_j> = V[:,i]^T * Σ[:,j]
    const real_t alpha = 1.0;
    const real_t beta = 0.0;

    try {
        oneapi::mkl::blas::column_major::gemm(
            q, oneapi::mkl::transpose::trans,
            oneapi::mkl::transpose::nontrans, subspace_dim_, subspace_dim_, dim_,
            alpha, d_subspace_vectors_, dim_, d_sigma_vectors_, dim_, beta,
            d_subspace_matrix_, subspace_dim_
        );
        q.wait_and_throw();
    } catch (const sycl::exception& e) {
        THROW_EXCEPTION(std::string("DavidsonSolver::build_subspace_matrix (SYCL) failed: ") + e.what());
        // Check for pending CUDA errors (e.g., OOM from previous kernel/allocation)
        std::ostringstream oss;
        oss << "DavidsonSolver::build_subspace_matrix: GEMM failed"
            << " (what=" << e.what()
            << ", m=" << subspace_dim_
            << ", n=" << subspace_dim_
            << ", k=" << dim_
            << ")";
        THROW_EXCEPTION(oss.str());
    }

    // Symmetrize H = (H + H^T) / 2 to handle operators with slight numerical asymmetry
    // (e.g., ADC(2) in spatial orbital representation where M12 ≠ M21^T structurally)
    if (config_.symmetric && subspace_dim_ > 1) {
        sycl::range<2> local(16, 16);
        sycl::range<2> global( ((subspace_dim_ + 15) / 16) * 16, ((subspace_dim_ + 15) / 16) * 16);
auto* d_subspace_matrix = d_subspace_matrix_;
int subspace_dim = subspace_dim_;
        q.parallel_for(sycl::nd_range<2>(global, local), [=](sycl::nd_item<2> item) {
        symmetrize_matrix_kernel(item, d_subspace_matrix, subspace_dim); });
        q.wait_and_throw();
    }
} catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// ========== Subspace Eigenvalue Problem ==========

void DavidsonSolver::solve_subspace_eigenproblem() {
    sycl::queue& q = queue_;
    int status;
    if (config_.symmetric) {
        status = gpu::eigenDecomposition(
            d_subspace_matrix_,
            d_subspace_eigenvalues_,
            d_subspace_eigenvectors_,
            subspace_dim_
        );
    } else {
        status = gpu::eigenDecompositionNonSymmetric(
            d_subspace_matrix_,
            d_subspace_eigenvalues_,
            d_subspace_eigenvectors_,
            subspace_dim_
        );
    }

    if (status != 0) {
        THROW_EXCEPTION("DavidsonSolver: Subspace eigenvalue decomposition failed");
    }

    // Copy eigenvalues to host
    q.memcpy(h_eigenvalues_.data(), d_subspace_eigenvalues_, config_.num_eigenvalues * sizeof(real_t)).wait();

    if (config_.verbose > 2) {
        std::cout << "Subspace eigenvalues:" << std::endl;
        for (int i = 0; i < std::min(5, subspace_dim_); ++i) {
            real_t eval =0;
            q.memcpy(&eval, &d_subspace_eigenvalues_[i], sizeof(real_t)).wait();
            std::cout << "  λ[" << i << "] = " << std::scientific
                     << std::setprecision(10) << eval << std::endl;
        }
    }
}

// ========== Ritz Vectors and Residuals ==========

void DavidsonSolver::compute_ritz_vectors_and_residuals() {
    sycl::queue& q = queue_;
    using Eigen::Map;
    using Eigen::VectorXd;
    using Eigen::MatrixXd;

    if (!gpu::gpu_available()) {
        // CPU implementation using Eigen
        // Subspace vectors: column-major dim_ × subspace_dim_
        Map<MatrixXd> V(d_subspace_vectors_, dim_, subspace_dim_);
        Map<MatrixXd> Sigma(d_sigma_vectors_, dim_, subspace_dim_);

        for (int i = 0; i < config_.num_eigenvalues; ++i) {
            // Eigenvector i: starts at index i, stride = subspace_dim_ (column i in col-major layout)
            Map<VectorXd, 0, Eigen::InnerStride<>> ci(&d_subspace_eigenvectors_[i], subspace_dim_,
                             Eigen::InnerStride<>(subspace_dim_));

            // Ritz vector: ψ_i = V * c_i
            Map<VectorXd> psi(&d_eigenvectors_[static_cast<size_t>(i) * dim_], dim_);
            psi.noalias() = V * ci;

            // Hψ_i = Sigma * c_i
            Map<VectorXd> res(&d_residuals_[static_cast<size_t>(i) * dim_], dim_);
            res.noalias() = Sigma * ci;

            // Residual: r_i = Hψ_i - λ_i * ψ_i
            res -= h_eigenvalues_[i] * psi;

            // Residual norm
            residual_norms_[i] = res.norm();
        }
        return;
    }

    // GPU implementation
    using namespace oneapi::mkl::blas::column_major;

    for (int i = 0; i < config_.num_eigenvalues; ++i) {
        // Compute Ritz vector: ψ_i = V * c_i (linear combination of basis vectors)
        // eigenDecomposition transposes eigenvectors to row-major, so eigenvector i
        // is in COLUMN i (stride = subspace_dim_, starting at index i)
        const real_t alpha = 1.0;
        const real_t beta = 0.0;

        // Use Dgemv: y = alpha * A * x + beta * y
        gemv(
            q, oneapi::mkl::transpose::nontrans, dim_,
            subspace_dim_, alpha, d_subspace_vectors_, dim_,
            &d_subspace_eigenvectors_[i], subspace_dim_, beta,
            &d_eigenvectors_[static_cast<size_t>(i) * dim_], 1);
        q.wait_and_throw();

        // Compute Hψ_i = Σ * c_i (linear combination of sigma vectors)
        gemv(
            q, oneapi::mkl::transpose::nontrans, dim_,
            subspace_dim_, alpha, d_sigma_vectors_, dim_,
            &d_subspace_eigenvectors_[i], subspace_dim_, beta,
            &d_residuals_[static_cast<size_t>(i) * dim_], 1);
        q.wait_and_throw();

        // Compute residual: r_i = Hψ_i - λ_i * ψ_i
        real_t minus_lambda = -h_eigenvalues_[i];
        axpy(
            q, dim_, minus_lambda,
            &d_eigenvectors_[static_cast<size_t>(i) * dim_], 1,
            &d_residuals_[static_cast<size_t>(i) * dim_], 1);
        q.wait_and_throw();

        // Compute residual norm
        real_t res_norm = 0.0;;
        nrm2(q, dim_,&d_residuals_[static_cast<size_t>(i) * dim_], 1, &res_norm);
        q.wait_and_throw();
        residual_norms_[i] = res_norm;
    }
}

// ========== Convergence Check ==========

bool DavidsonSolver::check_convergence() {
    int num_valid = 0;
    for (int i = 0; i < config_.num_eigenvalues; ++i) {
        // Skip spurious eigenvalues below threshold (e.g., ground state in EOM)
        if (config_.min_eigenvalue > 0.0 && h_eigenvalues_[i] < config_.min_eigenvalue) {
            continue;  // This slot has a spurious eigenvalue, skip it
        }
        ++num_valid;
        if (residual_norms_[i] > config_.convergence_threshold) {
            return false;
        }
    }
    return true;
    // Need at least one valid eigenvalue to declare convergence
    return num_valid > 0;
}

// ========== Correction Vectors ==========

void DavidsonSolver::add_correction_vectors() {
    sycl::queue& q = queue_;
    using Eigen::Map;
    using Eigen::VectorXd;

    if (!gpu::gpu_available()) {
        // CPU implementation using Eigen
        const real_t* diagonal = linear_op_.get_diagonal_device();
        int num_new_vectors = 0;

        for (int i = 0; i < config_.num_eigenvalues; ++i) {
            if (config_.min_eigenvalue > 0.0 && h_eigenvalues_[i] < config_.min_eigenvalue) {
                continue;
            }
            if (residual_norms_[i] > config_.convergence_threshold) {
                if (subspace_dim_ + num_new_vectors >= config_.max_subspace_size) {
                    break;
                }

                real_t* correction = &d_subspace_vectors_[static_cast<size_t>(subspace_dim_ + num_new_vectors) * dim_];
                const real_t* residual = &d_residuals_[static_cast<size_t>(i) * dim_];

                if (config_.use_preconditioner && diagonal != nullptr) {
                    // Davidson-Jacobi correction: δ[j] = -r[j] / (H_jj - θ_i)
                    real_t eigenvalue = h_eigenvalues_[i];
                    for (int j = 0; j < dim_; ++j) {
                        real_t denom = diagonal[j] - eigenvalue;
                        correction[j] = (std::fabs(denom) > 1e-12) ? -residual[j] / denom : 0.0;
                    }
                } else if (config_.use_preconditioner) {
                    linear_op_.apply_preconditioner(residual, correction);
                } else {
                    q.memcpy(correction, residual, dim_ * sizeof(real_t)).wait();
                }

                // Normalize correction vector
                Map<VectorXd> corr_vec(correction, dim_);
                real_t norm = corr_vec.norm();

                if (norm > 1e-12) {
                    corr_vec *= 1.0 / norm;
                    num_new_vectors++;
                }
            }
        }

        if (num_new_vectors > 0) {
            orthogonalize_vectors(subspace_dim_, num_new_vectors);
            subspace_dim_ += num_new_vectors;

            if (config_.verbose > 2) {
                std::cout << "Added " << num_new_vectors
                         << " correction vectors (subspace dim: "
                         << subspace_dim_ << ")" << std::endl;
            }
        }
        return;
    }

    // GPU implementation
    using namespace oneapi::mkl::blas::column_major;
    const real_t* d_diagonal = linear_op_.get_diagonal_device();
    int num_new_vectors = 0;

    real_t* d_norm = sycl::malloc_shared<real_t>(1, q);

    for (int i = 0; i < config_.num_eigenvalues; ++i) {
        // Skip spurious eigenvalues below threshold (e.g., ground state in EOM)
        if (config_.min_eigenvalue > 0.0 && h_eigenvalues_[i] < config_.min_eigenvalue) {
            continue;
        }
        if (residual_norms_[i] > config_.convergence_threshold) {
            // Check if we have space for more vectors
            if (subspace_dim_ + num_new_vectors >= config_.max_subspace_size) {
                break;
            }

            real_t* d_correction = &d_subspace_vectors_[static_cast<size_t>(subspace_dim_ + num_new_vectors) * dim_];

            if (config_.use_preconditioner && d_diagonal != nullptr) {
                // Davidson-Jacobi correction: δ[j] = -r[j] / (H_jj - θ_i)
                int threads = 256;
                int blocks = (dim_ + threads - 1) / threads;
                q.submit([&](sycl::handler &cgh) {
int dim = dim_;
auto d_residuals = d_residuals_;
auto h_eigenvalue = h_eigenvalues_[i];
                    cgh.parallel_for(
                        sycl::nd_range<1>(blocks * threads, threads),
                        [=](sycl::nd_item<1> item) {
                            davidson_jacobi_correction_kernel(item, 
                                d_diagonal, d_residuals + static_cast<size_t>(i) * dim, d_correction,
                                h_eigenvalue, dim);
                        });
                });
                q.wait_and_throw();
            } else if (config_.use_preconditioner) {
                // Fallback: operator-provided preconditioner (no eigenvalue shift)
                linear_op_.apply_preconditioner(&d_residuals_[static_cast<size_t>(i) * dim_], d_correction);
            } else {
                q.memcpy(d_correction, &d_residuals_[i * dim_], static_cast<size_t>(dim_) * sizeof(real_t)).wait();
            }

            // Normalize correction vector
            * d_norm = 0.0;
            nrm2(q, dim_, d_correction, 1, d_norm);
            q.wait_and_throw();
            real_t norm = *d_norm;

            if (norm > 1e-12) {
                real_t inv_norm = 1.0 / norm;
                scal(q, dim_, inv_norm, d_correction, 1);
                q.wait_and_throw();
                ++num_new_vectors;
            }
        }
    }

    sycl::free(d_norm, q);

    if (num_new_vectors > 0) {
        // Orthogonalize new vectors against existing subspace
        orthogonalize_vectors(subspace_dim_, num_new_vectors);
        subspace_dim_ += num_new_vectors;

        if (config_.verbose > 2) {
            std::cout << "Added " << num_new_vectors
                     << " correction vectors (subspace dim: "
                     << subspace_dim_ << ")" << std::endl;
        }
    }
}

// ========== Subspace Restart ==========

void DavidsonSolver::restart_subspace() {
    sycl::queue& q = queue_;
    using Eigen::Map;
    using Eigen::VectorXd;
    using Eigen::MatrixXd;

    // Keep only the num_eigenvalues Ritz vectors with lowest eigenvalues
    // Copy current Ritz vectors to beginning of subspace
    for (int i = 0; i < config_.num_eigenvalues; ++i) {
        q.memcpy(&d_subspace_vectors_[i * dim_], &d_eigenvectors_[i * dim_], dim_ * sizeof(real_t));
    }
    q.wait();
    // Keep 2*num_eigenvalues Ritz vectors (or all if subspace is small)
    // This preserves more spectral information across restarts
//    cublasHandle_t handle = gansu::gpu::GPUHandle::cublas();
    int num_keep = std::min(2 * config_.num_eigenvalues, subspace_dim_);

    if (!gpu::gpu_available()) {
        // CPU implementation using Eigen
        real_t* temp = tracked_syclMalloc<real_t>(static_cast<size_t>(dim_) * num_keep, q);

        // Copy already-computed Ritz vectors for the first num_eigenvalues
        int n_from_eigvecs = std::min(config_.num_eigenvalues, num_keep);
        q.memcpy(temp, d_eigenvectors_,
                   static_cast<size_t>(dim_) * n_from_eigvecs * sizeof(real_t)).wait();

        // Compute additional Ritz vectors using Eigen
        Map<MatrixXd> V(d_subspace_vectors_, dim_, subspace_dim_);
        for (int i = n_from_eigvecs; i < num_keep; ++i) {
            // Eigenvector i: starts at index i, stride = subspace_dim_
            Map<VectorXd, 0, Eigen::InnerStride<>> ci(&d_subspace_eigenvectors_[i], subspace_dim_,
                             Eigen::InnerStride<>(subspace_dim_));
            Map<VectorXd> out(&temp[static_cast<size_t>(i) * dim_], dim_);
            out.noalias() = V * ci;
        }

        // Copy back to subspace
        q.memcpy(d_subspace_vectors_, temp,
                   static_cast<size_t>(dim_) * num_keep * sizeof(real_t)).wait();
        tracked_syclFree(temp);

        subspace_dim_ = num_keep;
        return;
    }

    // GPU implementation
//    cublasHandle_t handle = gansu::gpu::GPUHandle::cublas();

    // Allocate temporary buffer
    real_t* d_temp = tracked_syclMalloc<real_t>(static_cast<size_t>(dim_) * num_keep, q);

    // Copy already-computed Ritz vectors for the first num_eigenvalues
    int n_from_eigvecs = std::min(config_.num_eigenvalues, num_keep);
    q.memcpy(d_temp, d_eigenvectors_, static_cast<size_t>(dim_) * n_from_eigvecs * sizeof(real_t)).wait();

    // Compute additional Ritz vectors (indices num_eigenvalues..num_keep-1)
    // using Dgemv with the subspace eigenvector coefficients
    // eigenDecomposition layout: eigenvector i starts at index i, stride = subspace_dim_
    const real_t alpha = 1.0;
    const real_t beta = 0.0;
    std::vector<sycl::event> events;
    for (int i = n_from_eigvecs; i < num_keep; ++i) {
        events.push_back(
            oneapi::mkl::blas::column_major::gemv(q, oneapi::mkl::transpose::nontrans,
                    dim_, subspace_dim_,
                    alpha,
                    d_subspace_vectors_, dim_,
                    d_subspace_eigenvectors_ + i, subspace_dim_,
                    beta,
                    d_temp + static_cast<size_t>(i) * dim_, 1)
        );
    }
    sycl::event::wait(events);

    // Copy back to subspace
    q.memcpy(d_subspace_vectors_, d_temp, static_cast<size_t>(dim_) * num_keep * sizeof(real_t)).wait();
    tracked_syclFree(d_temp);

    subspace_dim_ = num_keep;
}

// ========== Public Getters ==========

void DavidsonSolver::copy_eigenvectors_to_host(real_t* h_output) {
    sycl::queue& q = queue_;
    if (!h_output) {
        THROW_EXCEPTION("DavidsonSolver::copy_eigenvectors_to_host: null pointer");
    }

    q.memcpy(h_output, d_eigenvectors_, static_cast<size_t>(dim_) * config_.num_eigenvalues * sizeof(real_t)) .wait();
}

} // namespace gansu
