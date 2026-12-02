cmake_minimum_required(VERSION 3.31)
project(GANSU LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_SYCL_ARCHITECTURES 80 86)

# SYCL を有効化
add_compile_options(-fsycl)
add_link_options(-fsycl)

include(FetchContent)
FetchContent_Declare(
    googletest
    URL https://github.com/google/googletest/archive/refs/tags/v1.15.2.zip
)
FetchContent_MakeAvailable(googletest)

link_directories(${CMAKE_SOURCE_DIR}/../build_sycl)

find_package(MKL CONFIG REQUIRED)

# GPU test source files
set(GPU_TEST_SOURCES
    test_gpu_manager.dp.cpp
    test_gpu_kernels.dp.cpp
    test_davidson_solver.dp.cpp
    test_validation.dp.cpp
    test_rys_quadrature.dp.cpp
)

# CPU backend test source files (separate executable to avoid GPU state pollution)
set(CPU_TEST_SOURCES
    test_cpu_backend.dp.cpp
)

add_executable(test_runner ${GPU_TEST_SOURCES})
target_include_directories(test_runner PRIVATE ${CMAKE_SOURCE_DIR}/../include_sycl)

target_link_libraries(test_runner
#    gansu
    "${CMAKE_CURRENT_SOURCE_DIR}/../build_sycl/libgansu.a"

    int1e
    int2e
    int2e_hash
    int2c2e
    int3c2e
    int2e_direct

    grad_w
    grad_s
    grad_k
    grad_v
    grad_g

    rys_eri
    rys_eri_direct
    rys_eri_mp2

    rys_grad_g
    rys_hessian_g

    hessian_s
    hessian_k
    hessian_v
    hessian_w
    MKL::MKL_SYCL
    gtest
    gtest_main
)

enable_testing()
add_test(NAME GANSU_Tests COMMAND test_runner)
