cmake_minimum_required(VERSION 3.20)
project(nnc_kernels LANGUAGES C CXX)

# Metal kernels of libccv/nnc (BSD-3-Clause, see COPYING and README.md):
# INT8 matmul and quantized attention on the Neural Accelerators, and the
# FP16 attention of Metal FlashAttention for GPUs without them.

if (NOT APPLE)
    message(FATAL_ERROR "nnc-kernels needs Metal (Apple platforms)")
endif()

option(NNCK_BUILD_TESTS "nnc-kernels: build the self-test" OFF)

set(NNCK_MFA "${CMAKE_CURRENT_SOURCE_DIR}/lib/nnc/mfa")
add_library(nnc_kernels STATIC
    src/nnc_kernels.cpp
    ${NNCK_MFA}/Metal.cpp
    src/nnc_error.cpp
    ${NNCK_MFA}/kernels/CodeWriter.cpp
    ${NNCK_MFA}/kernels/NAInt8MatMulDescriptor.cpp
    ${NNCK_MFA}/kernels/NAInt8MatMulKernelDescriptor.cpp
    ${NNCK_MFA}/kernels/NAInt8MatMulKernel.cpp
    ${NNCK_MFA}/kernels/NAInt8MatMulSmallMDescriptor.cpp
    ${NNCK_MFA}/kernels/NAInt8MatMulSmallMKernelDescriptor.cpp
    ${NNCK_MFA}/kernels/NAInt8MatMulSmallMKernel.cpp
    ${NNCK_MFA}/kernels/NAInt8AttentionDescriptor.cpp
    ${NNCK_MFA}/kernels/NAInt8AttentionKernelDescriptor.cpp
    ${NNCK_MFA}/kernels/NAInt8AttentionKernel.cpp
    src/nnc_mfa_attention.cpp
    src/nnc_mfa_precompiled.cpp
    ${NNCK_MFA}/kernels/GEMMHeaders.cpp
    ${NNCK_MFA}/kernels/AttentionDescriptor.cpp
    ${NNCK_MFA}/kernels/AttentionKernelDescriptor.cpp
    ${NNCK_MFA}/kernels/AttentionKernel.cpp)
set_target_properties(nnc_kernels PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
target_include_directories(nnc_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(nnc_kernels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/lib" "${NNCK_MFA}")
target_link_libraries(nnc_kernels PUBLIC
    "-framework Foundation" "-framework Metal" "-framework QuartzCore"
    "-framework IOKit" "-framework CoreFoundation")

if (NNCK_BUILD_TESTS)
    add_executable(nnck_selftest tests/nnck_selftest.cpp)
    set_target_properties(nnck_selftest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(nnck_selftest PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/lib" "${NNCK_MFA}")
    target_link_libraries(nnck_selftest PRIVATE nnc_kernels)
endif()
