// C interface to the Metal kernels extracted from libccv/nnc (see ../README.md).
//
// The library generates, compiles and caches the pipelines and chooses tile
// configurations the way ccv does; the caller encodes the dispatches into its
// own command buffer and owns every buffer. Metal objects cross this interface
// as void pointers (id<MTLDevice>, id<MTLComputePipelineState>), so callers
// written in Objective-C, C or C++ can use it without metal-cpp.
#ifndef NNC_KERNELS_H
#define NNC_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct nnck_context nnck_context;

// Precision of activations, row scales, bias and output.
enum nnck_io {
    NNCK_IO_FP16 = 0,
    NNCK_IO_BF16 = 1,
    NNCK_IO_FP32 = 2,
};

// Creates a context for mtl_device (id<MTLDevice>, retained by the context).
// Returns NULL unless the GPU has Neural Accelerators (GPU family Apple10).
nnck_context* nnck_context_create(void* mtl_device);
void nnck_context_destroy(nnck_context* context);
// GPU core count read from the IORegistry (0 if unknown); it selects tiles.
uint32_t nnck_context_core_count(const nnck_context* context);

typedef struct {
    void* pipeline;  // id<MTLComputePipelineState>, owned by the context
    uint64_t threadgroups[3];
    uint64_t threads[3];
} nnck_dispatch;

// Row-wise INT8 x INT8 -> INT32 matrix multiplication on the Neural
// Accelerators (ccv's NAInt8MatMul): C[m][n] = (sum_k A[m][k] * B[n][k]) *
// a_scale[m] * b_scale[n] (+ bias[n]). A is quantized per row by the plan's
// quantize dispatch; B and its row scales are prepared offline.
typedef struct {
    uint32_t M;  // activation rows (tokens)
    uint32_t N;  // output features (weight rows)
    uint32_t K;  // input features
    uint32_t io;  // enum nnck_io
    uint8_t bias;
    // Rotate each group of 256 consecutive features with the regular
    // Hadamard matrix (H4 Kronecker power, normalised by 1/16) before
    // quantizing; the weights must be rotated the same way (ConvRot).
    uint8_t hadamard256;
} nnck_int8_matmul_params;

typedef struct {
    // Buffers: 0 source activations [M][K] (io), 1 INT8 codes [M][K],
    // 2 row scales [M] (io). Needs 16-byte aligned rows when K % 4 == 0.
    nnck_dispatch quantize;
    // small_m == 0, one dispatch: 0 INT8 codes [M][K], 1 INT8 weights [N][K],
    // 2 output [M][N] (io), 3 activation scales [M] (io), 4 weight scales [N]
    // (io), 5 bias [N] (io, only with bias).
    // small_m != 0, two dispatches: matmul binds 0 weights, 1 codes,
    // 2 partials (partials_bytes of scratch); reduce binds 0 partials,
    // 1 output, 2 activation scales, 3 weight scales, 4 bias (with bias).
    nnck_dispatch matmul;
    uint8_t small_m;
    nnck_dispatch reduce;
    size_t partials_bytes;
    // Chosen configuration, for logs and benchmarks.
    uint16_t block[3];
    uint16_t simdgroups;
    uint8_t register_operands;
} nnck_int8_matmul_plan;

// Returns 1 and fills plan when the kernel supports the shape, else 0.
// Pipelines are created on first use of a shape and cached in the context.
int nnck_int8_matmul_plan_get(nnck_context* context, const nnck_int8_matmul_params* params, nnck_int8_matmul_plan* plan);

// Scratch bytes the plan of params needs besides the activation codes and
// scales (the small-M partials), without creating pipelines; 0 if the shape
// is unsupported or needs none.
size_t nnck_int8_matmul_scratch_bytes(const nnck_int8_matmul_params* params);

// Only the activation quantizer of NAInt8MatMul (same buffers as
// nnck_int8_matmul_plan.quantize), for activations shared by several matmuls.
int nnck_int8_quantize_get(nnck_context* context, uint32_t M, uint32_t K, uint32_t io, uint8_t hadamard256, nnck_dispatch* dispatch);

#ifdef __cplusplus
}
#endif

#endif
