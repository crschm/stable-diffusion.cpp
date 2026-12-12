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
    // Write the output in FP16 whatever io is (activations, scales and bias
    // stay in io). Native path only: a shape that takes the small-M path is
    // refused. Addition of this fork, not in ccv.
    uint8_t out_fp16;
    // The quantizer reads FP16 activations; its row scales stay in io. Fork addition.
    uint8_t src_fp16;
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

// As nnck_int8_quantize_get with FP16 source activations and row scales in io
// (fork addition).
int nnck_int8_quantize_f16_source_get(nnck_context* context, uint32_t M, uint32_t K, uint32_t io, uint8_t hadamard256, nnck_dispatch* dispatch);

// Message of the last refusal or pipeline failure of the context (empty if
// none). Generator preconditions and Metal compile errors never abort the
// process; the call that hit them returns 0 and later calls for the same
// shape are refused at once.
const char* nnck_context_last_error(const nnck_context* context);

typedef struct {
    void* buffer;  // id<MTLBuffer>
    size_t offset;
} nnck_buffer;

// Quantized scaled dot-product attention on the Neural Accelerators (ccv's
// NAInt8Attention, forward, not causal). Q is quantized per 16 rows and head,
// K and V per 64 rows and head; softmax(scale * Q K^T + mask) V.
// Layouts (row-major): Q and O [batch][R][Hq][D], K and V [batch][C][Hk][D],
// mask [mask_batches][R][C] (additive, values <= -FLT_MAX / 2 count as
// masked), all in the io precision.
typedef struct {
    uint32_t R, C, D, Hq, Hk, batch;
    float scale;
    uint32_t io;  // enum nnck_io
    uint8_t masked;
    uint8_t hadamard;     // rotate Q and K per head (Draw Things' Qwen Image setting)
    uint8_t quantize_pv;  // quantize softmax(QK) and V as well
    uint32_t mask_batches;
} nnck_attention_params;

// Workspace the encode call needs, without creating pipelines; 0 if refused.
size_t nnck_attention_scratch_bytes(const nnck_context* context, const nnck_attention_params* params);

// Encodes the attention into command_buffer (id<MTLCommandBuffer>) as one
// compute encoder. Returns 1, or 0 without encoding anything (reason in
// nnck_context_last_error). mask may be NULL unless params->masked.
int nnck_attention_encode(nnck_context* context, const nnck_attention_params* params, void* command_buffer,
                          const nnck_buffer* q, const nnck_buffer* k, const nnck_buffer* v, const nnck_buffer* o,
                          const nnck_buffer* mask, const nnck_buffer* scratch, size_t scratch_bytes);

// ---- Metal FlashAttention without Neural Accelerators ----
//
// ccv's AttentionKernel (forward, not causal), the kernel Draw Things runs on
// GPUs without Neural Accelerators. ccv's AttentionDescriptor picks the tiles
// by GPU family: Apple9 (M3, M4; the M5 belongs to it as well) gets the Apple9
// table, Apple7 and Apple8 (M1, M2) the table with asynchronous loads. This
// context is separate from nnck_context and works on every GPU from Apple7 on,
// Apple10 included (for comparisons); the caller decides where to use it.
typedef struct nnck_mfa_context nnck_mfa_context;

// NULL unless the GPU belongs to family Apple7 or later (ccv's requirement for MFA).
nnck_mfa_context* nnck_mfa_context_create(void* mtl_device);
void nnck_mfa_context_destroy(nnck_mfa_context* context);
// The last refusal or failure; the text stays valid until the next call on the same thread.
const char* nnck_mfa_context_last_error(const nnck_mfa_context* context);

// softmax(scale * Q K^T + mask) V. Layouts (row-major): Q [batch][R][Hq][D] in
// FP16, K and V [batch][C][Hk][D] in FP16, O [batch][R][Hq][D] in FP32 (MFA
// writes O in FP32 for FP16 inputs), mask [mask_batches][R][C] in FP16
// (additive, values <= -32752 count as masked). Head h of Q reads head
// h / (Hq / Hk) of K and V.
typedef struct {
    uint32_t R, C, D, Hq, Hk, batch;
    float scale;
    uint8_t masked;
    // Keep S and P in FP32 (ccv's `upcast`); 0 keeps them in FP16 as Draw
    // Things does by default.
    uint8_t fp32_intermediates;
    uint32_t mask_batches;
} nnck_mfa_attention_params;

// Builds the pipelines of params (cached per shape) and returns the scratch
// bytes nnck_mfa_attention_encode needs (log-sum-exp, block mask); 0 if the
// shape is refused or the pipelines failed to build (reason in
// nnck_mfa_context_last_error). Later calls with the same params are cache hits.
size_t nnck_mfa_attention_prepare(nnck_mfa_context* context, const nnck_mfa_attention_params* params);

// Encodes the attention into command_buffer (id<MTLCommandBuffer>) as one
// compute encoder. Returns 1, or 0 without encoding anything (reason in
// nnck_mfa_context_last_error). mask may be NULL unless params->masked.
int nnck_mfa_attention_encode(nnck_mfa_context* context, const nnck_mfa_attention_params* params, void* command_buffer,
                              const nnck_buffer* q, const nnck_buffer* k, const nnck_buffer* v, const nnck_buffer* o,
                              const nnck_buffer* mask, const nnck_buffer* scratch, size_t scratch_bytes);

#ifdef __cplusplus
}
#endif

#endif
