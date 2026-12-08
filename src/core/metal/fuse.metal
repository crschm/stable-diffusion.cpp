// Fused kernels of the sd.cpp fork. The Hadamard-256 stages and the row
// maximum reduction of the quantizing kernels follow libccv/nnc's
// quantize_activation (lib/nnc/mfa/kernels/NAInt8MatMulKernel.cpp, BSD-3-Clause,
// Copyright (c) Liu Liu; see third_party/nnc-kernels/COPYING).

#include <metal_stdlib>
using namespace metal;

// CONCAT -> [PERMUTE] -> CPY to F16 in one pass: each thread writes four
// consecutive F16 values of the contiguous destination, reading them from
// whichever F32 concat source holds the element. `map[m]` is the concat
// dimension that destination dimension m walks (identity without PERMUTE);
// dimension 0 is the same on both sides and rows are float-aligned.
struct ConcatCastParams {
    uint ne[4];      // destination
    uint map[4];
    uint dim, split; // concat dimension, a's extent along it
    ulong a_nb[4];
    ulong b_nb[4];
};

kernel void sd_concat_cast_f16(device const char* a [[buffer(0)]],
                               device const char* b [[buffer(1)]],
                               device half4* dst [[buffer(2)]],
                               constant ConcatCastParams& p [[buffer(3)]],
                               uint3 gid [[thread_position_in_grid]]) {
    const uint q0 = gid.x * 4;
    if (q0 >= p.ne[0] || gid.y >= p.ne[1] || gid.z >= p.ne[2] * p.ne[3])
        return;
    uint j[4] = {q0, gid.y, gid.z % p.ne[2], gid.z / p.ne[2]};
    uint c[4];
    for (int m = 0; m < 4; ++m)
        c[p.map[m]] = j[m];
    device const char* src;
    ulong offset = 0;
    if (c[p.dim] < p.split) {
        src = a;
        for (int k = 0; k < 4; ++k)
            offset += ulong(c[k]) * p.a_nb[k];
    } else {
        src = b;
        c[p.dim] -= p.split;
        for (int k = 0; k < 4; ++k)
            offset += ulong(c[k]) * p.b_nb[k];
    }
    const float4 v = *(device const packed_float4*)(src + offset);
    const ulong row = (ulong(j[3]) * p.ne[2] + j[2]) * p.ne[1] + j[1];
    dst[(row * p.ne[0] + q0) / 4] = half4(v);
}

// MUL(h, gate) -> ADD(residual): out = residual + h * gate with the gate one
// row broadcast over all rows; the product and the sum are rounded apart, as
// ggml's MUL and ADD kernels do (the library compiles with fast math off).
kernel void sd_gated_residual(device const float4* h [[buffer(0)]],
                              device const float4* gate [[buffer(1)]],
                              device const float4* residual [[buffer(2)]],
                              device float4* dst [[buffer(3)]],
                              constant uint2& p [[buffer(4)]],  // row length / 4, element count / 4
                              uint i [[thread_position_in_grid]]) {
    if (i >= p.y)
        return;
    const float4 m = h[i] * gate[i % p.x];
    dst[i]         = residual[i] + m;
}

// SWIGLU -> quantize_i8_convrot(256): the activation of the INT8 MLP output
// projection computed, rotated and quantized in one pass, without the F32
// SWIGLU tensor. The SWIGLU arithmetic is ggml's kernel_swiglu (silu of the
// first half times the second half); rotation, row scale and rounding are
// nnc's quantize_activation with hadamard256 (NAInt8MatMulKernel.cpp), whose
// packed layout int8.mm reads: row-major INT8 rows, then one F32 scale per row
// at scale_offset. This library compiles with default (fast) math, as ggml's
// and nnc's do. One threadgroup of 256 threads per row.
constant uint SWQ_K [[function_constant(0)]];

struct SwigluQuantParams {
    ulong src_row;      // bytes between rows of the gate/up tensor
    ulong scale_offset; // bytes from the packed base to the first row scale
    uint rows;
};

template <typename T>
static inline void swiglu_quantize_h256(device const char* src, device char* dst, constant SwigluQuantParams& p, uint tid,
                                        ushort sgid, ushort lane_id, uint3 tgid, threadgroup float* scratch) {
    const uint row = tgid.x;
    if (row >= p.rows)
        return;
    device const T* gate = (device const T*)(src + ulong(row) * p.src_row);
    device const T* up   = gate + SWQ_K;
    float local_max          = 0.0f;
    const uint groups_per_simd = (SWQ_K / 256 + 8 - 1) / 8;
    float4 rotated[64];
    #pragma clang loop unroll(full)
    for (uint g = 0; g < groups_per_simd; ++g) {
        const uint group = g * 8 + sgid;
        float4 x[2];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            const uint k = group * 256 + j * 128 + lane_id * 4;
            float4 v = float4(0);
            if (group < SWQ_K / 256) {
                float s[4];
                for (uint e = 0; e < 4; ++e) {
                    const float x0   = float(gate[k + e]);
                    const float x1   = float(up[k + e]);
                    const float silu = x0 / (1.0f + exp(-x0));
                    s[e]             = silu * x1;
                }
                v = float4(s[0], s[1], s[2], s[3]);
            }
            v = (v.x + v.y + v.z + v.w) - 2.0f * v.wzyx;
            #pragma clang loop unroll(full)
            for (ushort stride = 1; stride <= 4; stride *= 4) {
                const float4 a = simd_shuffle_xor(v, stride);
                const float4 b = simd_shuffle_xor(v, ushort(stride * 2));
                const float4 c = simd_shuffle_xor(v, ushort(stride * 3));
                v = ((v + a) + b) - c;
            }
            x[j] = v;
        }
        const float4 a = simd_shuffle_xor(x[0], 16);
        const float4 b = simd_shuffle_xor(x[1], 16);
        rotated[g * 2]     = (((x[0] + a) + x[1]) - b) * (1.0f / 16.0f);
        rotated[g * 2 + 1] = (((x[1] + b) + x[0]) - a) * (1.0f / 16.0f);
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 2; ++j) {
            const float4 v = abs(rotated[g * 2 + j]);
            local_max = max(local_max, max(max(v.x, v.y), max(v.z, v.w)));
        }
    }
    float value = local_max;
    value = max(value, simd_shuffle_xor(value, 16));
    value = max(value, simd_shuffle_xor(value, 8));
    value = max(value, simd_shuffle_xor(value, 4));
    value = max(value, simd_shuffle_xor(value, 2));
    value = max(value, simd_shuffle_xor(value, 1));
    if (lane_id == 0)
        scratch[sgid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgid == 0) {
        value = lane_id < 8 ? scratch[lane_id] : 0.0f;
        value = max(value, simd_shuffle_xor(value, 16));
        value = max(value, simd_shuffle_xor(value, 8));
        value = max(value, simd_shuffle_xor(value, 4));
        value = max(value, simd_shuffle_xor(value, 2));
        value = max(value, simd_shuffle_xor(value, 1));
        if (lane_id == 0)
            scratch[0] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float max_abs   = scratch[0];
    const float scale     = max_abs > 0.0f ? max_abs / 127.0f : (1.0f / 127.0f);
    const float inv_scale = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
    if (tid == 0)
        ((device float*)(dst + p.scale_offset))[row] = scale;
    device char4* dst4 = reinterpret_cast<device char4*>(dst + ulong(row) * SWQ_K);
    #pragma clang loop unroll(full)
    for (uint g = 0; g < groups_per_simd; ++g) {
        const uint group = g * 8 + sgid;
        if (group < SWQ_K / 256) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                const int4 rounded = int4(rint(rotated[g * 2 + j] * inv_scale));
                dst4[group * 64 + j * 32 + lane_id] = char4(clamp(rounded, int4(-127), int4(127)));
            }
        }
    }
}

// F32 gate/up (as before) and F16 gate/up (the nnc linear's F16 output, then
// SWIGLU in F16 and a CPY to F32 that this kernel skips): same arithmetic in F32.
kernel void sd_swiglu_quantize_h256(device const char* src [[buffer(0)]], device char* dst [[buffer(1)]],
                                    constant SwigluQuantParams& p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                                    ushort sgid [[simdgroup_index_in_threadgroup]], ushort lane_id [[thread_index_in_simdgroup]],
                                    uint3 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float scratch[8];
    swiglu_quantize_h256<float>(src, dst, p, tid, sgid, lane_id, tgid, scratch);
}

kernel void sd_swiglu_quantize_h256_f16(device const char* src [[buffer(0)]], device char* dst [[buffer(1)]],
                                        constant SwigluQuantParams& p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]],
                                        ushort sgid [[simdgroup_index_in_threadgroup]], ushort lane_id [[thread_index_in_simdgroup]],
                                        uint3 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float scratch[8];
    swiglu_quantize_h256<half>(src, dst, p, tid, sgid, lane_id, tgid, scratch);
}

// NORM -> MUL(row) -> quantize_i8_convrot(256) for rows of 4096: the
// modulated LayerNorm in front of an INT8 linear, rotated and quantized
// without the F32 norm tensor. 1024 threads per row, one float4 each, so the
// mean and variance reductions are ggml's kernel_norm_mul_f32_4 for
// ne00 = 4096 (nth = 1024) step by step; rotation, row scale and rounding are
// nnc's quantize_activation with hadamard256, the two 128-column halves of
// a 256 group living in neighbouring SIMD groups. Default (fast) math.
struct NormQuantParams {
    ulong x_row;        // bytes between input rows
    ulong f_row;        // bytes between rows of the multiplier (0: one row for all)
    ulong scale_offset; // bytes from the packed base to the first row scale
    uint rows;
    float eps;
    uint zero;          // always 0, see the rounding note below
};

kernel void sd_norm_mul_quantize_h256(device const char* src [[buffer(0)]],
                                      device const char* mul [[buffer(1)]],
                                      device char* dst [[buffer(2)]],
                                      constant NormQuantParams& p [[buffer(3)]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      ushort sgitg [[simdgroup_index_in_threadgroup]],
                                      ushort tiisg [[thread_index_in_simdgroup]],
                                      uint3 tgid [[threadgroup_position_in_grid]]) {
    threadgroup float shmem_f32[32];
    threadgroup float4 halves[1024];
    const uint row = tgid.x;
    if (row >= p.rows)
        return;
    device const float4* x  = (device const float4*)(src + ulong(row) * p.x_row);
    device const float4* f0 = (device const float4*)(mul + ulong(row) * p.f_row);

    float4 sumft = float4(0.0f);
    sumft += x[tid];
    float sumf = dot(sumft, float4(1.0f));
    sumf       = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0)
        shmem_f32[sgitg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf             = shmem_f32[tiisg];
    sumf             = simd_sum(sumf);
    const float mean = sumf / 4096;

    float4 y = x[tid] - mean;
    sumf     = 0.0f;
    sumf += dot(y, y);
    sumf = simd_sum(sumf);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0)
        shmem_f32[sgitg] = sumf;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sumf                 = shmem_f32[tiisg];
    sumf                 = simd_sum(sumf);
    const float variance = sumf / 4096;
    const float scale    = 1.0f / sqrt(variance + p.eps);
    float4 v             = (y * scale) * f0[tid];
    // ggml stores this product and nnc's quantizer loads it: keep it a rounded
    // value here too, so no multiply-add is contracted across the two steps.
    v = as_type<float4>(as_type<uint4>(v) ^ uint4(p.zero));

    // nnc: group g = 256 columns, half j = 128 columns, lane = 4 columns.
    v = (v.x + v.y + v.z + v.w) - 2.0f * v.wzyx;
    for (ushort stride = 1; stride <= 4; stride *= 4) {
        const float4 a = simd_shuffle_xor(v, stride);
        const float4 b = simd_shuffle_xor(v, ushort(stride * 2));
        const float4 c = simd_shuffle_xor(v, ushort(stride * 3));
        v = ((v + a) + b) - c;
    }
    const uint j = sgitg % 2;
    halves[tid]  = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint partner = j ? tid - 32 : tid + 32;  // the other half's thread, same lane
    const float4 own   = v;
    const float4 other = halves[partner];
    const float4 own_x = simd_shuffle_xor(own, 16);
    const float4 oth_x = halves[partner ^ 16];
    float4 rotated;
    if (j == 0) {
        rotated = (((own + own_x) + other) - oth_x) * (1.0f / 16.0f);
    } else {
        rotated = (((own + own_x) + other) - oth_x) * (1.0f / 16.0f);
    }
    float4 m        = abs(rotated);
    float local_max = max(max(m.x, m.y), max(m.z, m.w));
    float value     = local_max;
    value = max(value, simd_shuffle_xor(value, 16));
    value = max(value, simd_shuffle_xor(value, 8));
    value = max(value, simd_shuffle_xor(value, 4));
    value = max(value, simd_shuffle_xor(value, 2));
    value = max(value, simd_shuffle_xor(value, 1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0)
        shmem_f32[sgitg] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    value = shmem_f32[tiisg];
    value = max(value, simd_shuffle_xor(value, 16));
    value = max(value, simd_shuffle_xor(value, 8));
    value = max(value, simd_shuffle_xor(value, 4));
    value = max(value, simd_shuffle_xor(value, 2));
    value = max(value, simd_shuffle_xor(value, 1));
    const float max_abs   = value;
    const float qscale    = max_abs > 0.0f ? max_abs / 127.0f : (1.0f / 127.0f);
    const float inv_scale = max_abs > 0.0f ? 127.0f / max_abs : 127.0f;
    if (tid == 0)
        ((device float*)(dst + p.scale_offset))[row] = qscale;
    device char4* dst4 = reinterpret_cast<device char4*>(dst + ulong(row) * 4096);
    const int4 rounded = int4(rint(rotated * inv_scale));
    dst4[tid]          = char4(clamp(rounded, int4(-127), int4(127)));
}

// RMS_NORM -> MUL(weight) -> sd.rope_apply for heads of 128 columns: the q/k
// normalization and rotary embedding in one pass, without the two F32
// intermediates. One SIMD group per (head, token) row, four columns per lane:
// the reduction is ggml's kernel_rms_norm_mul_f32_4 for ne00 = 128 (nth = 32)
// and the rotation is rope.metal's (sd.rope_apply, compiled with safe math):
// both products of each output are rounded apart before the sum.
struct RmsRopeParams {
    uint heads, tokens, batch, interleaved;
    ulong x_nb1, x_nb2, x_nb3;
    ulong pe_nb0, pe_nb1, pe_nb2, pe_nb3;
    float eps;
    uint zero;  // always 0: keeps rounded products (no contracted multiply-add)
};

static inline float sd_round(float v, uint zero) {
    return as_type<float>(as_type<uint>(v) ^ zero);
}

kernel void sd_rms_mul_rope_d128(device const char* x [[buffer(0)]],
                                 device const float4* weight [[buffer(1)]],
                                 device const char* pe [[buffer(2)]],
                                 device float4* dst [[buffer(3)]],
                                 constant RmsRopeParams& p [[buffer(4)]],
                                 ushort sgitg [[simdgroup_index_in_threadgroup]],
                                 ushort tiisg [[thread_index_in_simdgroup]],
                                 uint3 tgid [[threadgroup_position_in_grid]]) {
    const uint row = tgid.x * 8 + sgitg;
    if (row >= p.heads * p.tokens * p.batch)
        return;
    const uint token = row % p.tokens;
    const uint head  = (row / p.tokens) % p.heads;
    const uint batch = row / (p.tokens * p.heads);
    device const float4* in = (device const float4*)(x + head * p.x_nb1 + token * p.x_nb2 + batch * p.x_nb3);

    const float4 xv = in[tiisg];
    float sumf      = 0.0f;
    sumf += dot(xv, xv);
    sumf = simd_sum(sumf);
    // ggml: one SIMD group, the other 31 slots of its threadgroup sum are 0.
    sumf              = simd_sum(tiisg == 0 ? sumf : 0.0f);
    const float mean  = sumf / 128;
    const float scale = 1.0f / sqrt(mean + p.eps);
    float4 y          = (xv * scale) * weight[tiisg];
    y                 = as_type<float4>(as_type<uint4>(y) ^ uint4(p.zero));

    float4 out;
    for (uint q = 0; q < 2; ++q) {
        const uint t    = tiisg * 2 + q;  // pair index, all 64 pairs rotated
        const float a   = y[2 * q];  // interleaved pairs only (the matcher checks)
        const float b   = y[2 * q + 1];
        device const char* m = pe + token * p.pe_nb3 + t * p.pe_nb2;
        const float c     = *(device const float*)(m);
        const float s     = *(device const float*)(m + p.pe_nb1);
        const float neg_s = *(device const float*)(m + p.pe_nb0);
        const float c1    = *(device const float*)(m + p.pe_nb0 + p.pe_nb1);
        out[2 * q]        = sd_round(a * c, p.zero) + sd_round(b * neg_s, p.zero);
        out[2 * q + 1]    = sd_round(a * s, p.zero) + sd_round(b * c1, p.zero);
    }
    dst[ulong(row) * 32 + tiisg] = out;
}
