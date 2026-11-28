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
