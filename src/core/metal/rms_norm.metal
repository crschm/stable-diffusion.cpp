#include <metal_stdlib>
using namespace metal;

// sd.rms_norm_outer on Metal: x is contiguous F32 [ne0, ne1, ne2, C] (the Wan
// VAE's [W, H, T, channels]); every position p of the first three dimensions
// is normalised over the C values at stride P = ne0 * ne1 * ne2:
//   y[c, p] = x[c, p] / sqrt(mean_c(x[c, p]^2) + eps) * gamma[c]
// One thread per position; neighbouring threads read neighbouring floats.
struct RmsOuterParams {
    ulong positions;
    uint channels;
    float eps;
};

kernel void sd_rms_norm_outer(device const float* x [[buffer(0)]],
                              device const float* gamma [[buffer(1)]],
                              device float* dst [[buffer(2)]],
                              constant RmsOuterParams& p [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= p.positions)
        return;
    const ulong P = p.positions;
    float sum     = 0.f;
    for (uint c = 0; c < p.channels; ++c) {
        const float v = x[c * P + gid];
        sum += v * v;
    }
    const float scale = 1.f / sqrt(sum / float(p.channels) + p.eps);
    for (uint c = 0; c < p.channels; ++c)
        dst[c * P + gid] = x[c * P + gid] * scale * gamma[c];
}
