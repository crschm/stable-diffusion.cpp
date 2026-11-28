#include <metal_stdlib>
using namespace metal;

// Copies a strided ggml tensor (ne0 innermost) into the contiguous layout
// [ne3][ne1][ne2][ne0]: rows (ne1) before heads (ne2), as nnc's attention
// expects Q, K, V and its mask; converts the element type on the way.
struct GatherParams {
    uint ne0, ne1, ne2, ne3;
    ulong nb0, nb1, nb2, nb3;
};

template <typename S, typename D>
kernel void sd_attn_gather(device const char* src [[buffer(0)]],
                           device D* dst [[buffer(1)]],
                           constant GatherParams& p [[buffer(2)]],
                           uint index [[thread_position_in_grid]]) {
    const ulong total = ulong(p.ne0) * p.ne1 * p.ne2 * p.ne3;
    if (index >= total)
        return;
    const uint i0 = index % p.ne0;
    uint rest     = index / p.ne0;
    const uint i2 = rest % p.ne2;
    rest /= p.ne2;
    const uint i1 = rest % p.ne1;
    const uint i3 = rest / p.ne1;
    const S value = *(device const S*)(src + i0 * p.nb0 + i1 * p.nb1 + i2 * p.nb2 + i3 * p.nb3);
    dst[index]    = D(value);
}

template [[host_name("sd_attn_gather_f32_f16")]] kernel void sd_attn_gather<float, half>(device const char*, device half*, constant GatherParams&, uint);
template [[host_name("sd_attn_gather_f16_f16")]] kernel void sd_attn_gather<half, half>(device const char*, device half*, constant GatherParams&, uint);
template [[host_name("sd_attn_gather_f16_f32")]] kernel void sd_attn_gather<half, float>(device const char*, device float*, constant GatherParams&, uint);
