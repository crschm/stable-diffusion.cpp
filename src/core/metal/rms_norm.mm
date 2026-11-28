// sd.rms_norm_outer (ggml_ext_rms_norm_outer's custom op) on Metal. The Wan
// VAE normalises over channels, the outermost ggml dimension of [W, H, T, C];
// without a kernel sd.cpp permutes the tensor to [C, W, H, T], copies it, runs
// RMS_NORM and copies it back, two transposing CONTs per norm. In the Qwen
// Image 2.1 decoder at 1024x1024 those CONTs took 4.8 s of GPU time per
// decode (op profile, 2026-11-28). SD_METAL_RMS_NORM=0 leaves
// the op to ggml.
#include "core/ggml_extensions.h"
#include "ggml-ext-metal.h"
#include "int8_source.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace sd_metal_rms_norm {

    struct Params {
        uint64_t positions;
        uint32_t channels;
        float eps;
    };

    struct Kernels {
        id<MTLComputePipelineState> norm = nil;
        ggml_ext_metal_buffer_fn buffer  = nullptr;
        ggml_ext_metal_submit_fn submit  = nullptr;

        ~Kernels() {
            [norm release];
        }
    };

    static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        if (!sd_ggml_rms_norm_outer_describe(node, nullptr))
            return false;
        return node->ne[3] > 0 && node->ne[3] <= INT32_MAX;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const*, int, void**, size_t* bytes, void*) {
        // Each position reads all its channels before writing them: in place is safe.
        *bytes = 0;
        return GGML_STATUS_SUCCESS;
    }

    static bool bind_tensor(Kernels* kernels, const ggml_tensor* tensor, ggml_ext_metal_buffer& result) {
        auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !tensor->data)
            return false;
        const size_t offset = uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(buffer));
        return kernels->buffer(buffer, offset, ggml_nbytes(tensor), &result);
    }

    struct Execution {
        ggml_tensor* node;
        Kernels* kernels;
    };

    static ggml_status encode(void* command_buffer, void* user_data) {
        auto& e       = *static_cast<Execution*>(user_data);
        auto* kernels = e.kernels;
        const auto* x = e.node->src[0];
        const auto* g = e.node->src[1];
        float eps     = 0.f;
        if (!sd_ggml_rms_norm_outer_describe(e.node, &eps))
            return GGML_STATUS_FAILED;
        ggml_ext_metal_buffer bx, bg, bdst;
        if (!bind_tensor(kernels, x, bx) || !bind_tensor(kernels, g, bg) || !bind_tensor(kernels, e.node, bdst))
            return GGML_STATUS_FAILED;
        const Params p = {uint64_t(x->ne[0] * x->ne[1] * x->ne[2]), uint32_t(x->ne[3]), eps};
        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:kernels->norm];
        [encoder setBuffer:(id<MTLBuffer>)bx.buffer offset:bx.offset atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bg.buffer offset:bg.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bdst.buffer offset:bdst.offset atIndex:2];
        [encoder setBytes:&p length:sizeof(p) atIndex:3];
        [encoder dispatchThreads:MTLSizeMake(NSUInteger(p.positions), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int, void*, void* user_data) {
        Execution e = {nodes[0], static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode, &e);
    }

}  // namespace sd_metal_rms_norm

void sd_ggml_register_metal_rms_norm(ggml_backend_dev_t device) {
    using namespace sd_metal_rms_norm;
    const char* off = std::getenv("SD_METAL_RMS_NORM");
    if (off && std::strcmp(off, "0") == 0)
        return;
    auto reg        = ggml_backend_dev_backend_reg(device);
    auto get_device = reinterpret_cast<ggml_ext_metal_device_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_device_v1"));
    auto get_buffer = reinterpret_cast<ggml_ext_metal_buffer_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_buffer_v1"));
    auto submit     = reinterpret_cast<ggml_ext_metal_submit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_submit_v1"));
    if (!get_device || !get_buffer || !submit)
        return;
    @autoreleasepool {
        id<MTLDevice> metal = (id<MTLDevice>)get_device(device);
        if (!metal)
            return;
        auto kernels    = std::make_unique<Kernels>();
        kernels->buffer = get_buffer;
        kernels->submit = submit;
        NSError* error  = nil;
        id<MTLLibrary> library =
            [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_rms_norm_source] options:nil error:&error];
        if (!library) {
            NSLog(@"sd.cpp Metal rms_norm: kernel failed to compile: %@", error);
            return;
        }
        id<MTLFunction> function = [library newFunctionWithName:@"sd_rms_norm_outer"];
        kernels->norm            = function ? [metal newComputePipelineStateWithFunction:function error:&error] : nil;
        [function release];
        [library release];
        if (!kernels->norm || kernels->norm.maxTotalThreadsPerThreadgroup < 256) {
            NSLog(@"sd.cpp Metal rms_norm: pipeline unavailable: %@", error);
            return;
        }
        NSLog(@"sd.cpp Metal rms_norm: using the Metal kernel for sd.rms_norm_outer");
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.rms_norm_outer.metal.v1";
        desc.op                   = GGML_OP_CUSTOM;
        desc.custom_op            = sd_ggml_rms_norm_outer_op();
        desc.priority             = 100;
        desc.supports             = supports;
        desc.prepare              = prepare;
        desc.destroy              = [](void*, void*) {};
        desc.execute              = execute;
        desc.user_data            = kernels.get();
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        static std::vector<std::unique_ptr<Kernels>> registrations;
        registrations.push_back(std::move(kernels));
    }
}
