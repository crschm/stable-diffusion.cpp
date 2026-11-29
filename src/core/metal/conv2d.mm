// sd.conv2d (ggml_ext_conv_2d's custom op) on Metal through MPSGraph
// convolution2D in FP16, the way libccv/nnc runs 2D convolutions for Draw
// Things. Without it ggml lowers a convolution to IM2COL (an F16 copy of
// every input patch, KH*KW times the input) and a MUL_MAT over it; for the
// Qwen Image 2.1 VAE decoder at 1024x1024 that took 17 s against 2.6 s in
// Draw Things (2026-11-28).
//
// One graph per shape: x F32 [N, IC, IH, IW] (ggml [IW, IH, IC, N]) times
// scale, cast to F16, convolution with the F16 OIHW weights (ggml
// [KW, KH, IC, OC]), cast to F32, divided by scale, plus bias. SD_METAL_CONV2D=0
// leaves the op to ggml.
#include "core/ggml_extensions.h"
#include "ggml-ext-metal.h"
#include "nnc_timing.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace sd_metal_conv2d {

    struct Entry {
        MPSGraph* graph               = nil;
        MPSGraphExecutable* exe       = nil;
        NSArray<NSNumber*>* x_shape   = nil;
        NSArray<NSNumber*>* w_shape   = nil;
        NSArray<NSNumber*>* b_shape   = nil;
        NSArray<NSNumber*>* y_shape   = nil;
        MPSGraphTensor* px            = nil;
        MPSGraphTensor* pw            = nil;
        MPSGraphTensor* pb            = nil;
    };

    struct Kernels {
        id<MTLDevice> device            = nil;
        ggml_ext_metal_buffer_fn buffer = nullptr;
        ggml_ext_metal_submit_fn submit = nullptr;
        std::mutex mutex;
        NSMutableDictionary<NSString*, NSValue*>* cache = nil;
        std::vector<std::unique_ptr<Entry>> entries;
    };

    static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        SDConv2DAttributes a;
        if (!sd_ggml_conv2d_describe(node, &a))
            return false;
        const auto* x = node->src[0];
        const auto* w = node->src[1];
        // MPSGraph shapes are NSUInteger; keep every dimension and byte size in 32-bit range.
        for (int i = 0; i < GGML_MAX_DIMS; ++i)
            if (x->ne[i] > INT32_MAX || w->ne[i] > INT32_MAX || node->ne[i] > INT32_MAX)
                return false;
        return ggml_nbytes(x) < (size_t(1) << 32) && ggml_nbytes(node) < (size_t(1) << 32);
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void*) {
        const auto* output = nodes[0];
        *bytes             = output->data || output->view_src ? ggml_nbytes(output) : 0;
        return GGML_STATUS_SUCCESS;
    }

    static bool bind_tensor(Kernels* kernels, const ggml_tensor* tensor, ggml_ext_metal_buffer& result) {
        auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !tensor->data)
            return false;
        const size_t offset = uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(buffer));
        return kernels->buffer(buffer, offset, ggml_nbytes(tensor), &result);
    }

    static bool overlaps(const ggml_ext_metal_buffer& a, size_t a_bytes, const ggml_ext_metal_buffer& b, size_t b_bytes) {
        return a.buffer == b.buffer && a.offset < b.offset + b_bytes && b.offset < a.offset + a_bytes;
    }

    static NSArray<NSNumber*>* nchw(const int64_t* ne) {
        return @[@(ne[3]), @(ne[2]), @(ne[1]), @(ne[0])];
    }

    static Entry* entry_for(Kernels* k, const ggml_tensor* node, const SDConv2DAttributes& a) {
        const auto* x = node->src[0];
        const auto* w = node->src[1];
        char key[256];
        snprintf(key, sizeof(key), "%lld,%lld,%lld,%lld|%lld,%lld,%lld,%lld|%d,%d,%d,%d,%d,%d|%a|%d",
                 (long long)x->ne[0], (long long)x->ne[1], (long long)x->ne[2], (long long)x->ne[3],
                 (long long)w->ne[0], (long long)w->ne[1], (long long)w->ne[2], (long long)w->ne[3],
                 a.s0, a.s1, a.p0, a.p1, a.d0, a.d1, a.scale, a.bias);
        std::lock_guard<std::mutex> lock(k->mutex);
        NSString* skey = [NSString stringWithUTF8String:key];
        NSValue* hit   = k->cache[skey];
        if (hit)
            return static_cast<Entry*>(hit.pointerValue);

        const double t_build = sd_metal_timing::epoch_seconds();
        auto e     = std::make_unique<Entry>();
        e->x_shape = [nchw(x->ne) retain];
        e->w_shape = [@[@(w->ne[3]), @(w->ne[2]), @(w->ne[1]), @(w->ne[0])] retain];
        e->y_shape = [nchw(node->ne) retain];
        e->b_shape = [@[@1, @(w->ne[3]), @1, @1] retain];

        MPSGraph* g             = [[MPSGraph alloc] init];
        MPSGraphTensor* px      = [g placeholderWithShape:e->x_shape dataType:MPSDataTypeFloat32 name:nil];
        MPSGraphTensor* pw      = [g placeholderWithShape:e->w_shape dataType:MPSDataTypeFloat16 name:nil];
        MPSGraphTensor* pb      = a.bias ? [g placeholderWithShape:e->b_shape dataType:MPSDataTypeFloat32 name:nil] : nil;
        MPSGraphTensor* h       = px;
        if (a.scale != 1.f)
            h = [g multiplicationWithPrimaryTensor:h secondaryTensor:[g constantWithScalar:a.scale dataType:MPSDataTypeFloat32] name:nil];
        h = [g castTensor:h toType:MPSDataTypeFloat16 name:nil];
        MPSGraphConvolution2DOpDescriptor* d =
            [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:a.s0
                                                             strideInY:a.s1
                                                       dilationRateInX:a.d0
                                                       dilationRateInY:a.d1
                                                                groups:1
                                                           paddingLeft:a.p0
                                                          paddingRight:a.p0
                                                            paddingTop:a.p1
                                                         paddingBottom:a.p1
                                                          paddingStyle:MPSGraphPaddingStyleExplicit
                                                            dataLayout:MPSGraphTensorNamedDataLayoutNCHW
                                                         weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
        h = [g convolution2DWithSourceTensor:h weightsTensor:pw descriptor:d name:nil];
        h = [g castTensor:h toType:MPSDataTypeFloat32 name:nil];
        if (a.scale != 1.f)
            h = [g multiplicationWithPrimaryTensor:h secondaryTensor:[g constantWithScalar:1.0 / a.scale dataType:MPSDataTypeFloat32] name:nil];
        if (pb)
            h = [g additionWithPrimaryTensor:h secondaryTensor:pb name:nil];

        NSMutableDictionary* feeds = [NSMutableDictionary dictionary];
        feeds[px] = [[[MPSGraphShapedType alloc] initWithShape:e->x_shape dataType:MPSDataTypeFloat32] autorelease];
        feeds[pw] = [[[MPSGraphShapedType alloc] initWithShape:e->w_shape dataType:MPSDataTypeFloat16] autorelease];
        if (pb)
            feeds[pb] = [[[MPSGraphShapedType alloc] initWithShape:e->b_shape dataType:MPSDataTypeFloat32] autorelease];
        MPSGraphCompilationDescriptor* cd = [[MPSGraphCompilationDescriptor alloc] init];
        cd.optimizationLevel              = MPSGraphOptimizationLevel0;
        MPSGraphExecutable* exe           = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:k->device]
                                                  feeds:feeds
                                          targetTensors:@[h]
                                       targetOperations:nil
                                  compilationDescriptor:cd];
        [cd release];
        if (!exe) {
            [g release];
            return nullptr;
        }
        // The executable's feed order is its own; the placeholders say which input goes where.
        e->graph   = g;
        e->exe     = [exe retain];
        e->px      = [px retain];
        e->pw      = [pw retain];
        e->pb      = [pb retain];
        Entry* raw = e.get();
        k->cache[skey] = [NSValue valueWithPointer:raw];
        k->entries.push_back(std::move(e));
        // SD_METAL_PIPELINE_TIMING=1: time of every graph build (one per convolution shape), with the running total.
        static const bool timing = [] {
            const char* flag = std::getenv("SD_METAL_PIPELINE_TIMING");
            return flag && std::strcmp(flag, "0") != 0;
        }();
        if (timing) {
            static double total = 0;
            const double now    = sd_metal_timing::epoch_seconds();
            total += (now - t_build) * 1000.0;
            fprintf(stderr, "[%.3f] conv2d graph %s: %.1f ms (builds %zu, total %.1f ms)\n", now, key, (now - t_build) * 1000.0,
                    k->entries.size(), total);
        }
        return raw;
    }

    static MPSGraphTensorData* tensor_data(const ggml_ext_metal_buffer& b, NSArray<NSNumber*>* shape, MPSDataType type) {
        MPSNDArrayDescriptor* desc = [MPSNDArrayDescriptor descriptorWithDataType:type shape:shape];
        desc.preferPackedRows      = YES;  // ggml rows are packed; the default pads each row
        MPSNDArray* nd             = [[MPSNDArray alloc] initWithBuffer:(id<MTLBuffer>)b.buffer offset:b.offset descriptor:desc];
        MPSGraphTensorData* data   = [[MPSGraphTensorData alloc] initWithMPSNDArray:nd];
        [nd release];
        return [data autorelease];
    }

    struct Execution {
        const ggml_ext_execution_context* context;
        ggml_tensor* node;
        Kernels* kernels;
    };

    static ggml_status encode(void* command_buffer, void* user_data) {
        auto& ex      = *static_cast<Execution*>(user_data);
        auto* k       = ex.kernels;
        auto* node    = ex.node;
        SDConv2DAttributes a;
        if (!sd_ggml_conv2d_describe(node, &a))
            return GGML_STATUS_FAILED;
        Entry* e = entry_for(k, node, a);
        if (!e)
            return GGML_STATUS_FAILED;
        const auto* x = node->src[0];
        const auto* w = node->src[1];
        const auto* b = a.bias ? node->src[2] : nullptr;
        ggml_ext_metal_buffer bx, bw, bb = {}, bdst, target;
        if (!bind_tensor(k, x, bx) || !bind_tensor(k, w, bw) || (b && !bind_tensor(k, b, bb)) || !bind_tensor(k, node, bdst))
            return GGML_STATUS_FAILED;
        const size_t out_bytes = ggml_nbytes(node);
        const bool alias       = overlaps(bdst, out_bytes, bx, ggml_nbytes(x)) || overlaps(bdst, out_bytes, bw, ggml_nbytes(w)) ||
                           (b && overlaps(bdst, out_bytes, bb, ggml_nbytes(b)));
        target = bdst;
        if (alias && (!ex.context->workspace || !k->buffer(ex.context->workspace, 0, out_bytes, &target)))
            return GGML_STATUS_FAILED;

        id<MTLCommandBuffer> command = (id<MTLCommandBuffer>)command_buffer;
        // MPSGraph may commitAndContinue the command buffer it encodes into; give it
        // its own one on the same queue, committed before the backend's (empty or
        // copy-only) one, so the order with native work stays the queue order.
        MPSCommandBuffer* mcb = [MPSCommandBuffer commandBufferFromCommandQueue:command.commandQueue];
        sd_metal_timing::observe(mcb.commandBuffer, sd_metal_timing::CONV2D);
        NSMutableArray* inputs = [NSMutableArray array];
        for (MPSGraphTensor* t in e->exe.feedTensors) {
            if (t == e->px)
                [inputs addObject:tensor_data(bx, e->x_shape, MPSDataTypeFloat32)];
            else if (t == e->pw)
                [inputs addObject:tensor_data(bw, e->w_shape, MPSDataTypeFloat16)];
            else if (e->pb && t == e->pb)
                [inputs addObject:tensor_data(bb, e->b_shape, MPSDataTypeFloat32)];
            else
                return GGML_STATUS_FAILED;
        }
        NSArray* results = @[tensor_data(target, e->y_shape, MPSDataTypeFloat32)];
        [e->exe encodeToCommandBuffer:mcb inputsArray:inputs resultsArray:results executionDescriptor:nil];
        [mcb commit];
        if (alias) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)target.buffer sourceOffset:target.offset
                        toBuffer:(id<MTLBuffer>)bdst.buffer destinationOffset:bdst.offset size:out_bytes];
            [blit endEncoding];
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int, void*, void* user_data) {
        Execution e = {context, nodes[0], static_cast<Kernels*>(user_data)};
        @autoreleasepool {
            return e.kernels->submit(context->backend, encode, &e);
        }
    }

}  // namespace sd_metal_conv2d

void sd_ggml_register_metal_conv2d(ggml_backend_dev_t device) {
    using namespace sd_metal_conv2d;
    const char* off = std::getenv("SD_METAL_CONV2D");
    if (off && std::strcmp(off, "0") == 0)
        return;
    auto reg        = ggml_backend_dev_backend_reg(device);
    auto get_device = reinterpret_cast<ggml_ext_metal_device_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_device_v1"));
    auto get_buffer = reinterpret_cast<ggml_ext_metal_buffer_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_buffer_v1"));
    auto submit     = reinterpret_cast<ggml_ext_metal_submit_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_ext_metal_submit_v1"));
    if (!get_device || !get_buffer || !submit)
        return;
    id<MTLDevice> metal = (id<MTLDevice>)get_device(device);
    if (!metal)
        return;
    auto kernels    = std::make_unique<Kernels>();
    kernels->device = [metal retain];
    kernels->buffer = get_buffer;
    kernels->submit = submit;
    kernels->cache  = [[NSMutableDictionary alloc] init];
    NSLog(@"sd.cpp Metal conv2d: using MPSGraph convolution2D (FP16) for sd.conv2d");
    ggml_ext_kernel_desc desc = {};
    desc.abi_version          = GGML_EXT_ABI_VERSION;
    desc.name                 = "sd.conv2d.metal.mpsgraph.v1";
    desc.op                   = GGML_OP_CUSTOM;
    desc.custom_op            = sd_ggml_conv2d_op();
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
