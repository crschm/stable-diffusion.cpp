// Elementwise fusions on Metal for the DiT block's glue between the INT8
// linears and the nnc attention (op profile 2026-11-28:
// CONCAT, CPY, MUL and ADD of 64 MiB F32 tensors were most of the ggml time
// per step). Same semantics as the CUDA fusions in src/core/cuda/affine.cu.
//
// sd.concat_cast.metal.v1: CONCAT -> [PERMUTE] -> CPY(F16), the prefix K/V
// concatenation of Qwen Image 2.1 written once in FP16, without the F32
// concat tensor.
// sd.gated_residual.metal.v1: MUL(h, gate) -> ADD(residual), the gated
// residual of every DiT block in one pass, without the F32 product tensor.
// sd.swiglu_quantize.metal.v1: SWIGLU -> quantize_i8_convrot(256), the MLP
// activation rotated and quantized straight from the gate/up projection.
// sd.norm_mul_quantize.metal.v1: NORM -> MUL(row) -> quantize_i8_convrot(256)
// for 4096 columns, the modulated LayerNorm in front of the q/k/v and MLP
// input projections, without the F32 norm tensor.
// sd.rms_mul_rope.metal.v1: RMS_NORM -> MUL(weight) -> sd.rope_apply for
// 128-column heads with interleaved pairs, the q/k path in front of the nnc
// attention, without the two F32 intermediates.
// SD_METAL_FUSE=0 disables the registrations, SD_METAL_FUSE_OFF=<names>
// single ones (comma list of concat, gated, swiglu, norm, rope).
#include "core/ggml_extensions.h"
#include "ggml-ext-metal.h"
#include "int8_source.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

namespace sd_metal_fuse {

    struct ConcatCastParams {
        uint32_t ne[4];
        uint32_t map[4];
        uint32_t dim, split;
        uint64_t a_nb[4];
        uint64_t b_nb[4];
    };

    struct Kernels {
        id<MTLComputePipelineState> concat_cast = nil;
        id<MTLComputePipelineState> gated       = nil;
        id<MTLLibrary> fast                     = nil;  // default math, for the swiglu quantizer
        std::map<uint32_t, id<MTLComputePipelineState>> swiglu_quantize;
        id<MTLComputePipelineState> norm_quantize = nil;
        id<MTLComputePipelineState> rms_rope      = nil;
        std::mutex mutex;
        ggml_ext_metal_buffer_fn buffer         = nullptr;
        ggml_ext_metal_submit_fn submit         = nullptr;

        ~Kernels() {
            [concat_cast release];
            [gated release];
            for (auto& [k, pipeline] : swiglu_quantize)
                [pipeline release];
            [norm_quantize release];
            [rms_rope release];
            [fast release];
        }
    };

    static ggml_tensor* node_at(const ggml_cgraph* graph, int i) {
        return ggml_graph_node(const_cast<ggml_cgraph*>(graph), i);
    }

    static bool fits_uint32(int64_t value) {
        return value > 0 && value <= int64_t(UINT32_MAX);
    }

    static bool float_rows(const ggml_tensor* t) {
        return t && t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) &&
               (t->nb[1] | t->nb[2] | t->nb[3]) % sizeof(float) == 0;
    }

    // Destination dimension m walks concat dimension map[m]: the view's stride
    // and extent equal the concat tensor's along exactly one dimension.
    static bool dimension_map(const ggml_tensor* concat, const ggml_tensor* view, uint32_t map[4]) {
        bool used[4] = {};
        for (int m = 0; m < 4; ++m) {
            int found = -1;
            for (int k = 0; k < 4 && found < 0; ++k)
                if (!used[k] && view->ne[m] == concat->ne[k] && (view->ne[m] == 1 || view->nb[m] == concat->nb[k]))
                    found = k;
            if (found < 0)
                return false;
            used[found] = true;
            map[m]      = uint32_t(found);
        }
        return map[0] == 0;
    }

    // [CONCAT, PERMUTE?, CPY] at `first`, returning the node count or 0.
    static int concat_cast_count(const ggml_cgraph* graph, int first, uint32_t map[4]) {
        const int n         = ggml_graph_n_nodes(const_cast<ggml_cgraph*>(graph));
        const auto* concat  = node_at(graph, first);
        if (concat->op != GGML_OP_CONCAT || first + 1 >= n)
            return 0;
        const auto* next    = node_at(graph, first + 1);
        const bool permuted = next->op == GGML_OP_PERMUTE;
        const int count     = permuted ? 3 : 2;
        if (first + count > n)
            return 0;
        const auto* view = permuted ? next : concat;
        const auto* dst  = node_at(graph, first + count - 1);
        const int dim    = concat->op_params[0];
        if (concat->type != GGML_TYPE_F32 || !ggml_is_contiguous(concat) || dim < 0 || dim > 3 ||
            !float_rows(concat->src[0]) || !float_rows(concat->src[1]) || concat->ne[0] % 4 ||
            (permuted && next->src[0] != concat) ||
            dst->op != GGML_OP_CPY || dst->src[0] != view || dst->type != GGML_TYPE_F16 || !ggml_is_contiguous(dst) ||
            !ggml_are_same_shape(dst, view) || !fits_uint32(dst->ne[1]) || !fits_uint32(dst->ne[2] * dst->ne[3]))
            return 0;
        uint32_t identity[4] = {0, 1, 2, 3};
        if (permuted ? !dimension_map(concat, view, map) : (std::memcpy(map, identity, sizeof(identity)), false))
            return 0;
        return count;
    }

    static int match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
        uint32_t map[4];
        return concat_cast_count(graph, first, map);
    }

    static bool bind_tensor(Kernels* kernels, const ggml_tensor* tensor, ggml_ext_metal_buffer& result, size_t& bytes) {
        auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !tensor->data)
            return false;
        const size_t offset = uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(buffer));
        bytes               = ggml_type_size(tensor->type);
        for (int i = 0; i < GGML_MAX_DIMS; ++i)
            bytes += size_t(tensor->ne[i] - 1) * tensor->nb[i];
        return kernels->buffer(buffer, offset, bytes, &result);
    }

    static bool overlaps(const ggml_ext_metal_buffer& a, size_t a_bytes, const ggml_ext_metal_buffer& b, size_t b_bytes) {
        return a.buffer == b.buffer && a.offset < b.offset + b_bytes && b.offset < a.offset + a_bytes;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int n_nodes, void**, size_t* bytes, void*) {
        // Room to write apart when the destination shares storage with a source.
        *bytes = ggml_nbytes(nodes[n_nodes - 1]);
        return GGML_STATUS_SUCCESS;
    }

    struct Execution {
        const ggml_ext_execution_context* context;
        ggml_tensor* const* nodes;
        int n_nodes;
        Kernels* kernels;
    };

    static ggml_status encode(void* command_buffer, void* user_data) {
        auto& e             = *static_cast<Execution*>(user_data);
        const auto* concat  = e.nodes[0];
        const auto* dst     = e.nodes[e.n_nodes - 1];
        const auto* view    = dst->src[0];
        const auto* a       = concat->src[0];
        const auto* b       = concat->src[1];
        ConcatCastParams p  = {};
        if (e.n_nodes == 3) {
            if (!dimension_map(concat, view, p.map))
                return GGML_STATUS_FAILED;
        } else {
            for (uint32_t m = 0; m < 4; ++m)
                p.map[m] = m;
        }
        ggml_ext_metal_buffer ba, bb, bdst, target;
        size_t a_bytes, b_bytes, dst_bytes;
        if (!bind_tensor(e.kernels, a, ba, a_bytes) || !bind_tensor(e.kernels, b, bb, b_bytes) ||
            !bind_tensor(e.kernels, dst, bdst, dst_bytes))
            return GGML_STATUS_FAILED;
        const bool alias = overlaps(bdst, dst_bytes, ba, a_bytes) || overlaps(bdst, dst_bytes, bb, b_bytes);
        target           = bdst;
        if (alias && (!e.context->workspace || !e.kernels->buffer(e.context->workspace, 0, dst_bytes, &target)))
            return GGML_STATUS_FAILED;
        p.dim   = uint32_t(concat->op_params[0]);
        p.split = uint32_t(a->ne[p.dim]);
        for (int i = 0; i < 4; ++i) {
            p.ne[i]   = uint32_t(dst->ne[i]);
            p.a_nb[i] = uint64_t(a->nb[i]);
            p.b_nb[i] = uint64_t(b->nb[i]);
        }
        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:e.kernels->concat_cast];
        [encoder setBuffer:(id<MTLBuffer>)ba.buffer offset:ba.offset atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bb.buffer offset:bb.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)target.buffer offset:target.offset atIndex:2];
        [encoder setBytes:&p length:sizeof(p) atIndex:3];
        const NSUInteger x = p.ne[0] / 4, width = std::max<NSUInteger>(1, std::min<NSUInteger>(x, 32));
        [encoder dispatchThreads:MTLSizeMake(x, p.ne[1], NSUInteger(p.ne[2]) * p.ne[3])
           threadsPerThreadgroup:MTLSizeMake(width, std::max<NSUInteger>(1, 256 / width), 1)];
        [encoder endEncoding];
        if (alias) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)target.buffer sourceOffset:target.offset
                        toBuffer:(id<MTLBuffer>)bdst.buffer destinationOffset:bdst.offset size:ggml_nbytes(dst)];
            [blit endEncoding];
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int n_nodes, void*, void* user_data) {
        Execution e = {context, nodes, n_nodes, static_cast<Kernels*>(user_data)};
        static bool logged = false;
        if (!logged) {
            logged = true;
            NSLog(@"sd.cpp Metal fuse: concat-to-FP16 fusion active (%d nodes)", n_nodes);
        }
        return e.kernels->submit(context->backend, encode, &e);
    }

    // ---- MUL(h, gate) -> ADD(residual) ----

    static bool contiguous_f32(const ggml_tensor* t) {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    }

    // The residual operand of the ADD at first + 1, or null when [MUL, ADD] is not a gated residual.
    static const ggml_tensor* gated_residual(const ggml_cgraph* graph, int first) {
        if (first + 1 >= ggml_graph_n_nodes(const_cast<ggml_cgraph*>(graph)))
            return nullptr;
        const auto* mul = node_at(graph, first);
        const auto* add = node_at(graph, first + 1);
        if (mul->op != GGML_OP_MUL || add->op != GGML_OP_ADD || (add->src[0] != mul && add->src[1] != mul))
            return nullptr;
        const auto* h        = mul->src[0];
        const auto* gate     = mul->src[1];
        const auto* residual = add->src[0] == mul ? add->src[1] : add->src[0];
        const bool ok = residual != mul && contiguous_f32(h) && contiguous_f32(gate) && contiguous_f32(residual) &&
                        contiguous_f32(mul) && contiguous_f32(add) && ggml_are_same_shape(h, mul) &&
                        ggml_are_same_shape(mul, add) && ggml_are_same_shape(residual, add) && gate->ne[0] == h->ne[0] &&
                        ggml_nelements(gate) == h->ne[0] && h->ne[0] % 4 == 0 && ggml_nelements(add) / 4 <= int64_t(UINT32_MAX);
        return ok ? residual : nullptr;
    }

    static int gated_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
        return gated_residual(graph, first) ? 2 : 0;
    }

    static ggml_status gated_encode(void* command_buffer, void* user_data) {
        auto& e              = *static_cast<Execution*>(user_data);
        const auto* mul      = e.nodes[0];
        const auto* add      = e.nodes[1];
        const auto* h        = mul->src[0];
        const auto* gate     = mul->src[1];
        const auto* residual = add->src[0] == mul ? add->src[1] : add->src[0];
        ggml_ext_metal_buffer bh, bg, br, bdst, target;
        size_t h_bytes, g_bytes, r_bytes, dst_bytes;
        if (!bind_tensor(e.kernels, h, bh, h_bytes) || !bind_tensor(e.kernels, gate, bg, g_bytes) ||
            !bind_tensor(e.kernels, residual, br, r_bytes) || !bind_tensor(e.kernels, add, bdst, dst_bytes))
            return GGML_STATUS_FAILED;
        // Pointwise: the destination may be exactly h or the residual; any other overlap is written apart.
        auto same  = [&](const ggml_ext_metal_buffer& b) { return b.buffer == bdst.buffer && b.offset == bdst.offset; };
        const bool alias = (overlaps(bdst, dst_bytes, bh, h_bytes) && !same(bh)) || overlaps(bdst, dst_bytes, bg, g_bytes) ||
                           (overlaps(bdst, dst_bytes, br, r_bytes) && !same(br));
        target           = bdst;
        if (alias && (!e.context->workspace || !e.kernels->buffer(e.context->workspace, 0, dst_bytes, &target)))
            return GGML_STATUS_FAILED;
        const uint32_t p[2]                  = {uint32_t(h->ne[0] / 4), uint32_t(ggml_nelements(add) / 4)};
        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:e.kernels->gated];
        [encoder setBuffer:(id<MTLBuffer>)bh.buffer offset:bh.offset atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bg.buffer offset:bg.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)br.buffer offset:br.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)target.buffer offset:target.offset atIndex:3];
        [encoder setBytes:p length:sizeof(p) atIndex:4];
        [encoder dispatchThreads:MTLSizeMake(p[1], 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        if (alias) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)target.buffer sourceOffset:target.offset
                        toBuffer:(id<MTLBuffer>)bdst.buffer destinationOffset:bdst.offset size:ggml_nbytes(add)];
            [blit endEncoding];
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status gated_execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int n_nodes, void*, void* user_data) {
        Execution e = {context, nodes, n_nodes, static_cast<Kernels*>(user_data)};
        static bool logged = false;
        if (!logged) {
            logged = true;
            NSLog(@"sd.cpp Metal fuse: gated residual fusion active");
        }
        return e.kernels->submit(context->backend, gated_encode, &e);
    }

    // ---- SWIGLU -> quantize_i8_convrot(256) ----

    struct SwigluQuantParams {
        uint64_t src_row, scale_offset;
        uint32_t rows;
    };

    static int swiglu_quantize_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
        if (first + 1 >= ggml_graph_n_nodes(const_cast<ggml_cgraph*>(graph)))
            return 0;
        const auto* glu   = node_at(graph, first);
        const auto* quant = node_at(graph, first + 1);
        int group         = 0;
        if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 || glu->src[1] ||
            !sd_ggml_convrot_describe(quant, &group) || group != 256 || quant->src[0] != glu)
            return 0;
        const auto* src = glu->src[0];
        const int64_t k = glu->ne[0];
        const bool shape = src->ne[0] == 2 * k && src->nb[1] % 16 == 0 && ggml_is_contiguous(glu) && ggml_nrows(src) == ggml_nrows(glu) &&
                           src->ne[2] * src->ne[3] == 1 && k % 256 == 0 && k <= 65536 && ggml_nrows(glu) <= INT32_MAX;
        return src->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32 && src->nb[0] == sizeof(float) && shape ? 2 : 0;
    }

    // SWIGLU(F16) -> quantize_i8_convrot(256) of the F16 SWIGLU: the F16 gate/up
    // output of the nnc linear (SD_I8_OUTPUT_F16), quantized in F32 arithmetic
    // without the F16 SWIGLU tensor.
    static int swiglu_quantize_f16_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void*) {
        if (first + 1 >= ggml_graph_n_nodes(const_cast<ggml_cgraph*>(graph)))
            return 0;
        const auto* glu   = node_at(graph, first);
        const auto* quant = node_at(graph, first + 1);
        int group         = 0;
        if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->op_params[1] != 0 || glu->src[1] ||
            !sd_ggml_convrot_describe_any(quant, &group) || group != 256 || quant->src[0] != glu)
            return 0;
        const auto* src = glu->src[0];
        const int64_t k = glu->ne[0];
        const bool shape = src->ne[0] == 2 * k && src->nb[1] % 16 == 0 && ggml_is_contiguous(glu) && ggml_nrows(src) == ggml_nrows(glu) &&
                           src->ne[2] * src->ne[3] == 1 && k % 256 == 0 && k <= 65536 && ggml_nrows(glu) <= INT32_MAX;
        return src->type == GGML_TYPE_F16 && glu->type == GGML_TYPE_F16 && src->nb[0] == 2 && shape ? 2 : 0;
    }

    static id<MTLComputePipelineState> swiglu_quantize_pipeline(Kernels* kernels, uint32_t k, bool f16) {
        std::lock_guard<std::mutex> lock(kernels->mutex);
        const uint32_t key = k | (f16 ? 0x80000000u : 0u);
        auto it = kernels->swiglu_quantize.find(key);
        if (it != kernels->swiglu_quantize.end())
            return it->second;
        MTLFunctionConstantValues* constants = [[MTLFunctionConstantValues alloc] init];
        [constants setConstantValue:&k type:MTLDataTypeUInt atIndex:0];
        NSError* error                       = nil;
        id<MTLFunction> function             = [kernels->fast newFunctionWithName:(f16 ? @"sd_swiglu_quantize_h256_f16" : @"sd_swiglu_quantize_h256")
                                                                     constantValues:constants error:&error];
        [constants release];
        id<MTLComputePipelineState> pipeline = function ? [kernels->fast.device newComputePipelineStateWithFunction:function error:&error] : nil;
        [function release];
        if (!pipeline || pipeline.maxTotalThreadsPerThreadgroup < 256) {
            NSLog(@"sd.cpp Metal fuse: swiglu quantizer for K=%u unavailable: %@", k, error);
            [pipeline release];
            pipeline = nil;
        }
        kernels->swiglu_quantize[key] = pipeline;
        return pipeline;
    }

    static ggml_status swiglu_quantize_encode(void* command_buffer, void* user_data) {
        auto& e            = *static_cast<Execution*>(user_data);
        const auto* glu    = e.nodes[0];
        const auto* quant  = e.nodes[e.n_nodes - 1];
        const auto* src    = glu->src[0];
        const uint32_t k   = uint32_t(glu->ne[0]);
        const uint64_t rows = uint64_t(ggml_nrows(glu)), padded = (rows + 3) / 4 * 4;
        auto pipeline      = swiglu_quantize_pipeline(e.kernels, k, src->type == GGML_TYPE_F16);
        if (!pipeline)
            return GGML_STATUS_FAILED;
        ggml_ext_metal_buffer bsrc, bdst, target;
        size_t src_bytes, dst_bytes;
        if (!bind_tensor(e.kernels, src, bsrc, src_bytes) || !bind_tensor(e.kernels, quant, bdst, dst_bytes))
            return GGML_STATUS_FAILED;
        dst_bytes        = ggml_nbytes(quant);
        const bool alias = overlaps(bdst, dst_bytes, bsrc, src_bytes);
        target           = bdst;
        if (alias && (!e.context->workspace || !e.kernels->buffer(e.context->workspace, 0, dst_bytes, &target)))
            return GGML_STATUS_FAILED;
        const SwigluQuantParams p    = {uint64_t(src->nb[1]), uint64_t(k) * padded, uint32_t(rows)};
        id<MTLCommandBuffer> command = (id<MTLCommandBuffer>)command_buffer;
        if (padded != rows) {
            // As int8.mm: padding rows and their scale slots stay defined.
            const size_t first = size_t(k) * rows, scales = size_t(p.scale_offset) + size_t(rows) * sizeof(float);
            id<MTLBlitCommandEncoder> clear = [command blitCommandEncoder];
            [clear fillBuffer:(id<MTLBuffer>)target.buffer range:NSMakeRange(target.offset + first, size_t(p.scale_offset) - first) value:0];
            if (dst_bytes > scales)
                [clear fillBuffer:(id<MTLBuffer>)target.buffer range:NSMakeRange(target.offset + scales, dst_bytes - scales) value:0];
            [clear endEncoding];
        }
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:(id<MTLBuffer>)bsrc.buffer offset:bsrc.offset atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)target.buffer offset:target.offset atIndex:1];
        [encoder setBytes:&p length:sizeof(p) atIndex:2];
        [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        if (alias) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)target.buffer sourceOffset:target.offset
                        toBuffer:(id<MTLBuffer>)bdst.buffer destinationOffset:bdst.offset size:dst_bytes];
            [blit endEncoding];
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status swiglu_quantize_execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int n_nodes, void*, void* user_data) {
        Execution e = {context, nodes, n_nodes, static_cast<Kernels*>(user_data)};
        static bool logged = false;
        if (!logged) {
            logged = true;
            NSLog(@"sd.cpp Metal fuse: swiglu-quantize fusion active");
        }
        return e.kernels->submit(context->backend, swiglu_quantize_encode, &e);
    }

    // ---- NORM -> MUL(row) -> quantize_i8_convrot(256), 4096 columns ----

    struct NormQuantParams {
        uint64_t x_row, f_row, scale_offset;
        uint32_t rows;
        float eps;
        uint32_t zero;
    };

    static int norm_quantize_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void* user_data) {
        if (!static_cast<Kernels*>(user_data)->norm_quantize || first + 2 >= ggml_graph_n_nodes(const_cast<ggml_cgraph*>(graph)))
            return 0;
        const auto* norm  = node_at(graph, first);
        const auto* mul   = node_at(graph, first + 1);
        const auto* quant = node_at(graph, first + 2);
        int group         = 0;
        if (norm->op != GGML_OP_NORM || mul->op != GGML_OP_MUL || mul->src[0] != norm ||
            !sd_ggml_convrot_describe(quant, &group) || group != 256 || quant->src[0] != mul)
            return 0;
        const auto* x = norm->src[0];
        const auto* f = mul->src[1];
        const int64_t rows = ggml_nrows(norm);
        return x->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && f->type == GGML_TYPE_F32 &&
                       x->ne[0] == 4096 && x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && x->ne[2] * x->ne[3] == 1 &&
                       ggml_is_contiguous(norm) && ggml_are_same_shape(norm, mul) && f->ne[0] == 4096 && f->nb[0] == sizeof(float) &&
                       f->ne[2] * f->ne[3] == 1 && (f->ne[1] == 1 || (f->ne[1] == rows && f->nb[1] % 16 == 0)) && rows <= INT32_MAX
                   ? 3
                   : 0;
    }

    static ggml_status norm_quantize_encode(void* command_buffer, void* user_data) {
        auto& e             = *static_cast<Execution*>(user_data);
        const auto* norm    = e.nodes[0];
        const auto* mul     = e.nodes[1];
        const auto* quant   = e.nodes[2];
        const auto* x       = norm->src[0];
        const auto* f       = mul->src[1];
        const uint64_t rows = uint64_t(ggml_nrows(norm)), padded = (rows + 3) / 4 * 4;
        ggml_ext_metal_buffer bx, bf, bdst, target;
        size_t x_bytes, f_bytes, dst_bytes;
        if (!bind_tensor(e.kernels, x, bx, x_bytes) || !bind_tensor(e.kernels, f, bf, f_bytes) || !bind_tensor(e.kernels, quant, bdst, dst_bytes))
            return GGML_STATUS_FAILED;
        dst_bytes        = ggml_nbytes(quant);
        const bool alias = overlaps(bdst, dst_bytes, bx, x_bytes) || overlaps(bdst, dst_bytes, bf, f_bytes);
        target           = bdst;
        if (alias && (!e.context->workspace || !e.kernels->buffer(e.context->workspace, 0, dst_bytes, &target)))
            return GGML_STATUS_FAILED;
        float eps;
        std::memcpy(&eps, norm->op_params, sizeof(eps));
        const NormQuantParams p = {uint64_t(x->nb[1]), f->ne[1] == 1 ? 0 : uint64_t(f->nb[1]), uint64_t(4096) * padded, uint32_t(rows), eps, 0};
        id<MTLCommandBuffer> command = (id<MTLCommandBuffer>)command_buffer;
        if (padded != rows) {
            const size_t first = size_t(4096) * rows, scales = size_t(p.scale_offset) + size_t(rows) * sizeof(float);
            id<MTLBlitCommandEncoder> clear = [command blitCommandEncoder];
            [clear fillBuffer:(id<MTLBuffer>)target.buffer range:NSMakeRange(target.offset + first, size_t(p.scale_offset) - first) value:0];
            if (dst_bytes > scales)
                [clear fillBuffer:(id<MTLBuffer>)target.buffer range:NSMakeRange(target.offset + scales, dst_bytes - scales) value:0];
            [clear endEncoding];
        }
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:e.kernels->norm_quantize];
        [encoder setBuffer:(id<MTLBuffer>)bx.buffer offset:bx.offset atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bf.buffer offset:bf.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)target.buffer offset:target.offset atIndex:2];
        [encoder setBytes:&p length:sizeof(p) atIndex:3];
        [encoder dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
        [encoder endEncoding];
        if (alias) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)target.buffer sourceOffset:target.offset
                        toBuffer:(id<MTLBuffer>)bdst.buffer destinationOffset:bdst.offset size:dst_bytes];
            [blit endEncoding];
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status norm_quantize_execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int n_nodes, void*, void* user_data) {
        Execution e = {context, nodes, n_nodes, static_cast<Kernels*>(user_data)};
        static bool logged = false;
        if (!logged) {
            logged = true;
            NSLog(@"sd.cpp Metal fuse: norm-mul-quantize fusion active");
        }
        return e.kernels->submit(context->backend, norm_quantize_encode, &e);
    }

    // ---- RMS_NORM -> MUL(weight) -> sd.rope_apply, 128-column heads ----

    struct RmsRopeParams {
        uint32_t heads, tokens, batch, interleaved;
        uint64_t x_nb1, x_nb2, x_nb3;
        uint64_t pe_nb0, pe_nb1, pe_nb2, pe_nb3;
        float eps;
        uint32_t zero;
    };

    static int rms_rope_match(ggml_backend_dev_t, const ggml_cgraph* graph, int first, void* user_data) {
        if (!static_cast<Kernels*>(user_data)->rms_rope || first + 2 >= ggml_graph_n_nodes(const_cast<ggml_cgraph*>(graph)))
            return 0;
        const auto* rms  = node_at(graph, first);
        const auto* mul  = node_at(graph, first + 1);
        const auto* rope = node_at(graph, first + 2);
        if (rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || mul->src[0] != rms || !sd_ggml_rope_describe(rope) ||
            rope->src[0] != mul)
            return 0;
        int32_t interleaved;
        std::memcpy(&interleaved, ggml_ext_op_attributes(rope), sizeof(interleaved));
        const auto* x  = rms->src[0];
        const auto* w  = mul->src[1];
        const auto* pe = rope->src[1];
        bool aligned   = true;
        for (int i = 1; i < 4; ++i)
            aligned = aligned && x->nb[i] % 16 == 0 && pe->nb[i] % sizeof(float) == 0;
        return interleaved && x->type == GGML_TYPE_F32 && rms->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                       x->ne[0] == 128 && x->nb[0] == sizeof(float) && aligned && ggml_is_contiguous(rms) &&
                       ggml_are_same_shape(rms, mul) && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && ggml_nelements(w) == 128 &&
                       pe->type == GGML_TYPE_F32 && pe->ne[0] == 2 && pe->ne[1] == 2 && pe->ne[2] == 64 && pe->ne[3] == x->ne[2] &&
                       pe->nb[0] == sizeof(float) && rope->type == GGML_TYPE_F32 && ggml_is_contiguous(rope) &&
                       fits_uint32(x->ne[1] * x->ne[2] * x->ne[3])
                   ? 3
                   : 0;
    }

    static ggml_status rms_rope_encode(void* command_buffer, void* user_data) {
        auto& e         = *static_cast<Execution*>(user_data);
        const auto* rms = e.nodes[0];
        const auto* mul = e.nodes[1];
        const auto* rope = e.nodes[2];
        const auto* x   = rms->src[0];
        const auto* w   = mul->src[1];
        const auto* pe  = rope->src[1];
        ggml_ext_metal_buffer bx, bw, bpe, bdst, target;
        size_t x_bytes, w_bytes, pe_bytes, dst_bytes;
        if (!bind_tensor(e.kernels, x, bx, x_bytes) || !bind_tensor(e.kernels, w, bw, w_bytes) ||
            !bind_tensor(e.kernels, pe, bpe, pe_bytes) || !bind_tensor(e.kernels, rope, bdst, dst_bytes))
            return GGML_STATUS_FAILED;
        const bool alias = overlaps(bdst, dst_bytes, bx, x_bytes) || overlaps(bdst, dst_bytes, bw, w_bytes) ||
                           overlaps(bdst, dst_bytes, bpe, pe_bytes);
        target           = bdst;
        if (alias && (!e.context->workspace || !e.kernels->buffer(e.context->workspace, 0, dst_bytes, &target)))
            return GGML_STATUS_FAILED;
        float eps;
        std::memcpy(&eps, rms->op_params, sizeof(eps));
        const RmsRopeParams p = {uint32_t(x->ne[1]), uint32_t(x->ne[2]), uint32_t(x->ne[3]), 1u,
                                 uint64_t(x->nb[1]), uint64_t(x->nb[2]), uint64_t(x->nb[3]),
                                 uint64_t(pe->nb[0]), uint64_t(pe->nb[1]), uint64_t(pe->nb[2]), uint64_t(pe->nb[3]), eps, 0};
        const uint64_t rows                  = uint64_t(p.heads) * p.tokens * p.batch;
        id<MTLCommandBuffer> command         = (id<MTLCommandBuffer>)command_buffer;
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        [encoder setComputePipelineState:e.kernels->rms_rope];
        [encoder setBuffer:(id<MTLBuffer>)bx.buffer offset:bx.offset atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)bw.buffer offset:bw.offset atIndex:1];
        [encoder setBuffer:(id<MTLBuffer>)bpe.buffer offset:bpe.offset atIndex:2];
        [encoder setBuffer:(id<MTLBuffer>)target.buffer offset:target.offset atIndex:3];
        [encoder setBytes:&p length:sizeof(p) atIndex:4];
        [encoder dispatchThreadgroups:MTLSizeMake((rows + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [encoder endEncoding];
        if (alias) {
            id<MTLBlitCommandEncoder> blit = [command blitCommandEncoder];
            [blit copyFromBuffer:(id<MTLBuffer>)target.buffer sourceOffset:target.offset
                        toBuffer:(id<MTLBuffer>)bdst.buffer destinationOffset:bdst.offset size:ggml_nbytes(rope)];
            [blit endEncoding];
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status rms_rope_execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int n_nodes, void*, void* user_data) {
        Execution e = {context, nodes, n_nodes, static_cast<Kernels*>(user_data)};
        static bool logged = false;
        if (!logged) {
            logged = true;
            NSLog(@"sd.cpp Metal fuse: rms-mul-rope fusion active");
        }
        return e.kernels->submit(context->backend, rms_rope_encode, &e);
    }

}  // namespace sd_metal_fuse

void sd_ggml_register_metal_fuse(ggml_backend_dev_t device) {
    using namespace sd_metal_fuse;
    const char* off = std::getenv("SD_METAL_FUSE");
    if (off && std::strcmp(off, "0") == 0)
        return;
    const char* single = std::getenv("SD_METAL_FUSE_OFF");
    auto enabled       = [&](const char* name) { return !single || !std::strstr(single, name); };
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
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        options.mathMode           = MTLMathModeSafe;
        NSError* error             = nil;
        id<MTLLibrary> library     = [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_fuse_source] options:options error:&error];
        [options release];
        if (!library) {
            NSLog(@"sd.cpp Metal fuse: kernels failed to compile: %@", error);
            return;
        }
        auto pipeline = [&](NSString* name) {
            id<MTLFunction> function           = [library newFunctionWithName:name];
            id<MTLComputePipelineState> result = function ? [metal newComputePipelineStateWithFunction:function error:&error] : nil;
            [function release];
            return result;
        };
        kernels->concat_cast = pipeline(@"sd_concat_cast_f16");
        kernels->gated       = pipeline(@"sd_gated_residual");
        [library release];
        MTLCompileOptions* fast_options = [[MTLCompileOptions alloc] init];
        kernels->fast = [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_fuse_source] options:fast_options error:&error];
        [fast_options release];
        if (kernels->fast) {
            id<MTLFunction> function = [kernels->fast newFunctionWithName:@"sd_norm_mul_quantize_h256"];
            kernels->norm_quantize   = function ? [metal newComputePipelineStateWithFunction:function error:&error] : nil;
            [function release];
            id<MTLFunction> rope_function = [kernels->fast newFunctionWithName:@"sd_rms_mul_rope_d128"];
            kernels->rms_rope             = rope_function ? [metal newComputePipelineStateWithFunction:rope_function error:&error] : nil;
            [rope_function release];
            if (kernels->rms_rope && kernels->rms_rope.maxTotalThreadsPerThreadgroup < 256) {
                [kernels->rms_rope release];
                kernels->rms_rope = nil;
            }
            if (kernels->norm_quantize && kernels->norm_quantize.maxTotalThreadsPerThreadgroup < 1024) {
                NSLog(@"sd.cpp Metal fuse: norm-mul-quantize needs 1024 threads per threadgroup, has %lu", (unsigned long)kernels->norm_quantize.maxTotalThreadsPerThreadgroup);
                [kernels->norm_quantize release];
                kernels->norm_quantize = nil;
            }
        }
        if (!kernels->concat_cast || kernels->concat_cast.maxTotalThreadsPerThreadgroup < 256 || !kernels->gated ||
            kernels->gated.maxTotalThreadsPerThreadgroup < 256 || !kernels->fast) {
            NSLog(@"sd.cpp Metal fuse: pipeline unavailable: %@", error);
            return;
        }
        NSLog(@"sd.cpp Metal fuse: concat-to-FP16, gated residual and swiglu-quantize fusions enabled");
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.concat_cast.metal.v1";
        desc.op                   = GGML_OP_CONCAT;
        desc.priority             = 200;
        desc.match                = match;
        desc.prepare              = prepare;
        desc.destroy              = [](void*, void*) {};
        desc.execute              = execute;
        desc.user_data            = kernels.get();
        if (enabled("concat"))
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name    = "sd.gated_residual.metal.v1";
        desc.op      = GGML_OP_MUL;
        desc.match   = gated_match;
        desc.execute = gated_execute;
        if (enabled("gated"))
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name    = "sd.swiglu_quantize.metal.v1";
        desc.op      = GGML_OP_GLU;
        desc.match   = swiglu_quantize_match;
        desc.execute = swiglu_quantize_execute;
        if (enabled("swiglu"))
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name  = "sd.swiglu_quantize_f16.metal.v1";
        desc.match = swiglu_quantize_f16_match;
        if (enabled("swiglu"))
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name    = "sd.norm_mul_quantize.metal.v1";
        desc.op      = GGML_OP_NORM;
        desc.match   = norm_quantize_match;
        desc.execute = norm_quantize_execute;
        if (enabled("norm"))
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        desc.name    = "sd.rms_mul_rope.metal.v1";
        desc.op      = GGML_OP_RMS_NORM;
        desc.match   = rms_rope_match;
        desc.execute = rms_rope_execute;
        if (enabled("rope"))
            GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        static std::vector<std::unique_ptr<Kernels>> registrations;
        registrations.push_back(std::move(kernels));
    }
}
