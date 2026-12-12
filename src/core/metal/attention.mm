// FLASH_ATTN_EXT on the Neural Accelerators with nnc's quantized attention
// (NAInt8Attention of libccv/nnc, third_party/nnc-kernels): Q, K and V are
// quantized to INT8 (Q per 16 rows, K and V per 64 rows and head, Q and K
// rotated with a Hadamard matrix per head, as Draw Things runs Qwen Image),
// so results differ from ggml's FP16 kernel by the quantization error.
// SD_METAL_NNC_ATTENTION=0 disables the override, =qk quantizes only Q and K
// and keeps softmax(QK) and V in FP16 (ccv's quantize_pv off, slower, closer
// to ggml's result). ggml's kernel stays for every node
// the override does not take (shape, type, sinks, ALiBi, soft-capping,
// per-head masks, sequences below the preference threshold).
//
// GPUs without Neural Accelerators (GPU families Apple7 to Apple9: M1 to M4)
// get nnc's FP16 Metal FlashAttention instead (ccv's AttentionKernel with
// ccv's precompiled asynchronous-copy libraries, the kernel Draw Things runs
// there, third_party/nnc-kernels nnck_mfa_*): Q, K
// and V in FP16, S and P in FP16 like Draw Things (SD_METAL_MFA_ATTENTION_F32=1
// keeps them in FP32), O written straight into the F32 output.
// SD_METAL_MFA_ATTENTION=0 disables it, =1 registers it on a GPU with Neural
// Accelerators as well (comparisons on an M5; the INT8 attention keeps the
// higher priority unless SD_METAL_NNC_ATTENTION=0). ggml's kernel stays for
// every node it does not take (shape, type, sinks, ALiBi, soft-capping,
// per-head masks, pipelines that fail to build, queries below the threshold).
#include "core/ggml_extensions.h"
#include "ggml-ext-metal.h"
#include "int8_source.h"
#include "nnc_kernels.h"
#include "nnc_timing.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <climits>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace sd_metal_attention {

    struct Kernels {
        id<MTLComputePipelineState> gather_f32_f16 = nil;
        id<MTLComputePipelineState> gather_f16_f16 = nil;
        id<MTLComputePipelineState> gather_f16_f32 = nil;
        ggml_ext_metal_buffer_fn buffer            = nullptr;
        ggml_ext_metal_submit_fn submit            = nullptr;
        nnck_context* nnc                          = nullptr;
        bool quantize_pv                           = true;
        nnck_mfa_context* mfa                      = nullptr;  // FP16 MFA attention (no Neural Accelerators)
        bool mfa_fp32                              = false;

        ~Kernels() {
            [gather_f32_f16 release];
            [gather_f16_f16 release];
            [gather_f16_f32 release];
            if (nnc)
                nnck_context_destroy(nnc);
            if (mfa)
                nnck_mfa_context_destroy(mfa);
        }
    };

    struct GatherParams {
        uint32_t ne0, ne1, ne2, ne3;
        uint64_t nb0, nb1, nb2, nb3;
    };

    static float param(const ggml_tensor* node, int index) {
        float value;
        std::memcpy(&value, reinterpret_cast<const char*>(node->op_params) + index * sizeof(value), sizeof(value));
        return value;
    }

    static size_t aligned(size_t bytes) {
        return (bytes + 255) / 256 * 256;
    }

    // Whether t holds [batch][rows][heads][D] in FP16 already (ggml order
    // [D, rows, heads, batch] with rows outermost after the head).
    static bool row_major_f16(const ggml_tensor* t, int64_t rows_dim) {
        if (t->type != GGML_TYPE_F16 || t->nb[0] != 2)
            return false;
        const int64_t heads_dim = rows_dim == 1 ? 2 : 1;
        return size_t(t->nb[heads_dim]) == size_t(t->ne[0]) * 2 &&
               size_t(t->nb[rows_dim]) == size_t(t->ne[0]) * t->ne[heads_dim] * 2 &&
               size_t(t->nb[3]) == size_t(t->ne[0]) * t->ne[1] * t->ne[2] * 2;
    }

    struct Shape {
        nnck_attention_params params = {};
        const ggml_tensor *q, *k, *v, *mask;
        bool stage_k, stage_v, stage_mask;
        size_t q16, k16, v16, o16, m16, nnc;  // workspace offsets
        size_t nnc_bytes, total;
    };

    static bool describe(const Kernels* kernels, const ggml_tensor* node, Shape* s) {
        if (!kernels->nnc || node->op != GGML_OP_FLASH_ATTN_EXT)
            return false;
        const auto *q = node->src[0], *k = node->src[1], *v = node->src[2], *mask = node->src[3];
        auto io_type  = [](const ggml_tensor* t) { return t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16); };
        if (!io_type(q) || !io_type(k) || !io_type(v) || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) ||
            node->src[4] || node->src[5] || param(node, 1) != 0.0f || param(node, 2) != 0.0f ||
            q->nb[0] != ggml_type_size(q->type) || k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type) ||
            k->ne[0] != q->ne[0] || v->ne[0] != q->ne[0] || !ggml_are_same_shape(k, v) ||
            q->ne[3] != k->ne[3] || k->ne[2] < 1 || q->ne[2] % k->ne[2] ||
            q->ne[1] > INT_MAX || k->ne[1] > INT_MAX || q->ne[3] > 65535)
            return false;
        // ggml's mask: F16 [n_kv, >= n_q, heads or 1, batch or 1], additive.
        // nnc takes one mask per batch, shared by all heads.
        if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1] || mask->ne[2] != 1 ||
                     (mask->ne[3] != 1 && mask->ne[3] != q->ne[3]) || mask->nb[0] != 2))
            return false;
        auto& p        = s->params;
        p.R            = uint32_t(q->ne[1]);
        p.C            = uint32_t(k->ne[1]);
        p.D            = uint32_t(q->ne[0]);
        p.Hq           = uint32_t(q->ne[2]);
        p.Hk           = uint32_t(k->ne[2]);
        p.batch        = uint32_t(q->ne[3]);
        p.scale        = param(node, 0);
        p.io           = NNCK_IO_FP16;
        p.masked       = mask != nullptr;
        p.hadamard     = p.D >= 8 && p.D <= 256 && p.D % 8 == 0;
        p.quantize_pv  = kernels->quantize_pv ? 1 : 0;
        p.mask_batches = mask ? uint32_t(mask->ne[3]) : 0;
        s->q = q, s->k = k, s->v = v, s->mask = mask;
        s->nnc_bytes = nnck_attention_scratch_bytes(kernels->nnc, &p);
        if (!s->nnc_bytes)
            return false;
        s->stage_k    = !row_major_f16(k, 1);
        s->stage_v    = !row_major_f16(v, 1);
        s->stage_mask = mask && !(mask->ne[1] == q->ne[1] && size_t(mask->nb[1]) == size_t(mask->ne[0]) * 2 &&
                                  size_t(mask->nb[3]) == size_t(mask->ne[0]) * mask->ne[1] * 2);
        const size_t q_bytes = size_t(p.batch) * p.R * p.Hq * p.D * 2, kv_bytes = size_t(p.batch) * p.C * p.Hk * p.D * 2;
        size_t offset        = 0;
        auto reserve         = [&](size_t bytes) { const size_t at = offset; offset += aligned(bytes); return at; };
        s->q16   = reserve(q_bytes);
        s->k16   = s->stage_k ? reserve(kv_bytes) : 0;
        s->v16   = s->stage_v ? reserve(kv_bytes) : 0;
        s->o16   = reserve(q_bytes);
        s->m16   = s->stage_mask ? reserve(size_t(p.mask_batches) * p.R * p.C * 2) : 0;
        s->nnc   = reserve(s->nnc_bytes);
        s->total = offset;
        return true;
    }

    static bool supports(ggml_backend_dev_t, const ggml_tensor* node, void* user_data) {
        Shape s;
        return describe(static_cast<Kernels*>(user_data), node, &s);
    }

    // INT8 attention pays off and stays within the image model's tolerance on
    // long sequences: the DiT's image tokens (1024 from 512x512 up). Shorter
    // sequences (text encoders, prompts) keep ggml's FP16 kernel, where the
    // effect of INT8 attention is unmeasured. Own threshold, 2026-11-28.
    static bool preferred(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        return node->src[0]->ne[1] >= 1024 && node->src[1]->ne[1] >= 1024;
    }

    static ggml_status prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void* user_data) {
        Shape s;
        if (!describe(static_cast<Kernels*>(user_data), nodes[0], &s))
            return GGML_STATUS_FAILED;
        *bytes = s.total;
        return GGML_STATUS_SUCCESS;
    }

    static bool bind_tensor(Kernels* kernels, const ggml_tensor* tensor, ggml_ext_metal_buffer& result) {
        auto buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !tensor->data)
            return false;
        const size_t offset = uintptr_t(tensor->data) - uintptr_t(ggml_backend_buffer_get_base(buffer));
        // A view's extent: from its first byte to its last element.
        size_t extent = ggml_type_size(tensor->type);
        for (int i = 0; i < GGML_MAX_DIMS; ++i)
            extent += size_t(tensor->ne[i] - 1) * tensor->nb[i];
        return kernels->buffer(buffer, offset, extent, &result);
    }

    struct Execution {
        const ggml_ext_execution_context* context;
        ggml_tensor* node;
        Kernels* kernels;
        // sd.nnc_attention_quantize: the ConvRot(256) node the FP16 output is
        // quantized into (instead of the F32 widening into node).
        const ggml_tensor* quant = nullptr;
    };

    static void gather(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> pipeline, const ggml_ext_metal_buffer& src,
                       const ggml_ext_metal_buffer& dst, const GatherParams& p) {
        const uint64_t total = uint64_t(p.ne0) * p.ne1 * p.ne2 * p.ne3;
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:(id<MTLBuffer>)src.buffer offset:src.offset atIndex:0];
        [encoder setBuffer:(id<MTLBuffer>)dst.buffer offset:dst.offset atIndex:1];
        [encoder setBytes:&p length:sizeof(p) atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // ggml order [D, rows, heads, batch] -> [batch][rows][heads][D].
    static GatherParams rows_before_heads(const ggml_tensor* t, int64_t rows) {
        return {uint32_t(t->ne[0]), uint32_t(rows), uint32_t(t->ne[2]), uint32_t(t->ne[3]),
                uint64_t(t->nb[0]), uint64_t(t->nb[1]), uint64_t(t->nb[2]), uint64_t(t->nb[3])};
    }

    static ggml_status encode(void* command_buffer, void* user_data) {
        auto& e       = *static_cast<Execution*>(user_data);
        auto* kernels = e.kernels;
        Shape s;
        if (!describe(kernels, e.node, &s))
            return GGML_STATUS_FAILED;
        ggml_ext_metal_buffer q, k, v, mask, dst, workspace;
        if (!bind_tensor(kernels, s.q, q) || !bind_tensor(kernels, s.k, k) || !bind_tensor(kernels, s.v, v) ||
            (!e.quant && !bind_tensor(kernels, e.node, dst)) || (s.mask && !bind_tensor(kernels, s.mask, mask)) ||
            !e.context->workspace || !kernels->buffer(e.context->workspace, 0, s.total, &workspace))
            return GGML_STATUS_FAILED;
        auto at = [&](size_t offset) {
            ggml_ext_metal_buffer b = workspace;
            b.offset += offset;
            return b;
        };
        const auto& p = s.params;
        id<MTLCommandBuffer> command          = (id<MTLCommandBuffer>)command_buffer;
        sd_metal_timing::observe(command, sd_metal_timing::ATTENTION);
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        auto f16_from = [&](const ggml_tensor* t) { return t->type == GGML_TYPE_F32 ? kernels->gather_f32_f16 : kernels->gather_f16_f16; };
        gather(encoder, f16_from(s.q), q, at(s.q16), rows_before_heads(s.q, s.q->ne[1]));
        if (s.stage_k)
            gather(encoder, f16_from(s.k), k, at(s.k16), rows_before_heads(s.k, s.k->ne[1]));
        if (s.stage_v)
            gather(encoder, f16_from(s.v), v, at(s.v16), rows_before_heads(s.v, s.v->ne[1]));
        if (s.stage_mask)
            gather(encoder, kernels->gather_f16_f16, mask, at(s.m16), rows_before_heads(s.mask, s.q->ne[1]));
        [encoder endEncoding];

        auto nnc_buffer = [](const ggml_ext_metal_buffer& b) { return nnck_buffer{b.buffer, b.offset}; };
        const nnck_buffer nq = nnc_buffer(at(s.q16)), nk = nnc_buffer(s.stage_k ? at(s.k16) : k),
                          nv = nnc_buffer(s.stage_v ? at(s.v16) : v), no = nnc_buffer(at(s.o16)),
                          nm = nnc_buffer(s.stage_mask ? at(s.m16) : mask), scratch = nnc_buffer(at(s.nnc));
        if (!nnck_attention_encode(kernels->nnc, &p, command_buffer, &nq, &nk, &nv, &no, s.mask ? &nm : nullptr, &scratch, s.nnc_bytes)) {
            // The staging work already encoded only writes the workspace.
            NSLog(@"sd.cpp Metal nnc attention failed: %s", nnck_context_last_error(kernels->nnc));
            return GGML_STATUS_FAILED;
        }

        if (e.quant) {
            // O: [batch][R][Hq][D] in FP16 is row-major [rows][Hq * D], the input
            // rows of the next INT8 linear: rotated and quantized straight from FP16
            // into the packed ConvRot tensor (codes, then one F32 scale per row).
            const uint32_t k = uint32_t(p.Hq) * p.D, rows = uint32_t(p.batch) * p.R;
            const uint64_t padded = (uint64_t(rows) + 3) / 4 * 4, scale_offset = uint64_t(k) * padded;
            ggml_ext_metal_buffer packed;
            nnck_dispatch quantize;
            if (!bind_tensor(kernels, e.quant, packed) ||
                !nnck_int8_quantize_f16_source_get(kernels->nnc, rows, k, NNCK_IO_FP32, 1, &quantize))
                return GGML_STATUS_FAILED;
            if (padded != rows) {
                const size_t extent = ggml_nbytes(e.quant), first = size_t(k) * rows;
                const size_t scales = size_t(scale_offset) + size_t(rows) * sizeof(float);
                id<MTLBlitCommandEncoder> clear = [command blitCommandEncoder];
                [clear fillBuffer:(id<MTLBuffer>)packed.buffer range:NSMakeRange(packed.offset + first, size_t(scale_offset) - first) value:0];
                if (extent > scales)
                    [clear fillBuffer:(id<MTLBuffer>)packed.buffer range:NSMakeRange(packed.offset + scales, extent - scales) value:0];
                [clear endEncoding];
            }
            ggml_ext_metal_buffer o = at(s.o16), xs = packed;
            xs.offset += scale_offset;
            encoder = [command computeCommandEncoder];
            [encoder setComputePipelineState:(id<MTLComputePipelineState>)quantize.pipeline];
            [encoder setBuffer:(id<MTLBuffer>)o.buffer offset:o.offset atIndex:0];
            [encoder setBuffer:(id<MTLBuffer>)packed.buffer offset:packed.offset atIndex:1];
            [encoder setBuffer:(id<MTLBuffer>)xs.buffer offset:xs.offset atIndex:2];
            [encoder dispatchThreadgroups:MTLSizeMake(quantize.threadgroups[0], quantize.threadgroups[1], quantize.threadgroups[2])
                    threadsPerThreadgroup:MTLSizeMake(quantize.threads[0], quantize.threads[1], quantize.threads[2])];
            [encoder endEncoding];
            return GGML_STATUS_SUCCESS;
        }
        // O: [batch][R][Hq][D] in FP16 -> dst F32, same element order.
        encoder                  = [command computeCommandEncoder];
        const GatherParams flat  = {uint32_t(ggml_nelements(e.node)), 1, 1, 1, 2, 0, 0, 0};
        gather(encoder, kernels->gather_f16_f32, at(s.o16), dst, flat);
        [encoder endEncoding];
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int, void*, void* user_data) {
        Execution e = {context, nodes[0], static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, encode, &e);
    }

    // ---- FLASH_ATTN_EXT -> VIEW/RESHAPE -> quantize_i8_convrot(256) ----
    // The attention output feeds only the ConvRot quantizer of the next INT8
    // linear (Qwen Image's to_out): the FP16 O is quantized directly, without
    // the F32 widening pass and the quantizer's F32 read (SD_METAL_NNC_ATTN_QUANT=0
    // keeps the separate steps).
    static int quantize_match(ggml_backend_dev_t dev, const ggml_cgraph* graph, int first, void* user_data) {
        auto* g       = const_cast<ggml_cgraph*>(graph);
        const int n   = ggml_graph_n_nodes(g);
        const auto* a = ggml_graph_node(g, first);
        Shape s;
        if (!describe(static_cast<Kernels*>(user_data), a, &s) || !preferred(dev, a, user_data) || s.params.D % 4)
            return 0;
        int i = first + 1;
        const ggml_tensor* last = a;
        while (i < n && i - first <= 4) {
            const auto* v = ggml_graph_node(g, i);
            if ((v->op != GGML_OP_VIEW && v->op != GGML_OP_RESHAPE) || v->src[0] != last || v->view_offs != 0 || !ggml_is_contiguous(v))
                break;
            last = v;
            ++i;
        }
        if (i >= n || last == a)
            return 0;
        const auto* quant = ggml_graph_node(g, i);
        int group         = 0;
        const int64_t k = int64_t(s.params.Hq) * s.params.D, rows = int64_t(s.params.batch) * s.params.R;
        if (!sd_ggml_convrot_describe(quant, &group) || group != 256 || quant->src[0] != last || last->ne[0] != k ||
            ggml_nrows(last) != rows || k % 256 || k > 65536)
            return 0;
        return i - first + 1;
    }

    static ggml_status quantize_prepare(ggml_backend_t backend, ggml_tensor* const* nodes, int n_nodes, void** state, size_t* bytes, void* user_data) {
        return prepare(backend, nodes, n_nodes, state, bytes, user_data);
    }

    static ggml_status quantize_execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int n_nodes, void*, void* user_data) {
        Execution e = {context, nodes[0], static_cast<Kernels*>(user_data), nodes[n_nodes - 1]};
        static bool logged = false;
        if (!logged) {
            logged = true;
            NSLog(@"sd.cpp Metal attention: attention-quantize fusion active (%d nodes)", n_nodes);
        }
        return e.kernels->submit(context->backend, encode, &e);
    }

    // ---- FP16 Metal FlashAttention for GPUs without Neural Accelerators ----

    struct MfaShape {
        nnck_mfa_attention_params params = {};
        const ggml_tensor *q, *k, *v, *mask;
        bool stage_q, stage_k, stage_v, stage_mask;
        size_t q16, k16, v16, m16, mfa;  // workspace offsets
        size_t mfa_bytes, total;
    };

    // Takes the node when MFA can compute it as ggml defines it: no sinks,
    // ALiBi or soft-capping, one mask for all heads, K and V of the same
    // shape, Q heads a multiple of the K/V heads. The pipelines are built here
    // (cached per shape), so a shape whose pipelines fail stays with ggml.
    static bool describe_mfa(const Kernels* kernels, const ggml_tensor* node, MfaShape* s) {
        if (!kernels->mfa || node->op != GGML_OP_FLASH_ATTN_EXT)
            return false;
        const auto *q = node->src[0], *k = node->src[1], *v = node->src[2], *mask = node->src[3];
        auto io_type  = [](const ggml_tensor* t) { return t && (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16); };
        if (!io_type(q) || !io_type(k) || !io_type(v) || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node) ||
            node->src[4] || node->src[5] || param(node, 1) != 0.0f || param(node, 2) != 0.0f ||
            q->nb[0] != ggml_type_size(q->type) || k->nb[0] != ggml_type_size(k->type) || v->nb[0] != ggml_type_size(v->type) ||
            k->ne[0] != q->ne[0] || v->ne[0] != q->ne[0] || !ggml_are_same_shape(k, v) ||
            q->ne[3] != k->ne[3] || k->ne[2] < 1 || q->ne[2] % k->ne[2] ||
            q->ne[1] > INT_MAX || k->ne[1] > INT_MAX || q->ne[3] > 65535)
            return false;
        if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[0] != k->ne[1] || mask->ne[1] < q->ne[1] || mask->ne[2] != 1 ||
                     (mask->ne[3] != 1 && mask->ne[3] != q->ne[3]) || mask->nb[0] != 2))
            return false;
        auto& p              = s->params;
        p.R                  = uint32_t(q->ne[1]);
        p.C                  = uint32_t(k->ne[1]);
        p.D                  = uint32_t(q->ne[0]);
        p.Hq                 = uint32_t(q->ne[2]);
        p.Hk                 = uint32_t(k->ne[2]);
        p.batch              = uint32_t(q->ne[3]);
        p.scale              = param(node, 0);
        p.masked             = mask != nullptr;
        p.fp32_intermediates = kernels->mfa_fp32 ? 1 : 0;
        p.mask_batches       = mask ? uint32_t(mask->ne[3]) : 0;
        s->q = q, s->k = k, s->v = v, s->mask = mask;
        s->mfa_bytes = nnck_mfa_attention_prepare(kernels->mfa, &p);
        if (!s->mfa_bytes)
            return false;
        s->stage_q    = !row_major_f16(q, 1);
        s->stage_k    = !row_major_f16(k, 1);
        s->stage_v    = !row_major_f16(v, 1);
        s->stage_mask = mask && !(mask->ne[1] == q->ne[1] && size_t(mask->nb[1]) == size_t(mask->ne[0]) * 2 &&
                                  size_t(mask->nb[3]) == size_t(mask->ne[0]) * mask->ne[1] * 2);
        const size_t q_bytes = size_t(p.batch) * p.R * p.Hq * p.D * 2, kv_bytes = size_t(p.batch) * p.C * p.Hk * p.D * 2;
        size_t offset        = 0;
        auto reserve         = [&](size_t bytes) { const size_t at = offset; offset += aligned(bytes); return at; };
        s->q16   = s->stage_q ? reserve(q_bytes) : 0;
        s->k16   = s->stage_k ? reserve(kv_bytes) : 0;
        s->v16   = s->stage_v ? reserve(kv_bytes) : 0;
        s->m16   = s->stage_mask ? reserve(size_t(p.mask_batches) * p.R * p.C * 2) : 0;
        s->mfa   = reserve(s->mfa_bytes);
        s->total = offset;
        return true;
    }

    static bool mfa_supports(ggml_backend_dev_t, const ggml_tensor* node, void* user_data) {
        MfaShape s;
        return describe_mfa(static_cast<Kernels*>(user_data), node, &s);
    }

    // Queries from 1024 tokens up: measured 1.4-2x faster than ggml's kernel on an
    // M5 with the Neural Accelerators switched off (Qwen Image 2.1 at 512 and 1024,
    // SDXL self and cross attention at 1024). Shorter queries (text encoders,
    // small UNet levels) keep ggml's kernel. Own threshold, 2026-12-12.
    static bool mfa_preferred(ggml_backend_dev_t, const ggml_tensor* node, void*) {
        return node->src[0]->ne[1] >= 1024;
    }

    static ggml_status mfa_prepare(ggml_backend_t, ggml_tensor* const* nodes, int, void**, size_t* bytes, void* user_data) {
        MfaShape s;
        if (!describe_mfa(static_cast<Kernels*>(user_data), nodes[0], &s))
            return GGML_STATUS_FAILED;
        *bytes = s.total;
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status mfa_encode(void* command_buffer, void* user_data) {
        auto& e       = *static_cast<Execution*>(user_data);
        auto* kernels = e.kernels;
        MfaShape s;
        if (!describe_mfa(kernels, e.node, &s))
            return GGML_STATUS_FAILED;
        ggml_ext_metal_buffer q, k, v, mask = {}, dst, workspace;
        if (!bind_tensor(kernels, s.q, q) || !bind_tensor(kernels, s.k, k) || !bind_tensor(kernels, s.v, v) ||
            !bind_tensor(kernels, e.node, dst) || (s.mask && !bind_tensor(kernels, s.mask, mask)) ||
            !e.context->workspace || !kernels->buffer(e.context->workspace, 0, s.total, &workspace))
            return GGML_STATUS_FAILED;
        auto at = [&](size_t offset) {
            ggml_ext_metal_buffer b = workspace;
            b.offset += offset;
            return b;
        };
        id<MTLCommandBuffer> command = (id<MTLCommandBuffer>)command_buffer;
        sd_metal_timing::observe(command, sd_metal_timing::ATTENTION);
        if (s.stage_q || s.stage_k || s.stage_v || s.stage_mask) {
            id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
            auto f16_from = [&](const ggml_tensor* t) { return t->type == GGML_TYPE_F32 ? kernels->gather_f32_f16 : kernels->gather_f16_f16; };
            if (s.stage_q)
                gather(encoder, f16_from(s.q), q, at(s.q16), rows_before_heads(s.q, s.q->ne[1]));
            if (s.stage_k)
                gather(encoder, f16_from(s.k), k, at(s.k16), rows_before_heads(s.k, s.k->ne[1]));
            if (s.stage_v)
                gather(encoder, f16_from(s.v), v, at(s.v16), rows_before_heads(s.v, s.v->ne[1]));
            if (s.stage_mask)
                gather(encoder, kernels->gather_f16_f16, mask, at(s.m16), rows_before_heads(s.mask, s.q->ne[1]));
            [encoder endEncoding];
        }
        // O: [batch][R][Hq][D] in F32 is the contiguous F32 output of
        // FLASH_ATTN_EXT ([D, Hq, R, batch] in ggml order): written in place.
        auto nnc_buffer = [](const ggml_ext_metal_buffer& b) { return nnck_buffer{b.buffer, b.offset}; };
        const nnck_buffer nq = nnc_buffer(s.stage_q ? at(s.q16) : q), nk = nnc_buffer(s.stage_k ? at(s.k16) : k),
                          nv = nnc_buffer(s.stage_v ? at(s.v16) : v), no = nnc_buffer(dst),
                          nm = nnc_buffer(s.stage_mask ? at(s.m16) : mask), scratch = nnc_buffer(at(s.mfa));
        if (!nnck_mfa_attention_encode(kernels->mfa, &s.params, command_buffer, &nq, &nk, &nv, &no, s.mask ? &nm : nullptr, &scratch,
                                       s.mfa_bytes)) {
            NSLog(@"sd.cpp Metal MFA attention failed: %s", nnck_mfa_context_last_error(kernels->mfa));
            return GGML_STATUS_FAILED;
        }
        return GGML_STATUS_SUCCESS;
    }

    static ggml_status mfa_execute(const ggml_ext_execution_context* context, ggml_tensor* const* nodes, int, void*, void* user_data) {
        Execution e = {context, nodes[0], static_cast<Kernels*>(user_data)};
        return e.kernels->submit(context->backend, mfa_encode, &e);
    }

    // The staging gathers of attention.metal, shared by both kernels.
    static std::unique_ptr<Kernels> make_kernels(id<MTLDevice> metal, ggml_ext_metal_buffer_fn get_buffer, ggml_ext_metal_submit_fn submit,
                                                 const char* who) {
        auto kernels               = std::make_unique<Kernels>();
        kernels->buffer            = get_buffer;
        kernels->submit            = submit;
        MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
        NSError* error             = nil;
        id<MTLLibrary> library     = [metal newLibraryWithSource:[NSString stringWithUTF8String:sd_metal_attention_source] options:options error:&error];
        [options release];
        if (!library) {
            NSLog(@"sd.cpp Metal %s attention: staging kernels failed to compile: %@", who, error);
            return nullptr;
        }
        auto pipeline = [&](NSString* name) {
            id<MTLFunction> function           = [library newFunctionWithName:name];
            id<MTLComputePipelineState> result = function ? [metal newComputePipelineStateWithFunction:function error:&error] : nil;
            [function release];
            return result;
        };
        kernels->gather_f32_f16 = pipeline(@"sd_attn_gather_f32_f16");
        kernels->gather_f16_f16 = pipeline(@"sd_attn_gather_f16_f16");
        kernels->gather_f16_f32 = pipeline(@"sd_attn_gather_f16_f32");
        [library release];
        if (!kernels->gather_f32_f16 || !kernels->gather_f16_f16 || !kernels->gather_f16_f32 ||
            kernels->gather_f32_f16.maxTotalThreadsPerThreadgroup < 256) {
            NSLog(@"sd.cpp Metal %s attention: staging pipelines unavailable: %@", who, error);
            return nullptr;
        }
        return kernels;
    }

    static std::vector<std::unique_ptr<Kernels>>& registrations() {
        static std::vector<std::unique_ptr<Kernels>> list;
        return list;
    }

    // SD_METAL_MFA_ATTENTION: unset = only on GPUs without Neural Accelerators,
    // 0 = off, 1 = on every GPU from Apple7 (on an M5 below the INT8 attention).
    static void register_mfa(ggml_backend_dev_t device, id<MTLDevice> metal, ggml_ext_metal_buffer_fn get_buffer,
                             ggml_ext_metal_submit_fn submit) {
        const char* mode = std::getenv("SD_METAL_MFA_ATTENTION");
        if (mode && std::strcmp(mode, "0") == 0)
            return;
        const bool forced = mode && std::strcmp(mode, "1") == 0;
        // ccv_nnc_mfa_has_neural_accelerators: only GPU family Apple10 has them.
        const bool neural_accelerators = [metal supportsFamily:(MTLGPUFamily)1010];
        if (neural_accelerators && !forced)
            return;
        auto kernels = make_kernels(metal, get_buffer, submit, "MFA");
        if (!kernels)
            return;
        kernels->mfa = nnck_mfa_context_create(metal);
        if (!kernels->mfa)
            return;  // below Apple7
        const char* f32    = std::getenv("SD_METAL_MFA_ATTENTION_F32");
        kernels->mfa_fp32  = f32 && std::strcmp(f32, "0") != 0;
        NSLog(@"sd.cpp Metal attention: using nnc FP16 Metal FlashAttention for FLASH_ATTN_EXT (%s intermediates%s)",
              kernels->mfa_fp32 ? "FP32" : "FP16", neural_accelerators ? ", beside the Neural Accelerators" : "");
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.nnc_mfa_attention.metal.v1";
        desc.op                   = GGML_OP_FLASH_ATTN_EXT;
        desc.priority             = 150;  // below the INT8 attention (200)
        desc.supports             = mfa_supports;
        desc.preferred            = mfa_preferred;
        desc.prepare              = mfa_prepare;
        desc.destroy              = [](void*, void*) {};
        desc.execute              = mfa_execute;
        desc.user_data            = kernels.get();
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        registrations().push_back(std::move(kernels));
    }

    // The INT8 attention on the Neural Accelerators (GPU family Apple10).
    static void register_nnc(ggml_backend_dev_t device, id<MTLDevice> metal, ggml_ext_metal_buffer_fn get_buffer,
                             ggml_ext_metal_submit_fn submit) {
        const char* off = std::getenv("SD_METAL_NNC_ATTENTION");
        if (off && std::strcmp(off, "0") == 0)
            return;
        nnck_context* nnc = nnck_context_create(metal);
        if (!nnc)
            return;  // no Neural Accelerators
        auto kernels = make_kernels(metal, get_buffer, submit, "nnc");
        if (!kernels) {
            nnck_context_destroy(nnc);
            return;
        }
        kernels->nnc         = nnc;
        kernels->quantize_pv = !(off && std::strcmp(off, "qk") == 0);
        NSLog(@"sd.cpp Metal attention: using nnc INT8 attention on the Neural Accelerators for FLASH_ATTN_EXT (%s)",
              kernels->quantize_pv ? "Q, K, P and V in INT8" : "Q and K in INT8, P and V in FP16");
        ggml_ext_kernel_desc desc = {};
        desc.abi_version          = GGML_EXT_ABI_VERSION;
        desc.name                 = "sd.nnc_int8_attention.metal.v1";
        desc.op                   = GGML_OP_FLASH_ATTN_EXT;
        desc.priority             = 200;
        desc.supports             = supports;
        desc.preferred            = preferred;
        desc.prepare              = prepare;
        desc.destroy              = [](void*, void*) {};
        desc.execute              = execute;
        desc.user_data            = kernels.get();
        GGML_ASSERT(ggml_ext_register_kernel(device, &desc));
        const char* fuse_off = std::getenv("SD_METAL_NNC_ATTN_QUANT");
        if (!fuse_off || std::strcmp(fuse_off, "0") != 0) {
            ggml_ext_kernel_desc fused = desc;
            fused.name      = "sd.nnc_attention_quantize.metal.v1";
            fused.priority  = 300;
            fused.supports  = nullptr;
            fused.preferred = nullptr;
            fused.match     = quantize_match;
            fused.prepare   = quantize_prepare;
            fused.execute   = quantize_execute;
            GGML_ASSERT(ggml_ext_register_kernel(device, &fused));
        }
        registrations().push_back(std::move(kernels));
    }

}  // namespace sd_metal_attention

void sd_ggml_register_metal_attention(ggml_backend_dev_t device) {
    using namespace sd_metal_attention;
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
        register_nnc(device, metal, get_buffer, submit);
        register_mfa(device, metal, get_buffer, submit);
    }
}
