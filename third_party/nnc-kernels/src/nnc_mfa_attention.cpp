// Metal FlashAttention for GPUs without Neural Accelerators: C interface to
// ccv's AttentionKernel (lib/nnc/mfa/kernels/Attention*.cpp, copied unchanged).
//
// The encoding follows the forward branch of ccv_nnc_mfa_encode_attention for
// GPUs without Neural Accelerators (ccv lib/nnc/mfa/ccv_nnc_mfa_attention.cpp,
// cd09222b, the block after "params.type == 0 && params.use_neural_accelerators"):
// descriptor with leading dimensions Hq * D and Hk * D, block mask, then the
// attention dispatch over ceil(R / block) * Hq * batch threadgroups. Not
// carried over: the single-row kernel (AttentionR1), varlen sequences,
// attention sinks, causal masks, relative bias, runtime R/C (loadR/loadC) and
// ccv's FP16 cast of O (the caller takes O in FP32). Copyright of the ported
// logic: (c) 2010, Liu Liu, BSD-3-Clause (see ../COPYING).
#include "nnc_kernels.h"

#include "nnc/mfa/ccv_nnc_mfa.hpp"
#include "nnc/mfa/kernels/AttentionDescriptor.hpp"
#include "nnc/mfa/kernels/AttentionKernel.hpp"
#include "nnc/mfa/kernels/AttentionKernelDescriptor.hpp"
#include "nnc_error.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>

// AttentionKernel::findPrecompiledLibrary lives in nnc_mfa_precompiled.cpp: since
// macOS 26 the Metal compilers reject the __asm declarations of the asynchronous
// copies, and ccv falls back to libraries built with an earlier toolchain (a
// subset of them, tools/extract_precompiled.py). A shape without one compiles
// the same tiles without asynchronous copies (AttentionKernel.cpp, constructor).

struct nnck_mfa_context {
    NS::SharedPtr<MTL::Device> device;
    ShaderCache cache;
    mutable std::mutex mutex;
    std::unordered_set<AttentionDescriptor> failed;  // shapes whose pipelines did not build
    std::string last_error;
};

namespace {

    // SD_METAL_PIPELINE_TIMING=1 as in nnc_kernels.cpp: pipeline builds over 1 ms go to stderr.
    void pipeline_time(const char* what, double ms) {
        static const bool enabled = [] {
            const char* flag = std::getenv("SD_METAL_PIPELINE_TIMING");
            return flag && std::strcmp(flag, "0") != 0;
        }();
        if (enabled && ms >= 1.0)
            fprintf(stderr, "nnck pipeline %s: %.1f ms\n", what, ms);
    }

    bool describe(const nnck_mfa_attention_params* p, AttentionDescriptor* d, std::string* why) {
        auto fail = [&](const char* reason) {
            *why = reason;
            return false;
        };
        if (!p->R || !p->C || !p->D || !p->Hq || !p->Hk || !p->batch)
            return fail("empty shape");
        if (p->Hq > 65535 || p->Hk > 65535 || p->Hq % p->Hk)
            return fail("heads: Hq must be a multiple of Hk, both at most 65535");
        // The largest head dimension of ccv's forward parameter tables.
        if (p->D > 384)
            return fail("head dimension above 384");
        // ccv: outputElements <= UINT32_MAX; offsets inside the kernel are 32-bit.
        const uint64_t q_elems = uint64_t(p->R) * p->Hq * p->D, kv_elems = uint64_t(p->C) * p->Hk * p->D;
        if (q_elems * p->batch > UINT32_MAX || kv_elems * p->batch > UINT32_MAX ||
            (p->masked && uint64_t(p->R) * p->C * p->mask_batches > UINT32_MAX))
            return fail("tensor too large for 32-bit offsets");
        if (p->masked && p->mask_batches != 1 && p->mask_batches != p->batch)
            return fail("mask batches must be 1 or the batch size");
        d->loadR                     = false;
        d->loadC                     = false;
        d->lowPrecisionInputs        = true;
        d->isBF16                    = false;
        d->lowPrecisionIntermediates = p->fp32_intermediates == 0;
        d->matrixDimensions          = simd::uint3{p->R, p->C, p->D};
        d->transposeState            = simd::uchar4{0, 0, 0, 0};
        d->Hq                        = (unsigned short)p->Hq;
        d->Hk                        = (unsigned short)p->Hk;
        d->batchDimension            = p->batch;
        d->scale                     = p->scale;
        d->isCausal                  = false;
        d->masked                    = p->masked != 0;
        d->isVarlen                  = false;
        d->attentionSinks            = false;
        d->sinksPerQuery             = false;
        d->relativeBiasExtent        = 0;
        d->slidingWindow             = 0;
        d->maskBatchStride           = p->masked && p->mask_batches > 1 ? p->R * p->C : 0;
        if (p->batch > 1) {
            d->batchStrides[AttentionOperand::Q] = p->R * p->D * p->Hq;
            d->batchStrides[AttentionOperand::K] = p->C * p->D * p->Hk;
            d->batchStrides[AttentionOperand::V] = p->C * p->D * p->Hk;
            d->batchStrides[AttentionOperand::O] = p->R * p->D * p->Hq;
        }
        simd::uint4 leading;
        leading[0]           = p->Hq * p->D;
        leading[1]           = p->Hk * p->D;
        leading[2]           = p->Hk * p->D;
        leading[3]           = p->Hq * p->D;
        d->leadingDimensions = leading;
        d->type              = AttentionKernelType::forward;
        return true;
    }

    struct Layout {
        size_t l, block_mask, total;
        uint32_t q_tiles, k_tiles;
    };

    // ccv's scratch for this branch without the staged FP16 output: L (FP32 or
    // FP16, sized as FP32 like ccv) and the block mask, 256-byte aligned.
    Layout layout(const AttentionKernel* kernel, const nnck_mfa_attention_params* p) {
        Layout l    = {};
        l.q_tiles   = (p->R + kernel->blockDimensions[0] - 1) / kernel->blockDimensions[0];
        l.k_tiles   = (p->C + kernel->blockDimensions[1] - 1) / kernel->blockDimensions[1];
        auto align  = [](size_t value) { return (value + 255) & ~size_t(255); };
        l.l         = 0;
        l.total     = align(sizeof(float) * size_t(p->R) * p->Hq * p->batch);
        l.block_mask = l.total;
        if (p->masked)
            l.total = align(l.total + size_t(p->mask_batches) * l.q_tiles * l.k_tiles);
        return l;
    }

    // Finds or builds the pipelines of params with the error state of
    // nnc_error.cpp armed; call with the context mutex held.
    PipelineValue<AttentionKernel>* lookup(nnck_mfa_context* context, const nnck_mfa_attention_params* params, AttentionDescriptor* desc) {
        if (!describe(params, desc, &context->last_error)) {
            context->last_error = "mfa attention: " + context->last_error;
            return nullptr;
        }
        if (context->failed.count(*desc)) {
            context->last_error = "mfa attention: shape failed before";
            return nullptr;
        }
        nnck_error_clear();
        auto* pool    = NS::AutoreleasePool::alloc()->init();
        const auto t0 = std::chrono::steady_clock::now();
        auto* value   = context->cache.findKernel<AttentionKernel, AttentionDescriptor, AttentionKernelDescriptor>(*desc, context->device.get(), DeviceProperties());
        pipeline_time("mfa attention", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        const bool ok = value && value->kernel && value->kernel->library && value->pipeline && (!desc->masked || value->second) && !nnck_error_failed();
        pool->release();
        if (!ok) {
            context->failed.insert(*desc);
            context->last_error = std::string("mfa attention: ") + (nnck_error_failed() ? nnck_error_message() : "pipeline missing");
        }
        nnck_error_clear();
        return ok ? value : nullptr;
    }

}  // namespace

extern "C" nnck_mfa_context* nnck_mfa_context_create(void* mtl_device) {
    auto* device = static_cast<MTL::Device*>(mtl_device);
    // ccv_nnc_mfa.cpp, mfa::context::context: MFA is supported from Apple7 on.
    if (!device || !device->supportsFamily(MTL::GPUFamilyApple7))
        return nullptr;
    auto* context   = new nnck_mfa_context;
    context->device = NS::RetainPtr(device);
    return context;
}

extern "C" void nnck_mfa_context_destroy(nnck_mfa_context* context) {
    delete context;
}

extern "C" const char* nnck_mfa_context_last_error(const nnck_mfa_context* context) {
    if (!context)
        return "no context";
    // A copy per thread: another thread may set a new message meanwhile.
    thread_local std::string copy;
    std::lock_guard<std::mutex> lock(context->mutex);
    copy = context->last_error;
    return copy.c_str();
}

extern "C" size_t nnck_mfa_attention_prepare(nnck_mfa_context* context, const nnck_mfa_attention_params* params) {
    if (!context || !params)
        return 0;
    std::lock_guard<std::mutex> lock(context->mutex);
    AttentionDescriptor desc;
    auto* value = lookup(context, params, &desc);
    return value ? layout(value->kernel, params).total : 0;
}

extern "C" int nnck_mfa_attention_encode(nnck_mfa_context* context, const nnck_mfa_attention_params* params, void* command_buffer,
                                         const nnck_buffer* q, const nnck_buffer* k, const nnck_buffer* v, const nnck_buffer* o,
                                         const nnck_buffer* mask, const nnck_buffer* scratch, size_t scratch_bytes) {
    if (!context || !params || !command_buffer || !q || !k || !v || !o || !scratch || (params->masked && !mask))
        return 0;
    std::lock_guard<std::mutex> lock(context->mutex);
    AttentionDescriptor desc;
    auto* value = lookup(context, params, &desc);
    if (!value)
        return 0;
    const auto* kernel = value->kernel;
    const Layout l     = layout(kernel, params);
    if (l.total > scratch_bytes) {
        context->last_error = "mfa attention: scratch smaller than the layout";
        return 0;
    }
    auto* pool    = NS::AutoreleasePool::alloc()->init();
    auto* command = static_cast<MTL::CommandBuffer*>(command_buffer);
    auto* encoder = command->computeCommandEncoder();  // serial: the attention sees the block mask
    auto bind     = [&](const nnck_buffer& b, size_t extra, int index) {
        encoder->setBuffer(static_cast<MTL::Buffer*>(b.buffer), b.offset + extra, index);
    };
    if (desc.masked) {
        encoder->setComputePipelineState(value->second.get());
        encoder->setThreadgroupMemoryLength(AttentionKernel::blockMaskThreads * sizeof(uint32_t) * 2, 0);
        bind(*mask, 0, 15);
        bind(*scratch, l.block_mask, 16);
        encoder->dispatchThreadgroups(MTL::Size(l.q_tiles, l.k_tiles, params->mask_batches),
                                      MTL::Size(AttentionKernel::blockMaskThreads, 1, 1));
    }
    encoder->setComputePipelineState(value->pipeline.get());
    encoder->setThreadgroupMemoryLength(kernel->threadgroupMemoryAllocation, 0);
    bind(*q, 0, AttentionOperand(AttentionOperand::Q).bufferIndex());
    bind(*k, 0, AttentionOperand(AttentionOperand::K).bufferIndex());
    bind(*v, 0, AttentionOperand(AttentionOperand::V).bufferIndex());
    bind(*o, 0, AttentionOperand(AttentionOperand::O).bufferIndex());
    bind(*scratch, l.l, AttentionOperand(AttentionOperand::L).bufferIndex());
    if (desc.masked) {
        bind(*mask, 0, 15);
        bind(*scratch, l.block_mask, 16);
    }
    encoder->dispatchThreadgroups(MTL::Size(uint64_t(l.q_tiles) * params->Hq * params->batch, 1, 1),
                                  MTL::Size(kernel->threadgroupSize, 1, 1));
    encoder->endEncoding();
    pool->release();
    return 1;
}
