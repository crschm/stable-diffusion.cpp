// C interface to the kernels extracted from libccv/nnc.
//
// The selection of kernel, tile and path follows ccv's dispatcher
// lib/nnc/mfa/ccv_nnc_mfa_scaled_gemm.cpp (ccv cd09222b, Neural Accelerator
// branch of ccv_nnc_mfa_encode_scaled_gemm) and the device query of
// lib/nnc/mfa/ccv_nnc_mfa.cpp (context constructor). Tile rules themselves
// live unchanged in kernels/NAInt8MatMulKernelDescriptor.cpp. Copyright of the
// ported logic: (c) 2010, Liu Liu, BSD-3-Clause (see ../COPYING).
#include "nnc_kernels.h"

#include "nnc/mfa/ccv_nnc_mfa.hpp"
#include "nnc/mfa/kernels/NAInt8MatMulDescriptor.hpp"
#include "nnc/mfa/kernels/NAInt8MatMulKernel.hpp"
#include "nnc/mfa/kernels/NAInt8MatMulKernelDescriptor.hpp"
#include "nnc/mfa/kernels/NAInt8MatMulSmallMDescriptor.hpp"
#include "nnc/mfa/kernels/NAInt8MatMulSmallMKernel.hpp"
#include "nnc/mfa/kernels/NAInt8MatMulSmallMKernelDescriptor.hpp"
#include "nnc/mfa/kernels/NAInt8AttentionDescriptor.hpp"
#include "nnc/mfa/kernels/NAInt8AttentionKernel.hpp"
#include "nnc/mfa/kernels/NAInt8AttentionKernelDescriptor.hpp"
#include "nnc_error.hpp"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>

struct nnck_context {
    NS::SharedPtr<MTL::Device> device;
    DeviceProperties properties = {};
    ShaderCache cache;
    std::mutex mutex;
    // Shapes whose pipelines failed to build (the cache keeps the broken
    // value), and the message of the last failure.
    std::unordered_set<size_t> failed;
    std::string last_error;
};

namespace {

    // ccv_nnc_mfa_scaled_gemm.cpp
    constexpr uint32_t kNAInt8MatMulSmallMLowKMaxM     = 16;
    constexpr uint32_t kNAInt8MatMulSmallMReducedMaxM  = 16;
    constexpr uint32_t kNAInt8MatMulSmallMHighK        = 16384;
    constexpr uint32_t kNAInt8MatMulSmallMPack         = 8;

    bool precision(uint32_t io, GEMMOperandPrecision* result) {
        switch (io) {
            case NNCK_IO_FP16:
                *result = GEMMOperandPrecision::FP16;
                return true;
            case NNCK_IO_BF16:
                *result = GEMMOperandPrecision::BF16;
                return true;
            case NNCK_IO_FP32:
                *result = GEMMOperandPrecision::FP32;
                return true;
        }
        return false;
    }

    // ccv_nnc_mfa.cpp, mfa::context::context: query once per device.
    uint32_t gpu_core_count(MTL::Device* device) {
        uint32_t result         = 0;
        const io_service_t service = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(device->registryID()));
        if (service) {
            CFTypeRef value = IORegistryEntryCreateCFProperty(service, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
            int cores       = 0;
            if (value && CFGetTypeID(value) == CFNumberGetTypeID() &&
                CFNumberGetValue((CFNumberRef)value, kCFNumberIntType, &cores) && cores > 0)
                result = uint32_t(cores);
            if (value)
                CFRelease(value);
            IOObjectRelease(service);
        }
        return result;
    }

    NAInt8MatMulSmallMDescriptor small_m_descriptor(const NAInt8MatMulDescriptor& matmul) {
        NAInt8MatMulSmallMDescriptor desc;
        desc.batchDimension   = 1;
        desc.ioPrecision      = matmul.ioPrecision;
        desc.matrixDimensions = matmul.matrixDimensions;
        desc.useBias          = matmul.useBias;
        desc.loadM            = false;
        return desc;
    }

    // ccv_nnc_mfa_scaled_gemm.cpp, use_na_int8_matmul_small_m (unbatched,
    // no leading dimensions: this interface has neither).
    bool use_small_m(const NAInt8MatMulDescriptor& matmul) {
        const uint32_t M = matmul.matrixDimensions[0], K = matmul.matrixDimensions[2];
        const uint16_t splitK       = small_m_descriptor(matmul).splitK();
        const uint32_t high_k_max_m = splitK > 1 ? kNAInt8MatMulSmallMReducedMaxM : 8;
        const uint32_t max_m        = K >= kNAInt8MatMulSmallMHighK ? high_k_max_m : kNAInt8MatMulSmallMLowKMaxM;
        return M <= max_m && (K % kNAInt8MatMulSmallMPack) == 0 && K < 65536;
    }

    void fill(nnck_dispatch* dispatch, MTL::ComputePipelineState* pipeline, MTL::Size groups, MTL::Size threads) {
        dispatch->pipeline        = pipeline;
        dispatch->threadgroups[0] = groups.width;
        dispatch->threadgroups[1] = groups.height;
        dispatch->threadgroups[2] = groups.depth;
        dispatch->threads[0]      = threads.width;
        dispatch->threads[1]      = threads.height;
        dispatch->threads[2]      = threads.depth;
    }

    bool describe(uint32_t M, uint32_t N, uint32_t K, uint32_t io, bool bias, bool hadamard, NAInt8MatMulDescriptor* desc, bool out_fp16 = false,
                  bool src_fp16 = false) {
        GEMMOperandPrecision p;
        if (!M || !N || !K || !precision(io, &p))
            return false;
        // The activation quantizer indexes rows with 32-bit offsets.
        if (uint64_t(M) * K > UINT32_MAX)
            return false;
        // NAInt8MatMulDescriptor::findKernel precondition for the rotation.
        if (hadamard && (K % 256 != 0 || K > 65536))
            return false;
        desc->batchDimension        = 1;
        desc->ioPrecision           = p;
        desc->matrixDimensions      = simd::uint3{M, N, K};
        desc->batchStrides          = std::nullopt;
        desc->leadingDimensions     = std::nullopt;
        desc->useBias               = bias;
        desc->activationHadamard256 = hadamard;
        desc->outputFP16            = out_fp16;
        desc->sourceFP16            = src_fp16;
        desc->loadM                 = false;
        return true;
    }

}  // namespace

extern "C" nnck_context* nnck_context_create(void* mtl_device) {
    auto* device = static_cast<MTL::Device*>(mtl_device);
    // ccv_nnc_mfa_has_neural_accelerators: only Apple10 has them.
    if (!device || !device->supportsFamily(MTL::GPUFamily(1010)))
        return nullptr;
    auto* context                 = new nnck_context;
    context->device               = NS::RetainPtr(device);
    context->properties.coreCount = gpu_core_count(device);
    return context;
}

extern "C" void nnck_context_destroy(nnck_context* context) {
    delete context;
}

extern "C" uint32_t nnck_context_core_count(const nnck_context* context) {
    return context ? context->properties.coreCount : 0;
}

extern "C" const char* nnck_context_last_error(const nnck_context* context) {
    return context ? context->last_error.c_str() : "no context";
}

namespace {

    // SD_METAL_PIPELINE_TIMING=1: every lookup that took longer than 1 ms (a pipeline built, not a cache
    // hit) goes to stderr with the wall clock and the running total of build time in this process.
    void pipeline_time(const char* what, double ms) {
        static const bool enabled = [] {
            const char* flag = std::getenv("SD_METAL_PIPELINE_TIMING");
            return flag && std::strcmp(flag, "0") != 0;
        }();
        static double total = 0;
        static int builds   = 0;
        if (!enabled || ms < 1.0)
            return;
        total += ms;
        builds += 1;
        const double now = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
        fprintf(stderr, "[%.3f] nnck pipeline %s: %.1f ms (builds %d, total %.1f ms)\n", now, what, ms, builds, total);
    }

    // Runs a cache lookup with the error state of nnc_error.cpp armed: a Metal
    // compile error or a precondition inside the generators marks the shape
    // as failed instead of trapping. Call with the context mutex held.
    template <typename Lookup, typename Check>
    bool guarded(nnck_context* context, size_t key, const char* what, Lookup lookup, Check complete) {
        if (context->failed.count(key)) {
            context->last_error = std::string(what) + ": shape failed before";
            return false;
        }
        nnck_error_clear();
        auto* pool    = NS::AutoreleasePool::alloc()->init();
        const auto t0 = std::chrono::steady_clock::now();
        auto* value   = lookup();
        pipeline_time(what, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        const bool ok = value && !nnck_error_failed() && complete(value);
        pool->release();
        if (!ok) {
            context->failed.insert(key);
            context->last_error = std::string(what) + ": " + (nnck_error_failed() ? nnck_error_message() : "pipeline missing");
        }
        nnck_error_clear();
        return ok;
    }

}

extern "C" int nnck_int8_matmul_plan_get(nnck_context* context, const nnck_int8_matmul_params* params, nnck_int8_matmul_plan* plan) {
    NAInt8MatMulDescriptor desc;
    if (!context || !params || !plan)
        return 0;
    std::lock_guard<std::mutex> lock(context->mutex);
    if (!describe(params->M, params->N, params->K, params->io, params->bias != 0, params->hadamard256 != 0, &desc, params->out_fp16 != 0, params->src_fp16 != 0)) {
        context->last_error = "int8 matmul: shape not supported";
        return 0;
    }
    if (params->out_fp16 && use_small_m(desc)) {
        context->last_error = "int8 matmul: FP16 output only on the native path";
        return 0;
    }
    *plan = {};
    const NAInt8MatMulKernelDescriptor choice(desc, context->properties);
    PipelineValue<NAInt8MatMulKernel>* value = nullptr;
    if (!guarded(context, std::hash<NAInt8MatMulDescriptor>()(desc), "int8 matmul",
                 [&] { return value = context->cache.findKernel<NAInt8MatMulKernel, NAInt8MatMulDescriptor, NAInt8MatMulKernelDescriptor>(desc, context->device.get(), context->properties); },
                 [](auto* v) { return v->pipeline && v->second; }))
        return 0;
    const auto* kernel = value->kernel;
    fill(&plan->quantize, value->second.get(), MTL::Size(params->M, 1, 1), MTL::Size(kernel->activationQuantizeThreads, 1, 1));
    plan->block[0]          = choice.blockDimensions[0];
    plan->block[1]          = choice.blockDimensions[1];
    plan->block[2]          = choice.blockDimensions[2];
    plan->simdgroups        = choice.executionSIMDGroups;
    plan->register_operands = choice.useRegisterOperands;
    if (use_small_m(desc)) {
        const auto small = small_m_descriptor(desc);
        PipelineValue<NAInt8MatMulSmallMKernel>* small_value = nullptr;
        if (!guarded(context, std::hash<NAInt8MatMulSmallMDescriptor>()(small) ^ 0x5e11, "int8 matmul small-M",
                     [&] { return small_value = context->cache.findKernel<NAInt8MatMulSmallMKernel, NAInt8MatMulSmallMDescriptor, NAInt8MatMulSmallMKernelDescriptor>(small, context->device.get(), context->properties); },
                     [](auto* v) { return v->pipeline && v->second; }))
            return 0;
        const auto* skernel  = small_value->kernel;
        plan->small_m        = 1;
        plan->partials_bytes = small.scratchOffsets().total;
        fill(&plan->matmul, small_value->pipeline.get(), skernel->threadgroupsPerGrid(small),
             MTL::Size(skernel->threadgroupSize(small_value->pipeline.get()), 1, 1));
        fill(&plan->reduce, small_value->second.get(),
             MTL::Size((uint64_t(params->M) * params->N + 255) / 256, 1, 1), MTL::Size(256, 1, 1));
        plan->block[0]   = skernel->blockDimensions[0];
        plan->block[1]   = skernel->blockDimensions[1];
        plan->block[2]   = skernel->blockDimensions[2];
        plan->simdgroups = skernel->executionSIMDGroups;
    } else {
        fill(&plan->matmul, value->pipeline.get(), kernel->threadgroupsPerGrid(params->M, params->N, 1),
             kernel->threadsPerThreadgroup(value->pipeline.get()));
    }
    return 1;
}

extern "C" size_t nnck_int8_matmul_scratch_bytes(const nnck_int8_matmul_params* params) {
    NAInt8MatMulDescriptor desc;
    if (!params || !describe(params->M, params->N, params->K, params->io, params->bias != 0, params->hadamard256 != 0, &desc) || !use_small_m(desc))
        return 0;
    return small_m_descriptor(desc).scratchOffsets().total;
}

extern "C" int nnck_int8_quantize_get(nnck_context* context, uint32_t M, uint32_t K, uint32_t io, uint8_t hadamard256, nnck_dispatch* dispatch) {
    // The quantizer reads only M and K. N = K picks the library of a square
    // matmul; its matmul pipeline is compiled alongside and stays unused.
    nnck_int8_matmul_params params = {M, K, K, io, 0, hadamard256};
    nnck_int8_matmul_plan plan;
    if (!dispatch || !nnck_int8_matmul_plan_get(context, &params, &plan))
        return 0;
    *dispatch = plan.quantize;
    return 1;
}

extern "C" int nnck_int8_quantize_f16_source_get(nnck_context* context, uint32_t M, uint32_t K, uint32_t io, uint8_t hadamard256, nnck_dispatch* dispatch) {
    nnck_int8_matmul_params params = {M, K, K, io, 0, hadamard256, 0, 1};
    nnck_int8_matmul_plan plan;
    if (!dispatch || !nnck_int8_matmul_plan_get(context, &params, &plan))
        return 0;
    *dispatch = plan.quantize;
    return 1;
}

// MARK: - Quantized attention
//
// Port of the forward branch of ccv_nnc_mfa_encode_attention for
// use_quantized_attention (ccv lib/nnc/mfa/ccv_nnc_mfa_attention.cpp,
// cd09222b, the block "params.type == 0 && params.use_neural_accelerators &&
// params.use_quantized_attention"): descriptor, scratch layout, Q/K/V
// quantization, K and V means, block mask and the attention dispatch.
// Not carried over: varlen sequences, attention sinks, a saved logsumexp,
// causal masks, runtime R/C (loadR/loadC, ccv's global flags) and the
// mean correction they require.

namespace {

    struct AttentionLayout {
        uint32_t q_tiles, k_tiles, q_mask_tiles, k_mask_tiles;
        size_t q_int8, k_int8, v_int8, q_scale, k_scale, v_scale, v_mean, k_mean;
        size_t v_mean_partial, v_mean_partial_bytes, block_mask, l, padded_v_tail, padded_v_tail_bytes;
        size_t total;
    };

    bool attention_describe(const nnck_attention_params* p, uint32_t cores, NAInt8AttentionDescriptor* desc, std::string* why) {
        GEMMOperandPrecision io;
        auto fail = [&](const char* reason) {
            *why = reason;
            return false;
        };
        if (!precision(p->io, &io))
            return fail("unknown IO precision");
        if (!p->R || !p->C || !p->D || !p->Hq || !p->Hk || !p->batch)
            return fail("empty shape");
        if (p->Hq > 65535 || p->Hk > 65535 || p->Hq % p->Hk)
            return fail("heads: Hq must be a multiple of Hk, both at most 65535");
        // NAInt8AttentionKernel preconditions (forward, outputTileSize <= D).
        if (p->hadamard && (p->D < 8 || p->D > 256 || p->D % 8))
            return fail("Hadamard rotation needs 8 <= D <= 256, D % 8 == 0");
        if (p->D > 256)
            return fail("head dimension above 256");
        // Offsets inside the kernels are 32-bit per batch.
        const uint64_t q_elems = uint64_t(p->R) * p->Hq * p->D, kv_elems = uint64_t(p->C) * p->Hk * p->D;
        if (q_elems > UINT32_MAX || kv_elems > UINT32_MAX || (p->masked && uint64_t(p->R) * p->C > UINT32_MAX))
            return fail("tensor too large for 32-bit offsets");
        if (p->masked && p->mask_batches != 1 && p->mask_batches != p->batch)
            return fail("mask batches must be 1 or the batch size");
        desc->quantizePV       = p->quantize_pv != 0;
        desc->loadR            = false;
        desc->loadC            = false;
        desc->ioPrecision      = io;
        desc->matrixDimensions = simd::uint3{p->R, p->C, p->D};
        desc->Hq               = (unsigned short)p->Hq;
        desc->Hk               = (unsigned short)p->Hk;
        desc->batchDimension   = p->batch;
        desc->scale            = p->scale;
        desc->isCausal         = false;
        desc->masked           = p->masked != 0;
        desc->isVarlen         = false;
        desc->attentionSinks   = false;
        desc->qkHadamard       = p->hadamard != 0;
        desc->qkMeanCorrection = false;
        if (p->masked && p->mask_batches > 1)
            desc->maskBatchStride = p->R * p->C;
        desc->lowPrecisionIntermediates = p->io != NNCK_IO_FP32;
        if (p->batch > 1) {
            desc->batchStrides[AttentionOperand::Q] = p->R * p->D * p->Hq;
            desc->batchStrides[AttentionOperand::K] = p->C * p->D * p->Hk;
            desc->batchStrides[AttentionOperand::V] = p->C * p->D * p->Hk;
            desc->batchStrides[AttentionOperand::O] = p->R * p->D * p->Hq;
        }
        (void)cores;
        return true;
    }

    // Scratch layout of ccv's dispatcher. Reads only fields that the kernel
    // copies from its descriptor, so prepare can size the workspace without
    // compiling; NAInt8AttentionKernel::vMeanPartialBytes and paddedVTailBytes
    // are mirrored for that reason.
    template <typename K>
    AttentionLayout attention_layout(const K& k, const nnck_attention_params* p) {
        AttentionLayout l   = {};
        auto align_up       = [](size_t value) { return (value + 255) & ~size_t(255); };
        auto reserve        = [&](size_t size) { const size_t offset = l.total; l.total = align_up(l.total + size); return offset; };
        const uint32_t B    = p->batch;
        l.q_tiles           = (p->R + k.qScaleTileSize - 1) / k.qScaleTileSize;
        l.k_tiles           = (p->C + k.kvScaleTileSize - 1) / k.kvScaleTileSize;
        l.q_mask_tiles      = (p->R + k.blockDimensions[0] - 1) / k.blockDimensions[0];
        l.k_mask_tiles      = (p->C + k.blockDimensions[1] - 1) / k.blockDimensions[1];
        const size_t q_bs   = size_t(p->R) * p->D * p->Hq, kv_bs = size_t(p->C) * p->D * p->Hk;
        const size_t v_mean = size_t(B) * p->Hk * p->D * sizeof(float);
        const auto lp       = k.lowPrecisionIntermediates ?
            (k.ioPrecision == GEMMOperandPrecision::BF16 ? GEMMOperandPrecision::BF16 :
                (k.ioPrecision == GEMMOperandPrecision::FP32 ? GEMMOperandPrecision::FP32 : GEMMOperandPrecision::FP16)) :
            GEMMOperandPrecision(GEMMOperandPrecision::FP32);
        const uint32_t chunks = std::max<uint32_t>(1, (p->C + NAInt8AttentionKernel::vMeanChunkRows - 1) / NAInt8AttentionKernel::vMeanChunkRows);
        const bool padded_tail = !k.quantizePV && k.hasCRemainder && !k.masked && !k.isVarlen;
        l.q_int8               = reserve(B * q_bs);
        l.k_int8               = reserve(B * kv_bs);
        l.v_int8               = k.quantizePV ? reserve(B * kv_bs) : 0;
        l.q_scale              = reserve(size_t(B) * p->Hq * l.q_tiles * sizeof(float));
        l.k_scale              = reserve(size_t(B) * p->Hk * l.k_tiles * sizeof(float));
        l.v_scale              = k.quantizePV ? reserve(size_t(B) * p->Hk * l.k_tiles * sizeof(float)) : 0;
        l.v_mean               = k.quantizePV || k.qkHadamard ? reserve(v_mean) : 0;
        l.k_mean               = k.qkHadamard ? reserve(v_mean) : 0;
        l.v_mean_partial_bytes = (k.quantizePV || k.qkHadamard) && chunks > 1 ?
            size_t(B) * (k.qkHadamard ? 2 : 1) * p->Hk * chunks * p->D * sizeof(float) : 0;
        l.v_mean_partial       = l.v_mean_partial_bytes ? reserve(l.v_mean_partial_bytes) : 0;
        l.block_mask           = k.masked ? reserve(size_t(p->masked ? p->mask_batches : 0) * l.q_mask_tiles * l.k_mask_tiles) : 0;
        l.l                    = reserve(size_t(B) * p->Hq * p->R * lp.size());
        l.padded_v_tail_bytes  = padded_tail ? size_t(B) * k.blockDimensions[1] * p->Hk * p->D * k.ioPrecision.size() : 0;
        l.padded_v_tail        = l.padded_v_tail_bytes ? reserve(l.padded_v_tail_bytes) : 0;
        return l;
    }

    void bind(MTL::ComputeCommandEncoder* encoder, const nnck_buffer& b, size_t extra, int index) {
        encoder->setBuffer(static_cast<MTL::Buffer*>(b.buffer), b.offset + extra, index);
    }

}  // namespace

extern "C" size_t nnck_attention_scratch_bytes(const nnck_context* context, const nnck_attention_params* params) {
    NAInt8AttentionDescriptor desc;
    std::string why;
    if (!context || !params || !attention_describe(params, context->properties.coreCount, &desc, &why))
        return 0;
    const NAInt8AttentionKernelDescriptor kd(desc, context->properties);
    return attention_layout(kd, params).total;
}

extern "C" int nnck_attention_encode(nnck_context* context, const nnck_attention_params* params, void* command_buffer,
                                     const nnck_buffer* q, const nnck_buffer* k, const nnck_buffer* v, const nnck_buffer* o,
                                     const nnck_buffer* mask, const nnck_buffer* scratch, size_t scratch_bytes) {
    if (!context || !params || !command_buffer || !q || !k || !v || !o || !scratch || (params->masked && !mask))
        return 0;
    std::lock_guard<std::mutex> lock(context->mutex);
    NAInt8AttentionDescriptor desc;
    if (!attention_describe(params, context->properties.coreCount, &desc, &context->last_error)) {
        context->last_error = "attention: " + context->last_error;
        return 0;
    }
    PipelineValue<NAInt8AttentionKernel>* value = nullptr;
    if (!guarded(context, std::hash<NAInt8AttentionDescriptor>()(desc), "attention",
                 [&] { return value = context->cache.findKernel<NAInt8AttentionKernel, NAInt8AttentionDescriptor, NAInt8AttentionKernelDescriptor>(desc, context->device.get(), context->properties); },
                 [&](auto* v) { return v->pipeline && v->second && v->third && (!desc.quantizePV || v->fourth) &&
                                       ((!desc.quantizePV && !desc.qkHadamard) || (v->fifth && v->seventh)) && (!desc.masked || v->sixth); }))
        return 0;
    const auto* kernel = value->kernel;
    const AttentionLayout layout = attention_layout(*kernel, params);
    if (layout.total > scratch_bytes) {
        context->last_error = "attention: scratch smaller than the layout";
        return 0;
    }
    const uint32_t B         = params->batch;
    const bool hadamard      = desc.qkHadamard;
    auto* pool               = NS::AutoreleasePool::alloc()->init();
    auto* command            = static_cast<MTL::CommandBuffer*>(command_buffer);
    auto* encoder            = command->computeCommandEncoder();  // serial: each dispatch sees the previous one's writes
    auto encode_quantize     = [&](MTL::ComputePipelineState* pipeline, uint16_t threads, const nnck_buffer& source,
                               size_t int8_offset, size_t scale_offset, uint32_t tiles, uint32_t heads, bool is_k) {
        encoder->setComputePipelineState(pipeline);
        bind(encoder, source, 0, 0);
        bind(encoder, *scratch, int8_offset, 1);
        bind(encoder, *scratch, scale_offset, 2);
        if (hadamard)
            bind(encoder, *scratch, layout.k_mean, 3);
        if (layout.padded_v_tail_bytes && is_k) {
            bind(encoder, *v, 0, 4);
            bind(encoder, *scratch, layout.padded_v_tail, 5);
        }
        encoder->dispatchThreadgroups(MTL::Size(tiles, heads, B), MTL::Size(threads, 1, 1));
    };
    auto encode_mean = [&]() {
        bind(encoder, *v, 0, 0);
        bind(encoder, *scratch, layout.v_mean, 1);
        if (hadamard) {
            bind(encoder, *k, 0, 2);
            bind(encoder, *scratch, layout.k_mean, 3);
        }
        kernel->encodeVMean(encoder, value->fifth.get(), value->seventh.get(), static_cast<MTL::Buffer*>(scratch->buffer),
                            scratch->offset + layout.v_mean_partial, B, params->C);
    };
    encode_quantize(value->second.get(), NAInt8AttentionKernel::qQuantizeThreads, *q, layout.q_int8, layout.q_scale, layout.q_tiles, params->Hq, false);
    if (hadamard)
        encode_mean();
    encode_quantize(value->third.get(), NAInt8AttentionKernel::kvQuantizeThreads, *k, layout.k_int8, layout.k_scale, layout.k_tiles, params->Hk, true);
    if (desc.quantizePV && !hadamard)
        encode_mean();
    if (desc.quantizePV) {
        encoder->setComputePipelineState(value->fourth.get());
        bind(encoder, *v, 0, 0);
        bind(encoder, *scratch, layout.v_int8, 1);
        bind(encoder, *scratch, layout.v_scale, 2);
        bind(encoder, *scratch, layout.v_mean, 3);
        encoder->dispatchThreadgroups(MTL::Size(layout.k_tiles, params->Hk, B), MTL::Size(NAInt8AttentionKernel::kvQuantizeThreads, 1, 1));
    }
    if (desc.masked) {
        encoder->setComputePipelineState(value->sixth.get());
        encoder->setThreadgroupMemoryLength(NAInt8AttentionKernel::blockMaskThreads * sizeof(uint32_t) * 2, 0);
        bind(encoder, *mask, 0, 15);
        bind(encoder, *scratch, layout.block_mask, 16);
        encoder->dispatchThreadgroups(MTL::Size(layout.q_mask_tiles, layout.k_mask_tiles, params->mask_batches),
                                      MTL::Size(NAInt8AttentionKernel::blockMaskThreads, 1, 1));
    }
    encoder->setComputePipelineState(value->pipeline.get());
    encoder->setThreadgroupMemoryLength(kernel->threadgroupMemoryAllocation(), 0);
    bind(encoder, *scratch, layout.q_int8, 0);
    bind(encoder, *scratch, layout.k_int8, 1);
    if (desc.quantizePV) {
        bind(encoder, *scratch, layout.v_int8, 2);
        bind(encoder, *scratch, layout.v_scale, 12);
        bind(encoder, *scratch, layout.v_mean, 14);
    } else {
        bind(encoder, *v, 0, 2);
        if (layout.padded_v_tail_bytes)
            bind(encoder, *scratch, layout.padded_v_tail, 5);
    }
    bind(encoder, *o, 0, 3);
    bind(encoder, *scratch, layout.l, 4);
    bind(encoder, *scratch, layout.q_scale, 10);
    bind(encoder, *scratch, layout.k_scale, 11);
    if (desc.masked) {
        bind(encoder, *mask, 0, 15);
        bind(encoder, *scratch, layout.block_mask, 16);
    }
    encoder->dispatchThreadgroups(kernel->threadgroupsPerGrid(B, params->R), MTL::Size(kernel->threadgroupSize(value->pipeline.get()), 1, 1));
    encoder->endEncoding();
    pool->release();
    return 1;
}
