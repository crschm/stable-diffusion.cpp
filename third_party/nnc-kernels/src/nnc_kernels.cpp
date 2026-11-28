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

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

#include <mutex>

struct nnck_context {
    NS::SharedPtr<MTL::Device> device;
    DeviceProperties properties = {};
    ShaderCache cache;
    std::mutex mutex;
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

    bool describe(uint32_t M, uint32_t N, uint32_t K, uint32_t io, bool bias, bool hadamard, NAInt8MatMulDescriptor* desc) {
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

extern "C" int nnck_int8_matmul_plan_get(nnck_context* context, const nnck_int8_matmul_params* params, nnck_int8_matmul_plan* plan) {
    NAInt8MatMulDescriptor desc;
    if (!context || !params || !plan ||
        !describe(params->M, params->N, params->K, params->io, params->bias != 0, params->hadamard256 != 0, &desc))
        return 0;
    std::lock_guard<std::mutex> lock(context->mutex);
    *plan = {};
    auto* pool = NS::AutoreleasePool::alloc()->init();
    const NAInt8MatMulKernelDescriptor choice(desc, context->properties);
    auto* value = context->cache.findKernel<NAInt8MatMulKernel, NAInt8MatMulDescriptor, NAInt8MatMulKernelDescriptor>(desc, context->device.get(), context->properties);
    const auto* kernel = value->kernel;
    fill(&plan->quantize, value->second.get(), MTL::Size(params->M, 1, 1), MTL::Size(kernel->activationQuantizeThreads, 1, 1));
    plan->block[0]          = choice.blockDimensions[0];
    plan->block[1]          = choice.blockDimensions[1];
    plan->block[2]          = choice.blockDimensions[2];
    plan->simdgroups        = choice.executionSIMDGroups;
    plan->register_operands = choice.useRegisterOperands;
    if (use_small_m(desc)) {
        const auto small     = small_m_descriptor(desc);
        auto* small_value    = context->cache.findKernel<NAInt8MatMulSmallMKernel, NAInt8MatMulSmallMDescriptor, NAInt8MatMulSmallMKernelDescriptor>(small, context->device.get(), context->properties);
        const auto* skernel  = small_value->kernel;
        const auto offsets   = small.scratchOffsets();
        plan->small_m        = 1;
        plan->partials_bytes = offsets.total;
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
    pool->release();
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
