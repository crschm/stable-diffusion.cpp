// Self-test of the extracted kernels without stable-diffusion.cpp.
//
// 1. INT8 matmul (FP32 IO, with and without the fused Hadamard-256 rotation):
//    random activations and INT8 weights, the plan's dispatches, then a CPU
//    check on sampled rows. Codes and activation scales are checked against a
//    CPU quantization (codes may differ by one where FP32 rounding of the
//    rotation lands on a tie), the output against exact INT32 dot products of
//    the GPU's own codes.
// 2. Quantized attention: the generator builds and compiles the forward
//    pipelines for the attention shape of Qwen Image 2.1 at 1024x1024.
// 3. Optional timing (--time N): median GPU time of the matmul dispatch.
//
// Usage: nnck_selftest [--time N] [--shapes all|small]
#include "nnc_kernels.h"

#include "nnc/mfa/ccv_nnc_mfa.hpp"
#include "nnc/mfa/kernels/NAInt8AttentionDescriptor.hpp"
#include "nnc/mfa/kernels/NAInt8AttentionKernel.hpp"
#include "nnc/mfa/kernels/NAInt8AttentionKernelDescriptor.hpp"
#include "../src/nnc_error.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

    struct Shape {
        uint32_t M, N, K;
        bool bias;
    };

    void encode(MTL::ComputeCommandEncoder* encoder, const nnck_dispatch& d) {
        encoder->setComputePipelineState(static_cast<MTL::ComputePipelineState*>(d.pipeline));
        encoder->dispatchThreadgroups(MTL::Size(d.threadgroups[0], d.threadgroups[1], d.threadgroups[2]),
                                      MTL::Size(d.threads[0], d.threads[1], d.threads[2]));
    }

    // Regular Hadamard of order 256 (H4 with -1 on the anti-diagonal, fourth
    // Kronecker power, normalised by 1/16), as sd.cpp's sd_ggml_rotate_convrot.
    void rotate256(const float* src, double* dst) {
        std::vector<double> v(src, src + 256);
        for (int stride = 1; stride < 256; stride *= 4) {
            std::vector<double> next(256);
            for (int i = 0; i < 256; ++i) {
                const int base = i / (4 * stride) * (4 * stride) + i % stride;
                const double a = v[base], b = v[base + stride], c = v[base + 2 * stride], d = v[base + 3 * stride];
                switch ((i / stride) % 4) {
                    case 0: next[i] = a + b + c - d; break;
                    case 1: next[i] = a + b - c + d; break;
                    case 2: next[i] = a - b + c + d; break;
                    default: next[i] = -a + b + c + d; break;
                }
            }
            v.swap(next);
        }
        for (int i = 0; i < 256; ++i)
            dst[i] = v[i] / 16.0;
    }

    struct Result {
        bool ok          = true;
        size_t code_diff = 0, code_far = 0, codes = 0;
        double scale_rel = 0, out_rel = 0;
        double gpu_ms    = 0;
    };

    Result run_matmul(MTL::Device* device, MTL::CommandQueue* queue, nnck_context* context, const Shape& s, bool hadamard, int timing) {
        Result r;
        nnck_int8_matmul_params params = {s.M, s.N, s.K, NNCK_IO_FP32, uint8_t(s.bias), uint8_t(hadamard)};
        nnck_int8_matmul_plan plan;
        if (!nnck_int8_matmul_plan_get(context, &params, &plan)) {
            printf("  plan refused\n");
            r.ok = false;
            return r;
        }
        printf("  plan: %s, block %u x %u x %u, %u SIMD groups%s\n", plan.small_m ? "small-M" : "native",
               plan.block[0], plan.block[1], plan.block[2], plan.simdgroups, plan.register_operands ? ", register operands" : "");
        std::mt19937 rng(1234 + s.M + s.N + s.K);
        std::normal_distribution<float> act(0.f, 1.f);
        std::uniform_int_distribution<int> wcode(-127, 127);
        std::uniform_real_distribution<float> wscale(0.5e-3f, 2e-3f);
        const size_t MK = size_t(s.M) * s.K, NK = size_t(s.N) * s.K, MN = size_t(s.M) * s.N;
        auto shared = MTL::ResourceStorageModeShared;
        auto* x     = device->newBuffer(MK * 4, shared);
        auto* codes = device->newBuffer(MK, shared);
        auto* xs    = device->newBuffer(size_t(s.M) * 4, shared);
        auto* w     = device->newBuffer(NK, shared);
        auto* ws    = device->newBuffer(size_t(s.N) * 4, shared);
        auto* bias  = device->newBuffer(size_t(s.N) * 4, shared);
        auto* out   = device->newBuffer(MN * 4, shared);
        auto* part  = plan.small_m ? device->newBuffer(std::max<size_t>(plan.partials_bytes, 16), MTL::ResourceStorageModePrivate) : nullptr;
        float* xf   = static_cast<float*>(x->contents());
        for (size_t i = 0; i < MK; ++i)
            xf[i] = act(rng) * (i % 97 == 0 ? 8.f : 1.f);  // a few outliers per row
        int8_t* wf = static_cast<int8_t*>(w->contents());
        for (size_t i = 0; i < NK; ++i)
            wf[i] = int8_t(wcode(rng));
        float* wsf = static_cast<float*>(ws->contents());
        float* bf  = static_cast<float*>(bias->contents());
        for (uint32_t i = 0; i < s.N; ++i) {
            wsf[i] = wscale(rng);
            bf[i]  = act(rng) * 0.1f;
        }

        auto submit = [&](bool quantize, bool matmul) {
            auto* command = queue->commandBuffer();
            auto* encoder = command->computeCommandEncoder();
            if (quantize) {
                encoder->setBuffer(x, 0, 0);
                encoder->setBuffer(codes, 0, 1);
                encoder->setBuffer(xs, 0, 2);
                encode(encoder, plan.quantize);
            }
            if (matmul) {
                if (!plan.small_m) {
                    encoder->setBuffer(codes, 0, 0);
                    encoder->setBuffer(w, 0, 1);
                    encoder->setBuffer(out, 0, 2);
                    encoder->setBuffer(xs, 0, 3);
                    encoder->setBuffer(ws, 0, 4);
                    if (s.bias)
                        encoder->setBuffer(bias, 0, 5);
                    encode(encoder, plan.matmul);
                } else {
                    encoder->setBuffer(w, 0, 0);
                    encoder->setBuffer(codes, 0, 1);
                    encoder->setBuffer(part, 0, 2);
                    encode(encoder, plan.matmul);
                    encoder->setBuffer(part, 0, 0);
                    encoder->setBuffer(out, 0, 1);
                    encoder->setBuffer(xs, 0, 2);
                    encoder->setBuffer(ws, 0, 3);
                    if (s.bias)
                        encoder->setBuffer(bias, 0, 4);
                    encode(encoder, plan.reduce);
                }
            }
            encoder->endEncoding();
            command->commit();
            command->waitUntilCompleted();
            if (command->status() != MTL::CommandBufferStatusCompleted) {
                printf("  command buffer failed\n");
                r.ok = false;
            }
            return (command->GPUEndTime() - command->GPUStartTime()) * 1000.0;
        };
        submit(true, true);

        // CPU check on sampled rows.
        const int8_t* cf = static_cast<const int8_t*>(codes->contents());
        const float* sf  = static_cast<const float*>(xs->contents());
        const float* of  = static_cast<const float*>(out->contents());
        std::vector<uint32_t> rows;
        const uint32_t samples = std::min<uint32_t>(s.M, 48);
        for (uint32_t i = 0; i < samples; ++i)
            rows.push_back(uint32_t(uint64_t(i) * (s.M - 1) / std::max<uint32_t>(samples - 1, 1)));
        std::vector<double> rotated(s.K);
        for (uint32_t row : rows) {
            const float* src = xf + size_t(row) * s.K;
            if (hadamard) {
                for (uint32_t g = 0; g < s.K; g += 256)
                    rotate256(src + g, rotated.data() + g);
            } else {
                for (uint32_t k = 0; k < s.K; ++k)
                    rotated[k] = src[k];
            }
            double amax = 0;
            for (uint32_t k = 0; k < s.K; ++k)
                amax = std::max(amax, std::fabs(rotated[k]));
            const double scale = amax / 127.0;
            r.scale_rel        = std::max(r.scale_rel, std::fabs(sf[row] - scale) / scale);
            for (uint32_t k = 0; k < s.K; ++k) {
                const int expect = int(std::max(-127.0, std::min(127.0, std::nearbyint(rotated[k] / scale))));
                const int got    = cf[size_t(row) * s.K + k];
                r.codes++;
                if (got != expect)
                    r.code_diff++;
                if (std::abs(got - expect) > 1)
                    r.code_far++;
            }
            for (uint32_t n = 0; n < s.N; ++n) {
                int64_t sum = 0;
                for (uint32_t k = 0; k < s.K; ++k)
                    sum += int32_t(cf[size_t(row) * s.K + k]) * int32_t(wf[size_t(n) * s.K + k]);
                const float product = float(sum) * sf[row] * wsf[n];
                const float expect  = s.bias ? product + bf[n] : product;
                const double got    = of[size_t(row) * s.N + n];
                // Relative to the size of the terms: the GPU may fuse the bias
                // addition (one rounding less), which matters only where the
                // product and the bias cancel.
                const double den = std::max(1e-30, double(std::fabs(product)) + (s.bias ? std::fabs(bf[n]) : 0.0));
                r.out_rel        = std::max(r.out_rel, std::fabs(got - expect) / den);
            }
        }
        if (r.code_far || r.scale_rel > 1e-5 || r.out_rel > 1e-5)
            r.ok = false;
        printf("  codes differing by 1: %zu of %zu, by more: %zu; max rel. scale error %.2e; max output error relative to the terms %.2e (rows checked %zu)\n",
               r.code_diff, r.codes, r.code_far, r.scale_rel, r.out_rel, rows.size());

        if (timing > 0) {
            for (int i = 0; i < 3; ++i)
                submit(false, true);
            std::vector<double> times;
            for (int i = 0; i < timing; ++i)
                times.push_back(submit(false, true));
            std::sort(times.begin(), times.end());
            r.gpu_ms = times[times.size() / 2];
            std::vector<double> qtimes;
            for (int i = 0; i < timing; ++i)
                qtimes.push_back(submit(true, false));
            std::sort(qtimes.begin(), qtimes.end());
            const double flop = 2.0 * s.M * s.N * s.K;
            printf("  matmul median %.3f ms (min %.3f, max %.3f) = %.2f TFLOP/s; quantize median %.3f ms\n",
                   r.gpu_ms, times.front(), times.back(), flop / r.gpu_ms / 1e9, qtimes[qtimes.size() / 2]);
        }
        for (auto* b : {x, codes, xs, w, ws, bias, out})
            b->release();
        if (part)
            part->release();
        return r;
    }

    bool attention_compiles(MTL::Device* device, nnck_context* context) {
        NAInt8AttentionDescriptor desc;
        desc.quantizePV          = true;
        desc.ioPrecision         = GEMMOperandPrecision::FP16;
        desc.matrixDimensions    = simd::uint3{4096, 4296, 128};
        desc.Hq                  = 32;
        desc.Hk                  = 32;
        desc.batchDimension      = 1;
        desc.scale               = 1.0f / std::sqrt(128.0f);
        desc.qkHadamard          = true;
        desc.lowPrecisionIntermediates = true;
        DeviceProperties properties = {nnck_context_core_count(context)};
        ShaderCache cache;
        auto* pool  = NS::AutoreleasePool::alloc()->init();
        auto* value = cache.findKernel<NAInt8AttentionKernel, NAInt8AttentionDescriptor, NAInt8AttentionKernelDescriptor>(desc, device, properties);
        const bool ok = value && value->pipeline && value->second && value->third && value->fourth;
        if (ok)
            printf("  attention forward: %zu bytes of Metal source, block %u x %u, pipelines compiled\n",
                   value->kernel->source.size(), value->kernel->blockDimensions[0], value->kernel->blockDimensions[1]);
        pool->release();
        return ok;
    }

    // A generator precondition (Hadamard needs D % 8 == 0) must be recorded,
    // not trap; the C interface refuses the same request with a message.
    bool errors_are_recorded(MTL::Device* device, nnck_context* context) {
        NAInt8AttentionDescriptor desc;
        desc.matrixDimensions = simd::uint3{64, 64, 12};
        desc.Hq = desc.Hk = 1;
        desc.scale        = 0.25f;
        desc.qkHadamard   = true;
        DeviceProperties properties = {nnck_context_core_count(context)};
        ShaderCache cache;
        nnck_error_clear();
        auto* pool = NS::AutoreleasePool::alloc()->init();
        cache.findKernel<NAInt8AttentionKernel, NAInt8AttentionDescriptor, NAInt8AttentionKernelDescriptor>(desc, device, properties);
        pool->release();
        const bool recorded = nnck_error_failed();
        printf("  generator precondition recorded: %s (%s)\n", recorded ? "yes" : "no", nnck_error_message());
        nnck_error_clear();
        nnck_attention_params p = {64, 64, 12, 1, 1, 1, 0.25f, NNCK_IO_FP16, 0, 1, 1, 0};
        const bool refused      = nnck_attention_scratch_bytes(context, &p) == 0;
        printf("  C interface refuses D=12 with Hadamard: %s\n", refused ? "yes" : "no");
        return recorded && refused;
    }

}  // namespace

int main(int argc, char** argv) {
    int timing  = 0;
    bool small  = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--time") && i + 1 < argc)
            timing = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--shapes") && i + 1 < argc)
            small = !std::strcmp(argv[++i], "small");
    }
    auto* pool   = NS::AutoreleasePool::alloc()->init();
    auto* device = MTL::CreateSystemDefaultDevice();
    if (!device) {
        printf("no Metal device\n");
        return 2;
    }
    nnck_context* context = nnck_context_create(device);
    if (!context) {
        printf("SKIP: %s has no Neural Accelerators\n", device->name()->utf8String());
        return 0;
    }
    printf("device %s, %u GPU cores\n", device->name()->utf8String(), nnck_context_core_count(context));
    auto* queue = device->newCommandQueue();
    // Qwen Image 2.1 at 1024x1024: 4096 image tokens; projections 4096 x 4096,
    // MLP up 12288 x 4096, MLP down 4096 x 12288. Plus a ragged shape and M = 1.
    std::vector<Shape> shapes = {{4096, 4096, 4096, true}, {4096, 12288, 4096, true}, {4096, 4096, 12288, true},
                                 {333, 3072, 768, false}, {1, 24576, 4096, true}};
    if (small)
        shapes = {{333, 3072, 768, false}, {1, 24576, 4096, true}};
    int failures = 0;
    for (const auto& s : shapes) {
        for (int h = 0; h < 2; ++h) {
            printf("int8 matmul M=%u N=%u K=%u bias=%d hadamard256=%d\n", s.M, s.N, s.K, int(s.bias), h);
            const Result r = run_matmul(device, queue, context, s, h != 0, timing);
            if (!r.ok)
                ++failures;
        }
    }
    printf("int8 attention R=4096 C=4296 D=128 heads=32\n");
    if (!attention_compiles(device, context))
        ++failures;
    printf("error path\n");
    if (!errors_are_recorded(device, context))
        ++failures;
    queue->release();
    nnck_context_destroy(context);
    device->release();
    pool->release();
    printf("%s: %d failure(s)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
