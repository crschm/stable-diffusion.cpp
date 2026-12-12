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
// 4. FP16 Metal FlashAttention (any Apple7+ GPU, also without Neural
//    Accelerators): small shapes with grouped heads, a batch, an additive mask
//    with fully masked blocks, FP16 and FP32 intermediates, against a double
//    precision CPU reference.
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

    uint16_t to_half(float f) {
        __fp16 h = (__fp16)f;
        uint16_t r;
        std::memcpy(&r, &h, 2);
        return r;
    }

    float from_half(uint16_t x) {
        __fp16 h;
        std::memcpy(&h, &x, 2);
        return (float)h;
    }

    struct MfaCase {
        const char* name;
        nnck_mfa_attention_params p;
    };

    // Runs one MFA attention case and returns the largest error relative to the
    // largest reference value. Layouts as nnc_kernels.h: Q [batch][R][Hq][D],
    // K and V [batch][C][Hk][D] FP16, O [batch][R][Hq][D] FP32, mask
    // [mask_batches][R][C] FP16 (additive; -inf removes a key).
    double run_mfa(MTL::Device* device, MTL::CommandQueue* queue, nnck_mfa_context* context, const nnck_mfa_attention_params& p) {
        const size_t qn = size_t(p.batch) * p.R * p.Hq * p.D, kn = size_t(p.batch) * p.C * p.Hk * p.D;
        const size_t mn = p.masked ? size_t(p.mask_batches) * p.R * p.C : 1;
        std::mt19937 rng(1234);
        std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
        std::vector<uint16_t> q(qn), k(kn), v(kn), m(mn, 0);
        for (auto& x : q) x = to_half(uni(rng));
        for (auto& x : k) x = to_half(uni(rng));
        for (auto& x : v) x = to_half(uni(rng));
        if (p.masked)
            for (uint32_t b = 0; b < p.mask_batches; ++b)
                for (uint32_t r = 0; r < p.R; ++r)
                    for (uint32_t c = 0; c < p.C; ++c) {
                        // Keys from 160 on removed for the first 64 rows of batch 0
                        // (whole blocks skipped), every seventh key removed in
                        // batch 1, a small additive bias elsewhere. Key 0 stays.
                        float value = 0.25f * uni(rng);
                        if ((b == 0 && r < 64 && c >= 160) || (b == 1 && c % 7 == 3))
                            value = -INFINITY;
                        m[(size_t(b) * p.R + r) * p.C + c] = to_half(value);
                    }
        const size_t scratch_bytes = nnck_mfa_attention_prepare(context, &p);
        if (!scratch_bytes) {
            printf("  refused: %s\n", nnck_mfa_context_last_error(context));
            return INFINITY;
        }
        auto* bq = device->newBuffer(q.data(), q.size() * 2, MTL::ResourceStorageModeShared);
        auto* bk = device->newBuffer(k.data(), k.size() * 2, MTL::ResourceStorageModeShared);
        auto* bv = device->newBuffer(v.data(), v.size() * 2, MTL::ResourceStorageModeShared);
        auto* bm = device->newBuffer(m.data(), m.size() * 2, MTL::ResourceStorageModeShared);
        auto* bo = device->newBuffer(qn * 4, MTL::ResourceStorageModeShared);
        auto* bs = device->newBuffer(scratch_bytes, MTL::ResourceStorageModePrivate);
        nnck_buffer Q = {bq, 0}, K = {bk, 0}, V = {bv, 0}, O = {bo, 0}, M = {bm, 0}, S = {bs, 0};
        auto* command = queue->commandBuffer();
        const int ok  = nnck_mfa_attention_encode(context, &p, command, &Q, &K, &V, &O, &M, &S, scratch_bytes);
        command->commit();
        command->waitUntilCompleted();
        double worst = INFINITY;
        if (ok && command->status() == MTL::CommandBufferStatusCompleted) {
            const float* o = static_cast<const float*>(bo->contents());
            const uint32_t ratio = p.Hq / p.Hk;
            double maxerr = 0, maxref = 0;
            std::vector<double> w(p.C);
            for (uint32_t b = 0; b < p.batch; ++b)
                for (uint32_t r = 0; r < p.R; ++r)
                    for (uint32_t h = 0; h < p.Hq; ++h) {
                        const uint32_t hk = h / ratio;
                        const uint16_t* qr = &q[((size_t(b) * p.R + r) * p.Hq + h) * p.D];
                        double top = -INFINITY, sum = 0;
                        for (uint32_t c = 0; c < p.C; ++c) {
                            const uint16_t* kr = &k[((size_t(b) * p.C + c) * p.Hk + hk) * p.D];
                            double dot = 0;
                            for (uint32_t e = 0; e < p.D; ++e)
                                dot += double(from_half(qr[e])) * from_half(kr[e]);
                            dot *= p.scale;
                            if (p.masked)
                                dot += from_half(m[((size_t(p.mask_batches > 1 ? b : 0) * p.R + r) * p.C + c)]);
                            w[c] = dot;
                            top  = std::max(top, dot);
                        }
                        for (uint32_t c = 0; c < p.C; ++c) {
                            w[c] = std::isinf(w[c]) ? 0 : std::exp(w[c] - top);
                            sum += w[c];
                        }
                        for (uint32_t e = 0; e < p.D; ++e) {
                            double ref = 0;
                            for (uint32_t c = 0; c < p.C; ++c)
                                ref += w[c] * from_half(v[((size_t(b) * p.C + c) * p.Hk + hk) * p.D + e]);
                            ref /= sum;
                            double got = o[((size_t(b) * p.R + r) * p.Hq + h) * p.D + e];
                            if (!std::isfinite(got))
                                got = 1e30;
                            maxerr = std::max(maxerr, std::fabs(got - ref));
                            maxref = std::max(maxref, std::fabs(ref));
                        }
                    }
            worst = maxerr / std::max(maxref, 1e-12);
        } else {
            printf("  encode or command failed: %s\n", ok ? "command buffer error" : nnck_mfa_context_last_error(context));
        }
        bq->release(); bk->release(); bv->release(); bm->release(); bo->release(); bs->release();
        return worst;
    }

    int mfa_attention_checks(MTL::Device* device) {
        nnck_mfa_context* context = nnck_mfa_context_create(device);
        if (!context) {
            printf("SKIP mfa attention: %s is below Apple7\n", device->name()->utf8String());
            return 0;
        }
        auto* queue = device->newCommandQueue();
        // R, C, D, Hq, Hk, batch, scale, masked, fp32 intermediates, mask batches
        const MfaCase cases[] = {
            {"cross R=200 C=77 D=64 H=4", {200, 77, 64, 4, 4, 1, 0.125f, 0, 0, 1}},
            {"self R=333 C=333 D=128 Hq=4 Hk=2", {333, 333, 128, 4, 2, 1, 0.08838835f, 0, 0, 1}},
            {"masked R=130 C=300 D=64 H=2 batch=2 one mask", {130, 300, 64, 2, 2, 2, 0.125f, 1, 0, 1}},
            {"masked R=130 C=300 D=64 H=2 batch=2 mask per batch", {130, 300, 64, 2, 2, 2, 0.125f, 1, 0, 2}},
            {"masked FP32 intermediates R=130 C=300 D=80 H=2 batch=2", {130, 300, 80, 2, 2, 2, 0.1118034f, 1, 1, 2}},
            {"FP32 intermediates R=200 C=77 D=64 H=4", {200, 77, 64, 4, 4, 1, 0.125f, 0, 1, 1}},
        };
        int failures = 0;
        for (const auto& c : cases) {
            // FP16 S and P: about 6e-4 measured on the bench shapes; FP32: about 2e-6.
            const double limit = c.p.fp32_intermediates ? 1e-4 : 4e-3;
            const double err   = run_mfa(device, queue, context, c.p);
            const bool ok      = err <= limit;
            printf("mfa attention %s: relative error %.2e (limit %.0e) %s\n", c.name, err, limit, ok ? "ok" : "FAIL");
            if (!ok)
                ++failures;
        }
        nnck_mfa_attention_params bad = {64, 64, 512, 1, 1, 1, 0.1f, 0, 0, 1};
        const bool refused = nnck_mfa_attention_prepare(context, &bad) == 0;
        printf("mfa attention refuses D=512: %s (%s)\n", refused ? "yes" : "no", nnck_mfa_context_last_error(context));
        if (!refused)
            ++failures;
        queue->release();
        nnck_mfa_context_destroy(context);
        return failures;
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
    const int mfa_failures = mfa_attention_checks(device);
    nnck_context* context  = nnck_context_create(device);
    if (!context) {
        printf("SKIP int8 kernels: %s has no Neural Accelerators\n", device->name()->utf8String());
        printf("%s: %d failure(s)\n", mfa_failures ? "FAIL" : "PASS", mfa_failures);
        return mfa_failures ? 1 : 0;
    }
    printf("device %s, %u GPU cores\n", device->name()->utf8String(), nnck_context_core_count(context));
    auto* queue = device->newCommandQueue();
    // Qwen Image 2.1 at 1024x1024: 4096 image tokens; projections 4096 x 4096,
    // MLP up 12288 x 4096, MLP down 4096 x 12288. Plus a ragged shape and M = 1.
    std::vector<Shape> shapes = {{4096, 4096, 4096, true}, {4096, 12288, 4096, true}, {4096, 4096, 12288, true},
                                 {333, 3072, 768, false}, {1, 24576, 4096, true}};
    if (small)
        shapes = {{333, 3072, 768, false}, {1, 24576, 4096, true}};
    int failures = mfa_failures;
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
