// Numeric check of sd.conv2d (ggml_ext_conv_2d's custom op) on the GPU backend
// against ggml_conv_2d (im2col + matmul) on the CPU, without a model: random
// F32 input, F16 weights, optional bias and scale, several shapes. Prints the
// largest absolute difference relative to the largest reference value and
// "CHECK PASS" or "CHECK FAIL" (FP16 convolution: tolerance 2e-3 relative).
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "core/ggml_extend.h"
#include "core/ggml_extensions.h"
#include "core/ggml_runner.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

    struct Case {
        const char* name;
        int64_t w, h, ic, oc, k;
        int s, p;
        float scale;
        bool bias;
    };

    const std::vector<Case> cases = {
        {"3x3 pad 1, bias, scale 1/128", 23, 17, 8, 5, 3, 1, 1, 1.f / 128.f, true},
        {"3x3 pad 0, no bias", 20, 16, 12, 7, 3, 1, 0, 1.f, false},
        {"1x1, bias", 9, 31, 16, 24, 1, 1, 0, 1.f, true},
        {"3x3 stride 2 pad 1", 32, 24, 6, 10, 3, 2, 1, 1.f, true},
        {"vae-like 64x64x64 -> 128", 64, 64, 64, 128, 3, 1, 1, 1.f / 128.f, true},
    };

    // `conv2d-check time <reps>`: VAE-sized shapes, no CPU reference.
    const std::vector<Case> time_cases = {
        {"vae 64x64x128 -> 128", 64, 64, 128, 128, 3, 1, 1, 1.f, true},
        {"vae 128x128x128 -> 128", 128, 128, 128, 128, 3, 1, 1, 1.f, true},
        {"vae 128x128x256 -> 256", 128, 128, 256, 256, 3, 1, 1, 1.f, true},
        {"vae 256x256x128 -> 128", 256, 256, 128, 128, 3, 1, 1, 1.f, true},
        {"vae 1x1 128x128x256 -> 256", 128, 128, 256, 256, 1, 1, 0, 1.f, true},
    };
    struct Timing {
        int reps = 0;
        double median = 0, min = 0;
    };

    struct Run {
        std::vector<float> out;
        bool ok = false;
    };

    Run compute(ggml_backend_t backend, const Case& c, const std::vector<float>& x, const std::vector<ggml_fp16_t>& w,
                const std::vector<float>& b, bool custom, Timing* timing = nullptr) {
        Run r;
        ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true});
        ggml_tensor* tx   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.w, c.h, c.ic, 1);
        ggml_tensor* tw   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, c.k, c.k, c.ic, c.oc);
        ggml_tensor* tb   = c.bias ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.oc) : nullptr;
        auto data         = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
        ggml_backend_tensor_set(tw, w.data(), 0, ggml_nbytes(tw));
        if (tb)
            ggml_backend_tensor_set(tb, b.data(), 0, ggml_nbytes(tb));
        ggml_tensor* out = nullptr;
        if (custom) {
            SDConv2DAttributes a  = {c.s, c.s, c.p, c.p, 1, 1, c.scale, c.bias ? 1 : 0};
            ggml_tensor* inputs[] = {tx, tw, tb};
            out                   = ggml_ext_op_create(ctx, sd_ggml_conv2d_op(), inputs, c.bias ? 3 : 2, &a);
            if (!out || !ggml_backend_supports_op(backend, out)) {
                fprintf(stderr, "%s: backend does not support sd.conv2d\n", c.name);
                ggml_backend_buffer_free(data);
                ggml_free(ctx);
                return r;
            }
        } else {
            ggml_tensor* xs = c.scale != 1.f ? ggml_scale(ctx, tx, c.scale) : tx;
            out             = ggml_conv_2d(ctx, tw, xs, c.s, c.s, c.p, c.p, 1, 1);
            if (c.scale != 1.f)
                out = ggml_scale(ctx, out, 1.f / c.scale);
            if (tb)
                out = ggml_add(ctx, out, ggml_reshape_4d(ctx, tb, 1, 1, c.oc, 1));
        }
        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (ggml_gallocr_alloc_graph(alloc, graph) && ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
            r.out.resize(ggml_nelements(out));
            ggml_backend_tensor_get(out, r.out.data(), 0, ggml_nbytes(out));
            r.ok = true;
            if (timing && timing->reps > 0) {
                std::vector<double> t;
                for (int i = 0; i < timing->reps && r.ok; ++i) {
                    const auto t0 = std::chrono::steady_clock::now();
                    r.ok          = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
                    ggml_backend_synchronize(backend);
                    t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                }
                std::sort(t.begin(), t.end());
                if (!t.empty()) {
                    timing->median = t[t.size() / 2];
                    timing->min    = t.front();
                }
            }
        }
        ggml_gallocr_free(alloc);
        ggml_backend_buffer_free(data);
        ggml_free(ctx);
        return r;
    }

}  // namespace

int main(int argc, char** argv) {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev)
        return 1;
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    sd_ggml_register_extensions(gpu);
    if (argc >= 2 && std::strcmp(argv[1], "time") == 0) {
        // ours: the sd.conv2d op; with SD_METAL_CONV2D=0 it is unsupported, so the same shape runs as ggml's im2col + matmul
        const char* sw   = std::getenv("SD_METAL_CONV2D");
        const bool ours  = !(sw && std::strcmp(sw, "0") == 0);
        const int reps   = argc >= 3 ? std::atoi(argv[2]) : 50;
        printf("kernel: %s\n", ours ? "sd.conv2d Metal kernel" : "ggml conv_2d im2col + matmul (SD_METAL_CONV2D=0)");
        int failures = 0;
        for (const auto& c : time_cases) {
            std::mt19937 rng(11);
            std::normal_distribution<float> normal(0.f, 1.f);
            std::vector<float> x(size_t(c.w * c.h * c.ic)), b(size_t(c.oc));
            std::vector<ggml_fp16_t> w(size_t(c.k * c.k * c.ic * c.oc));
            for (auto& v : x)
                v = normal(rng);
            for (auto& v : w)
                v = ggml_fp32_to_fp16(normal(rng) * 0.1f);
            for (auto& v : b)
                v = normal(rng);
            Timing t;
            t.reps = reps;
            Run g  = compute(gpu, c, x, w, b, ours, &t);
            if (!g.ok) {
                printf("TIME %-30s graph failed\n", c.name);
                ++failures;
                continue;
            }
            printf("TIME %-30s median %.1f us (min %.1f) over %d reps\n", c.name, t.median, t.min, reps);
        }
        printf("%s\n", failures ? "FAILED" : "DONE");
        fflush(stdout);
        std::_Exit(failures ? 1 : 0);
    }
    ggml_backend_t cpu = ggml_backend_cpu_init();
    bool pass          = true;
    for (const auto& c : cases) {
        std::mt19937 rng(11);
        std::normal_distribution<float> normal(0.f, 1.f);
        std::vector<float> x(size_t(c.w * c.h * c.ic)), b(size_t(c.oc));
        std::vector<ggml_fp16_t> w(size_t(c.k * c.k * c.ic * c.oc));
        for (auto& v : x)
            v = normal(rng) * 40.f;
        for (auto& v : w)
            v = ggml_fp32_to_fp16(normal(rng) * 0.1f);
        for (auto& v : b)
            v = normal(rng);
        Run g = compute(gpu, c, x, w, b, true);
        Run r = compute(cpu, c, x, w, b, false);
        if (!g.ok || !r.ok || g.out.size() != r.out.size()) {
            printf("%-30s FAILED to run (gpu %d cpu %d, sizes %zu %zu)\n", c.name, g.ok, r.ok, g.out.size(), r.out.size());
            pass = false;
            continue;
        }
        double max_abs = 0, max_ref = 0;
        size_t nonfinite = 0;
        for (size_t i = 0; i < g.out.size(); ++i) {
            max_abs = std::max(max_abs, std::fabs(double(g.out[i]) - double(r.out[i])));
            max_ref = std::max(max_ref, std::fabs(double(r.out[i])));
            nonfinite += !std::isfinite(g.out[i]);
        }
        const bool ok = nonfinite == 0 && max_abs <= 2e-3 * max_ref;
        printf("%-30s values %zu  max |gpu-cpu| %.4g  max |cpu| %.4g  rel %.2e  non-finite %zu  %s\n", c.name, g.out.size(), max_abs,
               max_ref, max_abs / std::max(1e-30, max_ref), nonfinite, ok ? "ok" : "BAD");
        pass = pass && ok;
    }
    printf("CHECK %s\n", pass ? "PASS" : "FAIL");
    fflush(stdout);
    std::_Exit(pass ? 0 : 1);
}
