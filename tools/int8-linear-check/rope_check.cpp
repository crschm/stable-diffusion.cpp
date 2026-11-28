// Numeric check and timing of sd.rope_apply (ggml_ext_rope_apply's custom op)
// on the GPU backend against the CPU kernel (src/core/cpu/rope.cpp), without
// a model. Cases cover the Qwen Image 2.1 shape at 1024x1024 (head dim 128,
// 32 heads, 4296 tokens with the text prefix), the half-split pair order, a
// strided input view and a partial rotation (rot_half below d/2).
//
// check: every case on GPU and CPU, prints the largest absolute difference,
//   the number of differing values and "CHECK PASS" or "CHECK FAIL".
// time <reps>: median GPU wall time of the Qwen case node alone.
// fallback: the generic ggml decomposition ggml_ext_rope_apply builds when no
//   backend kernel takes the op (as on Metal before this kernel), run on the
//   GPU, against the CPU kernel; shows whether switching changes the numbers.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "core/ggml_extend.h"
#include "core/ggml_extensions.h"
#include "core/ggml_runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

    struct Case {
        const char* name;
        int64_t d, heads, tokens, rot_half;
        bool interleaved, strided;
    };

    const std::vector<Case> cases = {
        {"qwen 2.1 interleaved", 128, 32, 4296, 64, true, false},
        {"qwen 2.1 half-split", 128, 32, 4296, 64, false, false},
        {"strided view, interleaved", 128, 32, 4296, 64, true, true},
        {"partial rotation, interleaved", 128, 8, 1000, 32, true, false},
        {"partial rotation, half-split", 128, 8, 1000, 32, false, true},
    };

    double now_us() {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    struct Inputs {
        std::vector<float> x;   // the storage of x: [tokens][heads][d], or [heads][tokens][d] for the strided view
        std::vector<float> pe;  // [tokens][rot_half][2][2]
    };

    Inputs make_inputs(const Case& c, uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.f, 1.f);
        std::uniform_real_distribution<float> angle(-3.14159265f, 3.14159265f);
        Inputs in;
        in.x.resize(size_t(c.d) * c.heads * c.tokens);
        for (auto& v : in.x)
            v = normal(rng) * 2.f;
        in.pe.resize(size_t(c.tokens) * c.rot_half * 4);
        for (int64_t t = 0; t < c.tokens; ++t)
            for (int64_t j = 0; j < c.rot_half; ++j) {
                const float a = angle(rng), cs = std::cos(a), sn = std::sin(a);
                float* m      = &in.pe[(size_t(t) * c.rot_half + j) * 4];
                m[0] = cs, m[1] = -sn, m[2] = sn, m[3] = cs;  // ne0 fastest: (0,0) cos, (1,0) -sin, (0,1) sin, (1,1) cos
            }
        return in;
    }

    struct Graph {
        ggml_context* ctx          = nullptr;
        ggml_cgraph* graph         = nullptr;
        ggml_tensor* out           = nullptr;
        ggml_backend_buffer_t data = nullptr;
        ggml_gallocr_t allocator   = nullptr;
        bool ok                    = false;

        Graph(ggml_backend_t backend, const Case& c, const Inputs& in, bool fallback = false) {
            ctx = ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true});
            // strided: storage [d, tokens, heads], viewed as [d, heads, tokens] (nb1 and nb2 swapped)
            ggml_tensor* xs = c.strided ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.d, c.tokens, c.heads)
                                        : ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.d, c.heads, c.tokens, 1);
            ggml_tensor* pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, c.rot_half, c.tokens);
            data            = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ggml_backend_tensor_set(xs, in.x.data(), 0, ggml_nbytes(xs));
            ggml_backend_tensor_set(pe, in.pe.data(), 0, ggml_nbytes(pe));
            ggml_tensor* x = c.strided ? ggml_permute(ctx, xs, 0, 2, 1, 3) : xs;
            ggml_tensor* inputs[] = {x, pe};
            int32_t interleaved   = c.interleaved ? 1 : 0;
            if (fallback) {
                GGMLRunnerContext runner;  // no backend: ggml_ext_rope_apply skips the custom op
                runner.ggml_ctx = ctx;
                out             = ggml_ext_rope_apply(&runner, x, pe, c.interleaved);
            } else {
                out = ggml_ext_op_create(ctx, sd_ggml_rope_op(), inputs, 2, &interleaved);
            }
            graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, out);
            allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            ok        = out && ggml_backend_supports_op(backend, out);
            if (!ok)
                fprintf(stderr, "%s: backend %s does not support the node\n", c.name, ggml_backend_name(backend));
        }
        ~Graph() {
            ggml_gallocr_free(allocator);
            ggml_backend_buffer_free(data);
            ggml_free(ctx);
        }
        bool run(ggml_backend_t backend) {
            if (!ok || !ggml_gallocr_alloc_graph(allocator, graph))
                return false;
            return ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
        }
    };

    ggml_backend_t gpu_backend() {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev)
            return nullptr;
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        sd_ggml_register_extensions(backend);
        return backend;
    }

    bool compute(ggml_backend_t backend, const Case& c, const Inputs& in, std::vector<float>& out, bool fallback = false) {
        Graph g(backend, c, in, fallback);
        if (!g.run(backend))
            return false;
        out.resize(ggml_nelements(g.out));
        ggml_backend_tensor_get(g.out, out.data(), 0, ggml_nbytes(g.out));
        return true;
    }

    int check(bool fallback) {
        ggml_backend_t gpu = gpu_backend();
        ggml_backend_t cpu = ggml_backend_cpu_init();
        if (!gpu || !cpu) {
            fprintf(stderr, "no backend\n");
            return 1;
        }
        sd_ggml_register_extensions(cpu);
        printf("gpu: %s, %s against the CPU kernel\n", ggml_backend_name(gpu), fallback ? "generic decomposition" : "rope kernel");
        bool pass = true;
        for (const auto& c : cases) {
            const Inputs in = make_inputs(c, 7);
            std::vector<float> a, b;
            if (!compute(gpu, c, in, a, fallback) || !compute(cpu, c, in, b) || a.size() != b.size()) {
                printf("%-32s FAILED to run\n", c.name);
                pass = false;
                continue;
            }
            double max_abs = 0, max_ref = 0;
            size_t differing = 0, non_finite = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                const double diff = std::fabs(double(a[i]) - double(b[i]));
                non_finite += !std::isfinite(a[i]) || !std::isfinite(b[i]);
                if (diff > max_abs)
                    max_abs = diff;
                max_ref           = std::max(max_ref, std::fabs(double(b[i])));
                differing += a[i] != b[i];
            }
            printf("%-32s values %zu  max |gpu-cpu| %.3g  differing %zu  non-finite %zu  max |cpu| %.3g\n", c.name, a.size(), max_abs,
                   differing, non_finite, max_ref);
            // NaN compares false everywhere: a non-finite value fails the case on its own.
            pass = pass && non_finite == 0 && max_abs <= 1e-5 * std::max(1.0, max_ref);
        }
        printf("CHECK %s\n", pass ? "PASS" : "FAIL");
        ggml_backend_free(cpu);
        ggml_backend_free(gpu);
        return pass ? 0 : 1;
    }

    int time_case(int reps) {
        ggml_backend_t gpu = gpu_backend();
        if (!gpu)
            return 1;
        const Case& c   = cases[0];
        const Inputs in = make_inputs(c, 7);
        Graph g(gpu, c, in);
        if (!g.run(gpu))
            return 1;
        ggml_backend_synchronize(gpu);
        std::vector<double> times;
        for (int i = 0; i < reps; ++i) {
            const double t0 = now_us();
            if (ggml_backend_graph_compute(gpu, g.graph) != GGML_STATUS_SUCCESS)
                return 1;
            ggml_backend_synchronize(gpu);
            times.push_back(now_us() - t0);
        }
        std::sort(times.begin(), times.end());
        const double median = times[times.size() / 2];
        const double bytes  = 2.0 * ggml_nbytes(g.out);
        printf("TIME %s: median %.3f ms over %d reps, %.1f GB/s (read+write of x), per step x64: %.3f s\n", c.name,
               median / 1000, reps, bytes / (median * 1e-6) / 1e9, median * 64 / 1e6);
        ggml_backend_free(gpu);
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "check";
    if (mode == "check")
        return check(false);
    if (mode == "fallback")
        return check(true);
    if (mode == "time")
        return time_case(argc > 2 ? std::atoi(argv[2]) : 50);
    fprintf(stderr, "usage: rope-check check | fallback | time <reps>\n");
    return 2;
}
