// Numeric check of the Metal fusions in src/core/metal/fuse.mm without a
// model: each case builds the unfused op chain on random inputs, runs it
// through the scheduler on the GPU backend (where extension fusion applies)
// and writes the output bytes to <prefix>.<case>.bin. Run it once normally
// and once with SD_METAL_FUSE=0 (or SD_METAL_FUSE_OFF=<names>), then compare
// the two files: `fuse-check compare <a-prefix> <b-prefix>` prints the largest
// absolute difference (F32 cases) or the differing INT8 values and the largest
// row-scale difference (quantized cases).
//
// `fuse-check time <reps>` prints the median wall time of each case's graph
// (inputs resident, after one warm-up), to run with and without the fusions.
//
// fuse-check run <prefix> | compare <a-prefix> <b-prefix> | time <reps>
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "core/ggml_extend.h"
#include "core/ggml_extensions.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace {

    struct Case {
        const char* name;
        bool quantized;  // output is a packed INT8 convrot tensor: k, rows
        int64_t k, rows;
        std::function<ggml_tensor*(ggml_context*, ggml_backend_t, std::vector<std::pair<ggml_tensor*, std::vector<float>>>&)> build;
    };

    std::vector<float> random_values(size_t n, uint32_t seed, float scale, float offset = 0.f) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.f, 1.f);
        std::vector<float> v(n);
        for (auto& x : v)
            x = normal(rng) * scale + offset;
        return v;
    }

    ggml_tensor* input(ggml_context* ctx, std::vector<std::pair<ggml_tensor*, std::vector<float>>>& inputs, std::vector<float> values,
                       int64_t ne0, int64_t ne1 = 1, int64_t ne2 = 1, int64_t ne3 = 1) {
        ggml_tensor* t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne0, ne1, ne2, ne3);
        inputs.push_back({t, std::move(values)});
        return t;
    }

    ggml_tensor* convrot(ggml_context* ctx, ggml_tensor* x) {
        int32_t group = 256;
        return ggml_ext_op_create(ctx, sd_ggml_convrot_op(), &x, 1, &group);
    }

    const std::vector<Case> cases = {
        {"rms_mul_rope", false, 0, 0,
         [](ggml_context* ctx, ggml_backend_t, auto& in) {
             const int64_t d = 128, heads = 32, tokens = 4096;
             auto x  = input(ctx, in, random_values(d * heads * tokens, 1, 3.f), d, heads, tokens, 1);
             auto w  = input(ctx, in, random_values(d, 2, 0.3f, 1.f), d);
             std::vector<float> pe(size_t(tokens) * 64 * 4);
             std::mt19937 rng(3);
             std::uniform_real_distribution<float> angle(-3.14159265f, 3.14159265f);
             for (size_t i = 0; i < pe.size(); i += 4) {
                 const float a = angle(rng);
                 pe[i] = std::cos(a), pe[i + 1] = -std::sin(a), pe[i + 2] = std::sin(a), pe[i + 3] = std::cos(a);
             }
             auto p                = input(ctx, in, pe, 2, 2, 64, tokens);
             auto y                = ggml_mul(ctx, ggml_rms_norm(ctx, x, 1e-6f), w);
             ggml_tensor* srcs[]   = {y, p};
             int32_t interleaved   = 1;
             return ggml_ext_op_create(ctx, sd_ggml_rope_op(), srcs, 2, &interleaved);
         }},
        {"norm_mul_quantize", true, 4096, 4096,
         [](ggml_context* ctx, ggml_backend_t, auto& in) {
             auto x = input(ctx, in, random_values(size_t(4096) * 4096, 4, 5.f, 0.5f), 4096, 4096);
             auto f = input(ctx, in, random_values(4096, 5, 0.5f, 1.f), 4096);
             return convrot(ctx, ggml_mul(ctx, ggml_norm(ctx, x, 1e-6f), f));
         }},
        {"swiglu_quantize", true, 12288, 1024,
         [](ggml_context* ctx, ggml_backend_t, auto& in) {
             auto gu = input(ctx, in, random_values(size_t(24576) * 1024, 6, 2.f), 24576, 1024);
             return convrot(ctx, ggml_swiglu(ctx, gu));
         }},
        {"swiglu_f16_quantize", true, 12288, 1024,
         [](ggml_context* ctx, ggml_backend_t, auto& in) {
             // The F16 gate/up output of an nnc linear (SD_I8_OUTPUT_F16): SWIGLU in F16, quantized from F16.
             auto gu = ggml_cast(ctx, input(ctx, in, random_values(size_t(24576) * 1024, 6, 2.f), 24576, 1024), GGML_TYPE_F16);
             return convrot(ctx, ggml_swiglu(ctx, gu));
         }},
        {"gated_residual", false, 0, 0,
         [](ggml_context* ctx, ggml_backend_t, auto& in) {
             auto h = input(ctx, in, random_values(size_t(4096) * 4096, 7, 2.f), 4096, 4096);
             auto g = input(ctx, in, random_values(4096, 8, 0.5f), 4096);
             auto r = input(ctx, in, random_values(size_t(4096) * 4096, 9, 4.f), 4096, 4096);
             return ggml_add(ctx, r, ggml_mul(ctx, h, g));
         }},
        {"concat_permute_cast", false, 0, 0,
         [](ggml_context* ctx, ggml_backend_t, auto& in) {
             auto a = input(ctx, in, random_values(size_t(128) * 200 * 32, 10, 2.f), 128, 200, 32);
             auto b = input(ctx, in, random_values(size_t(128) * 4096 * 32, 11, 2.f), 128, 4096, 32);
             auto c = ggml_concat(ctx, a, b, 1);
             auto h = ggml_cast(ctx, ggml_permute(ctx, c, 0, 2, 1, 3), GGML_TYPE_F16);
             return ggml_cast(ctx, h, GGML_TYPE_F32);  // compared as F32; the F16 rounding is the fused kernel's
         }},
    };

    int run(const std::string& prefix, int reps = 0) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) {
            fprintf(stderr, "no GPU device\n");
            return 1;
        }
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        ggml_backend_t cpu = ggml_backend_cpu_init();
        sd_ggml_register_extensions(gpu);
        sd_ggml_register_extensions(cpu);
        for (const auto& c : cases) {
            ggml_context* ctx = ggml_init({ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true});
            std::vector<std::pair<ggml_tensor*, std::vector<float>>> inputs;
            ggml_tensor* out = c.build(ctx, gpu, inputs);
            ggml_backend_buffer_t data = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            for (auto& [t, v] : inputs)
                ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
            ggml_set_output(out);
            ggml_cgraph* graph       = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, out);
            ggml_backend_t backends[] = {gpu, cpu};
            ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
            bool ok                    = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
            ggml_backend_sched_synchronize(sched);
            if (reps > 0) {
                std::vector<double> times;
                for (int r = 0; r < reps && ok; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    ok            = ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS;
                    ggml_backend_sched_synchronize(sched);
                    times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
                std::sort(times.begin(), times.end());
                printf("TIME %-22s median %.3f ms min %.3f ms over %d reps\n", c.name, times.empty() ? 0.0 : times[times.size() / 2],
                       times.empty() ? 0.0 : times.front(), reps);
                ggml_backend_sched_free(sched);
                ggml_backend_buffer_free(data);
                ggml_free(ctx);
                continue;
            }
            std::vector<uint8_t> bytes(ggml_nbytes(out));
            if (ok)
                ggml_backend_tensor_get(out, bytes.data(), 0, bytes.size());
            const std::string path = prefix + "." + c.name + ".bin";
            FILE* f                = fopen(path.c_str(), "wb");
            if (f) {
                fwrite(bytes.data(), 1, bytes.size(), f);
                fclose(f);
            }
            printf("%-22s %s, %zu bytes -> %s\n", c.name, ok ? "ran" : "FAILED", bytes.size(), path.c_str());
            ggml_backend_sched_free(sched);
            ggml_backend_buffer_free(data);
            ggml_free(ctx);
        }
        ggml_backend_free(cpu);
        ggml_backend_free(gpu);
        return 0;
    }

    std::vector<uint8_t> read_file(const std::string& path) {
        std::vector<uint8_t> bytes;
        FILE* f = fopen(path.c_str(), "rb");
        if (!f)
            return bytes;
        fseek(f, 0, SEEK_END);
        bytes.resize(size_t(ftell(f)));
        fseek(f, 0, SEEK_SET);
        if (fread(bytes.data(), 1, bytes.size(), f) != bytes.size())
            bytes.clear();
        fclose(f);
        return bytes;
    }

    int compare(const std::string& a_prefix, const std::string& b_prefix) {
        bool identical = true;
        for (const auto& c : cases) {
            const auto a = read_file(a_prefix + "." + c.name + ".bin");
            const auto b = read_file(b_prefix + "." + c.name + ".bin");
            if (a.empty() || a.size() != b.size()) {
                printf("%-22s missing or size differs\n", c.name);
                identical = false;
                continue;
            }
            if (c.quantized) {
                const size_t values = size_t(c.k) * c.rows, scale_at = size_t(c.k) * ((c.rows + 3) / 4 * 4);
                size_t differing = 0, off_by_more = 0;
                for (size_t i = 0; i < values; ++i) {
                    const int d = std::abs(int(int8_t(a[i])) - int(int8_t(b[i])));
                    differing += d != 0;
                    off_by_more += d > 1;
                }
                double max_scale = 0, max_rel = 0;
                for (int64_t r = 0; r < c.rows; ++r) {
                    float sa, sb;
                    std::memcpy(&sa, &a[scale_at + r * 4], 4);
                    std::memcpy(&sb, &b[scale_at + r * 4], 4);
                    max_scale = std::max(max_scale, std::fabs(double(sa) - sb));
                    max_rel   = std::max(max_rel, std::fabs(double(sa) - sb) / std::max(1e-30, std::fabs(double(sb))));
                }
                printf("%-22s int8 differing %zu of %zu (by more than 1: %zu), max row-scale diff %.3g (relative %.3g)\n", c.name,
                       differing, values, off_by_more, max_scale, max_rel);
                identical = identical && differing == 0 && max_scale == 0;
            } else {
                const size_t n = a.size() / 4;
                double max_abs = 0, max_ref = 0;
                size_t differing = 0;
                for (size_t i = 0; i < n; ++i) {
                    float x, y;
                    std::memcpy(&x, &a[i * 4], 4);
                    std::memcpy(&y, &b[i * 4], 4);
                    max_abs = std::max(max_abs, std::fabs(double(x) - y));
                    max_ref = std::max(max_ref, std::fabs(double(y)));
                    differing += x != y;
                }
                printf("%-22s f32 differing %zu of %zu, max abs diff %.3g (max |b| %.3g)\n", c.name, differing, n, max_abs, max_ref);
                identical = identical && differing == 0;
            }
        }
        printf("COMPARE %s\n", identical ? "IDENTICAL" : "DIFFERENT");
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "run") == 0)
        return run(argv[2]);
    if (argc >= 3 && std::strcmp(argv[1], "time") == 0)
        return run("", std::atoi(argv[2]));
    if (argc >= 4 && std::strcmp(argv[1], "compare") == 0)
        return compare(argv[2], argv[3]);
    fprintf(stderr, "usage: fuse-check run <prefix> | compare <a-prefix> <b-prefix>\n");
    return 2;
}
