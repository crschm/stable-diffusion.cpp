// Numeric check and timing of sd.cpp's INT8 linear (sd.linear_i8 after
// sd.quantize_i8_convrot, the path ConvRot weights take) without a model.
//
// check: the same graph (ConvRot quantization of F32 activations, INT8 linear
//        with per-row weight scales) on the CPU backend (reference) and on the
//        GPU backend; prints max / mean absolute error and relative errors of
//        GPU against CPU, plus the quantization error of the scheme itself
//        (CPU result against an FP64 product of the unquantized activations
//        and the dequantized weights, sampled rows) for scale.
// time:  GPU only. T(convrot) and T(convrot + linear), linear = difference;
//        also the fused F32-input linear. Median of the repetitions (wall
//        clock around compute and synchronize, so it includes submission).
//
// The GPU kernel is chosen by sd.cpp at registration: nnc NAInt8MatMul on
// Neural Accelerators, unless SD_METAL_NNC_INT8=0 (then sd.cpp's own kernel).
//
// Usage: int8-linear-check check|time [reps] [case index] [--group G] [--rows M] [--bias]
#include "core/ggml_extensions.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-ext.h"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

    struct Case {
        const char* name;
        int64_t m, n, k;  // m = out features, n = tokens (rows), k = in features
    };

    // Linears of Qwen Image 2.1 (qwen_image_2_1.hpp: hidden 4096, MLP 12288,
    // 4096 image tokens at 1024x1024; 4296 rows with a 200-token text prefix).
    const std::vector<Case> cases = {
        {"attn q/k/v/out", 4096, 4096, 4096},
        {"mlp proj/gate", 12288, 4096, 4096},
        {"mlp gate_up (fused)", 24576, 4096, 4096},
        {"mlp out", 4096, 4096, 12288},
        {"attn q/k/v/out, text prefix", 4096, 4296, 4096},
        {"modulation (1 row)", 16384, 1, 4096},
        {"proj_out", 64, 4096, 4096},
    };

    double now_us() {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    struct Data {
        std::vector<float> x;       // [n][k]
        std::vector<int8_t> w;      // [m][k], rotated weights quantized per row
        std::vector<float> wscale;  // [m]
        std::vector<float> bias;    // [m]
    };

    // Rotated Gaussian weights quantized per row (max / 127), as the ConvRot
    // converter stores them; activations Gaussian with a few outlier channels.
    Data make_data(const Case& c, uint32_t seed) {
        Data d;
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.f, 1.f);
        d.x.resize(size_t(c.n) * c.k);
        std::vector<float> outlier(c.k, 1.f);
        for (int64_t i = 0; i < c.k; i += 61)
            outlier[i] = 20.f;
        for (int64_t r = 0; r < c.n; ++r)
            for (int64_t i = 0; i < c.k; ++i)
                d.x[size_t(r) * c.k + i] = normal(rng) * outlier[i];
        d.w.resize(size_t(c.m) * c.k);
        d.wscale.resize(c.m);
        d.bias.resize(c.m);
        for (auto& b : d.bias)
            b = normal(rng) * 0.1f;
        std::vector<float> row(c.k);
        for (int64_t o = 0; o < c.m; ++o) {
            float amax = 0;
            for (int64_t i = 0; i < c.k; ++i) {
                row[i] = normal(rng) * 0.02f;
                amax   = std::max(amax, std::fabs(row[i]));
            }
            const float scale = amax / 127.f;
            d.wscale[o]       = scale;
            for (int64_t i = 0; i < c.k; ++i)
                d.w[size_t(o) * c.k + i] = int8_t(std::clamp(std::nearbyint(row[i] / scale), -127.f, 127.f));
        }
        return d;
    }

    struct Graph {
        ggml_context* ctx           = nullptr;
        ggml_backend_buffer_t data  = nullptr;
        ggml_gallocr_t allocator    = nullptr;
        ggml_tensor *x, *w, *ws, *b = nullptr;
        ggml_tensor* packed         = nullptr;
        ggml_tensor* y              = nullptr;  // linear on the packed input
        ggml_tensor* fused          = nullptr;  // linear on the F32 input
        ggml_cgraph *g_convrot, *g_packed, *g_fused;

        Graph(ggml_backend_t backend, const Case& c, const Data& d, int group, bool bias) {
            ggml_init_params params = {ggml_tensor_overhead() * 32 + ggml_graph_overhead() * 4, nullptr, true};
            ctx                     = ggml_init(params);
            x                       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.k, c.n);
            w                       = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, c.k, c.m);
            ws                      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.m);
            if (bias)
                b = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.m);
            data = ggml_backend_alloc_ctx_tensors(ctx, backend);
            if (b)
                ggml_backend_tensor_set(b, d.bias.data(), 0, ggml_nbytes(b));
            ggml_backend_tensor_set(x, d.x.data(), 0, ggml_nbytes(x));
            ggml_backend_tensor_set(w, d.w.data(), 0, ggml_nbytes(w));
            ggml_backend_tensor_set(ws, d.wscale.data(), 0, ggml_nbytes(ws));
            int32_t g             = group;
            packed                = ggml_ext_op_create(ctx, sd_ggml_convrot_op(), &x, 1, &g);
            const int bias_flag   = b ? SD_I8_BIAS : 0;
            SDI8Attributes pattr  = {{c.n, 1, 1}, group, SD_I8_PACKED | SD_I8_WEIGHT_SCALE | bias_flag};
            ggml_tensor* pin[4]   = {w, packed, ws, b};
            y                     = ggml_ext_op_create(ctx, sd_ggml_i8_op(), pin, b ? 4 : 3, &pattr);
            SDI8Attributes fattr  = {{c.n, 1, 1}, group, SD_I8_WEIGHT_SCALE | bias_flag};
            ggml_tensor* fin[4]   = {w, x, ws, b};
            fused                 = ggml_ext_op_create(ctx, sd_ggml_i8_op(), fin, b ? 4 : 3, &fattr);
            if (!packed || !y || !fused) {
                fprintf(stderr, "op create failed\n");
                std::exit(2);
            }
            g_convrot = ggml_new_graph(ctx);
            ggml_build_forward_expand(g_convrot, packed);
            g_packed = ggml_new_graph(ctx);
            ggml_build_forward_expand(g_packed, y);
            g_fused = ggml_new_graph(ctx);
            ggml_build_forward_expand(g_fused, fused);
            allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        }
        ~Graph() {
            ggml_gallocr_free(allocator);
            ggml_backend_buffer_free(data);
            ggml_free(ctx);
        }
        bool run(ggml_backend_t backend, ggml_cgraph* graph) {
            if (!ggml_gallocr_alloc_graph(allocator, graph)) {
                fprintf(stderr, "graph allocation failed\n");
                return false;
            }
            const ggml_status status = ggml_backend_graph_compute(backend, graph);
            if (status != GGML_STATUS_SUCCESS)
                fprintf(stderr, "graph compute failed: status %d\n", int(status));
            return status == GGML_STATUS_SUCCESS;
        }
    };

    ggml_backend_t gpu_backend() {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) {
            fprintf(stderr, "no GPU device\n");
            std::exit(1);
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        sd_ggml_register_extensions(backend);
        return backend;
    }

    ggml_backend_t cpu_backend() {
        ggml_backend_t backend = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(backend, int(std::max(1u, std::thread::hardware_concurrency())));
        sd_ggml_register_extensions(backend);
        return backend;
    }

    std::vector<float> fetch(ggml_tensor* t) {
        std::vector<float> out(ggml_nelements(t));
        ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
        return out;
    }

    // FP64 product of the unquantized (rotated) activations and the
    // dequantized weights for one row.
    void reference_row(const Case& c, const Data& d, int group, bool bias, int64_t row, std::vector<double>& out) {
        std::vector<float> v(d.x.begin() + row * c.k, d.x.begin() + (row + 1) * c.k);
        if (group > 1)
            for (int64_t base = 0; base < c.k; base += group)
                sd_ggml_rotate_convrot(v.data() + base, group, group);
        out.assign(c.m, 0.0);
        for (int64_t o = 0; o < c.m; ++o) {
            double sum       = 0;
            const int8_t* wr = d.w.data() + o * c.k;
            for (int64_t i = 0; i < c.k; ++i)
                sum += double(v[i]) * wr[i];
            out[o] = sum * d.wscale[o] + (bias ? d.bias[o] : 0.0);
        }
    }

    int check(const Case& c, int group, bool bias, uint32_t seed) {
        const Data d = make_data(c, seed);
        ggml_backend_t cpu = cpu_backend(), gpu = gpu_backend();
        Graph gc(cpu, c, d, group, bias), gg(gpu, c, d, group, bias);
        const double t0 = now_us();
        if (!gc.run(cpu, gc.g_packed)) {
            printf("CPU graph failed\n");
            return 1;
        }
        const double t1 = now_us();
        if (!gg.run(gpu, gg.g_packed)) {
            printf("GPU graph failed\n");
            return 1;
        }
        const auto ref = fetch(gc.y), got = fetch(gg.y);
        // Quantized activations of both backends: INT8 codes, then row scales.
        std::vector<int8_t> pc(ggml_nbytes(gc.packed)), pg(ggml_nbytes(gg.packed));
        ggml_backend_tensor_get(gc.packed, pc.data(), 0, pc.size());
        ggml_backend_tensor_get(gg.packed, pg.data(), 0, pg.size());
        size_t code_diff = 0, code_far = 0;
        for (size_t i = 0; i < size_t(c.n) * c.k; ++i) {
            const int diff = std::abs(int(pc[i]) - int(pg[i]));
            code_diff += diff != 0;
            code_far += diff > 1;
        }
        const size_t scale_offset = size_t(c.k) * ((c.n + 3) / 4 * 4);
        double scale_rel          = 0;
        for (int64_t r = 0; r < c.n; ++r) {
            float a, b;
            std::memcpy(&a, pc.data() + scale_offset + r * sizeof(float), sizeof(float));
            std::memcpy(&b, pg.data() + scale_offset + r * sizeof(float), sizeof(float));
            if (a != 0)
                scale_rel = std::max(scale_rel, double(std::fabs(a - b) / a));
        }
        double max_abs = 0, sum_abs = 0, ref_max = 0, sum_sq_diff = 0, sum_sq_ref = 0, max_rel_row = 0;
        size_t differing = 0;
        for (int64_t r = 0; r < c.n; ++r) {
            double row_diff = 0, row_ref = 0;
            for (int64_t o = 0; o < c.m; ++o) {
                const size_t i    = size_t(r) * c.m + o;
                const double diff = std::fabs(double(got[i]) - ref[i]);
                max_abs           = std::max(max_abs, diff);
                sum_abs += diff;
                differing += diff != 0;
                ref_max = std::max(ref_max, double(std::fabs(ref[i])));
                sum_sq_diff += diff * diff;
                sum_sq_ref += double(ref[i]) * ref[i];
                row_diff += diff * diff;
                row_ref += double(ref[i]) * ref[i];
            }
            if (row_ref > 0)
                max_rel_row = std::max(max_rel_row, std::sqrt(row_diff / row_ref));
        }
        const double count = double(c.n) * c.m;
        // Quantization error of the scheme: CPU INT8 result against FP64.
        double q_sq = 0, q_ref = 0;
        std::vector<double> exact;
        const int64_t samples = std::min<int64_t>(c.n, 16);
        for (int64_t s = 0; s < samples; ++s) {
            const int64_t r = samples > 1 ? s * (c.n - 1) / (samples - 1) : 0;
            reference_row(c, d, group, bias, r, exact);
            for (int64_t o = 0; o < c.m; ++o) {
                const double diff = ref[size_t(r) * c.m + o] - exact[o];
                q_sq += diff * diff;
                q_ref += exact[o] * exact[o];
            }
        }
        printf("CHECK %-30s m=%lld n=%lld k=%lld group=%d bias=%d  max_abs=%.3e mean_abs=%.3e max_abs/max|ref|=%.3e rel_l2=%.3e max_row_rel_l2=%.3e differing=%.4f%%  codes_differing=%zu/%zu (by >1: %zu) max_scale_rel=%.2e  quant_rel_l2(cpu vs fp64)=%.3e  cpu %.1f s\n",
               c.name, (long long)c.m, (long long)c.n, (long long)c.k, group, int(bias), max_abs, sum_abs / count, max_abs / ref_max,
               std::sqrt(sum_sq_diff / sum_sq_ref), max_rel_row, 100.0 * differing / count, code_diff, size_t(c.n) * c.k, code_far, scale_rel,
               std::sqrt(q_sq / q_ref), (t1 - t0) / 1e6);
        fflush(stdout);
        ggml_backend_free(gpu);
        ggml_backend_free(cpu);
        return 0;
    }

    double median_us(ggml_backend_t backend, Graph& g, ggml_cgraph* graph, int reps, double* lo, double* hi) {
        if (!g.run(backend, graph))
            return -1;
        ggml_backend_synchronize(backend);
        std::vector<double> times;
        for (int i = 0; i < reps; ++i) {
            const double t0 = now_us();
            const ggml_status status = ggml_backend_graph_compute(backend, graph);
            if (status != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "graph compute failed in repetition %d: status %d\n", i, int(status));
                return -1;
            }
            ggml_backend_synchronize(backend);
            times.push_back(now_us() - t0);
        }
        std::sort(times.begin(), times.end());
        *lo = times.front();
        *hi = times.back();
        return times[times.size() / 2];
    }

    int time_case(ggml_backend_t gpu, const Case& c, int group, bool bias, int reps) {
        const Data d = make_data(c, 7);
        const double flop = 2.0 * c.m * c.n * c.k;
        double clo, chi, plo, phi, flo, fhi;
        // One Graph (own nodes, own allocator) per measured graph: nodes shared
        // between graphs keep their data pointer when the allocator of the
        // next graph grows and frees its buffer.
        double tc, tp, tf;
        {
            Graph g(gpu, c, d, group, bias);
            tc = median_us(gpu, g, g.g_convrot, reps, &clo, &chi);
        }
        {
            Graph g(gpu, c, d, group, bias);
            tp = median_us(gpu, g, g.g_packed, reps, &plo, &phi);
        }
        {
            Graph g(gpu, c, d, group, bias);
            tf = median_us(gpu, g, g.g_fused, reps, &flo, &fhi);
        }
        if (tc < 0 || tp < 0 || tf < 0) {
            printf("TIME %-30s graph failed\n", c.name);
            return 1;
        }
        const double tl = tp - tc;
        printf("TIME %-30s m=%lld n=%lld k=%lld group=%d  convrot %.1f us  convrot+linear %.1f us (min %.1f max %.1f)  linear %.1f us = %.2f TFLOP/s  fused-input linear %.1f us = %.2f TFLOP/s\n",
               c.name, (long long)c.m, (long long)c.n, (long long)c.k, group, tc, tp, plo, phi, tl, flop / tl / 1e6, tf, flop / tf / 1e6);
        fflush(stdout);
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s check|time [reps] [case] [--group G] [--rows M] [--bias]\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    int reps = 20, only = -1, group = 256;
    bool bias = false;
    int64_t rows = 0;
    int positional = 0;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--group") && i + 1 < argc)
            group = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bias"))
            bias = true;
        else if (!std::strcmp(argv[i], "--rows") && i + 1 < argc)
            rows = std::atoll(argv[++i]);
        else if (positional++ == 0)
            reps = std::atoi(argv[i]);
        else
            only = std::atoi(argv[i]);
    }
    const char* sw = std::getenv("SD_METAL_NNC_INT8");
    printf("kernel: %s\n", sw && !std::strcmp(sw, "0") ? "sd.cpp sd_i8_multiply_mpp (SD_METAL_NNC_INT8=0)" : "nnc NAInt8MatMul (if the GPU has Neural Accelerators)");
    int failures = 0;
    ggml_backend_t gpu = mode == "time" ? gpu_backend() : nullptr;
    for (size_t i = 0; i < cases.size(); ++i) {
        if (only >= 0 && int(i) != only)
            continue;
        Case c = cases[i];
        if (rows > 0 && c.n > 1)
            c.n = rows;
        failures += mode == "check" ? check(c, group, bias, 42 + uint32_t(i)) : time_case(gpu, c, group, bias, reps);
    }
    if (gpu)
        ggml_backend_free(gpu);
    printf("%s\n", failures ? "FAILED" : "DONE");
    return failures ? 1 : 0;
}
