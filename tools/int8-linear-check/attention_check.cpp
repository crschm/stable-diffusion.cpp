// Numeric check and timing of FLASH_ATTN_EXT on the GPU backend, in the
// layout sd.cpp builds for Qwen Image 2.1 (ggml_ext_attention_ext: Q an F32
// view [D, R, heads] of token-major data, K and V cast to F16 [D, C, heads],
// optional F16 mask [C, R]). Without a model.
//
// The kernel is chosen at registration: nnc INT8 attention on Neural
// Accelerators for long sequences, unless SD_METAL_NNC_ATTENTION=0 (ggml's
// FP16 flash attention).
//
// check <case> <out.bin>: GPU result against an FP64 softmax attention of the
//   same inputs (Q in F32, K and V as the F16 values the kernel reads, the
//   mask) on sampled rows, all heads; writes the full output to out.bin.
// compare <a.bin> <b.bin>: differences between two saved outputs.
// time <reps> [case]: median wall time of the FLASH_ATTN_EXT node alone.
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "core/ggml_extensions.h"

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
        int64_t R, C, heads, D;
        bool mask;
    };

    // Qwen Image 2.1 at 1024x1024: 32 heads of 128, 4096 image tokens;
    // with the 200-token text prefix the keys are 4296 long (prefix cache
    // reuse) and on the first step queries are 4296 too, with segment masks.
    const std::vector<Case> cases = {
        {"image only", 4096, 4096, 32, 128, false},
        {"prefix reuse", 4096, 4296, 32, 128, false},
        {"first step, masked", 4296, 4296, 32, 128, true},
        {"prefix reuse, masked", 4096, 4296, 32, 128, true},
    };

    double now_us() {
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    struct Inputs {
        std::vector<float> q;           // [R][heads][D] (token-major, as after the projection)
        std::vector<ggml_fp16_t> k, v;  // [heads][C][D] (head-major, as after sd.cpp's cast)
        std::vector<ggml_fp16_t> mask;  // [R][C]
    };

    // Q and K with a per-head mean offset and some outlier channels (as after
    // RMSNorm and RoPE), V Gaussian. Mask: the last 200 keys (a text prefix
    // slot) hidden from every third query row, the rest visible.
    // ATTN_DATA=ccv: the inputs of ccv's own check (bin/mfa/
    // na_int8_attention_forward_bench.cpp): hashed uniform values in [-1, 1),
    // V scaled by 0.3 plus 0.01 per KV head; index = position in ccv's
    // token-major layout.
    float ccv_value(int buffer, size_t index, int64_t d, int64_t hk) {
        uint32_t value = uint32_t(index) * 747796405u + uint32_t(buffer + 1) * 2891336453u;
        value          = ((value >> ((value >> 28) + 4)) ^ value) * 277803737u;
        value          = (value >> 22) ^ value;
        float x        = float(int(value % 2047) - 1023) / 1024;
        if (buffer == 2)
            x = x * 0.3f + float((index / d) % hk) * 0.01f;
        return x;
    }

    Inputs make_inputs(const Case& c, uint32_t seed) {
        Inputs in;
        const char* data = std::getenv("ATTN_DATA");
        if (data && !std::strcmp(data, "ccv")) {
            in.q.resize(size_t(c.R) * c.heads * c.D);
            for (size_t i = 0; i < in.q.size(); ++i)
                in.q[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(ccv_value(0, i, c.D, c.heads)));
            in.k.resize(size_t(c.heads) * c.C * c.D);
            in.v.resize(in.k.size());
            for (int64_t t = 0; t < c.C; ++t)
                for (int64_t h = 0; h < c.heads; ++h)
                    for (int64_t d = 0; d < c.D; ++d) {
                        const size_t ccv_index = (size_t(t) * c.heads + h) * c.D + d;
                        in.k[(size_t(h) * c.C + t) * c.D + d] = ggml_fp32_to_fp16(ccv_value(1, ccv_index, c.D, c.heads));
                        in.v[(size_t(h) * c.C + t) * c.D + d] = ggml_fp32_to_fp16(ccv_value(2, ccv_index, c.D, c.heads));
                    }
            if (c.mask)
                in.mask.assign(size_t(c.R) * c.C, ggml_fp32_to_fp16(0.f));
            return in;
        }
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.f, 1.f);
        std::vector<float> channel(c.heads * c.D);
        for (auto& x : channel)
            x = normal(rng) * 0.5f;
        in.q.resize(size_t(c.R) * c.heads * c.D);
        for (int64_t r = 0; r < c.R; ++r)
            for (int64_t h = 0; h < c.heads; ++h)
                for (int64_t d = 0; d < c.D; ++d)
                    in.q[(size_t(r) * c.heads + h) * c.D + d] = (normal(rng) + channel[h * c.D + d]) * (d % 31 == 0 ? 4.f : 1.f);
        in.k.resize(size_t(c.heads) * c.C * c.D);
        in.v.resize(in.k.size());
        for (int64_t h = 0; h < c.heads; ++h)
            for (int64_t t = 0; t < c.C; ++t)
                for (int64_t d = 0; d < c.D; ++d) {
                    const size_t i = (size_t(h) * c.C + t) * c.D + d;
                    in.k[i]        = ggml_fp32_to_fp16((normal(rng) + channel[h * c.D + d]) * (d % 29 == 0 ? 4.f : 1.f));
                    in.v[i]        = ggml_fp32_to_fp16(normal(rng));
                }
        if (c.mask) {
            in.mask.resize(size_t(c.R) * c.C);
            const ggml_fp16_t zero = ggml_fp32_to_fp16(0.f), hidden = ggml_fp32_to_fp16(-INFINITY);
            for (int64_t r = 0; r < c.R; ++r)
                for (int64_t t = 0; t < c.C; ++t)
                    in.mask[size_t(r) * c.C + t] = (r % 3 == 0 && t >= c.C - 200) ? hidden : zero;
        }
        return in;
    }

    struct Graph {
        ggml_context* ctx          = nullptr;
        ggml_backend_buffer_t data = nullptr;
        ggml_gallocr_t allocator   = nullptr;
        ggml_tensor* out           = nullptr;
        ggml_cgraph* graph         = nullptr;

        Graph(ggml_backend_t backend, const Case& c, const Inputs& in) {
            ctx              = ggml_init({ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true});
            ggml_tensor* qd  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.D, c.heads, c.R);
            // ATTN_LAYOUT=tokens: K and V as views of token-major data
            // [C][heads][D] (no transposing copy needed by nnc); default
            // head-major [heads][C][D] as sd.cpp's cast produces.
            const char* layout = std::getenv("ATTN_LAYOUT");
            const bool tokens  = layout && !std::strcmp(layout, "tokens");
            ggml_tensor* kd  = tokens ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.D, c.heads, c.C) : ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.D, c.C, c.heads);
            ggml_tensor* vd  = tokens ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.D, c.heads, c.C) : ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.D, c.C, c.heads);
            ggml_tensor* m   = c.mask ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.C, c.R) : nullptr;
            data             = ggml_backend_alloc_ctx_tensors(ctx, backend);
            ggml_backend_tensor_set(qd, in.q.data(), 0, ggml_nbytes(qd));
            if (tokens) {
                std::vector<ggml_fp16_t> kt(in.k.size()), vt(in.v.size());
                for (int64_t h = 0; h < c.heads; ++h)
                    for (int64_t t = 0; t < c.C; ++t)
                        for (int64_t d = 0; d < c.D; ++d) {
                            kt[(size_t(t) * c.heads + h) * c.D + d] = in.k[(size_t(h) * c.C + t) * c.D + d];
                            vt[(size_t(t) * c.heads + h) * c.D + d] = in.v[(size_t(h) * c.C + t) * c.D + d];
                        }
                ggml_backend_tensor_set(kd, kt.data(), 0, ggml_nbytes(kd));
                ggml_backend_tensor_set(vd, vt.data(), 0, ggml_nbytes(vd));
            } else {
                ggml_backend_tensor_set(kd, in.k.data(), 0, ggml_nbytes(kd));
                ggml_backend_tensor_set(vd, in.v.data(), 0, ggml_nbytes(vd));
            }
            ggml_tensor* k = tokens ? ggml_permute(ctx, kd, 0, 2, 1, 3) : kd;
            ggml_tensor* v = tokens ? ggml_permute(ctx, vd, 0, 2, 1, 3) : vd;
            if (m)
                ggml_backend_tensor_set(m, in.mask.data(), 0, ggml_nbytes(m));
            ggml_tensor* q = ggml_permute(ctx, qd, 0, 2, 1, 3);  // [D, R, heads], token-major memory
            out            = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f / std::sqrt(float(c.D)), 0.f, 0.f);
            ggml_prec_set_acc(out, GGML_PREC_F32);  // as ggml_ext_attention_ext
            graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, out);
            allocator = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            if (!ggml_backend_supports_op(backend, out)) {
                fprintf(stderr, "FLASH_ATTN_EXT not supported for this shape\n");
                std::exit(2);
            }
        }
        ~Graph() {
            ggml_gallocr_free(allocator);
            ggml_backend_buffer_free(data);
            ggml_free(ctx);
        }
        bool run(ggml_backend_t backend) {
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

    // Output element (r, h, d) of FLASH_ATTN_EXT: dst [D, heads, R] contiguous.
    size_t at(const Case& c, int64_t r, int64_t h, int64_t d) {
        return (size_t(r) * c.heads + h) * c.D + d;
    }

    int check(const Case& c, const char* path) {
        const Inputs in    = make_inputs(c, 1234 + uint32_t(c.R + c.C) + (c.mask ? 7 : 0));
        ggml_backend_t gpu = gpu_backend();
        Graph g(gpu, c, in);
        if (!g.run(gpu))
            return 1;
        std::vector<float> out(ggml_nelements(g.out));
        ggml_backend_tensor_get(g.out, out.data(), 0, ggml_nbytes(g.out));
        size_t nonfinite = 0;
        for (float x : out)
            nonfinite += !std::isfinite(x);
        // FP64 reference on sampled rows, all heads.
        const int64_t samples = std::min<int64_t>(c.R, 64);
        const double scale    = 1.0 / std::sqrt(double(c.D));
        double sq_diff = 0, sq_ref = 0, max_abs = 0, sum_abs = 0, ref_max = 0, max_row_rel = 0;
        size_t count = 0;
        std::vector<double> s(c.C), o(c.D);
        for (int64_t i = 0; i < samples; ++i) {
            const int64_t r = samples > 1 ? i * (c.R - 1) / (samples - 1) : 0;
            for (int64_t h = 0; h < c.heads; ++h) {
                const float* q = in.q.data() + (size_t(r) * c.heads + h) * c.D;
                double m       = -INFINITY;
                for (int64_t t = 0; t < c.C; ++t) {
                    const ggml_fp16_t* k = in.k.data() + (size_t(h) * c.C + t) * c.D;
                    double dot           = 0;
                    for (int64_t d = 0; d < c.D; ++d)
                        dot += double(q[d]) * ggml_fp16_to_fp32(k[d]);
                    s[t] = dot * scale + (c.mask ? double(ggml_fp16_to_fp32(in.mask[size_t(r) * c.C + t])) : 0.0);
                    m    = std::max(m, s[t]);
                }
                double total = 0;
                std::fill(o.begin(), o.end(), 0.0);
                for (int64_t t = 0; t < c.C; ++t) {
                    const double p = std::exp(s[t] - m);
                    total += p;
                    const ggml_fp16_t* v = in.v.data() + (size_t(h) * c.C + t) * c.D;
                    for (int64_t d = 0; d < c.D; ++d)
                        o[d] += p * ggml_fp16_to_fp32(v[d]);
                }
                double row_diff = 0, row_ref = 0;
                for (int64_t d = 0; d < c.D; ++d) {
                    const double ref  = o[d] / total;
                    const double diff = std::fabs(double(out[at(c, r, h, d)]) - ref);
                    sq_diff += diff * diff;
                    sq_ref += ref * ref;
                    row_diff += diff * diff;
                    row_ref += ref * ref;
                    max_abs = std::max(max_abs, diff);
                    ref_max = std::max(ref_max, std::fabs(ref));
                    sum_abs += diff;
                    ++count;
                }
                max_row_rel = std::max(max_row_rel, std::sqrt(row_diff / row_ref));
            }
        }
        printf("CHECK %-22s R=%lld C=%lld heads=%lld D=%lld mask=%d  vs FP64: rel_l2=%.3e max_row_rel_l2=%.3e max_abs=%.3e mean_abs=%.3e max_abs/max|ref|=%.3e  nonfinite=%zu  (rows sampled %lld, all heads)\n",
               c.name, (long long)c.R, (long long)c.C, (long long)c.heads, (long long)c.D, int(c.mask),
               std::sqrt(sq_diff / sq_ref), max_row_rel, max_abs, sum_abs / count, max_abs / ref_max, nonfinite, (long long)samples);
        if (path) {
            FILE* f = std::fopen(path, "wb");
            if (!f || std::fwrite(out.data(), sizeof(float), out.size(), f) != out.size()) {
                fprintf(stderr, "cannot write %s\n", path);
                return 1;
            }
            std::fclose(f);
        }
        ggml_backend_free(gpu);
        return nonfinite ? 1 : 0;
    }

    int compare(const char* a, const char* b) {
        auto load = [](const char* path) {
            std::vector<float> v;
            FILE* f = std::fopen(path, "rb");
            if (!f)
                return v;
            std::fseek(f, 0, SEEK_END);
            v.resize(std::ftell(f) / sizeof(float));
            std::fseek(f, 0, SEEK_SET);
            if (std::fread(v.data(), sizeof(float), v.size(), f) != v.size())
                v.clear();
            std::fclose(f);
            return v;
        };
        const auto x = load(a), y = load(b);
        if (x.empty() || x.size() != y.size()) {
            fprintf(stderr, "cannot compare %s and %s\n", a, b);
            return 1;
        }
        double sq_diff = 0, sq_ref = 0, max_abs = 0, sum_abs = 0, ref_max = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            const double d = std::fabs(double(x[i]) - y[i]);
            sq_diff += d * d;
            sq_ref += double(y[i]) * y[i];
            max_abs = std::max(max_abs, d);
            sum_abs += d;
            ref_max = std::max(ref_max, double(std::fabs(y[i])));
        }
        printf("COMPARE rel_l2=%.3e max_abs=%.3e mean_abs=%.3e max_abs/max|b|=%.3e  (%zu values, b = reference)\n",
               std::sqrt(sq_diff / sq_ref), max_abs, sum_abs / x.size(), max_abs / ref_max, x.size());
        return 0;
    }

    int time_case(ggml_backend_t gpu, const Case& c, int reps) {
        const Inputs in = make_inputs(c, 99);
        Graph g(gpu, c, in);
        if (!g.run(gpu))
            return 1;
        ggml_backend_synchronize(gpu);
        std::vector<double> times;
        for (int i = 0; i < reps; ++i) {
            const double t0 = now_us();
            if (ggml_backend_graph_compute(gpu, g.graph) != GGML_STATUS_SUCCESS) {
                fprintf(stderr, "graph compute failed in repetition %d\n", i);
                return 1;
            }
            ggml_backend_synchronize(gpu);
            times.push_back(now_us() - t0);
        }
        std::sort(times.begin(), times.end());
        const double t    = times[times.size() / 2];
        const double flop = 4.0 * c.R * c.C * c.D * c.heads;
        printf("TIME %-22s R=%lld C=%lld heads=%lld D=%lld mask=%d  median %.1f us (min %.1f max %.1f) = %.2f TFLOP/s\n",
               c.name, (long long)c.R, (long long)c.C, (long long)c.heads, (long long)c.D, int(c.mask), t, times.front(), times.back(), flop / t / 1e6);
        fflush(stdout);
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s check <case> <out.bin> | compare <a.bin> <b.bin> | time <reps> [case]\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const char* sw         = std::getenv("SD_METAL_NNC_ATTENTION");
    if (mode != "compare")
        printf("kernel: %s\n", sw && !std::strcmp(sw, "0") ? "ggml flash attention (SD_METAL_NNC_ATTENTION=0)" : sw && !std::strcmp(sw, "qk") ? "nnc INT8 attention, P and V in FP16 (SD_METAL_NNC_ATTENTION=qk)" : "nnc INT8 attention where preferred");
    if (mode == "check" && argc >= 3) {
        const int index = std::atoi(argv[2]);
        if (index < 0 || index >= int(cases.size()))
            return 2;
        return check(cases[index], argc >= 4 ? argv[3] : nullptr);
    }
    if (mode == "compare" && argc >= 4)
        return compare(argv[2], argv[3]);
    if (mode == "time") {
        const int reps     = argc >= 3 ? std::atoi(argv[2]) : 10;
        const int only     = argc >= 4 ? std::atoi(argv[3]) : -1;
        ggml_backend_t gpu = gpu_backend();
        int failures       = 0;
        for (size_t i = 0; i < cases.size(); ++i)
            if (only < 0 || int(i) == only)
                failures += time_case(gpu, cases[i], reps);
        ggml_backend_free(gpu);
        printf("%s\n", failures ? "FAILED" : "DONE");
        return failures ? 1 : 0;
    }
    return 2;
}
