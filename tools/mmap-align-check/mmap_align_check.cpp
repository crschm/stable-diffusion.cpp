// Checks the mmap alignment guard (ModelLoader::mmap_required_alignment, src/model_loader.cpp): which file offsets
// a tensor may have to be read in place from a mapping, and, with --gpu, whether a GPU backend that wraps host memory
// (Metal) really reads a weight correctly at those offsets.
//
//   mmap-align-check          table of the guard per type, no backend; exits 1 when a value differs
//   mmap-align-check --file <model.safetensors|gguf>...
//                             reads the files' headers (no backend) and prints per type how many tensors start at an
//                             offset the guard maps through a GPU buffer and how many it copies (file level: a tensor
//                             whose type the model converts is copied anyway)
//   mmap-align-check --gpu    also places an F16, BF16 and F32 weight at every even offset (0..30 bytes past a page)
//                             of a host block wrapped with ggml_backend_dev_buffer_from_host_ptr, as mmap_tensors does,
//                             runs ggml_mul_mat on the GPU with 1 column (matrix-vector kernels) and 64 columns
//                             (matrix-matrix kernels) and compares with a CPU reference; prints one line per case.
//                             Exits 1 when an offset the guard accepts computes a wrong result. Offsets the guard
//                             refuses are printed for information (bad there is what the guard prevents).
//
// SDXL 1.0 Base: 2123 of its 2515 F16 tensors start at 2 mod 4 in the file; mapped, the
// render was noise.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "model_loader.h"

namespace {
    int failures = 0;

    void expect(bool ok, const std::string& name) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
        if (!ok)
            ++failures;
    }

    void check_table() {
        struct Case {
            ggml_type type;
            bool device;
            size_t want;
        };
        const Case cases[] = {
            {GGML_TYPE_F16, true, 8},  {GGML_TYPE_BF16, true, 8}, {GGML_TYPE_F32, true, 4},  {GGML_TYPE_Q8_0, true, 4},
            {GGML_TYPE_Q4_K, true, 4}, {GGML_TYPE_I8, true, 1},   {GGML_TYPE_I32, true, 4},   {GGML_TYPE_F16, false, 2},
            {GGML_TYPE_BF16, false, 2}, {GGML_TYPE_F32, false, 4}, {GGML_TYPE_Q8_0, false, 4}, {GGML_TYPE_I8, false, 1},
        };
        for (const auto& c : cases) {
            const size_t got = ModelLoader::mmap_required_alignment(c.type, c.device);
            char name[160];
            std::snprintf(name, sizeof(name), "guard %s %s: %zu bytes (want %zu)", ggml_type_name(c.type),
                          c.device ? "GPU buffer" : "CPU buffer", got, c.want);
            expect(got == c.want, name);
        }
        // The SDXL case: an F16 tensor at 2 mod 4 (and at 4 mod 8) is copied for a GPU buffer, 8 mod 16 is mapped.
        const size_t f16 = ModelLoader::mmap_required_alignment(GGML_TYPE_F16, true);
        expect(402446 % f16 != 0 && 402452 % f16 != 0 && 402456 % f16 == 0,
               "guard F16 GPU buffer: offsets 402446 (2 mod 4) and 402452 (4 mod 8) copied, 402456 (8 mod 16) mapped");
    }

    void check_files(int argc, char** argv) {
        for (int i = 0; i < argc; i++) {
            ModelLoader loader;
            if (!loader.init_from_file(argv[i])) {
                expect(false, std::string("read ") + argv[i]);
                continue;
            }
            std::map<ggml_type, std::pair<size_t, size_t>> counts;  // mapped, copied
            std::map<ggml_type, std::pair<uint64_t, uint64_t>> bytes;
            for (const auto& entry : loader.get_tensor_storage_map()) {
                const TensorStorage& ts = entry.second;
                const bool maps         = ts.offset % ModelLoader::mmap_required_alignment(ts.type, true) == 0;
                (maps ? counts[ts.type].first : counts[ts.type].second)++;
                (maps ? bytes[ts.type].first : bytes[ts.type].second) += ts.nbytes();
            }
            const char* base = std::strrchr(argv[i], '/');
            std::printf("file %s\n", base ? base + 1 : argv[i]);
            for (const auto& c : counts) {
                std::printf("  %-6s GPU buffer: %5zu mapped (%8.1f MB), %5zu copied (%8.1f MB), guard %zu bytes\n",
                            ggml_type_name(c.first), c.second.first, bytes[c.first].first / 1e6, c.second.second,
                            bytes[c.first].second / 1e6, ModelLoader::mmap_required_alignment(c.first, true));
            }
        }
    }

    float lcg(uint32_t& s) {
        s = s * 1664525u + 1013904223u;
        return float((s >> 8) & 0xffff) / 65536.0f - 0.5f;
    }

    // Rounds the values to the type and writes their bytes; returns the rounded values.
    std::vector<float> encode(ggml_type type, const std::vector<float>& v, uint8_t* dst) {
        std::vector<float> r(v.size());
        for (size_t i = 0; i < v.size(); i++) {
            if (type == GGML_TYPE_F16) {
                ggml_fp16_t h = ggml_fp32_to_fp16(v[i]);
                std::memcpy(dst + 2 * i, &h, 2);
                r[i] = ggml_fp16_to_fp32(h);
            } else if (type == GGML_TYPE_BF16) {
                ggml_bf16_t h = ggml_fp32_to_bf16(v[i]);
                std::memcpy(dst + 2 * i, &h, 2);
                r[i] = ggml_bf16_to_fp32(h);
            } else {
                std::memcpy(dst + 4 * i, &v[i], 4);
                r[i] = v[i];
            }
        }
        return r;
    }

    // Relative max error of W(type, at block + offset) x X on the device against a double-precision reference.
    double run_case(ggml_backend_dev_t dev, ggml_backend_t backend, ggml_type type, size_t offset, int n_cols) {
        const int K = 256, M = 96;
        const size_t page   = 16384;
        const size_t wbytes = size_t(K) * M * ggml_type_size(type);
        const size_t size   = ((offset + wbytes + page - 1) / page + 1) * page;
        void* block         = nullptr;
        if (posix_memalign(&block, page, size) != 0)
            return -1;
        std::memset(block, 0, size);

        uint32_t seed = 42;
        std::vector<float> w(size_t(K) * M), x(size_t(K) * n_cols);
        for (auto& v : w)
            v = lcg(seed);
        for (auto& v : x)
            v = lcg(seed);
        std::vector<float> wr = encode(type, w, static_cast<uint8_t*>(block) + offset);

        ggml_backend_buffer_t host = ggml_backend_dev_buffer_from_host_ptr(dev, block, size, wbytes);
        if (host == nullptr) {
            std::free(block);
            return -1;
        }
        ggml_init_params params = {ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true};
        ggml_context* ctx       = ggml_init(params);
        ggml_tensor* wt         = ggml_new_tensor_2d(ctx, type, K, M);
        ggml_tensor* xt         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, n_cols);
        ggml_tensor* yt         = ggml_mul_mat(ctx, wt, xt);
        // As ModelLoader::mmap_tensors places a mapped tensor.
        wt->buffer = host;
        wt->data   = static_cast<uint8_t*>(ggml_backend_buffer_get_base(host)) + offset;
        ggml_cgraph* graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, yt);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        double err           = -1;
        if (ggml_gallocr_alloc_graph(alloc, graph)) {
            ggml_backend_tensor_set(xt, x.data(), 0, ggml_nbytes(xt));
            if (ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS) {
                std::vector<float> y(size_t(M) * n_cols);
                ggml_backend_tensor_get(yt, y.data(), 0, ggml_nbytes(yt));
                double max_ref = 0, max_diff = 0;
                for (int c = 0; c < n_cols; c++) {
                    for (int m = 0; m < M; m++) {
                        double ref = 0;
                        for (int k = 0; k < K; k++)
                            ref += double(wr[size_t(m) * K + k]) * double(x[size_t(c) * K + k]);
                        max_ref  = std::fmax(max_ref, std::fabs(ref));
                        max_diff = std::fmax(max_diff, std::fabs(ref - double(y[size_t(c) * M + m])));
                    }
                }
                err = max_ref > 0 ? max_diff / max_ref : max_diff;
            }
        }
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        ggml_backend_buffer_free(host);
        std::free(block);
        return err;
    }

    void check_gpu() {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (dev == nullptr) {
            std::printf("no GPU device, --gpu skipped\n");
            return;
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.buffer_from_host_ptr) {
            std::printf("%s cannot wrap host memory (no mmap mapping on it), --gpu skipped\n", ggml_backend_dev_name(dev));
            return;
        }
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (backend == nullptr) {
            expect(false, "GPU backend init");
            return;
        }
        // F16 and BF16 rounding of a 256-term dot product: well below 1e-2; a misread weight is of order 1.
        const double tolerance = 1e-2;
        for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32}) {
            const size_t guard = ModelLoader::mmap_required_alignment(type, true);
            const size_t step  = ggml_type_size(type);
            for (int n_cols : {1, 64}) {
                for (size_t offset = 0; offset < 32; offset += step) {
                    const double err = run_case(dev, backend, type, offset, n_cols);
                    const bool good  = err >= 0 && err < tolerance;
                    char name[200];
                    std::snprintf(name, sizeof(name), "%s %s offset %2zu (mod 16 = %2zu): rel. error %.2e %s, guard %s",
                                  ggml_type_name(type), n_cols == 1 ? "matrix-vector" : "matrix-matrix", offset, offset % 16,
                                  err, good ? "right" : "WRONG", offset % guard == 0 ? "maps" : "copies");
                    if (offset % guard == 0)
                        expect(good, name);
                    else
                        std::printf("info %s\n", name);
                }
            }
        }
        ggml_backend_free(backend);
    }
}  // namespace

int main(int argc, char** argv) {
    check_table();
    if (argc > 1 && std::strcmp(argv[1], "--gpu") == 0)
        check_gpu();
    if (argc > 2 && std::strcmp(argv[1], "--file") == 0)
        check_files(argc - 2, argv + 2);
    std::printf("%s: %d failures\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
