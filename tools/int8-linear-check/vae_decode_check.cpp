// Decode-only timing and numeric check of the Qwen Image 2.1 VAE (WAN::WanVAERunner)
// on the GPU backend, without the text encoder and the diffusion model.
//
// vae-decode-check --vae <file> [--width 1024] [--height 1024] [--seed 42]
//                  [--latent <raw f32 file>] [--reps 2] [--save <raw f32 file>]
//                  [--ref <raw f32 file>] [--tiling]
//                  [--encode-raw <raw f32 image [W, H, 4] in 0..1> --save-latent <file>]
//
// The latent is a seeded standard normal in diffusion space (as the sampler
// starts from) unless --latent gives raw floats in ggml order [W/16, H/16, 64].
// Each rep decodes once and prints "decode rep i: s". --save writes the decoded
// image (floats in [0, 1], ggml order [W, H, C]); --ref compares against such a
// file and prints the largest absolute difference on the 0..255 scale, the mean
// absolute difference and the count of 8-bit values that differ.
#include "ggml-backend.h"
#include "ggml.h"
#include "core/ggml_extend_backend.h"
#include "core/ggml_extensions.h"
#include "model/vae/wan_vae.hpp"
#include "model_loader.h"
#include "model_manager.h"
#include "stable-diffusion.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

    sd_log_level_t min_level = SD_LOG_INFO;

    void log_cb(sd_log_level_t level, const char* text, void*) {
        if (level >= min_level)
            fputs(text, stderr);
    }

    bool read_floats(const std::string& path, std::vector<float>& out, size_t count) {
        std::ifstream f(path, std::ios::binary);
        if (!f)
            return false;
        out.resize(count);
        f.read(reinterpret_cast<char*>(out.data()), std::streamsize(count * sizeof(float)));
        return size_t(f.gcount()) == count * sizeof(float);
    }

    bool write_floats(const std::string& path, const float* data, size_t count) {
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(data), std::streamsize(count * sizeof(float)));
        return bool(f);
    }

}  // namespace

int main(int argc, char** argv) {
    std::string vae_path, latent_path, save_path, ref_path, encode_path, save_latent_path;
    int width = 1024, height = 1024, reps = 2;
    uint32_t seed = 42;
    bool tiling = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next     = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--vae")
            vae_path = next();
        else if (a == "--latent")
            latent_path = next();
        else if (a == "--save")
            save_path = next();
        else if (a == "--ref")
            ref_path = next();
        else if (a == "--encode-raw")
            encode_path = next();
        else if (a == "--save-latent")
            save_latent_path = next();
        else if (a == "--width")
            width = std::atoi(next().c_str());
        else if (a == "--height")
            height = std::atoi(next().c_str());
        else if (a == "--reps")
            reps = std::atoi(next().c_str());
        else if (a == "--seed")
            seed = uint32_t(std::strtoul(next().c_str(), nullptr, 10));
        else if (a == "--tiling")
            tiling = true;
        else if (a == "-v")
            min_level = SD_LOG_DEBUG;
        else {
            fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (vae_path.empty() || width % 16 || height % 16) {
        fprintf(stderr, "usage: vae-decode-check --vae <file> [--width N] [--height N] (multiples of 16)\n");
        return 2;
    }
    sd_set_log_callback(log_cb, nullptr, false);

    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        fprintf(stderr, "no GPU device\n");
        return 1;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    sd_ggml_register_extensions(backend);

    ModelLoader loader;
    if (!loader.init_from_file_and_convert_name(vae_path, "vae.", VERSION_QWEN_IMAGE_2_1)) {
        fprintf(stderr, "cannot read %s\n", vae_path.c_str());
        return 1;
    }
    auto manager = std::make_shared<ModelManager>();
    auto vae     = std::make_shared<WAN::WanVAERunner>(backend, loader.get_tensor_storage_map(), "first_stage_model", false,
                                                       VERSION_QWEN_IMAGE_2_1, manager);
    vae->set_attention_type(SDAttentionType::FLASH);
    if (!manager->set_loader(loader) ||
        !manager->register_runner_params(ModelComponent::VAE, *vae, ModelManager::ResidencyMode::ParamBackend, backend, backend) ||
        !manager->validate_registered_tensors()) {
        fprintf(stderr, "registering the VAE tensors failed\n");
        return 1;
    }

    const int64_t lw = width / 16, lh = height / 16, lc = 64;
    sd::Tensor<float> latent({lw, lh, lc, 1});
    if (!latent_path.empty()) {
        std::vector<float> v;
        if (!read_floats(latent_path, v, size_t(lw * lh * lc))) {
            fprintf(stderr, "cannot read latent %s\n", latent_path.c_str());
            return 1;
        }
        std::memcpy(latent.data(), v.data(), v.size() * sizeof(float));
    } else {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal(0.f, 1.f);
        for (int64_t i = 0; i < lw * lh * lc; ++i)
            latent.data()[i] = normal(rng);
    }
    if (!encode_path.empty()) {
        // A realistic latent: encode an image, store it in diffusion space for --latent.
        sd::Tensor<float> image({int64_t(width), int64_t(height), 4, 1});
        std::vector<float> v;
        if (!read_floats(encode_path, v, size_t(width) * height * 4)) {
            fprintf(stderr, "cannot read image %s\n", encode_path.c_str());
            return 1;
        }
        std::memcpy(image.data(), v.data(), v.size() * sizeof(float));
        sd::TilingConfig no_tiling = {};
        auto encoded               = vae->encode(4, image, no_tiling);
        if (encoded.empty()) {
            fprintf(stderr, "encode failed\n");
            return 1;
        }
        encoded = vae->vae_output_to_latents(encoded, nullptr, VAEPosterior::Mode, true);
        printf("encoded shape: [%lld, %lld, %lld, %lld]\n", (long long)encoded.shape()[0], (long long)encoded.shape()[1],
               (long long)(encoded.dim() > 2 ? encoded.shape()[2] : 1), (long long)(encoded.dim() > 3 ? encoded.shape()[3] : 1));
        auto diffusion = vae->vae_to_diffusion_latents(encoded);
        if (diffusion.numel() != latent.numel()) {
            fprintf(stderr, "encoded latent has %lld values, expected %lld\n", (long long)diffusion.numel(), (long long)latent.numel());
            return 1;
        }
        std::memcpy(latent.data(), diffusion.data(), size_t(latent.numel()) * sizeof(float));
        if (!save_latent_path.empty() && !write_floats(save_latent_path, latent.data(), size_t(latent.numel())))
            return 1;
        double sum = 0, sq = 0;
        for (int64_t i = 0; i < latent.numel(); ++i)
            sum += latent.data()[i], sq += double(latent.data()[i]) * latent.data()[i];
        printf("latent mean %.4f std %.4f\n", sum / latent.numel(), std::sqrt(sq / latent.numel() - (sum / latent.numel()) * (sum / latent.numel())));
    }
    auto vae_latent = vae->diffusion_to_vae_latents(latent);

    sd::TilingConfig tiling_params = {};
    tiling_params.enabled          = tiling;
    sd::Tensor<float> out;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        out           = vae->decode(4, vae_latent, tiling_params, false, false, false, false);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (out.empty()) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        printf("decode rep %d: %.3f s\n", r, s);
        fflush(stdout);
    }
    const size_t n = size_t(out.numel());
    printf("output shape: [%lld, %lld, %lld, %lld] (%zu values)\n", (long long)out.shape()[0], (long long)out.shape()[1],
           (long long)(out.dim() > 2 ? out.shape()[2] : 1), (long long)(out.dim() > 3 ? out.shape()[3] : 1), n);
    size_t nonfinite = 0;
    for (size_t i = 0; i < n; ++i)
        nonfinite += !std::isfinite(out.data()[i]);
    printf("non-finite values: %zu\n", nonfinite);
    if (!save_path.empty() && !write_floats(save_path, out.data(), n)) {
        fprintf(stderr, "cannot write %s\n", save_path.c_str());
        return 1;
    }
    if (!ref_path.empty()) {
        std::vector<float> ref;
        if (!read_floats(ref_path, ref, n)) {
            fprintf(stderr, "cannot read reference %s\n", ref_path.c_str());
            return 1;
        }
        double max_abs = 0, sum_abs = 0;
        size_t diff8 = 0, max_diff8 = 0;
        for (size_t i = 0; i < n; ++i) {
            const double d = std::fabs(double(out.data()[i]) - double(ref[i])) * 255.0;
            max_abs        = std::max(max_abs, d);
            sum_abs += d;
            auto q        = [](float v) { return int(std::lround(std::min(1.f, std::max(0.f, v)) * 255.f)); };
            const int d8  = std::abs(q(out.data()[i]) - q(ref[i]));
            diff8 += d8 != 0;
            max_diff8 = std::max<size_t>(max_diff8, size_t(d8));
        }
        printf("vs reference: max abs %.4f /255, mean abs %.5f /255, 8-bit values differing %zu of %zu (%.3f %%), max 8-bit diff %zu\n",
               max_abs, sum_abs / double(n), diff8, n, 100.0 * double(diff8) / double(n), max_diff8);
    }
    fflush(stdout);
    fflush(stderr);
    // Skip teardown: the process ends here and the runner's destructors are not under test.
    std::_Exit(0);
}
