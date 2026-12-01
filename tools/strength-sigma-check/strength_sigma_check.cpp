// Checks where image to image starts on the sigma plan for a given strength (src/api/templates/image_helpers.dgl,
// slice_sigmas_by_strength), with the helper as the generation API renders and runs it, no model needed.
//
// The plans come from the fork's own schedulers (runtime/denoiser.hpp) for the families an app sends: Anima (discrete,
// shift 3, 30 steps), Anima Turbo (discrete, shift 3, 8 steps), Qwen Image 2.1 (flux scheduler, 40 steps at 1024x1024:
// 64x64 latent, patch 2, sequence length 1024) and Qwen Image 2.1 Turbo (its fixed 8-step plan).
//
//   strength-sigma-check          prints one line per plan and strength: the start sigma and step count by steps
//                                 (flag strength_by_sigma off) and by sigma (flag on), and exits 1 when a slice differs
//                                 from the expected one
//
// Expected by sigma, derived here without the helper: the plan from its last sigma at or above the strength (the final
// zero excluded, at least one step), that sigma replaced by min(strength, it). Expected by steps: the old rule,
// the last floor(steps * strength) + 1 sigmas.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "api/generation_template.h"
#include "runtime/denoiser.hpp"
#include "stable-diffusion.h"

namespace {
    struct Plan {
        const char* name;
        std::vector<float> sigmas;
    };

    std::string helpers(bool by_sigma) {
        nlohmann::json flags = {{"sdxl_zero", false}, {"layered", false}, {"hires", false}, {"hires_pixels", false}, {"hires_model", false}, {"h3_reference_noise", false}, {"strength_by_sigma", by_sigma}};
        return sd::api::render_template("image_helpers", {{"flags", flags}});
    }

    std::string vector_literal(const std::vector<float>& v) {
        std::string s = "[";
        for (size_t i = 0; i < v.size(); ++i) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.9g", double(v[i]));
            s += (i ? ", " : "") + std::string(buf);
        }
        return s + "]";
    }

    bool run_helper(sd_dgl_ctx_t* ctx, const std::string& helper_source, const std::vector<float>& plan, double strength, std::vector<float>& out) {
        char sbuf[32];
        std::snprintf(sbuf, sizeof(sbuf), "%.9g", strength);
        const std::string source = "# version: 0.0.0\n" + helper_source + "\nfn main() {\n    return { s = slice_sigmas_by_strength(tensor::vector(" + vector_literal(plan) + ", dtype = \"f32\"), " + sbuf + ") }\n}\n";
        sd_dgl_result_t* result = nullptr;
        if (sd_dgl_run(ctx, source.c_str(), nullptr, 0, &result) != SD_STATUS_OK) {
            std::fprintf(stderr, "DGL run failed: %s\n", sd_get_last_error());
            return false;
        }
        const sd_tensor_t* t = sd_dgl_value_tensor(sd_dgl_value_field(sd_dgl_result_root(result), "s"));
        if (!t) {
            std::fprintf(stderr, "no tensor in the result\n");
            sd_dgl_result_free(result);
            return false;
        }
        const auto* data = static_cast<const float*>(sd_tensor_data(t));
        out.assign(data, data + sd_tensor_byte_size(t) / sizeof(float));
        sd_dgl_result_free(result);
        return true;
    }

    std::vector<float> expected_by_sigma(const std::vector<float>& plan, double strength) {
        size_t k = 0;
        for (size_t i = 0; i + 1 < plan.size(); ++i)
            if (double(plan[i]) >= strength)
                k = i;
        std::vector<float> out(plan.begin() + long(k), plan.end());
        out[0] = float(std::min(strength, double(plan[k])));
        return out;
    }

    std::vector<float> expected_by_steps(const std::vector<float>& plan, double strength) {
        const int steps    = int(plan.size()) - 1;
        const int retained = std::min(int(std::floor(steps * strength)) + 1, steps);
        return std::vector<float>(plan.begin() + (steps - retained), plan.end());
    }

    bool same(const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size())
            return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (std::fabs(a[i] - b[i]) > 1e-6f)
                return false;
        return true;
    }
}

int main() {
    std::vector<Plan> plans;
    DiscreteFlowDenoiser anima(3.f);
    plans.push_back({"anima (discrete, shift 3, 30 steps)", anima.get_sigmas(30, 0, DISCRETE_SCHEDULER, VERSION_ANIMA)});
    plans.push_back({"anima-turbo (discrete, shift 3, 8 steps)", anima.get_sigmas(8, 0, DISCRETE_SCHEDULER, VERSION_ANIMA)});
    DiscreteFlowDenoiser qwen;
    plans.push_back({"qwen-image-21 (flux, 40 steps, 1024x1024)", qwen.get_sigmas(40, 1024, FLUX_SCHEDULER, VERSION_QWEN_IMAGE_2_1)});
    plans.push_back({"qwen-image-21 (flux, 20 steps, 1024x1024)", qwen.get_sigmas(20, 1024, FLUX_SCHEDULER, VERSION_QWEN_IMAGE_2_1)});
    plans.push_back({"qwen-image-21-turbo (fixed 8 steps)", {1.0f, 0.978453f, 0.95418f, 0.926626f, 0.89508f, 0.845148f, 0.704534f, 0.414568f, 0.0f}});
    const std::vector<double> strengths = {0.001, 0.1, 0.2, 0.3, 0.5, 0.75, 0.999};

    sd_dgl_ctx_t* ctx = sd_dgl_ctx_create();
    if (!ctx) {
        std::fprintf(stderr, "no DGL context: %s\n", sd_get_last_error());
        return 1;
    }
    const std::string by_steps_source = helpers(false), by_sigma_source = helpers(true);
    int failures = 0, cases = 0;
    for (const auto& plan : plans) {
        std::printf("plan %s: %s\n", plan.name, vector_literal(plan.sigmas).c_str());
        for (const double strength : strengths) {
            std::vector<float> old_slice, new_slice;
            if (!run_helper(ctx, by_steps_source, plan.sigmas, strength, old_slice) || !run_helper(ctx, by_sigma_source, plan.sigmas, strength, new_slice)) {
                ++failures;
                continue;
            }
            cases += 2;
            const bool old_ok = same(old_slice, expected_by_steps(plan.sigmas, strength));
            const bool new_ok = same(new_slice, expected_by_sigma(plan.sigmas, strength)) && double(new_slice[0]) <= strength + 1e-6 && new_slice.size() >= 2;
            failures += !old_ok + !new_ok;
            std::printf("  strength %.3f  by steps: start %.4f, %zu steps%s  by sigma: start %.4f, %zu steps%s\n", strength, double(old_slice[0]), old_slice.size() - 1,
                        old_ok ? "" : " (UNEXPECTED)", double(new_slice[0]), new_slice.size() - 1, new_ok ? "" : " (UNEXPECTED)");
        }
    }
    sd_dgl_ctx_free(ctx);
    std::printf("strength-sigma-check: %d cases, %d failed\n", cases, failures);
    return failures ? 1 : 0;
}
