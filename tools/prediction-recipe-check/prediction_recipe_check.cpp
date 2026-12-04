// Checks a recipe's context.prediction and context.zsnr (examples/server/recipe_context.cpp) and the zero terminal SNR
// sigmas (src/dgl/models/denoising_parameterization.cpp) without a model.
//
//   prediction-recipe-check       prints one line per case and exits 1 when a case fails
//
// Expected sigmas: ComfyUI's ModelSamplingDiscrete for the linear beta schedule 0.00085 to 0.012 over 1000 steps, with
// rescale_zero_terminal_snr_sigmas for zsnr (comfy/model_sampling.py), computed in float64 outside this program.

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "config.h"
#include "core/option_types.h"
#include "dgl/models/denoising_parameterization.h"
#include "recipe_context.h"

namespace {
    int failures = 0;

    void report(bool ok, const std::string& name) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", name.c_str());
        if (!ok)
            ++failures;
    }

    bool throws(const nlohmann::json& context) {
        SDContextParams params;
        try {
            apply_recipe_context(context, params);
        } catch (const std::exception&) {
            return true;
        }
        return false;
    }

    std::vector<float> sigmas(const std::vector<float>& alphas_cumprod) {
        std::vector<float> out;
        for (float a : alphas_cumprod)
            out.push_back(std::sqrt((1 - a) / a));
        return out;
    }

    void check_sigmas(const char* name, const std::vector<float>& got, const std::vector<std::pair<int, double>>& expected) {
        for (const auto& [index, value] : expected) {
            const double error = std::fabs(got[index] - value) / value;
            char line[160];
            std::snprintf(line, sizeof(line), "%s sigma[%d] = %.9g, expected %.9g (relative error %.2g)", name, index, double(got[index]), value, error);
            report(error < 1e-3, line);
        }
    }
}

int main() {
    {
        SDContextParams params;
        apply_recipe_context({{"prediction", "v"}, {"zsnr", true}}, params);
        report(params.prediction && *params.prediction == "v" && params.zsnr && *params.zsnr == "on", "context prediction v, zsnr true");
    }
    {
        SDContextParams params;
        apply_recipe_context({{"prediction", "eps"}, {"zsnr", false}}, params);
        report(params.prediction && *params.prediction == "eps" && params.zsnr && *params.zsnr == "off", "context prediction eps, zsnr false");
    }
    {
        SDContextParams params;
        apply_recipe_context({{"vae_format", "flux"}}, params);
        report(!params.prediction && !params.zsnr && params.vae_format && *params.vae_format == "flux", "context without prediction keeps auto");
    }
    {
        SDContextParams params;
        params.prediction = "edm_v";
        params.zsnr       = "off";
        apply_recipe_context({{"prediction", "v"}, {"zsnr", true}}, params);
        report(*params.prediction == "edm_v" && *params.zsnr == "off", "a command line value wins over the recipe");
    }
    report(throws({{"prediction", "velocity"}}), "unknown prediction is refused");
    report(throws({{"prediction", 1}}), "prediction of the wrong type is refused");
    report(throws({{"zsnr", "on"}}), "zsnr that is no boolean is refused");
    report(throws({{"sampler", "euler"}}), "unknown context field is refused");

    report(str_to_zsnr_mode("on") == ZSNR_ON && str_to_zsnr_mode("off") == ZSNR_OFF && str_to_zsnr_mode("auto") == ZSNR_MODE_COUNT &&
               str_to_zsnr_mode("yes") == ZSNR_MODE_COUNT,
           "zsnr option values");
    // without the setting nothing changes: the context's default is off, and off never takes the zero terminal SNR sigmas,
    // whatever tensors the model carries (a server update renders every model as before)
    {
        sd::ContextConfig config;
        report(config.zsnr == ZSNR_OFF && !sd::dgl::models::zero_terminal_snr_on(config.zsnr) &&
                   sd::dgl::models::zero_terminal_snr_on(ZSNR_ON),
               "zsnr is off unless asked for");
        SDContextParams params;
        apply_recipe_context({{"prediction", "v"}}, params);
        report(!params.zsnr, "a context with a prediction alone leaves zsnr unset (off)");
    }

    const auto alphas = sd::dgl::models::scaled_linear_alphas_cumprod();
    check_sigmas("plain", sigmas(alphas),
                 {{0, 0.029167158151720367}, {1, 0.04131441199678309}, {100, 0.3439312264488857}, {500, 1.6182788260186167},
                  {900, 8.346596614723838}, {990, 13.842598184465347}, {998, 14.526275689349738}, {999, 14.614641229333646}});
    check_sigmas("zsnr", sigmas(sd::dgl::models::zero_terminal_snr_alphas_cumprod(alphas)),
                 {{0, 0.029167158151720367}, {1, 0.04206756583188789}, {100, 0.3573502623620455}, {500, 1.7745574742873307},
                  {900, 18.351919271426066}, {990, 245.9545622503817}, {998, 2254.2379783370716}, {999, 4518.7636986558555}});

    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
