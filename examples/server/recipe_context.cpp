#include "recipe_context.h"

#include <set>
#include <stdexcept>
#include <string>

void apply_recipe_context(const nlohmann::json& settings, SDContextParams& params) {
    static const std::set<std::string> keys = {"vae_format", "model_args", "backend", "params_backend", "prediction", "zsnr"};
    if (!settings.is_object())
        throw std::runtime_error("expected an object");
    for (auto it = settings.begin(); it != settings.end(); ++it) {
        if (!keys.count(it.key()))
            throw std::runtime_error("unknown field: " + it.key());
    }
    if (settings.contains("vae_format")) {
        const auto format = settings.at("vae_format").get<std::string>();
        if (format != "auto" && format != "flux" && format != "sd3" && format != "flux2" && format != "wan")
            throw std::runtime_error("unknown vae_format");
        if (!params.vae_format)
            params.vae_format = format;
    }
    if (settings.contains("model_args")) {
        if (!params.model_args)
            params.model_args = settings.at("model_args").get<std::string>();
    }
    if (settings.contains("backend")) {
        if (!params.backend)
            params.backend = settings.at("backend").get<std::string>();
    }
    if (settings.contains("params_backend")) {
        if (!params.params_backend)
            params.params_backend = settings.at("params_backend").get<std::string>();
    }
    if (settings.contains("prediction")) {
        const auto prediction = settings.at("prediction").get<std::string>();
        if (!example_options::contains(example_options::predictions, prediction))
            throw std::runtime_error("unknown prediction");
        if (!params.prediction)
            params.prediction = prediction;
    }
    if (settings.contains("zsnr")) {
        const auto& value = settings.at("zsnr");
        if (!value.is_boolean())
            throw std::runtime_error("zsnr must be true or false");
        if (!params.zsnr)
            params.zsnr = value.get<bool>() ? "on" : "off";
    }
}
