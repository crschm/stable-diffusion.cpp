#pragma once

#include <json.hpp>

#include "common/common.h"

// A recipe's `context` object into the context parameters: vae_format, model_args, backend, params_backend, prediction
// and zsnr. A value the server was started with wins (its command line option). Throws std::runtime_error for an unknown
// field, a value of the wrong type or an unknown value.
void apply_recipe_context(const nlohmann::json& settings, SDContextParams& params);
