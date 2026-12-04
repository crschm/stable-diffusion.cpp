#ifndef __SD_DGL_MODELS_DENOISING_PARAMETERIZATION_H__
#define __SD_DGL_MODELS_DENOISING_PARAMETERIZATION_H__

#include <memory>
#include <vector>

#include <model.h>

#include "core/option_types.h"
#include "core/tensor.hpp"

struct Denoiser;

namespace sd::dgl::models {
    // `alphas_cumprod` rescaled to zero terminal SNR as ComfyUI's rescale_zero_terminal_snr_sigmas (model_sampling.py) does:
    // sqrt(alphas_cumprod) shifted so the last is zero and scaled so the first keeps its value, the last then set to
    // 4.8973451890853435e-08 so its sigma stays finite.
    std::vector<float> zero_terminal_snr_alphas_cumprod(const std::vector<float>& alphas_cumprod);

    // Whether a parameterization takes the zero terminal SNR sigmas: only when asked for (`ZSNR_ON`), never from the
    // model's tensors.
    inline bool zero_terminal_snr_on(zsnr_mode_t mode) { return mode == ZSNR_ON; }

    // The discrete alphas_cumprod of the SD 1.x / SDXL scaled linear beta schedule (0.00085 to 0.012).
    std::vector<float> scaled_linear_alphas_cumprod();

    class DenoisingParameterization {
        SDVersion version_;
        prediction_t prediction_;
        float default_flow_shift_;
        std::shared_ptr<Denoiser> denoiser_;
        std::shared_ptr<Denoiser> (*copy_)(const Denoiser&) = nullptr;

    public:
        DenoisingParameterization(SDVersion version, prediction_t prediction, const String2TensorStorage& tensors, const std::vector<float>& alphas_cumprod, bool zero_terminal_snr = false);
        prediction_t prediction() const { return prediction_; }
        Denoiser* native() const { return denoiser_.get(); }
        bool is_flow() const;
        bool compatible_noise(const DenoisingParameterization& other) const;
        bool compatible_forward(const DenoisingParameterization& other) const;
        bool compatible_scalings(const DenoisingParameterization& other) const;
        float timestep(float sigma) const;
        std::vector<float> scalings(float sigma) const;
        std::shared_ptr<Denoiser> schedule(float flow_shift, int sequence_length = 0) const;
        float schedule_sigma(double t, float flow_shift, int sequence_length) const;
        Tensor<float> add_noise(float sigma, const Tensor<float>& noise, const Tensor<float>& base) const;
        Tensor<float> finish(float sigma, const Tensor<float>& latent) const;
    };
}

#endif  // __SD_DGL_MODELS_DENOISING_PARAMETERIZATION_H__
