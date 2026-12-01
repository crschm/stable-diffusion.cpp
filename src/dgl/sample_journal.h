#ifndef __SD_DGL_SAMPLE_JOURNAL_H__
#define __SD_DGL_SAMPLE_JOURNAL_H__

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/tensor.hpp"
#include "runtime/guidance.h"

namespace sd::dgl {
    // The model's predictions of a generation in the order its samplers asked for them (record), handed back in the same
    // order to a later generation of the same request (replay). Every sampler builds its state (x, its history of
    // predictions, the position of its noise stream) only from the seed, the schedule and these predictions, so a replay
    // brings each sampler to the step where the recording ended without the model computing those steps again; from there
    // the generation computes and records as usual. One journal per request: it spans every sampling pass of the request
    // in order. A replayed evaluation must match the recorded one (pass, solver index, sigma, a fingerprint of x): else the
    // replay throws and `mismatch()` is true, so a caller starts over instead of finishing a different image.
    class SampleJournal {
    public:
        struct Entry {
            int32_t pass        = 0;
            int32_t index       = 0;
            float sigma         = 0.f;
            bool completes_step = false;
            double x_mean       = 0.0;
            double x_rms        = 0.0;
            sd::guidance::GuiderOutput prediction;
        };

        // Reads a journal written by save(); false with `error` for bytes that are not one.
        bool load(const uint8_t* data, size_t size, std::string& error);
        std::vector<uint8_t> save() const;

        bool replaying() const { return next_ < loaded_; }
        sd::guidance::GuiderOutput replay(int pass, int index, float sigma, const Tensor<float>& x, bool completes_step);
        void record(int pass, int index, float sigma, const Tensor<float>& x, bool completes_step, const sd::guidance::GuiderOutput& prediction);

        // Completed sampling steps in the journal (recorded or loaded).
        int steps() const;
        // Completed steps handed back from a loaded journal so far.
        int replayed_steps() const { return replayed_steps_; }
        bool mismatch() const { return mismatch_; }
        size_t size() const { return entries_.size(); }

    private:
        std::vector<Entry> entries_;
        size_t loaded_      = 0;
        size_t next_        = 0;
        int replayed_steps_ = 0;
        bool mismatch_      = false;
    };
}  // namespace sd::dgl

#endif  // __SD_DGL_SAMPLE_JOURNAL_H__
