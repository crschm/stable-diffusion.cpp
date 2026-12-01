// Checks the sample journal (src/dgl/sample_journal.h) against every k-diffusion sampler without a model: a run that
// stops after step k and goes on from its saved journal must end in the same latent as a run without the stop, and the
// model must be asked only for the steps after k. The "model" is a fixed smooth function of x and sigma, so any
// difference comes from the sampler's own state (its history, its noise stream) and not from the predictions.
//
//   sample-journal-check            all samplers, flow and non-flow schedules, a stop after steps 1, 3 and 7 of 8
//
// Prints one line per case and exits 1 when a case differs.

#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "dgl/sample_journal.h"
#include "runtime/denoiser.hpp"

namespace {
    struct Stop : std::exception {};

    sd::guidance::GuiderOutput fake_model(const sd::Tensor<float>& x, float sigma) {
        sd::guidance::GuiderOutput out;
        std::vector<float> pred(x.values().size()), uncond(x.values().size());
        for (size_t i = 0; i < pred.size(); ++i) {
            const float v = x.values()[i];
            pred[i]       = 0.6f * v / (1.f + sigma) + 0.1f * std::sin(0.37f * float(i) + sigma);
            uncond[i]     = 0.5f * v / (1.f + sigma);
        }
        out.pred        = sd::Tensor<float>(x.shape(), std::move(pred));
        out.pred_uncond = sd::Tensor<float>(x.shape(), std::move(uncond));
        return out;
    }

    std::vector<float> schedule(bool flow, int steps) {
        std::vector<float> s;
        for (int i = 0; i <= steps; ++i) {
            const float t = 1.f - float(i) / float(steps);
            s.push_back(flow ? t : (t > 0.f ? 0.03f + 14.6f * t * t : 0.f));
        }
        return s;
    }

    sd::Tensor<float> start_latent() {
        auto rng = std::make_shared<PhiloxRNG>(7);
        return sd::Tensor<float>::randn({8, 8, 4, 1}, rng);
    }

    struct Result {
        sd::Tensor<float> x;
        int evaluations = 0;
        int completed   = 0;
    };

    // One run of `method`. `journal` records every evaluation (and replays what it holds first); `stop_after` > 0 ends
    // the run after that many completed steps, like a suspend.
    Result run(sample_method_t method, bool flow, int steps, sd::dgl::SampleJournal* journal, int stop_after) {
        Result r;
        const auto sigmas = schedule(flow, steps);
        auto rng          = std::make_shared<PhiloxRNG>(42);
        denoise_cb_t model = [&](const sd::Tensor<float>& x, float sigma, int index) {
            const bool completes = index > 0;
            if (journal && journal->replaying()) {
                auto p = journal->replay(1, index, sigma, x, completes);
                r.completed += completes ? 1 : 0;
                return p;
            }
            auto p = fake_model(x, sigma);
            ++r.evaluations;
            if (journal)
                journal->record(1, index, sigma, x, completes, p);
            r.completed += completes ? 1 : 0;
            if (stop_after > 0 && completes && r.completed >= stop_after)
                throw Stop();
            return p;
        };
        r.x = sample_k_diffusion(method, model, start_latent(), sigmas, rng, 1.f, flow, "");
        return r;
    }

    float max_difference(const sd::Tensor<float>& a, const sd::Tensor<float>& b) {
        if (a.values().size() != b.values().size())
            return INFINITY;
        float m = 0.f;
        for (size_t i = 0; i < a.values().size(); ++i)
            m = std::max(m, std::abs(a.values()[i] - b.values()[i]));
        return m;
    }
}  // namespace

int main() {
    const int steps = 8;
    int failures = 0, cases = 0;
    for (int m = 0; m < SAMPLE_METHOD_COUNT; ++m) {
        const auto method = static_cast<sample_method_t>(m);
        for (bool flow : {true, false}) {
            const auto reference = run(method, flow, steps, nullptr, 0);
            if (reference.x.empty()) {
                std::printf("%-16s %-8s skipped (no result without a model of its kind)\n", sd_sample_method_name(method), flow ? "flow" : "eps");
                continue;
            }
            for (int stop : {1, 3, 7}) {
                ++cases;
                sd::dgl::SampleJournal first;
                bool stopped = false;
                try {
                    run(method, flow, steps, &first, stop);
                } catch (const Stop&) {
                    stopped = true;
                }
                const auto bytes = first.save();
                sd::dgl::SampleJournal loaded;
                std::string why;
                if (!stopped || !loaded.load(bytes.data(), bytes.size(), why)) {
                    std::printf("%-16s %-8s stop %d: FAIL (%s)\n", sd_sample_method_name(method), flow ? "flow" : "eps", stop,
                                stopped ? why.c_str() : "the run did not stop");
                    ++failures;
                    continue;
                }
                Result resumed;
                std::string error;
                try {
                    resumed = run(method, flow, steps, &loaded, 0);
                } catch (const std::exception& e) {
                    error = e.what();
                }
                const float diff     = error.empty() ? max_difference(reference.x, resumed.x) : INFINITY;
                const int computed   = resumed.evaluations;
                const int expected   = reference.evaluations - static_cast<int>(first.size());
                const bool ok        = error.empty() && diff == 0.f && computed == expected && loaded.replayed_steps() == stop;
                std::printf("%-16s %-8s stop %d: %s (max difference %g, evaluations %d of %d computed after the resume, %d steps replayed, %zu bytes)%s%s\n",
                            sd_sample_method_name(method), flow ? "flow" : "eps", stop, ok ? "ok" : "FAIL", diff, computed,
                            reference.evaluations, loaded.replayed_steps(), bytes.size(), error.empty() ? "" : ": ", error.c_str());
                failures += ok ? 0 : 1;
            }
        }
    }
    // a journal of another request: the first replayed evaluation differs, the replay throws instead of going on
    {
        sd::dgl::SampleJournal first;
        try {
            run(EULER_SAMPLE_METHOD, true, steps, &first, 3);
        } catch (const Stop&) {
        }
        const auto bytes = first.save();
        sd::dgl::SampleJournal loaded;
        std::string why;
        loaded.load(bytes.data(), bytes.size(), why);
        bool threw = false;
        try {
            run(EULER_SAMPLE_METHOD, true, steps + 2, &loaded, 0);  // another schedule
        } catch (const std::runtime_error&) {
            threw = true;
        }
        ++cases;
        std::printf("mismatch            other schedule: %s\n", threw && loaded.mismatch() ? "ok (refused)" : "FAIL (replayed)");
        failures += threw && loaded.mismatch() ? 0 : 1;
        auto cut = bytes;
        cut.resize(cut.size() / 2);
        sd::dgl::SampleJournal broken;
        ++cases;
        const bool refused = !broken.load(cut.data(), cut.size(), why);
        std::printf("mismatch            cut bytes: %s\n", refused ? "ok (refused)" : "FAIL (loaded)");
        failures += refused ? 0 : 1;
    }
    std::printf("%d of %d cases ok\n", cases - failures, cases);
    return failures == 0 ? 0 : 1;
}
