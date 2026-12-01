#include "dgl/sample_journal.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace sd::dgl {
    namespace {
        constexpr char kMagic[4]     = {'S', 'D', 'J', '1'};
        constexpr uint32_t kMaxRank  = 8;
        constexpr int kPredictions   = 5;

        sd::Tensor<float>* field(sd::guidance::GuiderOutput& p, int k) {
            switch (k) {
                case 0:
                    return &p.pred;
                case 1:
                    return &p.pred_cond;
                case 2:
                    return &p.pred_uncond;
                case 3:
                    return &p.pred_img_cond;
                default:
                    return &p.pred_skip_layer;
            }
        }

        const sd::Tensor<float>* field(const sd::guidance::GuiderOutput& p, int k) {
            return field(const_cast<sd::guidance::GuiderOutput&>(p), k);
        }

        template <typename T>
        void put(std::vector<uint8_t>& out, const T& value) {
            const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
            out.insert(out.end(), bytes, bytes + sizeof(T));
        }

        struct Reader {
            const uint8_t* data;
            size_t size;
            size_t at = 0;

            template <typename T>
            bool get(T& value) {
                if (size - at < sizeof(T))
                    return false;
                std::memcpy(&value, data + at, sizeof(T));
                at += sizeof(T);
                return true;
            }

            bool bytes(void* to, size_t n) {
                if (size - at < n)
                    return false;
                std::memcpy(to, data + at, n);
                at += n;
                return true;
            }
        };

        // Mean and root mean square of x: a fingerprint that tells a replayed x from the recorded one when the inputs
        // differ, while summation order on the CPU keeps it stable for equal inputs.
        void fingerprint(const sd::Tensor<float>& x, double& mean, double& rms) {
            double sum = 0.0, squares = 0.0;
            for (float v : x.values()) {
                sum += v;
                squares += double(v) * double(v);
            }
            const double n = x.values().empty() ? 1.0 : double(x.values().size());
            mean           = sum / n;
            rms            = std::sqrt(squares / n);
        }
    }  // namespace

    bool SampleJournal::load(const uint8_t* data, size_t size, std::string& error) {
        Reader in{data, size};
        char magic[4];
        uint32_t count = 0;
        if (!in.bytes(magic, sizeof(magic)) || std::memcmp(magic, kMagic, sizeof(magic)) != 0 || !in.get(count)) {
            error = "not a sample journal";
            return false;
        }
        std::vector<Entry> entries;
        entries.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            Entry e;
            uint8_t completes = 0;
            if (!in.get(e.pass) || !in.get(e.index) || !in.get(e.sigma) || !in.get(completes) || !in.get(e.x_mean) || !in.get(e.x_rms)) {
                error = "sample journal ends inside an entry";
                return false;
            }
            e.completes_step = completes != 0;
            for (int k = 0; k < kPredictions; ++k) {
                uint8_t present = 0;
                if (!in.get(present)) {
                    error = "sample journal ends inside an entry";
                    return false;
                }
                if (!present)
                    continue;
                uint32_t rank = 0;
                if (!in.get(rank) || rank == 0 || rank > kMaxRank) {
                    error = "sample journal has a tensor of unreadable rank";
                    return false;
                }
                std::vector<int64_t> shape(rank);
                uint64_t numel = 1;
                for (auto& dim : shape) {
                    if (!in.get(dim) || dim <= 0 || uint64_t(dim) > (size >> 2)) {
                        error = "sample journal has a tensor of unreadable shape";
                        return false;
                    }
                    // checked before the product, so it cannot wrap: a tensor never holds more values than the bytes left
                    if (numel > ((size - in.at) >> 2) / uint64_t(dim)) {
                        error = "sample journal has a tensor larger than its bytes";
                        return false;
                    }
                    numel *= uint64_t(dim);
                }
                std::vector<float> values(numel);
                if (!in.bytes(values.data(), numel * sizeof(float))) {
                    error = "sample journal ends inside a tensor";
                    return false;
                }
                *field(e.prediction, k) = sd::Tensor<float>(std::move(shape), std::move(values));
            }
            entries.push_back(std::move(e));
        }
        if (in.at != size) {
            error = "sample journal has bytes after its last entry";
            return false;
        }
        entries_        = std::move(entries);
        loaded_         = entries_.size();
        next_           = 0;
        replayed_steps_ = 0;
        mismatch_       = false;
        return true;
    }

    std::vector<uint8_t> SampleJournal::save() const {
        std::vector<uint8_t> out(kMagic, kMagic + sizeof(kMagic));
        put(out, uint32_t(entries_.size()));
        for (const auto& e : entries_) {
            put(out, e.pass);
            put(out, e.index);
            put(out, e.sigma);
            put(out, uint8_t(e.completes_step ? 1 : 0));
            put(out, e.x_mean);
            put(out, e.x_rms);
            for (int k = 0; k < kPredictions; ++k) {
                const auto* t = field(e.prediction, k);
                put(out, uint8_t(t->empty() ? 0 : 1));
                if (t->empty())
                    continue;
                put(out, uint32_t(t->shape().size()));
                for (auto dim : t->shape())
                    put(out, int64_t(dim));
                const auto* bytes = reinterpret_cast<const uint8_t*>(t->data());
                out.insert(out.end(), bytes, bytes + size_t(t->numel()) * sizeof(float));
            }
        }
        return out;
    }

    sd::guidance::GuiderOutput SampleJournal::replay(int pass, int index, float sigma, const Tensor<float>& x, bool completes_step) {
        const auto& e = entries_.at(next_);
        double mean = 0.0, rms = 0.0;
        fingerprint(x, mean, rms);
        // Equal inputs replay to the same x on the CPU; the tolerance only absorbs a slightly different start latent (a VAE
        // encode on the GPU), never a different request or schedule.
        const double scale = std::max(std::abs(e.x_rms), 1e-6);
        const bool same    = e.pass == pass && e.index == index && e.sigma == sigma && e.completes_step == completes_step &&
                          std::abs(rms - e.x_rms) <= 1e-3 * scale && std::abs(mean - e.x_mean) <= 1e-3 * scale;
        if (!same) {
            mismatch_ = true;
            throw std::runtime_error("resume state does not match this generation at evaluation " + std::to_string(next_ + 1) +
                                     " (pass " + std::to_string(pass) + ", step " + std::to_string(std::abs(index)) + ")");
        }
        ++next_;
        if (completes_step)
            ++replayed_steps_;
        return e.prediction;
    }

    void SampleJournal::record(int pass, int index, float sigma, const Tensor<float>& x, bool completes_step, const sd::guidance::GuiderOutput& prediction) {
        Entry e;
        e.pass           = pass;
        e.index          = index;
        e.sigma          = sigma;
        e.completes_step = completes_step;
        fingerprint(x, e.x_mean, e.x_rms);
        e.prediction = prediction;
        entries_.push_back(std::move(e));
    }

    int SampleJournal::steps() const {
        int n = 0;
        for (const auto& e : entries_)
            n += e.completes_step ? 1 : 0;
        return n;
    }
}  // namespace sd::dgl
