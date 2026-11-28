// Optional GPU timing of the extension command buffers (INT8 linear, nnc
// attention, RoPE and the MPSGraph conv2d). SD_METAL_NNC_TIMING=1 adds a completion handler to each
// command buffer an extension op submits and sums GPUEndTime - GPUStartTime
// per kind; every 5 s of wall time one cumulative line goes to the log:
//   sd.cpp Metal ext timing: t=<epoch s> linear n=<count> gpu=<s> attention n=<count> gpu=<s> rope n=<count> gpu=<s> conv2d n=<count> gpu=<s>
// A reader takes two lines inside a sampling window and divides the GPU
// seconds by the wall seconds between them to get the share of the step the
// GPU spent in these kernels (the rest is ggml's graph work and gaps).
#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sys/time.h>

namespace sd_metal_timing {

    enum Kind { LINEAR = 0, ATTENTION = 1, ROPE = 2, CONV2D = 3, KINDS = 4 };

    struct State {
        bool enabled = false;
        std::mutex lock;
        uint64_t count[KINDS] = {};
        double gpu[KINDS]     = {};
        double last_log       = 0;
    };

    inline State& state() {
        static State* s = [] {
            auto* st         = new State();
            const char* flag = std::getenv("SD_METAL_NNC_TIMING");
            st->enabled      = flag && std::strcmp(flag, "0") != 0;
            return st;
        }();
        return *s;
    }

    inline double epoch_seconds() {
        timeval tv;
        gettimeofday(&tv, nullptr);
        return double(tv.tv_sec) + double(tv.tv_usec) * 1e-6;
    }

    // Call before the command buffer is committed.
    inline void observe(id<MTLCommandBuffer> command, Kind kind) {
        if (!state().enabled)
            return;
        [command addCompletedHandler:^(id<MTLCommandBuffer> done) {
            const double seconds = done.GPUEndTime - done.GPUStartTime;
            State& s             = state();
            std::lock_guard<std::mutex> guard(s.lock);
            s.count[kind] += 1;
            if (seconds > 0)
                s.gpu[kind] += seconds;
            const double now = epoch_seconds();
            if (now - s.last_log >= 5.0) {
                s.last_log = now;
                NSLog(@"sd.cpp Metal ext timing: t=%.3f linear n=%llu gpu=%.4f attention n=%llu gpu=%.4f rope n=%llu gpu=%.4f conv2d n=%llu gpu=%.4f", now,
                      (unsigned long long)s.count[LINEAR], s.gpu[LINEAR], (unsigned long long)s.count[ATTENTION],
                      s.gpu[ATTENTION], (unsigned long long)s.count[ROPE], s.gpu[ROPE],
                      (unsigned long long)s.count[CONV2D], s.gpu[CONV2D]);
            }
        }];
    }

}  // namespace sd_metal_timing
