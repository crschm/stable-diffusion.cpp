// Replaces ccv's lib/nnc/mfa/ccv_nnc_mfa_error.cpp in this extract. ccv's
// implementation prints the error and calls __builtin_trap(); a host
// application such as stable-diffusion.cpp would crash on a Metal compile
// error or a violated precondition. Here both record a message for the calling
// thread instead; the C interface (nnc_kernels.cpp) checks it after every
// kernel lookup and reports the failure, so the caller can fall back.
// The declarations stay those of ccv_nnc_mfa_error.hpp.
#include "nnc/mfa/ccv_nnc_mfa.hpp"
#include "nnc_error.hpp"

#include <cstring>
#include <string>

namespace {
    thread_local bool failed = false;
    thread_local std::string message;

    void record(const std::string& what, int line, const char* file_name, const char* function_name) {
        if (failed)
            return;  // keep the first cause
        failed  = true;
        const char* base = std::strrchr(file_name, '/');
        message          = what + " in " + function_name + " (" + (base ? base + 1 : file_name) + ":" + std::to_string(line) + ")";
    }
}

void nnck_error_clear() {
    failed = false;
    message.clear();
}

bool nnck_error_failed() {
    return failed;
}

const char* nnck_error_message() {
    return message.c_str();
}

void ccv::nnc::mfa::fatal_error(NS::Error* error, int line, const char* file_name, const char* function_name) {
    std::string what = "Metal error";
    if (error && error->localizedDescription())
        what += std::string(": ") + error->localizedDescription()->utf8String();
    record(what, line, file_name, function_name);
}

void ccv::nnc::mfa::precondition_failure(const char* message, int line, const char* file_name, const char* function_name) {
    record(std::string("precondition failed") + (message ? std::string(": ") + message : std::string()), line, file_name, function_name);
}
