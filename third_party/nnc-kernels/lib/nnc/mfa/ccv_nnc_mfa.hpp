// Not part of ccv. Stand-in for ccv's lib/nnc/mfa/ccv_nnc_mfa.hpp in this
// extract: the copied kernel generators include "../ccv_nnc_mfa.hpp" only for
// metal-cpp, the error macros and the shader cache. ccv's full header pulls in
// the ccv/nnc runtime (context, command batches, every MFA command), which this
// extract does not carry.
#ifndef GUARD_ccv_nnc_mfa_hpp
#define GUARD_ccv_nnc_mfa_hpp

#include "nnc/mfa/3rdparty/metal-cpp/Metal.hpp"
#include "ccv_nnc_mfa_error.hpp"
#include "kernels/ShaderCache.hpp"

#endif
