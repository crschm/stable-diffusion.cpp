# nnc-kernels

Two Metal kernel families of [libccv/nnc](https://github.com/liuliu/ccv) with
their source generators, extracted so they build without the ccv/nnc runtime:

- **NAInt8MatMul**: row-wise INT8 x INT8 -> INT32 matrix multiplication on the
  Neural Accelerators (GPU family Apple10, M5), with a fused per-row activation
  quantizer and an optional Hadamard-256 rotation (the ConvRot format), plus
  its small-M variant for up to 16 rows.
- **NAInt8Attention**: quantized scaled dot-product attention on the Neural
  Accelerators (forward, not causal): Q, K, softmax(QK) and V in INT8, Q and
  K optionally rotated with a Hadamard matrix per head.

Source: ccv commit `cd09222b490c7320ca9f8aaf24acc4c2f221a8d3` (2026-11-18),
the revision s4nnc `18f901c` pins.

## Files

Copied from ccv `lib/nnc/mfa/` into `lib/nnc/mfa/` (same relative paths, so
includes and future updates stay one-to-one). Unchanged except six files:
`kernels/NAInt8MatMulDescriptor.{hpp,cpp}`, `kernels/NAInt8MatMulKernel.{hpp,cpp}`
and `kernels/NAInt8MatMulKernelDescriptor.{hpp,cpp}` carry the additions
`outputFP16` and `sourceFP16` (F16 input and output of the matmul), marked
"sd.cpp fork addition" in the source:

| File | Role |
|---|---|
| `kernels/NAInt8MatMulDescriptor.{hpp,cpp}` | matmul execution descriptor, pipeline creation |
| `kernels/NAInt8MatMulKernelDescriptor.{hpp,cpp}` | tile and path selection (block size, SIMD groups, register operands, grouping) |
| `kernels/NAInt8MatMulKernel.{hpp,cpp}` | Metal source generator (quantizer and matmul) |
| `kernels/NAInt8MatMulSmallMDescriptor.{hpp,cpp}` | small-M descriptor, split-K and scratch layout |
| `kernels/NAInt8MatMulSmallMKernelDescriptor.{hpp,cpp}` | small-M kernel configuration |
| `kernels/NAInt8MatMulSmallMKernel.{hpp,cpp}` | small-M source generator |
| `kernels/NAInt8AttentionDescriptor.{hpp,cpp}` | attention descriptor, pipeline creation |
| `kernels/NAInt8AttentionKernelDescriptor.{hpp,cpp}` | attention kernel configuration |
| `kernels/NAInt8AttentionKernel.{hpp,cpp}` | attention source generator |
| `kernels/AttentionKernelType.hpp`, `kernels/AttentionOperand.hpp` | attention helper types |
| `kernels/CodeWriter.{hpp,cpp}` | template substitution for generated source |
| `kernels/GEMMOperandPrecision.hpp`, `kernels/DeviceProperties.hpp`, `kernels/PipelineValue.hpp`, `kernels/ShaderCache.hpp` | shared helpers, pipeline cache |
| `ccv_nnc_mfa_error.hpp`, `ccv_nnc_mfa_hash.hpp` | error macros, hashing |
| `Metal.cpp` | metal-cpp private implementation unit |
| `3rdparty/metal-cpp/Metal.hpp` | Apple metal-cpp (Apache-2.0) |
| `3rdparty/mlx/LICENSE`, `3rdparty/mlx/README` | MLX Steel origin of the register fragment layout (MIT) |

Not from ccv:

| File | Role |
|---|---|
| `lib/nnc/mfa/ccv_nnc_mfa.hpp` | replaces ccv's header of the same name: metal-cpp, error macros and shader cache only, without the ccv/nnc runtime |
| `include/nnc_kernels.h`, `src/nnc_kernels.cpp` | C interface: context, pipelines and dispatch plans; ports the Neural Accelerator branch of ccv's dispatcher `ccv_nnc_mfa_scaled_gemm.cpp` (small-M choice), the quantized forward branch of `ccv_nnc_mfa_attention.cpp` (scratch layout, Q/K/V quantization, K and V means, block mask, attention dispatch) and the GPU core query of `ccv_nnc_mfa.cpp` |
| `src/nnc_error.{hpp,cpp}` | replaces ccv's `ccv_nnc_mfa_error.cpp`: a failed precondition or Metal compile error is recorded for the calling thread instead of calling `__builtin_trap()`; the C interface refuses the call and names the cause (`nnck_context_last_error`) |
| `tests/nnck_selftest.cpp` | self-test: matmul against a CPU check, attention compile check |
| `CMakeLists.txt` | static library `nnc_kernels`, option `NNCK_BUILD_TESTS` |

Left out of the attention port: varlen sequences, attention sinks, a saved
logsumexp, causal masks, runtime R/C (ccv's `loadR`/`loadC` flags) and the
backward kernels' dispatch. Left out elsewhere: ccv's `Dispatch.{hpp,cpp}` (libdispatch wrapper, APSL, unused
here), the non-Neural-Accelerator INT8 path and the GEMM it falls back to,
and ccv's row partitioning of large FP16 matmuls on GPUs with at least 36
cores (the C interface has FP32 callers on a 10-core GPU in mind; with FP32 IO
the rule never applies).

## Licences

- ccv/nnc: BSD-3-Clause, Copyright (c) 2010, Liu Liu; full text and the
  third-party notices in `COPYING` (copied from ccv).
- Register fragment layout of NAInt8MatMul: derived from MLX Steel
  `gemm_nax.h`, MIT, Copyright Apple Inc.; `lib/nnc/mfa/3rdparty/mlx/`.
- metal-cpp: Apache-2.0, Copyright Apple Inc.; header notice in
  `lib/nnc/mfa/3rdparty/metal-cpp/Metal.hpp`, licence text in `COPYING`.

## Build and test

```
cmake -S third_party/nnc-kernels -B build-nnck -G Ninja -DCMAKE_BUILD_TYPE=Release -DNNCK_BUILD_TESTS=ON
ninja -C build-nnck && build-nnck/nnck_selftest
```

`nnck_selftest --time 20` adds median GPU times of the matmul. On a GPU without
Neural Accelerators the test prints SKIP.

## Licenses

- libccv/nnc: BSD-3-Clause, `COPYING`.
- Five of the copied files derive from Philip Turner's
  [metal-flash-attention](https://github.com/philipturner/metal-flash-attention)
  (MIT, `COPYING.mfa`), as they came into ccv: `ccv_nnc_mfa_error.hpp`,
  `ccv_nnc_mfa_hash.hpp`, `kernels/GEMMOperandPrecision.hpp`,
  `kernels/AttentionOperand.hpp`, `kernels/AttentionKernelType.hpp`.
- Apple metal-cpp: Apache-2.0 (`lib/nnc/mfa/3rdparty/metal-cpp`), MLX: MIT
  (`lib/nnc/mfa/3rdparty/mlx/LICENSE`).
