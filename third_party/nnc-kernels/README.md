# nnc-kernels

Two Metal kernels from [libccv/nnc](https://github.com/liuliu/ccv), taken out of ccv so that sd.cpp can use them without the rest of the ccv runtime. Both run only on GPUs with Neural Accelerators (GPU family Apple10, the M5). On any other GPU the C interface returns no context and sd.cpp keeps its own Metal path.

- **NAInt8MatMul**: INT8 x INT8 matrix multiplication with INT32 accumulation. It quantizes the activations per row on the fly and can apply a Hadamard-256 rotation first (the ConvRot weight format). A separate variant handles matrices with up to 16 rows.
- **NAInt8Attention**: scaled dot-product attention (forward only, no causal mask) with Q, K, softmax(QK) and V in INT8; Q and K can be rotated with a Hadamard matrix per head.

## Where the code comes from

Copied from ccv commit `cd09222b490c7320ca9f8aaf24acc4c2f221a8d3` (2026-11-18) into `lib/nnc/mfa/`, keeping ccv's relative paths so that later ccv changes can be compared file by file.

Six of the copied files are changed. They add F16 input and output to the matmul (`sourceFP16`, `outputFP16`), and every change is marked `sd.cpp fork addition` in the source:

- `kernels/NAInt8MatMulDescriptor.{hpp,cpp}`
- `kernels/NAInt8MatMulKernel.{hpp,cpp}`
- `kernels/NAInt8MatMulKernelDescriptor.{hpp,cpp}`

New files, not from ccv:

- `include/nnc_kernels.h`, `src/nnc_kernels.cpp`: a small C interface (context, pipelines, dispatch). It ports the parts of ccv's dispatchers that pick and launch these two kernels.
- `lib/nnc/mfa/ccv_nnc_mfa.hpp`: replaces ccv's header of the same name with only what the kernels need.
- `src/nnc_error.{hpp,cpp}`: a failed check or Metal compile error is reported to the caller (`nnck_context_last_error`) instead of stopping the process.
- `tests/nnck_selftest.cpp`: checks the matmul against the CPU and that the attention kernel compiles.
- `CMakeLists.txt`: static library `nnc_kernels`.

Not taken over from ccv: variable-length sequences, attention sinks, causal masks and the backward pass of the attention; ccv's INT8 path for GPUs without Neural Accelerators; ccv's libdispatch wrapper.

## Licences

- libccv/nnc: BSD-3-Clause, Copyright (c) 2010, Liu Liu. Full text and ccv's third-party notices in `COPYING`.
- metal-flash-attention by Philip Turner: MIT, `COPYING.mfa`. Five of the copied files come from it via ccv: `ccv_nnc_mfa_error.hpp`, `ccv_nnc_mfa_hash.hpp`, `kernels/GEMMOperandPrecision.hpp`, `kernels/AttentionOperand.hpp`, `kernels/AttentionKernelType.hpp`.
- MLX: MIT, Copyright Apple Inc. The register layout of NAInt8MatMul derives from MLX Steel `gemm_nax.h`; notice in `lib/nnc/mfa/3rdparty/mlx/`.
- metal-cpp: Apache-2.0, Copyright Apple Inc. Notice in `lib/nnc/mfa/3rdparty/metal-cpp/Metal.hpp`, licence text in `COPYING`.

## Build and test

```
cmake -S third_party/nnc-kernels -B build-nnck -G Ninja -DCMAKE_BUILD_TYPE=Release -DNNCK_BUILD_TESTS=ON
ninja -C build-nnck && build-nnck/nnck_selftest
```

`nnck_selftest --time 20` also prints median GPU times of the matmul. On a GPU without Neural Accelerators the test prints SKIP.
