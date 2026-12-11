# CUDA Conv2D Learning Path

This track adds a standalone, inspectable Conv2D implementation to the lab.
It complements rather than replaces the small examples in `00_cuda_basics/`:
the existing 1D convolution, the original 2D filter, and the warp-oriented
2x2 filter remain separate learning exercises.

## What maps from the ONNX Runtime project

| Source-project concept | Learning-lab implementation |
| --- | --- |
| General NCHW FP32 Conv2D semantics | `convolution/common/conv2d.hpp` and `conv2d_common.cpp` |
| One-output-element direct CUDA kernel | `convolution/direct/conv2d_direct.cu` |
| Guarded 3x3 shared-memory specialization | `convolution/shared_memory/conv2d_tiled.cu` |
| ONNX Runtime custom-op registration and CUDA stream handoff | Documented separately in `advanced/onnx_runtime_custom_ops/README.md` |
| ORT session/profile tests | Kept in the original `ort-cuda-custom-ops` project; not required to build this lab |

The lab kernels are standalone CUDA programs. They do not load ONNX Runtime,
and their timing results must not be interpreted as ONNX Runtime `session.run`
latency.

## Tensor layout and semantics

- Input `X`: NCHW, FP32, shape `[N, Cin, Hin, Win]`.
- Weights `W`: OIHW, FP32, shape `[Cout, Cin / groups, Kh, Kw]`.
- Optional bias: FP32 vector `[Cout]`.
- Groups are supported when `Cin` and `Cout` are divisible by `groups`.
- Padding is explicit: top, left, bottom, right. `auto_pad` is not supported.
- Stride and dilation are independently configurable for height and width.

The output dimensions are computed independently for each spatial axis:

```text
effective_kernel = dilation * (kernel - 1) + 1
output = floor((input + pad_begin + pad_end - effective_kernel) / stride) + 1
```

The CPU reference and direct CUDA kernel implement the same group-aware
indexing. Out-of-bounds input coordinates introduced by padding contribute
zero. The direct kernel assigns one CUDA thread to each output element and
supports arbitrary kernel dimensions, valid groups, explicit padding, stride,
dilation, and optional bias.

## Direct and tiled kernels

`conv2d_direct` is the general baseline. `conv2d_shared_memory` calls the
dispatcher: compatible configurations use the shared-memory tile; all others
fall back to the direct kernel.

The tiled specialization requires:

- 3x3 kernel, `groups=1`.
- Stride and dilation equal to 1.
- One pixel of symmetric padding on every side.
- At most 32 input channels and at least 4 output channels.
- Output height and width equal to input height and width.
- Shared memory no larger than 48 KiB and a valid grid-Z size.

One 8x8 CUDA thread block produces an 8x8 output region. For every input
channel, it stages the corresponding 10x10 patch (the output tile plus a
one-element halo on each edge) in shared memory. Neighboring output threads
reuse overlapping input values from that staged patch. Each thread keeps four
output-channel accumulators in registers.

```text
Input patch staged for one channel: 10 x 10
+--------------------------------------+
| halo | halo | halo | halo | halo ... |
|      3x3 neighborhoods for output     |
|      8x8 tile; one thread per pixel   |
+--------------------------------------+
                     -> 8 x 8 outputs

Across channels: stage one 10x10 patch per channel.
Across output channels: one block computes up to four channels.
```

The specialized kernel is a teaching optimization, not a general replacement
for vendor convolution libraries. In particular, it does not support grouped
convolution or non-unit stride/dilation; those cases take the direct fallback.

## Build, run, and test

Build from a Visual Studio 2022 Developer PowerShell (or another shell with
MSVC initialized, because `nvcc` needs `cl.exe` and the MSVC headers):

```powershell
cmake --build out/build/x64-Release --target conv2d_direct conv2d_shared_memory conv2d_tests conv2d_benchmark
ctest --test-dir out/build/x64-Release -C Release --output-on-failure
```

The demo executables use the target shape `[1, 4, 32, 32]` with weights
`[8, 4, 3, 3]`, bias, group 1, and one-pixel padding:

```powershell
.\out\build\x64-Release\convolution\conv2d_direct.exe
.\out\build\x64-Release\convolution\conv2d_shared_memory.exe
```

The correctness executable compares both the direct kernel and the
dispatcher-selected kernel against the CPU reference. Its matrix covers
asymmetric padding, stride, dilation, groups, depthwise convolution, optional
bias, 1x1 convolution, the tiled target, and direct fallbacks. Each result uses
`atol=2e-4` and `rtol=2e-4`.

## Further reading

- [Benchmark methodology and measured results](BENCHMARKING.md)
- [ONNX Runtime custom-operator handover](../advanced/onnx_runtime_custom_ops/README.md)
