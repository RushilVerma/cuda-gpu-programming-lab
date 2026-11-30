# Standalone CUDA Conv2D Baseline

This module implements a general NCHW FP32 convolution without ONNX Runtime
dependencies. Inputs use NCHW layout, weights use OIHW layout, and an optional
FP32 bias is applied per output channel. The direct kernel supports groups,
explicit padding, stride, and dilation.

## Thread-to-output mapping

The direct CUDA kernel flattens `[N, Cout, Hout, Wout]` into a linear output
index. One thread decodes that index to a batch, output channel, and output
pixel, then accumulates the corresponding group-local input and weight values.
Out-of-bounds input coordinates are skipped, which implements zero padding.

```text
thread index -> (batch, output channel, output y, output x)
             -> grouped Cin x Kh x Kw multiply-accumulate
             -> one output element
```

For each axis:

```text
effective_kernel = dilation * (kernel - 1) + 1
output = floor((input + pad_begin + pad_end - effective_kernel) / stride) + 1
```

The CPU implementation in `common/conv2d_common.cpp` is the correctness
reference. The test target covers bias and no-bias operation, groups including
depthwise, asymmetric explicit padding, stride, dilation, and 1x1 kernels.
Results are checked using `atol=2e-4` and `rtol=2e-4`.

## Shared-memory specialization

`conv2d_shared_memory` uses a dispatcher with the direct kernel as fallback.
The specialization is limited to 3x3, group-1 convolution with unit stride
and dilation, one-pixel symmetric padding, at most 32 input channels, at least
4 output channels, and output dimensions matching the input. It also checks
shared-memory and grid-Z limits before launching.

An 8x8 block stages a 10x10 input patch per channel. The extra one-pixel halo
provides the border values required by the 3x3 neighborhoods of the 8x8 output
tile. Threads cooperatively load the patch, synchronize with
`__syncthreads()`, then reuse staged values across neighboring output pixels.
Each thread holds four output-channel accumulators in registers.

This reduces repeated global input loads for this constrained workload. It is
not a universal optimization: unsupported cases, including grouped or
strided/dilated convolutions, use the direct kernel.

Build and run from a Visual Studio 2022 Developer PowerShell:

```powershell
cmake --build out/build/x64-Release --target conv2d_direct conv2d_shared_memory conv2d_tests conv2d_benchmark
ctest --test-dir out/build/x64-Release -C Release --output-on-failure
.\out\build\x64-Release\convolution\conv2d_direct.exe
.\out\build\x64-Release\convolution\conv2d_shared_memory.exe
```
