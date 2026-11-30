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

Build and run from a Visual Studio 2022 Developer PowerShell:

```powershell
cmake --build out/build/x64-Release --target conv2d_direct conv2d_tests
ctest --test-dir out/build/x64-Release -C Release --output-on-failure
.\out\build\x64-Release\convolution\conv2d_direct.exe
```
