
# CUDA GPU Programming Lab

A hands-on repository exploring GPU programming,
parallel computing, and CUDA kernel optimization.

## Objectives

- Understand GPU architecture and CUDA execution.
- Implement parallel algorithms from scratch.
- Explore GPU memory hierarchy.
- Optimize CUDA kernels.
- Benchmark CPU vs GPU performance.
- Implement deep learning operators.

## Tech Stack

- C++
- NVIDIA CUDA
- CMake
- Python (for benchmarking)

## Project Structure

```text
00_cuda_basics/
    hello_cuda/
    vector_add/
    vector_conv/
    vector_conv_2d/
    vector_conv_warp/
convolution/
    direct/
    shared_memory/
    tests/
    benchmark/
advanced/
    onnx_runtime_custom_ops/
docs/
```

## Test Hardware

- GPU: NVIDIA RTX
- OS: Windows 11

## Conv2D learning modules

The new standalone `convolution/` track builds on the small existing CUDA
examples without replacing them. `conv2d_direct` is a general NCHW FP32
direct kernel with OIHW weights, optional bias, groups, explicit padding,
stride, and dilation. `conv2d_shared_memory` dispatches eligible 3x3,
group-1, stride/dilation-1 cases through an 8x8 shared-memory tile; unsupported
configurations use the direct kernel. The specialization requires symmetric
one-pixel padding, `Cin <= 32`, `Cout >= 4`, and output spatial dimensions
matching the input.

The correctness suite compares both paths against a CPU reference, including
grouped/depthwise, asymmetric-padding, dilation, stride, no-bias, and 1x1
cases. Build and run from a VS 2022 Developer PowerShell:

```powershell
cmake --build out/build/x64-Release --target conv2d_direct conv2d_shared_memory conv2d_tests conv2d_benchmark
ctest --test-dir out/build/x64-Release -C Release --output-on-failure
```

Across three RTX 3050 Laptop GPU captures, target-case kernel-event times
varied from 0.017594–0.029661 ms (direct) and 0.015933–0.022612 ms (tiled);
transfer-inclusive results changed direction, so a target-case improvement is
not established. Batch-2 and medium cases favored tiling in all three captures.
These are preliminary results, not a general cuDNN performance claim.

For the exact measurement scopes, full matrix, raw CSV, and optimization
limitations, see [the benchmark report](docs/BENCHMARKING.md). The implementation
and supported workload are described in the
[Conv2D learning guide](docs/CONVOLUTION_LEARNING_PATH.md). The optional
[ONNX Runtime custom-op module](advanced/onnx_runtime_custom_ops/README.md)
documents the separate project without adding ORT dependencies to this lab.
