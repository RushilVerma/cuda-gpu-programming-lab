# CUDA GPU Programming Lab

A hands-on repository exploring GPU programming, parallel computing, and CUDA
kernel optimization. Kernels are written from scratch, then run inside real
neural network models to compare them with ONNX Runtime.

## Objectives

- Understand GPU architecture and CUDA execution.
- Implement parallel algorithms from scratch.
- Explore GPU memory hierarchy.
- Optimize CUDA kernels.
- Benchmark CPU vs GPU performance.
- Implement deep learning operators.
- Contribute a CUDA kernel to ONNX Runtime.

## Project Structure

```text
00_cuda_basics/
    hello_cuda/          print from GPU threads
    vector_add/          add two vectors
    vector_conv/         1D convolution
    vector_conv_2d/      2D convolution with a 2x2 filter, checked against the CPU
    vector_conv_warp/    faster version: warp-aligned blocks, constant memory, FMA
inference/               runs a kernel inside an ONNX model through ONNX Runtime
models/                  one folder per model (model files are not in git)
```

## Build and Run

You need an NVIDIA GPU, the CUDA Toolkit, Visual Studio 2022 and CMake 3.24 or
newer. From the repository root, in PowerShell:

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release
.\build\00_cuda_basics\vector_conv_warp\Release\vector_conv_warp.exe
```

The build targets RTX 30-series GPUs. For another GPU, change
`CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt`.

## Running a Kernel Inside a Model

The `vector_conv_warp` kernel can take over a 1x1 convolution layer in an ONNX
model, and a script checks that the output still matches.

1. Add a model to `models/`: [models/README.md](models/README.md)
2. Build once, then run any model by its folder name:
   [inference/README.md](inference/README.md)

## Model Run Times with the Custom Kernel

| Model | ONNX Runtime only | One layer on the custom kernel | Layer replaced |
|---|---|---|---|
| Inception v3 | 12 ms | 230 ms | 1x1, 64 channels in, 80 out |
| ResNet50 | 8 ms | 197 ms | 1x1, 64 channels in, 64 out |

Time per image on the hardware below, using a dog photo. The output matched
ONNX Runtime's for both models. The custom kernel is slower because it handles
one channel per launch.

## Tech Stack

- C++
- NVIDIA CUDA
- CMake
- Python and ONNX Runtime (for running the model)

## Test Hardware

- GPU: NVIDIA GeForce RTX 3050 Laptop GPU
- OS: Windows 11
- CUDA Toolkit: 13.5

## License

MIT. See [LICENSE.txt](LICENSE.txt).
