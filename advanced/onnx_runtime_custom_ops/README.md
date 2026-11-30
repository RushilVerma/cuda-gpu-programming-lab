# Advanced: ONNX Runtime CUDA Custom Operators

This optional module documents the separate `ort-cuda-custom-ops` project. It
is intentionally outside the standalone CUDA build so that the learning lab
does not acquire an ONNX Runtime dependency.

## Existing implementation

The source project has two registered operators in the `Redemtion` domain:

- `Redemtion::Scale`, a simple CUDA stream and registration example.
- `Redemtion::Conv2D`, a standalone NCHW FP32 convolution custom operator.

The operators are registered by the custom-op DLL and identify
`CUDAExecutionProvider` as their execution provider. The kernel wrapper gets
the current stream from `Ort::KernelContext::GetGPUComputeStream()` and passes
it to the CUDA launch. This lets ONNX Runtime order the custom kernel with
neighboring CUDA EP work without introducing an explicit device-wide sync.

The Conv2D operator supports OIHW weights, optional `[Cout]` bias, groups,
explicit pads, strides, and dilations. `auto_pad` is not implemented. Its
general direct CUDA kernel handles supported cases; a guarded shared-memory
specialization handles compatible 3x3 workloads and otherwise falls back to
the direct kernel.

## Learning sequence

1. Build and validate the standalone CUDA direct kernel and tiled
   specialization in this repository.
2. Read the ORT wrapper to understand attribute validation, tensor shape
   checks, custom-op registration, and CUDA stream interoperability.
3. Use the source project's Python tests to compare the custom operator with
   standard ONNX Runtime CUDA Conv and inspect provider assignment.
4. Keep model integration separate until standalone correctness is established.

The source project's custom Conv2D was validated against ONNX Runtime CUDA Conv
for a correctness matrix. The reported Phase 4 target case
`X=[1,4,32,32]`, `W=[8,4,3,3]` matched exactly. Historical host-observed
`session.run` medians are recorded in the source project documentation; they
are distinct from the kernel-event and transfer-inclusive timings in this lab.
The custom Conv2D has not been integrated into the Inception-v3 graph.

## Dependencies and boundaries

The separate source project targets ONNX Runtime GPU 1.30.0 and requires its
Windows SDK headers/library and the CUDA Toolkit. Its current CMake build
produces a Windows DLL. The learning lab's `convolution` targets need only
CUDA Toolkit, CMake, and a working MSVC toolchain.

Do not copy the ORT wrapper into a standalone CUDA example or infer kernel
performance from profile event counts. Provider traces establish where a node
ran; Nsight Compute is still needed for GPU-level occupancy, memory, and
register analysis.
