# Conv2D Benchmarking

## Method and timing scopes

The benchmark uses Release builds and deterministic FP32 inputs. The measured
workloads cover the shared-memory specialization, its direct fallback, grouped
convolution, and 1x1 convolution. The target case is:

```text
X = [1, 4, 32, 32]
W = [8, 4, 3, 3]
groups = 1, stride = 1, dilation = 1, pads = [1, 1, 1, 1]
```

For each workload the program checks the dispatched CUDA result against the
CPU reference before timing. The correctness suite separately checks both
direct and dispatched outputs against that reference at `atol=2e-4`,
`rtol=2e-4`.

The benchmark uses 20 GPU warm-up launches, 500 launches per CUDA-event timing
sample, 40 host-observed measurements per GPU variant and transfer direction,
and 5 CPU-reference measurements after one CPU warm-up. Direct and dispatched
host-observed runs alternate order. The CPU timing is the median wall-clock
time for the single-threaded reference, including its output-vector allocation.

The timing columns mean different things:

- **Kernel event**: average elapsed CUDA-event time per kernel launch. Inputs,
  weights, bias, and output buffers are already resident/allocated on the GPU.
  Host-to-device and device-to-host copies are excluded.
- **H2D only**: median host wall-clock time to copy input, weights, and bias
  into preallocated device buffers.
- **D2H only**: median host wall-clock time to copy the output from a
  preallocated device buffer.
- **H2D + kernel + D2H**: median host wall-clock time for synchronous input
  copies, kernel launch and device synchronization, and output copy. Device
  buffers are preallocated; allocation and CPU validation are excluded.
- **CPU reference**: median time for the naive single-threaded CPU reference.
  This is a learning baseline, not a tuned CPU library comparison.

Therefore, CPU-reference and CUDA-event figures are not equivalent end-to-end
measurements. The host-observed GPU number includes transfers but still excludes
device allocation. None of these standalone timings are ONNX Runtime
`session.run` latency or isolated Nsight kernel profiling.

## Recorded environment

- Windows 11 x64, Visual Studio 2022, CMake 4.5.1.
- NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6.
- NVIDIA driver 617.42.
- CUDA Toolkit / `nvcc` 13.5.37; the CUDA runtime and driver API report version
  13.4 (`13040`).
- Release build configured for CUDA architecture 86.

The raw captures are in [`conv2d_benchmark.csv`](../convolution/results/conv2d_benchmark.csv).
Three captures used the same build and workload matrix. Timing varies with GPU
clocks, thermals, background load, and host scheduling.

## Results from the recorded run

Times are milliseconds. “Dispatch” is the optimized entry point: it uses the
tiled kernel only for eligible cases and otherwise calls the direct kernel.
The tables give the min-max range across three captures; they are not pooled
session-run samples.

| Workload | Selected path | CPU reference median | Direct kernel event | Dispatch kernel event |
| --- | --- | ---: | ---: | ---: |
| Target 1x4x32x32, 8x4x3x3 | Shared memory | 0.7392–1.1370 | 0.017594–0.029661 | 0.015933–0.022612 |
| Batch 2, 8x32x32, 16 outputs | Shared memory | 6.3401–8.0830 | 0.055802–0.067543 | 0.021842–0.031504 |
| 1x8x64x64, 16 outputs | Shared memory | 11.7609–15.9536 | 0.085731–0.097681 | 0.029575–0.031093 |
| Stride-2 3x3 | Direct fallback | 2.8568–4.6506 | 0.024685–0.031117 | 0.026477–0.036381 |
| Grouped 3x3 | Direct fallback | 11.4275–12.5687 | 0.089909–0.096233 | 0.092381–0.097993 |
| 1x1 pointwise | Direct fallback | 9.7863–12.2344 | 0.082956–0.104380 | 0.083415–0.098245 |

| Workload | H2D only | D2H only | Direct H2D+kernel+D2H | Dispatch H2D+kernel+D2H |
| --- | ---: | ---: | ---: | ---: |
| Target 1x4x32x32, 8x4x3x3 | 0.048550–0.069900 | 0.018350–0.029550 | 0.09440–0.12390 | 0.10180–0.11775 |
| Batch 2, 8x32x32, 16 outputs | 0.049100–0.075000 | 0.049100–0.057300 | 0.15585–0.20970 | 0.13785–0.17755 |
| 1x8x64x64, 16 outputs | 0.058750–0.085250 | 0.080950–0.084950 | 0.24860–0.25655 | 0.20505–0.21235 |
| Stride-2 3x3 | 0.057550–0.073900 | 0.025250–0.033050 | 0.12355–0.15935 | 0.12330–0.16110 |
| Grouped 3x3 | 0.098450–0.108900 | 0.145950–0.176400 | 0.35615–0.37875 | 0.35520–0.36830 |
| 1x1 pointwise | 0.093900–0.105100 | 0.140350–0.148150 | 0.33600–0.34910 | 0.34080–0.34540 |

The target workload did **not** show a consistent host-observed improvement:
the direct and tiled kernel-event ranges overlap, while the transfer-inclusive
ranges change direction across captures. The batch-2 and medium tiled cases
were faster in all three captures, but this remains a limited workload matrix,
not evidence of a universal speed advantage.

Fallback cases showed mixed small differences even though both entry points
execute the direct kernel. Treat those differences as run-to-run timing noise,
not as evidence of optimization. These results establish a useful
workload-specific experiment only; they do not establish a general advantage
over cuDNN or other vendor libraries.

## Interpreting the earlier ONNX Runtime measurements

The separate `ort-cuda-custom-ops` project measured host-observed
`session.run` latency for its custom Conv2D versus ONNX Runtime CUDA Conv. Its
recorded target-case medians were approximately 0.196–0.201 ms versus
0.239–0.261 ms, with exact output agreement reported for that case. Those
numbers include ONNX Runtime execution overhead and are not directly comparable
to the CUDA-event kernel times or transfer-inclusive standalone CUDA timings
above.

No Nsight Compute profiling has been performed. Occupancy, memory throughput,
bank conflicts, achieved coalescing, and register pressure remain unmeasured.
