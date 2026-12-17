// Multi-channel 1x1 convolution: weights in global memory vs constant memory.
// Everything (kernels, launch wrappers, demo) is in this one file.
// Every variant is checked against a CPU reference and timed.

#include <iostream>
#include <iomanip>
#include <vector>
#include <functional>
#include <cuda_runtime.h>


#define WARMUP_RUNS 10
#define BENCHMARK_RUNS 100

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << std::endl; \
        return 1; \
    } \
} while (0)

// --------------------------------------------------
// Multi-channel 1x1 convolution (NCHW layout):
//
//   out[n][o][p] = bias[o] + sum over i of in[n][i][p] * w[o][i]
//
// in : [batch, Cin,  size, size]
// out: [batch, Cout, size, size]
// w  : [Cout, Cin]   bias: [Cout]
//
// Constant memory is 64 KB, so the weights must fit:
//   Cout * Cin <= CONV1X1_MAX_WEIGHTS and Cout <= CONV1X1_MAX_BIAS.
// (Inception v3 64->80 is 5120 floats, ResNet50 64->64 is 4096.)
// --------------------------------------------------

constexpr int CONV1X1_MAX_WEIGHTS = 16000;
constexpr int CONV1X1_MAX_BIAS = 256;

// Output channels each thread computes in the tiled variant (v3).
constexpr int CONV1X1_OC_TILE = 8;

// Weights and bias in GPU constant memory.
//
// Constant memory is cached and is fastest when every thread of a warp reads
// the SAME address (one broadcast). That is exactly the access pattern here:
// the weight index depends only on the output channel (blockIdx.y) and the
// input-channel loop variable, never on the thread, so a whole warp reads one
// weight at a time.
__constant__ float c_weights[CONV1X1_MAX_WEIGHTS];
__constant__ float c_bias[CONV1X1_MAX_BIAS];

// One thread = one pixel for OC output channels.
//   blockIdx.x/threadIdx.x : pixel (coalesced reads of the input)
//   blockIdx.y             : group of OC output channels
//   blockIdx.z             : image in the batch
template <bool UseConst, int OC>
__global__ void conv1x1Kernel(
    const float* __restrict__ in,
    const float* __restrict__ w,      // used only when !UseConst
    const float* __restrict__ bias,   // used only when !UseConst
    float* __restrict__ out,
    int Cin,
    int Cout,
    int P                             // pixels per channel (size * size)
) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= P) return;

    const int n = blockIdx.z;
    const int o0 = blockIdx.y * OC;

    float acc[OC];
#pragma unroll
    for (int j = 0; j < OC; j++) {
        const int o = o0 + j;
        acc[j] = (o < Cout) ? (UseConst ? c_bias[o] : bias[o]) : 0.0f;
    }

    const float* inPtr = in + size_t(n) * Cin * P + p;

    for (int i = 0; i < Cin; i++) {
        const float x = inPtr[size_t(i) * P];

#pragma unroll
        for (int j = 0; j < OC; j++) {
            const int o = o0 + j;
            if (o < Cout) {
                const float wt = UseConst ? c_weights[o * Cin + i]
                                          : w[o * Cin + i];
                acc[j] = fmaf(x, wt, acc[j]);
            }
        }
    }

    float* outPtr = out + size_t(n) * Cout * P + p;

#pragma unroll
    for (int j = 0; j < OC; j++) {
        const int o = o0 + j;
        if (o < Cout)
            outPtr[size_t(o) * P] = acc[j];
    }
}

// --------------------------------------------------
// Host-side wrappers
// --------------------------------------------------

cudaError_t setConv1x1Weights(
    const float* h_weights, const float* h_bias, int Cin, int Cout
) {
    if (Cin <= 0 || Cout <= 0 ||
        Cout * Cin > CONV1X1_MAX_WEIGHTS ||
        Cout > CONV1X1_MAX_BIAS) {
        return cudaErrorInvalidValue;
    }

    cudaError_t err = cudaMemcpyToSymbol(
        c_weights, h_weights, size_t(Cout) * Cin * sizeof(float));
    if (err != cudaSuccess) return err;

    return cudaMemcpyToSymbol(c_bias, h_bias, size_t(Cout) * sizeof(float));
}

template <bool UseConst, int OC>
static void launch(
    const float* d_in, const float* d_w, const float* d_b, float* d_out,
    int batch, int Cin, int Cout, int size
) {
    const int P = size * size;
    const int threads = 128;

    dim3 blocks(
        (P + threads - 1) / threads,
        (Cout + OC - 1) / OC,
        batch
    );

    conv1x1Kernel<UseConst, OC><<<blocks, threads>>>(
        d_in, d_w, d_b, d_out, Cin, Cout, P);
}

void launchConv1x1Global(
    const float* d_in, const float* d_weights, const float* d_bias,
    float* d_out, int batch, int Cin, int Cout, int size
) {
    launch<false, 1>(d_in, d_weights, d_bias, d_out, batch, Cin, Cout, size);
}

void launchConv1x1Const(
    const float* d_in, float* d_out, int batch, int Cin, int Cout, int size
) {
    launch<true, 1>(d_in, nullptr, nullptr, d_out, batch, Cin, Cout, size);
}

void launchConv1x1ConstTiled(
    const float* d_in, float* d_out, int batch, int Cin, int Cout, int size
) {
    launch<true, CONV1X1_OC_TILE>(
        d_in, nullptr, nullptr, d_out, batch, Cin, Cout, size);
}

// --------------------------------------------------
// Benchmark + demo
// --------------------------------------------------

// Average GPU time of `launch` in ms (warm-up first). Returns -1 on error.
static float benchmarkGpu(const std::function<void()>& launch)
{
    for (int i = 0; i < WARMUP_RUNS; i++)
        launch();
    if (cudaGetLastError() != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess)
        return -1.0f;

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    for (int i = 0; i < BENCHMARK_RUNS; i++)
        launch();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float total = 0.0f;
    cudaEventElapsedTime(&total, start, stop);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return (cudaGetLastError() == cudaSuccess)
        ? total / BENCHMARK_RUNS : -1.0f;
}

int main()
{
    // Inception v3 layer shape (1x1, 64 -> 80), batched so the GPU has
    // enough work to time.
    const int batch = 8;
    const int Cin = 64;
    const int Cout = 80;
    const int size = 73;
    const int P = size * size;

    const size_t inCount = size_t(batch) * Cin * P;
    const size_t outCount = size_t(batch) * Cout * P;

    std::vector<float> h_in(inCount), h_w(size_t(Cout) * Cin), h_b(Cout);
    std::vector<float> h_ref(outCount), h_out(outCount);

    // Small multiples of 1/8 so every sum is exact in float: the GPU result
    // must then match the CPU result bit for bit.
    for (size_t i = 0; i < inCount; i++)
        h_in[i] = static_cast<float>(int(i % 13) - 6) * 0.25f;
    for (size_t i = 0; i < h_w.size(); i++)
        h_w[i] = static_cast<float>(int(i % 7) - 3) * 0.125f;
    for (int o = 0; o < Cout; o++)
        h_b[o] = static_cast<float>(o % 5);

    // CPU reference
    for (int n = 0; n < batch; n++)
        for (int o = 0; o < Cout; o++)
            for (int p = 0; p < P; p++) {
                float sum = h_b[o];
                for (int i = 0; i < Cin; i++)
                    sum += h_in[(size_t(n) * Cin + i) * P + p] * h_w[o * Cin + i];
                h_ref[(size_t(n) * Cout + o) * P + p] = sum;
            }

    float *d_in = nullptr, *d_w = nullptr, *d_b = nullptr, *d_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_in, inCount * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, outCount * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), inCount * sizeof(float),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(setConv1x1Weights(h_w.data(), h_b.data(), Cin, Cout));

    struct Variant {
        const char* name;
        std::function<void()> launch;
    };

    const Variant variants[] = {
        { "v1 weights in global memory", [&] {
            launchConv1x1Global(d_in, d_w, d_b, d_out, batch, Cin, Cout, size); } },
        { "v2 weights in constant memory", [&] {
            launchConv1x1Const(d_in, d_out, batch, Cin, Cout, size); } },
        { "v3 constant + 8 out channels/thread", [&] {
            launchConv1x1ConstTiled(d_in, d_out, batch, Cin, Cout, size); } },
    };

    // Minimum bytes that must move: read input + weights, write output.
    const double bytes =
        double(inCount + h_w.size() + h_b.size() + outCount) * sizeof(float);

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "Batch " << batch << ", " << Cin << " -> " << Cout
              << " channels, " << size << " x " << size << " pixels\n";
    std::cout << "Weights: " << h_w.size() * sizeof(float) / 1024.0
              << " KB (constant memory limit is 64 KB)\n\n";
    std::cout << std::left << std::setw(40) << "Variant"
              << std::right << std::setw(10) << "ms"
              << std::setw(10) << "GB/s"
              << std::setw(10) << "speedup"
              << std::setw(12) << "mismatches" << '\n';

    int totalMismatches = 0;
    float baselineMs = 0.0f;

    for (const Variant& v : variants) {
        CUDA_CHECK(cudaMemset(d_out, 0, outCount * sizeof(float)));

        v.launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, outCount * sizeof(float),
            cudaMemcpyDeviceToHost));

        int mismatches = 0;
        for (size_t i = 0; i < outCount; i++)
            if (h_out[i] != h_ref[i]) mismatches++;
        totalMismatches += mismatches;

        float ms = benchmarkGpu(v.launch);
        if (ms < 0.0f) {
            std::cerr << "Benchmark failed for " << v.name << '\n';
            return 1;
        }
        if (baselineMs == 0.0f) baselineMs = ms;

        std::cout << std::left << std::setw(40) << v.name
                  << std::right << std::setw(10) << ms
                  << std::setw(10) << bytes / (ms * 1e-3) / 1e9
                  << std::setw(9) << baselineMs / ms << 'x'
                  << std::setw(12) << mismatches << '\n';
    }

    std::cout << (totalMismatches == 0
        ? "\nVALIDATION PASSED\n"
        : "\nVALIDATION FAILED\n");

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_out));

    return totalMismatches == 0 ? 0 : 1;
}
