
#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <iomanip>

#define FILTER_SIZE 2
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

// Filter stored in GPU constant memory
__constant__ float c_filter[4];

// --------------------------------------------------
// Optimized GPU implementation
// --------------------------------------------------

__global__ void conv2d2x2(
    const float* __restrict__ A,
    float* __restrict__ C,
    int N,
    int outputSize
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < outputSize && y < outputSize) {

        int idx = y * N + x;

        // Load 2x2 input window
        float a00 = A[idx];
        float a01 = A[idx + 1];
        float a10 = A[idx + N];
        float a11 = A[idx + N + 1];

        // Unrolled convolution using FMA
        float sum = 0.0f;

        sum = fmaf(a00, c_filter[0], sum);
        sum = fmaf(a01, c_filter[1], sum);
        sum = fmaf(a10, c_filter[2], sum);
        sum = fmaf(a11, c_filter[3], sum);

        C[y * outputSize + x] = sum;
    }
}

// --------------------------------------------------
// CPU reference implementation
// --------------------------------------------------

void conv2d2x2CPU(
    const std::vector<float>& A,
    const std::vector<float>& B,
    std::vector<float>& C,
    int N,
    int outputSize
) {
    for (int y = 0; y < outputSize; y++) {
        for (int x = 0; x < outputSize; x++) {

            int idx = y * N + x;

            float sum = 0.0f;

            sum += A[idx] * B[0];
            sum += A[idx + 1] * B[1];
            sum += A[idx + N] * B[2];
            sum += A[idx + N + 1] * B[3];

            C[y * outputSize + x] = sum;
        }
    }
}

// --------------------------------------------------
// Main
// --------------------------------------------------

int main()
{
    const int N = 2048;
    const int outputSize = N - FILTER_SIZE + 1;

    const size_t inputCount = size_t(N) * N;
    const size_t outputCount = size_t(outputSize) * outputSize;

    std::vector<float> h_A(inputCount);
    std::vector<float> h_B(4);

    std::vector<float> h_C_GPU(outputCount);
    std::vector<float> h_C_CPU(outputCount);

    // Initialize input
    for (size_t i = 0; i < inputCount; i++)
        h_A[i] = static_cast<float>(i % 100);

    h_B = { 1.0f, 2.0f, 3.0f, 4.0f };

    // --------------------------------------------------
    // CPU benchmark
    // --------------------------------------------------

    constexpr int CPU_RUNS = 3;

    auto cpuStart = std::chrono::steady_clock::now();

    for (int i = 0; i < CPU_RUNS; i++) {
        conv2d2x2CPU(h_A, h_B, h_C_CPU, N, outputSize);
    }

    auto cpuEnd = std::chrono::steady_clock::now();

    double cpuMilliseconds =
        std::chrono::duration<double, std::milli>(
            cpuEnd - cpuStart
        ).count() / CPU_RUNS;

    // --------------------------------------------------
    // GPU memory allocation
    // --------------------------------------------------

    float* d_A = nullptr;
    float* d_C = nullptr;

    CUDA_CHECK(cudaMalloc(
        &d_A, inputCount * sizeof(float)
    ));

    CUDA_CHECK(cudaMalloc(
        &d_C, outputCount * sizeof(float)
    ));

    CUDA_CHECK(cudaMemcpy(
        d_A,
        h_A.data(),
        inputCount * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpyToSymbol(
        c_filter,
        h_B.data(),
        4 * sizeof(float)
    ));

    // --------------------------------------------------
    // Kernel configuration
    // --------------------------------------------------

    // 32 adjacent X threads per warp
    dim3 threadsPerBlock(32, 8);

    dim3 blocks(
        (outputSize + threadsPerBlock.x - 1)
        / threadsPerBlock.x,
        (outputSize + threadsPerBlock.y - 1)
        / threadsPerBlock.y
    );

    // --------------------------------------------------
    // Warm-up
    // --------------------------------------------------

    for (int i = 0; i < WARMUP_RUNS; i++) {

        conv2d2x2 << <blocks, threadsPerBlock >> > (
            d_A, d_C, N, outputSize
            );

        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    // --------------------------------------------------
    // GPU benchmark
    // --------------------------------------------------

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    for (int i = 0; i < BENCHMARK_RUNS; i++) {

        conv2d2x2 << <blocks, threadsPerBlock >> > (
            d_A, d_C, N, outputSize
            );
    }

    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float totalGpuMilliseconds = 0.0f;

    CUDA_CHECK(cudaEventElapsedTime(
        &totalGpuMilliseconds,
        start,
        stop
    ));

    float gpuMilliseconds =
        totalGpuMilliseconds / BENCHMARK_RUNS;

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    // --------------------------------------------------
    // Copy GPU result
    // --------------------------------------------------

    CUDA_CHECK(cudaMemcpy(
        h_C_GPU.data(),
        d_C,
        outputCount * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    // --------------------------------------------------
    // CPU vs GPU validation
    // --------------------------------------------------

    const float absoluteTolerance = 1e-4f;
    const float relativeTolerance = 1e-4f;

    float maxAbsoluteError = 0.0f;
    int mismatchCount = 0;

    for (size_t i = 0; i < outputCount; i++) {

        float cpuValue = h_C_CPU[i];
        float gpuValue = h_C_GPU[i];

        float error = std::abs(cpuValue - gpuValue);

        if (std::isfinite(error))
            maxAbsoluteError = std::max(maxAbsoluteError, error);

        float tolerance =
            absoluteTolerance +
            relativeTolerance * std::abs(cpuValue);

        if (!std::isfinite(cpuValue) ||
            !std::isfinite(gpuValue) ||
            error > tolerance) {

            mismatchCount++;
        }
    }

    // --------------------------------------------------
    // Results
    // --------------------------------------------------

    std::cout << std::fixed << std::setprecision(6);

    std::cout << "\n========== CONFIGURATION ==========\n";
    std::cout << "Input size       : " << N << " x " << N << '\n';
    std::cout << "Filter size      : 2 x 2\n";
    std::cout << "Output size      : "
        << outputSize << " x " << outputSize << '\n';
    std::cout << "Block dimensions : 32 x 8\n";
    std::cout << "Threads per block: 256\n";

    std::cout << "\n========== PERFORMANCE ==========\n";
    std::cout << "CPU average      : " << cpuMilliseconds << " ms\n";
    std::cout << "GPU average      : " << gpuMilliseconds << " ms\n";
    std::cout << "GPU speedup      : "
        << cpuMilliseconds / gpuMilliseconds << "x\n";

    std::cout << "\n========== VALIDATION ==========\n";
    std::cout << "Total elements   : " << outputCount << '\n';
    std::cout << "Mismatches       : " << mismatchCount << '\n';
    std::cout << "Maximum error    : " << maxAbsoluteError << '\n';

    std::cout << (mismatchCount == 0
        ? "VALIDATION PASSED\n"
        : "VALIDATION FAILED\n");

    // Output sample
    std::cout << "\n========== GPU OUTPUT SAMPLE ==========\n";

    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            std::cout << std::setw(10)
                << h_C_GPU[y * outputSize + x];
        }
        std::cout << '\n';
    }

    // Cleanup
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_C));

    return mismatchCount == 0 ? 0 : 1;
}
