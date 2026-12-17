// Parallel sum reduction with shared memory.
//
// Goal: add up N numbers on the GPU. Each block adds up its own chunk of the
// input and writes ONE partial sum; the host adds the partial sums.
//
// Build + run (repo root):
//   cmake --build build --config Release --target vec_reduce
//   ./build/00_cuda_basics/vec_reduce/Release/vec_reduce.exe
//
// How the idea works
// ------------------
// One thread cannot add a million numbers quickly, but a block of threads can
// add its own chunk together by halving the work each round:
//
//   values:   [a0 a1 a2 a3 a4 a5 a6 a7]        8 threads, 8 values
//   round 1:  [a0+a4 a1+a5 a2+a6 a3+a7 ...]    threads 0-3 add; 4-7 sit idle
//   round 2:  [a0+a4+a2+a6  a1+a5+a3+a7 ...]   threads 0-1 add
//   round 3:  [total ...]                      thread 0 adds
//
// Every block ends with ONE partial sum. The host adds the partial sums.
//
// Reduce mean
// -----------
// The same kernel also computes means. A block can reduce a "segment" of any
// length (one image channel, say) and multiply its sum by a scale factor:
// scale = 1 gives a sum, scale = 1 / segmentLength gives the mean. That is
// exactly a global average pool, e.g. ResNet50's last feature map of
// 2048 channels x 7x7 pixels becomes 2048 means of 49 values each.

#include <iostream>
#include <vector>
#include <string>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << std::endl; \
        return 1; \
    } \
} while (0)

// Same idea for helpers that return the error instead of an int.
#define CUDA_TRY(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) return err_; \
} while (0)

// --------------------------------------------------
// GPU implementation
// --------------------------------------------------
//
// in      : N input floats in global memory
// partial : one output float per block (partial[blockIdx.x])
// N       : number of input elements
// segLen  : elements reduced by one block: block b reduces
//           in[b * segLen .. b * segLen + segLen), clipped to N.
//           segLen == blockDim.x is the plain "one chunk per block" sum.
// scale   : every result is multiplied by this: 1.0f for a sum,
//           1.0f / segLen for a mean.
//
// The launch gives you `blockDim.x` threads per block and
// blockDim.x * sizeof(float) bytes of dynamic shared memory (`sdata`).
//
__global__ void reduceSum(
    const float* in, float* partial, int N, int segLen, float scale
) {
    extern __shared__ float sdata[];

    const int start = blockIdx.x * segLen;
    const int end = min(start + segLen, N);

    // Each thread first adds up its share of the segment (a strided loop), so
    // a segment can be longer or shorter than the block. A thread with
    // nothing to add keeps 0, which does not change the sum.
    float sum = 0.0f;
    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        sum += in[i];
    }
    sdata[threadIdx.x] = sum;

    __syncthreads();

    for(int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if(threadIdx.x < stride) {
            sdata[threadIdx.x] += sdata[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
        partial[blockIdx.x] = sdata[0] * scale;
}

// --------------------------------------------------
// CPU reference implementation
// --------------------------------------------------

// C[b] = scale * sum of segment b of A: what each GPU block should produce.
static void reduceSumCPU(
    const std::vector<float>& A,
    std::vector<float>& C,
    int segLen,
    float scale
) {
    std::fill(C.begin(), C.end(), 0.0f);

    for (size_t i = 0; i < A.size(); i++)
        C[i / segLen] += A[i];

    for (float& c : C)
        c *= scale;
}

// --------------------------------------------------
// Test cases
// --------------------------------------------------
//
// Each test case builds an input, runs the kernel, and compares every
// block's partial sum with the CPU's. Small cases also print what each block
// did, so you can see the halving rounds your loop performs.

enum Pattern {
    ONES,         // 1, 1, 1, ...
    ZEROS,        // 0, 0, 0, ...
    COUNT_UP,     // 1, 2, 3, ...        (keep N small so sums stay exact)
    DIGITS,       // 0..9 repeating
    LAST_ONLY     // all 0 except the last element = 7 (catches bad padding)
};

struct TestCase {
    const char* name;
    int N;
    int threadsPerBlock;   // power of two
    Pattern pattern;
    bool trace;            // print per-block detail
    int segLen = 0;        // elements per block; 0 means threadsPerBlock
    bool mean = false;     // false: sum, true: mean of each segment
};

static float makeValue(Pattern pattern, int i, int N)
{
    switch (pattern) {
        case ONES:      return 1.0f;
        case ZEROS:     return 0.0f;
        case COUNT_UP:  return static_cast<float>(i + 1);
        case DIGITS:    return static_cast<float>(i % 10);
        case LAST_ONLY: return (i == N - 1) ? 7.0f : 0.0f;
    }
    return 0.0f;
}

// Mirrors the kernel on the CPU for one block and prints each round.
static void printTree(const std::vector<float>& A, int block, int threads)
{
    const int N = static_cast<int>(A.size());

    std::vector<float> s(threads);
    for (int t = 0; t < threads; t++) {
        int i = block * threads + t;
        s[t] = (i < N) ? A[i] : 0.0f;
    }

    auto show = [&](const std::string& label) {
        std::cout << std::setprecision(0);   // whole numbers in the trace
        std::cout << "      " << std::left << std::setw(11) << label << "[";
        for (int t = 0; t < threads; t++)
            std::cout << (t ? " " : "") << std::right << std::setw(3) << s[t];
        std::cout << " ]\n" << std::setprecision(6);
    };

    show("loaded");
    for (int stride = threads / 2; stride > 0; stride >>= 1) {
        for (int t = 0; t < stride; t++)
            s[t] += s[t + stride];
        show("stride " + std::to_string(stride));
    }
}

// Launches the kernel once untimed (the first launch pays startup costs that
// would make the timing look too slow), then once more under cudaEvent timing.
static cudaError_t launchTimed(
    const float* d_A, float* d_C, int N,
    int threads, int blocks, int segLen, float scale, float& ms
) {
    const size_t sharedBytes = threads * sizeof(float);   // 3rd launch arg

    reduceSum<<<blocks, threads, sharedBytes>>>(d_A, d_C, N, segLen, scale);
    CUDA_TRY(cudaGetLastError());
    CUDA_TRY(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_TRY(cudaEventCreate(&start));
    CUDA_TRY(cudaEventCreate(&stop));

    CUDA_TRY(cudaEventRecord(start));
    reduceSum<<<blocks, threads, sharedBytes>>>(d_A, d_C, N, segLen, scale);
    CUDA_TRY(cudaEventRecord(stop));
    CUDA_TRY(cudaEventSynchronize(stop));
    CUDA_TRY(cudaGetLastError());

    CUDA_TRY(cudaEventElapsedTime(&ms, start, stop));

    CUDA_TRY(cudaEventDestroy(start));
    CUDA_TRY(cudaEventDestroy(stop));
    return cudaSuccess;
}

// Returns 0 if the case passes, 1 if it fails (or CUDA errors out).
static int runTestCase(const TestCase& tc, int number)
{
    const int N = tc.N;
    const int threads = tc.threadsPerBlock;
    const int segLen = tc.segLen ? tc.segLen : threads;
    const float scale = tc.mean ? 1.0f / segLen : 1.0f;
    const int blocks = (N + segLen - 1) / segLen;

    std::vector<float> h_A(N);
    std::vector<float> h_C_CPU(blocks);
    // Poison value: a block that never writes its partial shows up as -1.
    std::vector<float> h_C_GPU(blocks, -1.0f);

    for (int i = 0; i < N; i++)
        h_A[i] = makeValue(tc.pattern, i, N);

    reduceSumCPU(h_A, h_C_CPU, segLen, scale);

    // --------------------------------------------------
    // GPU memory allocation
    // --------------------------------------------------

    float* d_A = nullptr;
    float* d_C = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, blocks * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), N * sizeof(float),
        cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_C, h_C_GPU.data(), blocks * sizeof(float),
        cudaMemcpyHostToDevice));

    // --------------------------------------------------
    // GPU run
    // --------------------------------------------------

    float gpuMilliseconds = 0.0f;
    CUDA_CHECK(launchTimed(d_A, d_C, N, threads, blocks, segLen, scale,
        gpuMilliseconds));

    CUDA_CHECK(cudaMemcpy(h_C_GPU.data(), d_C, blocks * sizeof(float),
        cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_C));

    // --------------------------------------------------
    // CPU vs GPU validation
    // --------------------------------------------------

    const float absoluteTolerance = 1e-4f;
    const float relativeTolerance = 1e-4f;

    float maxAbsoluteError = 0.0f;
    int mismatchCount = 0;
    double cpuTotal = 0.0;
    double gpuTotal = 0.0;

    for (int b = 0; b < blocks; b++) {

        float cpuValue = h_C_CPU[b];
        float gpuValue = h_C_GPU[b];

        cpuTotal += cpuValue;
        gpuTotal += gpuValue;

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

    std::cout << "\n########## TEST CASE " << number << ": "
              << tc.name << " ##########\n";

    std::cout << "\n========== CONFIGURATION ==========\n";
    std::cout << "Operation        : " << (tc.mean ? "mean" : "sum") << '\n';
    std::cout << "Input size       : " << N << '\n';
    std::cout << "Elements per block: " << segLen << '\n';
    std::cout << "Threads per block: " << threads << '\n';
    std::cout << "Blocks           : " << blocks
              << (N % segLen ? "  (last block partly empty)" : "") << '\n';

    // One launch on a tiny input only measures launch overhead, so only
    // print the time for the larger cases.
    if (N >= (1 << 16)) {
        const double gbPerSec =
            (N * sizeof(float)) / (gpuMilliseconds * 1e-3) / 1e9;

        std::cout << "\n========== PERFORMANCE ==========\n";
        std::cout << "GPU time         : " << gpuMilliseconds << " ms\n";
        std::cout << "GPU bandwidth    : " << gbPerSec << " GB/s\n";
    }

    std::cout << "\n========== VALIDATION ==========\n";
    std::cout << "CPU total        : " << cpuTotal << '\n';
    std::cout << "GPU total        : " << gpuTotal << '\n';
    std::cout << "Total blocks     : " << blocks << '\n';
    std::cout << "Mismatches       : " << mismatchCount << '\n';
    std::cout << "Maximum error    : " << maxAbsoluteError << '\n';

    std::cout << (mismatchCount == 0
        ? "VALIDATION PASSED\n"
        : "VALIDATION FAILED\n");

    if (tc.trace) {
        std::cout << "\n========== BLOCK DETAIL ==========\n";

        for (int b = 0; b < blocks; b++) {
            const bool ok = std::abs(h_C_GPU[b] - h_C_CPU[b]) <=
                absoluteTolerance + relativeTolerance * std::abs(h_C_CPU[b]);

            std::cout << std::setprecision(tc.mean ? 4 : 0)
                      << "block " << b << ": expected " << h_C_CPU[b]
                      << ", GPU wrote " << h_C_GPU[b]
                      << (ok ? "  ok" : "  <-- WRONG") << '\n'
                      << std::setprecision(6);

            if (threads <= 8)
                printTree(h_A, b, threads);
        }
    }

    return mismatchCount == 0 ? 0 : 1;
}

// --------------------------------------------------
// Main
// --------------------------------------------------

int main()
{
    const TestCase cases[] = {
        { "one block, 1..8",                     8,       8,   COUNT_UP,  true  },
        { "three blocks, last one partly empty", 20,      8,   COUNT_UP,  true  },
        { "single element",                      1,       32,  ONES,      true  },
        { "N not a multiple of block size",      1000,    256, COUNT_UP,  true  },
        { "all zeros",                           4096,    256, ZEROS,     false },
        { "only the last element is non-zero",   1000,    256, LAST_ONLY, true  },
        { "all ones, exact block multiple",      1 << 16, 256, ONES,      false },
        { "1M elements, digits 0..9",            1 << 20, 256, DIGITS,    false },
        { "1M + 1 elements",                     (1 << 20) + 1, 256, DIGITS, false },

        // Segments longer than the block: each thread adds several elements.
        { "sum, 3 segments of 1000, 128 threads", 3000, 128, COUNT_UP,  false, 1000 },

        // Reduce mean (scale = 1 / segment length)
        { "mean, 4 channels of 7x7",             4 * 49,  64, COUNT_UP,  true,  49, true },
        { "mean, 3 segments of 1000, 128 threads", 3000,  128, COUNT_UP, true, 1000, true },
        { "mean of all ones is 1",           2048 * 49, 64, ONES,    false, 49, true },
        { "mean, ResNet50 pool: 2048 x 7x7",     2048 * 49, 64, DIGITS,  false, 49, true },
        { "mean, Inception v3 pool: 2048 x 8x8", 2048 * 64, 64, DIGITS,  false, 64, true },
    };

    int failed = 0;
    int number = 1;

    for (const TestCase& tc : cases)
        failed += runTestCase(tc, number++);

    std::cout << "\n==============================\n"
              << (failed == 0 ? "ALL TEST CASES PASSED\n"
                              : "SOME TEST CASES FAILED\n")
              << "==============================\n";

    // ----------------------------------------------
    // Ideas to try next:
    //  1. (done) Time it with cudaEvent_t. Next: average over many runs.
    //  2. Add the partial sums on the GPU too, instead of on the CPU
    //     (a second kernel launch, or atomicAdd).
    //     (The mean cases already finish on the GPU: one block per channel.)
    //  3. Let each thread load TWO elements before the tree starts.
    //  4. Replace the last 32 threads' loop with __shfl_down_sync
    //     (warp shuffle), which needs no shared memory or __syncthreads.
    // ----------------------------------------------

    return failed == 0 ? 0 : 1;
}
