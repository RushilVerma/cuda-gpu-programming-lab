#include <iostream>
#include <vector>
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>

#define FILTER_SIZE 2

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) \
                  << " at line " << __LINE__ << std::endl; \
        return 1; \
    } \
} while (0)

// --------------------------------------------------
// GPU implementation
// --------------------------------------------------

__global__ void vectorConv2d(
	const float* A,
	const float* B,
	float* C,
	int N
) {
	int tid_x = blockIdx.x * blockDim.x + threadIdx.x;
	int tid_y = blockIdx.y * blockDim.y + threadIdx.y;
	const int outputSize = N - FILTER_SIZE + 1;

	if (tid_x < outputSize && tid_y < outputSize) {
		float sum = 0.0f;
		for (int i = 0; i < FILTER_SIZE ; i++) {
			for (int j = 0; j < FILTER_SIZE; j++) {
				sum += A[(j + tid_y) * N + i + tid_x] * B[j * FILTER_SIZE + i];
			}
		}
		C[tid_y * outputSize + tid_x] = sum;
	}
}

// --------------------------------------------------
// CPU reference implementation
// --------------------------------------------------

void vectorConv2dCPU(
	const std::vector<float>& A,
	const std::vector<float>& B,
	std::vector<float>& C,
	int N,
	int outputSize
) {
	for (int y = 0; y < outputSize; y++) {
		for (int x = 0; x < outputSize; x++) {

			float sum = 0.0f;

			for (int i = 0; i < FILTER_SIZE; i++) {
				for (int j = 0; j < FILTER_SIZE; j++) {
					sum += A[(y + j) * N + x + i]
						* B[j * FILTER_SIZE + i];
				}
			}

			C[y * outputSize + x] = sum;
		}
	}
}

int main()
{
	const int N = 2048;
	const int outputSize = N - FILTER_SIZE + 1;

	std::vector<float> h_A(N * N);
	std::vector<float> h_B(FILTER_SIZE * FILTER_SIZE);

	std::vector<float> h_C(outputSize * outputSize);
	std::vector<float> h_C_CPU(outputSize * outputSize);

	for (int i = 0; i < N * N; i++) h_A[i] = static_cast<float>(i);
	for (int i = 0; i < FILTER_SIZE * FILTER_SIZE; i++) h_B[i] = static_cast<float>(i+1);


	vectorConv2dCPU(h_A, h_B, h_C_CPU, N, outputSize);

	float* d_A, * d_B, * d_C;

	cudaMalloc(&d_A, N * N * sizeof(float));
	cudaMalloc(&d_B, FILTER_SIZE * FILTER_SIZE * sizeof(float));
	cudaMalloc(&d_C, outputSize * outputSize * sizeof(float));

	cudaMemcpy(d_A, h_A.data(), N * N * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d_B, h_B.data(), FILTER_SIZE * FILTER_SIZE * sizeof(float), cudaMemcpyHostToDevice);

	dim3 threadsPerBlock(16, 16);

	dim3 blocks(
		(outputSize + threadsPerBlock.x - 1) / threadsPerBlock.x,
		(outputSize + threadsPerBlock.y - 1) / threadsPerBlock.y
	);

	cudaEvent_t start, stop;

	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	cudaEventRecord(start);

	vectorConv2d<<<blocks, threadsPerBlock>>>(d_A, d_B, d_C, N);

	cudaEventRecord(stop);
	cudaEventSynchronize(stop);

	float milliseconds = 0.0f;
	cudaEventElapsedTime(&milliseconds, start, stop);

	std::cout << "GPU Kernel execution time: "
		<< milliseconds << " ms" << std::endl;

	cudaEventDestroy(start);
	cudaEventDestroy(stop);

	cudaDeviceSynchronize();

	cudaError_t err = cudaGetLastError();

	if (err != cudaSuccess) {
		std::cout << "Kernel launch error: "
			<< cudaGetErrorString(err) << std::endl;
	}

	err = cudaDeviceSynchronize();

	if (err != cudaSuccess) {
		std::cout << "Kernel execution error: "
			<< cudaGetErrorString(err) << std::endl;
	}

	cudaMemcpy(h_C.data(), d_C, outputSize * outputSize * sizeof(float), cudaMemcpyDeviceToHost);

	// --------------------------------------------------
	// CPU vs GPU validation
	// --------------------------------------------------

	const float absoluteTolerance = 1e-4f;
	const float relativeTolerance = 1e-4f;

	float maxAbsoluteError = 0.0f;
	int mismatchCount = 0;

	for (int i = 0; i < outputSize * outputSize; i++) {

		float cpuValue = h_C_CPU[i];
		float gpuValue = h_C[i];

		float error = std::abs(cpuValue - gpuValue);

		maxAbsoluteError = std::max(maxAbsoluteError, error);

		float tolerance =
			absoluteTolerance + relativeTolerance * std::abs(cpuValue);

		if (!std::isfinite(gpuValue) ||
			!std::isfinite(cpuValue) ||
			error > tolerance) {
			mismatchCount++;
		}
	}

	std::cout << "\n========== VALIDATION ==========\n";
	std::cout << "Total elements: " << outputSize * outputSize << '\n';
	std::cout << "Mismatches: " << mismatchCount << '\n';
	std::cout << "Maximum absolute error: " << maxAbsoluteError << '\n';

	if (mismatchCount == 0)
		std::cout << "VALIDATION PASSED\n";
	else
		std::cout << "VALIDATION FAILED\n";

	cudaFree(d_A);
	cudaFree(d_B);
	cudaFree(d_C);

	return 0;
}