#include <iostream>
#include <vector>
#include <cuda_runtime.h>

#define FILTER_SIZE 3

__global__ void vectorConv(
	const float* A,
	const float* B,
	float* C,
	int N
) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;
	const int outputSize = N - FILTER_SIZE + 1;
	if (tid < outputSize) {
		float sum = 0.0f;
		for (int i = 0; i < FILTER_SIZE ; i++) {
			sum += A[tid + i] * B[i];
		}
		C[tid] = sum;
	}
}

int main()
{
	const int N = 10;
	const int outputSize = N - FILTER_SIZE + 1;

	std::vector<float> h_A(N);
	std::vector<float> h_B(FILTER_SIZE);
	std::vector<float> h_C(outputSize);

	for (int i = 0; i < N; i++) h_A[i] = static_cast<float>(i);
	for (int i = 0; i < FILTER_SIZE; i++) h_B[i] = static_cast<float>(i+1);

	float* d_A, * d_B, * d_C;

	cudaMalloc(&d_A, N * sizeof(float));
	cudaMalloc(&d_B, FILTER_SIZE * sizeof(float));
	cudaMalloc(&d_C, outputSize * sizeof(float));

	cudaMemcpy(d_A, h_A.data(), N * sizeof(float), cudaMemcpyHostToDevice);
	cudaMemcpy(d_B, h_B.data(), FILTER_SIZE * sizeof(float), cudaMemcpyHostToDevice);

	int threadPerBlock = 256;
	int blocks = (outputSize + threadPerBlock - 1) / threadPerBlock;

	vectorConv <<<blocks, threadPerBlock >>> ( d_A, d_B, d_C, N );

	cudaDeviceSynchronize();

	cudaMemcpy(h_C.data(), d_C, outputSize * sizeof(float), cudaMemcpyDeviceToHost);

	for (int i = 0; i < outputSize; i++)
	{
		std::cout << "C[" << i << "] = " << h_C[i] << '\n';
	}

	cudaFree(d_A);
	cudaFree(d_B);
	cudaFree(d_C);

	return 0;
}