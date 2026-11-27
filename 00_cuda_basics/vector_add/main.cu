#include <iostream>
#include <vector>
#include <cuda_runtime.h>

__global__ void vectorAdd(
	const float* A,
	const float* B,
	float* C,
	int N
) {
	int tid = blockIdx.x * blockDim.x + threadIdx.x;

	if (tid < N)
	{
		C[tid] = A[tid] + B[tid];
	}
}

int main()
{
	const int N = 10;
	const size_t bytes = N * sizeof(float);

	std::vector<float> h_A(N);
	std::vector<float> h_B(N);
	std::vector<float> h_C(N);

	for (int i = 0; i < N; i++) {
		h_A[i] = static_cast<float>(i);
		h_B[i] = static_cast<float>(i * 10);
	}

	float* d_A, * d_B, * d_C;

	cudaMalloc(&d_A, bytes);
	cudaMalloc(&d_B, bytes);
	cudaMalloc(&d_C, bytes);

	cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice);
	cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice);

	int threadPerBlock = 256;
	int blocks = (N + threadPerBlock - 1) / threadPerBlock;

	vectorAdd << <blocks, threadPerBlock >> > (d_A, d_B, d_C, N);

	cudaDeviceSynchronize();

	cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost);

	for (int i = 0; i < N; i++)
	{
		std::cout << h_A[i] << " + "
			<< h_B[i] << " = "
			<< h_C[i] << '\n';
	}

	cudaFree(d_A);
	cudaFree(d_B);
	cudaFree(d_C);

	return 0;
}