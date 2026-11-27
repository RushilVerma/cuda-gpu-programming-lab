
#include <iostream>
#include <cuda_runtime.h>

// GPU kernel
__global__ void helloFromGPU()
{
    int thread_id = threadIdx.x;

    printf("Hello World from GPU! Thread: %d\n",
           thread_id);
}

int main()
{
    // CPU execution
    std::cout << "Hello World from CPU!" << std::endl;

    // Launch GPU kernel
    // 1 block, 8 threads
    helloFromGPU<<<1, 8>>>();

    // Check kernel launch
    cudaError_t error = cudaGetLastError();

    if (error != cudaSuccess)
    {
        std::cerr << "Kernel launch failed: "
                  << cudaGetErrorString(error) << std::endl;
        return 1;
    }

    // Wait for GPU execution to finish
    error = cudaDeviceSynchronize();

    if (error != cudaSuccess)
    {
        std::cerr << "GPU execution failed: "
                  << cudaGetErrorString(error) << std::endl;
        return 1;
    }

    std::cout << "GPU execution completed!" << std::endl;

    return 0;
}
