// Computes a 1x1 convolution layer using my 2x2 kernel.
//
// With the filter set to [w, 0, 0, 0], the 2x2 kernel just multiplies every
// pixel by w, which is a 1x1 convolution on one channel. A layer with many
// channels is the sum of those:
//
//   output[o] = bias[o] + sum over every input channel i of input[i] * w[o][i]
//
// My kernel shrinks the image by one pixel, so each input channel is first
// copied into a buffer that has one extra row and column of zeros.
//
// This is a stepping stone: it launches the kernel once per channel pair, so it
// is slow. A kernel that handles channels itself would replace this whole file.

#include <cstddef>

// The kernel comes straight from 00_cuda_basics. That file also has a main()
// for testing the kernel on its own, so it is renamed here to stay out of the way.
#define main vector_conv_warp_main
#include "../00_cuda_basics/vector_conv_warp/main.cu"
#undef main

namespace {

__global__ void Fill(float* out, const float* value, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = *value;
}

__global__ void AddInto(float* total, const float* part, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) total[i] += part[i];
}

}  // namespace

cudaError_t RunConv1x1WithMyKernel(
    const float* input,    // [batch, in_channels, size, size]
    const float* weights,  // [out_channels, in_channels, 1, 1]
    const float* bias,     // [out_channels]
    float* output,         // [batch, out_channels, size, size]
    int batch,
    int in_channels,
    int out_channels,
    int size,
    cudaStream_t stream) {
    const int padded_size = size + 1;
    const int pixels = size * size;
    const size_t padded_bytes = size_t(padded_size) * padded_size * sizeof(float);
    const size_t row_bytes = size * sizeof(float);

    const dim3 threads(32, 8);
    const dim3 blocks((size + 31) / 32, (size + 7) / 8);
    const int line_blocks = (pixels + 255) / 256;

    float* padded = nullptr;
    float* part = nullptr;
    cudaError_t status = cudaMallocAsync(
        reinterpret_cast<void**>(&padded), padded_bytes, stream);
    if (status != cudaSuccess) return status;
    status = cudaMallocAsync(
        reinterpret_cast<void**>(&part), pixels * sizeof(float), stream);
    if (status != cudaSuccess) {
        cudaFreeAsync(padded, stream);
        return status;
    }
    cudaMemsetAsync(padded, 0, padded_bytes, stream);

    static const float zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    cudaMemcpyToSymbolAsync(
        c_filter, zeros, sizeof(zeros), 0, cudaMemcpyHostToDevice, stream);

    for (int n = 0; n < batch; ++n) {
        float* image_output = output + size_t(n) * out_channels * pixels;

        for (int o = 0; o < out_channels; ++o) {
            Fill<<<line_blocks, 256, 0, stream>>>(
                image_output + size_t(o) * pixels, bias + o, pixels);
        }

        for (int i = 0; i < in_channels; ++i) {
            const float* channel =
                input + (size_t(n) * in_channels + i) * pixels;
            cudaMemcpy2DAsync(
                padded, padded_size * sizeof(float), channel, row_bytes,
                row_bytes, size, cudaMemcpyDeviceToDevice, stream);

            for (int o = 0; o < out_channels; ++o) {
                // Set c_filter[0] to w[o][i]; the other three stay zero.
                cudaMemcpyToSymbolAsync(
                    c_filter, weights + size_t(o) * in_channels + i,
                    sizeof(float), 0, cudaMemcpyDeviceToDevice, stream);

                conv2d2x2<<<blocks, threads, 0, stream>>>(
                    padded, part, padded_size, size);

                AddInto<<<line_blocks, 256, 0, stream>>>(
                    image_output + size_t(o) * pixels, part, pixels);
            }
        }
    }

    status = cudaGetLastError();
    cudaFreeAsync(part, stream);
    cudaFreeAsync(padded, stream);
    return status;
}
