#include "conv2d_kernels.cuh"

#include <cstddef>
#include <cstdint>

namespace {

__global__ void Conv2DDirectKernel(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    Conv2DConfig config,
    Conv2DOutputShape output_shape) {
    const std::size_t output_index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (output_index >= output_shape.element_count) {
        return;
    }

    const std::size_t output_plane_size =
        static_cast<std::size_t>(output_shape.height) * output_shape.width;
    const std::size_t output_image_size =
        static_cast<std::size_t>(config.output_channels) * output_plane_size;
    const int output_x = static_cast<int>(
        output_index % static_cast<std::size_t>(output_shape.width));
    const int output_y = static_cast<int>(
        (output_index / output_shape.width) % output_shape.height);
    const int output_channel = static_cast<int>(
        (output_index / output_plane_size) % config.output_channels);
    const int batch = static_cast<int>(output_index / output_image_size);

    const int input_channels_per_group =
        config.input_channels / config.groups;
    const int output_channels_per_group =
        config.output_channels / config.groups;
    const int group = output_channel / output_channels_per_group;
    const int input_channel_start = group * input_channels_per_group;
    float sum = bias == nullptr ? 0.0f : bias[output_channel];

    for (int channel = 0; channel < input_channels_per_group; ++channel) {
        const int input_channel = input_channel_start + channel;
        for (int kernel_y = 0;
             kernel_y < config.kernel_height;
             ++kernel_y) {
            const std::int64_t input_y =
                static_cast<std::int64_t>(output_y) *
                    config.stride_height -
                config.pad_top +
                static_cast<std::int64_t>(kernel_y) *
                    config.dilation_height;
            if (input_y < 0 || input_y >= config.input_height) {
                continue;
            }
            for (int kernel_x = 0;
                 kernel_x < config.kernel_width;
                 ++kernel_x) {
                const std::int64_t input_x =
                    static_cast<std::int64_t>(output_x) *
                        config.stride_width -
                    config.pad_left +
                    static_cast<std::int64_t>(kernel_x) *
                        config.dilation_width;
                if (input_x < 0 || input_x >= config.input_width) {
                    continue;
                }
                const std::size_t input_offset =
                    ((static_cast<std::size_t>(batch) *
                          config.input_channels +
                      input_channel) *
                         config.input_height +
                     input_y) *
                        config.input_width +
                    input_x;
                const std::size_t weight_offset =
                    ((static_cast<std::size_t>(output_channel) *
                          input_channels_per_group +
                      channel) *
                         config.kernel_height +
                     kernel_y) *
                        config.kernel_width +
                    kernel_x;
                sum = fmaf(input[input_offset], weights[weight_offset], sum);
            }
        }
    }
    output[output_index] = sum;
}

}  // namespace

cudaError_t LaunchConv2DDirect(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape,
    cudaStream_t stream) {
    if (output_shape.element_count == 0) {
        return cudaSuccess;
    }
    if (input == nullptr || weights == nullptr || output == nullptr ||
        output_shape.width <= 0 || output_shape.height <= 0) {
        return cudaErrorInvalidValue;
    }

    constexpr unsigned int threads_per_block = 256;
    const std::size_t block_count =
        (output_shape.element_count + threads_per_block - 1) /
        threads_per_block;
    if (block_count > 2147483647ULL) {
        return cudaErrorInvalidConfiguration;
    }
    Conv2DDirectKernel<<<
        static_cast<unsigned int>(block_count),
        threads_per_block,
        0,
        stream>>>(
        input, weights, bias, output, config, output_shape);
    return cudaGetLastError();
}
