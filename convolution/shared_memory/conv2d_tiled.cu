#include "conv2d_kernels.cuh"

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kTileWidth = 8;
constexpr int kTileHeight = 8;
constexpr int kInputTileWidth = kTileWidth + 2;
constexpr int kInputTileHeight = kTileHeight + 2;
constexpr int kOutputChannelsPerBlock = 4;

__global__ void Conv2DTiled3x3Kernel(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    Conv2DConfig config,
    std::size_t input_tile_elements) {
    extern __shared__ float input_tile[];

    const int output_channel_blocks =
        (config.output_channels + kOutputChannelsPerBlock - 1) /
        kOutputChannelsPerBlock;
    const int batch = static_cast<int>(blockIdx.z) / output_channel_blocks;
    const int output_channel_base =
        (static_cast<int>(blockIdx.z) % output_channel_blocks) *
        kOutputChannelsPerBlock;
    const std::int64_t output_x_base =
        static_cast<std::int64_t>(blockIdx.x) * kTileWidth;
    const std::int64_t output_y_base =
        static_cast<std::int64_t>(blockIdx.y) * kTileHeight;
    const int thread_index = threadIdx.y * blockDim.x + threadIdx.x;
    const int thread_count = blockDim.x * blockDim.y;

    for (std::size_t tile_index = thread_index;
         tile_index < input_tile_elements;
         tile_index += thread_count) {
        const int channel = static_cast<int>(
            tile_index / (kInputTileWidth * kInputTileHeight));
        const int tile_y = static_cast<int>(
            (tile_index / kInputTileWidth) % kInputTileHeight);
        const int tile_x = static_cast<int>(tile_index % kInputTileWidth);
        const std::int64_t input_y = output_y_base + tile_y - 1;
        const std::int64_t input_x = output_x_base + tile_x - 1;
        float value = 0.0f;
        if (input_y >= 0 && input_y < config.input_height &&
            input_x >= 0 && input_x < config.input_width) {
            const std::size_t input_offset =
                ((static_cast<std::size_t>(batch) * config.input_channels +
                  channel) *
                     config.input_height +
                 input_y) *
                    config.input_width +
                input_x;
            value = input[input_offset];
        }
        input_tile[tile_index] = value;
    }
    __syncthreads();

    const std::int64_t output_x = output_x_base + threadIdx.x;
    const std::int64_t output_y = output_y_base + threadIdx.y;
    if (output_x < config.input_width && output_y < config.input_height) {
        float sums[kOutputChannelsPerBlock] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int channel = 0;
             channel < config.input_channels;
             ++channel) {
            for (int kernel_y = 0; kernel_y < 3; ++kernel_y) {
                for (int kernel_x = 0; kernel_x < 3; ++kernel_x) {
                    const std::size_t tile_offset =
                        (static_cast<std::size_t>(channel) *
                             kInputTileHeight +
                         threadIdx.y + kernel_y) *
                            kInputTileWidth +
                        threadIdx.x + kernel_x;
                    const float input_value = input_tile[tile_offset];
#pragma unroll
                    for (int output_lane = 0;
                         output_lane < kOutputChannelsPerBlock;
                         ++output_lane) {
                        const int output_channel =
                            output_channel_base + output_lane;
                        if (output_channel < config.output_channels) {
                            const std::size_t weight_offset =
                                (static_cast<std::size_t>(output_channel) *
                                     config.input_channels +
                                 channel) *
                                    9 +
                                kernel_y * 3 +
                                kernel_x;
                            sums[output_lane] = fmaf(
                                input_value,
                                weights[weight_offset],
                                sums[output_lane]);
                        }
                    }
                }
            }
        }

        const std::size_t output_plane_size =
            static_cast<std::size_t>(config.input_height) *
            config.input_width;
        const std::size_t output_image_size =
            static_cast<std::size_t>(config.output_channels) *
            output_plane_size;
        const std::size_t output_spatial_offset =
            static_cast<std::size_t>(output_y) * config.input_width +
            static_cast<std::size_t>(output_x);
        for (int output_lane = 0;
             output_lane < kOutputChannelsPerBlock;
             ++output_lane) {
            const int output_channel = output_channel_base + output_lane;
            if (output_channel < config.output_channels) {
                const float initial_bias =
                    bias == nullptr ? 0.0f : bias[output_channel];
                const std::size_t output_offset =
                    static_cast<std::size_t>(batch) * output_image_size +
                    static_cast<std::size_t>(output_channel) * output_plane_size +
                    output_spatial_offset;
                output[output_offset] = sums[output_lane] + initial_bias;
            }
        }
    }
}

}  // namespace

bool IsTiledConv2DSupported(
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape) {
    return config.groups == 1 &&
           config.kernel_height == 3 &&
           config.kernel_width == 3 &&
           config.stride_height == 1 &&
           config.stride_width == 1 &&
           config.dilation_height == 1 &&
           config.dilation_width == 1 &&
           config.pad_top == 1 &&
           config.pad_left == 1 &&
           config.pad_bottom == 1 &&
           config.pad_right == 1 &&
           config.input_channels <= 32 &&
           config.output_channels >= kOutputChannelsPerBlock &&
           output_shape.height == config.input_height &&
           output_shape.width == config.input_width;
}

cudaError_t LaunchConv2DTiledOrDirect(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape,
    bool* used_tiled_kernel,
    cudaStream_t stream) {
    if (used_tiled_kernel != nullptr) {
        *used_tiled_kernel = false;
    }

    if (!IsTiledConv2DSupported(config, output_shape)) {
        return LaunchConv2DDirect(
            input, weights, bias, output, config, output_shape, stream);
    }

    const std::size_t input_tile_elements =
        static_cast<std::size_t>(config.input_channels) *
        kInputTileHeight * kInputTileWidth;
    const std::size_t shared_memory_bytes =
        input_tile_elements * sizeof(float);
    const int output_channel_blocks =
        (config.output_channels + kOutputChannelsPerBlock - 1) /
        kOutputChannelsPerBlock;
    const std::int64_t grid_z =
        static_cast<std::int64_t>(config.batch) * output_channel_blocks;
    if (shared_memory_bytes > 48 * 1024 || grid_z > 65535) {
        return LaunchConv2DDirect(
            input, weights, bias, output, config, output_shape, stream);
    }

    const dim3 threads(kTileWidth, kTileHeight);
    const dim3 blocks(
        static_cast<unsigned int>(
            (config.input_width + kTileWidth - 1) / kTileWidth),
        static_cast<unsigned int>(
            (config.input_height + kTileHeight - 1) / kTileHeight),
        static_cast<unsigned int>(grid_z));
    Conv2DTiled3x3Kernel<<<blocks, threads, shared_memory_bytes, stream>>>(
        input, weights, bias, output, config, input_tile_elements);
    const cudaError_t status = cudaGetLastError();
    if (status == cudaSuccess && used_tiled_kernel != nullptr) {
        *used_tiled_kernel = true;
    }
    return status;
}
