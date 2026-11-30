#include "example_runner.hpp"

#include "conv2d.hpp"
#include "conv2d_kernels.cuh"
#include "cuda_utils.cuh"

#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<float> MakeRandomValues(std::size_t count, unsigned int seed) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
    std::vector<float> values(count);
    for (float& value : values) {
        value = distribution(generator);
    }
    return values;
}

}  // namespace

int RunConv2DExample(bool use_tiled_kernel) {
    try {
        Conv2DConfig config;
        config.batch = 1;
        config.input_channels = 4;
        config.input_height = 32;
        config.input_width = 32;
        config.output_channels = 8;
        config.kernel_height = 3;
        config.kernel_width = 3;
        config.pad_top = 1;
        config.pad_left = 1;
        config.pad_bottom = 1;
        config.pad_right = 1;

        Conv2DOutputShape output_shape;
        std::string error;
        if (!ComputeConv2DOutputShape(config, output_shape, error)) {
            throw std::invalid_argument(error);
        }

        const std::size_t input_count =
            static_cast<std::size_t>(config.batch) *
            config.input_channels * config.input_height * config.input_width;
        const std::size_t weight_count =
            static_cast<std::size_t>(config.output_channels) *
            config.input_channels * config.kernel_height * config.kernel_width;
        const std::vector<float> input = MakeRandomValues(input_count, 17);
        const std::vector<float> weights = MakeRandomValues(weight_count, 23);
        const std::vector<float> bias =
            MakeRandomValues(config.output_channels, 31);
        const std::vector<float> expected =
            Conv2DReference(input, weights, &bias, config, output_shape);

        DeviceBuffer<float> device_input(input_count);
        DeviceBuffer<float> device_weights(weight_count);
        DeviceBuffer<float> device_bias(bias.size());
        DeviceBuffer<float> device_output(output_shape.element_count);
        std::vector<float> actual(output_shape.element_count);
        CheckCuda(
            cudaMemcpy(
                device_input.get(),
                input.data(),
                input_count * sizeof(float),
                cudaMemcpyHostToDevice),
            "copy input to device");
        CheckCuda(
            cudaMemcpy(
                device_weights.get(),
                weights.data(),
                weight_count * sizeof(float),
                cudaMemcpyHostToDevice),
            "copy weights to device");
        CheckCuda(
            cudaMemcpy(
                device_bias.get(),
                bias.data(),
                bias.size() * sizeof(float),
                cudaMemcpyHostToDevice),
            "copy bias to device");

        bool used_tiled_kernel = false;
        const cudaError_t launch_status = use_tiled_kernel
            ? LaunchConv2DTiledOrDirect(
                  device_input.get(),
                  device_weights.get(),
                  device_bias.get(),
                  device_output.get(),
                  config,
                  output_shape,
                  &used_tiled_kernel)
            : LaunchConv2DDirect(
                  device_input.get(),
                  device_weights.get(),
                  device_bias.get(),
                  device_output.get(),
                  config,
                  output_shape);
        CheckCuda(launch_status, "launch Conv2D kernel");
        CheckCuda(cudaDeviceSynchronize(), "synchronize Conv2D kernel");
        CheckCuda(
            cudaMemcpy(
                actual.data(),
                device_output.get(),
                output_shape.element_count * sizeof(float),
                cudaMemcpyDeviceToHost),
            "copy output to host");

        const Conv2DComparison comparison =
            CompareConv2D(expected, actual);
        std::cout << "Input: [1, 4, 32, 32], weights: [8, 4, 3, 3], "
                     "groups=1, padding=1\n";
        std::cout << "Output: [1, 8, " << output_shape.height << ", "
                  << output_shape.width << "]\n";
        std::cout << "Kernel: "
                  << (use_tiled_kernel
                          ? (used_tiled_kernel
                                 ? "shared-memory 8x8 tile"
                                 : "direct fallback")
                          : "direct")
                  << "\n";
        std::cout << std::scientific << std::setprecision(6)
                  << "Maximum absolute error: "
                  << comparison.maximum_absolute_error << "\n"
                  << "Maximum relative error: "
                  << comparison.maximum_relative_error << "\n"
                  << "Mismatches: " << comparison.mismatches << "\n";
        std::cout << (comparison.passed ? "VALIDATION PASSED\n"
                                        : "VALIDATION FAILED\n");
        return comparison.passed ? 0 : 1;
    } catch (const std::exception& exception) {
        std::cerr << "Conv2D example failed: " << exception.what() << "\n";
        return 1;
    }
}
