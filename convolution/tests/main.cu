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

struct TestCase {
    const char* name;
    Conv2DConfig config;
    bool has_bias;
    bool expect_tiled;
};

std::vector<float> MakeRandomValues(std::size_t count, unsigned int seed) {
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> distribution(-0.4f, 0.4f);
    std::vector<float> values(count);
    for (float& value : values) {
        value = distribution(generator);
    }
    return values;
}

std::vector<float> RunGpu(
    const std::vector<float>& input,
    const std::vector<float>& weights,
    const std::vector<float>* bias,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape,
    bool use_tiled_dispatch,
    bool& used_tiled_kernel) {
    DeviceBuffer<float> device_input(input.size());
    DeviceBuffer<float> device_weights(weights.size());
    DeviceBuffer<float> device_bias(bias == nullptr ? 0 : bias->size());
    DeviceBuffer<float> device_output(output_shape.element_count);

    CheckCuda(
        cudaMemcpy(
            device_input.get(),
            input.data(),
            input.size() * sizeof(float),
            cudaMemcpyHostToDevice),
        "copy test input");
    CheckCuda(
        cudaMemcpy(
            device_weights.get(),
            weights.data(),
            weights.size() * sizeof(float),
            cudaMemcpyHostToDevice),
        "copy test weights");
    if (bias != nullptr) {
        CheckCuda(
            cudaMemcpy(
                device_bias.get(),
                bias->data(),
                bias->size() * sizeof(float),
                cudaMemcpyHostToDevice),
            "copy test bias");
    }

    const float* device_bias_pointer =
        bias == nullptr ? nullptr : device_bias.get();
    const cudaError_t launch_status = use_tiled_dispatch
        ? LaunchConv2DTiledOrDirect(
              device_input.get(),
              device_weights.get(),
              device_bias_pointer,
              device_output.get(),
              config,
              output_shape,
              &used_tiled_kernel)
        : LaunchConv2DDirect(
              device_input.get(),
              device_weights.get(),
              device_bias_pointer,
              device_output.get(),
              config,
              output_shape);
    CheckCuda(launch_status, "launch test Conv2D kernel");
    CheckCuda(cudaDeviceSynchronize(), "synchronize test Conv2D kernel");

    std::vector<float> output(output_shape.element_count);
    CheckCuda(
        cudaMemcpy(
            output.data(),
            device_output.get(),
            output.size() * sizeof(float),
            cudaMemcpyDeviceToHost),
        "copy test output");
    return output;
}

bool RunCase(const TestCase& test_case, unsigned int seed) {
    Conv2DOutputShape output_shape;
    std::string error;
    if (!ComputeConv2DOutputShape(
            test_case.config, output_shape, error)) {
        throw std::invalid_argument(
            std::string(test_case.name) + ": " + error);
    }

    const std::size_t input_count =
        static_cast<std::size_t>(test_case.config.batch) *
        test_case.config.input_channels *
        test_case.config.input_height *
        test_case.config.input_width;
    const std::size_t weight_count =
        static_cast<std::size_t>(test_case.config.output_channels) *
        (test_case.config.input_channels / test_case.config.groups) *
        test_case.config.kernel_height *
        test_case.config.kernel_width;
    const std::vector<float> input = MakeRandomValues(input_count, seed);
    const std::vector<float> weights =
        MakeRandomValues(weight_count, seed + 1);
    const std::vector<float> bias = test_case.has_bias
        ? MakeRandomValues(test_case.config.output_channels, seed + 2)
        : std::vector<float>();
    const std::vector<float>* bias_pointer =
        test_case.has_bias ? &bias : nullptr;
    const std::vector<float> expected =
        Conv2DReference(
            input, weights, bias_pointer, test_case.config, output_shape);

    bool dispatch_used_tiled = false;
    const std::vector<float> direct_output =
        RunGpu(
            input,
            weights,
            bias_pointer,
            test_case.config,
            output_shape,
            false,
            dispatch_used_tiled);
    const Conv2DComparison direct_comparison =
        CompareConv2D(expected, direct_output);
    const std::vector<float> dispatched_output =
        RunGpu(
            input,
            weights,
            bias_pointer,
            test_case.config,
            output_shape,
            true,
            dispatch_used_tiled);
    const Conv2DComparison dispatched_comparison =
        CompareConv2D(expected, dispatched_output);

    const bool path_matches = dispatch_used_tiled == test_case.expect_tiled;
    std::cout << test_case.name << " [" << output_shape.height << "x"
              << output_shape.width << "]: direct="
              << (direct_comparison.passed ? "PASS" : "FAIL")
              << ", dispatch="
              << (dispatched_comparison.passed ? "PASS" : "FAIL")
              << ", path="
              << (dispatch_used_tiled ? "shared-memory" : "direct fallback")
              << ", max_abs="
              << std::scientific << std::setprecision(3)
              << dispatched_comparison.maximum_absolute_error << "\n";

    return direct_comparison.passed &&
           dispatched_comparison.passed &&
           path_matches;
}

}  // namespace

int main() {
    std::vector<TestCase> cases;

    Conv2DConfig target;
    target.batch = 1;
    target.input_channels = 4;
    target.input_height = 32;
    target.input_width = 32;
    target.output_channels = 8;
    target.kernel_height = 3;
    target.kernel_width = 3;
    target.pad_top = 1;
    target.pad_left = 1;
    target.pad_bottom = 1;
    target.pad_right = 1;
    cases.push_back({"tiled_target_3x3", target, true, true});

    Conv2DConfig grouped_dilated;
    grouped_dilated.batch = 1;
    grouped_dilated.input_channels = 4;
    grouped_dilated.input_height = 7;
    grouped_dilated.input_width = 8;
    grouped_dilated.output_channels = 6;
    grouped_dilated.kernel_height = 3;
    grouped_dilated.kernel_width = 2;
    grouped_dilated.stride_height = 2;
    grouped_dilated.pad_top = 1;
    grouped_dilated.pad_bottom = 2;
    grouped_dilated.pad_right = 1;
    grouped_dilated.dilation_height = 2;
    grouped_dilated.groups = 2;
    cases.push_back(
        {"grouped_stride_dilation_asymmetric_padding",
         grouped_dilated, true, false});

    Conv2DConfig no_bias;
    no_bias.batch = 2;
    no_bias.input_channels = 3;
    no_bias.input_height = 8;
    no_bias.input_width = 7;
    no_bias.output_channels = 5;
    no_bias.kernel_height = 3;
    no_bias.kernel_width = 3;
    cases.push_back({"no_bias_default_padding", no_bias, false, false});

    Conv2DConfig depthwise;
    depthwise.batch = 1;
    depthwise.input_channels = 4;
    depthwise.input_height = 9;
    depthwise.input_width = 9;
    depthwise.output_channels = 8;
    depthwise.kernel_height = 3;
    depthwise.kernel_width = 3;
    depthwise.pad_top = 1;
    depthwise.pad_left = 1;
    depthwise.pad_bottom = 1;
    depthwise.pad_right = 1;
    depthwise.groups = 4;
    cases.push_back({"depthwise_grouped", depthwise, true, false});

    Conv2DConfig stride_two;
    stride_two.batch = 1;
    stride_two.input_channels = 8;
    stride_two.input_height = 15;
    stride_two.input_width = 17;
    stride_two.output_channels = 16;
    stride_two.kernel_height = 3;
    stride_two.kernel_width = 3;
    stride_two.stride_height = 2;
    stride_two.stride_width = 2;
    stride_two.pad_top = 1;
    stride_two.pad_left = 1;
    stride_two.pad_bottom = 1;
    stride_two.pad_right = 1;
    cases.push_back({"stride_two", stride_two, true, false});

    Conv2DConfig pointwise;
    pointwise.batch = 1;
    pointwise.input_channels = 16;
    pointwise.input_height = 13;
    pointwise.input_width = 11;
    pointwise.output_channels = 32;
    cases.push_back({"pointwise_1x1", pointwise, true, false});

    Conv2DConfig over_channel_limit;
    over_channel_limit.batch = 1;
    over_channel_limit.input_channels = 33;
    over_channel_limit.input_height = 4;
    over_channel_limit.input_width = 4;
    over_channel_limit.output_channels = 4;
    over_channel_limit.kernel_height = 3;
    over_channel_limit.kernel_width = 3;
    over_channel_limit.pad_top = 1;
    over_channel_limit.pad_left = 1;
    over_channel_limit.pad_bottom = 1;
    over_channel_limit.pad_right = 1;
    cases.push_back(
        {"over_tiled_channel_limit_fallback",
         over_channel_limit, true, false});

    try {
        bool all_passed = true;
        unsigned int seed = 41;
        for (const TestCase& test_case : cases) {
            all_passed = RunCase(test_case, seed) && all_passed;
            seed += 10;
        }
        std::cout << (all_passed ? "ALL CONV2D TESTS PASSED\n"
                                 : "CONV2D TEST FAILURE\n");
        return all_passed ? 0 : 1;
    } catch (const std::exception& exception) {
        std::cerr << "Conv2D test error: " << exception.what() << "\n";
        return 1;
    }
}
