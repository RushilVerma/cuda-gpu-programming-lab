#include "conv2d.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace {

bool CheckedElementCount(
    std::initializer_list<int> dimensions,
    std::size_t& element_count) {
    element_count = 1;
    for (int dimension : dimensions) {
        if (dimension < 0 ||
            (dimension != 0 &&
             element_count >
                 std::numeric_limits<std::size_t>::max() /
                     static_cast<std::size_t>(dimension))) {
            return false;
        }
        element_count *= static_cast<std::size_t>(dimension);
    }
    return true;
}

bool OutputDimension(
    int input,
    int pad_begin,
    int pad_end,
    int kernel,
    int dilation,
    int stride,
    int& output) {
    if (input <= 0 || pad_begin < 0 || pad_end < 0 || kernel <= 0 ||
        dilation <= 0 || stride <= 0) {
        return false;
    }

    const std::int64_t effective_kernel =
        static_cast<std::int64_t>(dilation) * (kernel - 1) + 1;
    const std::int64_t padded_input =
        static_cast<std::int64_t>(input) + pad_begin + pad_end;
    const std::int64_t result =
        padded_input < effective_kernel
            ? 0
            : (padded_input - effective_kernel) / stride + 1;
    if (result > std::numeric_limits<int>::max()) {
        return false;
    }
    output = static_cast<int>(result);
    return true;
}

void ValidateTensorSizes(
    const std::vector<float>& input,
    const std::vector<float>& weights,
    const std::vector<float>* bias,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape) {
    Conv2DOutputShape computed_shape;
    std::string validation_error;
    if (!ComputeConv2DOutputShape(config, computed_shape, validation_error)) {
        throw std::invalid_argument(validation_error);
    }
    if (computed_shape.height != output_shape.height ||
        computed_shape.width != output_shape.width ||
        computed_shape.element_count != output_shape.element_count) {
        throw std::invalid_argument("Conv2D output shape is inconsistent.");
    }

    std::size_t expected_input = 0;
    std::size_t expected_weights = 0;
    std::size_t expected_bias = 0;
    if (!CheckedElementCount(
            {config.batch, config.input_channels,
             config.input_height, config.input_width},
            expected_input) ||
        !CheckedElementCount(
            {config.output_channels,
             config.input_channels / config.groups,
             config.kernel_height, config.kernel_width},
            expected_weights) ||
        !CheckedElementCount({config.batch, config.output_channels,
                              output_shape.height, output_shape.width},
                             expected_bias)) {
        throw std::overflow_error("Conv2D tensor element count overflows.");
    }
    if (input.size() != expected_input || weights.size() != expected_weights) {
        throw std::invalid_argument("Conv2D input or weight size is invalid.");
    }
    if (bias != nullptr &&
        bias->size() != static_cast<std::size_t>(config.output_channels)) {
        throw std::invalid_argument("Conv2D bias size is invalid.");
    }
    if (output_shape.element_count != expected_bias) {
        throw std::invalid_argument("Conv2D output shape is inconsistent.");
    }
}

}  // namespace

bool ComputeConv2DOutputShape(
    const Conv2DConfig& config,
    Conv2DOutputShape& shape,
    std::string& error) {
    if (config.batch <= 0 || config.input_channels <= 0 ||
        config.input_height <= 0 || config.input_width <= 0 ||
        config.output_channels <= 0 || config.kernel_height <= 0 ||
        config.kernel_width <= 0 || config.stride_height <= 0 ||
        config.stride_width <= 0 || config.dilation_height <= 0 ||
        config.dilation_width <= 0 || config.groups <= 0 ||
        config.pad_top < 0 || config.pad_left < 0 ||
        config.pad_bottom < 0 || config.pad_right < 0) {
        error = "Dimensions, strides, dilations, and groups must be positive; pads must be non-negative.";
        return false;
    }
    if (config.input_channels % config.groups != 0 ||
        config.output_channels % config.groups != 0) {
        error = "Input and output channels must both be divisible by groups.";
        return false;
    }

    if (!OutputDimension(
            config.input_height,
            config.pad_top,
            config.pad_bottom,
            config.kernel_height,
            config.dilation_height,
            config.stride_height,
            shape.height) ||
        !OutputDimension(
            config.input_width,
            config.pad_left,
            config.pad_right,
            config.kernel_width,
            config.dilation_width,
            config.stride_width,
            shape.width)) {
        error = "Conv2D output dimensions are invalid or overflow.";
        return false;
    }
    if (!CheckedElementCount(
            {config.batch, config.output_channels, shape.height, shape.width},
            shape.element_count)) {
        error = "Conv2D output element count overflows.";
        return false;
    }
    error.clear();
    return true;
}

std::vector<float> Conv2DReference(
    const std::vector<float>& input,
    const std::vector<float>& weights,
    const std::vector<float>* bias,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape) {
    ValidateTensorSizes(input, weights, bias, config, output_shape);
    std::vector<float> output(output_shape.element_count, 0.0f);
    const int input_channels_per_group = config.input_channels / config.groups;
    const int output_channels_per_group =
        config.output_channels / config.groups;

    for (int batch = 0; batch < config.batch; ++batch) {
        for (int output_channel = 0;
             output_channel < config.output_channels;
             ++output_channel) {
            const int group = output_channel / output_channels_per_group;
            const int input_channel_start = group * input_channels_per_group;
            for (int output_y = 0;
                 output_y < output_shape.height;
                 ++output_y) {
                for (int output_x = 0;
                     output_x < output_shape.width;
                     ++output_x) {
                    float sum = bias == nullptr ? 0.0f : (*bias)[output_channel];
                    for (int channel = 0;
                         channel < input_channels_per_group;
                         ++channel) {
                        const int input_channel =
                            input_channel_start + channel;
                        for (int kernel_y = 0;
                             kernel_y < config.kernel_height;
                             ++kernel_y) {
                            const std::int64_t input_y =
                                static_cast<std::int64_t>(output_y) *
                                    config.stride_height -
                                config.pad_top +
                                static_cast<std::int64_t>(kernel_y) *
                                    config.dilation_height;
                            if (input_y < 0 ||
                                input_y >= config.input_height) {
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
                                if (input_x < 0 ||
                                    input_x >= config.input_width) {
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
                                sum += input[input_offset] *
                                       weights[weight_offset];
                            }
                        }
                    }
                    const std::size_t output_offset =
                        ((static_cast<std::size_t>(batch) *
                              config.output_channels +
                          output_channel) *
                             output_shape.height +
                         output_y) *
                            output_shape.width +
                        output_x;
                    output[output_offset] = sum;
                }
            }
        }
    }
    return output;
}

Conv2DComparison CompareConv2D(
    const std::vector<float>& expected,
    const std::vector<float>& actual,
    float absolute_tolerance,
    float relative_tolerance) {
    if (expected.size() != actual.size()) {
        throw std::invalid_argument("Conv2D result sizes do not match.");
    }
    Conv2DComparison comparison;
    comparison.passed = true;
    for (std::size_t index = 0; index < expected.size(); ++index) {
        const float reference = expected[index];
        const float result = actual[index];
        const float absolute_error = std::abs(reference - result);
        const float relative_error =
            absolute_error / std::max(std::abs(reference), 1.0e-8f);
        comparison.maximum_absolute_error =
            std::max(comparison.maximum_absolute_error, absolute_error);
        comparison.maximum_relative_error =
            std::max(comparison.maximum_relative_error, relative_error);
        if (!std::isfinite(reference) || !std::isfinite(result) ||
            absolute_error >
                absolute_tolerance + relative_tolerance * std::abs(reference)) {
            ++comparison.mismatches;
            comparison.passed = false;
        }
    }
    return comparison;
}
