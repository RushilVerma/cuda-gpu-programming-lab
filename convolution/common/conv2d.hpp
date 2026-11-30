#pragma once

#include <cstddef>
#include <string>
#include <vector>

struct Conv2DConfig {
    int batch = 1;
    int input_channels = 1;
    int input_height = 1;
    int input_width = 1;
    int output_channels = 1;
    int kernel_height = 1;
    int kernel_width = 1;
    int stride_height = 1;
    int stride_width = 1;
    int pad_top = 0;
    int pad_left = 0;
    int pad_bottom = 0;
    int pad_right = 0;
    int dilation_height = 1;
    int dilation_width = 1;
    int groups = 1;
};

struct Conv2DOutputShape {
    int height = 0;
    int width = 0;
    std::size_t element_count = 0;
};

struct Conv2DComparison {
    std::size_t mismatches = 0;
    float maximum_absolute_error = 0.0f;
    float maximum_relative_error = 0.0f;
    bool passed = false;
};

bool ComputeConv2DOutputShape(
    const Conv2DConfig& config,
    Conv2DOutputShape& shape,
    std::string& error);

std::vector<float> Conv2DReference(
    const std::vector<float>& input,
    const std::vector<float>& weights,
    const std::vector<float>* bias,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape);

Conv2DComparison CompareConv2D(
    const std::vector<float>& expected,
    const std::vector<float>& actual,
    float absolute_tolerance = 2.0e-4f,
    float relative_tolerance = 2.0e-4f);
