#pragma once

#include "conv2d.hpp"

#include <cuda_runtime.h>

bool IsTiledConv2DSupported(
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape);

cudaError_t LaunchConv2DDirect(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape,
    cudaStream_t stream = nullptr);

cudaError_t LaunchConv2DTiledOrDirect(
    const float* input,
    const float* weights,
    const float* bias,
    float* output,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape,
    bool* used_tiled_kernel = nullptr,
    cudaStream_t stream = nullptr);
