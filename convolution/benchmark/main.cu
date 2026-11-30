#include "conv2d.hpp"
#include "conv2d_kernels.cuh"
#include "cuda_utils.cuh"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kWarmupIterations = 20;
constexpr int kKernelIterations = 500;
constexpr int kWallIterations = 40;
constexpr int kCpuIterations = 5;

struct BenchmarkCase {
    const char* name;
    Conv2DConfig config;
};

struct BenchmarkBuffers {
    std::vector<float> input;
    std::vector<float> weights;
    std::vector<float> bias;
    std::vector<float> output;
    DeviceBuffer<float> device_input;
    DeviceBuffer<float> device_weights;
    DeviceBuffer<float> device_bias;
    DeviceBuffer<float> device_output;

    BenchmarkBuffers(
        const Conv2DConfig& config,
        const Conv2DOutputShape& output_shape,
        unsigned int seed)
        : input(),
          weights(),
          bias(),
          output(output_shape.element_count),
          device_input(
              static_cast<std::size_t>(config.batch) *
              config.input_channels * config.input_height *
              config.input_width),
          device_weights(
              static_cast<std::size_t>(config.output_channels) *
              (config.input_channels / config.groups) *
              config.kernel_height * config.kernel_width),
          device_bias(config.output_channels),
          device_output(output_shape.element_count) {
        const std::size_t input_count =
            static_cast<std::size_t>(config.batch) *
            config.input_channels * config.input_height * config.input_width;
        const std::size_t weight_count =
            static_cast<std::size_t>(config.output_channels) *
            (config.input_channels / config.groups) *
            config.kernel_height * config.kernel_width;
        std::mt19937 generator(seed);
        std::uniform_real_distribution<float> distribution(-0.5f, 0.5f);
        input.resize(input_count);
        weights.resize(weight_count);
        bias.resize(config.output_channels);
        for (float& value : input) value = distribution(generator);
        for (float& value : weights) value = distribution(generator);
        for (float& value : bias) value = distribution(generator);
        CopyInputsToDevice();
    }

    void CopyInputsToDevice() {
        CheckCuda(
            cudaMemcpy(
                device_input.get(),
                input.data(),
                input.size() * sizeof(float),
                cudaMemcpyHostToDevice),
            "benchmark H2D input");
        CheckCuda(
            cudaMemcpy(
                device_weights.get(),
                weights.data(),
                weights.size() * sizeof(float),
                cudaMemcpyHostToDevice),
            "benchmark H2D weights");
        CheckCuda(
            cudaMemcpy(
                device_bias.get(),
                bias.data(),
                bias.size() * sizeof(float),
                cudaMemcpyHostToDevice),
            "benchmark H2D bias");
    }
};

std::vector<float> RunCpu(
    const BenchmarkBuffers& buffers,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape) {
    return Conv2DReference(
        buffers.input,
        buffers.weights,
        &buffers.bias,
        config,
        output_shape);
}

cudaError_t Launch(
    BenchmarkBuffers& buffers,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape,
    bool use_tiled,
    bool* used_tiled = nullptr) {
    if (use_tiled) {
        return LaunchConv2DTiledOrDirect(
            buffers.device_input.get(),
            buffers.device_weights.get(),
            buffers.device_bias.get(),
            buffers.device_output.get(),
            config,
            output_shape,
            used_tiled);
    }
    return LaunchConv2DDirect(
        buffers.device_input.get(),
        buffers.device_weights.get(),
        buffers.device_bias.get(),
        buffers.device_output.get(),
        config,
        output_shape);
}

double Median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t middle = values.size() / 2;
    if (values.size() % 2 == 0) {
        return (values[middle - 1] + values[middle]) / 2.0;
    }
    return values[middle];
}

double MeasureCpuMedian(
    const BenchmarkBuffers& buffers,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape) {
    const std::vector<float> warmup =
        RunCpu(buffers, config, output_shape);
    if (warmup.size() != output_shape.element_count) {
        throw std::runtime_error("CPU reference warm-up returned wrong output size.");
    }
    std::vector<double> times;
    times.reserve(kCpuIterations);
    for (int iteration = 0; iteration < kCpuIterations; ++iteration) {
        const auto start = std::chrono::steady_clock::now();
        const std::vector<float> output =
            RunCpu(buffers, config, output_shape);
        const auto stop = std::chrono::steady_clock::now();
        if (output.size() != output_shape.element_count) {
            throw std::runtime_error("CPU reference returned wrong output size.");
        }
        times.push_back(
            std::chrono::duration<double, std::milli>(stop - start).count());
    }
    return Median(times);
}

double MeasureKernelEventMs(
    BenchmarkBuffers& buffers,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape,
    bool use_tiled) {
    for (int iteration = 0; iteration < kWarmupIterations; ++iteration) {
        CheckCuda(
            Launch(buffers, config, output_shape, use_tiled),
            "warm-up kernel launch");
    }
    CheckCuda(cudaDeviceSynchronize(), "finish kernel warm-up");

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;
    CheckCuda(cudaEventCreate(&start), "create start event");
    try {
        CheckCuda(cudaEventCreate(&stop), "create stop event");
        CheckCuda(cudaEventRecord(start), "record start event");
        for (int iteration = 0;
             iteration < kKernelIterations;
             ++iteration) {
            CheckCuda(
                Launch(buffers, config, output_shape, use_tiled),
                "timed kernel launch");
        }
        CheckCuda(cudaEventRecord(stop), "record stop event");
        CheckCuda(cudaEventSynchronize(stop), "synchronize stop event");
        float elapsed_ms = 0.0f;
        CheckCuda(
            cudaEventElapsedTime(&elapsed_ms, start, stop),
            "read kernel event time");
        CheckCuda(cudaEventDestroy(stop), "destroy stop event");
        CheckCuda(cudaEventDestroy(start), "destroy start event");
        return elapsed_ms / kKernelIterations;
    } catch (...) {
        if (stop != nullptr) cudaEventDestroy(stop);
        cudaEventDestroy(start);
        throw;
    }
}

double MeasureEndToEndOnce(
    BenchmarkBuffers& buffers,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape,
    bool use_tiled) {
    const auto start = std::chrono::steady_clock::now();
    buffers.CopyInputsToDevice();
    CheckCuda(
        Launch(buffers, config, output_shape, use_tiled),
        "end-to-end kernel launch");
    CheckCuda(cudaDeviceSynchronize(), "end-to-end synchronize");
    CheckCuda(
        cudaMemcpy(
            buffers.output.data(),
            buffers.device_output.get(),
            buffers.output.size() * sizeof(float),
            cudaMemcpyDeviceToHost),
        "benchmark D2H output");
    const auto stop = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

double MeasureH2DMedian(BenchmarkBuffers& buffers) {
    std::vector<double> times;
    times.reserve(kWallIterations);
    for (int iteration = 0; iteration < kWallIterations; ++iteration) {
        const auto start = std::chrono::steady_clock::now();
        buffers.CopyInputsToDevice();
        const auto stop = std::chrono::steady_clock::now();
        times.push_back(
            std::chrono::duration<double, std::milli>(stop - start).count());
    }
    return Median(times);
}

double MeasureD2HMedian(BenchmarkBuffers& buffers) {
    std::vector<double> times;
    times.reserve(kWallIterations);
    for (int iteration = 0; iteration < kWallIterations; ++iteration) {
        const auto start = std::chrono::steady_clock::now();
        CheckCuda(
            cudaMemcpy(
                buffers.output.data(),
                buffers.device_output.get(),
                buffers.output.size() * sizeof(float),
                cudaMemcpyDeviceToHost),
            "benchmark D2H-only output");
        const auto stop = std::chrono::steady_clock::now();
        times.push_back(
            std::chrono::duration<double, std::milli>(stop - start).count());
    }
    return Median(times);
}

struct EndToEndTimings {
    double direct_median_ms;
    double optimized_median_ms;
};

EndToEndTimings MeasureEndToEndAlternating(
    BenchmarkBuffers& buffers,
    const Conv2DConfig& config,
    const Conv2DOutputShape& output_shape) {
    std::vector<double> direct_times;
    std::vector<double> optimized_times;
    direct_times.reserve(kWallIterations);
    optimized_times.reserve(kWallIterations);
    for (int iteration = 0; iteration < kWallIterations; ++iteration) {
        if (iteration % 2 == 0) {
            direct_times.push_back(
                MeasureEndToEndOnce(buffers, config, output_shape, false));
            optimized_times.push_back(
                MeasureEndToEndOnce(buffers, config, output_shape, true));
        } else {
            optimized_times.push_back(
                MeasureEndToEndOnce(buffers, config, output_shape, true));
            direct_times.push_back(
                MeasureEndToEndOnce(buffers, config, output_shape, false));
        }
    }
    return {Median(direct_times), Median(optimized_times)};
}

void AddCase(
    std::vector<BenchmarkCase>& cases,
    const char* name,
    int batch,
    int input_channels,
    int height,
    int width,
    int output_channels,
    int kernel,
    int stride,
    int padding,
    int groups) {
    Conv2DConfig config;
    config.batch = batch;
    config.input_channels = input_channels;
    config.input_height = height;
    config.input_width = width;
    config.output_channels = output_channels;
    config.kernel_height = kernel;
    config.kernel_width = kernel;
    config.stride_height = stride;
    config.stride_width = stride;
    config.pad_top = padding;
    config.pad_left = padding;
    config.pad_bottom = padding;
    config.pad_right = padding;
    config.groups = groups;
    cases.push_back({name, config});
}

bool RunCase(
    const BenchmarkCase& benchmark_case,
    unsigned int seed,
    int device_id) {
    Conv2DOutputShape output_shape;
    std::string error;
    if (!ComputeConv2DOutputShape(
            benchmark_case.config, output_shape, error)) {
        throw std::invalid_argument(error);
    }
    BenchmarkBuffers buffers(benchmark_case.config, output_shape, seed);

    bool used_tiled = false;
    CheckCuda(
        Launch(
            buffers,
            benchmark_case.config,
            output_shape,
            true,
            &used_tiled),
        "initial optimized kernel launch");
    CheckCuda(cudaDeviceSynchronize(), "synchronize initial launch");
    CheckCuda(
        cudaMemcpy(
            buffers.output.data(),
            buffers.device_output.get(),
            buffers.output.size() * sizeof(float),
            cudaMemcpyDeviceToHost),
        "copy initial output");
    const std::vector<float> expected =
        RunCpu(buffers, benchmark_case.config, output_shape);
    const Conv2DComparison comparison =
        CompareConv2D(expected, buffers.output);
    if (!comparison.passed) {
        std::cerr << "Correctness failed before benchmark: "
                  << benchmark_case.name << ", max abs error "
                  << comparison.maximum_absolute_error << "\n";
        return false;
    }

    const double cpu_ms = MeasureCpuMedian(
        buffers, benchmark_case.config, output_shape);
    const double direct_kernel_ms = MeasureKernelEventMs(
        buffers, benchmark_case.config, output_shape, false);
    const double optimized_kernel_ms = MeasureKernelEventMs(
        buffers, benchmark_case.config, output_shape, true);
    const double h2d_ms = MeasureH2DMedian(buffers);
    const double d2h_ms = MeasureD2HMedian(buffers);
    const EndToEndTimings end_to_end = MeasureEndToEndAlternating(
        buffers, benchmark_case.config, output_shape);

    cudaDeviceProp properties{};
    CheckCuda(
        cudaGetDeviceProperties(&properties, device_id),
        "read GPU properties");
    int runtime_version = 0;
    CheckCuda(cudaRuntimeGetVersion(&runtime_version), "read CUDA runtime");
    int driver_version = 0;
    CheckCuda(cudaDriverGetVersion(&driver_version), "read CUDA driver");

    std::cout << benchmark_case.name << ","
              << benchmark_case.config.batch << "x"
              << benchmark_case.config.input_channels << "x"
              << benchmark_case.config.input_height << "x"
              << benchmark_case.config.input_width << ","
              << benchmark_case.config.output_channels << "x"
              << benchmark_case.config.input_channels /
                     benchmark_case.config.groups
              << "x" << benchmark_case.config.kernel_height << "x"
              << benchmark_case.config.kernel_width << ","
              << output_shape.height << "x" << output_shape.width << ","
              << (used_tiled ? "shared_memory" : "direct_fallback") << ","
              << std::fixed << std::setprecision(6)
              << cpu_ms << ","
              << direct_kernel_ms << ","
              << optimized_kernel_ms << ","
              << h2d_ms << ","
              << d2h_ms << ","
              << end_to_end.direct_median_ms << ","
              << end_to_end.optimized_median_ms << ","
              << properties.name << ","
              << runtime_version << ","
              << driver_version << "\n";
    return true;
}

}  // namespace

int main() {
    try {
        int device_id = 0;
        CheckCuda(cudaGetDevice(&device_id), "get current CUDA device");

        std::vector<BenchmarkCase> cases;
        AddCase(cases, "target_3x3", 1, 4, 32, 32, 8, 3, 1, 1, 1);
        AddCase(cases, "batch2_3x3", 2, 8, 32, 32, 16, 3, 1, 1, 1);
        AddCase(cases, "medium_3x3", 1, 8, 64, 64, 16, 3, 1, 1, 1);
        AddCase(cases, "stride2_3x3", 1, 8, 64, 64, 16, 3, 2, 1, 1);
        AddCase(cases, "grouped_3x3", 1, 16, 64, 64, 32, 3, 1, 1, 4);
        AddCase(cases, "pointwise_1x1", 1, 16, 64, 64, 32, 1, 1, 0, 1);

        std::cout << "# warmup_iterations=" << kWarmupIterations << "\n"
                  << "# kernel_iterations=" << kKernelIterations << "\n"
                  << "# wall_iterations=" << kWallIterations << "\n"
                  << "# cpu_iterations=" << kCpuIterations << "\n"
                  << "case,input_NCHW,weights_OIHW,output_HW,"
                     "optimized_path,cpu_reference_median_ms,"
                     "direct_kernel_event_ms,optimized_kernel_event_ms,"
                     "h2d_input_weights_bias_median_ms,"
                     "d2h_output_median_ms,"
                     "direct_h2d_kernel_d2h_median_ms,"
                     "optimized_h2d_kernel_d2h_median_ms,gpu,"
                     "cuda_runtime_version,cuda_driver_api_version\n";
        bool all_passed = true;
        unsigned int seed = 401;
        for (const BenchmarkCase& benchmark_case : cases) {
            all_passed = RunCase(benchmark_case, seed, device_id) && all_passed;
            seed += 1;
        }
        if (!all_passed) {
            return 1;
        }
        return 0;
    } catch (const std::exception& exception) {
        std::cerr << "Conv2D benchmark failed: " << exception.what() << "\n";
        return 1;
    }
}
