#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

inline void CheckCuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(
            std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

template <typename T>
class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t element_count) : pointer_(nullptr) {
        if (element_count != 0) {
            if (element_count >
                std::numeric_limits<std::size_t>::max() / sizeof(T)) {
                throw std::overflow_error("CUDA buffer size overflows.");
            }
            CheckCuda(
                cudaMalloc(
                    reinterpret_cast<void**>(&pointer_),
                    element_count * sizeof(T)),
                "cudaMalloc");
        }
    }

    ~DeviceBuffer() {
        if (pointer_ != nullptr) {
            cudaFree(pointer_);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const {
        return pointer_;
    }

private:
    T* pointer_;
};
