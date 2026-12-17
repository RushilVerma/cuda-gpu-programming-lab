# Builds my kernel into a DLL that ONNX Runtime can load.
# Kept separate from the top-level project so the lab itself does not need ONNX Runtime.
cmake_minimum_required(VERSION 3.24)

project(my_kernel_op LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

set(ONNXRUNTIME_INCLUDE_DIR "" CACHE PATH "Folder that contains onnxruntime_cxx_api.h")
if(NOT EXISTS "${ONNXRUNTIME_INCLUDE_DIR}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR
        "Pass -DONNXRUNTIME_INCLUDE_DIR=<folder with onnxruntime_cxx_api.h>. See README.md.")
endif()

find_package(CUDAToolkit REQUIRED)

add_library(my_kernel_op SHARED
    ort_op.cpp
    conv1x1_adapter.cu
    reduce_mean_adapter.cu
)
target_include_directories(my_kernel_op PRIVATE "${ONNXRUNTIME_INCLUDE_DIR}")
target_link_libraries(my_kernel_op PRIVATE CUDA::cudart_static)
