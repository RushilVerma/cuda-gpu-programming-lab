cmake_minimum_required(VERSION 3.24)

project(cuda_gpu_programming_lab
    VERSION 1.0
    LANGUAGES CXX CUDA
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(CUDAToolkit REQUIRED)

add_subdirectory(00_cuda_basics/hello_cuda)
add_subdirectory(00_cuda_basics/vector_add)
add_subdirectory(00_cuda_basics/vector_conv)
add_subdirectory(00_cuda_basics/vector_conv_2d)
add_subdirectory(00_cuda_basics/vector_conv_warp)
add_subdirectory(00_cuda_basics/conv1x1_const)
add_subdirectory(00_cuda_basics/vec_reduce)