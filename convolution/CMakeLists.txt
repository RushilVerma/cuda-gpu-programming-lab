add_library(conv2d_common STATIC
    common/conv2d_common.cpp
)
target_include_directories(conv2d_common PUBLIC common)

add_library(conv2d_kernels STATIC
    direct/conv2d_direct.cu
    shared_memory/conv2d_tiled.cu
)
target_include_directories(conv2d_kernels PUBLIC common)
target_link_libraries(conv2d_kernels PUBLIC CUDA::cudart)

add_executable(conv2d_direct
    direct/main.cu
    common/example_runner.cpp
)
target_link_libraries(conv2d_direct PRIVATE conv2d_common conv2d_kernels CUDA::cudart)

add_executable(conv2d_shared_memory
    shared_memory/main.cu
    common/example_runner.cpp
)
target_link_libraries(conv2d_shared_memory PRIVATE conv2d_common conv2d_kernels CUDA::cudart)

add_executable(conv2d_tests
    tests/main.cu
)
target_link_libraries(conv2d_tests PRIVATE conv2d_common conv2d_kernels CUDA::cudart)

add_executable(conv2d_benchmark
    benchmark/main.cu
)
target_link_libraries(conv2d_benchmark PRIVATE conv2d_common conv2d_kernels CUDA::cudart)

if(BUILD_TESTING)
    add_test(NAME conv2d_correctness COMMAND conv2d_tests)
endif()
