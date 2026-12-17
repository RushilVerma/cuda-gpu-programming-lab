// Computes a global average pool (ONNX ReduceMean over height and width) using
// my reduce kernel.
//
// A model's last feature map is [batch, channels, height, width]. Each of the
// batch * channels images of height * width pixels becomes ONE number: its
// mean. My kernel already does that. One block reduces one segment, and
// multiplying the sum by 1 / segment length turns the sum into the mean.
//
//   segments = batch * channels, segment length = height * width
//   output[s] = (1 / segment length) * sum of the segment's pixels

#include <cstddef>

// The kernel comes straight from 00_cuda_basics. That file also has a main()
// for testing the kernel on its own, so it is renamed here to stay out of the way.
#define main vec_reduce_main
#include "../00_cuda_basics/vec_reduce/main.cu"
#undef main

cudaError_t RunReduceMeanWithMyKernel(
    const float* input,   // [batch, channels, height, width]
    float* output,        // [batch * channels] (the caller sets the shape)
    int segments,         // batch * channels
    int segment_length,   // height * width
    cudaStream_t stream) {
    // Threads per block: a power of two (the halving loop needs one), big
    // enough that a short segment is one element per thread, at most 256.
    int threads = 1;
    while (threads < segment_length && threads < 256) threads <<= 1;

    reduceSum<<<segments, threads, threads * sizeof(float), stream>>>(
        input, output, segments * segment_length, segment_length,
        1.0f / static_cast<float>(segment_length));

    return cudaGetLastError();
}
