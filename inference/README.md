# Running my kernel inside a model

First get a model: see [models/README.md](../models/README.md).

## Files

| File | What it is |
|---|---|
| `conv1x1_adapter.cu` | Uses my 2x2 kernel, included straight from `00_cuda_basics/vector_conv_warp/main.cu`, to compute a 1x1 convolution layer |
| `reduce_mean_adapter.cu` | Uses my reduce kernel, included straight from `00_cuda_basics/vec_reduce/main.cu`, to compute a global average pool (ReduceMean over height and width) |
| `ort_op.cpp` | Makes both kernels callable from ONNX Runtime, as `MyLab.MyConv` and `MyLab.MyReduceMean` |
| `run_model.py` | Runs any model in `models/`, with or without my kernel |

## Requirements

- NVIDIA GPU, CUDA Toolkit, Visual Studio 2022, CMake
- Python packages: `pip install "onnxruntime-gpu[cuda,cudnn]==1.30.0" onnx numpy pillow`
- ONNX Runtime 1.30.0 C++ headers, from the
  [Microsoft.ML.OnnxRuntime.Gpu.Windows](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.Gpu.Windows/1.30.0)
  package (they are in `buildTransitive/native/include`)

## Run a model

From the repository root, where `MODEL` is a folder name in `models\` or a path
to a `.onnx` file:

```powershell
python -I inference\run_model.py MODEL
python -I inference\run_model.py MODEL --image path\to\photo.jpg
```

You can leave `MODEL` out when there is only one. Without `--image` the input is
random numbers, which is enough to compare speed and results.

## Run it with my kernel

Set up the build once:

```powershell
cmake -S inference -B inference\build -A x64 -DONNXRUNTIME_INCLUDE_DIR="<path to the headers>"
```

Then build, and build again after changing the kernels in
`00_cuda_basics/vector_conv_warp/main.cu` or `00_cuda_basics/vec_reduce/main.cu`:

```powershell
cmake --build inference\build --config Release --clean-first
```

Then:

```powershell
python -I inference\run_model.py MODEL --my-kernel
python -I inference\run_model.py MODEL --my-reduce-mean
```

Each flag runs the model as is and with my kernel, and says `MATCH` or
`MISMATCH`. Give both flags to try both. The same build works for every model.

- `--my-kernel`: my kernel takes over one layer, the smallest 1x1 convolution
  that has a bias and square images.
- `--my-reduce-mean`: my reduce kernel takes over every global average pool,
  meaning a ReduceMean over height and width.

A model without a matching layer still runs as is.

## How the reduce kernel does a global average pool

A model's last feature map has shape `[batch, channels, height, width]`, and the
global average pool turns each channel into its mean. ResNet50 has 2048 channels
of 7x7 pixels, Inception v3 has 2048 channels of 8x8. My reduce kernel gives each
channel to one block, adds up the pixels with the shared-memory halving loop, and
multiplies the sum by 1 / (height x width). That is one launch for the whole
layer. The test cases for it are in `00_cuda_basics/vec_reduce/main.cu`.

## How a 2x2 kernel does a 1x1 convolution

With the filter set to `[w, 0, 0, 0]`, a 2x2 convolution multiplies each pixel
by `w`, which is a 1x1 convolution. The adapter runs the kernel once for every
pair of input and output channels and adds up the results. A layer with 64
channels in and 80 out takes 5,120 kernel launches, which is why it is much
slower than the built-in convolution.

## First results (Inception v3, RTX 3050 Laptop GPU)

| | Top prediction on a dog photo | Time per image |
|---|---|---|
| Model as is | Samoyed, 84.0% | about 12 ms |
| One layer on my kernel | Samoyed, 84.0% | about 240 ms |

## Results for reduce mean (RTX 3050 Laptop GPU, random input)

| Model | Model as is | Global average pool on my kernel | Largest output difference |
|---|---|---|---|
| ResNet50 | 6 to 7 ms | 7 to 9 ms | 1e-6 |
| Inception v3 | about 10 ms | about 10 ms | 0 |

Both models give the same answer. The speed does not change, because this layer
is tiny (about 100,000 numbers) next to the convolutions. The ResNet50 timings
vary by 1 to 2 ms between runs, so a difference of that size is noise.

## Next step

Write a kernel that handles many input and output channels in a single launch.
It would replace the loops in `conv1x1_adapter.cu`.
