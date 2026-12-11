# Running my kernel inside a model

First get a model: see [models/README.md](../models/README.md).

## Files

| File | What it is |
|---|---|
| `conv1x1_adapter.cu` | Uses my 2x2 kernel, included straight from `00_cuda_basics/vector_conv_warp/main.cu`, to compute a 1x1 convolution layer |
| `ort_op.cpp` | Makes it callable from ONNX Runtime |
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

Then build, and build again after changing the kernel in
`00_cuda_basics/vector_conv_warp/main.cu`:

```powershell
cmake --build inference\build --config Release --clean-first
```

Then:

```powershell
python -I inference\run_model.py MODEL --my-kernel
```

This runs the model both ways and says `MATCH` or `MISMATCH`. The same build
works for every model.

My kernel takes over one layer: the smallest 1x1 convolution that has a bias and
square images. A model without such a layer still runs as is.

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

## Next step

Write a kernel that handles many input and output channels in a single launch.
It would replace the loops in `conv1x1_adapter.cu`.
