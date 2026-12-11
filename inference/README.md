# Running my kernel inside Inception v3

First download the model: see [models/README.md](../models/README.md).

## Files

| File | What it is |
|---|---|
| `conv1x1_adapter.cu` | Uses my 2x2 kernel, included straight from `00_cuda_basics/vector_conv_warp/main.cu`, to compute one 1x1 convolution layer |
| `ort_op.cpp` | Makes it callable from ONNX Runtime |
| `run_model.py` | Runs the model, with or without my kernel |

## Requirements

- NVIDIA GPU, CUDA Toolkit, Visual Studio 2022, CMake
- Python packages: `pip install "onnxruntime-gpu[cuda,cudnn]==1.30.0" onnx numpy pillow`
- ONNX Runtime 1.30.0 C++ headers, from the
  [Microsoft.ML.OnnxRuntime.Gpu.Windows](https://www.nuget.org/packages/Microsoft.ML.OnnxRuntime.Gpu.Windows/1.30.0)
  package (they are in `buildTransitive/native/include`)

## Run the model as is

From the repository root:

```powershell
python -I inference\run_model.py
python -I inference\run_model.py path\to\your_photo.jpg
```

With no file given, it uses `inputs/input_000_image_tensor.raw` from the model
folder if you have it, and the sample dog photo otherwise.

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
python -I inference\run_model.py --my-kernel
```

This runs the model both ways, prints both sets of predictions and says `MATCH`
or `MISMATCH`.

## How a 2x2 kernel fits a model with no 2x2 layers

With the filter set to `[w, 0, 0, 0]`, a 2x2 convolution multiplies each pixel
by `w`, which is a 1x1 convolution. The adapter runs the kernel once for every
pair of input and output channels and adds up the results. For the chosen layer
(64 channels in, 80 out) that is 5,120 kernel launches, which is why it is much
slower than the built-in convolution.

## First results (RTX 3050 Laptop GPU, sample dog photo)

| | Top prediction | Time per image |
|---|---|---|
| Model as is | Samoyed, 84.0% | about 12 ms |
| One layer on my kernel | Samoyed, 84.0% | about 240 ms |

## Next step

Write a kernel that handles many input and output channels in a single launch.
It would replace the loops in `conv1x1_adapter.cu`.
