"""Run an ONNX model as it is, or with my kernel doing one of its layers.

MODEL is a folder name in models/ or a path to a .onnx file. It can be left out
when models/ holds only one model.

  python -I inference/run_model.py MODEL
  python -I inference/run_model.py MODEL --my-kernel
  python -I inference/run_model.py MODEL --my-reduce-mean
  python -I inference/run_model.py MODEL --image photo.jpg
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
MODELS = REPO / "models"
MY_LIBRARY = REPO / "inference" / "build" / "Release" / "my_kernel_op.dll"
MY_SUFFIX = "_my_kernel"  # added to the file name of the modified copy of a model
REDUCE_SUFFIX = "_my_reduce_mean"


def find_model(name):
    """Turn a folder name in models/, or a path, into the .onnx file to run."""
    if name is None:
        folders = sorted(
            f for f in MODELS.iterdir() if f.is_dir() and any(f.rglob("*.onnx"))
        )
        if not folders:
            sys.exit("No models yet. See models/README.md.")
        if len(folders) > 1:
            sys.exit("Say which model to run:" + "".join(f"\n  {f.name}" for f in folders))
        path = folders[0]
    else:
        path = Path(name) if Path(name).exists() else MODELS / name

    if path.is_file():
        return path.resolve()
    if not path.is_dir():
        sys.exit(f"No model called {name!r}. See models/README.md.")

    # Qualcomm AI Hub downloads include a metadata.json that names the model file.
    metadata = path / "metadata.json"
    if metadata.is_file():
        files = json.loads(metadata.read_text(encoding="utf-8")).get("model_files")
        if files:
            return (path / files[0]["filename"]).resolve()

    found = [
        f for f in path.rglob("*.onnx")
        if not f.stem.endswith((MY_SUFFIX, REDUCE_SUFFIX))
    ]
    if len(found) != 1:
        sys.exit(f"{path} has {len(found)} .onnx files. Pass the path of the one to run.")
    return found[0].resolve()


def find_labels(model_path):
    """Class names, if there is a labels.txt beside the model or one folder up."""
    for folder in (model_path.parent, model_path.parent.parent):
        labels = folder / "labels.txt"
        if labels.is_file():
            return labels.read_text(encoding="utf-8").splitlines()
    return None


def load_image(path, height, width):
    """Resize and center-crop a photo into a [1, 3, height, width] array in 0..1."""
    image = Image.open(path).convert("RGB")
    # Leave a small margin to crop away, as is usual for image classifiers.
    scale = max(height / image.height, width / image.width) * 256 / 224
    image = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        Image.Resampling.BILINEAR,
    )
    left = (image.width - width) // 2
    top = (image.height - height) // 2
    image = image.crop((left, top, left + width, top + height))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return pixels.transpose(2, 0, 1)[np.newaxis].copy()


def make_inputs(session, image_path):
    """One array per model input: the photo if one is given, otherwise random numbers."""
    random = np.random.default_rng(0)
    feed = {}
    for spec in session.get_inputs():
        if spec.type != "tensor(float)":
            sys.exit(f"Input {spec.name!r} is {spec.type}. Only float inputs work so far.")
        # For sizes the model leaves open: 224 for height and width, otherwise 1.
        shape = [
            size if isinstance(size, int)
            else 224 if len(spec.shape) == 4 and axis >= 2
            else 1
            for axis, size in enumerate(spec.shape)
        ]
        feed[spec.name] = random.random(shape, dtype=np.float32)

    if image_path:
        name, array = next(iter(feed.items()))
        if len(feed) != 1 or array.ndim != 4 or array.shape[1] != 3:
            sys.exit("--image needs a model with a single [N, 3, height, width] input.")
        feed[name] = load_image(image_path, *array.shape[2:])
    return feed


def open_session(model_path, library=None):
    options = ort.SessionOptions()
    if library:
        options.register_custom_ops_library(str(library))
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CUDAExecutionProvider"]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        sys.exit("ONNX Runtime could not use the GPU.")
    return session


def hand_one_layer_to_my_kernel(model_path):
    """Save a copy of the model in which one 1x1 convolution runs as MyLab.MyConv."""
    model = onnx.load(model_path, load_external_data=False)
    weights = {t.name: t for t in model.graph.initializer}

    def is_plain_1x1(node):
        if node.op_type != "Conv" or len(node.input) != 3 or node.input[1] not in weights:
            return False
        tensor = weights[node.input[1]]
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        return (
            tensor.data_type == onnx.TensorProto.FLOAT
            and list(tensor.dims[2:]) == [1, 1]
            and list(attrs.get("strides", [1, 1])) == [1, 1]
            and list(attrs.get("pads", [0, 0, 0, 0])) == [0, 0, 0, 0]
            and attrs.get("group", 1) == 1
        )

    layers = [node for node in model.graph.node if is_plain_1x1(node)]
    if not layers:
        sys.exit(
            "\nMy kernel can't do any layer of this model yet. "
            "It needs a float 1x1 convolution with a bias."
        )

    # My kernel is run once per (input channel, output channel) pair,
    # so pick the layer with the fewest pairs.
    layer = min(
        layers,
        key=lambda n: weights[n.input[1]].dims[0] * weights[n.input[1]].dims[1],
    )
    out_channels, in_channels = weights[layer.input[1]].dims[:2]
    print(
        f"\nLayer given to my kernel: {layer.name or layer.output[0]} "
        f"(1x1, {in_channels} channels in, {out_channels} out)"
    )

    layer.op_type = "MyConv"
    layer.domain = "MyLab"
    del layer.attribute[:]
    model.opset_import.append(onnx.helper.make_opsetid("MyLab", 1))
    # Saved next to the original so it can share the same weights file.
    copy = model_path.with_name(model_path.stem + MY_SUFFIX + ".onnx")
    onnx.save_model(model, copy)
    return copy


def hand_global_average_pool_to_my_kernel(model_path):
    """Save a copy of the model in which every global average pool runs as MyLab.MyReduceMean.

    A global average pool is a ReduceMean over the height and width axes (2 and 3).
    My reduce kernel computes exactly that: one mean per channel.
    """
    model = onnx.load(model_path, load_external_data=False)
    constants = {t.name: t for t in model.graph.initializer}

    def averages_height_and_width(node):
        if node.op_type != "ReduceMean":
            return False
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        if attrs.get("noop_with_empty_axes", 0):
            return False
        if len(node.input) == 2:  # newer models: the axes are a second input
            if node.input[1] not in constants:
                return False
            axes = numpy_helper.to_array(constants[node.input[1]]).tolist()
        else:  # older models: the axes are an attribute
            axes = attrs.get("axes")
        if axes is None:
            return False
        return sorted(a + 4 if a < 0 else a for a in axes) == [2, 3]

    layers = [node for node in model.graph.node if averages_height_and_width(node)]
    if not layers:
        sys.exit(
            "\nMy reduce kernel can't do any layer of this model. "
            "It needs a ReduceMean over height and width (a global average pool)."
        )

    for layer in layers:
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in layer.attribute}
        keepdims = attrs.get("keepdims", 1)
        print(f"\nLayer given to my reduce kernel: {layer.name or layer.output[0]} "
              f"(mean over height and width, keepdims={keepdims})")
        layer.op_type = "MyReduceMean"
        layer.domain = "MyLab"
        del layer.attribute[:]
        layer.attribute.append(onnx.helper.make_attribute("keepdims", keepdims))
        del layer.input[1:]  # the axes are fixed: height and width

    if not any(o.domain == "MyLab" for o in model.opset_import):
        model.opset_import.append(onnx.helper.make_opsetid("MyLab", 1))
    copy = model_path.with_name(model_path.stem + REDUCE_SUFFIX + ".onnx")
    onnx.save_model(model, copy)
    return copy


def run(session, feed):
    """Return the model's outputs and the average time of 10 runs in ms."""
    session.run(None, feed)  # warm-up, not timed
    start = time.perf_counter()
    for _ in range(10):
        outputs = session.run(None, feed)
    return outputs, (time.perf_counter() - start) * 100


def show(title, outputs, milliseconds, labels):
    print(f"\n{title}: {milliseconds:.1f} ms per run")
    scores = outputs[0]
    # One score per label means it is a classifier, so show its top guesses.
    if labels and scores.ndim == 2 and scores.shape[1] == len(labels):
        probabilities = np.exp(scores[0] - scores[0].max())
        probabilities /= probabilities.sum()
        for index in np.argsort(probabilities)[::-1][:5]:
            print(f"  {probabilities[index]:6.1%}  {labels[index]}")
    else:
        for output in outputs:
            print(f"  output of shape {output.shape}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("model", nargs="?", help="folder in models/, or a .onnx file")
    parser.add_argument("--image", type=Path, help="photo to use instead of random input")
    parser.add_argument(
        "--my-kernel", action="store_true",
        help="also run with my 1x1 convolution kernel and compare",
    )
    parser.add_argument(
        "--my-reduce-mean", action="store_true",
        help="also run with my reduce kernel doing the global average pool, and compare",
    )
    args = parser.parse_args()

    model_path = find_model(args.model)
    for path in (model_path, args.image):
        if path and not path.is_file():
            sys.exit(f"Missing file: {path}")
    # (title, function that saves a copy of the model with my kernel in it)
    variants = []
    if args.my_kernel:
        variants.append(("With my kernel (1x1 convolution)", hand_one_layer_to_my_kernel))
    if args.my_reduce_mean:
        variants.append(("With my kernel (reduce mean)", hand_global_average_pool_to_my_kernel))
    if variants and not MY_LIBRARY.is_file():
        sys.exit(f"Missing {MY_LIBRARY}. Build it first, see inference/README.md.")

    ort.preload_dlls(directory="")  # load the CUDA libraries installed by pip
    session = open_session(model_path)
    feed = make_inputs(session, args.image)
    labels = find_labels(model_path)
    print(f"Model: {model_path.name}")
    print(f"Input: {args.image or 'random numbers (use --image to try a photo)'}")

    original, original_ms = run(session, feed)
    show("Model as is", original, original_ms, labels)
    for title, make_copy in variants:
        copy = make_copy(model_path)
        mine, mine_ms = run(open_session(copy, MY_LIBRARY), feed)
        show(title, mine, mine_ms, labels)

        difference = max(float(np.abs(a - b).max()) for a, b in zip(mine, original))
        print(f"\nLargest difference between the two outputs: {difference:.2e}")
        # Float rounding alone causes small differences: Inception v3's scores move by
        # about 5e-3 between a GPU run and a CPU run.
        if not all(np.allclose(a, b, atol=1e-2, rtol=1e-3) for a, b in zip(mine, original)):
            sys.exit("MISMATCH: my kernel's result differs from the original.")
        print("MATCH")


if __name__ == "__main__":
    main()
