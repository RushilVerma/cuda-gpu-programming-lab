"""Run Inception v3 on one image.

    python -I inference/run_model.py                 # the model as is
    python -I inference/run_model.py --my-kernel     # also with my kernel, and compare
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
MODEL_DIR = REPO / "models" / "inception_v3-onnx-float"
MODEL = MODEL_DIR / "inception_v3_onnx" / "inception_v3.onnx"
# Saved next to the original so it can share the same weights file.
MY_MODEL = MODEL.with_name("inception_v3_my_kernel.onnx")
LABELS = MODEL_DIR / "labels.txt"
SAMPLE_IMAGE = REPO / "models" / "sample_images" / "dog.jpg"
SAMPLE_TENSOR = MODEL_DIR / "inputs" / "input_000_image_tensor.raw"
MY_LIBRARY = REPO / "inference" / "build" / "Release" / "my_kernel_op.dll"


def load_image(path):
    """Return a [1, 3, 299, 299] array in 0..1 from a photo or a prepared .raw file."""
    if path.suffix == ".raw":
        return np.fromfile(path, dtype=np.float32).reshape(1, 3, 299, 299)
    image = Image.open(path).convert("RGB")
    scale = 342 / min(image.size)
    image = image.resize(
        (round(image.width * scale), round(image.height * scale)),
        Image.Resampling.BILINEAR,
    )
    left = (image.width - 299) // 2
    top = (image.height - 299) // 2
    image = image.crop((left, top, left + 299, top + 299))
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return pixels.transpose(2, 0, 1)[np.newaxis].copy()


def hand_one_layer_to_my_kernel():
    """Save a copy of the model in which one 1x1 convolution runs as MyLab.MyConv."""
    model = onnx.load(MODEL, load_external_data=False)
    shapes = {t.name: list(t.dims) for t in model.graph.initializer}

    def is_plain_1x1(node):
        if node.op_type != "Conv" or len(node.input) != 3:
            return False
        attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
        return (
            shapes[node.input[1]][2:] == [1, 1]
            and list(attrs.get("strides", [1, 1])) == [1, 1]
            and list(attrs.get("pads", [0, 0, 0, 0])) == [0, 0, 0, 0]
            and attrs.get("group", 1) == 1
        )

    # My kernel is run once per (input channel, output channel) pair,
    # so pick the layer with the fewest pairs.
    layer = min(
        filter(is_plain_1x1, model.graph.node),
        key=lambda n: shapes[n.input[1]][0] * shapes[n.input[1]][1],
    )
    out_channels, in_channels = shapes[layer.input[1]][:2]
    print(
        f"\nLayer given to my kernel: {layer.name} "
        f"(1x1, {in_channels} channels in, {out_channels} out)"
    )

    layer.op_type = "MyConv"
    layer.domain = "MyLab"
    del layer.attribute[:]
    model.opset_import.append(onnx.helper.make_opsetid("MyLab", 1))
    onnx.save_model(model, MY_MODEL)


def run(model_path, pixels, library=None):
    """Return the model's 1000 scores and the average time of 10 runs in ms."""
    options = ort.SessionOptions()
    if library:
        options.register_custom_ops_library(str(library))
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CUDAExecutionProvider"]
    )
    if session.get_providers()[0] != "CUDAExecutionProvider":
        sys.exit("ONNX Runtime could not use the GPU.")

    feed = {session.get_inputs()[0].name: pixels}
    session.run(None, feed)  # warm-up, not timed
    start = time.perf_counter()
    for _ in range(10):
        scores = session.run(None, feed)[0]
    return scores[0], (time.perf_counter() - start) * 100


def show(title, scores, milliseconds, labels):
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    print(f"\n{title}: {milliseconds:.1f} ms per image")
    for index in np.argsort(probabilities)[::-1][:5]:
        print(f"  {probabilities[index]:6.1%}  {labels[index]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_input = SAMPLE_TENSOR if SAMPLE_TENSOR.is_file() else SAMPLE_IMAGE
    parser.add_argument("image", nargs="?", type=Path, default=default_input)
    parser.add_argument("--my-kernel", action="store_true")
    args = parser.parse_args()

    for path in (MODEL, LABELS, args.image):
        if not path.is_file():
            sys.exit(f"Missing {path}. See models/README.md.")
    if args.my_kernel and not MY_LIBRARY.is_file():
        sys.exit(f"Missing {MY_LIBRARY}. Build it first, see inference/README.md.")

    ort.preload_dlls(directory="")  # load the CUDA libraries installed by pip
    labels = LABELS.read_text(encoding="utf-8").splitlines()
    pixels = load_image(args.image)

    original, original_ms = run(MODEL, pixels)
    show("Model as is", original, original_ms, labels)
    if not args.my_kernel:
        return

    hand_one_layer_to_my_kernel()
    mine, mine_ms = run(MY_MODEL, pixels, MY_LIBRARY)
    show("With my kernel", mine, mine_ms, labels)

    difference = float(np.abs(mine - original).max())
    same_top5 = np.array_equal(
        np.argsort(original)[-5:], np.argsort(mine)[-5:]
    )
    print(f"\nLargest difference between the two sets of scores: {difference:.2e}")
    # Float rounding alone moves these scores: the untouched model differs from
    # itself by about 5e-3 between a GPU run and a CPU run.
    if difference > 1e-2 or not same_top5:
        sys.exit("MISMATCH: my kernel's result differs from the original.")
    print("MATCH")


if __name__ == "__main__":
    main()
