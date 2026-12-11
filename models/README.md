# Models

One folder per model. Model files are too large for git, so everything here
except this README is ignored.

## Add a model

1. Download an ONNX model into its own folder, such as `models\my_model\`.
2. Run it from the repository root:

   ```powershell
   python -I inference\run_model.py my_model
   ```

There is no code to change. The script reads the input size from the model, and
if the folder has a `labels.txt` (one class name per line) it prints the top
predictions.

- Downloads from [Qualcomm AI Hub](https://aihub.qualcomm.com/models) (ONNX,
  float) include a `metadata.json` that says which file to run. Otherwise, if a
  folder holds several `.onnx` files, pass the path of the one you want.
- Only float inputs work so far.
- `--image` supplies RGB pixel values from 0 to 1. A model that expects other
  preprocessing will still run, but its predictions will be wrong.

Then add its download details below, so it can be fetched again.

## Inception v3 (float, ONNX)

| | |
|---|---|
| Folder | `inception_v3-onnx-float` |
| Model page | https://aihub.qualcomm.com/mobile/models/inception_v3 |
| Hugging Face page | https://huggingface.co/qualcomm/Inception-v3 |
| Direct download | https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/inception_v3/releases/v0.68.0/inception_v3-onnx-float.zip |
| Access | Public, no account or token needed |
| Size | About 89 MB to download, 96 MB unpacked |
| License | BSD-3-Clause, based on torchvision's Inception v3 |

- **Input:** `image_tensor`, float32, `[1, 3, 299, 299]`, RGB, values 0 to 1.
  The web pages say 224x224, but the model file expects 299x299.
- **Output:** `class_logits`, float32, `[1, 1000]`.

Download it with PowerShell from the repository root:

```powershell
curl.exe -L --fail -o models\inception_v3.zip https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/inception_v3/releases/v0.68.0/inception_v3-onnx-float.zip
Expand-Archive models\inception_v3.zip -DestinationPath models
Remove-Item models\inception_v3.zip

# Optional: a sample photo to use with --image
New-Item -ItemType Directory -Force models\sample_images | Out-Null
curl.exe -L --fail -o models\sample_images\dog.jpg https://github.com/pytorch/hub/raw/master/images/dog.jpg
```

## ResNet50 (float, ONNX)

| | |
|---|---|
| Folder | `resnet50-onnx-float` |
| Model page | https://aihub.qualcomm.com/mobile/models/resnet50 |
| Direct download | https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/resnet50/releases/v0.68.0/resnet50-onnx-float.zip |
| Access | Public, no account or token needed |
| Size | About 95 MB to download, 102 MB unpacked |

- **Input:** `image_tensor`, float32, `[1, 3, 224, 224]`, RGB, values 0 to 1.
- **Output:** `class_logits`, float32, `[1, 1000]`.

```powershell
curl.exe -L --fail -o models\resnet50.zip https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/resnet50/releases/v0.68.0/resnet50-onnx-float.zip
Expand-Archive models\resnet50.zip -DestinationPath models
Remove-Item models\resnet50.zip
```

How to run models, with or without my kernel:
[inference/README.md](../inference/README.md).
