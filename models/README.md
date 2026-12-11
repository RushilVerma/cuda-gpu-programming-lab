# Models

Model files are too large for git, so everything in this folder except this
README is ignored. Follow the steps below to download them.

## Inception v3 (float, ONNX)

| | |
|---|---|
| Model page | https://aihub.qualcomm.com/mobile/models/inception_v3 |
| Hugging Face page | https://huggingface.co/qualcomm/Inception-v3 |
| Direct download | https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/inception_v3/releases/v0.68.0/inception_v3-onnx-float.zip |
| Access | Public, no account or token needed |
| Size | About 89 MB to download, 96 MB unpacked |
| License | BSD-3-Clause, based on torchvision's Inception v3 |

- **Input:** `image_tensor`, float32, `[1, 3, 299, 299]`, RGB, values 0 to 1.
  The web pages say 224x224, but the model file expects 299x299.
- **Output:** `class_logits`, float32, `[1, 1000]`. Class names are in
  `labels.txt`.

## Download

Run in PowerShell from the repository root:

```powershell
curl.exe -L --fail -o models\inception_v3.zip https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/inception_v3/releases/v0.68.0/inception_v3-onnx-float.zip
Expand-Archive models\inception_v3.zip -DestinationPath models
Remove-Item models\inception_v3.zip

# A sample photo to test with
New-Item -ItemType Directory -Force models\sample_images | Out-Null
curl.exe -L --fail -o models\sample_images\dog.jpg https://github.com/pytorch/hub/raw/master/images/dog.jpg
```

You should end up with:

```text
models/
    README.md
    sample_images/dog.jpg
    inception_v3-onnx-float/
        labels.txt
        metadata.json
        inception_v3_onnx/
            inception_v3.onnx    (the network)
            inception_v3.data    (the weights)
```

To run the model, see [inference/README.md](../inference/README.md).
