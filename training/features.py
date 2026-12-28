"""Frozen ImageNet feature extraction. Cache by file name, independent of labels."""
import argparse
import io
import zipfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.classifier import pixels


def export_backbone(name, size, dest):
    import torch
    import torchvision.models as models

    torch.set_num_threads(2)
    torch.hub.set_dir("data/hub")
    lookup = {"mobile": (models.mobilenet_v3_small, models.MobileNet_V3_Small_Weights.DEFAULT),
              "efficient": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT)}
    factory, weights = lookup[name]
    network = factory(weights=weights)
    network.classifier = torch.nn.Identity()

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.features = network
            self.register_buffer("mean", torch.tensor([.485,.456,.406]).view(1,3,1,1))
            self.register_buffer("std", torch.tensor([.229,.224,.225]).view(1,3,1,1))

        def forward(self, image):
            return self.features((image-self.mean)/self.std)

    backbone = Backbone().eval()
    x = torch.rand(2, 3, size, size)
    torch.onnx.export(backbone, x, dest, input_names=["image"], output_names=["features"],
                      opset_version=17, dynamo=False,
                      dynamic_axes={"image":{0:"batch"}, "features":{0:"batch"}})
    session = ort.InferenceSession(str(dest), providers=["CPUExecutionProvider"])
    np.testing.assert_allclose(session.run(None, {"image":x.numpy()})[0],
                               backbone(x).detach().numpy(), atol=1e-4, rtol=1e-4)


def stream():
    with zipfile.ZipFile("data/fruit.zip") as archive:
        for entry in archive.infolist():
            if "/train1/" in entry.filename or "/val1/" in entry.filename:
                yield "data/" + entry.filename, archive.read(entry)


def extract(name, size):
    cache = Path(f"data/{name}{size}")
    cache.mkdir(exist_ok=True)
    # Refuse cached shards from another archive or preprocessing version.
    with zipfile.ZipFile("data/fruit.zip") as archive:
        import hashlib
        digest = hashlib.sha256()
        for entry in archive.infolist():
            digest.update(f"{entry.filename}:{entry.CRC}".encode())
    signature = cache/"source.txt"
    key = "rgb-bilinear-v1:" + digest.hexdigest()
    if signature.exists() and signature.read_text() != key:
        raise RuntimeError("Dataset changed. Move the old feature cache before continuing.")
    signature.write_text(key)
    path = cache/"backbone.onnx"
    if not path.exists():
        export_backbone(name, size, path)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    start = time.monotonic()
    inputs, names, outputs = [], [], []
    for i,(filename, data) in enumerate(stream()):
        part = cache/f"{i//1024:03}.npz"
        if part.exists():
            continue
        try:
            with Image.open(io.BytesIO(data)) as img:
                inputs.append(pixels(img, size))
        except OSError:
            # Keep shard boundaries stable. The audit excludes these paths.
            print("Unreadable", filename, flush=True)
            inputs.append(np.zeros((size,size,3), dtype=np.float32))
        names.append(filename)
        if len(inputs)==32:
            batch = np.stack(inputs).transpose(0,3,1,2)
            outputs.append(model.run(None, {"image":batch})[0])
            inputs.clear()
        if len(names)==1024:
            np.savez(part, names=names, features=np.concatenate(outputs))
            names, outputs = [], []
            print(name, i+1, round(time.monotonic()-start, 1), flush=True)
    if inputs:
        outputs.append(model.run(None, {"image":np.stack(inputs).transpose(0,3,1,2)})[0])
    if names:
        np.savez(part, names=names, features=np.concatenate(outputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["mobile","efficient"])
    parser.add_argument("--size", type=int, default=160)
    args = parser.parse_args()
    extract(args.name, args.size)
