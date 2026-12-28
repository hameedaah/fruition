import json
import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]


def pixels(image, size):
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    return np.asarray(rgb.resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255


class Classifier:
    def __init__(self, name):
        path = ROOT / "model" / name
        self.meta = json.loads(path.with_suffix(".json").read_text())
        self.labels = self.meta["labels"]
        if "sha256" in self.meta:
            digest = hashlib.sha256(path.with_suffix(".onnx").read_bytes()).hexdigest()
            if digest != self.meta["sha256"]:
                raise ValueError("The ONNX file does not match its metadata")
        expected = [s.strip() for s in (ROOT / "others/classnames.txt").read_text().splitlines()]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.session = ort.InferenceSession(str(path.with_suffix(".onnx")), opts,
                                            providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.size = self.meta["size"]
        shape = [self.size, self.size, 3] if self.meta["layout"] == "NHWC" else [3, self.size, self.size]
        if (self.labels != expected or len(set(expected)) != 100 or
                self.input.shape[1:] != shape or self.session.get_outputs()[0].shape[-1] != 100):
            raise ValueError("Model shape or labels disagree with metadata")

    def logits(self, images):
        batch = np.stack([pixels(img, self.size) for img in images])
        if self.meta["layout"] == "NCHW":
            batch = batch.transpose(0, 3, 1, 2)
        return self.session.run(None, {self.input.name: batch})[0]

    def rank(self, image):
        logits = self.logits([image])[0] / self.meta["temperature"]
        scores = np.exp(logits - logits.max())
        scores /= scores.sum()
        return [(self.labels[i], float(scores[i])) for i in scores.argsort()[::-1][:3]]
