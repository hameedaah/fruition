"""Fit a regularised head on cached frozen features, then export for FastAPI."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import torch
from torch import nn

from training.audit import LABELS
from training.evaluate import rows, report
from src.classifier import Classifier


def fit(x, y, val, truth):
    torch.manual_seed(42)
    torch.set_num_threads(3)
    head = nn.Sequential(nn.Dropout(0.2), nn.Linear(x.shape[1], 100))
    loss = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(head.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=.35)
    best, stale, history = float("inf"), 0, []
    for epoch in range(35):
        head.train()
        for indices in torch.randperm(len(x)).split(256):
            opt.zero_grad()
            error = loss(head(x[indices]), y[indices])
            error.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            out = head(val)
            score = loss(out, truth).item()
            accuracy = (out.argmax(1) == truth).float().mean().item()
        history.append(dict(epoch=epoch+1, loss=score, accuracy=accuracy, lr=opt.param_groups[0]["lr"]))
        print(history[-1], flush=True)
        schedule.step(score)
        if score < best:
            best, saved, stale = score, copy.deepcopy(head), 0
        else:
            stale += 1
            if stale >= 6:
                break
    return saved, history


def train(name, size):
    cache = Path(f"data/{name}{size}")
    features = {}
    for part in sorted(cache.glob("*.npz")):
        with np.load(part) as data:
            features.update(zip(data["names"], data["features"]))

    def tensors(split):
        files, labels = zip(*rows(split))
        return torch.from_numpy(np.stack([features[p] for p in files])), torch.tensor(labels)

    x, y = tensors("train")
    val, truth = tensors("valid")
    mean, scale = x.mean(0), x.std(0).clamp_min(.01)
    head, history = fit((x-mean)/scale, y, (val-mean)/scale, truth)
    Path(f"reports/{name}-history.json").write_text(json.dumps(history, indent=2))
    expected = head((val-mean)/scale).detach().numpy()
    graph_model = onnx.load(cache/"backbone.onnx")
    graph = graph_model.graph
    weight = head[1].weight.detach()/scale
    bias = head[1].bias.detach()-weight@mean
    graph.initializer.extend([numpy_helper.from_array(weight.numpy(), "class_weight"),
                              numpy_helper.from_array(bias.numpy(), "class_bias")])
    graph.node.append(helper.make_node("Gemm", ["features","class_weight","class_bias"],
                                       ["logits"], transB=1))
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("logits", onnx.TensorProto.FLOAT, ["batch",100]))
    onnx.checker.check_model(graph_model)
    onnx.save(graph_model, f"model/{name}.onnx")
    architecture = {"mobile":"MobileNetV3Small","efficient":"EfficientNetB0"}[name]
    Path(f"model/{name}.json").write_text(json.dumps(dict(size=size, layout="NCHW",
        labels=LABELS, architecture=architecture, temperature=1, threshold=.5), indent=2))
    report(name, "valid", truth.numpy(), expected)
    verify_export(name, expected)


def verify_export(name, expected):
    from PIL import Image
    import io
    import zipfile
    model = Classifier(name)
    with zipfile.ZipFile("data/fruit.zip") as archive:
        for i,(path,_) in enumerate(rows("valid")[:32]):
            with Image.open(io.BytesIO(archive.read(path.removeprefix("data/")))) as image:
                actual = model.logits([image])[0]
            np.testing.assert_allclose(actual, expected[i], atol=0.001, rtol=0.001)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["mobile","efficient"])
    parser.add_argument("--size", type=int, default=160)
    args = parser.parse_args()
    train(args.name, args.size)
