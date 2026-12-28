import argparse
import io
import zipfile
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax
from sklearn.metrics import classification_report, confusion_matrix

from src.classifier import Classifier


def rows(split):
    with open("data/splits.csv") as f:
        return [(p, int(i)) for part, p, i, _ in csv.reader(f) if part == split]


def calibrate(y, logits):
    def loss(t):
        return -log_softmax(logits / t, axis=1)[np.arange(len(y)), y].mean()
    temp = float(minimize_scalar(loss, bounds=(0.15, 8), method="bounded").x)
    prob = softmax(logits / temp, axis=1)
    correct = prob.argmax(1) == y
    for cutoff in np.arange(0.5, 1, 0.01):
        mask = prob.max(1) >= cutoff
        if mask.sum() >= 100 and correct[mask].mean() >= 0.90:
            return temp, round(float(cutoff), 2)
    return temp, 1.0


def report(name, split, y, logits):
    path = Path("model", name+".json")
    meta = json.loads(path.read_text())
    if split == "valid":
        meta["temperature"], meta["threshold"] = calibrate(y, logits)
        meta["sha256"] = hashlib.sha256(path.with_suffix(".onnx").read_bytes()).hexdigest()
        meta["split_sha256"] = json.loads(Path("reports/audit.json").read_text())["split_sha256"]
        path.write_text(json.dumps(meta, indent=2))
    probs = softmax(logits / meta["temperature"], axis=1)
    rank = (-probs).argsort(axis=1)
    pred = rank[:, 0]
    conf = probs.max(1)
    accepted = conf >= meta["threshold"]
    correct = y == pred
    result = classification_report(y, pred, labels=range(100), target_names=meta["labels"],
                                   output_dict=True, zero_division=0)
    summary = {f"top{k}": float((rank[:, :k] == y[:, None]).any(1).mean()) for k in (1, 3, 5)}
    ece = 0
    for bin_id in range(10):
        mask = np.minimum((conf*10).astype(int), 9) == bin_id
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    summary.update(samples=len(y), macro_f1=result["macro avg"]["f1-score"], ece=float(ece),
                   temperature=meta["temperature"], threshold=meta["threshold"],
                   coverage=float(accepted.mean()),
                   accepted_accuracy=float(correct[accepted].mean()) if accepted.any() else None)
    prefix = Path("reports", name+"-"+split)
    prefix.with_suffix(".json").write_text(json.dumps(dict(summary=summary, classes=result), indent=2))
    np.savetxt(prefix.with_suffix(".csv"), confusion_matrix(y, pred, labels=range(100)), fmt="%d",
               delimiter=",", header=",".join(meta["labels"]), comments="")
    print(name, split, summary, flush=True)


def evaluate(name, split):
    model = Classifier(name)
    items = rows(split)
    start = perf_counter()
    archive = zipfile.ZipFile("data/fruit.zip")
    all_logits = []
    for i in range(0, len(items), 32):
        imgs = []
        for path, _ in items[i:i+32]:
            with Image.open(io.BytesIO(archive.read(path.removeprefix("data/")))) as image:
                imgs.append(image.copy())
        all_logits.append(model.logits(imgs))
    print("Seconds including decoding", perf_counter()-start)
    report(name, split, np.array([i for _, i in items]), np.concatenate(all_logits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("split", choices=["valid", "test"])
    args = parser.parse_args()
    evaluate(args.model, args.split)
