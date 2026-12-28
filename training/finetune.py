"""Optional second stage using a GPU or slower CPU. Saves a separate candidate."""
import argparse
import copy
import io
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import onnx
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

from training.evaluate import rows, report
from training.train import verify_export


class Fruits(torch.utils.data.Dataset):
    def __init__(self, split, size):
        self.items = rows(split)
        self.archive = zipfile.ZipFile("data/fruit.zip")
        augmentation = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomAffine(15, translate=(.05,.05), scale=(.9,1.1),
                                    interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=.12, contrast=.12, saturation=.08)
        ] if split == "train" else []
        self.transform = transforms.Compose([
            transforms.Resize((size,size)), *augmentation, transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        raw = self.archive.read(path.removeprefix("data/"))
        with Image.open(io.BytesIO(raw)) as image:
            return self.transform(ImageOps.exif_transpose(image).convert("RGB")), label


class Candidate(nn.Module):
    def __init__(self, name):
        super().__init__()
        torch.hub.set_dir("data/hub")
        if name == "mobile":
            net = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        else:
            net = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        # Recover the learned head (including training feature standardisation).
        graph = onnx.load(f"model/{name}.onnx").graph
        params = {v.name: torch.tensor(onnx.numpy_helper.to_array(v)) for v in graph.initializer
                  if v.name in ("class_weight", "class_bias")}
        layer = nn.Linear(params["class_weight"].shape[1],100)
        layer.load_state_dict({"weight":params["class_weight"], "bias":params["class_bias"]})
        net.features.requires_grad_(False)
        net.features[-2:].requires_grad_(True)
        net.classifier = nn.Sequential(nn.Dropout(.2), layer)
        self.network = net
        self.register_buffer("mean", torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer("std", torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def forward(self, x):
        return self.network((x-self.mean)/self.std)


def tune(name, epochs):
    random.seed(42)
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.loads(Path(f"model/{name}.json").read_text())
    size = meta["size"]
    train = torch.utils.data.DataLoader(Fruits("train", size), batch_size=32, shuffle=True)
    valid = torch.utils.data.DataLoader(Fruits("valid", size), batch_size=32)
    model = Candidate(name).to(device)
    opt = torch.optim.AdamW(filter(lambda p:p.requires_grad,model.parameters()), lr=1e-5)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=1, factor=.3)
    loss = nn.CrossEntropyLoss()
    best = float("inf")
    history = []
    for epoch in range(epochs):
        model.train()
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        for x,y in train:
            opt.zero_grad()
            loss(model(x.to(device)), y.to(device)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(x.to(device)).cpu() for x,_ in valid])
        truth = torch.tensor([i for _,i in valid.dataset.items])
        score = loss(logits,truth).item()
        history.append(dict(epoch=epoch+1,loss=score,accuracy=(logits.argmax(1)==truth).float().mean().item()))
        print(history[-1], flush=True)
        schedule.step(score)
        if score < best:
            best, saved, preds, stale = score, copy.deepcopy(model).cpu(), logits.numpy(), 0
        else:
            stale += 1
            if stale >= 3:
                break
    candidate = name+"_tuned"
    Path(f"reports/{candidate}-history.json").write_text(json.dumps(history, indent=2))
    torch.onnx.export(saved, torch.rand(1,3,size,size), f"model/{candidate}.onnx",
                      input_names=["image"], output_names=["logits"], opset_version=17,
                      dynamo=False, dynamic_axes={"image":{0:"batch"}, "logits":{0:"batch"}})
    meta["architecture"] += " fine-tuned"
    Path(f"model/{candidate}.json").write_text(json.dumps(meta))
    report(candidate, "valid", truth.numpy(), preds)
    verify_export(candidate, preds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["mobile","efficient"])
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    tune(args.name,args.epochs)
