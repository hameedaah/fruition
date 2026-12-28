"""Compare ONNX logits with an independent forward pass using raw H5 weights."""
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.classifier import Classifier, pixels

torch.set_num_threads(2)
model = Classifier("baseline")
with h5py.File("model/fruit_classifier_model.h5", "r") as f:
    weights = []
    for name in f["model_weights"].attrs["layer_names"]:
        layer = f["model_weights"][name]
        if len(layer.attrs["weight_names"]):
            weights.append([torch.from_numpy(np.array(layer[k])) for k in layer.attrs["weight_names"]])
errors = []
for path in Path("test_images").glob("*.jp*g"):
    with Image.open(path) as img:
        expected = torch.from_numpy(pixels(img,128)).permute(2,0,1).unsqueeze(0)
        for w,b in weights[:3]:
            expected = F.max_pool2d(F.conv2d(expected,w.permute(3,2,0,1),b).relu(),2)
        expected = expected.permute(0,2,3,1).flatten(1)
        expected = (expected@weights[3][0]+weights[3][1]).relu()
        expected = (expected@weights[4][0]+weights[4][1]).numpy()
        actual = model.logits([img])
        np.testing.assert_allclose(actual,expected,atol=1e-4,rtol=1e-4)
        errors.append(np.abs(expected-actual).max())
print(len(errors), "samples. Max absolute logit error", max(errors))
