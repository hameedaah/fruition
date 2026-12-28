"""Export the archived Keras CNN for CPU serving without TensorFlow."""
import json
from pathlib import Path

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def export():
    nodes, weights = [], []
    h5 = h5py.File("model/fruit_classifier_model.h5", "r")
    layers = json.loads(h5.attrs["model_config"])["config"]["layers"]
    previous = "image"

    def add(op, name, *extra, **kwargs):
        nonlocal previous
        nodes.append(helper.make_node(op, [previous, *extra], [name], **kwargs))
        previous = name

    add("Transpose", "nchw", perm=[0, 3, 1, 2])
    for layer in layers:
        kind, config = layer["class_name"], layer["config"]
        name = config["name"]
        if kind in ("InputLayer", "Dropout"):
            continue
        if kind == "MaxPooling2D":
            add("MaxPool", name, kernel_shape=config["pool_size"], strides=config["strides"])
        elif kind == "Flatten":
            add("Transpose", "nhwc", perm=[0, 2, 3, 1])
            add("Flatten", name, axis=1)
        elif kind in ("Conv2D", "Dense"):
            group = h5["model_weights"][name]
            kernel, bias = [np.array(group[k]) for k in group.attrs["weight_names"]]
            conv = kind == "Conv2D"
            if conv:
                assert config["padding"] == "valid" and config["strides"] == [1, 1]
                kernel = kernel.transpose(3, 2, 0, 1)
            weights.extend([numpy_helper.from_array(kernel, name+"W"),
                            numpy_helper.from_array(bias, name+"B")])
            add("Conv" if conv else "Gemm", name, name+"W", name+"B")
            if config["activation"] == "relu":
                add("Relu", name+"_relu")
            else:
                assert config["activation"] == "softmax"
        else:
            raise ValueError(kind)
    # Return logits so calibration is shared with transfer models.
    tensor = helper.make_tensor_value_info
    graph = helper.make_graph(nodes, "baseline",
        [tensor("image", TensorProto.FLOAT, [None, 128, 128, 3])],
        [tensor(previous, TensorProto.FLOAT, [None, 100])], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, "model/baseline.onnx")
    labels = Path("others/classnames.txt").read_text().splitlines()
    Path("model/baseline.json").write_text(json.dumps(dict(
        size=128, labels=[s.strip() for s in labels], layout="NHWC",
        temperature=1, threshold=0.5, architecture="baseline"), indent=2))


if __name__ == "__main__":
    export()
