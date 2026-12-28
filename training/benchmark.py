"""CPU latency on the unlabelled sample images, excluding HTTP."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from src.classifier import Classifier

results = {}
for path in Path("model").glob("*.onnx"):
    start = perf_counter()
    classifier = Classifier(path.stem)
    load = perf_counter()-start
    times = []
    for sample in sorted(Path("test_images").glob("*.jp*g")):
        with Image.open(sample) as image:
            start = perf_counter()
            classifier.rank(image)
            times.append(1000*(perf_counter()-start))
    results[path.stem] = dict(model_bytes=path.stat().st_size,load_ms=load*1000,
                              first_ms=times[0],median_ms=float(np.median(times[1:])),
                              p95_ms=float(np.percentile(times[1:],95)))
print(results)
Path("reports/benchmark.json").write_text(json.dumps(results,indent=2))
