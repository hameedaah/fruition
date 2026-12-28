"""Build splits, keeping identical decoded images and dHash matches together."""
import csv
import io
import zipfile
from training.features import stream
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split

DATA = Path("data")
LABELS = [s.strip() for s in Path("others/classnames.txt").read_text().splitlines()]


def fingerprint(path):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        small = np.asarray(rgb.convert("L").resize((9, 8)))
        return (hashlib.sha256(rgb.tobytes()).hexdigest(),
                np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex())


def prepare():
    hashes = {}
    for key, raw in stream():
        try:
            hashes[key] = fingerprint(io.BytesIO(raw))
        except OSError:
            pass
    archive = zipfile.ZipFile("data/fruit.zip")
    root = zipfile.Path(archive, "Fruit_dataset/")
    names = [s.strip().lower() for s in (root / "classname.txt").read_text().splitlines()]
    assert sorted(names) == [s.lower() for s in LABELS]
    groups = defaultdict(list)
    seen = Counter()
    invalid = []
    for prefix in ("train", "val"):
        with (root / (prefix+".csv")).open(encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))[1:]
        labels = [int(row[1]) for row in rows]
        valid = set(train_test_split(range(len(rows)), stratify=labels,
                    test_size=0.2, random_state=42)[1]) if prefix == "train" else set()
        for i, (filename, idx) in enumerate(rows):
            rel = filename.removeprefix(prefix+"/")
            path = DATA / "Fruit_dataset" / (prefix+"1") / rel
            split = "test" if prefix == "val" else ("valid" if i in valid else "train")
            try:
                sha, dhash = hashes[path.as_posix()]
            except KeyError:
                invalid.append(str(path))
                continue
            seen[sha] += 1
            groups[dhash].append((split, path.as_posix(), sorted(names).index(names[int(idx)]), sha))
    # Preserve held-out images first. Discard ambiguous groups and repeated copies.
    priority = ["test", "valid", "train"]
    kept, conflicts, overlaps = [], [], 0
    for hashed, group in groups.items():
        overlaps += len(set(r[0] for r in group)) > 1
        if len(set(r[2] for r in group)) > 1:
            conflicts.extend(group)
            continue
        kept.append(min(group, key=lambda r: priority.index(r[0])))
    counts = Counter(r[0] for r in kept)
    for split in priority:
        assert len({r[2] for r in kept if r[0] == split}) == 100, (split, counts, invalid[:2])
    with open("data/splits.csv", "w", newline="") as f:
        csv.writer(f).writerows(kept)
    report = dict(counts=counts, invalid=len(invalid), exact_repeats=sum(seen.values())-len(seen),
                  cross_split_hash_groups=overlaps, conflicting_rows=len(conflicts),
                  split_sha256=hashlib.sha256(Path("data/splits.csv").read_bytes()).hexdigest())
    Path("reports/audit.json").write_text(json.dumps(report, indent=2))
    Path("data/excluded.json").write_text(json.dumps([invalid, conflicts]))
    print(report)


if __name__ == "__main__":
    prepare()
