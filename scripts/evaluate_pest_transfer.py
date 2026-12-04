"""Compare the legacy pest model and transfer candidates on a fixed photo manifest."""

import argparse
from collections import Counter
import json
from pathlib import Path

from keras.models import load_model
import numpy as np
from PIL import Image, ImageOps

from utils.pest_images import PEST_NAMES, transfer_pixels


def legacy_pixels(image):
    source = ImageOps.exif_transpose(image).convert("RGB").resize((64, 64), Image.Resampling.NEAREST)
    return np.asarray(source, dtype=np.float32) / 255


def image_batch(records, directory, preprocess):
    images = []
    for record in records:
        with Image.open(directory / Path(record["file"]).name) as image:
            images.append(preprocess(image))
    return np.stack(images)


def score(checkpoint, inputs, expected):
    model = load_model(checkpoint, compile=False)
    outputs = np.concatenate([
        model(inputs[offset:offset + 16], training=False).numpy()
        for offset in range(0, len(inputs), 16)
    ])
    ranks = np.argsort(-outputs, axis=1)
    matches = expected[:, None] == ranks[:, :3]
    return {"first": int(matches[:, 0].sum()), "top_three": int(matches.any(axis=1).sum())}


def benchmark(manifest, baseline, candidates):
    records = json.loads(manifest.read_text(encoding="utf-8"))
    expected = np.array([PEST_NAMES.index(record["label"]) for record in records])
    previous = image_batch(records, manifest.parent, legacy_pixels)
    updated = image_batch(records, manifest.parent, transfer_pixels)
    return {
        "photos": len(records),
        "groups": dict(sorted(Counter(record["label"] for record in records).items())),
        "legacy": score(baseline, previous, expected),
        "candidates": {path.stem: score(path, updated, expected) for path in candidates},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, default=Path("best_model.keras"))
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    args = parser.parse_args()
    print(json.dumps(benchmark(args.manifest, args.legacy, args.candidate), indent=2))
