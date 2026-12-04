"""Train a compact pest classifier with ImageNet features and grouped photos."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import keras
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from scripts.audit_pest_data import DATA, IMAGE_SUFFIXES
from utils.pest_images import PEST_SIZE, transfer_pixels

SEED = 17
MAX_HASH_DISTANCE = 5


def pixels(stream):
    with Image.open(stream) as image:
        return transfer_pixels(image)


def visual_hash(path):
    with Image.open(path) as image:
        upright = ImageOps.exif_transpose(image).convert("L")
        values = np.array(upright.resize((9, 8), Image.Resampling.LANCZOS))
    return int.from_bytes(np.packbits(values[:, 1:] > values[:, :-1]).tobytes(), "big")


def representative_photos(extra_manifest=None):
    labeled = []
    for split in ("train", "test"):
        labeled.extend(
            (path, path.parent.name.replace("_", " "))
            for path in sorted((DATA / split).glob("*/*"))
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    if extra_manifest:
        examples = json.loads(extra_manifest.read_text(encoding="utf-8"))
        labeled.extend((extra_manifest.parent / Path(example["file"]).name, example["label"]) for example in examples)

    by_digest = {}
    for path, label in labeled:
        with path.open("rb") as photo:
            digest = file_digest(photo, "sha256").digest()
        by_digest.setdefault(digest, []).append((path, label))

    representatives = []
    for copies in by_digest.values():
        labels = {label for _, label in copies}
        if len(labels) == 1:
            preferred = min((path for path, _ in copies), key=lambda path: (" - Copy" in path.stem, path.name))
            source_name = preferred.stem.split(" - Copy", 1)[0]
            representatives.append((preferred, labels.pop(), source_name, visual_hash(preferred)))

    parent = list(range(len(representatives)))

    def root(index):
        while index != parent[index]:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for current, (_, label, name, fingerprint) in enumerate(representatives):
        for previous in range(current):
            _, other_label, other_name, other_hash = representatives[previous]
            if label == other_label and (
                name == other_name or (fingerprint ^ other_hash).bit_count() <= MAX_HASH_DISTANCE
            ):
                parent[root(current)] = root(previous)

    by_group = {}
    for index, (path, label, _, _) in enumerate(representatives):
        by_group.setdefault(root(index), (path, label))
    return list(by_group.values())


def embed(base, paths):
    chunks = []
    for offset in range(0, len(paths), 24):
        batch = np.stack([pixels(path) for path in paths[offset:offset + 24]])
        chunks.append(base(batch, training=False).numpy())
    return np.concatenate(chunks)


def train(output, extra_manifest=None, backbone="MobileNetV3Small"):
    photos = representative_photos(extra_manifest)
    paths, labels = zip(*photos, strict=True)
    labels = np.array(labels)
    print(f"Approximate photo groups per class after deduplication: {dict(sorted(Counter(labels).items()))}", flush=True)
    training, holdout = train_test_split(
        np.arange(len(paths)), test_size=.25, stratify=labels, random_state=SEED,
    )
    base = getattr(keras.applications, backbone)(
        input_shape=(PEST_SIZE, PEST_SIZE, 3), weights="imagenet", include_top=False,
        include_preprocessing=True, pooling="avg",
    )
    base.trainable = False
    vectors = embed(base, paths)
    scaler = StandardScaler().fit(vectors[training])
    fields = scaler.transform(vectors)
    classifier = LogisticRegression(C=1, max_iter=1000, class_weight="balanced", random_state=SEED)
    classifier.fit(fields[training], labels[training])
    predicted = classifier.predict(fields[holdout])
    probabilities = classifier.predict_proba(fields[holdout])
    print(f"Grouped holdout: {len(holdout)} photos, accuracy={accuracy_score(labels[holdout], predicted):.3f}, "
          f"macro F1={f1_score(labels[holdout], predicted, average='macro'):.3f}, "
          f"top-3={top_k_accuracy_score(labels[holdout], probabilities, k=3, labels=classifier.classes_):.3f}",
          flush=True)

    inputs = keras.Input((PEST_SIZE, PEST_SIZE, 3), name="pest_photo")
    head = keras.layers.Dense(len(classifier.classes_), activation="softmax", name="group_scores")
    scores = head(base(inputs, training=False))
    model = keras.Model(inputs, scores, name="pest_transfer")
    weights = classifier.coef_ / scaler.scale_
    bias = classifier.intercept_ - weights @ scaler.mean_
    head.set_weights([weights.T.astype(np.float32), bias.astype(np.float32)])
    np.testing.assert_allclose(model(pixels(paths[holdout[0]])[None, ...], training=False),
                               probabilities[:1], atol=2e-4)
    output.parent.mkdir(parents=True, exist_ok=True)
    model.save(output)
    print("Class order:", ", ".join(classifier.classes_), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Path for the candidate .keras artifact")
    parser.add_argument("--extra-manifest", type=Path, help="Manifest of external training photos stored beside it")
    parser.add_argument("--backbone", choices=("MobileNetV3Small", "EfficientNetV2B0"), default="MobileNetV3Small")
    args = parser.parse_args()
    train(args.output, args.extra_manifest, args.backbone)
