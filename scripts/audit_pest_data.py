"""Count byte-identical images within and across the pest data splits."""

from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "Data"
IMAGE_SUFFIXES = {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".ppm", ".tif", ".tiff"}


def image_hashes(directory):
    images = defaultdict(list)
    for path in sorted(directory.glob("*/*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            with path.open("rb") as image:
                digest = file_digest(image, "sha256").hexdigest()
            images[digest].append(path)
    if not images:
        raise ValueError(f"No labeled images found in {directory}.")
    return images


def main():
    training = image_hashes(DATA / "train")
    validation = image_hashes(DATA / "test")
    shared_hashes = training.keys() & validation.keys()
    shared_labels = Counter(path.parent.name for digest in shared_hashes for path in validation[digest])

    print(f"Training: {sum(map(len, training.values()))} files, {len(training)} distinct hashes")
    print(f"Validation: {sum(map(len, validation.values()))} files, {len(validation)} distinct hashes")
    print(f"Shared: {len(shared_hashes)} distinct hashes, affecting {shared_labels.total()} validation files")
    for label, count in sorted(shared_labels.items()):
        print(f"  {label}: {count}")


if __name__ == "__main__":
    main()
