"""Photo preprocessing shared by pest training and inference."""

from PIL import Image, ImageOps

PEST_NAMES = (
    "aphids", "armyworm", "beetle", "bollworm", "earthworm",
    "grasshopper", "mites", "mosquito", "sawfly", "stem borer",
)
PEST_SIZE = 160


def transfer_pixels(image):
    import numpy as np

    upright = ImageOps.exif_transpose(image).convert("RGB")
    padded = ImageOps.pad(
        upright, (PEST_SIZE, PEST_SIZE), Image.Resampling.BILINEAR, color=(128, 128, 128),
    )
    return np.asarray(padded, dtype=np.float32)
