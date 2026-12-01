"""HSV color histogram, identical to processing/encode_histogram.py.

Kept as a separate copy so the backend does not import from ``processing/``.
If you change one, change the other, or the query and the index will not match.
"""

import numpy as np
from PIL import Image


def hsv_histogram(image: Image.Image, bins=(8, 8, 8), max_side=256) -> np.ndarray:
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side))
    hsv = np.asarray(image.convert("HSV")).reshape(-1, 3)
    hist, _ = np.histogramdd(hsv, bins=bins, range=((0, 256), (0, 256), (0, 256)))
    hist = hist.flatten().astype(np.float32)
    return hist / hist.sum()


class HistogramEncoder:
    """Same interface as ImageEncoder, image queries only."""

    def encode_image(self, image: Image.Image) -> np.ndarray:
        return hsv_histogram(image)

    def encode_text(self, text: str) -> np.ndarray:
        raise ValueError("Histogram does not support text queries")
