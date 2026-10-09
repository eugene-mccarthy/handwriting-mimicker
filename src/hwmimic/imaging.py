"""Small grayscale-image helpers shared by intake, profile and render."""
import numpy as np
from PIL import Image

INK = 170  # grey level below which a pixel counts as ink


def ink_mask(gray: np.ndarray) -> np.ndarray:
    return gray < INK


def ink_band(gray: np.ndarray, lo: float = 10, hi: float = 90) -> tuple[int, int]:
    """Rows bounding the central mass of ink (robust to ascenders/descenders)."""
    rows = np.nonzero(ink_mask(gray))[0]
    if len(rows) == 0:
        return 0, gray.shape[0]
    top, bottom = np.percentile(rows, [lo, hi])
    return int(top), max(int(top) + 1, int(np.ceil(bottom)))


def trim(gray: np.ndarray, pad: int = 4) -> np.ndarray:
    m = ink_mask(gray)
    if not m.any():
        return gray
    ys, xs = np.nonzero(m)
    y0, y1 = max(0, ys.min() - pad), min(gray.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(gray.shape[1], xs.max() + 1 + pad)
    return gray[y0:y1, x0:x1]


def resize_to_height(gray: np.ndarray, h: int) -> np.ndarray:
    img = Image.fromarray(gray)
    w = max(1, round(img.width * h / img.height))
    return np.asarray(img.resize((w, h), Image.BICUBIC))
