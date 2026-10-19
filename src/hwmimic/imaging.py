"""Small grayscale-image helpers shared by intake, profile and render."""
import cv2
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


def strip_leading_specks(gray: np.ndarray, solid: float = 0.06, reach: int = 16) -> np.ndarray:
    """Wipe the faint specks the engine leaves at the left edge of a line, before its writing
    starts (they print as stray dots and the reader takes them for extra characters). A speck
    is a mark near the edge, entirely left of the first solid mark (one with an area of at
    least `solid` of the letter body squared)."""
    top, bottom = ink_band(gray)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask(gray).astype(np.uint8), connectivity=8)
    first = min((stats[k, 0] for k in range(1, n) if stats[k, 4] >= solid * (bottom - top) ** 2), default=None)
    specks = [k for k in range(1, n) if first is not None and stats[k, 0] < reach and stats[k, 0] + stats[k, 2] < first]
    if not specks:
        return gray
    out = gray.copy()
    out[:, :min(first - 1, max(stats[k, 0] + stats[k, 2] for k in specks) + 3)] = 255
    return out


def size_drift(gray: np.ndarray) -> float:
    """How much the letter size varies along a line: the tallest word's height over the
    typical word's (1.0 is even; the engine sometimes writes one word twice as big as the next).
    Heights are of the dense band of ink, which ascenders and descenders hardly move."""
    top, bottom = ink_band(gray)
    cols = np.flatnonzero(ink_mask(gray).any(0))
    if len(cols) < 2:
        return 1.0
    breaks = np.flatnonzero(np.diff(cols) > max(6, 0.35 * (bottom - top)))
    heights = []
    for a, b in zip([cols[0]] + [cols[j + 1] for j in breaks], [cols[j] for j in breaks] + [cols[-1]]):
        if b - a < 30:
            continue
        rows = np.convolve(ink_mask(gray[:, a:b + 1]).sum(1).astype(float), np.ones(3) / 3, "same")
        dense = np.flatnonzero(rows >= 0.5 * rows.max())
        heights.append(dense.max() - dense.min() + 1)
    return float(max(heights) / np.median(heights)) if len(heights) >= 2 else 1.0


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
