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


def drop_leading_speck(gray: np.ndarray) -> np.ndarray:
    """White out a stray mark before a line's first letter: they print, and the read-back
    check reads them as punctuation. The engine sometimes starts a line with a dot, like a
    bullet point, or leaves a sliver of the sample line's last letter at the left edge where
    it cuts the new line from it. Only a mark clear of the next ink goes: an i's dot sits over
    its stem."""
    from scipy import ndimage

    labels, n = ndimage.label(ink_mask(gray))
    if n < 2:
        return gray
    boxes = sorted(enumerate(ndimage.find_objects(labels), 1), key=lambda kb: kb[1][1].start)
    lead, x1 = [], boxes[0][1][1].start
    for k, (ys, xs) in boxes:  # the leftmost run of marks with no gap between them
        if lead and xs.start > x1 + 1:
            break
        lead.append(k)
        x1 = max(x1, xs.stop)
    if len(lead) == n:
        return gray
    gap = min(xs.start for k, (ys, xs) in boxes if k not in lead) - x1
    rows = [r for k, (ys, xs) in boxes if k in lead for r in (ys.start, ys.stop)]
    w, h = x1 - boxes[0][1][1].start, max(rows) - min(rows)
    top, bottom = ink_band(gray)
    body = bottom - top
    dot = max(w, h) <= 0.5 * body and gap >= 0.3 * body
    sliver = boxes[0][1][1].start <= 1 and w <= 0.6 * body and gap >= 0.15 * body
    if not (dot or sliver):
        return gray
    out = gray.copy()
    out[ndimage.binary_dilation(np.isin(labels, lead), iterations=2)] = 255  # their anti-aliased edges too
    return out


def resize_to_height(gray: np.ndarray, h: int) -> np.ndarray:
    img = Image.fromarray(gray)
    w = max(1, round(img.width * h / img.height))
    return np.asarray(img.resize((w, h), Image.BICUBIC))
