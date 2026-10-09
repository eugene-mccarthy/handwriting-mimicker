"""Split a page of handwriting into clean line images.

Line centres are peaks of the horizontal ink profile; every connected ink component
is assigned to the nearest centre, so descenders/ascenders of neighbours never leak in.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

from hwmimic.imaging import INK

BORDER = 25  # components touching this margin are scan edges / crop marks


@dataclass(frozen=True)
class LineCrop:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in page pixels
    image: np.ndarray  # uint8, white background, only this line's ink


def segment_lines(page: np.ndarray, min_ink: int = 400) -> list[LineCrop]:
    h, w = page.shape
    labels, _ = ndimage.label(page < INK, structure=np.ones((3, 3)))
    comps = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        ys, xs = sl
        if ys.start < BORDER or xs.start < BORDER or ys.stop > h - BORDER or xs.stop > w - BORDER:
            continue
        mask = labels[sl] == i
        area = int(mask.sum())
        if area < 6:
            continue
        cy = float(np.nonzero(mask)[0].mean()) + ys.start
        comps.append((i, (xs.start, ys.start, xs.stop, ys.stop), cy, area))
    if not comps:
        return []
    keep = np.zeros(page.shape, bool)
    for i, (x0, y0, x1, y1), _, _ in comps:
        keep[y0:y1, x0:x1] |= labels[y0:y1, x0:x1] == i
    prof = ndimage.uniform_filter1d(keep.sum(axis=1).astype(float), size=21)
    peaks, _ = find_peaks(prof, distance=40, prominence=prof.max() * 0.08)
    if len(peaks) == 0:
        return []
    groups: list[list] = [[] for _ in peaks]
    for c in comps:
        groups[int(np.argmin(np.abs(peaks - c[2])))].append(c)
    out = []
    for g in groups:
        if not g or sum(c[3] for c in g) < min_ink:
            continue
        x0 = max(0, min(c[1][0] for c in g) - 10)
        y0 = max(0, min(c[1][1] for c in g) - 10)
        x1 = min(w, max(c[1][2] for c in g) + 10)
        y1 = min(h, max(c[1][3] for c in g) + 10)
        sub = labels[y0:y1, x0:x1]
        mask = np.isin(sub, [c[0] for c in g])
        out.append(LineCrop((x0, y0, x1, y1), np.where(mask, page[y0:y1, x0:x1], 255).astype(np.uint8)))
    return out
