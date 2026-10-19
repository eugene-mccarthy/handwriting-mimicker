"""Small grayscale-image helpers shared by intake, profile and render."""
import cv2
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

INK = 170  # grey level below which a pixel counts as ink
# How far a hand's letters reach above and below their letter bodies: as far as all but the
# furthest 2% of its marks reach, plus a quarter of a letter body.
REACH_PERCENTILE, REACH_MARGIN = 98, 0.25
# Ink beyond that reach holding this much pen stroke (in letter bodies) is another line's
# writing that came along when the line was cut from its page: a neighbour's "g" or a whole
# word. A hand's own tails and loops hold less: 2.1 at most in the fonts so far, against 2.9
# and more for a stray letter with a bowl. A lone stray "s" or "n" (about 1.5-2) touching the
# line stays: it can't be told from a long tail.
STRAY_STROKE = 2.5
# A mark entirely beyond the reach, clear of the line's letters, with at least this much ink
# (in letter bodies squared) is a letter of another line, not a dot or comma of this one.
STRAY_LETTER = 0.15


def ink_mask(gray: np.ndarray) -> np.ndarray:
    return gray < INK


def ink_band(gray: np.ndarray, lo: float = 10, hi: float = 90) -> tuple[int, int]:
    """Rows bounding the central mass of ink (robust to ascenders/descenders)."""
    rows = np.nonzero(ink_mask(gray))[0]
    if len(rows) == 0:
        return 0, gray.shape[0]
    top, bottom = np.percentile(rows, [lo, hi])
    return int(top), max(int(top) + 1, int(np.ceil(bottom)))


def letter_band(gray: np.ndarray) -> tuple[int, int]:
    """Rows of a line's letter bodies. Ascenders, descenders and stray marks hardly move it."""
    return row_band(ink_mask(gray).sum(1))


def row_band(ink_per_row: np.ndarray) -> tuple[int, int]:
    """The run of rows around the inkiest one that hold at least half as much ink."""
    rows = np.convolve(ink_per_row.astype(float), np.ones(3) / 3, "same")
    if not rows.any():
        return 0, len(rows)
    peak = int(rows.argmax())
    low = np.flatnonzero(rows < 0.5 * rows[peak])
    above, below = low[low < peak], low[low > peak]
    return (int(above.max()) + 1 if len(above) else 0), (int(below.min()) if len(below) else len(rows))


def _marks(gray: np.ndarray):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink_mask(gray).astype(np.uint8), connectivity=8)
    return labels, [stats[k] for k in range(1, n)]


def hand_reach(lines: list[np.ndarray]) -> tuple[float, float]:
    """How far, in letter bodies, a hand's marks reach above and below its letter bodies,
    from all the lines of one letter or font."""
    up, down = [], []
    for gray in lines:
        top, bottom = letter_band(gray)
        body = bottom - top
        if body < 2:
            continue
        for x, y, w, h, area in _marks(gray)[1]:
            if area >= 0.02 * body ** 2:  # dots and specks say nothing about reach
                up.append((top - y) / body)
                down.append((y + h - bottom) / body)
    if not up:
        return 1.5, 1.5
    return (float(np.percentile(up, REACH_PERCENTILE)) + REACH_MARGIN,
            float(np.percentile(down, REACH_PERCENTILE)) + REACH_MARGIN)


def drop_stray_marks(gray: np.ndarray, reach: tuple[float, float]) -> np.ndarray:
    """Wipe the writing of the lines above and below that came along when this line was cut
    from its page (`reach` from hand_reach). Where a neighbour's letter touches one of this
    line's, only the part beyond the hand's reach goes. Returns the image itself if nothing
    was wiped."""
    top, bottom = letter_band(gray)
    body = bottom - top
    if body < 2:
        return gray
    up, down = top - reach[0] * body, bottom + reach[1] * body
    labels, marks = _marks(gray)
    wipe = np.zeros(gray.shape, bool)
    for k, (x, y, w, h, area) in enumerate(marks, start=1):
        if y >= up and y + h <= down:
            continue
        sl = (slice(y, y + h), slice(x, x + w))
        mark = labels[sl] == k
        if (y + h <= up or y >= down) and area >= STRAY_LETTER * body ** 2:
            wipe[sl] |= mark  # a letter of its own, wholly beyond the reach
            continue
        rows = np.arange(y, y + h)[:, None]
        beyond = mark & ((rows < up) | (rows >= down))
        if skeletonize(beyond).sum() < STRAY_STROKE * body:
            continue
        wipe[sl] |= mark if y + h <= top or y >= bottom else beyond  # a mark clear of the letters goes whole
    if not wipe.any():
        return gray
    # The grey fringe around the wiped ink goes with it, but none of the line's own ink.
    fringe = cv2.dilate(wipe.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    out = gray.copy()
    out[fringe & ~(ink_mask(gray) & ~wipe)] = 255
    return out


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
