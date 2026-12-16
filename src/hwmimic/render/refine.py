"""Optional finishing passes. Work on the generated copy, never the writer's references."""
import cv2
import numpy as np

from hwmimic.imaging import INK


def strengthen(gray: np.ndarray, amount: float) -> np.ndarray:
    """Lift locally pale strokes without darkening white paper or widening dense ink.

    The local maximum distinguishes a light stroke from the fringe of a dark one.
    The lower cutoff avoids amplifying faint background noise. No gap closing:
    counters, dots and punctuation are especially important in names and addresses.
    """
    if not amount:
        return gray
    ink = 1.0 - gray.astype(np.float32) / 255
    peak = cv2.dilate(ink, np.ones((5, 5), np.uint8))
    support = np.clip((ink - .075) / .12, 0, 1)
    gain = np.clip(.84 / np.maximum(peak, .1) - 1, 0, 1.65)
    return np.rint(255 * (1 - ink * (1 + amount * support * gain))).clip(0, 255).astype(np.uint8)


def _baseline(gray: np.ndarray, body: float, x: np.ndarray) -> np.ndarray:
    """Estimate slow vertical drift from lower ink quantiles in overlapping windows.

    Ignore short lines and sparse windows. Smooth across several letters so that
    descenders, accents and isolated capitals aren't individually pulled into line.
    """
    cols, rows = np.nonzero((gray < INK).T)
    if not len(cols) or np.ptp(cols) < 4 * body:
        return np.zeros_like(x)
    start, end = int(cols.min()), int(cols.max())
    centres, lows = [], []
    for mid in np.arange(start + body, end, body):
        a, b = np.searchsorted(cols, [mid - 1.35 * body, mid + 1.35 * body])
        near = rows[a:b]
        if len(near) >= max(8, .12 * body ** 2):
            centres.append(mid)
            lows.append(np.percentile(near, 84))
    if len(lows) < 4:
        return np.zeros_like(x)
    lows = np.asarray(lows)
    residual = np.clip(lows - np.median(lows), -.50 * body, .50 * body)
    smooth = np.convolve(np.pad(residual, 2, mode="edge"), np.array([1, 2, 3, 2, 1]) / 9, "valid")
    return np.interp(x, centres, smooth)


def _regularise_gaps(x: np.ndarray, gaps: list[tuple[int, int]], body: float) -> np.ndarray:
    """Share space between existing word gaps. Preserve width and joined ink."""
    if len(gaps) < 2:
        return np.zeros_like(x)
    # Only move across clear columns in the actual trace, including widened strokes.
    ordered = np.sort(x)
    mid = np.array([(a + b) / 2 for a, b in gaps])
    idx = np.searchsorted(ordered, mid)
    idx = np.unique(idx[(idx > 0) & (idx < len(ordered))])
    left, right = ordered[idx - 1], ordered[idx]
    widths = right - left
    keep = (widths > .22 * body) & (widths < 2.5 * body)
    left, right, widths = left[keep], right[keep], widths[keep]
    if len(widths) < 2:
        return np.zeros_like(x)
    delta = widths.mean() - widths
    delta *= min(.55, .30 * body / max(.01, np.max(np.abs(delta))))
    offsets = np.r_[0., np.cumsum(delta)]
    return np.interp(x, np.column_stack((left, right)).ravel(),
                     np.column_stack((offsets[:-1], offsets[1:])).ravel())


def finish(polys: list[np.ndarray], gray: np.ndarray, bottom: float, body: float,
           gaps: list[tuple[int, int]], neatness: float, variation: float,
           seed: int, line: int) -> list[np.ndarray]:
    """Apply the same spatial field to every outline, including holes and dots."""
    if not polys or not (neatness or variation):
        return polys
    points = np.concatenate(polys)
    x, y = points.T
    if neatness:
        y -= neatness * _baseline(gray, body, x)
        x += neatness * _regularise_gaps(x, gaps, body)
    if variation:
        # A separate stream keeps line placement and texture stable as sliders move.
        rng = np.random.default_rng([seed % (1 << 64), line, 3741])
        lo, hi = x.min(), x.max()
        knots = np.linspace(lo, hi, max(3, 1 + round((hi - lo) / (2.3 * body))))
        if hi - lo >= body:
            def field():
                values = rng.uniform(-1., 1., len(knots))
                return np.interp(x, knots, values) * variation

            # Gradual changes of height, baseline and rhythm. Anchor both ends
            # horizontally so that variation never changes the line's advance.
            y += (y - bottom) * .065 * field() + body * .075 * field()
            dx = .085 * body * field()
            x += dx - np.interp(x, [lo, hi], [dx[x.argmin()], dx[x.argmax()]])
    return np.split(points, np.cumsum([len(p) for p in polys[:-1]]))


def prepare_line(gray: np.ndarray) -> np.ndarray:
    """Flatten slow paper shadows on a cropped line, keeping the scan untouched."""
    h, w = gray.shape
    if h < 8 or w < 8 or w > 50 * h:
        raise ValueError("Choose a closer crop of one readable line.")
    # Retain detail from scans while bounding the 4x contour tracing workspace.
    height = min(max(h, 64), 160, int(4000 * h / w))
    small = cv2.resize(gray, (max(1, round(height * w / h)), height),
                       interpolation=cv2.INTER_AREA if h > height else cv2.INTER_CUBIC)
    window = 2 * round(height / 6) + 1
    paper = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((window, window), np.uint8))
    paper = cv2.GaussianBlur(paper, (0, 0), height / 16)
    contrast = np.maximum(paper.astype(np.float32) - small, 0)
    peak = np.percentile(contrast, 99.5)
    if peak < 14:
        raise ValueError("Too little ink detected. Crop closer or try a sharper scan.")
    ink = np.clip((contrast - 5) / max(peak - 5, 55), 0, 1)
    return np.rint(255 * (1 - ink)).astype(np.uint8)
