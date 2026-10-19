"""Trace a grayscale handwriting image into smooth filled outlines (even-odd)."""
import cv2
import numpy as np
from PIL import Image, ImageFilter
from skimage import measure

PAD = 2


def pen_level(pen: float) -> float:
    """Map pen thickness 0 (thin) .. 1 (bold) to the iso-contour level on ink darkness."""
    return 0.55 - 0.45 * float(np.clip(pen, 0.0, 1.0))


def _simplify(contour: np.ndarray, eps: float) -> np.ndarray:
    """Douglas-Peucker: the contour's closed outline with points that lie within `eps` of a
    straight line between their neighbours dropped (done by OpenCV: much faster than Python)."""
    pts = contour[:-1] if np.allclose(contour[0], contour[-1]) else contour
    return cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), eps, True).reshape(-1, 2).astype(float)


def trace_outlines(gray: np.ndarray, level: float = 0.3, upscale: int = 4, tolerance: float = 0.35,
                   widen: float = 0.0) -> list[np.ndarray]:
    """`widen` thickens (or, negative, thins) every stroke by that many source pixels in all."""
    img = Image.fromarray(gray)
    big = img.resize((img.width * upscale, img.height * upscale), Image.BICUBIC)
    big = big.filter(ImageFilter.GaussianBlur(upscale * 0.6))
    ink = 1.0 - np.asarray(big, dtype=np.float32) / 255.0
    r = int(round(abs(widen) * upscale / 2))  # each side grows or shrinks by half
    if r:
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        ink = (cv2.dilate if widen > 0 else cv2.erode)(ink, disk)
    ink = np.pad(ink.astype(float), PAD)
    polys = []
    for c in measure.find_contours(ink, level):
        if len(c) < 8:
            continue
        p = _simplify(c[:, ::-1], tolerance)
        if len(p) < 4:
            continue
        polys.append((p - PAD) / upscale)
    return polys


def _smooth_noise(n: int, cell: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth random values, one per sample, varying over about `cell` samples."""
    knots = rng.standard_normal(int(n / cell) + 3)
    x = np.arange(n) / cell
    i = x.astype(int)
    f = x - i
    f = f * f * (3 - 2 * f)
    return knots[i] * (1 - f) + knots[i + 1] * f


def roughen(polys: list[np.ndarray], amplitude: float, rng: np.random.Generator, step: float = 0.12,
            grain: float = 0.3) -> list[np.ndarray]:
    """Give outlines the ragged edge of a marker or charcoal on paper: every point moves
    along the outline's normal by a smooth random amount (up to about `amplitude`, in the
    outlines' own units), at `step` spacing, varying over about `grain`. Tiny outlines
    (dots, specks) are left alone."""
    out = []
    for p in polys:
        closed = np.vstack([p, p[:1]])
        along = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
        if along[-1] < 4 * step:
            out.append(p)
            continue
        n = max(8, int(along[-1] / step))
        t = np.linspace(0, along[-1], n, endpoint=False)
        x, y = np.interp(t, along, closed[:, 0]), np.interp(t, along, closed[:, 1])
        dx, dy = np.roll(x, -1) - np.roll(x, 1), np.roll(y, -1) - np.roll(y, 1)
        norm = np.hypot(dx, dy) + 1e-9
        shift = (0.7 * _smooth_noise(n, grain / step, rng) + 0.5 * _smooth_noise(n, grain / step / 3, rng)) * amplitude
        out.append(np.stack([x + dy / norm * shift, y - dx / norm * shift], 1))
    return out
