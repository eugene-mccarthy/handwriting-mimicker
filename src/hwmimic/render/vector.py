"""Trace a grayscale handwriting image into smooth filled outlines (even-odd)."""
import cv2
import numpy as np
from PIL import Image, ImageFilter
from skimage import measure

PAD = 2


def pen_level(pen: float) -> float:
    """Map pen thickness 0 (thin) .. 1 (bold) to the iso-contour level on ink darkness."""
    return 0.55 - 0.45 * float(np.clip(pen, 0.0, 1.0))


def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    n = float(np.hypot(*ab))
    if n < 1e-9:  # closed contour: split at the farthest point first
        far = int(np.argmax(np.linalg.norm(points - a, axis=1)))
        if far == 0:
            return points[:1]
        return np.vstack([_rdp(points[:far + 1], eps)[:-1], _rdp(points[far:], eps)])
    rel = points - a
    d = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / n
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([_rdp(points[:i + 1], eps)[:-1], _rdp(points[i:], eps)])
    return np.vstack([a, b])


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
        p = _rdp(c[:, ::-1], tolerance)
        if len(p) < 4:
            continue
        polys.append((p - PAD) / upscale)
    return polys
