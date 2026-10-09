"""Find the sample form in a photo/scan, flatten it, strip guides, cut out each written row."""
import cv2
import numpy as np

from hwmimic.form.layout import MARKER_IDS, MARKER_MM, PAGE_H, PAGE_W, ROW_COUNT, band_rect, marker_origin
from hwmimic.imaging import ink_mask, trim

RES = 300 / 25.4
OUT_W, OUT_H = round(PAGE_W * RES), round(PAGE_H * RES)


class FormNotFound(RuntimeError):
    pass


def rectify_form(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        raise FormNotFound("no form markers found")
    found = {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}
    src, dst = [], []
    for i in MARKER_IDS:
        if i not in found:
            continue
        x, y = marker_origin(i)
        ideal = np.array([[x, y], [x + MARKER_MM, y], [x + MARKER_MM, y + MARKER_MM], [x, y + MARKER_MM]]) * RES
        src.extend(found[i])
        dst.extend(ideal)
    if len(src) < 12:
        raise FormNotFound(f"need at least 3 of 4 markers, found {len(src) // 4}")
    H, _ = cv2.findHomography(np.float32(src), np.float32(dst))
    if H is None:
        raise FormNotFound("could not compute the form's perspective from the markers found")
    return cv2.warpPerspective(rgb, H, (OUT_W, OUT_H), borderValue=(255, 255, 255))


def remove_guides(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., k].astype(int) for k in range(3))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blue = (b - r > 25) & (gray > 120)
    return np.where(blue, 255, gray).astype(np.uint8)


def extract_rows(gray: np.ndarray, min_ink: int = 150) -> list[np.ndarray | None]:
    rows: list[np.ndarray | None] = []
    for row in range(ROW_COUNT):
        x0, y0, x1, y1 = band_rect(row)
        crop = gray[round((y0 - 1) * RES):round((y1 + 3) * RES), round((x0 - 1) * RES):round((x1 + 1) * RES)]
        crop = np.where(gray_border_mask(crop), 255, crop).astype(np.uint8)
        rows.append(trim(crop) if ink_mask(crop).sum() >= min_ink else None)
    return rows


def gray_border_mask(crop: np.ndarray, width: int = 6) -> np.ndarray:
    """Blank the outermost pixels, where leftover guide-box lines can sit after warping."""
    m = np.zeros(crop.shape, bool)
    m[:width], m[-width:], m[:, :width], m[:, -width:] = True, True, True, True
    return m
