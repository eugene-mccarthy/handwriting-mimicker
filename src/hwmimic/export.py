"""Write laid-out handwriting blocks as SVG (filled paths), transparent PNG, or vector PDF."""
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw
from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import CMYKColor, HexColor
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.pdfgen.canvas import FILL_EVEN_ODD

from hwmimic.layout import Block


SVG_UNIT = 100  # SVG coordinates in hundredths of a millimetre, as whole numbers
SVG_TOLERANCE = 1.5  # a point this close (in those units) to the line between its neighbours is left out


def _thin(q: np.ndarray, tol: float, passes: int = 4) -> np.ndarray:
    """An outline's points without those lying (within about `tol`) on the straight line between
    their neighbours: the shape is the same to well under a printer's dot. Each pass leaves out
    alternate such points, so no two neighbours go at once."""
    for k in range(passes):
        if len(q) < 6:
            break
        prev, nxt = np.roll(q, 1, 0), np.roll(q, -1, 0)
        a, b = (q - prev).astype(float), (nxt - prev).astype(float)
        n = np.hypot(b[:, 0], b[:, 1])
        off = np.where(n > 0, np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / np.maximum(n, 1e-9), np.hypot(a[:, 0], a[:, 1]))
        drop = (off <= tol) & (np.arange(len(q)) % 2 == k % 2)
        q = q[~drop]
    return q


def _num_pairs(steps: np.ndarray) -> str:
    """Steps as compact SVG numbers: a minus sign separates numbers as well as a space does."""
    return " ".join(map(str, steps.ravel().tolist())).replace(" -", "-")


def to_svg(block: Block, colour: str) -> str:
    """The block's outlines as one compact path: each outline's first point, then relative steps."""
    parts = []
    for p in block.polygons:
        if len(p) < 3:
            continue
        q = np.round(np.asarray(p) * SVG_UNIT).astype(np.int64)
        q = q[np.r_[True, np.any(q[1:] != q[:-1], axis=1)]]
        q = _thin(q, SVG_TOLERANCE) if len(q) > 3 else q
        if len(q) < 3:
            continue
        parts.append(f"M{q[0, 0]} {q[0, 1]}l{_num_pairs(np.diff(q, axis=0))}z")
    w, h = block.width_mm, block.height_mm
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:g}mm" height="{h:g}mm" '
            f'viewBox="0 0 {round(w * SVG_UNIT)} {round(h * SVG_UNIT)}"><path fill="{colour}" fill-rule="evenodd" '
            f'd="{"".join(parts)}"/></svg>')


def to_png(block: Block, colour: str, dpi: int = 300) -> Image.Image:
    k = dpi / 25.4
    w, h = round(block.width_mm * k), round(block.height_mm * k)
    acc = np.zeros((h, w), bool)
    for p in block.polygons:
        if len(p) < 3:
            continue
        layer = Image.new("L", (w, h), 0)
        ImageDraw.Draw(layer).polygon([tuple(pt) for pt in p * k], fill=255)
        acc ^= np.asarray(layer) > 0
    r, g, b = ImageColor.getrgb(colour)
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = r, g, b
    rgba[..., 3] = np.where(acc, 255, 0)
    return Image.fromarray(rgba, "RGBA")


def _draw(c: canvas.Canvas, block: Block, x_mm: float, y_mm: float, page_h_mm: float) -> None:
    path = c.beginPath()
    for p in block.polygons:
        if len(p) < 3:
            continue
        pts = [((x_mm + x) * mm, (page_h_mm - (y_mm + y)) * mm) for x, y in p]
        path.moveTo(*pts[0])
        for pt in pts[1:]:
            path.lineTo(*pt)
        path.close()
    c.drawPath(path, stroke=0, fill=1, fillMode=FILL_EVEN_ODD)


def to_pdf_pages(pages: list[Block], path: Path, page_w_mm: float, page_h_mm: float, colour: str,
                 x_mm: float = 0.0, y_mm: float = 0.0) -> None:
    """One PDF page per block, each block placed at the same spot on its page."""
    c = canvas.Canvas(str(path), pagesize=(page_w_mm * mm, page_h_mm * mm))
    c.setFillColor(HexColor(colour))
    for block in pages:
        _draw(c, block, x_mm, y_mm, page_h_mm)
        c.showPage()
    c.save()


def to_pdf(placements: list[tuple[Block, float, float]], path: Path, page_w_mm: float, page_h_mm: float,
           colour: str, background: Path | None = None, cmyk: tuple[float, float, float, float] | None = None) -> None:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(page_w_mm * mm, page_h_mm * mm))
    c.setFillColor(CMYKColor(*cmyk) if cmyk else HexColor(colour))
    for block, x, y in placements:
        _draw(c, block, x, y, page_h_mm)
    c.showPage()
    c.save()
    overlay = PdfReader(io.BytesIO(buf.getvalue())).pages[0]
    writer = PdfWriter()
    if background:
        page = writer.add_page(PdfReader(str(background)).pages[0])
        page.merge_page(overlay)
    else:
        writer.add_page(overlay)
    with open(path, "wb") as f:
        writer.write(f)
