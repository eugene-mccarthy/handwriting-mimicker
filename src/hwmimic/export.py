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


def to_svg(block: Block, colour: str) -> str:
    d = " ".join("M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in p) + "Z" for p in block.polygons)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{block.width_mm:g}mm" height="{block.height_mm:g}mm" '
            f'viewBox="0 0 {block.width_mm:g} {block.height_mm:g}"><path fill="{colour}" fill-rule="evenodd" d="{d}"/></svg>')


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
