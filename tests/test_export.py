# tests/test_export.py
import xml.etree.ElementTree as ET

import numpy as np
from pypdf import PdfReader
from reportlab.pdfgen import canvas

from hwmimic.export import to_pdf, to_png, to_svg
from hwmimic.layout import Block

SQUARE = np.array([[10, 10], [30, 10], [30, 30], [10, 30]], float)
HOLE = np.array([[15, 15], [25, 15], [25, 25], [15, 25]], float)
BLOCK = Block([SQUARE, HOLE], 50, 40, False)


def test_svg_filled_paths_physical_size():
    svg = to_svg(BLOCK, "#1a2a6c")
    root = ET.fromstring(svg)
    assert root.get("width") == "50mm" and root.get("height") == "40mm"
    assert root.get("viewBox") == "0 0 50 40"
    paths = root.findall("{http://www.w3.org/2000/svg}path")
    assert len(paths) == 1
    assert paths[0].get("fill") == "#1a2a6c" and paths[0].get("fill-rule") == "evenodd"
    assert "stroke" not in svg


def test_png_even_odd_hole_is_transparent():
    img = to_png(BLOCK, "#000000", dpi=254)  # 10 px per mm
    a = np.asarray(img)[..., 3]
    assert img.size == (500, 400)
    assert a[120, 120] == 255  # inside square ring
    assert a[200, 200] == 0  # inside hole
    assert a[5, 5] == 0


def test_pdf_page_size_and_background(tmp_path):
    bg = tmp_path / "bg.pdf"
    c = canvas.Canvas(str(bg), pagesize=(220 * 72 / 25.4, 110 * 72 / 25.4))
    c.drawString(20, 20, "Election Communication")
    c.save()
    out = tmp_path / "out.pdf"
    to_pdf([(BLOCK, 100, 50)], out, 220, 110, "#000000", background=bg)
    r = PdfReader(str(out))
    w, h = float(r.pages[0].mediabox.width), float(r.pages[0].mediabox.height)
    assert abs(w - 220 * 72 / 25.4) < 0.5 and abs(h - 110 * 72 / 25.4) < 0.5
    assert "Election Communication" in r.pages[0].extract_text()
