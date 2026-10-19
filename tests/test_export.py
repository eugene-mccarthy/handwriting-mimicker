# tests/test_export.py
import re
import xml.etree.ElementTree as ET

import numpy as np
import pypdfium2 as pdfium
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
    assert root.get("viewBox") == "0 0 5000 4000"  # hundredths of a millimetre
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


def test_pdf_ink_lands_at_placement_with_hole(tmp_path):
    # Square 10..30 mm, hole 15..25 mm, placed with top-left at (100, 50) mm on a 220 x 110 mm page.
    out = tmp_path / "placed.pdf"
    to_pdf([(BLOCK, 100, 50)], out, 220, 110, "#000000")
    img = pdfium.PdfDocument(str(out))[0].render(scale=254 / 72).to_pil().convert("L")
    a = np.asarray(img)  # 10 px per mm; page top-left is (0, 0)
    assert a.shape == (1100, 2200)
    # Square ring spans x 110..130 mm, y 60..80 mm from the top -> px x 1100..1300, y 600..800.
    assert a[620, 1120] < 128  # ink in the ring, near the top-left corner
    assert a[780, 1280] < 128  # ink in the ring, near the bottom-right corner
    assert a[700, 1200] > 200  # even-odd hole at the centre is not filled
    # Nothing drawn above or left of the placed square.
    assert (a[:590, :] > 200).all()
    assert (a[:, :1090] > 200).all()


def test_pdf_cmyk_fill_uses_k_operator(tmp_path):
    out = tmp_path / "cmyk.pdf"
    to_pdf([(BLOCK, 100, 50)], out, 220, 110, "#000000", cmyk=(0, 0, 0, 1))
    content = PdfReader(str(out)).pages[0].get_contents().get_data()
    assert re.search(rb"(?m)^0 0 0 1 k$", content)
    assert b" rg" not in content
