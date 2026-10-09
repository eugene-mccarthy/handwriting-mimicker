"""Render the personalised sample form as a PDF."""
import io
from pathlib import Path

import cv2
from PIL import Image
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfgen import canvas

from hwmimic.form.layout import (GUIDE_RGB, MARKER_IDS, MARKER_MM, PAGE_H, PAGE_W, ROW_COUNT, band_rect,
                                 marker_origin, prompt_y)

CONSENT = ("I consent to my handwriting on this form being used to generate handwriting in my style "
           "for my own campaign correspondence. It will not be used to create signatures.")


def _y(top_mm: float) -> float:
    return (PAGE_H - top_mm) * mm


def _marker(i: int) -> ImageReader:
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    img = cv2.aruco.generateImageMarker(d, i, 240)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    buf.seek(0)
    return ImageReader(buf)


def make_form_pdf(path: Path, candidate_name: str, prompts: list[str]) -> None:
    if len(prompts) != ROW_COUNT:
        raise ValueError(f"need {ROW_COUNT} prompts")
    c = canvas.Canvas(str(path), pagesize=(PAGE_W * mm, PAGE_H * mm))
    for i in MARKER_IDS:
        x, y = marker_origin(i)
        c.drawImage(_marker(i), x * mm, _y(y + MARKER_MM), MARKER_MM * mm, MARKER_MM * mm)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(25 * mm, _y(17), f"Handwriting sample: {candidate_name}")
    c.setFont("Helvetica", 9)
    c.drawString(25 * mm, _y(24), "Copy each line in your normal handwriting, in the blue band beneath it. Use a dark pen.")
    r, g, b = (v / 255 for v in GUIDE_RGB)
    for row, text in enumerate(prompts):
        c.setFillColorRGB(0.35, 0.35, 0.35)
        c.setFont("Helvetica", 10)
        c.drawString(20 * mm, _y(prompt_y(row) + 4), text)
        x0, y0, x1, y1 = band_rect(row)
        c.setStrokeColorRGB(r, g, b)
        c.setLineWidth(0.6)
        c.rect(x0 * mm, _y(y1), (x1 - x0) * mm, (y1 - y0) * mm, stroke=1, fill=0)
        c.line(x0 * mm, _y(y1 - 2.5), x1 * mm, _y(y1 - 2.5))  # faint baseline
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica", 8)
    t = c.beginText(25 * mm, _y(262))
    for chunk in simpleSplit(CONSENT, "Helvetica", 8, 160 * mm):
        t.textLine(chunk)
    c.drawText(t)
    c.drawString(25 * mm, _y(276), "Signed: ______________________________     Date: ______________")
    c.showPage()
    c.save()
