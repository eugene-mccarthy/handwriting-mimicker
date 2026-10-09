# tests/test_form_photo.py
import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw, ImageFont

from hwmimic.build import profile_from_form
from hwmimic.form.layout import ROW_COUNT, band_rect, default_prompts
from hwmimic.form.pdf import make_form_pdf
from hwmimic.intake.form_photo import FormNotFound, extract_rows, rectify_form, remove_guides
from hwmimic.profile import Consent


def _filled_photo(tmp_path, rows_written=ROW_COUNT):
    pdf = tmp_path / "form.pdf"
    make_form_pdf(pdf, "Jane", default_prompts())
    dpi = 150
    page = pdfium.PdfDocument(str(pdf))[0].render(scale=dpi / 72).to_pil().convert("RGB")
    d = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=34)
    px = dpi / 25.4
    for r in range(rows_written):
        x0, y0, _, _ = band_rect(r)
        d.text((x0 * px + 10, y0 * px + 6), f"written row {r}", fill=(20, 20, 30), font=font)
    img = np.asarray(page)
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[40, 30], [w + 10, 60], [w - 20, h + 40], [10, h - 10]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w + 60, h + 80), borderValue=(200, 200, 200))


def test_rectify_and_extract_all_rows(tmp_path):
    rect = rectify_form(_filled_photo(tmp_path))
    assert rect.shape == (3508, 2480, 3)
    rows = extract_rows(remove_guides(rect))
    assert len(rows) == ROW_COUNT and all(r is not None for r in rows)
    assert all((r < 170).sum() > 200 for r in rows)


def test_blank_rows_are_none(tmp_path):
    rows = extract_rows(remove_guides(rectify_form(_filled_photo(tmp_path, rows_written=5))))
    assert sum(r is not None for r in rows) == 5


def test_no_markers_raises():
    with pytest.raises(FormNotFound):
        rectify_form(np.full((800, 600, 3), 255, np.uint8))


def test_profile_from_form(tmp_path):
    path = tmp_path / "photo.png"
    Image.fromarray(_filled_photo(tmp_path)).save(path)
    p = profile_from_form("jane", "Jane", path, default_prompts(), Consent("Jane", "2026-10-09", "form"), tmp_path / "profiles")
    assert len(p.lines) == ROW_COUNT and p.lines[3].text == default_prompts()[3]


def test_markers_detectable_on_unwarped_blank_form(tmp_path):
    pdf = tmp_path / "blank.pdf"
    make_form_pdf(pdf, "Jane", default_prompts())
    page = pdfium.PdfDocument(str(pdf))[0].render(scale=150 / 72).to_pil().convert("RGB")
    rect = rectify_form(np.asarray(page))
    assert rect.shape == (3508, 2480, 3)


def test_degenerate_homography_raises(tmp_path, monkeypatch):
    pdf = tmp_path / "blank.pdf"
    make_form_pdf(pdf, "Jane", default_prompts())
    page = pdfium.PdfDocument(str(pdf))[0].render(scale=150 / 72).to_pil().convert("RGB")
    monkeypatch.setattr(cv2, "findHomography", lambda *a, **k: (None, None))
    with pytest.raises(FormNotFound):
        rectify_form(np.asarray(page))


def test_too_few_written_rows_creates_nothing(tmp_path):
    path = tmp_path / "photo.png"
    Image.fromarray(_filled_photo(tmp_path, rows_written=3)).save(path)
    root = tmp_path / "profiles"
    with pytest.raises(ValueError, match="only 3 written rows"):
        profile_from_form("jane", "Jane", path, default_prompts(), None, root)
    assert not root.exists() or not any(root.iterdir())
