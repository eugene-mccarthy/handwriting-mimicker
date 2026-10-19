import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from hwmimic.config import PROJECT_ROOT
from hwmimic.intake.pdf import page_images, pdf_page_images
from hwmimic.intake.segment import segment_lines


def _synthetic_page(n_lines=5):
    img = Image.new("L", (1200, 900), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=40)
    for i in range(n_lines):
        d.text((80, 80 + i * 140), f"line number {i} with some words", fill=0, font=font)
    return np.asarray(img)


def test_segments_synthetic_lines_in_order():
    crops = segment_lines(_synthetic_page(5))
    assert len(crops) == 5
    tops = [c.box[1] for c in crops]
    assert tops == sorted(tops)
    for c in crops:
        assert c.image.dtype == np.uint8 and (c.image < 170).sum() > 400


@pytest.mark.parametrize("fmt,suffix", [("PDF", ".pdf"), ("JPEG", ".jpg"), ("PNG", ".png")])
def test_letter_pages_read_from_pdf_or_image(tmp_path, fmt, suffix):
    path = tmp_path / f"letter{suffix}"
    Image.fromarray(_synthetic_page(4)).save(path, fmt)
    pages = page_images(path)
    assert len(pages) == 1 and pages[0].dtype == np.uint8 and pages[0].ndim == 2
    assert len(segment_lines(pages[0])) == 4


def test_phone_photo_is_turned_upright(tmp_path):
    # Phones store the picture sideways and record the rotation in EXIF; lines must still run across the page.
    sideways = Image.fromarray(_synthetic_page(4)).rotate(90, expand=True)
    exif = Image.Exif()
    exif[0x0112] = 6  # Orientation: rotate 90° clockwise to view
    path = tmp_path / "photo.jpg"
    sideways.convert("RGB").save(path, "JPEG", exif=exif)
    (page,) = page_images(path)
    assert page.shape == (900, 1200)
    assert len(segment_lines(page)) == 4


def test_pdf_detected_by_content_not_name(tmp_path):
    path = tmp_path / "upload"  # browsers can send a file with no extension
    Image.fromarray(_synthetic_page(2)).save(path, "PDF")
    assert len(page_images(path)) == 1


@pytest.mark.parametrize("pdf,counts", [
    ("PRINT_EOP_Belfairs.pdf", [29, 25]),
    ("PRINT_EOP_Chalkwell.pdf", [21, 18]),
])
def test_golden_line_counts_on_sample_letters(pdf, counts):
    path = PROJECT_ROOT / pdf
    if not path.exists():
        pytest.skip("sample letters not present")
    pages = pdf_page_images(path)
    assert [len(segment_lines(p)) for p in pages] == counts
