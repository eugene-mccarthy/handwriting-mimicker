import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from hwmimic.config import PROJECT_ROOT
from hwmimic.intake.pdf import pdf_page_images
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
