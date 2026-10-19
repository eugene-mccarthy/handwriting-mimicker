import json

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from hwmimic.config import PROJECT_ROOT
from hwmimic.intake.segment import segment_lines
from hwmimic.intake.spacing import measure_spacing

WORDS = "summer means more running on warm evenings"


def _page(rows: list[float], indents: dict[int, int] | None = None) -> list:
    """A page with a line of writing at each of `rows` (baselines' tops, in px)."""
    img = Image.new("L", (1400, int(max(rows)) + 200), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=40)
    for i, y in enumerate(rows):
        d.text((100 + (indents or {}).get(i, 0), y), WORDS, fill=0, font=font)
    return segment_lines(np.asarray(img))


def test_wider_lines_measure_as_more_spacing():
    tight = measure_spacing([_page([100 + 60 * i for i in range(6)])])
    loose = measure_spacing([_page([100 + 90 * i for i in range(6)])])
    assert set(tight) == {"line_spacing"}  # no paragraphs shown: no gap measured
    assert loose["line_spacing"] / tight["line_spacing"] == pytest.approx(1.5, abs=0.15)


def test_a_paragraph_break_is_measured_in_lines():
    step = 110
    rows = [100 + step * i for i in range(4)] + [100 + step * (i + 1.0) for i in range(4, 8)]  # one line's gap
    m = measure_spacing([_page(rows)])
    assert m["para_gap"] == pytest.approx(1.0, abs=0.15)
    assert m["line_spacing"] == measure_spacing([_page([100 + step * i for i in range(8)])])["line_spacing"]


def test_indented_paragraphs_have_no_gap():
    m = measure_spacing([_page([100 + 100 * i for i in range(6)], indents={3: 160})])
    assert m["para_gap"] == 0.0


def test_too_few_lines_measure_nothing_and_skipped_lines_break_the_run():
    rows = [100 + 100 * i for i in range(4)]
    assert measure_spacing([_page(rows[:3])]) == {}
    assert measure_spacing([_page(rows)], skip={1}) == {}  # steps 0-1 and 1-2 are gone
    assert "line_spacing" in measure_spacing([_page(rows)])


# Checked by eye: Belfairs leaves about a line between paragraphs, Chalkwell one and a half to two.
@pytest.mark.parametrize("slug,spacing,gap", [("belfairs", 1.4, 0.9), ("chalkwell", 1.1, 1.7)])
def test_sample_letters(slug, spacing, gap):
    from hwmimic.intake.pdf import pdf_page_images
    f = json.loads((PROJECT_ROOT / "tests/fixtures/sample_letters.json").read_text(encoding="utf-8"))[slug]
    pdf = PROJECT_ROOT / f["pdf"]
    if not pdf.exists():
        pytest.skip("sample letters not present")
    m = measure_spacing([segment_lines(p) for p in pdf_page_images(pdf)], set(f["exclude"]))
    assert m["line_spacing"] == pytest.approx(spacing, abs=0.15)
    assert m["para_gap"] == pytest.approx(gap, abs=0.3)
