import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hwmimic.layout import (PT_MM, Style, TextBox, chars_per_line, format_address, layout_block,
                            normalise_postcode, wrap_text)


def _line(text="handwriting line", w=400):
    img = Image.new("L", (w, 64), 255)
    ImageDraw.Draw(img).text((5, 12), text, fill=0, font=ImageFont.load_default(size=30))
    return np.asarray(img)


def test_wrap_text():
    assert wrap_text("one two three four five", 9) == ["one two", "three", "four five"]
    assert wrap_text("a\nb c", 50) == ["a", "b c"]


def test_chars_per_line_scales_with_box_and_size():
    m = {"wpc64": 20.0, "body64": 16.0}
    assert chars_per_line(200, 12, m) > chars_per_line(100, 12, m) > chars_per_line(100, 24, m)
    assert chars_per_line(1, 40, m) == 8


def test_layout_left_aligned_fits_and_scales_to_size():
    box = TextBox(150, 60)
    block = layout_block([_line(), _line()], box, Style(size_pt=14, natural=False), seed=0)
    pts = np.concatenate(block.polygons)
    assert not block.overflow
    assert pts[:, 0].min() >= 0 and pts[:, 0].max() <= 150
    assert pts[:, 1].min() >= 0 and pts[:, 1].max() <= 60
    # two lines -> two baselines roughly one line-spacing apart
    assert pts[:, 1].max() - pts[:, 1].min() > 14 * PT_MM * 1.6 * 0.8


def test_layout_reports_overflow():
    block = layout_block([_line(w=900)] * 6, TextBox(40, 10), Style(size_pt=20, natural=False), seed=0)
    assert block.overflow


def test_right_alignment_touches_right_edge():
    block = layout_block([_line()], TextBox(150, 30, align="right"), Style(natural=False), seed=0)
    assert abs(np.concatenate(block.polygons)[:, 0].max() - 150) < 2


def test_address_formatting():
    assert normalise_postcode(" ss92na ") == "SS9 2NA"
    assert format_address(["Mrs Helen Carter,"], ["27 Marine Parade,"], "Leigh-on-Sea.", "ss9 2na") == [
        "Mrs Helen Carter", "27 Marine Parade", "LEIGH-ON-SEA", "SS9 2NA"]


def test_chars_per_line_rejects_empty_metrics():
    import pytest
    for m in ({}, {"wpc64": 0.0, "body64": 20.0}, {"wpc64": 10.0, "body64": 0.0}):
        with pytest.raises(ValueError, match="no usable metrics"):
            chars_per_line(100, 14, m)


def test_chars_per_line_capped_at_engine_line_length():
    m = {"wpc64": 25.0, "body64": 20.0}  # a wide hand: ~32 characters fill the engine's 1024 px
    assert chars_per_line(1000, 8, m) == int(1024 * 0.8 / 25.0)


def test_line_width_estimate_matches_traced_outlines():
    from PIL import Image, ImageDraw, ImageFont
    from hwmimic.layout import line_width_mm
    img = Image.new("L", (700, 64), 255)
    ImageDraw.Draw(img).text((20, 14), "Dear Mrs Carter, thank you", fill=0, font=ImageFont.load_default(size=30))
    gray = np.asarray(img)
    for pen in (0.0, 0.5, 1.0):
        style = Style(size_pt=14, pen=pen, natural=False)
        traced = layout_block([gray], TextBox(1e6, 1e6), style, 0).content_width()
        assert traced * 0.99 <= line_width_mm(gray, style) <= traced * 1.04
