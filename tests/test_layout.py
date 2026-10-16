import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hwmimic.imaging import ink_band
from hwmimic.layout import (PT_MM, Style, TextBox, body_mm, chars_per_line, engine_chars, format_address,
                            join_segments, layout_block, normalise_postcode, split_for_engine, wrap_text)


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


def test_lines_fill_the_box_and_the_engine_limit_is_separate():
    m = {"wpc64": 25.0, "body64": 20.0}  # a wide hand: ~32 characters fill the engine's 1024 px
    assert engine_chars(m) == int(1024 * 0.8 / 25.0)
    assert chars_per_line(1000, 8, m) > engine_chars(m)  # longer lines are written in pieces
    assert engine_chars({}) == 0


def test_split_for_engine_makes_few_even_pieces_at_spaces():
    text = "It is with great regret that I inform you that Cllr Stuart Allen"
    parts = split_for_engine(text, 34)
    assert " ".join(parts) == text and len(parts) == 2 and all(len(p) <= 34 for p in parts)
    three = split_for_engine(text, 32)  # no break gives two pieces of 32 or less
    assert " ".join(three) == text and len(three) == 3
    assert max(map(len, three)) - min(map(len, three)) < 8  # even, not two long and a stub
    assert split_for_engine("short", 32) == ["short"] and split_for_engine("x" * 40, 32) == ["x" * 40]
    assert split_for_engine(text, 0) == [text]


def test_join_segments_lines_up_baselines_with_a_gap():
    a, b = _line("first part", 300), _line("second part", 300)
    b_low = np.vstack([np.full((10, 300), 255, np.uint8), b])[:64]  # written 10 px lower
    joined = join_segments([a, b_low], gap_px=12)
    left, right = joined[:, :joined.shape[1] // 2], joined[:, joined.shape[1] // 2:]
    assert abs(ink_band(left)[1] - ink_band(right)[1]) <= 2  # same baseline
    cols = np.flatnonzero((joined < 128).any(0))
    assert joined.shape[1] < 600 and cols[0] < 5  # sides trimmed


def test_every_line_gets_the_same_scale():
    # A lowercase line and one full of capitals and descenders measure different letter
    # bodies; laid out with the hand's body height, both keep the engine's proportions.
    low, tall = _line("minimum annum", 400), _line("Hydrology Typhoon", 400)
    assert ink_band(low) != ink_band(tall)
    style = Style(size_pt=14, natural=False)
    block = layout_block([low, tall], TextBox(400, 80), style, 0, body=20.0)
    px = [np.ptp(np.flatnonzero((im < 128).any(0))) for im in (low, tall)]
    mm = [b[2] - b[0] for b in block.line_boxes]
    assert abs(mm[0] / px[0] - mm[1] / px[1]) < 0.01 * body_mm(14) / 20.0 * 5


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
