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


def test_a_line_a_touch_too_wide_is_narrowed_to_fit():
    line = _line("a line that is slightly too long", 400)
    style = Style(size_pt=14, natural=True)
    natural = layout_block([line], TextBox(1000, 30), style, 0).content_width()
    block = layout_block([line], TextBox(natural / 1.05, 30), style, 0)  # 5% too wide
    assert not block.overflow and block.content_width() <= natural / 1.05 + 0.01
    assert layout_block([line], TextBox(natural / 1.2, 30), style, 0).overflow  # 20%: too much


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


def test_wrap_uses_the_width_a_font_has_learned():
    sheet = {"wpc64": 20.0, "body64": 20.0}
    learned = {**sheet, "gen_ratio": 1.5}
    assert chars_per_line(150, 14, learned) < chars_per_line(150, 14, sheet)  # it writes wider than its sheet
    assert abs(chars_per_line(150, 14, learned) - 150 / (1.5 * body_mm(14))) <= 1


def test_measured_ratio_of_written_lines():
    from hwmimic.layout import measured_ratio
    img = _line("handwriting line", 400)
    cols = np.flatnonzero((img < 128).any(0))
    top, bottom = ink_band(img)
    r = measured_ratio([(img, "handwriting line"), (img, "short")])  # short lines don't count
    assert r is not None and abs(r - (cols[-1] - cols[0] + 1) / 16 / (bottom - top)) < 0.1
    assert measured_ratio([(img, "short")]) is None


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


def test_lines_get_the_same_letter_size_and_the_same_pen():
    # The engine writes each line at its own size but with the same pen. Scaled to one
    # letter size, the line written small would get a thicker pen than the one written big.
    from skimage.morphology import skeletonize

    from hwmimic.export import to_png
    from hwmimic.layout import stroke_px

    def drawn(size):
        img = Image.new("L", (900, 96), 255)
        ImageDraw.Draw(img).text((5, 10), "minimum annum", fill=0, font=ImageFont.load_default(size=size),
                                 stroke_width=1, stroke_fill=0)
        return np.asarray(img)
    small, big = drawn(26), drawn(44)
    style = Style(size_pt=14, natural=False)
    level = 0.3
    raw = [stroke_px(im, level) / (ink_band(im)[1] - ink_band(im)[0]) for im in (small, big)]
    assert raw[0] / raw[1] > 1.2  # without matching, the small line's pen would be 20%+ thicker
    block = layout_block([small, big], TextBox(200, 40), Style(size_pt=14, pen=(0.55 - level) / 0.45, natural=False), 0)
    k = 800 / 25.4
    ink = np.asarray(to_png(block, "#000000", dpi=800))[..., 3] > 127
    pens, heights = [], []
    for x0, y0, x1, y1 in block.line_boxes:
        m = ink[int(y0 * k):int(y1 * k) + 1, int(x0 * k):int(x1 * k) + 1]
        pens.append(m.sum() / skeletonize(m).sum() / k)
        heights.append(y1 - y0)
    assert abs(pens[0] - pens[1]) / max(pens) < 0.12
    assert abs(heights[0] - heights[1]) / max(heights) < 0.1  # and the same letter size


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
