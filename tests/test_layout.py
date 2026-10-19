import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hwmimic.imaging import ink_band
from hwmimic.layout import (PT_MM, Style, TextBox, body_mm, chars_per_line, engine_chars, format_address,
                            join_segments, layout_block, layout_pages, normalise_postcode, split_for_engine, wrap_text)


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


def _baselines(block):
    return [b[3] for b in block.line_boxes if b]  # bottoms of the lines' ink: a letter without a tail


def test_a_gap_opens_between_paragraphs():
    lines = [_line("one two"), _line("three four"), _line("five six")]
    style = Style(size_pt=14, natural=False)
    even = layout_block(lines, TextBox(150, 100), style, 0, [0, 0, 1])
    gapped = layout_block(lines, TextBox(150, 100), Style(size_pt=14, natural=False, para_gap=1.0), 0, [0, 0, 1])
    step = 14 * PT_MM * style.line_spacing
    a, b = _baselines(even), _baselines(gapped)
    assert abs((b[1] - b[0]) - (a[1] - a[0])) < 0.5  # same paragraph: unchanged
    assert abs((b[2] - b[1]) - (a[2] - a[1]) - step) < 0.5  # a new paragraph: one more line's space
    blank = layout_block(lines, TextBox(150, 100), style, 0, [0, 0, 2])  # a blank paragraph between: one more line
    assert abs((_baselines(blank)[2] - _baselines(blank)[1]) - (a[2] - a[1]) - step) < 0.5


def test_text_flows_onto_more_pages_when_the_box_is_full():
    lines = [_line(f"line number {k}") for k in range(12)]
    box = TextBox(150, 60)
    style = Style(size_pt=14, natural=False)
    pages = layout_pages(lines, box, style, 0)
    assert len(pages) > 1
    placed = [i for p in pages for i, b in enumerate(p.line_boxes) if b]
    assert sorted(placed) == list(range(12))  # every line on exactly one page, in order
    assert all(not p.overflow and np.concatenate(p.polygons)[:, 1].max() <= 60 for p in pages)
    top = [min(b[1] for b in p.line_boxes if b) for p in pages]
    assert max(top) - min(top) < 1  # each page starts at the top again
    one = layout_pages(lines, box, style, 0, paginate=False)
    assert len(one) == 1 and one[0].overflow  # envelopes and mailings stay one block


def test_lines_short_of_the_box_are_stretched_but_a_paragraphs_last_line_is_not():
    short = _line("a few words only here", 700)
    plain = Style(size_pt=14, natural=False)
    natural = layout_block([short], TextBox(1000, 30), plain, 0).content_width()
    box = TextBox(natural * 1.1, 100)  # a line 10% short of the box: well within what stretching can do
    assert layout_block([short, short], box, plain, 0, [0, 0]).content_width() < box.width_mm - 5
    fill = Style(size_pt=14, natural=False, fill=True)
    first, second = layout_block([short, short], box, fill, 0, [0, 0]).line_boxes
    assert first[2] > box.width_mm - 1 and first[2] <= box.width_mm  # the first reaches the right edge
    assert second[2] < box.width_mm - 5  # the paragraph's last line is left as written
    assert layout_block([short], box, fill, 0, [0]).content_width() < box.width_mm - 5
    assert layout_block([short, short], box, fill, 0).content_width() < box.width_mm - 5  # no paragraphs known
    far = layout_block([short, short], TextBox(natural * 2, 100), fill, 0, [0, 0]).line_boxes[0]
    assert natural * 1.04 < far[2] < natural * 2 - 10  # a line far too short is only stretched so far


def test_stretching_lengthens_gaps_between_words_not_letters():
    from hwmimic.layout import word_gaps
    img = _line("ab cd ef gh", 500)
    gaps = word_gaps(img, 0.3, ink_band(img)[1] - ink_band(img)[0])
    assert len(gaps) == 3 and all(b - a > 4 for a, b in gaps)


def test_texture_roughens_the_edges_inside_the_box():
    lines = [_line("rough edges here")]
    smooth = layout_block(lines, TextBox(150, 30), Style(size_pt=14, natural=False), 0)
    rough = layout_block(lines, TextBox(150, 30), Style(size_pt=14, natural=False, texture=1.0), 0)
    assert sum(map(len, rough.polygons)) > sum(map(len, smooth.polygons))
    assert not rough.overflow and rough.content_width() < 150
    again = layout_block(lines, TextBox(150, 30), Style(size_pt=14, natural=False, texture=1.0), 0)
    assert all(np.array_equal(a, b) for a, b in zip(rough.polygons, again.polygons))  # the same each time


def _written(text, size=28, h=64):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("L", (int(size * 0.6 * len(text)) + 20, h), 255)
    ImageDraw.Draw(img).text((8, h // 2 - size // 2), text, fill=0, font=ImageFont.load_default(size=size))
    return np.asarray(img)


def test_one_word_of_a_line_is_replaced_at_the_lines_size():
    import pytest
    from hwmimic.imaging import ink_band
    from hwmimic.layout import splice_word, word_spans
    line = _written("one two three")
    spans = word_spans(line, 3)
    assert len(spans) == 3 and spans[0][1] < spans[1][0] < spans[1][1] < spans[2][0]
    out = splice_word(line, 1, 3, _written("twin", size=56, h=128))  # written twice as big on its own
    new = word_spans(out, 3)
    body = lambda g: ink_band(g)[1] - ink_band(g)[0]  # noqa: E731
    assert abs(body(out) - body(line)) <= 2  # the new word at the line's size
    assert new[1][1] - new[1][0] < 1.6 * (spans[1][1] - spans[1][0])  # not twice as wide
    dy = ink_band(out)[1] - ink_band(line)[1]  # the rest of the line untouched, on the same baseline
    assert np.array_equal(out[dy:dy + line.shape[0], :spans[0][1]], line[:, :spans[0][1]])
    bar = np.full((64, 300), 255, np.uint8)
    bar[30:34, 10:290] = 0  # one unbroken stroke: no words to tell apart
    with pytest.raises(ValueError):
        word_spans(bar, 3)
