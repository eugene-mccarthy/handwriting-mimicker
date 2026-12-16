import numpy as np
import pytest

from hwmimic.layout import Style, TextBox, layout_block, layout_pages
from hwmimic.render.refine import finish, strengthen
from hwmimic.render.vector import trace_outlines


def sample():
    a = np.full((64, 320), 255, np.uint8)
    for i in range(15):
        x, y = 8 + 20 * i, 14 + i
        a[y:y+20, x:x+12] = 0
        a[y+4:y+16, x+4:x+8] = 255
    return a


def test_legibility_lifts_weak_ink_preserves_paper_dense_ink_and_hole():
    a = np.full((64, 120), 247, np.uint8)
    a[22:46, 10:32] = 0
    a[26:42, 14:28] = 255
    a[22:46, 55:59] = 190
    a[12:16, 55:59] = 190  # dot
    a[42:46, 80:84] = 190  # full stop
    copy = a.copy()
    b = strengthen(a, 1)
    assert b[30, 56] < 130 and b[0, 0] == 247
    assert np.array_equal(a[:, :40], b[:, :40])
    assert len(trace_outlines(a, level=.4)) == 2
    assert len(trace_outlines(b, level=.4)) == 5
    assert np.array_equal(a, copy)


def test_neatness_reduces_measured_drift_without_changing_width():
    a = sample()
    raw = trace_outlines(a)
    level = finish(raw, a, 40, 18, [], 1, 0, 0, 0)
    def spread(polys):
        return np.std([p[:, 1].max() for p in polys if np.ptp(p[:, 0]) > 9])
    assert spread(level) < .55 * spread(raw)
    np.testing.assert_equal(np.concatenate(raw)[:, 0], np.concatenate(level)[:, 0])


def test_neatness_redistributes_gaps_without_stretching_words():
    a = np.full((50, 120), 255, np.uint8)
    for x in (4, 32, 72):
        a[12:32, x:x+20] = 0
    raw = trace_outlines(a)
    level = finish(raw, a, 30, 20, [(24, 32), (52, 72)], 1, 0, 0, 0)
    def gaps(polys):
        spans = sorted((p[:, 0].min(), p[:, 0].max()) for p in polys)
        return [b[0] - a[1] for a, b in zip(spans, spans[1:])]
    assert np.ptp(gaps(level)) < .6 * np.ptp(gaps(raw))
    assert sum(gaps(level)) == pytest.approx(sum(gaps(raw)))
    for before, after in zip(raw, level):
        assert np.ptp(after[:, 0]) == pytest.approx(np.ptp(before[:, 0]))


def test_variation_stable_per_line_and_seed_without_cache_mutation():
    a = sample()
    def draw(seed, amount):
        b = layout_block([a, a], TextBox(110, 50), Style(natural=False, variation=amount), seed)
        assert not b.overflow
        return np.concatenate(b.polygons)
    original = draw(3, 0)
    varied = draw(3, 1)
    np.testing.assert_equal(varied, draw(3, 1))
    assert not np.allclose(varied, draw(4, 1))
    first, second = np.split(varied, 2)
    assert not np.allclose(first[:, 0], second[:, 0])
    assert np.ptp(original[:, 0]) == pytest.approx(np.ptp(varied[:, 0]))
    np.testing.assert_equal(original, draw(3, 0))


def test_extremes_include_short_blank_and_paginated_lines():
    a = sample()
    blank = np.full_like(a, 255)
    pages = layout_pages([blank, a[:, :24], a, a, a], TextBox(90, 18),
                         Style(legibility=1, neatness=1, variation=1, fill=True, texture=.4),
                         7, [0] * 5)
    assert len(pages) > 1
    assert all(not page.overflow for page in pages)
    assert sum(bool(box) for page in pages for box in page.line_boxes) == 4


def test_shadow_normalisation_keeps_low_resolution_strokes():
    from hwmimic.render.refine import prepare_line

    paper = np.tile(np.linspace(240, 180, 180), (32, 1))
    for start in range(15, 165, 15):
        paper[9:23, start:start+2] -= 65
    cleaned = prepare_line(paper.astype(np.uint8))
    assert cleaned.shape == (64, 360)
    assert cleaned[0].min() > 245
    assert np.all(cleaned[30, 31:330:30] < 110)
