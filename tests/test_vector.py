import numpy as np
from PIL import Image, ImageDraw

from hwmimic.render.vector import pen_level, trace_outlines


def _ring():
    img = Image.new("L", (64, 64), 255)
    ImageDraw.Draw(img).ellipse((12, 12, 52, 52), outline=0, width=6)
    return np.asarray(img)


def _area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def test_ring_gives_outer_and_inner_contour_in_input_pixels():
    polys = trace_outlines(_ring(), level=0.5)
    assert len(polys) == 2
    assert all(len(p) >= 8 for p in polys)  # closed contours not collapsed by simplification
    allp = np.concatenate(polys)
    assert allp.min() > 5 and allp.max() < 59
    big, small = sorted(_area(p) for p in polys)[::-1]
    assert big > small > 0


def test_pen_level_monotonic_and_thicker_ink_has_more_area():
    assert pen_level(0) > pen_level(0.5) > pen_level(1)
    a_thin = trace_outlines(_ring(), level=pen_level(0))
    a_bold = trace_outlines(_ring(), level=pen_level(1))
    ring_area = lambda ps: max(map(_area, ps)) - min(map(_area, ps))  # noqa: E731
    assert ring_area(a_bold) > ring_area(a_thin)
