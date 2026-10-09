import numpy as np

from hwmimic.imaging import ink_band, ink_mask, resize_to_height, trim


def _page():
    g = np.full((100, 200), 255, np.uint8)
    g[40:60, 20:180] = 0
    return g


def test_ink_mask_and_band():
    g = _page()
    assert ink_mask(g).sum() == 20 * 160
    top, bottom = ink_band(g)
    assert 40 <= top < bottom <= 60


def test_trim_and_resize():
    t = trim(_page(), pad=2)
    assert t.shape == (24, 164)
    r = resize_to_height(t, 64)
    assert r.shape[0] == 64 and abs(r.shape[1] - round(164 * 64 / 24)) <= 1
