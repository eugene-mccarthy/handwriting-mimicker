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


def _written(text, dot_at=None):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("L", (520, 64), 255)
    d = ImageDraw.Draw(img)
    d.text((60, 10), text, fill=0, font=ImageFont.load_default(size=36))
    if dot_at is not None:
        d.ellipse((dot_at, 34, dot_at + 5, 39), fill=0)
    return np.asarray(img)


def test_a_bullet_like_dot_before_the_first_letter_is_removed():
    from hwmimic.imaging import drop_leading_speck
    clean = _written("Dear Helen,")
    cleaned = drop_leading_speck(_written("Dear Helen,", dot_at=20))
    assert np.flatnonzero(ink_mask(cleaned).any(0))[0] == np.flatnonzero(ink_mask(clean).any(0))[0]
    assert ink_mask(cleaned).sum() == ink_mask(clean).sum()


def test_a_sliver_of_the_sample_line_at_the_left_edge_is_removed():
    from hwmimic.imaging import drop_leading_speck
    img = _written("Dear Helen,").copy()
    img[20:30, 0:2] = 0  # the end of the sample line's last letter, cut at the image's edge:
    img[33:40, 0:3] = 0  # often in two pieces
    cleaned = drop_leading_speck(img)
    assert ink_mask(cleaned).sum() == ink_mask(_written("Dear Helen,")).sum()


def test_letters_and_an_i_dot_are_kept():
    from hwmimic.imaging import drop_leading_speck
    for text in ("ink and paper", "Dear Helen,", "it is"):
        img = _written(text)
        assert drop_leading_speck(img) is img
    near = _written("Dear Helen,", dot_at=56)  # touching distance: part of the writing
    assert drop_leading_speck(near) is near


def test_trim_and_resize():
    t = trim(_page(), pad=2)
    assert t.shape == (24, 164)
    r = resize_to_height(t, 64)
    assert r.shape[0] == 64 and abs(r.shape[1] - round(164 * 64 / 24)) <= 1
