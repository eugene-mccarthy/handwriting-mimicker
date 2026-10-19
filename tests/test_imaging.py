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


def _words(sizes, w=130, gap=40, h=90):
    """A line of 'words' (blocks of text) written at the given sizes, on a shared baseline."""
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("L", (len(sizes) * (w + gap) + 60, h), 255)
    d = ImageDraw.Draw(img)
    x = 30
    for size in sizes:
        d.text((x, 70 - size), "moon", fill=0, font=ImageFont.load_default(size=size))
        x += w + gap
    return np.asarray(img)


def test_leading_specks_are_wiped_but_the_writing_is_not():
    from hwmimic.imaging import strip_leading_specks
    line = _words([60, 60])
    speck = line.copy()
    speck[10:16, 0:2] = 40  # the faint mark the engine leaves at the left edge
    speck[40:43, 0:3] = 90
    clean = strip_leading_specks(speck)
    assert (clean[:, :10] == 255).all() and np.array_equal(clean[:, 20:], line[:, 20:])
    assert strip_leading_specks(line) is line  # nothing to wipe
    start = line.copy()
    start[20:60, 5:8] = 0  # a real stroke near the edge is a solid mark, not a speck
    assert (strip_leading_specks(start)[20:60, 5:8] == 0).all()


def test_size_drift_is_one_for_an_even_line_and_grows_with_a_giant_word():
    from hwmimic.imaging import size_drift
    assert size_drift(_words([60, 60, 60, 60])) < 1.1
    assert size_drift(_words([40, 40, 80, 40])) > 1.5
    assert size_drift(_words([60])) == 1.0  # one word: nothing to compare
