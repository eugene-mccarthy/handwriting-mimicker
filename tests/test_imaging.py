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


def _line_among_others(touching=False, above=False, tail=False, dot=False):
    """A line of letter bodies with, as asked: a word of the line below joined to it by a
    stroke, a word of the line above clear of it, a long tail of its own and a dot."""
    from PIL import Image, ImageDraw, ImageFont
    from hwmimic.imaging import letter_band
    img = Image.new("L", (900, 420), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=60)
    d.text((30, 150), "moon moon moon", fill=0, font=font)
    top, bottom = letter_band(np.asarray(img))
    body = bottom - top
    if touching:
        d.text((80, bottom + 2.2 * body), "neon", fill=0, font=font)
        d.line([(100, top + body // 2), (100, bottom + 3.2 * body)], fill=0, width=4)
    if above:
        d.text((560, top - 3.4 * body), "nun", fill=0, font=font)
    if tail:
        d.line([(760, top + body // 2), (760, bottom + 1.6 * body)], fill=0, width=4)
    if dot:
        d.ellipse([(840, top - 1.5 * body), (846, top - 1.5 * body + 6)], fill=0)
    return np.asarray(img), top, bottom


def test_other_lines_writing_is_wiped_but_the_lines_own_tails_and_dots_stay():
    from hwmimic.imaging import drop_stray_marks, hand_reach
    clean, top, bottom = _line_among_others()
    up, down = hand_reach([clean])
    assert 0 < up < 0.8 and 0 < down < 0.8  # letter bodies only: they reach hardly at all
    assert drop_stray_marks(clean, (0.8, 0.8)) is clean  # nothing to wipe
    line, *_ = _line_among_others(touching=True, above=True, tail=True, dot=True)
    out = drop_stray_marks(line, (0.8, 0.8))
    reach = int(np.ceil(bottom + 0.8 * (bottom - top)))  # first row beyond the reach
    assert not ink_mask(out)[reach:, 60:300].any()  # the word below, and the part of its stroke beyond the reach
    assert ink_mask(out)[bottom:reach - 2, 98:103].all(axis=1).any()  # the stroke within the reach stays
    assert not ink_mask(out)[:top, 540:700].any()  # the word above
    assert np.array_equal(out[:, 720:], line[:, 720:])  # the long tail and the dot stay
    assert np.array_equal(out[top:bottom], line[top:bottom])  # and every letter of the line
