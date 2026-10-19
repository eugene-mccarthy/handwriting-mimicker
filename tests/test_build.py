import json

import numpy as np
import pytest

from hwmimic.build import profile_from_pdf
from hwmimic.config import PROJECT_ROOT
from hwmimic.profile import Consent

FIX = json.loads((PROJECT_ROOT / "tests/fixtures/sample_letters.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("slug", ["belfairs", "chalkwell"])
def test_profile_from_sample_letter(slug, tmp_path):
    f = FIX[slug]
    pdf = PROJECT_ROOT / f["pdf"]
    if not pdf.exists():
        pytest.skip("sample letters not present")
    p = profile_from_pdf(slug, f["name"], pdf, f["lines"], f["exclude"], Consent(f["name"], "2026-10-09", "test"), tmp_path)
    assert len(p.lines) == len(f["lines"])
    assert p.lines[0].text == f["lines"][0]
    assert 5 < p.metrics["wpc64"] < 80
    if slug == "belfairs":  # "you" of the line above hangs onto "deadline": cut off, the first cut kept
        assert (tmp_path / slug / "lines-original" / "l044.png").exists()


def _moon_line(stray=False):
    """A sample line as cut from a letter; with `stray`, a letter of the next line came along."""
    from PIL import Image, ImageDraw, ImageFont
    from hwmimic.imaging import trim
    img = Image.new("L", (700, 400), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=60)
    d.text((30, 100), "moon moon moon", fill=0, font=font)
    if stray:
        d.text((200, 260), "e", fill=0, font=font)
    return trim(np.asarray(img))


def test_cleaning_a_font_wipes_other_lines_writing_and_cleaning_again_changes_nothing(tmp_path):
    from hwmimic.build import clean_samples
    from hwmimic.profile import StyleProfile
    p = StyleProfile.create("jo", "Jo", tmp_path)
    for k in range(4):
        p.add_line("moon moon moon", _moon_line())
    dirty = p.add_line("moon moon moon", _moon_line(stray=True))
    p.compute_metrics()
    p.save()
    assert p.metrics["undersized"] == [dirty.id]  # the stray letter makes its letters small at 64 px
    assert clean_samples(p) == 1
    assert p.load_image(dirty).shape == _moon_line().shape  # back to just the line
    assert (p.root / "lines-original" / f"{dirty.id}.png").exists()
    assert p.metrics["undersized"] == []
    assert clean_samples(StyleProfile.load(p.root)) == 0
