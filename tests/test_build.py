import json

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
