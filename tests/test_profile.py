import numpy as np
import pytest

from hwmimic.profile import Consent, ConsentMissing, StyleProfile


def _line(width=300):
    g = np.full((60, width), 255, np.uint8)
    g[20:40, 10:width - 10] = 0
    return g


def test_roundtrip_and_references(tmp_path):
    p = StyleProfile.create("jane", "Jane Doe", tmp_path)
    a = p.add_line("hello there", _line())
    b = p.add_line("second line", _line(400))
    b.excluded = True
    a.score = 0.9
    p.consent = Consent("Jane Doe", "2026-10-09", "signed form scan")
    p.compute_metrics()
    p.save()
    q = StyleProfile.load(tmp_path / "jane")
    assert [s.text for s in q.lines] == ["hello there", "second line"]
    assert [s.id for s in q.usable_references()] == [a.id]
    assert q.load_image(q.lines[0]).shape == (60, 300)
    assert q.metrics["wpc64"] > 0 and q.metrics["body64"] > 0
    q.require_consent()


def test_consent_required(tmp_path):
    p = StyleProfile.create("x", "X", tmp_path)
    with pytest.raises(ConsentMissing):
        p.require_consent()


def test_create_refuses_overwrite(tmp_path):
    StyleProfile.create("a", "A", tmp_path).save()
    with pytest.raises(FileExistsError):
        StyleProfile.create("a", "A", tmp_path)
    StyleProfile.create("a", "A", tmp_path, overwrite=True)


def test_attach_consent_copies_evidence(tmp_path):
    ev = tmp_path / "signed.pdf"
    ev.write_bytes(b"x")
    p = StyleProfile.create("a", "A", tmp_path / "profiles")
    c = p.attach_consent("A", "2026-10-09", ev)
    assert c.evidence == "consent/signed.pdf" and (p.root / c.evidence).read_bytes() == b"x"
