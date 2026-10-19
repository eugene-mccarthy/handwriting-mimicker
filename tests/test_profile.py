import numpy as np
import pytest

from hwmimic.profile import Consent, StyleProfile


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
    assert q.consent.given_by == "Jane Doe"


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


def test_samples_written_small_are_not_copied_from(tmp_path):
    p = StyleProfile.create("jane", "Jane Doe", tmp_path)
    for k in range(4):
        p.add_line(f"line {k}", _line())
    roomy = np.full((180, 300), 255, np.uint8)  # the same writing, cut with a stray mark far above it
    roomy[80:100, 10:290] = 0
    roomy[5:15, 20:40] = 0
    small = p.add_line("roomy", roomy)
    p.compute_metrics()
    assert p.metrics["undersized"] == [small.id]  # at 64 px high its letters are a third of the others'
    assert small.id not in [s.id for s in p.usable_references()]


def test_a_cleaned_sample_keeps_its_first_version(tmp_path):
    p = StyleProfile.create("jane", "Jane Doe", tmp_path)
    s = p.add_line("hello", _line())
    first = p.load_image(s)
    p.replace_image(s, _line(200))
    p.replace_image(s, _line(250))  # cleaned again: the first version is still the one kept
    assert p.load_image(s).shape == (60, 250) and np.array_equal(p.original_image(s), first)
    again = StyleProfile.create("jane", "Jane Doe", tmp_path, overwrite=True)  # a replacement starts afresh
    t = again.add_line("hello", _line(100))
    assert np.array_equal(again.original_image(t), again.load_image(t))
