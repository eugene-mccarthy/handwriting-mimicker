import numpy as np

from hwmimic.engine.generator import Generator, LineRequest, score_references
from hwmimic.profile import StyleProfile


class FakeEngine:
    """Encodes the target text and reference id into the 'image' so the fake reader can decode it."""

    def __init__(self, bad_refs=()):
        self.bad_refs, self.calls = set(bad_refs), []

    def generate(self, ref_image, ref_text, texts, seed):
        self.calls.append((ref_text, list(texts)))
        out = []
        for t in texts:
            text = t[:-1] if ref_text in self.bad_refs else t  # bad refs drop the last character
            arr = np.frombuffer(text.encode(), np.uint8)
            out.append(np.pad(arr, (0, 64 - len(arr)))[None, :].repeat(64, 0))
        return out


class FakeReader:
    def read(self, images):
        return [bytes(i[0][i[0] > 0]).decode() for i in images]


def _profile(tmp_path, n=4):
    p = StyleProfile.create("t", "T", tmp_path)
    for k in range(n):
        p.add_line(f"ref {k}", np.full((40, 100), 255, np.uint8))
    return p


def test_all_ok_first_attempt_and_batched(tmp_path):
    eng = FakeEngine()
    res = Generator(eng, FakeReader(), batch_size=16).generate_lines(_profile(tmp_path), [LineRequest(t) for t in ["a b", "c d", "e"]], seed=1)
    assert all(r.ok and r.attempts == 1 and not r.flagged for r in res)
    assert len(eng.calls) == 1


def test_retry_with_other_reference_then_flag(tmp_path):
    p = _profile(tmp_path, n=4)
    eng = FakeEngine(bad_refs={"ref 0", "ref 1", "ref 2", "ref 3"})
    res = Generator(eng, FakeReader(), max_attempts=3).generate_lines(p, [LineRequest("SS9 2NA")], seed=3)
    assert res[0].flagged and not res[0].ok and res[0].attempts == 3
    refs_used = [c[0] for c in eng.calls]
    assert len(set(refs_used)) == 3


def test_long_line_is_written_in_pieces_and_joined(tmp_path):
    p = _profile(tmp_path)
    p.metrics = {"wpc64": 64.0, "body64": 20.0}  # 12 characters per generated line
    eng = FakeEngine()
    text = "one two three four five six"
    res = Generator(eng, FakeReader()).generate_lines(p, [LineRequest(text), LineRequest("short")], seed=1)
    pieces = [t for _, texts in eng.calls for t in texts]
    assert sorted(pieces) == sorted(["one two", "three four", "five six", "short"])
    assert [r.text for r in res] == [text, "short"]
    assert res[0].recognized == text and res[0].ok and not res[0].flagged
    assert res[0].image.shape[1] > res[1].image.shape[1]  # one wide line image


def test_a_bad_piece_flags_the_whole_line(tmp_path):
    p = _profile(tmp_path)
    p.metrics = {"wpc64": 64.0, "body64": 20.0}
    eng = FakeEngine(bad_refs={"ref 0", "ref 1", "ref 2", "ref 3"})
    res = Generator(eng, FakeReader()).generate_lines(p, [LineRequest("one two three four five six")], seed=1)
    assert len(res) == 1 and res[0].flagged


def test_deterministic(tmp_path):
    p = _profile(tmp_path)
    reqs = [LineRequest(t) for t in ["one", "two", "three"]]
    a = Generator(FakeEngine(), FakeReader(), batch_size=1).generate_lines(p, reqs, seed=9)
    b = Generator(FakeEngine(), FakeReader(), batch_size=1).generate_lines(p, reqs, seed=9)
    assert [(r.reference_id, r.seed) for r in a] == [(r.reference_id, r.seed) for r in b]


def test_score_references(tmp_path):
    p = _profile(tmp_path, n=2)
    score_references(p, FakeEngine(bad_refs={"ref 1"}), FakeReader(), phrase="abcdefghij")
    assert p.lines[0].score == 1.0 and p.lines[1].score < 1.0


def test_engine_image_count_mismatch_raises(tmp_path):
    import pytest

    class ShortEngine:
        def generate(self, ref_image, ref_text, texts, seed):
            return [np.full((64, 100), 255, np.uint8)]

    p = StyleProfile.create("s", "S", tmp_path)
    p.add_line("ref", np.full((64, 100), 255, np.uint8))
    with pytest.raises(RuntimeError, match="returned 1 images for 2 texts"):
        Generator(ShortEngine(), None).generate_lines(p, [LineRequest("a"), LineRequest("b")], 0)


def test_an_uneven_line_is_written_again_and_the_steadiest_attempt_kept(tmp_path, monkeypatch):
    import hwmimic.engine.generator as gen
    drifts = iter([2.0, 1.2])  # the first attempt reads back but has a giant word; the second is even
    monkeypatch.setattr(gen, "size_drift", lambda img: next(drifts))
    eng = FakeEngine()
    (res,) = Generator(eng, FakeReader(), max_attempts=3).generate_lines(_profile(tmp_path), [LineRequest("hello there")], seed=1)
    assert res.ok and not res.flagged and res.attempts == 2 and len(eng.calls) == 2
    drifts = iter([1.9, 1.5, 1.7])  # never even: the least uneven is kept, and it isn't flagged (it reads back)
    kept = []
    monkeypatch.setattr(gen, "size_drift", lambda img: (kept.append(img), next(drifts))[1])
    (res,) = Generator(FakeEngine(), FakeReader(), max_attempts=3).generate_lines(_profile(tmp_path), [LineRequest("hello there")], seed=1)
    assert res.image is kept[1] and res.attempts == 3 and res.ok and not res.flagged



def test_a_line_written_small_is_written_again(tmp_path, monkeypatch):
    import hwmimic.engine.generator as gen
    bands = iter([(20, 30), (5, 50)])  # the first attempt's letters are a fifth of the hand's usual size
    monkeypatch.setattr(gen, "ink_band", lambda img: next(bands))
    p = _profile(tmp_path)
    p.metrics = {"body64": 50.0}
    eng = FakeEngine()
    (res,) = Generator(eng, FakeReader(), max_attempts=3).generate_lines(p, [LineRequest("hello there")], seed=1)
    assert res.ok and not res.flagged and res.attempts == 2 and len(eng.calls) == 2
    assert eng.calls[0][0] != eng.calls[1][0]  # written again from another sample
    monkeypatch.setattr(gen, "ink_band", lambda img: (20, 30))  # no usual size measured: nothing to compare with
    (res,) = Generator(FakeEngine(), FakeReader()).generate_lines(_profile(tmp_path), [LineRequest("hello there")], seed=1)
    assert res.attempts == 1
