import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont
from typer.testing import CliRunner

from hwmimic import cli
from hwmimic.profile import Consent, StyleProfile

runner = CliRunner()


class FakeEngine:
    def generate(self, ref_image, ref_text, texts, seed):
        out = []
        for t in texts:
            img = Image.new("L", (16 * len(t) + 20, 64), 255)
            ImageDraw.Draw(img).text((8, 14), t, fill=0, font=ImageFont.load_default(size=28))
            out.append(np.asarray(img))
        return out


class FakeReader:
    """Returns pre-scripted read-backs in order."""

    def __init__(self, reads):
        self.reads = list(reads)

    def read(self, images):
        return [self.reads.pop(0) for _ in images]


def _profile(tmp_path):
    p = StyleProfile.create("jane", "Jane", tmp_path / "profiles")
    for k in range(3):
        img = Image.new("L", (400, 64), 255)
        ImageDraw.Draw(img).text((8, 14), f"reference line {k}", fill=0, font=ImageFont.load_default(size=28))
        p.add_line(f"reference line {k}", np.asarray(img))
    p.consent = Consent("Jane", "2026-10-09", "test")
    p.compute_metrics()
    p.save()
    return p


def _patch(monkeypatch, tmp_path, reads):
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    monkeypatch.setattr(cli, "make_engine", lambda: FakeEngine())
    monkeypatch.setattr(cli, "make_reader", lambda: FakeReader(reads))


def test_write_svg_end_to_end(tmp_path, monkeypatch):
    _profile(tmp_path)
    _patch(monkeypatch, tmp_path, ["Dear Helen,"])
    out = tmp_path / "out.svg"
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "Dear Helen,", "--out", str(out), "--box", "100x30"])
    assert r.exit_code == 0, r.output
    root = ET.fromstring(out.read_text())
    assert root.get("width") == "100mm"


def test_write_refuses_flagged_lines(tmp_path, monkeypatch):
    _profile(tmp_path)
    _patch(monkeypatch, tmp_path, ["SS 2NA", "SS 2NA", "SS 2NA"])
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "SS9 2NA", "--out", str(tmp_path / "o.pdf")])
    assert r.exit_code == 2
    assert "flagged" in r.output.lower()


def test_write_needs_no_consent_record(tmp_path, monkeypatch):
    p = _profile(tmp_path)
    p.consent = None
    p.save()
    _patch(monkeypatch, tmp_path, ["Dear Helen,"])
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "Dear Helen,", "--out", str(tmp_path / "o.png")])
    assert r.exit_code == 0, r.output


def test_write_rejects_bad_suffix_and_box(tmp_path, monkeypatch):
    _profile(tmp_path)
    _patch(monkeypatch, tmp_path, [])
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "x", "--out", str(tmp_path / "o.txt")])
    assert r.exit_code == 2 and ".svg" in r.output
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "x", "--out", str(tmp_path / "o.svg"),
                                "--box", "wide"])
    assert r.exit_code == 2 and "--box" in r.output


def test_missing_profile_is_clean_error(tmp_path, monkeypatch):
    _patch(monkeypatch, tmp_path, [])
    r = runner.invoke(cli.app, ["write", "--profile", "nope", "--text", "x", "--out", str(tmp_path / "o.svg")])
    assert r.exit_code == 1 and "no profile 'nope'" in r.output and r.exception.__class__ is SystemExit


def test_form_command(tmp_path):
    out = tmp_path / "form.pdf"
    r = runner.invoke(cli.app, ["form", "--name", "Jane", "--out", str(out)])
    assert r.exit_code == 0 and out.stat().st_size > 1000


def test_profile_from_pdf_validates_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    tr = tmp_path / "t.json"
    tr.write_text(json.dumps(["only one line"]))
    pdf = tmp_path / "blank.pdf"
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(pdf))
    c.showPage()
    c.save()
    r = runner.invoke(cli.app, ["profile-from-pdf", "x", "--pdf", str(pdf), "--transcripts", str(tr), "--name", "X",
                                "--consent-by", "X", "--consent-date", "2026-10-09",
                                "--consent-evidence", str(tmp_path / "t.json")])
    assert r.exit_code != 0
    assert "1 transcripts given" in r.output and r.exit_code == 1


def test_profile_from_pdf_rejects_bad_exclude(tmp_path, monkeypatch):
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    tr = tmp_path / "t.json"
    tr.write_text(json.dumps(["a"]))
    r = runner.invoke(cli.app, ["profile-from-pdf", "x", "--pdf", str(tmp_path / "n.pdf"), "--transcripts", str(tr),
                                "--name", "X", "--consent-by", "X", "--consent-date", "2026-10-09",
                                "--consent-evidence", str(tr), "--exclude", "a,b"])
    assert r.exit_code == 2 and "--exclude" in r.output


def _flagged_write(tmp_path, monkeypatch, name, extra=()):
    _profile(tmp_path)
    _patch(monkeypatch, tmp_path, ["SS 2NA", "SS 2NA", "SS 2NA"])
    out = tmp_path / name
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "SS9 2NA", "--out", str(out),
                                "--allow-flagged", *extra])
    return r, out


def test_allow_flagged_svg_warns_and_counts(tmp_path, monkeypatch):
    r, out = _flagged_write(tmp_path, monkeypatch, "o.svg")
    assert r.exit_code == 0, r.output
    assert out.exists()
    assert "flagged: 'SS9 2NA' read back as 'SS 2NA'" in r.output
    assert "1 flagged" in r.output


@pytest.mark.parametrize("name,magic", [("o.pdf", b"%PDF"), ("o.png", b"\x89PNG")])
def test_write_pdf_and_png_success(tmp_path, monkeypatch, name, magic):
    _profile(tmp_path)
    _patch(monkeypatch, tmp_path, ["Dear Helen,"])
    out = tmp_path / name
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "Dear Helen,", "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert out.read_bytes().startswith(magic)
    assert "0 flagged" in r.output


def test_write_no_usable_references_is_clean_error(tmp_path, monkeypatch):
    p = _profile(tmp_path)
    for s in p.lines:
        s.excluded = True
    p.save()
    _patch(monkeypatch, tmp_path, [])
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "x", "--out", str(tmp_path / "o.svg")])
    assert r.exit_code == 1 and "no usable reference lines" in r.output
    assert r.exception.__class__ is SystemExit


def test_write_profile_without_metrics_is_clean_error(tmp_path, monkeypatch):
    p = _profile(tmp_path)
    p.metrics = {"wpc64": 0.0, "body64": 0.0}
    p.save()
    _patch(monkeypatch, tmp_path, [])
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "x", "--out", str(tmp_path / "o.svg")])
    assert r.exit_code == 1 and "no usable metrics" in r.output


def test_write_validates_box_align_colour(tmp_path, monkeypatch):
    _profile(tmp_path)
    _patch(monkeypatch, tmp_path, [])
    base = ["write", "--profile", "jane", "--text", "x", "--out", str(tmp_path / "o.svg")]
    for extra, word in ((["--box", "0x40"], "--box"), (["--box", "-5x40"], "--box"),
                        (["--align", "middle"], "--align"), (["--colour", "red"], "--colour"),
                        (["--colour", "#12345"], "--colour")):
        r = runner.invoke(cli.app, base + extra)
        assert r.exit_code == 2 and word in r.output, extra


def test_write_accepts_center_spelling(tmp_path, monkeypatch):
    _profile(tmp_path)
    _patch(monkeypatch, tmp_path, ["Dear Helen,"])
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "Dear Helen,", "--align", "center",
                                "--out", str(tmp_path / "o.svg")])
    assert r.exit_code == 0, r.output


def _form_args(tmp_path, image, slug="f", extra=()):
    ev = tmp_path / "consent.pdf"
    ev.write_bytes(b"%PDF-signed")
    return ["profile-from-form", slug, "--image", str(image), "--name", "F", "--consent-by", "F",
            "--consent-date", "2026-10-09", "--consent-evidence", str(ev), *extra]


def test_profile_from_form_bad_inputs_are_clean_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    r = runner.invoke(cli.app, _form_args(tmp_path, junk))
    assert r.exit_code == 1 and r.exception.__class__ is SystemExit
    blank = tmp_path / "blank.png"
    Image.new("RGB", (600, 800), "white").save(blank)
    r = runner.invoke(cli.app, _form_args(tmp_path, blank))
    assert r.exit_code == 1 and "markers" in r.output and r.exception.__class__ is SystemExit
    r = runner.invoke(cli.app, _form_args(tmp_path, tmp_path / "missing.png"))
    assert r.exit_code == 1


def test_profile_from_form_consent_is_optional_but_evidence_must_exist(tmp_path, monkeypatch):
    from test_form_photo import _filled_photo
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    photo = tmp_path / "photo.png"
    Image.fromarray(_filled_photo(tmp_path)).save(photo)
    r = runner.invoke(cli.app, ["profile-from-form", "f", "--image", str(photo), "--name", "F"])
    assert r.exit_code == 0, r.output
    assert StyleProfile.load(tmp_path / "profiles" / "f").consent is None
    r = runner.invoke(cli.app, ["profile-from-form", "g", "--image", str(photo), "--name", "G", "--consent-by", "G",
                                "--consent-date", "2026-10-09", "--consent-evidence", str(tmp_path / "nope.pdf")])
    assert r.exit_code == 2


def test_profile_from_form_copies_evidence_and_refuses_overwrite(tmp_path, monkeypatch):
    from test_form_photo import _filled_photo
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    photo = tmp_path / "photo.png"
    Image.fromarray(_filled_photo(tmp_path)).save(photo)
    r = runner.invoke(cli.app, _form_args(tmp_path, photo))
    assert r.exit_code == 0, r.output
    p = StyleProfile.load(tmp_path / "profiles" / "f")
    assert p.consent.evidence == "consent/consent.pdf"
    assert (p.root / p.consent.evidence).read_bytes() == b"%PDF-signed"
    r = runner.invoke(cli.app, _form_args(tmp_path, photo))
    assert r.exit_code == 1 and "already exists" in r.output and r.exception.__class__ is SystemExit
    r = runner.invoke(cli.app, _form_args(tmp_path, photo, extra=["--force"]))
    assert r.exit_code == 0, r.output


def test_clean_samples_command(tmp_path, monkeypatch):
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    _profile(tmp_path)
    r = runner.invoke(cli.app, ["clean-samples"])
    assert r.exit_code == 0, r.output
    assert "jane: 0 of 3 samples cleaned; 0 too small to copy from" in r.output
    assert runner.invoke(cli.app, ["clean-samples", "nope"]).exit_code == 1


def test_write_with_refinements(tmp_path, monkeypatch):
    _profile(tmp_path)
    _patch(monkeypatch, tmp_path, ["Dear Helen,"] * 2)
    out = tmp_path / "proof.svg"
    args = ["write", "--profile", "jane", "--text", "Dear Helen,", "--out", str(out)]
    assert runner.invoke(cli.app, args).exit_code == 0
    before = out.read_bytes()
    result = runner.invoke(cli.app, args + ["--legibility", ".7", "--neatness", ".8", "--variation", ".25"])
    assert result.exit_code == 0, result.output
    assert before != out.read_bytes()
    assert runner.invoke(cli.app, args + ["--variation", "1.01"]).exit_code == 2
