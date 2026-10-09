import json
import xml.etree.ElementTree as ET

import numpy as np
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


def test_write_requires_consent(tmp_path, monkeypatch):
    p = _profile(tmp_path)
    p.consent = None
    p.save()
    _patch(monkeypatch, tmp_path, ["x"])
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "x", "--out", str(tmp_path / "o.png")])
    assert r.exit_code == 3


def test_consent_refusal_never_loads_models(tmp_path, monkeypatch):
    p = _profile(tmp_path)
    p.consent = None
    p.save()
    _patch(monkeypatch, tmp_path, [])

    def boom():
        raise AssertionError("model constructed before consent check")

    monkeypatch.setattr(cli, "make_engine", boom)
    monkeypatch.setattr(cli, "make_reader", boom)
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "x", "--out", str(tmp_path / "o.png")])
    assert r.exit_code == 3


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
                                "--consent-by", "X", "--consent-date", "2026-10-09"])
    assert r.exit_code != 0
    assert "1 transcripts given" in r.output and r.exit_code == 1


def test_profile_from_pdf_rejects_bad_exclude(tmp_path, monkeypatch):
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    tr = tmp_path / "t.json"
    tr.write_text(json.dumps(["a"]))
    r = runner.invoke(cli.app, ["profile-from-pdf", "x", "--pdf", str(tmp_path / "n.pdf"), "--transcripts", str(tr),
                                "--name", "X", "--consent-by", "X", "--consent-date", "2026-10-09", "--exclude", "a,b"])
    assert r.exit_code == 2 and "--exclude" in r.output
