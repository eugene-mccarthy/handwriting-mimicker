import io
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

from hwmimic import cli
from hwmimic.profile import StyleProfile
from hwmimic.web.app import create_app, envelope_box


class FakeEngine:
    def generate(self, ref_image, ref_text, texts, seed):
        out = []
        for t in texts:
            img = Image.new("L", (16 * len(t) + 20, 64), 255)
            ImageDraw.Draw(img).text((8, 14), t, fill=0, font=ImageFont.load_default(size=28))
            out.append(np.asarray(img))
        return out


class EchoReader:
    """Reads back exactly what was intended, except texts containing 'BAD'."""

    def __init__(self):
        self.intended = {}  # id(image array) -> text the engine was asked to write

    def read(self, images):
        return ["???" if "BAD" in t else t for t in (self.intended[id(i)] for i in images)]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    reader = EchoReader()
    engine = FakeEngine()
    real_generate = engine.generate

    def generate(ref_image, ref_text, texts, seed):  # remember intended texts for the echo reader
        images = real_generate(ref_image, ref_text, texts, seed)
        reader.intended.update({id(i): t for i, t in zip(images, texts)})
        return images

    engine.generate = generate
    monkeypatch.setattr(cli, "make_engine", lambda: engine)
    monkeypatch.setattr(cli, "make_reader", lambda: reader)
    p = StyleProfile.create("jane", "Jane Doe", tmp_path / "profiles")
    for k in range(3):
        img = Image.new("L", (400, 64), 255)
        ImageDraw.Draw(img).text((8, 14), f"reference line {k}", fill=0, font=ImageFont.load_default(size=28))
        p.add_line(f"reference line {k}", np.asarray(img))
    ev = tmp_path / "consent.txt"
    ev.write_text("signed")
    p.attach_consent("Jane Doe", "2026-10-09", ev)
    p.compute_metrics()
    p.save()
    StyleProfile.create("noconsent", "No Consent", tmp_path / "profiles").save()
    return TestClient(create_app(inline_jobs=True))


def _write(client, text="Dear Helen,", **settings):
    r = client.post("/api/write", json={"profile": "jane", "text": text, "settings": settings})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["status"] == "done", job
    return job["id"]


def test_index_and_profiles(client):
    assert "Handwriting Studio" in client.get("/").text
    ps = {p["slug"]: p for p in client.get("/api/profiles").json()}
    assert ps["jane"]["consent"] and not ps["noconsent"]["consent"]
    assert client.get(f"/api/profiles/jane/lines/{ps['jane']['sample_line']}.png").headers["content-type"] == "image/png"


def test_write_render_and_export(client):
    jid = _write(client, box_w=100, box_h=30)
    r = client.post(f"/api/jobs/{jid}/render", json={"box_w": 100, "box_h": 30, "pen": 1.0}).json()
    assert r["flagged"] == 0 and r["svg"].startswith("<svg")
    thin = client.post(f"/api/jobs/{jid}/render", json={"box_w": 100, "box_h": 30, "pen": 0.0}).json()
    assert thin["svg"] != r["svg"]  # pen slider changes the outlines without regenerating
    svg = client.post(f"/api/jobs/{jid}/export", json={"fmt": "svg", "settings": {"box_w": 100, "box_h": 30}})
    assert ET.fromstring(svg.text).get("width") == "100mm"
    pdf = client.post(f"/api/jobs/{jid}/export", json={"fmt": "pdf", "settings": {"box_w": 100, "box_h": 30}})
    assert pdf.content[:4] == b"%PDF"
    png = client.post(f"/api/jobs/{jid}/export", json={"fmt": "png", "settings": {"box_w": 100, "box_h": 30}})
    assert png.content[:4] == b"\x89PNG"


def test_flagged_export_needs_allow(client):
    jid = _write(client, text="BAD line")
    r = client.post(f"/api/jobs/{jid}/export", json={"fmt": "svg", "settings": {}})
    assert r.status_code == 409 and "read back" in r.json()["detail"]
    assert client.post(f"/api/jobs/{jid}/export", json={"fmt": "svg", "settings": {}, "allow_flagged": True}).status_code == 200


def test_consent_required(client):
    r = client.post("/api/write", json={"profile": "noconsent", "text": "hi"})
    assert r.status_code == 403


def test_envelope_pdf_is_envelope_sized(client):
    r = client.post("/api/envelope", json={"profile": "jane", "name_lines": ["Mrs Helen Carter"],
                                           "street_lines": ["27 Marine Parade", ""], "town": "Leigh-on-Sea",
                                           "postcode": "ss92na", "envelope": "DL"}).json()
    assert r["status"] == "done", r
    view = client.post(f"/api/jobs/{r['id']}/render", json={}).json()
    assert [l["text"] for l in view["lines"]] == ["Mrs Helen Carter", "27 Marine Parade", "LEIGH-ON-SEA", "SS9 2NA"]
    pdf = client.post(f"/api/jobs/{r['id']}/export", json={"fmt": "pdf", "settings": {}})
    page = PdfReader(io.BytesIO(pdf.content)).pages[0]
    assert abs(float(page.mediabox.width) - 220 * 72 / 25.4) < 1


def test_envelope_box_clear_of_stamp_and_barcode_zones():
    for env in ("DL", "C5", "C6"):
        w, h, x, y, bw, bh = envelope_box(env)
        assert y >= 40 and y + bh <= h - 18 and x + bw <= w and bw > 50


def test_merge_envelopes_keeps_order_and_leaves_out_flagged(client):
    csv_text = "name,address1,town,postcode\nAnn Lee,1 High St,Leigh-on-Sea,SS9 1AA\nBAD Bob,2 Low St,Southend,SS1 2BB\nCat Ng,3 Mid Rd,Westcliff,SS0 7CC\n"
    r = client.post("/api/merge", data={"profile": "jane", "mode": "DL", "settings": "{}"},
                    files={"recipients": ("r.csv", csv_text, "text/csv")}).json()
    assert r["status"] == "done", r
    assert r["result"]["pages"] == 2 and [f["row"] for f in r["result"]["flagged_rows"]] == [2]
    pdf = PdfReader(io.BytesIO(client.get(f"/api/jobs/{r['id']}/mailing.pdf").content))
    assert len(pdf.pages) == 2
    manifest = client.get(f"/api/jobs/{r['id']}/manifest.csv").text.splitlines()
    assert manifest[1].startswith("1,ok-printed") and manifest[2].startswith("2,flagged")


def test_merge_letter_template_checks_columns(client):
    r = client.post("/api/merge", data={"profile": "jane", "mode": "letter", "template": "Dear {{first_name}},", "settings": "{}"},
                    files={"recipients": ("r.csv", "name\nAnn\n", "text/csv")})
    assert r.status_code == 400 and "first_name" in r.json()["detail"]


def test_form_download_and_bad_slug(client):
    r = client.post("/api/form", data={"name": "Jane Doe"})
    assert r.content[:4] == b"%PDF"
    bad = client.post("/api/profiles/from-letter", data={"slug": "Bad Slug", "name": "x", "consent_by": "x",
                                                         "consent_date": "2026-10-09", "transcript": "a"},
                      files={"pdf": ("a.pdf", b"x"), "evidence": ("e.txt", b"x")})
    assert bad.status_code == 400


def test_write_fitted_rewraps_when_hand_is_wider_than_estimated(tmp_path):
    from hwmimic.engine.generator import Generator
    from hwmimic.layout import Style, TextBox, layout_block
    from hwmimic.web.app import write_fitted

    class WideEngine(FakeEngine):
        def generate(self, ref_image, ref_text, texts, seed):
            out = []
            for t in texts:  # twice as wide per character as the reference lines suggest
                img = Image.new("L", (32 * len(t) + 20, 64), 255)
                ImageDraw.Draw(img).text((8, 14), " ".join(t), fill=0, font=ImageFont.load_default(size=28))
                out.append(np.asarray(img))
            return out

    class OkReader:
        def __init__(self, engine):
            self.engine = engine

        def read(self, images):
            return [""] * len(images)

    p = StyleProfile.create("w", "W", tmp_path)
    for k in range(3):
        img = Image.new("L", (400, 64), 255)
        ImageDraw.Draw(img).text((8, 14), f"reference line {k}", fill=0, font=ImageFont.load_default(size=28))
        p.add_line(f"reference line {k}", np.asarray(img))
    p.compute_metrics()
    gen = Generator(WideEngine(), OkReader(None), tolerance=1.0)
    style = Style(size_pt=14, natural=False)
    text = "the quick brown fox jumps over the lazy dog and keeps on running far away"
    results = write_fitted(gen, p, text, 100, style, seed=0)
    widths = [layout_block([r.image], TextBox(1e6, 1e6), style, 0).content_width() for r in results]
    assert max(widths) <= 100


def test_merge_chunks_keep_csv_order(client, monkeypatch):
    from hwmimic.web import app as web_app
    monkeypatch.setattr(web_app, "MERGE_CHUNK", 2)
    names = ["Ann Lee", "Bob Day", "Cat Ng", "Dan Orr", "Eve Pym"]
    csv_text = "name,address1,town,postcode\n" + "".join(f"{n},1 High St,Leigh,SS9 1AA\n" for n in names)
    r = client.post("/api/merge", data={"profile": "jane", "mode": "DL", "settings": "{}"},
                    files={"recipients": ("r.csv", csv_text, "text/csv")}).json()
    assert r["status"] == "done" and r["result"]["pages"] == 5, r
    pdf = PdfReader(io.BytesIO(client.get(f"/api/jobs/{r['id']}/mailing.pdf").content))
    assert len(pdf.pages) == 5
