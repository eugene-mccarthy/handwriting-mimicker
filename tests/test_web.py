import io
import re
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont
from pypdf import PdfReader

from hwmimic import cli
from hwmimic.profile import StyleProfile
from hwmimic.web.app import MERGE_CHUNK, create_app, envelope_box


class FakeEngine:
    def generate(self, ref_image, ref_text, texts, seed):
        out = []
        for t in texts:
            img = Image.new("L", (16 * len(t) + 20, 64), 255)
            ImageDraw.Draw(img).text((8, 14), t, fill=0, font=ImageFont.load_default(size=28))
            out.append(np.asarray(img))
        return out


class EchoReader:
    """Reads back exactly what was intended, except texts containing one of `broken`."""

    def __init__(self):
        self.intended = {}  # id(image array) -> text the engine was asked to write
        self.broken = {"BAD"}

    def read(self, images):
        texts = [self.intended.get(id(i), "my best guess") for i in images]  # unknown images: a scanned letter
        return ["???" if any(b in t for b in self.broken) else t for t in texts]


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    reader = EchoReader()
    engine = FakeEngine()
    real_generate = engine.generate
    calls: list[str] = []

    def generate(ref_image, ref_text, texts, seed):  # remember intended texts for the echo reader
        images = real_generate(ref_image, ref_text, texts, seed)
        reader.intended.update({id(i): t for i, t in zip(images, texts)})
        calls.extend(texts)
        if any("STOP" in t for t in texts):  # simulate pressing Stop while this piece is written
            for job in app.state.jobs.jobs.values():
                job.cancelled = True
        return images

    engine.generate = generate
    monkeypatch.setattr(cli, "make_engine", lambda: engine)
    monkeypatch.setattr(cli, "make_reader", lambda: reader)
    p = StyleProfile.create("jane", "Jane Doe", tmp_path / "profiles")
    for k in range(3):
        img = Image.new("L", (400, 64), 255)
        ImageDraw.Draw(img).text((8, 14), f"reference line {k}", fill=0, font=ImageFont.load_default(size=28))
        p.add_line(f"reference line {k}", np.asarray(img))
    p.compute_metrics()
    p.save()  # a font: no candidate or consent record needed
    StyleProfile.create("empty", "Empty", tmp_path / "profiles").save()
    app = create_app(inline_jobs=True)
    c = TestClient(app)
    c.reader, c.calls = reader, calls
    return c


def _write(client, text="Dear Helen,", **settings):
    r = client.post("/api/write", json={"profile": "jane", "text": text, "settings": settings})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["status"] == "done", job
    return job["id"]


def test_index_and_profiles(client):
    assert "Handwriting Studio" in client.get("/").text
    ps = {p["slug"]: p for p in client.get("/api/profiles").json()}
    assert ps["jane"]["ready"] and not ps["empty"]["ready"]  # no sample lines yet
    assert "consent" not in ps["jane"]
    assert client.get(f"/api/profiles/jane/lines/{ps['jane']['sample_line']}.png").headers["content-type"] == "image/png"


def test_page_and_scripts_are_rechecked_on_every_load(client):
    assert client.get("/").headers["cache-control"] == "no-cache"
    assert client.get("/static/app.js").headers["cache-control"] == "no-cache"


def test_write_render_and_export(client):
    jid = _write(client, box_w=100, box_h=30)
    r = client.post(f"/api/jobs/{jid}/render", json={"box_w": 100, "box_h": 30, "pen": 1.0}).json()
    assert r["flagged"] == 0 and r["pages"][0]["svg"].startswith("<svg")
    thin = client.post(f"/api/jobs/{jid}/render", json={"box_w": 100, "box_h": 30, "pen": 0.0}).json()
    assert thin["pages"][0]["svg"] != r["pages"][0]["svg"]  # pen slider changes the outlines without regenerating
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


def test_render_reports_the_size_of_the_writing(client):
    jid = _write(client, text="Dear Helen,\nThank you", box_w=120, box_h=80)
    r = client.post(f"/api/jobs/{jid}/render", json={"box_w": 120, "box_h": 80}).json()
    assert 0 < r["content"]["h"] < 80 and 0 < r["content"]["w"] <= 120  # lets the page fit the box to the writing
    fitted = client.post(f"/api/jobs/{jid}/render", json={"box_w": 120, "box_h": r["content"]["h"] + 1}).json()
    assert not fitted["overflow"]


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


def test_envelope_geometry_is_served_for_the_preview(client):
    env = client.get("/api/envelopes").json()
    assert env["DL"] == dict(zip(["w", "h", "x", "y", "bw", "bh"], envelope_box("DL")))
    assert set(env) == {"DL", "C5", "C6"}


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
    bad = client.post("/api/profiles/from-letter", data={"slug": "Bad Slug", "name": "x", "transcript": "a"},
                      files={"pdf": ("a.pdf", b"x")})
    assert bad.status_code == 400


def test_retry_rewrites_only_the_flagged_lines(client):
    client.reader.broken = {"FLAKY"}
    jid = _write(client, text="Dear Helen,\nFLAKY line", box_w=150)
    first = client.post(f"/api/jobs/{jid}/render", json={"box_w": 150}).json()
    assert [l["flagged"] for l in first["lines"]] == [False, True]
    client.reader.broken = set()
    client.calls.clear()
    r = client.post(f"/api/jobs/{jid}/retry").json()
    assert r["status"] == "done" and r["result"]["piece"] == jid, r
    assert client.calls == ["FLAKY line"]  # the good line is kept, not rewritten
    after = client.post(f"/api/jobs/{jid}/render", json={"box_w": 150}).json()  # the piece keeps its id
    assert after["flagged"] == 0 and [l["text"] for l in after["lines"]] == ["Dear Helen,", "FLAKY line"]
    assert [len(l["takes"]) for l in after["lines"]] == [1, 2]  # the flagged take is kept, the new one picked
    assert after["lines"][1]["take"] == 1
    assert client.post(f"/api/jobs/{jid}/retry").status_code == 409  # nothing left to fix


def test_new_take_of_one_line_then_flip_back(client):
    jid = _write(client, text="Dear Helen,\nThank you", box_w=150)
    client.calls.clear()
    r = client.post(f"/api/jobs/{jid}/lines/1/new-take").json()
    assert r["status"] == "done" and r["result"]["piece"] == jid, r
    assert client.calls == ["Thank you"]  # only that line is written again
    view = client.post(f"/api/jobs/{jid}/render", json={"box_w": 150}).json()
    assert [l["take"] for l in view["lines"]] == [0, 1] and len(view["lines"][1]["takes"]) == 2
    back = client.post(f"/api/jobs/{jid}/lines/1/pick", json={"take": 0, "settings": {"box_w": 150}})
    assert back.status_code == 200 and back.json()["lines"][1]["take"] == 0  # flipping takes needs no GPU
    assert client.calls == ["Thank you"]


def test_picking_a_flagged_take_counts_for_export(client):
    client.reader.broken = {"FLAKY"}
    jid = _write(client, text="FLAKY line")
    client.reader.broken = set()
    client.post(f"/api/jobs/{jid}/retry")
    assert client.post(f"/api/jobs/{jid}/export", json={"fmt": "svg", "settings": {}}).status_code == 200
    picked = client.post(f"/api/jobs/{jid}/lines/0/pick", json={"take": 0, "settings": {}}).json()
    assert picked["flagged"] == 1 and picked["lines"][0]["recognized"] == "???"
    assert client.post(f"/api/jobs/{jid}/export", json={"fmt": "svg", "settings": {}}).status_code == 409


def test_takes_reject_lines_and_takes_that_do_not_exist(client):
    jid = _write(client, text="Dear Helen,")
    assert client.post(f"/api/jobs/{jid}/lines/5/pick", json={"take": 0, "settings": {}}).status_code == 404
    assert client.post(f"/api/jobs/{jid}/lines/0/pick", json={"take": 3, "settings": {}}).status_code == 404
    assert client.post(f"/api/jobs/{jid}/lines/5/new-take").status_code == 404
    assert client.post("/api/jobs/nope/lines/0/new-take").status_code == 409


def test_a_long_line_fills_a_wide_box_in_one_line(client):
    text = "It is with great regret that I write to tell you the whole of this news in one long line"
    client.calls.clear()
    jid = _write(client, text=text, box_w=400, box_h=40, size_pt=8)
    r = client.post(f"/api/jobs/{jid}/render", json={"box_w": 400, "box_h": 40, "size_pt": 8}).json()
    assert [l["text"] for l in r["lines"]] == [text] and r["flagged"] == 0
    assert len(client.calls) == 2 and set(text.split()) == set(" ".join(client.calls).split())  # in pieces


def test_a_font_learns_how_wide_it_writes(client):
    from hwmimic.config import data_dir
    jane = lambda: StyleProfile.load(data_dir() / "profiles" / "jane").metrics  # noqa: E731
    assert "gen_ratio" not in jane()
    _write(client, text="Thank you for your support last week.", box_w=150)
    first = jane()["gen_ratio"]
    assert first > 0
    _write(client, text="A second note to learn from", box_w=150)
    assert jane()["gen_ratio"] > 0  # blended with what it wrote next


def test_paper_and_margins_place_the_writing_on_the_page(client):
    paper = {"box_w": 118, "box_h": 180, "page_w": 148, "page_h": 210, "margin_l": 15, "margin_t": 20}
    jid = _write(client, text="Dear Helen,\nThank you", **paper)
    view = client.post(f"/api/jobs/{jid}/render", json=paper).json()
    assert view["page"] == {"w": 148, "h": 210, "x": 15, "y": 20}
    moved = client.post(f"/api/jobs/{jid}/render", json={**paper, "margin_t": 40}).json()  # no rewrite needed
    assert moved["page"]["y"] == 40 and moved["pages"] == view["pages"]
    pdf = PdfReader(io.BytesIO(client.post(f"/api/jobs/{jid}/export", json={"fmt": "pdf", "settings": paper}).content))
    box = pdf.pages[0].mediabox
    assert abs(float(box.width) - 148 * 72 / 25.4) < 1 and abs(float(box.height) - 210 * 72 / 25.4) < 1
    svg = ET.fromstring(client.post(f"/api/jobs/{jid}/export", json={"fmt": "svg", "settings": paper}).text)
    assert svg.get("width") == "148mm"
    xs = []  # each outline: a start point, then steps, in hundredths of a millimetre
    for start, steps in re.findall(r"M(-?\d+) -?\d+l([^z]*)z", svg[0].get("d")):
        xs += list(int(start) + np.cumsum([0] + [int(v) for v in re.findall(r"-?\d+", steps)[0::2]]))
    assert min(xs) / 100 >= 15 - 0.5  # the left margin is kept


def test_without_paper_the_page_is_the_box(client):
    jid = _write(client, box_w=100, box_h=30)
    assert client.post(f"/api/jobs/{jid}/render", json={"box_w": 100, "box_h": 30}).json()["page"] == \
        {"w": 100, "h": 30, "x": 0, "y": 0}


def test_render_says_where_each_line_is(client):
    jid = _write(client, text="Dear Helen,\nThank you\nfor reading", box_w=150, box_h=60)
    r = client.post(f"/api/jobs/{jid}/render", json={"box_w": 150, "box_h": 60}).json()
    boxes = r["pages"][0]["line_boxes"]
    assert len(boxes) == 3 and all(x0 < x1 and y0 < y1 for x0, y0, x1, y1 in boxes)
    assert boxes[0][1] < boxes[1][1] < boxes[2][1]  # top to bottom, in mm from the box's corner
    assert max(b[3] for b in boxes) <= r["content"]["h"] + 0.05  # content height is rounded to 0.1 mm


def test_job_reports_elapsed_time(client):
    r = client.post("/api/write", json={"profile": "jane", "text": "hi"}).json()
    assert r["elapsed"] >= 0


ENVELOPE_CSV = ("Title,First Name,Surname,Address Line 1,Address Line 2,Town,Post Code\n"
                "Mrs,Ann,Lee,1 High St,,Leigh-on-Sea,ss91aa\n"
                "Mr,Bob,Ray,2 Low St,Flat 2,Southend,\n"
                "Dr,Cat,Ng,3 Mid Rd,,Westcliff,SS0\n")


def _preview(client, csv_text, **data):
    r = client.post("/api/merge/preview", data={"mode": "DL", **data}, files={"recipients": ("r.csv", csv_text, "text/csv")})
    assert r.status_code == 200, r.text
    return r.json()


def test_merge_preview_guesses_columns_and_reports_problems(client):
    p = _preview(client, ENVELOPE_CSV)
    assert p["rows"] == 3 and p["columns"][0] == "Title"
    assert p["mapping"] == {"name": ["Title", "First Name", "Surname"], "address": ["Address Line 1", "Address Line 2"],
                            "town": "Town", "postcode": "Post Code"}
    assert p["samples"][0]["text"] == "Mrs Ann Lee\n1 High St\nLEIGH-ON-SEA\nSS9 1AA"
    assert not p["errors"]
    warnings = " ".join(p["warnings"])
    assert "no postcode" in warnings and "row 2" in warnings
    assert "row 3" in warnings and "SS0" in warnings  # malformed postcode
    assert p["estimate_s"][0] > 0 and p["lines_per_piece"] == pytest.approx(4)


def test_merge_preview_without_postcode_column_is_an_error(client):
    p = _preview(client, "name,address1,town\nAnn,1 High St,Leigh\n")
    assert p["mapping"]["postcode"] is None and any("postcode" in e for e in p["errors"])


def test_merge_uses_chosen_columns(client):
    csv_text = "Who,Street,Place,PC\nAnn Lee,1 High St,Leigh-on-Sea,SS9 1AA\n"
    cols = '{"name": ["Who"], "address": ["Street"], "town": "Place", "postcode": "PC"}'
    p = _preview(client, csv_text, columns=cols)
    assert p["samples"][0]["text"] == "Ann Lee\n1 High St\nLEIGH-ON-SEA\nSS9 1AA"
    r = client.post("/api/merge", data={"profile": "jane", "mode": "DL", "columns": cols},
                    files={"recipients": ("r.csv", csv_text, "text/csv")}).json()
    assert r["status"] == "done" and r["result"]["pages"] == 1
    bad = client.post("/api/merge/preview", data={"mode": "DL", "columns": '{"name": ["Nope"], "address": [], "town": null, "postcode": "PC"}'},
                      files={"recipients": ("r.csv", csv_text, "text/csv")}).json()
    assert any("Nope" in e for e in bad["errors"])


def test_merge_letter_placeholders_match_headers_loosely(client):
    csv_text = "First Name,Ward\nAnn,Chalkwell\n,Belfairs\n"
    p = _preview(client, csv_text, mode="letter", template="Dear {{first_name}},\r\nSee you in {{ Ward }}.")
    assert p["samples"][0]["text"] == "Dear Ann,\nSee you in Chalkwell."
    assert any("empty" in w and "row 2" in w for w in p["warnings"])
    missing = _preview(client, csv_text, mode="letter", template="Dear {{nickname}},")
    assert any("nickname" in e for e in missing["errors"])


def test_merge_reads_excel_ansi_csv(client):
    csv_bytes = "name,address1,town,postcode\nRenée Côté,1 High St,Leigh-on-Sea,SS9 1AA\n".encode("cp1252")
    p = client.post("/api/merge/preview", data={"mode": "DL"}, files={"recipients": ("r.csv", csv_bytes, "text/csv")}).json()
    assert p["samples"][0]["text"].startswith("Renée Côté")


def test_merge_limit_writes_only_the_first_rows(client):
    r = client.post("/api/merge", data={"profile": "jane", "mode": "DL", "limit": "2"},
                    files={"recipients": ("r.csv", ENVELOPE_CSV.replace(",SS0\n", ",SS0 7CC\n").replace("Southend,\n", "Southend,SS1 2BB\n"), "text/csv")}).json()
    assert r["status"] == "done", r
    assert r["result"]["rows"] == 2 and r["result"]["pages"] == 2 and r["result"]["seconds_per_piece"] >= 0
    previews = r["result"]["previews"]  # a trial shows its pieces on screen
    assert [p["row"] for p in previews] == [1, 2] and previews[0]["svg"].startswith("<svg")
    assert previews[0]["page"]["envelope"] == "DL" and previews[0]["box"]["w"] == envelope_box("DL")[4]
    inline = client.get(f"/api/jobs/{r['id']}/mailing.pdf?inline=1")
    assert inline.headers["content-disposition"].startswith("inline")


def test_stopping_a_merge_keeps_the_finished_pieces(client):
    # Pieces are written MERGE_CHUNK at a time; Stop takes effect before the next chunk.
    names = ["Ann", "STOP Bob"] + [f"P{k}" for k in range(MERGE_CHUNK)]
    csv_text = "name,address1,town,postcode\n" + "".join(f"{n},{k} High St,Leigh,SS9 1AA\n" for k, n in enumerate(names))
    r = client.post("/api/merge", data={"profile": "jane", "mode": "DL"}, files={"recipients": ("r.csv", csv_text, "text/csv")}).json()
    assert r["status"] == "done" and r["result"]["stopped"] and r["result"]["pages"] == MERGE_CHUNK
    assert "previews" not in r["result"]  # full runs don't carry on-screen previews
    manifest = client.get(f"/api/jobs/{r['id']}/manifest.csv").text.splitlines()
    assert manifest[MERGE_CHUNK + 1].startswith(f"{MERGE_CHUNK + 1},not-written")
    assert client.post(f"/api/jobs/{r['id']}/cancel").status_code == 409  # already finished


def _letter_pdf(tmp_path, lines=("Dear Helen, thank you", "for reading my letter", "Best wishes, Jane"), fmt="PDF"):
    page = Image.new("L", (1200, 900), 255)
    d = ImageDraw.Draw(page)
    for k, t in enumerate(lines):
        d.text((100, 150 + k * 160), t, fill=0, font=ImageFont.load_default(size=56))
    out = tmp_path / f"letter.{fmt.lower()}"
    page.save(out, fmt, resolution=150)
    return out.read_bytes()


def test_letter_can_be_a_photo(client, tmp_path):
    files = {"pdf": ("letter.jpg", _letter_pdf(tmp_path, fmt="JPEG"), "image/jpeg")}
    job = client.post("/api/letter/lines", files=files).json()
    assert job["status"] == "done" and len(job["result"]["lines"]) == 3, job
    data = {"name": "Photo hand", "transcript": "Dear Helen, thank you\nfor reading my letter\nBest wishes, Jane"}
    r = client.post("/api/profiles/from-letter", data=data, files=files)
    assert r.status_code == 200 and r.json() == {"slug": "photo-hand", "lines": 3}, r.text
    bad = client.post("/api/profiles/from-letter", data={**data, "force": "true"}, files={"pdf": ("x.jpg", b"not an image")})
    assert bad.status_code == 422 and "JPG or PNG" in bad.json()["detail"]


def test_a_font_learns_from_several_letters(client, tmp_path):
    first = ("Dear Helen, thank you", "for reading my letter", "Best wishes, Jane")
    second = ("Hello again Helen", "a second letter here")
    a, b = _letter_pdf(tmp_path, first), _letter_pdf(tmp_path, second, fmt="JPEG")
    files = [("pdf", ("letter.pdf", a, "application/pdf")), ("pdf", ("letter.jpg", b, "image/jpeg"))]
    job = client.post("/api/letter/lines", files=files).json()
    lines = job["result"]["lines"]
    assert [(l["index"], l["file"]) for l in lines] == [(0, 0), (1, 0), (2, 0), (3, 1), (4, 1)]
    data = {"name": "Two letters", "transcript": "\n".join([*first, second[1]]), "exclude": "3"}  # skip line 4
    r = client.post("/api/profiles/from-letter", data=data, files=files)
    assert r.status_code == 200 and r.json() == {"slug": "two-letters", "lines": 4}, r.text
    same_name = [("pdf", ("scan.jpg", b, "image/jpeg")), ("pdf", ("scan.jpg", b, "image/jpeg"))]  # two phone photos
    assert len(client.post("/api/letter/lines", files=same_name).json()["result"]["lines"]) == 4
    bad = client.post("/api/letter/lines", files=[*files, ("pdf", ("notes.txt", b"hello", "text/plain"))])
    assert bad.status_code == 422 and bad.json()["detail"].startswith("notes.txt")


def test_letter_lines_are_read_for_checking(client, tmp_path):
    r = client.post("/api/letter/lines", files={"pdf": ("letter.pdf", _letter_pdf(tmp_path), "application/pdf")})
    assert r.status_code == 200, r.text
    job = r.json()
    assert job["status"] == "done", job
    lines = job["result"]["lines"]
    assert [l["index"] for l in lines] == [0, 1, 2] and lines[0]["image"].startswith("data:image/png;base64,")
    assert all(l["guess"] == "my best guess" for l in lines)  # what the reader made of each line
    assert client.post("/api/letter/lines", files={"pdf": ("x.pdf", b"not a pdf")}).status_code == 422


def test_font_from_letter_is_named_not_assigned_to_anyone(client, tmp_path):
    data = {"name": "Lauren's hand", "transcript": "Dear Helen, thank you\nfor reading my letter\nBest wishes, Jane"}
    files = {"pdf": ("letter.pdf", _letter_pdf(tmp_path), "application/pdf")}
    r = client.post("/api/profiles/from-letter", data=data, files=files)
    assert r.status_code == 200, r.text
    assert r.json() == {"slug": "lauren-s-hand", "lines": 3}
    font = {p["slug"]: p for p in client.get("/api/profiles").json()}["lauren-s-hand"]
    assert font["name"] == "Lauren's hand" and font["ready"]
    again = client.post("/api/profiles/from-letter", data=data, files=files)
    assert again.status_code == 409 and "Lauren's hand" in again.json()["detail"]
    assert client.post("/api/profiles/from-letter", data={**data, "force": "true"}, files=files).status_code == 200
    assert _write_with(client, "lauren-s-hand")


FIVE = ("Dear Helen, thank you", "for reading my letter", "it was lovely to", "hear from you again", "Best wishes, Jane")


def test_a_font_from_a_letter_knows_its_spacing_and_can_measure_it_again(client, tmp_path):
    files = {"pdf": ("letter.pdf", _letter_pdf(tmp_path, FIVE), "application/pdf")}
    r = client.post("/api/profiles/from-letter", data={"name": "Jo", "transcript": "\n".join(FIVE)}, files=files)
    assert r.status_code == 200, r.text
    fonts = {p["slug"]: p for p in client.get("/api/profiles").json()}
    own = fonts["jo"]["spacing"]
    assert 1 <= own["line_spacing"] <= 3 and "para_gap" not in own  # one paragraph: no gap to measure
    assert fonts["jane"]["spacing"] == {}  # a font without a letter has no spacing of its own
    again = client.post("/api/profiles/jane/spacing", files=files)
    assert again.status_code == 200 and again.json() == own
    assert {p["slug"]: p for p in client.get("/api/profiles").json()}["jane"]["spacing"] == own
    short = {"pdf": ("letter.pdf", _letter_pdf(tmp_path), "application/pdf")}
    assert client.post("/api/profiles/jane/spacing", files=short).status_code == 422  # three lines: too few
    assert client.post("/api/profiles/jane/spacing", files={"pdf": ("x.pdf", b"not a pdf")}).status_code == 422


def _write_with(client, slug):
    r = client.post("/api/write", json={"profile": slug, "text": "hello"}).json()
    return r["status"] == "done"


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


def test_write_fitted_lines_fill_the_box_when_a_hand_varies(tmp_path):
    # Real hands vary about +-10% in width from line to line and run wider than the font's
    # estimate, and now and then the engine botches a line at nearly twice the width. Lines
    # must still fit, and full lines come close to the box's width rather than every line
    # being cut down to suit the widest one.
    import random as rnd

    from hwmimic.engine.generator import Generator
    from hwmimic.layout import Style, TextBox, layout_block
    from hwmimic.web.app import write_fitted

    class JitteryEngine(FakeEngine):
        def generate(self, ref_image, ref_text, texts, seed):
            out = []
            for t in texts:
                r = rnd.Random(f"{seed}{t}")
                f = 1.3 * r.uniform(0.9, 1.1) * (1.9 if r.random() < 0.12 else 1)  # 30% wider than estimated
                img = Image.new("L", (16 * len(t) + 20, 64), 255)
                ImageDraw.Draw(img).text((8, 14), t, fill=0, font=ImageFont.load_default(size=28))
                out.append(np.asarray(img.resize((round(img.width * f), 64))))
            return out

    class OkReader:
        def read(self, images):
            return [""] * len(images)

    p = StyleProfile.create("j", "J", tmp_path)
    for k in range(3):
        img = Image.new("L", (400, 64), 255)
        ImageDraw.Draw(img).text((8, 14), f"reference line {k}", fill=0, font=ImageFont.load_default(size=28))
        p.add_line(f"reference line {k}", np.asarray(img))
    p.compute_metrics()
    gen = Generator(JitteryEngine(), OkReader(), tolerance=1.0)
    style = Style(size_pt=14, natural=False)
    text = ("Thank you for taking the time to read my letter. Over the past few months I have knocked on "
            "thousands of doors across Leigh and spoken with so many of you about the things that matter most "
            "to you: our high street, our schools, and the state of the roads after a long winter.")
    fills = []
    for seed in range(4):
        results = write_fitted(gen, p, text, 120, style, seed=seed)
        widths = [layout_block([r.image], TextBox(120, 1e6), style, 0).content_width() for r in results]
        assert max(widths) <= 120.5
        fills += [w / 120 for w in widths[:-1]]  # the paragraph's last line is as long as it is
    assert np.median(fills) >= 0.85 and np.percentile(fills, 10) >= 0.7, sorted(round(f, 2) for f in fills)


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


def test_paragraphs_get_a_gap_and_long_text_flows_onto_more_pages(client):
    import zipfile
    text = "\n".join(f"Paragraph number {k}" for k in range(8))
    paper = {"box_w": 100, "box_h": 50}
    jid = _write(client, text=text, **paper)
    tight = client.post(f"/api/jobs/{jid}/render", json={**paper, "para_gap": 0}).json()
    loose = client.post(f"/api/jobs/{jid}/render", json={**paper, "para_gap": 1.5}).json()
    assert [l["para"] for l in loose["lines"]] == list(range(8))
    assert 1 < len(tight["pages"]) < len(loose["pages"])  # bigger gaps use more paper
    on_pages = [i for pg in loose["pages"] for i, b in enumerate(pg["line_boxes"]) if b]
    assert on_pages == list(range(8)) and not loose["overflow"]
    settings = {**paper, "para_gap": 1.5, "page_w": 100, "page_h": 50}
    pdf = client.post(f"/api/jobs/{jid}/export", json={"fmt": "pdf", "settings": settings})
    assert len(PdfReader(io.BytesIO(pdf.content)).pages) == len(loose["pages"])
    for fmt in ("svg", "png"):
        z = zipfile.ZipFile(io.BytesIO(client.post(f"/api/jobs/{jid}/export", json={"fmt": fmt, "settings": settings}).content))
        assert z.namelist() == [f"handwriting-page-{k}.{fmt}" for k in range(1, len(loose["pages"]) + 1)]
    short = _write(client, text="One line", **paper)  # a single page still downloads as a plain file
    assert client.post(f"/api/jobs/{short}/export", json={"fmt": "svg", "settings": paper}).content[:4] == b"<svg"


def test_envelope_lines_stay_evenly_spaced(client):
    r = client.post("/api/envelope", json={"profile": "jane", "name_lines": ["Mrs Helen Carter"],
                                           "street_lines": ["27 Marine Parade", ""], "town": "Leigh-on-Sea",
                                           "postcode": "ss92na", "envelope": "DL"}).json()
    view = client.post(f"/api/jobs/{r['id']}/render", json={"para_gap": 2}).json()  # a gap would only be for notes
    bottoms = [b[3] for b in view["pages"][0]["line_boxes"]]
    assert len(view["pages"]) == 1 and max(np.diff(bottoms)) - min(np.diff(bottoms)) < 3


def test_a_written_piece_carries_on_after_the_studio_restarts(client):
    jid = _write(client, box_w=100, box_h=30)
    client.app.state.jobs.jobs.clear()  # what a restart forgets
    r = client.post(f"/api/jobs/{jid}/render", json={"box_w": 100, "box_h": 30})
    assert r.status_code == 200 and r.json()["pages"][0]["svg"].startswith("<svg")
    assert client.get(f"/api/jobs/{jid}").json()["status"] == "done"
    assert client.get("/api/jobs/..%2F..%2Fx").status_code == 404


def test_one_word_is_written_again_and_a_line_can_be_given_new_text(client):
    jid = _write(client, "Dear Helen, thank you", box_w=180, box_h=40)
    r = client.post(f"/api/jobs/{jid}/lines/0/words/1/new-take")
    assert r.status_code == 200 and r.json()["status"] == "done", r.text
    line = client.post(f"/api/jobs/{jid}/render", json={"box_w": 180, "box_h": 40}).json()["lines"][0]
    assert len(line["takes"]) == 2 and line["take"] == 1 and line["text"] == "Dear Helen, thank you"
    assert client.post(f"/api/jobs/{jid}/lines/0/words/9/new-take").status_code == 404
    r = client.post(f"/api/jobs/{jid}/lines/0/text", json={"text": "Dear  Mary, thanks"})
    assert r.status_code == 200 and r.json()["status"] == "done", r.text
    line = client.post(f"/api/jobs/{jid}/render", json={"box_w": 180, "box_h": 40}).json()["lines"][0]
    assert line["text"] == "Dear Mary, thanks" and len(line["takes"]) == 1 and not line["flagged"]
    assert client.post(f"/api/jobs/{jid}/lines/0/text", json={"text": "   "}).status_code == 422


def test_written_pieces_are_listed_to_open_again(client):
    from hwmimic.web.app import piece_text
    jid = _write(client, "Dear Helen,\n\nThank you for reading", box_w=180, box_h=60)
    (p,) = client.get("/api/pieces").json()
    assert p["id"] == jid and p["profile"] == "jane" and p["text"] == "Dear Helen,\n\nThank you for reading"
    lines = [{"text": "Dear Helen,", "para": 0}, {"text": "Thank you", "para": 2}, {"text": "for reading", "para": 2}]
    assert piece_text(lines) == "Dear Helen,\n\nThank you for reading"  # a piece saved without its text


def test_refinements_are_reversible_and_export_the_preview(client):
    jid = _write(client, text="Dear Helen, thank you")
    count = len(client.calls)
    root = f"/api/jobs/{jid}"

    def render(**options):
        return client.post(root + "/render", json=options).json()["pages"][0]["svg"]

    original = render()
    options = dict(legibility=.65, neatness=.45, variation=.35)
    preview = render(**options)
    assert preview != original
    assert render(legibility=0, neatness=0, variation=0) == original
    assert client.post(root + "/export", json={"fmt": "svg", "settings": options}).text == preview
    assert len(client.calls) == count
    for name in options:
        for value in (-.01, 1.01):
            assert client.post(root + "/render", json={name: value}).status_code == 422


def test_merge_varies_duplicate_greetings_reproducibly(client):
    def trial(variation):
        r = client.post("/api/merge", data={"profile": "jane", "mode": "letter", "limit": "2",
                        "template": "Dear {{name}},", "settings": '{"natural":false,"texture":0,"variation":%s}' % variation},
                        files={"recipients": ("r.csv", "name\nHelen\nHelen\n", "text/csv")}).json()
        assert r["status"] == "done", r
        return [p["svg"] for p in r["result"]["previews"]]

    plain = trial(0)
    assert plain[0] == plain[1]
    varied = trial(1)
    assert varied[0] != varied[1]
    assert varied == trial(1)


def test_refine_scan_without_models_or_saved_profile(client):
    a = Image.new("RGBA", (400, 64), (0, 0, 0, 0))
    ImageDraw.Draw(a).text((10, 8), "Dear Helen,", fill="navy", font=ImageFont.load_default(size=36))
    buf = io.BytesIO()
    a.save(buf, "PNG")
    files = {"image": ("line.png", buf.getvalue(), "image/png")}
    def proof(seed):
        return client.post("/api/refine", files=files, data={"settings": '{"variation":0.8,"seed":%d}' % seed})
    first = proof(1)
    assert first.status_code == 200
    assert ET.fromstring(first.text)[0].get("d")
    assert first.text == proof(1).text != proof(2).text
    assert not client.calls
    assert client.post("/api/refine", files={"image": ("broken.png", b"not an image")}).status_code == 422
    blank = io.BytesIO()
    Image.new("L", (400, 64), 255).save(blank, "PNG")
    assert client.post("/api/refine", files={"image": ("blank.png", blank.getvalue())}).status_code == 422
