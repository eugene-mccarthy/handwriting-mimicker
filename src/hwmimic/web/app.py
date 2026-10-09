"""hwmimic Studio: a local web app over the engine, layout and export modules."""
import csv
import io
import json
import re
import shutil
import tempfile
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from pypdf import PdfReader, PdfWriter

from hwmimic import cli
from hwmimic.build import profile_from_form, profile_from_pdf
from hwmimic.config import data_dir
from hwmimic.engine.generator import Generator, LineRequest, score_references
from hwmimic.export import to_pdf, to_png, to_svg
from hwmimic.form.layout import default_prompts
from hwmimic.form.pdf import make_form_pdf
from hwmimic.intake.form_photo import FormNotFound
from hwmimic.layout import Style, TextBox, chars_per_line, format_address, layout_block, wrap_text
from hwmimic.profile import Consent, ConsentMissing, StyleProfile
from hwmimic.web.jobs import Job, JobRunner

STATIC = Path(__file__).parent / "static"
ENVELOPES = {"DL": (220.0, 110.0), "C5": (229.0, 162.0), "C6": (162.0, 114.0)}
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")


class Settings(BaseModel):
    box_w: float = Field(120, gt=0)
    box_h: float = Field(40, gt=0)
    size_pt: float = Field(14, gt=2, le=96)
    spacing: float = Field(1.6, gt=0.5, le=4)
    pen: float = Field(0.5, ge=0, le=1)
    colour: str = Field("#1f3a8a", pattern=r"^#[0-9a-fA-F]{6}$")
    align: str = Field("left", pattern=r"^(left|centre|right)$")
    natural: bool = True
    seed: int = 0

    def box(self) -> TextBox:
        return TextBox(self.box_w, self.box_h, align=self.align)

    def style(self) -> Style:
        return Style(self.size_pt, self.spacing, self.pen, self.colour, self.natural)


class WriteRequest(BaseModel):
    profile: str
    text: str = Field(min_length=1, max_length=4000)
    settings: Settings = Settings()


class EnvelopeRequest(BaseModel):
    profile: str
    name_lines: list[str]
    street_lines: list[str]
    town: str
    postcode: str
    envelope: str = Field("DL", pattern=r"^(DL|C5|C6)$")
    settings: Settings = Settings(size_pt=16, spacing=1.5)


class ExportRequest(BaseModel):
    fmt: str = Field(pattern=r"^(svg|pdf|png)$")
    settings: Settings
    allow_flagged: bool = False


def envelope_box(env: str) -> tuple[float, float, float, float, float, float]:
    """(page_w, page_h, box_x, box_y, box_w, box_h): address area clear of the stamp and the
    Royal Mail barcode strips (bottom 18 mm, top-right 75x40 mm)."""
    w, h = ENVELOPES[env]
    x, y = round(w * 0.30, 1), round(max(42.0, h * 0.40), 1)
    return w, h, x, y, round(w - x - 15, 1), round(h - y - 20, 1)


def _profiles_root() -> Path:
    return data_dir() / "profiles"


def _load(slug: str) -> StyleProfile:
    if not SLUG.match(slug):
        raise HTTPException(400, "Candidate ids use lowercase letters, digits and hyphens.")
    try:
        return StyleProfile.load(_profiles_root() / slug)
    except FileNotFoundError:
        raise HTTPException(404, f"No candidate called '{slug}'.")


MERGE_CHUNK = 8  # pieces written together; ~4 address lines each fills a 32-line batch


def write_fitted(gen: Generator, profile: StyleProfile, text: str, box_w: float, style: Style, seed: int):
    return write_fitted_many(gen, profile, [text], box_w, style, seed)[0]


def write_fitted_many(gen: Generator, profile: StyleProfile, texts: list[str], box_w: float, style: Style,
                      seed: int):
    """Wrap, write and check several texts in shared GPU batches. Any text whose hand comes
    out wider than estimated is re-wrapped to the measured width and written again (at most
    twice more); texts that fitted are kept."""
    max_chars = [chars_per_line(box_w, style.size_pt, profile.metrics)] * len(texts)
    out: list = [None] * len(texts)
    todo = list(range(len(texts)))
    for attempt in range(3):
        reqs, owner = [], []
        for i in todo:
            for t in wrap_text(texts[i], max_chars[i]):
                if t:
                    reqs.append(LineRequest(t))
                    owner.append(i)
        results = gen.generate_lines(profile, reqs, seed + attempt) if reqs else []
        still = []
        for i in todo:
            mine = [r for r, o in zip(results, owner) if o == i]
            widest = max((layout_block([r.image], TextBox(1e6, 1e6), style, seed).content_width() for r in mine),
                         default=0.0)
            out[i] = mine
            if widest > box_w and max_chars[i] > 8 and attempt < 2:
                max_chars[i] = max(8, int(max_chars[i] * box_w / widest * 0.95))
                still.append(i)
        todo = still
        if not todo:
            break
    return out


def create_app(inline_jobs: bool = False) -> FastAPI:
    app = FastAPI(title="hwmimic Studio")
    jobs = JobRunner(data_dir() / "jobs", inline=inline_jobs)
    models: dict = {}
    model_lock = threading.Lock()

    def engine_reader():
        with model_lock:
            if "engine" not in models:
                models["engine"] = cli.make_engine()
                models["reader"] = cli.make_reader()
        return models["engine"], models["reader"]

    # ---------- generation ----------

    def _save_lines(job: Job, results, page: dict) -> None:
        np.savez_compressed(job.dir / "lines.npz", *[r.image for r in results])
        meta = {"lines": [{"text": r.text, "recognized": r.recognized, "flagged": r.flagged} for r in results],
                "page": page}
        (job.dir / "meta.json").write_text(json.dumps(meta))

    def _load_lines(job: Job) -> tuple[list[np.ndarray], dict]:
        z = np.load(job.dir / "lines.npz")
        imgs = [z[f"arr_{i}"] for i in range(len(z.files))]
        return imgs, json.loads((job.dir / "meta.json").read_text())

    def _fit_page(s: Settings, page: dict) -> Settings:
        """Envelope jobs always lay out in the envelope's address area, left-aligned."""
        if "envelope" in page:
            _, _, _, _, bw, bh = envelope_box(page["envelope"])
            return s.model_copy(update={"box_w": bw, "box_h": bh, "align": "left"})
        return s

    def _preview(job: Job, s: Settings) -> dict:
        imgs, meta = _load_lines(job)
        s = _fit_page(s, meta["page"])
        block = layout_block(imgs, s.box(), s.style(), s.seed)
        return {"svg": to_svg(block, s.colour), "overflow": block.overflow, "lines": meta["lines"],
                "flagged": sum(l["flagged"] for l in meta["lines"]), "page": meta["page"],
                "box": {"w": s.box_w, "h": s.box_h}}

    def _generate(job: Job, profile: StyleProfile, text: str, s: Settings, page: dict) -> dict:
        job.message = "Loading the handwriting model (first run takes a minute)"
        engine, reader = engine_reader()
        job.message = "Writing and checking each line"
        results = write_fitted(Generator(engine, reader), profile, text, s.box_w, s.style(), s.seed)
        _save_lines(job, results, page)
        return _preview(job, s)

    @app.post("/api/write")
    def write(req: WriteRequest):
        p = _load(req.profile)
        try:
            p.require_consent()
        except ConsentMissing:
            raise HTTPException(403, f"No consent is recorded for {p.name}. Add it on the Candidates tab.")
        s = req.settings
        page = {"w": s.box_w, "h": s.box_h, "x": 0, "y": 0}
        return jobs.submit("write", lambda job: _generate(job, p, req.text, s, page)).public()

    @app.post("/api/envelope")
    def envelope(req: EnvelopeRequest):
        p = _load(req.profile)
        try:
            p.require_consent()
        except ConsentMissing:
            raise HTTPException(403, f"No consent is recorded for {p.name}. Add it on the Candidates tab.")
        lines = format_address(req.name_lines, req.street_lines, req.town, req.postcode)
        w, h, x, y, bw, bh = envelope_box(req.envelope)
        s = req.settings.model_copy(update={"box_w": bw, "box_h": bh, "align": "left"})
        page = {"w": w, "h": h, "x": x, "y": y, "envelope": req.envelope}
        return jobs.submit("envelope", lambda job: _generate(job, p, "\n".join(lines), s, page)).public()

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "That job no longer exists.")
        return job.public()

    @app.post("/api/jobs/{job_id}/render")
    def rerender(job_id: str, s: Settings):
        job = _done(job_id)
        return _preview(job, s)

    def _done(job_id: str) -> Job:
        job = jobs.get(job_id)
        if not job or job.status != "done" or not (job.dir / "lines.npz").exists():
            raise HTTPException(409, "Nothing to show yet: the writing job hasn't finished.")
        return job

    @app.post("/api/jobs/{job_id}/export")
    def export(job_id: str, req: ExportRequest):
        job = _done(job_id)
        imgs, meta = _load_lines(job)
        flagged = [l for l in meta["lines"] if l["flagged"]]
        if flagged and not req.allow_flagged:
            raise HTTPException(409, f"{len(flagged)} line(s) didn't read back correctly. "
                                     "Regenerate, or tick 'Export anyway'.")
        page = meta["page"]
        s = _fit_page(req.settings, page)
        block = layout_block(imgs, s.box(), s.style(), s.seed)
        name = f"handwriting-{job_id}.{req.fmt}"
        if req.fmt == "svg":
            return Response(to_svg(block, s.colour), media_type="image/svg+xml",
                            headers={"Content-Disposition": f'attachment; filename="{name}"'})
        out = job.dir / name
        if req.fmt == "png":
            to_png(block, s.colour).save(out, dpi=(300, 300))
            return FileResponse(out, media_type="image/png", filename=name)
        to_pdf([(block, page.get("x", 0), page.get("y", 0))], out, page["w"], page["h"], s.colour)
        return FileResponse(out, media_type="application/pdf", filename=name)

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str):
        job = jobs.get(job_id)
        if job and job.dir and job.dir.exists():
            shutil.rmtree(job.dir)
            jobs.jobs.pop(job_id, None)
        return {"deleted": job_id}

    # ---------- mail merge ----------

    @app.post("/api/merge")
    async def merge(profile: str = Form(...), mode: str = Form("letter"), template: str = Form(""),
                    settings: str = Form("{}"), allow_flagged: bool = Form(False), recipients: UploadFile = File(...)):
        p = _load(profile)
        try:
            p.require_consent()
        except ConsentMissing:
            raise HTTPException(403, f"No consent is recorded for {p.name}.")
        if mode not in ("letter", "DL", "C5", "C6"):
            raise HTTPException(400, "Choose letter, DL, C5 or C6.")
        rows = list(csv.DictReader(io.StringIO((await recipients.read()).decode("utf-8-sig"))))
        if not rows:
            raise HTTPException(400, "The CSV has no recipient rows.")
        s = Settings(**json.loads(settings or "{}"))
        if mode == "letter":
            missing = sorted({f for f in re.findall(r"{{\s*(\w+)\s*}}", template)} - set(rows[0]))
            if not template.strip():
                raise HTTPException(400, "Write the letter text, using {{column}} for each recipient's details.")
            if missing:
                raise HTTPException(400, f"The CSV has no column(s): {', '.join(missing)}.")
        return jobs.submit("merge", lambda job: _merge(job, p, mode, template, s, allow_flagged, rows)).public()

    def _row_text(mode: str, template: str, row: dict) -> str:
        if mode == "letter":
            return re.sub(r"{{\s*(\w+)\s*}}", lambda m: row.get(m.group(1), "").strip(), template)
        get = lambda *ks: next((row[k] for k in ks if row.get(k, "").strip()), "")  # noqa: E731
        names = [get("name", "Name", "full_name")]
        streets = [row[k] for k in ("address1", "address2", "address3", "Address1", "Address2", "Address3") if row.get(k, "").strip()]
        return "\n".join(format_address(names, streets, get("town", "Town", "post_town"), get("postcode", "Postcode")))

    def _merge(job: Job, p: StyleProfile, mode: str, template: str, s: Settings, allow_flagged: bool, rows: list[dict]) -> dict:
        job.message = "Loading the handwriting model"
        engine, reader = engine_reader()
        gen = Generator(engine, reader)
        if mode == "letter":
            page_w, page_h, bx, by, box = s.box_w, s.box_h, 0.0, 0.0, s.box()
        else:
            page_w, page_h, bx, by, bw, bh = envelope_box(mode)
            box = TextBox(bw, bh)
        writer, manifest, done_pages, flagged_rows = PdfWriter(), [], 0, []
        written: dict[int, list] = {}
        for i, row in enumerate(rows):
            if i not in written:  # write the next chunk of pieces together so the GPU batches stay full
                chunk = list(range(i, min(i + MERGE_CHUNK, len(rows))))
                job.message = f"Writing pieces {chunk[0] + 1}-{chunk[-1] + 1} of {len(rows)}"
                texts = [_row_text(mode, template, rows[k]) for k in chunk]
                written = dict(zip(chunk, write_fitted_many(gen, p, texts, box.width_mm, s.style(),
                                                             s.seed * 100003 + i)))
            results = written[i]
            flagged = [r for r in results if r.flagged]
            status = "flagged" if flagged else "ok"
            if flagged:
                flagged_rows.append({"row": i + 1, "lines": [f"{r.text} -> {r.recognized}" for r in flagged]})
            if not flagged or allow_flagged:
                block = layout_block([r.image for r in results], box, s.style(), s.seed + i)
                with tempfile.TemporaryDirectory() as td:
                    one = Path(td) / "p.pdf"
                    to_pdf([(block, bx, by)], one, page_w, page_h, s.colour)
                    writer.add_page(PdfReader(str(one)).pages[0])
                done_pages += 1
                status += "-printed"
            manifest.append({"row": i + 1, "status": status, "page": done_pages if status.endswith("printed") else ""})
            job.progress = (i + 1) / len(rows)
        pdf = job.dir / "mailing.pdf"
        with open(pdf, "wb") as f:
            writer.write(f)
        with open(job.dir / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["row", "status", "page"])
            w.writeheader()
            w.writerows(manifest)
        return {"pages": done_pages, "rows": len(rows), "flagged_rows": flagged_rows}

    @app.get("/api/jobs/{job_id}/mailing.pdf")
    def mailing_pdf(job_id: str):
        job = jobs.get(job_id)
        if not job or not (job.dir / "mailing.pdf").exists():
            raise HTTPException(404, "No mailing file for that job.")
        return FileResponse(job.dir / "mailing.pdf", media_type="application/pdf", filename=f"mailing-{job_id}.pdf")

    @app.get("/api/jobs/{job_id}/manifest.csv")
    def manifest_csv(job_id: str):
        job = jobs.get(job_id)
        if not job or not (job.dir / "manifest.csv").exists():
            raise HTTPException(404, "No manifest for that job.")
        return FileResponse(job.dir / "manifest.csv", media_type="text/csv", filename=f"manifest-{job_id}.csv")

    # ---------- candidates ----------

    @app.get("/api/profiles")
    def profiles():
        root = _profiles_root()
        out = []
        for d in sorted(root.glob("*/profile.json")) if root.exists() else []:
            p = StyleProfile.load(d.parent)
            out.append({"slug": p.slug, "name": p.name, "lines": len(p.lines), "consent": p.consent is not None,
                        "usable": len(p.usable_references()), "scored": any(s.score is not None for s in p.lines),
                        "sample_line": p.usable_references()[0].id if p.usable_references() else None})
        return out

    @app.get("/api/profiles/{slug}/lines/{line_id}.png")
    def line_image(slug: str, line_id: str):
        p = _load(slug)
        s = next((l for l in p.lines if l.id == line_id), None)
        if not s:
            raise HTTPException(404, "No such line.")
        buf = io.BytesIO()
        Image.fromarray(p.load_image(s)).save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png")

    @app.post("/api/form")
    def form_pdf(name: str = Form(...), local_words: str = Form("")):
        out = data_dir() / "forms"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"sample-form-{re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-') or 'candidate'}.pdf"
        make_form_pdf(path, name, default_prompts(local_words or None))
        return FileResponse(path, media_type="application/pdf", filename=path.name)

    async def _tmp(upload: UploadFile, d: Path) -> Path:
        path = d / Path(upload.filename or "upload").name
        path.write_bytes(await upload.read())
        return path

    def _check_new(slug: str):
        if not SLUG.match(slug):
            raise HTTPException(400, "Candidate ids use lowercase letters, digits and hyphens (e.g. jane-smith).")

    @app.post("/api/profiles/from-form")
    async def from_form(slug: str = Form(...), name: str = Form(...), consent_by: str = Form(...),
                        consent_date: str = Form(...), local_words: str = Form(""), force: bool = Form(False),
                        image: UploadFile = File(...), evidence: UploadFile = File(...)):
        _check_new(slug)
        with tempfile.TemporaryDirectory() as td:
            img, ev = await _tmp(image, Path(td)), await _tmp(evidence, Path(td))
            try:
                p = profile_from_form(slug, name, img, default_prompts(local_words or None),
                                      Consent(consent_by, consent_date, ""), _profiles_root(), force, ev)
            except FormNotFound:
                raise HTTPException(422, "Couldn't find the form's four corner markers. Photograph the whole page, flat and well lit.")
            except FileExistsError:
                raise HTTPException(409, f"'{slug}' already exists. Tick 'Replace existing' to rebuild it.")
            except (ValueError, OSError) as e:
                raise HTTPException(422, str(e))
        return {"slug": p.slug, "lines": len(p.lines)}

    @app.post("/api/profiles/from-letter")
    async def from_letter(slug: str = Form(...), name: str = Form(...), consent_by: str = Form(...),
                          consent_date: str = Form(...), transcript: str = Form(...), exclude: str = Form(""),
                          force: bool = Form(False), pdf: UploadFile = File(...), evidence: UploadFile = File(...)):
        _check_new(slug)
        texts = [t.strip() for t in transcript.splitlines() if t.strip()]
        try:
            skip = [int(v) for v in exclude.replace(",", " ").split()]
        except ValueError:
            raise HTTPException(400, "Lines to skip must be numbers, e.g. 31 32 33.")
        with tempfile.TemporaryDirectory() as td:
            src, ev = await _tmp(pdf, Path(td)), await _tmp(evidence, Path(td))
            try:
                p = profile_from_pdf(slug, name, src, texts, skip, Consent(consent_by, consent_date, ""),
                                     _profiles_root(), force, ev)
            except FileExistsError:
                raise HTTPException(409, f"'{slug}' already exists. Tick 'Replace existing' to rebuild it.")
            except (ValueError, OSError) as e:
                raise HTTPException(422, str(e))
        return {"slug": p.slug, "lines": len(p.lines)}

    @app.post("/api/profiles/{slug}/score")
    def score(slug: str):
        p = _load(slug)
        try:
            p.require_consent()
        except ConsentMissing:
            raise HTTPException(403, f"No consent is recorded for {p.name}.")

        def run(job: Job) -> dict:
            job.message = "Testing each sample line as a style reference"
            engine, reader = engine_reader()
            score_references(p, engine, reader)
            return {"usable": len(p.usable_references()), "lines": len(p.lines)}

        return jobs.submit("score", run).public()

    # ---------- page ----------

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    return app
