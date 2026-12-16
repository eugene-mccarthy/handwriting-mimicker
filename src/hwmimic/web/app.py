"""hwmimic Studio: a local web app over the engine, layout and export modules."""
import base64
import csv
import io
import json
import os
import random
import re
import shutil
import tempfile
import threading
import time
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from pypdf import PdfReader, PdfWriter

from hwmimic import cli
from hwmimic.build import profile_from_form, profile_from_pdf, spacing_from_pdf
from hwmimic.config import data_dir
from hwmimic.engine.generator import Generator, LineRequest, score_references
from hwmimic.engine.readback import matches, needs_strict
from hwmimic.export import to_pdf, to_pdf_pages, to_png, to_svg
from hwmimic.form.layout import default_prompts
from hwmimic.form.pdf import make_form_pdf
from hwmimic.imaging import resize_to_height, trim
from hwmimic.intake.form_photo import FormNotFound
from hwmimic.intake.pdf import page_images
from hwmimic.intake.segment import segment_lines
from hwmimic.layout import (FIT_SQUEEZE, Block, Style, TextBox, chars_for, chars_per_line, format_address,
                            layout_block, layout_pages, line_width_mm, measured_ratio, splice_word,
                            word_spans, wrap_paragraphs)
from hwmimic.profile import StyleProfile
from hwmimic.render.refine import prepare_line
from hwmimic.web import recipients as rcp
from hwmimic.web.jobs import Job, JobRunner

STATIC = Path(__file__).parent / "static"
ENVELOPES = {"DL": (220.0, 110.0), "C5": (229.0, 162.0), "C6": (162.0, 114.0)}
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,40}$")
UNREADABLE_LETTER = "Couldn't read that file. Choose a PDF, or a photo or scan saved as JPG or PNG."


class Settings(BaseModel):
    box_w: float = Field(120, gt=0)
    box_h: float = Field(40, gt=0)
    size_pt: float = Field(14, gt=2, le=96)
    spacing: float = Field(1.6, gt=0.5, le=4)
    pen: float = Field(0.5, ge=0, le=1)
    colour: str = Field("#1f3a8a", pattern=r"^#[0-9a-fA-F]{6}$")
    align: str = Field("left", pattern=r"^(left|centre|right)$")
    natural: bool = True
    # Space between paragraphs (in lines), whether each line but a paragraph's last is
    # stretched to the full width, and how rough the pen's edges are.
    para_gap: float = Field(0.5, ge=0, le=3)
    fill: bool = True
    texture: float = Field(0.5, ge=0, le=1)
    legibility: float = Field(0, ge=0, le=1)
    neatness: float = Field(0, ge=0, le=1)
    variation: float = Field(0, ge=0, le=1)
    seed: int = 0
    # The paper the box sits on, and where (mm from its left and top edges). Without a
    # paper the page is just the box.
    page_w: float | None = Field(None, gt=0, le=1000)
    page_h: float | None = Field(None, gt=0, le=1000)
    margin_l: float = Field(0, ge=0, le=500)
    margin_t: float = Field(0, ge=0, le=500)

    def box(self) -> TextBox:
        return TextBox(self.box_w, self.box_h, align=self.align)

    def style(self) -> Style:
        return Style(self.size_pt, self.spacing, self.pen, self.colour, self.natural, self.para_gap, self.fill,
                     self.texture, legibility=self.legibility, neatness=self.neatness, variation=self.variation)


class LineTextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=300)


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


class PickRequest(BaseModel):
    take: int = Field(ge=0)
    settings: Settings = Settings()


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
        raise HTTPException(400, "Font ids use lowercase letters, digits and hyphens.")
    try:
        return StyleProfile.load(_profiles_root() / slug)
    except FileNotFoundError:
        raise HTTPException(404, f"There's no font called '{slug}'.")


def font_id(name: str) -> str:
    """A file-safe id for a font name: "Lauren's hand" -> "lauren-s-hand"."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-")[:40].strip("-") or "font"


MERGE_CHUNK = 8  # pieces written together; ~4 address lines each fills a 32-line batch


def write_fitted(gen: Generator, profile: StyleProfile, text: str, box_w: float, style: Style, seed: int):
    return write_fitted_many(gen, profile, [text], box_w, style, seed)[0]


def write_fitted_many(gen: Generator, profile: StyleProfile, texts: list[str], box_w: float, style: Style,
                      seed: int):
    """Wrap, write and check several texts in shared GPU batches, so every line fits the box
    (layout narrows one a touch over, up to FIT_SQUEEZE) and full lines come close to its width.
    A few stray lines past the box are usually ones the engine botched, at up to twice the
    width: those are written again on their own (keeping the narrower take) before the hand
    is judged by them. A text whose lines then still run past the box, because the hand writes
    clearly wider than it was wrapped for, is re-wrapped at the width its lines came out (their
    median) and written again, at most twice; never to suit its single widest line."""
    max_chars = [chars_per_line(box_w, style.size_pt, profile.metrics)] * len(texts)
    out: list = [None] * len(texts)
    too_wide = lambda r: line_width_mm(r.image, style) > box_w * FIT_SQUEEZE  # noqa: E731

    def retake(which: list[tuple[int, int]], s: int) -> None:
        again = gen.generate_lines(profile, [LineRequest(out[i][k].text) for i, k in which], s)
        for (i, k), r in zip(which, again):
            old = out[i][k]
            r.para = old.para  # a retake stays in its line's paragraph
            if line_width_mm(r.image, style) < line_width_mm(old.image, style) and (old.flagged or not r.flagged):
                out[i][k] = r

    todo = list(range(len(texts)))
    for attempt in range(3):
        reqs, owner, paras = [], [], []
        for i in todo:
            for para, t in wrap_paragraphs(texts[i], max_chars[i]):
                if t:
                    reqs.append(LineRequest(t))
                    owner.append(i)
                    paras.append(para)
        results = gen.generate_lines(profile, reqs, seed + attempt) if reqs else []
        for r, para in zip(results, paras):
            r.para = para
        stray = []
        for i in todo:
            out[i] = [r for r, o in zip(results, owner) if o == i]
            wide = [k for k, r in enumerate(out[i]) if too_wide(r)]
            if 2 * len(wide) <= len(out[i]):  # most lines too wide is the hand, not the engine
                stray += [(i, k) for k in wide]
        if stray:
            retake(stray, seed + 10 + attempt)
        still = []
        for i in todo:
            mine = out[i]
            if attempt == 2 or not any(too_wide(r) for r in mine):
                continue
            seen = measured_ratio([(r.image, r.text) for r in mine])
            if seen:
                fewer = chars_for(box_w, style.size_pt, seen)
            else:  # lines too short to measure the hand by: go by the widest
                widest = max(line_width_mm(r.image, style) for r in mine)
                fewer = max(8, int(max_chars[i] * box_w * FIT_SQUEEZE / widest))
            if fewer * FIT_SQUEEZE < max_chars[i]:  # wider than layout's narrowing absorbs
                max_chars[i] = fewer
                still.append(i)
        todo = still
        if not todo:
            break
    for attempt in range(2):
        wide = [(i, k) for i, rs in enumerate(out) for k, r in enumerate(rs or []) if too_wide(r)]
        if not wide:
            break
        retake(wide, seed + 20 + attempt)
    learn_width(profile, [(r.image, r.text) for rs in out if rs for r in rs])
    return out


def piece_text(lines: list[dict]) -> str:
    """A written piece's text, from its lines (for pieces saved before the text itself was):
    the lines of a paragraph joined up, paragraphs on lines of their own, blank lines kept."""
    paras: dict[int, list[str]] = {}
    for line in lines:
        paras.setdefault(line.get("para", 0), []).append(line["text"])
    return "\n".join(" ".join(paras.get(k, [])) for k in range(max(paras) + 1)) if paras else ""


def learn_width(profile: StyleProfile, written: list) -> None:
    """Fold what this hand just wrote into its width ratio, so the next wrap fits first time."""
    seen = measured_ratio(written)
    if seen and profile.metrics.get("wpc64"):
        old = profile.metrics.get("gen_ratio")
        profile.metrics["gen_ratio"] = round(seen if old is None else 0.7 * old + 0.3 * seen, 4)
        profile.save()


def create_app(inline_jobs: bool = False) -> FastAPI:
    app = FastAPI(title="hwmimic Studio")
    jobs = app.state.jobs = JobRunner(data_dir() / "jobs", inline=inline_jobs)
    models: dict = {}
    model_lock = threading.Lock()
    # Renders and picks (request threads) and new takes (GPU thread) share a piece's files;
    # on Windows a file can't be replaced while another thread has it open.
    takes_lock = threading.RLock()

    def reader_only():
        with model_lock:
            if "reader" not in models:
                models["reader"] = cli.make_reader()
        return models["reader"]

    def engine_reader():
        reader = reader_only()
        with model_lock:
            if "engine" not in models:
                models["engine"] = cli.make_engine()
        return models["engine"], reader

    # ---------- generation ----------

    # Each written line keeps every take (version) of itself. meta["lines"][i] holds the
    # line's text, its takes' read-back results and which take is picked; its own
    # "recognized"/"flagged" always mirror the picked take, so export and checks just use them.

    def _take(r) -> dict:
        return {"recognized": r.recognized, "flagged": r.flagged}

    def _pick(line: dict, take: int) -> None:
        line.update(take=take, **line["takes"][take])

    def _replace(path: Path, write) -> None:
        """Write to a temporary name, then swap it in, so a crash never leaves half a file."""
        tmp = path.with_name(f"tmp-{path.name}")
        write(tmp)
        os.replace(tmp, path)

    def _save_meta(job: Job, meta: dict) -> None:
        with takes_lock:
            _replace(job.dir / "meta.json", lambda p: p.write_text(json.dumps(meta)))

    def _save_takes(job: Job, takes: list[list[np.ndarray]], meta: dict) -> None:
        arrays = {f"l{i}t{j}": img for i, line in enumerate(takes) for j, img in enumerate(line)}
        with takes_lock:
            _replace(job.dir / "takes.npz", lambda p: np.savez_compressed(p, **arrays))
            _save_meta(job, meta)

    def _load_meta(job: Job) -> dict:
        with takes_lock:
            return json.loads((job.dir / "meta.json").read_text())

    def _load_takes(job: Job) -> tuple[list[list[np.ndarray]], dict]:
        with takes_lock:
            meta = _load_meta(job)
            with np.load(job.dir / "takes.npz") as z:
                takes = [[z[f"l{i}t{j}"] for j in range(len(line["takes"]))] for i, line in enumerate(meta["lines"])]
        return takes, meta

    def _load_lines(job: Job) -> tuple[list[np.ndarray], dict]:
        """The picked take of each line."""
        takes, meta = _load_takes(job)
        return [t[line["take"]] for t, line in zip(takes, meta["lines"])], meta

    def _fit_page(s: Settings, page: dict) -> Settings:
        """Envelope jobs always lay out in the envelope's address area, left-aligned, one line to a
        paragraph: no gaps between lines, none stretched."""
        if "envelope" in page:
            _, _, _, _, bw, bh = envelope_box(page["envelope"])
            return s.model_copy(update={"box_w": bw, "box_h": bh, "align": "left", "para_gap": 0, "fill": False})
        return s

    def _page(s: Settings, page: dict) -> dict:
        """Where the writing goes: an envelope's own geometry, else the chosen paper and margins."""
        if "envelope" in page:
            return page
        return {"w": s.page_w or s.box_w, "h": s.page_h or s.box_h, "x": s.margin_l, "y": s.margin_t}

    def _blocks(imgs: list[np.ndarray], meta: dict, s: Settings) -> list[Block]:
        """The piece laid out: a note flows over as many pages as it needs, an envelope is one block."""
        paras = [l.get("para", 0) for l in meta["lines"]]
        return layout_pages(imgs, s.box(), s.style(), s.seed, paras, paginate="envelope" not in meta["page"])

    def _preview(job: Job, s: Settings) -> dict:
        imgs, meta = _load_lines(job)
        page = _page(s, meta["page"])
        s = _fit_page(s, meta["page"])
        blocks = _blocks(imgs, meta, s)
        last = blocks[-1]
        return {"overflow": any(b.overflow for b in blocks), "lines": meta["lines"],
                "flagged": sum(l["flagged"] for l in meta["lines"]), "page": page,
                "box": {"w": s.box_w, "h": s.box_h},
                "pages": [{"svg": to_svg(b, s.colour), "line_boxes": b.line_boxes} for b in blocks],
                "content": {"w": round(max(b.content_width() for b in blocks), 1), "h": round(last.content_height(), 1)}}

    def _generate(job: Job, profile: StyleProfile, text: str, s: Settings, page: dict) -> dict:
        job.message = "Loading the handwriting model (first run takes a minute)"
        engine, reader = engine_reader()
        job.message = "Writing and checking each line"
        results = write_fitted(Generator(engine, reader), profile, text, s.box_w, s.style(), s.seed)
        lines = [{"text": r.text, "para": r.para, "take": 0, "takes": [_take(r)], **_take(r)} for r in results]
        meta = {"profile": profile.slug, "lines": lines, "page": page, "text": text}
        _save_takes(job, [[r.image] for r in results], meta)
        return _preview(job, s)

    @app.get("/api/pieces")
    def pieces():
        """The written notes saved on this computer, newest first, to open again after the page
        was closed or reloaded: their takes and picks are all on disk."""
        out = []
        dirs = [d for d in jobs.root.glob("*") if (d / "takes.npz").exists() and (d / "meta.json").exists()]
        for d in sorted(dirs, key=lambda d: (d / "meta.json").stat().st_mtime, reverse=True)[:40]:
            try:
                meta = json.loads((d / "meta.json").read_text())
            except (OSError, ValueError):
                continue
            if "envelope" in meta.get("page", {}) or not meta.get("lines"):
                continue
            out.append({"id": d.name, "profile": meta.get("profile"), "text": meta.get("text") or piece_text(meta["lines"]),
                        "lines": len(meta["lines"]), "flagged": sum(bool(l.get("flagged")) for l in meta["lines"]),
                        "saved": time.strftime("%d %b %H:%M", time.localtime((d / "meta.json").stat().st_mtime))})
        return out

    @app.post("/api/write")
    def write(req: WriteRequest):
        p = _load(req.profile)
        s = req.settings
        page = {"w": s.box_w, "h": s.box_h, "x": 0, "y": 0}
        return jobs.submit("write", lambda job: _generate(job, p, req.text, s, page)).public()

    @app.get("/api/envelopes")
    def envelopes():
        return {env: dict(zip(["w", "h", "x", "y", "bw", "bh"], envelope_box(env))) for env in ENVELOPES}

    @app.post("/api/envelope")
    def envelope(req: EnvelopeRequest):
        p = _load(req.profile)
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
        if not job or job.status != "done" or not (job.dir / "takes.npz").exists():
            raise HTTPException(409, "Nothing to show yet: the writing job hasn't finished.")
        return job

    def _line_index(meta: dict, line: int) -> int:
        if not 0 <= line < len(meta["lines"]):
            raise HTTPException(404, "That line isn't in this piece.")
        return line

    def _new_takes(piece: Job, which: list[int]) -> Job:
        """Write another take of each chosen line, in the background, and pick it. The piece keeps its id."""
        p = _load(_load_meta(piece)["profile"])

        def run(job: Job) -> dict:
            job.message = f"Writing a new take of {len(which)} line{'s' if len(which) > 1 else ''}"
            engine, reader = engine_reader()
            texts = [_load_meta(piece)["lines"][i]["text"] for i in which]
            results = Generator(engine, reader).generate_lines(p, [LineRequest(t) for t in texts],
                                                               random.randrange(2**31))
            with takes_lock:  # re-read: another take may have been picked while this one was written
                takes, meta = _load_takes(piece)
                for i, r in zip(which, results):
                    takes[i].append(r.image)
                    meta["lines"][i]["takes"].append(_take(r))
                    _pick(meta["lines"][i], len(takes[i]) - 1)
                _save_takes(piece, takes, meta)
            return {"piece": piece.id, "rewritten": len(which), "still_flagged": sum(r.flagged for r in results)}

        return jobs.submit("take", run)

    @app.post("/api/jobs/{job_id}/retry")
    def retry(job_id: str):
        """A new take of every line that didn't read back; the good lines are kept."""
        piece = _done(job_id)
        meta = _load_meta(piece)
        bad = [i for i, line in enumerate(meta["lines"]) if line["flagged"]]
        if not bad:
            raise HTTPException(409, "Every line already reads back correctly.")
        return _new_takes(piece, bad).public()

    @app.post("/api/jobs/{job_id}/lines/{line}/new-take")
    def new_take(job_id: str, line: int):
        piece = _done(job_id)
        return _new_takes(piece, [_line_index(_load_meta(piece), line)]).public()

    def _rewrite(piece: Job, i: int, word: int | None = None, text: str | None = None) -> Job:
        """In the background: write one word of line `i` again and splice it into the line's
        picked take (as a new take), or write the line again with new text (its old takes, of the
        old text, go)."""
        p = _load(_load_meta(piece)["profile"])

        def run(job: Job) -> dict:
            engine, reader = engine_reader()
            gen = Generator(engine, reader)
            if text is not None:
                job.message = "Writing the line again"
                (r,) = gen.generate_lines(p, [LineRequest(text)], random.randrange(2**31))
                with takes_lock:
                    takes, meta = _load_takes(piece)
                    entry = meta["lines"][i]
                    entry.update(text=text, takes=[_take(r)])
                    takes[i] = [r.image]
                    _pick(entry, 0)
                    _save_takes(piece, takes, meta)
                return {"piece": piece.id, "flagged": r.flagged}
            takes, meta = _load_takes(piece)
            entry = meta["lines"][i]
            words = entry["text"].split()
            job.message = f"Writing “{words[word]}” again"
            (r,) = gen.generate_lines(p, [LineRequest(words[word])], random.randrange(2**31))
            img = splice_word(takes[i][entry["take"]], word, len(words), r.image)
            (read,) = reader.read([img])
            take = {"recognized": read, "flagged": not matches(entry["text"], read, needs_strict(entry["text"]))}
            with takes_lock:  # re-read: another take may have been picked meanwhile
                takes, meta = _load_takes(piece)
                takes[i].append(img)
                meta["lines"][i]["takes"].append(take)
                _pick(meta["lines"][i], len(takes[i]) - 1)
                _save_takes(piece, takes, meta)
            return {"piece": piece.id, "flagged": take["flagged"]}

        return jobs.submit("take", run)

    @app.post("/api/jobs/{job_id}/lines/{line}/words/{word}/new-take")
    def new_word_take(job_id: str, line: int, word: int):
        """Write one word of a line again, keeping the rest of the line as it is."""
        piece = _done(job_id)
        takes, meta = _load_takes(piece)
        i = _line_index(meta, line)
        words = meta["lines"][i]["text"].split()
        if not 0 <= word < len(words):
            raise HTTPException(404, "That word isn't in this line.")
        try:
            word_spans(takes[i][meta["lines"][i]["take"]], len(words))
        except ValueError:
            raise HTTPException(409, "The words in this line run together too much to pick one out. "
                                     "Write a new take of the whole line instead.")
        return _rewrite(piece, i, word=word).public()

    @app.post("/api/jobs/{job_id}/lines/{line}/text")
    def edit_line(job_id: str, line: int, req: LineTextRequest):
        """Change one line's text and write just that line again."""
        piece = _done(job_id)
        text = " ".join(req.text.split())
        if not text:
            raise HTTPException(422, "Type the line's new text.")
        return _rewrite(piece, _line_index(_load_meta(piece), line), text=text).public()

    @app.post("/api/jobs/{job_id}/lines/{line}/pick")
    def pick_take(job_id: str, line: int, req: PickRequest):
        """Switch a line to one of its takes. Instant: nothing is written again."""
        piece = _done(job_id)
        with takes_lock:
            meta = _load_meta(piece)
            entry = meta["lines"][_line_index(meta, line)]
            if req.take >= len(entry["takes"]):
                raise HTTPException(404, "That take doesn't exist.")
            _pick(entry, req.take)
            _save_meta(piece, meta)
        return _preview(piece, req.settings)

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(404, "That job no longer exists.")
        if job.status not in ("queued", "running"):
            raise HTTPException(409, "That job has already finished.")
        job.cancelled, job.message = True, "Stopping after the piece being written now"
        return job.public()

    @app.post("/api/jobs/{job_id}/export")
    def export(job_id: str, req: ExportRequest):
        job = _done(job_id)
        imgs, meta = _load_lines(job)
        flagged = [l for l in meta["lines"] if l["flagged"]]
        if flagged and not req.allow_flagged:
            raise HTTPException(409, f"{len(flagged)} line(s) didn't read back correctly. "
                                     "Regenerate, or tick 'Export anyway'.")
        page = _page(req.settings, meta["page"])
        s = _fit_page(req.settings, meta["page"])
        blocks = _blocks(imgs, meta, s)
        name = f"handwriting-{job_id}.{req.fmt}"
        out = job.dir / name
        if req.fmt == "pdf":  # one PDF page per page of writing
            if len(blocks) == 1:
                to_pdf([(blocks[0], page.get("x", 0), page.get("y", 0))], out, page["w"], page["h"], s.colour)
            else:
                to_pdf_pages(blocks, out, page["w"], page["h"], s.colour, page["x"], page["y"])
            return FileResponse(out, media_type="application/pdf", filename=name)
        if "envelope" not in page:  # SVG and PNG of a note are the whole paper too, margins kept
            flats = [Block([p + [page["x"], page["y"]] for p in b.polygons], page["w"], page["h"], b.overflow)
                     for b in blocks]
        else:
            flats = blocks  # an envelope's SVG/PNG is just the address, to place on a design
        if req.fmt == "svg":
            files = [(f"handwriting-page-{k}.svg", to_svg(f, s.colour).encode()) for k, f in enumerate(flats, 1)]
            media = "image/svg+xml"
        else:
            files = []
            for k, f in enumerate(flats, 1):
                buf = io.BytesIO()
                to_png(f, s.colour).save(buf, format="PNG", dpi=(300, 300))
                files.append((f"handwriting-page-{k}.png", buf.getvalue()))
            media = "image/png"
        if len(files) == 1:
            return Response(files[0][1], media_type=media, headers={"Content-Disposition": f'attachment; filename="{name}"'})
        zipped = io.BytesIO()  # a page each, numbered, in one download
        with zipfile.ZipFile(zipped, "w", zipfile.ZIP_DEFLATED) as z:
            for fname, data in files:
                z.writestr(fname, data)
        return Response(zipped.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="handwriting-{job_id}-{req.fmt}.zip"'})

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str):
        job = jobs.get(job_id)
        if job and job.dir and job.dir.exists():
            shutil.rmtree(job.dir)
            jobs.jobs.pop(job_id, None)
        return {"deleted": job_id}

    # ---------- mail merge ----------

    def _merge_plan(mode: str, template: str, columns: str, headers: list[str], rows: list[dict]):
        if mode not in ("letter", "DL", "C5", "C6"):
            raise HTTPException(400, "Choose letter, DL, C5 or C6.")
        try:
            mapping = rcp.parse_mapping(columns, headers)
        except ValueError:
            raise HTTPException(400, "The column choices couldn't be read.")
        return (mapping, *rcp.check(mode, template, mapping, rows, headers))

    def _settings(raw: str) -> Settings:
        try:
            return Settings(**json.loads(raw or "{}"))
        except ValueError:
            raise HTTPException(400, "The look settings couldn't be read.")

    @app.post("/api/merge/preview")
    async def merge_preview(mode: str = Form("DL"), template: str = Form(""), columns: str = Form(""),
                            profile: str = Form(""), settings: str = Form("{}"), recipients: UploadFile = File(...)):
        """Check a recipient spreadsheet before any handwriting is generated."""
        headers, rows = rcp.read_csv(await recipients.read())
        mapping, errors, warnings = _merge_plan(mode, template, columns, headers, rows)
        texts = [] if errors else [rcp.piece_text(mode, template, mapping, r, headers) for r in rows]
        max_chars = None
        if profile and texts:
            s = _settings(settings)
            box_w = s.box_w if mode == "letter" else envelope_box(mode)[4]
            try:
                max_chars = chars_per_line(box_w, s.size_pt, _load(profile).metrics)
            except (HTTPException, ValueError):
                pass  # unknown hand: count the template's own lines
        per_piece = rcp.lines_per_piece(texts, max_chars)
        return {"rows": len(rows), "columns": headers, "mapping": mapping, "errors": errors, "warnings": warnings,
                "samples": [{"row": i + 1, "text": t} for i, t in enumerate(texts[:5])],
                "lines_per_piece": per_piece,
                "estimate_s": [round(len(rows) * per_piece * k) for k in rcp.SECONDS_PER_LINE]}

    @app.post("/api/merge")
    async def merge(profile: str = Form(...), mode: str = Form("letter"), template: str = Form(""), columns: str = Form(""),
                    settings: str = Form("{}"), allow_flagged: bool = Form(False), limit: int = Form(0, ge=0),
                    recipients: UploadFile = File(...)):
        p = _load(profile)
        headers, rows = rcp.read_csv(await recipients.read())
        mapping, errors, _ = _merge_plan(mode, template, columns, headers, rows)
        if errors:
            raise HTTPException(400, " ".join(errors))
        s = _settings(settings)
        rows = rows[:limit] if limit else rows
        trial = bool(limit)
        return jobs.submit("merge", lambda job: _merge(job, p, mode, template, mapping, headers, s, allow_flagged, rows, trial)).public()

    def _merge(job: Job, p: StyleProfile, mode: str, template: str, mapping: dict, headers: list[str], s: Settings,
               allow_flagged: bool, rows: list[dict], trial: bool = False) -> dict:
        """Write every row into one PDF in input order. A trial also returns its pieces for showing on screen."""
        job.message = "Loading the handwriting model"
        engine, reader = engine_reader()
        gen = Generator(engine, reader)
        if mode == "letter":
            page_w, page_h, bx, by, box = s.box_w, s.box_h, 0.0, 0.0, s.box()
        else:
            page_w, page_h, bx, by, bw, bh = envelope_box(mode)
            box = TextBox(bw, bh)
        page = {"w": page_w, "h": page_h, "x": bx, "y": by, **({} if mode == "letter" else {"envelope": mode})}
        style = s.style() if mode == "letter" else _fit_page(s, page).style()  # an address is a line to a paragraph
        writer, manifest, done_pages, flagged_rows, previews = PdfWriter(), [], 0, [], []
        started, stopped = time.time(), False
        written: dict[int, list] = {}
        for i, row in enumerate(rows):
            if job.cancelled and i not in written:  # pieces already written in this chunk are kept
                stopped = True
                manifest += [{"row": k + 1, "status": "not-written", "page": ""} for k in range(i, len(rows))]
                break
            job.progress = i / len(rows)
            text = rcp.piece_text(mode, template, mapping, row, headers)
            if not text.strip():
                manifest.append({"row": i + 1, "status": "empty", "page": ""})
                continue
            if i not in written:  # write the next chunk of pieces together so the GPU batches stay full
                chunk = list(range(i, min(i + MERGE_CHUNK, len(rows))))
                job.message = f"Writing pieces {chunk[0] + 1}-{chunk[-1] + 1} of {len(rows)}"
                texts = [rcp.piece_text(mode, template, mapping, rows[k], headers) for k in chunk]
                written = dict(zip(chunk, write_fitted_many(gen, p, texts, box.width_mm, style,
                                                             s.seed * 100003 + i)))
            results = written[i]
            flagged = [r for r in results if r.flagged]
            status = "flagged" if flagged else "ok"
            if flagged:
                flagged_rows.append({"row": i + 1, "lines": [f"{r.text} -> {r.recognized}" for r in flagged]})
            if not flagged or allow_flagged:
                block = layout_block([r.image for r in results], box, style, s.seed + i, [r.para for r in results])
                with tempfile.TemporaryDirectory() as td:
                    one = Path(td) / "p.pdf"
                    to_pdf([(block, bx, by)], one, page_w, page_h, s.colour)
                    writer.add_page(PdfReader(str(one)).pages[0])
                if trial:
                    previews.append({"row": i + 1, "svg": to_svg(block, s.colour), "page": page,
                                     "box": {"w": box.width_mm, "h": box.height_mm}})
                done_pages += 1
                status += "-printed"
            manifest.append({"row": i + 1, "status": status, "page": done_pages if status.endswith("printed") else ""})
        pdf = job.dir / "mailing.pdf"
        with open(pdf, "wb") as f:
            writer.write(f)
        with open(job.dir / "manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["row", "status", "page"])
            w.writeheader()
            w.writerows(manifest)
        written = sum(m["status"] not in ("not-written", "empty") for m in manifest)
        out = {"pages": done_pages, "rows": len(rows), "flagged_rows": flagged_rows, "stopped": stopped,
               "written": written, "seconds_per_piece": round((time.time() - started) / max(1, written), 1)}
        return {**out, "previews": previews} if trial else out

    @app.get("/api/jobs/{job_id}/mailing.pdf")
    def mailing_pdf(job_id: str, inline: bool = False):
        job = jobs.get(job_id)
        if not job or not (job.dir / "mailing.pdf").exists():
            raise HTTPException(404, "No mailing file for that job.")
        return FileResponse(job.dir / "mailing.pdf", media_type="application/pdf", filename=f"mailing-{job_id}.pdf",
                            content_disposition_type="inline" if inline else "attachment")

    @app.get("/api/jobs/{job_id}/manifest.csv")
    def manifest_csv(job_id: str):
        job = jobs.get(job_id)
        if not job or not (job.dir / "manifest.csv").exists():
            raise HTTPException(404, "No manifest for that job.")
        return FileResponse(job.dir / "manifest.csv", media_type="text/csv", filename=f"manifest-{job_id}.csv")

    # ---------- fonts (a style profile, named by the user) ----------

    @app.get("/api/profiles")
    def profiles():
        root = _profiles_root()
        out = []
        for d in sorted(root.glob("*/profile.json")) if root.exists() else []:
            p = StyleProfile.load(d.parent)
            refs = p.usable_references()
            out.append({"slug": p.slug, "name": p.name, "lines": len(p.lines), "usable": len(refs),
                        "scored": any(s.score is not None for s in p.lines),
                        "ready": bool(refs) and bool(p.metrics.get("wpc64")),
                        "sample_line": refs[0].id if refs else None, "spacing": p.spacing()})
        return out

    @app.post("/api/refine")
    def refine_line(image: UploadFile = File(...), settings: str = Form("{}")):
        """Preview a single sample without creating a profile or loading the models."""
        try:
            s = Settings.model_validate_json(settings)
            with Image.open(image.file, formats=["PNG", "JPEG"]) as source:
                if source.width * source.height > 12_000_000:
                    raise ValueError("Crop the scan to one line under 12 megapixels.")
                rgba = ImageOps.exif_transpose(source).convert("RGBA")
                white = Image.new("RGB", rgba.size, "white")
                white.paste(rgba, mask=rgba.getchannel("A"))
                gray = prepare_line(np.asarray(white.convert("L")))
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(422, "Choose a JPG or PNG crop of one handwritten line." if isinstance(exc, OSError)
                                else str(exc)) from exc
        style = s.model_copy(update={"natural": False, "fill": False, "size_pt": 16}).style()
        block = layout_block([gray], TextBox(10000, 1000), style, s.seed)
        if not block.polygons:
            raise HTTPException(422, "No visible strokes. Try a closer crop or a thicker pen.")
        pts = np.concatenate(block.polygons)
        offset = pts.min(0) - .6
        width, height = pts.max(0) - offset + .6
        tight = Block([p - offset for p in block.polygons], float(width), float(height), False)
        return Response(to_svg(tight, s.colour), media_type="image/svg+xml")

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
        path = out / f"sample-sheet-{font_id(name)}.pdf"
        make_form_pdf(path, name, default_prompts(local_words or None))
        return FileResponse(path, media_type="application/pdf", filename=path.name)

    async def _tmp(upload: UploadFile, d: Path) -> Path:
        path = d / Path(upload.filename or "upload").name
        path.write_bytes(await upload.read())
        return path

    def _new_id(slug: str, name: str) -> str:
        slug = slug or font_id(name)
        if not SLUG.match(slug):
            raise HTTPException(400, "Font ids use lowercase letters, digits and hyphens (e.g. janes-hand).")
        return slug

    def _taken(name: str) -> HTTPException:
        return HTTPException(409, f"There's already a font called {name}. Tick 'Replace it' or choose another name.")

    @app.post("/api/profiles/from-form")
    async def from_form(name: str = Form(...), slug: str = Form(""), local_words: str = Form(""),
                        force: bool = Form(False), image: UploadFile = File(...)):
        slug = _new_id(slug, name)
        with tempfile.TemporaryDirectory() as td:
            img = await _tmp(image, Path(td))
            try:
                p = profile_from_form(slug, name, img, default_prompts(local_words or None), None, _profiles_root(), force)
            except FormNotFound:
                raise HTTPException(422, "Couldn't find the sheet's four corner squares. Photograph the whole page, flat and well lit.")
            except FileExistsError:
                raise _taken(name)
            except (ValueError, OSError) as e:
                raise HTTPException(422, str(e))
        return {"slug": p.slug, "lines": len(p.lines)}

    async def _tmp_each(uploads: list[UploadFile], d: Path) -> list[Path]:
        """Each upload in a folder of its own: two phone photos can share a name."""
        paths = []
        for k, upload in enumerate(uploads):
            (d / str(k)).mkdir()
            paths.append(await _tmp(upload, d / str(k)))
        return paths

    @app.post("/api/profiles/from-letter")
    async def from_letter(name: str = Form(...), transcript: str = Form(...), slug: str = Form(""),
                          exclude: str = Form(""), force: bool = Form(False), pdf: list[UploadFile] = File(...)):
        """A font from one or more letters; transcript and exclude number their lines in the
        order the letters are sent, as /api/letter/lines does."""
        slug = _new_id(slug, name)
        texts = [t.strip() for t in transcript.splitlines() if t.strip()]
        try:
            skip = [int(v) for v in exclude.replace(",", " ").split()]
        except ValueError:
            raise HTTPException(400, "Lines to skip must be numbers, e.g. 31 32 33.")
        with tempfile.TemporaryDirectory() as td:
            scans = await _tmp_each(pdf, Path(td))
            try:
                p = profile_from_pdf(slug, name, scans, texts, skip, None, _profiles_root(), force)
            except FileExistsError:
                raise _taken(name)
            except UnidentifiedImageError:
                raise HTTPException(422, UNREADABLE_LETTER)
            except (ValueError, OSError) as e:
                raise HTTPException(422, str(e))
        return {"slug": p.slug, "lines": len(p.lines)}

    @app.post("/api/profiles/{slug}/spacing")
    async def measure_spacing(slug: str, pdf: UploadFile = File(...)):
        """Measure a font's line spacing and paragraph gap from one of the writer's letters."""
        p = _load(slug)
        with tempfile.TemporaryDirectory() as td:
            src = await _tmp(pdf, Path(td))
            try:
                measured = spacing_from_pdf(p, src)
            except Exception as e:  # pypdfium2 raises its own error types for damaged or non-PDF files
                raise HTTPException(422, f"Couldn't read that PDF ({e}).")
        if "line_spacing" not in measured:
            raise HTTPException(422, "That letter has too few lines of handwriting to measure the spacing from.")
        return measured

    @app.post("/api/letter/lines")
    async def letter_lines(pdf: list[UploadFile] = File(...)):
        """Find the handwritten lines in one or more scanned letters (numbered within each letter,
        as the font builder numbers them), then read each one so the user only has to correct
        the reading."""
        crops, files = [], []
        with tempfile.TemporaryDirectory() as td:
            for k, (upload, src) in enumerate(zip(pdf, await _tmp_each(pdf, Path(td)))):
                try:
                    pages = page_images(src)
                except Exception:  # pypdfium2 and Pillow raise their own error types for damaged or unknown files
                    raise HTTPException(422, f"{upload.filename}: {UNREADABLE_LETTER}")
                found = [trim(c.image) for page in pages for c in segment_lines(page)]
                if not found:
                    raise HTTPException(422, f"No lines of handwriting were found in {upload.filename}.")
                crops += found
                files += [k] * len(found)

        def run(job: Job) -> dict:
            job.message = "Loading the handwriting reader"
            read = reader_only()
            guesses: list[str] = []
            for k in range(0, len(crops), 8):
                job.message = f"Reading line {k + 1} of {len(crops)}"
                guesses += read.read(crops[k:k + 8])
                job.progress = len(guesses) / len(crops)
            lines = []
            for i, (crop, guess, k) in enumerate(zip(crops, guesses, files)):
                buf = io.BytesIO()
                Image.fromarray(resize_to_height(crop, 40)).save(buf, format="PNG")
                guess = re.sub(r"\s+(?=[.,;:!?])", "", " ".join(guess.split()))  # the reader writes "Helen ,"
                lines.append({"index": i, "file": k, "guess": guess,
                              "image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()})
            return {"lines": lines}

        return jobs.submit("transcribe", run).public()

    @app.post("/api/profiles/{slug}/score")
    def score(slug: str):
        p = _load(slug)

        def run(job: Job) -> dict:
            job.message = "Trying each sample line as a style reference"
            engine, reader = engine_reader()
            score_references(p, engine, reader, progress=lambda f: setattr(job, "progress", f))
            return {"usable": len(p.usable_references()), "lines": len(p.lines)}

        return jobs.submit("score", run).public()

    # ---------- page ----------

    @app.middleware("http")
    async def always_fresh(request, call_next):
        """The page and its scripts are checked on every load, so an updated Studio never runs
        an old app.js against a new page (a local server answers "not modified" instantly)."""
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    return app
