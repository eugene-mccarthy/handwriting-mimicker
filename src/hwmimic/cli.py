"""hwmimic command line."""
import json
import re
from pathlib import Path

import typer

from hwmimic.build import profile_from_form, profile_from_pdf
from hwmimic.config import data_dir
from hwmimic.engine.generator import Generator, LineRequest, LineResult, score_references
from hwmimic.export import to_pdf, to_png, to_svg
from hwmimic.form.layout import default_prompts
from hwmimic.form.pdf import make_form_pdf
from hwmimic.intake.form_photo import FormNotFound
from hwmimic.layout import Block, Style, TextBox, chars_per_line, layout_block, wrap_text
from hwmimic.profile import Consent, ConsentMissing, StyleProfile

app = typer.Typer(no_args_is_help=True, add_completion=False)


class FlaggedLines(RuntimeError):
    def __init__(self, lines: list[LineResult]):
        super().__init__(f"{len(lines)} line(s) flagged")
        self.lines = lines


def make_engine():
    from hwmimic.engine.emuru import EmuruEngine
    return EmuruEngine()


def make_reader():
    from hwmimic.engine.readback import TrOCRReader
    return TrOCRReader()


def _profiles_root() -> Path:
    return data_dir() / "profiles"


def _load_profile(slug: str) -> StyleProfile:
    try:
        return StyleProfile.load(_profiles_root() / slug)
    except FileNotFoundError:
        typer.echo(f"error: no profile '{slug}' under {_profiles_root()}", err=True)
        raise typer.Exit(1)


def _evidence_option():
    return typer.Option(..., "--consent-evidence", exists=True, dir_okay=False,
                        help="file (signed form scan, email...) proving consent; copied into the profile")


def _force_option():
    return typer.Option(False, "--force", help="replace an existing profile with the same slug")


def _fail(msg: str, code: int = 1):
    typer.echo(f"error: {msg}", err=True)
    raise typer.Exit(code)


def write_text(profile: StyleProfile, text: str, box: TextBox, style: Style, seed: int, engine, reader,
               allow_flagged: bool = False) -> tuple[Block, list[LineResult]]:
    profile.require_consent()
    lines = wrap_text(text, chars_per_line(box.width_mm, style.size_pt, profile.metrics))
    results = Generator(engine, reader).generate_lines(profile, [LineRequest(t) for t in lines if t], seed)
    flagged = [r for r in results if r.flagged]
    if flagged and not allow_flagged:
        raise FlaggedLines(flagged)
    return layout_block([r.image for r in results], box, style, seed), results


@app.command()
def form(name: str = typer.Option(...), out: Path = typer.Option(...), local_words: str = typer.Option(None)):
    """Create a personalised sample-form PDF to print and fill in."""
    make_form_pdf(out, name, default_prompts(local_words))
    typer.echo(f"wrote {out}")


@app.command("profile-from-pdf")
def profile_from_pdf_cmd(slug: str, pdf: Path = typer.Option(...), transcripts: Path = typer.Option(...),
                         name: str = typer.Option(...), consent_by: str = typer.Option(...),
                         consent_date: str = typer.Option(...), consent_evidence: Path = _evidence_option(),
                         exclude: str = typer.Option(""), force: bool = _force_option()):
    """Build a style profile from a scanned letter plus a JSON list of its line texts."""
    texts = json.loads(transcripts.read_text(encoding="utf-8"))
    try:
        skip = [int(v) for v in exclude.split(",") if v.strip()]
    except ValueError:
        raise typer.BadParameter("--exclude must be comma-separated line numbers, e.g. 31,32")
    try:
        p = profile_from_pdf(slug, name, pdf, texts, skip, Consent(consent_by, consent_date, ""), _profiles_root(),
                             overwrite=force, evidence_src=consent_evidence)
    except (ValueError, OSError) as e:
        _fail(str(e))
    typer.echo(f"profile '{p.slug}': {len(p.lines)} lines")


@app.command("profile-from-form")
def profile_from_form_cmd(slug: str, image: Path = typer.Option(...), name: str = typer.Option(...),
                          consent_by: str = typer.Option(...), consent_date: str = typer.Option(...),
                          consent_evidence: Path = _evidence_option(), local_words: str = typer.Option(None),
                          force: bool = _force_option()):
    """Build a style profile from a photo or scan of the filled-in sample form."""
    try:
        p = profile_from_form(slug, name, image, default_prompts(local_words), Consent(consent_by, consent_date, ""),
                              _profiles_root(), overwrite=force, evidence_src=consent_evidence)
    except (FormNotFound, OSError, ValueError) as e:  # OSError covers PIL.UnidentifiedImageError
        _fail(str(e))
    typer.echo(f"profile '{p.slug}': {len(p.lines)} lines")


@app.command()
def score(slug: str):
    """Score each reference line by how legibly Emuru writes from it."""
    p = _load_profile(slug)
    try:
        p.require_consent()
    except ConsentMissing as e:
        _fail(str(e), 3)
    score_references(p, make_engine(), make_reader())
    typer.echo(f"usable references: {len(p.usable_references())}/{len(p.lines)}")


@app.command()
def write(profile: str = typer.Option(...), text: str = typer.Option(...), out: Path = typer.Option(...),
          box: str = typer.Option("120x40"), size: float = typer.Option(14.0), spacing: float = typer.Option(1.6),
          pen: float = typer.Option(0.5), colour: str = typer.Option("#1a1a1a"), align: str = typer.Option("left"),
          seed: int = typer.Option(0), plain: bool = typer.Option(False, help="no natural tilt/drift"),
          allow_flagged: bool = typer.Option(False)):
    """Write TEXT in the profile's handwriting to an SVG, PDF or PNG."""
    try:
        w, h = (float(v) for v in box.lower().split("x"))
        if w <= 0 or h <= 0:
            raise ValueError
    except ValueError:
        raise typer.BadParameter("--box must look like 120x40 (width x height in mm, both above zero)")
    align = {"center": "centre"}.get(align.lower(), align.lower())
    if align not in ("left", "centre", "right"):
        raise typer.BadParameter("--align must be left, centre or right")
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", colour):
        raise typer.BadParameter("--colour must look like #1a1a1a")
    suffix = out.suffix.lower()
    if suffix not in (".svg", ".png", ".pdf"):
        raise typer.BadParameter("--out must end in .svg, .png or .pdf")
    tb, st = TextBox(w, h, align=align), Style(size, spacing, pen, colour, natural=not plain)
    p = _load_profile(profile)
    try:
        p.require_consent()
    except ConsentMissing as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(3)
    try:
        block, results = write_text(p, text, tb, st, seed, make_engine(), make_reader(), allow_flagged)
    except ConsentMissing as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(3)
    except FlaggedLines as e:
        for r in e.lines:
            typer.echo(f"flagged: '{r.text}' read back as '{r.recognized}'", err=True)
        raise typer.Exit(2)
    except ValueError as e:  # no usable reference lines / no usable metrics
        _fail(str(e))
    flagged = [r for r in results if r.flagged]
    for r in flagged:
        typer.echo(f"flagged: '{r.text}' read back as '{r.recognized}'", err=True)
    if block.overflow:
        typer.echo("warning: text overflows the box; reduce --size or enlarge --box", err=True)
    if suffix == ".svg":
        out.write_text(to_svg(block, colour), encoding="utf-8")
    elif suffix == ".png":
        to_png(block, colour).save(out)
    else:
        to_pdf([(block, 0.0, 0.0)], out, w, h, colour)
    typer.echo(f"wrote {out} ({len(results)} lines, {len(flagged)} flagged)")


@app.command()
def studio(port: int = typer.Option(8770), no_browser: bool = typer.Option(False, help="don't open a browser tab")):
    """Start the Handwriting Studio on this computer (http://127.0.0.1:PORT)."""
    import threading
    import webbrowser

    import uvicorn

    from hwmimic.web.app import create_app

    url = f"http://127.0.0.1:{port}"
    if not no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    typer.echo(f"Handwriting Studio running at {url} (Ctrl+C to stop)")
    uvicorn.run(create_app(), host="127.0.0.1", port=port, log_level="warning")
