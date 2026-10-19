"""Build style profiles from source material."""
from pathlib import Path

import numpy as np
from PIL import Image

from hwmimic.imaging import drop_stray_marks, hand_reach, trim
from hwmimic.intake.form_photo import extract_rows, rectify_form, remove_guides
from hwmimic.intake.pdf import page_images
from hwmimic.intake.segment import segment_lines
from hwmimic.intake.spacing import measure_spacing
from hwmimic.profile import Consent, StyleProfile

MIN_FORM_ROWS = 6


def _set_consent(profile: StyleProfile, consent: Consent | None, evidence_src: Path | None) -> None:
    if consent is not None and evidence_src is not None:
        profile.attach_consent(consent.given_by, consent.date, evidence_src)
    else:
        profile.consent = consent


def _letter_pages(scans: Path | list[Path]) -> list:
    """The lines of each page of one or more scanned letters, letter by letter in the order given."""
    scans = [scans] if isinstance(scans, Path) else scans
    return [segment_lines(page) for scan in scans for page in page_images(scan)]


def letter_lines(scans: Path | list[Path]) -> list:
    """Every line of handwriting in one or more scanned letters, letter by letter in the order
    given, each top to bottom. `exclude` and transcripts number lines in this order."""
    return [c for page in _letter_pages(scans) for c in page]


def profile_from_pdf(slug: str, name: str, pdf: Path | list[Path], texts: list[str], exclude: list[int],
                     consent: Consent | None, root_dir: Path, overwrite: bool = False,
                     evidence_src: Path | None = None) -> StyleProfile:
    """A profile from one or more scanned letters (PDFs or images): more letters, more of the
    hand's lines for the engine to imitate."""
    pages = _letter_pages(pdf)
    crops = [c for i, c in enumerate(c for page in pages for c in page) if i not in set(exclude)]
    if len(crops) != len(texts):
        raise ValueError(f"{len(crops)} lines found but {len(texts)} transcripts given")
    profile = StyleProfile.create(slug, name, root_dir, overwrite)
    cut = [trim(c.image) for c in crops]
    reach = hand_reach(cut)
    for image, text in zip(cut, texts):
        profile.add_line(text, _cleaned(image, reach), original=image)
    _set_consent(profile, consent, evidence_src)
    profile.compute_metrics()
    profile.set_spacing(measure_spacing(pages, set(exclude)))
    profile.save()
    return profile


def _cleaned(image: np.ndarray, reach: tuple[float, float]) -> np.ndarray:
    clean = drop_stray_marks(image, reach)
    return image if clean is image else trim(clean)


def clean_samples(profile: StyleProfile) -> int:
    """Wipe other lines' writing from a font's samples and measure the font again. Each sample
    is cleaned as first cut, so cleaning again changes nothing. Returns how many changed."""
    first = [profile.original_image(s) for s in profile.lines]
    reach = hand_reach([img for img, s in zip(first, profile.lines) if not s.excluded])
    changed = 0
    for sample, image in zip(profile.lines, first):
        clean = _cleaned(image, reach)
        if not np.array_equal(clean, profile.load_image(sample)):
            profile.replace_image(sample, clean)
            changed += 1
    profile.compute_metrics()
    profile.save()
    return changed


def spacing_from_pdf(profile: StyleProfile, pdf: Path, exclude: list[int] = ()) -> dict:
    """Measure the writer's line spacing and paragraph gap again, from one of their letters."""
    measured = measure_spacing(_letter_pages(pdf), set(exclude))
    profile.set_spacing(measured)
    profile.save()
    return measured


def profile_from_form(slug: str, name: str, image_path: Path, prompts: list[str], consent: Consent | None,
                      root_dir: Path, overwrite: bool = False, evidence_src: Path | None = None) -> StyleProfile:
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    rows = extract_rows(remove_guides(rectify_form(rgb)))
    written = [(t, img) for t, img in zip(prompts, rows) if img is not None]
    if len(written) < MIN_FORM_ROWS:
        raise ValueError(f"only {len(written)} written rows found (need at least {MIN_FORM_ROWS}); "
                         "check the photo shows the whole form and the rows are filled in")
    profile = StyleProfile.create(slug, name, root_dir, overwrite)
    for text, img in written:
        profile.add_line(text, img)
    _set_consent(profile, consent, evidence_src)
    profile.compute_metrics()
    profile.save()
    return profile
