"""Build style profiles from source material."""
from pathlib import Path

import numpy as np
from PIL import Image

from hwmimic.imaging import trim
from hwmimic.intake.form_photo import extract_rows, rectify_form, remove_guides
from hwmimic.intake.pdf import pdf_page_images
from hwmimic.intake.segment import segment_lines
from hwmimic.profile import Consent, StyleProfile


def profile_from_pdf(slug: str, name: str, pdf: Path, texts: list[str], exclude: list[int],
                     consent: Consent | None, root_dir: Path) -> StyleProfile:
    crops = [c for page in pdf_page_images(pdf) for c in segment_lines(page)]
    crops = [c for i, c in enumerate(crops) if i not in set(exclude)]
    if len(crops) != len(texts):
        raise ValueError(f"{len(crops)} lines found but {len(texts)} transcripts given")
    profile = StyleProfile.create(slug, name, root_dir)
    for crop, text in zip(crops, texts):
        profile.add_line(text, trim(crop.image))
    profile.consent = consent
    profile.compute_metrics()
    profile.save()
    return profile


def profile_from_form(slug: str, name: str, image_path: Path, prompts: list[str], consent: Consent | None,
                      root_dir: Path) -> StyleProfile:
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    rows = extract_rows(remove_guides(rectify_form(rgb)))
    profile = StyleProfile.create(slug, name, root_dir)
    for text, img in zip(prompts, rows):
        if img is not None:
            profile.add_line(text, img)
    profile.consent = consent
    profile.compute_metrics()
    profile.save()
    return profile
