"""Build style profiles from source material."""
from pathlib import Path

from hwmimic.imaging import trim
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
