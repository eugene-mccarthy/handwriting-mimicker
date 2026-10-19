"""Measure how a writer spaces their lines and paragraphs, from the lines of a scanned letter.

Both come out in the layout's own units, so they can go straight onto the sliders: line
spacing as a multiple of the point size (baseline to baseline), and the gap between
paragraphs in lines. A line's letter body is the central mass of its ink, as the layout
scales it, so the measured spacing holds whatever size the font is written at.
"""
import numpy as np

from hwmimic.imaging import ink_band, ink_mask
from hwmimic.intake.segment import LineCrop
from hwmimic.layout import BODY_PER_EM

PARA_STEP = 1.45  # a step this many times the usual one is a paragraph break
PARA_MAX = 4.0  # a gap of more lines than this is the letter's layout (address, signature), not a paragraph
INDENT_BODIES = 2.5  # a line starting this many letter bodies right of the margin is indented
MIN_STEPS = 3  # fewer line-to-line steps than this say nothing reliable
SPACING_RANGE = (1.0, 3.0)
GAP_RANGE = (0.0, 3.0)


def _line_geometry(crop: LineCrop) -> tuple[float, float, float] | None:
    """(baseline, letter body, left edge of the ink) in page pixels, or None for an empty crop."""
    if not ink_mask(crop.image).any():
        return None
    top, bottom = ink_band(crop.image)
    cols = np.nonzero(ink_mask(crop.image).any(axis=0))[0]
    return crop.box[1] + bottom, float(bottom - top), float(crop.box[0] + cols[0])


def _usual(steps: np.ndarray) -> float:
    """The usual step between lines, leaving out paragraph breaks."""
    mid = float(np.median(steps))
    return float(np.median(steps[steps < mid * PARA_STEP]))


def measure_spacing(pages: list[list[LineCrop]], skip: set[int] = frozenset()) -> dict:
    """Line spacing and paragraph gap from a letter's lines, page by page (numbered across the
    pages as the font builder numbers them; `skip` lists ones that aren't the writer's lines).
    Either key is missing when the letter doesn't show it: too few lines for the spacing, and
    neither gaps nor indents for paragraphs. A writer's spacing can drift from page to page
    (squeezing the end of a letter in), so a paragraph gap is measured against its own page."""
    per_page, starts = [], []  # per page: each step from baseline to baseline, in letter bodies
    n = 0
    for page in pages:
        steps, prev = [], None
        for crop in page:
            geo = None if n in skip else _line_geometry(crop)
            n += 1
            if geo is None:
                prev = None
                continue
            if prev is not None:
                body = (prev[1] + geo[1]) / 2
                if body > 0 and geo[0] > prev[0]:
                    steps.append((geo[0] - prev[0]) / body)
            starts.append((geo[2], geo[1]))
            prev = geo
        per_page.append(np.array(steps))
    every = np.concatenate(per_page) if per_page else np.array([])
    if len(every) < MIN_STEPS:
        return {}
    usual = _usual(every)
    out: dict = {"line_spacing": round(float(np.clip(usual * BODY_PER_EM, *SPACING_RANGE)), 1)}
    gaps = []
    for steps in per_page:
        if not len(steps):
            continue
        local = _usual(steps) if len(steps) >= MIN_STEPS else usual
        extra = steps / local - 1
        gaps += list(extra[(steps >= local * PARA_STEP) & (extra <= PARA_MAX)])
    if gaps:
        out["para_gap"] = round(float(np.clip(np.median(gaps), *GAP_RANGE)), 1)
    elif starts:
        margin = float(np.median([x for x, _ in starts]))
        if any(x - margin > INDENT_BODIES * body for x, body in starts):
            out["para_gap"] = 0.0  # paragraphs marked by indenting, with no extra space
    return out
