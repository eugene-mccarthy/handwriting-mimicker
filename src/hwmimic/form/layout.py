"""Geometry and content of the one-page sample form (all units mm, origin top-left)."""
PAGE_W, PAGE_H = 210.0, 297.0
MARKER_MM = 12.0
MARKER_INSET = 8.0
MARKER_IDS = (0, 1, 2, 3)  # top-left, top-right, bottom-right, bottom-left
ROW_COUNT = 12
FIRST_ROW_TOP = 40.0
ROW_PITCH = 18.0
BAND_LEFT, BAND_RIGHT = 20.0, 190.0
PROMPT_H = 5.0
BAND_H = 11.0
GUIDE_RGB = (173, 205, 255)

PROMPTS = [
    "Dear Neighbour, thank you for your support.",
    "The quick brown fox jumps over the lazy dog.",
    "Pack my box with five dozen liquor jugs!",
    "Mrs Jane Quigley, 14 Victoria Road",
    "WESTCLIFF-ON-SEA  SS0 7XZ",
    "Flat 3B, 92 Kings Avenue, LONDON E17 4JH",
    "Vote on Thursday 6 May for a greener future.",
    "Zoe and Max visited Yorkshire, Wales & Ireland.",
    "Best wishes, and thanks again for your time.",
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ 0123456789",
    "Leigh-on-Sea, Southend, Chalkwell, Belfairs",
    "With warm regards, your local candidate.",
]


def default_prompts(local_words: str | None = None) -> list[str]:
    prompts = list(PROMPTS)
    if local_words:
        prompts[10] = local_words
    return prompts


def marker_origin(i: int) -> tuple[float, float]:
    right, bottom = PAGE_W - MARKER_INSET - MARKER_MM, PAGE_H - MARKER_INSET - MARKER_MM
    return [(MARKER_INSET, MARKER_INSET), (right, MARKER_INSET), (right, bottom), (MARKER_INSET, bottom)][i]


def prompt_y(row: int) -> float:
    return FIRST_ROW_TOP + row * ROW_PITCH


def band_rect(row: int) -> tuple[float, float, float, float]:
    top = prompt_y(row) + PROMPT_H + 0.5
    return BAND_LEFT, top, BAND_RIGHT, top + BAND_H
