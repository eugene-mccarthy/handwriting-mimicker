"""Read generated lines back with a handwriting recogniser and compare to the target."""
import re

import numpy as np
import torch
from PIL import Image

from hwmimic.config import configure_hf
from hwmimic.imaging import trim


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(target: str, read: str) -> float:
    if not target:
        return 0.0 if not read else 1.0
    return _lev(target, read) / len(target)


def needs_strict(text: str) -> bool:
    return any(c.isdigit() for c in text)


def matches(target: str, read: str, strict: bool, tolerance: float = 0.05) -> bool:
    if strict:
        squash = lambda s: re.sub(r"\s+", "", s).upper()  # noqa: E731
        return squash(target) == squash(read)
    norm = lambda s: " ".join(s.split()).lower()  # noqa: E731
    return cer(norm(target), norm(read)) <= tolerance


def _frame(gray: np.ndarray) -> np.ndarray:
    """Crop to ink, then add a white margin so TrOCR does not squash wide blank lines."""
    t = trim(gray, pad=4)
    m = max(1, round(0.1 * t.shape[0]))
    return np.pad(t, m, mode="constant", constant_values=255)


class TrOCRReader:
    def __init__(self, model_id: str = "microsoft/trocr-base-handwritten", device: str | None = None):
        configure_hf()
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = TrOCRProcessor.from_pretrained(model_id)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id).to(self.device).eval()

    @torch.inference_mode()
    def read(self, images: list[np.ndarray], batch_size: int = 16) -> list[str]:
        out = []
        for i in range(0, len(images), batch_size):
            pil = [Image.fromarray(_frame(g)).convert("RGB") for g in images[i:i + batch_size]]
            pv = self.processor(images=pil, return_tensors="pt").pixel_values.to(self.device)
            ids = self.model.generate(pv, max_new_tokens=64, num_beams=3)
            out.extend(self.processor.batch_decode(ids, skip_special_tokens=True))
        return out
