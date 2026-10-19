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


_CONFUSABLE = str.maketrans({
    "O": "0", "I": "1", "L": "1", "|": "1", "S": "5", "Z": "2", "B": "8", "G": "6",
})


_PUNCT = ".,;:!?"
_EDGE = ".,;:!?'\""


def _tidy(s: str) -> str:
    """Remove whitespace immediately before punctuation (recognisers often emit 'word .')."""
    return re.sub(rf"\s+(?=[{re.escape(_PUNCT)}])", "", s)


def _strip_edges(target: str, read: str) -> str:
    """Drop leading/trailing punctuation from the read text where the target has none at that end."""
    t, r = target.strip(), read.strip()
    if t and t[0] not in _EDGE:
        r = r.lstrip(_EDGE + " ")
    if t and t[-1] not in _EDGE:
        r = r.rstrip(_EDGE + " ")
    return r


def _strict_key(s: str) -> str:
    """Whitespace removed, upper-cased, visually confusable characters mapped to one class."""
    return re.sub(r"\s+", "", s).upper().translate(_CONFUSABLE)


# (written, read) word pairs where TrOCR's language model overrides a clearly written word.
_MISREADS = {("ms", "mr")}


def _words(s: str) -> list[str]:
    """Lower-cased words, punctuation dropped; apostrophes join ("don ' t" -> "dont")."""
    s = re.sub(r"\s*['’]\s*", "", s.lower())
    return re.sub(r"[^\w\s]", " ", s).split()


def same_words(target: str, read: str) -> bool:
    t, r = _words(target), _words(read)
    return len(t) == len(r) and all(a == b or (a, b) in _MISREADS for a, b in zip(t, r))


def matches(target: str, read: str, strict: bool, tolerance: float = 0.10) -> bool:
    """Lenient lines must be within `tolerance` CER *and* read as the same words: a broken
    letter usually reads as a neighbouring real word ("o: the roads" -> "on the roads"),
    one character off but a wrong word on paper."""
    target, read = _tidy(target), _tidy(read)
    if strict:
        return _strict_key(target) == _strict_key(_strip_edges(target, read))
    norm = lambda s: " ".join(s.split()).lower()  # noqa: E731
    return cer(norm(target), norm(read)) <= tolerance and same_words(target, read)


def _frame(gray: np.ndarray) -> np.ndarray:
    """Crop to ink, then add a white margin so TrOCR does not squash wide blank lines."""
    t = trim(gray, pad=4)
    m = max(1, round(0.1 * t.shape[0]))
    return np.pad(t, m, mode="constant", constant_values=255)


class TrOCRReader:
    def __init__(self, model_id: str = "microsoft/trocr-base-handwritten", device: str | None = None,
                 batch_size: int = 32, num_beams: int = 1, fp16: bool = True):
        configure_hf()
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = TrOCRProcessor.from_pretrained(model_id)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_id).to(self.device).eval()
        self.batch_size, self.num_beams = batch_size, num_beams
        self.half = bool(fp16 and self.device.startswith("cuda"))
        if self.half:
            self.model = self.model.half()

    @torch.inference_mode()
    def read(self, images: list[np.ndarray], batch_size: int | None = None) -> list[str]:
        batch_size = batch_size or self.batch_size
        out = []
        for i in range(0, len(images), batch_size):
            pil = [Image.fromarray(_frame(g)).convert("RGB") for g in images[i:i + batch_size]]
            pv = self.processor(images=pil, return_tensors="pt").pixel_values.to(self.device)
            if self.half:
                pv = pv.half()
            ids = self.model.generate(pv, max_new_tokens=64, num_beams=self.num_beams)
            out.extend(self.processor.batch_decode(ids, skip_special_tokens=True))
        return out
