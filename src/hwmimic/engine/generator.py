"""Turn line requests into checked handwriting line images."""
import random
from dataclasses import dataclass
from typing import Callable

import numpy as np

from hwmimic.engine.readback import cer, matches, needs_strict
from hwmimic.imaging import drop_leading_speck
from hwmimic.layout import engine_chars, join_segments, split_for_engine
from hwmimic.profile import StyleProfile


@dataclass
class LineRequest:
    text: str
    strict: bool | None = None


@dataclass
class LineResult:
    text: str
    image: np.ndarray
    reference_id: str
    seed: int
    attempts: int
    recognized: str
    ok: bool
    flagged: bool


class Generator:
    def __init__(self, engine, reader, max_attempts: int = 3, tolerance: float = 0.10,
                 min_reference_score: float = 0.5, batch_size: int = 32):
        self.engine, self.reader = engine, reader
        self.max_attempts, self.tolerance = max_attempts, tolerance
        self.min_reference_score, self.batch_size = min_reference_score, batch_size

    def generate_lines(self, profile: StyleProfile, requests: list[LineRequest], seed: int) -> list[LineResult]:
        """Write and check each line. A line longer than the engine can write in one go is
        written in pieces, each checked on its own, then joined into one line image."""
        cap = engine_chars(profile.metrics)
        pieces, owner = [], []
        for k, req in enumerate(requests):
            for part in split_for_engine(req.text, cap):
                pieces.append(LineRequest(part, req.strict))
                owner.append(k)
        if len(pieces) == len(requests):
            return self._generate(profile, requests, seed)
        written = self._generate(profile, pieces, seed)
        gap = max(6, round(0.75 * profile.metrics["wpc64"]))  # about a word's space in this hand
        out = []
        for k, req in enumerate(requests):
            mine = [r for r, o in zip(written, owner) if o == k]
            if len(mine) == 1:
                out.append(mine[0])
                continue
            out.append(LineResult(req.text, join_segments([r.image for r in mine], gap), mine[0].reference_id,
                                  mine[0].seed, max(r.attempts for r in mine), " ".join(r.recognized for r in mine),
                                  all(r.ok for r in mine), any(r.flagged for r in mine)))
        return out

    def _generate(self, profile: StyleProfile, requests: list[LineRequest], seed: int) -> list[LineResult]:
        refs = profile.usable_references(self.min_reference_score)
        if not refs:
            raise ValueError(f"profile '{profile.slug}' has no usable reference lines")
        rng = random.Random(seed)
        tried: list[set[str]] = [set() for _ in requests]
        results: list[LineResult | None] = [None] * len(requests)
        pending = list(range(len(requests)))
        for attempt in range(1, self.max_attempts + 1):
            if not pending:
                break
            rng.shuffle(pending)
            # A batch runs until its longest line finishes, so group lines of similar length.
            pending.sort(key=lambda i: len(requests[i].text))
            produced: dict[int, tuple[np.ndarray, str, int]] = {}
            for g in range(0, len(pending), self.batch_size):
                idxs = pending[g:g + self.batch_size]
                used = set().union(*(tried[i] for i in idxs))
                ref = rng.choice([r for r in refs if r.id not in used] or refs)
                s = rng.randrange(2**31)
                images = self.engine.generate(profile.load_image(ref), ref.text, [requests[i].text for i in idxs], s)
                if len(images) != len(idxs):
                    raise RuntimeError(f"engine returned {len(images)} images for {len(idxs)} texts")
                for i, img in zip(idxs, images):
                    if requests[i].text[:1].isalnum():  # a mark before the first letter isn't wanted
                        img = drop_leading_speck(img)
                    tried[i].add(ref.id)
                    produced[i] = (img, ref.id, s)
            order = sorted(produced)
            reads = self.reader.read([produced[i][0] for i in order])
            still = []
            for i, read in zip(order, reads):
                req = requests[i]
                strict = req.strict if req.strict is not None else needs_strict(req.text)
                ok = matches(req.text, read, strict, self.tolerance)
                img, ref_id, s = produced[i]
                results[i] = LineResult(req.text, img, ref_id, s, attempt, read, ok, flagged=False)
                if not ok:
                    still.append(i)
            pending = still
        for i in pending:
            results[i].flagged = True
        return results  # type: ignore[return-value]


def score_references(profile: StyleProfile, engine, reader, phrase: str = "Thank you for your support.",
                     progress: Callable[[float], None] | None = None) -> None:
    for k, sample in enumerate(profile.lines, 1):
        if not sample.excluded:
            (img,) = engine.generate(profile.load_image(sample), sample.text, [phrase], 0)
            (read,) = reader.read([img])
            sample.score = max(0.0, 1.0 - cer(phrase.lower(), " ".join(read.split()).lower()))
        if progress:
            progress(k / len(profile.lines))
    profile.save()
