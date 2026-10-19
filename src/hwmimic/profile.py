"""A handwriting style profile (a "font" in the Studio): line images + text, metrics, optional consent record."""
import json
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from hwmimic.imaging import ink_band, ink_mask, resize_to_height


@dataclass
class Consent:
    given_by: str
    date: str
    evidence: str


@dataclass
class LineSample:
    id: str
    text: str
    image: str
    score: float | None = None
    excluded: bool = False


@dataclass
class StyleProfile:
    slug: str
    name: str
    root: Path
    lines: list[LineSample] = field(default_factory=list)
    consent: Consent | None = None
    metrics: dict = field(default_factory=dict)

    @classmethod
    def create(cls, slug: str, name: str, root_dir: Path, overwrite: bool = False) -> "StyleProfile":
        root = Path(root_dir) / slug
        if (root / "profile.json").exists() and not overwrite:
            raise FileExistsError(f"profile '{slug}' already exists (use --force to replace it)")
        (root / "lines").mkdir(parents=True, exist_ok=True)
        return cls(slug, name, root)

    def attach_consent(self, given_by: str, date: str, evidence_src: Path) -> Consent:
        """Copy the consent evidence file into the profile and record its relative path."""
        src = Path(evidence_src)
        if not src.is_file():
            raise FileNotFoundError(f"consent evidence not found: {src}")
        dest = self.root / "consent"
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest / src.name)
        self.consent = Consent(given_by, date, f"consent/{src.name}")
        return self.consent

    def add_line(self, text: str, image: np.ndarray) -> LineSample:
        sid = f"l{len(self.lines):03d}"
        rel = f"lines/{sid}.png"
        Image.fromarray(image).save(self.root / rel)
        sample = LineSample(sid, text, rel)
        self.lines.append(sample)
        return sample

    def load_image(self, sample: LineSample) -> np.ndarray:
        return np.asarray(Image.open(self.root / sample.image).convert("L"))

    def usable_references(self, min_score: float = 0.5) -> list[LineSample]:
        return [s for s in self.lines if not s.excluded and (s.score is None or s.score >= min_score)]

    def compute_metrics(self) -> None:
        wpc, body = [], []
        for s in self.lines:
            if s.excluded or not s.text.strip():
                continue
            g = resize_to_height(self.load_image(s), 64)
            xs = np.nonzero(ink_mask(g).any(axis=0))[0]
            if len(xs):
                wpc.append((xs[-1] - xs[0] + 1) / len(s.text))
            top, bottom = ink_band(g)
            body.append(bottom - top)
        self.metrics = {**self.metrics, "wpc64": float(np.median(wpc)) if wpc else 0.0,
                        "body64": float(np.median(body)) if body else 0.0}

    def spacing(self) -> dict:
        """The writer's own line spacing and paragraph gap, where a letter showed them."""
        return {k: self.metrics[k] for k in ("line_spacing", "para_gap") if k in self.metrics}

    def set_spacing(self, measured: dict) -> None:
        for k in ("line_spacing", "para_gap"):
            self.metrics.pop(k, None)
        self.metrics.update(measured)

    def save(self) -> None:
        d = {"slug": self.slug, "name": self.name, "lines": [asdict(s) for s in self.lines],
             "consent": asdict(self.consent) if self.consent else None, "metrics": self.metrics}
        (self.root / "profile.json").write_text(json.dumps(d, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, root: Path) -> "StyleProfile":
        d = json.loads((Path(root) / "profile.json").read_text(encoding="utf-8"))
        return cls(d["slug"], d["name"], Path(root), [LineSample(**s) for s in d["lines"]],
                   Consent(**d["consent"]) if d["consent"] else None, d.get("metrics", {}))
