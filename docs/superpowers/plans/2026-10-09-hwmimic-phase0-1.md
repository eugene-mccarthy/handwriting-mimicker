# hwmimic Phases 0–1 (GPU gate + engine + CLI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Windows-local Python package that builds a candidate's style profile from a scanned letter or a filled-in sample form, generates new text in that hand with Emuru on the GPU (KV-cached, batched, read-back checked), and exports SVG / PDF / PNG from the command line — plus a GPU gate benchmark that decides go/no-go.

**Architecture:** `hwmimic` is a src-layout package. Intake turns page images into line crops; a `StyleProfile` on disk holds the candidate's lines and consent; `EmuruEngine` generates line images; `TrOCRReader` reads them back; `Generator` rotates reference lines, batches, retries and flags; `render.vector` traces line images to filled outlines; `layout` places lines in a text box; `export` writes SVG/PDF/PNG; `cli` (Typer) ties it together.

**Tech Stack:** Python 3.11 (uv), PyTorch 2.7.1 CUDA 12.6, transformers 4.54.0, diffusers 0.34.0, Emuru (HF `blowing-up-groundhogs/emuru`, trust_remote_code), TrOCR (`microsoft/trocr-base-handwritten`), OpenCV (incl. aruco), scikit-image, reportlab, pypdf, pypdfium2, Typer, pytest.

**Spec:** `docs/superpowers/specs/2026-10-09-handwriting-mimicker-design.md`

## Global Constraints

- Windows 10, native (no WSL). GPU: RTX 2060 6 GB. All model weights, venvs and caches live on D: under the project (C: has ~28 GB free).
- Python `>=3.11,<3.12`; torch `2.7.1` from the `cu126` index; transformers `4.54.0`; diffusers `0.34.0`; huggingface-hub `0.34.4`.
- Model cache: `HF_HOME=<project>/.models/hf` (set by `hwmimic.config.configure_hf()` before any HF import).
- Internet is slow and flaky: every download command must be resumable/retried; reuse the spike's already-downloaded Emuru weights.
- Gate targets (spec §10): ≥ 2 lines/s batched AND < 5 % of lines still wrong after 3 attempts.
- Read-back: postcodes / house numbers / any line with digits must match exactly (case- and space-insensitive); other text CER ≤ 0.05 (configurable).
- Flagged lines are never exported unless the user passes `--allow-flagged`.
- SVG output: filled paths only (no `stroke`), physical size in mm. PDF: vector, even-odd fill.
- Recipient/candidate data never logged. Sample PDFs (`PRINT_*.pdf`), `data/`, `.models/`, `.spike-cache/`, `spike-results/` are git-ignored.
- Commit messages end with: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`

All shell commands are PowerShell, run from the project root `D:\source\repos\handwriting mimicker`. `uv` below means `.\.tools\uv.exe` (installed in Task 1).

---

## File Structure

```
pyproject.toml, .gitignore, README.md, MODEL_PROVENANCE.md
src/hwmimic/
  __init__.py            configure HF env on import
  config.py              paths (data, models), HF env
  imaging.py             ink_band, trim, resize_to_height
  intake/
    __init__.py
    pdf.py               pdf_page_images
    segment.py           LineCrop, segment_lines
    form_photo.py        rectify_form, remove_guides, extract_rows
  profile.py             Consent, LineSample, StyleProfile
  build.py               profile_from_pdf, profile_from_form
  engine/
    __init__.py
    emuru.py             EmuruEngine (KV-cached, batched)
    readback.py          cer, matches, TrOCRReader
    generator.py         LineRequest, LineResult, Generator, score_references
  render/
    __init__.py
    vector.py            trace_outlines, pen_level
  layout.py              TextBox, Style, wrap_text, chars_per_line, layout_block, Block, format_address
  export.py              to_svg, to_png, to_pdf
  form/
    __init__.py
    layout.py            form geometry + prompts
    pdf.py               make_form_pdf
  cli.py                 Typer app
scripts/gate.py          phase-0 benchmark
tests/ ...               one test module per source module
tests/fixtures/sample_letters.json
```

---

### Task 1: Project scaffold, GPU environment, model cache

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/hwmimic/__init__.py`, `src/hwmimic/config.py`, `tests/test_config.py`

**Interfaces:**
- Produces: `hwmimic.config.PROJECT_ROOT: Path`, `data_dir() -> Path`, `models_dir() -> Path`, `configure_hf() -> None`

- [ ] **Step 1: Install uv locally and init git**

```powershell
New-Item -ItemType Directory -Force .tools | Out-Null
Copy-Item ".spike-cache\venvs\tools\Scripts\uv.exe" ".tools\uv.exe"
git init
```

- [ ] **Step 2: Write `.gitignore`**

```gitignore
.venv/
.tools/
.models/
.uv-cache/
.spike-cache/
spike-results/
data/
PRINT_*.pdf
__pycache__/
*.pyc
.pytest_cache/
out/
docs/gate/*.png
```

- [ ] **Step 3: Write `pyproject.toml`**

```toml
[project]
name = "hwmimic"
version = "0.1.0"
description = "Generate text in a consenting person's handwriting (local, GPU)."
requires-python = ">=3.11,<3.12"
dependencies = [
  "torch==2.7.1",
  "torchvision==0.22.1",
  "transformers==4.54.0",
  "diffusers==0.34.0",
  "huggingface-hub==0.34.4",
  "accelerate==1.9.0",
  "safetensors",
  "sentencepiece",
  "einops",
  "numpy>=2.2,<2.3",
  "scipy",
  "opencv-python>=4.10",
  "scikit-image",
  "pillow",
  "pypdfium2",
  "pypdf",
  "reportlab>=4.2",
  "typer>=0.12",
]

[project.scripts]
hwmimic = "hwmimic.cli:app"

[dependency-groups]
dev = ["pytest>=8"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/hwmimic"]

[tool.uv.sources]
torch = [{ index = "pytorch-cu126" }]
torchvision = [{ index = "pytorch-cu126" }]

[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
  "model: needs downloaded model weights (slow)",
]
addopts = "-m \"not model\""
```

- [ ] **Step 4: Write the failing test `tests/test_config.py`**

```python
import os
from pathlib import Path

from hwmimic import config


def test_paths_live_under_project_root():
    assert config.PROJECT_ROOT == Path(__file__).resolve().parents[1]
    assert config.data_dir() == config.PROJECT_ROOT / "data"
    assert config.models_dir() == config.PROJECT_ROOT / ".models"


def test_configure_hf_sets_cache_on_project_drive():
    config.configure_hf()
    assert os.environ["HF_HOME"] == str(config.models_dir() / "hf")
```

- [ ] **Step 5: Create the environment (GPU torch is ~2.5 GB; retry on network errors)**

```powershell
$env:UV_CACHE_DIR = "$PWD\.uv-cache"; $env:UV_HTTP_RETRIES = "10"; $env:UV_HTTP_TIMEOUT = "300"
for ($i = 1; $i -le 6; $i++) { .\.tools\uv.exe sync; if ($LASTEXITCODE -eq 0) { break }; Start-Sleep 20 }
.\.tools\uv.exe run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Expected: `2.7.1+cu126 True NVIDIA GeForce RTX 2060`

- [ ] **Step 6: Run test to verify it fails**

Run: `.\.tools\uv.exe run pytest tests/test_config.py -v`
Expected: FAIL (`ModuleNotFoundError: hwmimic.config` or missing attributes)

- [ ] **Step 7: Implement `src/hwmimic/config.py` and `src/hwmimic/__init__.py`**

```python
# src/hwmimic/config.py
"""Project paths and model-cache configuration."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    return Path(os.environ.get("HWMIMIC_DATA", PROJECT_ROOT / "data"))


def models_dir() -> Path:
    return Path(os.environ.get("HWMIMIC_MODELS", PROJECT_ROOT / ".models"))


def configure_hf() -> None:
    """Point Hugging Face caches at the project drive. Call before importing transformers/diffusers."""
    os.environ["HF_HOME"] = str(models_dir() / "hf")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
```

```python
# src/hwmimic/__init__.py
"""Handwriting mimicker."""
from hwmimic.config import configure_hf

configure_hf()
```

- [ ] **Step 8: Run test to verify it passes**

Run: `.\.tools\uv.exe run pytest tests/test_config.py -v`
Expected: 2 passed

- [ ] **Step 9: Move the spike's downloaded weights into the model cache (avoids re-downloading ~4.5 GB)**

```powershell
New-Item -ItemType Directory -Force ".models\hf" | Out-Null
robocopy ".spike-cache\hf-home\hub" ".models\hf\hub" /E /MOVE /NFL /NDL /NJH /NJS
Test-Path ".models\hf\hub\models--blowing-up-groundhogs--emuru"
```
Expected: `True`

- [ ] **Step 10: Download TrOCR (resumable, retried)**

```powershell
.\.tools\uv.exe run python -c "import hwmimic, time; from huggingface_hub import snapshot_download
for i in range(30):
    try:
        print(snapshot_download('microsoft/trocr-base-handwritten', allow_patterns=['*.json','*.txt','*.safetensors','*.model'])); break
    except Exception as e:
        print('retry', i, e); time.sleep(20)"
```
Expected: prints a snapshot path under `.models\hf\hub`.

- [ ] **Step 11: Commit**

```powershell
git add .gitignore pyproject.toml uv.lock src/hwmimic/__init__.py src/hwmimic/config.py tests/test_config.py docs/superpowers
git commit -m "chore: scaffold hwmimic package with GPU environment`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 2: Imaging helpers and line segmentation from scanned pages

**Files:**
- Create: `src/hwmimic/imaging.py`, `src/hwmimic/intake/__init__.py`, `src/hwmimic/intake/pdf.py`, `src/hwmimic/intake/segment.py`
- Test: `tests/test_imaging.py`, `tests/test_segment.py`

**Interfaces:**
- Produces:
  - `imaging.INK = 170`; `ink_mask(gray: np.ndarray) -> np.ndarray[bool]`; `ink_band(gray, lo=10, hi=90) -> tuple[int, int]` (row percentiles of ink, top < bottom); `trim(gray, pad=4) -> np.ndarray`; `resize_to_height(gray, h) -> np.ndarray`
  - `intake.pdf.pdf_page_images(path: Path) -> list[np.ndarray]` (uint8 gray; first embedded image per page, else 300 dpi render)
  - `intake.segment.LineCrop(box: tuple[int,int,int,int], image: np.ndarray)`; `segment_lines(page: np.ndarray, min_ink: int = 400) -> list[LineCrop]` (top-to-bottom; each image white background containing only that line's ink)

- [ ] **Step 1: Write failing tests**

```python
# tests/test_imaging.py
import numpy as np

from hwmimic.imaging import ink_band, ink_mask, resize_to_height, trim


def _page():
    g = np.full((100, 200), 255, np.uint8)
    g[40:60, 20:180] = 0
    return g


def test_ink_mask_and_band():
    g = _page()
    assert ink_mask(g).sum() == 20 * 160
    top, bottom = ink_band(g)
    assert 40 <= top < bottom <= 60


def test_trim_and_resize():
    t = trim(_page(), pad=2)
    assert t.shape == (24, 164)
    r = resize_to_height(t, 64)
    assert r.shape[0] == 64 and abs(r.shape[1] - round(164 * 64 / 24)) <= 1
```

```python
# tests/test_segment.py
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from hwmimic.config import PROJECT_ROOT
from hwmimic.intake.pdf import pdf_page_images
from hwmimic.intake.segment import segment_lines


def _synthetic_page(n_lines=5):
    img = Image.new("L", (1200, 900), 255)
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=40)
    for i in range(n_lines):
        d.text((80, 80 + i * 140), f"line number {i} with some words", fill=0, font=font)
    return np.asarray(img)


def test_segments_synthetic_lines_in_order():
    crops = segment_lines(_synthetic_page(5))
    assert len(crops) == 5
    tops = [c.box[1] for c in crops]
    assert tops == sorted(tops)
    for c in crops:
        assert c.image.dtype == np.uint8 and (c.image < 170).sum() > 400


@pytest.mark.parametrize("pdf,counts", [
    ("PRINT_EOP_Belfairs.pdf", [29, 25]),
    ("PRINT_EOP_Chalkwell.pdf", [21, 18]),
])
def test_golden_line_counts_on_sample_letters(pdf, counts):
    path = PROJECT_ROOT / pdf
    if not path.exists():
        pytest.skip("sample letters not present")
    pages = pdf_page_images(path)
    assert [len(segment_lines(p)) for p in pages] == counts
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_imaging.py tests/test_segment.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/hwmimic/imaging.py`**

```python
"""Small grayscale-image helpers shared by intake, profile and render."""
import numpy as np
from PIL import Image

INK = 170  # grey level below which a pixel counts as ink


def ink_mask(gray: np.ndarray) -> np.ndarray:
    return gray < INK


def ink_band(gray: np.ndarray, lo: float = 10, hi: float = 90) -> tuple[int, int]:
    """Rows bounding the central mass of ink (robust to ascenders/descenders)."""
    rows = np.nonzero(ink_mask(gray))[0]
    if len(rows) == 0:
        return 0, gray.shape[0]
    top, bottom = np.percentile(rows, [lo, hi])
    return int(top), max(int(top) + 1, int(np.ceil(bottom)))


def trim(gray: np.ndarray, pad: int = 4) -> np.ndarray:
    m = ink_mask(gray)
    if not m.any():
        return gray
    ys, xs = np.nonzero(m)
    y0, y1 = max(0, ys.min() - pad), min(gray.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(gray.shape[1], xs.max() + 1 + pad)
    return gray[y0:y1, x0:x1]


def resize_to_height(gray: np.ndarray, h: int) -> np.ndarray:
    img = Image.fromarray(gray)
    w = max(1, round(img.width * h / img.height))
    return np.asarray(img.resize((w, h), Image.BICUBIC))
```

- [ ] **Step 4: Implement `src/hwmimic/intake/pdf.py` and `src/hwmimic/intake/segment.py` (empty `intake/__init__.py`)**

```python
# src/hwmimic/intake/pdf.py
"""Extract page images from scanned-letter PDFs."""
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium


def pdf_page_images(path: Path) -> list[np.ndarray]:
    pdf = pdfium.PdfDocument(str(path))
    pages = []
    for page in pdf:
        image = None
        for obj in page.get_objects():
            if obj.type == pdfium.raw.FPDF_PAGEOBJ_IMAGE:
                image = obj.get_bitmap(render=False).to_pil().convert("L")
                break
        if image is None:
            image = page.render(scale=300 / 72).to_pil().convert("L")
        pages.append(np.asarray(image))
    return pages
```

```python
# src/hwmimic/intake/segment.py
"""Split a page of handwriting into clean line images.

Line centres are peaks of the horizontal ink profile; every connected ink component
is assigned to the nearest centre, so descenders/ascenders of neighbours never leak in.
"""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

from hwmimic.imaging import INK

BORDER = 25  # components touching this margin are scan edges / crop marks


@dataclass(frozen=True)
class LineCrop:
    box: tuple[int, int, int, int]  # x0, y0, x1, y1 in page pixels
    image: np.ndarray  # uint8, white background, only this line's ink


def segment_lines(page: np.ndarray, min_ink: int = 400) -> list[LineCrop]:
    h, w = page.shape
    labels, _ = ndimage.label(page < INK, structure=np.ones((3, 3)))
    comps = []
    for i, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        ys, xs = sl
        if ys.start < BORDER or xs.start < BORDER or ys.stop > h - BORDER or xs.stop > w - BORDER:
            continue
        mask = labels[sl] == i
        area = int(mask.sum())
        if area < 6:
            continue
        cy = float(np.nonzero(mask)[0].mean()) + ys.start
        comps.append((i, (xs.start, ys.start, xs.stop, ys.stop), cy, area))
    if not comps:
        return []
    keep = np.zeros(page.shape, bool)
    for i, (x0, y0, x1, y1), _, _ in comps:
        keep[y0:y1, x0:x1] |= labels[y0:y1, x0:x1] == i
    prof = ndimage.uniform_filter1d(keep.sum(axis=1).astype(float), size=21)
    peaks, _ = find_peaks(prof, distance=40, prominence=prof.max() * 0.08)
    if len(peaks) == 0:
        return []
    groups: list[list] = [[] for _ in peaks]
    for c in comps:
        groups[int(np.argmin(np.abs(peaks - c[2])))].append(c)
    out = []
    for g in groups:
        if not g or sum(c[3] for c in g) < min_ink:
            continue
        x0 = max(0, min(c[1][0] for c in g) - 10)
        y0 = max(0, min(c[1][1] for c in g) - 10)
        x1 = min(w, max(c[1][2] for c in g) + 10)
        y1 = min(h, max(c[1][3] for c in g) + 10)
        sub = labels[y0:y1, x0:x1]
        mask = np.isin(sub, [c[0] for c in g])
        out.append(LineCrop((x0, y0, x1, y1), np.where(mask, page[y0:y1, x0:x1], 255).astype(np.uint8)))
    return out
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_imaging.py tests/test_segment.py -v`
Expected: all passed (golden tests pass when the two PDFs are in the project root)

- [ ] **Step 6: Commit**

```powershell
git add src/hwmimic/imaging.py src/hwmimic/intake tests/test_imaging.py tests/test_segment.py
git commit -m "feat: line segmentation for scanned handwriting pages`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Style profile and building one from a scanned letter

**Files:**
- Create: `src/hwmimic/profile.py`, `src/hwmimic/build.py`, `tests/fixtures/sample_letters.json`
- Test: `tests/test_profile.py`, `tests/test_build.py`

**Interfaces:**
- Consumes: `segment_lines`, `pdf_page_images`, `imaging.ink_band`, `imaging.resize_to_height`, `imaging.trim`
- Produces:
  - `profile.Consent(given_by: str, date: str, evidence: str)`
  - `profile.LineSample(id: str, text: str, image: str, score: float | None = None, excluded: bool = False)` (`image` is relative to profile root)
  - `profile.StyleProfile(slug: str, name: str, root: Path, lines: list[LineSample], consent: Consent | None, metrics: dict)` with
    `create(slug, name, root_dir: Path) -> StyleProfile`, `add_line(text: str, image: np.ndarray) -> LineSample`, `save()`, `load(root: Path) -> StyleProfile` (classmethod), `load_image(sample) -> np.ndarray`, `usable_references(min_score: float = 0.5) -> list[LineSample]` (not excluded; score None counts as usable), `require_consent()` (raises `ConsentMissing`), `compute_metrics()` setting `metrics["wpc64"]` (median ink width per character at 64 px line height) and `metrics["body64"]` (median ink-band height at 64 px)
  - `build.profile_from_pdf(slug, name, pdf: Path, texts: list[str], exclude: list[int], consent: Consent | None, root_dir: Path) -> StyleProfile`

- [ ] **Step 1: Create the sample-letter fixture from the spike transcripts**

```powershell
.\.tools\uv.exe run python -c "import json
t = json.load(open(r'.spike-cache\data\transcripts.json', encoding='utf-8'))
fx = {'belfairs': {'pdf': 'PRINT_EOP_Belfairs.pdf', 'name': 'Lauren Ekins', 'exclude': [], 'lines': t['belfairs']},
      'chalkwell': {'pdf': 'PRINT_EOP_Chalkwell.pdf', 'name': 'Kay Mitchell', 'exclude': list(range(31, 39)), 'lines': t['chalkwell']}}
json.dump(fx, open(r'tests\fixtures\sample_letters.json', 'w', encoding='utf-8'), indent=1)
print(len(fx['belfairs']['lines']), len(fx['chalkwell']['lines']))"
```
Expected: `54 31` (create `tests\fixtures` first: `New-Item -ItemType Directory -Force tests\fixtures`). `exclude` indexes are global segment indexes across pages (Chalkwell page 2: signature + handwritten imprint).

- [ ] **Step 2: Write failing tests**

```python
# tests/test_profile.py
import numpy as np
import pytest

from hwmimic.profile import Consent, ConsentMissing, StyleProfile


def _line(width=300):
    g = np.full((60, width), 255, np.uint8)
    g[20:40, 10:width - 10] = 0
    return g


def test_roundtrip_and_references(tmp_path):
    p = StyleProfile.create("jane", "Jane Doe", tmp_path)
    a = p.add_line("hello there", _line())
    b = p.add_line("second line", _line(400))
    b.excluded = True
    a.score = 0.9
    p.consent = Consent("Jane Doe", "2026-10-09", "signed form scan")
    p.compute_metrics()
    p.save()
    q = StyleProfile.load(tmp_path / "jane")
    assert [s.text for s in q.lines] == ["hello there", "second line"]
    assert [s.id for s in q.usable_references()] == [a.id]
    assert q.load_image(q.lines[0]).shape == (60, 300)
    assert q.metrics["wpc64"] > 0 and q.metrics["body64"] > 0
    q.require_consent()


def test_consent_required(tmp_path):
    p = StyleProfile.create("x", "X", tmp_path)
    with pytest.raises(ConsentMissing):
        p.require_consent()
```

```python
# tests/test_build.py
import json

import pytest

from hwmimic.build import profile_from_pdf
from hwmimic.config import PROJECT_ROOT
from hwmimic.profile import Consent

FIX = json.loads((PROJECT_ROOT / "tests/fixtures/sample_letters.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("slug", ["belfairs", "chalkwell"])
def test_profile_from_sample_letter(slug, tmp_path):
    f = FIX[slug]
    pdf = PROJECT_ROOT / f["pdf"]
    if not pdf.exists():
        pytest.skip("sample letters not present")
    p = profile_from_pdf(slug, f["name"], pdf, f["lines"], f["exclude"], Consent(f["name"], "2026-10-09", "test"), tmp_path)
    assert len(p.lines) == len(f["lines"])
    assert p.lines[0].text == f["lines"][0]
    assert 5 < p.metrics["wpc64"] < 80
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_profile.py tests/test_build.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 4: Implement `src/hwmimic/profile.py`**

```python
"""A candidate's style profile: their line images + text, consent, metrics."""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from hwmimic.imaging import ink_band, ink_mask, resize_to_height


class ConsentMissing(RuntimeError):
    pass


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
    def create(cls, slug: str, name: str, root_dir: Path) -> "StyleProfile":
        root = Path(root_dir) / slug
        (root / "lines").mkdir(parents=True, exist_ok=True)
        return cls(slug, name, root)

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

    def require_consent(self) -> None:
        if self.consent is None:
            raise ConsentMissing(f"profile '{self.slug}' has no consent record")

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
        self.metrics = {"wpc64": float(np.median(wpc)) if wpc else 0.0, "body64": float(np.median(body)) if body else 0.0}

    def save(self) -> None:
        d = {"slug": self.slug, "name": self.name, "lines": [asdict(s) for s in self.lines],
             "consent": asdict(self.consent) if self.consent else None, "metrics": self.metrics}
        (self.root / "profile.json").write_text(json.dumps(d, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, root: Path) -> "StyleProfile":
        d = json.loads((Path(root) / "profile.json").read_text(encoding="utf-8"))
        return cls(d["slug"], d["name"], Path(root), [LineSample(**s) for s in d["lines"]],
                   Consent(**d["consent"]) if d["consent"] else None, d.get("metrics", {}))
```

- [ ] **Step 5: Implement `src/hwmimic/build.py`**

```python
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
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_profile.py tests/test_build.py -v`
Expected: all passed

- [ ] **Step 7: Commit**

```powershell
git add src/hwmimic/profile.py src/hwmimic/build.py tests/test_profile.py tests/test_build.py tests/fixtures/sample_letters.json
git commit -m "feat: style profiles built from scanned letters`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Emuru engine with KV cache and batching

**Files:**
- Create: `src/hwmimic/engine/__init__.py` (empty), `src/hwmimic/engine/emuru.py`
- Test: `tests/test_emuru.py`

**Interfaces:**
- Consumes: Emuru remote model attributes `tokenizer, T5, sos, vae_to_t5, t5_to_vae, padding_token, padding_token_threshold, vae, query_rearrange, z_rearrange, _generate` (from `modeling_emuru.py`)
- Produces: `EmuruEngine(device: str | None = None, model=None)` with
  - `style_tensor(gray: np.ndarray) -> torch.Tensor` (3×64×W, normalised to [-1, 1])
  - `generate_latents(style, style_text, gen_texts, max_new_tokens=128, stop=True, generator=None) -> (zseq (B,L,8), new (B,T,8), stops (B,))`
  - `decode(zseq, new, stops) -> list[np.ndarray]` (uint8 gray, height 64)
  - `generate(ref_image: np.ndarray, ref_text: str, texts: list[str], seed: int, max_new_tokens: int = 128) -> list[np.ndarray]`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_emuru.py
import numpy as np
import pytest
import torch

from hwmimic.engine.emuru import EmuruEngine


def _ref():
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("L", (520, 80), 255)
    ImageDraw.Draw(img).text((10, 15), "hello from the style line", fill=0, font=ImageFont.load_default(size=36))
    return np.asarray(img)


@pytest.fixture(scope="module")
def engine():
    return EmuruEngine()


@pytest.mark.model
def test_kv_cache_matches_original_loop(engine):
    m = engine.model
    style = engine.style_tensor(_ref()).to(engine.device)
    torch.manual_seed(0)
    _, canvas, _ = m._generate(texts=["hello from the style line Dear Helen"], imgs=style.unsqueeze(0),
                               max_new_tokens=12, stopping_criteria="none")
    torch.manual_seed(0)
    zseq, new, _ = engine.generate_latents(style, "hello from the style line", ["Dear Helen"], max_new_tokens=12, stop=False)
    L = zseq.shape[1]
    assert torch.allclose(canvas[:, L:L + 12], new, atol=1e-3)


@pytest.mark.model
def test_generate_batch_returns_images_and_is_deterministic(engine):
    texts = ["Dear Helen,", "27 Marine Parade"]
    a = engine.generate(_ref(), "hello from the style line", texts, seed=7)
    b = engine.generate(_ref(), "hello from the style line", texts, seed=7)
    assert len(a) == 2 and all(i.shape[0] == 64 and i.dtype == np.uint8 for i in a)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert a[1].shape[1] > a[0].shape[1] * 0.8
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_emuru.py -m model -v`
Expected: FAIL (`ModuleNotFoundError: hwmimic.engine.emuru`)

- [ ] **Step 3: Implement `src/hwmimic/engine/emuru.py`**

```python
"""Emuru line generator with a KV-cached, batched decoding loop.

The model's own `_generate` re-runs the whole T5 (encoder + full decoder) for every new
latent column. Here the encoder runs once and the decoder uses past_key_values, so each
step costs one token. Stopping matches Emuru's rule (10 consecutive padding-like latents)
but only looks at newly generated columns.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from hwmimic.config import configure_hf

EMURU_REPO = "blowing-up-groundhogs/emuru"
STOP_WINDOW = 10


class EmuruEngine:
    def __init__(self, device: str | None = None, model=None):
        configure_hf()
        if model is None:
            from transformers import AutoModel

            model = AutoModel.from_pretrained(EMURU_REPO, trust_remote_code=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()

    @staticmethod
    def style_tensor(gray: np.ndarray) -> torch.Tensor:
        img = Image.fromarray(gray).convert("RGB")
        img = img.resize((max(8, img.width * 64 // img.height), 64), Image.BICUBIC)
        return TF.normalize(TF.to_tensor(img), [0.5], [0.5])

    @torch.inference_mode()
    def generate_latents(self, style: torch.Tensor, style_text: str, gen_texts: list[str],
                         max_new_tokens: int = 128, stop: bool = True, generator: torch.Generator | None = None):
        m, dev, b = self.model, self.device, len(gen_texts)
        tok = m.tokenizer([style_text + " " + t for t in gen_texts], return_tensors="pt", padding=True)
        ids, attn = tok.input_ids.to(dev), tok.attention_mask.to(dev)
        z = m.vae.encode(style.unsqueeze(0).to(dev).float()).latent_dist.sample(generator=generator)
        zseq = m.query_rearrange(z).expand(b, -1, -1)
        enc = m.T5.encoder(input_ids=ids, attention_mask=attn)
        sos = m.sos.weight.unsqueeze(0).expand(b, 1, -1)
        out = m.T5(encoder_outputs=enc, attention_mask=attn,
                   decoder_inputs_embeds=torch.cat([sos, m.vae_to_t5(zseq)], 1), use_cache=True)
        past, nxt = out.past_key_values, m.t5_to_vae(out.logits[:, -1:])
        pad = m.padding_token.view(1, -1)
        run = torch.zeros(b, dtype=torch.long, device=dev)
        stops = torch.full((b,), -1, dtype=torch.long, device=dev)
        new = []
        for i in range(max_new_tokens):
            new.append(nxt)
            if stop:
                is_pad = F.cosine_similarity(nxt[:, 0], pad, dim=-1) > m.padding_token_threshold
                run = torch.where(is_pad, run + 1, torch.zeros_like(run))
                hit = (run >= STOP_WINDOW) & (stops < 0)
                stops = torch.where(hit, torch.full_like(stops, i - STOP_WINDOW + 1), stops)
                if bool((stops >= 0).all()):
                    break
            if i == max_new_tokens - 1:
                break
            out = m.T5(encoder_outputs=enc, attention_mask=attn, decoder_inputs_embeds=m.vae_to_t5(nxt),
                       past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, m.t5_to_vae(out.logits[:, -1:])
        new = torch.cat(new, 1)
        stops = torch.where(stops < 0, torch.full_like(stops, new.shape[1]), stops)
        return zseq, new, stops

    @torch.inference_mode()
    def decode(self, zseq: torch.Tensor, new: torch.Tensor, stops: torch.Tensor) -> list[np.ndarray]:
        m, L, out = self.model, zseq.shape[1], []
        for k in range(new.shape[0]):
            s = int(stops[k])
            if s <= 0:
                out.append(np.full((64, 8), 255, np.uint8))
                continue
            canvas = torch.cat([zseq[k:k + 1], new[k:k + 1, :s]], 1)
            img = m.vae.decode(m.z_rearrange(canvas)).sample.clamp(-1, 1)
            gray = ((img[0].mean(0) + 1) / 2 * 255).round().to(torch.uint8).cpu().numpy()
            out.append(np.ascontiguousarray(gray[:, L * 8:(L + s) * 8]))
        return out

    def generate(self, ref_image: np.ndarray, ref_text: str, texts: list[str], seed: int,
                 max_new_tokens: int = 128) -> list[np.ndarray]:
        g = torch.Generator(device=self.device).manual_seed(seed)
        zseq, new, stops = self.generate_latents(self.style_tensor(ref_image), ref_text, texts, max_new_tokens, True, g)
        return self.decode(zseq, new, stops)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_emuru.py -m model -v`
Expected: 2 passed. If `test_kv_cache_matches_original_loop` fails only by tolerance, print `(canvas[:, L:L+12]-new).abs().max()`; values < 5e-3 are acceptable (float32 reassociation) — raise `atol` to that measured bound, nothing else.

- [ ] **Step 5: Commit**

```powershell
git add src/hwmimic/engine tests/test_emuru.py
git commit -m "feat: KV-cached batched Emuru engine`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Read-back checker

**Files:**
- Create: `src/hwmimic/engine/readback.py`
- Test: `tests/test_readback.py`

**Interfaces:**
- Produces: `cer(target: str, read: str) -> float`; `matches(target: str, read: str, strict: bool, tolerance: float = 0.05) -> bool`; `needs_strict(text: str) -> bool` (any digit); `TrOCRReader(model_id="microsoft/trocr-base-handwritten", device=None).read(images: list[np.ndarray]) -> list[str]`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_readback.py
import numpy as np
import pytest

from hwmimic.engine.readback import cer, matches, needs_strict


def test_cer():
    assert cer("hello", "hello") == 0
    assert cer("hello", "helo") == pytest.approx(0.2)
    assert cer("", "") == 0


def test_strict_rules():
    assert matches("SS9 2NA", "ss92na", strict=True)
    assert not matches("SS9 2NA", "SS 2NA", strict=True)
    assert not matches("27 Marine Parade", "2 Marine Parade", strict=True)


def test_lenient_rules():
    assert matches("Thank you for reading my letter.", "Thank you for reading my letter", strict=False)
    assert not matches("Thank you for reading my letter.", "Thank you for (eading my lettter.", strict=False)


def test_needs_strict():
    assert needs_strict("27 Marine Parade") and not needs_strict("Dear Helen,")


@pytest.mark.model
def test_trocr_reads_clean_print():
    from PIL import Image, ImageDraw, ImageFont

    from hwmimic.engine.readback import TrOCRReader
    img = Image.new("L", (600, 80), 255)
    ImageDraw.Draw(img).text((10, 15), "Dear Helen", fill=0, font=ImageFont.load_default(size=40))
    (text,) = TrOCRReader().read([np.asarray(img)])
    assert matches("Dear Helen", text, strict=False, tolerance=0.2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_readback.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/hwmimic/engine/readback.py`**

```python
"""Read generated lines back with a handwriting recogniser and compare to the target."""
import re

import numpy as np
import torch
from PIL import Image

from hwmimic.config import configure_hf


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
            pil = [Image.fromarray(g).convert("RGB") for g in images[i:i + batch_size]]
            pv = self.processor(images=pil, return_tensors="pt").pixel_values.to(self.device)
            ids = self.model.generate(pv, max_new_tokens=64, num_beams=3)
            out.extend(self.processor.batch_decode(ids, skip_special_tokens=True))
        return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_readback.py -v` then `.\.tools\uv.exe run pytest tests/test_readback.py -m model -v`
Expected: 4 passed; then 1 passed

- [ ] **Step 5: Commit**

```powershell
git add src/hwmimic/engine/readback.py tests/test_readback.py
git commit -m "feat: TrOCR read-back checker with strict and lenient matching`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 6: Generator — reference rotation, batching, retry, flagging, reference scoring

**Files:**
- Create: `src/hwmimic/engine/generator.py`
- Test: `tests/test_generator.py`

**Interfaces:**
- Consumes: `StyleProfile.usable_references`, `StyleProfile.load_image`, `readback.matches`, `readback.needs_strict`, `readback.cer`; any engine with `generate(ref_image, ref_text, texts, seed) -> list[np.ndarray]`; any reader with `read(images) -> list[str]`
- Produces:
  - `LineRequest(text: str, strict: bool | None = None)`
  - `LineResult(text: str, image: np.ndarray, reference_id: str, seed: int, attempts: int, recognized: str, ok: bool, flagged: bool)`
  - `Generator(engine, reader, max_attempts=3, tolerance=0.05, min_reference_score=0.5, batch_size=16).generate_lines(profile, requests: list[LineRequest], seed: int) -> list[LineResult]`
  - `score_references(profile, engine, reader, phrase="Thank you for your support.") -> None` (sets `score = max(0, 1 - cer)` per line and saves)

- [ ] **Step 1: Write failing tests (fakes, no model)**

```python
# tests/test_generator.py
import numpy as np

from hwmimic.engine.generator import Generator, LineRequest, score_references
from hwmimic.profile import StyleProfile


class FakeEngine:
    """Encodes the target text and reference id into the 'image' so the fake reader can decode it."""

    def __init__(self, bad_refs=()):
        self.bad_refs, self.calls = set(bad_refs), []

    def generate(self, ref_image, ref_text, texts, seed):
        self.calls.append((ref_text, list(texts)))
        out = []
        for t in texts:
            text = t[:-1] if ref_text in self.bad_refs else t  # bad refs drop the last character
            arr = np.frombuffer(text.encode(), np.uint8)
            out.append(np.pad(arr, (0, 64 - len(arr)))[None, :].repeat(64, 0))
        return out


class FakeReader:
    def read(self, images):
        return [bytes(i[0][i[0] > 0]).decode() for i in images]


def _profile(tmp_path, n=4):
    p = StyleProfile.create("t", "T", tmp_path)
    for k in range(n):
        p.add_line(f"ref {k}", np.full((40, 100), 255, np.uint8))
    return p


def test_all_ok_first_attempt_and_batched(tmp_path):
    eng = FakeEngine()
    res = Generator(eng, FakeReader(), batch_size=16).generate_lines(_profile(tmp_path), [LineRequest(t) for t in ["a b", "c d", "e"]], seed=1)
    assert all(r.ok and r.attempts == 1 and not r.flagged for r in res)
    assert len(eng.calls) == 1


def test_retry_with_other_reference_then_flag(tmp_path):
    p = _profile(tmp_path, n=4)
    eng = FakeEngine(bad_refs={"ref 0", "ref 1", "ref 2", "ref 3"})
    res = Generator(eng, FakeReader(), max_attempts=3).generate_lines(p, [LineRequest("SS9 2NA")], seed=3)
    assert res[0].flagged and not res[0].ok and res[0].attempts == 3
    refs_used = [c[0] for c in eng.calls]
    assert len(set(refs_used)) == 3


def test_deterministic(tmp_path):
    p = _profile(tmp_path)
    reqs = [LineRequest(t) for t in ["one", "two", "three"]]
    a = Generator(FakeEngine(), FakeReader(), batch_size=1).generate_lines(p, reqs, seed=9)
    b = Generator(FakeEngine(), FakeReader(), batch_size=1).generate_lines(p, reqs, seed=9)
    assert [(r.reference_id, r.seed) for r in a] == [(r.reference_id, r.seed) for r in b]


def test_score_references(tmp_path):
    p = _profile(tmp_path, n=2)
    score_references(p, FakeEngine(bad_refs={"ref 1"}), FakeReader(), phrase="abcdefghij")
    assert p.lines[0].score == 1.0 and p.lines[1].score < 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_generator.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/hwmimic/engine/generator.py`**

```python
"""Turn line requests into checked handwriting line images."""
import random
from dataclasses import dataclass

import numpy as np

from hwmimic.engine.readback import cer, matches, needs_strict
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
    def __init__(self, engine, reader, max_attempts: int = 3, tolerance: float = 0.05,
                 min_reference_score: float = 0.5, batch_size: int = 16):
        self.engine, self.reader = engine, reader
        self.max_attempts, self.tolerance = max_attempts, tolerance
        self.min_reference_score, self.batch_size = min_reference_score, batch_size

    def generate_lines(self, profile: StyleProfile, requests: list[LineRequest], seed: int) -> list[LineResult]:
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
            produced: dict[int, tuple[np.ndarray, str, int]] = {}
            for g in range(0, len(pending), self.batch_size):
                idxs = pending[g:g + self.batch_size]
                used = set().union(*(tried[i] for i in idxs))
                ref = rng.choice([r for r in refs if r.id not in used] or refs)
                s = rng.randrange(2**31)
                images = self.engine.generate(profile.load_image(ref), ref.text, [requests[i].text for i in idxs], s)
                for i, img in zip(idxs, images):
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


def score_references(profile: StyleProfile, engine, reader, phrase: str = "Thank you for your support.") -> None:
    for sample in profile.lines:
        if sample.excluded:
            continue
        (img,) = engine.generate(profile.load_image(sample), sample.text, [phrase], 0)
        (read,) = reader.read([img])
        sample.score = max(0.0, 1.0 - cer(phrase.lower(), " ".join(read.split()).lower()))
    profile.save()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_generator.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```powershell
git add src/hwmimic/engine/generator.py tests/test_generator.py
git commit -m "feat: generator with reference rotation, retry and flagging`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 7: Phase-0 GPU gate benchmark

**Files:**
- Create: `scripts/gate.py`, `docs/gate/README.md` (results, written by the run)

**Interfaces:**
- Consumes: `profile_from_pdf`, `StyleProfile.load`, `EmuruEngine`, `TrOCRReader`, `Generator`, `LineRequest`, `score_references`, fixture `tests/fixtures/sample_letters.json`

- [ ] **Step 1: Write `scripts/gate.py`**

```python
"""Phase-0 gate: throughput and residual error rate of Emuru + read-back on this GPU.

Usage: uv run python scripts/gate.py [--batch-size 16] [--lines 40]
Writes docs/gate/results.json and a contact sheet PNG per profile.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from hwmimic.build import profile_from_pdf
from hwmimic.config import PROJECT_ROOT, data_dir
from hwmimic.engine.emuru import EmuruEngine
from hwmimic.engine.generator import Generator, LineRequest, score_references
from hwmimic.engine.readback import TrOCRReader
from hwmimic.profile import Consent, StyleProfile

GATE_LINES = [
    "Dear Helen,", "Mrs Helen Carter", "27 Marine Parade", "LEIGH-ON-SEA", "SS9 2NA",
    "Thank you for reading my letter.", "Mr David Okafor", "Flat 3, 118 London Road", "WESTCLIFF-ON-SEA", "SS0 7JE",
    "I would be honoured to have your vote", "on Thursday. Please get in touch any time.", "Dear Priya and Sam,", "Mr & Mrs Jones",
    "4 Chalkwell Avenue", "SOUTHEND-ON-SEA", "SS1 2EF", "With best wishes,", "We need to protect our green spaces.",
    "Ms Aoife Brennan", "52a Leigh Hill", "SS9 1AP", "Thanks again for your support.", "Dear Mr Whitfield,",
]


def ensure_profiles() -> list[StyleProfile]:
    fx = json.loads((PROJECT_ROOT / "tests/fixtures/sample_letters.json").read_text(encoding="utf-8"))
    root = data_dir() / "profiles"
    out = []
    for slug, f in fx.items():
        if (root / slug / "profile.json").exists():
            out.append(StyleProfile.load(root / slug))
            continue
        out.append(profile_from_pdf(slug, f["name"], PROJECT_ROOT / f["pdf"], f["lines"], f["exclude"],
                                    Consent(f["name"], "published letter", "gate benchmark"), root))
    return out


def contact_sheet(results, path: Path) -> None:
    rows = [r.image for r in results]
    w = max(r.shape[1] for r in rows)
    sheet = np.full((sum(r.shape[0] + 6 for r in rows), w), 255, np.uint8)
    y = 0
    for r, res in zip(rows, results):
        sheet[y:y + r.shape[0], :r.shape[1]] = r
        if res.flagged:
            sheet[y:y + r.shape[0], :4] = 0
        y += r.shape[0] + 6
    Image.fromarray(sheet).save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lines", type=int, default=len(GATE_LINES))
    args = ap.parse_args()
    out_dir = PROJECT_ROOT / "docs/gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    engine, reader = EmuruEngine(), TrOCRReader()
    report = {"batch_size": args.batch_size, "profiles": {}}
    for profile in ensure_profiles():
        if all(s.score is None for s in profile.lines):
            t0 = time.perf_counter()
            score_references(profile, engine, reader)
            report.setdefault("scoring_seconds", {})[profile.slug] = round(time.perf_counter() - t0, 1)
        gen = Generator(engine, reader, batch_size=args.batch_size)
        reqs = [LineRequest(t) for t in GATE_LINES[:args.lines]]
        t0 = time.perf_counter()
        res = gen.generate_lines(profile, reqs, seed=0)
        dt = time.perf_counter() - t0
        flagged = [r.text for r in res if r.flagged]
        report["profiles"][profile.slug] = {
            "lines": len(res), "seconds": round(dt, 1), "lines_per_second": round(len(res) / dt, 3),
            "first_attempt_ok": sum(r.ok and r.attempts == 1 for r in res),
            "flagged": flagged, "residual_error_rate": round(len(flagged) / len(res), 3),
            "usable_references": len(profile.usable_references()),
        }
        contact_sheet(res, out_dir / f"{profile.slug}_contact.png")
    lps = min(p["lines_per_second"] for p in report["profiles"].values())
    err = max(p["residual_error_rate"] for p in report["profiles"].values())
    report["gate"] = {"lines_per_second_min": lps, "residual_error_max": err, "pass": lps >= 2.0 and err < 0.05}
    (out_dir / "results.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the gate**

Run: `.\.tools\uv.exe run python scripts/gate.py --batch-size 16`
Expected: JSON report with `gate.pass`. If CUDA runs out of memory, re-run with `--batch-size 8`, then `4`.

- [ ] **Step 3: Record the outcome in `docs/gate/README.md`**

Write a short summary: date, GPU, batch size, lines/s per profile, residual error rate, flagged lines, first-attempt success, and the go/no-go verdict against the targets (≥ 2 lines/s, < 5 % residual). If the gate fails, stop here and report to the user with the numbers and the fallback options from the spec (cloud GPU for big runs, larger variant pools) before continuing to Task 8.

- [ ] **Step 4: Commit**

```powershell
git add scripts/gate.py docs/gate/README.md docs/gate/results.json
git commit -m "test: phase-0 GPU gate benchmark and results`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Vector tracing of generated lines

**Files:**
- Create: `src/hwmimic/render/__init__.py` (empty), `src/hwmimic/render/vector.py`
- Test: `tests/test_vector.py`

**Interfaces:**
- Produces: `pen_level(pen: float) -> float` (pen 0 = thin → 0.55, pen 1 = bold → 0.10); `trace_outlines(gray: np.ndarray, level: float = 0.3, upscale: int = 4, tolerance: float = 0.35) -> list[np.ndarray]` — closed polygons (N×2, x/y) in the input image's pixel coordinates, to be filled with the even-odd rule

- [ ] **Step 1: Write failing tests**

```python
# tests/test_vector.py
import numpy as np
from PIL import Image, ImageDraw

from hwmimic.render.vector import pen_level, trace_outlines


def _ring():
    img = Image.new("L", (64, 64), 255)
    ImageDraw.Draw(img).ellipse((12, 12, 52, 52), outline=0, width=6)
    return np.asarray(img)


def _area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def test_ring_gives_outer_and_inner_contour_in_input_pixels():
    polys = trace_outlines(_ring(), level=0.5)
    assert len(polys) == 2
    assert all(len(p) >= 8 for p in polys)  # closed contours not collapsed by simplification
    allp = np.concatenate(polys)
    assert allp.min() > 5 and allp.max() < 59
    big, small = sorted(_area(p) for p in polys)[::-1]
    assert big > small > 0


def test_pen_level_monotonic_and_thicker_ink_has_more_area():
    assert pen_level(0) > pen_level(0.5) > pen_level(1)
    a_thin = trace_outlines(_ring(), level=pen_level(0))
    a_bold = trace_outlines(_ring(), level=pen_level(1))
    ring_area = lambda ps: max(map(_area, ps)) - min(map(_area, ps))  # noqa: E731
    assert ring_area(a_bold) > ring_area(a_thin)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_vector.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/hwmimic/render/vector.py`**

```python
"""Trace a grayscale handwriting image into smooth filled outlines (even-odd)."""
import numpy as np
from PIL import Image, ImageFilter
from skimage import measure

PAD = 2


def pen_level(pen: float) -> float:
    """Map pen thickness 0 (thin) .. 1 (bold) to the iso-contour level on ink darkness."""
    return 0.55 - 0.45 * float(np.clip(pen, 0.0, 1.0))


def _rdp(points: np.ndarray, eps: float) -> np.ndarray:
    if len(points) < 3:
        return points
    a, b = points[0], points[-1]
    ab = b - a
    n = float(np.hypot(*ab))
    if n < 1e-9:  # closed contour: split at the farthest point first
        far = int(np.argmax(np.linalg.norm(points - a, axis=1)))
        if far == 0:
            return points[:1]
        return np.vstack([_rdp(points[:far + 1], eps)[:-1], _rdp(points[far:], eps)])
    rel = points - a
    d = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / n
    i = int(np.argmax(d))
    if d[i] > eps:
        return np.vstack([_rdp(points[:i + 1], eps)[:-1], _rdp(points[i:], eps)])
    return np.vstack([a, b])


def trace_outlines(gray: np.ndarray, level: float = 0.3, upscale: int = 4, tolerance: float = 0.35) -> list[np.ndarray]:
    img = Image.fromarray(gray)
    big = img.resize((img.width * upscale, img.height * upscale), Image.BICUBIC)
    big = big.filter(ImageFilter.GaussianBlur(upscale * 0.6))
    ink = np.pad(1.0 - np.asarray(big, dtype=float) / 255.0, PAD)
    polys = []
    for c in measure.find_contours(ink, level):
        if len(c) < 8:
            continue
        p = _rdp(c[:, ::-1], tolerance)
        if len(p) < 4:
            continue
        polys.append((p - PAD) / upscale)
    return polys
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_vector.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```powershell
git add src/hwmimic/render tests/test_vector.py
git commit -m "feat: trace generated lines into filled vector outlines`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Layout — wrapping, sizing, placement, Royal Mail address formatting

**Files:**
- Create: `src/hwmimic/layout.py`
- Test: `tests/test_layout.py`

**Interfaces:**
- Consumes: `trace_outlines`, `pen_level`, `imaging.ink_band`, `imaging.ink_mask`
- Produces:
  - `PT_MM = 25.4 / 72`
  - `TextBox(width_mm: float, height_mm: float, align: str = "left", valign: str = "top")`
  - `Style(size_pt: float = 14.0, line_spacing: float = 1.6, pen: float = 0.5, colour: str = "#1a1a1a", natural: bool = True)`
  - `Block(polygons: list[np.ndarray], width_mm: float, height_mm: float, overflow: bool)` — polygons in mm, origin = box top-left, y down
  - `wrap_text(text: str, max_chars: int) -> list[str]` (respects explicit `\n`)
  - `chars_per_line(box_width_mm: float, size_pt: float, metrics: dict) -> int` (≥ 8)
  - `layout_block(lines: list[np.ndarray], box: TextBox, style: Style, seed: int) -> Block`
  - `normalise_postcode(pc: str) -> str`; `format_address(name_lines: list[str], street_lines: list[str], town: str, postcode: str) -> list[str]`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_layout.py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hwmimic.layout import (PT_MM, Style, TextBox, chars_per_line, format_address, layout_block,
                            normalise_postcode, wrap_text)


def _line(text="handwriting line", w=400):
    img = Image.new("L", (w, 64), 255)
    ImageDraw.Draw(img).text((5, 12), text, fill=0, font=ImageFont.load_default(size=30))
    return np.asarray(img)


def test_wrap_text():
    assert wrap_text("one two three four five", 9) == ["one two", "three", "four five"]
    assert wrap_text("a\nb c", 50) == ["a", "b c"]


def test_chars_per_line_scales_with_box_and_size():
    m = {"wpc64": 20.0, "body64": 16.0}
    assert chars_per_line(200, 12, m) > chars_per_line(100, 12, m) > chars_per_line(100, 24, m)
    assert chars_per_line(1, 40, m) == 8


def test_layout_left_aligned_fits_and_scales_to_size():
    box = TextBox(150, 60)
    block = layout_block([_line(), _line()], box, Style(size_pt=14, natural=False), seed=0)
    pts = np.concatenate(block.polygons)
    assert not block.overflow
    assert pts[:, 0].min() >= 0 and pts[:, 0].max() <= 150
    assert pts[:, 1].min() >= 0 and pts[:, 1].max() <= 60
    # two lines -> two baselines roughly one line-spacing apart
    assert pts[:, 1].max() - pts[:, 1].min() > 14 * PT_MM * 1.6 * 0.8


def test_layout_reports_overflow():
    block = layout_block([_line(w=900)] * 6, TextBox(40, 10), Style(size_pt=20, natural=False), seed=0)
    assert block.overflow


def test_right_alignment_touches_right_edge():
    block = layout_block([_line()], TextBox(150, 30, align="right"), Style(natural=False), seed=0)
    assert abs(np.concatenate(block.polygons)[:, 0].max() - 150) < 2


def test_address_formatting():
    assert normalise_postcode(" ss92na ") == "SS9 2NA"
    assert format_address(["Mrs Helen Carter,"], ["27 Marine Parade,"], "Leigh-on-Sea.", "ss9 2na") == [
        "Mrs Helen Carter", "27 Marine Parade", "LEIGH-ON-SEA", "SS9 2NA"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_layout.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/hwmimic/layout.py`**

```python
"""Place generated handwriting lines inside a text box, in millimetres."""
import math
import random
import re
from dataclasses import dataclass

import numpy as np

from hwmimic.imaging import ink_band, ink_mask
from hwmimic.render.vector import pen_level, trace_outlines

PT_MM = 25.4 / 72
BODY_PER_EM = 0.5  # letter body (x-height) as a fraction of the point size


@dataclass
class TextBox:
    width_mm: float
    height_mm: float
    align: str = "left"
    valign: str = "top"


@dataclass
class Style:
    size_pt: float = 14.0
    line_spacing: float = 1.6
    pen: float = 0.5
    colour: str = "#1a1a1a"
    natural: bool = True


@dataclass
class Block:
    polygons: list[np.ndarray]
    width_mm: float
    height_mm: float
    overflow: bool


def wrap_text(text: str, max_chars: int) -> list[str]:
    out = []
    for para in text.split("\n"):
        line = ""
        for word in para.split():
            cand = f"{line} {word}".strip()
            if len(cand) <= max_chars or not line:
                line = cand
            else:
                out.append(line)
                line = word
        out.append(line)
    return out


def body_mm(size_pt: float) -> float:
    return size_pt * PT_MM * BODY_PER_EM


def chars_per_line(box_width_mm: float, size_pt: float, metrics: dict) -> int:
    mm_per_px = body_mm(size_pt) / metrics["body64"]
    return max(8, int(box_width_mm / (metrics["wpc64"] * mm_per_px)))


def layout_block(lines: list[np.ndarray], box: TextBox, style: Style, seed: int) -> Block:
    rng = random.Random(seed)
    bmm = body_mm(style.size_pt)
    step = style.size_pt * PT_MM * style.line_spacing
    level = pen_level(style.pen)
    placed, overflow = [], False
    baseline = bmm * 1.8  # room for ascenders above the first line's body
    for img in lines:
        top, bottom = ink_band(img)
        scale = bmm / max(1, bottom - top)
        cols = np.nonzero(ink_mask(img).any(axis=0))[0]
        x_left = cols[0] if len(cols) else 0
        width = ((cols[-1] - cols[0] + 1) if len(cols) else 0) * scale
        if box.align == "right":
            x0 = box.width_mm - width
        elif box.align == "centre":
            x0 = (box.width_mm - width) / 2
        else:
            x0 = 0.0
        angle, dy = 0.0, 0.0
        if style.natural:
            angle = math.radians(rng.uniform(-0.6, 0.6))
            dy = rng.uniform(-0.1, 0.1) * bmm
            if box.align == "left":
                x0 += rng.uniform(0, 0.6)
        ca, sa = math.cos(angle), math.sin(angle)
        for poly in trace_outlines(img, level=level):
            p = (poly - [x_left, bottom]) * scale  # origin: line start on its baseline
            p = np.stack([p[:, 0] * ca - p[:, 1] * sa, p[:, 0] * sa + p[:, 1] * ca], 1)
            placed.append(p + [x0, baseline + dy])
        if width > box.width_mm + 0.5:
            overflow = True
        baseline += step
    if placed:
        allp = np.concatenate(placed)
        if box.valign == "middle":
            shift = (box.height_mm - (allp[:, 1].max() - allp[:, 1].min())) / 2 - allp[:, 1].min()
            placed = [p + [0, shift] for p in placed]
            allp = np.concatenate(placed)
        if allp[:, 1].max() > box.height_mm + 0.5 or allp[:, 1].min() < -0.5:
            overflow = True
        if allp[:, 0].min() < -0.5 or allp[:, 0].max() > box.width_mm + 0.5:
            overflow = True
    return Block(placed, box.width_mm, box.height_mm, overflow)


def normalise_postcode(pc: str) -> str:
    s = re.sub(r"\s+", "", pc).upper()
    return f"{s[:-3]} {s[-3:]}" if len(s) > 3 else s


def format_address(name_lines: list[str], street_lines: list[str], town: str, postcode: str) -> list[str]:
    """Royal Mail style: no trailing punctuation, post town and postcode in capitals, postcode last."""
    def clean(s: str) -> str:
        return s.strip().rstrip(",.").strip()
    names = [clean(n) for n in name_lines if clean(n)][:2]
    streets = [clean(s) for s in street_lines if clean(s)]
    return names + streets + [clean(town).upper(), normalise_postcode(postcode)]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_layout.py -v`
Expected: 6 passed

- [ ] **Step 5: Commit**

```powershell
git add src/hwmimic/layout.py tests/test_layout.py
git commit -m "feat: text-box layout and Royal Mail address formatting`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Export to SVG, PNG and PDF

**Files:**
- Create: `src/hwmimic/export.py`
- Test: `tests/test_export.py`

**Interfaces:**
- Consumes: `layout.Block`
- Produces: `to_svg(block: Block, colour: str) -> str`; `to_png(block: Block, colour: str, dpi: int = 300) -> PIL.Image.Image` (RGBA, transparent); `to_pdf(placements: list[tuple[Block, float, float]], path: Path, page_w_mm: float, page_h_mm: float, colour: str, background: Path | None = None, cmyk: tuple[float, float, float, float] | None = None) -> None` (placement x/y = box top-left on the page, mm)

- [ ] **Step 1: Write failing tests**

```python
# tests/test_export.py
import xml.etree.ElementTree as ET

import numpy as np
from pypdf import PdfReader
from reportlab.pdfgen import canvas

from hwmimic.export import to_pdf, to_png, to_svg
from hwmimic.layout import Block

SQUARE = np.array([[10, 10], [30, 10], [30, 30], [10, 30]], float)
HOLE = np.array([[15, 15], [25, 15], [25, 25], [15, 25]], float)
BLOCK = Block([SQUARE, HOLE], 50, 40, False)


def test_svg_filled_paths_physical_size():
    svg = to_svg(BLOCK, "#1a2a6c")
    root = ET.fromstring(svg)
    assert root.get("width") == "50mm" and root.get("height") == "40mm"
    assert root.get("viewBox") == "0 0 50 40"
    paths = root.findall("{http://www.w3.org/2000/svg}path")
    assert len(paths) == 1
    assert paths[0].get("fill") == "#1a2a6c" and paths[0].get("fill-rule") == "evenodd"
    assert "stroke" not in svg


def test_png_even_odd_hole_is_transparent():
    img = to_png(BLOCK, "#000000", dpi=254)  # 10 px per mm
    a = np.asarray(img)[..., 3]
    assert img.size == (500, 400)
    assert a[120, 120] == 255  # inside square ring
    assert a[200, 200] == 0  # inside hole
    assert a[5, 5] == 0


def test_pdf_page_size_and_background(tmp_path):
    bg = tmp_path / "bg.pdf"
    c = canvas.Canvas(str(bg), pagesize=(220 * 72 / 25.4, 110 * 72 / 25.4))
    c.drawString(20, 20, "Election Communication")
    c.save()
    out = tmp_path / "out.pdf"
    to_pdf([(BLOCK, 100, 50)], out, 220, 110, "#000000", background=bg)
    r = PdfReader(str(out))
    w, h = float(r.pages[0].mediabox.width), float(r.pages[0].mediabox.height)
    assert abs(w - 220 * 72 / 25.4) < 0.5 and abs(h - 110 * 72 / 25.4) < 0.5
    assert "Election Communication" in r.pages[0].extract_text()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_export.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/hwmimic/export.py`**

```python
"""Write laid-out handwriting blocks as SVG (filled paths), transparent PNG, or vector PDF."""
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw
from pypdf import PdfReader, PdfWriter
from reportlab.lib.colors import CMYKColor, HexColor
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.pdfgen.canvas import FILL_EVEN_ODD

from hwmimic.layout import Block


def to_svg(block: Block, colour: str) -> str:
    d = " ".join("M" + " L".join(f"{x:.3f},{y:.3f}" for x, y in p) + "Z" for p in block.polygons)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{block.width_mm:g}mm" height="{block.height_mm:g}mm" '
            f'viewBox="0 0 {block.width_mm:g} {block.height_mm:g}"><path fill="{colour}" fill-rule="evenodd" d="{d}"/></svg>')


def to_png(block: Block, colour: str, dpi: int = 300) -> Image.Image:
    k = dpi / 25.4
    w, h = round(block.width_mm * k), round(block.height_mm * k)
    acc = np.zeros((h, w), bool)
    for p in block.polygons:
        layer = Image.new("L", (w, h), 0)
        ImageDraw.Draw(layer).polygon([tuple(pt) for pt in p * k], fill=255)
        acc ^= np.asarray(layer) > 0
    r, g, b = ImageColor.getrgb(colour)
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = r, g, b
    rgba[..., 3] = np.where(acc, 255, 0)
    return Image.fromarray(rgba, "RGBA")


def _draw(c: canvas.Canvas, block: Block, x_mm: float, y_mm: float, page_h_mm: float) -> None:
    path = c.beginPath()
    for p in block.polygons:
        pts = [((x_mm + x) * mm, (page_h_mm - (y_mm + y)) * mm) for x, y in p]
        path.moveTo(*pts[0])
        for pt in pts[1:]:
            path.lineTo(*pt)
        path.close()
    c.drawPath(path, stroke=0, fill=1, fillMode=FILL_EVEN_ODD)


def to_pdf(placements: list[tuple[Block, float, float]], path: Path, page_w_mm: float, page_h_mm: float,
           colour: str, background: Path | None = None, cmyk: tuple[float, float, float, float] | None = None) -> None:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=(page_w_mm * mm, page_h_mm * mm))
    c.setFillColor(CMYKColor(*cmyk) if cmyk else HexColor(colour))
    for block, x, y in placements:
        _draw(c, block, x, y, page_h_mm)
    c.showPage()
    c.save()
    overlay = PdfReader(io.BytesIO(buf.getvalue())).pages[0]
    writer = PdfWriter()
    if background:
        page = PdfReader(str(background)).pages[0]
        page.merge_page(overlay)
        writer.add_page(page)
    else:
        writer.add_page(overlay)
    with open(path, "wb") as f:
        writer.write(f)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_export.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```powershell
git add src/hwmimic/export.py tests/test_export.py
git commit -m "feat: SVG/PNG/PDF export of handwriting blocks`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 11: Sample-form PDF generator

**Files:**
- Create: `src/hwmimic/form/__init__.py` (empty), `src/hwmimic/form/layout.py`, `src/hwmimic/form/pdf.py`
- Test: `tests/test_form.py`

**Interfaces:**
- Produces:
  - `form.layout`: `PAGE_W = 210`, `PAGE_H = 297` (mm), `MARKER_MM = 12`, `MARKER_IDS = (0, 1, 2, 3)` (TL, TR, BR, BL), `marker_origin(i) -> tuple[float, float]` (top-left of marker i, mm), `ROW_COUNT = 12`, `band_rect(row) -> tuple[float, float, float, float]` (x0, y0, x1, y1 mm of writing band), `prompt_y(row) -> float`, `default_prompts(local_words: str | None = None) -> list[str]`, `GUIDE_RGB = (173, 205, 255)`
  - `form.pdf.make_form_pdf(path: Path, candidate_name: str, prompts: list[str]) -> None`

- [ ] **Step 1: Write failing tests**

```python
# tests/test_form.py
import numpy as np
import pypdfium2 as pdfium

from hwmimic.form.layout import ROW_COUNT, band_rect, default_prompts
from hwmimic.form.pdf import make_form_pdf


def test_prompts_cover_alphabet_digits():
    text = " ".join(default_prompts())
    assert len(default_prompts()) == ROW_COUNT
    for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789":
        assert ch in text, ch
    assert default_prompts("Leigh-on-Sea, Chalkwell")[10] == "Leigh-on-Sea, Chalkwell"


def test_bands_do_not_overlap_and_fit_page():
    rects = [band_rect(r) for r in range(ROW_COUNT)]
    for (_, _, _, y1), (_, y0, _, _) in zip(rects, rects[1:]):
        assert y1 < y0
    assert rects[-1][3] < 260


def test_form_pdf_renders_markers_and_guides(tmp_path):
    out = tmp_path / "form.pdf"
    make_form_pdf(out, "Jane Doe", default_prompts())
    img = np.asarray(pdfium.PdfDocument(str(out))[0].render(scale=100 / 72).to_pil().convert("RGB")).astype(int)
    px = 100 / 25.4
    x0, y0, x1, y1 = band_rect(0)
    band = img[int(y0 * px) + 2:int(y1 * px) - 2, int(x0 * px) + 5:int(x1 * px) - 5]
    assert (band[..., 2] - band[..., 0] > 20).any()  # light-blue guide present
    assert img[int(10 * px):int(18 * px), int(10 * px):int(18 * px)].min() < 60  # dark marker in top-left
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_form.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/hwmimic/form/layout.py`**

```python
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
```

- [ ] **Step 4: Implement `src/hwmimic/form/pdf.py`**

```python
"""Render the personalised sample form as a PDF."""
import io
from pathlib import Path

import cv2
from PIL import Image
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas

from hwmimic.form.layout import (GUIDE_RGB, MARKER_IDS, MARKER_MM, PAGE_H, PAGE_W, ROW_COUNT, band_rect,
                                 marker_origin, prompt_y)

CONSENT = ("I consent to my handwriting on this form being used to generate handwriting in my style "
           "for my own campaign correspondence. It will not be used to create signatures.")


def _y(top_mm: float) -> float:
    return (PAGE_H - top_mm) * mm


def _marker(i: int) -> ImageReader:
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    img = cv2.aruco.generateImageMarker(d, i, 240)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    buf.seek(0)
    return ImageReader(buf)


def make_form_pdf(path: Path, candidate_name: str, prompts: list[str]) -> None:
    if len(prompts) != ROW_COUNT:
        raise ValueError(f"need {ROW_COUNT} prompts")
    c = canvas.Canvas(str(path), pagesize=(PAGE_W * mm, PAGE_H * mm))
    for i in MARKER_IDS:
        x, y = marker_origin(i)
        c.drawImage(_marker(i), x * mm, _y(y + MARKER_MM), MARKER_MM * mm, MARKER_MM * mm)
    c.setFont("Helvetica-Bold", 13)
    c.drawString(25 * mm, _y(17), f"Handwriting sample: {candidate_name}")
    c.setFont("Helvetica", 9)
    c.drawString(25 * mm, _y(24), "Copy each line in your normal handwriting, in the blue band beneath it. Use a dark pen.")
    r, g, b = (v / 255 for v in GUIDE_RGB)
    for row, text in enumerate(prompts):
        c.setFillColorRGB(0.35, 0.35, 0.35)
        c.setFont("Helvetica", 10)
        c.drawString(20 * mm, _y(prompt_y(row) + 4), text)
        x0, y0, x1, y1 = band_rect(row)
        c.setStrokeColorRGB(r, g, b)
        c.setLineWidth(0.6)
        c.rect(x0 * mm, _y(y1), (x1 - x0) * mm, (y1 - y0) * mm, stroke=1, fill=0)
        c.line(x0 * mm, _y(y1 - 2.5), x1 * mm, _y(y1 - 2.5))  # faint baseline
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica", 8)
    t = c.beginText(25 * mm, _y(262))
    for chunk in (CONSENT[:110], CONSENT[110:]):
        t.textLine(chunk)
    c.drawText(t)
    c.drawString(25 * mm, _y(276), "Signed: ______________________________     Date: ______________")
    c.showPage()
    c.save()
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_form.py -v`
Expected: 3 passed

- [ ] **Step 6: Commit**

```powershell
git add src/hwmimic/form tests/test_form.py
git commit -m "feat: personalised sample-form PDF with markers and guide bands`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 12: Intake from a photographed or scanned form

**Files:**
- Create: `src/hwmimic/intake/form_photo.py`
- Modify: `src/hwmimic/build.py` (add `profile_from_form`)
- Test: `tests/test_form_photo.py`

**Interfaces:**
- Consumes: `form.layout.*`, `imaging.trim`, `imaging.ink_mask`, `StyleProfile`
- Produces:
  - `RES = 300 / 25.4` (px per mm of the rectified page)
  - `rectify_form(rgb: np.ndarray) -> np.ndarray` (RGB, A4 at 300 dpi = 2480×3508; raises `FormNotFound`)
  - `remove_guides(rgb: np.ndarray) -> np.ndarray` (uint8 gray; light-blue pixels → white)
  - `extract_rows(gray: np.ndarray) -> list[np.ndarray | None]` (one entry per form row; `None` when nothing was written)
  - `build.profile_from_form(slug, name, image_path: Path, prompts: list[str], consent: Consent | None, root_dir: Path) -> StyleProfile`

- [ ] **Step 1: Write failing tests (synthetic filled form, warped like a phone photo)**

```python
# tests/test_form_photo.py
import cv2
import numpy as np
import pypdfium2 as pdfium
import pytest
from PIL import Image, ImageDraw, ImageFont

from hwmimic.build import profile_from_form
from hwmimic.form.layout import ROW_COUNT, band_rect, default_prompts
from hwmimic.form.pdf import make_form_pdf
from hwmimic.intake.form_photo import FormNotFound, extract_rows, rectify_form, remove_guides
from hwmimic.profile import Consent


def _filled_photo(tmp_path, rows_written=ROW_COUNT):
    pdf = tmp_path / "form.pdf"
    make_form_pdf(pdf, "Jane", default_prompts())
    dpi = 150
    page = pdfium.PdfDocument(str(pdf))[0].render(scale=dpi / 72).to_pil().convert("RGB")
    d = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=34)
    px = dpi / 25.4
    for r in range(rows_written):
        x0, y0, _, _ = band_rect(r)
        d.text((x0 * px + 10, y0 * px + 6), f"written row {r}", fill=(20, 20, 30), font=font)
    img = np.asarray(page)
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[40, 30], [w + 10, 60], [w - 20, h + 40], [10, h - 10]])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w + 60, h + 80), borderValue=(200, 200, 200))


def test_rectify_and_extract_all_rows(tmp_path):
    rect = rectify_form(_filled_photo(tmp_path))
    assert rect.shape == (3508, 2480, 3)
    rows = extract_rows(remove_guides(rect))
    assert len(rows) == ROW_COUNT and all(r is not None for r in rows)
    assert all((r < 170).sum() > 200 for r in rows)


def test_blank_rows_are_none(tmp_path):
    rows = extract_rows(remove_guides(rectify_form(_filled_photo(tmp_path, rows_written=5))))
    assert sum(r is not None for r in rows) == 5


def test_no_markers_raises():
    with pytest.raises(FormNotFound):
        rectify_form(np.full((800, 600, 3), 255, np.uint8))


def test_profile_from_form(tmp_path):
    path = tmp_path / "photo.png"
    Image.fromarray(_filled_photo(tmp_path)).save(path)
    p = profile_from_form("jane", "Jane", path, default_prompts(), Consent("Jane", "2026-10-09", "form"), tmp_path / "profiles")
    assert len(p.lines) == ROW_COUNT and p.lines[3].text == default_prompts()[3]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_form_photo.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement `src/hwmimic/intake/form_photo.py`**

```python
"""Find the sample form in a photo/scan, flatten it, strip guides, cut out each written row."""
import cv2
import numpy as np

from hwmimic.form.layout import MARKER_IDS, MARKER_MM, PAGE_H, PAGE_W, ROW_COUNT, band_rect, marker_origin
from hwmimic.imaging import ink_mask, trim

RES = 300 / 25.4
OUT_W, OUT_H = round(PAGE_W * RES), round(PAGE_H * RES)


class FormNotFound(RuntimeError):
    pass


def rectify_form(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners, ids, _ = detector.detectMarkers(gray)
    if ids is None:
        raise FormNotFound("no form markers found")
    found = {int(i): c.reshape(4, 2) for i, c in zip(ids.flatten(), corners)}
    src, dst = [], []
    for i in MARKER_IDS:
        if i not in found:
            continue
        x, y = marker_origin(i)
        ideal = np.array([[x, y], [x + MARKER_MM, y], [x + MARKER_MM, y + MARKER_MM], [x, y + MARKER_MM]]) * RES
        src.extend(found[i])
        dst.extend(ideal)
    if len(src) < 12:
        raise FormNotFound(f"need at least 3 of 4 markers, found {len(src) // 4}")
    H, _ = cv2.findHomography(np.float32(src), np.float32(dst))
    return cv2.warpPerspective(rgb, H, (OUT_W, OUT_H), borderValue=(255, 255, 255))


def remove_guides(rgb: np.ndarray) -> np.ndarray:
    r, g, b = (rgb[..., k].astype(int) for k in range(3))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blue = (b - r > 25) & (gray > 120)
    return np.where(blue, 255, gray).astype(np.uint8)


def extract_rows(gray: np.ndarray, min_ink: int = 150) -> list[np.ndarray | None]:
    rows: list[np.ndarray | None] = []
    for row in range(ROW_COUNT):
        x0, y0, x1, y1 = band_rect(row)
        crop = gray[round((y0 - 1) * RES):round((y1 + 3) * RES), round((x0 - 1) * RES):round((x1 + 1) * RES)]
        crop = np.where(gray_border_mask(crop), 255, crop).astype(np.uint8)
        rows.append(trim(crop) if ink_mask(crop).sum() >= min_ink else None)
    return rows


def gray_border_mask(crop: np.ndarray, width: int = 6) -> np.ndarray:
    """Blank the outermost pixels, where leftover guide-box lines can sit after warping."""
    m = np.zeros(crop.shape, bool)
    m[:width], m[-width:], m[:, :width], m[:, -width:] = True, True, True, True
    return m
```

- [ ] **Step 4: Add `profile_from_form` to `src/hwmimic/build.py`**

```python
# append to src/hwmimic/build.py
import numpy as np
from PIL import Image

from hwmimic.intake.form_photo import extract_rows, rectify_form, remove_guides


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
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_form_photo.py -v`
Expected: 4 passed. If `test_rectify_and_extract_all_rows` fails on guide leftovers, inspect one row with `Image.fromarray(rows[0]).save("out/row0.png")` and widen `gray_border_mask` width or the blue threshold — do not loosen `min_ink`.

- [ ] **Step 6: Commit**

```powershell
git add src/hwmimic/intake/form_photo.py src/hwmimic/build.py tests/test_form_photo.py
git commit -m "feat: intake from photographed or scanned sample forms`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 13: Command-line interface and end-to-end write

**Files:**
- Create: `src/hwmimic/cli.py`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: everything above
- Produces: Typer `app` with commands
  - `form --name TEXT --out PATH [--local-words TEXT]`
  - `profile-from-pdf SLUG --pdf PATH --transcripts JSON_PATH --name TEXT --consent-by TEXT --consent-date TEXT [--exclude 31,32]`
  - `profile-from-form SLUG --image PATH --name TEXT --consent-by TEXT --consent-date TEXT [--local-words TEXT]`
  - `score SLUG`
  - `write --profile SLUG --text TEXT --out PATH(.svg|.pdf|.png) [--box 120x40] [--size 14] [--spacing 1.6] [--pen 0.5] [--colour #1a1a1a] [--align left] [--seed 0] [--plain] [--allow-flagged]`
  - module-level hooks `make_engine()` and `make_reader()` (tests monkeypatch these)
  - `write_text(profile, text, box, style, seed, engine, reader, allow_flagged=False) -> tuple[Block, list[LineResult]]` (raises `FlaggedLines` unless allowed)

- [ ] **Step 1: Write failing tests (fake engine/reader so no model is needed)**

```python
# tests/test_cli.py
import json
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from typer.testing import CliRunner

from hwmimic import cli
from hwmimic.profile import Consent, StyleProfile

runner = CliRunner()


class FakeEngine:
    def generate(self, ref_image, ref_text, texts, seed):
        out = []
        for t in texts:
            img = Image.new("L", (16 * len(t) + 20, 64), 255)
            ImageDraw.Draw(img).text((8, 14), t, fill=0, font=ImageFont.load_default(size=28))
            out.append(np.asarray(img))
        return out


class FakeReader:
    """Returns pre-scripted read-backs in order."""

    def __init__(self, reads):
        self.reads = list(reads)

    def read(self, images):
        return [self.reads.pop(0) for _ in images]


def _profile(tmp_path):
    p = StyleProfile.create("jane", "Jane", tmp_path / "profiles")
    for k in range(3):
        img = Image.new("L", (400, 64), 255)
        ImageDraw.Draw(img).text((8, 14), f"reference line {k}", fill=0, font=ImageFont.load_default(size=28))
        p.add_line(f"reference line {k}", np.asarray(img))
    p.consent = Consent("Jane", "2026-10-09", "test")
    p.compute_metrics()
    p.save()
    return p


def _patch(monkeypatch, tmp_path, reads):
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    monkeypatch.setattr(cli, "make_engine", lambda: FakeEngine())
    monkeypatch.setattr(cli, "make_reader", lambda: FakeReader(reads))


def test_write_svg_end_to_end(tmp_path, monkeypatch):
    _profile(tmp_path)
    _patch(monkeypatch, tmp_path, ["Dear Helen,"])
    out = tmp_path / "out.svg"
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "Dear Helen,", "--out", str(out), "--box", "100x30"])
    assert r.exit_code == 0, r.output
    root = ET.fromstring(out.read_text())
    assert root.get("width") == "100mm"


def test_write_refuses_flagged_lines(tmp_path, monkeypatch):
    _profile(tmp_path)
    _patch(monkeypatch, tmp_path, ["SS 2NA", "SS 2NA", "SS 2NA"])
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "SS9 2NA", "--out", str(tmp_path / "o.pdf")])
    assert r.exit_code == 2
    assert "flagged" in r.output.lower()


def test_write_requires_consent(tmp_path, monkeypatch):
    p = _profile(tmp_path)
    p.consent = None
    p.save()
    _patch(monkeypatch, tmp_path, ["x"])
    r = runner.invoke(cli.app, ["write", "--profile", "jane", "--text", "x", "--out", str(tmp_path / "o.png")])
    assert r.exit_code == 3


def test_form_command(tmp_path):
    out = tmp_path / "form.pdf"
    r = runner.invoke(cli.app, ["form", "--name", "Jane", "--out", str(out)])
    assert r.exit_code == 0 and out.stat().st_size > 1000


def test_profile_from_pdf_validates_counts(tmp_path, monkeypatch):
    monkeypatch.setenv("HWMIMIC_DATA", str(tmp_path))
    tr = tmp_path / "t.json"
    tr.write_text(json.dumps(["only one line"]))
    pdf = tmp_path / "blank.pdf"
    from reportlab.pdfgen import canvas
    canvas.Canvas(str(pdf)).save()
    r = runner.invoke(cli.app, ["profile-from-pdf", "x", "--pdf", str(pdf), "--transcripts", str(tr), "--name", "X",
                                "--consent-by", "X", "--consent-date", "2026-10-09"])
    assert r.exit_code != 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.\.tools\uv.exe run pytest tests/test_cli.py -v`
Expected: FAIL (`ModuleNotFoundError: hwmimic.cli`)

- [ ] **Step 3: Implement `src/hwmimic/cli.py`**

```python
"""hwmimic command line."""
import json
from pathlib import Path

import typer

from hwmimic.build import profile_from_form, profile_from_pdf
from hwmimic.config import data_dir
from hwmimic.engine.generator import Generator, LineRequest, LineResult, score_references
from hwmimic.export import to_pdf, to_png, to_svg
from hwmimic.form.layout import default_prompts
from hwmimic.form.pdf import make_form_pdf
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
                         consent_date: str = typer.Option(...), exclude: str = typer.Option("")):
    """Build a style profile from a scanned letter plus a JSON list of its line texts."""
    texts = json.loads(transcripts.read_text(encoding="utf-8"))
    skip = [int(v) for v in exclude.split(",") if v.strip()]
    p = profile_from_pdf(slug, name, pdf, texts, skip, Consent(consent_by, consent_date, str(pdf)), _profiles_root())
    typer.echo(f"profile '{p.slug}': {len(p.lines)} lines")


@app.command("profile-from-form")
def profile_from_form_cmd(slug: str, image: Path = typer.Option(...), name: str = typer.Option(...),
                          consent_by: str = typer.Option(...), consent_date: str = typer.Option(...),
                          local_words: str = typer.Option(None)):
    """Build a style profile from a photo or scan of the filled-in sample form."""
    p = profile_from_form(slug, name, image, default_prompts(local_words), Consent(consent_by, consent_date, str(image)),
                          _profiles_root())
    typer.echo(f"profile '{p.slug}': {len(p.lines)} lines")


@app.command()
def score(slug: str):
    """Score each reference line by how legibly Emuru writes from it."""
    p = StyleProfile.load(_profiles_root() / slug)
    score_references(p, make_engine(), make_reader())
    typer.echo(f"usable references: {len(p.usable_references())}/{len(p.lines)}")


@app.command()
def write(profile: str = typer.Option(...), text: str = typer.Option(...), out: Path = typer.Option(...),
          box: str = typer.Option("120x40"), size: float = typer.Option(14.0), spacing: float = typer.Option(1.6),
          pen: float = typer.Option(0.5), colour: str = typer.Option("#1a1a1a"), align: str = typer.Option("left"),
          seed: int = typer.Option(0), plain: bool = typer.Option(False, help="no natural tilt/drift"),
          allow_flagged: bool = typer.Option(False)):
    """Write TEXT in the profile's handwriting to an SVG, PDF or PNG."""
    w, h = (float(v) for v in box.lower().split("x"))
    tb, st = TextBox(w, h, align=align), Style(size, spacing, pen, colour, natural=not plain)
    p = StyleProfile.load(_profiles_root() / profile)
    try:
        block, results = write_text(p, text, tb, st, seed, make_engine(), make_reader(), allow_flagged)
    except ConsentMissing as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(3)
    except FlaggedLines as e:
        for r in e.lines:
            typer.echo(f"flagged: '{r.text}' read back as '{r.recognized}'", err=True)
        raise typer.Exit(2)
    if block.overflow:
        typer.echo("warning: text overflows the box; reduce --size or enlarge --box", err=True)
    suffix = out.suffix.lower()
    if suffix == ".svg":
        out.write_text(to_svg(block, colour), encoding="utf-8")
    elif suffix == ".png":
        to_png(block, colour).save(out)
    elif suffix == ".pdf":
        to_pdf([(block, 0.0, 0.0)], out, w, h, colour)
    else:
        raise typer.BadParameter("--out must end in .svg, .png or .pdf")
    typer.echo(f"wrote {out} ({len(results)} lines)")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.\.tools\uv.exe run pytest tests/test_cli.py -v`
Expected: 5 passed (`CliRunner` merges stderr into `output` by default in Typer ≥ 0.12; if not, assert on `r.stderr`)

- [ ] **Step 5: Real end-to-end smoke run on the GPU with a sample profile (built by the gate in Task 7)**

```powershell
New-Item -ItemType Directory -Force out | Out-Null
.\.tools\uv.exe run hwmimic write --profile chalkwell --text "Dear Helen, thank you for reading my letter." --box 120x30 --size 16 --out out\chalkwell.svg
.\.tools\uv.exe run hwmimic write --profile belfairs --text "Mrs Helen Carter`n27 Marine Parade`nLEIGH-ON-SEA`nSS9 2NA" --box 100x45 --size 14 --pen 0.6 --out out\belfairs_envelope.pdf
.\.tools\uv.exe run hwmimic write --profile belfairs --text "Thank you for your support." --out out\belfairs.png
```
Expected: three files written (or exit code 2 listing flagged lines — rerun with `--seed 1`); open them and check they look like the candidates' writing.

- [ ] **Step 6: Run the full fast suite**

Run: `.\.tools\uv.exe run pytest -v`
Expected: all non-model tests pass

- [ ] **Step 7: Commit**

```powershell
git add src/hwmimic/cli.py tests/test_cli.py
git commit -m "feat: hwmimic CLI (form, profiles, score, write)`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```

---

### Task 14: README and model provenance

**Files:**
- Create: `README.md`, `MODEL_PROVENANCE.md`

- [ ] **Step 1: Write `MODEL_PROVENANCE.md`**

```markdown
# Model provenance

| Model | Source | Licence (weights) | Training data | Use here |
|---|---|---|---|---|
| Emuru | huggingface.co/blowing-up-groundhogs/emuru (+ emuru_vae) | MIT | Synthetic font images only (Font-Square v2) | Handwriting generation |
| T5-large config, ByT5-small tokenizer | google-t5/t5-large, google/byt5-small | Apache-2.0 | n/a (config/tokenizer only) | Loaded by Emuru |
| TrOCR base handwritten | huggingface.co/microsoft/trocr-base-handwritten | MIT | Fine-tuned on IAM (research-only licence) | Read-back check only — **legal sign-off item** |

Signatures are never modelled or generated. Style profiles require a recorded consent.
```

- [ ] **Step 2: Write `README.md`**

```markdown
# hwmimic — handwriting mimicker

Generates text in a consenting candidate's handwriting (local GPU), for campaign mail.

## Setup
1. `.\.tools\uv.exe sync` (GPU PyTorch, ~2.5 GB)
2. Models live in `.models\hf` (see MODEL_PROVENANCE.md)

## Typical use
    uv run hwmimic form --name "Jane Doe" --out jane_form.pdf --local-words "Leigh-on-Sea, Chalkwell"
    uv run hwmimic profile-from-form jane --image jane_photo.jpg --name "Jane Doe" --consent-by "Jane Doe" --consent-date 2026-10-09
    uv run hwmimic score jane
    uv run hwmimic write --profile jane --text "Dear Helen," --box 100x20 --size 16 --out dear_helen.svg

Lines that fail the read-back check are refused (exit code 2) unless `--allow-flagged`.

## Tests
    uv run pytest            # fast suite
    uv run pytest -m model   # needs downloaded weights
    uv run python scripts/gate.py   # phase-0 GPU gate
```

- [ ] **Step 3: Commit**

```powershell
git add README.md MODEL_PROVENANCE.md
git commit -m "docs: README and model provenance`n`nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
```
