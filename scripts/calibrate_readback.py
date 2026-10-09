"""Calibrate the read-back checker on real reference handwriting (true text known).

Usage: uv run python scripts/calibrate_readback.py
Writes docs/gate/readback_calibration.json.
"""
import json
import statistics

import numpy as np

from hwmimic.config import PROJECT_ROOT, data_dir
from hwmimic.engine.readback import TrOCRReader, cer, matches, needs_strict
from hwmimic.profile import StyleProfile

TOLERANCES = [0.05, 0.10, 0.15, 0.20]


def norm(s: str) -> str:
    return " ".join(s.split()).lower()


def main() -> None:
    reader = TrOCRReader(batch_size=8)
    report = {}
    for pdir in sorted(p for p in (data_dir() / "profiles").iterdir() if (p / "profile.json").exists()):
        profile = StyleProfile.load(pdir)
        lines = [s for s in profile.lines if not s.excluded]
        reads = reader.read([profile.load_image(s) for s in lines])
        cers = [cer(norm(s.text), norm(r)) for s, r in zip(lines, reads)]
        digit = [(s, r) for s, r in zip(lines, reads) if needs_strict(s.text)]
        report[profile.slug] = {
            "n": len(lines),
            "cer_mean": round(float(np.mean(cers)), 4),
            "cer_median": round(float(np.median(cers)), 4),
            "cer_p90": round(float(np.percentile(cers, 90)), 4),
            "cer_p95": round(float(np.percentile(cers, 95)), 4),
            "pass_lenient": {str(t): round(statistics.mean(
                matches(s.text, r, False, t) for s, r in zip(lines, reads)), 4) for t in TOLERANCES},
            "digit_lines": len(digit),
            "digit_strict_pass": round(statistics.mean(matches(s.text, r, True) for s, r in digit), 4) if digit else None,
        }
        print(profile.slug, json.dumps(report[profile.slug]))
    out = PROJECT_ROOT / "docs/gate/readback_calibration.json"
    out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
