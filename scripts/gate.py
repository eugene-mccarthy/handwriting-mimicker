"""Phase-0 gate: throughput and residual error rate of Emuru + read-back on this GPU.

Usage: uv run python scripts/gate.py [--batch-size 16] [--reader-batch 8] [--lines 40] [--out results.json]
Writes docs/gate/<out> (default results.json) and a contact sheet PNG per profile named <profile>_<out stem>_contact.png.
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
from hwmimic.profile import StyleProfile

GATE_LINES = [
    "Dear Helen,", "Mrs Helen Carter", "27 Marine Parade", "LEIGH-ON-SEA", "SS9 2NA",
    "Thank you for reading my letter.", "Mr David Okafor", "Flat 3, 118 London Road", "WESTCLIFF-ON-SEA", "SS0 7JE",
    "I would be honoured to have your vote", "on Thursday. Please get in touch any time.", "Dear Priya and Sam,", "Mr & Mrs Jones",
    "4 Chalkwell Avenue", "SOUTHEND-ON-SEA", "SS1 2EF", "With best wishes,", "We need to protect our green spaces.",
    "Ms Aoife Brennan", "52a Leigh Hill", "SS9 1AP", "Thanks again for your support.", "Dear Mr Whitfield,",
]


def ensure_profiles() -> list[StyleProfile]:
    """Benchmark profiles from published sample letters. They carry NO consent record (consent=None) and are
    named gate-*, so `hwmimic write` refuses them (exit 3); the gate drives Generator directly."""
    fx = json.loads((PROJECT_ROOT / "tests/fixtures/sample_letters.json").read_text(encoding="utf-8"))
    root = data_dir() / "profiles"
    out = []
    for key, f in fx.items():
        slug = f"gate-{key}"
        if (root / slug / "profile.json").exists():
            out.append(StyleProfile.load(root / slug))
            continue
        out.append(profile_from_pdf(slug, f["name"], PROJECT_ROOT / f["pdf"], f["lines"], f["exclude"],
                                    None, root))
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
    ap.add_argument("--reader-batch", type=int, default=8)
    ap.add_argument("--out", default="results.json", help="results file name under docs/gate")
    ap.add_argument("--lines", type=int, default=len(GATE_LINES))
    args = ap.parse_args()
    out_dir = PROJECT_ROOT / "docs/gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    engine, reader = EmuruEngine(), TrOCRReader(batch_size=args.reader_batch)
    report = {"batch_size": args.batch_size, "reader_batch": args.reader_batch, "profiles": {}}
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
        contact_sheet(res, out_dir / f"{profile.slug}_{Path(args.out).stem}_contact.png")
    lps = min(p["lines_per_second"] for p in report["profiles"].values())
    err = max(p["residual_error_rate"] for p in report["profiles"].values())
    report["gate"] = {"lines_per_second_min": lps, "residual_error_max": err, "pass": lps >= 2.0 and err < 0.05}
    (out_dir / args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
