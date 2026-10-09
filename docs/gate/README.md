# Phase-0 GPU gate results

Date: 2026-10-09. GPU: RTX 2060 6 GB (Windows, no WSL2). 24 gate lines per profile, seed 0, max 3 attempts, tolerance 0.10 (v2, calibrated; v1 used 0.05).
Targets: >= 2 lines/s, < 5 % residual (flagged) lines.

## v1 verdict (uncalibrated checker; superseded, see "v2 (calibrated checker)" below): FAIL on both targets (throughput ~15x-100x short, residual error ~10x over)

| batch | profile | seconds | lines/s | first-attempt ok | flagged | residual |
|---|---|---|---|---|---|---|
| 16 (results_bs16.json) | belfairs | 1274.2 | 0.019 | 12/24 | 10 | 41.7 % |
| 16 | chalkwell | 843.0 | 0.028 | 0/24 | 12 | 50.0 % |
| 8 (results_bs8.json) | belfairs | 149.1 | 0.161 | 8/24 | 11 | 45.8 % |
| 8 | chalkwell | 175.1 | 0.137 | 3/24 | 12 | 50.0 % |
| 4 (results_bs4.json, extra) | belfairs | 71.0 | 0.338 | 7/24 | 12 | 50.0 % |
| 4 | chalkwell | 73.3 | 0.328 | 6/24 | 11 | 45.8 % |

bs16 did not OOM but was pathologically slow. bs32 was not run (bs16 already degrades; larger is not expected to help). Reference scoring was cached (belfairs 53/54 usable, chalkwell 31/31). Smaller batches were faster, so throughput is memory-bound, not compute-bound. Best measured: 0.34 lines/s (bs4).
Note: first_attempt_ok counts only lines that passed on attempt 1; flagged = failed all 3 attempts.

## Timing split (belfairs, one batch, warm)

| n | engine.generate | reader.read | peak CUDA alloc |
|---|---|---|---|
| 4 | 2.81 s | 0.83 s | 4.06 GiB |
| 8 | 5.17 s | 1.75 s | 4.27 GiB |
| 16 | 5.71 s | 29.85 s | 4.63 GiB |

Generation is ~0.35-0.7 s/line even at its best (bs16: 2.8 lines/s for generation alone, but bs4/8 give ~1.4-1.5 lines/s alone). The TrOCR read step collapses at batch 16 (30 s vs 1.75 s at 8), which explains the bs16 gate time; likely VRAM exhaustion spilling to shared system memory (driver paging), not verified. Suggest the reader use a smaller fixed batch (<= 8) independent of the generation batch.

## Contact sheets (docs/gate/*.png, git-ignored; bs16_*, bs8_*, plus latest *_contact.png)

- Likeness: both writers are recognisable. Belfairs: rounded, spaced, mixed upper/lower; Chalkwell: heavier, sloped print-cursive. Style transfer is convincing on lowercase words; ALL-CAPS lines (LEIGH-ON-SEA) drift toward a generic print style, and some Belfairs lines come out as a thin, pale, different hand (e.g. "Mrs Helen Carter", "WESTCLIFF-ON-SEA").
- Recurring errors: (1) trailing characters/words dropped at end of long lines ("...get in touch any", "...green spaces" lacks full stop, "Thanks again for your support" lacks full stop); (2) digits and postcodes in UK format ("SS9 2NA" -> "SS NA", "SS9 1AP" -> "SS? 1AP"/garbled, "SS1 2EF" last letter truncated); (3) first character glitches ("W" in "With" -> "\ith", "M" in "Mrs" fragmented); (4) punctuation (comma/full stop replaced by a dot or lost); (5) "Dear X," and "Mr & Mrs" lines fail repeatedly, probably strict matching on punctuation/ampersand; (6) letter confusion in repeated letters ("Whitfield" -> "Whitfield ," etc.).
- Many flagged lines look visually acceptable apart from punctuation; the strict/lenient read-back and the TrOCR reader (trocr-base-handwritten) may also be over-rejecting. Worth inspecting the `recognized` strings before concluding the engine is at fault. Chalkwell first-attempt success of 0/24 at bs16 is odd and suggests a systematic mismatch (e.g. punctuation spacing) rather than pure engine failure.

## Fallbacks (from spec)
Cloud GPU for large runs; larger variant pools to raise first-attempt yield; fix reader batching; review strictness rules.

## v2 (calibrated checker)

Changes: TrOCR reader now fp16 on CUDA, greedy decoding (num_beams=1), fixed reader batch 8 independent of engine batch; strict (digit) lines compare after mapping confusable characters (O/0, I/l/1/|, S/5, Z/2, B/8, G/6) with whitespace removed and upper-cased (missing/extra characters still fail); lenient tolerance chosen from real-handwriting calibration.

### Calibration (scripts/calibrate_readback.py, docs/gate/readback_calibration.json): TrOCR on real reference lines

| profile | n | CER mean | median | p90 | p95 | pass @0.05 | @0.10 | @0.15 | @0.20 | digit lines strict pass |
|---|---|---|---|---|---|---|---|---|---|---|
| belfairs | 54 | 0.042 | 0.022 | 0.063 | 0.135 | 83.3 % | 94.4 % | 94.4 % | 94.4 % | 2/2 |
| chalkwell | 31 | 0.029 | 0.020 | 0.064 | 0.083 | 74.2 % | 96.8 % | 96.8 % | 100 % | no digit lines |

Chosen lenient tolerance: **0.10** (smallest t with >= 90 % real-line pass in both profiles; was 0.05). Strict mode has little real-hand digit data (2 lines), so its calibration is weak.

### Gate v2 (24 lines/profile, seed 0, 3 attempts, tolerance 0.10, reader batch 8)

| engine batch | profile | seconds | lines/s | first-attempt ok | flagged | residual |
|---|---|---|---|---|---|---|
| 8 (results_v2_bs8.json, copied to results.json) | belfairs | 33.8 | 0.711 | 9/24 | 5 | 20.8 % |
| 8 | chalkwell | 34.5 | 0.695 | 10/24 | 13 | 54.2 % |
| 16 (results_v2_bs16.json) | belfairs | 241.9 | 0.099 | 13/24 | 4 | 16.7 % |
| 16 | chalkwell | 390.2 | 0.062 | 2/24 | 6 | 25.0 % |

Verdict: still FAIL both targets (>= 2 lines/s, < 5 % residual). Throughput at bs8 improved ~4.4-5.1x over v1 bs8 (0.16/0.14 -> 0.71/0.70 lines/s) and ~2x over the best v1 result (0.34 lines/s at bs4) but bs16 is still pathologically slow (memory-bound). bs8 chosen for results.json as the only usable throughput.

### Manual inspection of bs8 contact sheets (final attempt per line)

- belfairs: 5 flagged; 0 clearly wrong (all five, including SS9 2NA, SS0 7JE, Mr & Mrs Jones, 4 Chalkwell Avenue, Dear Mr Whitfield, are legible and correct; the "9" in SS9 is drawn hook-like). The checker still over-rejects this hand on digit lines. 3 unflagged lines have real defects the checker missed: "I would honoured" (word "be" missing), "SS? 1AP" (9 glyph truncated), "52a Leish Hill".
- chalkwell: 13 flagged; about 8 genuinely wrong (Dear Helen, 27 / Marine Parade, LEIGH-ON-SEA, Mr David Okafor, on on Thursday, Clalkwell Avenue, SOUTHEND-ON-SEA, With best wishes), 1 marginal (118 with faint 1s), 4 correct but rejected (SS9 2NA, Ms Aoife Brennan, SS9 1AP, Dear Mr Whitfield). Chalkwell short lines (LEIGH-ON-SEA, SOUTHEND-ON-SEA, on Thursday) show text bleed from the reference line ("En many of LE...") - an engine issue with short targets, not a checker issue.
- Real engine error (genuinely wrong lines / all 24, counting flagged-wrong plus defects the checker let through): belfairs ~3/24 = 12.5 % (0 flagged-wrong + "I would honoured", "SS? 1AP", "52a Leish Hill"); chalkwell ~8-9/24 = 33-38 % (8 wrong + 1 marginal among flagged; no further missed defects visible on its sheet). Flagged rates were 20.8 % and 54.2 %. Both are far above the 5 % target.

### Caveat on the 0.10 tolerance
0.10 was chosen for recall on real reference lines only (>= 90 % of genuine handwriting passes). It trades false rejects for missed defects: e.g. "I would honoured to have your vote" (missing "be") passes at CER 0.079. It is now the global default (`matches` and `Generator`), so it also applies to print runs; a missed word on a 40-character line can ship. Tighten it, or add a word-level check, before production use.

## Gate profiles and consent
`scripts/gate.py` builds its benchmark profiles as `gate-belfairs` and `gate-chalkwell` with NO consent record, so
`hwmimic write --profile gate-belfairs` is refused (exit 3). Earlier runs created `data/profiles/belfairs` and
`data/profiles/chalkwell` with a placeholder consent record; the gate no longer creates or uses them. Delete those two
folders yourself (they are not removed automatically) so they cannot be used to write real mail.
