# Phase-0 GPU gate results

Date: 2026-10-09. GPU: RTX 2060 6 GB (Windows, no WSL2). 24 gate lines per profile, seed 0, max 3 attempts, tolerance 0.05.
Targets: >= 2 lines/s, < 5 % residual (flagged) lines.

## Verdict: FAIL on both targets (throughput ~15x-100x short, residual error ~10x over)

| batch | profile | seconds | lines/s | first-attempt ok | flagged | residual |
|---|---|---|---|---|---|---|
| 16 (results.json) | belfairs | 1274.2 | 0.019 | 12/24 | 10 | 41.7 % |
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
