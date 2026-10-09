# Handwriting Mimicker — Design Spec

Date: 2026-10-09
Status: approved in conversation (sections 1–3 explicitly; remaining sections under the user's "go ahead, stop asking")

## 1. Purpose

Generate new text in a specific person's handwriting, learned from a short paper sample, for UK political campaign mail:
handwritten-looking envelope addresses and personalised lines or whole letters inside, in the candidate's own hand, with their consent.

Success criteria:

- The candidate recognises the output as their handwriting.
- Output looks naturally handwritten: no two instances of a word identical, letters interact with neighbours.
- Every printed line says exactly what it should (addresses verified by machine read-back).
- Outputs: SVG (Canva), vector PDF (mailing house), PNG.
- A 2,000–20,000-piece mailing can be produced on the team's local GPU workstation overnight.

Non-goals (v1): signatures (never generated), hosted multi-user service, pen-plotter output, languages other than English,
live pen-stroke animation.

## 2. Key decisions and evidence

| Decision | Choice | Why |
|---|---|---|
| Operating model | Local web app + CLI on one Windows GPU workstation (RTX 2060 6 GB) | User choice; voter data never leaves the machine |
| Generator | **Emuru** (aimagelab, CVPR 2025; HF `blowing-up-groundhogs/emuru`) | Bake-off on two real candidate letters (see `spike-results/index.html`): clearly best likeness zero-shot from one line; MIT weights trained only on synthetic fonts (cleanest provenance found) |
| Rejected | Graves RNN (X-rayLaser MIT weights), DiffusionPen, Luhman stroke diffusion, glyph-reuse tools | Priming with real scans unstable, fine-tuning collapsed; partial likeness; misspellings; user rejected letter-reuse |
| Sample capture | One A4 printed form, ~10 min, phone photo or scan | User choice |
| Vector output | Raster line → iso-contour outlines (filled paths) | Canva requires filled shapes; contour threshold doubles as pen thickness (validated in spike) |

Known Emuru limitations the design must handle (all observed in the spike):

1. Drops or garbles characters in roughly 1 in 4 lines (often digits) → mandatory read-back check + retry.
2. Deterministic for a given (reference line, text) → variety comes from rotating reference lines.
3. Output is 64 px high raster → vectorise and smooth; fine detail is capped.
4. Slow: ~1.5–2 min/line on CPU; HF generate loop recomputes the whole sequence each step → GPU + KV-cache + batching.

## 3. Architecture

Python 3.11 package `hwmimic` (uv-managed env on D:), PyTorch with CUDA, FastAPI Studio served on localhost. No Linux/WSL dependency.

```
Form photo/scan → [flatten, split lines, match known text, review] → StyleProfile
Text + StyleProfile + Settings → [wrap → Emuru per line (rotating reference) → read back, retry] → [vectorise, thickness, size, layout] → SVG / PDF / PNG
Template + recipients CSV → [mail merge job on GPU] → print-ready PDFs (input order) + manifest + QA report
```

### Units (each independently testable)

| Module | Responsibility | Depends on |
|---|---|---|
| `hwmimic.form` | Generate the sample-form PDF (rows of prompt text, dropout-colour guide bands, ArUco corner markers, consent block) | reportlab |
| `hwmimic.intake` | Photo/scan → flattened page → guide removal → line images (line-centre peaks + connected-component assignment) → match to form text → `LineSample`s | opencv, numpy, scipy |
| `hwmimic.profile` | `StyleProfile` on disk: line images + texts, consent record, measured metrics (letter height, width per char), reference-line quality scores | intake |
| `hwmimic.engine.emuru` | Load Emuru; batched, KV-cached generation of line images from (reference image, reference text, target text, seed) | torch, transformers, diffusers |
| `hwmimic.engine.readback` | Recognise a generated line image; compare to target with field-specific strictness | TrOCR (transformers) |
| `hwmimic.engine.generator` | Orchestrates: choose reference lines, batch, read back, retry ≤3 with other references, flag failures; deterministic seeding | emuru, readback, profile |
| `hwmimic.layout` | Wrap text into lines (width estimate from profile), size in pt → mm, alignment, line spacing, natural tilt/drift, overflow handling, Royal Mail address formatting | — |
| `hwmimic.render` | Raster line → filled outline paths (upscale, blur, iso-contour, closed-contour simplification); thickness, colour; compose a block; write SVG / PDF (optionally over a background PDF) / PNG | skimage, reportlab, pypdf, pillow |
| `hwmimic.merge` | Templates, recipient CSV mapping, variant pools, job runner (resumable), chunked PDFs, manifest, QA report, purge | generator, layout, render |
| `hwmimic.cli` / `hwmimic.web` | Typer CLI; FastAPI + vanilla-JS Studio | all |

Engine interface (`Generator.generate_lines(profile, lines, settings, seed) -> list[LineResult]`) is the seam where a future
fine-tuned or different model plugs in.

## 4. Sample capture and style profile

Form (A4, generated per candidate): ~12 rows, each a printed prompt above a light-blue guide band; content covers all lower/upper-case letters,
digits and common punctuation, a Royal-Mail-style address block (post town and postcode in capitals), "Dear …,", sign-offs,
and an optional row of local place names. Consent statement + signature + date at the bottom (excluded from style material).

Intake: detect corner markers (fallback: largest page quadrilateral) → perspective-correct → remove guide colour by HSV threshold →
segment lines (method validated on both sample letters: 54/54 and 31/31 lines) → attach each row's known text.
Free-form samples (e.g. an existing letter) use the same path with staff-entered or suggested text.

Review screen: every line crop with its text; staff can edit text, exclude a line, add lines. Profile cannot generate until consent is recorded.

Reference-line scoring: at profile build, generate a short test phrase from each reference line, read it back, and store a score;
rotation draws only from lines above a threshold (spike: one Chalkwell reference produced "lettter").

Storage: `data/profiles/<slug>/` with `profile.json`, `lines/*.png`, `consent/`, `scores.json`.

## 5. Generation and checking

- Wrapping: estimate line width from the profile's width-per-character; target 25–60 characters per line; regenerate only lines that overflow after measuring.
- Emuru inputs: reference line image resized to 64 px high, its transcript, target text. Outputs cropped at Emuru's end-of-line detection.
- Speed work: past-key-value caching in the T5 decoder loop, encoder run once, batch across lines and pieces, fp32 on GPU (6 GB fits ~3 GB weights).
- Read-back: TrOCR on each line. Strictness by field: postcodes, house numbers and names must match exactly (case-insensitive); general text allows a small character error rate (default ≤ 5%).
- Retry: up to 3 attempts with different reference lines/seeds; still failing → `flagged` for human review; flagged items are never exported to print.
- Determinism: every output records (profile version, reference line id, seed, settings) so it can be regenerated exactly.
- Unsupported characters: anything Emuru renders poorly (found during the gate) is reported up front in the Studio, never silently dropped.

## 6. Layout, rendering, controls

Controls: text box (mm/pt, alignment, vertical alignment, shrink-to-fit with minimum size), size in pt (letter height comparable to a font of that size),
line spacing, pen thickness (contour threshold + outline offset), ink colour (presets, hex, CMYK), neatness (prefer best-scoring references, stricter read-back),
new variation (re-roll references/seed), natural layout (per-line tilt and baseline drift, margin wobble). No pen-speed animation; preview fades lines in.

Rendering: per line, upscale ×4, light blur, sub-pixel iso-contour, closed-contour simplification, even-odd filled paths; lines placed on baselines inside the box.

Export:

- SVG — filled outlines only, physical size in mm, < 3 MB.
- PDF — vector at exact size; optional overlay on a background PDF page (pypdf); optional CMYK fill.
- PNG — transparent, 300 dpi default.

## 7. Studio (local web app)

FastAPI backend, vanilla JS front end, opened in the browser on this PC.

- **Write**: text input, profile picker, the controls above, live preview, regenerate, export SVG/PDF/PNG.
- **Profiles**: create (details + consent) → download personalised form → upload photo/scan → automatic intake → line review → reference scoring → evaluation sheet (sample outputs vs real lines) → candidate sign-off PDF.
- **Templates**: page size presets (DL, C5, C6 envelopes with Royal Mail address-zone guides; A4/A5 letters), optional background PDF/PNG from Canva, draw handwriting boxes, set block text with `{{fields}}` and per-block settings.
- **Mail merge**: choose template + profile + CSV, map columns, preview 10 random pieces, pre-flight checklist (imprint on artwork, proof approved, postal service), run, review flagged pieces, download outputs, purge.

## 8. Mail merge

- Recipient CSV → fields; address block formatter follows Royal Mail guidance (left-aligned, no trailing punctuation, post town and postcode in capitals, postcode on its own last line, ≤ 2 name lines).
- Lines containing recipient data are always generated fresh. Fixed body lines come from a variant pool (default 20 per line, mixed randomly per piece); "fully unique" mode generates everything fresh when compute allows.
- Job runner: resumable (state on disk), deterministic per (job seed, row), GPU-batched across pieces.
- Output: chunked PDFs (default 500 pieces per file) in input order (preserves Royal Mail walk/street sort), envelopes and letters as separate files in the same order; `manifest.csv` (sequence, recipient id, file, page, QA status); QA report listing flagged pieces.
- Purge command deletes a campaign's recipient data and outputs.

## 9. Data protection, consent, compliance

- All processing local; recipient data stored only under `data/campaigns/<slug>/`, never written to logs; purge after the campaign.
- Style profiles require a consent record (signed form scan). Signatures are never modelled or generated.
- Imprint ("Promoted by … Printed by …") is the artwork's responsibility; the mail-merge pre-flight asks for confirmation.
- Royal Mail: handwriting-style addresses risk surcharges on discounted Mailmark mail; Candidate Mail artwork needs Royal Mail approval per version. The tool supports legible address formatting and ordered output; the postal route is an operational decision.
- Model provenance documented in `MODEL_PROVENANCE.md`: Emuru (MIT, synthetic training data); TrOCR (MIT, trained on research-licensed IAM — legal sign-off item for the user).

## 10. Phases

0. **GPU gate** — install CUDA PyTorch; port Emuru generation into `hwmimic.engine.emuru` with KV cache + batching; read-back checker; benchmark on the RTX 2060 with both sample profiles.
   Go/no-go: ≥ 2 lines/s batched, and < 5 % of lines still wrong after 3 retries. Miss → cloud GPU for big runs and/or larger variant pools (decision with user).
1. **Engine + CLI** — form, intake, profile, generator, layout, render/export; `hwmimic write` end to end.
2. **Studio** — Write page and profile builder.
3. **Templates + mail merge.**
Later: per-candidate Emuru fine-tuning (closer likeness, fewer errors); higher-resolution generation.

Each phase gets its own implementation plan; the first plan covers phases 0–1.

## 11. Testing

- Unit: intake segmentation (golden line counts on the two sample letters), form layout, layout wrapping/sizing/alignment, address formatter, contour simplification (closed contours), SVG/PDF validity (parse back, filled paths only, physical size), template parsing, merge ordering and resume (with a fake generator), read-back strictness rules (with a fake recogniser).
- Engine: KV-cached generation matches the original Emuru loop output on fixed inputs (numerical tolerance); determinism for fixed seed/reference.
- Integration: `hwmimic write` from a profile built from the sample PDFs → SVG/PDF/PNG.
- Quality: per-profile evaluation sheet; gate metrics (lines/s, residual error rate); candidate sign-off.

## 12. Risks

| Risk | Mitigation |
|---|---|
| Emuru too slow on RTX 2060 even with caching | Phase 0 gate; variant pools; cloud GPU burst |
| Residual character errors | Read-back + retry + human review queue; never print unchecked |
| 64 px output looks soft in print | Vector smoothing; later higher-res VAE or super-resolution |
| Likeness varies by reference line | Reference scoring; later per-candidate fine-tuning |
| TrOCR provenance (IAM) | Documented for legal sign-off; swappable recogniser interface |
| Slow, flaky internet for model downloads | Resumable downloads, local model cache on D: |
| Royal Mail rejects handwriting-style addresses on some services | Operational decision; legible formatting; window-envelope fallback |
