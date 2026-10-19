# hwmimic — handwriting mimicker

Generates text in a chosen handwriting "font" (learned from a sample of someone's handwriting, on the local GPU), for campaign mail.

**Status:** the Phase-0 GPU gate currently FAILS (about 0.7 lines/s against a 2 lines/s target, with residual read-back errors above the 5 % target). Production mail-merge volume is therefore not yet validated. See [docs/gate/README.md](docs/gate/README.md).

## Setup
1. Run `./.tools/uv.exe sync` (or `uv sync` if `uv` is on PATH). This installs GPU PyTorch, about 2.5 GB.
2. Models live in `.models\hf` (see [MODEL_PROVENANCE.md](MODEL_PROVENANCE.md)).

In the commands below, `uv run hwmimic` can be replaced with `./.tools/uv.exe run hwmimic`.

## Handwriting Studio (web app)
    uv run hwmimic studio

This opens http://127.0.0.1:8770 in the browser. Everything runs on this computer.
- **Fonts**: make a handwriting font from a printed sample sheet, or from a scanned letter (each line is read automatically for you to correct), and check which sample lines copy best.
- **Write** and **Envelope**: write a note or a Royal Mail–formatted address in the chosen font. Drag the text box to size against millimetre rulers, adjust the look live, rewrite only the lines that fail the spelling check, and download PDF, SVG or PNG.
- **Mail merge**: choose a recipients CSV and check the column matches, the first pieces and any problems. Try the first 3, then produce them all. **Stop** keeps the pieces already written.

## Typical use (command line)
    uv run hwmimic form --name "Jane Doe" --out jane_form.pdf --local-words "Leigh-on-Sea, Chalkwell"
    uv run hwmimic profile-from-form jane --image jane_photo.jpg --name "Jane Doe"
    uv run hwmimic score jane
    uv run hwmimic write --profile jane --text "Dear Helen," --box 100x20 --size 16 --out dear_helen.svg

Profile commands can optionally record consent with `--consent-by`, `--consent-date` and `--consent-evidence` (the evidence file is copied into `<profile>/consent/`); nothing requires it. Profile commands refuse to overwrite an existing profile unless `--force` is given.

`write` accepts `--out` ending in `.svg`, `.png` or `.pdf`.

### Building a profile from an existing letter
If you already have a scanned letter in the writer's hand, build the profile from it with `profile-from-pdf`. `--pdf` also accepts a JPG or PNG photo or scan of a single page. Give `--pdf` more than once to build one profile from several letters: more lines in the hand give the engine more to imitate. The JSON then lists every letter's lines, letter by letter in the same order, and `--exclude` counts lines the same way. Supply a JSON file holding a list of the line texts, in reading order:

    uv run hwmimic profile-from-pdf jane --pdf jane_letter.pdf --transcripts jane_lines.json --name "Jane Doe"

Use `--exclude 31,32` to skip segmented line numbers that are not handwriting (for example, a printed header).

When a letter is cut into lines, writing from the line above or below that hangs onto a line (a neighbour's "g", say) is wiped from its sample, and samples whose letters still come out small at the engine's 64 px are not copied from: the lines written from them come out small, and print thin and broken once enlarged. Fonts built before this can be cleaned with `clean-samples` (all fonts, or the ones named). Each sample's first version is kept in `<profile>/lines-original/`, so cleaning again changes nothing.

    uv run hwmimic clean-samples stu3

## Exit codes
- `0`: success.
- `1`: profile not found, or the profile could not be built from the input.
- `2`: one or more lines failed the read-back check and were refused (rerun with `--allow-flagged` only after reviewing them), or a bad parameter was given.

## Tests
    uv run pytest            # fast suite
    uv run pytest -m model   # needs downloaded weights
    uv run python scripts/gate.py   # phase-0 GPU gate
