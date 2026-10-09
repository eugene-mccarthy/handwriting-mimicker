# hwmimic — handwriting mimicker

Generates text in a consenting candidate's handwriting (local GPU), for campaign mail.

**Status:** the Phase-0 GPU gate currently FAILS (about 0.7 lines/s against a 2 lines/s target, with residual read-back errors above the 5 % target). Production mail-merge volume is therefore not yet validated. See [docs/gate/README.md](docs/gate/README.md).

## Setup
1. Run `./.tools/uv.exe sync` (or `uv sync` if `uv` is on PATH). This installs GPU PyTorch, about 2.5 GB.
2. Models live in `.models\hf` (see [MODEL_PROVENANCE.md](MODEL_PROVENANCE.md)).

In the commands below, `uv run hwmimic` can be replaced with `./.tools/uv.exe run hwmimic`.

## Typical use
    uv run hwmimic form --name "Jane Doe" --out jane_form.pdf --local-words "Leigh-on-Sea, Chalkwell"
    uv run hwmimic profile-from-form jane --image jane_photo.jpg --name "Jane Doe" --consent-by "Jane Doe" --consent-date 2026-10-09 --consent-evidence jane_signed_form.pdf
    uv run hwmimic score jane
    uv run hwmimic write --profile jane --text "Dear Helen," --box 100x20 --size 16 --out dear_helen.svg

`--consent-evidence` is required: the file (e.g. the signed form scan) is copied into `<profile>/consent/`. Profile commands refuse to overwrite an existing profile unless `--force` is given.

`write` accepts `--out` ending in `.svg`, `.png` or `.pdf`.

### Building a profile from an existing letter
If you already have a scanned letter in the candidate's hand, build the profile from it with `profile-from-pdf`. Supply a JSON file holding a list of the line texts, in reading order:

    uv run hwmimic profile-from-pdf jane --pdf jane_letter.pdf --transcripts jane_lines.json --name "Jane Doe" --consent-by "Jane Doe" --consent-date 2026-10-09 --consent-evidence jane_signed_form.pdf

Use `--exclude 31,32` to skip segmented line numbers that are not handwriting (for example, a printed header).

## Exit codes
- `0`: success.
- `1`: profile not found, or the profile could not be built from the input.
- `2`: one or more lines failed the read-back check and were refused (rerun with `--allow-flagged` only after reviewing them), or a bad parameter was given.
- `3`: no consent recorded for the profile.

## Tests
    uv run pytest            # fast suite
    uv run pytest -m model   # needs downloaded weights
    uv run python scripts/gate.py   # phase-0 GPU gate
