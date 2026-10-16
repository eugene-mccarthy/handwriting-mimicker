"""Recipient spreadsheets for mail merge: read the CSV, work out which column is which,
turn each row into the text to write, and find problems before any handwriting is generated."""
import csv
import io
import json
import re

from hwmimic.layout import format_address, wrap_text

PLACEHOLDER = re.compile(r"{{\s*([^{}]+?)\s*}}")
UK_POSTCODE = re.compile(r"^[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}$", re.I)
ADDRESS_LINE = re.compile(r"(address|addr|addressline|street|line|locality|dependentlocality)\d*")
SECONDS_PER_LINE = (1.25, 2.5)  # RTX 2060: writing, read-back and retries (docs/gate)


def read_csv(data: bytes) -> tuple[list[str], list[dict]]:
    """Column names and rows. Excel's plain "CSV" is Windows-1252 rather than UTF-8."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    return [h for h in reader.fieldnames or [] if h and h.strip()], rows


def _norm(header: str) -> str:
    return re.sub(r"[^a-z0-9]", "", header.lower())


def guess_columns(headers: list[str]) -> dict:
    by: dict[str, str] = {}
    for h in headers:
        by.setdefault(_norm(h), h)
    pick = lambda *keys: next((by[k] for k in keys if k in by), None)  # noqa: E731
    whole = pick("name", "fullname", "recipient", "recipientname", "addressee", "contactname")
    parts = [pick("title", "salutation", "prefix", "honorific"),
             pick("firstname", "forename", "forenames", "givenname", "first"),
             pick("surname", "lastname", "familyname", "last")]
    town, postcode = pick("town", "posttown", "city"), pick("postcode", "postalcode", "zip", "zipcode")
    address = [h for h in headers if ADDRESS_LINE.fullmatch(_norm(h)) and h not in (town, postcode)]
    return {"name": [whole] if whole else [c for c in parts if c], "address": address, "town": town, "postcode": postcode}


def parse_mapping(raw: str, headers: list[str]) -> dict:
    """The user's column choices (JSON), or a guess when they haven't made any."""
    if not raw.strip():
        return guess_columns(headers)
    m = json.loads(raw)
    if not isinstance(m, dict):
        raise ValueError("column choices must be an object")
    return {"name": [c for c in m.get("name") or [] if c], "address": [c for c in m.get("address") or [] if c],
            "town": m.get("town") or None, "postcode": m.get("postcode") or None}


def _column_for(key: str, headers: list[str]) -> str | None:
    """Exact column name, else a loose match: {{first_name}} finds "First Name"."""
    return key if key in headers else next((h for h in headers if _norm(h) == _norm(key)), None)


def _val(row: dict, col: str | None) -> str:
    return (row.get(col) or "").strip() if col else ""


def piece_text(mode: str, template: str, mapping: dict, row: dict, headers: list[str]) -> str:
    if mode == "letter":  # browsers send form text with \r\n line ends
        return PLACEHOLDER.sub(lambda m: _val(row, _column_for(m.group(1), headers)), template.replace("\r\n", "\n"))
    name = " ".join(v for v in (_val(row, c) for c in mapping["name"]) if v)
    lines = format_address([name], [_val(row, c) for c in mapping["address"]],
                           _val(row, mapping["town"]), _val(row, mapping["postcode"]))
    return "\n".join(line for line in lines if line)


def _some(items: list[str], what: str) -> str:
    shown = ", ".join(items[:8]) + (", …" if len(items) > 8 else "")
    return f"{len(items)} rows have {what} (rows {shown})." if len(items) > 1 else f"1 row has {what} (row {shown})."


def check(mode: str, template: str, mapping: dict, rows: list[dict], headers: list[str]) -> tuple[list[str], list[str]]:
    """(errors that stop the run, warnings worth a look). Rows count from 1 = first recipient."""
    errors, warnings = [], []
    if not rows:
        errors.append("The spreadsheet has no recipient rows.")
    if mode == "letter":
        keys = sorted(set(PLACEHOLDER.findall(template)))
        if not template.strip():
            errors.append("Write the note, using {{column}} wherever each recipient's details go.")
        missing = [k for k in keys if not _column_for(k, headers)]
        if missing:
            errors.append(f"The spreadsheet has no column(s): {', '.join(missing)}.")
        for col in filter(None, (_column_for(k, headers) for k in keys)):
            empty = [str(i) for i, r in enumerate(rows, 1) if not _val(r, col)]
            if empty:
                warnings.append(_some(empty, f"an empty '{col}'"))
        return errors, warnings
    used = [*mapping["name"], *mapping["address"], mapping["town"], mapping["postcode"]]
    errors += [f"The spreadsheet has no column called '{c}'." for c in used if c and c not in headers]
    if not mapping["postcode"]:
        errors.append("Choose the column that holds the postcode.")
    if not mapping["address"]:
        errors.append("Choose at least one address-line column.")
    if errors:
        return errors, warnings
    if not mapping["name"]:
        warnings.append("No name column is chosen, so the envelopes will have no name on them.")
    if not mapping["town"]:
        warnings.append("No post town column is chosen: make sure the town is in one of the address lines.")
    gaps = {"no name": mapping["name"], "no address": mapping["address"], "no post town": [mapping["town"]] if mapping["town"] else []}
    for what, cols in gaps.items():
        nums = [str(i) for i, r in enumerate(rows, 1) if cols and not any(_val(r, c) for c in cols)]
        if nums:
            warnings.append(_some(nums, what))
    pcs = [(i, _val(r, mapping["postcode"])) for i, r in enumerate(rows, 1)]
    if nums := [str(i) for i, pc in pcs if not pc]:
        warnings.append(_some(nums, "no postcode"))
    if odd := [f"{i}: {pc}" for i, pc in pcs if pc and not UK_POSTCODE.match(pc)]:
        warnings.append(_some(odd, "a postcode that doesn't look right"))
    return errors, warnings


def lines_per_piece(texts: list[str], max_chars: int | None = None) -> float:
    """Average handwritten lines per piece (wrapped to the box when the writer's hand is known)."""
    counts = [sum(1 for t in (wrap_text(x, max_chars) if max_chars else x.split("\n")) if t.strip()) for x in texts]
    return sum(counts) / len(counts) if counts else 0.0
