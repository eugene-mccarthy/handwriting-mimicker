"""Place generated handwriting lines inside a text box, in millimetres."""
import math
import random
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize

from hwmimic.imaging import ink_band, ink_mask
from hwmimic.render.refine import finish, strengthen
from hwmimic.render.vector import pen_level, roughen, trace_outlines

PT_MM = 25.4 / 72
BODY_PER_EM = 0.5  # letter body (x-height) as a fraction of the point size
ENGINE_LINE_PX = 1024  # Emuru writes at most 128 latent columns x 8 px per line
ENGINE_FILL = 0.8  # generated hands run wider than the reference estimate; leave headroom
# A line a touch wider than the box is narrowed to fit rather than the whole text rewrapped:
# a hand's lines already vary about +-8% in width per character, so 7% doesn't show.
FIT_SQUEEZE = 1.07
MAX_WIDEN_PX = 2.5  # most a line's pen is thickened or thinned to reach the chosen width
# Pen width as a fraction of the letter-body height: at the thinnest pen, plus what the
# boldest adds. The default (0.5) draws about 0.6-0.7 mm at 14 pt.
PEN_BODY = (0.12, 0.24)
# Written lines run wider for their letter size than the sample sheet they learn from
# (about 1.1-1.4x by font). Until a font has learned its own ratio, assume this much.
GENERATED_WIDER = 1.25
# A line that falls short of the box (written lines vary about +-8% in width, and a wrap
# can't know by how much) is stretched to the edge, unless it ends its paragraph: its
# letters widen a touch, and what's still missing goes into the gaps between words.
FILL_MARGIN = 0.8  # mm kept clear of the box's right edge, for a line's natural drift
FILL_WIDEN = 1.04  # most a line's letters are widened by
FILL_GAP = 0.6  # most a gap between words is lengthened by, as a fraction of itself
GAP_BODY = 0.3  # a gap in the ink wider than this fraction of the letter body is between words
# How rough a pen's edges get at full texture, as a fraction of the pen's width.
TEXTURE_PEN = 0.1
TRACE_CACHE = 400  # lines' traced outlines kept, so changing a slider doesn't trace every line again
FIRST_BASELINE = 1.8  # first line's baseline below the box top, in letter bodies: room for ascenders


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
    para_gap: float = 0.0  # extra space between paragraphs, in lines
    fill: bool = False  # stretch every line but a paragraph's last to the box's width
    texture: float = 0.0  # roughness of the pen's edges, 0 (smooth) to 1
    legibility: float = 0.0
    neatness: float = 0.0
    variation: float = 0.0


@dataclass
class Block:
    polygons: list[np.ndarray]
    width_mm: float
    height_mm: float
    overflow: bool
    line_boxes: list = field(default_factory=list)  # per input line: (x0, y0, x1, y1) in mm, or None if blank

    def content_width(self) -> float:
        """Right-most extent of the drawn ink, in mm from the box's left edge."""
        return float(max(p[:, 0].max() for p in self.polygons)) if self.polygons else 0.0

    def content_height(self) -> float:
        """Lowest extent of the drawn ink, in mm from the box's top edge."""
        return float(max(p[:, 1].max() for p in self.polygons)) if self.polygons else 0.0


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


def wrap_paragraphs(text: str, max_chars: int) -> list[tuple[int, str]]:
    """The wrapped lines of a text, each with the number of the paragraph (newline-separated
    chunk, blank ones counted) it came from."""
    return [(k, line) for k, para in enumerate(text.split("\n")) for line in wrap_text(para, max_chars)]


def body_mm(size_pt: float) -> float:
    return size_pt * PT_MM * BODY_PER_EM


def width_ratio(metrics: dict) -> float:
    """A written line's width per character over its letter-body height, for this hand:
    learned from what it has written ("gen_ratio"), else estimated from its sample sheet."""
    body, wpc = metrics.get("body64") or 0, metrics.get("wpc64") or 0
    if body <= 0 or wpc <= 0:
        raise ValueError("profile has no usable metrics")
    return metrics.get("gen_ratio") or wpc / body * GENERATED_WIDER


def chars_for(box_width_mm: float, size_pt: float, ratio: float) -> int:
    """How many characters of a hand with this width ratio fill the box's width."""
    return max(8, int(box_width_mm / (ratio * body_mm(size_pt))))


def chars_per_line(box_width_mm: float, size_pt: float, metrics: dict) -> int:
    """How many characters of this hand fill the box's width. Lines longer than the engine
    can write in one go are written in pieces (see split_for_engine)."""
    return chars_for(box_width_mm, size_pt, width_ratio(metrics))


def measured_ratio(lines: list[tuple[np.ndarray, str]]) -> float | None:
    """The width ratio (see width_ratio) of lines actually written: the median over lines
    long enough to say, so one line the engine botched doesn't count. Measured as layout
    measures a line (line_width_mm), so a wrap from it fits as layout will draw it."""
    style = Style()
    rs = [line_width_mm(img, style) / len(text) / body_mm(style.size_pt) for img, text in lines if len(text) >= 10]
    rs = [r for r in rs if r > 0]
    return float(np.median(rs)) if rs else None


def engine_chars(metrics: dict) -> int:
    """The most characters of this hand one generated line holds. Longer texts get cut off
    by the engine, fail the read-back check and are retried in vain."""
    wpc = metrics.get("wpc64") or 0
    return max(8, int(ENGINE_LINE_PX * ENGINE_FILL / wpc)) if wpc > 0 else 0


def _fill(words: list[str], limit: int) -> list[str]:
    """As many words per piece as fit in `limit` characters (a longer single word stands alone)."""
    parts, cur = [], ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if cur and len(cand) > limit:
            parts.append(cur)
            cur = w
        else:
            cur = cand
    return parts + [cur]


def split_for_engine(text: str, max_chars: int) -> list[str]:
    """Split a line into as few pieces as the engine needs, at spaces, and as even in length
    as possible (a batch runs until its longest line is done)."""
    if not max_chars or len(text) <= max_chars:
        return [text]
    words = text.split()
    fewest = len(_fill(words, max_chars))
    for limit in range(-(-len(text) // fewest), max_chars):
        parts = _fill(words, limit)
        if len(parts) <= fewest:
            return parts
    return _fill(words, max_chars)


def join_segments(images: list[np.ndarray], gap_px: int) -> np.ndarray:
    """One line image from pieces written separately: each resized to the pieces' typical
    letter size (the engine writes each line at its own size), ink trimmed at the sides,
    baselines lined up, a word's gap between them."""
    bodies = [b - t for t, b in (ink_band(img) for img in images)]
    target = float(np.median(bodies))
    pieces = []
    for img, body in zip(images, bodies):
        if abs(body / target - 1) > 0.03:
            f = target / body
            size = (max(1, round(img.shape[1] * f)), max(1, round(img.shape[0] * f)))
            img = np.asarray(Image.fromarray(img).resize(size, Image.BICUBIC))
        cols = np.flatnonzero(ink_mask(img).any(0))
        if len(cols):
            pieces.append((img[:, max(0, cols[0] - 2):cols[-1] + 3], ink_band(img)[1]))
    if not pieces:
        return images[0]
    above = max(base for _, base in pieces)
    below = max(p.shape[0] - base for p, base in pieces)
    width = sum(p.shape[1] for p, _ in pieces) + gap_px * (len(pieces) - 1)
    out = np.full((above + below, width), 255, np.uint8)
    x = 0
    for p, base in pieces:
        y = above - base
        out[y:y + p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1] + gap_px
    return out


def word_spans(img: np.ndarray, words: int) -> list[tuple[int, int]]:
    """The columns (start, end) of each of a line's `words` words: the gaps between them are
    the widest gaps in the ink. Fewer gaps than that and the words can't be told apart."""
    cols = np.flatnonzero(ink_mask(img).any(0))
    if not len(cols):
        raise ValueError("the line has no ink")
    gaps = np.flatnonzero(np.diff(cols) > 1)  # ink at cols[g], then a gap, then cols[g + 1]
    if len(gaps) < words - 1:
        raise ValueError(f"found {len(gaps) + 1} pieces of writing for {words} words")
    cut = sorted(sorted(gaps, key=lambda g: cols[g + 1] - cols[g], reverse=True)[:words - 1])
    starts = [int(cols[0])] + [int(cols[g + 1]) for g in cut]
    ends = [int(cols[g]) + 1 for g in cut] + [int(cols[-1]) + 1]
    return list(zip(starts, ends))


def splice_word(line: np.ndarray, k: int, words: int, word: np.ndarray) -> np.ndarray:
    """The line with its `k`th of `words` words replaced by `word` (written on its own): the
    new word sized to the line's letters, on its baseline, with the line's own word spacing."""
    spans = word_spans(line, words)
    top, base = ink_band(line)
    wt, wb = ink_band(word)
    f = (base - top) / max(1, wb - wt)
    if abs(f - 1) > 0.03:
        word = np.asarray(Image.fromarray(word).resize((max(1, round(word.shape[1] * f)), max(1, round(word.shape[0] * f))),
                                                       Image.BICUBIC))
    cols = np.flatnonzero(ink_mask(word).any(0))
    word = word[:, cols[0]:cols[-1] + 1] if len(cols) else word
    word_base = ink_band(word)[1]
    near = [spans[k][0] - spans[k - 1][1]] if k > 0 else []
    near += [spans[k + 1][0] - spans[k][1]] if k + 1 < words else []
    gap = round(float(np.mean(near))) if near else 0
    pieces = ([(line[:, :spans[k - 1][1]], base)] if k > 0 else []) + [(word, word_base)]
    pieces += [(line[:, spans[k + 1][0]:], base)] if k + 1 < words else []
    above = max(b for _, b in pieces)
    below = max(p.shape[0] - b for p, b in pieces)
    out = np.full((above + below, sum(p.shape[1] for p, _ in pieces) + gap * (len(pieces) - 1)), 255, np.uint8)
    x = 0
    for p, b in pieces:
        out[above - b:above - b + p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    return out


def line_scale(img: np.ndarray, style: Style) -> float:
    """mm per pixel that brings this line's letter body to the style's size."""
    top, bottom = ink_band(img)
    return body_mm(style.size_pt) / max(1, bottom - top)


def stroke_px(gray: np.ndarray, level: float) -> float:
    """Typical pen-stroke width in pixels at this contour level: inked area over the length
    of the strokes' centre lines."""
    mask = gray < 255 * (1 - level)
    length = int(skeletonize(mask).sum())
    return float(mask.sum() / length) if length else 0.0


def line_width_mm(img: np.ndarray, style: Style) -> float:
    """Drawn width of one generated line at this style, without tracing its outlines.
    Counts columns as dark as the pen's contour level, plus a pixel each side for the
    blur that tracing applies; tilt changes the width by well under 1%."""
    img = strengthen(img, style.legibility)
    cols = np.flatnonzero((img < 255 * (1 - pen_level(style.pen))).any(0))
    return float(cols[-1] - cols[0] + 3) * line_scale(img, style) if len(cols) else 0.0


def pen_mm(style: Style) -> float:
    """The pen width the style asks for, in mm: in proportion to the letter size."""
    return body_mm(style.size_pt) * (PEN_BODY[0] + PEN_BODY[1] * float(np.clip(style.pen, 0, 1)))


def word_gaps(img: np.ndarray, level: float, body_px: float) -> list[tuple[int, int]]:
    """Runs of empty pixel columns wide enough to be between words: (first, end) pairs."""
    cols = np.flatnonzero((img < 255 * (1 - level)).any(0))
    if len(cols) < 2:
        return []
    ends = np.flatnonzero(np.diff(cols) > 1)
    gaps = [(int(cols[j]) + 1, int(cols[j + 1])) for j in ends]
    return [(a, b) for a, b in gaps if b - a >= max(4, GAP_BODY * body_px)]


def fill_line(polys: list[np.ndarray], img: np.ndarray, level: float, scale: float, width_mm: float,
              body_px: float, source: list[np.ndarray] | None = None) -> list[np.ndarray]:
    """Stretch a line's outlines (in pixels) towards `width_mm`: first its letters, a little,
    then the gaps between its words."""
    lo = min(p[:, 0].min() for p in polys)
    width = (max(p[:, 0].max() for p in polys) - lo) * scale
    slack = width_mm - width
    if width <= 0 or slack < 0.5:
        return polys
    k = min(1 + slack / width, FILL_WIDEN)
    gaps = word_gaps(img, level, body_px)
    left = slack - (k - 1) * width
    grow = min(left / (sum(b - a for a, b in gaps) * k * scale), FILL_GAP) if gaps and left > 0.3 else 0.0
    knots, shift, total = [], [], 0.0
    for a, b in gaps:  # ink stays put either side of a gap; the gap itself takes up the slack
        knots += [a + 1, b - 1]
        shift += [total, total + grow * (b - a) * k]
        total = shift[-1]
    out = []
    # Look up whitespace in the original coordinates, before local shifts.
    for p, raw in zip(polys, source if source is not None else polys):
        x = lo + (p[:, 0] - lo) * k
        if gaps:
            x = x + np.interp(raw[:, 0], knots, shift)
        out.append(np.stack([x, p[:, 1]], 1))
    return out


_traces: OrderedDict = OrderedDict()
_traces_lock = threading.Lock()  # layouts run on request threads and the writer's


def traced_outlines(img: np.ndarray, level: float, widen: float) -> list[np.ndarray]:
    """trace_outlines, remembered: tracing is most of the time a layout takes, and only the pen
    changes what it gives (the widening is rounded to what the tracer can do, half a pixel)."""
    widen = round(widen * 2) / 2
    key = (img.shape, hash(img.tobytes()), round(level, 4), widen)
    with _traces_lock:
        if key in _traces:
            _traces.move_to_end(key)
            return _traces[key]
    polys = trace_outlines(img, level=level, widen=widen)
    with _traces_lock:
        _traces[key] = polys
        if len(_traces) > TRACE_CACHE:
            _traces.popitem(last=False)
    return polys


def layout_block(lines: list[np.ndarray], box: TextBox, style: Style, seed: int,
                 paras: list[int] | None = None) -> Block:
    """Everything on one page; whatever doesn't fit runs past the box's bottom (see layout_pages)."""
    return layout_pages(lines, box, style, seed, paras, paginate=False)[0]


def layout_pages(lines: list[np.ndarray], box: TextBox, style: Style, seed: int,
                 paras: list[int] | None = None, paginate: bool = True) -> list[Block]:
    """Place lines in the box, each scaled so its letters are the style's size. The engine
    writes each line at its own size with the same pen, so scaling alone gives the lines
    (and pieces written at different times) different pen widths; each line's strokes are
    thickened or thinned to the style's pen width instead.

    `paras` numbers each line's paragraph: a gap opens between paragraphs, and with
    `style.fill` each line but a paragraph's last is stretched to the box's width. Lines
    that don't fit the box's height carry on at the top of a new page (all of them, in one
    page, when `paginate` is off). Every page's `line_boxes` lists all the lines."""
    rng = random.Random(seed)
    bmm = body_mm(style.size_pt)
    step = style.size_pt * PT_MM * style.line_spacing
    level = pen_level(style.pen)
    if style.legibility:
        lines = [strengthen(img, style.legibility) for img in lines]
    scales = [line_scale(img, style) for img in lines]
    strokes = [stroke_px(img, level) * k for img, k in zip(lines, scales)]  # in mm
    target = pen_mm(style)
    fill = style.fill and paras is not None and box.align == "left"
    paras = paras if paras is not None else [0] * len(lines)
    pages: list[dict] = [{"polys": [], "boxes": {}, "overflow": False}]
    top = bmm * FIRST_BASELINE
    baseline, prev = top, None
    for i, (img, scale, stroke) in enumerate(zip(lines, scales, strokes)):
        top_px, bottom = ink_band(img)
        widen = float(np.clip((target - stroke) / scale, -MAX_WIDEN_PX, MAX_WIDEN_PX)) if stroke else 0.0
        # Limit erosion of fine strokes and filling of small loops.
        widen *= 1 - .7 * style.legibility
        ca, sa = 1.0, 0.0
        if style.natural:
            angle = math.radians(rng.uniform(-0.6, 0.6)) * (1 - .85 * style.neatness)
            dy = rng.uniform(-0.1, 0.1) * bmm * (1 - .85 * style.neatness)
            ca, sa = math.cos(angle), math.sin(angle)
        else:
            dy = 0.0
        # Trace first, then position from the traced extent: outlines sit a fraction of a
        # pixel outside the ink, so positioning from raw ink columns can spill past the box.
        traced = traced_outlines(img, level, widen)
        if not traced:
            baseline += step
            continue
        source = traced
        if style.neatness or style.variation:
            body = max(1, bottom - top_px)
            gaps = word_gaps(img, level, body) if style.neatness else []
            traced = finish(traced, img, bottom, body, gaps, style.neatness, style.variation, seed, i)
        if fill and i + 1 < len(lines) and paras[i + 1] == paras[i]:
            traced = fill_line(traced, img, level, scale, box.width_mm - FILL_MARGIN, bottom - top_px, source)
        line_polys = []
        for poly in traced:
            p = (poly - [0, bottom]) * scale  # origin: line baseline
            p = np.stack([p[:, 0] * ca - p[:, 1] * sa, p[:, 0] * sa + p[:, 1] * ca], 1)
            line_polys.append(p)
        if style.texture > 0:
            line_polys = roughen(line_polys, style.texture * TEXTURE_PEN * target, np.random.default_rng([seed, i]))
        lo = min(p[:, 0].min() for p in line_polys)
        hi = max(p[:, 0].max() for p in line_polys)
        width = hi - lo
        if box.width_mm < width <= box.width_mm * FIT_SQUEEZE:
            k = box.width_mm / width
            line_polys = [np.stack([lo + (p[:, 0] - lo) * k, p[:, 1]], 1) for p in line_polys]
            width = box.width_mm
        if box.align == "right":
            x0 = box.width_mm - width
        elif box.align == "centre":
            x0 = (box.width_mm - width) / 2
        else:
            x0 = 0.0
            if style.natural:  # a little drift from the margin, never past the box's edge
                x0 += min(rng.uniform(0, 0.6) * (1 - .85 * style.neatness), max(0.0, box.width_mm - width))
        if prev is not None and paras[i] != prev:  # a new paragraph: a gap, and a line for each blank one
            baseline += step * (style.para_gap + paras[i] - prev - 1)
        if paginate and pages[-1]["polys"] and baseline + dy + max(p[:, 1].max() for p in line_polys) > box.height_mm:
            pages.append({"polys": [], "boxes": {}, "overflow": False})
            baseline = top
        page = pages[-1]
        moved = [p + [x0 - lo, baseline + dy] for p in line_polys]
        page["polys"].extend(moved)
        pts = np.concatenate(moved)
        page["boxes"][i] = [*pts.min(0), *pts.max(0)]
        if width > box.width_mm + 0.5:
            page["overflow"] = True
        prev = paras[i]
        baseline += step
    blocks = []
    for page in pages:
        placed, boxes, overflow = page["polys"], page["boxes"], page["overflow"]
        if placed:
            allp = np.concatenate(placed)
            if box.valign == "middle":
                shift = (box.height_mm - (allp[:, 1].max() - allp[:, 1].min())) / 2 - allp[:, 1].min()
                placed = [p + [0, shift] for p in placed]
                boxes = {i: [b[0], b[1] + shift, b[2], b[3] + shift] for i, b in boxes.items()}
                allp = np.concatenate(placed)
            if allp[:, 1].max() > box.height_mm + 0.5 or allp[:, 1].min() < -0.5:
                overflow = True
            if allp[:, 0].min() < -0.5 or allp[:, 0].max() > box.width_mm + 0.5:
                overflow = True
        blocks.append(Block(placed, box.width_mm, box.height_mm, overflow,
                            [[round(float(v), 2) for v in boxes[i]] if i in boxes else None for i in range(len(lines))]))
    return blocks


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
