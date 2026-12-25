r"""Heuristics for the stylus demo (scripts/demo_server.py), kept apart from the
models so they can be tested on their own.

split_lines: board strokes -> lines of handwriting, so each line is read on
its own (the recognizer was trained on single lines) and the LLM sees the
line breaks.

split_reply / layout_chunks: an LLM reply -> short chunks the writer handles
well, and where each chunk's ink goes. The writer degrades on long lines, so
every line of the reply is cut into chunks of at most a few tokens, cut only
between top-level atoms (a fraction, a script, a \text{...} word stays whole),
and never mixing \text with math, which no training line does. Each chunk's
box comes from typesetting it with the page pipeline's font metrics
(math_typeset, fonts.PoolMetrics), since the writer's ink is unit height
whatever it says, and a chunk of x-height letters must come out smaller than
one with capitals.

place_reply: the written reply -> its place on the board, from a relation the
LLM picks (continue a line, below it, ...) and the size and baseline of the
user's own lines, since the LLM judged pixel boxes poorly. place_correction does it
for tutor mode, in the space above the wrong line.
"""
import numpy as np

import math_typeset
from fonts import PoolMetrics

# A stroke this far outside a line's vertical band, in symbol heights, starts a new line.
LINE_MARGIN = 0.35
# The margin for a flat stroke under or over a line it overlaps horizontally: a fraction bar sits
# well below its numerator.
FLAT_MARGIN = 1.0
# A stroke within these gaps of the one written just before it (in symbol heights, horizontally
# and vertically), and further right, stays on its line: a superscript or subscript lands outside
# the line's band but right after the previous stroke, while a new line starts further down or
# back at the left.
NEXT_TO_X, NEXT_TO_Y = 1.0, 0.6
# How far from a fraction bar its numerator or denominator may be, in symbol heights.
NEAR_BAR = 1.5
# A line shorter than SCRIPT_HEIGHT symbol heights, ending between SCRIPT_GAP symbol heights
# above another line's top and half a symbol below it, within that line's span, is its
# superscripts.
SCRIPT_HEIGHT, SCRIPT_GAP = 1.0, 1.0
# Lines that overlap vertically by more than this fraction of the shorter one are one line
# (a tall integral or bracket written after the lines it spans).
MERGE_OVERLAP = 0.5
# Gaps between chunks, in text heights.
WORD_GAP, MATH_GAP = 0.6, 0.15
LINE_PITCH = 1.7
# The least space between one line's descent and the next one's ascent, in text heights.
LINE_GAP = 0.4
# Gaps between a line of the board and a reply written beside it, in text heights: a continuation
# leaves room for a space, a note beside it stands apart.
CONTINUE_GAP, BESIDE_GAP = 0.6, 1.5
# Replies came out 10-15% larger than the user's writing, never smaller.
REPLY_SCALE = 0.88
# A written symbol's width, with its spacing, in text heights: written replies measured about 0.65,
# and this leaves a margin for Claude's count.
SYMBOL_WIDTH = 0.8
# A correction shrinks to fit between its line and the one above, down to this fraction of the reply
# size; with less space than that it goes beside the line.
MIN_CORRECTION_SCALE = 0.45
PLACES = ("continue", "below", "above", "right", "left")
# Handwritten, these end on the baseline (measured on the student's ink, which learned from people's). The
# typesetter leaves them room to descend, since they do in some of its fonts, and a line with an x in it
# then got its baseline too high.
ON_BASELINE = "dkxzGHJKLNQRUXYZ()"
# A chunk box is never flatter than this, so a lone "-" isn't scaled from nothing.
MIN_BOX = 0.15

TEXT_COMMANDS = {r"\text", r"\textrm", r"\mbox"}
# Spacing has no ink: in math it becomes a word gap, and a cut between chunks.
SPACING = {r"\quad", r"\qquad", r"\,", r"\;", r"\:", r"\!", "\\ ", "~"}
# A chunk that overflows is cut after the last of these, so a term stays with what follows it.
OPERATORS = {"=", "+", "-", ",", "<", ">", r"\le", r"\leq", r"\ge", r"\geq", r"\ne", r"\neq", r"\approx",
             r"\pm", r"\times", r"\cdot", r"\to", r"\rightarrow", r"\Rightarrow", r"\implies"}
BRACKETS = {"(": ")", "[": "]"}

_metrics = None


def stroke_boxes(strokes):
    """(n, 4) left, top, right, bottom of each stroke, y down."""
    return np.array([[*np.min(s, axis=0), *np.max(s, axis=0)] for s in
                     (np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in strokes)])


def symbol_height(boxes):
    """A typical symbol's height: the median height of strokes that aren't flat (bars, minus
    signs and dots would pull it down), or of all strokes if every one is flat."""
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    upright = h >= 0.3 * w
    return float(np.median(h[upright] if upright.any() else np.maximum(w, h))) or 1.0


def flat(box):
    return box[3] - box[1] < 0.25 * (box[2] - box[0])


def near_bar(box, line, boxes, unit):
    """Whether the stroke sits just under or over a fraction bar of the line: a flat stroke at
    least a symbol wide whose span covers the stroke's centre. A denominator, or a numerator
    written after the bar, is too far from the bar for the margin rule."""
    cx = (box[0] + box[2]) / 2
    for j in line:
        bar = boxes[j]
        gap = max(box[1] - bar[3], bar[1] - box[3])
        if bar[2] - bar[0] >= unit and flat(bar) and bar[0] <= cx <= bar[2] and gap < NEAR_BAR * unit:
            return True
    return False


def joins(a, b, unit):
    """Whether band a belongs to band b's line: they overlap by most of the shorter one (a tall
    integral or bracket written after the lines it spans), or a is b's superscripts."""
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    if overlap > MERGE_OVERLAP * max(min(a[3] - a[1], b[3] - b[1]), 1e-6):
        return True
    return (a[3] - a[1] < SCRIPT_HEIGHT * unit and -0.5 * unit <= b[1] - a[3] < SCRIPT_GAP * unit
            and b[0] <= (a[0] + a[2]) / 2 <= b[2] and b[2] - b[0] > a[2] - a[0])


def next_to(box, previous, unit):
    dx = max(box[0] - previous[2], previous[0] - box[2])
    dy = max(box[1] - previous[3], previous[1] - box[3])
    return dx < NEXT_TO_X * unit and dy < NEXT_TO_Y * unit and box[0] + box[2] > previous[0] + previous[2]


def split_lines(strokes):
    """Strokes in writing order -> lines, each a list of stroke indices in writing order, sorted
    top to bottom. A stroke joins the line whose vertical band (grown by LINE_MARGIN symbol
    heights) holds its centre, the nearest if several do, so going back to an earlier line
    works; failing that, the line of the stroke before it if it is next to that one, or of a
    fraction bar it sits under; otherwise it starts a new line."""
    if not strokes:
        return []
    boxes = stroke_boxes(strokes)
    unit = symbol_height(boxes)
    margin = LINE_MARGIN * unit
    lines = []  # [stroke indices], with bands [left, top, right, bottom] kept alongside
    bands = []
    for i, box in enumerate(boxes):
        cy = (box[1] + box[3]) / 2
        best, best_distance = None, np.inf
        for k, (left, top, right, bottom) in enumerate(bands):
            m = FLAT_MARGIN * unit if flat(box) and box[0] < right and box[2] > left else margin
            if top - m <= cy <= bottom + m:
                distance = abs(cy - (top + bottom) / 2)
                if distance < best_distance:
                    best, best_distance = k, distance
        if best is None and i and next_to(box, boxes[i - 1], unit):
            best = next(k for k, line in enumerate(lines) if i - 1 in line)
        if best is None:
            best = next((k for k, line in enumerate(lines) if near_bar(box, line, boxes, unit)), None)
        if best is None:
            lines.append([i])
            bands.append(list(box))
        else:
            lines[best].append(i)
            bands[best] = [*np.minimum(bands[best][:2], box[:2]), *np.maximum(bands[best][2:], box[2:])]

    merged = True
    while merged:
        merged = False
        for a in range(len(lines)):
            for b in range(a + 1, len(lines)):
                if joins(bands[a], bands[b], unit) or joins(bands[b], bands[a], unit):
                    lines[a] = sorted(lines[a] + lines[b])
                    bands[a] = [*np.minimum(bands[a][:2], bands[b][:2]), *np.maximum(bands[a][2:], bands[b][2:])]
                    del lines[b], bands[b]
                    merged = True
                    break
            if merged:
                break
    order = np.argsort([band[1] for band in bands])
    return [lines[k] for k in order]


def line_box(strokes, line):
    b = stroke_boxes([strokes[i] for i in line])
    return {"left": float(b[:, 0].min()), "top": float(b[:, 1].min()),
            "right": float(b[:, 2].max()), "bottom": float(b[:, 3].max())}


def group_end(tokens, i):
    """Index after the {...} or [...] group opening at tokens[i]."""
    close = "}" if tokens[i] == "{" else "]"
    depth = 0
    for j in range(i, len(tokens)):
        if tokens[j] == tokens[i]:
            depth += 1
        elif tokens[j] == close:
            depth -= 1
            if depth == 0:
                return j + 1
    return len(tokens)


def bracket_end(tokens, i):
    """Index after the bracket that closes the plain ( or [ at tokens[i], or None if unclosed
    (an interval like [0, 1) is left as single tokens)."""
    depth = 0
    for j in range(i, len(tokens)):
        if tokens[j] == tokens[i]:
            depth += 1
        elif tokens[j] == BRACKETS[tokens[i]]:
            depth -= 1
            if depth == 0:
                return j + 1
    return None


def atom_end(tokens, i):
    r"""Index after the top-level atom starting at tokens[i]: a token with the groups a command
    takes, a {...} group, a bracketed ( ... ) or [ ... ], \begin ... \end or \left ... \right,
    then any ^ and _ scripts."""
    t = tokens[i]
    if t == "{":
        j = group_end(tokens, i)
    elif t in BRACKETS and bracket_end(tokens, i):
        j = bracket_end(tokens, i)
    elif t.startswith(r"\begin"):
        depth, j = 0, i
        while j < len(tokens):
            depth += tokens[j].startswith(r"\begin") - tokens[j].startswith(r"\end")
            j += 1
            if depth == 0:
                break
    elif t == r"\left":
        depth, j = 0, i
        while j < len(tokens):
            depth += (tokens[j] == r"\left") - (tokens[j] == r"\right")
            j += 1
            if depth == 0:
                j = min(j + 1, len(tokens))  # the \right's delimiter
                break
    else:
        j = i + 1
        if t.startswith("\\") and t[1:].isalpha():
            while j < len(tokens) and tokens[j] in ("{", "["):
                j = group_end(tokens, j)
    while j < len(tokens) and tokens[j] in ("^", "_"):
        j = atom_end(tokens, j + 1) if j + 1 < len(tokens) else j + 1
    return j


def word_pieces(word, max_tokens):
    """A word cut into ceil(n / max_tokens) nearly equal pieces."""
    k = -(-len(word) // max_tokens)
    size, extra = divmod(len(word), k)
    out, i = [], 0
    for j in range(k):
        n = size + (j < extra)
        out.append(word[i:i + n])
        i += n
    return out


def atoms(tokens, max_tokens):
    r"""A line's tokens -> top-level atoms as {"kind": "text" | "math", "tokens", "space"}, where
    a text atom's tokens are its characters without the \text{ } wrapper and space says a word
    space comes before it (in math, a spacing command). A long \text{...} becomes one atom per
    word, and a long word one per piece."""
    out, i, spaced = [], 0, False
    while i < len(tokens):
        if tokens[i] in SPACING or tokens[i] == " ":
            spaced, i = spaced or tokens[i] != " ", i + 1
            continue
        j = atom_end(tokens, i)
        if tokens[i] in TEXT_COMMANDS and j - i >= 3 and tokens[i + 1] == "{":
            inner = tokens[i + 2:j - 1]
            words = "".join(inner).split(" ")
            space = False
            for word in words:
                if word:
                    for k, piece in enumerate(word_pieces(list(word), max_tokens)):
                        out.append({"kind": "text", "tokens": piece, "space": space and k == 0})
                space = True
        else:
            out.append({"kind": "math", "tokens": tokens[i:j], "space": spaced})
        spaced = False
        i = j
    return out


def chunk_tokens(chunk):
    """The tokens the writer is given for a chunk."""
    if chunk["kind"] == "math":
        return chunk["tokens"]
    return [r"\text", "{", *chunk["tokens"], "}"]


def size(atom_list):
    return sum(len(a["tokens"]) for a in atom_list) + sum(a["space"] for a in atom_list[1:])


def split_reply(lines_of_tokens, max_tokens):
    """Lines of tokens -> per line, chunks {"kind", "tokens", "space"} of at most max_tokens
    content tokens (an atom longer than that is a chunk on its own), packed greedily and cut
    wherever the kind changes. When a math chunk is full, the cut moves back to just after its
    last operator if what follows still fits in the next chunk. Words packed into one text
    chunk keep their spaces."""
    out = []
    for tokens in lines_of_tokens:
        chunks = []  # {"kind", "atoms"}
        for atom in atoms(tokens, max_tokens):
            last = chunks[-1] if chunks else None
            spaced_math = atom["kind"] == "math" and atom["space"]
            if last and last["kind"] == atom["kind"] and not spaced_math and size(last["atoms"] + [atom]) <= max_tokens:
                last["atoms"].append(atom)
                continue
            carried = []
            if last and last["kind"] == atom["kind"] == "math" and not spaced_math:
                cuts = [k for k, a in enumerate(last["atoms"][:-1]) if a["tokens"][-1] in OPERATORS]
                if cuts and size(last["atoms"][cuts[-1] + 1:] + [atom]) <= max_tokens:
                    carried = last["atoms"][cuts[-1] + 1:]
                    del last["atoms"][cuts[-1] + 1:]
            chunks.append({"kind": atom["kind"], "atoms": carried + [atom]})
        out.append([{"kind": c["kind"], "space": c["atoms"][0]["space"],
                     "tokens": [t for k, a in enumerate(c["atoms"]) for t in [" "] * (k > 0 and a["space"]) + a["tokens"]]}
                    for c in chunks])
    return out


def visible_braces(tokens):
    r"""Recognizer tokens with each { that is never closed and doesn't follow ^, _, a command or
    another argument's } or ] (which would make it an argument) turned into \{: such a brace can only be one the user
    drew, as in \{1, 2, 3, and the LLM has to see it as ink to close it with \}."""
    out, open_at = list(tokens), []
    for k, t in enumerate(tokens):
        if t == "{":
            open_at.append(k)
        elif t == "}" and open_at:
            open_at.pop()
    for k in open_at:
        previous = tokens[k - 1] if k else ""
        if previous not in ("^", "_", "}", "]") and not (previous[:1] == "\\" and previous[1:].isalpha()):
            out[k] = "\\{"
    return out


def drop_unmatched_braces(tokens):
    r"""Tokens without closing braces that close nothing in them: an LLM continuing a line the
    recognizer read as \sqrt{x+1 may close the brace, which is syntax, not ink."""
    out, depth = [], 0
    for t in tokens:
        if t == "}" and depth == 0:
            continue
        depth += (t == "{") - (t == "}")
        out.append(t)
    return out


def to_latex(tokens):
    r"""Tokens back to a string, spaced so that \alpha x doesn't become \alphax."""
    s, previous = "", ""
    for t in tokens:
        if previous[:1] == "\\" and previous[1:].isalpha() and t[:1].isalpha():
            s += " "
        s += t
        previous = t
    return s


def typeset_box(latex):
    global _metrics
    if _metrics is None:
        _metrics = PoolMetrics()
    try:
        eq = math_typeset.typeset(latex, 1.0, _metrics, {"on_baseline": ON_BASELINE})
    except (ValueError, KeyError):
        return None
    return eq.width, eq.ascent, eq.descent


def chunk_box(chunk):
    """The chunk typeset at text height 1: (width, ascent, descent) about the baseline, or None
    if the typesetter can't lay it out."""
    return typeset_box(to_latex(chunk_tokens(chunk)))


def layout_chunks(lines_of_chunks, inks):
    """Place each chunk's ink (a list of (n, 2) strokes, y down, any scale) on its line, at text
    height 1: the ink is fit into the chunk's typeset box (or, if it can't be typeset, scaled to
    height 1), centred, and chunks follow left to right with a word or math gap. Baselines are
    LINE_PITCH apart, or further if a line's descent and the next one's ascent need it. inks are
    in the order of the chunks, line by line. Returns all strokes."""
    out, k = [], 0
    baseline, previous_descent = None, 0.0
    for chunks in lines_of_chunks:
        boxes = [chunk_box(c) for c in chunks]
        ascent = max((b[1] if b else 0.8) for b in boxes)
        descent = max((b[2] if b else 0.2) for b in boxes)
        baseline = 0.0 if baseline is None else baseline + max(LINE_PITCH, previous_descent + ascent + LINE_GAP)
        previous_descent = descent
        x = 0.0
        for n, (chunk, box) in enumerate(zip(chunks, boxes)):
            strokes = inks[k]
            k += 1
            if not strokes:
                continue
            if n:
                x += WORD_GAP if chunk["space"] or chunk["kind"] != chunks[n - 1]["kind"] else MATH_GAP
            ink = np.concatenate(strokes)
            (ix0, iy0), (ix1, iy1) = ink.min(0), ink.max(0)
            iw, ih = max(ix1 - ix0, 1e-6), max(iy1 - iy0, 1e-6)
            if box is None:
                scale = 1.0 / ih
                width, top, height = iw * scale, baseline - 0.8, 1.0
            else:
                width, box_ascent, box_descent = box
                width, height = max(width, MIN_BOX), max(box_ascent + box_descent, MIN_BOX)
                scale = min(width / iw, height / ih)
                top = baseline - box_ascent
            centre = np.array([x + width / 2, top + height / 2])
            ink_centre = np.array([ix0 + ix1, iy0 + iy1]) / 2
            out += [(np.asarray(s) - ink_centre) * scale + centre for s in strokes]
            x += width
    return out


def line_metrics(latex, box):
    """(text height, baseline) of a line of the board, in board units: its ink fit to its typeset
    box, as layout_chunks fits the writer's ink, so a reply comes out the user's size. The text
    height is None if the line can't be typeset."""
    typeset = typeset_box(latex) if latex.strip() else None
    if typeset is None:
        return None, box["bottom"]
    _, ascent, descent = typeset
    unit = (box["bottom"] - box["top"]) / max(ascent + descent, MIN_BOX)
    return unit, box["bottom"] - descent * unit


def reply_unit(lines, metrics=None):
    """The text height a reply is written at, in board units: the median over the board's lines
    ({"latex", "box"}), so one misread line doesn't change the size."""
    metrics = metrics or [line_metrics(l["latex"], l["box"]) for l in lines]
    units = [u for u, _ in metrics if u]
    unit = float(np.median(units)) if units else float(np.median([l["box"]["bottom"] - l["box"]["top"] for l in lines]))
    return unit * REPLY_SCALE


def room(lines, board_width):
    """For each line, how many symbols of a reply fit after it and on a new line below it (which
    starts at its left edge) before the board's right edge."""
    unit = reply_unit(lines)
    fit = lambda width: max(0, int(width / (SYMBOL_WIDTH * unit)))
    return [(fit(board_width - l["box"]["right"] - CONTINUE_GAP * unit), fit(board_width - l["box"]["left"]))
            for l in lines]


def place_reply(strokes, lines, place, line, board_width):
    """Move the written reply (layout_chunks' strokes: text height 1, first baseline at y = 0) to
    `place` (one of PLACES) relative to lines[line] ({"latex", "box"}), at reply_unit's size.
    Claude is told the room left on each line but still overflows the board's right edge at
    times: a reply that would run past it after the line goes below it instead, and one that
    still does moves left until it fits."""
    metrics = [line_metrics(l["latex"], l["box"]) for l in lines]
    unit = reply_unit(lines, metrics)
    box = lines[line]["box"]
    baseline = metrics[line][1]
    ink = np.concatenate(strokes) * unit
    (x0, y0), (x1, y1) = ink.min(0), ink.max(0)
    gap = {"continue": CONTINUE_GAP, "right": BESIDE_GAP}.get(place)
    if gap is not None and box["right"] + gap * unit + x1 - x0 > board_width:
        place = "below"
    if place == "continue":
        dx, dy = box["right"] + CONTINUE_GAP * unit - x0, baseline
    elif place == "right":
        dx, dy = box["right"] + BESIDE_GAP * unit - x0, baseline
    elif place == "left":
        dx, dy = box["left"] - BESIDE_GAP * unit - x1, baseline
    elif place == "below":
        dx, dy = box["left"] - x0, max(baseline + LINE_PITCH * unit, box["bottom"] + LINE_GAP * unit - y0)
    elif place == "above":
        dx, dy = box["left"] - x0, box["top"] - LINE_GAP * unit - y1
    else:
        raise ValueError(f"unknown place {place!r}")
    if place in ("below", "above"):
        dx -= max(0.0, min(dx + x1 - board_width, dx + x0))
    return [np.asarray(s) * unit + (dx, dy) for s in strokes]


def place_correction(strokes, lines, line, board_width):
    """Move a written correction above lines[line], shrunk to fit under the line before it (or the
    board's top edge)."""
    box = lines[line]["box"]
    gap = 0.5 * LINE_GAP * reply_unit(lines)
    ceiling = max((l["box"]["bottom"] for k, l in enumerate(lines) if k != line and l["box"]["top"] < box["top"]),
                  default=0.0)
    ink = np.concatenate(strokes)
    height = max(np.ptp(ink[:, 1]) * reply_unit(lines), 1e-6)
    scale = min(1.0, (box["top"] - ceiling - 2 * gap) / height)
    if scale < MIN_CORRECTION_SCALE:
        return place_reply(strokes, lines, "right", line, board_width)
    placed = place_reply(strokes, lines, "above", line, board_width)
    placed_ink = np.concatenate(placed)
    corner = np.array([placed_ink[:, 0].min(), placed_ink[:, 1].max()])
    return [(s - corner) * scale + (corner[0], box["top"] - gap) for s in placed]
