"""Demo: write with a stylus, the recognizer reads it as LaTeX line by line,
Claude answers with LaTeX, and the student writes the answer as ink in the
user's style.

Serves scripts/demo/index.html and a WebSocket at /ws that the page keeps open. The server
holds the board, so the page sends changes rather than the whole board, and the board is read
as it is written: by the time the writer pauses, only the suggestion is left to do. JSON
messages:

  page -> server
    {"type": "add", "strokes": [[[x, y], ...], ...], "user": [bool]}   strokes appended to the board
    {"type": "set", "strokes": [...], "user": [bool]}                   the whole board (erase, undo, ...)
    {"type": "suggest", "id", "board_width", "style": bool, "mode": "autocomplete" | "tutor" | "instruction",
     "instruction": str}                                                ("instruction" mode only)
    {"type": "cancel"}                                                  the pen is down again
    {"type": "log_ink", "strokes": [...], ...}                          print the board to the log ("Send ink")
  server -> page
    {"type": "lines", "lines": [{"latex", "box", "strokes": [stroke indices]}], "current": k, "read_ms"}
    {"type": "reply", "id", "latex", "place", "line", "calls": [{"code", "result"}], "llm_ms"}
    {"type": "ink", "id", "strokes": [...], "chunks": [...], "styled": bool, "write_ms"}
    {"type": "corrections", "id", "corrections": [{"line", "latex"}], "calls", "llm_ms"}     (tutor mode)
    {"type": "correction_ink", "id", "index", "strokes": [...], "chunks", "styled", "write_ms"}  one per correction
    {"type": "error", "message", "id"?}
    {"type": "done", "id"}                                              the last message for a suggest
    {"type": "llm", "ready": bool}                                      on connecting, and once the LLM is up
    {"type": "logged", "strokes": n}                                    the answer to "log_ink"
    {"type": "closing", "reason": "token" | "idle"}                       the page should not reconnect by itself

"user" marks the writer's own strokes (not kept suggestions), which "style" writes the reply
in. In autocomplete mode Claude suggests what comes next: the rest of line k, the one written
last, or the next line, and "latex" may be empty. In tutor mode (experimental) it lists the lines
with a mistake, each with its corrected version, which the student writes above the line. A board change or "cancel" cancels the
suggestion in progress, Claude's request included, and it ends with "done" and nothing else.

The board is cut into lines of handwriting (demo_heuristics.split_lines), each
read on its own, since the recognizer was trained on single lines; Claude sees
them one per line, with their boxes. Claude's reply may span lines too. The
student writes it a few tokens at a time (--chunk-tokens; demo_heuristics.
split_reply), all chunks in one batch, and the chunks are laid out by their
typeset boxes (demo_heuristics.layout_chunks), because the student degrades
on long lines.

A style student (scripts/style_flow_model.py) writes in the style of
style_strokes, the user's own ink: each line of it becomes a reference ink,
converted as the style corpus's inks were, and the style encoder's mean z
conditions every chunk, so all chunks share one hand. Other students ignore it.

Strokes are in any unit with y down (the page sends canvas pixels), and line
boxes are {"left", "top", "right", "bottom"} in the same unit. Claude picks
where its reply goes as a relation to one line (demo_heuristics.PLACES:
continue it, below, above, right or left of it), and the written ink comes
back placed there at the user's size (demo_heuristics.place_reply).

The server needs the `demo` extra and ANTHROPIC_API_KEY, from the shell or
from a .env at the repository root (see .env.example). Claude is told the student's vocabulary, and a
reply that uses other tokens is refused rather than written. The LLM has one tool, python (python_tool.py, which
needs a Modal token), and decides itself whether and how to use it. With --llm-url, an OpenAI-compatible
server (vLLM, or a hosted one with its key in LLM_API_KEY) answers instead of Claude, with the same prompt.

scripts/modal_app.py hosts it on Modal, behind a password page (demo_door.py), with --require-token
and --idle-minutes (a page nobody writes on is disconnected until the next pen-down).

Usage: python scripts/demo_server.py --student models/student/<style run>/checkpoint.pt
           --recognizer models/recognizer/<run>/checkpoint.pt [--port 8000] [--device cuda]
           [--model claude-opus-5-5] [--chunk-tokens 8] [--steps N] [--style-guidance 1.0]
"""
import argparse
import asyncio
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from demo_door import token_valid
from demo_heuristics import (PLACES, SPACING, chunk_tokens, drop_unmatched_braces, layout_chunks, line_box,
                             place_correction, place_reply, room, split_lines, split_reply, to_latex,
                             visible_braces)
from ink_corpus import MAX_TEXT, PAD, char_tokens, split_text
from mathwriting_corpus import to_offsets
from python_tool import PythonTool
from recognizer_model import Recognizer, ink_positions
from sample_student import load_model
from spline_corpus import fit_ink
from style_flow_model import StyleSplineFlowStudent

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo", "index.html")
ENV_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")

TOOLS = """You have a python tool, with SymPy and NumPy loaded, for anything you would rather compute than work out in
your head. When and how you use it is up to you; a late answer is better than a wrong one.
"""

VOCABULARY = """Your whole reply is handwritten onto the board exactly as you send it, so work silently: never
explain, show steps or reason in the reply, because every character of it ends up on the board. It is
written by a model that can only write these LaTeX tokens (one per line), and at most {max_text} of them
per line of your reply:

{vocabulary}"""

PLACEMENT = """Each line comes with its bounding box in pixels (x to the right, y down), so you can see how the
writing is laid out. Say where your reply goes as a place relative to one line (its number): "continue" writes
it on that line, right after where it ends (a right-hand side, the rest of a term); "below" starts a new line
under it, lined up with its left edge; "above" goes over it; "right" and "left" put it beside the line with a
gap, as a separate note. A new line goes below the last line of the block it belongs to, so it doesn't land on
writing further down. Your reply is written in the user's size and line spacing. Each line also says how many
symbols fit after it, and on a new line below it, before the board's right edge: keep every line of the reply
within its room, putting a reply that doesn't fit after a line below it instead, and breaking a long reply
over several lines with newlines (not \\\\).
"""

INSTRUCTION = """The user handwrote on a whiteboard, and a recognizer read each line of it as the LaTeX below, one
line of writing per line; words come as \\text{{...}}. Follow the user's instruction and reply with LaTeX and
nothing else: no $ signs, no code fences. Put each line you would handwrite on its own line of the reply
(separate them with newlines), keep lines short, and write any words inside \\text{{...}}. """ + PLACEMENT + TOOLS + VOCABULARY + """

Your reply holds the result. Never reply with only an = sign, or with the problem written out again without its result."""

AUTOCOMPLETE = """The user is handwriting on a whiteboard, and a recognizer read each line written so far as the
LaTeX below; words come as \\text{{...}}. They paused, and you suggest what they would most likely write next,
the way code autocomplete would. That can be the rest of the line they are writing (the right-hand side after
an equals sign, a closing bracket, the rest of a word or a term) or the next line (the next step of a
derivation, the next row or item continuing a pattern, a simplified form). Reply with only the new LaTeX, not
what is already written, at most two short lines separated by a newline, and nothing else: no $ signs, no
code fences, no explanation; any words go inside \\text{{...}}. A continuation of the current line is a
single line. Suggest only what would be drawn: never a }} that only closes a LaTeX group (a drawn brace is \\}}). The recognizer's reading may be a little off, so read it as the user most
plausibly meant it rather than literally. Suggest when what comes next is clear from the writing: a line
ending in an equals sign, an unfinished term or bracket, a pattern that at least two lines or items have
already set up, or the obvious next step of a derivation in progress. Do not suggest just because something
could follow: a finished expression with no pattern or equals sign, a single line that could go many ways,
or a guess at what the user wants to write about gets nothing. When unsure, reply with nothing; a missing
suggestion costs little, an unwanted one interrupts. When the line the user is writing ends in an equals sign,
the suggestion is only what goes after it, continuing that line: never write what is already there again or move
to a new line. For example, for \\int_{{0}}^{{2}}x^{{3}}\\,dx= the whole reply is 4, and for x= written under 2x=4 it
is 2, not x=2.
""" + PLACEMENT + TOOLS + VOCABULARY + """

Before anything else, look at the line the user is writing and decide whether it is unfinished:
- it ends in =, in an operator or in a comma of a list, or it has an open bracket: finish it, with only the
missing part (for an open bracket, just the bracket; for a list, just the next item);
- it is finished, but at least two earlier lines and it follow the same pattern (f(1)=.., f(2)=.., f(3)=..):
write the next line of the pattern;
- anything else is finished, and you suggest nothing. That covers a definition or
formula (y=mx+b), a value (t=3), a solved equation, a lone expression, and any words or title. Do not
differentiate, integrate, rearrange, name, explain or continue it: the user has not asked.
Most pauses are of the last kind.

The user is waiting with the pen in hand, so think in a sentence or two at most, then answer. For anything you
cannot do at once in your head, go straight to the tool rather than working it out."""

TUTOR = """The user is a student working by hand on a whiteboard, and a recognizer read each line written so far as
the LaTeX below; words come as \\text{{...}}. You check the work and point out mistakes, as a tutor looking over
their shoulder would: a wrong calculation, a wrong algebra step, a dropped sign or term, a misused rule, a false
statement. For each line with a mistake, give its number and the whole line as it should read, as one line of
LaTeX that changes as little as possible: no $ signs, no code fences, no explanation. The correction is
handwritten in red above the line.

Mark a mistake only on the line where it is made: later lines that follow correctly from a wrong line are not
mistakes. Unfinished work is not a mistake, and neither is a correct step you would have done differently, or
style. The recognizer misreads symbols at times (a 5 for an s, a lost minus sign), so when a line would be
correct with a likely misreading undone, take it as correct. A false alarm is worse than a missed mistake: when
unsure, leave the line out. Most of the time there is nothing to correct.
""" + TOOLS + VOCABULARY

# Handwritten, \cos is just the letters cos, and the student has no tokens for these commands.
OPERATOR_NAMES = {"sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh",
                  "tanh", "coth", "log", "ln", "lg", "exp", "lim", "liminf", "limsup", "max", "min", "sup",
                  "inf", "det", "dim", "ker", "deg", "gcd", "arg", "hom", "Pr", "mod", "bmod"}
# Handwritten, a bracket is just as tall as it needs to be: these commands only size the bracket after them.
SIZING = {"\\left", "\\right", "\\big", "\\Big", "\\bigg", "\\Bigg", "\\bigl", "\\bigr", "\\Bigl",
          "\\Bigr", "\\biggl", "\\biggr", "\\Biggl", "\\Biggr"}
# Corpus wrappers that select a hand other than the human one.
HIDDEN_TOKENS = {"\\typeset"}

# Fixed fields, since a model at times explains itself in a free-form reply.
REPLY_FORMAT = {"type": "json_schema", "schema": {
    "type": "object", "required": ["latex", "place", "line"], "additionalProperties": False, "properties": {
        "latex": {"type": "string", "description": "The LaTeX handwritten onto the board, \"\" for no suggestion."},
        "place": {"type": "string", "enum": list(PLACES)},
        "line": {"type": "integer", "description": "The number of the line it is placed relative to."}}}}
# The same fields as text, for ask_local: asked for JSON, a hosted Qwen4 never calls the tool, and it
# leaves the backslashes of LaTeX unescaped.
REPLY_TEXT = """

Format of your reply: the first line is the place and the line number, such as "continue 1" or "below 2", and the
LaTeX follows from the second line on. To suggest nothing, reply with just the word nothing."""
REPLY_PATTERN = re.compile(rf"\s*({'|'.join(PLACES)}) (?:line )?(\d+)[ \t]*(?:\n(.*))?", re.DOTALL)
# The same pair for tutor mode.
CORRECTIONS_FORMAT = {"type": "json_schema", "schema": {
    "type": "object", "required": ["corrections"], "additionalProperties": False, "properties": {
        "corrections": {"type": "array", "description": "One per line with a mistake; empty if there is none.", "items": {
            "type": "object", "required": ["line", "latex"], "additionalProperties": False, "properties": {
                "line": {"type": "integer", "description": "The number of the line with the mistake."},
                "latex": {"type": "string", "description": "The whole line, corrected."}}}}}}}
CORRECTIONS_TEXT = """

Format of your reply: one line per correction, with the number of the wrong line, a colon and the corrected LaTeX,
such as "2: x=4". If there is nothing to correct, reply with just the word nothing."""
CORRECTION_PATTERN = re.compile(r"(?:line )?(\d+): *(.+)", re.IGNORECASE)
PYTHON_TOOL = {"name": "python", "description": "Run Python code and return what it prints and the value of its last "
               "expression. `from sympy import *` is done; numpy is np. Calls share no state.",
               "schema": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"],
                          "additionalProperties": False}}
# Requests per reply, so that a model that keeps calling the tool ends at some point.
MAX_ROUNDS = 8
LLM_ATTEMPTS = 3


def load_env(path):
    """KEY=value lines of a .env file into os.environ, without overriding the shell."""
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def parse_reply(text):
    """A reply in the REPLY_TEXT format -> the REPLY_FORMAT dict."""
    if text.strip().lower() in ("", "nothing"):
        return {"latex": "", "place": "continue", "line": 0}
    match = REPLY_PATTERN.fullmatch(text)
    if match is None:
        raise ValueError(f"the model's reply names no place: {text[:100]!r}")
    return {"latex": match[3] or "", "place": match[1], "line": int(match[2])}


def parse_corrections(text):
    """A reply in the CORRECTIONS_TEXT format -> the CORRECTIONS_FORMAT dict."""
    if text.strip().lower() in ("", "nothing"):
        return {"corrections": []}
    corrections = []
    for line in filter(None, map(str.strip, text.splitlines())):
        match = CORRECTION_PATTERN.fullmatch(line)
        if match is None:
            raise ValueError(f"the model's correction names no line: {line[:100]!r}")
        corrections.append({"line": int(match[1]), "latex": match[2]})
    return {"corrections": corrections}


def as_arrays(strokes):
    return [np.asarray(s, dtype=np.float64).reshape(-1, 2) for s in strokes]


class Demo:
    def __init__(self, args):
        self.device = args.device
        self.model = args.model
        self.llm_url = args.llm_url
        self.llm_model = args.llm_model
        self.llm_effort = args.llm_effort
        # Reads and writes run on worker threads, from every open page; the models take one at a time.
        self.gpu = threading.Lock()
        self.chunk_tokens = args.chunk_tokens
        self.style_guidance = args.style_guidance
        self.steps = args.steps

        rec_ckpt = torch.load(args.recognizer, map_location=self.device, weights_only=False)
        self.recognizer = Recognizer(**rec_ckpt["config"]).to(self.device)
        self.recognizer.load_state_dict(rec_ckpt["model"])
        self.recognizer.eval()
        self.rec_charset = rec_ckpt["charset"]
        # Drawn ink has to be resampled as the recognizer's training ink was.
        self.spacing = rec_ckpt["meta"].get("spacing", 0.1)

        self.student, student_ckpt = load_model(args.student, self.device)
        self.student_token = char_tokens(student_ckpt["charset"])
        self.tokenizer = student_ckpt["meta"].get("tokenizer", "char")
        self.mu = np.array(student_ckpt["meta"]["mu"])
        self.std = np.array(student_ckpt["meta"]["std"])
        self.student_spacing = student_ckpt["meta"].get("spacing", 0.1)
        self.styled = isinstance(self.student, StyleSplineFlowStudent)
        if self.styled:
            train_args = student_ckpt["args"]
            self.refs, self.ref_points = train_args["refs"], train_args["ref_points"]
        self.client = None
        self.python = PythonTool()
        print(f"student: {args.student} ({student_ckpt.get('architecture')}, step {student_ckpt.get('step')}); "
              f"recognizer: {args.recognizer} (step {rec_ckpt.get('step')})", flush=True)

    def autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda"))

    @torch.no_grad()
    def read_line(self, strokes):
        offsets = to_offsets(strokes, self.spacing)
        if offsets is None:
            return ""
        offsets = torch.from_numpy(offsets).unsqueeze(0).to(self.device)
        ink_len = torch.tensor([offsets.shape[1]], device=self.device)
        # to_offsets gives raw offsets, so ink_positions has nothing to denormalize.
        ink = ink_positions(offsets, ink_len, torch.zeros(3, device=self.device), torch.ones(3, device=self.device))
        with self.autocast():
            ids = self.recognizer.read(ink, ink_len)[0]
        return to_latex(visible_braces([self.rec_charset[t - 2] for t in ids]))

    def locked(self, fn, *args):
        with self.gpu:
            return fn(*args)

    def read_known(self, strokes, line, groups):
        """A line's LaTeX when it holds whole written lines (groups: {"latex", "keys"}, the strokes
        of one line of a written reply), or None if it holds none. Those keep the LaTeX they were
        written from, since the recognizer misreads the writer's ink at times; the user's strokes
        between them are read, a run at a time, and the pieces join left to right."""
        keys = {strokes[i].tobytes() for i in line}
        whole = [g for g in groups if all(k in keys for k in g["keys"])]
        if not whole:
            return None
        owner = {k: g for g in whole for k in g["keys"]}
        left = lambda i: float(strokes[i][:, 0].min())
        items = [(min(left(i) for i in line if strokes[i].tobytes() in g["keys"]), g) for g in whole]
        items += [(left(i), i) for i in line if strokes[i].tobytes() not in owner]
        pieces, run = [], []
        for _, item in sorted(items, key=lambda x: x[0]):
            if isinstance(item, dict):
                if run:
                    pieces.append(self.read_line([strokes[i] for i in sorted(run)]))
                    run = []
                pieces.append(item["latex"])
            else:
                run.append(item)
        if run:
            pieces.append(self.read_line([strokes[i] for i in sorted(run)]))
        return " ".join(p for p in pieces if p)

    def read(self, strokes, cache, groups=()):
        """Each line of the board, top to bottom, and which line holds the last stroke. cache maps
        a line's ink to its reading; only lines not in it are read, and it is left holding the
        board's lines only. groups are the lines of written replies (see read_known)."""
        if not strokes:
            raise ValueError("no ink to read")
        lines = split_lines(strokes)
        keys = [tuple(strokes[i].tobytes() for i in line) for line in lines]
        latex = []
        for key, line in zip(keys, lines):
            if key not in cache:
                known = self.read_known(strokes, line, groups)
                cache[key] = known if known is not None else self.read_line([strokes[i] for i in line])
            latex.append(cache[key])
        cache.clear()
        cache.update(zip(keys, latex))
        out = [{"latex": text, "box": line_box(strokes, line), "strokes": line} for text, line in zip(latex, lines)]
        current = next(k for k, line in enumerate(lines) if len(strokes) - 1 in line)
        return {"lines": out, "current": current}

    async def ask(self, lines, current, instruction, board_width):
        """The reply's LaTeX (lines separated by newlines), and where the LLM puts it: a place
        (PLACES) relative to a line (0-based). With no instruction, the LLM suggests what comes
        next, and may reply with nothing."""
        if instruction is None and not any(line["latex"].strip() for line in lines):
            return {"latex": "", "place": "below", "line": current}
        system = self.system_prompt(AUTOCOMPLETE if instruction is None else INSTRUCTION)
        content = "\n".join(
            f"Line {k + 1} (box left {b['left']:.0f}, top {b['top']:.0f}, right {b['right']:.0f}, "
            f"bottom {b['bottom']:.0f}; room for {after} symbols after it, {below} on a new line below it): "
            f"{line['latex']}" for k, (line, (after, below)) in enumerate(zip(lines, room(lines, board_width)))
            for b in [line["box"]])
        if instruction is None:
            content += f"\n\nThe user is writing line {current + 1}."
        else:
            content = f"Instruction: {instruction}\n\n{content}"
        calls = []
        if self.llm_url:
            reply = parse_reply(await asyncio.to_thread(self.ask_local, system + REPLY_TEXT, content, calls))
        else:
            reply = await self.ask_claude(system, content, calls, REPLY_FORMAT)
        print(f"reply {reply['latex']!r} {reply['place']} line {reply['line']} calls={calls}", flush=True)
        reply_lines = [self.clean_line(line) for line in re.split(r"\n|\\\\", reply["latex"])]
        reply["line"] = min(max(reply["line"] - 1, 0), len(lines) - 1)
        reply["latex"] = "\n".join(line for line in reply_lines if line.strip())
        reply["calls"] = calls
        return reply

    async def ask_corrections(self, lines, current):
        """Tutor mode: the lines (0-based) the LLM finds a mistake in, with their corrected LaTeX."""
        calls = []
        if not any(line["latex"].strip() for line in lines):
            return {"corrections": [], "calls": calls}
        system = self.system_prompt(TUTOR)
        content = "\n".join(f"Line {k + 1}: {line['latex']}" for k, line in enumerate(lines))
        content += f"\n\nThe user wrote on line {current + 1} last, so it may be unfinished."
        if self.llm_url:
            reply = parse_corrections(await asyncio.to_thread(self.ask_local, system + CORRECTIONS_TEXT, content, calls))
        else:
            reply = await self.ask_claude(system, content, calls, CORRECTIONS_FORMAT)
        print(f"corrections {reply['corrections']} calls={calls}", flush=True)
        corrections = [{"line": c["line"] - 1, "latex": self.clean_line(c["latex"])} for c in reply["corrections"]
                       if 1 <= c["line"] <= len(lines)]
        return {"corrections": corrections, "calls": calls}

    def system_prompt(self, prompt):
        vocabulary = [t for t in self.student_token if t not in HIDDEN_TOKENS and not t.isspace()]
        return prompt.format(max_text=MAX_TEXT, vocabulary="\n".join(vocabulary))

    def clean_line(self, line):
        line = re.sub(r"^\$+|\$+$", "", line.strip().strip("`").strip()).strip()
        return to_latex(drop_unmatched_braces(split_text(line, self.tokenizer)))

    def run_python(self, code, calls):
        """The python tool's output. calls logs each call, which the page shows."""
        try:
            result = self.python(code)
        except Exception as e:
            result = f"the tool failed: {type(e).__name__}: {e}"
        calls.append({"code": code, "result": result})
        return result

    async def ask_claude(self, system, content, calls, reply_format):
        """The reply as a dict (reply_format), from Claude, which may call the python tool first."""
        import anthropic

        if self.client is None:
            # Async, so that cancelling a suggestion closes its request.
            self.client = anthropic.AsyncAnthropic()
        # Haiku has no server-side refusal fallback.
        fallback = {} if self.model.startswith("claude-haiku") else {
            "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
        tools = [{"name": PYTHON_TOOL["name"], "description": PYTHON_TOOL["description"],
                  "input_schema": PYTHON_TOOL["schema"], "strict": True}]
        messages = [{"role": "user", "content": content}]
        for _ in range(MAX_ROUNDS):
            response = await self.client.beta.messages.create(
                model=self.model,
                max_tokens=16000,
                **fallback,
                output_config={"effort": "low", "format": reply_format},
                system=system,
                messages=messages,
                tools=tools,
            )
            if response.stop_reason == "refusal":
                raise ValueError("Claude declined to answer")
            uses = [b for b in response.content if b.type == "tool_use"]
            if not uses:
                return json.loads("".join(b.text for b in response.content if b.type == "text"))
            # Whole, thinking blocks included: Claude Opus 5.5 only reads its thinking back unedited.
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": b.id,
                 "content": await asyncio.to_thread(self.run_python, b.input["code"], calls)} for b in uses]})
        raise ValueError(f"no answer after {MAX_ROUNDS} requests")

    def llm_ready(self):
        """Whether the LLM can answer yet: a local server takes minutes to load its model."""
        if not self.llm_url:
            return True
        try:
            with urllib.request.urlopen(self.llm_request("/models"), timeout=5):
                return True
        except OSError:
            return False

    def llm_request(self, path, body=None):
        headers = {"Content-Type": "application/json"}
        if os.environ.get("LLM_API_KEY"):
            headers["Authorization"] = f"Bearer {os.environ['LLM_API_KEY']}"
        return urllib.request.Request(self.llm_url + path, body and json.dumps(body).encode(), headers)

    def complete(self, body):
        """The LLM's message, tried again after a server error or a rate limit."""
        for attempt in range(LLM_ATTEMPTS):
            try:
                with urllib.request.urlopen(self.llm_request("/chat/completions", body), timeout=60) as response:
                    return json.load(response)["choices"][0]["message"]
            except urllib.error.HTTPError as e:
                if attempt == LLM_ATTEMPTS - 1 or (e.code < 500 and e.code != 429):
                    raise
                print(f"LLM request failed ({e.code}), trying again: {e.read()[:300]}", flush=True)
                if e.code == 429:
                    time.sleep(1)
                else:
                    # A hosted Qwen4 at times fails on a tool call it wrote badly; at temperature 0 it could again.
                    body = {**body, "temperature": 0.5}
            except urllib.error.URLError as e:
                if isinstance(e.reason, ConnectionRefusedError):
                    raise ValueError("the LLM is not up; after a cold start it takes a few minutes") from e
                raise

    def ask_local(self, system, content, calls):
        """The reply's text, from an OpenAI-compatible server, as ask_claude. A cancelled suggestion
        doesn't stop the request in progress."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": content}]
        for _ in range(MAX_ROUNDS):
            message = self.complete({
                "model": self.llm_model, "max_tokens": 8000, "temperature": 0, "messages": messages,
                "reasoning_effort": self.llm_effort,
                "tools": [{"type": "function", "function": {
                    "name": PYTHON_TOOL["name"], "description": PYTHON_TOOL["description"],
                    "parameters": PYTHON_TOOL["schema"]}}]})
            if not message.get("tool_calls"):
                return message["content"] or ""
            messages.append({"role": "assistant", "content": message.get("content") or "",
                             "tool_calls": message["tool_calls"]})
            for call in message["tool_calls"]:
                code = json.loads(call["function"]["arguments"]).get("code", "")
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": self.run_python(code, calls)})
        raise ValueError(f"no answer after {MAX_ROUNDS} requests")

    def tokens(self, line):
        out, sized = [], False
        for t in split_text(line, self.tokenizer):
            if t not in self.student_token and t in SIZING:
                sized = True
                continue
            # \left. and \right. size an empty delimiter, which has no ink.
            if not (sized and t == "."):
                if t not in self.student_token and t[1:] in OPERATOR_NAMES:
                    out.extend(t[1:])
                else:
                    out.append(t)
            sized = False
        return out

    @torch.no_grad()
    def style(self, strokes):
        """The style encoder's mean z (1, z_dim) for the user's ink, or None. Each line, up to the
        student's reference count (the most recently written first), is one reference ink,
        converted as the style corpus's inks were: scaled by the median stroke size, resampled,
        normalized, fit with splines, and cut to the middle ref_points control points."""
        strokes = as_arrays(strokes)
        if not self.styled or not strokes:
            return None
        lines = sorted(split_lines(strokes), key=max, reverse=True)[:self.refs]
        refs = []
        for line in lines:
            offsets = to_offsets([strokes[i] for i in line], self.student_spacing)
            if offsets is None or len(offsets) < 2:
                continue
            control, _, _ = fit_ink((offsets - self.mu) / self.std, np.zeros(len(offsets), dtype=np.int64),
                                    self.student.points_per_control, self.mu[:2], self.std[:2])
            start = max(0, (len(control) - self.ref_points) // 2)
            refs.append(control[start:start + self.ref_points])
        if not refs:
            return None
        ref_offsets = torch.zeros(len(refs), max(map(len, refs)), 3)
        for k, r in enumerate(refs):
            ref_offsets[k, :len(r)] = torch.from_numpy(r)
        ref_len = torch.tensor([len(r) for r in refs])
        owner = torch.zeros(len(refs), dtype=torch.long)
        with self.autocast():
            mu, _ = self.student.encode_style(ref_offsets.to(self.device), ref_len.to(self.device),
                                              owner.to(self.device), 1)
        return mu.float()

    @torch.no_grad()
    def write(self, latex, style_strokes, board_lines, place, line, board_width):
        lines = [self.tokens(line) for line in latex.split("\n") if line.strip()]
        unknown = sorted({t for line in lines for t in line if t not in self.student_token and t not in SPACING})
        if unknown:
            raise ValueError(f"the student cannot write {' '.join(unknown)}")
        if not lines:
            raise ValueError("nothing to write")
        chunks = split_reply(lines, self.chunk_tokens)
        flat = [chunk_tokens(c) for line in chunks for c in line]
        too_long = [to_latex(t) for t in flat if len(t) > MAX_TEXT]
        if too_long:
            raise ValueError(f"the student writes at most {MAX_TEXT} tokens at once: {too_long[0]}")

        width = max(map(len, flat))
        text = torch.tensor([[PAD] * (width - len(t)) + [self.student_token[x] for x in t] for t in flat],
                            device=self.device)
        text_len = torch.tensor([len(t) for t in flat], device=self.device)
        z = self.style(style_strokes)
        kwargs = {"steps": self.steps}
        if z is not None:
            kwargs.update(cond=self.student.style_cond(z.expand(len(flat), -1)), style_guidance=self.style_guidance)
        with self.autocast():
            written = self.student.sample(text, text_len, 0.0, **kwargs)
        inks = []
        for offsets, _, _ in written:
            offsets = offsets.float().numpy()
            xy = np.cumsum(offsets[:, :2] * self.std[:2] + self.mu[:2], axis=0)
            ends = np.flatnonzero(offsets[:, 2] > 0.5) + 1
            inks.append([s for s in np.split(xy, ends) if len(s)])
        strokes = layout_chunks(chunks, inks)
        if place == "correction":
            placed = place_correction(strokes, board_lines, line, board_width)
        else:
            placed = place_reply(strokes, board_lines, place, line, board_width)
        # layout_chunks keeps every stroke, in order, so each line of the reply is a run of them.
        counts = [sum(len(inks[k]) for k in range(start, start + len(c)))
                  for c, start in zip(chunks, np.cumsum([0] + [len(c) for c in chunks]))]
        return {"strokes": [s.round(4).tolist() for s in placed], "chunks": [to_latex(t) for t in flat],
                "styled": z is not None, "line_strokes": [(to_latex(t), n) for t, n in zip(lines, counts)]}


def ms(start):
    return round((time.perf_counter() - start) * 1000)


class Session:
    """One open page: its board, the readings of the board's lines, and the suggestion in progress."""

    def __init__(self, demo, ws):
        self.demo = demo
        self.ws = ws
        self.strokes = []
        self.user = []
        self.cache = {}
        # Lines of written replies on the board, and of the last suggestion, which the page may
        # keep: {"latex", "keys"}, the strokes' bytes as the page sends them back.
        self.groups = []
        self.offered = []
        self.lines = None
        self.current = None
        self.task = None
        self.finishing = set()
        self.closed = False
        # The receive loop and the suggestion task both send.
        self.sending = asyncio.Lock()

    async def send(self, message):
        if self.closed:
            return
        async with self.sending:
            await self.ws.send_text(json.dumps(message))

    async def report_llm(self):
        """Tell the page whether the LLM is up and, if it isn't, once it is."""
        ready = await asyncio.to_thread(self.demo.llm_ready)
        await self.send({"type": "llm", "ready": ready})
        if ready:
            return
        while not await asyncio.to_thread(self.demo.llm_ready):
            await asyncio.sleep(2)
        await self.send({"type": "llm", "ready": True})

    def cancel(self):
        if self.task is not None and not self.task.done():
            self.task.cancel()

    async def handle(self, message):
        kind = message["type"]
        if kind in ("add", "set", "cancel"):
            self.cancel()
        if kind == "add":
            self.strokes = self.strokes + as_arrays(message["strokes"])
            self.user = self.user + message["user"]
        elif kind == "set":
            self.strokes = as_arrays(message["strokes"])
            self.user = list(message["user"])
        if kind in ("add", "set"):
            await self.read()
        elif kind == "log_ink":
            # A line per stroke, since log lines have a length limit.
            strokes = message.pop("strokes")
            print(f"INK {json.dumps({**message, 'count': len(strokes)})}", flush=True)
            for i, stroke in enumerate(strokes):
                print(f"INK-STROKE {i} {json.dumps(stroke)}", flush=True)
            await self.send({"type": "logged", "strokes": len(strokes)})
        elif kind == "suggest":
            self.cancel()
            self.task = asyncio.create_task(self.suggest(message))
            # Not a finally in suggest(): a task cancelled before it starts never runs any of its body,
            # and the page waits for "done" before it asks again.
            self.task.add_done_callback(lambda _, request_id=message["id"]: self.finish(request_id))

    def finish(self, request_id):
        sending = asyncio.create_task(self.send({"type": "done", "id": request_id}))
        # The event loop only holds weak references to tasks.
        self.finishing.add(sending)
        sending.add_done_callback(self.finishing.discard)

    async def read(self):
        self.lines = None
        if not self.strokes:
            self.current = None
            await self.send({"type": "lines", "lines": [], "current": None, "read_ms": 0})
            return
        start = time.perf_counter()
        try:
            on_board = {s.tobytes() for s in self.strokes}
            self.groups = [g for g in self.groups if g["keys"] <= on_board]
            self.groups += [g for g in self.offered if g["keys"] <= on_board and g not in self.groups]
            result = await asyncio.to_thread(self.demo.locked, self.demo.read, self.strokes, self.cache,
                                             self.groups)
        except Exception as e:
            await self.send({"type": "error", "message": f"{type(e).__name__}: {e}"})
            return
        self.lines, self.current = result["lines"], result["current"]
        await self.send({"type": "lines", **result, "read_ms": ms(start)})

    async def suggest(self, message):
        request_id = message["id"]
        # The board can change while this runs (which cancels it), so it works from a copy.
        lines, current = self.lines, self.current
        style = [s for s, user in zip(self.strokes, self.user) if user] if message.get("style") else []
        try:
            if lines is None:
                raise ValueError("the board has not been read")
            board_lines = [{"latex": line["latex"], "box": line["box"]} for line in lines]
            if message["mode"] == "tutor":
                await self.correct(request_id, board_lines, current, style, message["board_width"])
                return
            start = time.perf_counter()
            instruction = message["instruction"] if message["mode"] == "instruction" else None
            reply = await self.demo.ask(board_lines, current, instruction, message["board_width"])
            await self.send({"type": "reply", "id": request_id, **reply, "llm_ms": ms(start)})
            if reply["latex"]:
                start = time.perf_counter()
                written = await asyncio.to_thread(self.demo.locked, self.demo.write, reply["latex"], style,
                                                  board_lines, reply["place"], reply["line"],
                                                  message["board_width"])
                keys = [s.tobytes() for s in as_arrays(written["strokes"])]
                self.offered, start_key = [], 0
                for latex, n in written.pop("line_strokes"):
                    self.offered.append({"latex": latex, "keys": frozenset(keys[start_key:start_key + n])})
                    start_key += n
                await self.send({"type": "ink", "id": request_id, **written, "write_ms": ms(start)})
        except Exception as e:
            await self.send({"type": "error", "id": request_id, "message": f"{type(e).__name__}: {e}"})

    async def correct(self, request_id, board_lines, current, style, board_width):
        start = time.perf_counter()
        reply = await self.demo.ask_corrections(board_lines, current)
        await self.send({"type": "corrections", "id": request_id, **reply, "llm_ms": ms(start)})
        for index, correction in enumerate(reply["corrections"]):
            start = time.perf_counter()
            try:
                written = await asyncio.to_thread(self.demo.locked, self.demo.write, correction["latex"], style,
                                                  board_lines, "correction", correction["line"], board_width)
            except ValueError as e:
                # One the student can't write doesn't hold back the others.
                await self.send({"type": "error", "id": request_id, "message": f"line {correction['line'] + 1}: {e}"})
                continue
            del written["line_strokes"]
            await self.send({"type": "correction_ink", "id": request_id, "index": index, **written,
                             "write_ms": ms(start)})


def make_app(demo, password=None, idle_seconds=None):
    app = FastAPI()

    @app.get("/", response_class=HTMLResponse)
    def page():
        with open(PAGE, encoding="utf-8") as f:
            return f.read()

    @app.websocket("/ws")
    async def board(ws: WebSocket):
        # Accepted before the token is checked, since a browser can't see why a handshake was refused. The
        # reason is a message because Modal's proxy replaces close codes.
        await ws.accept()
        if password is not None and not token_valid(ws.query_params.get("token", ""), password):
            await ws.send_json({"type": "closing", "reason": "token"})
            await ws.close()
            return
        session = Session(demo, ws)
        reporting = asyncio.create_task(session.report_llm())
        try:
            while True:
                await session.handle(await asyncio.wait_for(ws.receive_json(), idle_seconds))
        except WebSocketDisconnect:
            session.closed = True
            session.cancel()
        except TimeoutError:
            session.closed = True
            session.cancel()
            await ws.send_json({"type": "closing", "reason": "idle"})
            await ws.close()
        finally:
            reporting.cancel()

    return app


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--student", required=True, help="text-to-ink student checkpoint (best: a style spline flow)")
    ap.add_argument("--recognizer", required=True, help="ink-to-LaTeX recognizer checkpoint")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--model", default="claude-opus-5-5", help="Claude model for suggestions")
    ap.add_argument("--llm-url", help="OpenAI-compatible endpoint to ask instead of Claude, e.g. vLLM's "
                                      "http://localhost:8001/v1")
    ap.add_argument("--llm-model", default="llm", help="model name the --llm-url server serves")
    ap.add_argument("--llm-effort", default="low", help="how much the --llm-url model thinks: none, low, ...")
    ap.add_argument("--chunk-tokens", type=int, default=8,
                    help="most tokens (characters, for words) the student writes at once")
    ap.add_argument("--steps", type=int, help="Euler steps the student samples with (default: the checkpoint's)")
    ap.add_argument("--style-guidance", type=float, default=1.0,
                    help="style guidance scale for a style student (see sample_style.py)")
    ap.add_argument("--require-token", action="store_true",
                    help="only serve pages with a token from demo_door.py, signed with DEMO_PASSWORD (from the "
                         "environment or .env)")
    ap.add_argument("--idle-minutes", type=float, help="disconnect a page after this long without a message")
    args = ap.parse_args()
    load_env(ENV_FILE)
    password = os.environ.get("DEMO_PASSWORD", "") if args.require_token else None
    if password == "":
        ap.error("DEMO_PASSWORD is empty")
    idle_seconds = args.idle_minutes * 60 if args.idle_minutes else None
    demo = Demo(args)
    print(f"serving on http://{args.host}:{args.port}", flush=True)
    # Modal's proxy drops a connection that sends compressed frames.
    uvicorn.run(make_app(demo, password, idle_seconds), host=args.host, port=args.port, log_level="warning",
                ws_per_message_deflate=False)
