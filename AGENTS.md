# Ink Tokenizer — Agent Guide

Read this file before making changes. It defines what this project is for and,
just as importantly, what it deliberately will not do.

## Project Objective

### What We're Building

An AI model that recognizes engineering work as it's being handwritten on a
whiteboard (or digital tablet) and autocompletes the **structural** next step
inline — the way code autocomplete works, but for handwriting and diagrams.

### Scope

- **Context:** engineers using a whiteboard in a meeting/design session
- **Input:** handwritten math, truth tables, and circuit/block diagrams
- **Output:** inline, low-confidence-tolerant suggestions limited to:
  - Structural completion (e.g., remaining truth table rows, repeated diagram
    scaffolding, table/timeline headers)
  - Simple, near-zero-error-rate arithmetic (tentative — may be cut)
- **Explicitly out of scope:** solving equations/integrals, generating graphs,
  or predicting diagram/design *content* (anything where a wrong suggestion
  could mislead rather than just save time)

If a proposed feature predicts *content* rather than *structure*, it is out of
scope by default. Raise it rather than building it.

### Core ML Problems to Solve

1. **Recognition** — parse messy, in-progress handwritten math, tables, and
   diagrams into a structured representation, in real time, on a
   shared/multi-writer surface
2. **Suggestion generation** — given partial structure, predict the correct
   structural completion with very high precision
3. **Confidence gating** — suppress suggestions below a strict confidence
   threshold; a visible wrong suggestion in a live meeting is worse than no
   suggestion at all

### Success Criteria for the ML Component

- Near-zero rate of visibly incorrect suggestions (trust is the product)
- Low enough latency to feel like "autocomplete," not "chat response"
- Robust to messy handwriting, multiple writers, and partial/in-progress
  strokes

### Training Data

Training data is **synthesized**. An LLM generates whiteboard notes and
diagrams in a structured form. A text-to-ink model renders the text as
handwriting, and heuristics such as artificial jitter make the diagrams look
hand-drawn. Together they produce timed stroke pages whose structure labels
come for free. The first text-to-ink model will be an existing handwriting
synthesis implementation
([pytorch-handwriting-synthesis-toolkit](https://github.com/X-rayLaser/pytorch-handwriting-synthesis-toolkit)).
A self-trained Mamba SSM may replace it later. See
[docs/synthetic_data.md](docs/synthetic_data.md) for the pipeline and its
risks. Most importantly, evaluation must still use real handwriting.

## What This Means in Practice

- **Precision over recall.** Showing nothing is an acceptable outcome. Showing
  something wrong is not. Default to suppressing a suggestion when unsure.
- **Confidence is a first-class output**, not an afterthought bolted on at the
  end. Anything that produces a suggestion should also produce a calibrated
  score that the gate can act on.
- **Latency is a correctness constraint.** A late suggestion is a wrong
  suggestion, because the writer has already moved on.
- **Inputs are partial by definition.** Strokes arrive mid-symbol, mid-row, and
  from more than one person at once. Code and models should assume incomplete,
  interleaved input rather than clean finished artifacts.

## Repository State

Early scaffold — Python 3.13, managed with `uv`. All dependencies are
optional extras: `render` (Hershey-Fonts, Pillow), `model` and `demo`
(anthropic, FastAPI, uvicorn, websockets, modal).

- [pyproject.toml](pyproject.toml) — project metadata
- [main.py](main.py) — placeholder entry point
- [docs/synthetic_data.md](docs/synthetic_data.md) — synthetic training data
  plan
- [docs/slurm.md](docs/slurm.md) — running jobs on Slurm
- [docs/experiments.md](docs/experiments.md) — past and planned experiments
- [artifacts/](artifacts/README.md) — sample synthetic pages: content,
  layouts, clean and handwriting-like InkML renders. `artifacts/` is
  gitignored, so new pages need `git add -f`.
- Synthetic page pipeline (in `scripts/`; needs the `render` extra):
  - [docs/content_prompt.md](docs/content_prompt.md) — prompt and schema for
    LLM-written `content.json` (content only, no coordinates).
  - [validate_page.py](scripts/validate_page.py) — content checks (truth
    tables, Boolean expressions, circuit simulation, numeric equations),
    layout checks, and ink-overlap checks on rendered ink.
  - [layout_engine.py](scripts/layout_engine.py) — content -> layout.json
    from a layout seed: placement, styles, writing order, mistakes, a second
    writer. It uses [diagram_layout.py](scripts/diagram_layout.py)
    (flowcharts, circuits, schematics with orthogonal routing),
    [math_typeset.py](scripts/math_typeset.py) (LaTeX subset) and
    [targets.py](scripts/targets.py) (structural completion targets).
  - [render_inkml.py](scripts/render_inkml.py) — layout -> InkML, labelled
    per item and per character or shape part. It uses
    [fonts.py](scripts/fonts.py) (single-stroke fonts, pool metrics),
    [shapes.py](scripts/shapes.py),
    [hand_noise.py](scripts/hand_noise.py) (handwriting-like variation at
    the writer, line, character and stroke levels, rather than i.i.d.
    Gaussian noise) and [digitizer.py](scripts/digitizer.py) (capture
    artefacts).
  - [render_batch.py](scripts/render_batch.py) — layouts x fonts x seeds,
    rejecting renders whose text ink collides.
  - [inkml_to_png.py](scripts/inkml_to_png.py) — rasterize InkML for
    inspection.
  - [muse_page.py](scripts/muse_page.py) — has Meta's Muse Spark
    (`MUSE_API_KEY` in `.env`; Contributor mode by default, so Meta may
    train on the prompts and replies) write `content.json`, retrying with the
    validator's errors, then lays it out and renders it. `--variant` is
    `whiteboard` (docs/content_prompt.md) or a student's worked solutions to
    `--assignment` (docs/content_prompts/: math, logic, circuits,
    physics, writing). Each page draws style knobs (numbering, answer
    marking, notation, truth-table row order, ...) from `--style-seed`
    (default: the page id), recorded in the content's provenance. Sample
    assignments are in docs/prompts/.
  - `layout_engine.py --paper letter|a4` lays a page out on paper at
    whiteboard scale, in one or two columns filled in reading order, and
    `render_inkml.py` scales the ink to paper mm (page `scale`).
  - [student_text.py](scripts/student_text.py) — `render_inkml.py
    --student <checkpoint>` writes text items with the text-to-ink student,
    a word's 3-4 characters at a time, in the student's own stroke order.
  - [fonts/](fonts/README.md) holds OFL-licensed single-line SVG fonts.
  - `scripts/legacy_v0/` — generators for the old hand-placed v0 pages,
    kept for reference; the current renderer does not read v0 layouts.
- Ink format: **InkML**, with X/Y in mm and T in seconds.
- Text-to-ink teacher (needs the `model` extra):
  - [teacher_model.py](scripts/teacher_model.py) — the pretrained Graves
    synthesis network from pytorch-handwriting-synthesis-toolkit, ported to
    current torch (verified to sample identically to the original) with
    batched sampling and per-point character alignment.
  - [fetch_teacher.py](scripts/fetch_teacher.py) — downloads its pinned
    checkpoint into `models/teacher/` (gitignored).
  - [text_to_ink.py](scripts/text_to_ink.py) — the text + style -> labelled
    strokes interface (writing order, no timestamps). It rejects lines and
    priming that are clearly broken. It cannot detect misspelled words,
    which the teacher produces often.
- Mamba text-to-ink student, distilled from the teacher (bootstrap until
  IAM-OnDB access arrives; it inherits the teacher's misspellings):
  - [make_corpus_lines.py](scripts/make_corpus_lines.py) — the line list
    (dictionary prose + charset-limited notation + page strings). Stdlib
    only; run it on the host, which has the word list.
  - [generate_teacher_corpus.py](scripts/generate_teacher_corpus.py) —
    teacher samples as `.npz` shards; resumable and splittable across jobs.
    About 20-25% of the teacher's attempts are rejected.
  - [generate_corpus.sh](scripts/generate_corpus.sh) — runs it on a list of
    GPUs, one job per GPU over a split shard range, then pushes once.
  - [corpus_artifact.py](scripts/corpus_artifact.py) — keeps the shards in
    a W&B dataset artifact (`push`/`pull`). Generation, training and eval
    take `--wandb-entity`, `--wandb-project` and `--artifact`. Training
    records which artifact version it used and trains on exactly those
    shards.
  - [ink_corpus.py](scripts/ink_corpus.py) — model-agnostic shard loader and
    length-bucketed batching (reusable by other student architectures).
  - [mathwriting_corpus.py](scripts/mathwriting_corpus.py) — converts the
    human inks of MathWriting (`data/mathwriting-2024`, real handwritten
    LaTeX) into the same shard format: `train/` becomes the training shards
    and `valid/` the last shard (the held-out one). Labels use the `latex`
    tokenizer from `ink_corpus.split_text`: `\frac`, `\alpha`, `\\` and
    `\begin{matrix}` are one token each (meta.json `tokenizer`; `charset`
    holds the tokens, and `MAX_TEXT` counts tokens). Inks are scale-normalized
    by median stroke size and resampled by arc length. There is no
    per-point alignment (`chars` = -1), so the index head only learns when
    to stop on this data, and `char_acc` measures that.
    [fetch_mathwriting.sh](scripts/fetch_mathwriting.sh) downloads the
    dataset and runs the conversion. Train on it with `--artifact none`.
  - [iamondo_corpus.py](scripts/iamondo_corpus.py) — converts IAMonDo
    (`data/IAMonDo-db-1.0`, real handwritten documents with text, tables,
    diagrams and markings) into the same shard format, one Textline per
    entry, one shard per official fold with `--held-out` (default 4) last.
    Labels are per word, not per character (`chars` = -1); extra shard keys
    map every point to its element (`elements`, `element_types`,
    `element_spans` as token ranges) and back to page millimetres
    (`origins`, `units`). `read_document()` parses a whole page (strokes in
    mm, upright, plus the annotation tree) for page-level work.
  - [deepwriting_corpus.py](scripts/deepwriting_corpus.py) and
    [brush_corpus.py](scripts/brush_corpus.py) — convert DeepWriting's
    extended dataset (IAM-OnDB lines plus the authors' writers, 294 in all)
    and BRUSH (170 writers, random words and symbols) into the same format,
    reading their zips in place, with real per-point `chars`. DeepWriting's
    character ranges come from its authors' recognizer, so they are aligned
    to the prompt text and unmatched points stay -1. BRUSH's pickles are
    read with an unpickler that only rebuilds numpy arrays. Each holds out
    every 20th writer as its validation shard. Shared code is in
    [text_corpus.py](scripts/text_corpus.py). **DeepWriting's license forbids
    distribution**: never push its corpus, or a pool containing it, to W&B.
  - [pool_corpus.py](scripts/pool_corpus.py) — pools MathWriting with any of
    these text corpora into `data/pooled_corpus` for one recognizer: text
    lines become `\text{...}` (labels shifted to match), MathWriting's
    shards and vocabulary come first, and every corpus's last shard goes into
    the validation shard with a per-line `sources` entry, which
    `train_recognizer.py` scores apart (`val_iamondo_*`, `val_brush_*`, ...).
    Lines also carry `writers` ("deepwriting/<id>", "brush/<id>", "" where
    unknown) for the style student; `--fonts data/font_corpus` adds up to
    `--font-lines` font lines, each font a writer.
  - [fetch_datasets.sh](scripts/fetch_datasets.sh) — downloads and converts
    IAMonDo, DeepWriting, BRUSH and MathWriting (or the ones named), then
    pools them. It needs `--accept-licenses` for DeepWriting and BRUSH.
  - [mixed_corpus.py](scripts/mixed_corpus.py) — merges the MathWriting and
    teacher corpora into `data/mixed_corpus`, so one model writes formulas and
    plain text. A teacher line becomes `\text{...}` (MathWriting has no
    `\text`, so the wrapper selects the teacher's hand), and its ink is
    rescaled, resampled and normalized as MathWriting's is. The vocabulary is
    MathWriting's with the new tokens appended, so a flow checkpoint trained
    on MathWriting can continue on it (`train_flow.py --init-from`). The last
    shard holds both validation sets. Train on it with `--artifact none`.
  - [font_corpus.py](scripts/font_corpus.py) — renders every unique
    MathWriting train label in single-stroke fonts (default EMSReadability
    and EMSTech, clean strokes) with the page pipeline's typesetter, and adds
    the inks to a base corpus (MathWriting's or the mixed one) as
    `\typeset{label}`, so a model learns exact layouts and tokens while
    writing in the human hand when the wrapper is left out. Rendered points
    are aligned to their tokens, so `char_ce` trains on them. The base's
    validation shard stays last, so validation is on human ink only. Train on
    it with `--artifact none`. MathWriting's `valid` labels are rendered into
    `font_valid.npz` (not a shard), which only the recognizer validates on.
  - [student_model.py](scripts/student_model.py) — Mamba2 decoder over
    `[text, SEP, ink]`, with residual cross-attention before the mixture-density
    and character-index heads. New runs default to `--conditioning unpadded`:
    equal-token-count batches and prefix trimming keep PAD out of Mamba.
    `--conditioning transformer` encodes text into 32 learned contextual slots
    for the Mamba prefix and cross-attention memory. Text conditioning is cached
    during sampling. Four attention heads are the default (`--cross-attention-heads
    0` disables it). Checkpoint resumes preserve the saved architecture; older
    checkpoints retain `legacy` left-padding. Use a fresh run directory for a
    new architecture.
  - [train_conditioning.sh](scripts/train_conditioning.sh) — cluster entry point
    for `unpadded` and `transformer` variants on `teacher` or `mathwriting` data,
    with separate run directories. See [docs/text_conditioning.md](docs/text_conditioning.md)
    for architecture details, training commands, and evaluation limitations.
  - [train_student.py](scripts/train_student.py) — training; resumes from
    its run directory. Every `--sample-every` steps it draws held-out lines
    as written by the teacher and by the student, alternating rows, into
    `<run-dir>/samples/` and W&B.
  - [sample_student.py](scripts/sample_student.py) — preview, and a failure
    rate by line length next to the teacher's rejection rate.
  - [flow_model.py](scripts/flow_model.py) — flow-matching alternative to
    the Mamba student: a transformer that generates a whole line at once as
    absolute positions plus a pen channel, with the point count predicted
    from the text (the length head's most likely bin; `--sample-length
    sample` draws from it instead). Each ink is scaled to unit height, so the model does not
    choose a size: whoever places a sample supplies its box. [train_flow.py](scripts/train_flow.py) trains it with the
    same run directory, corpus and W&B conventions as `train_student.py`;
    `sample_student.py` loads either kind of checkpoint. Its losses are not
    comparable with the Mamba student's `ink_nll`. `--stretch-prob` trains
    on inks resampled to other point counts (`ink_corpus.resample_ink`), so
    the flow copes with a count that is off.
  - [train_reflow.py](scripts/train_reflow.py) — reflows a flow checkpoint
    into one that writes in a few Euler steps without guidance, by training
    on (noise, ink) pairs the checkpoint itself generates. The step count
    and guidance a flow model is sampled with are stored in its config.
  - [train_flow_legibility.py](scripts/train_flow_legibility.py) — fine-tunes
    a flow checkpoint with an added loss: the frozen recognizer's
    cross-entropy on the one-step estimate of the finished ink, weighted by
    t³ so nearly finished ink counts most (`--legibility-t-min` can also cut
    off the early times); the flow losses are unchanged. It takes
    `--stretch-prob` like `train_flow.py`.
  - [length_sweep.py](scripts/length_sweep.py) — writes held-out labels from
    the same noise at the true point count, scaled versions of it, and the
    length head's argmax and draw, and has the recognizer read each, to test
    whether a wrong point count causes loops and repeated symbols. Results
    and drawings go to W&B (job type "length_sweep").
  - Spline flow student — **the default text-to-ink student**; start new
    text-to-ink work from it (the point flow student above is the baseline).
    It is the flow student writing each stroke's B-spline control points
    instead of its points (docs/experiments.md, "Splines instead of points";
    `models/student/spline_flow`, W&B `splineDecoder` run `41721da5`).
    [spline_corpus.py](scripts/spline_corpus.py) fits every stroke of a
    corpus with a clamped cubic B-spline, about one control point per
    `--points-per-control` points (default 4; about 3.3 on MathWriting,
    since short strokes keep at least two), and writes the same shard format
    to `data/spline_corpus` (meta.json `spline` names the source).
    [spline_flow_model.py](scripts/spline_flow_model.py) is `FlowStudent`
    with length bins of 2 control points, and its `sample()` decodes the
    splines into dense ink, so `sample_student.py` and `visualize_flow.py`
    (with `--corpus <source>`) load it as they do the flow student.
    [train_spline_flow.py](scripts/train_spline_flow.py) trains it (no
    `--init-from` or `--stretch-prob`). Its losses are over control points,
    so they are not comparable with the point flow student's.
    `train_flow_legibility.py` fine-tunes it too (it decodes x̂1 into dense
    ink, differentiably, for the recognizer), and `measure_legibility.py`
    scores it against its source corpus's real ink by default.
    [style_flow_model.py](scripts/style_flow_model.py) adds a writer style:
    a VAE-style latent z from reference inks (other lines by the same
    writer, or a crop of the line itself when the writer is unknown), added
    to the time embedding of every block, with a KL held near `--kl-target`
    nats by an adaptive weight and a supervised contrastive loss on z's mean
    (negatives from the same source only), through a projection head
    (`--projection-dim`) so the head, not z, collapses each writer's lines;
    `sample_style.py` compares style guidance scales on held-out writers. [train_style_flow.py](scripts/train_style_flow.py) trains it,
    optionally `--init-from` a plain spline flow checkpoint (it starts out
    writing exactly as that one). `val_style_gain` is the validation flow
    loss without a style minus with one, on writers unseen in training;
    `val_id_acc` (against `val_id_chance`) is how well z tells those writers
    apart, and `grad_*` show which loss term drives the style encoder.
  - [hybrid_model.py](scripts/hybrid_model.py) — Mamba + attention student
    at the flow student's width, depth and text encoder (about 32M
    parameters each), to compare writing point by point with flow matching
    at equal size. It has the Mamba student's heads and loss, so their
    `ink_nll` values are comparable. Every block attends to the text and to
    summaries of the strokes finished so far, and each point's input
    includes the pen's position. [train_hybrid.py](scripts/train_hybrid.py)
    trains it, with `--init-from` as in `train_flow.py`; `sample_student.py`
    loads its checkpoints.
  - [checkpoint_artifact.py](scripts/checkpoint_artifact.py) — keeps a run
    directory's `checkpoint.pt` and `metrics.jsonl` in a W&B model artifact
    (`student-<run name>`, aliased `step-<step>`), so cluster checkpoints can
    be pulled onto the workstation (`push`/`pull`).
- [demo_server.py](scripts/demo_server.py) — stylus demo (FastAPI server +
  [demo/index.html](scripts/demo/index.html), over one WebSocket: the server
  holds the board and re-reads only the lines that changed as they are
  written, so a pause only waits on Claude and the writer; a pen-down cancels
  the suggestion in progress, Claude's request included, and the status line
  shows each stage's time): the board is cut
  into lines of handwriting and the recognizer reads each line, Claude
  replies in LaTeX limited to the student's vocabulary (following a typed
  instruction, or, in Autocomplete mode, the default, suggesting what comes next after a
  pause: the rest of the line or the next line), possibly over several lines,
  along with where it goes relative to one line (continue it, or below,
  above, right or left of it), and the student's ink is drawn there at the
  user's text height on the same board in blue. Tapping the suggestion
  keeps it; writing anything else dismisses it. **Tutor mode is
  experimental** and an exception to the scope above, since it judges content:
  after a pause the LLM lists the lines with a mistake, the page draws a red
  squiggle under each, and the student writes the corrected line in red above
  it (beside it when there is no space). The marks are not board ink; they
  stay until the next check, Undo or Clear. A toolbar has a pen, a stroke eraser, pen colours and undo/redo. The student writes the reply a few tokens at
  a time (`--chunk-tokens`) and, if it is a style student, in the style of
  the user's own ink (`--style-guidance`). iPad browsers deliver pen samples
  twice (WebKit bug 316105), so the page takes each sample once, by
  timestamp. When a board is misread, **Send ink** logs its raw strokes on the
  server (lines starting `INK`): look at those before blaming the
  recognizer. The heuristics (line splitting,
  cutting the reply into chunks, laying chunks out by their typeset boxes,
  placing the reply)
  are in [demo_heuristics.py](scripts/demo_heuristics.py). The model has
  one optional tool, `python` ([python_tool.py](scripts/python_tool.py): SymPy
  and NumPy in a Modal Sandbox, without network or keys; it needs
  `MODAL_TOKEN_ID` and `MODAL_TOKEN_SECRET` in `.env`), and decides itself
  when to use it: keep it that way rather than adding rules or forced calls. A
  kept suggestion is re-read as the LaTeX it was written from, not by the
  recognizer. The Claude step
  needs the `demo` extra (`anthropic`) and `ANTHROPIC_API_KEY` in `.env`
  (copy `.env.example`) or the shell. With `--llm-url`, an OpenAI-compatible
  server (for vLLM, start it with `--enable-auto-tool-choice` and the
  model's `--tool-call-parser`) answers instead of Claude, replying in plain
  text (place and line, then the LaTeX): asked for JSON, Qwen4 never called
  the tool and garbled backslashes.
- [modal_app.py](scripts/modal_app.py) — hosts the demo on Modal (its
  docstring has the commands): a T4 container runs the demo
  server, with the checkpoints in a private volume, and a Modal Model API
  (hosted Qwen4 35B A3B, billed per token, `LLM_API_KEY`) answers in place of
  Claude.
  Visitors open a password page ([demo_door.py](scripts/demo_door.py), a small
  CPU container that is always on); the GPU container only starts once the
  password (`DEMO_PASSWORD`) is given, and a page idle for 5 minutes
  is disconnected until the next pen-down, so the container can stop.
  Changing `DEMO_PASSWORD` (which logs everyone out), `LLM_API_KEY` or the Modal token in `.env` takes a
  redeploy. It runs in us-west, next to the LLM, which saves about 0.5 s per
  suggestion at 1.75x Modal's base price.
- Environment: uv on the host, with `.venv` synced to `uv.lock` (uv fetches
  Python 3.13 itself). The host needs a C compiler, because Triton builds its
  kernel launchers at runtime. The `model` extra pins torch 2.9 and prebuilt
  CUDA 12 wheels of mamba-ssm / causal-conv1d from GitHub releases; bump them
  together.

Common commands:

```bash
uv sync --all-extras                              # once, and after uv.lock changes
uv run python scripts/fetch_teacher.py
uv run python scripts/text_to_ink.py "Hello world" --out hello.png
CUDA_VISIBLE_DEVICES=0 uv run <command>           # on GPU 0

# Student pipeline (generation and training belong on a cluster). W&B flags
# are optional; without --wandb-project everything stays local.
WB="--wandb-entity <entity> --wandb-project <project>"
python3 scripts/make_corpus_lines.py              # data/teacher_corpus/lines.txt
scripts/generate_corpus.sh 0,1,2,3 0 64 $WB          # shards 0-63 split over GPUs 0-3, one push at the end
uv run python scripts/corpus_artifact.py push $WB   # e.g. after a race
uv run python scripts/corpus_artifact.py pull $WB [--artifact teacher_corpus:v3]
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_student.py --run-dir models/student/<name> $WB
# MathWriting student: download and convert on each cluster (no artifact),
# W&B for metrics only.
scripts/fetch_mathwriting.sh                      # data/mathwriting-2024 -> data/mathwriting_corpus
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_student.py --run-dir models/student/<name> \
    --corpus data/mathwriting_corpus --artifact none $WB
CUDA_VISIBLE_DEVICES=0 uv run python scripts/sample_student.py \
    --checkpoint models/student/<name>/checkpoint.pt --eval 1000 $WB
# IAMonDo: real handwritten documents, word-aligned text lines.
curl -fL http://www.iapr-tc11.org/dataset/IAMonDo/IAMonDo-db-1.0.tar.gz | tar xz -C data
uv run python scripts/iamondo_corpus.py          # data/IAMonDo-db-1.0 -> data/iamondo_corpus
# A recognizer on it: an epoch is about 80 batches, so far fewer steps than on MathWriting.
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_recognizer.py --run-dir models/recognizer/<name> \
    --corpus data/iamondo_corpus --steps 20000 --eval-every 500 $WB
# All human handwriting (IAMonDo, DeepWriting, BRUSH) pooled with MathWriting, and a recognizer on the pool.
scripts/fetch_datasets.sh --accept-licenses       # data/pooled_corpus; about 4 GB of downloads with MathWriting
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_recognizer.py --run-dir models/recognizer/<name> \
    --corpus data/pooled_corpus --artifact none $WB
# Formulas and plain text in one flow student, continuing from a MathWriting one.
uv run python scripts/mixed_corpus.py   # needs both corpora; writes data/mixed_corpus
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_flow.py --run-dir models/student/<name> \
    --corpus data/mixed_corpus --artifact none --init-from models/student/<mathwriting run>/checkpoint.pt $WB
# Font-rendered labels added to MathWriting (or --base data/mixed_corpus), continuing a MathWriting flow student.
uv run python scripts/font_corpus.py   # needs data/mathwriting-2024 and the base corpus; writes data/font_corpus
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_flow.py --run-dir models/student/<name> \
    --corpus data/font_corpus --artifact none --init-from models/student/<mathwriting run>/checkpoint.pt $WB
# The hybrid student on MathWriting (--init-from then continues it on the mixed corpus, as above).
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_hybrid.py --run-dir models/student/mathwriting_hybrid \
    --corpus data/mathwriting_corpus --artifact none $WB
# Recognizer on human math, font renders and teacher text: pull the teacher
# shards and fetch MathWriting first. Each eval scores human math (val_*), teacher text (val_text_*)
# and font renders of valid labels (val_font_*) apart, and draws each one's 10 worst reads.
uv run python scripts/mixed_corpus.py
uv run python scripts/font_corpus.py --base data/mixed_corpus --out-dir data/font_mixed_corpus
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_recognizer.py --run-dir models/recognizer/<name> \
    --corpus data/font_mixed_corpus --artifact none $WB
# Spline flow student (the default): control points instead of points.
uv run python scripts/spline_corpus.py --source data/mathwriting_corpus --out-dir data/spline_corpus
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_spline_flow.py --run-dir models/student/<name> \
    --corpus data/spline_corpus --accumulate 2 $WB
# Style student: pool with writers (and fonts), convert, train from a plain spline flow checkpoint.
uv run python scripts/pool_corpus.py --fonts data/font_corpus --out-dir data/pooled_corpus
uv run python scripts/spline_corpus.py --source data/pooled_corpus --out-dir data/pooled_spline_corpus
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_style_flow.py --run-dir models/student/<name> \
    --corpus data/pooled_spline_corpus --init-from models/student/pooled_spline_flow/checkpoint.pt --accumulate 2 $WB
CUDA_VISIBLE_DEVICES=0 uv run python scripts/measure_legibility.py --student models/student/spline_flow/checkpoint.pt \
    --recognizer models/recognizer/<run>/checkpoint.pt $WB
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_flow_legibility.py --run-dir models/student/<name> \
    --init-from models/student/spline_flow/checkpoint.pt --recognizer models/recognizer/<run>/checkpoint.pt $WB
# Try checkpoints in the demo: locally (http://localhost:8000), or hosted, where a running
# container keeps the old ones until it is stopped.
CUDA_VISIBLE_DEVICES=0 uv run python scripts/demo_server.py --student models/student/<name>/checkpoint.pt \
    --recognizer models/recognizer/<name>/checkpoint.pt
MODAL="uv run --env-file .env modal"
$MODAL volume put ink-demo-models models/student/<name>/checkpoint.pt /student.pt --force   # or /recognizer.pt
$MODAL container list && $MODAL container stop <id>
$MODAL app logs ink-demo --since 1h --timestamps --search INK   # boards sent with "Send ink"
# Reflow a flow student to sample in --student-steps Euler steps (default 4).
CUDA_VISIBLE_DEVICES=0 uv run python scripts/train_reflow.py --run-dir models/student/<name>_reflow \
    --teacher models/student/<name>/checkpoint.pt $WB
# Checkpoints: push on the cluster, pull here (latest, :v3 or :step-20000).
uv run python scripts/checkpoint_artifact.py push --run-dir models/student/<name> $WB
uv run python scripts/checkpoint_artifact.py pull --run-dir models/student/<name> $WB
```

Give each cluster or job its own `--first-shard` range; a shard index
generated in two places has the same name, and the artifact keeps one copy.
W&B credentials come from `WANDB_API_KEY` or `wandb login` (`~/.netrc`).
W&B's run files go in `wandb/` unless `WANDB_DIR` is set.

`uv sync --extra <one>` uninstalls the other extra, so always sync with
`--all-extras`. `uv run` only adds what is missing. Jobs that start together
must not sync the same `.venv` at once: sync once beforehand and give them
`uv run --no-sync` (or `UV_NO_SYNC=1`).

Where `$HOME` has a small quota (tacc), point the caches at the checkout
before syncing or running anything:

```bash
export UV_CACHE_DIR=$PWD/.cache/uv UV_PYTHON_INSTALL_DIR=$PWD/.cache/uv-python
export TRITON_CACHE_DIR=$PWD/.cache/triton
export WANDB_DIR=$PWD/.cache/wandb WANDB_CACHE_DIR=$PWD/.cache/wandb/cache WANDB_DATA_DIR=$PWD/.cache/wandb/data
mkdir -p "$WANDB_DIR"
```

On tacc, sync on the login node, then wrap the same commands in
`scripts/submit_slurm.sh -- ` with `uv run --no-sync` (see docs/slurm.md).
Compute nodes need outbound internet for W&B. Mamba2's Triton kernels compile
on first use (about a minute).

Update this section as real structure lands (synthetic data pipeline,
recognition model, suggestion model, evaluation harness).

## Conventions

- Keep the scope boundary above visible in code and docs: name modules for what
  they do structurally, not for "solving" anything.
- Evaluation should report the false-suggestion rate separately from accuracy;
  an aggregate number hides the metric that actually matters here.
