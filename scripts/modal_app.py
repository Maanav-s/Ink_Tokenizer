"""Host the stylus demo (scripts/demo_server.py) on Modal.

A small GPU container runs the demo server with the recognizer and the student, and a Modal Model
API (a hosted open model, billed per token) answers in place of Claude. The LLM's python tool runs in
a Modal Sandbox of its own (python_tool.py). The container stops SCALEDOWN after the last page is
closed or idle, and the sandbox once it has been unused for 10 minutes.

From .env come the Modal token (MODAL_TOKEN_ID, MODAL_TOKEN_SECRET), DEMO_KEY, which visitors need
in the URL as ?key=..., and LLM_API_KEY, a Modal proxy token as "<wk-...>.<ws-...>". Only the last
two are uploaded.

Usage (from the repository root, with the `demo` extra):
  uv run --env-file .env modal volume create ink-demo-models
  uv run --env-file .env modal volume put ink-demo-models <checkpoint.pt> /student.pt
  uv run --env-file .env modal volume put ink-demo-models <checkpoint.pt> /recognizer.pt
  uv run --env-file .env modal workspace proxy-tokens create --name ink-demo   # -> LLM_API_KEY
  uv run --env-file .env modal workspace proxy-tokens allow <wk-...> main
  uv run --env-file .env modal endpoint create --shared --name ink-demo-llm --model Qwen/Qwen4-35B-A3B
  uv run --env-file .env modal deploy scripts/modal_app.py
  uv run --env-file .env modal app stop ink-demo          # take it down
"""
import subprocess

import modal

LLM = "Qwen/Qwen4-35B-A3B"
# From `modal endpoint info ink-demo-llm`.
LLM_URL = "https://maanav-s--ep-ink-demo-llm-server.us-west.modal.direct/v1"
MODELS = "/models"
PORT = 8000
MINUTES = 60
SCALEDOWN = 5 * MINUTES

image = (
    modal.Image.debian_slim(python_version="3.13")
    # Triton, which mamba-ssm imports, builds its kernel launchers with a C compiler at runtime.
    .apt_install("gcc", "libc6-dev")
    .uv_sync(extras=["model", "demo", "render"])
    .add_local_dir("scripts", "/app/scripts", ignore=["**/__pycache__", "legacy_v0"])
    .add_local_dir("fonts", "/app/fonts")
)
app = modal.App("ink-demo", image=image)
models = modal.Volume.from_name("ink-demo-models")


@app.function(
    # Next to the LLM: from the default us-east each of its answers took 0.3 s longer. Modal bills 1.75x
    # for a pinned region.
    region="us-west",
    # Fixed when a function is first deployed: changing it takes a new function name, so a new address.
    routing_region="us-west",
    gpu="T4",
    cpu=2,
    memory=8192,
    volumes={MODELS: models},
    secrets=[modal.Secret.from_local_environ(["DEMO_KEY", "LLM_API_KEY"])],
    # Each visitor's board lives in the server's memory, and one GPU is the most this may bill.
    max_containers=1,
    scaledown_window=SCALEDOWN,
    # An open page is one request for as long as it stays connected.
    timeout=24 * 60 * MINUTES,
)
@modal.concurrent(max_inputs=50)
@modal.web_server(PORT, startup_timeout=3 * MINUTES)
def web():
    subprocess.Popen([
        "python", "/app/scripts/demo_server.py", "--host", "0.0.0.0", "--port", str(PORT),
        "--student", f"{MODELS}/student.pt", "--recognizer", f"{MODELS}/recognizer.pt",
        "--llm-url", LLM_URL, "--llm-model", LLM, "--llm-effort", "low",
        "--require-key", "--idle-minutes", "5"])
