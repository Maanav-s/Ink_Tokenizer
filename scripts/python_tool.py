"""Run Python a language model wrote, in a Modal Sandbox with no network and none of our keys.

One sandbox stays open with SymPy and NumPy loaded, so a call doesn't wait for either to start. It
exits by itself once unused, and the next call opens another.

Usage (needs the `demo` extra and a Modal token): uv run --env-file .env python scripts/python_tool.py "2**10"
"""
import json
import sys
import threading

# Runs in the sandbox: one JSON string of code per line in, one of its output per line out.
WORKER = r'''
import ast, json, os, select, signal, sys, traceback
import numpy, sympy

SECONDS, IDLE_SECONDS, MAX_OUTPUT = 10, 600, 2000

def run(code):
    """Like a notebook cell: what it prints, then the value of its last expression."""
    names = {"sympy": sympy, "np": numpy, "numpy": numpy}
    exec("from sympy import *", names)
    tree = ast.parse(code)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, "<code>", "exec"), names)
    if last is not None:
        value = eval(compile(ast.Expression(last.value), "<code>", "eval"), names)
        if value is not None:
            print(value)

while select.select([sys.stdin], [], [], IDLE_SECONDS)[0]:
    line = sys.stdin.readline()
    if not line:
        break
    # A process per call, so calls share no state and one that hangs, even inside C code, can be killed.
    read, write = os.pipe()
    pid = os.fork()
    if pid == 0:
        signal.alarm(SECONDS)
        os.close(read)
        os.dup2(os.open(os.devnull, os.O_RDONLY), 0)
        os.dup2(write, 1)
        os.dup2(write, 2)
        try:
            run(json.loads(line))
        except BaseException:
            print(traceback.format_exc(limit=0).strip())
        sys.stdout.flush()
        os._exit(0)
    os.close(write)
    with os.fdopen(read, errors="replace") as f:
        output = f.read()
    if os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]) < 0:
        output += f"\nstopped: it ran for more than {SECONDS} s"
    print(json.dumps(output.strip()[:MAX_OUTPUT] or "(no output)"), flush=True)
'''


class PythonTool:
    def __init__(self):
        self.sandbox = None
        self.output = None
        self.lock = threading.Lock()

    def start(self):
        import modal

        app = modal.App.lookup("ink-demo-python", create_if_missing=True)
        image = modal.Image.debian_slim(python_version="3.13").pip_install("sympy==1.14.0", "numpy==2.3.4")
        self.sandbox = modal.Sandbox.create("python", "-c", WORKER, app=app, image=image, block_network=True,
                                            timeout=24 * 60 * 60)
        self.output = iter(self.sandbox.stdout)

    def ask(self, code):
        self.sandbox.stdin.write(json.dumps(code) + "\n")
        self.sandbox.stdin.drain()
        return json.loads(next(self.output))

    def __call__(self, code):
        with self.lock:
            if self.sandbox is not None:
                try:
                    return self.ask(code)
                except Exception as e:
                    print(f"python sandbox ended ({type(e).__name__}), opening another", flush=True)
            self.start()
            return self.ask(code)


if __name__ == "__main__":
    tool = PythonTool()
    print(tool(sys.argv[1]))
    tool.sandbox.terminate()
