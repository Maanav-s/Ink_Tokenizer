"""The hosted demo's front door: a password page in front of the stylus demo.

It serves the demo's page (demo/index.html) only to browsers that have given the password, so the GPU
server (demo_server.py) isn't started, or its address shown, before that. The page then connects to
that server with a token, which demo_server.py --require-token checks. The browser keeps the token in a
cookie, so a visitor gives the password once per TOKEN_DAYS.

A token is its expiry time and that time signed with the password, so the two servers need to share
nothing else, and changing the password ends every token.
"""
import asyncio
import hashlib
import hmac
import json
import time
import urllib.parse

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse

TOKEN_DAYS = 30
COOKIE = "ink_demo"
# A wrong password holds up the next attempt this long, whoever makes it.
WRONG_PASSWORD_SECONDS = 1
# The line of index.html that says which server the page connects to.
SERVER_LINE = "const SERVER = null;"

LOGIN = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ink Demo</title>
<style>
  body { margin: 0; min-height: 100vh; min-height: 100dvh; display: grid; place-items: center; background: #f6f6f4; color: #1b1b1b; font: 16px/1.4 system-ui, sans-serif; }
  form { width: min(340px, calc(100vw - 32px)); box-sizing: border-box; padding: 24px; background: #fff; border: 1px solid #d9d9d4; border-radius: 8px; display: grid; gap: 12px; }
  h1 { margin: 0; font-size: 20px; }
  input, button { min-height: 44px; box-sizing: border-box; width: 100%; padding: 8px 10px; border: 1px solid #d9d9d4; border-radius: 6px; font: inherit; }
  button { background: #2457c5; border-color: #2457c5; color: #fff; cursor: pointer; }
  p { margin: 0; color: #b3261e; }
</style>
</head>
<body>
<form method="post" action="/">
  <h1>Ink Demo</h1>
  <label for="password">Password</label>
  <input type="password" id="password" name="password" autocomplete="current-password" required autofocus>
  <!--error-->
  <button>Open the demo</button>
</form>
</body>
</html>"""


def sign(expires, password):
    return hmac.new(password.encode(), str(expires).encode(), hashlib.sha256).hexdigest()


def make_token(password):
    expires = int(time.time()) + TOKEN_DAYS * 24 * 3600
    return f"{expires}.{sign(expires, password)}"


def token_valid(token, password):
    expires, _, signature = token.partition(".")
    return (expires.isascii() and expires.isdigit() and int(expires) > time.time()
            and hmac.compare_digest(signature.encode(), sign(expires, password).encode()))


def make_door(page, password, server_url):
    """page is index.html's text, server_url the demo server's https address."""
    if not password:
        raise ValueError("the demo password is empty")
    if page.count(SERVER_LINE) != 1:
        raise ValueError(f"the page has no {SERVER_LINE!r} to fill in")
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    attempt = asyncio.Lock()
    headers = {"Cache-Control": "no-store"}

    @app.get("/")
    def door(request: Request):
        token = request.cookies.get(COOKIE, "")
        if not token_valid(token, password):
            return HTMLResponse(LOGIN, headers=headers)
        server = json.dumps({"url": server_url.replace("https://", "wss://", 1) + "/ws", "token": token})
        return HTMLResponse(page.replace(SERVER_LINE, f"const SERVER = {server};"), headers=headers)

    @app.post("/")
    async def login(request: Request):
        form = urllib.parse.parse_qs((await request.body()).decode(errors="replace"))
        given = form.get("password", [""])[0]
        async with attempt:
            if not hmac.compare_digest(given.encode(), password.encode()):
                await asyncio.sleep(WRONG_PASSWORD_SECONDS)
                return HTMLResponse(LOGIN.replace("<!--error-->", '<p role="alert">That password is not right.</p>'),
                                    status_code=401, headers=headers)
        response = RedirectResponse("/", status_code=303, headers=headers)
        response.set_cookie(COOKIE, make_token(password), max_age=TOKEN_DAYS * 24 * 3600, httponly=True,
                            secure=True, samesite="lax")
        return response

    return app
