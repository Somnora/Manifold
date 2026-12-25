"""Manifold's backend for check_window.py, with a probe in every page.

The probe asks for steps, runs them in the page and sends back what came out.
check_window.py hands them in at /probe/run. Started by the copy of the app in
place of its own backend, from the folder `backend`. It starts as that one does
(desktop.py), so it finds its port and ends in the same way.
"""

import asyncio
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import app.main  # noqa: E402
import desktop  # noqa: E402
from app import breadcrumb  # noqa: E402

# The packaged program starts itself with --demo. Here that is this one.
breadcrumb.demo_argv = lambda: [sys.executable, "-u", "desktop.py", "--demo"]
breadcrumb.demo_command = lambda: "manifold-backend --demo"

PROBE = b"""<script>(() => {
  window.__errors = [];
  const add = (what) => __errors.push(String(what).slice(0, 300));
  addEventListener('error', (e) => add(e.message || 'did not load: ' + (e.target.src || e.target.href)), true);
  addEventListener('unhandledrejection', (e) => add((e.reason && e.reason.message) || e.reason));
  const real = console.error;
  console.error = (...all) => { add(all.join(' ')); real(...all); };
  const page = Math.random().toString(36).slice(2);
  const Step = (async () => {}).constructor;
  addEventListener('load', async () => {
    for (;;) {
      const next = await fetch('/probe/next?' + page);
      if (next.status !== 200) continue;
      const { n, js } = await next.json();
      const said = await new Step(js)().then((ok) => ({ ok }), (e) => ({ error: String(e) }));
      await fetch('/probe/said', { method: 'POST', body: JSON.stringify({ n, ...said }) });
    }
  });
})();</script>"""

manifold = None
steps: asyncio.Queue = asyncio.Queue()
waiting: dict[int, asyncio.Future] = {}
page = ""       # the one that asked last: an older one gets no more steps


async def body_of(receive) -> bytes:
    data = b""
    while True:
        message = await receive()
        data += message.get("body", b"")
        if not message.get("more_body"):
            return data


async def next_step(asking: str) -> dict | None:
    global page
    page = asking
    for _ in range(100):
        if page != asking:
            return None
        if not steps.empty():
            return steps.get_nowait()
        await asyncio.sleep(0.05)
    return None


async def run_step(order: dict) -> dict:
    n = len(waiting) + 1
    waiting[n] = asyncio.get_running_loop().create_future()
    steps.put_nowait({"n": n, "js": order["js"]})
    try:
        return await asyncio.wait_for(waiting[n], order["seconds"])
    except asyncio.TimeoutError:
        return {"error": "no answer from the window"}


async def with_probe(scope, receive, send):
    if scope["type"] != "http":
        return await manifold(scope, receive, send)
    path = scope["path"]
    if not path.startswith("/probe/"):
        return await manifold(scope, receive, into_pages(send))
    answer: object = {}
    if path == "/probe/next":
        answer = await next_step(scope["query_string"].decode())
    elif path == "/probe/said":
        said = json.loads(await body_of(receive))
        if not waiting[said["n"]].done():
            waiting[said["n"]].set_result(said)
    elif path == "/probe/run":
        answer = await run_step(json.loads(await body_of(receive)))
    elif path == "/probe/page":
        answer = {"page": page}
    await send({"type": "http.response.start",
                "status": 204 if answer is None else 200,
                "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body",
                "body": b"" if answer is None else json.dumps(answer).encode()})


def into_pages(send):
    """`send`, with the probe put into what is an HTML page."""
    start: dict | None = None
    text = b""

    async def forward(message):
        nonlocal start, text
        if message["type"] == "http.response.start":
            kinds = [v for k, v in message["headers"] if k.lower() == b"content-type"]
            if kinds and kinds[0].startswith(b"text/html"):
                start = {**message, "headers": [
                    (k, v) for k, v in message["headers"]
                    if k.lower() != b"content-length"]}
                return
        elif start is not None:
            text += message.get("body", b"")
            if message.get("more_body"):
                return
            await send(start)
            message = {"type": "http.response.body",
                       "body": text.replace(b"<head>", b"<head>" + PROBE, 1)}
        await send(message)
    return forward


def create(real=app.main.create_default_app):
    global manifold
    manifold = real()
    with_probe.state = manifold.state
    return with_probe


app.main.create_default_app = create
desktop.main()
