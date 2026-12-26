#!/usr/bin/env python3
"""Does the dashboard work in the Mac app's own window?

    cd backend
    uv run python ../desktop/window-check/check_window.py /path/to/Manifold.app

Needs `dashboard/out` (npm run build). Manifold must not be running: the copy
would open that one. Nothing real can be reached. What runs is a copy of the
app, with a backend from this repository in mock mode, then in real mode
without any key, both with a home folder of their own.

The browser checks in dashboard/e2e run in Chromium. The app's window is
Apple's WebKit without a browser around it, and it lacks things: seven buttons
did nothing in it until Phase 182, because it has no confirm().
"""

import argparse
import http.server
import json
import os
import plistlib
import secrets
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "backend"))
from app.address import is_manifold  # noqa: E402
BUNDLE_ID = "app.somnora.manifold.windowcheck"
failed: list[str] = []


def ok(good, what: str, got: object = "") -> None:
    print(f"{'PASS' if good else 'FAIL'}  {what}", flush=True)
    if not good:
        failed.append(what)
        print(f"      got: {got}", flush=True)


# -- the app and its window ----------------------------------------------------

def copy_of(app: Path, folder: Path, home: Path) -> Path:
    """The app without its own backend: the program that makes the window, and
    in place of the backend a script that starts probe_backend.py."""
    contents = folder / "Manifold.app/Contents"
    (contents / "MacOS").mkdir(parents=True)
    shutil.copy2(app / "Contents/MacOS/manifold-desktop", contents / "MacOS")
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    info["CFBundleIdentifier"] = BUNDLE_ID
    (contents / "Info.plist").write_bytes(plistlib.dumps(info))
    # Only what is listed: no cloud keys, no folders of whoever runs this.
    env = {"HOME": home, "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "SHELL": "/bin/zsh",
           "TMPDIR": tempfile.gettempdir(), "LANG": "en_US.UTF-8",
           "MANIFOLD_NO_BREADCRUMB": "1", "MANIFOLD_PARENT_WATCHDOG": "1",
           "BROWSER": "/usr/bin/true %s",       # the demo opens one
           "PYTHONDONTWRITEBYTECODE": "1"}
    words = ["exec", "env", "-i", *(f"{k}={v}" for k, v in env.items())]
    script = contents / "MacOS/manifold-backend"
    script.write_text(
        f"#!/bin/sh\ncd {shlex.quote(str(REPO / 'backend'))} || exit 1\n"
        + " ".join(shlex.quote(word) for word in words)
        + ' MANIFOLD_DATA_DIR="$MANIFOLD_DATA_DIR" ${MANIFOLD_MOCK:+MANIFOLD_MOCK=1} '
        + shlex.join([sys.executable, str(Path(__file__).with_name("probe_backend.py"))])
        + "\n")
    script.chmod(0o755)
    subprocess.run(["codesign", "-s", "-", "--force", "--deep", str(contents.parent)],
                   check=True, capture_output=True)
    return contents / "MacOS/manifold-desktop"


def port_is_used(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


class Other(http.server.BaseHTTPRequestHandler):
    """A program that is not Manifold, and what it was asked."""
    asked: list[str] = []

    def log_message(self, *_) -> None:
        pass

    def do_GET(self) -> None:
        self.asked.append(f"{self.path} {self.headers.get('authorization') or ''}".strip())
        self.send_response(200)
        self.send_header("content-type", "text/html")
        self.end_headers()
        self.wfile.write(b"<h1>Another program</h1>")


# What every step can use.
HELPERS = """
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (look, ms = 10000) => {
  for (const end = Date.now() + ms; Date.now() < end; await sleep(50)) {
    const seen = await look();
    if (seen) return seen;
  }
  return null;
};
const text = (root = document.body) => root.innerText.replace(/\\s+/g, ' ');
const dialog = () => document.querySelector('[role=dialog]');
const button = (name, root = document) => [...root.querySelectorAll('button')].find(
  (b) => b.textContent.trim() === name || b.getAttribute('aria-label') === name);
const enabled = (name, root) => until(() => { const b = button(name, root); return b && !b.disabled && b; });
const labelled = (name, root) => [...root.querySelectorAll('label')].find(
  (l) => l.textContent.trim().startsWith(name))?.control;
const fill = (field, value) => {
  Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), 'value').set.call(field, value);
  field.dispatchEvent(new Event(field.tagName === 'SELECT' ? 'change' : 'input', { bubbles: true }));
};
"""


class Window:
    def __init__(self, program: Path, data: Path, mock: bool):
        if is_manifold(8000):
            raise SystemExit("Manifold runs on port 8000. Quit it first.")
        self.port = 0
        self.address = data / ("running-mock.json" if mock else "running.json")
        env = {**os.environ, "MANIFOLD_DATA_DIR": str(data)}
        env.pop("MANIFOLD_MOCK", None)
        if mock:
            env["MANIFOLD_MOCK"] = "1"
        self.app = subprocess.Popen([program], env=env, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL)

    def __enter__(self) -> "Window":
        for _ in range(600):
            try:
                self.port = int(json.loads(self.address.read_text())["url"].rsplit(":", 1)[1])
                if self.ask("/probe/page")["page"]:
                    return self
            except (OSError, ValueError):
                pass        # the backend is still starting
            time.sleep(0.1)
        self.__exit__()
        raise SystemExit("The window never opened the dashboard.")

    def __exit__(self, *_) -> None:
        # As a person quits it.
        subprocess.run(["osascript", "-l", "JavaScript", "-e",
                        "ObjC.import('AppKit'); $.NSRunningApplication"
                        f".runningApplicationWithProcessIdentifier({self.app.pid}).terminate"],
                       capture_output=True)
        try:
            self.app.wait(15)
        except subprocess.TimeoutExpired:
            self.app.kill()
        for _ in range(100):
            if not port_is_used(self.port):
                return
            time.sleep(0.1)

    def ask(self, path: str, order: dict | None = None, seconds: float = 10) -> dict:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            None if order is None else json.dumps(order).encode())
        with urllib.request.urlopen(request, timeout=seconds + 10) as answer:
            return json.load(answer)

    def run(self, js: str, seconds: float = 20):
        said = self.ask("/probe/run", {"js": HELPERS + js, "seconds": seconds}, seconds)
        return said.get("ok", said.get("error"))

    def go(self, path: str) -> None:
        # The page that is left is marked. Asked twice, because a step that a
        # closing page or window has taken with it gets no answer.
        leave = (f"window.__left = true; setTimeout(() => "
                 f"(location.href = {json.dumps(path)}), 20); return true")
        arrived = "return !window.__left && document.readyState === 'complete'"
        if self.run(leave, 5) is True or self.run(leave, 5) is True:
            for _ in range(20):
                if self.run(arrived, 2) is True:
                    return
                time.sleep(0.05)
        raise SystemExit(f"The window did not go to {path}.")

    def errors(self) -> list[str]:
        return self.run("return __errors")


# -- the checks ----------------------------------------------------------------

def pages(window: Window) -> None:
    for path in ("/", "/models", "/jobs", "/storage", "/workbench", "/autopilot",
                 "/history", "/settings"):
        window.go(path)
        seen = window.run("""
          await until(() => document.querySelector('main h1, main h2')); await sleep(1500);
          return { errors: __errors, letters: text(document.querySelector('main')).length,
                   tooWide: document.documentElement.scrollWidth - innerWidth };""")
        ok(isinstance(seen, dict) and not seen["errors"] and seen["letters"] > 200
           and seen["tooWide"] <= 0, f"{path} opens without an error", seen)


def terminal(window: Window) -> None:
    window.go("/?renderer=dom")
    seen = window.run("""
      (await enabled('Open local terminal')).click();
      const rows = () => text(document.querySelector('.xterm-rows') || document.head);
      await until(rows); await sleep(1000);
      const keys = document.querySelector('textarea.xterm-helper-textarea');
      const typed = new DataTransfer(); typed.setData('text/plain', 'echo window-$((40+2))');
      keys.dispatchEvent(new ClipboardEvent('paste', { clipboardData: typed, bubbles: true }));
      keys.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', keyCode: 13, bubbles: true }));
      return (await until(() => rows().includes('window-42') && 'ran')) || rows();""")
    ok(seen == "ran", "the terminal runs a command", seen)


def question(window: Window) -> None:
    window.go("/settings")
    window.run("""await fetch('/research-keys/window_check', { method: 'PUT',
      headers: { 'content-type': 'application/json' }, body: '{"value": "none", "note": ""}' });""")
    window.go("/settings")
    seen = window.run("""
      const keys = async () => (await (await fetch('/research-keys')).json()).keys.length;
      const row = await until(() => [...document.querySelectorAll('li')].find((l) => text(l).includes('window_check')));
      button('Delete', row).click();
      if (!(await until(dialog, 3000))) return 'no question';
      const before = await keys();
      button('Delete', dialog()).click();
      return { before, gone: !!(await until(async () => (await keys()) === 0)) };""")
    ok(seen == {"before": 1, "gone": True}, "a key is deleted after a yes, not before", seen)


def instance(window: Window) -> None:
    window.go("/")
    seen = window.run("""
      (await enabled('Launch')).click();
      const chart = await until(() => /GPU 0:/.test(text()), 40000);
      if (!chart) return text().slice(0, 400);
      button('Browse').click();
      const files = await until(() => button('manifold-data/'));
      button('Terminate').click();
      (await enabled('Save files & terminate')).click();
      return { files: !!files, gone: !!(await until(() => !button('Terminate'), 20000)), errors: __errors };""", 80)
    ok(seen == {"files": True, "gone": True, "errors": []},
       "an instance starts, shows its GPU and its files, and ends", seen)


FIX = ("return a - b", "return a + b")
REPLIES = [
    ("read_file", {"path": "calc.py"}),
    ("edit_file", {"path": "calc.py", "old_text": FIX[0], "new_text": FIX[1]}),
    ("run_shell", {"command": "sh check.sh"}),
    "Fixed add() in calc.py. The check passes.",
]


class Model(http.server.BaseHTTPRequestHandler):
    """A model server that goes through REPLIES."""

    def log_message(self, *_) -> None:
        pass

    def do_GET(self) -> None:
        self.say("application/json", {"object": "list", "data": [{"id": "scripted", "object": "model"}]})

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers["content-length"]))
        request = json.loads(raw)
        done = sum(m["role"] == "tool" for m in request["messages"])
        reply = REPLIES[min(done, len(REPLIES) - 1)]
        if isinstance(reply, str):
            delta, end = {"content": reply}, "stop"
        else:
            name, arguments = reply
            delta, end = {"tool_calls": [{
                "index": 0, "id": f"call_{done}", "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)}}]}, "tool_calls"
        tokens = len(raw) // 4      # believable: it is compared with an estimate
        chunk = {"id": "x", "object": "chat.completion.chunk", "model": request["model"]}
        self.say("text/event-stream",
                 {**chunk, "choices": [{"index": 0, "delta": {"role": "assistant", **delta},
                                        "finish_reason": None}]},
                 {**chunk, "choices": [{"index": 0, "delta": {}, "finish_reason": end}],
                  "usage": {"prompt_tokens": tokens, "completion_tokens": 20,
                            "total_tokens": tokens + 20}})

    def say(self, kind: str, *parts: dict) -> None:
        self.send_response(200)
        self.send_header("content-type", kind)
        self.end_headers()
        if kind == "application/json":
            self.wfile.write(json.dumps(parts[0]).encode())
            return
        for part in parts:
            self.wfile.write(b"data: " + json.dumps(part).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


def session(program: Path, folder: Path) -> None:
    """A coding session in real mode. The token is in the .env of the data
    folder, where the app takes it from for the page."""
    model = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=model.serve_forever, daemon=True).start()
    data, code = folder / "real", folder / "home/code"
    data.mkdir()
    code.mkdir(parents=True)
    (data / "config.yaml").write_text(
        "hub:\n  local_endpoints:\n"
        f'    - {{ name: check, base_url: "http://127.0.0.1:{model.server_port}/v1" }}\n')
    (data / ".env").write_text(f"MANIFOLD_API_TOKEN={secrets.token_hex(24)}\n")
    (code / "calc.py").write_text(f"def add(a, b):\n    {FIX[0]}\n")
    (code / "check.sh").write_text('grep "a + b" calc.py && echo "check passed"\n')
    for words in (["init", "-q"], ["add", "."],
                  ["-c", "user.name=check", "-c", "user.email=check@example.invalid",
                   "-c", "commit.gpgsign=false", "commit", "-qm", "start"]):
        subprocess.run(["git", "-C", str(code), *words], check=True, capture_output=True)

    # Another program has the usual port. The app used to open that one, with
    # its own token in the address (Phase 216).
    other = None
    if not port_is_used(8000):
        other = http.server.ThreadingHTTPServer(("127.0.0.1", 8000), Other)
        threading.Thread(target=other.serve_forever, daemon=True).start()
    with Window(program, data, mock=False) as window:
        ok(window.port != 8000 and set(Other.asked) <= {"/health"},
           "when another program has port 8000, the app takes another and says nothing to it",
           (window.port, Other.asked))
        seen = window.run("""
          const bell = await until(() => document.querySelector('button[aria-label*=otification]'));
          bell.click();
          return !!(await until(() => text().includes('Manifold answers on port'))) || text().slice(0, 300);""")
        ok(seen is True, "and the bell says which", seen)
        # Opened a second time: a window on the same Manifold.
        before = window.ask("/probe/page")
        with Window(program, data, mock=False) as second:
            # Seen once is enough: with both open, the two pages take turns
            # as the one that asked last.
            seen = False
            for _ in range(100):
                seen = window.ask("/probe/page") != before
                if seen:
                    break
                time.sleep(0.1)
            ok(seen and second.port == window.port,
               "opened twice, it is one Manifold in two windows", (window.port, second.port))
            second.port = 0     # it stays, so nobody waits for its end
        ok(port_is_used(window.port), "and closing one leaves it running")
        window.go("/workbench")
        seen = window.run(f"""
          (await until(() => document.querySelector('[data-testid=new-workbench-session-btn]'))).click();
          const form = await until(dialog);
          fill(labelled('Model Ref', form), 'local:check/scripted');
          fill([...form.querySelectorAll('select')].find((s) => [...s.options].some((o) => o.value === 'local')), 'local');
          await until(() => labelled('Folder on this machine', form));
          fill(labelled('Folder on this machine', form), {json.dumps(str(code))});
          fill(labelled('First Prompt', form), 'Fix the bug');
          (await enabled('Allow this folder', form)).click();
          await until(() => !button('Allow this folder', form));
          button('Create Session', form).click();
          return (await until(() => !dialog())) ? 'started' : text(form);""", 40)
        ok(seen == "started", "the app hands over its token, and a session starts", seen)
        seen = window.run("""
          const yes = await until(() => button('Approve'), 20000);
          return !!yes && text().includes('$ sh check.sh');""", 30)
        ok(seen is True and FIX[1] in (code / "calc.py").read_text(),
           "it edits by itself and asks before the command", seen)
        seen = window.run("""
          button('Approve')?.click();
          return !!(await until(() => text().includes('The check passes.'), 20000)) || text();""", 30)
        ok(seen is True, "after a yes the page follows it to the end", seen)
        ok(not window.errors(), "no page errors", window.errors())
    model.shutdown()
    if other:
        other.shutdown()
        other.server_close()


OPEN_THE_DEMO = """
  (await enabled('Open the demo')).click();
  const seen = await until(() => text().match(/The demo runs at http:..127.0.0.1:(\\d+)/), 60000);
  return seen ? Number(seen[1]) : text().slice(0, 400);"""


def demo(program: Path, folder: Path) -> None:
    """The button in Settings. The demo opens beside the app and ends with it."""
    data = folder / "with-demo"
    data.mkdir()
    with Window(program, data, mock=False) as window:
        window.go("/settings")
        port = window.run(OPEN_THE_DEMO, 70)
        ok(isinstance(port, int) and port_is_used(port), "the button opens the demo", port)
        if not isinstance(port, int):
            return
        window.run("(await enabled('End the demo')).click(); await enabled('Open the demo');")
        ok(not port_is_used(port), "and another one ends it", port)
        port = window.run(OPEN_THE_DEMO, 70)
        ok(isinstance(port, int) and port_is_used(port), "it opens again", port)
        ok(not window.errors(), "no page errors", window.errors())
    for _ in range(100):
        if not port_is_used(port):
            break
        time.sleep(0.1)
    ok(not port_is_used(port), "and it ends with the app", port)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("app", type=Path, help="the built Manifold.app")
    app = parser.parse_args().app
    if not (REPO / "dashboard/out/index.html").is_file():
        raise SystemExit("dashboard/out is missing: run `npm run build` in dashboard first.")
    folder = Path(tempfile.mkdtemp(prefix="manifold-window-")).resolve()
    try:
        (folder / "home").mkdir()
        (folder / "mock").mkdir()
        program = copy_of(app, folder, folder / "home")
        with Window(program, folder / "mock", mock=True) as window:
            for check in (pages, terminal, question, instance):
                check(window)
        session(program, folder)
        demo(program, folder)
    finally:
        shutil.rmtree(folder, ignore_errors=True)
        # What macOS kept for the copy.
        for kept in ("WebKit", "Caches", "HTTPStorages", "Saved Application State"):
            for name in (BUNDLE_ID, f"{BUNDLE_ID}.savedState"):
                shutil.rmtree(Path.home() / "Library" / kept / name, ignore_errors=True)
    print(f"\n{len(failed)} check(s) failed" if failed else "\nall checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
