#!/usr/bin/env python3
"""Do the commands of "Connect Any Agent" reach a model through Manifold?

Runs each one with the real program, in a home folder of its own, against a
Manifold and a made-up model that it starts itself. Costs nothing and needs no
login. The programs change often, and only they can say what they read: Codex
stopped reading OPENAI_BASE_URL, and what people wrote went to OpenAI.

    npm install --prefix /tmp/agents @openai/codex opencode-ai @anthropic-ai/claude-code
    cd backend
    uv run python ../scripts/check-agent-commands.py /tmp/agents/node_modules/.bin [client ...]

A client whose program is in none of the folders on PATH is left out and named,
or with --all before the folder counts as failed. GitHub does that once a week
(.github/workflows/outside.yml).
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent / "backend"
MODEL, TOKEN, SAYS = "acme/made-up-8B", "not-a-secret", "PONG"
ASK = "'Say hi'"
# How each program is asked one question and ends.
ONCE = {
    "claude-code": ("claude", lambda c: f"{c} -p {ASK}"),
    "codex": ("codex", lambda c: c.replace(
        "codex ", "codex exec --skip-git-repo-check ", 1) + f" {ASK}"),
    "opencode": ("opencode", lambda c: f"{c} run {ASK}"),
    "aider": ("aider", lambda c: f"{c} --message {ASK} --yes-always --no-git "
              "--no-check-update --no-show-model-warnings --analytics-disable"),
    "curl": ("curl", lambda c: c),
}
# Where a program goes that did not understand its command.
MAKERS = {"api.openai.com:443", "api.anthropic.com:443"}
asked: list[str] = []       # the models that the made-up server was asked for
sizes: list[int] = []       # about how many tokens each question had
elsewhere: list[str] = []   # the other servers that a program wanted


class Model(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def answer(self, kind: str, *blocks: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write("".join(blocks).encode())

    def do_GET(self):
        self.answer("application/json", json.dumps({"object": "list", "data": [
            {"id": MODEL, "object": "model"}]}))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        asked.append(body["model"])
        sent = json.dumps([body.get("messages"), body.get("tools")], ensure_ascii=False)
        sizes.append(round(len(sent.encode()) / 3.5))
        head = {"id": "c1", "created": int(time.time()), "model": body["model"]}
        usage = {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}
        if not body.get("stream"):
            return self.answer("application/json", json.dumps({
                **head, "object": "chat.completion", "usage": usage, "choices": [{
                    "index": 0, "finish_reason": "stop",
                    "message": {"role": "assistant", "content": SAYS}}]}))
        parts = [{"choices": [{"index": 0, "finish_reason": None,
                               "delta": {"role": "assistant", "content": SAYS}}]},
                 {"choices": [{"index": 0, "finish_reason": "stop", "delta": {}}]},
                 {"choices": [], "usage": usage}]
        self.answer("text/event-stream", *(
            f"data: {json.dumps({**head, 'object': 'chat.completion.chunk', **part})}\n\n"
            for part in parts), "data: [DONE]\n\n")


class Closed(BaseHTTPRequestHandler):
    """A proxy that writes down where a program wants to go, and lets it not."""

    def log_message(self, *args):
        pass

    def refuse(self):
        elsewhere.append(self.path.split("/")[2] if "//" in self.path else self.path)
        self.send_error(503)

    do_CONNECT = do_GET = do_POST = refuse


def serve(handler) -> int:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server.server_port


def main() -> int:
    args = [arg for arg in sys.argv[1:] if arg != "--all"]
    all_of_them = len(args) < len(sys.argv) - 1
    bins, only = args[0] if args else "", args[1:]
    path = os.pathsep.join(filter(None, [bins, os.environ["PATH"]]))
    failed = 0
    with socket.create_server(("127.0.0.1", 0)) as free:
        port = free.getsockname()[1]
    with tempfile.TemporaryDirectory(prefix="agents-", ignore_cleanup_errors=True) as top:
        data = Path(top, "data")
        data.mkdir()
        (data / "config.yaml").write_text(
            "hub:\n  local_endpoints:\n    - { name: made-up, base_url: "
            f"'http://127.0.0.1:{serve(Model)}/v1' }}\n", encoding="utf-8")
        (data / ".env").write_text(f"MANIFOLD_API_TOKEN={TOKEN}\n", encoding="utf-8")
        closed = f"http://127.0.0.1:{serve(Closed)}"
        log = open(Path(top, "backend.log"), "wb")
        clean = {"PATH": path, "MANIFOLD_API_TOKEN": TOKEN, "TERM": "dumb",
                 "HTTPS_PROXY": closed, "HTTP_PROXY": closed, "ALL_PROXY": closed,
                 "NO_PROXY": "127.0.0.1,localhost"}
        backend = subprocess.Popen(
            [sys.executable, "desktop.py"], cwd=BACKEND, stdin=subprocess.PIPE,
            stdout=log, stderr=log, env={
                **clean, "HOME": top, "MANIFOLD_DATA_DIR": str(data),
                "MANIFOLD_PORT": str(port), "MANIFOLD_NO_BREADCRUMB": "1"})

        def get(where: str) -> dict:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}{where}",
                headers={"Authorization": f"Bearer {TOKEN}"})
            with urllib.request.urlopen(request, timeout=30) as answer:
                return json.load(answer)

        try:
            for _ in range(200):
                try:
                    get("/health")
                    break
                except OSError:
                    time.sleep(0.2)
            for client in only or ONCE:
                program, once = ONCE[client]
                if shutil.which(program, path=path) is None:
                    print(f"{'FAIL    ' if all_of_them else 'left out'}  "
                          f"{client}: no {program} here")
                    failed += all_of_them
                    continue
                home, work = Path(top, client), Path(top, client, "work")
                work.mkdir(parents=True)
                if client == "codex":
                    # As somebody who uses it with OpenAI as well: without a
                    # login it stops, with one it asked OpenAI.
                    (home / ".codex").mkdir()
                    (home / ".codex/auth.json").write_text(json.dumps(
                        {"auth_mode": "apikey", "OPENAI_API_KEY": "sk-made-up"}),
                        encoding="utf-8")
                given = get("/gateway/client-config?"
                            + urllib.parse.urlencode({"client": client}))
                asked.clear()
                sizes.clear()
                elsewhere.clear()
                try:
                    run = subprocess.run(
                        ["/bin/sh", "-c", once(given["command"])], cwd=work,
                        env={**clean, "HOME": str(home)}, stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=90)
                    said, code = run.stdout.decode(errors="replace"), run.returncode
                except subprocess.TimeoutExpired as exc:
                    said, code = (exc.stdout or b"").decode(errors="replace"), "none"
                good = (code == 0 and SAYS in said and set(asked) == {MODEL}
                        and not MAKERS & set(elsewhere))
                failed += not good
                print(f"{'PASS' if good else 'FAIL'}      {client}: the model was asked "
                      f"{len(asked)} times, with up to {max(sizes, default=0):,} tokens")
                if elsewhere:
                    print(f"          it also wanted: {', '.join(sorted(set(elsewhere)))}")
                if not good:
                    print(f"          $ {given['command']}\n          exit {code}: "
                          f"{said.strip()[-800:]}")
        finally:
            backend.stdin.close()
            backend.terminate()
            backend.wait(30)
    print("\nall checks passed" if not failed else f"\n{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
