"""Serve the built dashboard (out/) for the browser checks, on this computer only.

    python3 e2e/serve-export.py 3000        # from dashboard/, after npm run build

Not `python3 -m http.server`: it lets 5 connections wait and a page opens more
than that at once. On a Mac the rest are reset, so a script goes missing and
the page never starts: no request, no error, and every check after it fails.
16 of 36 page loads ended that way. Manifold itself serves these files from its
backend, which does not have that limit.
"""
import functools
import http.server
import pathlib
import sys

OUT = pathlib.Path(__file__).resolve().parent.parent / "out"


class Server(http.server.ThreadingHTTPServer):
    request_queue_size = 128


class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        """/autopilot is autopilot.html, as when the backend serves it."""
        real = super().translate_path(path)
        page = pathlib.Path(real + ".html")
        return str(page) if page.is_file() else real


if __name__ == "__main__":
    if not (OUT / "index.html").is_file():
        sys.exit(f"{OUT} has no index.html: run `npm run build` first")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    handler = functools.partial(Handler, directory=str(OUT))
    Server(("127.0.0.1", port), handler).serve_forever()
