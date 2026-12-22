"""Desktop entrypoint: the whole product as one process.

This is what PyInstaller freezes into the sidecar binary the Tauri shell
spawns (and what a double-click runs standalone). It boots the same app
factory as development, binds strictly to loopback, and serves the bundled
dashboard at /.

`manifold-backend --mcp` runs the MCP stdio bridge instead of the server,
so an MCP client (Claude Desktop, Claude Code) can drive Manifold with
ONLY the installed app - no dev checkout, no uv. The bridge is the same
HTTP-only thin client as `uv run manifold-mcp`; it needs the app (or any
backend) already running to answer.

`manifold-backend --doctor` prints the end-to-end wiring checklist
(backend up? token accepted? registered in which agent configs, at what
scope? does the bridge complete a real MCP handshake?) and exits nonzero
when an agent would be blocked. Add `--handshake` to run only the
handshake self-test, `--no-handshake` to skip it. See app/doctor.py.

`manifold-backend --agent [args...]` runs the `manifold-agent` interactive
terminal coding harness CLI against the running backend (auto-loading the
app's token from DATA_ROOT/.env when unset), so installed desktop users can
run the terminal agent without a Python/uv checkout. See app/agent_cli.py.

MANIFOLD_MOCK=1 works here exactly as in development - the packaged app can
be demoed with zero credentials and zero spend.
"""

from __future__ import annotations

import os
import sys
import threading

# DELIBERATELY NOT IMPORTED HERE: uvicorn and app.main. The --mcp bridge
# and --doctor pay for every module-scope import in this file, and the
# server graph (fastapi, asyncssh, boto3: ~2.5s and ~76 dylib loads) is
# exactly the workload macOS re-assesses on every fresh onefile
# extraction - the leading suspect in a 57s initialize stall that made
# Claude Desktop declare the server dead (2026-08-18). The server path
# imports them inside main().

HOST = "127.0.0.1"
PORT = int(os.environ.get("MANIFOLD_PORT", "8000"))


def _watch_parent() -> None:
    """Exit when the shell that spawned us dies.

    PyInstaller --onefile runs as bootloader -> real process; the Tauri
    shell can only kill the bootloader, which would orphan this process
    and leave :8000 held forever (found live at the Phase 28 gate). Our
    stdin is a pipe from the shell, so EOF on it means the shell is gone
    - the reliable cross-platform death signal. Opt-in via env so a
    terminal run (stdin may be closed or a TTY) never self-terminates.
    """
    def watch() -> None:
        try:
            sys.stdin.buffer.read()   # blocks until the pipe closes
        except Exception:
            pass
        # Leave a tombstone BEFORE os._exit, which bypasses the FastAPI
        # lifespan, atexit and every finally in the process. Without this
        # line a normal Cmd-Q is indistinguishable from a crash in the
        # record - which is exactly how a 331-second quit on 2026-08-16
        # was investigated for hours as a silent crash. Best-effort and
        # never raises: a tombstone must not be able to wedge a shutdown.
        try:
            from app.config import DATA_ROOT
            from app.liveness import record_stop
            record_stop(DATA_ROOT / "manifold.db", "shell gone (app quit)")
        except Exception:   # noqa: BLE001
            pass
        # The shell held the other end of our stdout too, so by now this line
        # usually has nowhere to go and raises BrokenPipeError. Unguarded,
        # that ended this thread one line before the exit, and the backend
        # lived on, holding :8000 (found live on 2026-12-22).
        try:
            print("manifold: shell gone (stdin EOF); shutting down", flush=True)
        except Exception:   # noqa: BLE001
            pass
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def _watch_bridge_parent(parent_alive=None, exit_fn=None,
                         poll_seconds: float = 2.0) -> None:
    """Exit the bridge when whatever spawned it is gone.

    The stdin-EOF watchdog above cannot be used here (stdin IS the
    protocol channel), and this covers the case EOF misses: an MCP client
    that SIGKILLs the onefile bootloader cannot reach this child process
    (the bootloader forwards SIGTERM, but SIGKILL is unforwardable), which
    then survives holding its pipes - observed as manifold-backend --mcp
    processes nobody owned. Reparenting to pid 1 is the reliable signal
    that the chain above us died; polling it touches nothing the protocol
    uses. The injectable hooks exist for tests only.
    """
    import time

    parent_alive = parent_alive or (lambda: os.getppid() != 1)
    exit_fn = exit_fn or (lambda: os._exit(0))

    def watch() -> None:
        while parent_alive():
            time.sleep(poll_seconds)
        exit_fn()

    threading.Thread(target=watch, daemon=True).start()


def run_mcp() -> None:
    """Run the MCP stdio bridge in place of the server.

    stdin/stdout ARE the MCP protocol channel here, so two desktop-mode
    behaviors must not run: the parent watchdog (it reads stdin and would
    eat protocol frames) and the startup banner (a stray stdout line breaks
    the client's JSON-RPC parse). The bridge talks to whatever backend is
    listening on MANIFOLD_PORT - normally the running desktop app.
    """
    _watch_bridge_parent()
    os.environ.setdefault("MANIFOLD_API_URL", f"http://{HOST}:{PORT}")
    # The bridge authenticates like every other client (Phase 78). MCP
    # clients spawn this binary with a clean env, so when the token is not
    # already provided, read it from the app's own .env - the file the
    # backend generated it into on first real-mode boot - instead of
    # requiring every MCP config to carry the secret by hand.
    if not os.environ.get("MANIFOLD_API_TOKEN"):
        from dotenv import dotenv_values

        from app.config import DATA_ROOT
        token = (dotenv_values(DATA_ROOT / ".env", encoding="utf-8-sig") or {}).get(
            "MANIFOLD_API_TOKEN") or ""
        if token:
            os.environ["MANIFOLD_API_TOKEN"] = token
    from app import mcp_server
    mcp_server.main()


def run_agent(argv: list[str] | None = None) -> None:
    """Run the thin-client `manifold-agent` terminal harness CLI.

    Interactive REPL / headless `-p` shares stdin/stdout with the user, so the
    desktop parent watchdog does not run. Points at this app's loopback port
    and loads MANIFOLD_API_TOKEN from DATA_ROOT/.env when not already set.
    """
    os.environ.setdefault("MANIFOLD_API_URL", f"http://{HOST}:{PORT}")
    if not os.environ.get("MANIFOLD_API_TOKEN"):
        from dotenv import dotenv_values

        from app.config import DATA_ROOT
        token = (dotenv_values(DATA_ROOT / ".env", encoding="utf-8-sig") or {}).get(
            "MANIFOLD_API_TOKEN") or ""
        if token:
            os.environ["MANIFOLD_API_TOKEN"] = token
    from app import agent_cli
    agent_cli.main(argv)


def main() -> None:
    if sys.argv[1:2] == ["--agent"]:
        run_agent(sys.argv[2:])
        return
    if "--mcp" in sys.argv[1:]:
        run_mcp()
        return
    if "--doctor" in sys.argv[1:]:
        from app import doctor
        doctor.main()
        return
    if os.environ.get("MANIFOLD_PARENT_WATCHDOG") == "1":
        _watch_parent()
    import uvicorn

    from app.main import create_default_app
    app = create_default_app()
    print(f"manifold: serving on http://{HOST}:{PORT}", flush=True)
    try:
        uvicorn.run(app, host=HOST, port=PORT, log_level="info")
    except SystemExit:
        raise
    except OSError as exc:
        # The one predictable failure: the port is taken. Say so plainly.
        print(f"manifold: cannot bind {HOST}:{PORT} ({exc}). "
              f"Set MANIFOLD_PORT to a free port and relaunch.",
              file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
