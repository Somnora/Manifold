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

`manifold-backend --demo` shows the whole product with invented machines and
a month of invented history: no account, no spend. It runs beside the app, on
a port and in a temporary folder of its own, and opens in the browser. The app
starts it too (app/demo.py), and then it ends with the app.
(MANIFOLD_MOCK=1 works here too, exactly as in development.)
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time

# DELIBERATELY NOT IMPORTED HERE: uvicorn and app.main. The --mcp bridge
# and --doctor pay for every module-scope import in this file, and the
# server graph (fastapi, asyncssh, boto3: ~2.5s and ~76 dylib loads) is
# exactly the workload macOS re-assesses on every fresh onefile
# extraction - the leading suspect in a 57s initialize stall that made
# Claude Desktop declare the server dead (2026-08-18). The server path
# imports them inside main().

HOST = "127.0.0.1"
# The port that somebody chose. Without one the server takes 8000, or the next
# that is free (app/address.py), and the other programs here look where it is.
PORT = int(os.environ.get("MANIFOLD_PORT") or 0)

# How long quitting the app may take. The shell waits a little longer than the
# last of these before it ends us by force (STOP_WAIT in main.rs).
STREAM_SECONDS = 1      # then open requests end; a live page never would
REACT_SECONDS = 15      # by then the clean-up has begun, or we are stuck
STOP_SECONDS = 90       # all of it: a GPU shutdown alone may take 60


def _take_stdin() -> int:
    """The shell's pipe, moved to where no child process can read it.

    A child started without a stdin of its own inherits ours, and the shell's
    byte goes to whoever reads first. Children get /dev/null instead."""
    pipe = os.dup(0)
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    return pipe


def _watch_parent(running: dict) -> None:
    """Stop when the app that started us quits, or is gone.

    Our stdin is a pipe from the shell. A quit writes a byte to it and waits
    for us to end; a shell that crashed or was killed just closes it. Either
    way we stop as on SIGTERM, so the model servers, commands and terminals we
    started stop too, and the audit log says that we stopped and why.

    `running` gets "app" and "server" from main() once they exist. Opt-in via
    env, so that a terminal run (stdin closed, or a TTY) never stops itself.
    """
    try:
        pipe = _take_stdin()
    except OSError:
        pipe = -1               # no stdin at all: nobody is there

    def watch() -> None:
        try:
            asked = os.read(pipe, 1)        # blocks until the byte or the end
        except OSError:
            asked = b""
        reason = ("the app was quit" if asked
                  else "the app went away without quitting")
        logging.getLogger("manifold.desktop").info("stopping: %s", reason)
        begin = time.monotonic()
        while True:
            app, server = running.get("app"), running.get("server")
            if server is not None:
                app.state.stop_reason = reason
                server.should_exit = True
            begun = app is not None and getattr(app.state, "stop_begun", False)
            waited = time.monotonic() - begin
            if waited > (STOP_SECONDS if begun else REACT_SECONDS):
                break
            time.sleep(0.05)    # the process normally ends in here
        # A step hangs, or the event loop is stuck. Leaving anyway: a backend
        # that lives on holds the port, and the next launch would attach to it.
        if app is not None:
            from app.liveness import record_stop
            app.state.local_runners.kill_all()
            record_stop(app.state.settings.db_path,
                        f"{reason}; clean-up cut off after {waited:.0f} s")
        os._exit(1)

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


def _where_the_app_is() -> str:
    """The address of this install's backend, for its other programs."""
    from app import address
    from app.config import DATA_ROOT
    if PORT:
        return f"http://{HOST}:{PORT}"
    return (address.written(DATA_ROOT).get("url")
            or f"http://{HOST}:{address.USUAL_PORT}")


def _token() -> str:
    """The API token (Phase 78). MCP clients start this program with a clean
    environment, so it is read from the app's own .env, where the backend
    puts it on its first start, and no config has to carry it."""
    from dotenv import dotenv_values

    from app.config import DATA_ROOT
    return os.environ.get("MANIFOLD_API_TOKEN") or (
        dotenv_values(DATA_ROOT / ".env", encoding="utf-8-sig").get(
            "MANIFOLD_API_TOKEN") or "")


def _load_what_comes_late() -> None:
    """What the bridge would load at its first call, or later. The packed
    program reads its modules from its own file, and an update of the app puts
    another file there: in a session that was open meanwhile every tool failed,
    for 30 hours, with "incorrect header check" (Phase 596). The test
    test_an_update_in_an_open_session.py names what is missing here."""
    import concurrent.futures.thread  # noqa: F401 - asyncio.to_thread
    import encodings.idna  # noqa: F401 - a host that is a name
    import httpcore._backends.anyio  # noqa: F401 - the first connection

    from app import mcp_server
    mcp_server.load_now()


def run_mcp() -> None:
    """Run the MCP stdio bridge in place of the server.

    stdin/stdout ARE the MCP protocol channel here, so two desktop-mode
    behaviors must not run: the parent watchdog (it reads stdin and would
    eat protocol frames) and the startup banner (a stray stdout line breaks
    the client's JSON-RPC parse). The bridge talks to the running desktop
    app, or to what MANIFOLD_API_URL or MANIFOLD_PORT name.
    """
    _watch_bridge_parent()
    from app import mcp_server
    url = os.environ.get("MANIFOLD_API_URL")
    mcp_server.the_app = lambda: (url or _where_the_app_is(), _token())
    _load_what_comes_late()
    mcp_server.main()
    # The library has closed stdout with its last answer. The packaged program
    # flushes it once more when it ends, and that left a traceback in the
    # client's log after every session (Phase 203).
    if sys.stdout.closed:
        sys.stdout = sys.__stdout__ = open(os.devnull, "w", encoding="utf-8")


def run_agent(argv: list[str] | None = None) -> None:
    """Run the thin-client `manifold-agent` terminal harness CLI.

    Interactive REPL / headless `-p` shares stdin/stdout with the user, so the
    desktop parent watchdog does not run. Points at the running app
    and loads MANIFOLD_API_TOKEN from DATA_ROOT/.env when not already set.
    """
    os.environ.setdefault("MANIFOLD_API_URL", _where_the_app_is())
    if token := _token():
        os.environ["MANIFOLD_API_TOKEN"] = token
    if os.name == "posix":
        # It asks for these at its first approval. An update of the app may have
        # replaced the program's file by then (_load_what_comes_late).
        import termios  # noqa: F401
        import tty  # noqa: F401
    from app import agent_cli
    agent_cli.main(argv)


def run_demo() -> None:
    """The product with invented machines, for a look around.

    A process, a port and a folder of its own, so the app may keep running:
    nothing here opens its database or its .env, and no client of it ends up
    at invented machines. The folder is deleted at the end."""
    import signal
    import socket
    import tempfile
    import webbrowser
    from pathlib import Path

    # `kill`, and a terminal window that is closed (SIGHUP), end it as Ctrl+C
    # does, so that the folder goes too. uvicorn stops on SIGTERM and then sends
    # it again, to whoever listened before: that is us.
    def ended(*_) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, ended)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP,
                      lambda *_: signal.raise_signal(signal.SIGTERM))

    with tempfile.TemporaryDirectory(prefix="manifold-demo-",
                                     ignore_cleanup_errors=True) as folder:
        # The month of history ends with a machine that runs. The usual limit
        # of one would refuse the first launch that somebody tries.
        Path(folder, "config.yaml").write_text(
            "guardrails:\n  max_concurrent_instances: 3\n"
            "  max_hourly_spend_usd: 20.0\n", encoding="utf-8")
        ours = socket.create_server((HOST, 0))      # any free port
        port = ours.getsockname()[1]
        os.environ.pop("MANIFOLD_API_TOKEN", None)
        os.environ.update(
            MANIFOLD_DEMO="1", MANIFOLD_MOCK="1", MANIFOLD_MOCK_SEED_DAYS="30",
            MANIFOLD_DATA_DIR=folder, MANIFOLD_PORT=str(port),
            MANIFOLD_NO_BREADCRUMB="1")
        running: dict = {}
        # Not the app's own MANIFOLD_PARENT_WATCHDOG, which a terminal in the
        # app may have inherited: there the first Enter would end the demo.
        if os.environ.get("MANIFOLD_DEMO_OF_THE_APP") == "1":
            _watch_parent(running)
        import uvicorn

        from app.main import create_default_app
        app = create_default_app()
        server = uvicorn.Server(uvicorn.Config(
            app, log_level="warning",
            timeout_graceful_shutdown=STREAM_SECONDS))
        running.update(app=app, server=server)
        url = f"http://{HOST}:{port}"

        def show() -> None:
            while not server.started:
                time.sleep(0.05)
            print(f"The Manifold demo is at {url}\nThe machines and the history "
                  f"are invented, and no GPU is paid for. Ctrl+C ends it and "
                  f"deletes its files.", flush=True)
            webbrowser.open(url)

        threading.Thread(target=show, daemon=True).start()
        try:
            server.run(sockets=[ours])
        except KeyboardInterrupt:
            pass
    print("The demo has ended.", flush=True)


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
    if "--demo" in sys.argv[1:]:
        run_demo()
        return
    running: dict = {}
    if os.environ.get("MANIFOLD_PARENT_WATCHDOG") == "1":
        _watch_parent(running)
    try:
        lock, ours, url = _own_place()
    except OSError as exc:
        print(f"manifold: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
    if lock is None:
        # The app was opened twice, or a checkout serves on port 8000.
        print(f"manifold: already serving on {url}", flush=True)
        return
    # What names the address (the breadcrumb, commands to copy) reads this.
    os.environ["MANIFOLD_PORT"] = url.rsplit(":", 1)[1]
    import uvicorn

    from app import address
    from app.main import create_default_app
    app = create_default_app()
    server = uvicorn.Server(uvicorn.Config(
        app, log_level="info", timeout_graceful_shutdown=STREAM_SECONDS))
    if not PORT and ours.getsockname()[1] != address.USUAL_PORT:
        app.state.usual_port_taken = True       # said in the bell
    running.update(app=app, server=server)

    def show() -> None:
        while not server.started:
            time.sleep(0.05)
        address.say(lock, url)
        # The shell reads this line and opens the address in its window.
        print(f"manifold: serving on {url}", flush=True)

    threading.Thread(target=show, daemon=True).start()
    try:
        server.run(sockets=[ours])
    finally:
        address.say(lock, "")
    if not server.started:
        sys.exit(3)             # the app's own start-up failed (it is logged)


def _own_place():
    """(the lock on the data folder, the socket, the address), or (None, None,
    the address) of the Manifold that is there already."""
    from app import address
    from app.config import DATA_ROOT
    lock, url = address.hold_or_find(DATA_ROOT)
    if lock is None:
        return None, None, url
    ours = address.take_port([PORT] if PORT else address.PORTS)
    port = ours.getsockname()[1]
    if port not in (PORT, address.USUAL_PORT) and address.is_manifold(address.USUAL_PORT):
        ours.close()
        lock.close()
        return None, None, f"http://{HOST}:{address.USUAL_PORT}"
    return lock, ours, f"http://{HOST}:{port}"


if __name__ == "__main__":
    main()
