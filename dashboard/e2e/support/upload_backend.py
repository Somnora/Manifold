"""The backend that e2e/upload.mjs drives: mock clouds and one instance, whose
SSH server is a real one with a slow line (backend/tests/ssh_box.py). Nothing
is read or written outside the folder it is given, and nothing can be spent.

    python upload_backend.py <port> <folder>       (from backend/)

It prints "ready <instance id>". After that it obeys one word a line:
"break" cuts the instance's connections, "refuse" keeps new ones from coming
up, "accept" lets them in again.
"""
import asyncio
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))

from app.lambda_api import MockLambdaClient                  # noqa: E402
from app.main import create_app                              # noqa: E402
from app.sidecar_client import MockSidecarClient             # noqa: E402
from app.storage import MockStorage                          # noqa: E402
from tests.conftest import make_settings                     # noqa: E402
from tests.ssh_box import Box                                # noqa: E402
from tests.test_files import _launch_connected_async         # noqa: E402

LINE = 12_000_000            # bytes a second


async def main(port: int, folder: Path) -> None:
    async with Box(folder / "box") as box:
        box.rate = LINE
        accepting = True

        async def dial():
            if not accepting:
                raise ConnectionError("no route to host")
            return await box.connect()

        clouds = MockLambdaClient()
        app = create_app(
            make_settings(folder), lambda_client=clouds, connect_fn=lambda host: dial,
            storage_factory=lambda fs: MockStorage(),
            sidecar_factory=lambda conn: MockSidecarClient())
        server = uvicorn.Server(
            uvicorn.Config(app, port=port, log_level="warning"))
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.05)
        print("ready", await _launch_connected_async(app, clouds), flush=True)

        words = asyncio.StreamReader()
        await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(words), sys.stdin)
        while line := (await words.readline()).decode().strip():
            if line == "break":
                box.break_links()
            else:
                accepting = line == "accept"
        server.should_exit = True              # stdin was closed
        await serving


asyncio.run(main(int(sys.argv[1]), Path(sys.argv[2])))
