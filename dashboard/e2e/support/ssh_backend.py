"""A backend with mock clouds and one instance whose SSH server is a real one
with a slow line (backend/tests/ssh_box.py), for e2e/upload.mjs,
e2e/upload-folder.mjs, e2e/job-files.mjs and e2e/files-panel.mjs. A job's container
does not really run there, everything before and after it does, and a small file
stands for what it writes. Nothing is read or written outside the folder it is
given, and nothing can be spent.

    python ssh_backend.py <port> <folder>       (from backend/)

It prints "ready <instance id>". After that it obeys one word a line:
"break" cuts the instance's connections, "refuse" keeps new ones from coming
up, "accept" lets them in again. "silent" breaks the instance's Python, "answer"
repairs it.
"""
import asyncio
import logging
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "backend"))

from app.lambda_api import MockLambdaClient                  # noqa: E402
from app.main import create_app                              # noqa: E402
from app.sidecar_client import RealSidecarClient             # noqa: E402
from app.storage import MockStorage                          # noqa: E402
from tests.conftest import make_settings                     # noqa: E402
from tests.ssh_box import VOLUME                             # noqa: E402
from tests.test_files import _launch_connected_async         # noqa: E402
from tests.test_folder_download import FolderBox             # noqa: E402

LINE = 12_000_000            # bytes a second
logging.getLogger("asyncssh").setLevel(logging.WARNING)    # it writes down every command


async def main(port: int, folder: Path) -> None:
    async with FolderBox(folder / "box") as box:
        box.rate = LINE
        python = (box.tools / "python3").read_text()
        box.tool("ps", "")
        box.tool("nvidia-smi", 'echo "0, NVIDIA A10, 8192, 24576, 87, 71"; '
                               'echo "1, NVIDIA GH200, 512, 97871, [N/A], [N/A]"')
        accepting = True

        async def dial():
            if not accepting:
                raise ConnectionError("no route to host")
            return await box.connect()

        clouds = MockLambdaClient()
        app = create_app(
            make_settings(folder), lambda_client=clouds, connect_fn=lambda host: dial,
            storage_factory=lambda fs: MockStorage(),
            sidecar_factory=RealSidecarClient)
        server = uvicorn.Server(
            uvicorn.Config(app, port=port, log_level="warning"))
        serving = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.05)
        instance_id = await _launch_connected_async(app, clouds)
        dispatcher = app.state.dispatcher
        dispatcher._gpu_ready.add(instance_id)     # it has none to wait for
        run = dispatcher._stream_run

        async def writes(conn, command, task_id):
            ended = await run(conn, command, task_id)
            wrote = box.path(f"{VOLUME}/outputs/{task_id}/model.bin")
            wrote.parent.mkdir(parents=True)
            wrote.write_bytes(b"weights")
            return ended
        dispatcher._stream_run = writes
        print("ready", instance_id, flush=True)

        words = asyncio.StreamReader()
        await asyncio.get_running_loop().connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(words), sys.stdin)
        while line := (await words.readline()).decode().strip():
            if line == "break":
                box.break_links()
            elif line == "silent":
                box.tool("python3", "echo python3: broken >&2; exit 1")
            elif line == "answer":
                (box.tools / "python3").write_text(python)
            else:
                accepting = line == "accept"
        server.should_exit = True              # stdin was closed
        await serving


asyncio.run(main(int(sys.argv[1]), Path(sys.argv[2])))
