"""A termination's look and copy over a real SSH connection (Phase 153).

Everywhere else the box is a mock that says "0". Here the commands run: the
server of tests/ssh_box.py hands them to a shell on this machine, with the
box's folders in place of /workspace/ephemeral, /lambda/nfs and the home
folder. Only `mountpoint` is a stand-in, because nothing can be mounted here.
"""

import asyncio
import shutil
import sys

import pytest

from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.orchestrator import HomeFilesAtRisk, TerminationBlocked
from app.sidecar_client import MockSidecarClient
from app.storage import MockStorage
from tests.conftest import make_settings
from tests.ssh_box import VOLUME, Box
from tests.test_files import _launch_connected_async
from tests.test_uploads import until

pytestmark = pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")

SCRATCH = "/workspace/ephemeral"
HOME = "/home/ubuntu"


class GpuBox(Box):
    """Runs what a termination sends, and nothing else."""

    def __init__(self, root):
        super().__init__(root)
        self.tools = root / "tools"
        for folder in (SCRATCH, HOME):
            self.path(folder).mkdir(parents=True)
        self.tools.mkdir()
        self.rsync()
        self.copying = asyncio.Event()

    def tool(self, name: str, script: str) -> None:
        (self.tools / name).write_text(f"#!/bin/bash\n{script}\n")
        (self.tools / name).chmod(0o755)

    def rsync(self, first: str = "", then: str = "") -> None:
        """The machine's own rsync, with something before or after it. The one
        that comes with macOS does not know --info."""
        known = '"${@/#--info=*/--stats}"' if sys.platform == "darwin" else '"$@"'
        self.tool("rsync", f"{first}\n{shutil.which('rsync')} {known} || exit\n{then}")

    async def _run(self, process):
        command = process.command or ""
        if not (command.startswith("python3 -c") or "rsync -a" in command):
            return await super()._run(process)
        self.tool("mountpoint", f"exit {0 if self.mounted else 1}")
        for folder in (SCRATCH, "/lambda/nfs"):
            command = command.replace(folder, str(self.path(folder)))
        done = await asyncio.create_subprocess_shell(
            command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={"HOME": str(self.path(HOME)), "PATH": f"{self.tools}:/usr/bin:/bin"})
        if "rsync -a" in command:
            self.copying.set()
        out, err = await done.communicate()
        process.stdout.write(out)
        process.stderr.write(err)
        process.exit(done.returncode)

    def put(self, path: str, data: bytes = b"12345") -> None:
        self.path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path(path).write_bytes(data)

    def saved(self, synced_to: str) -> dict[str, bytes]:
        there = self.path(synced_to)
        return {str(p.relative_to(there)): p.read_bytes()
                for p in there.rglob("*") if p.is_file()}


@pytest.fixture
async def box(tmp_path):
    async with GpuBox(tmp_path / "box") as box:
        box.clouds = MockLambdaClient()
        app = create_app(
            make_settings(tmp_path), lambda_client=box.clouds,
            connect_fn=lambda host: box.connect,
            storage_factory=lambda fs: MockStorage(),
            sidecar_factory=lambda conn: MockSidecarClient())
        box.orch = app.state.orchestrator
        box.launch = lambda: _launch_connected_async(app, box.clouds)
        yield box
        for conn in list(box.orch.connections.values()):
            await conn.close()


async def test_two_machines_one_after_the_other_both_keep_their_files(box):
    kept = []
    for run in (b"first", b"second"):
        iid = await box.launch()
        box.put(f"{SCRATCH}/outputs/model.pt", run)
        box.put(f"{SCRATCH}/outputs/it's a \"log\" $HOME ü.txt", run)
        box.put(f"{SCRATCH}/venv/lib/site-packages/x.py", run)
        rescue = (await box.orch.terminate(iid))["rescue"]
        assert rescue["files_found"] == 1 and rescue["other_files"]["count"] == 1
        kept.append((rescue["synced_to"], run))
        shutil.rmtree(box.path(SCRATCH))
        box.path(SCRATCH).mkdir()
    for place, run in kept:
        # A result is copied with everything around it.
        assert box.saved(place) == {
            "outputs/model.pt": run, "outputs/it's a \"log\" $HOME ü.txt": run,
            "venv/lib/site-packages/x.py": run}


async def test_logs_alone_are_copied_without_the_packages(box):
    iid = await box.launch()
    box.put(f"{SCRATCH}/run/train.log")
    box.put(f"{SCRATCH}/venv/lib/site-packages/x.py")
    box.put(f"{SCRATCH}/cache/hf/blob")
    rescue = (await box.orch.terminate(iid))["rescue"]
    assert box.saved(rescue["synced_to"]) == {"run/train.log": b"12345"}


async def test_a_link_that_breaks_in_the_middle_costs_nothing(box):
    """The files are not known to be there, so the instance stays. The next
    try finishes the copy, in the same folder."""
    iid = await box.launch()
    box.put(f"{SCRATCH}/outputs/model.pt")
    box.rsync(first="sleep 1; exit 1")        # and nothing arrives after the break
    ending = asyncio.create_task(box.orch.terminate(iid))
    await box.copying.wait()
    box.break_links()
    with pytest.raises(TerminationBlocked) as refused:
        await ending
    assert [f["path"] for f in refused.value.files] == ["outputs/model.pt"]
    assert "did not finish" in refused.value.report["sync_error"]
    assert box.clouds.instances[iid].status == "active"

    box.rsync()
    await until(lambda: box.orch.connections[iid].state.value == "connected")
    rescue = (await box.orch.terminate(iid))["rescue"]
    assert box.saved(rescue["synced_to"]) == {"outputs/model.pt": b"12345"}
    assert len(list(box.path(f"{VOLUME}/ephemeral-backup").iterdir())) == 1


async def test_a_file_that_was_gone_before_its_turn_is_no_failure(box):
    """rsync ends with 24 then: a job that still runs deletes its temporary
    files. What was there is copied. The termination was refused."""
    iid = await box.launch()
    box.put(f"{SCRATCH}/outputs/model.pt")
    box.rsync(then="echo 'file has vanished: x.tmp' >&2; exit 24")
    rescue = (await box.orch.terminate(iid))["rescue"]
    assert rescue["sync_error"] == "" and rescue["unsaved"] == []
    assert box.saved(rescue["synced_to"]) == {"outputs/model.pt": b"12345"}


async def test_a_copy_that_missed_something_is_a_failure(box):
    iid = await box.launch()
    box.put(f"{SCRATCH}/outputs/model.pt")
    box.rsync(then="echo 'Permission denied (13)' >&2; exit 23")
    with pytest.raises(TerminationBlocked) as refused:
        await box.orch.terminate(iid)
    assert "Permission denied" in refused.value.report["sync_error"]
    assert box.clouds.instances[iid].status == "active"


async def test_nothing_is_copied_to_a_disk_that_is_not_mounted(box):
    iid = await box.launch()
    box.put(f"{SCRATCH}/outputs/model.pt")
    box.mounted = False
    with pytest.raises(TerminationBlocked) as refused:
        await box.orch.terminate(iid)
    assert "not a mounted filesystem" in refused.value.report["sync_error"]
    assert not list(box.path(VOLUME).iterdir())


async def test_the_home_folder_is_asked_about(box):
    iid = await box.launch()
    box.put(f"{HOME}/results/scores.json")
    box.put(f"{HOME}/.cache/model.pt")
    with pytest.raises(HomeFilesAtRisk) as asked:
        await box.orch.terminate(iid, lose_home_files=False)
    assert [f["path"] for f in asked.value.home["files"]] == ["~/results/scores.json"]
    assert box.clouds.instances[iid].status == "active"
