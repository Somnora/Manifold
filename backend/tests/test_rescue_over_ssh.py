"""A termination's look and copy over a real SSH connection (Phase 153).

Everywhere else the box is a mock that says "0". Here the commands run: the
server of tests/ssh_box.py hands them to a shell on this machine, with the
box's folders in place of /workspace/ephemeral, /lambda/nfs and the home
folder. Only `mountpoint` is a stand-in, because nothing can be mounted here.
"""

import asyncio
import random
import re
import shutil
import sys

import pytest

from app import orchestrator
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.orchestrator import HomeFilesAtRisk, TerminationBlocked
from app.sidecar_client import MockSidecarClient
from app.storage import MockStorage
from tests.conftest import make_settings
from tests.ssh_box import HOME, SCRATCH, VOLUME, GpuBox
from tests.test_files import _launch_connected_async
from tests.test_uploads import until

pytestmark = pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")


class RescueBox(GpuBox):
    """Runs what a termination sends, and nothing else."""

    def __init__(self, root):
        super().__init__(root)
        self.rsync()
        self.tool("sha256sum", 'exec shasum -a 256 "$@"')     # macOS has it elsewhere
        self.copying = asyncio.Event()

    def rsync(self, first: str = "", then: str = "") -> None:
        """The machine's own rsync, with something before or after it. The one
        that comes with macOS does not know --info."""
        known = '"${@/#--info=*/--stats}"' if sys.platform == "darwin" else '"$@"'
        self.tool("rsync", f"{first}\n{shutil.which('rsync')} {known} || exit\n{then}")

    def runs(self, command: str) -> bool:
        self.tool("mountpoint", f"exit {0 if self.mounted else 1}")
        if "rsync -a" in command:
            self.copying.set()
        return (super().runs(command) or "rsync -a" in command
                or command.startswith(("du -sk ", "head -c ")))

    def put(self, path: str, data: bytes = b"12345") -> None:
        self.path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path(path).write_bytes(data)

    def saved(self, synced_to: str) -> dict[str, bytes]:
        there = self.path(synced_to)
        return {str(p.relative_to(there)): p.read_bytes()
                for p in there.rglob("*") if p.is_file()}


@pytest.fixture
async def box(tmp_path):
    async with RescueBox(tmp_path / "box") as box:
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


async def test_a_copy_to_this_computer_goes_on_where_the_link_broke(box, tmp_path):
    """It began anew at every try, while the GPU billed (Phase 164)."""
    box.orch.prefs.update({"data_safety": {
        "to_filesystem": False, "to_local": True, "local_dir": str(tmp_path / "here")}})
    iid = await box.launch()
    model = random.Random(1).randbytes(20 << 20)
    box.put(f"{SCRATCH}/outputs/model.pt", model)
    box.put(f"{SCRATCH}/outputs/small.pt", b"small")
    box.break_at = 13 << 20
    with pytest.raises(TerminationBlocked):
        await box.orch.terminate(iid)
    here = tmp_path / "here" / iid / "outputs"
    arrived = (here / f"model.pt{orchestrator.ARRIVING}").read_bytes()
    assert arrived == model[:12 << 20]          # all that had come in whole pieces
    assert box.clouds.instances[iid].status == "active"

    await until(lambda: box.orch.connections[iid].state.value == "connected")
    box.sent = 0
    assert (await box.orch.terminate(iid))["rescue"]["unsaved"] == []
    assert {p.name: p.read_bytes() for p in here.iterdir()} == {
        "model.pt": model, "small.pt": b"small"}
    assert box.sent <= len(model) - len(arrived) + len(b"small")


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


async def test_what_all_copies_take_is_measured_before_the_machine_is_gone(box):
    """Nobody can look afterwards, and they bill as storage until somebody
    deletes them (Phase 157)."""
    sizes = []
    for run in (b"1", b"2"):
        iid = await box.launch()
        box.put(f"{SCRATCH}/outputs/model.pt", run * 3_000_000)
        rescue = (await box.orch.terminate(iid))["rescue"]
        sizes.append(rescue["saved_copies"]["size_bytes"])
    assert 3_000_000 <= sizes[0] < 3_500_000 and 6_000_000 <= sizes[1] < 7_000_000
    name = VOLUME.rsplit("/", 1)[1]
    kept = box.orch.db.saved_copies()[name]
    assert kept["size_bytes"] == sizes[1] and kept["measured_at"]
    said = sorted(n["body"].partition("; ")[2] for n in box.orch.db.list_notifications()
                  if n["kind"] == "data_transferred")
    for text, megabytes in zip(said, "25", strict=True):    # 2.9 and 5.7, plus folders
        assert re.fullmatch(rf"copies from ended machines now take {megabytes}\.\d MB "
                            f"on {name}", text)


@pytest.mark.parametrize("du", ["exit 1", "echo what", "sleep 30"])
async def test_a_size_that_is_not_known_is_not_told_and_stops_nothing(box, du, monkeypatch):
    monkeypatch.setattr(orchestrator, "MEASURE_COPIES_SECONDS", 0.5)
    box.tool("du", du)
    iid = await box.launch()
    box.put(f"{SCRATCH}/outputs/model.pt")
    result = await box.orch.terminate(iid)
    assert result["terminated"] and result["rescue"]["synced_to"]
    assert result["rescue"]["saved_copies"] is None
    assert box.orch.db.saved_copies() == {}
