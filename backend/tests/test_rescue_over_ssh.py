"""A termination's look and copy over a real SSH connection (Phase 153).

Everywhere else the box is a mock that says "0". Here the commands run: the
server of tests/ssh_box.py hands them to a shell on this machine, with the
box's folders in place of /workspace/ephemeral, /lambda/nfs and the home
folder. Only `mountpoint` is a stand-in, because nothing can be mounted here.
"""

import asyncio
import json
import os
import random
import re
import shutil
import subprocess
import sys

import asyncssh
import pytest

from app import orchestrator
from app.data_safety import shell_word
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.orchestrator import HomeFilesAtRisk, TerminationBlocked
from app.sidecar_client import RealSidecarClient
from app.storage import MockStorage
from tests.conftest import make_settings
from tests.ssh_box import HOME, SCRATCH, VOLUME, GpuBox, rsync_script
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
        self.tool("rsync", rsync_script(first, then))

    def runs(self, command: str) -> bool:
        self.tool("mountpoint", f"exit {0 if self.mounted else 1}")
        copies = "--files-from=-" in command
        if copies:
            self.copying.set()
        return (super().runs(command) or copies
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
            sidecar_factory=RealSidecarClient)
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


async def test_a_machine_without_a_filesystem_has_a_way_out(box, tmp_path):
    """Its files had nowhere to go but away: every try ended at "cannot sync",
    unless somebody changed the settings for all machines (Phase 438)."""
    box.orch.prefs.update({"data_safety": {
        "scope": "outputs", "local_dir": str(tmp_path / "here")}})
    iid = await box.launch()
    box.orch.db._execute("UPDATE launches SET filesystem = ''")
    box.put(f"{SCRATCH}/runs/7/model.safetensors", b"weights")
    with pytest.raises(TerminationBlocked) as refused:
        await box.orch.terminate(iid)
    assert "has no filesystem" in refused.value.report["sync_error"]
    assert "save_here=true copies them" in str(refused.value)
    assert not (tmp_path / "here").exists() and box.clouds.instances[iid].status == "active"

    rescue = (await box.orch.terminate(iid, save_here=True))["rescue"]
    copy = tmp_path / "here" / iid / "runs" / "7" / "model.safetensors"
    assert copy.read_bytes() == b"weights" and rescue["unsaved"] == []
    assert box.clouds.instances[iid].status != "active" and not box.orch._save_here


async def test_what_does_not_fit_here_still_stops_it(box, tmp_path):
    box.orch.prefs.update({"data_safety": {
        "max_local_gib": 0, "local_dir": str(tmp_path / "here")}})
    iid = await box.launch()
    box.orch.db._execute("UPDATE launches SET filesystem = ''")
    box.put(f"{SCRATCH}/model.safetensors")
    with pytest.raises(TerminationBlocked) as refused:
        await box.orch.terminate(iid, save_here=True)
    assert refused.value.report["skipped"][0]["reason"]
    assert "save_here" not in str(refused.value)        # that was tried
    assert box.clouds.instances[iid].status == "active"
    # It was said about this machine. The policy for the others is as it was.
    assert not box.orch._data_safety().to_local and not box.orch._data_safety("i-2").to_local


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


# -- a job that still runs while its machine is ended (Phase 169) ----------------


OUT = f"{SCRATCH}/outputs"


def meanwhile(box, *commands: str, before: bool = False) -> None:
    """The first copy runs the first of these commands, the second copy the
    second. They run in outputs/, after it unless `before`."""
    cases = "\n".join(f"{n}) {command};;" for n, command in enumerate(commands, 1))
    step = (f'cd "{box.path(OUT)}"; n=$(($(cat "{box.root}/copies" 2>/dev/null) + 1)); '
            f'echo $n > "{box.root}/copies"; case $n in\n{cases}\nesac; cd /')
    box.rsync(**{"first" if before else "then": step})


OLD = "touch -t 202601010000"       # so nobody has to wait for it to be complete


async def test_what_a_job_finished_during_the_copy_is_saved_too(box):
    """It was deleted with the machine, and nothing said so."""
    iid = await box.launch()
    box.put(f"{OUT}/step_1.pt")
    meanwhile(box, f"echo two > step_2.pt; {OLD} step_2.pt",
              f"echo three > step_3.pt; {OLD} step_3.pt")
    rescue = (await box.orch.terminate(iid))["rescue"]
    assert box.saved(rescue["synced_to"]) == {
        "outputs/step_1.pt": b"12345", "outputs/step_2.pt": b"two\n",
        "outputs/step_3.pt": b"three\n"}
    assert (rescue["files_found"], rescue["unsaved"], rescue["too_late"]) == (3, [], [])
    assert len(box.orch.db.list_notifications()) == 1


async def test_a_checkpoint_that_was_copied_half_written_is_copied_again(box, monkeypatch):
    monkeypatch.setattr(orchestrator, "FRESH_SECONDS", 5.0)
    iid = await box.launch()
    box.put(f"{OUT}/model.pt", b"ha")
    meanwhile(box, "printf lf-and-half >> model.pt")
    rescue = (await box.orch.terminate(iid))["rescue"]     # waits until it is complete
    assert box.saved(rescue["synced_to"]) == {"outputs/model.pt": b"half-and-half"}
    assert rescue["too_late"] == []


async def test_a_good_copy_is_not_replaced_by_half_of_a_new_one(box, monkeypatch):
    """last.pt is written over in place. The machine ends, and it stays told
    that there was a newer one."""
    monkeypatch.setattr(orchestrator, "FRESH_SECONDS", 0.0)
    name = "la[s]t it's.pt"
    iid = await box.launch()
    box.put(f"{OUT}/{name}", b"complete")
    keep_writing = f"echo half > \"{name}\"; touch -t 203001010000 \"{name}\""
    meanwhile(box, f"echo two > step_2.pt; {OLD} step_2.pt; {keep_writing}", keep_writing)
    rescue = (await box.orch.terminate(iid))["rescue"]
    assert box.saved(rescue["synced_to"]) == {
        f"outputs/{name}": b"complete", "outputs/step_2.pt": b"two\n"}
    assert [f["path"] for f in rescue["too_late"]] == [f"outputs/{name}"]
    [told] = box.orch.db.list_notifications()
    assert "1 file(s) that were made or changed in the last seconds" in told["body"]
    assert name in told["body"]


async def test_a_log_that_grows_all_the_time_keeps_no_machine(box, monkeypatch):
    monkeypatch.setattr(orchestrator, "FRESH_SECONDS", 0.0)
    iid = await box.launch()
    box.put(f"{OUT}/metrics.jsonl")
    writing = asyncio.create_task(grow(box.path(f"{OUT}/metrics.jsonl")))
    rescue = (await box.orch.terminate(iid))["rescue"]
    writing.cancel()
    assert box.saved(rescue["synced_to"])["outputs/metrics.jsonl"].startswith(b"12345")
    assert [f["path"] for f in rescue["too_late"]] == ["outputs/metrics.jsonl"]


async def grow(path) -> None:
    while True:
        with path.open("ab") as fh:
            fh.write(b"{}\n")
        await asyncio.sleep(0.01)


async def test_files_that_are_made_faster_than_saved_are_not_saved(box, monkeypatch):
    monkeypatch.setattr(orchestrator, "SHORT_ROUND_SECONDS", 0.0)
    iid = await box.launch()
    box.put(f"{OUT}/0.pt")
    meanwhile(box, *(f"echo x > {n}.pt; {OLD} {n}.pt" for n in range(1, 9)))
    with pytest.raises(TerminationBlocked) as refused:
        await box.orch.terminate(iid)
    assert [f["path"] for f in refused.value.files] == [f"outputs/{orchestrator.RESCUE_ROUNDS}.pt"]
    # The next try saves that one, and a last short round is as good as none.
    monkeypatch.setattr(orchestrator, "SHORT_ROUND_SECONDS", 30.0)
    rescue = (await box.orch.terminate(iid))["rescue"]
    assert f"outputs/{orchestrator.RESCUE_ROUNDS}.pt" in box.saved(rescue["synced_to"])


async def test_where_nothing_can_be_saved_a_file_being_written_counts(box, monkeypatch):
    monkeypatch.setattr(orchestrator, "FRESH_SECONDS", 0.0)
    iid = await box.launch()
    box.put(f"{SCRATCH}/run/train.log")
    box.rsync(first=f'mkdir -p "{box.path(OUT)}"; echo x > "{box.path(OUT)}/new.pt"; '
                    f'touch -t 203001010000 "{box.path(OUT)}/new.pt"; exit 1')
    with pytest.raises(TerminationBlocked) as refused:
        await box.orch.terminate(iid)
    assert [f["path"] for f in refused.value.files] == ["outputs/new.pt"]


@pytest.mark.parametrize("both", [False, True])
async def test_it_is_the_same_for_copies_to_this_computer(box, tmp_path, monkeypatch, both):
    box.orch.prefs.update({"data_safety": {
        "to_filesystem": both, "to_local": True, "local_dir": str(tmp_path / "here")}})
    iid = await box.launch()
    box.put(f"{OUT}/a.pt")
    box.put(f"{OUT}/old.pt", b"longer than the other")
    real, copied = box.orch._download_to_local, []

    async def download(instance_id, path, folder):
        copied.append(path)
        if len(copied) == 1:            # the job goes on, and tidies up
            box.path(f"{OUT}/old.pt").unlink()
            box.put(f"{OUT}/new.pt", b"new")
            os.utime(box.path(f"{OUT}/new.pt"), (1, 1))
        return await real(instance_id, path, folder)

    monkeypatch.setattr(box.orch, "_download_to_local", download)
    rescue = (await box.orch.terminate(iid))["rescue"]
    here = tmp_path / "here" / iid / "outputs"
    assert {p.name: p.read_bytes() for p in here.iterdir()} == {"a.pt": b"12345", "new.pt": b"new"}
    assert copied == ["outputs/a.pt", "outputs/old.pt", "outputs/new.pt"]
    assert rescue["unsaved"] == [] and rescue["downloaded_bytes"] == 8
    if both:
        assert box.saved(rescue["synced_to"])["outputs/new.pt"] == b"new"


async def test_a_link_that_goes_down_before_the_second_look(box):
    """What was known to be there is saved. That is said, and is no reason to
    keep the machine."""
    iid = await box.launch()
    box.put(f"{OUT}/model.pt")
    real = box.orch._look_for_files
    answers = [real, lambda _iid: _nobody_answers()]
    box.orch._look_for_files = lambda iid: answers.pop(0)(iid)
    result = await box.orch.terminate(iid)
    assert result["terminated"] and result["rescue"]["unsaved"] == []
    assert box.saved(result["rescue"]["synced_to"]) == {"outputs/model.pt": b"12345"}
    [told] = box.orch.db.list_notifications()
    assert "could not look everywhere: gone" in told["body"]


async def _nobody_answers():
    return None, None, "gone"


# -- what only root may read (Phase 190) --------------------------------------
#
# A container writes as root, and safetensors gives a model to its owner alone.

MODEL = f"{SCRATCH}/train/run1/model.safetensors"


@pytest.fixture(params=["the file", "its folder", "what a link leads to"])
def private(box, request):
    """A model that the login user cannot read. Its name in a copy."""
    box.put(f"{SCRATCH}/train.log")
    if request.param == "what a link leads to":
        box.put("/data2/run1/model.safetensors")
        box.path(SCRATCH).joinpath("train").symlink_to(box.path("/data2/run1"))
        box.for_root_alone("/data2/run1")
        return "train/model.safetensors"
    box.put(MODEL)
    box.for_root_alone(MODEL if request.param == "the file" else f"{SCRATCH}/train")
    return "train/run1/model.safetensors"


async def test_what_only_root_may_read_is_saved_by_root(box, private):
    box.sudo(True)
    iid = await box.launch()
    rescue = (await box.orch.terminate(iid))["rescue"]
    assert rescue["files_found"] == 1 and rescue["check_error"] == ""
    assert box.saved(rescue["synced_to"])[private] == b"12345"


async def test_what_nobody_can_read_keeps_the_machine(box, private):
    """It was a remark in the report, and the machine was ended."""
    iid = await box.launch()
    with pytest.raises(TerminationBlocked) as refused:
        await box.orch.terminate(iid)
    assert box.clouds.instances[iid].status == "active"
    [left] = refused.value.files
    if left.get("unread"):
        assert left["path"] == "train/" and left["size_bytes"] is None
        assert "1 place(s) that cannot be read on" in str(refused.value)
    else:
        assert left["path"] == private and left["size_bytes"] == 5
    assert (await box.orch.terminate(iid, force=True))["terminated"]


async def test_a_link_from_inside_a_container_is_no_place_of_this_machine(box):
    """There /root is the container's. Here it is root's own, and closed."""
    iid = await box.launch()
    box.path(f"{SCRATCH}/latest").symlink_to("/root/runs/1")
    rescue = (await box.orch.terminate(iid))["rescue"]
    assert rescue["check_error"] == "" and rescue["files_found"] == 0


async def test_a_file_for_root_alone_is_copied_to_this_computer(box, tmp_path):
    box.orch.prefs.update({"data_safety": {
        "to_filesystem": False, "to_local": True, "local_dir": str(tmp_path / "here")}})
    iid = await box.launch()
    box.put(MODEL, os.urandom(3_000_000))
    box.put(f"{SCRATCH}/closed/a.pt", b"")
    model = box.path(MODEL).read_bytes()
    box.for_root_alone(MODEL)
    box.for_root_alone(f"{SCRATCH}/closed")
    with pytest.raises(TerminationBlocked) as refused:
        await box.orch.terminate(iid)
    assert {f["path"] for f in refused.value.files} == {
        "closed/", "train/run1/model.safetensors"}
    assert "a password is required" in str(refused.value.report["skipped"])

    box.sudo(True)
    rescue = (await box.orch.terminate(iid))["rescue"]
    here = tmp_path / "here" / iid
    assert rescue["unsaved"] == [] and (here / "closed/a.pt").read_bytes() == b""
    assert (here / "train/run1/model.safetensors").read_bytes() == model


def odd_names(box, monkeypatch) -> None:
    """Lets the box have names that are not UTF-8. Linux takes any byte, and a
    Mac's disk does not: there, a sign from Unicode's private part stands in for
    each such byte, on the box's disk and nowhere else."""
    if sys.platform != "darwin":
        return
    real_map, real_run, real_pass = (
        asyncssh.SFTPServer.map_path, asyncio.create_subprocess_shell, box._pass_on)

    def on_disk(name: bytes) -> bytes:
        return "".join(chr(0xE000 + ord(c) - 0xDC00) if "\udc80" <= c <= "\udcff" else c
                       for c in name.decode("utf-8", "surrogateescape")).encode()

    def run(command, **options):
        return real_run(re.sub(
            r"\\([2-3]\d\d)", lambda byte: "".join(
                f"\\{b:03o}" for b in chr(0xE000 + int(byte[1], 8)).encode()), command), **options)

    async def pass_on(source, to):
        class Answer:
            write = staticmethod(lambda block: to.write(block.replace(b"\\ue0", b"\\udc")))
            drain = staticmethod(to.drain)
        await real_pass(source, Answer)

    monkeypatch.setattr(asyncssh.SFTPServer, "map_path",
                        lambda self, path: real_map(self, on_disk(path)))
    monkeypatch.setattr(asyncio, "create_subprocess_shell", run)
    monkeypatch.setattr(box, "_pass_on", pass_on)


def odd(name: bytes) -> str:
    if sys.platform != "darwin":
        return os.fsdecode(name)
    return "".join(chr(0xE000 + byte) if byte > 127 else chr(byte) for byte in name)


@pytest.mark.parametrize("for_root", [False, True])
async def test_a_name_that_is_not_utf_8_is_saved_here(box, tmp_path, monkeypatch, for_root):
    """Phase 300. Such names come out of archives from Windows. The file could
    not be asked for by its name, so its machine was never ended by itself."""
    odd_names(box, monkeypatch)
    here = tmp_path / "here"
    box.orch.prefs.update({"data_safety": {
        "to_filesystem": False, "to_local": True, "local_dir": str(here)}})
    iid = await box.launch()
    there = {b"gr\xf6sse 100%.pt": b"o", b"gr\xe4sse 100%.pt": b"a", b"it's \xb5/x.pt": b"m"}
    for name, content in there.items():
        box.put(f"{OUT}/{odd(name)}", content)
        os.utime(box.path(f"{OUT}/{odd(name)}"), (1, 1))
        if for_root:
            box.for_root_alone(f"{OUT}/{odd(name)}")
    box.sudo(for_root)
    # A part of the first is here already, so it is compared with the original.
    arrived = here / iid / "outputs" / ("gr%F6sse 100%.pt" + orchestrator.ARRIVING)
    arrived.parent.mkdir(parents=True)
    arrived.write_bytes(b"o")
    answer = await box.orch.terminate(iid)
    json.dumps(answer, ensure_ascii=False).encode()         # as the route sends it
    assert answer["rescue"]["unsaved"] == []
    assert {f["path"] for f in answer["rescue"]["downloaded"]} == {
        "outputs/gr%F6sse 100%.pt", "outputs/gr%E4sse 100%.pt", "outputs/it's %B5/x.pt"}
    assert {str(p.relative_to(here / iid / "outputs")): p.read_bytes()
            for p in here.rglob("*") if p.is_file()} == {
        "gr%F6sse 100%.pt": b"o", "gr%E4sse 100%.pt": b"a", "it's %B5/x.pt": b"m"}
    assert any("head -c 1 " in command for command in box.asked)


async def test_a_file_with_such_a_name_that_cannot_be_read_is_named(box, tmp_path, monkeypatch):
    odd_names(box, monkeypatch)
    box.orch.prefs.update({"data_safety": {
        "to_filesystem": False, "to_local": True, "local_dir": str(tmp_path / "here")}})
    iid = await box.launch()
    name = f"{OUT}/{odd(b'gr' + bytes([0xf6]) + b'sse.pt')}"
    box.put(name)
    box.for_root_alone(name)
    with pytest.raises(TerminationBlocked) as refused:
        await box.orch.terminate(iid)
    assert [f["path"] for f in refused.value.files] == ["outputs/gr%F6sse.pt"]
    json.dumps(refused.value.report, ensure_ascii=False).encode()


@pytest.mark.parametrize("name", [
    b"/data/plain.pt", b"/data/it's $HOME `x` \"y\" \\ %s\xf6 1.pt", b"/data/\xff7\xc3\xbc"])
def test_a_shell_gets_the_name_as_it_is(name):
    word = shell_word(name.decode("utf-8", "surrogateescape"))
    for shell in ("sh", "bash"):
        said = subprocess.run([shell, "-c", f"printf %s {word}"], capture_output=True)
        assert said.stdout == name


async def test_a_copy_that_stopped_goes_on_as_root(box, tmp_path):
    """What has arrived is compared by root too."""
    box.orch.prefs.update({"data_safety": {
        "to_filesystem": False, "to_local": True, "local_dir": str(tmp_path / "here")}})
    box.sudo(True)
    iid = await box.launch()
    model = os.urandom(3_000_000)
    box.put(MODEL, model)
    box.for_root_alone(MODEL)
    part = tmp_path / "here" / iid / "train/run1" / ("model.safetensors" + orchestrator.ARRIVING)
    part.parent.mkdir(parents=True)
    part.write_bytes(model[:1_000_000])
    await box.orch.terminate(iid)
    assert part.with_name("model.safetensors").read_bytes() == model
    assert any(f" 1000000 {len(model)}" not in c and " 1000000 -1" in c for c in box.asked)


async def test_a_folder_of_the_home_folder_that_is_for_root_alone(box):
    iid = await box.launch()
    box.put(f"{HOME}/runs/model.pt")
    box.for_root_alone(f"{HOME}/runs")
    box.sudo(True)
    with pytest.raises(HomeFilesAtRisk) as asked:
        await box.orch.terminate(iid, lose_home_files=False)
    assert [f["path"] for f in asked.value.files] == ["~/runs/model.pt"]
    box.sudo(False)
    await box.orch.terminate(iid, lose_home_files=False)
    assert any("everywhere in the home folder: 1 place(s) could not be read: ~/runs/"
               in row["detail"] for row in box.orch.db.list_audit())
