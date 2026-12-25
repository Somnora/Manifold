"""A result that is only a link to its place elsewhere on the machine (Phase 179).

`outputs/best.pt -> /home/ubuntu/run/best.pt` was looked at, found, and called
saved. What the copy got was the link, and the file was deleted with the
machine. A folder behind a link was not even looked at.
"""

import os
import shutil

import pytest

from app import data_safety
from app.orchestrator import TerminationBlocked
from tests.ssh_box import HOME, SCRATCH
from tests.test_always_looked import copy, look
from tests.test_rescue_over_ssh import box  # noqa: F401 - a fixture

pytestmark = pytest.mark.skipif(shutil.which("rsync") is None, reason="needs rsync")


@pytest.fixture
def machine(tmp_path):
    """`disk` is the scratch disk, `other` a place beside it that is lost too."""
    class Machine:
        disk, other, there = (tmp_path / n for n in ("disk", "other", "there"))

        def put(self, path, text="12345"):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)

        def link(self, name, to):
            (self.disk / name).parent.mkdir(parents=True, exist_ok=True)
            (self.disk / name).symlink_to(to)

        def found(self):
            return sorted(f["path"] for f in look(self.disk)[0]["files"])

        def copied(self, **options):
            """What the copy holds: a file's text, or where a link leads."""
            copy(self.disk, self.there, tmp_path / "tools", **options)
            return {str(p.relative_to(self.there)):
                    os.readlink(p) if p.is_symlink() else p.read_text()
                    for p in self.there.rglob("*") if p.is_symlink() or p.is_file()}

    this = Machine()
    this.disk.mkdir()
    this.other.mkdir()
    return this


def test_what_links_lead_to_is_found_and_copied(machine):
    machine.put(machine.disk / "here.pt", "here")
    machine.put(machine.other / "run" / "best.pt", "the weights")
    machine.put(machine.other / "run" / "deep" / "config.json", "{}")
    machine.link("outputs/best.pt", machine.other / "run" / "best.pt")
    machine.link("outputs/train.log", machine.other / "run" / "deep" / "config.json")
    machine.link("runs/latest", machine.other / "run")
    machine.link("gone.pt", machine.other / "nothing")
    assert machine.found() == ["here.pt", "outputs/best.pt", "runs/latest/best.pt"]
    others = look(machine.disk)[0]["others"]
    assert sorted(others.pop("newest")) == ["outputs/train.log", "runs/latest/deep/config.json"]
    assert others == {"count": 2, "size_bytes": 4}
    wanted = {"here.pt": "here", "outputs/best.pt": "the weights", "outputs/train.log": "{}",
              "runs/latest/best.pt": "the weights", "runs/latest/deep/config.json": "{}",
              "gone.pt": str(machine.other / "nothing")}
    assert machine.copied() == wanted
    # The next round of the same rescue brings what is new, and nothing is lost.
    machine.put(machine.other / "run" / "best.pt", "better weights")
    machine.put(machine.other / "run" / "last.pt", "last")
    assert machine.copied() == {
        **wanted, "outputs/best.pt": "better weights", "runs/latest/best.pt": "better weights",
        "runs/latest/last.pt": "last"}


def test_the_links_of_an_older_copy_make_room(machine):
    machine.put(machine.other / "run" / "best.pt")
    machine.link("runs", machine.other / "run")
    machine.link("best.pt", machine.other / "run" / "best.pt")
    shutil.copytree(machine.disk, machine.there, symlinks=True)
    assert machine.copied() == {"runs/best.pt": "12345", "best.pt": "12345"}
    assert (machine.other / "run" / "best.pt").read_text() == "12345"


def test_links_that_stay_on_the_disk_are_as_they_were(machine):
    """HuggingFace's cache is made like this: the name is a link to a blob."""
    machine.put(machine.disk / "hub" / "blobs" / "ab12", "weights")
    machine.link("hub/snapshots/model.safetensors", "../blobs/ab12")
    machine.link("again", machine.disk / "hub")
    assert machine.found() == ["hub/snapshots/model.safetensors"]
    assert machine.copied() == {
        "hub/blobs/ab12": "weights", "hub/snapshots/model.safetensors": "../blobs/ab12",
        "again": str(machine.disk / "hub")}


def test_links_in_circles_end(machine):
    machine.put(machine.disk / "own.pt")
    machine.put(machine.other / "a" / "a.pt")
    machine.put(machine.other / "b" / "b.pt")
    (machine.other / "a" / "to_b").symlink_to(machine.other / "b")
    (machine.other / "b" / "to_a").symlink_to(machine.other / "a")
    (machine.other / "b" / "home").symlink_to(machine.disk)
    machine.link("start", machine.other / "a")
    machine.link("second", machine.other / "a")
    machine.link("everything", machine.disk.parent)     # the scratch disk is in there
    found = machine.found()
    assert {"a.pt", "b.pt", "own.pt"} == {os.path.basename(f) for f in found}
    copied = machine.copied()
    assert {f for f in copied if f.endswith(".pt")} == set(found)
    assert [f for f in found if f.endswith("own.pt")] == ["own.pt"]


def test_what_is_nobodys_work_is_left(machine):
    for name in (".cache/huggingface/x.safetensors", ".hidden.pt", "node_modules/a/x.png",
                 "venv/pyvenv.cfg", "venv/lib/x.npy", "conda/conda-meta/history",
                 "conda/share/x.png", "tools/site-packages/x.npy"):
        machine.put(machine.other / name)
    machine.put(machine.other / "mine.pt")
    machine.link("home", machine.other)
    machine.link(".venv", machine.other / "tools")
    machine.link("cache/hf", machine.other / ".cache")
    machine.link("system", "/usr/share")
    machine.link("root", "/")
    machine.link("program", "/usr/bin/env")
    assert machine.found() == ["home/mine.pt"]
    # venv/pyvenv.cfg
    assert look(machine.disk)[0]["others"]["count"] == 1
    assert machine.copied() == {
        "home/mine.pt": "12345", "home/venv/pyvenv.cfg": "12345",
        ".venv": str(machine.other / "tools"), "cache/hf": str(machine.other / ".cache"),
        "system": "/usr/share", "root": "/", "program": "/usr/bin/env"}


@pytest.mark.parametrize("disks", ['{}', '{"PLACE": "nfs4"}'], ids=["a volume", "a network disk"])
def test_what_outlives_the_machine_is_neither_lost_nor_copied(machine, monkeypatch, disks):
    """Copying it would put the persistent filesystem into itself."""
    volume = machine.other / ("nfs/data" if disks == "{}" else "team")
    machine.put(volume / "models" / "big.pt")
    machine.put(machine.other / "beside.pt")
    machine.link("big.pt", volume / "models" / "big.pt")
    machine.link("models", volume / "models")
    machine.link("around", machine.other)
    for name in ("_LOOK", "_COPY"):
        script = getattr(data_safety, name)
        assert "/lambda/nfs/" in script
        monkeypatch.setattr(data_safety, name, script.replace(
            "/lambda/nfs/", f"{machine.other}/nfs/").replace(
            "\n@functools", f"\nDISKS = {disks.replace('PLACE', str(volume))}\n"
            f"os.path.ismount = lambda place: place in ('/', '{volume}')\n@functools", 1))
    assert machine.found() == ["around/beside.pt"]
    assert machine.copied() == {
        "around/beside.pt": "12345", "big.pt": str(volume / "models" / "big.pt"),
        "models": str(volume / "models")}


def test_every_name_and_many_of_them(machine):
    odd = ["it's a \"run\" $HOME", "größe", "a[1]*?", "back\\slash", "back\\[1]", "two\nlines",
           "#x", "- y"]
    for name in odd:
        machine.put(machine.other / name / "m.pt")
        machine.link(name, machine.other / name)
        machine.put(machine.disk / "kept" / name / "m.pt")
    machine.put(machine.disk / "a1x" / "m.pt")          # which "a[1]*?" would match
    # Too many for one command line, as in a dataset made of links.
    machine.put(machine.other / "one.png")
    for number in range(5_000):
        machine.link(f"images/of the training set/{number:06}.png", machine.other / "one.png")
    found, copied = machine.found(), machine.copied()
    assert len(found) == 5_000 + 2 * len(odd) + 1 and set(copied) == set(found)
    assert set(copied.values()) == {"12345"}


def test_a_copy_that_stays_as_it_is(machine):
    """A file that is being written while the last round runs."""
    machine.put(machine.other / "run" / "log.csv", "whole")
    machine.put(machine.other / "run" / "a.pt", "old")
    machine.link("run", machine.other / "run")
    machine.copied()
    machine.put(machine.other / "run" / "log.csv", "ha")
    machine.put(machine.other / "run" / "a.pt", "newer")
    assert machine.copied(leave={"run/log.csv"}) == {"run/log.csv": "whole", "run/a.pt": "newer"}
    machine.put(machine.other / "run" / "a.pt", "newest!")
    assert machine.copied(leave={"run/log.csv", "run/a.pt"}) == {
        "run/log.csv": "whole", "run/a.pt": "newer"}


@pytest.mark.skipif(os.geteuid() == 0, reason="root may read everything")
def test_a_linked_folder_it_may_not_read_is_counted(machine):
    machine.link("shut", machine.other)
    machine.other.chmod(0)
    try:
        assert look(machine.disk)[1] == ["shut/"]
    finally:
        machine.other.chmod(0o700)


# -- a termination ------------------------------------------------------------------


def results_elsewhere(box):
    box.put("/mnt/run/best.pt", b"the weights")
    box.path(f"{SCRATCH}/outputs").symlink_to(box.path("/mnt/run"))
    box.put(f"{HOME}/last.pt", b"the last ones")
    box.path(f"{SCRATCH}/last.pt").symlink_to(box.path(f"{HOME}/last.pt"))


async def test_a_termination_saves_them(box):  # noqa: F811
    iid = await box.launch()
    results_elsewhere(box)
    rescue = (await box.orch.terminate(iid))["rescue"]
    assert rescue["files_found"] == 2 and rescue["unsaved"] == []
    assert box.saved(rescue["synced_to"]) == {
        "outputs/best.pt": b"the weights", "last.pt": b"the last ones"}
    shutil.rmtree(box.path("/mnt"))             # with the machine
    assert not [p for p in box.path(rescue["synced_to"]).rglob("*") if p.is_symlink()]


async def test_a_termination_that_cannot_save_them_is_refused(box):  # noqa: F811
    iid = await box.launch()
    results_elsewhere(box)
    box.mounted = False
    with pytest.raises(TerminationBlocked) as refused:
        await box.orch.terminate(iid)
    assert sorted(f["path"] for f in refused.value.files) == ["last.pt", "outputs/best.pt"]
    assert box.clouds.instances[iid].status == "active"


async def test_they_come_to_this_computer_too(box, tmp_path):  # noqa: F811
    box.orch.prefs.update({"data_safety": {
        "to_filesystem": False, "to_local": True, "local_dir": str(tmp_path / "here")}})
    iid = await box.launch()
    results_elsewhere(box)
    rescue = (await box.orch.terminate(iid))["rescue"]
    here = tmp_path / "here" / iid
    assert rescue["unsaved"] == [] and (here / "outputs/best.pt").read_bytes() == b"the weights"
    assert (here / "last.pt").read_bytes() == b"the last ones"
