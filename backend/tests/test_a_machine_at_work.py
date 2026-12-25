"""What a trial on a real Ubuntu machine showed (Phase 192). Containers run as
root there, so a job's files and folders are root's: uploads into them failed,
one such file ended an agent's checkpoints, and a template that said `mounts:`
ran without them. And files that went with an idle machine rang no bell."""

import json
import os
import shlex
import subprocess

import asyncssh
import pytest

from app import uploads
from app.connections import CommandTimeout
from app.harness import checkpoints as ck
from app.harness.workspace import LocalWorkspaceAdapter, WorkspaceError
from app.templates import TemplateError, load_templates, parse_template
from tests.harness_support import (git_test, isolate_home, make_git_repo,
                                   remote_test_adapter)
from tests.ssh_box import SCRATCH, VOLUME, GpuBox
from tests.test_always_looked import answer, look
from tests.test_downloads import connected
from tests.test_scratch_saved import box as ending        # noqa: F401 (a fixture)
from tests.test_scratch_saved import without_a_disk

not_root = pytest.mark.skipif(os.geteuid() == 0, reason="root may do everything")


# -- templates: what nothing reads -------------------------------------------------

TEMPLATE = {"name": "z", "description": "d", "image": "python:3.12-slim",
            "command": "python x.py"}


def saved(**more):
    return parse_template(json.dumps({**TEMPLATE, **more}), source="custom",
                          author_role="admin")


@pytest.mark.parametrize("more, said", [
    ({"mounts": [{"host": "{ephemeral}/a", "container": "/a"}]}, "mounts"),
    ({"volumes": [{"host": "{ephemeral}/a", "container": "/a", "readonly": True}]}, "readonly"),
    ({"parameters": [{"name": "p", "type": "string", "required": True}]}, "required"),
    ({"gpu": {"count": 1}}, "count"),
])
def test_a_template_with_a_key_that_does_nothing_is_not_saved(more, said):
    with pytest.raises(TemplateError, match=said) as refused:
        saved(**more)
    assert "not saved" in str(refused.value)


def test_from_a_file_it_loads_and_says_so(tmp_path):
    (tmp_path / "z.yaml").write_text(json.dumps({**TEMPLATE, "mounts": []}))
    templates, errors = load_templates(tmp_path)
    assert errors == {} and any("mounts" in w for w in templates["z"].warnings)


@pytest.mark.parametrize("more", [{"volumes": ["./a:/a"]}, {"ports": ["8000:8000"]},
                                  {"parameters": {"p": "string"}}, {"gpu": "all"}])
def test_the_short_forms_of_compose_are_answered_with_an_example(more):
    with pytest.raises(TemplateError, match=next(iter(more))):
        saved(**more)


# -- uploads into a folder that a container made --------------------------------------


class RootsBox(GpuBox):
    """A box where `sudo chown` gives a folder to the login user."""

    def __init__(self, root):
        super().__init__(root)
        self.tool("realpath", 'exec python3 -c "import os, sys; '
                              'print(os.path.realpath(sys.argv[-1]))" "$@"')
        self.tool("chown", f"""for last; do :; done
grep -vxF -- "$last" {self.root}/closed > {self.root}/left
mv {self.root}/left {self.root}/closed""")

    def roots(self, remote: str, mode: int):
        self.path(remote).mkdir(parents=True, exist_ok=True)
        self.for_root_alone(remote)
        self.path(remote).chmod(mode)


@pytest.fixture
async def box(tmp_path, monkeypatch):
    async with connected(RootsBox(tmp_path / "box"), tmp_path, monkeypatch) as box:
        yield box


def put(box, path, data=b"hello", **params):
    return box.client.put(f"/instances/{box.id}/files/upload", content=data,
                          params={"path": path, "total": len(data), **params})


def changed(box):
    return [row["detail"] for row in box.app.state.orchestrator.db.list_audit(limit=50)
            if row["action"] == "folder_made_writable"]


@not_root
@pytest.mark.parametrize("mode", [0o555, 0o000])
@pytest.mark.parametrize("disk", [SCRATCH, f"{VOLUME}/datasets"])
async def test_an_upload_goes_into_a_folder_that_was_roots(box, disk, mode):
    box.sudo(True)
    box.roots(f"{disk}/made", mode)
    done = await put(box, f"{disk}/made/new.txt")
    assert done.status_code == 200, done.text
    assert box.path(f"{disk}/made/new.txt").read_bytes() == b"hello"
    assert len(changed(box)) == 1 and f"{disk}/made was made" in changed(box)[0]
    assert (await put(box, f"{disk}/made/two.txt")).status_code == 200
    assert len(changed(box)) == 1          # it is ours by now


@not_root
async def test_without_sudo_the_reason_is_said(box):
    box.roots(f"{SCRATCH}/made", 0o555)
    refused = await put(box, f"{SCRATCH}/made/new.txt")
    assert refused.status_code == 422 and changed(box) == []
    assert "/made" in refused.json()["detail"] and "sudo" in refused.json()["detail"]


@not_root
async def test_a_folder_nobody_can_look_into_has_nothing_yet(box):
    box.roots(f"{SCRATCH}/made", 0)
    there = await box.client.get(f"/instances/{box.id}/files/upload",
                                 params={"path": f"{SCRATCH}/made/a", "total": 9})
    assert there.status_code == 200 and there.json()["arrived_bytes"] == 0


@pytest.mark.parametrize("leads_to", ["/etc", "/workspace/ephemeral-not", "/lambda/nfs"])
def test_only_folders_on_the_disks_for_files_are_changed(tmp_path, leads_to):
    """The folder's real place counts: a link may lead anywhere."""
    for name, does in {"realpath": f"echo {leads_to}", "chown": f"touch {tmp_path}/changed",
                       "mkdir": f"touch {tmp_path}/changed",
                       "sudo": 'shift; exec "$@"'}.items():
        (tmp_path / name).write_text(f"#!/bin/sh\n{does}\n")
        (tmp_path / name).chmod(0o755)
    done = subprocess.run(["sh", "-c", uploads.make_ours_line(f"{SCRATCH}/link")],
                          env={"PATH": f"{tmp_path}:/usr/bin:/bin"},
                          capture_output=True, text=True)
    assert done.returncode == 1 and "belongs to the system" in done.stderr
    assert not (tmp_path / "changed").exists()


def test_the_folders_name_is_only_a_name():
    words = shlex.split(uploads.make_ours_line("/workspace/ephemeral/a'; reboot #"))
    assert "/workspace/ephemeral/a'; reboot #" in words


# -- an agent's session beside root's files ------------------------------------------

SID = "hs_p192"


@pytest.fixture(params=["here", "on the machine"])
def folder(request, tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    root = make_git_repo(tmp_path / "repo", {"a.txt": "a\n", "kept.txt": "k\n"}).resolve()
    (root / "out").mkdir()
    (root / "out" / "model.bin").write_text("weights")
    (root / "shut").mkdir()
    (root / "shut" / "deep.txt").write_text("deep")
    return root


@pytest.fixture
def adapter(request, folder, tmp_path):
    if request.node.callspec.params["folder"] == "here":
        return LocalWorkspaceAdapter(folder)
    return remote_test_adapter(folder, tmp_path)[0]


@pytest.fixture
def closed(folder):
    paths = [folder / "out" / "model.bin", folder / "kept.txt", folder / "shut"]
    for path in paths:
        path.chmod(0)
    yield paths
    for path in paths:
        if path.exists():
            path.chmod(0o700)


@not_root
async def test_a_checkpoint_goes_on_beside_them_and_names_them(folder, adapter, closed):
    taken = await ck.create_checkpoint(adapter, SID, 1)
    assert {row["path"]: row["reason"] for row in taken["not_checkpointed"]} == {
        path: ck.REASON_UNREADABLE for path in ("out/model.bin", "kept.txt", "shut")}
    names = git_test(folder, "ls-tree", "-r", "--name-only", taken["commit_sha"]).stdout
    assert names.decode().split() == ["a.txt", "kept.txt"]      # HEAD's, not deleted
    for path in ("out/model.bin", "kept.txt"):
        assert await ck.path_coverage(adapter, path) == (False, ck.REASON_UNREADABLE)
    assert await ck.path_coverage(adapter, "a.txt") == (True, None)


@not_root
@pytest.mark.parametrize("opened", [False, True])
async def test_undo_never_touches_what_was_not_saved(folder, adapter, closed, opened):
    """`opened`: after the checkpoint somebody ran `sudo chown`. The files are
    new to git then, and an undo would delete them."""
    first = await ck.create_checkpoint(adapter, SID, 1)
    (folder / "a.txt").write_text("changed\n")
    (folder / "new.txt").write_text("new\n")
    if opened:
        for path in closed:
            path.chmod(0o700)
        (folder / "kept.txt").write_text("written since\n")
    result = await ck.rollback_to(adapter, first["commit_sha"], SID, 2)
    for path in closed:
        path.chmod(0o700)
    assert (folder / "a.txt").read_text() == "a\n" and not (folder / "new.txt").exists()
    assert (folder / "out" / "model.bin").read_text() == "weights"
    assert (folder / "shut" / "deep.txt").read_text() == "deep"
    assert (folder / "kept.txt").read_text() == ("written since\n" if opened else "k\n")
    if opened:
        assert {row["path"] for row in result["errors"]} == {
            "out/model.bin", "kept.txt", "shut"}
        assert ck.rollback_outcome(result) == "partial"


async def test_a_file_too_large_to_save_is_not_deleted_by_an_undo(folder, adapter):
    (folder / "big.bin").write_bytes(b"x" * 5000)
    first = await ck.create_checkpoint(adapter, SID, 1, max_file_bytes=1000)
    (folder / "big.bin").write_bytes(b"small now")
    result = await ck.rollback_to(adapter, first["commit_sha"], SID, 2, max_file_bytes=1000)
    assert (folder / "big.bin").read_bytes() == b"small now"
    assert [row["path"] for row in result["errors"]] == ["big.bin"]


async def test_reading_and_writing_them_says_whose_they_are(tmp_path, monkeypatch):
    isolate_home(monkeypatch, tmp_path)
    root = make_git_repo(tmp_path / "repo", {"a.txt": "a\n"})
    adapter, conn = remote_test_adapter(root, tmp_path)

    async def refused(path):
        raise asyncssh.SFTPPermissionDenied("Permission denied")

    monkeypatch.setattr(conn, "sftp_size", refused)
    with pytest.raises(WorkspaceError, match="a.txt: Permission denied.*sudo chown"):
        await adapter.read_bytes("a.txt", max_bytes=10)
    if os.geteuid():
        (root / "a.txt").chmod(0o444)
        root.chmod(0o555)
        try:
            with pytest.raises(WorkspaceError, match="sudo chown"):
                await adapter.write_text("b.txt", "b")
        finally:
            root.chmod(0o755)


# -- files that go with a machine nobody was asked about ----------------------------


def test_the_newest_are_named_without_the_job_logs(tmp_path):
    for age, name in enumerate(["a.py", "b.log", "repo/calc.py", "c.txt", "d.txt", "e.txt",
                                "task-logs/1.log"]):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("x")
        os.utime(tmp_path / name, (1000 + age, 1000 + age))
    others = look(tmp_path)[0]["others"]
    assert others == {"count": 7, "size_bytes": 7,
                      "newest": ["e.txt", "d.txt", "c.txt", "repo/calc.py", "b.log"]}


def others(*names):
    said = json.loads(answer(others=(4, 5_000)))
    said["others"]["newest"] = list(names)
    return json.dumps(said)


def rang(os_pings):
    return [body for title, body in os_pings if "scratch disk" in title]


def end_by_itself(client, ending):
    client.portal.call(lambda: client.app.state.orchestrator.terminate(
        ending.id, reason="idle"))
    assert ending.status() == "terminated"


def no_copy():
    raise CommandTimeout("command timed out after 600s")


def test_code_that_goes_with_an_idle_machine_rings(client, ending, os_pings):  # noqa: F811
    ending.says, ending.copy = others("repo/calc.py", "notes.md"), no_copy
    end_by_itself(client, ending)
    [body] = rang(os_pings)
    assert "4 other file(s)" in body and "repo/calc.py, notes.md" in body
    assert "did not finish" in body
    assert "repo/calc.py" in ending.rows("data_rescue")[0]


def test_without_a_persistent_disk_it_rings_too(client, ending, os_pings):  # noqa: F811
    without_a_disk(client, ending)
    ending.says = others("repo/calc.py")
    end_by_itself(client, ending)
    assert len(rang(os_pings)) == 1


@pytest.mark.parametrize("why_not", ["they were copied", "only job logs", "somebody asked"])
def test_nothing_rings_when_nothing_is_lost_unseen(client, ending, os_pings, why_not):  # noqa: F811
    ending.says = others(*([] if why_not == "only job logs" else ["repo/calc.py"]))
    if why_not != "they were copied":
        ending.copy = no_copy
    if why_not == "somebody asked":
        assert ending.end().status_code == 200
    else:
        end_by_itself(client, ending)
    assert rang(os_pings) == []
