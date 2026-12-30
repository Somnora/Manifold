"""Most work is more than one file: a session sends a whole folder with its job
(Phase 503). With real git, and over a real SSH connection (tests/ssh_box.py)."""

import io
import json
import re
import shutil
import tarfile
from pathlib import Path

import pytest

from app import mcp_server
from app.harness.tools import job_folder, manifold_ops
from app.harness.workspace import LocalWorkspaceAdapter
from app.job_files import SHARED, folder_place, place
from tests.harness_support import git_test, make_tool_context, remote_test_adapter
from tests.ssh_box import VOLUME
from tests.test_harness_tools import FULL
from tests.test_job_files import api, ended, log  # noqa: F401 - fixture
from tests.test_session_job_files import JOB, ask, in_a_folder
from tests.test_uploads import backend, box  # noqa: F401 - fixtures

TEMPLATES = Path(__file__).resolve().parents[2] / "templates"


@pytest.fixture
async def session(api, tmp_path):                                    # noqa: F811
    ctx = await in_a_folder(api.app.state, tmp_path)
    here = ctx.folder
    (here / "src/model.py").write_text("LAYERS = 2\n")
    (here / "run.sh").write_text("python train.py\n")
    (here / "run.sh").chmod(0o755)
    (here / ".gitignore").write_text("data/\n*.ckpt\n__pycache__/\n")
    (here / ".env").write_text("HF_TOKEN=secret-of-the-user\n")
    (here / ".env.example").write_text("HF_TOKEN=\n")
    for ignored in ("data/rows.jsonl", "old.ckpt", "src/__pycache__/model.pyc"):
        (here / ignored).parent.mkdir(exist_ok=True)
        (here / ignored).write_text("not for git")
    git_test(here, "init", "-q")
    git_test(here, "add", "-A")
    return await looked_at_anew(ctx)


async def looked_at_anew(session):
    """A workspace looks for its repository once."""
    ctx, _ = await make_tool_context(LocalWorkspaceAdapter(session.folder),
                                     scratch_root=session.scratch_root,
                                     services=session.services)
    ctx.folder = session.folder
    return ctx


async def test_a_project_goes_with_its_job(box, api, session):        # noqa: F811
    asked = await ask(session, **{**JOB, "parameters": {"script": "project/train.py"}},
                      files={"scripts/": "."})
    assert asked.error is None, asked.error
    assert asked.preview["brings"] == [
        "this session's whole folder (5 files, 80 bytes; not sent: .env, data/, old.ckpt, "
        "src/__pycache__/) as scripts/project/"]
    said = await FULL.execute(asked, session)
    assert said.ok is True, said.text
    answer = json.loads(said.text)
    # The model knows what its job will not find.
    assert answer["not_sent"] == {".": ".env, data/, old.ckpt, src/__pycache__/"}
    task = await ended(api, answer["task"]["id"])
    assert task["status"] == "succeeded", task["error"]
    there = box.path(f"{VOLUME}/scripts/project")
    assert sorted(str(f.relative_to(there)) for f in there.rglob("*") if f.is_file()) == [
        ".env.example", ".gitignore", "run.sh", "src/model.py", "train.py"]
    assert (there / "src/model.py").read_text() == "LAYERS = 2\n"
    assert (there / "run.sh").stat().st_mode & 0o111
    assert not (there / "train.py").stat().st_mode & 0o111
    assert not (there / ".env").exists() and not (there / "data").exists()
    assert "scripts/project is on manifold-data" in log(api, task)


async def test_what_was_there_keeps_another_name(box, api, session):   # noqa: F811
    old = box.path(f"{VOLUME}/scripts/src")
    old.mkdir(parents=True)
    (old / "left.py").write_text("of an earlier job")
    asked = await ask(session, **JOB, files={"scripts/src": "src",
                                             "scripts/train.py": "train.py"})
    assert asked.preview["brings"][0] == (
        "src/ (1 file, 11 bytes; not sent: __pycache__/) as scripts/src/")
    task = await ended(api, json.loads(
        (await FULL.execute(asked, session)).text)["task"]["id"])
    assert task["status"] == "succeeded"
    assert [f.name for f in old.iterdir()] == ["model.py"]
    before = next(old.parent.glob("src-before-*"))
    assert (before / "left.py").read_text() == "of an earlier job"


async def test_without_git(session):
    """Nobody says what to leave out there, but the keys stay all the same."""
    shutil.rmtree(session.folder / ".git")
    asked = await ask(await looked_at_anew(session), **JOB, files={"scripts/": "."})
    assert "not sent: .env)" in asked.preview["brings"][0]


async def test_from_a_session_on_a_machine(session, tmp_path):
    """The same through its shell: what git ignores there, and which files."""
    adapter, _ = remote_test_adapter(session.folder, tmp_path)
    ctx, _ = await make_tool_context(adapter, scratch_root=tmp_path / "r",
                                     services=session.services)
    asked = await ask(ctx, **JOB, files={"scripts/": ".", "datasets/x": "src/"})
    assert asked.error is None, asked.error
    assert asked.preview["brings"] == [
        "this session's whole folder (5 files, 80 bytes; not sent: .env, data/, old.ckpt, "
        "src/__pycache__/) as scripts/project/",
        "src/ (1 file, 11 bytes; not sent: __pycache__/) as datasets/x/"]
    folder = await job_folder.look(ctx, "src", str(adapter.root) + "/src", 1000)
    packed = await job_folder.pack(ctx, folder, 1000)
    with tarfile.open(fileobj=io.BytesIO(packed)) as tar:
        assert tar.getnames() == ["model.py"]
        assert tar.extractfile("model.py").read() == b"LAYERS = 2\n"


async def test_a_link_stays_here(session):
    (session.folder.parent / "elsewhere.txt").write_text("not of this folder")
    (session.folder / "src/link.txt").symlink_to("../../elsewhere.txt")
    asked = await ask(session, **JOB, files={"scripts/": "src"})
    assert "(1 file, 11 bytes; not sent: link.txt, __pycache__/)" in asked.preview["brings"][0]


@pytest.mark.parametrize("files, why", [
    ({"scripts": "src"}, "all jobs share the folder scripts"),
    ({"datasets/": "."}, None),
    ({"./": "src"}, None),
    ({".": "src"}, "the root of the filesystem itself"),
    ({"scripts/": "data"}, "nothing of data would be sent: git ignores"),
    ({"scripts/src": "src", "scripts/src/train.py": "train.py"}, "inside one another"),
    ({"scripts/src/train.py": "train.py", "scripts/src": "src"}, "inside one another"),
    ({"scripts/": "../project"}, None),
    ({"scripts/": ".."}, "outside"),
    ({"scripts/": ".git"}, "never reads"),
])
async def test_places_and_folders_that_do_not_do(session, files, why):
    asked = await ask(session, **JOB, files=files)
    if why is None:
        assert asked.error is None, asked.error
    else:
        assert why in (asked.error or ""), asked.error


async def test_too_much_is_said_before_anything_is_read(session, monkeypatch):
    monkeypatch.setattr(job_folder, "FILES_MAX", 3)
    assert (await ask(session, **JOB, files={"scripts/": "src"})).error is None
    asked = await ask(session, **JOB, files={"scripts/": "."})
    assert "has more than 3 files" in asked.error


async def test_a_folder_that_is_too_large_names_its_largest_file(session, monkeypatch):
    (session.folder / "src/weights.bin").write_bytes(b"0" * 3000)
    monkeypatch.setattr(manifold_ops, "FILE_MAX_BYTES", 2000)
    asked = await ask(session, **JOB, files={"scripts/": "src"})
    assert "The largest is src/weights.bin with 2.9 KB" in asked.error


async def test_a_file_that_grew_while_the_person_was_thinking(session, monkeypatch):
    monkeypatch.setattr(manifold_ops, "FILE_MAX_BYTES", 2000)
    asked = await ask(session, **JOB, files={"scripts/": "src"})
    assert asked.error is None
    (session.folder / "src/model.py").write_bytes(b"0" * 3000)
    queued = len(session.services.queue.list())
    said = await FULL.execute(asked, session)
    assert said.ok is False and "sends at most" in said.text
    assert len(session.services.queue.list()) == queued


def test_the_same_files_hold_keys_as_for_an_agents_upload():
    for name in (".env", ".env.local", ".env.example", ".env.sample", ".env.template",
                 "env", ".envrc", "train.env"):
        assert job_folder.holds_keys(name) == mcp_server._stays_here(name), name


def test_the_folders_that_all_jobs_share():
    used = {match for file in TEMPLATES.glob("*.yaml") for match in
            re.findall(r"\{persistent\}/([a-z_-]+)", file.read_text(encoding="utf-8"))}
    assert used == SHARED
    assert folder_place("scripts/project/") == "scripts/project"
    for path in ("scripts", "datasets/", "./models", ".", "./"):
        with pytest.raises(ValueError):
            folder_place(path)
    assert place("scripts") == "scripts"            # a file may be called that
    with pytest.raises(ValueError):
        place(".")


async def test_the_page_cannot_replace_a_shared_folder_either(api):    # noqa: F811
    kept = (await api.post("/job-files?total=3", content=b"abc")).json()
    said = await api.post("/tasks", json={
        "template": "script-run", "parameters": {"script": "x.py"},
        "files": [{"id": kept["id"], "path": "datasets", "folder": True}]})
    assert said.status_code == 422
    assert "all jobs share the folder datasets" in said.json()["detail"]


# -- what is left out without anybody asking for it (Phase 506) -------------------------


async def test_a_repository_in_the_folder_is_named(session):
    """git lists it as one name, so none of its files went, and nobody said so."""
    (session.folder / "lib").mkdir()
    (session.folder / "lib/layers.py").write_text("x = 1\n")
    git_test(session.folder / "lib", "init", "-q")
    asked = await ask(session, **JOB, files={"scripts/": "."})
    assert "not sent: .env, data/, lib/, old.ckpt" in asked.preview["brings"][0]


async def test_without_git_what_is_skipped_is_named_too(session):
    shutil.rmtree(session.folder / ".git")
    (session.folder / ".venv/lib").mkdir(parents=True)
    (session.folder / ".venv/lib/x.py").write_text("x = 1\n")
    asked = await ask(await looked_at_anew(session), **JOB, files={"scripts/": "."})
    assert "not sent: .env, .venv/)" in asked.preview["brings"][0]


async def test_a_script_without_what_it_imports(box, api, session):    # noqa: F811
    here = session.folder
    (here / "train.py").write_text("import json\nimport losses\nfrom src.model import LAYERS\n")
    (here / "losses.py").write_text("import helpers\n")
    (here / "helpers.py").write_text("")
    asked = await ask(session, **JOB, files={"scripts/train.py": "train.py"})
    assert asked.preview["brings"] == [
        "train.py (55 bytes) as scripts/train.py; it imports losses.py, src/, not sent"]
    said = json.loads((await FULL.execute(asked, session)).text)
    assert said["not_sent"] == {"train.py": "losses.py, src/, which it imports"}

    # Each file that goes is asked for itself.
    asked = await ask(session, **JOB, files={
        "scripts/train.py": "train.py", "scripts/losses.py": str(here / "losses.py"),
        "scripts/src": "src"})
    assert [card.partition("; ")[2] for card in asked.preview["brings"]] == [
        "", "it imports helpers.py, not sent", "not sent: __pycache__/) as scripts/src/"]
    asked = await ask(session, **JOB, files={"scripts/": "."})
    assert "imports" not in asked.preview["brings"][0]


async def test_a_script_in_a_folder_of_its_own(session):
    """Python looks beside the script, not in the session's folder."""
    (session.folder / "src/run.py").write_text("import model\nimport train\n")
    asked = await ask(session, **JOB, files={"scripts/run.py": "src/run.py"})
    assert asked.preview["brings"] == [
        "src/run.py (26 bytes) as scripts/run.py; it imports src/model.py, not sent"]


@pytest.mark.parametrize("source, there, missing", [
    ("import datasets", "datasets/rows.jsonl", []),          # the library, not the folder
    ("import datasets", "datasets/__init__.py", ["datasets/"]),
    ("from pkg import part", "pkg/part.py", ["pkg/"]),
    ("from pkg.deep import x", "pkg/deep/__init__.py", ["pkg/"]),
    ("def f():\n    import later", "later.py", ["later.py"]),
    ("from . import near", "near.py", []),                    # a script cannot do that
    ("import train", "x.txt", []),                            # itself
    ("import broken (", "broken.py", []),
    ("\x00", "x.txt", []),
])
async def test_which_imports_count(session, source, there, missing):
    (session.folder / "train.py").write_text(source)
    (session.folder / there).parent.mkdir(parents=True, exist_ok=True)
    (session.folder / there).write_text("")
    assert await job_folder.imports_beside(
        session, str(session.adapter.root) + "/train.py") == missing
