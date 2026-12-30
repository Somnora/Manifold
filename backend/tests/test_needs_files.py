"""A job whose input is not on the filesystem says so before its image is
downloaded (Phase 313)."""

import os

import pytest

from app import needs_files, volumes
from app.dispatcher import coerce_parameters
from app.run_capsules import template_spec_yaml
from app.templates import TemplateError, load_templates, parse_template
from tests import test_premerge_dispatcher as whole
from tests.test_cancel import LocalNode, needs_a_shell, rig  # noqa: F401 - a fixture
from tests.test_template_values import COMMAND, HEAD, PARAMETER, REPO

BUNDLED = load_templates(REPO / "templates")[0]
TEXT = HEAD + COMMAND + PARAMETER % "default: a"


def wanted(name: str, **values) -> list[str]:
    template = BUNDLED[name]
    return needs_files.wanted(template, coerce_parameters(template, values))


def test_what_the_bundled_templates_need():
    assert wanted("axolotl-finetune", config_path="a.yaml", output_dir="x") == [
        "configs/a.yaml"]
    assert wanted("llm-judge", input_name="d", criteria="c") == ["synthesized/d"]
    assert wanted("llm-judge", input_name="d", criteria="c", env_file="my.env") == [
        "synthesized/d", "my.env"]
    assert wanted("whisper-batch") == ["inbox"]
    # Not looked for: it leads somewhere else, and its program answers that.
    assert wanted("script-run", script="../x.py") == []


def test_a_path_in_a_folder_that_a_job_may_only_read():
    """Nobody has to name it: a server is given its model like that."""
    assert wanted("vllm-serve", model_id="org/m") == []
    assert wanted("vllm-serve", model_id="/data/models/my model/") == ["models/my model"]
    assert wanted("vllm-serve", model_id="org/m",
                  lora_modules="a=/data/outputs/a b=/data/outputs/b,c=org/c") == [
        "outputs/a", "outputs/b"]
    assert wanted("llamacpp-serve", model="/data/models/x.gguf") == ["models/x.gguf"]
    assert wanted("sglang-serve", model_id="/data/models/../x") == []


@pytest.mark.parametrize("name", [n for n, t in BUNDLED.items() if t.needs_files])
def test_what_is_needed_is_what_the_program_opens(name):
    """The place is written twice, here and as the container sees it."""
    template = BUNDLED[name]
    mounts = {v.host.removeprefix("{persistent}").strip("/"): v.container
              for v in template.volumes if v.host.startswith("{persistent}")}
    text = template.command + "".join(template.env.values())
    for path in template.needs_files:
        path = path.removeprefix("{persistent}/").rstrip("/")
        if path in mounts:                      # whisper-batch mounts it itself
            continue
        folder = path.rpartition("/")[0]
        mount = max((m for m in mounts if m == "" or f"{folder}/".startswith(f"{m}/")), key=len)
        inside = f"{mounts[mount]}/{folder.removeprefix(mount).strip('/')}".rstrip("/")
        assert f"{inside}/" in text, (path, inside)


def test_a_template_says_it_and_a_capsule_keeps_it():
    template = parse_template(TEXT + 'needs_files: ["{persistent}/in/{{p}}"]\n')
    assert template.needs_files == ("{persistent}/in/{{p}}",)
    assert parse_template(template_spec_yaml(template)).needs_files == template.needs_files


@pytest.mark.parametrize("entry, why", [
    ('"{persistent}/in"', "must be a list of paths"),
    ("[1]", "must be a list of paths"),
    ("[/data/in]", "must begin with {persistent}/"),
    ('["{persistent}/../in"]', "must begin with {persistent}/"),
    ('["{persistent}/{{q}}"]', "undeclared parameter(s): q"),
])
def test_what_cannot_be_looked_for_is_not_saved(entry, why):
    with pytest.raises(TemplateError) as refused:
        parse_template(TEXT + f"needs_files: {entry}\n")
    assert why in str(refused.value)


@pytest.fixture
def disk(tmp_path, monkeypatch):
    """A filesystem named fs, on a machine whose shell is the one here."""
    (tmp_path / "bin").mkdir()
    mounted = tmp_path / "bin" / "mountpoint"
    mounted.write_text('#!/bin/sh\n[ -d "$2" ]\n', encoding="utf-8")
    mounted.chmod(0o755)
    monkeypatch.setattr(volumes, "MOUNT_ROOT", str(tmp_path / "nfs"))
    monkeypatch.setattr(needs_files, "LOOK_AGAIN", (0,))
    (tmp_path / "nfs" / "fs" / "in").mkdir(parents=True)
    node = LocalNode({**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"})
    yield tmp_path / "nfs" / "fs", node
    node.cleanup()


@needs_a_shell
@pytest.mark.parametrize("path, said", [
    ("in/it's here.csv", None),
    ("in/distill", None),                       # distill.jsonl is there
    ("in", None),
    ("in/link", None),                          # where it leads is not asked
    ("in/dist", "in/dist is not on fs. What is in in: "),
    ("in/$(id).csv", "in/$(id).csv is not on fs"),
    ("empty/a", "empty/a is not on fs. There is nothing in empty."),
    ("nowhere/a", "nowhere/a is not on fs. There is nothing in nowhere."),
    ("nowhere", "nowhere is not on fs. What is at the top of it: empty/, in/"),
])
async def test_the_machine_is_asked(rig, disk, path, said):              # noqa: F811
    root, node = disk
    (root / "empty").mkdir()
    for name in ("it's here.csv", "distill.jsonl"):
        (root / "in" / name).write_text("x", encoding="utf-8")
    (root / "in" / "link").symlink_to("/not/there")
    answer = await rig[0]._missing_file(node, "t", ["in", path], "fs")
    assert answer is None if said is None else answer.startswith("The job did not run: " + said)


@needs_a_shell
async def test_a_long_folder_is_cut(rig, disk):                         # noqa: F811
    root, node = disk
    for number in range(30):
        (root / "in" / f"f{number:02}").touch()
    answer = await rig[0]._missing_file(node, "t", ["in/x"], "fs")
    assert answer.endswith("f18, f19, ...")


async def test_a_machine_without_a_filesystem(rig):                     # noqa: F811
    said = await rig[0]._missing_file(None, "t", ["models/x"], None)
    assert said == ("The job did not run: it needs models/x from a filesystem, and "
                    "this machine was launched without one.")


@needs_a_shell
async def test_nobody_says_it_who_cannot_know(rig, disk):               # noqa: F811
    root, node = disk
    ask = rig[0]._missing_file
    assert await ask(node, "t", ["in/x"], "not-mounted") is None
    assert await ask(node, "t", [], "fs") is None

    async def gone(command):
        raise ConnectionError("the link is gone")
    node.run = gone
    assert await ask(node, "t", ["in/x"], "fs") is None


@needs_a_shell
@pytest.mark.skipif(os.geteuid() == 0, reason="root may look everywhere")
async def test_a_folder_that_one_may_not_look_into(rig, disk):          # noqa: F811
    root, node = disk
    (root / "in").chmod(0)
    try:
        assert await rig[0]._missing_file(node, "t", ["in/x"], "fs") is None
    finally:
        (root / "in").chmod(0o755)


@needs_a_shell
async def test_a_file_that_arrives_late_is_found(rig, disk):            # noqa: F811
    root, node = disk
    dispatcher, _, queue = rig
    job = queue.enqueue(template="script-run", parameters={})
    queue.mark_running(job, "i-local")
    asked = node.run

    async def run(command):
        answer = await asked(command)
        (root / "in" / "x").touch()
        return answer
    node.run = run
    assert await dispatcher._missing_file(node, job, ["in/x"], "fs") is None
    assert len(node.commands) == 2


@needs_a_shell
async def test_nobody_waits_for_the_file_of_a_cancelled_job(rig, disk):  # noqa: F811
    dispatcher, _, queue = rig
    job = queue.enqueue(template="script-run", parameters={})
    queue.mark_running(job, "i-local")
    dispatcher._cancel_requested.add(job)
    await dispatcher._missing_file(disk[1], job, ["in/x"], "fs")
    assert len(disk[1].commands) == 1


@pytest.mark.parametrize("there", [False, True])
async def test_a_job_without_its_file_is_not_sent(tmp_path, db, monkeypatch, there):
    monkeypatch.setattr(needs_files, "LOOK_AGAIN", ())
    machine = whole.Rig(tmp_path, db, BUNDLED)
    sent = []

    async def stream(conn, command, task_id):
        sent.append(command)
        return 0, "", ""
    monkeypatch.setattr(machine.dispatcher, "_stream_run", stream)
    machine.launch("i-1", filesystem="fs")
    look = (0, "", "") if there else (66, "/lambda/nfs/fs/scripts/a.py\nb.py\n", "")
    conn = machine.connect("i-1", [look])
    machine.dispatcher._gpu_ready.add("i-1")
    job = machine.queue.enqueue(template="script-run", parameters={"script": "a.py"})
    await machine.dispatcher._run_task(machine.queue.get(job), "i-1", conn)
    task = machine.queue.get(job)
    assert (len(sent), task["status"]) == ((1, "succeeded") if there else (0, "failed"))
    if not there:
        assert task["error"] == ("The job did not run: scripts/a.py is not on fs. "
                                 "What is in scripts: b.py")
