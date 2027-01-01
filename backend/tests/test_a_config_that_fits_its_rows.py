"""A training whose config Axolotl refuses, or reads nothing from its rows, is stopped
before its machine is rented, or before its image is downloaded (Phase 656)."""

import json
import os

import pytest

from app import needs_files, training_config, volumes
from app.connections import MockSSHConnection
from app.distill import build_prompt, demo_answer
from app.model_catalog import STUDENT_PRESETS
from app.own_models import NoKeys
from app.templates import parse_template
from app.training_config import misfit, wrong
from tests.test_cancel import LocalNode, needs_a_shell
from tests.test_config_names import machine  # noqa: F401 - a fixture
from tests.test_no_machine_for_a_refused_model import keep
from tests.test_no_machine_without_the_files import (FS, OWN, TEMPLATES, TRAIN, looks,
                                                     stored)
from tests.test_template_values import REPO

TRAINING = TEMPLATES["axolotl-finetune"]
AT = "configs/a.yaml"
CHAT = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
SHARED = {"conversations": [{"from": "human", "value": "a"}, {"from": "gpt", "value": "b"}]}
ALPACA = {"instruction": "a", "input": "", "output": "b"}
MAPPING = "message_property_mappings: {role: from, content: value}"


def config(kind="chat_template", more="", path="/data/datasets/rows.jsonl", top=""):
    return (f"base_model: org/m\n{top}datasets:\n  - path: {path}\n"
            + (f"    type: {kind}\n" if kind else "")
            + "".join(f"    {line}\n" for line in more.splitlines()))


def lines(*rows) -> str:
    return "".join(json.dumps(row) + "\n" for row in rows)


async def said(text, rows, template=TRAINING):
    asked = []

    async def read(path):
        asked.append(path)
        return rows
    why = wrong(AT, text, template) or await misfit(AT, text, template, read)
    assert set(asked) <= {"datasets/rows.jsonl", "datasets/rows.json", "synthesized/rows.jsonl"}
    return why


@pytest.mark.parametrize("text, why", [
    ("base_model: org/m\ndatasets:\n\t- path: x\n", "configs/a.yaml is no YAML that can be read: "
     "line 3: found character '\\t' that cannot start any token."),
    ("base_model: org/m\nlora_r: 8: 9\n", "configs/a.yaml is no YAML that can be read: line 2: "
     "mapping values are not allowed here."),
    ("just a text", "configs/a.yaml holds no settings."),
    ("- a\n- b\n", "configs/a.yaml holds no settings."),
    ("datasets: [{path: x}]", "configs/a.yaml names no base_model"),
    ("base_model: org/m\n", "configs/a.yaml names no datasets"),
    (config("sharegpt"), "configs/a.yaml has type: sharegpt, which Axolotl no longer takes."),
    (config("sharegpt.load_role"), "Write type: chat_template, field_messages: conversations"),
])
async def test_a_config_that_axolotl_refuses(text, why):
    assert why in wrong(AT, text, TRAINING)
    assert wrong(AT, text, TEMPLATES["tao-train"]) is None      # its config is another's


@pytest.mark.parametrize("text", [
    None, "", "\n", config(), config(None),
    "base_model: org/m\npretraining_dataset: org/d\n", "base_model: org/m\ndatasets: org/d\n",
    "base_model: org/m\n# x" + "x" * needs_files.CONFIG_BYTES,      # only a part was read
    "a: &a [*a]\nbase_model: org/m\ndatasets: [*a]\n",
])
async def test_what_may_be_right_is_not_refused(text):
    assert await said(text, None) is None


@pytest.mark.parametrize("text, rows, why", [
    (config(), [ALPACA], "none of its 1 rows has messages, which type: chat_template reads. They "
     "have instruction, input, output. With type: alpaca it reads instruction, input and output."),
    (config(), [SHARED], "They have conversations. Add field_messages: conversations to that "
     f"dataset and {MAPPING}."),
    (config(), [{"conversations": CHAT["messages"]}],
     "They have conversations. Add field_messages: conversations to that dataset."),
    (config(), [{"prompt": "a", "completion": "b"}] * 60,
     "none of its first 50 rows has messages, which type: chat_template reads. They have "
     "prompt, completion."),
    (config("alpaca"), [CHAT], "has instruction or output, which type: alpaca reads. They have "
     "messages. With type: chat_template it reads messages."),
    (config("alpaca"), [{"instruction": "a", "response": "b"}], "none of its 1 rows has output"),
    (config("completion"), [CHAT], "has text, which type: completion reads"),
    (config("completion", "field: body"), [{"text": "a"}], "has body, which type: completion"),
    (config(more="field_messages: chat"), [CHAT], "has chat, which type: chat_template reads"),
    (config(more="field_messages: conversations"), [SHARED], "no turn of the chats in "
     "conversations has role or content, which the config reads. They have from, value. Add "
     f"{MAPPING} to that dataset."),
    (config(), [{"messages": [{"role": "user", "text": "a"}]}],
     "no turn of the chats in messages has content, which the config reads. They have role, text."),
    (config(), [], "configs/a.yaml does not fit datasets/rows.jsonl: that file is empty."),
    (config(), [{str(n): 1 for n in range(13)}], "They have 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 and 3 more."),
])
async def test_rows_that_the_config_reads_nothing_from(text, rows, why):
    assert why in await said(text, lines(*rows))


@pytest.mark.parametrize("text, rows", [
    (config(), lines(CHAT)), (config("alpaca"), lines(ALPACA)),
    (config("alpaca"), lines({"instruction": "", "output": ""})),       # axolotl takes them
    (config("completion"), lines({"text": "a"})),
    (config(), lines(ALPACA, CHAT)),                    # one has it: the training says more
    (config(more=f"field_messages: conversations\n{MAPPING}"), lines(SHARED)),
    (config(more="field_messages: conversations\nmessage_field_role: from\n"
                 "message_field_content: value"), lines(SHARED)),
    (config(), lines({"messages": json.dumps(CHAT["messages"])})),      # a chat as a text
    (config(more="input_transform: x"), lines(ALPACA)),
    (config("gpteacher"), lines(CHAT)), (config(None), lines(CHAT)),    # nobody here knows
    (config("{field_instruction: a}"), lines(CHAT)),
    (config(top="rl: dpo\n"), lines(ALPACA)),
    (config(path="/data/datasets/rows.json"), json.dumps([ALPACA], indent=1)),
    (config(path="/data/datasets/rows.parquet"), "PAR1"),
    (config(path="/data/datasets/*.jsonl"), lines(ALPACA)),
    (config(path="org/dataset"), lines(ALPACA)), (config(path="/data/output/x.jsonl"), ""),
    (config(), "not json\n"), (config(), "1\n"), (config(), None),
    (config(), '{"prompt": "' + "x" * needs_files.CONFIG_BYTES),        # a part of one row
])
async def test_rows_that_it_may_read(text, rows):
    assert await said(text, rows) is None


async def test_a_row_that_was_cut_off_does_not_count():
    long = lines(ALPACA) + lines({"messages": "x" * needs_files.CONFIG_BYTES})
    assert "none of its first 50 rows" not in (await said(config(), long[:150]) or "")
    assert "has messages" in await said(config(), long[:needs_files.CONFIG_BYTES])


async def test_what_a_model_drafts_here_passes():
    """The draft of the demo's made-up model, with rows as llm-synthesize writes them."""
    text = demo_answer(build_prompt(spec="x", dataset="rows.jsonl",
                                    students=STUDENT_PRESETS))
    assert "type: chat_template" in text
    assert await said(text, lines({"record": "a", "synthesis": "b", **CHAT})) is None


async def test_a_copy_of_the_job_counts_and_another_job_does_not():
    text = (REPO / "templates/axolotl-finetune.yaml").read_text(encoding="utf-8")
    copy = parse_template(text.replace("name: axolotl-finetune", "name: my-training", 1))
    assert training_config.trains(copy)
    assert [n for n, t in TEMPLATES.items() if training_config.trains(t)] == [
        "axolotl-finetune", "deepspeed-cluster"]


# -- on the machine, before the image is downloaded ----------------------------------------


@pytest.mark.parametrize("rows, why", [
    (lines(ALPACA), "The job did not run: configs/a.yaml does not fit synthesized/kept-a.jsonl: "
                    "none of its 1 rows has messages"),
    ("\n", "does not fit synthesized/kept-a.jsonl: that file is empty."),
    (lines(CHAT), None), ("", None),
])
async def test_the_dispatcher_looks_before_it_sends_the_job(machine, rows, why):  # noqa: F811
    conn = machine.dispatcher.orchestrator.connections["i-1"]
    before = conn.run

    async def run(command, **more):
        return (0, rows, "") if "head -n" in command else await before(command, **more)
    conn.run = run
    error = await machine.train()
    assert (why in error and not machine.sent) if why else len(machine.sent) == 1


async def test_a_broken_config_is_not_sent(machine):  # noqa: F811
    machine.config = "base_model: org/m\nlora_r: 8: 9\n"
    assert (await machine.train()).startswith(
        "The job did not run: configs/a.yaml is no YAML that can be read: line 2")
    assert not machine.sent


@needs_a_shell
@pytest.mark.parametrize("data, code, out", [
    (b"", 0, "\n"), (b"1\n2\n3\n", 0, "1\n2\n"), ("\u00e9\n".encode(), 0, "\u00e9\n"),
    (None, 1, "")])
async def test_the_rows_as_a_shell_prints_them(tmp_path, monkeypatch, data, code, out):
    monkeypatch.setattr(volumes, "MOUNT_ROOT", str(tmp_path))
    (tmp_path / "fs").mkdir()
    if data is not None:
        (tmp_path / "fs" / "it's.jsonl").write_bytes(data)
    found = await LocalNode(dict(os.environ)).run(
        needs_files.rows_command("it's.jsonl", "fs", 2))
    assert (found[0], found[1]) == (code, out)


async def test_the_made_up_machine_knows_what_was_put_there():
    """Its usual answer, "mock output of: ...", is YAML with one setting. A training in
    the demo was refused for the model that it does not name."""
    conn = MockSSHConnection()
    root = volumes.mount_path("fs")
    conn.sftp_files |= {f"{root}/it's a.yaml": b"a: 1\n", f"{root}/rows.jsonl": b"1\n2\n3\n",
                        f"{root}/none.jsonl": b""}

    async def answer(command):
        done = await conn.run(command)
        return done.exit_status, done.stdout
    assert await answer(needs_files.read_command("it's a.yaml", "fs")) == (0, "a: 1\n")
    assert await answer(needs_files.read_command("b.yaml", "fs")) == (1, "")
    assert await answer(needs_files.rows_command("rows.jsonl", "fs", 2)) == (0, "1\n2\n")
    assert await answer(needs_files.rows_command("none.jsonl", "fs", 2)) == (0, "\n")
    assert await answer(needs_files.rows_command("x.jsonl", "fs", 2)) == (1, "")
    assert (await answer("head -c 5"))[1] == "mock output of: head -c 5"


# -- before a machine is rented -------------------------------------------------------------


async def test_both_files_come_with_the_job(tmp_path, orchestrator):
    """Then nobody has to be asked about the filesystem."""
    kept, first = await keep(tmp_path, config().encode())
    _, rows = await keep(tmp_path, lines(ALPACA).encode())
    brings = [{"path": "configs/support.yaml", **first}, {"path": "datasets/rows.jsonl", **rows}]
    files = looks(orchestrator, NoKeys(), kept=kept.find)
    assert (await files.not_there(TRAINING, TRAIN, FS, brings)).startswith(
        "configs/support.yaml does not fit datasets/rows.jsonl: none of its 1 rows has messages")
    assert await files.not_there(TRAINING, TRAIN, FS, brings[:1]) is None


async def test_both_are_in_the_storage(orchestrator):
    storage = stored(config().encode())
    storage.put("datasets/rows.jsonl", lines(ALPACA).encode())
    assert "has messages, which" in await looks(orchestrator, storage).not_there(
        TRAINING, TRAIN, FS, [])
    storage.put("datasets/rows.jsonl", b"")
    assert "that file is empty" in await looks(orchestrator, storage).not_there(
        TRAINING, TRAIN, FS, [])
    storage.put("datasets/rows.jsonl", lines(CHAT).encode())
    assert await looks(orchestrator, storage).not_there(TRAINING, TRAIN, FS, []) is None


def test_the_form_says_it(client, mock_storage):
    mock_storage.put("configs/support.yaml", b"base_model: org/m\nlora_r: 8: 9\n")
    answer = client.post("/tasks", json={"template": "axolotl-finetune", "parameters": TRAIN,
                                         **OWN})
    assert answer.status_code == 422
    assert answer.json()["detail"] == (
        "Nothing was queued: configs/support.yaml is no YAML that can be read: line 2: mapping "
        "values are not allowed here.")
