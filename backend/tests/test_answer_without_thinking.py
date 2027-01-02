"""A model on this computer that is told to answer without thinking first (Phase 669).

`llama-server` turns the switch in a chat template on by itself, so a small model on
a laptop thought for minutes before each answer, and nobody could stop it. Both
programs pass over the wish when a model has no such switch, so Manifold looks."""

import asyncio
import json

import pytest

from app import localmodels
from app.db import Database
from app.hf_lookup import parse_model_metadata
from app.local_runners import LocalRunnerError, LocalRunnerManager, why_it_failed
from tests.test_embeddings_on_this_computer import gguf

SWITCH = "{%- if enable_thinking is not defined or enable_thinking %}<think>{%- endif %}"
WORDS = ("tokenizer.ggml.model", "gpt2")


class Ends:
    """A program that runs until it is ended."""

    def __init__(self):
        self.pid, self.stdout, self.returncode, self.over = None, None, None, asyncio.Event()

    def terminate(self):
        self.returncode = 0
        self.over.set()

    kill = terminate

    async def wait(self):
        await self.over.wait()
        return 0


def manager(tmp_path, *, look_up=None, db=None) -> LocalRunnerManager:
    async def spawn(argv):
        runners.sent = argv
        return Ends()

    runners = LocalRunnerManager(library_dir_fn=lambda: tmp_path, apple_silicon=True,
                                 which=lambda name: f"/bin/{name}", spawn_fn=spawn,
                                 look_up=look_up, db=db)
    runners.sent = None
    return runners


def says(template) -> dict:
    """What HuggingFace says of a repo of GGUF files with this chat template."""
    return parse_model_metadata("org/m", {"gguf": {"chat_template": template}}, None)


def test_the_template_is_read_from_behind_the_words_of_the_tokenizer(tmp_path):
    (tmp_path / "m.gguf").write_bytes(
        gguf(("general.architecture", "llama"), WORDS, ("tokenizer.chat_template", SWITCH)))
    assert localmodels.chat_template(tmp_path / "m.gguf") == SWITCH
    assert localmodels.gguf_facts(tmp_path / "m.gguf") == {"general.architecture": "llama"}
    (tmp_path / "plain.gguf").write_bytes(gguf(WORDS))
    for name in ("plain.gguf", "not-there.gguf"):
        assert localmodels.chat_template(tmp_path / name) is None


@pytest.mark.parametrize("api, switch", [
    ({"gguf": {"chat_template": SWITCH}}, True),
    ({"config": {"chat_template_jinja": SWITCH}}, True),
    ({"config": {"chat_template_jinja": "{{ messages }}"}}, False),
    ({}, None)])
def test_what_huggingface_says_of_the_switch(api, switch):
    assert parse_model_metadata("org/m", api, None)["thinking_switch"] is switch


async def test_each_program_is_told_in_its_own_way(tmp_path):
    (tmp_path / "m.gguf").write_bytes(gguf(WORDS, ("tokenizer.chat_template", SWITCH)))
    runners = manager(tmp_path)
    try:
        said = await runners.start_runner(engine="llamacpp", model="m.gguf", no_thinking=True)
        assert said["no_thinking"] is True
        assert runners.sent[runners.sent.index("--reasoning") + 1] == "off"
        await runners.start_runner(engine="mlx", model="org/m", no_thinking=True)
        sent = runners.sent[runners.sent.index("--chat-template-args") + 1]
        assert json.loads(sent) == {"enable_thinking": False}
        for engine, model in (("llamacpp", "m.gguf"), ("mlx", "org/m")):
            said = await runners.start_runner(engine=engine, model=model)
            assert said["no_thinking"] is False
            assert not {"--reasoning", "--chat-template-args"} & set(runners.sent)
    finally:
        await runners.stop_all()


async def test_a_model_without_a_switch_is_not_started_as_if_it_had_one(tmp_path):
    (tmp_path / "m.gguf").write_bytes(
        gguf(WORDS, ("tokenizer.chat_template", "{{ messages }}<think>")))

    async def look_up(_model):
        return says("{{ messages }}<think>")

    runners = manager(tmp_path, look_up=look_up)
    try:
        for engine, model in (("llamacpp", "m.gguf"), ("llamacpp", "org/m:Q4_K_M")):
            with pytest.raises(LocalRunnerError) as refused:
                await runners.start_runner(engine=engine, model=model, no_thinking=True)
            assert refused.value.status == 422
            assert "has no switch for that" in refused.value.message
        assert runners.sent is None and runners.list_runners() == []
        await runners.start_runner(engine="llamacpp", model="m.gguf")
        assert runners.sent
    finally:
        await runners.stop_all()


async def test_one_that_cannot_be_looked_at_is_started(tmp_path):
    (tmp_path / "m.gguf").write_bytes(b"x")

    async def look_up(_model):
        return says(None)

    runners = manager(tmp_path, look_up=look_up)
    try:
        for model in ("m.gguf", "org/m"):
            await runners.start_runner(engine="llamacpp", model=model, no_thinking=True)
            assert "--reasoning" in runners.sent
    finally:
        await runners.stop_all()


async def test_the_choice_is_still_there_after_a_restart(tmp_path):
    db = Database(str(tmp_path / "m.db"))
    try:
        for name in ("a.gguf", "b.gguf"):
            (tmp_path / name).write_bytes(b"x")
        first = manager(tmp_path, db=db)
        await first.start_runner(engine="llamacpp", model="a.gguf", no_thinking=True)
        await first.start_runner(engine="llamacpp", model="b.gguf")
        await first.stop_all()
        later = manager(tmp_path, db=db)
        later.recall()
        assert {r["model"]: r["no_thinking"] for r in later.list_runners()} == {
            "a.gguf": True, "b.gguf": False}
    finally:
        db.close()


@pytest.mark.parametrize("line", [
    "error: invalid argument: --reasoning",
    "mlx_lm.server: error: unrecognized arguments: --chat-template-args {...}"])
def test_an_older_program_that_does_not_know_the_option(line):
    assert why_it_failed(["usage: ...", line]).startswith("This version of the program cannot")
