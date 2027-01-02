"""A second run does not write over the first one's result (Phases 281, 282, 289 and 332).

The names have defaults (`merged`, `lora-out`, `sdxl`), so the second run of a template
often wrote to the same place. These run the templates' own programs, with stand-ins
for torch and the other libraries of the container."""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from app.dispatcher import coerce_parameters, render_docker_command
from app.hf_lookup import parse_model_metadata
from app.templates import load_templates
from tests.test_distill_v2 import _eval, held

TEMPLATES = load_templates(Path(__file__).resolve().parents[2] / "templates")[0]


def run_python(template, var, data, *argv, libs, **env):
    script = TEMPLATES[template].env[var]
    for quote in ('"', "f\"", "'"):
        script = script.replace(f"{quote}/data", f"{quote}{data}")
    return subprocess.run([sys.executable, "-c", script, *map(str, argv)],
                          capture_output=True, text=True, timeout=60,
                          env={**os.environ, "PYTHONPATH": str(libs), **env})


def lib(tmp_path, **modules):
    root = tmp_path / "libs"
    root.mkdir(exist_ok=True)
    for name, text in modules.items():
        (root / f"{name}.py").write_text(text)
    return root


# -- lora-merge -----------------------------------------------------------------

TORCH = """
bfloat16 = float16 = None
class cuda:
    is_bf16_supported = staticmethod(lambda: False)
"""
TRANSFORMERS = """
import os
class Model:
    form = "language part"
    def save_pretrained(self, out, **_):
        for name in os.environ["SHARDS"].split():
            if name == "BREAK":
                raise SystemExit("the disk is full")
            open(os.path.join(out, name), "w").write(os.environ["WEIGHTS"])
    def merge_and_unload(self):
        return self
class AutoModelForCausalLM:
    from_pretrained = staticmethod(lambda *a, **k: Model())
class Whole(Model):
    form = "whole"
class AutoModelForImageTextToText:
    from_pretrained = staticmethod(lambda *a, **k: Whole())
class AutoProcessor:
    from_pretrained = staticmethod(lambda *a, **k: AutoProcessor())
    def save_pretrained(self, out):
        open(os.path.join(out, "processor_config.json"), "w").write("{}")
class AutoTokenizer:
    from_pretrained = staticmethod(lambda *a, **k: AutoTokenizer())
    chat_template = os.environ.get("CHAT")
    def apply_chat_template(self, messages, chat_template, tokenize,
                            add_generation_prompt=False, enable_thinking=None):
        if "BROKEN" in chat_template:
            raise ValueError("roles must alternate")
        if "set enable_thinking = false -%}" in chat_template:
            enable_thinking = False
        empty = writes = "<think></think>"
        if "three states" in chat_template:             # MiniCPM5 1B
            asks = {True: "<think>", False: empty, None: ""}[enable_thinking]
            writes = ""
        elif "thinks when asked" in chat_template:      # Qwen3.5 0.8B
            asks = "<think>" if enable_thinking else empty
        else:                                           # Qwen3
            asks = empty if enable_thinking is False else ""
        if "never the same" in chat_template:
            writes = "<answer>"
        return ("<user>" + messages[0]["content"] + "<model>" +
                (writes + messages[1]["content"] if len(messages) == 2 else asks))
    def save_pretrained(self, out):
        open(os.path.join(out, "tokenizer.json"), "w").write("{}")
        if self.chat_template:
            open(os.path.join(out, "chat_template.jinja"), "w").write(self.chat_template)
"""
# It takes an adapter whose layers are not in the model, and says so in a warning.
PEFT = """
import json, os, warnings
class PeftModel:
    def from_pretrained(model, adapter):
        names = json.loads(open(os.path.join(adapter, "adapter_model.safetensors"), "rb").read()[8:])
        if any(name.startswith(os.environ.get("NOT_THERE", "-")) for name in names):
            warnings.warn("Found missing adapter keys: ['model.layers.0'] while loading the checkpoint.")
        print("merged into the " + model.form)
        return model
"""


def adapter_of(*layers):
    """A .safetensors file, as far as the names in it go."""
    header = json.dumps({"__metadata__": {}, **{name: {} for name in layers}}).encode()
    return len(header).to_bytes(8, "little") + header


@pytest.fixture
def merge(tmp_path):
    data = tmp_path / "data"
    (data / "output" / "lora-out").mkdir(parents=True)
    (data / "output" / "lora-out" / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "some/base"}))
    (data / "output" / "lora-out" / "adapter_model.safetensors").write_bytes(
        adapter_of("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"))
    (data / "models").mkdir()
    libs = lib(tmp_path, torch=TORCH, transformers=TRANSFORMERS, peft=PEFT)

    def run(weights, shards, **env):
        return run_python("lora-merge", "MERGE_PY", data, "lora-out", "merged",
                          libs=libs, WEIGHTS=weights, SHARDS=shards, **env), data / "models"
    return run


def test_a_merge_does_not_mix_with_the_model_that_was_there(merge):
    merge("old", "model-1.safetensors model-2.safetensors")
    result, models = merge("new", "model.safetensors")
    assert result.returncode == 0, result.stderr
    assert sorted(p.name for p in (models / "merged").iterdir()) == [
        "model.safetensors", "tokenizer.json"]
    kept, = [p for p in models.iterdir() if p.name != "merged"]
    assert kept.name.startswith("merged-before-")
    assert (kept / "model-2.safetensors").read_text() == "old"
    assert str(kept) in result.stdout                   # and says where it is


@pytest.mark.parametrize("steps", [(), (30, 200)])
def test_a_training_that_did_not_end_is_not_merged(merge, tmp_path, steps):
    """The error came after the base model was downloaded and loaded, and spoke
    of a file that is missing on the Hub (Phase 339)."""
    lora = tmp_path / "data" / "output" / "lora-out"
    (lora / "adapter_model.safetensors").unlink()
    for step in steps:
        (lora / f"checkpoint-{step}").mkdir()
    result, models = merge("new", "model.safetensors")
    assert result.returncode != 0 and not list(models.iterdir())
    assert "that training did not end" in result.stderr
    assert ("adapter_dir=lora-out/checkpoint-200" in result.stderr) == bool(steps)


def test_an_adapter_that_does_not_fit_its_base_is_not_called_merged(merge):
    """peft warns and goes on. What was written was the base model, under the name of
    the new one, and the job had succeeded (Phase 588)."""
    merge("old", "model.safetensors")
    result, models = merge("the base", "model.safetensors", NOT_THERE="base_model")
    assert result.returncode != 0
    assert "does not fit some/base" in result.stderr and "missing adapter keys" in result.stderr
    assert [p.name for p in models.iterdir()] == ["merged"]
    assert (models / "merged" / "model.safetensors").read_text() == "old"


def test_an_adapter_is_merged_into_the_form_that_it_was_trained_in(merge, tmp_path):
    """Qwen3.5 reads pictures too. Trained with pictures, the layers of its adapter
    have the names of the whole model, and the language part has none of them."""
    result, models = merge("new", "model.safetensors")
    assert "merged into the language part" in result.stdout
    assert not (models / "merged" / "processor_config.json").exists()
    (tmp_path / "data" / "output" / "lora-out" / "adapter_model.safetensors").write_bytes(
        adapter_of("base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight"))
    result, models = merge("new", "model.safetensors")
    assert result.returncode == 0, result.stderr
    assert "merged into the whole" in result.stdout
    assert (models / "merged" / "processor_config.json").exists()


def asked(models):
    return (models / "merged" / "chat_template.jinja").read_text(encoding="utf-8")


SWITCH = "{% if enable_thinking is false %}"
NO_THOUGHT = {"thoughts": False}


@pytest.mark.parametrize("chat", [SWITCH, SWITCH + "thinks when asked", SWITCH + "three states"])
def test_a_student_that_never_saw_a_thought_is_not_asked_for_one(merge, tmp_path, chat):
    """It was trained on answers alone. llama-server and most others then asked it with
    thinking on, which it has never seen since (Phase 668)."""
    lora = tmp_path / "data" / "output" / "lora-out"
    (lora / "manifold-run.json").write_text(json.dumps(NO_THOUGHT))
    result, models = merge("new", "model.safetensors", CHAT=chat)
    assert result.returncode == 0, result.stderr
    first, second, rest = asked(models).split("\n", 2)
    assert first.startswith("{#- Manifold: trained on answers without a thought")
    assert second == "{%- set enable_thinking = false -%}" and rest == chat
    assert "asks for none" in result.stdout
    meta = parse_model_metadata("/data/models/merged", {
        "config": {"chat_template_jinja": asked(models)}}, {"model_type": "qwen3"})
    assert meta["template_never_thinks"] is True


@pytest.mark.parametrize("chat, note", [
    (SWITCH, {"thoughts": True}), (SWITCH, {"thoughts": None}), (SWITCH, {}), (SWITCH, None),
    ("no switch", NO_THOUGHT), (SWITCH + "never the same", NO_THOUGHT),
    (SWITCH + "BROKEN", NO_THOUGHT)])
def test_any_other_chat_template_stays_as_it_is(merge, tmp_path, chat, note):
    """One that learned to think, one of which we do not know it, one without a switch,
    and one that would not ask as it was trained with the switch fixed either."""
    if note is not None:
        (tmp_path / "data" / "output" / "lora-out" / "manifold-run.json").write_text(json.dumps(note))
    result, models = merge("new", "model.safetensors", CHAT=chat)
    assert result.returncode == 0, result.stderr
    assert asked(models) == chat
    assert ("roles must alternate" in result.stdout) == ("BROKEN" in chat)


def test_a_merge_that_breaks_off_leaves_the_model_that_was_there(merge):
    merge("old", "model.safetensors")
    result, models = merge("new", "model.safetensors BREAK")
    assert result.returncode != 0
    assert (models / "merged" / "model.safetensors").read_text() == "old"
    result, models = merge("newer", "model.safetensors")
    assert (models / "merged" / "model.safetensors").read_text() == "newer"
    assert not (models / "merged.part").exists()


# -- axolotl-finetune -----------------------------------------------------------


# What the image has, for the measuring of the rows: one word is one token.
WORDS_AS_TOKENS = '''
class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, name, trust_remote_code):
        if name == "private/base":
            raise OSError("you need access")
        return lambda text, add_special_tokens: {"input_ids": text.split()}
'''


@pytest.fixture
def train(tmp_path):
    data, bindir = tmp_path / "data", tmp_path / "bin"
    for folder in (data / "config", data / "output" / "lora-out" / "checkpoint-5", bindir):
        folder.mkdir(parents=True)
    (tmp_path / "libs").mkdir()
    (tmp_path / "libs" / "transformers.py").write_text(WORDS_AS_TOKENS)
    fake = bindir / "accelerate"
    fake.write_text('#!/bin/sh\necho "TRAIN $*"\n')
    fake.chmod(0o755)
    t = TEMPLATES["axolotl-finetune"]

    def run(config, finished=True, name="my config.yaml", code=0, **params):
        (data / "config" / name).write_text(config.replace("/data/", f"{data}/"))
        if finished:
            (data / "output" / "lora-out" / "adapter_model.safetensors").write_text("old")
        docker = bindir / "docker"
        docker.write_text('#!/bin/sh\nwhile [ "$1" != "%s" ]; do shift; done\nshift\n'
                          'exec "$@"\n' % t.image)
        docker.chmod(0o755)
        python = bindir / "python3"
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        python.chmod(0o755)
        command = render_docker_command(
            t, coerce_parameters(t, {"config_path": name, **params}),
            filesystem="fs", task_id="t1")
        result = subprocess.run(
            ["/bin/bash", "-c", command], capture_output=True, text=True, timeout=30,
            env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}",
                 "PYTHONPATH": str(tmp_path / "libs"),
                 "START_PY": t.env["START_PY"].replace('"/data/', f'"{data}/')})
        assert result.returncode == code, result.stderr
        assert ((f"TRAIN launch -m axolotl.cli.train {data}/config/{name} "
                 f"--output_dir {data}/output/lora-out") in result.stdout) == (code == 0)
        return result, sorted(p.name for p in (data / "output").iterdir())
    run.data = data
    return run


def checkpoint(train, step, complete=True):
    folder = train.data / "output" / "lora-out" / f"checkpoint-{step}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "adapter_model.safetensors").write_text("half way")
    if complete:
        (folder / "trainer_state.json").write_text('{"global_step": %d}' % step)


def test_a_training_leaves_the_adapter_of_an_earlier_one(train):
    result, there = train("base_model: x\noutput_dir: /data/output/lora-out\n"
                          "# resume_from_checkpoint: no\n")
    assert len(there) == 2 and there[1].startswith("lora-out-before-")
    assert "is now in" in result.stdout and there[1] in result.stdout


@pytest.mark.parametrize("line", ["resume_from_checkpoint: checkpoint-5",
                                  "auto_resume_from_checkpoints: true",
                                  "lora_model_dir: /data/output/lora-out/"])
def test_a_training_that_goes_on_finds_its_files(train, line):
    result, there = train(f"base_model: x\n{line}\n")
    assert there == ["lora-out"] and "manifold:" not in result.stdout


@pytest.mark.parametrize("line", ["auto_resume_from_checkpoints: false",
                                  "lora_model_dir: /data/output/lora-out-2"])
def test_a_config_that_goes_on_from_something_else(train, line):
    """The first was taken for one that goes on, the second too."""
    _, there = train(f"base_model: x\n{line}\n")
    assert len(there) == 2


# Whether a training that was broken off goes on by itself (Phase 332).

CONFIG = ("base_model: x  # small\ndatasets:\n  - path: /data/synthesized/kept.jsonl\n"
          "    type: chat_template\noutput_dir: /data/output/other\n")


@pytest.fixture
def broken_off(train):
    (train.data / "synthesized").mkdir()
    (train.data / "synthesized" / "kept.jsonl").write_text(rows_of(9))
    train(CONFIG, finished=False)
    for step in (9, 30, 200):
        checkpoint(train, step)
    checkpoint(train, 300, complete=False)
    return train


def test_a_training_that_was_broken_off_goes_on(broken_off):
    last = f"--resume_from_checkpoint {broken_off.data}/output/lora-out/checkpoint-200"
    # Twice, and a comment in the config is no other training.
    for config in (CONFIG, CONFIG.replace("# small", "# tiny")):
        result, there = broken_off(config, finished=False)
        assert there == ["lora-out"] and last in result.stdout
        assert "going on from" in result.stdout


@pytest.mark.parametrize("what", ["config", "data", "strict", "finished", "no note"])
def test_another_training_does_not_go_on_from_it(broken_off, what):
    config = CONFIG
    if what == "config":
        config += "learning_rate: 0.1\n"
    elif what == "strict":      # axolotl would not take the option
        config += "strict: true\n"
        broken_off(config, finished=False)
        for folder in (broken_off.data / "output").glob("lora-out-before-*"):
            shutil.rmtree(folder)
        checkpoint(broken_off, 30)
    elif what == "data":
        (broken_off.data / "synthesized" / "kept.jsonl").write_text(rows_of(9, 9))
    elif what == "no note":     # begun by an earlier version of Manifold
        (broken_off.data / "output" / "lora-out" / "manifold-run.json").unlink()
    result, there = broken_off(config, finished=what == "finished")
    assert "resume_from_checkpoint" not in result.stdout
    assert there[0] == "lora-out" and there[1].startswith("lora-out-before-")
    assert there[1] in result.stdout and len(there) == 2
    assert not list((broken_off.data / "output" / "lora-out").glob("checkpoint-*"))


@pytest.mark.parametrize("row, config, thoughts", [
    ("", "", False),
    ('{"messages": [{"role": "assistant", "content": "<think>hm</think>yes"}]}', "", True),
    ('{"messages": [{"role": "assistant", "content": "<think>hm<\\/think>yes"}]}', "", True),
    ('{"messages": [{"role": "assistant", "content": "y", "reasoning_content": "hm"}]}', "", True),
    ("", "  - path: someone/dataset\n    type: chat_template\n", None),      # nobody looked there
    ("", "pretraining_dataset: someone/texts\n", None)])
def test_a_training_notes_whether_its_rows_hold_thoughts(train, row, config, thoughts):
    """lora-merge reads it there (Phase 668)."""
    (train.data / "synthesized").mkdir()
    (train.data / "synthesized" / "kept.jsonl").write_text(rows_of(9, 9) + row)
    train(CONFIG.replace("output_dir:", config + "output_dir:"), finished=False)
    note = json.loads((train.data / "output" / "lora-out" / "manifold-run.json").read_text())
    assert note["thoughts"] is thoughts


def test_a_training_that_an_earlier_version_began_goes_on(broken_off):
    """Its note does not say whether there were thoughts."""
    note = broken_off.data / "output" / "lora-out" / "manifold-run.json"
    before = json.loads(note.read_text())
    del before["thoughts"]
    note.write_text(json.dumps(before))
    result, there = broken_off(CONFIG, finished=False)
    assert there == ["lora-out"] and "going on from" in result.stdout
    assert json.loads(note.read_text())["thoughts"] is False


def rows_of(*lengths):
    """A chat row for each length, in words; the two roles count as well."""
    return "".join(json.dumps({"messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "word " * (n - 3)}]}) + "\n" for n in lengths)


LONG = """base_model: x
sequence_len: 100
datasets:
  - path: /data/synthesized/kept.jsonl
    type: chat_template
"""


@pytest.fixture
def with_rows(train):
    def run(rows, config=LONG, **more):
        (train.data / "synthesized").mkdir(exist_ok=True)
        (train.data / "synthesized" / "kept.jsonl").write_text(rows)
        return train(config, **more)
    run.data = train.data
    return run


def test_a_training_without_most_of_its_rows_does_not_begin(with_rows):
    """Axolotl leaves out rows above sequence_len and says so in one line among
    thousands; the job ended well (Phase 338)."""
    result, there = with_rows(rows_of(50, 101, 1000), code=1)
    assert ("2 of the 3 rows that were measured are longer than sequence_len (100 tokens)"
            in result.stderr)
    assert "The longest has about 1000 tokens" in result.stderr
    assert "1536 holds every row" in result.stderr
    assert there == ["lora-out"]        # and the adapter that is there stays


@pytest.mark.parametrize("line", ["type: chat_template", "type: alpaca"])
def test_rows_that_the_config_does_not_read_are_said_before_the_training(with_rows, line):
    """Phase 631: {record, synthesis} rows of an older file have no chat."""
    result, there = with_rows(json.dumps({"record": {"i": 1}, "synthesis": "s"}) + "\n",
                              LONG.replace("type: chat_template", line), code=1)
    assert ("manifold: none of the 1 rows that were measured has what the config reads, "
            "so nothing was trained" in result.stderr)
    assert there == ["lora-out"]


def test_a_few_long_rows_are_named_and_the_training_begins(with_rows):
    result, _ = with_rows(rows_of(*[100] * 19, 101))
    assert "manifold: 1 of the 20 rows that were measured" in result.stdout
    result, _ = with_rows(rows_of(*[100] * 20), finished=False)
    assert "measured" not in result.stdout


@pytest.mark.parametrize("line", ["excess_length_strategy: drop", "base_model: private/base"])
def test_rows_that_are_not_measured_stop_nothing(with_rows, line):
    """Somebody decided it, or nobody can tell."""
    config = LONG.replace("base_model: x", line if "base_model" in line
                          else f"base_model: x\n{line}")
    result, _ = with_rows(rows_of(1000), config)
    assert ("not measured beforehand (OSError: you need access)" in result.stdout) == (
        "private" in line)


def test_a_config_without_a_length_gets_axolotls_own(with_rows):
    config = LONG.replace("sequence_len: 100\n", "")
    result, _ = with_rows(rows_of(513), config, code=1)
    assert "longer than sequence_len (512 tokens)" in result.stderr


def test_a_training_that_goes_on_is_not_measured_again(with_rows, train):
    with_rows(rows_of(*[100] * 19, 101), finished=False)
    checkpoint(train, 30)
    result, _ = train(LONG, finished=False)
    assert "going on from" in result.stdout and "measured" not in result.stdout


def test_a_training_that_never_wrote_a_checkpoint_leaves_no_copies(train):
    for _ in range(3):
        result, there = train("base_model: x\n", finished=False)
        assert there == ["lora-out"] and "manifold:" not in result.stdout


@pytest.mark.parametrize("folder", [".", "lora-out/"])
def test_the_outputs_of_all_jobs_are_not_one_training(train, folder):
    if folder == ".":
        with pytest.raises(AssertionError, match="must name a folder inside outputs"):
            train("base_model: x\n", output_dir=folder)
    else:
        assert len(train("base_model: x\n", output_dir=folder)[1]) == 2


def test_axolotl_does_not_find_the_prepared_data_of_an_earlier_job():
    """It knows them by the dataset's name, so a second training on the same
    machine learned from the rows that the file had before (Phase 332)."""
    assert not [v for v in TEMPLATES["axolotl-finetune"].volumes
                if v.container.startswith("/tmp") or v.host.startswith("/workspace")]


# -- lerobot-act and smolvla-finetune (Phase 282) --------------------------------


def test_the_two_robot_trainings_go_on_in_the_same_way():
    assert (TEMPLATES["lerobot-act"].env["TRAIN_PY"]
            == TEMPLATES["smolvla-finetune"].env["TRAIN_PY"])


KINDS = {"lerobot-act": "act", "smolvla-finetune": "smolvla"}


@pytest.fixture(params=KINDS)
def robot(request, tmp_path):
    """The whole command as the machine's shell reads it, with a `docker` and a
    `lerobot-train` that only say how they were called."""
    data, bindir = tmp_path / "data", tmp_path / "bin"
    (data / "output").mkdir(parents=True)
    bindir.mkdir()
    t = TEMPLATES[request.param]
    for name, text in {
            "docker": '#!/bin/sh\nwhile [ "$1" != "%s" ]; do shift; done\nshift\n'
                      'exec "$@"\n' % t.image,
            "lerobot-train": '#!/bin/sh\nfor a in "$@"; do echo "ARG $a"; done\n',
            "python3": f'#!/bin/sh\nexec "{sys.executable}" "$@"\n'}.items():
        (bindir / name).write_text(text)
        (bindir / name).chmod(0o755)
    out = data / "output" / "run 1"

    def run(**params):
        command = render_docker_command(
            t, coerce_parameters(t, {"dataset": "desk", "run_name": "run 1", **params}),
            filesystem="fs", task_id="t1")
        script = t.env["TRAIN_PY"].replace('"/data/', f'"{data}/')
        result = subprocess.run(
            ["/bin/bash", "-c", command], capture_output=True, text=True, timeout=30,
            env={**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}",
                 "TRAIN_PY": script})
        assert result.returncode == 0, result.stderr
        return result.stdout, [line[4:] for line in result.stdout.splitlines()
                               if line.startswith("ARG ")]

    def trained(step, steps, dataset="desk", kind=KINDS[request.param]):
        for folder, name, content in (
                ("pretrained_model", "train_config.json",
                 {"steps": steps, "dataset": {"repo_id": dataset},
                  "policy": {"type": kind}}),
                ("training_state", "training_step.json", {"step": step})):
            path = out / "checkpoints" / f"{step:06d}" / folder
            path.mkdir(parents=True)
            (path / name).write_text(json.dumps(content))
        (out / "checkpoints" / "last").symlink_to(f"{step:06d}")
    run.trained, run.out = trained, out
    return run


def test_a_robot_training_begins(robot):
    _, args = robot(steps=2000)
    assert args[0].startswith("--policy.") and "--steps=2000" in args
    assert "--dataset.repo_id=desk" in args and "--resume=true" not in args
    assert "--output_dir=/data/output/run 1" in args


def test_a_robot_training_that_was_broken_off_goes_on(robot):
    robot.trained(8000, 10000)
    said, args = robot(steps=10000, save_freq=500, batch_size=2)
    assert "going on after step 8000" in said
    # LeRobot takes no --policy.path beside --resume.
    assert args == ["--resume=true", f"--config_path={robot.out}/checkpoints/last/"
                    "pretrained_model/train_config.json",
                    "--steps=10000", "--batch_size=2", "--save_freq=500"]
    assert [p.name for p in robot.out.parent.iterdir()] == ["run 1"]


@pytest.mark.parametrize("earlier", [
    dict(step=2000, steps=2000),                        # the short trial, complete
    dict(step=2000, steps=4000, dataset="kitchen"),
    dict(step=2000, steps=4000, kind="diffusion"),
    None])                                              # ended before a checkpoint
def test_another_robot_training_is_kept(robot, earlier):
    if earlier:
        robot.trained(**earlier)
    else:
        robot.out.mkdir()
    said, args = robot(steps=10000)
    assert "--resume=true" not in args
    assert not robot.out.exists()                       # or LeRobot refuses to begin
    kept, = robot.out.parent.iterdir()
    assert kept.name.startswith("run 1-before-") and str(kept) in said


# -- sdxl-generate --------------------------------------------------------------

DIFFUSERS = """
class Image:
    def __init__(self, text): self.text = text
    def save(self, path): open(path, "w").write(self.text)
class StableDiffusionXLPipeline:
    @classmethod
    def from_pretrained(cls, *a, variant, **k):
        print("weights", variant)
        return cls()
    def to(self, _): return self
    def __call__(self, prompt, **_):
        return type("R", (), {"images": [Image(prompt)]})
"""


def test_new_pictures_leave_the_older_ones(tmp_path):
    out = tmp_path / "data" / "output"
    out.mkdir(parents=True)
    libs = lib(tmp_path, torch="float16 = None", diffusers=DIFFUSERS,
               huggingface_hub="try_to_load_from_cache = lambda *a: None")
    for prompt in ("a cat", "a dog"):
        result = run_python("sdxl-generate", "PYCODE", tmp_path / "data", prompt, 2, 30,
                            "sdxl", libs=libs)
        assert result.returncode == 0, result.stderr
    assert [(out / f"sdxl-{i}.png").read_text() for i in range(4)] == [
        "a cat", "a cat", "a dog", "a dog"]


@pytest.mark.parametrize("there,takes", [
    ("None", "fp16"), ("object()", "fp16"),      # never asked for; asked for, and not there
    ("'/root/.cache/huggingface/.../diffusion_pytorch_model.safetensors'", "None")])
def test_pictures_take_the_half_size_weights(tmp_path, there, takes):
    """7 GB and not 14, on every new disk (Phase 368). One that has the large
    ones does not fetch the others too."""
    (tmp_path / "data" / "output").mkdir(parents=True)
    libs = lib(tmp_path, torch="float16 = None", diffusers=DIFFUSERS,
               huggingface_hub=f"try_to_load_from_cache = lambda *a: {there}")
    result = run_python("sdxl-generate", "PYCODE", tmp_path / "data", "a cat", 1, 30,
                        "sdxl", libs=libs)
    assert result.returncode == 0 and f"weights {takes}\n" in result.stdout, result.stderr


# -- image-generate -------------------------------------------------------------

# What is on the GPU at one time is what this one is about.
Z_IMAGE = """
class Image:
    def __init__(self, text): self.text = text
    def save(self, path): open(path, "w").write(self.text)
class ZImagePipeline:
    on_gpu = 0
    def __init__(self, parts): self.parts = parts
    @classmethod
    def from_pretrained(cls, model, torch_dtype, **left_out):
        assert all(part is None for part in left_out.values())
        return cls({"text_encoder", "tokenizer", "transformer", "vae"} - set(left_out))
    def to(self, _):
        ZImagePipeline.on_gpu += 1
        assert ZImagePipeline.on_gpu == 1, "both halves are on the GPU"
        return self
    def __del__(self): ZImagePipeline.on_gpu -= 1
    def encode_prompt(self, prompt, do_classifier_free_guidance):
        assert self.parts == {"text_encoder", "tokenizer"}
        print("read")
        return [prompt], []
    def __call__(self, prompt_embeds, width, height, num_inference_steps, guidance_scale):
        assert self.parts == {"transformer", "vae"}
        text = f"{prompt_embeds[0]} {width}x{height} {num_inference_steps} {guidance_scale}"
        return type("R", (), {"images": [Image(text)]})
"""
TORCH_GPU = """
import contextlib
bfloat16 = None
no_grad = contextlib.nullcontext
class cuda:
    empty_cache = staticmethod(lambda: None)
"""


def test_a_picture_is_read_once_and_painted_beside_nothing_else(tmp_path):
    out = tmp_path / "data" / "output"
    out.mkdir(parents=True)
    libs = lib(tmp_path, torch=TORCH_GPU, diffusers=Z_IMAGE)
    for prompt, size in (("a cat", "1024x1024"), ("a dog", "1280x720")):
        result = run_python("image-generate", "PYCODE", tmp_path / "data", prompt, 2,
                            size, "picture", libs=libs)
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines().count("read") == 1
    assert [(out / f"picture-{i}.png").read_text() for i in range(4)] == [
        "a cat 1024x1024 9 0.0", "a cat 1024x1024 9 0.0",
        "a dog 1280x720 9 0.0", "a dog 1280x720 9 0.0"]


# -- llm-eval -------------------------------------------------------------------


def test_the_scorecard_of_an_earlier_student_stays(tmp_path):
    _eval(tmp_path, held(2), {}, pick=lambda a, b: "TIE")
    result, card, _, _ = _eval(tmp_path, held(4), {}, pick=lambda a, b: "TIE")
    assert result.returncode == 0, result.stderr
    assert card["n_items"] == 4
    before, = (tmp_path / "data" / "outputs").glob("scorecard-before-*.json")
    assert json.loads(before.read_text())["n_items"] == 2


# -- whisper-batch --------------------------------------------------------------

WHISPER = """
import collections, pathlib
Segment = collections.namedtuple("Segment", "start end text")
Info = collections.namedtuple("Info", "language duration language_probability")
class WhisperModel:
    def __init__(self, name, **_):
        self.model, self.is_multilingual = self, not name.endswith(".en")
    def transcribe(self, path, language, **_):
        text = pathlib.Path(path).read_text()
        spoken, _, sure = text.partition(" ")
        if language is None and sure and self.is_multilingual:
            return iter([Segment(0.0, 1.5, text)]), Info(spoken, 1.5, float(sure))
        if text == "broken":
            raise RuntimeError("not a recording")
        return iter([Segment(0.0, 1.5, text)]), Info(language or "en", 1.5, 1)
"""


@pytest.fixture
def whisper(tmp_path):
    data = tmp_path / "data"
    libs = lib(tmp_path, faster_whisper=WHISPER)

    def run(files, model="large-v3", language="en"):
        for name, text in files.items():
            path = data / "input" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        result = run_python("whisper-batch", "PYCODE", data, model, language, libs=libs)
        texts = {p.name: json.loads(p.read_text())["text"]
                 for p in sorted((data / "output").glob("*.json"))}
        return result, texts, data / "output"
    return run


def test_two_recordings_of_one_name_both_keep_their_transcript(whisper):
    result, texts, out = whisper({"monday/rec.wav": "one", "tuesday/rec.wav": "two",
                                  "tuesday/rec.mp4": "three"})
    assert result.returncode == 0, result.stderr
    assert sorted(texts.values()) == ["one", "three", "two"]
    assert sorted(p.name for p in out.glob("*.srt")) == ["rec-2.srt", "rec-3.srt", "rec.srt"]


def test_a_transcription_goes_on_where_it_stopped(whisper):
    whisper({"a.wav": "one"})
    result, texts, _ = whisper({"b.wav": "two"})
    assert "a.wav is already transcribed" in result.stdout
    assert "1 transcribed, 1 already there, 0 failed" in result.stdout
    assert texts == {"a.json": "one", "b.json": "two"}
    # All of them there is not a failure, and another model does them again.
    assert whisper({})[0].returncode == 0
    result, texts, _ = whisper({}, model="small")
    assert "2 transcribed, 0 already there" in result.stdout and len(texts) == 2


def test_a_recording_is_transcribed_in_its_own_language(whisper):
    """English was the default. Whisper then writes English for whatever is
    spoken, and the log said "detected en" (Phase 340)."""
    language, = [p for p in TEMPLATES["whisper-batch"].parameters if p.name == "language"]
    assert language.default == "auto"
    result, _, out = whisper({"a.wav": "de 0.98", "b.wav": "cy 0.31"}, language="auto")
    assert "language de detected, 98% sure" in result.stdout
    said = json.loads((out / "a.json").read_text())
    assert (said["language"], said["language_probability"]) == ("de", 0.98)
    guess, = [l for l in result.stdout.splitlines() if "is a guess" in l]
    assert guess.endswith(": b.wav (cy, 31%)")
    # One that was named, or that a model knows alone, is not called detected.
    for model, language, spoken in (("large-v3", "de", "de"), ("small.en", "auto", "en")):
        result, _, out = whisper({}, model=model, language=language)
        assert "2 transcribed, 0 already there" in result.stdout
        assert f"language {spoken})" in result.stdout and "guess" not in result.stdout
        assert "language_probability" not in json.loads((out / "b.json").read_text())


def test_a_transcript_from_before_is_not_written_over(whisper, tmp_path):
    out = tmp_path / "data" / "output"
    out.mkdir(parents=True)
    (out / "a.json").write_text('{"file": "a.wav", "text": "older"}')
    _, texts, _ = whisper({"a.wav": "one"})
    assert texts == {"a.json": "older", "a-2.json": "one"}


def test_what_a_mac_leaves_beside_a_recording_is_no_recording(whisper):
    result, texts, _ = whisper({"a.wav": "one", "._a.wav": "broken", "bad.wav": "broken"})
    assert result.returncode == 0
    assert "WARNING: without a transcript: bad.wav" in result.stdout
    assert "._a" not in result.stdout and texts == {"a.json": "one"}


# -- tao-train and nanogpt-pretrain (Phase 289) ---------------------------------


def in_container(template, values, data, **programs):
    """The container's own command, run here: `data` stands for /data and the
    programs are shell texts. Gives the result and what the programs were called
    with."""
    bindir, log = data.parent / "bin", data.parent / "calls"
    bindir.mkdir(exist_ok=True)
    log.write_text("")
    for name, text in programs.items():
        (bindir / name).write_text(f'#!/bin/bash\necho "{name} $*" >> "{log}"\n{text}\n')
        (bindir / name).chmod(0o755)
    t = TEMPLATES[template]
    command = render_docker_command(t, coerce_parameters(t, values),
                                    filesystem="fs", task_id="t")
    argv = shlex.split(command)
    argv = argv[argv.index(t.image) + 1:]
    argv[2] = argv[2].replace('"/data/', f'"{data}/').replace("cd /tmp/nanoGPT", "true")
    result = subprocess.run(argv, capture_output=True, text=True, timeout=30,
                            env={**os.environ, "PATH": f"{bindir}:/usr/bin:/bin"})
    return result, log.read_text().replace(str(data), "/data").splitlines()


@pytest.fixture
def tao(tmp_path):
    data = tmp_path / "data"
    for folder in ("specs", "output"):
        (data / folder).mkdir(parents=True)

    def run(end="finished", spec="train:\n  num_epochs: 12\n", spec_file="a.yaml", task="dino"):
        """end: how this training ends. TAO writes its state to status.json and
        keeps `<name>_latest.pth` beside it, which it goes on from."""
        (data / "specs" / "a.yaml").write_text(spec)
        said = {"finished": "Train finished successfully.", "killed": "Train loop running."}
        result, calls = in_container(
            "tao-train", {"task": task, "spec_file": spec_file}, data, dino=(
                f'cd "{data}/output/tao-results" && mkdir -p train && '
                f'echo "{end}" >> train/dino_latest.pth && '
                f"""echo '{{"message": "{said[end]}"}}' >> train/status.json"""))
        return result, calls, sorted(p.name for p in (data / "output").iterdir())
    return run


def test_tao_is_called_as_it_wants_to_be(tao):
    """`-r` was not one of its options, so no training ever began."""
    result, calls, _ = tao()
    assert result.returncode == 0, result.stderr
    assert calls == ["dino train -e /data/specs/a.yaml results_dir=/data/output/tao-results"]
    # A folder that the spec names would be inside the container, and gone with it.
    _, calls, _ = tao(spec="train:\n  results_dir: /results\n")
    assert calls[0].endswith(" train.results_dir=/data/output/tao-results/train")


def test_a_complete_tao_training_is_kept(tao):
    tao()
    result, _, there = tao()
    assert there[0] == "tao-results" and there[1].startswith("tao-results-before-")
    assert there[1] in result.stdout


def test_a_tao_training_that_was_broken_off_goes_on(tao):
    tao("killed")
    result, _, there = tao()
    assert there == ["tao-results"] and "goes on" in result.stdout
    # With another spec it is another training.
    result, _, there = tao("killed", spec="train:\n  num_epochs: 1\n")
    assert len(there) == 2 and "is now in" in result.stdout


@pytest.mark.parametrize("wrong, said", [
    ({"spec_file": "b.yaml"}, "there is no file"), ({"task": "detectnet_v2"}, "has no task"),
    ({"spec_file": "my spec.yaml"}, "blanks")])
def test_a_tao_job_that_cannot_begin_touches_nothing(tao, wrong, said):
    tao()
    result, calls, there = tao(**wrong)
    assert result.returncode == 2 and said in result.stdout
    assert (calls, there) == ([], ["tao-results"])


def test_a_second_gpt_leaves_the_first(tmp_path):
    """nanoGPT writes the model when it evaluates. A trial shorter than that wrote
    none, and the sample came from the model that an earlier run had left."""
    data = tmp_path / "data"
    (data / "output").mkdir(parents=True)
    here = data / "output" / "nanogpt-run"

    def run(iterations):
        nothing = dict.fromkeys(("apt-get", "git", "pip"), "")
        return in_container("nanogpt-pretrain", {"max_iters": iterations}, data, **nothing, python=(
            f'case "$1" in train.py) mkdir -p "{here}"; echo {iterations} > "{here}/ckpt.pt";; '
            f'sample.py) cat "{here}/ckpt.pt";; esac'))

    result, calls = run(2000)
    assert result.returncode == 0 and "--eval_interval=500 " in calls[-2]
    result, calls = run(200)
    assert "--max_iters=200 --eval_interval=200 " in calls[-2]
    assert result.stdout.splitlines()[-1] == "200"
    kept, = [p for p in (data / "output").iterdir() if p != here]
    assert (kept / "ckpt.pt").read_text() == "2000\n" and kept.name in result.stdout
