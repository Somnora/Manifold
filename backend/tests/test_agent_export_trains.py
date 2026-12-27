"""What an export of agent runs gives has to be what the training jobs take
(Phase 286). Its config named a dataset type that Axolotl refuses, a folder that
the job does not see and job parameters that do not exist, so every one of its
four stages stopped, the first on a machine that was already paid for."""

import json
from pathlib import Path

import pytest
import yaml

from app.agent_capsules import compute_agent_capsule_sha256
from app.dispatcher import coerce_parameters
from app.harness.distill_export import build_dataset_rows, build_distillation_recipe
from app.templates import load_templates

BUNDLED = Path(__file__).resolve().parents[2] / "templates"
SECRET = "sk-ant-" + "a1" * 12


def turn(role, content="", **more):
    return {"role": role, "content": content, **more}


def wrote(arguments, id="1", **more):
    return turn("assistant", tool_calls=[
        {"id": id, "name": "write_file", "arguments": arguments}], **more)


def capsule(*trajectory, passed=True, id="ac_1"):
    record = {"id": id, "session_id": "s", "created_at": "", "goal_prompt": "Fix it.",
              "model_ref": "m", "eval_id": "e", "verification_passed": passed,
              "verification_command": "pytest",
              "trajectory": [turn("user", "Fix it."), *trajectory]}
    return {**record, "capsule_sha256": compute_agent_capsule_sha256(record)}


def answered(id="1"):
    return turn("tool", "written", tool_call_id=id, tool_name="write_file")


@pytest.mark.parametrize("fmt", ["openai_messages", "dpo_pairs"])
def test_every_stage_of_the_recipe_is_one_the_job_accepts(fmt):
    templates = load_templates(BUNDLED)[0]
    stages = build_distillation_recipe(dataset_name="My runs.jsonl".replace(" ", "_"),
                                       fmt=fmt)["stages"]
    taken = [coerce_parameters(templates[s["template"]], s["parameters"]) for s in stages]
    train, merge, quantize, serve = taken
    config = yaml.safe_load(stages[0]["axolotl_config_yaml"])

    # The training job sees the dataset, and finds its config.
    seen = {v.container: v.host for v in templates["axolotl-finetune"].volumes}
    folder, _, name = config["datasets"][0]["path"].rpartition("/")
    assert (seen[folder], name) == ("{persistent}/datasets", "My_runs.jsonl")
    assert stages[0]["suggested_config_path"] == f"configs/{train['config_path']}"
    # Each stage reads what the one before it wrote.
    assert config["output_dir"] == f"/data/output/{train['output_dir']}"
    assert merge["adapter_dir"] == train["output_dir"]
    assert quantize["model_dir"] == merge["output_name"]
    assert stages[3]["lora_load_payload"]["lora_path"] == f"/data/outputs/{train['output_dir']}"
    assert serve["enable_lora"] is True and serve["max_lora_rank"] >= config["lora_r"]
    # 5e-5 without a point is a text in YAML.
    assert isinstance(config["learning_rate"], float)
    assert config["datasets"][0]["type"] == {
        "openai_messages": "chat_template",
        "dpo_pairs": "chat_template.argilla_chat"}[fmt]


def test_a_format_that_the_trainer_cannot_read_has_no_config():
    recipe = build_distillation_recipe(dataset_name="d.jsonl", fmt="sharegpt_tools")
    assert recipe["stages"] == [] and "openai_messages" in recipe["note"]


@pytest.mark.parametrize("fmt", ["openai_messages", "sharegpt_tools"])
def test_a_hidden_secret_leaves_the_call_readable(fmt):
    """The pattern took the backslash before the quote with the secret."""
    text = f'key = "API_KEY=abcdef123"\nother = "{SECRET}"\nprint(key)\n'
    for arguments in ({"content": text}, json.dumps({"content": text})):
        rows, redactions, _ = build_dataset_rows(
            [capsule(wrote(arguments), answered(), turn("assistant", "Done."))], fmt=fmt)
        if fmt == "openai_messages":
            call = rows[0]["messages"][1]["tool_calls"][0]["function"]
            left = json.loads(call["arguments"])
        else:
            left = json.loads(rows[0]["conversations"][1]["value"])["arguments"]
        assert left == {"content": 'key = "API_KEY=[REDACTED]"\nother = "[REDACTED]"\nprint(key)\n'}
        assert redactions == 2


def test_a_call_that_the_model_wrote_broken_is_not_taught():
    rows, _, _ = build_dataset_rows([capsule(
        wrote('{"path": "a.py", "content": ', id="bad"), answered("bad"),
        wrote("", id="empty"), answered("empty"),
        wrote('["a.py"]', id="list", content="I write it."), answered("list"),
        turn("assistant", "Done."))], fmt="openai_messages")
    assert [(m["role"], m["content"]) for m in rows[0]["messages"]] == [
        ("user", "Fix it."), ("assistant", ""), ("tool", "written"),
        ("assistant", "I write it."), ("assistant", "Done.")]
    assert rows[0]["messages"][1]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_a_thought_stands_in_the_row_once():
    run = capsule(turn("assistant", "Done.", reasoning_content="Hm."))
    (row,), _, _ = build_dataset_rows([run], fmt="openai_messages")
    assert row["messages"][1] == {"role": "assistant",
                                  "content": "<think>\nHm.\n</think>\nDone."}
    (row,), _, _ = build_dataset_rows([run], fmt="openai_messages", include_reasoning=False)
    assert row["messages"][1] == {"role": "assistant", "content": "Done."}


def test_a_pair_needs_two_answers():
    """The trainer compares the last turns. A run that ran out of steps ends with
    a tool's output, which would be taught as an answer."""
    good = capsule(turn("assistant", "Right."), id="ac_good")
    bad = capsule(turn("assistant", "Wrong."), passed=False, id="ac_bad")
    stopped = capsule(wrote({"path": "a"}), answered(), passed=False, id="ac_stopped")
    asked = capsule(wrote({"path": "a"}), passed=False, id="ac_asked")
    rows, _, stats = build_dataset_rows([good, bad, stopped, asked], fmt="dpo_pairs")
    assert [r["metadata"]["rejected_capsule_id"] for r in rows] == ["ac_bad"]
    assert (rows[0]["chosen"][-1]["content"], rows[0]["rejected"][-1]["content"]) == (
        "Right.", "Wrong.")
    assert stats["skipped_capsules"] == 2
