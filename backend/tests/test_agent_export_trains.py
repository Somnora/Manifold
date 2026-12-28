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
from app.harness.prompts import build_system_prompt
from app.harness.run_record import what_it_did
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
        ("assistant", "I write it.\n\nDone.")]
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


# -- what the model had been given (Phase 288) ----------------------------------

TOOLS = [{"type": "function", "function": {
    "name": "write_file", "description": "Write a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]


def session(tool_mode="native", pinned=f"Use tabs. API_KEY={SECRET}"):
    return {"id": "s", "tool_mode": tool_mode, "tools_json": json.dumps(TOOLS),
            "system_prompt": build_system_prompt(
                workspace={"kind": "local", "root": "/work", "sandbox": "host"},
                tool_mode=tool_mode, tool_names=["write_file"],
                pinned=[("AGENTS.md", pinned)], project_brief=None,
                fallback_tools=TOOLS)}


def exported(given, fmt="openai_messages"):
    runs = [capsule(wrote({"path": "a"}), answered(), turn("assistant", "Done."))]
    if fmt == "dpo_pairs":
        runs.append(capsule(turn("assistant", "No."), passed=False, id="ac_2"))
    (row,), hidden, _ = build_dataset_rows(runs, fmt=fmt, sessions={"s": given})
    return row, hidden


def test_a_row_has_the_instructions_and_the_tools():
    """A server gives the student both. Trained without them, it would have learned
    to call tools that nobody had told it about."""
    row, hidden = exported(session())
    first, second = row["messages"][:2]
    assert (first["role"], second["role"]) == ("system", "user")
    assert "Use tabs." in first["content"] and "/work" in first["content"]
    assert SECRET not in json.dumps(row) and hidden >= 1
    assert json.loads(row["tools"]) == TOOLS

    pair, _ = exported(session(), "dpo_pairs")
    assert pair["chosen"][0] == pair["rejected"][0] == first
    assert json.loads(pair["tools"]) == TOOLS

    other, _ = exported(session(), "sharegpt_tools")
    assert (other["system"], json.loads(other["tools"])) == (first["content"], TOOLS)
    assert other["conversations"][0]["from"] == "human"

    # Notes of the project may not be for everybody: the recipe names them.
    for fmt, made in (("openai_messages", row), ("dpo_pairs", pair), ("sharegpt_tools", other)):
        recipe = build_distillation_recipe(dataset_name="d.jsonl", fmt=fmt, rows=[made])
        assert "AGENTS.md" in recipe["note"]
        assert "AGENTS.md" not in build_distillation_recipe(
            dataset_name="d.jsonl", fmt=fmt)["note"]


def test_calls_that_were_text_are_not_explained_in_a_row_with_real_ones():
    """A model without tool calling of its server gets the tools and how to write a
    call as text in its instructions. The rows make real calls."""
    in_text, native = session("fallback", "Use tabs."), session(pinned="Use tabs.")
    assert "<tool_call>" in in_text["system_prompt"]
    assert exported(in_text)[0] == exported(native)[0]
    # The helper's role stands after it.
    in_text["system_prompt"] += "\n\nYou review."
    assert exported(in_text)[0]["messages"][0]["content"].endswith("\n\nYou review.")
    # Written by an older version, with other words: rather none than wrong ones.
    in_text["system_prompt"] = in_text["system_prompt"].replace("<tool_call>", "<call>")
    row, _ = exported(in_text)
    assert row["messages"][0]["role"] == "user" and json.loads(row["tools"]) == TOOLS


def test_a_run_whose_session_is_unknown_is_exported_without_them():
    row, _ = exported(None)
    assert row["messages"][0]["role"] == "user" and "tools" not in row


def test_rows_longer_than_the_trainer_takes_are_named():
    def config(*lengths):
        recipe = build_distillation_recipe(
            dataset_name="d.jsonl", fmt="openai_messages",
            rows=[{"messages": [{"role": "user", "content": "x" * n}]} for n in lengths])
        return (yaml.safe_load(recipe["stages"][0]["axolotl_config_yaml"])["sequence_len"],
                recipe["note"])

    assert config(1000)[0] == 16384 and "sequence_len" not in config(1000)[1]
    assert config(1000, 70_000)[0] == 32768 and "sequence_len" not in config(70_000)[1]
    length, note = config(1000, 70_000, 200_000)
    assert length == 32768 and "About 1 of the 3 rows" in note


def test_what_a_compaction_copied_happened_once():
    call = wrote({"path": "a.py"}, usage={"prompt_tokens": 5, "completion_tokens": 2})
    result = turn("tool", "written", tool_call_id="1", tool_name="write_file",
                  meta={"ok": False})
    copies = [{**t, "meta": {**t.get("meta", {}), "copied_from_step": n}}
              for n, t in enumerate((call, result), 1)]
    turns = [call, result, turn("compaction", "What happened so far."), *copies,
             turn("assistant", "Done.")]
    (row,), _, _ = build_dataset_rows([capsule(*turns)], fmt="openai_messages")
    assert [m["role"] for m in row["messages"]] == ["user", "assistant", "tool", "assistant"]

    ran = [turn("user", "Go.")] + [
        {**t, "tool_name": "run_shell", "meta": {**t.get("meta", {}), "data": {"exit_code": 1}}}
        if t["role"] == "tool" else t for t in turns]
    assert what_it_did(ran)["commands_run"] == 1


def test_a_reply_that_was_sent_back_is_not_taught():
    """A student learns every reply of the model, and learned to break off in
    the middle and to write its calls as text (Phase 334)."""
    def note(marker):
        return turn("user", "Again, please.", meta={"synthetic": marker})
    (row,), _, _ = build_dataset_rows([capsule(
        turn("assistant", "write_file {}"), note("text_call"),
        wrote({"path": "a.py"}), answered(),
        turn("assistant", "Now I will wr", meta={"interrupted": True}),
        turn("assistant", "I wrote a"), note("cut_answer"),
        turn("assistant", "I wrote. I wrote. I wrote."), note("circles"),
        turn("assistant", "I wrote a.py."))], fmt="openai_messages")
    assert [(m["role"], m["content"]) for m in row["messages"]] == [
        ("user", "Fix it."), ("assistant", ""), ("tool", "written"),
        ("assistant", "I wrote a.py.")]


def test_half_an_answer_at_the_end_is_not_taught():
    half = turn("assistant", "I wrote a", meta={"finish_reason": "length"})
    (row,), _, stats = build_dataset_rows(
        [capsule(wrote({"path": "a.py"}), answered(), half), capsule(half, id="ac_2")],
        fmt="openai_messages")
    assert [m["role"] for m in row["messages"]] == ["user", "assistant", "tool"]
    assert stats["skipped_capsules"] == 1       # nothing else was in the second
    good = capsule(turn("assistant", "Right."), id="ac_good")
    rows, _, _ = build_dataset_rows([good, capsule(half, passed=False)], fmt="dpo_pairs")
    assert rows == []
