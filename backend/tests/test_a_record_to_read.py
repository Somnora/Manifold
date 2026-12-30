"""The Markdown export of a session's record is for people. It cut each step at
2,000 characters without a word, and showed a tool's output as if it were
Markdown itself (Phase 505)."""

from app.agent_capsules import STEP_CHARS, compute_agent_capsule_sha256, export_capsule_markdown


def record(**fields):
    one = {"id": "ac_1", "schema_version": 1, "created_at": "2026-12-30T10:00:00+00:00",
           "created_by": "anna", "session_id": "s1", "model_ref": "qwen",
           "workspace_kind": "local", "goal_prompt": "Fix it", "trajectory": [],
           "metrics": {}, **fields}
    return {**one, "capsule_sha256": compute_agent_capsule_sha256(one)}


def test_what_is_cut_is_said():
    said = export_capsule_markdown(record(trajectory=[
        {"role": "assistant", "step_index": 0, "content": "a" * (STEP_CHARS + 1234)},
        {"role": "assistant", "step_index": 1, "content": "b" * STEP_CHARS}]))
    assert "a" * STEP_CHARS + "\n\n_(1,234 more characters are in the JSON export)_" in said
    assert said.count("more characters") == 1


def test_a_tools_output_is_no_markdown():
    said = export_capsule_markdown(record(
        trajectory=[{"role": "tool", "tool_name": "read_file", "step_index": 2,
                     "content": "# a comment\n```\ncode\n```"}],
        final_git_patch="+````\n+x"))
    assert "### Step 2: tool `read_file`\n````\n# a comment\n```\ncode\n```\n````\n" in said
    assert "## What it changed\n\n`````diff\n+````\n+x\n`````\n" in said


def test_what_nobody_knows_is_said_so():
    said = export_capsule_markdown(record(metrics={"turns": 3}))
    assert "| Replies of the model | 3 |" in said
    assert "| Estimated cost (USD) | not known |" in said
    assert "(it answered as: not known)" in said
    assert "**Check at the end:** **none was run**" in said
    assert "**Unchanged since it was written:** yes" in said
    assert "\u2014" not in said
    changed = {**record(), "goal_prompt": "Something else"}
    assert "**Unchanged since it was written:** NO (" in export_capsule_markdown(changed)
