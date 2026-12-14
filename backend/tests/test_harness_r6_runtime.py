"""Phase 119, review round 6: regression tests for the runtime findings.

- conf4: dict keys that are shown the same (a lone surrogate U+DCE9 and the
  four characters backslash, x, e, 9 both show as "\\xe9") made
  ce._held cubic in time and quadratic in size: each colliding key walked
  the whole chain of earlier suffixes and ended one suffix longer. 131 KB
  of tool-call arguments stalled the event loop 32 s; 135 KB of usage was
  stored as 67 MB. A colliding key now gets one numbered suffix, found in
  constant time per key.
- conf5: a model server that reports prompt_tokens 0 was believed. No
  request has zero prompt tokens (every one carries the system prompt), so
  0 is now "not reported": the call is estimated and flagged, the token
  budget and threshold compaction work, and the truncation rule never
  stores a window of 0.
- conf6: the compaction summary's "Files touched" list re-quoted the names
  it carried forward from the previous summary, so a name holding a
  double quote or a backslash grew at every compaction and was listed
  twice after another write. The carried names are read back as the real
  names, so each is quoted exactly once.
- conf12: "an integer of more than 308 digits" was the stated rule, but a
  309-digit integer below about 1.8e308 ran, and one of more than 4,300
  digits was called "not valid JSON". The rule is now the digit count,
  checked before Python converts the number.

Everything runs against a ScriptedModel, temp git repositories and a temp
SQLite file. No network, no Docker, no real SSH.
"""

from __future__ import annotations

import itertools
import json
import random
import time

import pytest

from app.harness import context_engine as ce
from app.harness.mcp_client import load_mcp_config
from tests.harness_support import EventLog, Reply, ScriptedModel, call, wait_run_end
from tests.test_harness_r1_runtime import (  # noqa: F401  (fixtures)
    ADMIN,
    local,
    repo,
    runtimes,
    start,
    tool_turns,
)
from tests.test_harness_runtime import _shrink_on_call


# == conf4: keys that are shown the same ====================================================


def _colliding_object_text(positions: int, extra: str = "") -> str:
    """A JSON object whose 2**positions keys all show as the same text:
    each position is either the escape of the lone surrogate U+DCE9 or the
    four characters \\xe9 written as JSON."""
    surrogate, literal = "\\udce9", "\\\\xe9"
    keys = ["".join(p) for p in itertools.product((surrogate, literal), repeat=positions)]
    return "{" + extra + ",".join(f'"{key}":1' for key in keys) + "}"


def test_conf4_a_megabyte_of_keys_shown_the_same_is_held_in_linear_time_and_size():
    text = _colliding_object_text(14)            # 16,384 keys, about 1.3 MB
    assert len(text) > 1_000_000
    started = time.perf_counter()
    value = ce.loads_arguments(text)
    parsed = time.perf_counter() - started
    started = time.perf_counter()
    copy = ce.storable_value(value)
    held = time.perf_counter() - started
    started = time.perf_counter()
    assert ce.unholdable(value) is None
    checked = time.perf_counter() - started
    # Before the fix: 2,048 keys took 16 s, and each doubling took 8 times
    # longer; 16,384 keys would have taken hours.
    assert parsed < 1.0 and held < 1.0 and checked < 1.0, (parsed, held, checked)
    # Every entry is kept, under its own key.
    assert len(copy) == len(value) == 2 ** 14
    # The copy is within a small constant factor of the input (before the
    # fix 131 KB became 67 MB), and no key carries more than one suffix.
    written = json.dumps(copy, ensure_ascii=False, allow_nan=False)
    assert len(written) < 2 * len(text)
    assert max(len(key) for key in copy) < 14 * 4 + 60


def test_conf4_keys_that_already_look_suffixed_cost_one_skip_each():
    """Keys in the dict that are exactly what a suffix would produce are
    each skipped once; nothing is dropped and no key grows a chain."""
    base = "k\\xe9"
    blockers = {ce.SAME_KEY_SHOWN.format(shown=base, n=n): -n for n in range(1, 2001)}
    value = {**blockers, "k\\xe9": 0}
    value["k\udce9"] = 1                               # one colliding key
    value["\udce9k"] = 2                               # an unrelated changed key
    copy = ce.storable_value(value)
    assert len(copy) == len(value)
    suffixed = [key for key in copy if key not in value]
    assert suffixed == [ce.SAME_KEY_SHOWN.format(shown=base, n=2001), "\\xe9k"]
    assert copy[ce.SAME_KEY_SHOWN.format(shown=base, n=2001)] == 1


def test_conf4_the_copy_is_stable_when_held_again():
    value = json.loads(_colliding_object_text(5))
    once = ce.storable_value(value)
    assert ce.storable_value(once) == once
    assert len(once) == 32 and len(set(once)) == 32


def test_conf4_random_dicts_of_colliding_keys_never_lose_an_entry():
    rng = random.Random(6)
    pieces = ["\udce9", "\\xe9", "a", " (another key is shown the same: 1)", "1", ")"]
    for _ in range(300):
        keys = {"".join(rng.choice(pieces) for _ in range(rng.randint(0, 4)))
                for _ in range(rng.randint(1, 12))}
        value = {key: index for index, key in enumerate(sorted(keys))}
        copy = ce.storable_value(value)
        assert sorted(copy.values()) == sorted(value.values())
        json.dumps(copy, ensure_ascii=False, allow_nan=False).encode("utf-8")
        assert ce.storable_value(copy) == copy


# == conf5: a prompt count of 0 =============================================================


ZERO = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def test_conf5_a_reported_prompt_of_zero_is_never_a_truncation():
    assert ce.truncation_suspected(0, 5000) is False
    assert ce.truncation_suspected(1, 5000) is True        # a real, tiny count still is


def test_conf5_a_stored_prompt_count_of_zero_is_estimated():
    session = {"last_prompt_tokens": 0, "last_call_epoch": 0, "prefix_epoch": 0,
               "system_prompt": "You are a coding agent.", "tools_json": "[]",
               "tool_mode": "native"}
    turns = [{"step_index": 0, "role": "user", "content": "hello " * 200, "meta": {}}]
    tokens, exact = ce.context_tokens(session, turns, last_completion_tokens=None,
                                      last_call_through_step=0)
    assert exact is False and tokens > 0


async def test_conf5_zero_usage_still_trips_the_budget_and_compacts(tmp_path, repo, runtimes):
    """The finding's script: with all-zero usage the run made 15 calls of up
    to 35,000 tokens on a 12,000 window and 20,000 budget, and reported 0
    tokens, exact. It must behave like a server that reports nothing."""
    (repo / "long.txt").write_text(
        "".join(f"row {i:03d} of a long file with some words in it\n" for i in range(150)))
    model = ScriptedModel([Reply(tool_calls=[call("read_file", {"path": "long.txt"})], usage=ZERO)
                           for _ in range(14)] + [Reply(content="done", usage=ZERO)])
    runtime = runtimes(tmp_path, model)
    view = await runtime.create_session({"model": "scripted", **local(repo),
                                         "context_window": 12000, "token_budget": 20000,
                                         "max_output_tokens": 256}, **ADMIN)
    sid = view["id"]
    await runtime.send_message(sid, "read it many times", **ADMIN)
    row = await wait_run_end(runtime, sid)
    view = runtime.get(sid, role="admin")
    assert row["status"] == "paused" and row["status_reason"] == "token_budget_reached"
    assert len(model.payloads) < 15
    assert row["tokens_used"] > 0 and bool(row["tokens_estimated"]) is True
    assert sum(1 for t in view["turns"] if t["role"] == "compaction") >= 1
    assert view["context"]["exact"] is False and view["context"]["tokens"] > 0
    assert row["last_prompt_tokens"] is None


async def test_conf5_zero_usage_on_a_default_window_is_not_an_observed_truncation(
        tmp_path, repo, runtimes):
    model = ScriptedModel([
        Reply(tool_calls=[call("read_file", {"path": "a.txt"})], usage=ZERO),
        Reply(content="done", usage=ZERO)])
    runtime = runtimes(tmp_path, model)
    log = EventLog(runtime.db)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    assert log.of("context_truncation_suspected", sid) == []
    assert row["context_window_source"] != "observed_truncation"
    assert row["context_window"] != 0
    assert bool(row["tokens_estimated"]) is True and row["tokens_used"] > 0


async def test_conf5_real_counts_are_still_believed(tmp_path, repo, runtimes):
    """Control: a server that counts is believed, exactly as before."""
    usage = {"prompt_tokens": 900, "completion_tokens": 7}
    model = ScriptedModel([Reply(content="done", usage=usage)], max_model_len=32768)
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["tokens_used"] == 907 and bool(row["tokens_estimated"]) is False
    assert row["last_prompt_tokens"] == 900


# == conf6: the carried-forward "Files touched" list ========================================


NAMES = ['notes "v2".md', "win\\path.txt", "a\nb.txt", "tab\there.txt", "caf\udce9.txt",
         "caf\\xe9.txt", "bell\x07.txt", '"quoted".txt', "plain.md", "sp ace/é.py",
         "line\u2028sep.txt", "half\ud83d.txt"]


def _write(step: int, path: str) -> list[dict]:
    call_id = f"c{step}"
    return [{"step_index": step, "role": "assistant", "content": "", "meta": {},
             "tool_calls": [{"id": call_id, "name": "write_file",
                             "arguments": json.dumps({"path": path, "content": "x"})}]},
            {"step_index": step + 1, "role": "tool", "tool_call_id": call_id,
             "tool_name": "write_file", "content": "ok", "meta": {"ok": True}}]


def _compaction(step: int, files: list[str]) -> dict:
    return {"step_index": step, "role": "compaction", "meta": {},
            "content": ce.compaction_turn_content("## Goal\nWork.", files, (0, step - 1))}


@pytest.mark.parametrize("name", NAMES)
def test_conf6_five_compactions_list_each_name_the_same_way(name):
    turns = _write(0, name)
    listed = []
    for round_ in range(5):
        files = ce.active_files(turns)
        assert files == [name]              # the real name, not a quoted one
        block = _compaction(100 + round_, files)
        listed.append(block["content"].split("## Files touched\n")[1])
        turns = [block]                     # the next range starts with this summary
    assert len(set(listed)) == 1, listed
    assert listed[0] == f"- {ce.display_name(name)}\n{ce.COMPACTION_CLOSE}"


@pytest.mark.parametrize("name", NAMES)
def test_conf6_a_later_write_to_a_carried_file_lists_it_once(name):
    turns = [_compaction(10, [name]), *_write(11, name)]
    assert ce.active_files(turns) == [name]


def test_conf6_reading_a_listed_name_back_gives_the_name():
    rng = random.Random(119)
    alphabet = ['"', "\\", "x", "e", "9", "\n", "\t", "\r", "\x07", "\x7f", "\x85",
                "\u2028", "\udce9", "\ud83d", "\ude00", "a", " ", "u", "0"]
    for _ in range(5000):
        name = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8)))
        assert ce._listed_name(ce.display_name(name)) == name


def test_conf6_a_line_that_is_not_a_listing_display_name_wrote_converges():
    """A list an older build wrote (display_text, not quoted): whatever it
    held is read as it stands, and from the next compaction on the entry
    no longer changes."""
    for line in ['"x"', '"a.txt', 'caf\\xe9.txt', '"\\q"', '"bad\\x"']:
        entries = []
        turns = [{"step_index": 5, "role": "compaction", "meta": {},
                  "content": f'{ce.COMPACTION_OPEN} covers_steps="0-4">\n## Goal\nx\n'
                             f"## Files touched\n- {line}\n{ce.COMPACTION_CLOSE}"}]
        for round_ in range(4):
            files = ce.active_files(turns)
            block = _compaction(10 + round_, files)
            entries.append(block["content"].split("## Files touched\n")[1])
            turns = [block]
        assert len(set(entries[1:])) == 1, (line, entries)


async def test_conf6_five_real_compactions_keep_the_entry(tmp_path, repo, runtimes):
    """The finding's end-to-end script, with five forced compactions."""
    name = 'notes "v2".md'
    (repo / "long.txt").write_text("".join(f"row {i:03d} of a long file\n" for i in range(120)))
    holder: dict = {}
    model = ScriptedModel()
    runtime = runtimes(tmp_path, model, keep_recent_turns=2, gated_classes=())
    replies = [Reply(tool_calls=[call("write_file", {"path": name, "content": "hello\n"})])]
    for other in ("README.md", "a.txt", "b.txt", "README.md", "a.txt"):
        replies.append(Reply(tool_calls=[call("read_file", {"path": "long.txt"})]))
        replies.append(_shrink_on_call(runtime, holder,
                                       Reply(tool_calls=[call("read_file", {"path": other})])))
    replies.append(Reply(content="Done."))
    model.push(*replies)
    view = await runtime.create_session({"model": "scripted", **local(repo),
                                         "context_window": 1_000_000,
                                         "max_output_tokens": 256}, **ADMIN)
    holder["sid"] = sid = view["id"]
    await runtime.send_message(sid, "write the notes", **ADMIN)
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed", row
    assert (repo / name).exists()
    lists = [ce._files_from_compaction(t["content"])
             for t in runtime.db.list_harness_turns(sid) if t["role"] == "compaction"]
    assert len(lists) >= 5
    assert all(files == [name] for files in lists), lists


# == conf12: integers too large =============================================================


@pytest.mark.parametrize("digits, refused", [
    ("9" * 308, False),
    ("1" + "0" * 308, True),          # 10**308, 309 digits: ran before the fix
    ("9" * 309, True),
    ("1" * 4300, True),
    ("1" * 4301, True),               # "not valid JSON" before the fix
    ("1" * 5000, True),
    ("-" + "9" * 308, False),
    ("-1" + "0" * 308, True),
    ("-" + "1" * 5000, True),
], ids=["308-nines", "10**308", "309-nines", "4300", "4301", "5000",
        "minus-308-nines", "minus-10**308", "minus-5000"])
def test_conf12_an_integer_is_refused_exactly_when_it_has_more_than_308_digits(digits, refused):
    text = '{"seed": ' + digits + "}"
    if refused:
        with pytest.raises(ce.UnholdableArguments) as raised:
            ce.loads_arguments(text)
        assert str(raised.value) == ce.HUGE_INTEGER
        assert ce.arguments_refusal(text) == ce.HUGE_INTEGER
    else:
        assert ce.loads_arguments(text) == {"seed": int(digits)}
        assert ce.arguments_refusal(text) is None


def test_conf12_the_message_states_the_rule():
    assert "more than 308 digits" in ce.HUGE_INTEGER
    assert ce.unholdable({"n": 10 ** 308}) == ce.HUGE_INTEGER
    assert ce.unholdable({"n": -(10 ** 308)}) == ce.HUGE_INTEGER
    assert ce.unholdable({"n": 10 ** 308 - 1}) is None


def test_conf12_a_fallback_call_with_a_huge_integer_says_why():
    inner = '{"name": "echo", "arguments": {"n": ' + "1" * 5000 + "}}"
    problem = ce._call_problem(inner, {"echo": {}})
    assert problem == f"the call holds {ce.HUGE_INTEGER}"


@pytest.mark.parametrize("digits", ["1" + "0" * 308, "1" * 5000], ids=["10**308", "5000"])
async def test_conf12_a_native_call_with_a_huge_integer_is_invalid_arguments(
        tmp_path, repo, runtimes, digits):
    text = '{"path": "a.txt", "n": ' + digits + "}"
    model = ScriptedModel([Reply(tool_calls=[call("read_file", text)]), Reply(content="done")])
    runtime = runtimes(tmp_path, model)
    sid = await start(runtime, "go", **local(repo))
    row = await wait_run_end(runtime, sid)
    assert row["status"] == "completed"
    [result] = tool_turns(runtime, sid)
    assert result["content"].startswith(
        f"Error: invalid arguments for read_file: they hold {ce.HUGE_INTEGER}.")
    assert "not valid JSON" not in result["content"]


def test_conf12_an_mcp_config_with_a_huge_integer_is_a_config_error():
    """Same class: Python's own 4,300-digit limit raised a plain ValueError
    out of load_mcp_config, which promises a config_error for a file it
    cannot read."""
    text = '{"mcpServers": {}, "n": ' + "1" * 5000 + "}"
    config = load_mcp_config(text, {})
    assert config.config_error and "digits" in config.config_error
    assert config.servers == ()


# == same class as conf4: a fallback reply's fences =========================================


def test_fences_and_blocks_are_found_in_linear_time():
    """Every <tool_call> was tested against every fenced span: 312 KB of a
    fallback reply held the event loop 4 s, 1.2 MB about a minute."""
    content = "```\n<tool_call>\n```\n" * 64000            # 1.25 MB
    started = time.perf_counter()
    # Round 10: _unfenced_tool_call_blocks was dead code and is gone; the
    # live path that walks the fences and blocks is timed instead.
    assert ce.unrecovered_call_reason(content, {}) is None
    assert time.perf_counter() - started < 1.0
