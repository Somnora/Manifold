"""llm-synthesize, llm-judge and llm-eval when their model stops answering (Phase 279).

A model server that ended after row 100 of 10,000 cost hours: every further row was
tried three times, on a machine that costs money, and then the job was green with 100
rows, so that the training behind it began. These run the templates' programs against
a model server on this computer."""

import json
import re
import time

import pytest

from tests.test_distill_v2 import (BUNDLED, _eval, _judge, _lines, _synthesize,
                                   alpaca_rows, dead_port, held)

SOON = {"MANIFOLD_MODEL_PATIENCE": "2"}
CRITERIA = {"criteria": "names the shot type"}
SCORE = '{"score": 9, "reason": "good"}'


def rows(n):
    return "".join(json.dumps({"i": i}) + "\n" for i in range(n))


def after(n, then, first="ok"):
    """Answers n requests, and then only `then`."""
    seen = []

    def reply(_payload):
        seen.append(1)
        return first if len(seen) <= n else then
    return reply


def test_the_three_ask_in_the_same_way():
    parts = []
    for name in ("llm-synthesize", "llm-judge", "llm-eval"):
        text = (BUNDLED / f"{name}.yaml").read_text(encoding="utf-8")
        parts += re.findall(r"# -- asking a model -.*?# -- end of asking a model",
                            text, re.DOTALL)
    assert len(parts) == 3 and len(set(parts)) == 1


def test_a_teacher_that_is_gone_ends_the_job(tmp_path):
    began = time.monotonic()
    result, data, state = _synthesize(
        tmp_path, rows(2000), {}, env_extra=SOON,
        reply=after(3, (503, {"error": "the engine is dead"})))
    assert result.returncode != 0
    assert "did not answer for" in result.stderr
    assert "the engine is dead" in result.stderr        # in the server's own words
    # What is done stays, and nobody takes it for all of it.
    assert len(_lines(data / "synthesized" / "synthesized.jsonl")) == 3
    assert "A file it has begun is not complete" in result.stderr
    assert time.monotonic() - began < 30


def test_a_teacher_that_cannot_be_reached_ends_the_job(tmp_path):
    result, _, _ = _synthesize(tmp_path, rows(2000), {
        "teacher_base_url": f"http://127.0.0.1:{dead_port()}/v1",
        "teacher_model": "ghost"}, env_extra=SOON)
    assert result.returncode != 0
    assert "ghost at http://127.0.0.1" in result.stderr
    assert "refused" in result.stderr


def test_a_busy_teacher_is_waited_for_and_no_row_is_lost(tmp_path):
    seen = []

    def busy(payload):
        seen.append(1)
        # Longer than the three tries of before, which lost the row.
        return (429, {"error": "slow down"}) if 2 <= len(seen) <= 4 else "ok"
    result, data, _ = _synthesize(tmp_path, rows(3), {}, reply=busy)
    assert result.returncode == 0, result.stderr
    assert "3 synthesized, 0 failed" in result.stdout
    assert result.stdout.count("no answer from") == 1
    assert len(_lines(data / "synthesized" / "synthesized.jsonl")) == 3


def test_a_teacher_that_hangs_is_not_waited_for_row_by_row(tmp_path):
    def hangs(_payload):
        time.sleep(4)
        return "too late"
    result, _, state = _synthesize(tmp_path, rows(2000), {}, reply=hangs,
                                   env_extra={"MANIFOLD_ANSWER_TIME": "1"})
    assert result.returncode != 0
    assert "3 rows in a row failed" in result.stderr
    assert "no answer within 1 s" in result.stderr
    assert len(state["chats"]) == 3


def test_the_key_is_not_repeated_from_the_servers_answer(tmp_path):
    result, _, _ = _synthesize(
        tmp_path, rows(2), {}, env_extra={"MANIFOLD_TEACHER_API_KEY": "sk-secret"},
        reply=lambda p: (403, {"error": "sk-secret may not use this model"}))
    assert result.returncode != 0
    assert "(the key) may not use this model" in result.stdout
    assert "sk-secret" not in result.stdout + result.stderr


@pytest.mark.parametrize("code", [401, 404])
def test_a_refusal_that_holds_for_every_row_ends_it_at_once(tmp_path, code):
    result, _, state = _synthesize(
        tmp_path, rows(2000), {},
        reply=lambda p: (code, {"error": "sk-abc is not a key"}))
    assert result.returncode != 0
    assert len(state["chats"]) == 1
    assert f"refused: HTTP {code}" in result.stderr
    # A 401 can repeat a part of the key, and the job's log is kept.
    assert ("sk-abc" in result.stderr + result.stdout) == (code == 404)


def test_a_row_that_the_server_refuses_is_only_that_row(tmp_path):
    def too_long(payload):
        if '"i": 1}' in payload["messages"][1]["content"]:
            return 400, {"error": "maximum context length is 4096 tokens"}
        return "ok"
    result, _, state = _synthesize(tmp_path, rows(4), {}, reply=too_long)
    assert result.returncode == 0, result.stderr
    assert "3 synthesized, 1 failed" in result.stdout
    assert "maximum context length" in result.stdout    # and says why
    assert len(state["chats"]) == 4                     # asked for once


def test_a_server_that_fails_every_row_is_not_asked_two_thousand_times(tmp_path):
    result, _, state = _synthesize(
        tmp_path, rows(2000), {}, reply=lambda p: (400, {"error": "no such option"}))
    assert result.returncode != 0
    assert "20 rows in a row failed" in result.stderr
    assert "no such option" in result.stderr
    assert len(state["chats"]) == 20


def test_a_model_that_wants_its_own_temperature_gets_it(tmp_path):
    """The newest models of OpenAI and Anthropic refuse to be given one."""
    def own(payload):
        if "temperature" in payload:
            return 400, {"error": "Unsupported parameter: temperature"}
        return "ok"
    result, _, state = _synthesize(tmp_path, rows(3), {}, reply=own)
    assert result.returncode == 0, result.stderr
    assert "3 synthesized, 0 failed" in result.stdout
    assert ["temperature" in c for c in state["chats"]] == [True, False, False, False]


def test_a_judge_that_is_gone_ends_the_job(tmp_path):
    result, data, _ = _judge(tmp_path, alpaca_rows(500), CRITERIA, env_extra=SOON,
                             reply=after(2, (503, {"error": "dead"}), SCORE))
    assert result.returncode != 0 and "did not answer for" in result.stderr
    assert len(_lines(data / "synthesized" / "kept-train.jsonl")) == 2


def test_an_eval_whose_judge_is_gone_publishes_no_score(tmp_path):
    result, card, _, _ = _eval(
        tmp_path, held(30), {}, env_extra=SOON,
        reply=after(2, (503, {"error": "dead"}), '{"winner": "TIE", "reason": "x"}'))
    assert result.returncode != 0 and "did not answer for" in result.stderr
    assert card is None
