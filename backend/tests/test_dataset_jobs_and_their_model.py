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


def test_the_two_go_on_in_the_same_way():
    parts = []
    for name in ("llm-synthesize", "llm-judge"):
        text = (BUNDLED / f"{name}.yaml").read_text(encoding="utf-8")
        parts += re.findall(r"# -- going on where a run stopped -.*?# -- end of going",
                            text, re.DOTALL)
    assert len(parts) == 2 and len(set(parts)) == 1


THOUGHTS = ["<think>\nIs it {} or a close-up?\n</think>\n\n", "Is it {} or a close-up?\n</think>\n\n"]


@pytest.mark.parametrize("thought", THOUGHTS, ids=["both tags", "only the closing one"])
def test_a_thought_is_no_part_of_the_answer(tmp_path, thought):
    """A thinking model on a server without a reasoning parser (Phase 372). The
    rows taught the student the teacher's thoughts, and no verdict was read."""
    result, data, _ = _synthesize(tmp_path, rows(2), {"output_format": "alpaca"},
                                  reply=lambda _payload: thought + '{"shot": "wide"}')
    assert result.returncode == 0, result.stderr
    for row in _lines(data / "synthesized" / "synthesized.jsonl"):
        assert row["output"] == row["messages"][1]["content"] == '{"shot": "wide"}'
    result, data, _ = _judge(tmp_path, alpaca_rows(2), CRITERIA,
                             reply=lambda _payload: thought + SCORE)
    assert result.returncode == 0, result.stderr
    assert len(_lines(data / "synthesized" / "kept-train.jsonl")) == 2
    result, card, _, _ = _eval(
        tmp_path, held(2), {}, reply=lambda _payload: thought + '{"winner": "TIE", "reason": "x"}')
    assert result.returncode == 0, result.stderr
    assert (card["ties"], card["unscored"]) == (2, 0)


def test_a_thought_without_an_answer_is_no_row(tmp_path):
    result, data, _ = _synthesize(
        tmp_path, rows(3), {},
        reply=lambda p: "ok" if '"i": 1' not in p["messages"][1]["content"] else "<think>Is it")
    assert result.returncode == 0, result.stderr
    assert "record 1 failed" in result.stdout or "record 2 failed" in result.stdout
    assert len(_lines(data / "synthesized" / "synthesized.jsonl")) == 2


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
    assert "Start the same job again to go on from here" in result.stderr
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


@pytest.mark.parametrize("models", [
    {}, {"judge_model": "vendor/big", "teacher_model": "vendor/big"}])
@pytest.mark.parametrize("judge, times, said", [
    ("hangs", 3, "no answer within 1 s"),
    ((400, {"error": "maximum context length is 4096"}), 20, "maximum context length")])
def test_the_teachers_answers_do_not_hide_a_broken_judge(tmp_path, models, judge, times, said):
    """Phase 302. Where the held-out rows have no answer of the teacher, each
    row asks both. Every answer of the teacher began the count of the judge
    again, and a judge that hangs costs ten minutes for each row."""
    asked = []

    def reply(payload):
        if not payload["messages"][0]["content"].startswith("You compare"):
            return "ok"
        asked.append(1)
        if judge == "hangs":
            time.sleep(1.5)
            return "TIE"
        return judge
    unanswered = "".join(json.dumps({"instruction": "Tag it.", "input": str(i),
                                     "output": ""}) + "\n" for i in range(40))
    result, card, _, _ = _eval(tmp_path, unanswered, models, reply=reply,
                               env_extra={"MANIFOLD_ANSWER_TIME": "1"})
    assert result.returncode != 0 and card is None
    assert f"{times} rows in a row failed" in result.stderr and said in result.stderr
    assert len(asked) == times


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


def without_teacher(n):
    """Held-out rows whose teacher has to be asked."""
    return "".join(json.dumps({"instruction": "Tag the shot.", "input": f"shot {i}",
                               "output": None}) + "\n" for i in range(n))


def test_a_row_that_the_teacher_refuses_is_only_that_row(tmp_path):
    """The whole comparison ended with a traceback, after the student had
    answered every row before it (Phase 295)."""
    def reply(payload):
        text = payload["messages"][1]["content"]
        if "ANSWER A" in text:
            return '{"winner": "TIE", "reason": "x"}'
        return (400, {"error": "too long"}) if "shot 1" in text else "a wide shot"
    result, card, _, _ = _eval(tmp_path, without_teacher(3), {}, reply=reply)
    assert result.returncode == 0, result.stderr
    assert (card["ties"], card["unscored"]) == (2, 1)
    lost = card["results"][1]
    assert lost["winner"] == "unscored" and lost["teacher_answer"] is None
    assert lost["reason"] == 'teacher call failed: HTTP 400 {"error": "too long"}'


def test_an_eval_without_any_score_says_what_was_said(tmp_path):
    """It named the judge, which nobody had asked."""
    def reply(payload):
        if "Tag the shot." in payload["messages"][1]["content"]:
            return 400, {"error": "too long"}
        return "ok"
    result, card, _, _ = _eval(tmp_path, without_teacher(2), {}, reply=reply)
    assert result.returncode != 0 and card["match_rate_pct"] is None
    assert "teacher call failed: HTTP 400" in result.stderr
    assert "Traceback" not in result.stderr


# -- started again (Phase 280) -------------------------------------------------


def names(data):
    return sorted(p.name for p in (data / "synthesized").iterdir())


def asked(state):
    return [json.loads(c["messages"][1]["content"])["i"] for c in state["chats"]]


def test_a_dataset_goes_on_where_it_stopped(tmp_path):
    gone = after(4, (503, {"error": "dead"}))
    first, data, _ = _synthesize(tmp_path, rows(9), {"holdout_pct": 50}, reply=gone,
                                 env_extra=SOON)
    assert first.returncode != 0
    assert names(data) == ["eval-synthesized.jsonl", "synthesized.jsonl",
                           "synthesized.jsonl.unfinished"]
    # What a kill can leave: a row whose place was not noted any more, cut in half.
    with open(data / "synthesized" / "synthesized.jsonl", "a") as f:
        f.write('{"record": {"i": 4}, "synth')

    again, data, state = _synthesize(tmp_path, rows(9), {"holdout_pct": 50})
    assert again.returncode == 0, again.stderr
    assert "going on after input row 4" in again.stdout
    assert asked(state) == [4, 5, 6, 7, 8]              # nothing is paid for twice
    assert "5 synthesized, 0 failed" in again.stdout
    assert [r["record"]["i"] for r in _lines(data / "synthesized" / "synthesized.jsonl")
            ] == [0, 2, 4, 6, 8]
    assert [r["record"]["i"] for r in _lines(
        data / "synthesized" / "eval-synthesized.jsonl")] == [1, 3, 5, 7]
    assert names(data) == ["eval-synthesized.jsonl", "synthesized.jsonl"]


def test_rows_that_failed_because_the_server_did_are_asked_for_again(tmp_path):
    first, _, _ = _synthesize(tmp_path, rows(30), {},
                              reply=after(2, (400, {"error": "out of memory"})))
    assert "20 rows in a row failed" in first.stderr
    again, data, state = _synthesize(tmp_path, rows(30), {})
    assert again.returncode == 0, again.stderr
    assert asked(state) == list(range(2, 30))
    assert "30 synthesized, 0 failed" in again.stdout


@pytest.mark.parametrize("change", [{"instruction": "Tag it well."}, {"limit": 5},
                                    {"output_format": "alpaca"}])
def test_another_job_begins_with_the_first_row(tmp_path, change):
    _synthesize(tmp_path, rows(9), {}, env_extra=SOON,
                reply=after(4, (503, {"error": "dead"}), "old"))
    again, data, state = _synthesize(tmp_path, rows(9), change,
                                     reply=lambda p: "new")
    assert again.returncode == 0, again.stderr
    assert asked(state)[0] == 0 and "going on" not in again.stdout
    assert '"old"' not in (data / "synthesized" / "synthesized.jsonl").read_text()


def test_a_finished_dataset_is_made_anew(tmp_path):
    for _ in range(2):
        result, data, state = _synthesize(tmp_path, rows(3), {})
        assert result.returncode == 0, result.stderr
        assert asked(state) == [0, 1, 2]
    assert len(_lines(data / "synthesized" / "synthesized.jsonl")) == 3


def test_a_teacher_that_never_answers_leaves_the_older_dataset(tmp_path):
    _synthesize(tmp_path, rows(3), {})
    result, data, _ = _synthesize(tmp_path, rows(3), {}, env_extra=SOON,
                                  reply=lambda p: (503, {"error": "dead"}))
    assert result.returncode != 0
    assert len(_lines(data / "synthesized" / "synthesized.jsonl")) == 3


def test_a_reply_without_text_is_not_a_row_to_train_on(tmp_path):
    def silent(payload):
        return None if '"i": 1}' in payload["messages"][1]["content"] else "ok"
    result, data, _ = _synthesize(tmp_path, rows(3), {"output_format": "alpaca"},
                                  reply=silent)
    assert "2 synthesized, 1 failed" in result.stdout
    assert "the reply has no text" in result.stdout
    assert [r["output"] for r in _lines(data / "synthesized" / "synthesized.jsonl")
            ] == ["ok", "ok"]


def test_a_judge_goes_on_where_it_stopped(tmp_path):
    low = '{"score": 2, "reason": "bad"}'
    seen = []

    def first_half(_payload):
        seen.append(1)
        return {1: SCORE, 2: low, 3: SCORE}.get(len(seen), (503, {"error": "dead"}))
    first, data, _ = _judge(tmp_path, alpaca_rows(8), CRITERIA, env_extra=SOON,
                            reply=first_half)
    assert first.returncode != 0
    assert (data / "synthesized" / "kept-train.jsonl.unfinished").exists()

    again, data, state = _judge(tmp_path, alpaca_rows(8), CRITERIA,
                                reply=lambda p: SCORE)
    assert again.returncode == 0, again.stderr
    assert len(state["chats"]) == 5
    assert "kept 7 of 8 rows scoring >= 7, dropped 1, unscored 0" in again.stdout
    assert re.search(r"^ +9 \| #{7} 7$", again.stdout, re.MULTILINE)
    assert re.search(r"^ +2 \| # 1$", again.stdout, re.MULTILINE)
    assert len(_lines(data / "synthesized" / "kept-train.jsonl")) == 7
    assert len(_lines(data / "synthesized" / "scored-train.jsonl")) == 8
    assert not (data / "synthesized" / "kept-train.jsonl.unfinished").exists()


def test_a_judge_says_that_its_dataset_is_not_complete(tmp_path):
    (tmp_path / "data" / "synthesized").mkdir(parents=True)
    (tmp_path / "data" / "synthesized" / "train.jsonl.unfinished").write_text("{}")
    result, _, _ = _judge(tmp_path, alpaca_rows(2), CRITERIA, reply=lambda p: SCORE)
    assert result.returncode == 0, result.stderr
    assert "train.jsonl is not complete" in result.stdout


# -- an answer that was cut off (Phase 334) --------------------------------------


def ends(content, why):
    return 200, {"choices": [{"message": {"content": content}, "finish_reason": why}]}


@pytest.mark.parametrize("content, why", [
    ("a wide sh", "length"), (None, "length"), ("", "stop"), ("a wide", "content_filter")])
def test_half_an_answer_is_not_a_row_to_train_on(tmp_path, content, why):
    def reply(payload):
        return ends(*((content, why) if '"i": 1}' in payload["messages"][1]["content"]
                      else ("ok", "stop")))
    result, data, state = _synthesize(tmp_path, rows(3), {"output_format": "alpaca"},
                                      reply=reply)
    assert result.returncode == 0, result.stderr
    assert "2 synthesized, 1 failed" in result.stdout
    assert [r["output"] for r in _lines(data / "synthesized" / "synthesized.jsonl")
            ] == ["ok", "ok"]
    if why == "length":
        assert "cut off at the token limit" in result.stdout
        assert "larger max_context" in result.stdout
        assert len(state["chats"]) == 3         # the same request ends there again


def test_a_server_that_is_stopped_in_an_answer_is_waited_for(tmp_path):
    """vLLM answers 200 with the half it has, and `abort`."""
    seen = []

    def reply(_payload):
        seen.append(1)
        return ends("a wi", "abort") if len(seen) == 2 else ends("ok", "stop")
    result, data, _ = _synthesize(tmp_path, rows(3), {}, reply=reply)
    assert result.returncode == 0, result.stderr
    assert "3 synthesized, 0 failed" in result.stdout
    assert "the server was stopped in the middle of its answer" in result.stdout
    assert [r["synthesis"] for r in _lines(data / "synthesized" / "synthesized.jsonl")
            ] == ["ok"] * 3


def test_a_score_that_was_given_counts_though_the_judge_went_on(tmp_path):
    result, data, _ = _judge(tmp_path, alpaca_rows(2), CRITERIA,
                             reply=lambda p: ends(SCORE, "length"))
    assert result.returncode == 0, result.stderr
    assert len(_lines(data / "synthesized" / "kept-train.jsonl")) == 2


def test_a_student_is_not_compared_with_half_an_answer(tmp_path):
    def reply(payload):
        text = payload["messages"][1]["content"]
        if "ANSWER A" in text:
            return '{"winner": "TIE", "reason": "x"}'
        return ends("a wide", "length") if "shot 1" in text else ends("a wide shot", "stop")
    result, card, _, _ = _eval(tmp_path, without_teacher(3), {}, reply=reply)
    assert result.returncode == 0, result.stderr
    assert (card["ties"], card["unscored"]) == (2, 1)
    assert "teacher call failed: the answer was cut off" in card["results"][1]["reason"]
