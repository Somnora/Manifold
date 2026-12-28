"""The chat with tools takes older results out when the conversation has become
too long for its model (Phase 349), and never what the person wrote."""

import json

from app.agent import LEFT_OUT, REST_REMOVED, make_room
from app.gateway_middleware import estimate_tokens
from app.model_client import ModelClientError
from tests.test_chat_tools import chat, tooled_client

LIST = '{"action": "list_templates", "args": {}}'       # about 5,500 tokens each


def with_window(model, window):
    """The scripted model refuses what does not fit, in vLLM's words."""
    answer = model.chat_completion

    async def chat_completion(port, payload):
        prompt, asked = estimate_tokens(payload), payload["max_tokens"]
        size = window(prompt) if callable(window) else window
        if prompt + asked > size:
            raise ModelClientError("400", status=400, body=json.dumps({"error": {"message": (
                f"This model's maximum context length is {size} tokens. However, you requested "
                f"{prompt + asked} tokens ({prompt} in the messages, {asked} in the "
                f"completion).")}}))
        if asked < 300:
            return {"choices": [{"message": {"role": "assistant", "content": "I th"},
                                 "finish_reason": "length"}]}
        return await answer(port, payload)

    model.chat_completion = chat_completion


def asked_last(model):
    # A copy of the conversation is not made: it is the one that was sent last.
    return [m["content"] for m in model.requests[-1]["payload"]["messages"]]


def test_older_results_go_and_the_question_stays(tmp_path):
    client, model = tooled_client(tmp_path, [LIST] * 4 + ["There are 21."])
    with_window(model, 16000)
    with client:
        events = chat(client, "i", "how many templates?")
    assert [e["tool"]["ok"] for e in events[:-1]] == [True] * 4
    assert events[-1]["choices"][0]["delta"]["content"] == "There are 21."
    _system, question, *rest = asked_last(model)
    assert question == "how many templates?"
    assert rest[0::2] == [LIST] * 4
    assert rest[1] == LEFT_OUT and "llm-judge" in rest[-1] and REST_REMOVED not in rest[-1]


def test_an_answer_that_had_no_room_is_asked_for_again(tmp_path):
    client, model = tooled_client(tmp_path, [LIST, LIST, "Done."])
    full = []

    def window(prompt):
        if prompt > 10000 and not full:
            full.append(prompt + 100)
        return full[0] if full else 100_000

    with_window(model, window)
    with client:
        events = chat(client, "i", "look twice")
    assert events[-1]["choices"][0]["delta"]["content"] == "Done."
    assert asked_last(model)[3] == LEFT_OUT


def test_what_the_person_wrote_is_never_shortened(tmp_path):
    client, model = tooled_client(tmp_path, ["never asked"])
    with_window(model, 2000)
    with client:
        events = chat(client, "i", "word " * 4000)
    assert len(events) == 1 and "maximum context length" in events[0]["error"]
    assert model.requests == []


def test_there_is_an_end_to_it():
    said = [{"role": "assistant", "content": "a" * 5000}]
    assert make_room([]) is False and make_room(said) is False
    results = said + [{"role": "user", "content": "x" * 9000}]
    tries = 0
    while make_room(results):
        tries += 1
    assert tries < 6 and results[0]["content"] == "a" * 5000
