"""What the chat templates of models take (Phases 387 and 389).

A model server turns a conversation into the model's prompt with the template
from the model's repo. I tried the templates of the 1,800 most downloaded models
on HuggingFace with the conversations that Manifold, Claude Code and Codex send.
The three stand-ins below refuse what the real ones do, with their words."""

import json

import pytest

from app.chat_templates import cure_for, name_empty_replies, one_system_first
from app.gateway_router import RouteError, short_answer
from app.model_client import MockModelClient, ModelClientError
from tests.test_gateway_router import BASE as MODEL
from tests.test_gateway_router import Fleet


# -- one system message, and that one first (Phase 387) -------------------------

def said(role, content, **more):
    return {"role": role, "content": content, **more}


BASE = said("system", "You are an agent.")
NOTE = "<system_message>\nBe quick.\n</system_message>"
CALLS = said("assistant", None, tool_calls=[
    {"id": f"c{i}", "type": "function",
     "function": {"name": "list_files", "arguments": "{}"}} for i in (1, 2)])
FIRST, SECOND = (said("tool", f"r{i}", tool_call_id=f"c{i}") for i in (1, 2))


@pytest.mark.parametrize("before, after", [
    # Behind the user's words, and in front of the next ones.
    ([BASE, said("user", "a"), said("system", "Be quick.")],
     [BASE, said("user", f"a\n\n{NOTE}")]),
    ([BASE, said("user", "a"), said("assistant", "b"), said("system", "Be quick."),
      said("user", "c")],
     [BASE, said("user", "a"), said("assistant", "b"), said("user", f"{NOTE}\n\nc")]),
    # The answers to a tool call stay together, right behind it.
    ([BASE, CALLS, FIRST, said("system", "Be quick."), SECOND],
     [BASE, CALLS, FIRST, SECOND, said("user", NOTE)]),
    ([BASE, CALLS, FIRST, SECOND, said("developer", "Be quick."), said("assistant", "b")],
     [BASE, CALLS, FIRST, SECOND, said("user", NOTE), said("assistant", "b")]),
    # A message made of parts keeps them: there may be a picture among them.
    ([said("user", [{"type": "image_url", "image_url": {"url": "u"}}]),
      said("system", [{"type": "text", "text": "Be quick."}])],
     [said("user", [{"type": "image_url", "image_url": {"url": "u"}},
                    {"type": "text", "text": NOTE}])]),
    # Those that open the conversation become one.
    ([BASE, said("developer", "Be quick."), said("user", "a")],
     [said("system", "You are an agent.\n\nBe quick."), said("user", "a")]),
    ([said("developer", "Be quick."), said("user", "a")],
     [said("system", "Be quick."), said("user", "a")]),
    # An empty one says nothing.
    ([BASE, said("user", "a"), said("system", "")], [BASE, said("user", "a")]),
])
def test_a_later_system_message_becomes_part_of_the_users_turn(before, after):
    copy = json.loads(json.dumps(before))
    assert one_system_first(before) == after
    assert before == copy                       # the caller's list is not touched


@pytest.mark.parametrize("messages", [
    [], [said("user", "a")], [BASE, said("user", "a"), CALLS, FIRST, SECOND],
    # What is no conversation goes on as it is: the model server says what is wrong.
    None, "hello", [BASE, "hello"], [said("system", 5), said("user", "a")],
])
def test_a_conversation_without_a_later_system_message_is_not_changed(messages):
    assert one_system_first(messages) == messages


def test_the_next_request_begins_with_what_the_server_has_cached():
    """A model server keeps what it has read. It helps only when the next request
    of the conversation begins with the same messages."""
    talk = [BASE, said("user", "a"), said("system", "Be quick."), CALLS, FIRST, SECOND,
            said("system", "Be quick."), said("assistant", "b"), said("user", "c"),
            said("assistant", "d")]
    whole = one_system_first(talk)
    for end in (3, 7, 9):                       # where it is the model's turn
        part = one_system_first(talk[:end])
        assert whole[:len(part)] == part


@pytest.mark.parametrize("empty", ["", None, []])
def test_an_earlier_reply_with_nothing_in_it_gets_words(empty):
    """Ministral 3 refuses every request that has an empty reply in it."""
    thought = said("assistant", empty, reasoning_content="Hm.")
    assert name_empty_replies([BASE, said("user", "a"), thought, said("user", "b")]) == [
        BASE, said("user", "a"), {**thought, "content": "(no answer)"}, said("user", "b")]
    # A reply that calls a tool is not empty, and the last one may be continued.
    for untouched in ([CALLS, FIRST, SECOND], [said("user", "a"), said("assistant", empty)],
                      [], None, ["hello", said("user", "a")]):
        assert name_empty_replies(untouched) == untouched


# -- what is changed only after a refusal (Phase 389) ----------------------------

ALTERNATE = "Conversation roles must alternate user/assistant/user/assistant/..."


def llama_3(messages):
    if any(len(m.get("tool_calls") or [1]) != 1 for m in messages):
        return "This model only supports single tool-calls at once!"


def gemma_3(messages):
    talk = messages[1:] if messages[0]["role"] == "system" else messages
    if any((m["role"] == "user") != (at % 2 == 0) for at, m in enumerate(talk)):
        return ALTERNATE


def gemma_2(messages):
    if messages[0]["role"] == "system":
        return "System role not supported"
    return gemma_3(messages)


class Templated(MockModelClient):
    """A model server whose template refuses. `status` and `body` are how
    vLLM, llama.cpp and MLX pass on what the template said."""

    def __init__(self, template, status=400, body='{"error": {"message": "%s"}}'):
        super().__init__(MODEL)
        self.template, self.status, self.body = template, status, body
        self.asked = []

    def _look(self, payload):
        self.asked.append(payload["messages"])
        words = self.template(payload["messages"])
        if words:
            body = self.body % words
            raise ModelClientError(f"model returned {self.status}: {body}",
                                   status=self.status, body=body)

    async def chat_completion(self, port, payload):
        self._look(payload)
        return await super().chat_completion(port, payload)

    async def chat_stream(self, port, payload):
        self._look(payload)
        async for event in super().chat_stream(port, payload):
            yield event

    async def tokenize(self, port, payload):
        self._look(payload)
        return {"count": 7, "source": "test"}


def called(number, content=""):
    return said("assistant", content, tool_calls=[CALLS["tool_calls"][number - 1]])


ASKED = said("user", "a")
BOTH = [BASE, ASKED, {**CALLS, "content": "I look."}, SECOND, FIRST, said("user", "b")]
ONE_BY_ONE = [BASE, ASKED, called(1, "I look."), FIRST, called(2), SECOND, said("user", "b")]


async def ways(fleet, messages):
    """The three ways to a model server, each with its own plan."""
    payload = {"model": MODEL, "messages": messages}
    plan = await fleet.gateway.plan(MODEL)
    yield plan, fleet.gateway.chat_completion(plan, payload)
    plan = await fleet.gateway.plan(MODEL)

    async def whole():
        return [event async for event in fleet.gateway.chat_stream(plan, payload)]
    yield plan, whole()
    plan = await fleet.gateway.plan(MODEL)
    yield plan, fleet.gateway.count_tokens(plan, payload)


def served_by(server):
    fleet = Fleet({})
    fleet.mocks["i-a"] = server
    return fleet


@pytest.mark.parametrize("how", [
    {}, {"status": 500}, {"status": 404, "body": '{"error": "%s"}'}],
    ids=["vllm", "llama.cpp", "mlx"])
@pytest.mark.parametrize("template, before, after", [
    (llama_3, BOTH, ONE_BY_ONE),
    (gemma_2, [BASE, ASKED], [said("user", "You are an agent.\n\na")]),
    (gemma_2, [BASE, ASKED, said("assistant", "b"), said("user", "c"), said("user", "d")],
     [said("user", "You are an agent.\n\na"), said("assistant", "b"), said("user", "c\n\nd")]),
    (gemma_3, [BASE, ASKED, said("user", "b")], [
        said("user", "You are an agent.\n\na\n\nb")]),
    # A picture stays one.
    (gemma_3, [ASKED, said("user", [{"type": "image_url", "image_url": {"url": "u"}}])],
     [said("user", [{"type": "text", "text": "a"},
                    {"type": "image_url", "image_url": {"url": "u"}}])]),
])
async def test_a_refused_conversation_is_sent_as_the_template_takes_it(
        template, before, after, how):
    server = Templated(template, **how)
    copy = json.loads(json.dumps(before))
    async for _, answer in ways(served_by(server), before):
        server.asked.clear()
        assert await answer
        assert server.asked == [before, after]
    assert before == copy


async def test_a_model_that_takes_it_gets_it_unchanged():
    server = Templated(lambda messages: None)
    async for _, answer in ways(served_by(server), BOTH):
        server.asked.clear()
        assert await answer
        assert server.asked == [BOTH]


async def test_what_cannot_be_changed_stays_the_servers_answer():
    """Gemma 3 has no word for a tool's answer. The request goes out once more
    at most, and then the client reads what the template said."""
    server = Templated(gemma_3)
    async for _, answer in ways(served_by(server), [BASE, ASKED, called(1), FIRST]):
        server.asked.clear()
        try:
            assert await answer is None                      # nobody could count
        except RouteError as exc:
            assert exc.status == 400 and ALTERNATE in exc.message
        assert len(server.asked) <= 2


async def test_a_raw_request_is_not_changed():
    server = Templated(gemma_2)
    fleet = served_by(server)
    plan = await fleet.gateway.plan(MODEL)
    plan.as_sent = True
    with pytest.raises(RouteError, match="System role not supported"):
        await fleet.gateway.chat_completion(plan, {"model": MODEL, "messages": [BASE, ASKED]})
    assert server.asked == [[BASE, ASKED]]


async def test_the_form_and_the_size_can_both_be_wrong():
    """Claude Code asks for 32,000 tokens, and the template is asked first."""
    server = Templated(gemma_2)
    fleet = served_by(server)
    words = ("This model's maximum context length is 8192 tokens. However, you requested "
             "40000 tokens (8000 in the messages, 32000 in the completion).")
    server.queue_error(words, status=400, body=json.dumps({"error": {"message": words}}))
    plan = await fleet.gateway.plan(MODEL)
    assert await fleet.gateway.chat_completion(
        plan, {"model": MODEL, "messages": [BASE, ASKED], "max_tokens": 32000})
    assert plan.clamped_max_tokens == 176
    sent = server.requests[-1]["payload"]
    assert (len(server.asked), sent["max_tokens"]) == (3, 176)
    assert sent["messages"] == [said("user", "You are an agent.\n\na")]


async def test_autopilot_and_the_config_writer_get_an_answer_from_gemma_2():
    server = Templated(gemma_2)
    server.queue_reply(content="yes")
    answer = await short_answer(server, 8000, {"model": "m", "messages": [BASE, ASKED]}, 2048)
    assert (answer.text, answer.window_full) == ("yes", False)
    assert server.asked[-1] == [said("user", "You are an agent.\n\na")]


@pytest.mark.parametrize("words", [
    "", "bad top_k", "This model's maximum context length is 8192 tokens.",
    '"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set',
    'can only concatenate str (not "dict") to str', "Unexpected message role."])
def test_other_refusals_have_no_cure(words):
    assert cure_for(words) is None


@pytest.mark.parametrize("messages", [
    [], [ASKED], [BASE, ASKED, called(1), FIRST, said("assistant", "b")],
    # Calls whose answers are missing or are not theirs lose nothing.
    [ASKED, CALLS], [ASKED, CALLS, said("tool", "r", tool_call_id="other")],
])
def test_taking_the_calls_apart_loses_nothing(messages):
    apart = cure_for("only supports single tool-calls at once!")(messages)
    assert [m for m in apart if m["role"] == "tool"] == [
        m for m in messages if m["role"] == "tool"]
    assert [c for m in apart for c in m.get("tool_calls") or []] == [
        c for m in messages for c in m.get("tool_calls") or []]
    if CALLS not in messages:
        assert apart == messages
