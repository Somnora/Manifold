"""Pure: what the chat templates of models take (Phases 387 and 389).

A model server turns the messages of a request into the model's prompt with the
Jinja template from the model's repo, and many templates refuse conversations
that are right for the API: the request is answered with a 400 and the
template's own words. An agent's conversation never recovers from that, because
the message that was refused stays in it.

Two things are done for every model, because they cost nothing: a later system
message goes into the user's turn (`one_system_first`), and a reply without
anything in it gets words (`name_empty_replies`). The rest is done only after a
server has refused (`cure_for`), since other models do better without it.
"""

import hashlib
import re


def _system_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "\n\n".join(part["text"] for part in content or []
                       if isinstance(part, dict) and isinstance(part.get("text"), str))


def _with_note(message: dict, notes: list[str], *, before: bool) -> dict:
    """A user message with `notes` before or after what it says."""
    content = message.get("content")
    if isinstance(content, list):
        parts = [{"type": "text", "text": note} for note in notes]
        return {**message, "content": parts + content if before else content + parts}
    said = [*notes, content] if before else [content, *notes]
    return {**message, "content": "\n\n".join(text for text in said if text)}


def one_system_first(messages):
    """The conversation with one system message at most, and that one first.

    Coding agents say things as the system while a conversation goes on. Many
    chat templates do not take that: Qwen3.5 to 3.8 refuse the request, gpt-oss
    and MiniMax leave the message out without a word (Phase 387). So a later
    one becomes part of the user's turn, at the place where it stood: moved to
    the front it would change the prefix that the server has cached.
    """
    if not isinstance(messages, list) or not all(
            isinstance(m, dict) and isinstance(m.get("content"), (str, list, type(None)))
            for m in messages):
        return messages                         # the model server says what is wrong
    is_system = [m.get("role") in ("system", "developer") for m in messages]
    lead = is_system.index(False) if False in is_system else len(messages)
    out = messages[:lead]
    if lead > 1:
        out = [{"role": "system", "content": "\n\n".join(
            text for text in map(_system_text, out) if text)}]
    elif lead:
        out = [{**out[0], "role": "system"}]
    notes: list[str] = []
    for message, system in zip(messages[lead:], is_system[lead:]):
        role = message.get("role")
        if system:
            text = _system_text(message)
            if text:
                notes.append(f"<system_message>\n{text}\n</system_message>")
                if out and out[-1].get("role") == "user":
                    out[-1] = _with_note(out[-1], notes, before=False)
                    notes = []
            continue
        # The answers to a tool call stay right behind it.
        if notes and role == "user":
            message, notes = _with_note(message, notes, before=True), []
        elif notes and role != "tool":
            out.append(_with_note({"role": "user"}, notes, before=True))
            notes = []
        out.append(message)
    if notes:
        out.append(_with_note({"role": "user"}, notes, before=True))
    return out


NO_ANSWER = "(no answer)"


def name_empty_replies(messages):
    """The conversation with words in every earlier reply of the model.

    A model sometimes ends a reply without an answer and without a call. The
    chat templates of Ministral 3 and Mistral Large 4 refuse every request with
    such a reply in it, so the conversation could never go on (Phase 387). Left
    out, two user messages would follow each other, which others refuse. The
    last message stays as it is: a client may ask to have it continued.
    """
    if not isinstance(messages, list):
        return messages
    return [{**m, "content": NO_ANSWER}
            if isinstance(m, dict) and m.get("role") == "assistant"
            and not m.get("content") and not m.get("tool_calls") else m
            for m in messages[:-1]] + messages[-1:]


_ONE_CALL = re.compile(r"single tool.calls? at once", re.IGNORECASE)
_PLAIN = re.compile(r"system role (is )?not supported|roles must alternate|"
                    r"only user and assistant roles", re.IGNORECASE)
_NINE = re.compile(r"tool call ids? .*length (?:of |>= )?9\b", re.IGNORECASE)


def one_call_at_a_time(messages: list[dict]) -> list[dict]:
    """The conversation as if the model had called one tool after the other.
    Llama 3.1 to 3.3 refuse a reply with two calls in it, also one that they
    wrote themselves."""
    out, at = [], 0
    while at < len(messages):
        message = messages[at]
        at += 1
        calls = message.get("tool_calls") or []
        if len(calls) < 2:
            out.append(message)
            continue
        answers = []
        while at < len(messages) and messages[at].get("role") == "tool":
            answers.append(messages[at])
            at += 1
        for number, call in enumerate(calls):
            # What it thought and said stands in front of the first call.
            said = message if number == 0 else {"role": "assistant", "content": ""}
            out.append({**said, "tool_calls": [call]})
            out += [a for a in answers if a.get("tool_call_id") == call.get("id")]
            answers = [a for a in answers if a.get("tool_call_id") != call.get("id")]
        out += answers
    return out


def _joined(first: dict, second: dict) -> dict:
    """Two messages of one role as one."""
    one, two = first.get("content"), second.get("content")
    if isinstance(one, list) or isinstance(two, list):
        parts = [part for content in (one, two) if content for part in
                 (content if isinstance(content, list) else [{"type": "text", "text": content}])]
        return {**first, "content": parts}
    return {**first, "content": "\n\n".join(text for text in (one, two) if text)}


def users_and_replies_only(messages: list[dict]) -> list[dict]:
    """The conversation as a user and a model that take turns. Gemma 2 knows no
    system role: its makers put such a text in front of the user's first words.
    Gemma 3 refuses two user messages behind each other."""
    out: list[dict] = []
    for message in one_call_at_a_time(messages):
        if message.get("role") == "system":
            message = {"role": "user", "content": message.get("content")}
        if (out and message.get("role") == out[-1].get("role") != "tool"
                and not message.get("tool_calls") and not out[-1].get("tool_calls")):
            out[-1] = _joined(out[-1], message)
        else:
            out.append(message)
    return out


def _nine(call_id: object) -> object:
    if not isinstance(call_id, str) or re.fullmatch(r"[a-zA-Z0-9]{9}", call_id):
        return call_id
    return hashlib.sha256(call_id.encode("utf-8", "surrogatepass")).hexdigest()[:9]


def ids_of_nine(messages: list[dict]) -> list[dict]:
    """The conversation with the ids of its tool calls as Mistral writes them:
    nine letters and digits. Mistral 7B, Nemo and Small of 2024 refuse any other,
    so a conversation that another model began (Phase 584)."""
    out = []
    for message in messages:
        if message.get("tool_calls"):
            message = {**message, "tool_calls": [
                {**call, "id": _nine(call.get("id"))} for call in message["tool_calls"]]}
        if message.get("tool_call_id"):
            message = {**message, "tool_call_id": _nine(message["tool_call_id"])}
        out.append(message)
    return out


def cure_for(refusal: str):
    """What makes a conversation acceptable that a template refused with these
    words, or None: then it is something that we cannot change."""
    if _ONE_CALL.search(refusal):
        return one_call_at_a_time
    if _NINE.search(refusal):
        return ids_of_nine
    if _PLAIN.search(refusal):
        return users_and_replies_only
    return None
