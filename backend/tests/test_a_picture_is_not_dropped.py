"""Phase 462: a command-line model (`cli:claude`) gets text alone. A picture that
was sent with it vanished, and the model answered as if there had been none."""

import pytest

from app.brains import _flatten_messages

PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}


def test_the_model_is_told_that_there_was_a_picture():
    prompt = _flatten_messages([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "What is on it?"}, PICTURE]}])
    assert prompt.startswith("[system]\nBe brief.\n\n[user]\nWhat is on it? [a picture was sent here.")
    assert "QUJD" not in prompt


@pytest.mark.parametrize("part, name", [
    ({"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}}, "a sound recording"),
    ({"type": "file", "file": {"filename": "a.pdf"}}, "a file"),
    ({"type": "something_new"}, "an attachment"),
])
def test_and_so_with_everything_else_that_is_no_text(part, name):
    assert f"[{name} was sent here." in _flatten_messages([{"role": "user", "content": [part]}])


def test_text_alone_stays_as_it_is():
    parts = [{"type": "text", "text": "one"}, {"type": "text", "text": "two"}]
    assert _flatten_messages([{"role": "user", "content": parts}]) == "[user]\none two"
    assert _flatten_messages([{"role": "assistant", "content": "three"}]) == "[assistant]\nthree"


def test_claude_codes_picture_gets_there_as_a_word():
    """The way of a real one: Anthropic's form, then the gateway's, then the prompt."""
    from app.gateway_anthropic import _image_part
    part = _image_part({"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": "QUJD"}}, "messages[0]")
    assert "[a picture was sent here." in _flatten_messages([{"role": "user", "content": [part]}])
