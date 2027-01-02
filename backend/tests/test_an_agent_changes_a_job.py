"""An agent copies a job that is nearly right and names the places to change (Phase 672).

It had the whole template written anew for that: up to 31,000 characters, most of them a
program that stays as it is."""

import json

import pytest

from app import mcp_server
from app.template_copy import with_changes
from app.templates import TemplateError, parse_template
from tests.test_a_copy_that_can_be_saved import changed, text_of
from tests.test_files import mcp_wired_client  # noqa: F401

IMAGE = "image: nvidia/cuda:12.4.1-base-ubuntu22.04"


def image_of(name: str) -> str:
    return next(line for line in text_of(name).splitlines() if line.startswith("image:"))


async def listed(name: str) -> dict:
    return (await mcp_server.list_templates(name=name))["template"]


async def test_a_copy_is_shown_and_nothing_is_saved(mcp_wired_client):  # noqa: F811
    copy = await mcp_server.save_template(copy_of="gpu-smoke")
    assert copy["saved"] is False and copy["name"] == "my-gpu-smoke"
    assert parse_template(copy["yaml"]).name == "my-gpu-smoke"
    assert "error" in await mcp_server.list_templates(name="my-gpu-smoke")


async def test_only_the_named_places_are_different(mcp_wired_client):  # noqa: F811
    old = image_of("whisper-batch")
    answer = await mcp_server.save_template(copy_of="whisper-batch", changes={old: IMAGE})
    assert answer["saved"] is True and answer["name"] == "my-whisper-batch"
    own = await listed("my-whisper-batch")
    assert own["image"] == IMAGE.removeprefix("image: ") and own["custom"] is True
    assert changed(text_of("whisper-batch"), own["yaml"]) == [
        "- name: whisper-batch", "+ name: my-whisper-batch", "+ based_on: whisper-batch",
        f"- {old}", f"+ {IMAGE}"]
    # The answer says what the job takes, not the program that the agent has just sent.
    assert "env" not in answer and len(json.dumps(answer)) < 2_000


async def test_a_place_that_is_not_clear_changes_nothing(mcp_wired_client):  # noqa: F811
    for old, why in (("no such line", "'no such line' is not in it"),
                     ("name:", "times: give more of the text around it"), (" ", "'' is not in it")):
        answer = await mcp_server.save_template(copy_of="whisper-batch", changes={old: "x"})
        assert answer["error"].startswith("No copy was made: ") and why in answer["error"]
    assert "error" in await mcp_server.list_templates(name="my-whisper-batch")


async def test_a_change_gets_no_powers(mcp_wired_client):  # noqa: F811
    """What is saved goes through the same check as a template written by hand."""
    text = text_of("whisper-batch")
    mount = next(line for line in text.splitlines() if "{persistent}" in line and "#" not in line)
    answer = await mcp_server.save_template(
        copy_of="whisper-batch", changes={mount: mount.replace("{persistent}", "/etc")})
    assert answer["error"].startswith("template rejected: ")
    assert "error" in await mcp_server.list_templates(name="my-whisper-batch")


async def test_what_is_asked_has_to_be_clear(mcp_wired_client):  # noqa: F811
    for asked in ({}, {"yaml_text": text_of("gpu-smoke"), "copy_of": "gpu-smoke"},
                  {"yaml_text": text_of("gpu-smoke"), "changes": {"a": "b"}}):
        assert (await mcp_server.save_template(**asked))["error"].startswith("Nothing was saved.")
    assert "Unknown template" in (await mcp_server.save_template(copy_of="nope"))["error"]


async def test_a_whole_text_is_saved_as_before(mcp_wired_client):  # noqa: F811
    text = text_of("gpu-smoke").replace("name: gpu-smoke", "name: mine", 1)
    assert (await mcp_server.save_template(text))["name"] == "mine"
    assert (await listed("mine"))["custom"] is True


def test_changes_come_one_after_the_other():
    assert with_changes("a: 1\nb: 2\n", {"a: 1": "a: 3", "a: 3\nb": "c"}) == "c: 2\n"
    with pytest.raises(TemplateError, match="'a: 1' is in it 2 times"):
        with_changes("a: 1\na: 1\n", {"a: 1": "a: 2"})
