"""A job can be copied, changed and saved (Phase 657). The button for it opened the config
of one run, with the filesystem's path in it, and no bundled job's could be saved."""

import difflib
import re

import pytest
import yaml

from app.template_copy import free_name, original_of, own_copy
from app.templates import TemplateError, parse_template
from tests.test_no_machine_without_the_files import TEMPLATES
from tests.test_template_values import REPO

FOLDER = REPO / "templates"
VALUES = {"string": "it's: \"a\" # \u00e9\nb", "integer": 7, "number": 0.25, "boolean": True}


def text_of(name: str) -> str:
    return (FOLDER / f"{name}.yaml").read_text(encoding="utf-8")


def changed(before: str, after: str) -> list[str]:
    return [line for line in difflib.ndiff(before.splitlines(), after.splitlines())
            if line[0] in "+-"]


def saved(text: str, role="admin"):
    return parse_template(text, source="custom", author_role=role)


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_a_copy_of_each_job_can_be_saved_and_does_the_same(name):
    template = TEMPLATES[name]
    own, text = own_copy(template, text_of(name), TEMPLATES, {})
    assert own == f"my-{name}"
    copy = saved(text)
    assert copy.name == own and copy.parameters == template.parameters
    assert changed(text_of(name), text) == [f"- name: {name}", f"+ name: {own}"]
    assert original_of(copy, TEMPLATES.values()) == name


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_what_was_filled_in_becomes_the_default(name):
    """In each field of each job, and nothing else in the file is touched."""
    template = TEMPLATES[name]
    values = {}
    by_manifold = template.cluster.facts.values() if template.cluster else ()
    for p in template.parameters:
        if p.name in by_manifold:       # which node it is, and that stays as it is
            values[p.name] = p.default
            continue
        value = VALUES[p.type]
        if p.type == "boolean":
            value = not p.default
        if p.choices:
            value = next(c for c in p.choices if c != p.default)
        elif p.type in ("integer", "number") and (p.min, p.max) != (None, None):
            value = next((v for v in (p.min, p.max) if v not in (None, p.default)), p.default)
        elif p.arg_allowlist:
            value = "--a b"
        values[p.name] = value
        if value is None:
            value = VALUES[p.type]
    text = own_copy(template, text_of(name), TEMPLATES, values)[1]
    copy = saved(text)
    assert {p.name: p.default for p in copy.parameters} == {
        name: value for name, value in values.items()}
    assert not any(p.required for p in copy.parameters)
    lines = changed(text_of(name), text)
    assert all(line[2:].strip().startswith(("name:", "default:", "- name:", "- {", "{"))
               or line.startswith("-") for line in lines), lines
    # The comments of the file are all there.
    assert [x for x in text.splitlines() if x.lstrip().startswith("#")] == [
        x for x in text_of(name).splitlines() if x.lstrip().startswith("#")]
    assert original_of(copy, TEMPLATES.values()) == name


def test_only_what_differs_from_the_default_is_written():
    template = TEMPLATES["axolotl-finetune"]
    text = own_copy(template, text_of(template.name), TEMPLATES,
                    {"config_path": "a.yaml", "output_dir": "lora-out"})[1]
    assert changed(text_of(template.name), text) == [
        "- name: axolotl-finetune", "+ name: my-axolotl-finetune", "+     default: a.yaml"]
    assert own_copy(template, text_of(template.name), TEMPLATES, {"config_path": ""})[1] == (
        text_of(template.name).replace("name: axolotl", "name: my-axolotl", 1))


def test_a_copy_that_is_given_the_token():
    template = TEMPLATES["axolotl-finetune"]
    text = own_copy(template, text_of(template.name), TEMPLATES, {}, with_token=True)[1]
    assert saved(text).secret_env == ("HF_TOKEN",)
    assert text.endswith("\nsecret_env: [HF_TOKEN]\n")
    with pytest.raises(TemplateError, match="only an admin may save"):
        saved(text, "operator")
    assert original_of(saved(text), TEMPLATES.values()) == template.name
    # One that has it already stays as it is, and one with another secret keeps that.
    vllm = TEMPLATES["vllm-serve"]
    assert own_copy(vllm, text_of(vllm.name), TEMPLATES, {}, True)[1].count("secret_env:") == (
        text_of(vllm.name).count("secret_env:"))
    ray = TEMPLATES["ray-cluster"]
    both = own_copy(ray, text_of(ray.name), TEMPLATES, {}, True)[1]
    assert saved(both).secret_env == ("RAY_AUTH_TOKEN", "HF_TOKEN")


OWN = """\
# mine
name: "mine" # its name
description: x
image: ubuntu:24.04
command: bash -c 'echo "$1"' a {{a}} {{b}} {{c}} {{d}}
parameters:
- {name: a, type: string, description: A}
- {type: integer, default: 3, name: b, description: B}
- name: c   # a comment
  type: string
  description: C
- type: string
  description: D
  default:
    |
    two
    lines
  name: d
volumes: []
"""


def test_a_file_that_somebody_else_wrote():
    template = saved(OWN)
    name, text = own_copy(template, OWN, {"mine", "my-mine"},
                          {"a": "1, 2", "b": "4", "c": "x y", "d": "z"})
    assert name == "my-mine-2"
    assert [(p.name, p.default) for p in saved(text).parameters] == [
        ("a", "1, 2"), ("b", 4), ("c", "x y"), ("d", "z")]
    assert "# mine\n" in text and "# its name" in text and "# a comment" in text
    # Written in a way that is not known here, or not there at all.
    for odd in ("{" + "name: mine}", "a: [", "", None, OWN.replace('"mine"', "other") * 2):
        name, text = own_copy(template, odd, (), {"a": "1"})
        assert saved(text).parameters[0].default == "1" and saved(text).name == "my-mine"


def test_a_free_name():
    assert free_name("x", ()) == "my-x"
    assert free_name("x", {"my-x"}) == "my-x-2"
    assert free_name("x", {"my-x", "my-x-2"}) == "my-x-3"
    assert free_name("my-x", {"my-x"}) == "my-x-2"
    assert free_name("my-x-2", {"my-x", "my-x-2"}) == "my-x-3"


def test_what_is_no_copy_any_more():
    template = TEMPLATES["lora-merge"]
    text = own_copy(template, text_of("lora-merge"), TEMPLATES, {})[1]
    other = yaml.safe_load(text)
    other["image"] = "ubuntu:24.04"
    assert original_of(saved(yaml.safe_dump(other)), TEMPLATES.values()) == "lora-merge"
    other["command"] += " --more"
    assert original_of(saved(yaml.safe_dump(other)), TEMPLATES.values()) is None


def test_over_http(client):
    answer = client.post("/templates/gpu-smoke/copy", json={"parameters": {}})
    assert answer.status_code == 200
    copy = answer.json()
    assert copy["name"] == "my-gpu-smoke"
    assert client.post("/templates/custom", json={"yaml": copy["yaml"]}).status_code == 201
    listed = {t["name"]: t for t in client.get("/templates").json()["templates"]}
    assert listed["my-gpu-smoke"]["copy_of"] == "gpu-smoke"
    assert "copy_of" not in listed["gpu-smoke"]
    again = client.post("/templates/my-gpu-smoke/copy", json={}).json()
    assert again["name"] == "my-gpu-smoke-2"
    assert client.post("/templates/nothing/copy", json={}).status_code == 404
    wrong = client.post("/templates/vllm-serve/copy", json={"parameters": {"port": "x"}})
    assert (wrong.status_code, wrong.json()["detail"]) == (
        422, "No copy was made: port must be integer, got 'x'")
    unfit = client.post("/templates/llm-synthesize/copy", json={
        "parameters": {"output_format": "nope"}})
    assert unfit.status_code == 422 and "output_format" in unfit.json()["detail"]
    client.delete("/templates/custom/my-gpu-smoke")


def test_one_that_stands_in_for_a_bundled_job_is_still_its_copy(client):
    text = text_of("gpu-smoke").replace("description: ", "description: Mine. ", 1)
    assert client.post("/templates/custom", json={"yaml": text}).status_code == 201
    listed = {t["name"]: t for t in client.get("/templates").json()["templates"]}
    assert listed["gpu-smoke"]["custom"] and listed["gpu-smoke"]["copy_of"] == "gpu-smoke"
    client.delete("/templates/custom/gpu-smoke")


async def test_the_page_knows_the_refusal_that_a_copy_helps_with():
    from app.needs_models import why_refused

    async def gated(ref, token):
        return {"gated": True, "refused": f"{ref} is gated"}
    said = await why_refused(gated, TEMPLATES["axolotl-finetune"], "org/m", "")
    words = re.search(r'NO_TOKEN = "(.+)";', (REPO / "dashboard/lib/jobGoals.ts").read_text(
        encoding="utf-8"))[1]
    assert words in said
    assert words not in await why_refused(gated, TEMPLATES["vllm-serve"], "org/m", "")
