"""A job's template as the beginning of one's own (Phase 657): its file under a free name,
with the comments in it, and what somebody filled in as the defaults of its fields."""

from __future__ import annotations

import json
import re
from dataclasses import replace

import yaml

from .run_capsules import template_spec_yaml
from .templates import (SECRET_ENV_AUTHOR_ROLE, JobTemplate, TemplateError, parse_template,
                        read_value)

TOKEN = "HF_TOKEN"


def free_name(name: str, taken) -> str:
    """"my-vllm-serve", then "my-vllm-serve-2"."""
    own = name if name.startswith("my-") else f"my-{name}"
    stem, number = re.sub(r"-\d+$", "", own) if own in taken else own, 1
    while own in taken:
        number += 1
        own = f"{stem}-{number}"
    return own


def own_copy(template: JobTemplate, text: str | None, taken, bundled, values: dict,
             with_token: bool = False) -> tuple[str, str]:
    """(name, YAML) of a copy that can be saved as it is. `text` is the template's own
    file, None when there is none. `values` become defaults; an empty one counts as not
    filled in. `with_token`: what it runs is given the HuggingFace token, which only an
    admin may save. `bundled`: the names of the jobs that come with Manifold; a copy of
    one says so (Phase 658). Raises TemplateError with what cannot be a default."""
    defaults = _typed(template, values)
    wanted = replace(
        template, name=free_name(template.name, taken),
        based_on=template.original if template.original in bundled else "",
        parameters=[replace(p, default=defaults.get(p.name, p.default))
                    for p in template.parameters],
        secret_env=tuple(dict.fromkeys((*template.secret_env, *[TOKEN] * with_token))))
    spec = template_spec_yaml(wanted)
    parsed = parse_template(spec, author_role=SECRET_ENV_AUTHOR_ROLE)    # says what is wrong
    try:
        copy = _edited(text or "", wanted, defaults)
        if parse_template(copy, author_role=SECRET_ENV_AUTHOR_ROLE) == parsed:
            return wanted.name, copy
    except (TemplateError, yaml.YAMLError, LookupError, ValueError, AttributeError, TypeError):
        pass                                # written in a way that is not known here
    return wanted.name, spec


def with_changes(text: str, changes: dict[str, str]) -> str:
    """The text with each of these places written anew, one after the other. A place that
    is not there, or there more than once, is refused: nobody would see which one it was."""
    for old, new in changes.items():
        found = text.count(old) if old.strip() else 0
        if found != 1:
            first = old.strip().split("\n")[0][:80]
            raise TemplateError(
                f"{first!r} is not in it" if not found else
                f"{first!r} is in it {found} times: give more of the text around it")
        text = text.replace(old, new)
    return text


def _typed(template: JobTemplate, values: dict) -> dict:
    """The values that are no default yet."""
    defaults = {}
    for p in template.parameters:
        raw = values.get(p.name)
        if raw is None or raw == "":
            continue
        try:
            value = read_value(p.type, raw)
        except (TypeError, ValueError, OverflowError):
            raise TemplateError(f"{p.name} must be {p.type}, got {raw!r}") from None
        if p.required or value != p.default:
            defaults[p.name] = value
    return defaults


def _edited(text: str, wanted: JobTemplate, defaults: dict) -> str:
    """The file with only these places changed."""
    root = yaml.compose(text, Loader=yaml.SafeLoader)
    top = _fields(root)
    edits = [_instead(text, top["name"][1], wanted.name)]
    if wanted.based_on and "based_on" not in top:
        at = top["name"][1].end_mark.index
        edits.append((at, at, f"\nbased_on: {wanted.based_on}"))
    for node in top["parameters"][1].value if "parameters" in top else ():
        fields = _fields(node)
        key, name = fields["name"]
        if name.value not in defaults:
            continue
        value = defaults[name.value]
        if "default" in fields:
            edits.append(_instead(text, fields["default"][1], value))
        else:
            at = name.end_mark.index
            before = ", " if node.flow_style else "\n" + " " * key.start_mark.column
            edits.append((at, at, f"{before}default: {_scalar(value)}"))
    secrets = f"[{', '.join(wanted.secret_env)}]"
    if "secret_env" in top and secrets != text[slice(*_span(top["secret_env"][1]))]:
        edits.append(_instead(text, top["secret_env"][1], None, secrets))
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    if wanted.secret_env and "secret_env" not in top:
        text = (f"{text.rstrip()}\n\n# What it runs is given these. Only an admin can save that.\n"
                f"secret_env: {secrets}\n")
    return text


def _fields(node) -> dict:
    return {key.value: (key, value) for key, value in node.value}


def _span(node) -> tuple[int, int]:
    return node.start_mark.index, node.end_mark.index


def _instead(text: str, node, value, written: str = "") -> tuple[int, int, str]:
    start, end = _span(node)
    new = written or _scalar(value)
    # A block ends behind its last line, and an empty value stands right behind the colon.
    return start, end, (" " * (text[start - 1] == ":") + new
                        + "\n" * (text[start:end].endswith("\n")))


def _scalar(value) -> str:
    if not isinstance(value, str):
        return json.dumps(value)
    if re.fullmatch(r"[A-Za-z][\w./-]*", value) and yaml.safe_load(value) == value:
        return value
    return yaml.safe_dump(value, default_style='"', allow_unicode=True,
                          width=float("inf")).rstrip("\n")
