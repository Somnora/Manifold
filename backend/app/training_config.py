"""Pure: why an Axolotl training could only fail, read from its config and from the first
rows of its datasets (Phase 656). Axolotl says all of this too, but after the machine has
booted and the largest of our images has been downloaded.

Only what Axolotl certainly refuses counts (its schemas/validation.py,
prompt_strategies/chat_template.py and prompt_tokenizers.py). Whoever is asked for a file
may have no answer: then nothing is said about it.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

import yaml

from . import needs_files
from .templates import JobTemplate

ROWS = 50               # so many rows of a dataset are looked at
NAMES = 10              # so many of their fields are named
# The fields that each row needs, where the config does not name others.
ROW_NEEDS = {"chat_template": ("messages",), "alpaca": ("instruction", "output"),
             "completion": ("text",)}


def trains(template: JobTemplate) -> bool:
    """Whether its config is Axolotl's. Also of a copy that somebody made of the job."""
    return any("axolotl.cli.train" in text
               for text in (template.command, *template.env.values()))


def wrong(config: str, text: str | None, template: JobTemplate) -> str | None:
    """What is wrong with the config itself, as sentences. `config` is the name of the
    file and `text` what is in it, None when nobody knows."""
    if not text or not text.strip() or _cut(text) or not trains(template):
        return None
    try:
        settings = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return f"{config} is no YAML that can be read" + _where(exc)
    except (ValueError, RecursionError):
        return None
    why = _settings_wrong(settings)
    return why and f"{config} {why}"


async def misfit(config: str, text: str | None, template: JobTemplate,
                 read: Callable[[str], Awaitable[str | None]]) -> str | None:
    """Why a config with nothing `wrong` in it reads nothing from its datasets.
    `read(path)` gives the first rows of a file (more than ROWS, or as much as
    needs_files.CONFIG_BYTES), by its path below the root of the filesystem, or None."""
    if not text or not trains(template):
        return None
    try:
        settings = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError, RecursionError):
        return None
    if not isinstance(settings, dict) or any(settings.get(key) for key in (
            "rl", "reward_model", "process_reward_model", "skip_prepare_dataset")):
        return None                                 # other rows, or rows left as they are
    datasets = settings.get("datasets")
    for dataset in datasets if isinstance(datasets, list) else ():
        if not isinstance(dataset, dict) or dataset.get("input_transform"):
            continue
        for path in needs_files.on_filesystem(str(dataset.get("path") or ""), template):
            if path.endswith((".jsonl", ".json")) and (
                    why := _rows_wrong(dataset, await read(path))):
                return f"{config} does not fit {path}: {why}"
    return None


def _where(exc: yaml.YAMLError) -> str:
    mark, problem = getattr(exc, "problem_mark", None), getattr(exc, "problem", None)
    return (f": line {mark.line + 1}: {problem}." if mark and problem else ".")


def _cut(text: str) -> bool:
    return len(text.encode("utf-8", "replace")) >= needs_files.CONFIG_BYTES


def _settings_wrong(settings) -> str | None:
    if not isinstance(settings, dict):
        return "holds no settings. Each line of a training's config is a name and a value."
    if not settings.get("base_model"):
        return "names no base_model, which is the model to train."
    if settings.get("datasets") is None and settings.get("pretraining_dataset") is None:
        return "names no datasets, so there is nothing to train on."
    datasets = settings.get("datasets")
    for dataset in datasets if isinstance(datasets, list) else ():
        kind = dataset.get("type") if isinstance(dataset, dict) else None
        if isinstance(kind, str) and kind.startswith("sharegpt"):
            return (f"has type: {kind}, which Axolotl no longer takes. Write type: "
                    f"chat_template, field_messages: conversations and "
                    f"message_property_mappings: {{role: from, content: value}}.")
    return None


def _rows_wrong(dataset: dict, text: str | None) -> str | None:
    """Why this dataset of a config reads nothing from these rows."""
    kind = dataset.get("type")
    needs = ROW_NEEDS.get(kind) if isinstance(kind, str) else None
    if text is None or needs is None:
        return None
    lines = text.splitlines()
    if _cut(text):
        lines.pop()                                 # only a part of that row is there
    elif not text.strip():
        return "that file is empty."
    lines = [line for line in lines if line.strip()]
    try:
        rows = [json.loads(line) for line in lines[:ROWS]]
    except ValueError:
        return None                                 # one JSON list, or nothing we can read
    if not rows or not all(isinstance(row, dict) for row in rows):
        return None
    own = {"chat_template": "field_messages", "completion": "field"}.get(kind)
    needs = (str(dataset.get(own) or needs[0]),) if own else needs
    missing = [name for name in needs if all(row.get(name) is None for row in rows)]
    some = f"first {ROWS}" if len(lines) > ROWS or _cut(text) else str(len(rows))
    if missing:
        there = list(dict.fromkeys(name for row in rows for name in row))
        which = "its only row has no" if some == "1" else f"none of its {some} rows has"
        return (f"{which} {' or '.join(missing)}, which type: {kind} "
                f"reads. {'It has' if some == '1' else 'They have'} {_listed(there)}.{_instead(kind, rows[0])}")
    return _turns_wrong(dataset, rows, needs[0]) if kind == "chat_template" else None


def _listed(names: list[str]) -> str:
    more = len(names) - NAMES
    return (", ".join(name[:40] for name in names[:NAMES]) + (f" and {more} more" if more > 0
                                                              else "")) or "no fields"


def _instead(kind: str, row: dict) -> str:
    """What to write so that the config reads such rows."""
    if kind != "chat_template" and isinstance(row.get("messages"), list):
        return " With type: chat_template it reads messages."
    if kind == "chat_template" and isinstance(chat := row.get("conversations"), list):
        turn = chat[0] if chat and isinstance(chat[0], dict) else {}
        return (" Add field_messages: conversations to that dataset"
                + (" and message_property_mappings: {role: from, content: value}"
                   if {"from", "value"} <= turn.keys() else "") + ".")
    if kind != "alpaca" and row.get("instruction") and row.get("output") is not None:
        return " With type: alpaca it reads instruction, input and output."
    return ""


def _turns_wrong(dataset: dict, rows: list[dict], field: str) -> str | None:
    """A chat whose turns have other names than the config reads. Axolotl leaves out what
    it does not find, so the model would learn empty turns, if anything."""
    named = dataset.get("message_property_mappings")
    named = named if isinstance(named, dict) else {}
    reads = [str(named.get(key) or dataset.get(f"message_field_{key}") or key)
             for key in ("role", "content")]
    turns = [turn for row in rows if isinstance(row[field] if field in row else None, list)
             for turn in row[field]]
    if not turns or not all(isinstance(turn, dict) for turn in turns):
        return None
    missing = [name for name in reads if all(turn.get(name) is None for turn in turns)]
    if not missing:
        return None
    there = list(dict.fromkeys(name for turn in turns for name in turn))
    return (f"no turn of the chats in {field} has {' or '.join(missing)}, which the config "
            f"reads. They have {_listed(there)}."
            + (" Add message_property_mappings: {role: from, content: value} to that dataset."
               if {"from", "value"} <= set(there) else ""))
