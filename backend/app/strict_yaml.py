"""YAML files that people write: what in them has no effect (Phase 193).

YAML keeps the last of two keys with one name and says nothing. A reader that
asks for the keys it knows says nothing about the others either: with
`max_hourly_spend: 2` in config.yaml, the limit was the default of 4 dollars.
"""

from __future__ import annotations

import yaml


def read_yaml(text: str) -> tuple[object, list[str]]:
    """What the text holds, and the keys whose value is lost because the same
    key stands again further down: "telemetry (line 370)"."""
    loader = _Loader(text)
    try:
        return loader.get_single_data(), loader.lost
    finally:
        loader.dispose()


class _Loader(yaml.SafeLoader):
    def __init__(self, text: str):
        super().__init__(text)
        self.lost: list[str] = []

    def construct_mapping(self, node, deep=False):
        seen: dict[str, tuple] = {}
        for key, value in node.value:
            if not isinstance(key, yaml.ScalarNode) or key.value == "<<":
                continue
            before = seen.get(key.value)
            if before and _loses(before[1], value):
                self.lost.append(f"{key.value} (line {before[0].start_mark.line + 1})")
            seen[key.value] = key, value
        return super().construct_mapping(node, deep=deep)


def _loses(first, last) -> bool:
    """Whether something in the first value is not in the last one. Two
    sections that say the same lose nothing."""
    if isinstance(first, yaml.MappingNode) and isinstance(last, yaml.MappingNode):
        kept = [(yaml.serialize(key), yaml.serialize(value)) for key, value in last.value]
        return any((yaml.serialize(key), yaml.serialize(value)) not in kept
                   for key, value in first.value)
    return yaml.serialize(first) != yaml.serialize(last)


class Asked(dict):
    """A mapping that remembers which of its keys somebody asked for. A list of
    the known keys would have to be kept beside the code that reads them."""

    def __init__(self, data: dict):
        super().__init__({key: _asked(value) for key, value in data.items()})
        self.known: set = set()

    def get(self, key, default=None):
        self.known.add(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self.known.add(key)
        return super().__getitem__(key)

    def items(self):
        self.known.update(self)
        return super().items()


def _asked(value):
    if isinstance(value, dict):
        return Asked(value)
    return [_asked(entry) for entry in value] if isinstance(value, list) else value


def never_asked(value, where: str = "") -> list[str]:
    """The keys that nobody asked for: "guardrails.max_hourly_spend"."""
    if isinstance(value, list):
        return [name for entry in value for name in never_asked(entry, where)]
    if not isinstance(value, Asked):
        return []
    names = []
    for key, inner in dict.items(value):
        name = f"{where}{key}"
        names += (never_asked(inner, f"{name}.") if key in value.known else [name])
    return names
