"""YAML files that people write: what in them has no effect (Phase 193).

YAML keeps the last of two keys with one name and says nothing. A reader that
asks for the keys it knows says nothing about the others either: with
`max_hourly_spend: 2` in config.yaml, the limit was the default of 4 dollars.
And a value can be there and mean nothing, or the opposite (`Section`).
"""

from __future__ import annotations

import math

import yaml


def read_yaml(text: str) -> tuple[object, list[str]]:
    """What the text holds, and the keys whose value is lost because the same
    key stands again further down: "telemetry (line 370)"."""
    loader = _Loader(text)
    try:
        return loader.get_single_data(), loader.lost
    finally:
        loader.dispose()


def as_written(text: str):
    """What the text holds, with every value as the text that stands there:
    `012` is "012" and not 10, `yes` is "yes" and not true."""
    return yaml.load(text, Loader=yaml.BaseLoader)      # makes nothing but texts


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


# 31 years in seconds, and the largest count that a float holds exactly.
MOST = {float: 1e9, int: 2 ** 53}
YES_OR_NO = {"true": True, "yes": True, "on": True, "1": True,
             "false": False, "no": False, "off": False, "0": False}


def yes_or_no(value) -> bool | None:
    """None: it is neither. For bool(), every text is true, "false" too."""
    return value if isinstance(value, bool) else YES_OR_NO.get(str(value).strip().lower())


class Section:
    """One section of config.yaml, read value by value (Phase 195). What makes
    no sense never stops the start, because a backend that is not there cannot
    end a machine that bills: the default counts, and `wrong` says so.

    float() and bool() alone did both kinds of harm. `max_hourly_spend_usd:
    four` stopped the start with an error that named no setting, `.nan` was a
    limit that nothing is above, and "false" in quotes is a text, which is
    true: allow_plaintext_lan was on for somebody who had written it off."""

    def __init__(self, raw: Asked, name: str, wrong: list[str]):
        self.name, self.wrong = name, wrong
        values = raw.get(name)
        # A section with every line below it commented out is no mistake.
        self.values = values if isinstance(values, Asked) else Asked({})
        if values is not None and not isinstance(values, Asked):
            wrong.append(f"{name}: {shown(values)} is not a section with settings")

    def _say(self, key: str, problem: str, counts) -> None:
        if counts is None or isinstance(counts, bool):
            counts = "the default" if counts is None else str(counts).lower()
        self.wrong.append(f"{self.name}.{key}: {problem}, so {counts} counts")

    def _left_empty(self, key: str, default) -> bool:
        """Whether there is nothing to read. A limit or a switch that stands
        there without a value is worth a word; one that is not there is not."""
        if self.values.get(key) is not None:
            return False
        if key in self.values and default is not None:
            self._say(key, "nothing is written there", default)
        return True

    def number(self, key: str, default, cast=float, least=0):
        """`least` is where a smaller number would do harm: a loop that waits
        0 seconds never rests. `.inf` is how a person writes "no limit". It
        becomes the most that the code can work with: a date cannot be
        infinitely far away."""
        counts = default if default is None else cast(default)
        if self._left_empty(key, default):
            return counts
        value = self.values[key]
        try:
            number = math.nan if isinstance(value, bool) else float(value)
        except (TypeError, ValueError, OverflowError):      # a 400-digit integer
            number = math.nan
        if math.isnan(number):
            self._say(key, f"{shown(value)} is not a number", default)
            return counts
        if number < least:
            self._say(key, f"{shown(value)} is below {least}", least)
            return cast(least)
        number = min(number, MOST[cast])
        if cast(number) != number:
            self._say(key, f"{shown(value)} is not a whole number", cast(number))
        return cast(number)

    def whole(self, key: str, default, least=0):
        return self.number(key, default, int, least)

    def yes(self, key: str, default: bool, *, unclear: bool | None = None,
            strict: bool = False) -> bool:
        """`unclear` is what counts when nobody can tell what was meant, where
        that is not the default: a door that somebody wrote about stays shut.
        `strict` is for a switch that a typo must not flip: only what YAML
        itself reads as true or false counts."""
        unclear = default if unclear is None else unclear
        if self._left_empty(key, unclear):
            return unclear if key in self.values else default
        value = self.values[key]
        meant = yes_or_no(value) if isinstance(value, bool) or not strict else None
        if meant is None:
            self._say(key, f"{shown(value)} is not " + (
                "true or false without quotes" if strict else "true or false"), unclear)
            return unclear
        return meant

    def text(self, key: str, default: str = "") -> str:
        """Nothing behind the colon is the default, and not the text "None"."""
        value = self.values.get(key)
        if isinstance(value, (dict, list)):
            self._say(key, f"{shown(value)} is not a text", repr(default))
            return default
        return default if value is None else str(value)

    def names(self, key: str) -> tuple[str, ...]:
        """A list of names. One name without the brackets is a list of one,
        and not of its letters."""
        return tuple(str(entry) for entry in self._list(
            key, lambda entry: not isinstance(entry, (dict, list)), "a name"))

    def entries(self, key: str) -> list[Asked]:
        """A list whose entries have settings of their own."""
        return self._list(key, lambda entry: isinstance(entry, Asked),
                          "an entry with settings of its own")

    def _list(self, key: str, fits, kind: str) -> list:
        value = self.values.get(key)
        found = value if isinstance(value, list) else [] if value is None else [value]
        self.wrong += [f"{self.name}.{key}: {shown(entry)} is not {kind}"
                       for entry in found if not fits(entry)]
        return [entry for entry in found if fits(entry)]


def shown(value) -> str:
    said = repr(value)
    return said if len(said) <= 60 else said[:57] + "..."
