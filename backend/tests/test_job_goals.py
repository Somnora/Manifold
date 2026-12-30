"""Phase 464: the Jobs page lists the bundled jobs by what they are for. One that is
missing there would stand under "More" with its bare name."""

import json
import re
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
SOURCE = (REPO / "dashboard/lib/jobGoals.ts").read_text(encoding="utf-8")


def _names(start: str) -> list[str]:
    block = SOURCE.split(f"const {start}")[1].split("\n};\n")[0]
    return re.findall(r'^\s+"?([a-z][\w-]*)"?: "', block, re.M)


def _templates() -> list[dict]:
    return [yaml.safe_load(p.read_text(encoding="utf-8")) for p in sorted((REPO / "templates").glob("*.yaml"))]


def test_every_bundled_job_has_a_goal_and_a_title():
    listed = _names("GOALS")
    assert sorted(listed) == sorted(t["name"] for t in _templates())
    titles = re.findall(r'^    "[\w-]+": ("[^"]+"),$', SOURCE, re.M)
    assert len({json.loads(t) for t in titles}) == len(listed)


def test_every_title_of_a_field_is_for_one_that_a_job_has():
    fields = {p["name"] for t in _templates() for p in t.get("parameters") or []}
    titled = _names("FIELDS")
    assert titled and set(titled) <= fields


def test_the_fields_say_in_plain_words_what_they_want():
    """Phase 540: "Loopback port of the vllm-serve job", "Must carry no
    credentials" and "agent work (Phase 115)" stood below the fields. The
    templates for a workspace keep their terms: Manifold fills those in."""
    jargon = re.compile(r"Phase \d|[Ll]oopback|credentials|auto-discover|enqueue|"
                        r"persistent|\bN steps|Max |dialled|[Ss]hard ")
    assert [f"{t['name']}: {p['name']}: {p['description']}"
            for t in _templates() if t.get("network") != "mesh"
            for p in t.get("parameters") or []
            if jargon.search(p["description"])] == []
