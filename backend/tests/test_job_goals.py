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


def _next() -> dict:
    source = (REPO / "dashboard/lib/nextJobs.ts").read_text(encoding="utf-8")
    return json.loads(source.split("NextStep[] }> = ")[1].split("\n};\n")[0] + "}")


def test_the_button_for_the_next_job_fills_in_fields_that_it_has():
    """Phase 619: the card of a finished job leads to the next one."""
    fields = {t["name"]: {p["name"] for p in t.get("parameters") or []} for t in _templates()}
    for job, after in _next().items():
        assert after["named"] in fields[job], job
        for step in after["steps"]:
            assert step.get("job") or step.get("pulls"), step
            assert set(step.get("fills") or {}) <= fields.get(step.get("job"), set()), step
            assert step.get("when", after["named"]) in fields[job], step


def test_the_next_job_is_given_the_name_that_the_last_one_wrote():
    """Such a name is written once more in the page: a job that is changed to write
    something else has to fail here, not on a machine that costs money."""
    wrote = {
        "llm-synthesize": 'f"/data/synthesized/{out_name}.jsonl"',
        "llm-judge": 'f"/data/synthesized/kept-{stem}.jsonl"',
        "axolotl-finetune": 'out = os.path.normpath("/data/output/" + sys.argv[2])',
        "lora-merge": 'out = "/data/models/" + sys.argv[2]',
        "gguf-quantize": 'final="/data/models/$out.gguf"',
    }
    after = _next()
    assert set(after) == set(wrote)
    missing = [job for job, line in wrote.items()
               if line not in (REPO / f"templates/{job}.yaml").read_text(encoding="utf-8")]
    assert missing == []
    given = {job: [v for step in steps["steps"] for v in (
        *(step.get("fills") or {}).values(), step.get("trainsOn"), step.get("pulls")) if v]
        for job, steps in after.items()}
    assert given["llm-synthesize"] == ["{}.jsonl", "{}.jsonl", "eval-{}.jsonl"]
    assert 'f"/data/synthesized/eval-{out_name}.jsonl"' in (
        REPO / "templates/llm-synthesize.yaml").read_text(encoding="utf-8")
    assert given["llm-judge"] == ["kept-{}.jsonl"]
    assert given["gguf-quantize"] == ["{}.gguf", "/data/models/{}.gguf", "{}"]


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
