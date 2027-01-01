"""Phase 484: an approval card says in words what a person is about to allow. The words
are in the dashboard, the fields come from here: one without words would stand on the
card under the name it has in the code."""

import re
from pathlib import Path

from app.agent import _ASKS_TO as AUTOPILOT_ASKS_TO
from app.agent import ACTION_ARGS
from app.config import HARNESS_APPROVAL_CLASSES
from app.harness import approvals
from app.preferences import GATEABLE_ACTIONS

SOURCE = (Path(__file__).resolve().parents[2] / "dashboard/lib/approvalCard.ts").read_text(encoding="utf-8")

CARDS = [
    approvals.shell_preview(command="make", cwd="/repo", sandbox="docker", risk="mutating"),
    approvals.shell_preview(command="make", cwd="/repo", sandbox="host", risk="mutating",
                            files_changed_by_session=[f"{n}.py" for n in range(approvals.CARD_FILES_MAX + 1)]),
    approvals.file_write_preview(path="a.py", diff="+a", checkpoint_available=True, note="n", replacements=2),
    approvals.gpu_spend_preview(op="run_job", instance_type="gpu_1x_a10", region="us-west-1", hourly_rate_usd=1.29,
                                filesystem="data", instance_id="i1", template="gpu-smoke",
                                brings=["a.py (1 KB) as scripts/a.py"], copy_results=True),
    approvals.mcp_preview(server="notes", tool="add", arguments={"a": 1}, hints={"readOnlyHint": True}),
    approvals.rollback_preview(checkpoint_id="c1", step_index=3, git_ref="refs/x"),
    approvals.merge_preview(helper="coder", subagent_id="hs_1", files=["a.py"], diff="+a", note="n"),
]


def test_every_field_of_a_card_has_words():
    block = SOURCE.split("const LABELS")[1].split("\n};\n")[0]
    labels = dict(re.findall(r'^  (\w+): "([^"]+)",$', block, re.M))
    # These have a place of their own on the card.
    own = {"command", "path", "diff", "note", "hourly_rate_usd"}
    fields = {field for card in CARDS for field in card}
    # What Autopilot asks about: the arguments of the action itself, and what _card adds.
    fields |= {field for action in AUTOPILOT_ASKS_TO for field in ACTION_ARGS[action]}
    fields |= {"name", "stops_jobs", "machine", "provider"}
    assert fields - own - set(labels) == set()
    assert len(set(labels.values())) == len(labels) - 1     # "Tool" stands for two


def test_a_command_says_how_far_it_goes():
    assert set(approvals._RISK_IN_WORDS) == set(approvals.RISK_LEVELS)
    for risk, words in approvals._RISK_IN_WORDS.items():
        note = approvals.shell_preview(command="x", cwd="/repo", sandbox="host", risk=risk, reasons=["why"])["note"]
        assert note.endswith(f" {words}: why.")


def test_the_bell_has_words_for_whatever_may_ask():
    assert set(approvals._ASKS_TO) == set(HARNESS_APPROVAL_CLASSES)
    assert set(AUTOPILOT_ASKS_TO) == set(GATEABLE_ACTIONS)
