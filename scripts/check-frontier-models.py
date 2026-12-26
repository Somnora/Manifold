#!/usr/bin/env python3
"""Do Anthropic, OpenAI and Google still offer the models we start with?

config.yaml names one model of each for whoever puts a key into Settings. For
four weeks of December 2026 Claude's was switched off and Google's answered as
another model with other rules, and every test was green (Phase 227). Reads the
page on which each of them says what goes when. No key. Costs nothing.

    cd backend && uv run python ../scripts/check-frontier-models.py
"""

import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.config import DEFAULT_API_BRAINS  # noqa: E402
from app.frontier import TOOLS_WITHOUT_THINKING  # noqa: E402

ANTHROPIC = "https://platform.claude.com/docs/en/about-claude/model-deprecations.md"
OPENAI = "https://developers.openai.com/api/docs"
GOOGLE = "https://aistudio.google.com/docs/deprecations.md"


def get(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "check-frontier-models"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        return answer.read().decode("utf-8")


def claude(model: str) -> str | None:
    """A table with a line per model: name, state, deprecated on, retired on."""
    line = re.search(rf"^\| {re.escape(model)} \| (\w+) \|.*$", get(ANTHROPIC), re.M)
    if not line:
        return "is not in Anthropic's table"
    return None if line[1] == "Active" else f"is {line[1].lower()}: {line[0]}"


def openai(model: str) -> str | None:
    """A page per model, and tables of those that go: day, models, ..."""
    for line in get(f"{OPENAI}/deprecations.md").splitlines():
        cells = line.split("|")
        if len(cells) > 3 and f"`{model}`" in cells[2]:
            return f"goes: {' '.join(line.split())}"
    page = get(f"{OPENAI}/models/{model}.md")
    if f"`{model}`" not in page:
        return "has no page any more"
    if not re.search(r"^\| Chat Completions \|.*\| Supported \|", page, re.M):
        return "does not answer at /chat/completions"
    needs = bool(re.search(r"function calling only with\s+`reasoning_effort`\s+set to\s+`none`",
                           page))
    if needs != model.startswith(TOOLS_WITHOUT_THINKING):
        return "takes tools in another way now: see TOOLS_WITHOUT_THINKING in app/frontier.py"
    return None


def gemini(model: str) -> str | None:
    """Tables with a cell per line: name, released on, shut down on."""
    text = re.sub(r"<[^>]+>", "\n", get(GOOGLE))
    cells = [cell.strip() for cell in text.splitlines() if cell.strip()]
    for name, _released, gone in zip(cells, cells[1:], cells[2:]):
        if name == f"`{model}`" and re.search(r"\d{4}|No shutdown|N/A", gone):
            return None if gone.startswith("No shutdown") else f"goes: {gone}"
    return "is not in Google's tables"


def main() -> int:
    ask = {"claude": claude, "openai": openai, "gemini": gemini}
    failed = 0
    for brain in DEFAULT_API_BRAINS:
        problem = ask[brain.name](brain.model)
        print(f"FAIL  {brain.model} {problem}" if problem else f"PASS  {brain.model}")
        failed += problem is not None
    if failed:
        print("\nPut the successor into config.yaml and DEFAULT_API_BRAINS (app/config.py), "
              "and the old name with its last day into RETIRED (app/frontier.py).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
