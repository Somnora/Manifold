"""Whoever installed the app has no docs folder: what the pages, the messages
and the agents' playbook say about a guide is an address that opens, and the
guide and its heading exist (Phase 480)."""

import ast
import re
from pathlib import Path

import pytest

from app.guides import GUIDES, guide

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
APP = ROOT / "backend" / "app"
PAGES = [path for folder in ("app", "components", "lib")
         for path in sorted((ROOT / "dashboard" / folder).rglob("*.ts*"))]
# A file of the repository, without the address in front of it.
BARE = re.compile(r"(?<![\w/])docs/[\w-]+\.md|(?<![\w/])DECISIONS\.md")
LINK = re.compile(re.escape(GUIDES) + r"([\w-]+)\.md(?:#([\w-]+))?")
# A comment in the script that the machines get.
LEFT = {"cluster_firewall.py"}


def anchors(name: str) -> set[str]:
    text = (DOCS / f"{name}.md").read_text(encoding="utf-8")
    return {guide(name, heading).partition("#")[2]
            for heading in re.findall(r"^#+ (.+)$", text, re.M)}


def messages(path: Path) -> list[str]:
    """The texts in a Python file that are neither comments nor docstrings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    said = {id(node.value) for node in ast.walk(tree)
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)}
    return [node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
            and id(node) not in said]


def shown(path: Path) -> str:
    """A page's source without its comments."""
    text = re.sub(r"/\*.*?\*/", "", path.read_text(encoding="utf-8"), flags=re.S)
    return re.sub(r"^\s*//.*$", "", text, flags=re.M)


def test_no_message_names_a_file_that_an_installed_app_does_not_have():
    found = [f"{path.name}: {text[:80]}" for path in sorted(APP.rglob("*.py"))
             if path.name not in LEFT for text in messages(path) if BARE.search(text)]
    found += [path.name for path in PAGES if BARE.search(shown(path))]
    if BARE.search((DOCS / "manifold-skill.md").read_text(encoding="utf-8")):
        found.append("manifold-skill.md")
    assert found == []


def test_the_search_finds_such_a_name():
    assert BARE.search("see docs/mcp-setup.md for more")
    assert not BARE.search(guide("mcp-setup"))


def test_every_link_on_the_pages_leads_to_a_guide():
    links = [(path.name, *link) for path in PAGES for link in
             re.findall(r'<GuideLink\s+guide="([^"]+)"(?:\s+at="([^"]+)")?', shown(path))]
    assert len(links) >= 6
    for page, name, at in links:
        assert (DOCS / f"{name}.md").is_file(), (page, name)
        assert not at or at in anchors(name), (page, name, at)
    component = (ROOT / "dashboard/components/GuideLink.tsx").read_text(encoding="utf-8")
    assert GUIDES + "${guide}.md" in component


def test_every_address_in_the_messages_leads_to_a_guide():
    used = [(path.name, call) for path in sorted(APP.rglob("*.py"))
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "guide"
            for call in [[ast.literal_eval(arg) for arg in node.args]]]
    assert len(used) >= 5
    for file, (name, *heading) in used:
        assert (DOCS / f"{name}.md").is_file(), (file, name)
        if heading:
            assert guide(name, *heading).partition("#")[2] in anchors(name), (file, heading)
    playbook = (DOCS / "manifold-skill.md").read_text(encoding="utf-8")
    for name, at in LINK.findall(playbook):
        assert (DOCS / f"{name}.md").is_file() and (not at or at in anchors(name))


@pytest.mark.parametrize("heading, anchor", [
    ("External MCP servers", "external-mcp-servers"),
    ("Is it actually connected? (doctor + breadcrumb)",
     "is-it-actually-connected-doctor--breadcrumb"),
])
def test_the_anchor_is_the_one_that_github_makes(heading, anchor):
    assert guide("mcp-setup", heading) == f"{GUIDES}mcp-setup.md#{anchor}"
