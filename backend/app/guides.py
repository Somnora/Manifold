"""Where the guides in docs/ can be read by somebody who installed the app: it
has no docs folder, so a message that names a file there leads nowhere (Phase
480). mcp_server.py and agent_cli.py import nothing of ours and write the
address out."""

from __future__ import annotations

import re

GUIDES = "https://github.com/Somnora/Manifold/blob/main/docs/"


def guide(name: str, heading: str = "") -> str:
    """The address of docs/<name>.md, at that heading."""
    # As GitHub makes the anchor of a heading.
    anchor = re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
    return f"{GUIDES}{name}.md" + (f"#{anchor}" if anchor else "")
