"""What goes along with a session's job, and what does not: a whole folder (Phase
503), and what a script imports that nobody sent (Phase 506).

What goes is what glob_files lists: nothing that git ignores and nothing of a
git directory. Files that hold keys stay here as well, also when git does not
ignore them, and so do links. What stays is named, on the card that a person is
asked with and in the answer: an ignored `data/` is often just what the job
would have read.
"""

from __future__ import annotations

import ast
import asyncio
import io
import posixpath
import tarfile
import time
from dataclasses import dataclass

from app.data_safety import describe_size
from app.harness.context_engine import display_name
from app.harness.tools import ToolContext, ToolProblem
from app.harness.workspace import LITERAL_PATHSPECS, WALK_SKIP_DIRS, WorkspaceError

# Each file is read by itself, on a GPU machine over SSH.
FILES_MAX = 500
NAMES_SHOWN = 8
# Named last of what is not sent: no job misses them.
OF_NO_USE = {"__pycache__", ".DS_Store"}


@dataclass(frozen=True)
class Folder:
    root: str                       # its path in the session's folder, "." for all of it
    files: list[tuple[str, int, bool]]          # path, bytes, may be run
    stays: list[str]                # names in the folder

    @property
    def bytes(self) -> int:
        return sum(size for _, size, _ in self.files)

    def inside(self, path: str) -> str:
        return path if self.root == "." else path.removeprefix(self.root + "/")

    def said(self) -> str:
        """For the card: what goes, and what does not."""
        many = f"{len(self.files)} file{'s' if len(self.files) != 1 else ''}"
        stays = f"; not sent: {names(self.stays)}" if self.stays else ""
        return f"{many}, {describe_size(self.bytes)}{stays}"


def names(paths: list[str]) -> str:
    shown = ", ".join(display_name(path) for path in paths[:NAMES_SHOWN])
    more = len(paths) - NAMES_SHOWN
    return shown + (f" and {more} more" if more > 0 else "")


def holds_keys(name: str) -> bool:
    """.env and its relatives, but not the examples of them."""
    return name == ".env" or (name.startswith(".env.") and not name.endswith(
        (".example", ".sample", ".template")))


async def look(ctx: ToolContext, path: str, real: str, max_bytes: int) -> Folder:
    """What of the folder `path` would go, without reading any of it."""
    root = posixpath.relpath(real, ctx.adapter.root)
    shown = display_name(path)
    listed, more = await ctx.adapter.list_files("**", root, limit=FILES_MAX)
    if more:
        raise ToolProblem(f"{shown} has more than {FILES_MAX} files. Send the folders in it "
                          f"that the job needs, or one archive that the job unpacks")
    files, stays = [], []
    for file, about in zip(listed, await ctx.adapter.stat_paths(listed), strict=True):
        if about.get("t") != "file" or holds_keys(posixpath.basename(file)):
            stays.append(file)
        elif about.get("closed"):
            raise ToolProblem(f"{display_name(file)} may not be read")
        else:
            files.append((file, about["size"], bool(about.get("x"))))
    folder = Folder(root, files, [])
    folder.stays.extend(sorted(
        {folder.inside(name) for name in [*stays, *await _not_listed(ctx, root)]},
        key=lambda name: (posixpath.basename(name.rstrip("/")) in OF_NO_USE, name)))
    if not files:
        why = f": git ignores {names(folder.stays)}" if folder.stays else ""
        raise ToolProblem(f"nothing of {shown} would be sent{why}. Name the files that the "
                          f"job needs one by one")
    if folder.bytes > max_bytes:
        largest = max(files, key=lambda one: one[1])
        raise ToolProblem(
            f"{shown} has {describe_size(folder.bytes)}, and a session sends at most "
            f"{describe_size(max_bytes)} at a time. The largest is {display_name(largest[0])} "
            f"with {describe_size(largest[1])}. Let the job download it, or ask the user to "
            f"add it to the job on the Jobs page")
    return folder


async def _not_listed(ctx: ToolContext, root: str) -> list[str]:
    """What is there and not in the listing, a whole folder as one name: what
    git ignores, and a repository inside this one."""
    if not await ctx.adapter.is_git_repo():
        skipped = [posixpath.normpath(f"{root}/{name}") for name in sorted(WALK_SKIP_DIRS)
                   if name != ".git"]
        return [f"{name}/" for name, about in
                zip(skipped, await ctx.adapter.stat_paths(skipped), strict=True)
                if about.get("t") == "dir"]
    ignored = await _git_names(ctx, root, "-i", "--directory")
    return ignored + [name for name in await _git_names(ctx, root) if name.endswith("/")]


async def _git_names(ctx: ToolContext, root: str, *options: str) -> list[str]:
    found = await ctx.adapter.git(
        [LITERAL_PATHSPECS, "ls-files", "-z", "-o", "--exclude-standard", *options, "--",
         root], acting=False)
    if found.exit_code != 0 or found.truncated:
        raise ToolProblem(f"git could not say which files of {display_name(root)} it ignores. "
                          f"Name the files that the job needs one by one")
    listed = found.stdout_bytes.decode("utf-8", "surrogateescape").split("\0")
    return [name for name in listed if name]


async def pack(ctx: ToolContext, folder: Folder, max_bytes: int) -> bytes:
    """The folder as an archive, with its files as they are now."""
    out, now, total = io.BytesIO(), int(time.time()), 0
    with tarfile.open(fileobj=out, mode="w") as tar:
        for path, _size, may_run in folder.files:
            try:
                data, size = await ctx.adapter.read_bytes(path, max_bytes=max_bytes)
            except (WorkspaceError, OSError) as exc:
                raise ToolProblem(f"nothing was queued: {exc}") from exc
            total += size
            if total > max_bytes:
                raise ToolProblem(f"nothing was queued: {display_name(path)} has grown, and "
                                  f"the folder has more than {describe_size(max_bytes)} now")
            member = tarfile.TarInfo(folder.inside(path))
            member.size, member.mtime = len(data), now
            member.mode = 0o755 if may_run else 0o644
            await asyncio.to_thread(tar.addfile, member, io.BytesIO(data))
    return out.getvalue()


# -- what a script imports ---------------------------------------------------------------

SCRIPT_BYTES = 500_000


async def imports_beside(ctx: ToolContext, real: str) -> list[str]:
    """The files and folders beside this Python script that it imports, as paths
    in the session's folder. A job that got the script alone would end with a
    module that is not there. Empty when nobody can tell."""
    if not real.endswith(".py"):
        return []
    script = posixpath.relpath(real, ctx.adapter.root)
    source, size = await ctx.adapter.read_bytes(script, max_bytes=SCRIPT_BYTES)
    if size > SCRIPT_BYTES:
        return []
    beside = {}                                 # a file to look for: what it is a part of
    for name in await asyncio.to_thread(imported, source):
        first, *rest = name.split(".")
        at = posixpath.normpath(posixpath.join(posixpath.dirname(script), first))
        beside[f"{at}.py"] = f"{at}.py"
        # A folder without __init__.py counts only for a module that is in it:
        # datasets/ with rows is not what `import datasets` means.
        for inside in ["__init__", *(["/".join(rest)] if rest else [])]:
            beside[f"{at}/{inside}.py"] = f"{at}/"
        if rest:
            beside[f"{at}/{'/'.join(rest)}/__init__.py"] = f"{at}/"
    wanted = list(beside)
    there = await ctx.adapter.stat_paths(wanted)
    return sorted({beside[file] for file, about in zip(wanted, there, strict=True)
                   if about.get("t") == "file" and file != script})


def imported(source: bytes) -> list[str]:
    """Pure: the modules that a script imports, with their dots. Of
    `from a import b` both `a` and `a.b`: b may be either."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return []
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(dict.fromkeys(alias.name for alias in node.names))
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.update(dict.fromkeys(
                [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]))
    return list(names)
