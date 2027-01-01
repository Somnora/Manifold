"""Phase 119: the harness tool suite (app/harness/tools/).

Every tool runs for real against a temp git repository through the real
adapters: LocalWorkspaceAdapter on the host, the same adapter with a
FakeDockerExecutor (Docker itself never runs), RemoteGpuWorkspaceAdapter
over LocalBashConnection (local bash plays the GPU box), and NullWorkspace.
manifold_ops runs against the real Orchestrator over MockLambdaClient, and
the MCP tools against an in-memory FastMCP server. No network, no Docker,
no SSH.

Covered: the registry (order, strict frozen schemas, validation, prepare
never raising), every tool's happy path and its errors, the approval class
and preview prepare() computes for host / docker / remote / none
sandboxes (the host floor and the 20.3 operand jail included), the
verify_workspace parsers, audit detail for local sessions (20.6), and the
truthfulness rules (counts None when absent, unknown MCP outcomes None).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.auth import bind_principal, current_principal
from app.config import HarnessSettings
from app.db import Database
from app.harness import checkpoints as ck
from app.harness.context_engine import spill
from app.harness.mcp_client import McpClientManager, McpToolSpec
from app.harness.persistence import HarnessStore
from app.harness.runtime import _listed_names
from app.harness.tools import BUILTIN_ORDER, ToolRegistry, validate_value
from app.harness.tools.shell import parse_verify_output
from app.harness.workspace import (
    ExecResult,
    LocalWorkspaceAdapter,
    NullWorkspace,
    ProcessInfo,
    scratch_dir_for,
    write_spill,
)
from app.lambda_api import LambdaAPIError
from app.orchestrator import TerminationBlocked, TerminationRefused
from tests.harness_support import (
    FakeDockerExecutor,
    install_executable,
    isolate_home,
    make_git_repo,
    make_manifold_services,
    make_tool_context,
    remote_test_adapter,
    tool_call,
    tool_session,
)
from tests.test_detached import JOURNALCTL, KILLED, takes_all_memory
from tests.test_harness_mcp_client import FakeConnectors, loader_for, make_fake_server

SID = "hs_tooltest001"
APP_PY = ("def add(a, b):\n    return a + b\n\n\n"
          "def sub(a, b):\n    return a - b\n")

FULL = ToolRegistry.for_session(workspace_kind="local", manifold_ops=True, mcp_specs=[],
                                checkpoints_available=True)


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    # The harness's git reads HOME's config like production does; an empty
    # HOME keeps a developer's ~/.gitconfig out of the results.
    isolate_home(monkeypatch, tmp_path)


def build_repo(tmp_path: Path) -> Path:
    root = make_git_repo(tmp_path / "repo", {
        "README.md": "hello\n",
        "src/app.py": APP_PY,
        ".gitignore": "*.log\n.env\nbuild/\n",
    })
    return Path(os.path.realpath(root))


async def run_tool(ctx, name, args, *, registry=FULL, step=1):
    prepared = await registry.prepare(tool_call(name, args, step_index=step), ctx)
    output = await registry.execute(prepared, ctx)
    return prepared, output


@pytest.fixture
def store(tmp_path):
    db = Database(str(tmp_path / "harness.db"))
    yield HarnessStore(db)
    db.close()


@pytest.fixture
async def host(tmp_path, store):
    root = build_repo(tmp_path)
    adapter = LocalWorkspaceAdapter(root)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                       store=store)
    return SimpleNamespace(root=root, adapter=adapter, ctx=ctx, rec=rec, store=store,
                           tmp=tmp_path)


async def add_checkpoint(env, step: int, *, session_id: str = SID) -> dict:
    """Take a real checkpoint and record its row, as the runtime does."""
    made = await ck.create_checkpoint(env.adapter, session_id, step)
    row = {"id": f"ckpt_{step:012d}", "session_id": session_id, "step_index": step,
           "git_ref": made["git_ref"], "base_commit": made["base_commit"],
           "commit_sha": made["commit_sha"],
           # Stored in display form, as the runtime stores them (review round 8).
           "files_changed": _listed_names(made["files_changed"]),
           "kind": "auto", "created_at": "2026-12-11T00:00:00Z"}
    env.store.db.add_harness_checkpoint(row)
    return row


# -- the registry ------------------------------------------------------------------------


def test_registry_order_for_a_local_repo_session():
    assert FULL.names() == list(BUILTIN_ORDER)


def test_registry_without_checkpoints_offers_no_git_tools():
    registry = ToolRegistry.for_session(workspace_kind="remote_gpu", manifold_ops=False,
                                        mcp_specs=[], checkpoints_available=False)
    assert registry.names() == ["read_file", "edit_file", "write_file", "glob_files",
                                "grep_search", "run_shell", "verify_workspace"]


def _spec(server: str, name: str, *, auto: bool = False) -> McpToolSpec:
    return McpToolSpec(server=server, name=name, namespaced=f"mcp__{server}__{name}",
                       description=f"does {name}",
                       input_schema={"type": "object", "properties": {}},
                       hints={}, auto_approved=auto)


def test_registry_for_a_session_without_a_workspace():
    specs = [_spec("zeta", "b"), _spec("alpha", "a")]
    registry = ToolRegistry.for_session(workspace_kind="none", manifold_ops=True,
                                        mcp_specs=specs, checkpoints_available=False)
    assert registry.names() == ["read_file", "manifold_ops", "mcp__alpha__a",
                                "mcp__zeta__b"]
    read = registry.schemas()[0]["function"]
    assert "@scratch" in read["description"] and "no workspace" in read["description"]
    assert registry.declared()["mcp__alpha__a"] == {"type": "object", "properties": {}}


def test_builtin_schemas_are_strict_and_byte_stable():
    again = ToolRegistry.for_session(workspace_kind="local", manifold_ops=True,
                                     mcp_specs=[], checkpoints_available=True)
    canonical = json.dumps(FULL.schemas(), sort_keys=True, separators=(",", ":"))
    assert canonical == json.dumps(again.schemas(), sort_keys=True, separators=(",", ":"))
    for entry in FULL.schemas():
        assert entry["type"] == "function"
        params = entry["function"]["parameters"]
        assert params["type"] == "object"
        assert params["additionalProperties"] is False
        assert set(params["required"]) <= set(params["properties"])
        assert 0 < len(entry["function"]["description"]) < 1200
    ops = FULL.get("manifold_ops").parameters
    assert ops["properties"]["op"]["enum"] == [
        "list_instances", "list_instance_types", "list_files", "launch_gpu", "get_launch_status",
        "cancel_launch", "terminate_instance", "list_templates", "run_job",
        "get_job_status", "get_job_logs", "get_job_results", "cancel_job", "sync_outputs",
        "spend_summary", "list_models"]
    assert ops["properties"]["args"]["additionalProperties"] is False


@pytest.mark.parametrize("name,args,expected", [
    ("read_file", {"path": "a", "extra": 1}, "unknown argument 'extra'"),
    ("read_file", {}, "path is required"),
    ("read_file", {"path": 3}, "path must be string, not int"),
    ("read_file", {"path": "a", "start_line": 0}, "start_line must be at least 1"),
    ("read_file", {"path": "a", "start_line": True}, "start_line must be integer"),
    ("edit_file", {"path": "a", "old_text": "", "new_text": "b"}, "old_text must not be empty"),
    ("grep_search", {"pattern": "x", "max_results": 501}, "max_results must be at most 500"),
    ("run_shell", {"command": "ls", "timeout_seconds": float("nan")},
     "timeout_seconds must be a finite number"),
    ("manifold_ops", {"op": "explode"}, "op must be one of"),
    ("manifold_ops", {"op": "launch_gpu", "args": {"region": "x"}},
     "launch_gpu needs args.instance_type"),
    ("manifold_ops", {"op": "list_models", "args": {"tail": 5}},
     "list_models does not take 'tail'"),
    ("manifold_ops", {"op": "terminate_instance", "args": {"instance_id": "i", "force": True}},
     "force is not allowed"),
    ("nope", {}, "unknown tool 'nope'"),
])
def test_validate_names_each_problem(name, args, expected):
    problems = FULL.validate(name, args)
    assert any(expected in p for p in problems), problems


def test_validate_accepts_good_arguments_and_leaves_mcp_to_the_server():
    assert FULL.validate("read_file", {"path": "a", "start_line": 2, "end_line": 9}) == []
    assert FULL.validate("manifold_ops", {"op": "list_instances"}) == []
    registry = ToolRegistry.for_session(workspace_kind="none", manifold_ops=False,
                                        mcp_specs=[_spec("s", "t")],
                                        checkpoints_available=False)
    assert registry.validate("mcp__s__t", {"anything": [1, 2]}) == []
    assert registry.validate("mcp__s__t", ["not", "an", "object"]) == [
        "the arguments must be a JSON object"]


async def test_a_null_optional_argument_means_not_given(host):
    assert FULL.validate("read_file", {"path": "README.md", "start_line": None}) == []
    assert FULL.validate("read_file", {"path": None}) == ["path must be string, not null"]
    assert FULL.validate("manifold_ops", {"op": "list_models", "args": None}) == []
    assert FULL.validate("manifold_ops", {"op": "list_models",
                                          "args": {"provider": None}}) == []
    prepared, out = await run_tool(host.ctx, "read_file", {
        "path": "README.md", "start_line": None, "end_line": None})
    assert prepared.call.arguments == {"path": "README.md"}
    assert out.text == "     1\thello"


def test_validate_value_handles_nested_objects():
    schema = {"type": "object", "properties": {"a": {"type": "object", "properties": {
        "b": {"type": "integer"}}, "required": ["b"], "additionalProperties": False}},
        "additionalProperties": False}
    assert validate_value({"a": {"b": 1}}, schema, "arguments") == []
    assert validate_value({"a": {"c": 1}}, schema, "arguments") == [
        "a.b is required", "a: unknown key 'c'"]


async def test_prepare_never_raises_for_a_bad_call(host):
    unknown = await FULL.prepare(tool_call("delete_everything", {}), host.ctx)
    assert unknown.error.startswith("unknown tool 'delete_everything'")
    unparsed = await FULL.prepare(tool_call("read_file", None, raw='{"path": '), host.ctx)
    assert "not valid JSON" in unparsed.error
    invalid = await FULL.prepare(tool_call("read_file", {"path": 7}), host.ctx)
    assert invalid.error == "invalid arguments for read_file: path must be string, not int"
    out = await FULL.execute(invalid, host.ctx)
    assert out.ok is False and out.text.startswith("Error: invalid arguments")


# -- read_file --------------------------------------------------------------------------


async def test_read_file_numbers_lines(host):
    prepared, out = await run_tool(host.ctx, "read_file", {"path": "src/app.py"})
    assert prepared.parallel_safe and prepared.approval_class is None
    assert out.ok is True and out.spillable is False
    assert out.text.splitlines()[:2] == ["     1\tdef add(a, b):", "     2\t    return a + b"]
    assert out.data["total_lines"] == 6 and out.data["truncated"] is False


async def test_read_file_window_has_the_exact_notice(host):
    (host.root / "big.txt").write_text("".join(f"line {n}\n" for n in range(1, 31)))
    _, out = await run_tool(host.ctx, "read_file",
                            {"path": "big.txt", "start_line": 5, "end_line": 7})
    assert out.text == ("     5\tline 5\n     6\tline 6\n     7\tline 7\n"
                        "[showing lines 5-7 of 30; read more with start_line=8]")
    _, tail = await run_tool(host.ctx, "read_file", {"path": "big.txt", "start_line": 29})
    assert tail.text == "    29\tline 29\n    30\tline 30"


async def test_read_file_byte_cap_on_a_2000_line_100kb_file(host):
    lines = [f"{n:05d} " + "x" * 44 for n in range(1, 2001)]   # 50 bytes + newline
    (host.root / "data.txt").write_text("\n".join(lines) + "\n")
    assert 100_000 <= (host.root / "data.txt").stat().st_size <= 105_000
    _, out = await run_tool(host.ctx, "read_file", {"path": "data.txt"})
    shown = out.text.splitlines()
    notice = shown[-1]
    last = int(shown[-2].split("\t")[0])
    assert last < 2000
    assert notice == f"[showing lines 1-{last} of 2000; read more with start_line={last + 1}]"
    body = "\n".join(shown[:-1]) + "\n"
    assert len(body.encode()) <= HarnessSettings().read_max_bytes
    _, rest = await run_tool(host.ctx, "read_file",
                             {"path": "data.txt", "start_line": last + 1})
    assert rest.text.startswith(f"{last + 1:>6}\t{last + 1:05d} ")


async def test_read_file_default_window_is_2000_lines(host):
    host.ctx.settings = HarnessSettings(read_max_bytes=10_000_000)
    (host.root / "long.txt").write_text("".join(f"{n}\n" for n in range(1, 2501)))
    _, out = await run_tool(host.ctx, "read_file", {"path": "long.txt"})
    assert out.text.splitlines()[-1] == (
        "[showing lines 1-2000 of 2500; read more with start_line=2001]")
    assert out.data["end_line"] == 2000


async def test_read_file_loads_at_most_4_mb(host):
    line = "y" * 99 + "\n"                                   # 100 bytes a line
    (host.root / "huge.txt").write_text(line * 50_000)        # 5,000,000 bytes
    _, out = await run_tool(host.ctx, "read_file", {"path": "huge.txt"})
    notices = out.text.splitlines()[-2:]
    last = int(out.text.splitlines()[-3].split("\t")[0])
    # The total line count is NOT known past the cap, so none is claimed.
    assert notices == [f"[showing lines 1-{last}; read more with start_line={last + 1}]",
                       "[file is 4.8 MB; showing the first 4 MB]"]
    assert out.data["total_lines"] is None and out.data["bytes"] == 5_000_000
    readable = (4 * 1024 * 1024) // 100                      # whole lines in 4 MB
    _, past = await run_tool(host.ctx, "read_file",
                             {"path": "huge.txt", "start_line": readable + 1})
    assert past.text == (f"Error: start_line {readable + 1} is past the end of the "
                         f"readable first 4 MB of huge.txt ({readable} lines)")


async def test_read_file_caps_each_line(host):
    (host.root / "wide.txt").write_text("a" * 5000 + "\nshort\n")
    _, out = await run_tool(host.ctx, "read_file", {"path": "wide.txt"})
    first = out.text.splitlines()[0]
    assert first == "     1\t" + "a" * 2000 + "[... line truncated]"


async def test_read_file_shows_crlf_lines_without_the_cr(host):
    (host.root / "win.txt").write_bytes(b"one\r\ntwo\r\n")
    _, out = await run_tool(host.ctx, "read_file", {"path": "win.txt"})
    assert out.text == "     1\tone\n     2\ttwo"


@pytest.mark.parametrize("path,expected", [
    ("missing.txt", "missing.txt does not exist"),
    ("src", "src is a directory"),
    ("../outside.txt", "resolves outside the workspace"),
    (".git/config", "inside a .git directory"),
    (".GIT/config", "inside a .git directory"),
    ("blob.bin", "blob.bin looks binary (6 bytes); not shown"),
    ("link-out", "resolves outside the workspace"),
])
async def test_read_file_refusals(host, path, expected):
    (host.tmp / "outside.txt").write_text("secret\n")
    (host.root / "blob.bin").write_bytes(b"\x00\x01\x02ab\n")
    os.symlink(host.tmp / "outside.txt", host.root / "link-out")
    _, out = await run_tool(host.ctx, "read_file", {"path": path})
    assert out.ok is False and out.text.startswith("Error: ")
    assert expected in out.text, out.text


async def test_read_file_refuses_a_symlink_to_the_git_dir(host):
    os.symlink(host.root / ".git", host.root / "g")
    _, out = await run_tool(host.ctx, "read_file", {"path": "g/config"})
    assert out.ok is False and "git directory" in out.text


async def test_read_file_line_errors(host):
    _, out = await run_tool(host.ctx, "read_file",
                            {"path": "src/app.py", "start_line": 5, "end_line": 2})
    assert out.text == "Error: end_line (2) is before start_line (5)"
    _, past = await run_tool(host.ctx, "read_file", {"path": "src/app.py", "start_line": 99})
    assert past.text == "Error: start_line 99 is past the end of src/app.py (6 lines)"
    (host.root / "empty.txt").write_text("")
    _, empty = await run_tool(host.ctx, "read_file", {"path": "empty.txt"})
    assert empty.ok is True and empty.text == "empty.txt is empty."


async def test_read_file_scratch_reads_walk_the_parent_chain(host):
    parent_dir = scratch_dir_for(host.ctx.scratch_root, "hs_parent00001")
    name = write_spill(parent_dir, 3, "run_shell", "alpha\nbeta\n")
    host.ctx.session_chain = [SID, "hs_parent00001"]
    _, out = await run_tool(host.ctx, "read_file", {"path": f"@scratch/{name}"})
    assert out.ok is True and out.text == "     1\talpha\n     2\tbeta"
    for bad in ("@scratch/../../repo/README.md", "@scratch/a/b", "@scratch/.."):
        _, refused = await run_tool(host.ctx, "read_file", {"path": bad})
        assert refused.ok is False and "not a scratch file name" in refused.text
    _, missing = await run_tool(host.ctx, "read_file", {"path": "@scratch/nope.txt"})
    assert missing.text == "Error: @scratch/nope.txt does not exist"


async def test_scratch_lines_are_counted_like_the_spill_pointer(host):
    # "\r" and "\x0b" are line breaks to str.splitlines() but not to the
    # spill pointer; read_file must agree with the pointer.
    lines = [f"row {n}\x0bwith\rbreaks" for n in range(1, 301)]
    text = "\n".join(lines) + "\n"
    directory = scratch_dir_for(host.ctx.scratch_root, SID)
    excerpt, name = spill(text, threshold_bytes=3000, threshold_tokens=10_000,
                          head_lines=40, tail_lines=40,
                          write=lambda t: write_spill(directory, 1, "run_shell", t))
    assert "start_line=41, end_line=240" in excerpt
    _, out = await run_tool(host.ctx, "read_file",
                            {"path": f"@scratch/{name}", "start_line": 41, "end_line": 41})
    assert out.text.startswith("    41\trow 41\x0bwith\rbreaks")
    assert out.data["total_lines"] == 300


async def test_a_session_without_a_workspace_reads_only_scratch(tmp_path):
    session = tool_session(sandbox="none", workspace_kind="none")
    ctx, _ = await make_tool_context(NullWorkspace(), scratch_root=tmp_path / "s",
                                     session=session)
    registry = ToolRegistry.for_session(workspace_kind="none", manifold_ops=False,
                                        mcp_specs=[], checkpoints_available=False)
    name = write_spill(scratch_dir_for(ctx.scratch_root, SID), 1, "mcp", "saved\n")
    _, ok = await run_tool(ctx, "read_file", {"path": f"@scratch/{name}"}, registry=registry)
    assert ok.text == "     1\tsaved"
    _, refused = await run_tool(ctx, "read_file", {"path": "README.md"}, registry=registry)
    assert refused.text == ("Error: this session has no workspace; read_file can only "
                            "read @scratch/ files here")
    shell = await FULL.prepare(tool_call("run_shell", {"command": "ls"}), ctx)
    assert "no workspace" in shell.error


# -- edit_file ---------------------------------------------------------------------------


async def test_edit_file_replaces_once_and_returns_the_diff(host):
    prepared, out = await run_tool(host.ctx, "edit_file", {
        "path": "src/app.py", "old_text": "return a - b", "new_text": "return a - b - 0"})
    assert prepared.mutating is True and prepared.approval_class is None
    assert out.ok is True
    assert out.text.startswith("Edited src/app.py: replaced 1 occurrence (line 6).")
    assert "-    return a - b\n+    return a - b - 0" in out.text
    assert (host.root / "src/app.py").read_text().endswith("return a - b - 0\n")
    assert out.data["bytes_before"] == len(APP_PY)


async def test_edit_file_with_no_match_shows_the_closest_lines(host):
    _, out = await run_tool(host.ctx, "edit_file", {
        "path": "src/app.py", "old_text": "def sub(a,b):", "new_text": "def sub(x, y):"})
    assert out.ok is False
    assert out.text.startswith("Error: old_text was not found in src/app.py.")
    assert "\ndef sub(a, b):\n    return a - b\n" in out.text
    assert (host.root / "src/app.py").read_text() == APP_PY


async def test_edit_file_ambiguity_lists_lines_and_replace_all_resolves_it(host):
    _, out = await run_tool(host.ctx, "edit_file", {
        "path": "src/app.py", "old_text": "(a, b)", "new_text": "(x, y)"})
    assert out.text == ("Error: old_text matches 2 places in src/app.py (lines 1, 5). "
                        "Include more surrounding lines so it matches once, or set "
                        "replace_all to true.")
    _, done = await run_tool(host.ctx, "edit_file", {
        "path": "src/app.py", "old_text": "(a, b)", "new_text": "(x, y)",
        "replace_all": True})
    assert done.ok and done.data["replacements"] == 2 and done.data["lines"] == [1, 5]


async def test_edit_file_retries_with_crlf(host):
    (host.root / "win.txt").write_bytes(b"alpha\r\nbeta\r\ngamma\r\n")
    _, out = await run_tool(host.ctx, "edit_file", {
        "path": "win.txt", "old_text": "alpha\nbeta", "new_text": "alpha\nBETA"})
    assert out.ok is True, out.text
    assert (host.root / "win.txt").read_bytes() == b"alpha\r\nBETA\r\ngamma\r\n"


@pytest.mark.parametrize("args,expected", [
    ({"path": "src/app.py", "old_text": "x", "new_text": "x"}, "the same"),
    ({"path": "nope.py", "old_text": "a", "new_text": "b"}, "use write_file"),
    ({"path": ".GIT/config", "old_text": "a", "new_text": "b"}, ".git"),
    ({"path": "link.py", "old_text": "a", "new_text": "b"}, "symlink"),
    ({"path": "blob.bin", "old_text": "a", "new_text": "b"}, "looks binary"),
    ({"path": "latin.txt", "old_text": "caf", "new_text": "cafe"}, "not valid UTF-8"),
])
async def test_edit_file_refusals(host, args, expected):
    os.symlink(host.root / "src/app.py", host.root / "link.py")
    (host.root / "blob.bin").write_bytes(b"\x00a\x00b")
    (host.root / "latin.txt").write_bytes("caf\xe9 au lait\n".encode("latin-1"))
    _, out = await run_tool(host.ctx, "edit_file", args)
    assert out.ok is False and expected in out.text, out.text
    assert (host.root / "src/app.py").read_text() == APP_PY


async def test_edit_file_diff_is_capped_at_200_lines(host):
    (host.root / "many.txt").write_text("".join(f"v{n}\n" for n in range(300)))
    _, out = await run_tool(host.ctx, "edit_file", {
        "path": "many.txt", "old_text": "v", "new_text": "w", "replace_all": True})
    assert out.ok is True
    assert out.text.splitlines()[-1].startswith("[diff truncated: showing 200 of ")


async def test_an_approved_edit_is_not_applied_to_changed_content(host):
    host.ctx.session["gated_classes"] = [*host.ctx.session["gated_classes"], "file_write"]
    prepared = await FULL.prepare(tool_call("edit_file", {
        "path": "README.md", "old_text": "hello", "new_text": "hi"}), host.ctx)
    assert prepared.approval_class == "file_write"
    assert prepared.preview["checkpoint"] == "available"
    assert "-hello\n+hi" in prepared.preview["diff"]
    (host.root / "README.md").write_text("hello there\n")      # changed while waiting
    out = await FULL.execute(prepared, host.ctx)
    assert out.ok is False and "changed after the approval" in out.text
    assert (host.root / "README.md").read_text() == "hello there\n"


async def test_file_edit_audit_leaves_the_path_out_for_local_sessions(host):
    await run_tool(host.ctx, "edit_file", {
        "path": "README.md", "old_text": "hello", "new_text": "hi"})
    [local_row] = host.rec.audit_rows("harness_file_edit")
    assert local_row == {"session": SID, "tool": "edit_file", "ok": True,
                         "bytes_before": 6, "bytes_after": 3, "checkpoint_id": None}
    host.ctx.local_detail = True
    await run_tool(host.ctx, "edit_file", {
        "path": "README.md", "old_text": "hi", "new_text": "hey"})
    detailed = host.rec.audit_rows("harness_file_edit")[1]
    assert detailed["path"] == "README.md"


async def test_file_edit_audit_names_the_step_checkpoint(host):
    row = await add_checkpoint(host, 4)
    await run_tool(host.ctx, "edit_file", {
        "path": "README.md", "old_text": "hello", "new_text": "hi"}, step=4)
    assert host.rec.audit_rows("harness_file_edit")[0]["checkpoint_id"] == row["id"]


# -- write_file --------------------------------------------------------------------------


async def test_write_file_creates_with_parents(host):
    prepared, out = await run_tool(host.ctx, "write_file", {
        "path": "pkg/sub/new.py", "content": "a = 1\nb = 2\n"})
    assert prepared.mutating and out.ok
    assert out.text == "Created pkg/sub/new.py (2 lines)"
    assert (host.root / "pkg/sub/new.py").read_text() == "a = 1\nb = 2\n"


async def test_write_file_overwrite_returns_a_diff(host):
    _, out = await run_tool(host.ctx, "write_file", {"path": "README.md",
                                                     "content": "goodbye\n"})
    assert out.text == ("Wrote README.md:\n--- a/README.md\n+++ b/README.md\n"
                        "@@ -1 +1 @@\n-hello\n+goodbye")
    _, same = await run_tool(host.ctx, "write_file", {"path": "README.md",
                                                      "content": "goodbye\n"})
    assert same.text == "README.md already had exactly this content; nothing changed"


async def test_write_file_refusals(host):
    big = "x" * (2 * 1024 * 1024 + 1)
    _, out = await run_tool(host.ctx, "write_file", {"path": "big.txt", "content": big})
    assert out.ok is False and "write_file takes at most 2 MB" in out.text
    for path in (".git/hooks/pre-commit", ".Git/config", "../escape.txt", "src"):
        _, refused = await run_tool(host.ctx, "write_file", {"path": path, "content": "x"})
        assert refused.ok is False, path
    assert not (host.tmp / "escape.txt").exists()
    assert not (host.root / ".git/hooks/pre-commit").exists()


# -- glob_files / grep_search ------------------------------------------------------------


async def test_glob_files_skips_ignored_files(host):
    (host.root / "build").mkdir()
    (host.root / "build/gen.py").write_text("x\n")
    (host.root / "tool.py").write_text("y\n")
    (host.root / "debug.log").write_text("z\n")
    prepared, out = await run_tool(host.ctx, "glob_files", {"pattern": "*.py"})
    assert prepared.parallel_safe
    assert out.text == "src/app.py\ntool.py"
    _, none = await run_tool(host.ctx, "glob_files", {"pattern": "*.rs", "path": "src"})
    assert none.text == "No files match '*.rs' under src."


async def test_a_missing_file_says_where_files_of_that_name_are(host):
    """A real model had the name right and tried one guessed folder after
    another (Phase 130)."""
    for tool, more in (("read_file", {}), ("edit_file", {"old_text": "a", "new_text": "b"})):
        _, out = await run_tool(host.ctx, tool, {"path": "path/to/app.py", **more})
        assert out.ok is False
        assert out.text == ("Error: path/to/app.py does not exist. Files with that name: "
                            "src/app.py"), tool
    for n in range(4):
        (host.root / f"d{n}").mkdir()
        (host.root / f"d{n}" / "same.txt").write_text("x\n")
    _, out = await run_tool(host.ctx, "read_file", {"path": "same.txt"})
    assert out.text == ("Error: same.txt does not exist. Files with that name: "
                        "d0/same.txt, d1/same.txt, d2/same.txt and others")
    # No file of that name, and a name that is a pattern, add nothing.
    for path in ("nope.txt", "lib/*.py", "lib/[a]pp.py"):
        _, out = await run_tool(host.ctx, "read_file", {"path": path})
        assert out.text == f"Error: {path} does not exist"
    _, out = await run_tool(host.ctx, "edit_file",
                            {"path": "nope.txt", "old_text": "a", "new_text": "b"})
    assert out.text == "Error: nope.txt does not exist; use write_file to create a file"


async def test_glob_files_says_when_it_stopped(host):
    for n in range(502):
        (host.root / f"f{n:03d}.txt").write_text("")
    _, out = await run_tool(host.ctx, "glob_files", {"pattern": "*.txt"})
    assert out.data == {"pattern": "*.txt", "path": None, "count": 500, "truncated": True}
    assert out.text.endswith("[showing the first 500 matches; narrow the pattern or the path]")


async def test_grep_search_formats_matches_and_truncation(host):
    (host.root / "notes.txt").write_text("".join(f"needle {n}\n" for n in range(5))
                                         + "x" * 400 + " needle\n")
    _, out = await run_tool(host.ctx, "grep_search",
                            {"pattern": "needle [0-9]", "glob": "*.txt"})
    assert out.text.splitlines()[0] == "notes.txt:1: needle 0"
    assert out.data["engine"] in ("rg", "python") and out.data["count"] == 5
    _, capped = await run_tool(host.ctx, "grep_search",
                               {"pattern": "needle", "max_results": 2})
    assert capped.text.endswith("[stopped at 2 matches; narrow the pattern, path or glob, "
                                "or raise max_results]")
    _, wide = await run_tool(host.ctx, "grep_search", {"pattern": "x{300}"})
    assert wide.text.endswith("[... line truncated]") and len(wide.text) < 330
    _, nothing = await run_tool(host.ctx, "grep_search", {"pattern": "zzqq"})
    assert nothing.text == "No matches for 'zzqq'."


async def test_grep_search_of_one_file_never_calls_a_binary_one_searched(host):
    (host.root / "blob.bin").write_bytes(b"\x00\x01needle\n")
    _, out = await run_tool(host.ctx, "grep_search", {"pattern": "needle", "path": "blob.bin"})
    assert out.ok is False
    assert out.text == "Error: blob.bin looks binary (9 bytes); not searched"
    # A text file without a match, and a folder that holds a binary file.
    (host.root / "notes.txt").write_text("hay\n")
    for path in ("notes.txt", "."):
        _, out = await run_tool(host.ctx, "grep_search", {"pattern": "needle", "path": path})
        assert (out.ok, out.text) == (True, "No matches for 'needle'.")


# -- approval classes in prepare() -------------------------------------------------------


async def prepare_shell(ctx, command, **extra):
    return await FULL.prepare(tool_call("run_shell", {"command": command, **extra}), ctx)


async def test_host_read_only_commands_inside_the_workspace_run_unasked(host):
    for command in ("ls -la", "cat src/app.py", "grep -rn add src", "wc -l README.md",
                    "find . -name '*.py' -type f"):
        prepared = await prepare_shell(host.ctx, command)
        assert prepared.approval_class is None, command
        assert prepared.risk.level == "read_only" and prepared.parallel_safe, command


@pytest.mark.parametrize("command,reason", [
    ("cat ../outside.txt", "reads outside the workspace: ../outside.txt"),
    # Round 6: the 20.3 prefix stays, and the true cause follows it when
    # the operand is not literally outside the workspace.
    ("cat ~/.ssh/id_ed25519", "reads outside the workspace: ~/.ssh/id_ed25519 "
                              "(a glob or expansion: cannot tell what it reads)"),
    ("cat link-out", "reads outside the workspace: link-out"),
    ("cat .git/config", "reads outside the workspace: .git/config (a git directory)"),
    ("cd .. && cat repo/README.md", "reads outside the workspace: .."),
    # Round 5: the reason no longer says "the repository's": the same rule
    # now covers any git directory below the start (a nested clone, a mirror).
    ("grep -r token .", "reads a git directory recursively: ."),
    ("grep -r token", "reads a git directory recursively: ."),
])
async def test_host_operand_jail_reclassifies_reads_outside(host, command, reason):
    (host.tmp / "outside.txt").write_text("secret\n")
    os.symlink(host.tmp / "outside.txt", host.root / "link-out")
    prepared = await prepare_shell(host.ctx, command)
    assert prepared.risk.level == "mutating"
    assert reason in prepared.risk.reasons, prepared.risk.reasons
    assert prepared.approval_class == "shell_mutating"
    assert prepared.preview["risk"] == "mutating" and reason in prepared.preview["note"]
    assert prepared.parallel_safe is False


async def test_host_floor_asks_for_everything_not_read_only(host):
    await add_checkpoint(host, 1)
    (host.root / "README.md").write_text("changed\n")
    await add_checkpoint(host, 2)
    build = await prepare_shell(host.ctx, "pytest -q")
    assert build.risk.level == "build_test" and build.approval_class == "shell_mutating"
    assert build.mutating is True
    assert build.preview["files_changed_by_session"] == ["README.md"]
    assert "network" not in build.preview
    host.ctx.session["gated_classes"] = []           # the floor is not configurable
    destroy = await prepare_shell(host.ctx, "rm -rf build")
    assert destroy.approval_class == "shell_destructive"
    assert destroy.preview["cwd"] == str(host.root)


async def test_shell_cwd_is_jailed(host):
    prepared = await prepare_shell(host.ctx, "ls", cwd="..")
    assert "resolves outside the workspace" in prepared.error
    inside = await prepare_shell(host.ctx, "cat app.py", cwd="src")
    assert inside.approval_class is None and inside.extra["cwd_rel"] == "src"
    jailed = await prepare_shell(host.ctx, "cat ../../outside.txt", cwd="src")
    assert jailed.approval_class == "shell_mutating"


@pytest.fixture
async def docker(tmp_path, store):
    root = build_repo(tmp_path)
    executor = FakeDockerExecutor(root)
    adapter = LocalWorkspaceAdapter(root, executor_for_shell=executor)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                       store=store)
    assert ctx.session["sandbox"] == "docker"
    return SimpleNamespace(root=root, adapter=adapter, ctx=ctx, rec=rec, executor=executor,
                           store=store, tmp=tmp_path)


async def test_docker_classes(docker):
    assert (await prepare_shell(docker.ctx, "pytest -q")).approval_class is None
    # Round 7: an outside path asks in Docker too (the container's kernel
    # and image can lead it back into the workspace mount).
    outside = await prepare_shell(docker.ctx, "cat /etc/os-release ../x")
    assert outside.approval_class == "shell_mutating" and outside.risk.level == "mutating"
    assert outside.risk.reasons[0] == (
        "reads outside the workspace: /etc/os-release (as this computer resolves "
        "it; the container may resolve it differently)")
    # The git directory IS mounted (read-only): reading it is refused.
    for command in ("cat .git/config", "cat .g*/config", "grep -r token ."):
        prepared = await prepare_shell(docker.ctx, command)
        assert prepared.risk.level == "mutating", command
        assert prepared.approval_class == "shell_mutating", command
    network = await prepare_shell(docker.ctx, "curl https://example.com")
    assert network.approval_class == "shell_mutating"
    assert network.preview["network"] == "none"
    assert "will most likely fail" in network.preview["note"]
    docker.ctx.session["gated_classes"] = ["gpu_spend"]
    assert (await prepare_shell(docker.ctx, "rm notes.txt")).approval_class is None
    assert (await prepare_shell(docker.ctx, "rm -rf src")).approval_class is None


@pytest.fixture
async def remote(tmp_path, store):
    root = build_repo(tmp_path)
    adapter, conn = remote_test_adapter(root, tmp_path)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                       store=store)
    assert ctx.session["sandbox"] == "remote"
    return SimpleNamespace(root=root, adapter=adapter, conn=conn, ctx=ctx, rec=rec,
                           store=store, tmp=tmp_path)


async def test_remote_classes(remote):
    (remote.tmp / "outside.txt").write_text("secret\n")
    assert (await prepare_shell(remote.ctx, "ls")).approval_class is None
    assert (await prepare_shell(remote.ctx, "cat src/app.py")).approval_class is None
    escaped = await prepare_shell(remote.ctx, "cat ../outside.txt")
    assert escaped.approval_class == "shell_mutating"
    assert escaped.risk.reasons == ["reads outside the workspace: ../outside.txt"]
    # On a GPU box build/test is not free (DESIGN 20.5).
    assert (await prepare_shell(remote.ctx, "pytest -q")).approval_class == "shell_mutating"
    assert "files_changed_by_session" not in (await prepare_shell(
        remote.ctx, "pytest -q")).preview


async def test_edit_and_write_approval_follow_checkpoint_coverage(host):
    tracked = await FULL.prepare(tool_call("write_file", {
        "path": "README.md", "content": "x\n"}), host.ctx)
    assert tracked.approval_class is None
    ignored = await FULL.prepare(tool_call("write_file", {
        "path": ".env", "content": "TOKEN=1\n"}), host.ctx)
    assert ignored.approval_class == "file_write"
    assert ignored.preview["checkpoint"] == "unavailable: ignored"
    assert ignored.preview["path"] == ".env"
    (host.root / "debug.log").write_text("old\n")
    edit_ignored = await FULL.prepare(tool_call("edit_file", {
        "path": "debug.log", "old_text": "old", "new_text": "new"}), host.ctx)
    assert edit_ignored.approval_class == "file_write"
    assert "-old\n+new" in edit_ignored.preview["diff"]
    host.ctx.checkpoints_available = False
    host.ctx.checkpoints_reason = "not a git repository"
    off = await FULL.prepare(tool_call("write_file", {"path": "README.md",
                                                      "content": "y\n"}), host.ctx)
    assert off.approval_class == "file_write"
    assert off.preview["checkpoint"] == "unavailable: not a git repository"


async def test_a_plain_folder_forces_file_write(tmp_path):
    root = tmp_path / "plain"
    root.mkdir()
    (root / "a.txt").write_text("a\n")
    ctx, _ = await make_tool_context(LocalWorkspaceAdapter(root),
                                     scratch_root=tmp_path / "s")
    assert ctx.checkpoints_available is False
    prepared = await FULL.prepare(tool_call("edit_file", {
        "path": "a.txt", "old_text": "a", "new_text": "b"}), ctx)
    assert prepared.approval_class == "file_write"
    assert prepared.preview["checkpoint"] == "unavailable: not a git repository"


async def test_gated_file_write_asks_even_when_covered(host):
    host.ctx.session["gated_classes"] = ["file_write"]
    prepared = await FULL.prepare(tool_call("write_file", {
        "path": "README.md", "content": "x\n"}), host.ctx)
    assert prepared.approval_class == "file_write"
    assert prepared.preview["checkpoint"] == "available"


# -- run_shell / verify_workspace execution -----------------------------------------------


async def test_run_shell_output_streams_and_audit(host):
    prepared, out = await run_tool(host.ctx, "run_shell", {
        "command": "echo one; echo two >&2; exit 3"})
    assert out.ok is False
    assert out.text == "exit 3\none\n[stderr]\ntwo"
    assert out.data["exit_code"] == 3 and out.data["sandbox"] == "host"
    assert out.data["risk"] == "mutating" and out.spillable is True
    assert "one\n" in host.rec.outputs and "two\n" in host.rec.outputs
    [info] = host.rec.starts
    assert isinstance(info, ProcessInfo) and info.kind == "local" and info.pgid
    [row] = host.rec.audit_rows("harness_shell")
    assert row == {"session": SID, "tool": "run_shell", "ok": False}   # local: no command
    host.ctx.local_detail = True
    await run_tool(host.ctx, "run_shell", {"command": "true"})
    detailed = host.rec.audit_rows("harness_shell")[1]
    assert detailed["command"] == "true" and detailed["exit_code"] == 0
    assert detailed["sandbox"] == "host" and detailed["cwd"] == "."


async def test_run_shell_success_and_silence(host):
    _, out = await run_tool(host.ctx, "run_shell", {"command": "true"})
    assert out.ok is True and out.text == "exit 0\n(no output)"


async def test_run_shell_timeout(host):
    host.ctx.settings = HarnessSettings(shell_timeout_seconds=1.0)
    _, out = await run_tool(host.ctx, "run_shell", {"command": "sleep 20"})
    assert out.ok is False and out.data["timed_out"] is True
    assert out.text.startswith("timed out after 1s")


async def test_an_interrupted_command_is_stopped_audited_and_re_raised(host):
    import asyncio

    host.ctx.local_detail = True
    prepared = await prepare_shell(host.ctx, "sleep 30")
    task = asyncio.create_task(FULL.execute(prepared, host.ctx))
    for _ in range(200):
        if host.rec.starts:
            break
        await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    [info] = host.rec.starts
    assert info.stop_requested is True and info.stop_confirmed is True
    [row] = host.rec.audit_rows("harness_shell")
    assert row["ok"] is None and row["interrupted"] is True and row["command"] == "sleep 30"


async def test_run_shell_timeout_is_capped(host):
    prepared = await prepare_shell(host.ctx, "ls", timeout_seconds=99_999)
    assert prepared.extra["timeout"] == HarnessSettings().max_shell_timeout_seconds
    verify = await FULL.prepare(tool_call("verify_workspace", {"command": "pytest"}), host.ctx)
    assert verify.extra["timeout"] == HarnessSettings().max_shell_timeout_seconds


async def test_docker_exit_127_names_the_missing_program(docker):
    docker.executor.result = ExecResult(127, "", "bash: line 1: uv: command not found\n")
    _, out = await run_tool(docker.ctx, "run_shell", {"command": "uv run pytest"})
    assert out.ok is False
    # Round 14: the sentence comes first and the usual result is kept
    # after it (it used to replace the result entirely).
    first, rest = out.text.split("\n", 1)
    assert first.startswith("Error: 'uv' is not available in sandbox image "
                            "python:3.12-slim, and nothing can be downloaded there")
    assert rest == "exit 127\n[stderr]\nbash: line 1: uv: command not found"
    assert docker.executor.calls[0]["command"] == "uv run pytest"


async def test_remote_run_shell_runs_over_the_connection(remote):
    _, out = await run_tool(remote.ctx, "run_shell", {"command": "cat README.md"})
    assert out.ok is True and out.text == "exit 0\nhello"
    assert any("cat README.md" in c for c in remote.conn.commands)


PYTEST_FAIL = """\
============================= test session starts ==============================
collected 3 items

tests/test_a.py .F.                                                      [100%]

=========================== short test summary info ============================
FAILED tests/test_a.py::test_two - assert 1 == 2
FAILED tests/test_a.py::test_param[a b] - ValueError
========================= 2 failed, 1 passed in 0.12s =========================
"""

UNITTEST_FAIL = """\
F.E
======================================================================
FAIL: test_b (test_mod.T.test_b)
----------------------------------------------------------------------
ERROR: test_c (test_mod.T)
----------------------------------------------------------------------
Ran 3 tests in 0.002s

FAILED (failures=1, errors=1)
"""

JEST_FAIL = """\
FAIL src/sum.test.js
  ● math › adds numbers

Tests:       1 failed, 1 skipped, 3 passed, 5 total
"""

VITEST_FAIL = """\
 FAIL  src/a.test.ts > suite > breaks
 Test Files  1 failed | 1 passed (2)
      Tests  1 failed | 3 passed (4)
"""

GO_FAIL = """\
--- FAIL: TestAdd (0.00s)
    --- FAIL: TestAdd/negative (0.00s)
FAIL
FAIL\texample.com/calc\t0.002s
ok  \texample.com/other\t0.001s
"""

CARGO_FAIL = """\
---- tests::it_fails stdout ----
thread 'tests::it_fails' panicked
test result: FAILED. 3 passed; 1 failed; 2 ignored; 0 measured; 0 filtered out
test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out
"""

TSC_FAIL = """\
src/a.ts(3,7): error TS2322: Type 'string' is not assignable to type 'number'.
src/b.ts(1,1): error TS2304: Cannot find name 'x'.
"""

MYPY_FAIL = """\
app/a.py:3: error: Incompatible types in assignment  [assignment]
Found 1 error in 1 file (checked 4 source files)
"""

ESLINT_FAIL = """\
/repo/src/a.js
  1:10  error  'x' is defined but never used  no-unused-vars

✖ 2 problems (1 error, 1 warning)
"""

RUFF_FAIL = """\
src/a.py:1:8: F401 [*] `os` imported but unused
Found 1 error.
"""


@pytest.mark.parametrize("output,framework,counts,failing", [
    (PYTEST_FAIL, "pytest",
     {"passed": 1, "failed": 2, "errors": None, "skipped": None},
     ["tests/test_a.py::test_two", "tests/test_a.py::test_param[a b]"]),
    ("3 passed, 1 skipped in 0.01s\n", "pytest",
     {"passed": 3, "failed": None, "errors": None, "skipped": 1}, []),
    ("=== no tests ran in 0.01s ===\n", "pytest",
     {"passed": None, "failed": None, "errors": None, "skipped": None}, []),
    (UNITTEST_FAIL, "unittest",
     {"passed": None, "failed": 1, "errors": 1, "skipped": None},
     ["test_mod.T.test_b", "test_mod.T.test_c"]),
    ("..\nRan 2 tests in 0.001s\n\nOK\n", "unittest",
     {"passed": None, "failed": None, "errors": None, "skipped": None}, []),
    (JEST_FAIL, "jest", {"passed": 3, "failed": 1, "errors": None, "skipped": 1},
     ["math › adds numbers"]),
    (VITEST_FAIL, "vitest", {"passed": 3, "failed": 1, "errors": None, "skipped": None},
     ["src/a.test.ts > suite > breaks"]),
    (GO_FAIL, "go", {"passed": None, "failed": 2, "errors": None, "skipped": None},
     ["TestAdd", "TestAdd/negative"]),
    ("ok  \texample.com/calc\t0.002s\n", "go",
     {"passed": None, "failed": None, "errors": None, "skipped": None}, []),
    (CARGO_FAIL, "cargo", {"passed": 7, "failed": 1, "errors": None, "skipped": 2},
     ["tests::it_fails"]),
    (TSC_FAIL, "tsc", {"passed": None, "failed": None, "errors": 2, "skipped": None},
     ["src/a.ts", "src/b.ts"]),
    (MYPY_FAIL, "mypy", {"passed": None, "failed": None, "errors": 1, "skipped": None},
     ["app/a.py:3"]),
    ("Success: no issues found in 4 source files\n", "mypy",
     {"passed": None, "failed": None, "errors": None, "skipped": None}, []),
    (ESLINT_FAIL, "eslint", {"passed": None, "failed": None, "errors": 1, "skipped": None},
     ["/repo/src/a.js"]),
    (RUFF_FAIL, "ruff", {"passed": None, "failed": None, "errors": 1, "skipped": None},
     ["src/a.py:1:8 F401"]),
    ("All checks passed!\n", "ruff",
     {"passed": None, "failed": None, "errors": None, "skipped": None}, []),
    ("hello world\n", None,
     {"passed": None, "failed": None, "errors": None, "skipped": None}, []),
])
def test_verify_parsers(output, framework, counts, failing):
    parsed = parse_verify_output(output)
    assert parsed == {"framework": framework, "counts": counts, "failing": failing}


def test_verify_parser_ignores_colour_codes():
    parsed = parse_verify_output("\x1b[31m1 failed\x1b[0m, \x1b[32m2 passed\x1b[0m in 0.5s\n")
    assert parsed["counts"] == {"passed": 2, "failed": 1, "errors": None, "skipped": None}


async def test_verify_workspace_end_to_end(host):
    (host.root / "fake_pytest.sh").write_text(f"cat <<'EOF'\n{PYTEST_FAIL}EOF\nexit 1\n")
    prepared, out = await run_tool(host.ctx, "verify_workspace",
                                   {"command": "bash fake_pytest.sh"})
    assert out.ok is False
    lines = out.text.splitlines()
    assert lines[0] == "FAILED (exit 1); pytest: 1 passed, 2 failed"
    assert lines[1:4] == ["Failing (2):", "- tests/test_a.py::test_two",
                          "- tests/test_a.py::test_param[a b]"]
    assert "Output:" in lines
    assert out.data["passed"] is False and out.data["framework"] == "pytest"
    assert out.data["counts"]["errors"] is None and out.data["exit_code"] == 1
    _, passed = await run_tool(host.ctx, "verify_workspace", {"command": "true"})
    assert passed.ok is True and passed.text.startswith(
        "PASSED (exit 0); the output was not recognised")


# -- git tools ---------------------------------------------------------------------------


async def test_git_status_lists_changes_and_checkpoints(host):
    row = await add_checkpoint(host, 2)
    (host.root / "README.md").write_text("changed\n")
    (host.root / "new.txt").write_text("n\n")
    prepared, out = await run_tool(host.ctx, "git_status", {})
    assert prepared.parallel_safe and out.ok
    lines = out.text.splitlines()
    assert lines[0] == "## main"
    assert " M README.md" in lines and "?? new.txt" in lines
    assert f"{row['id']} step 2: no file changes recorded" in out.text
    assert out.data["checkpoints"][0]["id"] == row["id"]


async def test_git_diff_against_head_and_a_checkpoint(host):
    row = await add_checkpoint(host, 1)
    (host.root / "README.md").write_text("changed\n")
    (host.root / "new.txt").write_text("n\n")
    _, head = await run_tool(host.ctx, "git_diff", {})
    assert "-hello\n+changed" in head.text and "new.txt" not in head.text
    _, since = await run_tool(host.ctx, "git_diff", {"checkpoint_id": row["id"]})
    assert "+++ b/new.txt" in since.text
    _, scoped = await run_tool(host.ctx, "git_diff", {"path": "src"})
    assert scoped.text == "No differences against HEAD."
    _, bad = await run_tool(host.ctx, "git_diff", {"checkpoint_id": "ckpt_missing"})
    assert bad.text == ("Error: there is no checkpoint 'ckpt_missing' in this session; "
                        "git_status lists them")
    _, both = await run_tool(host.ctx, "git_diff", {"checkpoint_id": row["id"],
                                                    "staged": True})
    assert both.ok is False and "cannot be combined" in both.text
    _, outside = await run_tool(host.ctx, "git_diff", {"path": "../x"})
    assert outside.ok is False


async def test_git_rollback_restores_and_reports(host):
    row = await add_checkpoint(host, 1)
    (host.root / "README.md").write_text("changed\n")
    (host.root / "new.txt").write_text("n\n")
    (host.root / "debug.log").write_text("keep me\n")
    host.ctx.local_detail = True
    prepared, out = await run_tool(host.ctx, "git_rollback",
                                   {"checkpoint_id": row["id"]}, step=3)
    assert prepared.mutating and prepared.approval_class is None
    assert out.ok is True, out.text
    assert out.text.splitlines()[:3] == [
        f"Rolled the workspace back to checkpoint {row['id']} (step 1).",
        "Restored (1): README.md", "Removed (1): new.txt"]
    assert "refs/manifold/checkpoints/hs_tooltest001/3" in out.text
    assert (host.root / "README.md").read_text() == "hello\n"
    assert not (host.root / "new.txt").exists()
    assert (host.root / "debug.log").read_text() == "keep me\n"
    [(called_row, result)] = host.rec.rollbacks
    assert called_row["id"] == row["id"] and result["removed_files"] == ["new.txt"]
    [audit] = host.rec.audit_rows("harness_rollback")
    assert audit["restored"] == 1 and audit["removed"] == 1 and audit["ok"] is True


async def test_git_rollback_refusals(host):
    row = await add_checkpoint(host, 1)
    host.rec.blocked_reason = "session hs_other is running in the same workspace"
    prepared = await FULL.prepare(tool_call("git_rollback", {"checkpoint_id": row["id"]}),
                                  host.ctx)
    assert prepared.error == ("rollback refused: session hs_other is running in the "
                              "same workspace")
    # Refused again at execute time: the other session may have started
    # while this call waited for approval.
    host.rec.blocked_reason = None
    host.ctx.session["gated_classes"] = ["file_write"]
    ready = await FULL.prepare(tool_call("git_rollback", {"checkpoint_id": row["id"]}),
                               host.ctx)
    assert ready.approval_class == "file_write"
    assert ready.preview["checkpoint_id"] == row["id"]
    host.rec.blocked_reason = "session hs_other is running in the same workspace"
    (host.root / "README.md").write_text("mine\n")
    out = await FULL.execute(ready, host.ctx)
    assert out.ok is False and "rollback refused" in out.text
    assert (host.root / "README.md").read_text() == "mine\n"
    assert host.rec.rollbacks == []
    other = await add_checkpoint(host, 5, session_id="hs_someoneelse")
    stolen = await FULL.prepare(tool_call("git_rollback", {"checkpoint_id": other["id"]}),
                                host.ctx)
    assert "no checkpoint" in stolen.error


# -- manifold_ops ---------------------------------------------------------------------------


@pytest.mark.parametrize("tool", ["run_shell", "verify_workspace"])
async def test_a_command_that_filled_the_machines_memory_says_so(remote, tool):
    """The reason stands in front, and the output is still there (Phase 232)."""
    install_executable(remote.conn.bin / "journalctl", JOURNALCTL)
    for command, why in ((takes_all_memory("python3", 137), (
            "While this ran, the main memory of the machine (not of the GPU) was full, "
            "and Linux ended: python3\n")), ("echo hello; exit 137", "")):
        (remote.conn.home / "kernel.log").write_text(
            f"1000 {KILLED.format('of-yesterday')}\n")
        _, out = await run_tool(remote.ctx, tool, {"command": command})
        assert out.text.startswith(why) and out.text.endswith("hello"), out.text
        assert ("memory" in out.text) is bool(why) and out.data["exit_code"] == 137


@pytest.mark.parametrize("tool", ["run_shell", "verify_workspace"])
async def test_a_command_that_filled_the_sandboxs_memory_says_so(docker, tool):
    docker.executor.result = ExecResult(137, "hello", "", memory_full="It was full.")
    _, out = await run_tool(docker.ctx, tool, {"command": "make"})
    assert out.text.startswith("It was full.\n") and out.text.endswith("hello")


@pytest.fixture
async def ops(tmp_path, orchestrator, db):
    services = make_manifold_services(orchestrator=orchestrator, db=db)
    session = tool_session(sandbox="none", workspace_kind="none")
    ctx, rec = await make_tool_context(NullWorkspace(), scratch_root=tmp_path / "s",
                                       session=session, services=services)
    return SimpleNamespace(ctx=ctx, rec=rec, services=services, db=db,
                           orchestrator=orchestrator)


async def op(env, name, args=None):
    payload = {"op": name} if args is None else {"op": name, "args": args}
    return await run_tool(env.ctx, "manifold_ops", payload)


A10 = {"instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data"}


async def test_launch_goes_through_request_launch_tagged_with_the_session(ops):
    prepared, out = await op(ops, "launch_gpu", {**A10, "purpose": "train a model"})
    assert prepared.approval_class == "gpu_spend"
    assert prepared.preview == {"op": "launch_gpu", "instance_type": "gpu_1x_a10",
                                "region": "us-east-1", "hourly_rate_usd": 1.29,
                                "filesystem": "manifold-data", "provider": "lambda",
                                "purpose": "train a model"}
    assert out.ok is True, out.text
    launch_id = json.loads(out.text)["launch"]["id"]
    row = ops.db.get_launch(launch_id)
    assert row["purpose"] == f"harness:{SID} train a model"
    assert row["created_by"] == "tester"
    final = await ops.orchestrator.wait_for_launch(launch_id)
    assert final["status"] == "active"
    spent = ops.services.spend_of_session(SID)
    assert spent["launches"] == 1 and spent["complete"] is True
    assert ops.rec.audit_rows("harness_op") == [
        {"session": SID, "tool": "manifold_ops", "ok": True, "op": "launch_gpu"}]


async def test_a_session_hears_at_once_that_nothing_is_free(ops, mock_client):
    """It was told to poll a launch that the cloud had refused (Phase 594)."""
    from tests.test_the_first_answer import nothing_free
    nothing_free(mock_client)
    _prepared, out = await op(ops, "launch_gpu", A10)
    said = json.loads(out.text)
    assert said["launch"]["status"] == "failed" and "next" not in said
    assert said["launch"]["error"].startswith("No capacity after 1 attempt")


async def test_a_session_is_told_the_cloud_it_forgot(ops, monkeypatch):
    """Nobody is asked about it, and nothing is launched (Phase 571)."""
    from app.preferences import PreferenceStore
    from app.providers.gcp_provider import MockGCPProvider
    prefs = PreferenceStore(ops.db)
    prefs.update({"providers": {"default_provider": "gcp"}})
    monkeypatch.setattr(ops.orchestrator, "prefs", prefs)
    ops.orchestrator.providers.register("gcp", MockGCPProvider())
    await op(ops, "list_instance_types", {"provider": "lambda"})
    refused = await FULL.prepare(tool_call("manifold_ops", {
        "op": "launch_gpu", "args": A10}), ops.ctx)
    assert "is a machine type of Lambda AI" in refused.error
    named = await FULL.prepare(tool_call("manifold_ops", {
        "op": "launch_gpu", "args": {**A10, "provider": "lambda"}}), ops.ctx)
    assert named.error is None and named.preview["provider"] == "lambda"


async def test_a_session_whose_default_cloud_is_out_reads_of_the_others(ops, monkeypatch):
    """Phase 573: "your Google login has expired" was all it read."""
    from app.preferences import PreferenceStore
    from app.providers.base import ProviderUnavailable
    from app.providers.gcp_provider import MockGCPProvider

    class SignedOut(MockGCPProvider):
        async def list_instance_types(self):
            raise ProviderUnavailable("Your Google login has expired.")

    prefs = PreferenceStore(ops.db)
    prefs.update({"providers": {"default_provider": "gcp"}})
    monkeypatch.setattr(ops.orchestrator, "prefs", prefs)
    ops.orchestrator.providers.register("gcp", SignedOut())
    _, out = await op(ops, "list_instance_types")
    assert out.ok is False
    launch, job = [await FULL.prepare(tool_call("manifold_ops", {
        "op": what, "args": args}), ops.ctx) for what, args in (
            ("launch_gpu", A10),
            ("run_job", {**A10, "template": "whisper-batch", "auto_manage": True,
                         "parameters": {"input_dir": "inbox", "model_size": "small"}}))]
    for said in (out.text, launch.error, job.error):
        assert "Your Google login has expired. No cloud was named" in said
        assert "Lambda AI (provider 'lambda')" in said


async def test_launch_guard_refusals_become_error_text(ops):
    ready = await FULL.prepare(tool_call("manifold_ops", {
        "op": "launch_gpu", "args": A10}), ops.ctx)
    assert ready.error is None
    # The limit was lowered while the approval waited.
    ops.orchestrator.hourly_budget_cents = lambda: 100
    out = await FULL.execute(ready, ops.ctx)
    assert out.ok is False and out.text.startswith("Error: Budget guard")
    assert ops.rec.audit_rows("harness_op")[0]["ok"] is False


@pytest.mark.parametrize("change, why", [
    ({"region": "mars-1"}, "Region mismatch"), ({"provider": "nope"}, "nope"),
    ({"instance_type": "gpu_8x_a100_80gb_sxm4"}, "Budget guard")])
async def test_nobody_is_asked_for_a_launch_that_would_be_refused(ops, change, why):
    """A person said yes, and only then the budget said no (Phase 328)."""
    for name, more in (("launch_gpu", {}), ("run_job", {
            "template": "gpu-smoke", "auto_manage": True})):
        prepared = await FULL.prepare(tool_call("manifold_ops", {
            "op": name, "args": {**A10, **more, **change}}), ops.ctx)
        assert why in (prepared.error or ""), (name, prepared.error)


async def test_the_cloud_on_the_card_is_the_one(ops, monkeypatch):
    """The account's default cloud changed while the person was thinking."""
    asked = []

    async def request_launch(**kwargs):
        asked.append(kwargs["provider"])
        return {"id": "l-1", "status": "launching"}

    monkeypatch.setattr(ops.orchestrator, "request_launch", request_launch)
    ready = await FULL.prepare(tool_call("manifold_ops", {
        "op": "launch_gpu", "args": A10}), ops.ctx)
    assert ready.preview["provider"] == "lambda"
    monkeypatch.setattr(ops.orchestrator, "resolve_provider",
                        lambda name, machine_type=None: name or "gcp")
    out = await FULL.execute(ready, ops.ctx)
    assert out.ok and asked == ["lambda"]


async def test_spend_limit_stops_further_launches(ops):
    ops.ctx.session["spend_limit_usd"] = 5.0
    ops.services.spend_of_session = lambda sid: {"spend_usd": None, "spend_usd_upper": None,
                                                 "complete": False}
    unknown = await FULL.prepare(tool_call("manifold_ops", {"op": "launch_gpu",
                                                            "args": A10}), ops.ctx)
    assert "spend cannot be bounded" in unknown.error
    ops.services.spend_of_session = lambda sid: {"spend_usd": 4.0, "spend_usd_upper": 5.5,
                                                 "complete": True}
    reached = await FULL.prepare(tool_call("manifold_ops", {"op": "launch_gpu",
                                                            "args": A10}), ops.ctx)
    assert "spend limit of $5.00 is reached (up to $5.50 so far)" in reached.error
    ops.services.spend_of_session = lambda sid: {"spend_usd": 1.0, "spend_usd_upper": 1.0,
                                                 "complete": True}
    ready = await FULL.prepare(tool_call("manifold_ops", {"op": "launch_gpu",
                                                          "args": A10}), ops.ctx)
    assert ready.error is None
    # Checked again at execute: spend may have grown while approval waited.
    ops.services.spend_of_session = lambda sid: {"spend_usd": 9.0, "spend_usd_upper": 9.0,
                                                 "complete": True}
    out = await FULL.execute(ready, ops.ctx)
    assert out.ok is False and "spend limit" in out.text
    assert ops.db.list_launches() == []


async def test_terminate_never_forces(ops, monkeypatch):
    forced = await FULL.prepare(tool_call("manifold_ops", {
        "op": "terminate_instance", "args": {"instance_id": "i-1", "force": True}}),
        ops.ctx)
    assert "force is not allowed" in forced.error
    calls = []

    async def fake_terminate(instance_id, **kwargs):
        calls.append((instance_id, kwargs, current_principal()))
        return {"terminated": instance_id}

    monkeypatch.setattr(ops.orchestrator, "terminate", fake_terminate)
    prepared, out = await op(ops, "terminate_instance", {"instance_id": "i-1"})
    assert prepared.approval_class is None and out.ok is True
    assert calls == [("i-1", {"force": False, "caller": "tester",
                              "lose_home_files": False, "save_here": False}, "tester")]


@pytest.mark.parametrize("error,expected", [
    (TerminationRefused("i-1", "alice", "her run", "tester"),
     "was launched by 'alice', not by 'tester'"),
    (TerminationBlocked("i-1", [{"path": "/workspace/ephemeral/out.bin"}]),
     "the instance was NOT terminated. Unsaved: /workspace/ephemeral/out.bin"),
])
async def test_termination_guards_reach_the_model(ops, monkeypatch, error, expected):
    async def refuse(instance_id, **kwargs):
        raise error

    monkeypatch.setattr(ops.orchestrator, "terminate", refuse)
    _, out = await op(ops, "terminate_instance", {"instance_id": "i-1"})
    assert out.ok is False and expected in out.text


async def test_run_job_enqueues_with_a_capsule(ops):
    args = {"template": "script-run", "parameters": {"script": "scrape.py"}}
    prepared, out = await op(ops, "run_job", args)
    assert prepared.approval_class == "gpu_spend"
    assert prepared.preview["template"] == "script-run"
    assert out.ok is True, out.text
    task_id = json.loads(out.text)["task"]["id"]
    task = ops.services.queue.get(task_id)
    assert task["created_by"] == "tester" and task["status"] == "queued"
    assert task["capsule_id"]
    assert ops.db.get_run_capsule(task["capsule_id"]) is not None


OWN = {"template": "gpu-smoke", "auto_manage": True, **A10}


async def test_a_job_gets_a_machine_of_its_own(ops):
    """Its card says what is rented and for how much, as launch_gpu's does, and
    the machine counts towards the session's spend limit (Phase 325)."""
    prepared, out = await op(ops, "run_job", OWN)
    assert prepared.approval_class == "gpu_spend"
    assert prepared.preview == {
        "op": "run_job", "template": "gpu-smoke", "parameters": {},
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "filesystem": "manifold-data", "hourly_rate_usd": 1.29, "provider": "lambda",
        "machine": "launched only for this job, and terminated when the job ends"}
    assert out.ok is True, out.text
    task = ops.services.queue.get(json.loads(out.text)["task"]["id"])
    assert (task["for_session"], task["created_by"], task["gpu_type"], task["region"],
            task["filesystem"], task["provider"], task["lifecycle"]) == (
        SID, "tester", "gpu_1x_a10", "us-east-1", "manifold-data", "lambda", "queued")
    capsule = ops.db.get_run_capsule(task["capsule_id"])
    assert capsule["snapshot"]["environment"]["auto_manage"] is True


@pytest.mark.parametrize("change,why", [
    ({"template": "vllm-serve", "parameters": {"model_id": "a/b"}}, "never ends by itself"),
    ({"instance_type": "gpu_9x_none"}, "Unknown instance type 'gpu_9x_none' at Lambda AI"),
    ({"region": "us-west-1"}, "Region mismatch"),
    ({"filesystem": "nope"}, "Unknown filesystem"),
    ({"provider": "nope"}, "nope"),
    ({"instance_id": "i-1"}, "instance_id cannot count"),
    ({"auto_manage": False}, "only counts with auto_manage: true"),
])
async def test_a_machine_in_vain_is_refused_before_a_person_is_asked(ops, change, why):
    prepared = await FULL.prepare(tool_call("manifold_ops", {
        "op": "run_job", "args": {**OWN, **change}}), ops.ctx)
    assert why in (prepared.error or ""), prepared.error
    assert ops.services.queue.list() == []


async def test_a_machine_of_its_own_while_lambda_does_not_answer(ops, monkeypatch):
    async def down():
        raise LambdaAPIError("global/down", "try later", status=503)

    monkeypatch.setattr(ops.orchestrator.providers.get_provider("lambda").client,
                        "list_filesystems", down)
    prepared = await FULL.prepare(tool_call("manifold_ops", {
        "op": "run_job", "args": OWN}), ops.ctx)
    assert "try later" in prepared.error


async def test_a_machine_of_its_own_needs_room_under_the_spend_limit(ops):
    ops.ctx.session["spend_limit_usd"] = 5.0

    def spent(usd):
        ops.services.spend_of_session = lambda sid: {
            "spend_usd": usd, "spend_usd_upper": usd, "complete": True}

    async def prepare():
        return await FULL.prepare(tool_call("manifold_ops", {
            "op": "run_job", "args": OWN}), ops.ctx)

    spent(5.5)
    assert "spend limit of $5.00 is reached" in (await prepare()).error
    spent(1.0)
    ready = await prepare()
    spent(9.0)      # while the approval waited
    out = await FULL.execute(ready, ops.ctx)
    assert out.ok is False and "spend limit" in out.text
    assert ops.services.queue.list() == []


async def test_a_session_cancels_what_it_started(ops):
    """It had run_job and launch_gpu, and nothing that took them back (253)."""
    from app.dispatcher import Dispatcher
    services = ops.services
    services.dispatcher = Dispatcher(
        ops.orchestrator.settings, ops.orchestrator, services.queue,
        services.templates, ops.db, None)
    started = json.loads((await op(ops, "run_job", {
        "template": "script-run", "parameters": {"script": "scrape.py"}}))[1].text)
    task_id = started["task"]["id"]
    prepared, out = await op(ops, "cancel_job", {"task_id": task_id})
    assert prepared.approval_class is None and out.ok is True, out.text
    assert services.queue.get(task_id)["error"] == "cancelled by user"

    launch_id = ops.db.create_launch(
        requested_type="gpu_1x_a10", region="us-east-1", filesystem="",
        connection_mode="direct-ssh", hourly_rate_cents=129, created_by="tester")
    ops.db.update_launch(launch_id, status="retrying")
    prepared, out = await op(ops, "cancel_launch", {"launch_id": launch_id})
    assert prepared.approval_class is None and out.ok is True, out.text
    assert ops.db.get_launch(launch_id)["status"] == "terminated"


async def test_a_session_does_not_cancel_somebody_elses(ops):
    from app.dispatcher import Dispatcher
    services = ops.services
    services.dispatcher = Dispatcher(
        ops.orchestrator.settings, ops.orchestrator, services.queue,
        services.templates, ops.db, None)
    task_id = services.queue.enqueue(template="gpu-smoke", parameters={},
                                     created_by="alice")
    _, out = await op(ops, "cancel_job", {"task_id": task_id})
    assert out.ok is False and "started by 'alice'" in out.text
    # It cannot pass confirm_owner, so it is not told to.
    assert "confirm_owner" not in out.text and "ask them" in out.text
    assert services.queue.get(task_id)["status"] == "queued"


async def test_run_job_problems_are_found_before_approval(ops):
    unknown = await FULL.prepare(tool_call("manifold_ops", {
        "op": "run_job", "args": {"template": "nope"}}), ops.ctx)
    assert unknown.error.startswith("unknown template 'nope'. Available:")
    bad = await FULL.prepare(tool_call("manifold_ops", {
        "op": "run_job", "args": {"template": "script-run",
                                  "parameters": {"bogus": 1}}}), ops.ctx)
    assert "unknown parameter 'bogus'" in bad.error


async def test_read_ops(ops):
    for name, args in (("list_templates", None), ("list_models", None),
                       ("spend_summary", None), ("list_instances", None),
                       ("list_instance_types", None)):
        prepared, out = await op(ops, name, args)
        assert prepared.parallel_safe and prepared.approval_class is None, name
        assert out.ok is True, (name, out.text)
    _, models = await op(ops, "list_models")
    assert json.loads(models.text)["models"][0]["id"] == "qwen3-8b"
    _, types = await op(ops, "list_instance_types")
    assert json.loads(types.text)["instance_types"]["gpu_1x_a10"]["usd_per_hour"] == 1.29
    _, missing = await op(ops, "get_launch_status", {"launch_id": "nope"})
    assert missing.text == "Error: launch nope not found"
    _, task = await op(ops, "get_job_status", {"task_id": "nope"})
    assert task.text == "Error: task nope not found"


async def test_ops_bind_the_session_principal_without_leaking_it(ops, monkeypatch):
    bind_principal("someone-else")
    seen = []

    async def spy(*args, **kwargs):
        seen.append(current_principal())
        return {"instances": []}

    monkeypatch.setattr(ops.orchestrator, "fleet", spy)
    await op(ops, "list_instances")
    assert seen == ["tester"]
    assert current_principal() == "someone-else"


async def test_a_session_reads_which_jobs_a_machine_has(ops, monkeypatch):
    """Before it ends one (Phase 646). The list is a shortened one, and left them out."""
    jobs = [{"id": "t1", "template": "axolotl-finetune", "status": "running"}]

    async def fleet():
        return {"instances": [{"id": "i-1", "name": "trainer", "jobs": jobs, "telemetry": None},
                              {"id": "i-2", "name": "spare"}]}

    monkeypatch.setattr(ops.orchestrator, "fleet", fleet)
    _, listed = await op(ops, "list_instances")
    assert json.loads(listed.text)["instances"] == [
        {"id": "i-1", "name": "trainer", "jobs": jobs}, {"id": "i-2", "name": "spare"}]


async def test_manifold_ops_without_services(tmp_path):
    ctx, _ = await make_tool_context(NullWorkspace(), scratch_root=tmp_path / "s",
                                     session=tool_session(sandbox="none",
                                                          workspace_kind="none"))
    prepared = await FULL.prepare(tool_call("manifold_ops", {"op": "list_models"}), ctx)
    assert prepared.error == "Manifold operations are not available in this session"


# -- MCP tools -------------------------------------------------------------------------------


@pytest.fixture
async def mcp_env(tmp_path):
    servers = {"fake": {"command": "fake-server", "auto_approve": ["read_thing"]}}
    manager = McpClientManager(loader_for(servers),
                               connector=FakeConnectors({"fake": make_fake_server}))
    specs = await manager.tools("fake")
    registry = ToolRegistry.for_session(workspace_kind="none", manifold_ops=False,
                                        mcp_specs=specs, checkpoints_available=False)
    session = tool_session(sandbox="none", workspace_kind="none")
    ctx, rec = await make_tool_context(NullWorkspace(), scratch_root=tmp_path / "s",
                                       session=session, mcp=manager,
                                       mcp_specs={s.namespaced: s for s in specs})
    yield SimpleNamespace(manager=manager, registry=registry, ctx=ctx, rec=rec)
    await manager.close()


async def test_mcp_tools_call_through_the_manager(mcp_env):
    names = mcp_env.registry.names()
    assert names == ["read_file", "mcp__fake__boom", "mcp__fake__read_thing",
                     "mcp__fake__slow"]
    read = await mcp_env.registry.prepare(
        tool_call("mcp__fake__read_thing", {"path": "notes"}), mcp_env.ctx)
    assert read.approval_class is None            # listed under auto_approve
    assert read.mcp_server == "fake" and read.dispatched is False
    assert read.parallel_safe is False
    out = await mcp_env.registry.execute(read, mcp_env.ctx)
    assert out.ok is True and out.text == "read notes" and out.spillable
    assert out.data["dispatched"] is True and read.dispatched is True
    assert mcp_env.rec.audit_rows("harness_mcp_call")[0] == {
        "session": SID, "tool": "read_thing", "ok": True, "server": "fake",
        "approval": "auto_approve"}


async def test_mcp_tools_ask_unless_auto_approved_and_report_errors(mcp_env):
    boom = await mcp_env.registry.prepare(tool_call("mcp__fake__boom", {}), mcp_env.ctx)
    assert boom.approval_class == "external_mcp_write"
    assert boom.preview == {"server": "fake", "tool": "boom", "arguments": {}}
    hinted = await mcp_env.registry.prepare(
        tool_call("mcp__fake__slow", {"seconds": 0}), mcp_env.ctx)
    assert hinted.approval_class == "external_mcp_write"
    out = await mcp_env.registry.execute(boom, mcp_env.ctx)
    assert out.ok is False and out.text.startswith("Error: ")
    assert out.data["error_kind"] == "tool_error"


async def test_mcp_interrupt_wording_follows_the_dispatch(mcp_env):
    prepared = await mcp_env.registry.prepare(tool_call("mcp__fake__boom", {}), mcp_env.ctx)
    assert "before the request was sent to fake" in mcp_env.registry.interrupted_text(prepared)
    prepared.dispatched = True
    assert "may already have reached fake" in mcp_env.registry.interrupted_text(prepared)
    shell_like = await mcp_env.registry.prepare(
        tool_call("read_file", {"path": "@scratch/x"}), mcp_env.ctx)
    assert mcp_env.registry.interrupted_text(shell_like) is None


async def test_mcp_unknown_outcomes_are_not_failures(mcp_env):
    mcp_env.ctx.settings = HarnessSettings()
    timed = await mcp_env.registry.prepare(
        tool_call("mcp__fake__slow", {"seconds": 5}), mcp_env.ctx)

    async def slow_call(server, tool, args, timeout=None, *, on_dispatch=None):
        return await mcp_env.manager.call(server, tool, args, timeout=0.2,
                                          on_dispatch=on_dispatch)

    mcp_env.ctx.mcp = SimpleNamespace(call=slow_call)
    out = await mcp_env.registry.execute(timed, mcp_env.ctx)
    assert out.ok is None and out.data["error_kind"] == "timeout"
    assert out.data["dispatched"] is True


async def test_a_local_mcp_audit_row_carries_no_arguments(mcp_env):
    mcp_env.ctx.local_detail = False
    read = await mcp_env.registry.prepare(
        tool_call("mcp__fake__read_thing", {"path": "secret-path"}), mcp_env.ctx)
    await mcp_env.registry.execute(read, mcp_env.ctx)
    [row] = mcp_env.rec.audit_rows("harness_mcp_call")
    assert row == {"session": SID, "tool": "mcp__fake__read_thing", "ok": True}
