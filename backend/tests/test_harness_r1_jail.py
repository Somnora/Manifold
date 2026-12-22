"""Phase 119, review round 1: regressions for the shell and file-search jail.

Each section names the review finding it pins (conf0 ... conf24 in the
round-1 results). The shell tests go through the real ToolRegistry.prepare
on a host LocalWorkspaceAdapter, and on a RemoteGpuWorkspaceAdapter over
LocalBashConnection (local bash plays the GPU box) where the finding covers
remote sessions. "Asks first" means prepare() returned an approval class:
the runtime then waits for a human before running anything.

Nothing here uses the network, Docker or a real model. Every secret is a
fake planted in a temp folder.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.db import Database
from app.harness import checkpoints as ck
from app.harness import workspace as ws
from app.harness.persistence import HarnessStore
from app.harness.risk import RISKS, classify
from app.harness.tools import ToolRegistry
from app.harness.workspace import (
    ExecResult,
    LocalExecutor,
    LocalWorkspaceAdapter,
    ProcessInfo,
    RemoteGpuWorkspaceAdapter,
    RootRefused,
    SshExecutor,
    WorkspaceError,
)
from tests.harness_support import (
    LocalBashConnection,
    Reply,
    ScriptedModel,
    build_runtime,
    call,
    git_test,
    isolate_home,
    make_git_repo,
    make_tool_context,
    tool_call,
    wait_run_end,
    wait_until,
)

SID = "hs_tooltest001"
TOKEN = "ghp_FAKETOKEN123"
FULL = ToolRegistry.for_session(workspace_kind="local", manifold_ops=False, mcp_specs=[],
                                checkpoints_available=True)
REMOTE = ToolRegistry.for_session(workspace_kind="remote_gpu", manifold_ops=False,
                                  mcp_specs=[], checkpoints_available=True)


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


def build_repo(path: Path) -> Path:
    """A repository whose origin URL holds a (fake) token, as a clone with
    https://user:TOKEN@host does."""
    root = make_git_repo(path, {"README.md": "hello\n", "src/app.py": "x = 1\n",
                                ".gitignore": "*.log\n"})
    git_test(root, "remote", "add", "origin", f"https://user:{TOKEN}@github.com/x/y.git")
    return Path(os.path.realpath(root))


def add_pnpm_link(root: Path) -> None:
    """node_modules/foo -> .pnpm/foo@1/node_modules/foo: three levels deeper
    than its own name, exactly as pnpm lays out every dependency."""
    target = root / ".pnpm" / "foo@1" / "node_modules" / "foo"
    target.mkdir(parents=True)
    (target / "index.js").write_text("module.exports = 1\n")
    (root / "node_modules").mkdir()
    os.symlink(target, root / "node_modules" / "foo")


@pytest.fixture
def store(tmp_path):
    db = Database(str(tmp_path / "harness.db"))
    yield HarnessStore(db)
    db.close()


@pytest.fixture
async def host(tmp_path, store):
    """A host-sandbox local session on a repo at <tmp>/ws/repo, with a
    secret two levels above the root (<tmp>/SECRET.txt)."""
    root = build_repo(tmp_path / "ws" / "repo")
    (tmp_path / "SECRET.txt").write_text("top-secret-outside-root\n")
    adapter = LocalWorkspaceAdapter(root)
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                       store=store)
    assert ctx.session["sandbox"] == "host"
    return SimpleNamespace(root=root, adapter=adapter, ctx=ctx, rec=rec, tmp=tmp_path,
                           store=store)


@pytest.fixture
async def remote(tmp_path, store):
    """A remote_gpu session; the "box" is local bash over LocalBashConnection.
    The allowed remote root is <tmp>/box, the workspace <tmp>/box/ws/repo."""
    box = tmp_path / "box"
    root = build_repo(box / "ws" / "repo")
    (box / "SECRET.txt").write_text("top-secret-outside-root\n")
    conn = LocalBashConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-jail", session_id=SID)
    adapter = RemoteGpuWorkspaceAdapter("i-jail", str(root), executor,
                                        allowed_roots=(os.path.realpath(box),))
    ctx, rec = await make_tool_context(adapter, scratch_root=tmp_path / "scratch",
                                       store=store)
    assert ctx.session["sandbox"] == "remote"
    return SimpleNamespace(root=root, adapter=adapter, ctx=ctx, rec=rec, tmp=tmp_path,
                           box=box, conn=conn)


async def prepare(env, name, args, *, registry=FULL):
    return await registry.prepare(tool_call(name, args), env.ctx)


async def shell(env, command, *, cwd=None, registry=FULL):
    args = {"command": command}
    if cwd is not None:
        args["cwd"] = cwd
    return await prepare(env, "run_shell", args, registry=registry)


async def run(env, name, args, *, registry=FULL):
    prepared = await prepare(env, name, args, registry=registry)
    return prepared, await registry.execute(prepared, env.ctx)


def assert_asks(prepared, command=""):
    """The command would wait for a human: an approval class, a level above
    read_only, and not run in a parallel group."""
    assert prepared.error is None, (command, prepared.error)
    assert prepared.approval_class is not None, (command, prepared.risk)
    assert prepared.risk.level != "read_only", (command, prepared.risk)
    assert prepared.parallel_safe is False, command


# == conf0: a bash comment no longer hides a command ======================================


def _hidden(tmp: Path) -> list[str]:
    outside = tmp / "outside-marker"
    q = shlex.quote(str(outside))
    return [
        f"echo hi #'\ntouch {q}\n#'",
        f'echo hi #"\ntouch {q}\n#"',
        f"ls #'\ntouch {q}\n#'",
        f"cat README.md #'\ntouch {q}\n#'",
        f"ls;#'\ntouch {q}\n#'",
        f"echo $(ls #'\ntouch {q}\n#')",
        f"cat <<EOF\n'\nEOF\ntouch {q}\n'",
    ]


async def test_host_a_comment_hidden_command_asks_first(host):
    for command in _hidden(host.tmp):
        prepared = await shell(host, command)
        assert_asks(prepared, command)
        assert prepared.approval_class == "shell_mutating", command


async def test_remote_a_comment_hidden_rm_rf_is_destructive(remote):
    victim = remote.box / "victim"
    victim.mkdir()
    q = shlex.quote(str(victim))
    for command in (f"ls #'\nrm -rf {q}\n#'", f'ls #"\nrm -rf {q}\n#"',
                    f"echo $(ls #'\nrm -rf {q}\n#')"):
        prepared = await shell(remote, command, registry=REMOTE)
        assert_asks(prepared, command)
        assert prepared.risk.level == "destructive", (command, prepared.risk)
        assert prepared.approval_class == "shell_destructive", command
    assert victim.exists()


# Differential check against the shell this Mac really runs (/bin/bash is
# bash 3.2 here; GPU boxes and Docker images run bash 5, whose readings the
# classifier also covers). Each command hides `touch MARKER` somewhere. If
# bash created MARKER, the classifier must not have called it read_only.
DIFFERENTIAL = [
    "echo hi #'\ntouch MARKER\n#'",
    "ls #\"\ntouch MARKER\n#\"",
    "ls;#'\ntouch MARKER\n#'",
    "ls|#'\ntouch MARKER\n#'",
    "ls # backslash \\\ntouch MARKER",
    "ls >/dev/null #'\ntouch MARKER\n#'",
    "echo $(ls #'\ntouch MARKER\n#')",
    "echo $(ls;#) ; touch MARKER\n)",
    "echo $(#) ; touch MARKER\n)",
    "echo `ls #'\ntouch MARKER\n#'`",
    "cat <<EOF\n'\nEOF\ntouch MARKER\n'",
    "cat <<'EOF'\n$(touch NOT_RUN)\nEOF\ntouch MARKER",
    "cat <<EOF\n$(touch MARKER)\nEOF",
    "cat <<-EOF\n\t'\n\tEOF\ntouch MARKER\n'",
    "echo $(echo $'it\\'s)'; touch MARKER)",
    "ls # just a comment",
    "ls -la # touch MARKER",
    # Review round 2 (conf0): bash removes a backslash-newline before it
    # reads on, wherever it sits: after $, inside ${ }, between the two
    # characters of an operator, before a here-document's delimiter.
    'echo "$\\\n(touch MARKER)"',
    'cat "a$\\\n(touch MARKER)b"',
    'echo "$\\\n\\\n(touch MARKER)"',
    "echo $\\\n(touch MARKER)",
    "echo ${x:-$\\\n(touch MARKER)}",
    "echo $\\\n{x:-$(touch MARKER)}",
    "true &\\\n& touch MARKER",
    "false |\\\n| touch MARKER",
    "cat <\\\n(touch MARKER)",
    "cat <\\\n<EOF\n'\nEOF\ntouch MARKER\n'",
    "cat << \\\n EOF\n'\nEOF\ntouch MARKER\n'",
    "echo $(echo #\\\n) '\ntouch MARKER\n)",
    "echo $(ls\\\n#) ; touch MARKER\n)",
    "X\\\n=1 touch MARKER",
    "echo `echo \"$\\\n(touch MARKER)\"`",
    "cat <<EOF\n$\\\n(touch MARKER)\nEOF",
    "cat <<'EOF'\n$\\\n(touch NOT_RUN)\nEOF",
    # A background job (round 2, conf8) and ANSI-C quoting.
    "touch MARKER &",
    "echo $'\\x41'; touch MARKER",
]


@pytest.mark.skipif(not os.path.exists("/bin/bash"), reason="needs /bin/bash")
@pytest.mark.parametrize("command", DIFFERENTIAL)
def test_classifier_agrees_with_the_real_bash(tmp_path, command):
    work = tmp_path / "work"
    work.mkdir()
    (work / "README.md").write_text("x\n")
    subprocess.run(["/bin/bash", "-c", command], cwd=work, capture_output=True,
                   env={"PATH": "/usr/bin:/bin"}, timeout=30, check=False)
    ran = (work / "MARKER").exists()
    result = classify(command)
    if ran:
        assert RISKS.index(result.level) >= RISKS.index("mutating"), (command, result)
    assert not (work / "NOT_RUN").exists()


# == conf1: --color's optional argument no longer swallows the file =====================


async def test_host_grep_color_never_with_an_outside_file_asks(host):
    secret = host.tmp / "outside_secret.txt"
    secret.write_text("-----BEGIN FAKE KEY-----\nAAAAsecretmaterial\n")
    home_key = Path(os.environ["HOME"]) / ".ssh" / "id_fake"
    home_key.parent.mkdir(parents=True, exist_ok=True)
    home_key.write_text("FAKE HOME KEY\n")
    for command in (f"grep -v --color never {secret}", "grep -v --color never ../../outside_secret.txt",
                    "grep -v --color never ~/.ssh/id_fake", "grep -v --color never .git/config",
                    "ls --color never ../.."):
        assert_asks(await shell(host, command), command)
    # The attached form is still read_only, and its file still gets jailed.
    ok = await shell(host, "grep --color=never hello README.md")
    assert ok.approval_class is None and ok.risk.level == "read_only"
    jailed = await shell(host, "grep --color=never x ../../outside_secret.txt")
    assert_asks(jailed)


async def test_remote_grep_color_never_with_an_outside_file_asks(remote):
    secret = remote.box / "outside_secret.txt"
    secret.write_text("TOKEN=fake-outside-value\n")
    assert_asks(await shell(remote, f"grep -v --color never {secret}", registry=REMOTE))


# == conf2: cd's logical path (symlink then ..) is jailed too ===========================


async def test_host_cd_through_a_pnpm_link_and_up_asks(host):
    add_pnpm_link(host.root)
    for command in ("cd node_modules/foo/../../../.. && cat SECRET.txt",
                    "cd node_modules/foo/../../.. && ls",
                    "cd node_modules/foo/../../../.. && pwd && ls"):
        prepared = await shell(host, command)
        assert_asks(prepared, command)
        assert any("reads outside the workspace" in r for r in prepared.risk.reasons)
    # Into the link and back out to the root is fine: both readings stay inside.
    fine = await shell(host, "cd node_modules/foo && cat index.js")
    assert fine.approval_class is None and fine.risk.level == "read_only"


async def test_host_cd_through_a_link_back_to_the_root_then_grep_r_asks(host):
    # Lexically `L/..` is the root, whose grep -r walks .git; physically it
    # is .pnpm/foo@1/node_modules. bash's cd follows the lexical reading.
    add_pnpm_link(host.root)
    prepared = await shell(host, "cd node_modules/foo/../.. && grep -r ghp_")
    assert_asks(prepared)
    assert any("git directory recursively" in r for r in prepared.risk.reasons)


async def test_remote_cd_through_a_pnpm_link_and_up_asks(remote):
    add_pnpm_link(remote.root)
    prepared = await shell(remote, "cd node_modules/foo/../../../.. && cat SECRET.txt",
                           registry=REMOTE)
    assert_asks(prepared)


async def test_operand_check_refuses_the_lexical_escape(host):
    add_pnpm_link(host.root)
    assert await host.adapter.operand_check(["node_modules/foo/../../../.."]) == \
        ["node_modules/foo/../../../.."]
    assert await host.adapter.operand_check(["node_modules/foo/index.js", "src/../README.md"]) == []


# == conf3: rg cannot reach .git through the cwd, -g, or a .ignore whitelist ===========


async def test_host_rg_with_cwd_in_the_git_dir_asks(host):
    prepared = await shell(host, "rg -n ghp_", cwd=".git")
    assert_asks(prepared, ".git")
    assert any("git directory" in r for r in prepared.risk.reasons), prepared.risk
    upper = await shell(host, "rg -n ghp_", cwd=".GIT")
    if _case_insensitive(host.root / ".git"):
        assert_asks(upper, ".GIT")
        assert any("git directory" in r for r in upper.risk.reasons), upper.risk
    else:
        # On a case-sensitive volume (Linux ext4) .GIT is not .git and does not exist.
        assert upper.error and "not a directory" in upper.error, upper
    # The same holds for a plain read in the git dir as the cwd.
    assert_asks(await shell(host, "ls", cwd=".git"))


async def test_host_rg_globs_that_whitelist_git_ask(host):
    for command in ("rg -n -g .git -g config ghp_", "rg -n --glob .git --glob config ghp_",
                    "rg -n -g '*' ghp_ .", "rg -n --glob=.git --glob=config -e ghp_ ."):
        assert_asks(await shell(host, command), command)


async def test_host_rg_after_an_ignore_whitelist_asks(host):
    (host.root / ".ignore").write_text("!.git/\n")
    assert_asks(await shell(host, "rg -n ghp_"))


async def test_host_rg_below_the_root_still_runs_unasked(host):
    prepared = await shell(host, "rg -n x src")
    assert prepared.approval_class is None and prepared.risk.level == "read_only"
    assert prepared.risk.recursive_operands == ["src"]


async def test_remote_rg_globs_that_whitelist_git_ask(remote):
    for command in ("rg -n -g .git -g config ghp_ .", "rg -n --glob=.git --glob=config -e ghp_ ."):
        assert_asks(await shell(remote, command, registry=REMOTE), command)
    assert_asks(await shell(remote, "rg -n ghp_", cwd=".git", registry=REMOTE))


# == conf4: grep_search and glob_files never read the git dir ===========================


async def test_host_grep_search_refuses_the_git_dir(host):
    os.symlink(".git", host.root / "g")
    for path in (".git", ".GIT", ".git/", "g", ".git/refs"):
        _, out = await run(host, "grep_search", {"pattern": "ghp_", "path": path})
        assert out.ok is False, path
        assert TOKEN not in out.text, (path, out.text)
        assert "git" in out.text, out.text
    _, out = await run(host, "glob_files", {"pattern": "*", "path": ".git"})
    assert out.ok is False and "config" not in out.text


async def test_host_grep_search_ignores_a_git_whitelist_in_dot_ignore(host):
    (host.root / ".ignore").write_text("!.git/\n")
    _, out = await run(host, "grep_search", {"pattern": "ghp_"})
    assert TOKEN not in out.text, out.text
    _, out = await run(host, "grep_search", {"pattern": "ghp_", "glob": ".git"})
    assert TOKEN not in out.text, out.text


async def test_remote_grep_search_refuses_the_git_dir(remote):
    for path in (".git", ".GIT"):
        _, out = await run(remote, "grep_search", {"pattern": "ghp_", "path": path},
                           registry=REMOTE)
        assert out.ok is False and TOKEN not in out.text, (path, out.text)


_GNU_GREP_SHIM = r'''#!/bin/sh
# GNU grep reads -Z as --null; macOS grep reads it as "decompress". This shim
# gives this Mac's grep GNU's meaning of -Z, as on a Linux GPU box.
for arg do
  shift
  case "$arg" in
    --*) set -- "$@" "$arg" ;;
    -*Z*) set -- "$@" "$(printf '%s' "$arg" | tr -d Z)" --null ;;
    *) set -- "$@" "$arg" ;;
  esac
done
exec /usr/bin/grep "$@"
'''


class NoRgConnection(LocalBashConnection):
    """A GPU box without ripgrep (cloud-init installs none): PATH holds only
    the shims and the system dirs, plus a grep with GNU's -Z."""

    def __init__(self, workdir: Path):
        super().__init__(workdir)
        grep = self.bin / "grep"
        grep.write_text(_GNU_GREP_SHIM)
        grep.chmod(0o755)

    def env(self):
        base = super().env()
        base["PATH"] = os.pathsep.join([str(self.bin), "/usr/bin", "/bin", "/usr/sbin", "/sbin"])
        return base


@pytest.mark.skipif(not os.path.exists("/usr/bin/grep"), reason="needs /usr/bin/grep")
async def test_remote_grep_fallback_never_walks_into_git(tmp_path, store):
    box = tmp_path / "box"
    root = build_repo(box / "ws" / "repo")
    (root / "notes.txt").write_text("url = example\n")
    conn = NoRgConnection(tmp_path / "remote-side")
    executor = SshExecutor(lambda: conn, instance_id="i-norg", session_id=SID)
    adapter = RemoteGpuWorkspaceAdapter("i-norg", str(root), executor,
                                        allowed_roots=(os.path.realpath(box),))
    matches, _, engine = await adapter.grep("url = ")
    assert engine == "grep"
    assert ("notes.txt", 1, "url = example") in matches
    assert not any(TOKEN in text or file.startswith(".git") for file, _, text in matches), matches


# == conf5: a letter-case variant of a protected folder is still refused ===============


def _case_insensitive(path: Path) -> bool:
    flipped = path.parent / path.name.swapcase()
    return path.name != path.name.swapcase() and flipped.exists()


@pytest.fixture
def protected(tmp_path):
    projects = tmp_path / "projects"
    (projects / "data" / "inner").mkdir(parents=True)
    (projects / "backend" / "app").mkdir(parents=True)
    (projects / "app").mkdir()
    home = tmp_path / "home"
    (home / "code").mkdir(parents=True)
    kw = dict(local_roots=[str(tmp_path)], data_dirs=[str(projects / "data")],
              backend_dir=str(projects / "backend"), home=str(home))
    return SimpleNamespace(projects=projects, home=home, kw=kw, tmp=tmp_path)


def test_validate_local_root_refuses_case_variants(protected):
    if not _case_insensitive(protected.projects / "data"):
        pytest.skip("this volume is case-sensitive, so the variant is another folder")
    p = protected.projects
    for variant in (p / "DATA", p / "Data", p / "DATA" / "inner", p / "BACKEND",
                    p / "Backend" / "app", protected.tmp / "PROJECTS",
                    protected.home.parent / "HOME"):
        with pytest.raises(RootRefused) as refused:
            ws.validate_local_root(str(variant), **protected.kw)
        assert refused.value.status == 409, variant


def test_validate_local_root_returns_the_on_disk_spelling(protected):
    if not _case_insensitive(protected.projects / "app"):
        pytest.skip("this volume is case-sensitive")
    root = ws.validate_local_root(str(protected.projects / "APP"), **protected.kw)
    assert root.name == "app"
    assert root == (protected.projects / "app").resolve()


def test_validate_local_root_allowlist_matches_by_identity(protected):
    if not _case_insensitive(protected.projects):
        pytest.skip("this volume is case-sensitive")
    kw = {**protected.kw, "local_roots": [str(protected.tmp / "PROJECTS")]}
    assert ws.validate_local_root(str(protected.projects / "app"), **kw).name == "app"


# == conf16: the host card lists what the session changed, not the user's own edits ====


async def test_host_card_lists_the_sessions_edits_not_pre_existing_ones(host):
    (host.root / "user.txt").write_text("the user's own uncommitted work\n")
    # The runtime's order: a checkpoint before the step's first change,
    # then the change, then the next call is prepared (no new checkpoint).
    made = await ck.create_checkpoint(host.adapter, SID, 1)
    host.store.db.add_harness_checkpoint({
        "id": "ckpt_000000000001", "session_id": SID, "step_index": 1,
        "git_ref": made["git_ref"], "base_commit": made["base_commit"],
        "commit_sha": made["commit_sha"], "files_changed": made["files_changed"],
        "kind": "auto"})
    (host.root / "a.txt").write_text("ALPHA\n")
    (host.root / "README.md").write_text("changed by the session\n")
    prepared = await shell(host, "touch x.txt")
    assert prepared.approval_class == "shell_mutating"
    assert sorted(prepared.preview["files_changed_by_session"]) == ["README.md", "a.txt"]


async def test_host_card_says_nothing_changed_before_any_checkpoint(host):
    (host.root / "user.txt").write_text("dirty before the session\n")
    prepared = await shell(host, "touch x.txt")
    assert prepared.preview["files_changed_by_session"] == []


async def test_host_card_omits_the_list_after_a_run_without_checkpoints(host):
    # An earlier run could not checkpoint (the runtime records this event),
    # so changes made then are in no checkpoint: the list would be partial.
    host.store.db.add_harness_event(SID, "checkpoint_unavailable", {"reason": "failed"})
    prepared = await shell(host, "touch x.txt")
    assert "files_changed_by_session" not in prepared.preview
    host.ctx.checkpoints_available = False
    prepared = await shell(host, "touch x.txt")
    assert "files_changed_by_session" not in prepared.preview


async def test_runtime_card_lists_a_file_edited_in_the_previous_step(tmp_path):
    repo = make_git_repo(tmp_path / "repo", {"README.md": "hello\n", "a.txt": "alpha\n"})
    (repo / "user.txt").write_text("the user's own uncommitted work\n")
    model = ScriptedModel([
        Reply(tool_calls=[call("edit_file", {"path": "a.txt", "old_text": "alpha",
                                             "new_text": "ALPHA"})]),
        Reply(tool_calls=[call("run_shell", {"command": "touch x.txt"})]),
        Reply(content="done"),
    ])
    runtime = build_runtime(tmp_path, model)
    try:
        view = await runtime.create_session(
            {"model": "scripted", "workspace_kind": "local", "workspace_root": str(repo)},
            principal="root-admin", role="admin")
        sid = view["id"]
        await runtime.send_message(sid, "edit then touch", principal="root-admin",
                                   role="admin")
        card = (await wait_until(lambda: [a for a in runtime.db.pending_approvals()
                                          if a["run_id"] == f"harness:{sid}"]))[0]
        assert card["args"]["preview"]["files_changed_by_session"] == ["a.txt"]
        runtime.db.decide_approval(card["id"], "denied")
        await wait_run_end(runtime, sid)
    finally:
        await runtime.stop()
        runtime.db.close()


# == conf18: a search that did not finish is never "No matches" ========================


class ShortTimeout(LocalExecutor):
    """The host executor with every timeout cut to half a second."""

    def __init__(self):
        super().__init__(kill_grace_seconds=0.5)

    async def run(self, argv_or_script, *, cwd, timeout, **kw):
        return await super().run(argv_or_script, cwd=cwd, timeout=0.5, **kw)


def _fake_rg(tmp_path: Path, body: str) -> str:
    script = tmp_path / "fake-rg"
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(0o755)
    return str(script)


async def test_grep_search_that_times_out_with_nothing_is_an_error(host):
    adapter = LocalWorkspaceAdapter(host.root, host_executor=ShortTimeout(),
                                    rg_bin=_fake_rg(host.tmp, "exec sleep 30\n"))
    host.ctx.adapter = adapter
    _, out = await run(host, "grep_search", {"pattern": "x"})
    assert out.ok is False, out.text
    assert "No matches" not in out.text
    assert "did not finish" in out.text


async def test_grep_search_that_times_out_part_way_says_it_is_incomplete(host):
    rg = _fake_rg(host.tmp, "printf 'src/app.py\\0001:x = 1\\n'\nexec sleep 30\n")
    host.ctx.adapter = LocalWorkspaceAdapter(host.root, host_executor=ShortTimeout(),
                                             rg_bin=rg)
    _, out = await run(host, "grep_search", {"pattern": "x"})
    assert "src/app.py:1: x = 1" in out.text
    assert "incomplete" in out.text, out.text
    assert out.data["truncated"] is True and out.data["incomplete"] is True


async def test_rg_failing_with_no_output_is_an_error(host):
    adapter = LocalWorkspaceAdapter(host.root, rg_bin=_fake_rg(host.tmp, "exit 7\n"))
    with pytest.raises(WorkspaceError):
        await adapter.grep("x")


async def test_remote_grep_cut_by_the_time_limit_is_incomplete(remote, monkeypatch):
    async def base(path, *, file_ok=False):
        return str(remote.root), ".", False

    async def timed_out(*args, **kw):
        return ExecResult(exit_code=124, stdout="", stderr="", timed_out=True,
                          stdout_bytes=b"rg\0src/app.py\x001:x = 1\n")
    monkeypatch.setattr(remote.adapter, "_list_base", base)
    monkeypatch.setattr(remote.adapter, "_exec", timed_out)
    with pytest.raises(ws.SearchIncomplete) as incomplete:
        await remote.adapter.grep("x")
    assert incomplete.value.matches == [("src/app.py", 1, "x = 1")]


# == conf24: a cancel never leaves the local process group running =====================


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def _wait_dead(pgid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not _group_alive(pgid):
            return True
        await asyncio.sleep(0.05)
    return not _group_alive(pgid)


async def _read_pid(path: Path, seconds: float = 10.0) -> int:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if path.exists() and path.read_text().strip():
            return int(path.read_text())
        await asyncio.sleep(0.02)
    raise AssertionError(f"{path} never appeared")


async def test_cancel_during_the_start_time_lookup_kills_the_group(tmp_path, monkeypatch):
    looking = asyncio.Event()

    async def slow_ps(pid):
        looking.set()
        await asyncio.sleep(30)        # stands in for a slow `ps -o lstart=`

    monkeypatch.setattr(ws, "_start_time_async", slow_ps)
    infos: list[ProcessInfo] = []
    task = asyncio.create_task(LocalExecutor(kill_grace_seconds=1.0).run(
        "echo $$ > leader.pid; exec sleep 30", cwd=str(tmp_path), timeout=60,
        on_start=infos.append))
    await looking.wait()
    pgid = await _read_pid(tmp_path / "leader.pid")
    try:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await _wait_dead(pgid, 5.0), "the command outlived the cancel"
        # The caller learns the pid and that the stop was confirmed.
        assert infos and infos[0].pid == pgid
        assert infos[0].stop_requested and infos[0].stop_confirmed is True
    finally:
        if _group_alive(pgid):
            os.killpg(pgid, signal.SIGKILL)


async def test_cancel_during_the_timeout_grace_still_sends_sigkill(tmp_path):
    command = "echo $$ > leader.pid; trap '' TERM; sleep 100 & wait; sleep 100"
    task = asyncio.create_task(LocalExecutor(kill_grace_seconds=1.5).run(
        command, cwd=str(tmp_path), timeout=0.5))
    pgid = await _read_pid(tmp_path / "leader.pid")
    try:
        await asyncio.sleep(1.0)       # timed out at 0.5 s; now inside the TERM grace
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert await _wait_dead(pgid, 6.0), "SIGKILL never came after the cancel"
    finally:
        if _group_alive(pgid):
            os.killpg(pgid, signal.SIGKILL)


async def test_a_timeout_without_a_cancel_still_kills_a_term_ignoring_group(tmp_path):
    command = "echo $$ > leader.pid; trap '' TERM; sleep 100 & wait; sleep 100"
    result = await LocalExecutor(kill_grace_seconds=0.5).run(command, cwd=str(tmp_path),
                                                             timeout=0.5)
    pgid = int((tmp_path / "leader.pid").read_text())
    try:
        assert result.timed_out and result.stop_confirmed is True
        assert not _group_alive(pgid)
    finally:
        if _group_alive(pgid):
            os.killpg(pgid, signal.SIGKILL)


# Same class as conf24, next door: the Docker and SSH executors' TIMEOUT
# branches stopped the command with an unshielded await, so a cancel that
# landed during that stop cut it off (no `docker kill`, no remote SIGKILL).


class SlowKillHost(LocalExecutor):
    """The host executor under DockerExecutor: the container run times out,
    and `docker kill` takes until `release` is set."""

    def __init__(self):
        super().__init__()
        self.killing = asyncio.Event()
        self.release = asyncio.Event()
        self.killed: list[str] = []

    async def run(self, argv, *, cwd, timeout, env=None, stdin=None, on_output=None,
                  on_start=None, max_output_bytes=ws.DEFAULT_MAX_OUTPUT_BYTES):
        if argv[1:3] == ["image", "inspect"]:
            return ExecResult(exit_code=0, stdout="sha256:1\n", stderr="")
        if argv[1:2] == ["kill"]:
            self.killing.set()
            await self.release.wait()
            self.killed.append(argv[2])
            return ExecResult(exit_code=0, stdout=argv[2] + "\n", stderr="")
        # docker made the container (it wrote its id) and then hung.
        Path(argv[argv.index("--cidfile") + 1]).write_text("4c01db0b339c")
        return ExecResult(exit_code=None, stdout="", stderr="", timed_out=True)


async def test_docker_cancel_during_the_timeout_kill_still_kills(tmp_path):
    host = SlowKillHost()
    executor = ws.DockerExecutor("img", str(tmp_path), docker="/fake/docker", host=host)
    task = asyncio.create_task(executor.run("sleep 99", cwd=str(tmp_path), timeout=1))
    await asyncio.wait_for(host.killing.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    host.release.set()
    for _ in range(100):
        if host.killed:
            break
        await asyncio.sleep(0.01)
    assert host.killed and host.killed[0].startswith("manifold-hx-")


async def test_ssh_cancel_during_the_timeout_stop_still_sends_sigkill(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    conn = LocalBashConnection(tmp_path / "remote-side")
    in_grace, release = asyncio.Event(), asyncio.Event()

    async def grace(seconds):
        in_grace.set()           # between the remote SIGTERM and SIGKILL
        await release.wait()

    executor = SshExecutor(lambda: conn, instance_id="i-test", session_id=SID,
                           client_grace_seconds=0.0, sleep=grace)
    # Ignores SIGTERM; the child sleep keeps the output open, so only the
    # client-side timeout (and its stop) can end it.
    command = "ps -o pgid= -p $$ > pgid.txt; trap '' TERM; sleep 100 & wait; sleep 100"
    task = asyncio.create_task(executor.run(command, cwd=str(root), timeout=0.5))
    pgid = await _read_pid(root / "pgid.txt")
    try:
        await asyncio.wait_for(in_grace.wait(), 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        assert await _wait_dead(pgid, 8.0), "the remote SIGKILL never came after the cancel"
        # Let the background stop and the fake ssh session's process finish
        # inside this test's loop, so nothing is left for a later test.
        for _ in range(200):
            if not ws._BACKGROUND_STOPS:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.3)
    finally:
        release.set()
        if _group_alive(pgid):
            os.killpg(pgid, signal.SIGKILL)
