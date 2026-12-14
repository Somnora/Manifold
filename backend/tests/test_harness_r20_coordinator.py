"""Review round 20, coordinator fixes.

- MCP config names (server, env key, header name, ${VAR}) are checked with
  fullmatch: "$" also matches before a final newline.
- A vault file that is not UTF-8 names the real byte offset, BOM included.
- On a GPU box (and in Docker) the line after the login profile exports
  Manifold's git hardening again: a profile's own GIT_CONFIG_COUNT
  replaced it for every git the model's shell ran.
"""
from __future__ import annotations

import pytest

from app.harness import mcp_client as mc
from app.harness import workspace as ws


@pytest.mark.parametrize("name", ["fake\n", "fake\n\n"])
def test_a_server_name_with_a_trailing_newline_is_invalid(name):
    entry = mc._parse_server(name, {"command": "x"}, {}, duplicated=False)
    assert entry.valid is False, entry
    assert mc.parse_namespaced(f"mcp__{name}__echo") is None


def test_env_and_header_names_with_a_trailing_newline_are_invalid():
    env_entry = mc._parse_server("srv", {"command": "x", "env": {"FOO\n": "v"}}, {}, duplicated=False)
    assert env_entry.valid is False, env_entry
    hdr_entry = mc._parse_server("web", {"url": "https://example.invalid/mcp",
                                         "headers": {"X-Key\n": "v"}}, {}, duplicated=False)
    assert hdr_entry.valid is False, hdr_entry
    var_entry = mc._parse_server("srv", {"command": "x", "env": {"K": "${FOO\n}"}}, {"FOO\n": "v"}, duplicated=False)
    assert var_entry.valid is False, var_entry


def test_a_vault_file_error_names_the_real_byte_offset_with_a_bom(tmp_path):
    from app.research_keys import ResearchKeyStore, VaultFileError
    data = b"\xef\xbb\xbf# ok\n# caf\xe9\n"
    path = tmp_path / "research-keys.env"
    path.write_bytes(data)
    with pytest.raises(VaultFileError) as caught:
        ResearchKeyStore(path).names()
    bad = data.index(b"\xe9")
    assert f"byte {bad}" in str(caught.value)


def test_the_line_after_the_profile_exports_the_git_hardening_again():
    line2 = ws.without_injection("git status", cwd="/w").split("\n")[1]
    for key, value in ws.SANDBOX_GIT_CONFIG_ENV.items():
        assert f"{key}={value}" in line2, (key, line2)
    for key in ws.SANDBOX_GIT_CONFIG_ENV:
        assert key in ws.RESET_VARIABLES


async def test_a_box_profiles_own_git_config_count_does_not_remove_the_hardening(tmp_path):
    from tests.test_harness_r19_box import _box

    _root, adapter, _conn = _box(
        tmp_path, "export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=user.name "
                  "GIT_CONFIG_VALUE_0=profile\n")
    result = await adapter.shell(
        "git config --get safe.bareRepository; git config --get core.hooksPath; "
        "printf '%s\\n' \"$GIT_CONFIG_COUNT\"", timeout=20)
    assert result.exit_code == 0, result.stderr
    assert result.stdout.split() == ["explicit", "/dev/null", "3"], result.stdout


def test_the_backend_imports_where_os_has_no_o_directory_or_o_nofollow():
    """Windows has neither flag; round 21 used them at import time inside
    FS_OPS_PROGRAM, so the .msi build could not import the backend
    (round 22). Simulated by deleting them before the import."""
    import subprocess
    import sys
    code = ("import os\n"
            "for name in ('O_DIRECTORY', 'O_NOFOLLOW'):\n"
            "    if hasattr(os, name): delattr(os, name)\n"
            "import app.harness.workspace, app.main\n"
            "print('imported')\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "imported"


def test_a_symlinked_vault_file_keeps_its_link_and_the_target_is_rotated(tmp_path):
    from app.research_keys import ResearchKeyStore
    real = tmp_path / "secrets" / "research-keys.env"
    real.parent.mkdir()
    real.write_text("hf_token=OLD\n", encoding="utf-8")
    link = tmp_path / "research-keys.env"
    link.symlink_to(real)
    store = ResearchKeyStore(link)
    store.set("hf_token", "NEW")
    assert link.is_symlink()
    assert real.read_text(encoding="utf-8") == "hf_token=NEW\n"


async def test_a_host_command_is_refused_when_the_root_became_a_symlink(tmp_path):
    """A container of a session on an enclosing root can replace this
    session's root with a symlink between runs; a host command ran in the
    link's target by name (round 22). It is now refused."""
    import os

    from app.harness.workspace import LocalWorkspaceAdapter, WorkspaceUnavailable
    root = tmp_path / "proj"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("S\n")
    ws_ = LocalWorkspaceAdapter(os.path.realpath(root))
    root.rename(tmp_path / "proj-moved")
    root.symlink_to(outside)
    with pytest.raises(WorkspaceUnavailable):
        await ws_.shell("cat secret.txt", timeout=10)


def test_a_dangling_vault_link_is_a_vault_error_not_an_oserror(tmp_path):
    from app.research_keys import ResearchKeyStore, VaultFileError
    link = tmp_path / "research-keys.env"
    link.symlink_to(tmp_path / "unmounted" / "research-keys.env")
    with pytest.raises(VaultFileError) as caught:
        ResearchKeyStore(link).set("hf_token", "NEW")
    assert "nothing was saved" in str(caught.value)
    assert link.is_symlink()


def test_a_vault_link_whose_folder_is_read_only_is_written_in_place(tmp_path):
    from app.research_keys import ResearchKeyStore
    folder = tmp_path / "dotfiles"
    folder.mkdir()
    real = folder / "research-keys.env"
    real.write_text("hf_token=OLD\n", encoding="utf-8")
    link = tmp_path / "research-keys.env"
    link.symlink_to(real)
    folder.chmod(0o555)
    try:
        ResearchKeyStore(link).set("hf_token", "NEW")
        assert real.read_text(encoding="utf-8") == "hf_token=NEW\n"
        assert link.is_symlink()
    finally:
        folder.chmod(0o755)


def test_an_in_place_vault_write_that_fails_part_way_never_says_nothing_was_saved(
        tmp_path, monkeypatch):
    """The in-place fallback truncates the file when it opens it; a write
    that fails after that must not report "nothing was saved" (round 24)."""
    import builtins

    from app.research_keys import ResearchKeyStore, VaultFileError
    folder = tmp_path / "dotfiles"
    folder.mkdir()
    real = folder / "research-keys.env"
    real.write_text("hf_token=OLD\nother=KEEP\n", encoding="utf-8")
    link = tmp_path / "research-keys.env"
    link.symlink_to(real)
    folder.chmod(0o555)
    real_open = builtins.open

    class Full:
        def __init__(self, fh):
            self.fh = fh

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.fh.close()

        def write(self, text):
            raise OSError(28, "No space left on device")

    def opener(path, mode="r", *a, **k):
        fh = real_open(path, mode, *a, **k)
        return Full(fh) if "w" in mode and str(path) == str(real) else fh
    monkeypatch.setattr(builtins, "open", opener)
    try:
        with pytest.raises(VaultFileError) as caught:
            ResearchKeyStore(link).set("hf_token", "NEW")
    finally:
        monkeypatch.undo()
        folder.chmod(0o755)
    assert "nothing was saved" not in str(caught.value)
    assert "may now be incomplete" in str(caught.value)


def test_the_app_protects_the_env_and_vault_where_they_really_are(tmp_path):
    """main.py hands the runtime the .env and research-key paths (round 24):
    a root holding a linked file's real target is refused."""
    from pathlib import Path

    from tests.harness_support import build_harness_app
    app = build_harness_app(tmp_path)
    protected = {str(p) for p in app.state.harness._secret_files}
    assert str(tmp_path / "data" / ".env") in protected
    assert str(tmp_path / "data" / "research-keys.env") in protected
    assert str(Path(app.state.research_keys.path)) in protected


def test_the_app_protects_the_mcp_servers_file_where_it_really_is(tmp_path):
    """A root holding the MCP servers config lets the model rewrite the host
    command Manifold starts and approve its own tools (round 25)."""
    from app.harness.mcp_client import mcp_config_path
    from tests.harness_support import build_harness_app
    app = build_harness_app(tmp_path)
    settings = app.state.harness.settings
    expected = mcp_config_path(settings.db_path, settings.harness.mcp_servers_file)
    assert str(expected) in {str(p) for p in app.state.harness._secret_files}
