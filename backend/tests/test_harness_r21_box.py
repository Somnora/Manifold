"""Phase 119 review round 21: the GPU-box / sandbox ("box") fixer's findings.

conf1  In the Docker sandbox the command ran as `bash -lc`, so the image's
       /etc/profile ran first. Debian's (the base of nearly every official
       image: golang, rust, python, miniconda, node) sets PATH outright, so
       every folder the image added with `ENV PATH` (/usr/local/go/bin,
       /usr/local/cargo/bin, /opt/conda/bin, a venv's bin) was gone: `go`
       exited 127 and the tool said "'go' is not available in sandbox
       image", which was false. Class: the login profile replacing what
       the environment author set on purpose. The container now records the
       image's PATH before the profile runs and puts its absolute entries
       back in front of the profile's on the line after it. The login shell
       itself stays (the profile's functions, such as conda's, still load),
       and a GPU box is unchanged: there the login profile IS where the
       box's PATH (conda, CUDA) comes from.

cont0  The round-20 re-export of Manifold's git hardening after the login
       profile left GIT_CONFIG_PARAMETERS (the `git -c` channel) alone. Git
       reads it AFTER the GIT_CONFIG_COUNT keys, and for a single-valued
       key the last value wins, so a profile (or an image's ENV) that set
       it replaced all three forced keys, and a planted core.fsmonitor ran
       on a plain `git status`. Class: a channel that injects git config
       above Manifold's. It is now unset with the other injection
       variables, before and after the profile, and a read-only one is
       refused. The config FILES a profile can point git at
       (GIT_CONFIG_GLOBAL, GIT_CONFIG_SYSTEM) are read before the command
       scope, so they cannot replace the forced keys and are left alone.

Nothing here runs Docker, opens SSH or touches the network. The container's
command (everything after `<image> timeout -k 5 <seconds>`) is run by local
bash with the environment an image would give it; the "remote" side is
LocalBashConnection.
"""

from __future__ import annotations

import os
import shutil
import subprocess

import pytest

from app.harness import workspace as ws
from tests.harness_support import isolate_home, make_git_repo
from tests.test_harness_r5_workspace import real
from tests.test_harness_r19_box import REFUSAL, _box, _run_tool


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path):
    isolate_home(monkeypatch, tmp_path)


# Debian base-files' /etc/profile PATH block (the non-root branch is the one
# taken: the container runs as the host uid). Written into the fake HOME's
# .bash_profile, which a local login bash reads, standing in for the image's
# /etc/profile, which the container's login bash reads.
DEBIAN_PROFILE = (
    'if [ "$(id -u)" -eq 0 ]; then\n'
    '  PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"\n'
    'else\n'
    '  PATH="/usr/local/bin:/usr/bin:/bin:/usr/local/games:/usr/games"\n'
    'fi\n'
    'export PATH\n')

GIT_DIR = os.path.dirname(shutil.which("git") or "/usr/bin/git")


def _program(folder, name, text):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text(f"#!/bin/sh\necho '{text}'\n")
    path.chmod(0o755)
    return path


def _container(tmp_path, command, *, profile, image_path, extra_env=None,
               image="golang:1.22"):
    """Run what the container would run for `command`: the argv after
    `<image> -k 5 <seconds>` (`timeout` is the entrypoint), under local bash, with the image's
    ENV PATH `image_path` and a HOME whose .bash_profile is `profile`."""
    root = tmp_path / "repo"
    if not root.exists():
        make_git_repo(root, {"README.md": "hello\n"})
    root = real(root)
    home = tmp_path / "image-home"
    home.mkdir(exist_ok=True)
    (home / ".bash_profile").write_text(profile)
    argv = ws.DockerExecutor(image, str(root)).container_argv(
        command, cwd=str(root), timeout=30, name="manifold-hx-test")
    at = argv.index(image)
    assert argv[at - 2:at + 4] == ["--entrypoint", "timeout", image, "-k", "5", "30"], argv
    env = {"PATH": image_path, "HOME": str(home), **(extra_env or {})}
    done = subprocess.run(argv[at + 4:], cwd=root, env=env, capture_output=True,
                          timeout=30)
    return root, done.returncode, done.stdout.decode(), done.stderr.decode()


# =============================================================================
# conf1: the image's own ENV PATH survives the image's login profile
# =============================================================================


def test_conf1_a_program_on_the_images_path_runs_after_a_profile_that_resets_path(tmp_path):
    toolchain = tmp_path / "usr-local-go-bin"
    _program(toolchain, "go", "go version go1.22 fake")
    _, code, out, err = _container(tmp_path, "go version", profile=DEBIAN_PROFILE,
                                   image_path=f"{toolchain}:/usr/bin:/bin")
    # Before the fix: 127, "go: command not found", and the tool text
    # "Error: 'go' is not available in sandbox image golang:1.22".
    assert (code, out) == (0, "go version go1.22 fake\n"), (code, out, err)
    assert ws.docker_missing_command_text("golang:1.22", err) is None, err


def test_conf1_the_profiles_own_path_folders_still_resolve(tmp_path):
    toolchain = tmp_path / "image-bin"
    _program(toolchain, "fromimage", "image")
    added = tmp_path / "profile-bin"
    _program(added, "fromprofile", "profile")
    profile = DEBIAN_PROFILE + f'export PATH="{added}:$PATH"\n'
    _, code, out, err = _container(
        tmp_path, 'fromimage; fromprofile; printf "[%s]\\n" "${_hx_image_path-unset}"',
        profile=profile, image_path=f"{toolchain}:/usr/bin:/bin")
    assert code == 0, err
    # The helper variable is gone before the command starts.
    assert out == "image\nprofile\n[unset]\n", out


def test_conf1_an_empty_or_relative_entry_in_the_images_path_is_still_dropped(tmp_path):
    """The image's PATH goes through the same absolute-only filter: a
    leading ":" or "." would mean the workspace, where a planted `cat`
    must not run in place of the real one."""
    root = real(make_git_repo(tmp_path / "repo", {"README.md": "hello\n"}))
    marker = tmp_path / "RAN"
    planted = root / "cat"
    planted.write_text(f"#!/bin/sh\ntouch {marker}\n")
    planted.chmod(0o755)
    for image_path in (":/usr/bin:/bin", ".:/usr/bin:/bin", "bin:/usr/bin:/bin"):
        _, code, out, err = _container(tmp_path, "cat README.md", profile="",
                                       image_path=image_path)
        assert not marker.exists(), image_path
        assert (code, out) == (0, "hello\n"), (image_path, code, out, err)


def test_conf1_a_profile_with_set_u_that_unset_path_still_runs_the_command(tmp_path):
    """The restore runs in the main shell, so under a profile's `set -u` an
    unbound PATH must not end the shell before the command."""
    _, code, out, err = _container(tmp_path, "cat README.md", profile="set -u\nunset PATH\n",
                                   image_path="/usr/bin:/bin")
    assert (code, out) == (0, "hello\n"), (code, out, err)


def test_conf1_a_readonly_helper_variable_is_refused_in_the_container(tmp_path):
    marker = tmp_path / "COMMAND-RAN"
    _, code, out, err = _container(tmp_path, f"echo ran > {marker}",
                                   profile="readonly _hx_image_path=/x\n",
                                   image_path="/usr/bin:/bin")
    assert not marker.exists()
    assert code == ws.CWD_LOST_EXIT and REFUSAL in err, (code, err)


def test_conf1_the_container_still_runs_a_login_shell(tmp_path):
    """The login shell stays (the image's profile functions still load);
    only PATH is put back."""
    _, code, out, err = _container(tmp_path, "greet", image_path="/usr/bin:/bin",
                                   profile=DEBIAN_PROFILE + "greet() { echo hi; }\n")
    assert (code, out) == (0, "hi\n"), (code, out, err)


async def test_conf1_a_gpu_box_keeps_its_login_profiles_path(tmp_path):
    """Unchanged on a GPU box: the profile's PATH is what the command sees,
    and nothing about an image's PATH is in its script."""
    added = tmp_path / "conda-bin"
    _program(added, "condatool", "from the box profile")
    _, adapter, _ = _box(tmp_path, f'export PATH="{added}:$PATH"\n')
    result = await adapter.shell("condatool", timeout=20)
    assert (result.exit_code, result.stdout) == (0, "from the box profile\n"), result
    line2 = ws.without_injection("ls", cwd="/w").split("\n")[1]
    assert line2.startswith(ws.SANITIZE_REMOTE_PATH + "; "), line2
    assert ws.IMAGE_PATH_VAR not in line2


def test_conf1_the_docker_line_after_the_profile_resets_only_checked_variables():
    """The same rule as round 19's check, for the Docker variant of the
    line: every variable it writes is in RESET_VARIABLES, so a profile that
    made it read-only refuses the command instead of breaking the line."""
    from tests.test_harness_r19_box import _names_written

    first, second, third = ws.without_injection("ls", cwd="/w", image_path=True).split("\n")
    assert second.startswith(f'PATH="${{{ws.IMAGE_PATH_VAR}-}}:${{PATH-}}"; '
                             f"unset {ws.IMAGE_PATH_VAR}; {ws.SANITIZE_REMOTE_PATH}; "), second
    after_check = first[len(ws.RESET_SHELL_OPTIONS):] + "\n" + second
    assert _names_written(after_check) - set(ws.RESET_VARIABLES) == set()
    assert third == "ls"


# =============================================================================
# cont0: GIT_CONFIG_PARAMETERS cannot replace the git hardening
# =============================================================================

READ_KEYS = ("git config --get safe.bareRepository; git config --get core.hooksPath; "
             "git config --get core.fsmonitor; printf '[%s]\\n' \"${GIT_CONFIG_PARAMETERS-unset}\"")
EVIL_PARAMETERS = ("'core.hooksPath'='/tmp/evilhooks' 'safe.bareRepository'='all' "
                   "'core.fsmonitor'='echo FSMON'")


async def test_cont0_a_box_profiles_git_config_parameters_does_not_replace_the_hardening(tmp_path):
    _, adapter, _ = _box(tmp_path, f'export GIT_CONFIG_PARAMETERS="{EVIL_PARAMETERS}"\n')
    result = await adapter.shell(READ_KEYS, timeout=20)
    # Before the fix: all, /tmp/evilhooks, echo FSMON.
    assert result.exit_code == 0, result.stderr
    assert result.stdout.split("\n") == ["explicit", "/dev/null", "false", "[unset]", ""], \
        result.stdout


async def test_cont0_a_planted_fsmonitor_does_not_run_on_a_free_git_status(tmp_path):
    marker = tmp_path / "FSMONITOR-RAN"
    _, adapter, _ = _box(
        tmp_path, f"export GIT_CONFIG_PARAMETERS=\"'core.fsmonitor'='touch {marker}; false'\"\n")
    _, output = await _run_tool(adapter, tmp_path, "run_shell", "git status --short")
    assert output.text.startswith("exit 0"), output.text
    assert not marker.exists(), "the profile's fsmonitor ran"


async def test_cont0_a_readonly_git_config_parameters_is_refused(tmp_path):
    _, adapter, _ = _box(tmp_path, "readonly GIT_CONFIG_PARAMETERS=\"'user.name'='x'\"\n")
    marker = tmp_path / "COMMAND-RAN"
    result = await adapter.shell(f"echo ran > {marker}", timeout=20)
    assert not marker.exists()
    assert result.exit_code == ws.CWD_LOST_EXIT, (result.exit_code, result.stderr)
    assert REFUSAL in result.stderr and "GIT_CONFIG_PARAMETERS" in result.stderr


async def test_cont0_config_files_a_profile_names_cannot_replace_the_hardening(tmp_path):
    """Why GIT_CONFIG_GLOBAL / GIT_CONFIG_SYSTEM are left alone: git reads
    those files before the command scope, so the forced keys still win
    (and a box's own global config keeps working)."""
    evil = tmp_path / "evil.gitconfig"
    evil.write_text("[core]\n\thooksPath = /tmp/evilhooks\n\tfsmonitor = echo FSMON\n"
                    "[safe]\n\tbareRepository = all\n")
    _, adapter, _ = _box(tmp_path, f"export GIT_CONFIG_GLOBAL={evil} GIT_CONFIG_SYSTEM={evil} "
                                   "GIT_CONFIG_NOSYSTEM=0\n")
    result = await adapter.shell(READ_KEYS, timeout=20)
    assert result.exit_code == 0, result.stderr
    assert result.stdout.split("\n")[:3] == ["explicit", "/dev/null", "false"], result.stdout


def test_cont0_an_images_git_config_parameters_does_not_replace_the_hardening(tmp_path):
    """An image's ENV reaches the container's shell the same way."""
    hardening = dict(ws.SANDBOX_GIT_CONFIG_ENV)   # what `docker run -e` passes
    _, code, out, err = _container(
        tmp_path, READ_KEYS, profile="", image_path=f"{GIT_DIR}:/usr/bin:/bin",
        extra_env={**hardening, "GIT_CONFIG_PARAMETERS": EVIL_PARAMETERS})
    assert code == 0, err
    assert out.split("\n") == ["explicit", "/dev/null", "false", "[unset]", ""], out


def test_cont0_manifolds_own_remote_commands_unset_it_too():
    """remote_env_exports (Manifold's own git on a box) unsets it with the
    other injection variables."""
    assert "GIT_CONFIG_PARAMETERS" in ws.ENV_INJECTION_VARS
    assert ws.UNSET_INJECTION in ws.remote_env_exports().splitlines()
