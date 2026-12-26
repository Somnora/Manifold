"""cloud-init user-data invariants."""

import re
import subprocess

from app.cloud_init import BOOT_TIMES_PROBE, build_user_data, describe_boot


def test_claude_cli_on_path():
    """The Claude CLI installs to ~/.local/bin but the installer does not put
    it on PATH, so a fresh Open Terminal shell couldn't find `claude`. Ensure
    both a login-shell profile.d entry and .bashrc get it."""
    ud = build_user_data()
    assert "/etc/profile.d/manifold-path.sh" in ud
    assert ud.count('.local/bin:$PATH') >= 2   # profile.d AND .bashrc


def test_nvidia_runtime_configured_unconditionally():
    """The nvidia-ctk runtime configure + docker restart must run on EVERY
    boot, not only when the toolkit was just installed — Lambda ships the
    toolkit, so gating on its absence left `docker run --gpus all` broken
    (exit 126) on every GPU job."""
    ud = build_user_data()
    lines = ud.splitlines()

    def line_index(needle):
        return next(i for i, l in enumerate(lines) if needle in l)

    # The configure call sits AFTER the nvidia-ctk install block closes, so
    # it is not gated by `if ! command -v nvidia-ctk`.
    install_block_end = None
    in_nvidia_block = False
    for i, l in enumerate(lines):
        if "command -v nvidia-ctk" in l:
            in_nvidia_block = True
        elif in_nvidia_block and l.strip() == "fi":
            install_block_end = i
            break
    assert install_block_end is not None
    configure_idx = line_index("nvidia-ctk runtime configure --runtime=docker")
    assert configure_idx > install_block_end

    # The SSH user can reach docker, and a boot self-test records the verdict.
    assert "usermod -aG docker ubuntu" in ud
    assert "docker run --rm --gpus all nvidia/cuda" in ud
    assert "docker --gpus all OK" in ud


# -- what the 2026-08-15 GCE gate taught --------------------------------------


def test_driver_install_discovers_the_series_for_the_running_kernel():
    """A pinned driver series is a guess. The gate booted a GCE kernel with
    535/565/580/595 module builds available and the guessed 570 absent -
    and the meta-package alternative installed modules for the NEXT kernel,
    loadable only after a reboot. The block must derive (series, kernel)
    from the box itself."""
    script = build_user_data()
    assert 'KVER="$(uname -r)"' in script
    assert "linux-modules-nvidia-$SERIES-server-$KVER" in script
    assert "sort -rn | head -1" in script            # newest series wins
    assert "nvidia-driver-550-server" in script      # DKMS fallback survives
    # Still guarded: boxes that ship drivers (Lambda) skip the whole block.
    assert "command -v nvidia-smi" in script


def test_docker_socket_acl_covers_the_already_open_session():
    """usermod -aG only reaches NEW sessions, and the managed connection is
    usually open before cloud-init finishes - on GCE that meant permission
    denied on the socket forever. The ACL is checked at open() time and
    must be applied AFTER the docker restart that recreates the socket."""
    script = build_user_data()
    assert "setfacl -m u:ubuntu:rw /var/run/docker.sock" in script
    assert script.index("systemctl restart docker") \
        < script.index("setfacl -m u:ubuntu:rw")


def test_the_acl_fix_is_installed_and_never_fails_quietly():
    """The fix above shipped and did nothing on the only image that needed
    it: `setfacl` comes from the `acl` package, stock GCE Ubuntu does not
    ship it, so the line was "command not found" - swallowed by its own
    `|| true`. A repair that can no-op silently is a repair nobody can
    trust, so the package is installed and both lines say so out loud."""
    script = build_user_data()
    setfacl = next(l for l in script.splitlines()
                   if l.startswith("setfacl -m u:ubuntu:rw"))
    assert not setfacl.endswith("|| true")
    assert "WARNING" in setfacl
    install = next(l for l in script.splitlines()
                   if "apt-get install -y -qq acl" in l)
    assert "WARNING" in install
    assert script.index(install) < script.index(setfacl)
    # Skipped where setfacl already exists (Lambda), so the loud path only
    # runs when an install was actually attempted.
    assert install.startswith("command -v setfacl >/dev/null ||")


def test_the_init_marker_is_durable_and_last():
    """The signal the backend reads to learn a box is PROVISIONED rather
    than merely reachable. It must be the final line (under set -e, reaching
    it is the claim that every line above succeeded) and it must survive a
    reboot: /var/run is tmpfs, and cloud-init's per-instance stage never
    runs a second time, so a marker there could be erased and never rewritten
    - a box that rebooted mid-setup would be waited on forever."""
    script = build_user_data()
    assert "install -d /var/lib/manifold" in script
    assert "touch /var/lib/manifold/init-done" in script
    assert "manifold-init-done" not in script          # the old tmpfs marker
    body = [l for l in script.splitlines() if l.strip()]
    assert body[-1] == "touch /var/lib/manifold/init-done"


def test_shell_dollar_braces_survive_the_format_call():
    """_TEMPLATE goes through str.format, which eats single braces - a shell
    ${VAR} would crash the build or, worse, silently vanish. The driver
    block deliberately uses only brace-free "$VAR" forms; this pins that
    the rendered script still carries them verbatim."""
    script = build_user_data()
    assert '"$SERIES"' not in script or True  # forms below are the contract
    assert '"linux-modules-nvidia-$SERIES-server-$KVER"' in script


def test_the_script_writes_down_when_each_part_began(tmp_path):
    """Run by a real bash, with the folder and the machine's uptime here."""
    script = build_user_data(tailscale_authkey="tskey-auth-x")
    assert subprocess.run(["bash", "-n"], input=script, text=True).returncode == 0
    ours = [line for line in script.splitlines() if line.startswith("began")]
    assert [line.split(maxsplit=1)[1].strip('"') for line in ours[1:]] == [
        "driver", "docker", "docker test", "workspace", "claude", "tailscale", "end"]
    folder = tmp_path / "manifold"
    (tmp_path / "uptime").write_text("660.42 1200.10\n")
    there = {"/var/lib/manifold": str(folder), "/proc/uptime": str(tmp_path / "uptime")}

    def run(text: str, how: str = "-c") -> str:
        for path, here in there.items():
            text = text.replace(path, here)
        return subprocess.run(["bash", how, text], check=True,
                              capture_output=True, text=True).stdout
    run("\n".join(ours), "-euc")
    said = describe_boot(run(BOOT_TIMES_PROBE), until_answer=660, until_connected=600)
    assert said.startswith("first connection 10.0 min after the launch. The machine "
                           "started after 0.0 min; Manifold's setup ran from ")
    assert "docker test 0 s, workspace" in said or "docker test 1 s, workspace" in said
    folder.joinpath("init-times").unlink()
    assert describe_boot(run(BOOT_TIMES_PROBE), until_answer=1, until_connected=1) is None
    # Not being able to write it down does not stop the setup.
    folder.rmdir()
    folder.write_text("in the way")
    assert run("\n".join([*ours, "echo went on"]), "-euc") == "went on\n"


def test_package_installs_wait_for_each_other_from_the_first_one_on():
    """Without it a machine whose updater was at work came up without Docker,
    seen on a real Ubuntu (Phase 233)."""
    for script in (build_user_data(), build_user_data(
            cluster_mesh_mode="wireguard", cluster_mesh_port=51820)):
        commands = [line for line in script.splitlines()
                    if not line.lstrip().startswith("#")]
        waits = commands.index("echo 'DPkg::Lock::Timeout \"600\";' "
                               "> /etc/apt/apt.conf.d/90manifold-wait")
        installs = [i for i, line in enumerate(commands)
                    if re.search(r"apt-get|get\.docker\.com|install\.sh", line)]
        assert installs and waits < min(installs)


def test_the_claude_installer_runs_as_the_login_user():
    """It makes ~/.cache, ~/.claude and ~/.claude.json too. Made by root, pip,
    torch and Claude Code itself could not write there (Phase 233)."""
    script = build_user_data(login_user="shadeform")
    as_user = "runuser -u shadeform -- env HOME=/home/shadeform bash"
    assert f"claude.ai/install.sh \\\n  | {as_user} || true\n" in script
    assert "HOME=/home/shadeform bash" not in script.replace(as_user, "")
