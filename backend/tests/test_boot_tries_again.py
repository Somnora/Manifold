"""The whole boot script, run by a real bash on a made-up machine whose
downloads and package lists fail for a while (Phase 266).

One failed `apt-get update` or download ended the setup, and the machine came
up without Docker. Every program the script calls is a stand-in that writes
down its call and can be told to fail a number of times.
"""

import os
import re
import shutil
import subprocess

import pytest

from app.cloud_init import SETUP_STEP_PROBE, build_user_data, describe_step

# What the script may use of this computer. Nothing else is on its PATH, so a
# Docker that is installed here is not found.
OURS = ("bash", "sh", "cat", "cut", "date", "chmod", "grep", "head", "install",
        "mkdir", "sed", "sort", "tail", "touch", "uname")

STAND_IN = """#!/bin/sh
echo "$NAME $*" >> "$THERE/calls"
for told in "$THERE"/fail/*; do
  [ -e "$told" ] || continue
  read -r left what < "$told"
  case "$NAME $*" in *"$what"*)
    if [ "$left" -gt 0 ]; then echo "$((left - 1)) $what" > "$told"; exit 100; fi;;
  esac
done
"""
INSTALLS = {"get.docker.com": "docker", "tailscale.com": "tailscale",
            "nvidia-container-toolkit": "nvidia-ctk", "wireguard-tools": "wg-quick",
            "nftables": "nft"}


class Machine:
    def __init__(self, folder):
        self.there = folder
        for name in ("bin", "fail", "var/log", "etc/apt/apt.conf.d",
                     "etc/apt/sources.list.d", "etc/profile.d", "etc/systemd/system",
                     "usr/share/keyrings", "home/ubuntu"):
            (folder / name).mkdir(parents=True)
        for name in OURS:
            (folder / "bin" / name).symlink_to(shutil.which(name))
        gives = "".join(f'  *{what}*) ln="$THERE/bin/{gets}";;\n'
                        for what, gets in INSTALLS.items())
        # What is fetched or installed is there afterwards.
        self.stand_in("apt-get", f'case "$*" in install*) case "$*" in\n{gives}'
                                 '  *) exit 0;; esac\n'
                                 'cat "$THERE/bin/true" > "$ln"; chmod +x "$ln";; esac\n')
        self.stand_in("curl", f'ln=; case "$*" in\n{gives}  *) ;; esac\n'
                              '[ -z "$ln" ] || echo "cat $THERE/bin/true > $ln; '
                              'chmod +x $ln"\n')
        self.stand_in("gpg", "cat > /dev/null\n")
        self.stand_in("runuser", "cat > /dev/null\n")
        for name in ("true", "apt-cache", "chown", "modprobe", "nvidia-smi", "setfacl",
                     "sleep", "systemctl", "usermod"):
            self.stand_in(name)

    def stand_in(self, name: str, then: str = "") -> None:
        path = self.there / "bin" / name
        path.write_text(STAND_IN.replace("$NAME", name if name != "true" else "tool")
                        .replace("$THERE", str(self.there))
                        + then.replace("$THERE", str(self.there)), encoding="utf-8")
        path.chmod(0o755)

    def fail(self, times: int, what: str) -> None:
        told = self.there / "fail"
        (told / str(len(list(told.iterdir())))).write_text(f"{times} {what}\n",
                                                           encoding="utf-8")

    def boot(self, **how) -> int:
        script = build_user_data(**how)
        for path in ("/var/", "/etc/", "/usr/share/", "/usr/sbin/", "/workspace", "/home/"):
            here = "/bin/" if path == "/usr/sbin/" else path
            for before in (" ", '"', "=", "'", ">", "\n"):
                script = script.replace(before + path, f"{before}{self.there}{here}")
        return self.bash(script).returncode

    def bash(self, script: str) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", "-c", script], env={"PATH": str(self.there / "bin")},
                              stdin=subprocess.DEVNULL, cwd=self.there, timeout=60,
                              capture_output=True, text=True)

    def step(self) -> str:
        """What Manifold hears when it asks where the setup is."""
        return describe_step(self.bash(SETUP_STEP_PROBE.replace(
            " /var/", f" {self.there}/var/")).stdout)

    def calls(self, *of: str) -> list[str]:
        made = (self.there / "calls").read_text(encoding="utf-8").splitlines()
        return [call for call in made if call.startswith(of or "")]

    @property
    def done(self) -> bool:
        return (self.there / "var/lib/manifold/init-done").exists()

    def log(self) -> str:
        return (self.there / "var/log/manifold-init.log").read_text(encoding="utf-8")


@pytest.fixture
def machine(tmp_path):
    if os.name == "nt":
        pytest.skip("a boot script for Ubuntu, run by bash")
    return Machine(tmp_path / "machine")


CLUSTER = {"cluster_mesh_mode": "wireguard", "cluster_mesh_port": 51820}


def test_nothing_is_tried_twice_when_all_goes_well(machine):
    assert machine.boot(tailscale_authkey="tskey-auth-x") == 0, machine.log()
    assert machine.done and machine.calls("sleep") == []
    assert [c for c in machine.calls("curl") if "docker.com" in c] == [
        "curl -fsSL https://get.docker.com"]
    assert (machine.there / "bin/nvidia-ctk").exists()


@pytest.mark.parametrize("what", [
    "apt-get update", "https://get.docker.com", "libnvidia-container/gpgkey",
    "nvidia-container-toolkit.list", "install -y -qq nvidia-container-toolkit",
    "https://tailscale.com/install.sh"])
def test_a_step_that_fails_for_a_while_is_tried_again(machine, what):
    machine.fail(3, what)
    assert machine.boot(tailscale_authkey="tskey-auth-x") == 0, machine.log()
    assert machine.done
    assert machine.calls("sleep") == ["sleep 5", "sleep 10", "sleep 20"]
    assert "manifold: that failed, trying it again in 5 s: " in machine.log()
    for tool in ("docker", "nvidia-ctk", "tailscale"):
        assert (machine.there / "bin" / tool).exists(), tool


def test_a_step_that_never_works_ends_the_setup(machine):
    machine.fail(99, "https://get.docker.com")
    assert machine.boot() != 0
    assert not machine.done
    assert machine.calls("sleep") == [f"sleep {s}" for s in (5, 10, 20, 40, 60, 60)]
    assert len([c for c in machine.calls("curl") if "docker.com" in c]) == 7
    assert machine.calls("systemctl restart docker") == []
    assert machine.step() == ("docker (manifold: that failed, trying it again in 60 s: "
                              "get_docker)")
    (machine.there / "var/lib/manifold/init-times").unlink()
    assert machine.step().startswith("its first step (")
    (machine.there / "var/log/manifold-init.log").unlink()
    assert machine.step() == ""             # it does not say


@pytest.mark.parametrize("times,comes_up", [(0, True), (2, True), (99, False)])
def test_a_cluster_node_without_its_tools_does_not_come_up(machine, times, comes_up):
    """`a && b` in braces after || does not end a script under `set -e` when
    `a` fails: the node went on without wg-quick, and its mesh failed later."""
    for there_already in ("nft", "nvidia-ctk", "docker"):       # as on Lambda
        (machine.there / "bin" / there_already).symlink_to("true")
    machine.fail(times, "apt-get update")
    assert (machine.boot(**CLUSTER) == 0) is comes_up, machine.log()
    assert machine.done is comes_up
    assert (machine.there / "bin/wg-quick").exists() is comes_up


MODULES = "linux-modules-nvidia-{}-6.8.0-1073-gcp"


@pytest.mark.parametrize("made_for,takes", [
    # As on 2026-12-28 for a kernel that is behind. The package of 615, which
    # ended, brings the libraries of 620.
    ({"595-server": "595.91.07", "580-server": "580.178.04",
      "615-server-open": "615.71.09"}, None),
    ({"595-server": "595.91.07", "620-server-open": "620.70.06"}, "620-server-open"),
    ({"595-server": "595.112.07", "620-server-open": "620.70.06"}, "595-server"),
    ({"595-server": "595.91.07", "580-server": "580.196.07"}, "580-server"),
    ({"595-server": "595.91.07", "565-server": "565.57.01"}, None),
    # Modules whose driver Ubuntu no longer has: apt-cache fails for it.
    ({"640-server": "640.10.01", "595-server": "595.112.07"}, "595-server"),
    ({}, None)])
def test_the_driver_and_its_kernel_modules_are_of_one_version(machine, made_for, takes):
    """With two, nvidia-smi says "Driver/library version mismatch" and the
    machine costs money without a GPU. apt installs them all the same. And no
    nvidia-driver-..., which compiles modules of its own (Phase 366)."""
    comes = {"620-server-open": "620.70.06", "595-server": "595.112.07",
             "580-server": "580.196.07", "565-server": "565.57.01"}
    found = "".join(f"echo '{MODULES.format(kind)} - Linux kernel nvidia modules'\n"
                    for kind in made_for)
    shows = "".join(
        f"  {MODULES.format(kind)}) echo 'Version: 6.8.0-1073.81~22.04.1'\n"
        f"    echo 'Depends: linux-image-6.8.0-1073-gcp, nvidia-kernel-common-"
        f"{kind.removesuffix('-open')} (<= {made}-1), nvidia-kernel-common-"
        f"{kind.removesuffix('-open')} (>= {made})';;\n" for kind, made in made_for.items())
    shows += "".join(
        f"  nvidia-headless-no-dkms-{kind}) echo 'Version: {is_}-0ubuntu0.22.04.1'\n"
        f"    echo 'Depends: nvidia-kernel-common-{kind.removesuffix('-open')} (>= {is_}), "
        f"libnvidia-compute-{kind.removesuffix('-open')} (= {is_}-0ubuntu0.22.04.1), x';;\n"
        for kind, is_ in comes.items())
    shows += ("  nvidia-headless-no-dkms-615-server-open) echo 'Version: 615.71.09-0ubuntu0.22.04.1'\n"
              "    echo 'Depends: nvidia-headless-no-dkms-620-server-open';;\n")
    machine.stand_in("apt-cache", f'case "$1" in search) {found or "true"}\n;; *)\n'
                                  f'for last; do :; done\ncase "$last" in\n{shows}'
                                  '  *) exit 100;; esac;; esac\n')
    (machine.there / "bin/uname").unlink()
    machine.stand_in("uname", "echo 6.8.0-1073-gcp\n")
    (machine.there / "bin/nvidia-smi").unlink()
    machine.boot()
    (asked,) = [c for c in (machine.there / "calls").read_text(encoding="utf-8").splitlines()
                if "nvidia-" in c and "server" in c and c.startswith("apt-get install")]
    if takes:
        assert asked.split("-qq ")[1].startswith(
            f"{MODULES.format(takes)} nvidia-headless-no-dkms-{takes} "
            f"nvidia-utils-{takes.removesuffix('-open')} ")
        assert "nvidia-driver" not in asked and "open" not in asked.split(takes)[-1]
    else:
        assert asked.split("-qq ")[1] == "linux-headers-6.8.0-1073-gcp nvidia-driver-580-server"


def test_ubuntus_own_updates_leave_the_jobs_alone(machine):
    """They come every morning. After one of Docker no job could start on a
    real machine: "client version 1.52 is too new" (Phase 292). Ubuntu compares
    each entry with the beginning of a package's name."""
    assert machine.boot() == 0, machine.log()
    says = (machine.there / "etc/apt/apt.conf.d/90manifold-updates").read_text(
        encoding="utf-8")
    assert re.fullmatch(r'Unattended-Upgrade::Package-Blacklist \{( "[a-z-]+";)+ \};\n', says)
    waits = re.compile("|".join(re.findall(r'"([^"]+)"', says)))
    for name in ("docker.io", "docker-ce", "containerd", "containerd.io", "runc",
                 "nvidia-driver-580-server", "nvidia-container-toolkit",
                 "libnvidia-compute-580-server", "linux-image-6.8.0-1045-gcp",
                 "linux-modules-nvidia-580-server-6.8.0-1045-gcp"):
        assert waits.match(name), name
    for name in ("openssh-server", "openssl", "libc6", "sudo", "python3.10"):
        assert not waits.match(name), name


def test_a_tailscale_key_is_not_in_the_log(machine):
    machine.fail(3, "https://tailscale.com/install.sh")
    assert machine.boot(tailscale_authkey="tskey-auth-secret") == 0
    assert "tailscale up" not in machine.log() and "tskey" not in machine.log()
