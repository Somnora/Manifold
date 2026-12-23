"""cloud-init user-data generation.

The script installs Docker + NVIDIA Container Toolkit, the sidecar
(loopback-only), and the Claude Code CLI. If and only if the launch carries
a Tailscale auth key, it also installs and joins Tailscale with SSH enabled.
The sidecar binds to 127.0.0.1 and Docker jobs are published to 127.0.0.1
by the dispatcher. sshd is the only TCP listener on the public network;
with Tailscale, tailscaled also binds a UDP port (41641) on every interface
and takes the tailnet's TCP 22 and a peer API on the tailnet address (see
DECISIONS.md, Phase 118).

A node of a multi-node cluster (Phase 118) additionally gets a host
firewall FIRST, before anything that listens is installed: from the public
network only sshd and the mesh's UDP port get in (cluster_firewall.py).
Single instances and one-node clusters get no such block, and their script
is byte for byte what it was.

The sidecar source is embedded verbatim into the user-data (it is a single
file well under Lambda's 1 MB limit), so instances need no fetch-from-
somewhere step and no extra credentials.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import cluster_firewall
from .config import RESOURCE_ROOT

SIDECAR_PATH = RESOURCE_ROOT / "sidecar" / "manifold_sidecar.py"

_TEMPLATE = """#!/bin/bash
# Manifold cloud-init: Docker + NVIDIA toolkit, sidecar (127.0.0.1 only),
# Claude Code CLI{tailscale_note}. {listener_note}
set -euxo pipefail
exec > /var/log/manifold-init.log 2>&1

export DEBIAN_FRONTEND=noninteractive
{cluster_block}
# When each part below began, by this machine's clock. Manifold reads it once
# the machine is ready and says where the boot time went (Phase 147).
began() {{ {{ install -d /var/lib/manifold && echo "$(date +%s) $1" >> /var/lib/manifold/init-times; }} || true; }}
began driver
# --- NVIDIA driver (Phase 87) ---------------------------------------------
# Lambda images ship the driver, so this whole block no-ops there - the
# `command -v` guard is the provider switch, not a template flag. Stock GCE
# Ubuntu ships NO driver, and installing one is the boot-time price of
# using a plain Ubuntu image (chosen because it consumes cloud-init
# user-data, the same rider Lambda boots with). The -gcp package carries
# prebuilt kernel modules for GCE's kernel; the fallback DKMS-builds on
# anything else. Takes several minutes: the dispatcher's GPU probe holds
# jobs until a container can actually see the card, so slow is safe.
if ! command -v nvidia-smi >/dev/null; then
  apt-get update -qq
  # Discover, never guess: prebuilt module packages exist per (driver
  # series x exact kernel build), and the series line moves. The 2026-08-15
  # gate booted a kernel with 535/565/580/595 builds available and 570 -
  # the hardcoded guess - absent; worse, the meta-package installed modules
  # for the NEXT kernel, loadable only after a reboot nobody asked for.
  # So: newest series that has modules for the RUNNING kernel, exactly.
  KVER="$(uname -r)"
  SERIES="$(apt-cache search linux-modules-nvidia- 2>/dev/null \
    | grep -oE "linux-modules-nvidia-[0-9]+-server-$KVER" \
    | sed -E "s/linux-modules-nvidia-([0-9]+)-server-.*/\\1/" \
    | sort -rn | head -1)"
  if [ -n "$SERIES" ]; then
    apt-get install -y -qq "linux-modules-nvidia-$SERIES-server-$KVER" \
      "nvidia-driver-$SERIES-server"
  else
    # No prebuilt modules for this kernel at all: DKMS builds its own.
    apt-get install -y -qq nvidia-driver-550-server
  fi
  modprobe nvidia || true
fi

# --- Docker + NVIDIA Container Toolkit (Lambda images ship the driver) ----
began docker
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sh
fi
# The SSH user runs docker; ensure it can reach the daemon socket.
usermod -aG docker {login_user} || true
if ! command -v nvidia-ctk >/dev/null; then
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \\
    | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \\
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \\
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list
  apt-get update -qq
  apt-get install -y -qq nvidia-container-toolkit
fi
# Register the NVIDIA runtime with docker on EVERY boot, NOT only when the
# toolkit was just installed. Lambda images ship the toolkit, so the guard
# above is skipped and a freshly installed docker is never wired to the
# runtime — making `docker run --gpus all` fail with an OCI error (exit 126)
# on every GPU job. This was masked until job exit codes became honest.
# Idempotent, so safe to run unconditionally.
nvidia-ctk runtime configure --runtime=docker || echo "manifold: WARNING nvidia-ctk configure failed"
systemctl restart docker || true
# Group membership only reaches NEW login sessions, and Manifold's managed
# SSH connection is usually established while this script is still running
# - so on images where ubuntu was NOT already in the docker group (GCE;
# Lambda bakes it in), that live session got "permission denied" on the
# docker socket forever. An ACL is checked at open() time, not session
# start, so it fixes the already-open session too. Placed after the docker
# restart because restarting the daemon recreates the socket.
#
# setfacl lives in the `acl` package, which stock GCE Ubuntu does NOT ship.
# Without this install the line below was "command not found", swallowed by
# its own `|| true`, on the ONE image the fix was written for - so the fix
# shipped and never ran. Both lines say so out loud now: a repair that can
# fail silently is a repair nobody can trust.
command -v setfacl >/dev/null || apt-get install -y -qq acl || echo "manifold: WARNING acl install failed (docker socket ACL cannot be applied)"
setfacl -m u:{login_user}:rw /var/run/docker.sock || echo "manifold: WARNING setfacl on the docker socket failed (sessions opened before this may not reach docker)"
# Boot-time proof that GPU containers work, recorded in this init log (view
# it from the in-app Terminal: cat /var/log/manifold-init.log). Also warms
# the base image gpu-smoke uses.
began "docker test"
if docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi -L; then
  echo "manifold: docker --gpus all OK"
else
  echo "manifold: WARNING docker --gpus all FAILED (GPU jobs will fail)"
fi

# --- Workspace layout ------------------------------------------------------
began sidecar
mkdir -p /workspace/ephemeral
chown {login_user}:{login_user} /workspace/ephemeral

# --- Sidecar: single file, loopback only, systemd-supervised ---------------
# Install deps into the SAME interpreter systemd runs (/usr/bin/python3).
# On Lambda ML images `python3` in root's PATH is often conda's, so a bare
# `python3 -m pip install` lands the packages where /usr/bin/python3 cannot
# import them and the service crash-loops on every boot ("sidecar not
# reachable"). --break-system-packages covers PEP 668 (Ubuntu 23.04+); the
# bare-retry covers older pip that rejects the flag. Non-fatal: a telemetry
# sidecar that fails to install must not brick an otherwise usable GPU box.
apt-get install -y -qq python3-pip || /usr/bin/python3 -m ensurepip || true
/usr/bin/python3 -m pip install --quiet --break-system-packages 'fastapi>=0.115' 'uvicorn>=0.30' pynvml \
  || /usr/bin/python3 -m pip install --quiet 'fastapi>=0.115' 'uvicorn>=0.30' pynvml \
  || echo "WARNING: sidecar deps failed to install; telemetry/files disabled"
install -d /opt/manifold
cat > /opt/manifold/manifold_sidecar.py <<'MANIFOLD_SIDECAR_EOF'
{sidecar_source}
MANIFOLD_SIDECAR_EOF

cat > /etc/systemd/system/manifold-sidecar.service <<'UNIT'
[Unit]
Description=Manifold GPU sidecar (loopback only)
After=network.target

[Service]
ExecStart=/usr/bin/python3 /opt/manifold/manifold_sidecar.py
Restart=always
RestartSec=2
User={login_user}

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now manifold-sidecar

# --- Claude Code CLI (auth is manual/interactive on first use) -------------
began claude
curl -fsSL https://claude.ai/install.sh | HOME=/home/{login_user} bash || true
chown -R {login_user}:{login_user} /home/{login_user}/.local || true
# The installer drops the binary in ~/.local/bin but does not put it on PATH,
# so a fresh Open Terminal shell can't find `claude`. Add it for every login
# shell (profile.d) AND interactive bash (.bashrc), so it just works.
echo 'export PATH="$HOME/.local/bin:$PATH"' > /etc/profile.d/manifold-path.sh
chmod 644 /etc/profile.d/manifold-path.sh
grep -q '.local/bin' /home/{login_user}/.bashrc 2>/dev/null \
  || echo 'export PATH="$HOME/.local/bin:$PATH"' >> /home/{login_user}/.bashrc
chown {login_user}:{login_user} /home/{login_user}/.bashrc || true
{tailscale_block}
# --- The init signal -------------------------------------------------------
# The one thing the backend reads to learn that this machine is PROVISIONED,
# not merely reachable over SSH (Phase 110). Under `set -e` reaching this
# line means every line above it succeeded, which is a stronger claim than
# cloud-init's own boot-finished can make: a reboot rewrites boot-finished at
# the end of the NEXT boot while the per-instance user-data script stays
# incomplete.
#
# /var/lib, not /var/run: /var/run is tmpfs, so a driver-upgrade reboot
# mid-setup would erase the marker while cloud-init's per-instance stage
# never runs again - and the backend would wait for a file that can no
# longer appear.
began end
install -d /var/lib/manifold
touch /var/lib/manifold/init-done
"""

_TAILSCALE_BLOCK = """
began tailscale
# --- Tailscale (this launch requested tailscale mode) -----------------------
# Joins the tailnet so the orchestrator AND other machines on the tailnet
# can SSH in. Not outbound-only: tailscaled binds UDP 41641 on every
# interface (IPv4 and IPv6) for direct paths between peers, --ssh claims TCP
# 22 on the tailnet address, and it serves a peer API on that address.
curl -fsSL https://tailscale.com/install.sh | sh
# The auth key must never reach the init log: `set -x` traces every
# command with its arguments into /var/log/manifold-init.log.
set +x
tailscale up --authkey='{authkey}' --ssh --hostname='{hostname}'
set -x
"""

# The header's claim about listeners, by what the script sets up. The
# first is the text every script carried before Phase 118, unchanged.
_LISTENERS_PLAIN = "sshd stays the only public listener."
_LISTENERS_TAILSCALE = ("Public listeners: sshd, and tailscaled's UDP "
                        "port.")
_LISTENERS_CLUSTER = ("Cluster node: public network gets sshd and mesh "
                      "UDP {port} only.")


# What the script wrote down with `began`, then this machine's clock and for
# how long it has been running.
BOOT_TIMES_PROBE = ("cat /var/lib/manifold/init-times 2>/dev/null; "
                    'echo "$(date +%s) now $(cut -d. -f1 /proc/uptime)"')


# Why the sidecar does not answer: is the service up, how often did it start
# again, which Python runs it, and the last error of each: the install, the
# service. Only our own program's lines are read.
SIDECAR_PROBE = """
echo "service $(systemctl is-active manifold-sidecar)"
echo "restarts $(systemctl show -p NRestarts --value manifold-sidecar)"
/usr/bin/python3 --version 2>&1
grep -hE '^(ERROR|WARNING: sidecar)' /var/log/manifold-init.log | tail -n 2
sudo -n journalctl -u manifold-sidecar -n 60 -o cat --no-pager 2>/dev/null \\
  | grep -E '^[A-Za-z_.]+(Error|Exception)|status=|address already in use' | tail -n 2
"""


def describe_boot(answer: str, *, until_answer: float,
                  until_connected: float) -> str | None:
    """Where the time from the launch to a ready machine went, from the answer
    to BOOT_TIMES_PROBE. None when it does not say, or makes no sense.

    Both arguments are seconds since the launch: when the answer came, and
    when the first SSH connection was there. The machine's clock is only
    compared with itself."""
    steps: list[tuple[int, str]] = []
    try:
        for line in answer.strip().splitlines():
            at, name = line.split(maxsplit=1)
            steps.append((int(at), name))
        now, last = steps.pop()
        uptime = int(last.removeprefix("now "))
    except (ValueError, IndexError):
        return None
    if not steps or [*steps, (now, "")] != sorted([*steps, (now, "")],
                                                  key=lambda step: step[0]):
        return None                 # the clock was set while the script ran

    def after(at: int) -> str:
        return f"{(until_answer - (now - at)) / 60:.1f}"

    parts = ", ".join(
        f"{name} {end - at} s"
        for (at, name), (end, _) in zip(steps, steps[1:]))
    started, (ended, last_step) = steps[0][0], steps[-1]
    setup = (f"Manifold's setup ran from {after(started)} to {after(ended)} min "
             f"({parts})" if last_step == "end" else
             f"Manifold's setup began after {after(started)} min and did not get "
             f"past: {last_step}")
    return (f"first connection {until_connected / 60:.1f} min after the launch. "
            f"The machine started after {after(now - uptime)} min; {setup}")


# The account the script sets up when the caller names none: the user
# Lambda and GCP images log in as.
DEFAULT_LOGIN_USER = "ubuntu"

# What a login user may look like. It is written into a script that runs as
# root, so anything that is not a plain Linux account name is refused
# rather than quoted.
_LOGIN_USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")


# A Tailscale auth key goes inside single quotes in a root shell script: a
# quote or a control character there would end the string and run the
# rest. Real keys (tskey-auth-..., tskey-client-...?ephemeral=true) are
# plain printable ASCII.
_AUTHKEY_RE = re.compile(r"^[A-Za-z0-9_.:?=&%+/-]+$")


def build_user_data(*, tailscale_authkey: str = "", hostname: str = "",
                    login_user: str = DEFAULT_LOGIN_USER,
                    cluster_mesh_mode: str | None = None,
                    cluster_mesh_port: int | None = None) -> str:
    """Render the cloud-init script; embeds the sidecar source.

    login_user (Phase 117) is the account Manifold's SSH connection logs in
    as on this cloud's images, and so the account that must reach Docker,
    own /workspace/ephemeral, run the sidecar and find `claude` on its
    PATH. It is "ubuntu" on Lambda and GCP and "shadeform" on Shadeform;
    its home is taken to be /home/<login_user>. With the default the script
    is byte-for-byte what it was before the parameter existed.

    The script does not create the account. On an image without it,
    `chown` fails under `set -e` and the init signal at the bottom is
    never written. What the provisioning gate does then depends on who ran
    the script. Where cloud-init ran it (Lambda, GCP), cloud-init's own
    "boot finished" file says the script is over, and the launch is
    promoted to active WITH a warning that setup did not complete. Where
    it did not (Shadeform runs it from its own startup service), only the
    marker counts, so the launch waits out its provisioning budget and
    fails instead of reporting ready on a box nobody can use.
    """
    if not _LOGIN_USER_RE.match(login_user or ""):
        raise ValueError(
            f"login_user must be a plain Linux account name, got "
            f"{login_user!r}")
    sidecar_source = SIDECAR_PATH.read_text()
    if "MANIFOLD_SIDECAR_EOF" in sidecar_source:
        raise ValueError("sidecar source must not contain the heredoc marker")
    if tailscale_authkey:
        if not _AUTHKEY_RE.match(tailscale_authkey):
            # Never quoted back: it is a secret.
            raise ValueError(
                "TAILSCALE_AUTHKEY contains a character that cannot be "
                "written into the boot script safely (the value is not "
                "shown)")
        ts_block = _TAILSCALE_BLOCK.format(
            authkey=tailscale_authkey, hostname=hostname or "manifold-gpu"
        )
        note = ", Tailscale"
        listeners = _LISTENERS_TAILSCALE
    else:
        ts_block = ""
        note = ""
        listeners = _LISTENERS_PLAIN
    if cluster_mesh_mode:
        # Phase 118: a node of a cluster with more than one node. The
        # firewall goes in first, before the driver, Docker, the sidecar or
        # Tailscale: nothing that listens is ever up without it.
        port = cluster_firewall.mesh_port_for(
            cluster_mesh_mode, cluster_mesh_port
            if cluster_mesh_port is not None else 0)
        cluster_block = cluster_firewall.boot_block(
            mesh_mode=cluster_mesh_mode, mesh_port=port)
        listeners = _LISTENERS_CLUSTER.format(port=port)
    else:
        cluster_block = ""
    return _TEMPLATE.format(
        sidecar_source=sidecar_source,
        tailscale_block=ts_block,
        tailscale_note=note,
        listener_note=listeners,
        cluster_block=cluster_block,
        login_user=login_user,
    )
