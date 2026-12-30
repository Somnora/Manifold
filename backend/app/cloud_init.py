"""cloud-init user-data generation.

The script installs Docker + NVIDIA Container Toolkit and the Claude Code
CLI. If and only if the launch carries a Tailscale auth key, it also installs
and joins Tailscale with SSH enabled. Docker jobs are published to 127.0.0.1
by the dispatcher. sshd is the only TCP listener on the public network;
with Tailscale, tailscaled also binds a UDP port (41641) on every interface
and takes the tailnet's TCP 22 and a peer API on the tailnet address (see
DECISIONS.md, Phase 118).

A node of a multi-node cluster (Phase 118) additionally gets a host
firewall FIRST, before anything that listens is installed: from the public
network only sshd and the mesh's UDP port get in (cluster_firewall.py).
Single instances and one-node clusters get no such block, and their script
is byte for byte what it was.

Nothing of Manifold's own is installed: what it wants to know about the
machine, it asks over SSH (sidecar_client.py).
"""

from __future__ import annotations

import re

from . import cluster_firewall

_TEMPLATE = """#!/bin/bash
# Manifold cloud-init: Docker + NVIDIA toolkit, Claude Code CLI{tailscale_note}. {listener_note}
set -euxo pipefail
exec > /var/log/manifold-init.log 2>&1

export DEBIAN_FRONTEND=noninteractive
# Two programs that install packages at the same time: the second one waits
# for the first, up to 10 minutes, where it would fail at once. Ubuntu's own
# updates run soon after a boot, and people's scripts and agents install
# their packages here too (Phase 233).
echo 'DPkg::Lock::Timeout "600";' > /etc/apt/apt.conf.d/90manifold-wait
# Ubuntu installs its security updates by itself every morning. After one of
# Docker the new `docker` may refuse the Docker that still runs, and no job can
# start; after one of the driver none gets the GPU; a new kernel has no driver
# after a restart. These wait for a person, the rest is still updated
# (Phase 292).
echo 'Unattended-Upgrade::Package-Blacklist {{ "docker"; "containerd"; "runc"; "nvidia-"; "libnvidia-"; "linux-"; }};' \\
  > /etc/apt/apt.conf.d/90manifold-updates
# A step that fails is tried again, seven times within about three minutes
# (Phase 266): a download can break off, and `apt-get update` fails at once
# while another program runs one, for which apt has no setting. Without this
# one such moment ended the setup here, and the machine had no Docker.
# What it calls must fail as a whole: `set -e` does not count in there, so
# commands are joined with &&.
again() {{
  for pause in 5 10 20 40 60 60; do
    if "$@"; then return 0; fi
    echo "manifold: that failed, trying it again in $pause s: $*"
    sleep "$pause"
  done
  "$@"
}}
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
# anything else. Takes a while: the dispatcher's GPU probe holds jobs until a
# container can actually see the card, so slow is safe.
if ! command -v nvidia-smi >/dev/null; then
  again apt-get update -qq
  # Discover, never guess: prebuilt kernel modules exist per driver series and
  # exact kernel, and the line of series moves. The 2026-08-15 gate had 535,
  # 565, 580 and 595 for its kernel, and not the 570 that stood here.
  # nvidia-driver-... compiles its own modules beside them, for minutes, so the
  # driver comes as the packages "no-dkms" (Phase 366). Then the two must be of
  # ONE version, or nvidia-smi says "Driver/library version mismatch" and no job
  # gets the GPU: a new version has modules for the newest kernel only, and an
  # image can be one kernel behind. The version is that of the library the
  # package brings, because the one of a series that ended brings the next
  # series. Those without -open first, then the newest; none before 580, the
  # first one for containers with CUDA 13.
  KVER="$(uname -r)"
  version_in() {{ apt-cache show --no-all-versions "$1" 2>/dev/null | sed -nE "s/^$2([0-9.]+).*/\\1/p" | head -n 1 || true; }}
  DRIVER=""
  for KIND in $(apt-cache search linux-modules-nvidia- 2>/dev/null \
      | sed -nE "s/^linux-modules-nvidia-([0-9]+-server(-open)?)-$KVER .*/\\1/p" \
      | sort -t- -k3,3 -k1,1nr); do
    [ "${{KIND%%-*}}" -ge 580 ] || continue
    MADE="$(version_in "linux-modules-nvidia-$KIND-$KVER" "Depends: .*nvidia-kernel-common-[0-9]+-server \\(>= ")"
    COMES="$(version_in "nvidia-headless-no-dkms-$KIND" "Depends: .*libnvidia-compute-${{KIND%-open}} \\(= ")"
    if [ -n "$MADE" ] && [ "$MADE" = "$COMES" ]; then DRIVER="$KIND"; break; fi
    echo "manifold: not driver $KIND: it is $COMES, its modules for $KVER are $MADE"
  done
  if [ -n "$DRIVER" ]; then
    OF="${{DRIVER%-open}}"
    apt-get install -y -qq "linux-modules-nvidia-$DRIVER-$KVER" "nvidia-headless-no-dkms-$DRIVER" \
      "nvidia-utils-$OF" "libnvidia-decode-$OF" "libnvidia-encode-$OF" "libnvidia-extra-$OF" \
      "libnvidia-fbc1-$OF" "libnvidia-gl-$OF"
  else
    # None goes with this kernel: the machine compiles the modules itself.
    apt-get install -y -qq "linux-headers-$KVER" nvidia-driver-580-server
  fi
  modprobe nvidia || true
fi

# --- Docker + NVIDIA Container Toolkit (Lambda images ship the driver) ----
began docker
get_docker() {{ curl -fsSL https://get.docker.com | sh; }}
if ! command -v docker >/dev/null; then
  again get_docker
fi
# The SSH user runs docker; ensure it can reach the daemon socket.
usermod -aG docker {login_user} || true
get_toolkit() {{
  # --yes: the second time the file is there already, and gpg would ask.
  curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \\
    | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \\
  && curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \\
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \\
    > /etc/apt/sources.list.d/nvidia-container-toolkit.list \\
  && apt-get update -qq \\
  && apt-get install -y -qq nvidia-container-toolkit
}}
if ! command -v nvidia-ctk >/dev/null; then
  again get_toolkit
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
began workspace
mkdir -p /workspace/ephemeral
chown {login_user}:{login_user} /workspace/ephemeral
# People's own scripts expect pip. Not every image has it. On Ubuntu 24.04 it
# only installs into a virtual environment, and no image of Ubuntu can make one.
apt-get install -y -qq python3-pip python3-venv || true

# --- Claude Code CLI (auth is manual/interactive on first use) -------------
began claude
# As the login user, not as root: it makes ~/.cache too, and what root makes
# there, pip, torch and others may not write into later (Phase 233).
curl -fsSL --retry 3 https://claude.ai/install.sh \\
  | runuser -u {login_user} -- env HOME=/home/{login_user} bash || true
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
get_tailscale() {{ curl -fsSL https://tailscale.com/install.sh | sh; }}
again get_tailscale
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


# Where the script is, or stopped: the part it began last, and the last line
# that is not `set -x` naming a command.
SETUP_STEP_PROBE = r"""
echo "at=$(tail -n 1 /var/lib/manifold/init-times 2>/dev/null | cut -d' ' -f2-)"
echo "said=$(grep -Ev '^(\+|$)' /var/log/manifold-init.log 2>/dev/null | tail -n 1 | cut -c1-200)"
"""


def describe_step(answer: str) -> str:
    """The answer to SETUP_STEP_PROBE, as "docker (E: Could not get lock)".
    Empty when the machine does not say."""
    said = dict(line.split("=", 1) for line in answer.splitlines() if "=" in line)
    at, last = said.get("at", "").strip(), said.get("said", "").strip()
    return f"{at or 'its first step'} ({last})" if last else at


def describe_boot(answer: str, *, until_answer: float, until_connected: float,
                  until_address: float | None = None,
                  until_active: float | None = None) -> str | None:
    """Where the time from the launch to a ready machine went, from the answer
    to BOOT_TIMES_PROBE. None when it does not say, or makes no sense.

    The others are seconds since the launch: when the answer came, when the
    first SSH connection was there, when the cloud first gave the machine's
    address and when it called it active (None: that was not seen, for example
    because Manifold was started later). The machine's clock is only compared
    with itself."""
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
    cloud = "".join(
        f"; its cloud {what} after {seconds / 60:.1f} min"
        for what, seconds in (("gave its address", until_address),
                              ("called it active", until_active))
        if seconds is not None)
    return (f"first connection {until_connected / 60:.1f} min after the launch. "
            f"The machine started after {after(now - uptime)} min; {setup}{cloud}")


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
    """Render the cloud-init script.

    login_user (Phase 117) is the account Manifold's SSH connection logs in
    as on this cloud's images, and so the account that must reach Docker,
    own /workspace/ephemeral and find `claude` on its PATH. It is "ubuntu"
    on Lambda and GCP and "shadeform" on Shadeform; its home is taken to be /home/<login_user>. With the default the script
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
        # firewall goes in first, before the driver, Docker or Tailscale:
        # nothing that listens is ever up without it.
        port = cluster_firewall.mesh_port_for(
            cluster_mesh_mode, cluster_mesh_port
            if cluster_mesh_port is not None else 0)
        cluster_block = cluster_firewall.boot_block(
            mesh_mode=cluster_mesh_mode, mesh_port=port)
        listeners = _LISTENERS_CLUSTER.format(port=port)
    else:
        cluster_block = ""
    return _TEMPLATE.format(
        tailscale_block=ts_block,
        tailscale_note=note,
        listener_note=listeners,
        cluster_block=cluster_block,
        login_user=login_user,
    )
