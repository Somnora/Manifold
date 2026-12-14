"""The cluster mesh stage: the I/O half (Phase 118, stage 2a).

cluster_mesh.py and cluster_firewall.py hold every decision about the
mesh and the host firewall. This module only RUNS commands on the nodes,
over each node's managed SSH connection, and hands what they print to
those modules. The orchestrator owns the rest: when the stage runs, the
keys (in memory), the state it writes, and the timeout
(Orchestrator._run_mesh).

Secrets. The only secret that passes through here is a node's rendered
WireGuard config (its private key and its preshared keys). It crosses the
wire once: into a 0600 file created O_EXCL under /tmp (sftp_write_private),
then `sudo install -m 600 -o root -g root` into /etc/wireguard, and the
staged copy is removed in a `finally` that a cancel cannot skip (the same
rule as the dispatcher's secret env-file). It is never logged, never put
in an exception or a returned reason, never stored. The one probe whose
raw output would carry keys, `wg show <iface> dump`, is redacted ON THE
NODE before it comes back: the private key field becomes "(none)" and
each preshared key a fixed placeholder that only says "one is set".

Every function here answers with data and never raises for a node that
misbehaves (a cancel still propagates): a command that did not run is
"no output", which the parsers read as "unknown", never as success.
"""

from __future__ import annotations

import asyncio
import shlex
from dataclasses import dataclass
from typing import Iterable

from . import cluster_firewall as fw
from .cluster_mesh import (
    WG_INTERFACE,
    FabricReport,
    ListenerAudit,
    NodeProbe,
    TailnetIpReport,
    WgQuickConfig,
    assess_fabric,
    audit_listeners,
    cluster_short_id,
    interface_for_mode,
    parse_ping,
    parse_tailscale_ip4,
    parse_tailscale_ping,
    parse_wg_show_dump,
    wg_config_path,
)

# Every probe is quick; a node that does not answer one inside this is
# not answering, and the check says so rather than waiting the SSH
# default of two minutes per command.
COMMAND_TIMEOUT_SECONDS = 30.0

# -- the commands -------------------------------------------------------------

ROUTES_PROBE = "ip -j route show"
ADDRS_PROBE = "ip -j addr show"
LINKS_PROBE = "ip -j link show"

# "" (no RDMA device) and None (the probe did not run) must stay apart, so
# an empty glob prints a marker instead of letting grep fail.
NO_RDMA_MARKER = "manifold-no-rdma"
FABRIC_PROBE = (
    "set -- /sys/class/infiniband/*/ports/*/state; "
    'if [ -e "$1" ]; then grep -H . /sys/class/infiniband/*/ports/*/state '
    "/sys/class/infiniband/*/ports/*/link_layer; "
    f"else echo {NO_RDMA_MARKER}; fi")

# Listening TCP and unconnected UDP sockets, numeric, with their process
# (root needed to see other users' processes). Two protocols, so ss
# prints its Netid column.
LISTENERS_PROBE = "sudo -n ss -Hltunp"

FIREWALL_PROBE = (f"sudo -n {fw.NFT} -j list table {fw.FIREWALL_FAMILY} "
                  f"{fw.FIREWALL_TABLE}")
UNITS_PROBE = (
    "printf 'unit=%s\\n' \"$(systemctl is-enabled "
    f"{fw.FIREWALL_UNIT} 2>/dev/null)\"; "
    "printf 'nftables=%s\\n' \"$(systemctl is-enabled nftables.service "
    "2>/dev/null)\"")

TAILNET_IP_PROBE = "sudo -n tailscale ip -4"

# A redacted preshared key: valid key syntax (so the parser keeps reading)
# that is not anyone's key. It only says "a preshared key is set".
PSK_PLACEHOLDER = "A" * 43 + "="
WG_DUMP_PROBE = (
    f"date +%s && sudo -n wg show {WG_INTERFACE} dump | "
    "awk -F'\\t' -v OFS='\\t' "
    "'NR==1{$1=\"(none)\"} "
    f"NR>1&&$2!=\"(none)\"{{$2=\"{PSK_PLACEHOLDER}\"}} "
    "{print}'")

WG_UNIT = f"wg-quick@{WG_INTERFACE}.service"
WG_UP = (f"sudo -n systemctl enable {WG_UNIT} && "
         f"sudo -n systemctl restart {WG_UNIT}")

STAGED_DIR = "/tmp"
STAGED_GLOB = f"{STAGED_DIR}/manifold-wg-*.conf"
STALE_STAGED_CLEANUP = f"rm -f {STAGED_GLOB}"


def ping_command(ip: str) -> str:
    # Three probes 0.2 s apart, 2 s to wait for the last reply: a tunnel
    # whose first packet triggers the handshake still answers.
    return f"ping -c 3 -W 2 -i 0.2 -n {shlex.quote(ip)}"


def tailscale_ping_command(ip: str) -> str:
    # Stops at the first direct pong (the default --until-direct).
    return f"sudo -n tailscale ping -c 5 --timeout 3s {shlex.quote(ip)}"


def staged_path(cluster_id: str, rank: int) -> str:
    """Where a node's WireGuard config waits, for the length of one
    install, under the login user's name (0600, O_EXCL)."""
    return (f"{STAGED_DIR}/manifold-wg-{cluster_short_id(cluster_id)}"
            f"-n{int(rank)}.conf")


def install_command(staged: str) -> str:
    return ("sudo -n install -d -m 700 -o root -g root /etc/wireguard && "
            f"sudo -n install -m 600 -o root -g root {shlex.quote(staged)} "
            f"{wg_config_path()}")


# -- running ------------------------------------------------------------------

@dataclass(frozen=True)
class Ran:
    """One command's result. exit_status None: it did not run (no
    connection, a timeout); stdout is then None too."""
    exit_status: int | None
    stdout: str | None
    stderr: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.exit_status == 0

    def output(self) -> str | None:
        """stdout when the command ran and succeeded, else None."""
        return self.stdout if self.ok else None

    def brief(self) -> str:
        if self.exit_status is None:
            return self.error or "the command did not run"
        first = (self.stderr or "").strip().splitlines()[:1]
        tail = f": {first[0][:200]}" if first else ""
        return f"exit {self.exit_status}{tail}"


async def run(conn, command: str, *,
              timeout: float = COMMAND_TIMEOUT_SECONDS) -> Ran:
    """Run one command; never raises except for a cancel."""
    if conn is None:
        return Ran(None, None, error="no managed connection to the node")
    try:
        code, out, err = await conn.run(command, timeout=timeout)
    except asyncio.CancelledError:
        raise
    except Exception as exc:   # noqa: BLE001 - the answer is "did not run"
        return Ran(None, None, error=f"{type(exc).__name__}: {exc}"[:300])
    return Ran(code, out if out is not None else "", err or "")


# -- the staged WireGuard config ----------------------------------------------

async def remove_staged(conn, path: str, pending: set[str]) -> None:
    """Remove a staged config from the node. A cancel does not skip it.

    The removal runs as its own task and is awaited through a shield: a
    cancel that lands while it runs is held back until the `rm` is done
    (bounded by the command timeout), then re-raised. `pending` keeps the
    path until a removal is confirmed, so one that could not run (the link
    was down) is retried when the node is reachable again.
    """
    async def _rm() -> None:
        res = await run(conn, f"rm -f {shlex.quote(path)}")
        if res.ok:
            pending.discard(path)

    removal = asyncio.ensure_future(_rm())
    cancelled = False
    while not removal.done():
        try:
            await asyncio.shield(removal)
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


async def remove_stale_staged(conn) -> Ran:
    """Any staged config a previous run left behind (a backend restart, a
    dropped link). Only the login user's own files can go in a sticky
    /tmp, which is all that was ever staged."""
    return await run(conn, STALE_STAGED_CLEANUP)


async def deliver_wg_config(conn, *, staged: str, config: WgQuickConfig,
                            pending: set[str]) -> str | None:
    """Stage, install root-only, and always remove the staged copy.

    Returns None on success or a reason. A reason never carries any part
    of the config: an exception is named by its type only.
    """
    pending.add(staged)
    try:
        try:
            await conn.sftp_write_private(staged, config.reveal().encode())
        except asyncio.CancelledError:
            raise
        except Exception as exc:   # noqa: BLE001 - never echo the payload
            return (f"the WireGuard config could not be staged on the node "
                    f"({type(exc).__name__})")
        installed = await run(conn, install_command(staged))
        if not installed.ok:
            return (f"the WireGuard config could not be installed into "
                    f"{wg_config_path()} ({installed.brief()})")
        return None
    finally:
        await remove_staged(conn, staged, pending)


async def fill_member_set(conn, member_ips: Iterable[str]) -> str | None:
    """Write and apply the firewall's member set; None or a reason."""
    res = await run(conn, fw.members_update_command(member_ips))
    if not res.ok:
        return (f"the host firewall's member set could not be filled "
                f"({res.brief()})")
    return None


async def configure_wireguard_node(conn, *, staged: str,
                                   config: WgQuickConfig,
                                   member_ips: Iterable[str],
                                   pending: set[str]) -> str | None:
    """Members into the firewall, the config onto the node, the interface
    up through its systemd unit (enabled, so it returns after a reboot).
    The member set goes first so the first handshake's traffic is
    already admitted. None or a reason."""
    why = await fill_member_set(conn, member_ips)
    if why:
        return why
    why = await deliver_wg_config(conn, staged=staged, config=config,
                                  pending=pending)
    if why:
        return why
    up = await run(conn, WG_UP)
    if not up.ok:
        return f"{WG_UNIT} could not be started ({up.brief()})"
    return None


# -- reading a node -----------------------------------------------------------

async def read_routes(conn) -> tuple[str | None, str | None]:
    routes, addrs = await asyncio.gather(run(conn, ROUTES_PROBE),
                                         run(conn, ADDRS_PROBE))
    return routes.output(), addrs.output()


async def read_tailnet_ip(conn) -> TailnetIpReport:
    res = await run(conn, TAILNET_IP_PROBE)
    report = parse_tailscale_ip4(res.output())
    if report.state != "known" and res.exit_status is None:
        return TailnetIpReport("unknown", None, res.brief())
    return report


@dataclass(frozen=True)
class NodeObservation:
    """Everything one node reported in one check, parsed."""
    probe: NodeProbe
    firewall: fw.FirewallCheck
    listeners: ListenerAudit


def _fabric_input(res: Ran) -> str | None:
    if not res.ok:
        return None
    text = res.stdout or ""
    if text.strip() == NO_RDMA_MARKER:
        return ""
    if NO_RDMA_MARKER in text:
        return None
    return text


def _wg_dump(res: Ran):
    """(now_epoch, dump text) from WG_DUMP_PROBE's output."""
    if not res.ok or res.stdout is None:
        return None, None
    first, _, rest = res.stdout.partition("\n")
    first = first.strip()
    now = int(first) if first.isdigit() else None
    return now, rest


async def probe_node(conn, *, mode: str, rank: int,
                     peer_ips: dict[int, str], own_mesh_ip: str | None,
                     mesh_port: int, member_ips: Iterable[str],
                     tailnet_ip: TailnetIpReport | None = None
                     ) -> NodeObservation:
    """One node's half of the mesh check, every probe at once."""
    interface = interface_for_mode(mode)
    targets = [ip for r, ip in sorted(peer_ips.items()) if r != rank]
    jobs = {
        "links": run(conn, LINKS_PROBE),
        "fabric": run(conn, FABRIC_PROBE),
        "firewall": run(conn, FIREWALL_PROBE),
        "units": run(conn, UNITS_PROBE),
        "listeners": run(conn, LISTENERS_PROBE),
    }
    if mode == "wireguard":
        jobs["wg"] = run(conn, WG_DUMP_PROBE)
    for ip in targets:
        jobs[f"ping:{ip}"] = run(conn, ping_command(ip))
        if mode == "tailscale":
            jobs[f"tsping:{ip}"] = run(conn, tailscale_ping_command(ip))
    names = list(jobs)
    done = dict(zip(names, await asyncio.gather(*jobs.values())))

    fabric: FabricReport = assess_fabric(
        rdma_sysfs=_fabric_input(done["fabric"]),
        ip_link_json=done["links"].output(),
        mesh_interface=interface)
    pings = {}
    for ip in targets:
        res = done[f"ping:{ip}"]
        pings[ip] = parse_ping(res.stdout if res.exit_status is not None
                               else None, target=ip,
                               exit_status=res.exit_status)
    wg_dump = None
    if mode == "wireguard":
        now, text = _wg_dump(done["wg"])
        wg_dump = parse_wg_show_dump(text, now_epoch=now)
    ts_pings = {}
    if mode == "tailscale":
        for ip in targets:
            ts_pings[ip] = parse_tailscale_ping(
                done[f"tsping:{ip}"].stdout, target=ip)
    probe = NodeProbe(rank=rank, pings=pings, fabric=fabric, wg_dump=wg_dump,
                      tailnet_ip=tailnet_ip, tailscale_pings=ts_pings)

    firewall_res = done["firewall"]
    firewall = fw.check_firewall(
        nft_output=firewall_res.stdout, nft_exit=firewall_res.exit_status,
        nft_error=firewall_res.stderr if firewall_res.exit_status is not None
        else (firewall_res.error or ""),
        unit_states=done["units"].output(), mesh_mode=mode,
        mesh_port=mesh_port, expected_members=member_ips)
    # Only THIS cluster's mesh interface is its mesh. A WireGuard cluster in
    # tailscale connection mode also runs tailscaled, whose peer API is
    # bound to tailscale0: reachable by the tailnet, not by the cluster's
    # members only, so it is not called "mesh" (review round four).
    listeners = audit_listeners(
        done["listeners"].output(),
        mesh_addresses=[own_mesh_ip] if own_mesh_ip else [],
        mesh_interfaces=(interface,))
    return NodeObservation(probe=probe, firewall=firewall,
                           listeners=listeners)


@dataclass(frozen=True)
class NodeRecheck:
    """One node's re-check: why it is not ready (empty: it held), and its
    host firewall as just read back, which replaces the last full check's
    reading in the mesh report when the re-check fails."""
    reasons: list[str]
    firewall: fw.FirewallCheck


async def recheck_node(conn, *, mode: str, rank: int,
                       peer_ips: dict[int, str], mesh_port: int,
                       member_ips: Iterable[str]) -> NodeRecheck:
    """Is a node that was proven ready still ready? Re-run before a cluster
    group is dispatched (Phase 118, stage 2b): a ready mesh is otherwise
    never looked at again, and a node that rebooted without its table, or a
    tunnel that went quiet, would only show up as a hung distributed run.

    Two things, the cheap and load-bearing ones: the host firewall read
    back and judged exactly as the mesh check judges it (this cluster's
    members, the unit enabled, nftables.service masked), and a ping to
    every other member's mesh address over the mesh. Returns the reasons
    it is not ready (empty means both held) with the firewall reading. A
    probe that did not run is a reason, never a pass."""
    targets = [ip for r, ip in sorted(peer_ips.items()) if r != rank]
    jobs = {"firewall": run(conn, FIREWALL_PROBE),
            "units": run(conn, UNITS_PROBE)}
    for ip in targets:
        jobs[f"ping:{ip}"] = run(conn, ping_command(ip))
    names = list(jobs)
    done = dict(zip(names, await asyncio.gather(*jobs.values())))
    reasons: list[str] = []
    firewall_res = done["firewall"]
    firewall = fw.check_firewall(
        nft_output=firewall_res.stdout, nft_exit=firewall_res.exit_status,
        nft_error=firewall_res.stderr if firewall_res.exit_status is not None
        else (firewall_res.error or ""),
        unit_states=done["units"].output(), mesh_mode=mode,
        mesh_port=mesh_port, expected_members=member_ips)
    if not firewall.ok:
        for why in firewall.reasons or ("it could not be read",):
            reasons.append(f"rank {rank}: host firewall: {why}")
    for ip in targets:
        res = done[f"ping:{ip}"]
        report = parse_ping(res.stdout if res.exit_status is not None
                            else None, target=ip,
                            exit_status=res.exit_status)
        if report.state != "reached":
            reasons.append(
                f"rank {rank}: no reply from {ip} over the mesh "
                f"({report.state}"
                + (f": {report.reason}" if report.reason else "")
                + (f"; {res.brief()}" if res.exit_status is None else "")
                + ")")
    return NodeRecheck(reasons=reasons, firewall=firewall)
