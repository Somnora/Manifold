"""Phase 118, stage 2a: the mesh comes up, behind the host firewall.

What is pinned here:

- the host firewall a multi-node cluster node boots with (rendered, first
  in the boot script, never `flush ruleset`, nftables.service masked), and
  that single instances and one-node clusters get the script they always
  got;
- the checker that reads a node's firewall back and judges it;
- WireGuard config delivery: 0600 O_EXCL staging, root-only install, the
  staged copy removed on success, on failure and on cancel, and no key
  ever in a log, an audit row, the database, a response or an exception;
- the bring-up and the check to 'ready', for wireguard and tailscale;
- the truthful failures: a WireGuard pair a cloud firewall blocks (names
  the UDP port and the addresses), a node whose firewall is missing, a
  mesh that times out (degraded, nothing terminated), a tailnet path that
  is only relayed, a node reporting a public address;
- a backend restart in the middle (new keys, every node rewritten);
- GET /clusters/{id}/mesh, its role, and the MCP tool;
- the stock MockSSHConnection (exit 0 to everything) never reads as ready.

Every node here is a FakeNode: a scriptable stand-in for a managed SSH
connection that answers the mesh stage's commands from a small model of
the machine (its firewall, its WireGuard interface, its tailnet address)
and of the network between the nodes (which UDP flows a cloud firewall
drops). Nothing touches a network, a cloud or a GPU.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shlex
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import app.mcp_server as mcp_server
from app import cluster_firewall as fw
from app import mesh_stage
from app.cloud_init import build_user_data
from app.cluster_mesh import (
    audit_listeners,
    derive_public_key,
    parse_wg_show_dump,
)
from app.config import ClusterSettings, Guardrails
from app.connections import ConnectionState
from app.db import Database, utcnow
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.orchestrator import LaunchRejected, Orchestrator
from tests.conftest import make_settings, mock_connect_fn

ROOMY = Guardrails(max_concurrent_instances=16, max_hourly_spend_usd=500.0)
A10 = dict(instance_type="gpu_1x_a10", region="us-east-1",
           filesystem="manifold-data")
NOW = 1_800_000_000


def multi(**kwargs) -> ClusterSettings:
    """Multi-node ships off (max_nodes 1); these tests turn it on, said
    explicitly, with an immediate retry so a test can re-check at will."""
    kwargs.setdefault("max_nodes", 8)
    kwargs.setdefault("mesh_retry_seconds", 1.0)
    return ClusterSettings(**kwargs)


def make_orch(tmp_path, *, clusters=None, **overrides):
    overrides.setdefault("guardrails", ROOMY)
    settings = make_settings(tmp_path, clusters=clusters or multi(),
                             **overrides)
    db = Database(settings.db_path)
    client = MockLambdaClient()
    orch = Orchestrator(settings, client, db, connect_fn=mock_connect_fn)
    return orch, db, client


# == the fake nodes ===========================================================


class Net:
    """The network between the fake nodes: who answers, which UDP flows a
    cloud firewall drops, and the nodes' shared clock."""

    def __init__(self):
        self.nodes: list[FakeNode] = []
        self.udp_blocked: set[frozenset] = set()   # {public_a, public_b}
        self.clock = NOW

    def block(self, a: "FakeNode", b: "FakeNode") -> None:
        self.udp_blocked.add(frozenset((a.public_ip, b.public_ip)))

    def by_mesh_ip(self, ip: str) -> "FakeNode | None":
        for node in self.nodes:
            if node.mesh_ip() == ip:
                return node
        return None


class Gate:
    """Holds a command until released (to cancel or restart mid-step)."""

    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()


def _wg_sections(text: str) -> tuple[dict, list[dict]]:
    """A wg-quick config as ({interface keys}, [{peer keys}, ...])."""
    iface, peers, current = {}, [], None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line == "[Interface]":
            current = iface
        elif line == "[Peer]":
            current = {}
            peers.append(current)
        else:
            key, _, value = line.partition("=")
            current[key.strip()] = value.strip()
    return iface, peers


class FakeNode:
    """A scriptable managed connection for one node.

    Unlike MockSSHConnection (which answers 'mock output of: <cmd>' with
    exit 0 to everything), every answer here comes from the node's state,
    and a command it does not know is exit 127: a test notices a command
    the stage sends that nobody modelled.
    """

    def __init__(self, net: Net, rank: int, public_ip: str, *,
                 mode: str = "wireguard", tailnet_ip: str | None = None,
                 mesh_port: int = 51820):
        self.net, self.rank, self.public_ip = net, rank, public_ip
        self.host = public_ip
        self.mode, self.port = mode, mesh_port
        self.state = ConnectionState.CONNECTED
        self.tailnet_ip = tailnet_ip
        self.firewall_loaded = True
        self.members: list[str] = []
        self.unit_state = "enabled"
        self.nftables_service = "masked"
        self.extra_accept_rules: list = []
        self.extra_routes: list[dict] = []
        self.wg_conf: str | None = None
        self.wg_up = False
        self.wg_installs = 0
        self.staged: dict[str, bytes] = {}
        self.sftp_modes: dict[str, int] = {}
        self.sftp_writes: list[str] = []
        self.sftp_error: Exception | None = None
        self.commands: list[str] = []
        self.gates: dict[str, Gate] = {}
        self.failing: dict[str, tuple[int, str, str]] = {}
        self.dead = False          # every command raises (timeout)
        self.drop_rm = False       # rm of a staged file fails to run
        self.relayed = False       # tailscale: path only via DERP
        self.closed = False
        net.nodes.append(self)

    # -- what the node is ----------------------------------------------------

    def iface(self) -> str:
        return "wg-manifold" if self.mode == "wireguard" else "tailscale0"

    def mesh_ip(self) -> str | None:
        if self.mode == "tailscale":
            return self.tailnet_ip
        if not (self.wg_up and self.wg_conf):
            return None
        iface, _ = _wg_sections(self.wg_conf)
        return iface.get("Address", "").split("/")[0] or None

    def mesh_cidr(self) -> str | None:
        if not (self.wg_up and self.wg_conf):
            return None
        iface, _ = _wg_sections(self.wg_conf)
        addr = iface.get("Address", "")
        ip, _, plen = addr.partition("/")
        return ".".join(ip.split(".")[:3]) + ".0/" + plen

    def public_key(self) -> str | None:
        if not self.wg_conf:
            return None
        iface, _ = _wg_sections(self.wg_conf)
        return derive_public_key(iface["PrivateKey"])

    def _peer_entry(self, other: "FakeNode") -> dict | None:
        if not self.wg_conf or other.public_key() is None:
            return None
        _, peers = _wg_sections(self.wg_conf)
        for peer in peers:
            if peer["PublicKey"] == other.public_key():
                return peer
        return None

    def handshake_with(self, other: "FakeNode") -> bool:
        """A WireGuard handshake completes only between two nodes that are
        up, name each other with the same preshared key and the other's
        real endpoint, and whose UDP flow no cloud firewall drops."""
        if not (self.wg_up and other.wg_up):
            return False
        if frozenset((self.public_ip, other.public_ip)) in \
                self.net.udp_blocked:
            return False
        mine, theirs = self._peer_entry(other), other._peer_entry(self)
        if mine is None or theirs is None:
            return False
        return (mine["PresharedKey"] == theirs["PresharedKey"]
                and mine["Endpoint"] == f"{other.public_ip}:{other.port}"
                and theirs["Endpoint"] == f"{self.public_ip}:{self.port}")

    def admits(self, source: "FakeNode") -> bool:
        """The target's host firewall: on the mesh interface, members
        only. With no table loaded nothing filters at all."""
        if not self.firewall_loaded:
            return True
        return source.mesh_ip() in self.members

    def reaches(self, target: "FakeNode") -> bool:
        if self.mode == "wireguard":
            return (self.handshake_with(target) and target.admits(self)
                    and self.admits(target))
        return (self.tailnet_ip is not None and target.tailnet_ip is not None
                and target.admits(self) and self.admits(target))

    # -- the managed-connection surface ---------------------------------------

    async def close(self):
        self.closed = True

    async def sftp_write_private(self, path: str, data: bytes) -> None:
        self.sftp_writes.append(path)
        if self.sftp_error is not None:
            raise self.sftp_error
        self.staged.pop(path, None)
        if path in self.staged:
            raise FileExistsError(path)
        self.staged[path] = data
        self.sftp_modes[path] = 0o600

    async def run(self, command: str, *, timeout=None):
        self.commands.append(command)
        for prefix, gate in self.gates.items():
            if command.startswith(prefix):
                gate.entered.set()
                await gate.release.wait()
        if self.dead:
            raise ConnectionError(f"command timed out after 30s on "
                                  f"{self.host}")
        for prefix, answer in self.failing.items():
            if command.startswith(prefix):
                return answer
        return self._answer(command)

    def _answer(self, command: str):
        if command == mesh_stage.ROUTES_PROBE:
            routes = [{"dst": "default", "gateway": "192.0.2.1",
                       "dev": "eth0"},
                      {"dst": "192.0.2.0/24", "dev": "eth0"},
                      *self.extra_routes]
            if self.mesh_cidr():
                routes.append({"dst": self.mesh_cidr(),
                               "dev": "wg-manifold"})
            return 0, json.dumps(routes), ""
        if command == mesh_stage.ADDRS_PROBE:
            links = [{"ifname": "lo", "addr_info": [
                         {"family": "inet", "local": "127.0.0.1",
                          "prefixlen": 8}]},
                     {"ifname": "eth0", "addr_info": [
                         {"family": "inet", "local": self.public_ip,
                          "prefixlen": 24}]}]
            return 0, json.dumps(links), ""
        if command == mesh_stage.LINKS_PROBE:
            links = [{"ifname": "lo", "link_type": "loopback",
                      "operstate": "UNKNOWN",
                      "flags": ["LOOPBACK", "UP", "LOWER_UP"]},
                     {"ifname": "eth0", "link_type": "ether",
                      "operstate": "UP",
                      "flags": ["BROADCAST", "MULTICAST", "UP",
                                "LOWER_UP"]}]
            if (self.mode == "wireguard" and self.wg_up) or \
                    (self.mode == "tailscale" and self.tailnet_ip):
                links.append({"ifname": self.iface(), "link_type": "none",
                              "operstate": "UNKNOWN",
                              "flags": ["POINTOPOINT", "NOARP", "UP",
                                        "LOWER_UP"]})
            return 0, json.dumps(links), ""
        if command == mesh_stage.FABRIC_PROBE:
            return 0, mesh_stage.NO_RDMA_MARKER + "\n", ""
        if command == mesh_stage.FIREWALL_PROBE:
            if not self.firewall_loaded:
                return (1, "", "Error: No such file or directory\nlist "
                               "table inet manifold_cluster\n")
            return 0, nft_json(self.iface(), self.port, self.members,
                               extra=self.extra_accept_rules), ""
        if command == mesh_stage.UNITS_PROBE:
            return (0, f"unit={self.unit_state}\n"
                       f"nftables={self.nftables_service}\n", "")
        if command == mesh_stage.LISTENERS_PROBE:
            return 0, ss_output(self), ""
        if command == mesh_stage.STALE_STAGED_CLEANUP:
            for path in [p for p in self.staged
                         if p.startswith("/tmp/manifold-wg-")]:
                del self.staged[path]
            return 0, "", ""
        if command.startswith("rm -f /tmp/manifold-wg-"):
            if self.drop_rm:
                raise ConnectionError("connection dropped")
            for path in shlex.split(command)[2:]:
                self.staged.pop(path, None)
            return 0, "", ""
        if command.startswith("printf '%s' ") and fw.MEMBERS_FILE in command:
            if not self.firewall_loaded:
                return 1, "", "Error: No such file or directory"
            found = re.search(r"mesh_members \{ ([^}]*) \}", command)
            self.members = ([ip.strip() for ip in found.group(1).split(",")]
                            if found else [])
            return 0, "", ""
        if command.startswith("sudo -n install -d -m 700"):
            staged = shlex.split(command)[-2]
            if staged not in self.staged:
                return 1, "", f"install: cannot stat '{staged}'"
            self.wg_conf = self.staged[staged].decode()
            self.wg_installs += 1
            return 0, "", ""
        if command == mesh_stage.WG_UP:
            if not self.wg_conf:
                return 1, "", "wg-quick: config not found"
            self.wg_up = True
            return 0, "", ""
        if command == mesh_stage.WG_DUMP_PROBE:
            return 0, f"{self.net.clock}\n" + self._redacted_dump(), ""
        if command.startswith("ping -c 3 -W 2 -i 0.2 -n "):
            ip = command.rsplit(" ", 1)[-1]
            target = self.net.by_mesh_ip(ip)
            if target is not None and self.reaches(target):
                return 0, ping_text(ip, 3), ""
            return 1, ping_text(ip, 0), ""
        if command == mesh_stage.TAILNET_IP_PROBE:
            if self.tailnet_ip is None:
                return 1, "", "tailscale is not running"
            return 0, f"{self.tailnet_ip}\n", ""
        if command.startswith("sudo -n tailscale ping "):
            ip = command.rsplit(" ", 1)[-1]
            target = self.net.by_mesh_ip(ip)
            if target is None:
                return 1, "", "no matching peer"
            blocked = frozenset((self.public_ip, target.public_ip)) in \
                self.net.udp_blocked
            via = "DERP(nyc)" if (blocked or self.relayed) \
                else f"{target.public_ip}:41641"
            return 0, (f"pong from manifold-c-x-n{target.rank} ({ip}) via "
                       f"{via} in 3ms\n"), ""
        return 127, "", f"fake node: unexpected command: {command[:80]}"

    def _redacted_dump(self) -> str:
        """`wg show wg-manifold dump` as the node prints it AFTER the probe's
        on-node redaction: no private key, the preshared key replaced by
        the placeholder."""
        if not (self.wg_up and self.wg_conf):
            return ""
        iface, peers = _wg_sections(self.wg_conf)
        lines = ["\t".join(["(none)", self.public_key(),
                            iface.get("ListenPort", "0"), "off"])]
        for peer in peers:
            other = next((n for n in self.net.nodes
                          if n.public_key() == peer["PublicKey"]), None)
            stamp = NOW - 5 if other is not None and \
                self.handshake_with(other) else 0
            lines.append("\t".join([
                peer["PublicKey"],
                mesh_stage.PSK_PLACEHOLDER if peer.get("PresharedKey")
                else "(none)",
                peer["Endpoint"], peer["AllowedIPs"], str(stamp), "0", "0",
                peer.get("PersistentKeepalive", "off")]))
        return "\n".join(lines) + "\n"


def ping_text(ip: str, received: int) -> str:
    lines = [f"PING {ip} ({ip}) 56(84) bytes of data."]
    lines += [f"64 bytes from {ip}: icmp_seq={i + 1} ttl=64 time=0.5 ms"
              for i in range(received)]
    loss = 0 if received else 100
    lines += ["", f"--- {ip} ping statistics ---",
              f"3 packets transmitted, {received} received, {loss}% packet "
              f"loss, time 402ms"]
    return "\n".join(lines) + "\n"


def ss_output(node: FakeNode) -> str:
    lines = [
        'tcp   LISTEN 0      4096         0.0.0.0:22        0.0.0.0:*    '
        'users:(("sshd",pid=812,fd=3))',
        'tcp   LISTEN 0      2048       127.0.0.1:9411      0.0.0.0:*    '
        'users:(("python3",pid=1500,fd=6))',
        'udp   UNCONN 0      0          127.0.0.53%lo:53      0.0.0.0:*    '
        'users:(("systemd-resolve",pid=600,fd=13))',
    ]
    if node.mode == "wireguard" and node.wg_up:
        lines.append(f"udp   UNCONN 0      0            0.0.0.0:{node.port}"
                     f"     0.0.0.0:*")
    if node.mode == "tailscale":
        lines.append('udp   UNCONN 0      0            0.0.0.0:41641     '
                     '0.0.0.0:*    users:(("tailscaled",pid=900,fd=12))')
        if node.tailnet_ip:
            # tailscaled's peer API: one listener per tailnet address,
            # bound to tailscale0 (SO_BINDTODEVICE). ss prints the device
            # AFTER an IPv6 address's brackets (round three).
            lines.append(f'tcp   LISTEN 0      4096   {node.tailnet_ip}'
                         f'%tailscale0:41899      0.0.0.0:*    '
                         f'users:(("tailscaled",pid=900,fd=22))')
            lines.append('tcp   LISTEN 0      4096   '
                         '[fd7a:115c:a1e0::5f01:6667]%tailscale0:41899      '
                         '[::]:*    users:(("tailscaled",pid=900,fd=23))')
    return "\n".join(lines) + "\n"


def _match(left, right, op="=="):
    return {"match": {"op": op, "left": left, "right": right}}


def _payload(proto, fld):
    return {"payload": {"protocol": proto, "field": fld}}


def nft_json(iface: str, port: int, members: list[str], *,
             extra: list | None = None, policy: str = "drop",
             variant: str = "plain", forward: list | None = None,
             forward_policy: str = "drop") -> str:
    """What `nft -j list table inet manifold_cluster` prints for the table
    Manifold writes (libnftables JSON). `variant` exercises printing
    differences the checker must tolerate. `forward`: more rules for that
    chain; [] and no policy leave the chain out."""
    acc = {"accept": None}
    est = ["established", "related"]
    rules = [
        [_match({"meta": {"key": "iif"}}, "lo"), acc],
        [_match({"ct": {"key": "state"}},
                {"set": est} if variant == "sets" else est, op="in"), acc],
        [_match({"ct": {"key": "state"}}, "invalid", op="in"),
         {"drop": None}],
        [_match(_payload("icmp", "type"), {"set": list(fw.ICMP_TYPES)}),
         acc],
        [_match(_payload("icmpv6", "type"), {"set": list(fw.ICMPV6_TYPES)}),
         acc],
        [_match(_payload("udp", "sport"), 67),
         _match(_payload("udp", "dport"), 68), acc],
        [_match(_payload("udp", "sport"), 547),
         _match(_payload("udp", "dport"), 546), acc],
        [_match(_payload("tcp", "dport"), 22), acc],
        [_match(_payload("udp", "dport"), port), acc],
        [_match({"meta": {"key": "iifname"}}, iface),
         _match(_payload("ip", "saddr"), "@mesh_members"), acc],
    ]
    if variant == "verbose":
        # Counters, and a protocol dependency printed out loud.
        rules = [[{"counter": {"packets": 0, "bytes": 0}}] + r
                 for r in rules]
        rules[8].insert(1, _match({"meta": {"key": "l4proto"}}, "udp"))
    rules += extra or []
    out = [{"metainfo": {"version": "1.0.9", "json_schema_version": 1}},
           {"table": {"family": "inet", "name": "manifold_cluster",
                      "handle": 7}},
           {"set": {"family": "inet", "name": "mesh_members",
                    "table": "manifold_cluster", "type": "ipv4_addr",
                    "handle": 1, **({"elem": list(members)}
                                    if members else {})}},
           {"chain": {"family": "inet", "table": "manifold_cluster",
                      "name": "input", "handle": 2, "type": "filter",
                      "hook": "input", "prio": 0, "policy": policy}}]
    for i, expr in enumerate(rules):
        out.append({"rule": {"family": "inet", "table": "manifold_cluster",
                             "chain": "input", "handle": 10 + i,
                             "expr": expr}})
    if forward_policy:
        out.append({"chain": {"family": "inet", "table": "manifold_cluster",
                              "name": "forward", "handle": 40, "type": "filter",
                              "hook": "forward", "prio": 0,
                              "policy": forward_policy}})
        for i, expr in enumerate([rules[1], rules[2], [
                _match({"meta": {"key": "iifkind"}}, "bridge"), acc],
                rules[9], *(forward or [])]):
            out.append({"rule": {"family": "inet", "table": "manifold_cluster",
                                 "chain": "forward", "handle": 41 + i,
                                 "expr": expr}})
    return json.dumps({"nftables": out})


# == helpers to stand a cluster up ============================================


async def stop_launch_tasks(orch) -> None:
    tasks = list(orch._launch_tasks.values())
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def cluster_with_nodes(orch, net, *, node_count=2, mode="wireguard",
                             tailnet_ips=None, **launch) -> tuple[dict, list]:
    """A cluster whose nodes are active, connected FakeNodes."""
    cluster = await orch.launch_cluster(**A10, node_count=node_count,
                                        mesh_mode=mode, **launch)
    await stop_launch_tasks(orch)
    cluster = orch.db.get_cluster(cluster["id"])
    nodes = []
    for node in cluster["nodes"]:
        rank = node["node_index"]
        iid = f"i-{cluster['id']}-{rank}"
        public = f"192.0.2.{20 + rank}"
        orch.db.update_launch(node["instance_id"], status="active",
                              lambda_instance_id=iid, launched_at=utcnow(),
                              connected_at=utcnow(), active_at=utcnow())
        orch.db.update_cluster_node(cluster["id"], node["instance_id"],
                                    ip=public)
        fake = FakeNode(net, rank, public, mode=mode,
                        mesh_port=cluster["mesh_port"],
                        tailnet_ip=(tailnet_ips or {}).get(rank))
        orch.connections[iid] = fake
        nodes.append(fake)
    return orch.db.get_cluster(cluster["id"]), nodes


async def mesh_pass(orch, cluster_id: str) -> dict:
    """One reconcile sweep and the mesh check it starts, run to the end.
    The retry wait is cleared first so the check runs now."""
    runtime = orch._mesh_runtime.get(cluster_id)
    if runtime is not None:
        runtime.next_attempt = 0.0
    await orch.sweep_cluster(cluster_id)
    task = orch.mesh_task(cluster_id)
    if task is not None:
        await task
    return orch.db.get_cluster(cluster_id)


def all_secrets(orch, cluster_id) -> list[str]:
    keys = orch._mesh_runtime[cluster_id].keys
    out = [keys.private_key(r).reveal() for r in keys.ranks]
    out += [keys.preshared_key(a, b).reveal()
            for i, a in enumerate(keys.ranks) for b in keys.ranks[i + 1:]]
    return out


def secrets_in_conf(text: str) -> list[str]:
    iface, peers = _wg_sections(text)
    return [iface["PrivateKey"]] + [p["PresharedKey"] for p in peers]


# == 1. the host firewall, rendered ===========================================


def test_the_ruleset_is_a_table_of_its_own_and_never_flushes():
    text = fw.render_ruleset(mesh_interface="wg-manifold", mesh_port=51820)
    assert "flush ruleset" not in text
    # The add-then-delete idiom, then the definition: replaces only this
    # table, on jammy's nft too.
    assert text.index("table inet manifold_cluster\n") < \
        text.index("delete table inet manifold_cluster") < \
        text.index("table inet manifold_cluster {")
    assert "type filter hook input priority 0; policy drop;" in text
    for rule in ('iif "lo" accept',
                 "ct state established,related accept",
                 "tcp dport 22 accept",
                 "udp dport 51820 accept",
                 'iifname "wg-manifold" ip saddr @mesh_members accept'):
        assert rule in text, rule
    assert "set mesh_members {\n\t\ttype ipv4_addr\n\t}" in text
    # No echo from the public network, and no accept-all of any kind.
    assert "echo-request" not in text
    forward = text[text.index("chain forward {"):]
    assert "type filter hook forward priority 0; policy drop;" in forward
    assert "dport" not in forward and 'meta iifkind "bridge" accept' in forward
    ts = fw.render_ruleset(mesh_interface="tailscale0", mesh_port=41641)
    assert 'iifname "tailscale0" ip saddr @mesh_members accept' in ts
    assert "udp dport 41641 accept" in ts and "51820" not in ts


def test_the_unit_survives_reboot_and_never_flushes():
    unit = fw.render_unit()
    assert "WantedBy=sysinit.target" in unit
    assert "Before=network-pre.target" in unit
    assert "After=nftables.service" in unit
    assert "ExecStop" not in unit and "flush" not in unit
    assert f"{fw.NFT} -f {fw.MEMBERS_FILE}" in unit


def test_the_boot_block_comes_first_and_masks_nftables_service():
    script = build_user_data(cluster_mesh_mode="wireguard",
                             cluster_mesh_port=51820,
                             tailscale_authkey="tskey-auth-test",
                             hostname="manifold-c-abc-n0")
    fw_at = script.index("Cluster host firewall")
    for later in ("NVIDIA driver", "get.docker.com",
                  "claude.ai/install.sh", "tailscale.com/install.sh",
                  "init-done"):
        assert fw_at < script.index(later), later
    assert "systemctl mask nftables.service" in script
    assert "enable nftables" not in script
    assert "systemctl stop nftables" not in script
    assert "flush ruleset" not in script
    assert f"systemctl enable {fw.FIREWALL_UNIT}" in script
    assert "wireguard-tools" in script
    # No key of any kind is in a WireGuard node's boot script.
    assert "PrivateKey" not in script and "PresharedKey" not in script
    ts = build_user_data(cluster_mesh_mode="tailscale",
                         tailscale_authkey="tskey-auth-test",
                         hostname="manifold-c-abc-n1")
    assert "udp dport 41641 accept" in ts and "wireguard-tools" not in ts


def test_single_instances_and_one_node_clusters_get_the_same_script():
    """The block is the only difference a cluster node's script has, so a
    script without it is byte for byte the one every launch always got."""
    plain = build_user_data()
    node = build_user_data(cluster_mesh_mode="wireguard",
                           cluster_mesh_port=51820)
    block = fw.boot_block(mesh_mode="wireguard", mesh_port=51820)
    stripped = node.replace(block, "").replace(
        "Cluster node: public network gets sshd and mesh UDP 51820 only.",
        "sshd stays the only public listener.")
    assert stripped == plain
    assert "manifold_cluster" not in plain and "nft" not in plain
    assert build_user_data(cluster_mesh_mode=None) == plain


async def test_a_one_node_cluster_boots_the_single_instance_script(tmp_path):
    orch, db, client = make_orch(tmp_path)
    await orch.request_launch(**A10)
    await orch.launch_cluster(**A10, node_count=1)
    for _ in range(200):
        if len(client.launch_calls) >= 2:
            break
        await asyncio.sleep(0.01)
    await stop_launch_tasks(orch)
    single, node = (c["user_data"] for c in client.launch_calls[:2])
    assert node == single
    assert "manifold_cluster" not in node
    await orch.shutdown()


async def test_a_tailscale_mesh_node_joins_the_tailnet_in_any_connection_mode(
        tmp_path):
    """The mesh is its own axis: a direct-ssh cluster with a tailscale mesh
    gets the Tailscale block (named after the node), and the auth key is
    never traced into the init log."""
    orch, db, client = make_orch(tmp_path,
                                 tailscale_authkey="tskey-auth-test-key")
    cluster = await orch.launch_cluster(**A10, node_count=2,
                                        mesh_mode="tailscale",
                                        connection_mode="direct-ssh")
    for _ in range(200):
        if len(client.launch_calls) >= 2:
            break
        await asyncio.sleep(0.01)
    await stop_launch_tasks(orch)
    assert cluster["mesh_port"] == 41641
    for call in client.launch_calls:
        script = call["user_data"]
        assert f"--hostname='{call['name']}'" in script
        assert call["name"].startswith("manifold-c-")
        lines = script.splitlines()
        up = next(i for i, l in enumerate(lines)
                  if l.startswith("tailscale up"))
        assert lines[up - 1] == "set +x" and lines[up + 1] == "set -x"
        assert "udp dport 41641 accept" in script
    # A direct-ssh single instance still carries no tailscale at all.
    await orch.request_launch(**A10)
    for _ in range(200):
        if len(client.launch_calls) >= 3:
            break
        await asyncio.sleep(0.01)
    await stop_launch_tasks(orch)
    assert "tailscale" not in client.launch_calls[2]["user_data"].lower()
    await orch.shutdown()


def test_the_auth_key_is_never_traced_and_a_bad_one_is_refused():
    script = build_user_data(tailscale_authkey="tskey-auth-abc",
                             hostname="h")
    assert "tailscaled talks outbound only" not in script
    assert "binds UDP 41641" in script
    with pytest.raises(ValueError) as exc:
        build_user_data(tailscale_authkey="tskey'; rm -rf /; '")
    assert "rm -rf" not in str(exc.value)


# == 2. the firewall, read back ===============================================


MEMBERS = ["10.77.0.1", "10.77.0.2"]
UNITS = "unit=enabled\nnftables=masked\n"


def check(text, *, members=MEMBERS, units=UNITS, mode="wireguard",
          port=51820, exit_status=0, error=""):
    return fw.check_firewall(nft_output=text, nft_exit=exit_status,
                             nft_error=error, unit_states=units,
                             mesh_mode=mode, mesh_port=port,
                             expected_members=members)


@pytest.mark.parametrize("variant", ["plain", "sets", "verbose"])
def test_the_firewall_check_passes_what_manifold_wrote(variant):
    result = check(nft_json("wg-manifold", 51820, MEMBERS, variant=variant))
    assert result.ok, result.reasons
    assert result.members == tuple(MEMBERS)
    assert set(result.admitted_from_public) >= {"ssh", "mesh_port"}


@pytest.mark.parametrize("extra,why", [
    ([[_match(_payload("tcp", "dport"), 8265), {"accept": None}]],
     "never admits"),
    ([[{"accept": None}]], "never admits"),
    ([[_match({"meta": {"key": "iifname"}}, "eth0"), {"accept": None}]],
     "never admits"),
    ([[{"jump": {"target": "elsewhere"}}]], "did not write"),
    ([[_match(_payload("tcp", "dport"), {"range": [1, 65535]}),
       {"accept": None}]], "did not write"),
])
def test_an_unexpected_rule_fails_the_check(extra, why):
    result = check(nft_json("wg-manifold", 51820, MEMBERS, extra=extra))
    assert result.state == "failed"
    assert any(why in r for r in result.reasons), result.reasons


@pytest.mark.parametrize("wrong,why", [
    # A node whose table is from before Phase 189.
    ({"forward_policy": ""}, "a port that Docker publishes on every address"),
    ({"forward_policy": "accept"}, "the forward chain's policy is accept"),
    # Fine in the other chain: here it would open port 22 of a container.
    ({"forward": [[_match(_payload("tcp", "dport"), 22), {"accept": None}]]},
     "never admits"),
    ({"extra": [[_match({"meta": {"key": "iifkind"}}, "bridge"),
                 {"accept": None}]]}, "never admits"),
    ({"forward": [[{"jump": {"target": "x"}}]]}, "in the forward chain"),
])
def test_what_is_passed_on_to_containers_is_checked_too(wrong, why):
    result = check(nft_json("wg-manifold", 51820, MEMBERS, **wrong))
    assert result.state == "failed"
    assert any(why in r for r in result.reasons), result.reasons


def test_what_a_real_ubuntu_answers_is_understood():
    """`nft -j list table` of a node on Ubuntu 22.04 (nft 1.0.2) that booted
    with Manifold's own script, joined a mesh and ran Docker containers."""
    said = (Path(__file__).parent / "nft_ubuntu_22_04.json").read_text()
    result = check(said, members=["10.77.0.1", "10.77.0.2"])
    assert result.ok, result.reasons


def test_the_firewall_check_fails_closed_on_everything_else():
    good = nft_json("wg-manifold", 51820, MEMBERS)
    assert check(nft_json("wg-manifold", 51820, MEMBERS,
                          policy="accept")).state == "failed"
    wrong_iface = check(nft_json("tailscale0", 51820, MEMBERS))
    assert any("member rule on wg-manifold" in r for r in wrong_iface.reasons)
    missing = check(nft_json("wg-manifold", 51820, ["10.77.0.1"]))
    assert any("missing 10.77.0.2" in r for r in missing.reasons)
    strangers = check(nft_json("wg-manifold", 51820,
                               MEMBERS + ["10.77.0.9"]))
    assert any("not members: 10.77.0.9" in r for r in strangers.reasons)
    enabled = check(good, units="unit=enabled\nnftables=enabled\n")
    assert any("nftables.service is enabled" in r for r in enabled.reasons)
    no_boot = check(good, units="unit=disabled\nnftables=masked\n")
    assert any("not come back after a reboot" in r for r in no_boot.reasons)
    # A right table whose unit states could not be read: cannot tell
    # whether it survives a reboot, so "unknown" (not ok either way). The
    # same unreadable units beside a wrong table: "failed".
    unread_units = check(good, units=None)
    assert unread_units.state == "unknown" and not unread_units.ok
    assert any("could not be read" in r for r in unread_units.reasons)
    assert check(nft_json("wg-manifold", 51820, MEMBERS, policy="accept"),
                 units=None).state == "failed"
    gone = check("", exit_status=1,
                 error="Error: No such file or directory\n")
    assert gone.state == "failed" and "not loaded" in gone.reasons[0]
    assert check(None, exit_status=None).state == "unknown"
    assert check("mock output of: sudo -n nft").state == "unknown"
    assert check(good, mode="tailscale", port=41641).state == "failed"


def test_member_sets_refuse_public_addresses():
    for bad in ("8.8.8.8", "100.200.1.1", "::1", "not-an-ip"):
        with pytest.raises(ValueError):
            fw.render_members_file([bad])
    text = fw.render_members_file(["10.77.0.2", "10.77.0.1", "100.64.0.7"])
    assert "flush set inet manifold_cluster mesh_members" in text
    assert "{ 10.77.0.1, 10.77.0.2, 100.64.0.7 }" in text


def test_listener_summary_says_what_the_public_network_reaches():
    node = FakeNode(Net(), 0, "192.0.2.20")
    node.wg_up = True
    audit = audit_listeners(ss_output(node), mesh_addresses=["10.77.0.1"])
    summary = fw.listener_summary(audit, mesh_port=51820)
    assert summary["state"] == "ok"
    reachable = {(e["protocol"], e["port"])
                 for e in summary["reachable_from_public"]}
    assert reachable == {("tcp", 22), ("udp", 51820)}
    assert fw.listener_summary(audit_listeners("garbage here"),
                               mesh_port=51820)["state"] == "unknown"


# == 3. bring-up and check: the happy paths ===================================


async def test_wireguard_happy_path_to_ready(tmp_path):
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, nodes = await cluster_with_nodes(orch, net, node_count=3)
    cid = cluster["id"]
    assert cluster["mesh_state"] == "pending"
    assert cluster["mesh_port"] == 51820

    fresh = await mesh_pass(orch, cid)
    assert fresh["mesh_state"] == "ready", fresh["mesh_error"]
    assert fresh["status"] == "active"
    assert fresh["mesh_cidr"] == "10.77.0.0/24"
    assert fresh["mesh_started_at"] and fresh["mesh_checked_at"]
    for node in fresh["nodes"]:
        rank = node["node_index"]
        assert node["mesh_ip"] == f"10.77.0.{rank + 1}"
        assert node["mesh_state"] == "ready" and node["mesh_error"] is None
        assert node["nccl_interface"] == "wg-manifold"
    for fake in nodes:
        # 0600 at creation, installed root-only, staged copy gone.
        assert fake.sftp_modes and set(fake.sftp_modes.values()) == {0o600}
        assert fake.staged == {}
        assert fake.wg_installs == 1 and fake.wg_up
        assert sorted(fake.members) == ["10.77.0.1", "10.77.0.2",
                                        "10.77.0.3"]
        _, peers = _wg_sections(fake.wg_conf)
        assert len(peers) == 2         # every other member, nobody else
    status = orch.cluster_mesh_status(cid)
    assert status["mesh_state"] == "ready"
    assert status["firewall_ok"] is True and status["listeners_read"] is True
    assert len(status["pairs"]) == 6
    assert {p["state"] for p in status["pairs"]} == {"reachable"}
    assert [n["nccl_socket_ifname"] for n in status["nodes"]] == \
        ["=wg-manifold"] * 3
    assert [n["gloo_socket_ifname"] for n in status["nodes"]] == \
        ["wg-manifold"] * 3
    # Proven: the keys are dropped from memory.
    assert cid not in orch._mesh_runtime
    # And a ready mesh is not touched again.
    before = sum(len(f.commands) for f in nodes)
    await mesh_pass(orch, cid)
    assert sum(len(f.commands) for f in nodes) == before
    assert client.instances == {}       # nothing created, nothing destroyed


async def test_tailscale_happy_path_to_ready(tmp_path):
    orch, db, client = make_orch(tmp_path, tailscale_authkey="tskey-auth-x")
    net = Net()
    cluster, nodes = await cluster_with_nodes(
        orch, net, mode="tailscale",
        tailnet_ips={0: "100.64.0.11", 1: "100.101.7.12"})
    cid = cluster["id"]
    assert cluster["mesh_port"] == 41641
    fresh = await mesh_pass(orch, cid)
    assert fresh["mesh_state"] == "ready", fresh["mesh_error"]
    assert fresh["status"] == "active"
    assert fresh["mesh_cidr"] is None          # a tailnet, not a block
    assert [n["mesh_ip"] for n in fresh["nodes"]] == ["100.64.0.11",
                                                      "100.101.7.12"]
    assert [n["nccl_interface"] for n in fresh["nodes"]] == ["tailscale0"] * 2
    for fake in nodes:
        assert sorted(fake.members) == ["100.101.7.12", "100.64.0.11"]
        assert fake.sftp_writes == []          # no keys, no configs
    status = orch.cluster_mesh_status(cid)
    assert {p["path"] for p in status["pairs"]} == {"direct"}
    # tailscaled's peer API is read (round three: the IPv6 one used to
    # leave the audit "unknown" and the mesh never ready) and, bound to
    # tailscale0, is mesh-only: not listed as exposed.
    assert status["listeners_read"] is True
    for node in status["nodes"]:
        exposed = {(e["protocol"], e["port"])
                   for e in node["listeners"]["exposed"]}
        assert ("tcp", 41899) not in exposed
        assert node["listeners"]["counts"]["mesh"] == 2


async def test_a_scoped_ipv6_listener_does_not_hold_the_mesh_back(
        tmp_path, monkeypatch):
    """Review finding (Phase 118, round three). systemd-networkd's DHCPv6
    client listens on the public NIC's link-local address, which ss
    prints as '[fe80::...]%ens4:546'. That line could not be read, so the
    audit was "unknown" and a WireGuard mesh with every pair reachable and
    every firewall right stayed 'configuring', then 'degraded'."""
    plain = ss_output

    def with_dhcpv6(node):
        return plain(node) + (
            'udp   UNCONN 0      0    [fe80::4001:aff:fe80:7]%ens4:546'
            '          [::]:*    users:(("systemd-network",pid=598,fd=19))\n')

    monkeypatch.setattr(sys.modules[__name__], "ss_output", with_dhcpv6)
    orch, db, client = make_orch(tmp_path)
    cluster, nodes = await cluster_with_nodes(orch, Net())
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] == "ready", fresh["mesh_error"]
    status = orch.cluster_mesh_status(cluster["id"])
    assert status["listeners_read"] is True
    for node in status["nodes"]:
        # A link-local address on the public NIC: said as it is.
        exposed = {(e["protocol"], e["address"], e["device"])
                   for e in node["listeners"]["exposed"]}
        assert ("udp", "fe80::4001:aff:fe80:7", "ens4") in exposed


# == 4. truthful failures =====================================================


async def test_a_blocked_wireguard_pair_names_the_port_and_addresses(
        tmp_path):
    orch, db, client = make_orch(tmp_path,
                                 clusters=multi(mesh_timeout_seconds=0))
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    cid = cluster["id"]
    net.block(n0, n1)       # the cloud firewall drops UDP between them
    fresh = await mesh_pass(orch, cid)
    assert fresh["mesh_state"] == "degraded"
    assert fresh["status"] == "degraded"
    error = fresh["mesh_error"]
    assert "UDP 51820" in error
    assert "192.0.2.20" in error and "192.0.2.21" in error
    assert "never edits cloud firewalls" in error
    assert "Lambda's firewall admits only TCP 22 and ICMP" in error
    status = orch.cluster_mesh_status(cid)
    assert status["cloud_firewall"]["udp_port"] == 51820
    assert status["cloud_firewall"]["node_public_ips"] == {
        "0": "192.0.2.20", "1": "192.0.2.21"}
    for pair in status["pairs"]:
        assert pair["state"] == "unreachable"
        assert "allow inbound UDP 51820" in pair["fix"]
    # Truthful per node, and nothing was terminated.
    assert {n["mesh_state"] for n in fresh["nodes"]} == {"degraded"}
    assert all(db.get_launch(n["instance_id"])["status"] == "active"
               for n in fresh["nodes"])
    assert client.instances == {}
    # The owner opens the port; the next check finds it, with the same
    # keys (still in memory) and nothing rewritten.
    net.udp_blocked.clear()
    installs = n0.wg_installs
    fresh = await mesh_pass(orch, cid)
    assert fresh["mesh_state"] == "ready"
    assert fresh["status"] == "active"
    assert n0.wg_installs == installs


async def test_a_recent_handshake_is_not_blamed_on_the_cloud_firewall(
        tmp_path):
    """Review finding (Phase 118): a WireGuard pair whose ping gets no
    reply although the handshake is recent. The handshake proves UDP
    already crosses the cloud firewall, so the owner is not sent to edit
    it; the real cause (here the host member set lost rank 0) is what the
    error says."""
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    cid = cluster["id"]
    net.block(n0, n1)
    await mesh_pass(orch, cid)                  # configured, not proven
    net.udp_blocked.clear()                     # the cloud firewall is open
    n1.members = ["10.77.0.2"]                  # the host set lost rank 0
    assert n0.handshake_with(n1) and n1.handshake_with(n0)
    fresh = await mesh_pass(orch, cid)
    assert fresh["mesh_state"] != "ready"
    status = orch.cluster_mesh_status(cid)
    assert status["cloud_firewall"] is None
    assert not any("fix" in p for p in status["pairs"])
    assert "handshakes did not complete" not in fresh["mesh_error"]
    assert "never edits cloud firewalls" not in fresh["mesh_error"]
    assert "mesh_members set is not this cluster's members" in \
        fresh["mesh_error"]


async def test_a_node_whose_firewall_is_missing_is_never_ready(tmp_path):
    """The table missing from the start: its member set cannot be filled,
    and nothing is delivered to a node with no firewall."""
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    n1.firewall_loaded = False
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] == "configuring"
    assert fresh["status"] == "provisioning"
    assert "member set could not be filled" in fresh["mesh_error"]
    assert n1.sftp_writes == []


async def test_a_firewall_that_vanishes_after_bring_up_blocks_ready(
        tmp_path):
    """The mesh itself works (with no table nothing filters, so every
    ping answers), but the check reads the firewall back on every node and
    finds it gone on one: not ready, and that node says why."""
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    net.block(n0, n1)
    await mesh_pass(orch, cluster["id"])          # configured, not proven
    net.udp_blocked.clear()
    n1.firewall_loaded = False                    # e.g. a ruleset flush
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] == "configuring"
    assert fresh["status"] == "provisioning"
    assert "host firewall" in fresh["mesh_error"]
    assert "not loaded" in fresh["mesh_error"]
    status = orch.cluster_mesh_status(cluster["id"])
    assert status["firewall_ok"] is False
    assert {p["state"] for p in status["pairs"]} == {"reachable"}
    by_rank = {n["node_rank"]: n for n in status["nodes"]}
    assert by_rank[0]["firewall"]["state"] == "ok"
    assert by_rank[0]["mesh_state"] == "ready"
    assert by_rank[1]["firewall"]["state"] == "failed"
    assert by_rank[1]["mesh_state"] == "configuring"
    assert "not loaded" in by_rank[1]["mesh_error"]


async def test_a_firewall_nobody_could_read_is_null_not_false(tmp_path):
    """Review finding (Phase 118): a node whose firewall could not be READ
    (sudo refused, here) is "cannot tell", so firewall_ok is null, not
    false; readiness still fails closed. A node read and judged wrong makes
    it false whatever the unread one says; every node read and right makes
    it true."""
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    cid = cluster["id"]
    n1.failing[mesh_stage.FIREWALL_PROBE] = (
        1, "", "sudo: a terminal is required to read the password")
    fresh = await mesh_pass(orch, cid)
    assert fresh["mesh_state"] != "ready"
    status = orch.cluster_mesh_status(cid)
    by_rank = {n["node_rank"]: n for n in status["nodes"]}
    assert by_rank[0]["firewall"]["state"] == "ok"
    assert by_rank[1]["firewall"]["state"] == "unknown"
    assert status["firewall_ok"] is None
    # One node read and wrong, beside the unread one: that much is known.
    n0.firewall_loaded = False
    await mesh_pass(orch, cid)
    assert orch.cluster_mesh_status(cid)["firewall_ok"] is False
    # Both read and right: true, and the mesh is ready.
    n0.firewall_loaded = True
    n1.failing.pop(mesh_stage.FIREWALL_PROBE)
    fresh = await mesh_pass(orch, cid)
    assert fresh["mesh_state"] == "ready", fresh["mesh_error"]
    assert orch.cluster_mesh_status(cid)["firewall_ok"] is True


async def test_an_extra_accept_rule_on_a_node_keeps_the_mesh_unready(
        tmp_path):
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    n1.extra_accept_rules = [[_match(_payload("tcp", "dport"), 6379),
                              {"accept": None}]]
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] != "ready"
    assert "never admits" in fresh["mesh_error"]


async def test_a_mesh_timeout_degrades_and_terminates_nothing(tmp_path):
    orch, db, client = make_orch(tmp_path,
                                 clusters=multi(mesh_timeout_seconds=0))
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    n1.dead = True          # every command on it times out
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] == "degraded"
    assert fresh["status"] == "degraded"
    assert "rank 1" in fresh["mesh_error"]
    assert "not readable" in fresh["mesh_error"]
    assert all(db.get_launch(n["instance_id"])["status"] == "active"
               for n in fresh["nodes"])
    assert n0.wg_installs == 0           # nothing half-delivered
    audits = [r["detail"] for r in db.list_audit(limit=200)
              if r["action"].startswith("terminate")]
    assert audits == []


async def test_an_unconnected_node_past_the_timeout_degrades_the_mesh(
        tmp_path):
    orch, db, client = make_orch(tmp_path,
                                 clusters=multi(mesh_timeout_seconds=0))
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    n1.dead = True
    await mesh_pass(orch, cluster["id"])
    n1.state = ConnectionState.RECONNECTING
    db.update_cluster(cluster["id"], mesh_state="configuring")
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] == "degraded"
    assert "rank 1 not connected over SSH" in fresh["mesh_error"]


async def test_the_mesh_waits_while_configuring_inside_the_timeout(tmp_path):
    orch, db, client = make_orch(tmp_path)          # 900 s timeout
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    net.block(n0, n1)
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] == "configuring"
    assert fresh["status"] == "provisioning"
    assert "last check:" in fresh["status_detail"]
    assert "UDP 51820" in fresh["status_detail"]


async def test_a_relayed_tailnet_path_is_not_ready(tmp_path):
    orch, db, client = make_orch(tmp_path, tailscale_authkey="tskey-auth-x",
                                 clusters=multi(mesh_timeout_seconds=0))
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(
        orch, net, mode="tailscale",
        tailnet_ips={0: "100.64.0.11", 1: "100.64.0.12"})
    n0.relayed = n1.relayed = True
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] == "degraded"
    status = orch.cluster_mesh_status(cluster["id"])
    assert {p["state"] for p in status["pairs"]} == {"relayed"}
    assert all("UDP 41641" in p["fix"] for p in status["pairs"])


@pytest.mark.parametrize("reported", ["8.8.8.8", "100.200.1.1",
                                      "100.63.255.255"])
async def test_a_public_address_is_never_a_mesh_address(tmp_path, reported):
    orch, db, client = make_orch(tmp_path, tailscale_authkey="tskey-auth-x")
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(
        orch, net, mode="tailscale",
        tailnet_ips={0: "100.64.0.11", 1: reported})
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] != "ready"
    assert "100.64.0.0/10" in fresh["mesh_error"]
    by_rank = {n["node_index"]: n for n in fresh["nodes"]}
    assert by_rank[1]["mesh_ip"] is None
    # The firewall's member set is never given the address.
    for fake in (n0, n1):
        assert reported not in fake.members
        assert not any(reported in c for c in fake.commands
                       if fw.MEMBERS_FILE in c)


async def test_a_node_route_inside_the_supernet_moves_the_block(tmp_path):
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    n1.extra_routes = [{"dst": "10.77.0.0/24", "dev": "eth1"}]
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_cidr"] == "10.77.1.0/24"
    assert fresh["mesh_state"] == "ready", fresh["mesh_error"]


async def test_a_route_covering_the_supernet_is_named(tmp_path):
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    n0.extra_routes = [{"dst": "10.0.0.0/8", "dev": "ens5"}]
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] == "configuring"
    assert "no mesh range could be allocated" in fresh["mesh_error"]
    assert "rank 0 already uses 10.0.0.0/8 on ens5" in fresh["mesh_error"]
    assert n0.sftp_writes == [] and n1.sftp_writes == []


async def test_two_clusters_never_share_a_block(tmp_path):
    orch, db, client = make_orch(tmp_path)
    net = Net()
    first, _ = await cluster_with_nodes(orch, net)
    first = await mesh_pass(orch, first["id"])
    second, _ = await cluster_with_nodes(orch, Net())
    second = await mesh_pass(orch, second["id"])
    assert first["mesh_cidr"] == "10.77.0.0/24"
    assert second["mesh_cidr"] == "10.77.1.0/24"


async def test_the_stock_mock_connection_never_reads_as_ready(tmp_path):
    """MockSSHConnection answers 'mock output of: <cmd>' with exit 0 to
    everything. A verifier that trusted either would mark a mock cluster
    ready."""
    from app.connections import ManagedConnection
    for mode, key in (("wireguard", ""), ("tailscale", "tskey-auth-x")):
        sub = tmp_path / mode
        sub.mkdir()
        orch, db, client = make_orch(sub, tailscale_authkey=key)
        cluster = await orch.launch_cluster(**A10, node_count=2,
                                            mesh_mode=mode)
        await stop_launch_tasks(orch)
        cluster = db.get_cluster(cluster["id"])
        for node in cluster["nodes"]:
            iid = f"i-{node['node_index']}"
            db.update_launch(node["instance_id"], status="active",
                             lambda_instance_id=iid, connected_at=utcnow(),
                             active_at=utcnow())
            db.update_cluster_node(cluster["id"], node["instance_id"],
                                   ip=f"192.0.2.{30 + node['node_index']}")
            conn = ManagedConnection("192.0.2.30", orch.settings.ssh,
                                     connect_fn=mock_connect_fn("x"))
            conn.start()
            for _ in range(100):
                if conn.state == ConnectionState.CONNECTED:
                    break
                await asyncio.sleep(0.01)
            orch.connections[iid] = conn
        for _ in range(3):
            fresh = await mesh_pass(orch, cluster["id"])
            assert fresh["mesh_state"] != "ready"
            assert fresh["status"] != "active"
        await orch.shutdown()


# == 5. delivery: 0600, always removed, never leaked ==========================


async def test_a_failed_install_still_removes_the_staged_config(tmp_path):
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    n1.failing["sudo -n install -d -m 700"] = (1, "", "sudo: a password "
                                                      "is required")
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] == "configuring"
    assert "could not be installed" in fresh["mesh_error"]
    assert "a password is required" in fresh["mesh_error"]
    assert n1.sftp_writes and n1.staged == {}
    assert n0.staged == {}
    # Fixed: the retry reuses the keys still in memory and finishes.
    del n1.failing["sudo -n install -d -m 700"]
    keys = orch._mesh_runtime[cluster["id"]].keys
    first_n0 = n0.public_key()
    fresh = await mesh_pass(orch, cluster["id"])
    assert fresh["mesh_state"] == "ready", fresh["mesh_error"]
    assert n0.public_key() == first_n0 == keys.public_key(0)


async def test_a_staging_error_never_quotes_the_config(tmp_path):
    """Even an exception whose own message carries the bytes being written
    is reported by its type only."""
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)

    class LeakyError(OSError):
        pass

    async def leaky_write(path, data):
        raise LeakyError(f"write failed for {data!r}")

    n1.sftp_write_private = leaky_write
    fresh = await mesh_pass(orch, cluster["id"])
    assert "could not be staged on the node (LeakyError)" in \
        fresh["mesh_error"]
    for secret in all_secrets(orch, cluster["id"]):
        assert secret not in fresh["mesh_error"]
        assert secret not in json.dumps(orch.cluster_mesh_status(
            cluster["id"]))


async def test_a_cancel_mid_delivery_still_removes_the_staged_config(
        tmp_path):
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    gate = Gate()
    n1.gates["sudo -n install -d -m 700"] = gate
    await orch.sweep_cluster(cluster["id"])
    task = orch.mesh_task(cluster["id"])
    await asyncio.wait_for(gate.entered.wait(), 5)
    staged = mesh_stage.staged_path(cluster["id"], 1)
    assert staged in n1.staged                  # mid-install
    task.cancel()
    await asyncio.sleep(0)
    gate.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert n1.staged == {}                      # removed anyway
    assert any(c == f"rm -f {staged}" for c in n1.commands)


async def test_a_second_cancel_during_the_removal_cannot_skip_it(tmp_path):
    """A shutdown may cancel again and again (Dispatcher.stop does). The
    removal runs shielded, so a cancel that lands while the `rm` is in
    flight waits for it instead of abandoning the key file on the box."""
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    staged = mesh_stage.staged_path(cluster["id"], 1)
    install, removal = Gate(), Gate()
    n1.gates["sudo -n install -d -m 700"] = install
    n1.gates[f"rm -f {staged}"] = removal
    await orch.sweep_cluster(cluster["id"])
    task = orch.mesh_task(cluster["id"])
    await asyncio.wait_for(install.entered.wait(), 5)
    task.cancel()                               # lands mid-install
    await asyncio.wait_for(removal.entered.wait(), 5)
    for _ in range(3):
        task.cancel()                           # and again, mid-removal
        await asyncio.sleep(0)
    assert staged in n1.staged and not task.done()
    removal.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert n1.staged == {}


async def test_a_dropped_link_at_removal_is_cleaned_on_reconnect(tmp_path):
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    n1.failing["sudo -n install -d -m 700"] = (1, "", "boom")
    n1.drop_rm = True
    await mesh_pass(orch, cluster["id"])
    staged = mesh_stage.staged_path(cluster["id"], 1)
    assert staged in n1.staged                  # the rm never ran
    iid = f"i-{cluster['id']}-1"
    assert staged in orch._mesh_staged[iid]
    # The link comes back: the next sweep removes it before anything else.
    n1.drop_rm = False
    n1.state = ConnectionState.RECONNECTING
    await orch.sweep_cluster(cluster["id"])
    assert staged in n1.staged                  # not while unreachable
    n1.state = ConnectionState.CONNECTED
    await orch.sweep_cluster(cluster["id"])
    task = orch.mesh_task(cluster["id"])
    if task is not None:
        await task
    assert staged not in n1.staged
    assert orch._mesh_staged[iid] == set()


async def test_no_key_reaches_logs_audit_db_responses_or_errors(
        tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    orch, db, client = make_orch(tmp_path,
                                 clusters=multi(mesh_timeout_seconds=0))
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    cid = cluster["id"]
    net.block(n0, n1)           # a degraded run first: keys stay in memory
    await mesh_pass(orch, cid)
    secrets = all_secrets(orch, cid)
    assert len(secrets) == 3
    # The nodes really got them (so the search below is meaningful).
    assert set(secrets_in_conf(n0.wg_conf)) | \
        set(secrets_in_conf(n1.wg_conf)) == set(secrets)
    net.udp_blocked.clear()
    await mesh_pass(orch, cid)
    assert db.get_cluster(cid)["mesh_state"] == "ready"

    app = create_app(orch.settings, lambda_client=client,
                     connect_fn=mock_connect_fn)
    with TestClient(app) as http:
        responses = [http.get(f"/clusters/{cid}").text,
                     http.get(f"/clusters/{cid}/mesh").text,
                     http.get("/clusters").text,
                     http.get("/audit").text]
    audit_text = json.dumps(db.list_audit(limit=1000))
    db_bytes = b"".join(p.read_bytes() for p in tmp_path.glob("test.db*"))
    dumped = [c for f in (n0, n1) for c in f.commands]
    for secret in secrets:
        assert secret not in caplog.text
        assert secret not in audit_text
        assert secret.encode() not in db_bytes
        for text in responses:
            assert secret not in text
        # Commands carry paths and addresses, never a key.
        assert not any(secret in c for c in dumped)


# == 6. a backend restart in the middle =======================================


async def test_a_restart_mid_mesh_regenerates_keys_and_rewrites_every_node(
        tmp_path):
    orch, db, client = make_orch(tmp_path)
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    cid = cluster["id"]
    gate = Gate()
    n1.gates["sudo -n install -d -m 700"] = gate
    await orch.sweep_cluster(cid)
    await asyncio.wait_for(gate.entered.wait(), 5)
    old_n0 = n0.public_key()
    assert old_n0 is not None and n1.wg_conf is None
    old_keys = orch._mesh_runtime[cid].keys.public_keys()

    # The backend goes down (shutdown cancels the check; the shielded
    # removal still runs once the command returns).
    down = asyncio.create_task(orch.shutdown())
    await asyncio.sleep(0)
    gate.release.set()
    await down
    assert n1.staged == {} and n0.staged == {}
    assert db.get_cluster(cid)["mesh_state"] == "configuring"
    del n1.gates["sudo -n install -d -m 700"]

    # A new backend over the same database: nothing of the old keys.
    settings = orch.settings
    orch2 = Orchestrator(settings, client, Database(settings.db_path),
                         connect_fn=mock_connect_fn)
    for fake in (n0, n1):
        orch2.connections[f"i-{cid}-{fake.rank}"] = fake
    assert cid not in orch2._mesh_runtime
    fresh = await mesh_pass(orch2, cid)
    assert fresh["mesh_state"] == "ready", fresh["mesh_error"]
    assert fresh["mesh_cidr"] == "10.77.0.0/24"      # kept: still clear
    assert n0.public_key() != old_n0
    assert {n0.public_key(), n1.public_key()}.isdisjoint(old_keys.values())
    assert n0.wg_installs == 2 and n1.wg_installs == 1
    await orch2.shutdown()


# == 7. the shape checks this stage adds ======================================


async def test_wireguard_on_shadeform_is_refused_before_anything(tmp_path):
    orch, db, client = make_orch(tmp_path)
    orch.resolve_provider = lambda provider, machine_type=None: "shadeform"
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=2, mesh_mode="wireguard",
                                  provider="shadeform")
    assert exc.value.reason_code == "multi_node_unsupported"
    assert "Shadeform" in exc.value.detail
    assert db.list_clusters() == [] and client.launch_calls == []


@pytest.mark.parametrize("bad,key", [
    (dict(wireguard_port=22), "clusters.wireguard_port"),
    (dict(wireguard_port=70000), "clusters.wireguard_port"),
    (dict(wireguard_supernet="10.200.0.0/16"), "clusters.wireguard_supernet"),
    (dict(wireguard_supernet="8.8.0.0/16"), "clusters.wireguard_supernet"),
])
async def test_bad_wireguard_settings_are_refused_naming_the_key(
        tmp_path, bad, key):
    orch, db, client = make_orch(tmp_path, clusters=multi(**bad))
    with pytest.raises(LaunchRejected) as exc:
        await orch.launch_cluster(**A10, node_count=2, mesh_mode="wireguard")
    assert key in exc.value.detail
    assert db.list_clusters() == [] and client.launch_calls == []


def test_multi_node_ships_switched_off():
    from app.config import DEFAULT_CLUSTER_MAX_NODES, load_settings
    assert DEFAULT_CLUSTER_MAX_NODES == 1
    assert ClusterSettings().max_nodes == 1
    import yaml
    shipped = yaml.safe_load(
        (Path(__file__).resolve().parents[2] / "config.yaml").read_text())
    assert shipped["clusters"]["max_nodes"] == 1
    assert load_settings is not None


async def test_teardown_stops_the_mesh_and_forgets_the_keys(tmp_path):
    orch, db, client = make_orch(tmp_path,
                                 clusters=multi(mesh_timeout_seconds=0))
    net = Net()
    cluster, (n0, n1) = await cluster_with_nodes(orch, net)
    net.block(n0, n1)
    await mesh_pass(orch, cluster["id"])
    assert cluster["id"] in orch._mesh_runtime
    orch.terminate = _fake_terminate(db)
    await orch.terminate_cluster(cluster["id"])
    assert cluster["id"] not in orch._mesh_runtime
    before = len(n0.commands)
    await mesh_pass(orch, cluster["id"])
    assert len(n0.commands) == before          # never runs again


def _fake_terminate(db):
    async def terminate(instance_id, **kwargs):
        launch = db.find_launch_by_instance(instance_id)
        db.update_launch(launch["id"], status="terminated",
                         terminated_at=utcnow())
        return {"instance_id": instance_id, "terminated": True,
                "rescue": None}
    return terminate


# == 8. the route, its role, and the MCP tool =================================


OWNER = "owner-token-for-mesh-tests"


@pytest.fixture
def mesh_app(tmp_path, mock_client, mock_storage, mock_sidecar):
    return create_app(
        make_settings(tmp_path, api_token=OWNER, guardrails=ROOMY,
                      clusters=multi()),
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        env_path=tmp_path / ".env",
        research_keys_path=tmp_path / "research-keys.env")


def test_the_mesh_route_is_a_viewer_read(mesh_app):
    from app.auth import ROUTE_ROLES
    assert ROUTE_ROLES[("GET", "/clusters/{cluster_id}/mesh")] == "viewer"
    with TestClient(mesh_app,
                    headers={"Authorization": f"Bearer {OWNER}"}) as owner:
        made = owner.post("/principals",
                          json={"name": "watcher", "role": "viewer"})
        viewer = TestClient(owner.app)
        viewer.headers.update(
            {"Authorization": f"Bearer {made.json()['token']}"})
        body = {**A10, "node_count": 2, "mesh_mode": "wireguard",
                "provider": "lambda"}
        cid = owner.post("/clusters/launch", json=body).json()["id"]
        one = owner.post("/clusters/launch",
                         json={**A10, "node_count": 1,
                               "provider": "lambda"}).json()["id"]
        resp = viewer.get(f"/clusters/{cid}/mesh")
        assert resp.status_code == 200, resp.text
        status = resp.json()
        assert status["mesh_mode"] == "wireguard"
        assert status["mesh_interface"] == "wg-manifold"
        assert status["mesh_port"] == 51820
        # Nothing checked yet: absent, never a reassuring default.
        assert status["pairs"] is None and status["firewall_ok"] is None
        assert status["checked_at"] is None
        assert [n["node_rank"] for n in status["nodes"]] == [0, 1]
        no_mesh = viewer.get(f"/clusters/{one}/mesh").json()
        assert no_mesh["mesh_mode"] is None
        assert no_mesh["detail"] == "a one-node cluster has no mesh"
        assert viewer.get("/clusters/nope/mesh").status_code == 404
        anon = TestClient(owner.app)
        assert anon.get(f"/clusters/{cid}/mesh").status_code == 401
        # A viewer reads it but cannot launch.
        assert viewer.post("/clusters/launch",
                           json=body).status_code == 403


async def test_the_mcp_tool_is_a_thin_http_call(tmp_path, mock_client,
                                                mock_storage, mock_sidecar):
    from asgi_lifespan import LifespanManager
    app = create_app(
        make_settings(tmp_path, guardrails=ROOMY, clusters=multi()),
        lambda_client=mock_client, storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn, sidecar_factory=lambda conn: mock_sidecar)
    async with LifespanManager(app) as manager:
        old = mcp_server._client
        mcp_server._client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app),
            base_url="http://manifold.test")
        try:
            launched = await mcp_server.launch_cluster(
                **A10, node_count=2, mesh_mode="wireguard")
            await stop_launch_tasks(app.state.orchestrator)
            status = await mcp_server.get_cluster_mesh_status(
                launched["id"], note="phase 118 test")
            assert status["cluster_id"] == launched["id"]
            assert status["mesh_mode"] == "wireguard"
            assert status["mesh_state"] == "pending"
            missing = await mcp_server.get_cluster_mesh_status("nope")
            assert "error" in missing
        finally:
            await mcp_server._client.aclose()
            mcp_server._client = old
    names = {t.name for t in await mcp_server.mcp.list_tools()}
    assert "get_cluster_mesh_status" in names


# == 9. the parsers meet what the stage really sends ==========================


def test_the_redacted_dump_still_parses():
    """The probe's on-node awk replaces the private key with "(none)" and
    each preshared key with a placeholder; cluster_mesh's parser reads
    that as 'a preshared key is set' and never sees a secret."""
    net = Net()
    node = FakeNode(net, 0, "192.0.2.20")
    from app.cluster_mesh import (ClusterMeshKeys, MeshMember,
                                  render_cluster_configs)
    keys = ClusterMeshKeys.generate([0, 1])
    members = [MeshMember(r, f"10.77.0.{r + 1}", keys.public_key(r),
                          f"192.0.2.{20 + r}") for r in (0, 1)]
    node.wg_conf = render_cluster_configs(members, keys,
                                          mesh_cidr="10.77.0.0/24")[0].reveal()
    node.wg_up = True
    report = parse_wg_show_dump(node._redacted_dump(), now_epoch=NOW)
    assert report.state == "ok"
    assert report.public_key == keys.public_key(0)
    assert report.peers[0].has_preshared_key is True
    assert keys.private_key(0).reveal() not in node._redacted_dump()


def test_the_probe_itself_redacts_a_raw_dump():
    """Review nit (Phase 118): the test above parses output the fake had
    already redacted, so nothing ran the probe's own awk. This runs it, as
    the node runs it (the part after `wg show ... dump |`), over a RAW
    dump holding a real private key and real preshared keys: none may come
    back, and cluster_mesh's parser must still read what does."""
    import shutil
    import subprocess
    if shutil.which("awk") is None:
        pytest.skip("no awk on this machine")
    from app.cluster_mesh import (ClusterMeshKeys, MeshMember,
                                  render_cluster_configs)
    prefix = f"date +%s && sudo -n wg show {mesh_stage.WG_INTERFACE} dump | "
    assert mesh_stage.WG_DUMP_PROBE.startswith(prefix)
    redact = mesh_stage.WG_DUMP_PROBE[len(prefix):]
    assert redact.startswith("awk ")
    keys = ClusterMeshKeys.generate([0, 1, 2])
    members = [MeshMember(r, f"10.77.0.{r + 1}", keys.public_key(r),
                          f"192.0.2.{20 + r}") for r in (0, 1, 2)]
    conf = render_cluster_configs(members, keys,
                                  mesh_cidr="10.77.0.0/24")[0].reveal()
    iface, peers = _wg_sections(conf)
    secrets = [iface["PrivateKey"]] + [p["PresharedKey"] for p in peers]
    assert all(secrets)
    rows = [[iface["PrivateKey"], keys.public_key(0), "51820", "off"]]
    for i, peer in enumerate(peers):
        rows.append([peer["PublicKey"],
                     peer["PresharedKey"] if i == 0 else "(none)",
                     peer["Endpoint"], peer["AllowedIPs"], str(NOW - 5),
                     "100", "200", "25"])
    raw = "\n".join("\t".join(r) for r in rows) + "\n"
    out = subprocess.run(["/bin/sh", "-c", redact], input=raw, text=True,
                         capture_output=True, timeout=10, check=True).stdout
    for secret in secrets:
        assert secret not in out
    lines = [line.split("\t") for line in out.splitlines()]
    assert lines[0][0] == "(none)" and lines[0][1] == keys.public_key(0)
    assert lines[1][1] == mesh_stage.PSK_PLACEHOLDER
    assert lines[2][1] == "(none)"          # no key stays no key
    assert [line[0] for line in lines[1:]] == [p["PublicKey"] for p in peers]
    report = parse_wg_show_dump(out, now_epoch=NOW)
    assert report.state == "ok"
    assert report.public_key == keys.public_key(0)
    assert [p.has_preshared_key for p in report.peers] == [True, False]
    assert [p.handshake for p in report.peers] == ["recent", "recent"]
    assert "awk" in mesh_stage.WG_DUMP_PROBE and \
        mesh_stage.PSK_PLACEHOLDER in mesh_stage.WG_DUMP_PROBE


async def test_only_the_clusters_own_interface_is_its_mesh():
    """Review round four (nit): a WireGuard-mesh cluster in tailscale
    connection mode runs tailscaled, whose peer API is bound to tailscale0.
    That listener is reachable by any device on the tailnet, not only by
    the cluster's members over wg-manifold, so it is not "mesh" there. On
    a tailscale-mesh cluster, tailscale0 is the mesh."""
    peer_api = ('tcp   LISTEN 0      4096   100.101.102.103%tailscale0:41899'
                '      0.0.0.0:*    users:(("tailscaled",pid=900,fd=22))\n')

    class Conn:
        async def run(self, command, timeout=None):
            if command == mesh_stage.LISTENERS_PROBE:
                return 0, peer_api, ""
            return 1, "", "not part of this test"

    exposure = {}
    for mode, own in (("wireguard", "10.77.3.1"),
                      ("tailscale", "100.101.102.103")):
        seen = await mesh_stage.probe_node(
            Conn(), mode=mode, rank=0, peer_ips={0: own}, own_mesh_ip=own,
            mesh_port=51820, member_ips=[own])
        [listener] = seen.listeners.listeners
        assert listener.device == "tailscale0"
        exposure[mode] = listener.exposure
    assert exposure == {"wireguard": "public", "tailscale": "mesh"}
