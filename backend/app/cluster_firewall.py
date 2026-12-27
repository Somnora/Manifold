"""Cluster host firewall: the pure half (Phase 118, stage 2a).

The owner's decision for confining a multi-node cluster: every node of a
cluster with more than one node gets a HOST FIREWALL at boot. From the
public network it admits only sshd (TCP 22) and the mesh's UDP port; on
the mesh interface it admits only this cluster's own members. A check
that reads the firewall back (and the node's listeners) must pass before
the cluster is 'ready'.

Why a firewall is load-bearing here and not defense in depth (see
DECISIONS.md, Phase 118 stage 2a):

- Ray's GCS, raylet, object manager, core workers and agent gRPC, and
  every torch TCPStore (vLLM, SGLang --dist-init-addr, torchrun,
  DeepSpeed) bind ALL interfaces whatever flags they are given.
- Binding to a mesh address does not confine a socket to the mesh
  interface: Linux delivers a packet for any of its own addresses on
  any interface (the weak host model).
- So the only thing that keeps those listeners off the public network
  is a rule keyed on the INPUT INTERFACE: accept on the mesh interface
  from members, drop everything else.

This module renders the ruleset, the systemd unit that loads it, the
member-set update and the boot-script block, and judges what a node
reports back. No I/O: the boot script carries the files, the mesh stage
(mesh_stage.py) runs the commands, and both hand their output here.

Ground rules this follows (from Ubuntu's own packages, checked in the
Phase 118 research):

- Never `flush ruleset`: it deletes every table, Docker's and
  Tailscale's included. The table is dedicated (`inet manifold_cluster`)
  and is replaced on its own with the add-then-delete idiom, which works
  on jammy's nft 1.0.2 (`destroy table` does not exist there).
- Never use or enable nftables.service: its stock /etc/nftables.conf
  starts with `flush ruleset` and its ExecStop flushes the whole ruleset,
  so a start, reload, stop or package-upgrade restart would silently wipe
  this table. The boot block MASKS it, and the check verifies the mask.
- One `inet` table covers IPv4 and IPv6 at once.
- A port that Docker publishes on every address (`docker run -p 8000:80`)
  never reaches the input hook: Docker rewrites the packet to the
  container's address, and it is forwarded. So the forward hook has a chain
  as well (Phase 189; before, such a port was open to the public network).
"""

from __future__ import annotations

import dataclasses
import ipaddress
import json
import shlex
from dataclasses import dataclass
from typing import Iterable

from .cluster_mesh import (
    TAILSCALE_INTERFACE,
    WG_INTERFACE,
    ListenerAudit,
    interface_for_mode,
)

# ---------------------------------------------------------------------------
# Names, ports and paths
# ---------------------------------------------------------------------------

FIREWALL_FAMILY = "inet"
FIREWALL_TABLE = "manifold_cluster"
INPUT_CHAIN = "input"
FORWARD_CHAIN = "forward"
MEMBER_SET = "mesh_members"

# The kind of interface that Docker's networks are, whatever their names. The
# machine's own network cards have no kind, so nothing from outside matches.
CONTAINER_KIND = "bridge"

FIREWALL_DIR = "/etc/manifold"
FIREWALL_FILE = f"{FIREWALL_DIR}/cluster-firewall.nft"
MEMBERS_FILE = f"{FIREWALL_DIR}/cluster-members.nft"
FIREWALL_UNIT = "manifold-cluster-firewall.service"
UNIT_PATH = f"/etc/systemd/system/{FIREWALL_UNIT}"
NFT = "/usr/sbin/nft"

SSH_PORT = 22
# tailscaled's port under its packaged systemd unit (PORT="41641" in
# /etc/default/tailscaled). It binds it on every interface, IPv4 and IPv6.
TAILSCALE_UDP_PORT = 41641

# What the host needs to stay alive, and nothing more (DECISIONS.md):
# - ICMP errors: path MTU discovery ("fragmentation needed" is a
#   destination-unreachable code), traceroute-style time-exceeded, and
#   parameter-problem. Errors for connections this host made are also
#   'related' in conntrack; these accept them for the rest (a host-wide
#   PMTU black hole would stall TCP in ways nothing reports).
# - ICMPv6: the same errors plus packet-too-big (IPv6 PMTU), and neighbour
#   discovery (router and neighbour advertisements and solicitations), and
#   MLD queries; without ND an IPv6 host loses its neighbours and default
#   route. RFC 4890's host list, minus echo.
# - Echo requests from the public network are NOT admitted: nothing needs
#   them to stay up, and the mesh check pings over the mesh interface,
#   which the member rule covers.
ICMP_TYPES = ("destination-unreachable", "time-exceeded", "parameter-problem")
ICMPV6_TYPES = (
    "destination-unreachable", "packet-too-big", "time-exceeded",
    "parameter-problem", "nd-router-advert", "nd-neighbor-solicit",
    "nd-neighbor-advert", "mld-listener-query",
)
# DHCP replies to this host's client (server port -> client port), IPv4
# and IPv6. Most DHCP clients read through packet sockets that bypass
# netfilter anyway (wg-quick(8) says so); a renewal sent over a UDP socket
# is answered unicast and would be dropped without this. ufw's stock
# before.rules admits exactly the IPv4 pair, for the same reason.
DHCP_REPLY = (67, 68)
DHCPV6_REPLY = (547, 546)


def mesh_port_for(mode: str, wireguard_port: int) -> int:
    """The one UDP port a mesh mode needs open from the public network."""
    interface_for_mode(mode)   # an unknown mode raises the module's error
    if mode == "wireguard":
        return validate_port(wireguard_port)
    return TAILSCALE_UDP_PORT


def validate_port(port: object) -> int:
    if isinstance(port, bool) or not isinstance(port, int) \
            or not 1 <= port <= 65535 or port == SSH_PORT:
        raise ValueError("the mesh UDP port must be 1-65535 and not 22")
    return port


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_ruleset(*, mesh_interface: str, mesh_port: int) -> str:
    """The nft file the unit loads. Atomic under `nft -f`.

    The first two statements are the add-then-delete idiom: `table` adds
    the table if it is missing and does nothing if it is there, `delete`
    then removes it, so the definition that follows always starts from an
    empty table, on every nft version, without touching any other table.
    The member set starts empty; the mesh stage fills it over SSH.
    """
    if mesh_interface not in (WG_INTERFACE, TAILSCALE_INTERFACE):
        raise ValueError("the mesh interface is wg-manifold or tailscale0")
    port = validate_port(mesh_port)
    icmp = ", ".join(ICMP_TYPES)
    icmpv6 = ", ".join(ICMPV6_TYPES)
    return f"""#!{NFT} -f
# Manifold cluster host firewall (Phase 118), written at boot and loaded
# by {FIREWALL_UNIT}.
# A table of its own: this file never flushes the ruleset, so Docker's
# and Tailscale's tables are left alone.
#
# From the public network: sshd (TCP {SSH_PORT}) and the mesh's UDP port
# ({port}) only. On {mesh_interface}: this cluster's own members only
# (the set below, filled by Manifold's mesh stage). Everything else is
# dropped, IPv4 and IPv6. The second chain says the same of what is passed
# on to containers, which is how a port gets in that Docker publishes on
# every address. What containers send out is let through.
table {FIREWALL_FAMILY} {FIREWALL_TABLE}
delete table {FIREWALL_FAMILY} {FIREWALL_TABLE}
table {FIREWALL_FAMILY} {FIREWALL_TABLE} {{
	set {MEMBER_SET} {{
		type ipv4_addr
	}}

	chain {INPUT_CHAIN} {{
		type filter hook input priority 0; policy drop;
		iif "lo" accept
		ct state established,related accept
		ct state invalid drop
		icmp type {{ {icmp} }} accept
		icmpv6 type {{ {icmpv6} }} accept
		udp sport {DHCP_REPLY[0]} udp dport {DHCP_REPLY[1]} accept
		udp sport {DHCPV6_REPLY[0]} udp dport {DHCPV6_REPLY[1]} accept
		tcp dport {SSH_PORT} accept
		udp dport {port} accept
		iifname "{mesh_interface}" ip saddr @{MEMBER_SET} accept
	}}

	chain {FORWARD_CHAIN} {{
		type filter hook forward priority 0; policy drop;
		ct state established,related accept
		ct state invalid drop
		meta iifkind "{CONTAINER_KIND}" accept
		iifname "{mesh_interface}" ip saddr @{MEMBER_SET} accept
	}}
}}
"""


def render_unit() -> str:
    """The systemd unit that loads the table on every boot.

    Ordered like the stock nftables.service (early, before any network
    is up: DefaultDependencies=no, Before=network-pre.target), and After=
    it, so on an image where something re-enabled it, its flush runs
    first and this table is loaded after. No ExecStop: stopping the unit
    leaves the table in place (fail closed). The member set is restored
    from the file the mesh stage wrote, if there is one, so the mesh
    survives a reboot.
    """
    members = (f"/bin/sh -c 'if [ -f {MEMBERS_FILE} ]; then "
               f"{NFT} -f {MEMBERS_FILE}; fi'")
    return f"""[Unit]
Description=Manifold cluster host firewall (nftables table {FIREWALL_FAMILY} {FIREWALL_TABLE})
DefaultDependencies=no
Wants=network-pre.target
Before=network-pre.target shutdown.target
After=nftables.service
Conflicts=shutdown.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart={NFT} -f {FIREWALL_FILE}
ExecStartPost={members}
ExecReload={NFT} -f {FIREWALL_FILE}
ExecReload={members}

[Install]
WantedBy=sysinit.target
"""


def _member_ips(member_ips: Iterable[str]) -> list[str]:
    """Normalised, de-duplicated, sorted IPv4 member addresses.

    A member address is a mesh address: private (WireGuard's block) or
    tailnet (100.64.0.0/10). A public address here would admit that host
    to everything listening on the node, so it is refused outright; the
    callers have already validated each one with cluster_mesh.
    """
    out: set[str] = set()
    for value in member_ips:
        try:
            ip = ipaddress.ip_address(value)
        except (TypeError, ValueError):
            raise ValueError("a mesh member is not an IP address") from None
        if not isinstance(ip, ipaddress.IPv4Address):
            raise ValueError("mesh members are IPv4 addresses")
        tailnet = ip in ipaddress.IPv4Network("100.64.0.0/10")
        if ip.is_global and not tailnet:
            raise ValueError(f"{ip} is a public address, not a mesh address")
        if ip.is_loopback or ip.is_unspecified or ip.is_multicast \
                or ip.is_link_local:
            raise ValueError(f"{ip} cannot be a mesh member")
        out.add(str(ip))
    return sorted(out, key=lambda s: ipaddress.IPv4Address(s))


def render_members_file(member_ips: Iterable[str]) -> str:
    """The member-set file: flush the set, then add every member. Applied
    with `nft -f`, so the swap is atomic: there is no moment in which the
    set is empty while members are talking."""
    ips = _member_ips(member_ips)
    lines = [
        "# Written by Manifold's mesh stage: this cluster's own members.",
        f"flush set {FIREWALL_FAMILY} {FIREWALL_TABLE} {MEMBER_SET}",
    ]
    if ips:
        lines.append(f"add element {FIREWALL_FAMILY} {FIREWALL_TABLE} "
                     f"{MEMBER_SET} {{ {', '.join(ips)} }}")
    return "\n".join(lines) + "\n"


def members_update_command(member_ips: Iterable[str]) -> str:
    """The command the mesh stage runs over SSH to fill the member set.

    The file is written for the unit (a reboot restores the set from it)
    and then applied. Its content is addresses only, already validated,
    and quoted; nothing secret is in it.
    """
    content = render_members_file(member_ips)
    return (f"printf '%s' {shlex.quote(content)} | sudo -n tee "
            f"{MEMBERS_FILE} >/dev/null && sudo -n {NFT} -f {MEMBERS_FILE}")


def boot_block(*, mesh_mode: str, mesh_port: int) -> str:
    """The cloud-init shell block for a node of a multi-node cluster.

    Runs FIRST in the boot script, before the driver, Docker
    or anything else that might listen. Under the script's `set -e`, a
    firewall that cannot be loaded stops the script there: the box never
    writes its init marker, nothing else gets installed on a host with no
    firewall, and the mesh check reports the table missing.

    WireGuard mode also installs wireguard-tools (no key: keys are made by
    the backend and delivered over SSH by the mesh stage).
    """
    interface = interface_for_mode(mesh_mode)
    port = mesh_port_for(mesh_mode, mesh_port)
    ruleset = render_ruleset(mesh_interface=interface, mesh_port=port)
    unit = render_unit()
    for text in (ruleset, unit):
        if "MANIFOLD_FW_EOF" in text:
            raise ValueError("firewall text must not contain the heredoc "
                             "marker")
    block = f"""
# --- Cluster host firewall (Phase 118: a node of a multi-node cluster) -----
# Before anything that listens is installed. From the public network this
# node admits only sshd (TCP {SSH_PORT}) and the {mesh_mode} mesh's UDP port
# ({port}); on {interface}, only this cluster's own members (a set the mesh
# stage fills over SSH; empty until then). A dedicated nftables table,
# loaded by its own unit: it never flushes the ruleset, so Docker's and
# Tailscale's rules are left alone. Distributed-compute processes on this
# node may listen on every interface; this table is what keeps them off
# the public network (see DECISIONS.md, Phase 118).
command -v {NFT} >/dev/null || {{ again apt-get update -qq; apt-get install -y -qq nftables; }}
install -d -m 755 {FIREWALL_DIR}
cat > {FIREWALL_FILE} <<'MANIFOLD_FW_EOF'
{ruleset}MANIFOLD_FW_EOF
chmod 644 {FIREWALL_FILE}
cat > {UNIT_PATH} <<'MANIFOLD_FW_EOF'
{unit}MANIFOLD_FW_EOF
# The stock nftables.service flushes EVERY table (this one, Docker's,
# Tailscale's) on start, reload, stop and package upgrade. Masked, never
# stopped: stopping it would run that flush now.
systemctl mask nftables.service
systemctl daemon-reload
systemctl enable {FIREWALL_UNIT}
systemctl restart {FIREWALL_UNIT}
{NFT} list table {FIREWALL_FAMILY} {FIREWALL_TABLE} >/dev/null
echo "manifold: cluster host firewall loaded"
"""
    if mesh_mode == "wireguard":
        block += f"""
# --- WireGuard tools (this cluster's mesh is WireGuard) ---------------------
# No key here: the backend makes the keys and delivers each node's config
# over the managed SSH connection once every node is up.
command -v wg-quick >/dev/null || {{ again apt-get update -qq; apt-get install -y -qq wireguard-tools; }}
modprobe wireguard || echo "manifold: WARNING the wireguard kernel module did not load (the mesh check will say so)"
"""
    return block


# ---------------------------------------------------------------------------
# Judging what a node reports back
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FirewallCheck:
    """Whether a node's host firewall is what Manifold wrote.

    state: "ok"       read back and every check passed;
           "failed"   read back and something is wrong or missing;
           "unknown"  could not be read (no output, not JSON, no sudo),
                      or the table is right but whether its unit and
                      nftables.service survive a reboot could not be read.
    """
    state: str
    reasons: tuple[str, ...] = ()
    members: tuple[str, ...] | None = None    # the set as read back
    unit_state: str | None = None             # systemctl is-enabled
    nftables_service: str | None = None
    admitted_from_public: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.state == "ok"

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


# Keys nft may or may not print for a protocol dependency it added itself
# (`udp dport 68` in an inet table implies `meta l4proto udp`). Ignored on
# both sides so the check does not depend on the nft version's printing.
_IMPLICIT_KEYS = frozenset({"meta.l4proto", "meta.nfproto", "meta.protocol",
                            "ip.protocol", "ip6.nexthdr"})


def _scalar(value) -> str | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (str, int)):
        return str(value)
    return None


def _norm_right(value) -> tuple[str, ...] | None:
    """A match's right-hand side as a sorted tuple of strings, or None for
    a shape Manifold never writes (ranges, prefixes, maps)."""
    one = _scalar(value)
    if one is not None:
        return (one,)
    items = None
    if isinstance(value, list):
        items = value
    elif isinstance(value, dict) and set(value) == {"set"}:
        items = value["set"]
        if not isinstance(items, list):
            items = [items]
    if items is None:
        return None
    out = []
    for item in items:
        s = _scalar(item)
        if s is None:
            return None
        out.append(s)
    return tuple(sorted(out))


def _norm_left(value) -> str | None:
    if not isinstance(value, dict) or len(value) != 1:
        return None
    (kind, body), = value.items()
    if not isinstance(body, dict):
        return None
    if kind == "meta" and isinstance(body.get("key"), str):
        return f"meta.{body['key']}"
    if kind == "ct" and isinstance(body.get("key"), str) \
            and "dir" not in body:
        return f"ct.{body['key']}"
    if kind == "payload" and isinstance(body.get("protocol"), str) \
            and isinstance(body.get("field"), str):
        return f"{body['protocol']}.{body['field']}"
    return None


def _rule_signature(expr) -> tuple[str, dict[str, tuple[str, ...]]] | None:
    """(verdict, {match key: values}) for a rule Manifold could have
    written, or None for anything else (a jump, a log, a range...)."""
    if not isinstance(expr, list):
        return None
    verdict = None
    matches: dict[str, tuple[str, ...]] = {}
    for stmt in expr:
        if not isinstance(stmt, dict) or len(stmt) != 1:
            return None
        (kind, body), = stmt.items()
        if kind == "match":
            if not isinstance(body, dict) or body.get("op") not in ("==",
                                                                     "in"):
                return None
            left, right = _norm_left(body.get("left")), \
                _norm_right(body.get("right"))
            if left is None or right is None:
                return None
            if left in _IMPLICIT_KEYS:
                continue
            if left in matches:
                return None
            matches[left] = right
        elif kind in ("accept", "drop"):
            if verdict is not None:
                return None
            verdict = kind
        elif kind == "counter":
            continue
        else:
            return None
    if verdict is None:
        return None
    return verdict, matches


def _allowance(matches: dict[str, tuple[str, ...]], *, interface: str,
               port: int) -> str | None:
    """Which of the admitted kinds of traffic an accept rule is, or None
    when it admits something Manifold never admits."""
    keys = set(matches)
    if keys == {"meta.iif"} and matches["meta.iif"] == ("lo",):
        return "loopback"
    if keys == {"meta.iifname"} and matches["meta.iifname"] == ("lo",):
        return "loopback"
    if keys == {"ct.state"} and matches["ct.state"] and \
            set(matches["ct.state"]) <= {"established", "related"}:
        return "established"
    if keys == {"icmp.type"} and set(matches["icmp.type"]) <= set(ICMP_TYPES):
        return "icmp"
    if keys == {"icmpv6.type"} and \
            set(matches["icmpv6.type"]) <= set(ICMPV6_TYPES):
        return "icmpv6"
    if matches == {"udp.sport": (str(DHCP_REPLY[0]),),
                   "udp.dport": (str(DHCP_REPLY[1]),)}:
        return "dhcp"
    if matches == {"udp.sport": (str(DHCPV6_REPLY[0]),),
                   "udp.dport": (str(DHCPV6_REPLY[1]),)}:
        return "dhcpv6"
    if matches == {"tcp.dport": (str(SSH_PORT),)}:
        return "ssh"
    if matches == {"udp.dport": (str(port),)}:
        return "mesh_port"
    if matches == {"meta.iifname": (interface,),
                   "ip.saddr": (f"@{MEMBER_SET}",)}:
        return "mesh_members"
    return None


def _forward_allowance(matches: dict[str, tuple[str, ...]], *, interface: str,
                       port: int) -> str | None:
    """The same for a rule about traffic that is passed on to containers."""
    if matches == {"meta.iifkind": (CONTAINER_KIND,)}:
        return "containers"
    kind = _allowance(matches, interface=interface, port=port)
    return kind if kind in ("established", "mesh_members") else None


# Without these the node is either unreachable (ssh), cannot mesh at all
# (the port, the members) or cannot talk to itself (loopback, replies), or
# its containers have no network.
_REQUIRED = {
    INPUT_CHAIN: ("loopback", "established", "ssh", "mesh_port", "mesh_members"),
    FORWARD_CHAIN: ("established", "containers", "mesh_members"),
}


def _set_elements(raw) -> list[str] | None:
    if raw is None:
        return []
    items = raw if isinstance(raw, list) else [raw]
    out = []
    for item in items:
        if isinstance(item, dict) and isinstance(item.get("elem"), dict):
            item = item["elem"].get("val")
        if not isinstance(item, str):
            return None
        out.append(item)
    return out


def parse_unit_states(output: str | None) -> dict[str, str]:
    """`unit=<state>` / `nftables=<state>` lines (see mesh_stage)."""
    states: dict[str, str] = {}
    for line in (output or "").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key in ("unit", "nftables") and value.strip():
            states[key] = value.strip()
    return states


def check_firewall(*, nft_output: str | None, nft_exit: int | None,
                   nft_error: str = "", unit_states: str | None,
                   mesh_mode: str, mesh_port: int,
                   expected_members: Iterable[str]) -> FirewallCheck:
    """Is the node's firewall the one Manifold wrote, with this cluster's
    members, and will it survive a reboot?

    Checked from `nft -j list table inet manifold_cluster` (read back, not
    assumed):
    - the table exists, with an `input` and a `forward` base chain on those
      hooks whose policy is drop;
    - every ACCEPT rule in them is one of the kinds Manifold admits there,
      and those that matter are all there (_REQUIRED);
    - no rule Manifold could not have written (a jump, a log, a range)
      sits in either chain: one might accept something;
    - the member set holds exactly this cluster's members.
    And from `systemctl is-enabled`: the unit is enabled (it loads the
    table on the next boot) and nftables.service is masked.
    """
    interface = interface_for_mode(mesh_mode)
    port = validate_port(mesh_port)
    want = set(_member_ips(expected_members))
    states = parse_unit_states(unit_states)
    unit = states.get("unit")
    nftables_service = states.get("nftables")

    def result(state: str, reasons: list[str], members=None,
               admitted=()) -> FirewallCheck:
        return FirewallCheck(state, tuple(reasons), members, unit,
                             nftables_service, tuple(admitted))

    if nft_exit is None or nft_output is None:
        return result("unknown", ["the host firewall could not be read "
                                  "(no answer from the node)"])
    if nft_exit != 0:
        first = (nft_error or "").strip().splitlines()[:1]
        detail = f": {first[0][:200]}" if first else ""
        if "No such file or directory" in (nft_error or ""):
            return result("failed", [
                f"the host firewall table {FIREWALL_FAMILY} "
                f"{FIREWALL_TABLE} is not loaded"])
        return result("unknown", [
            f"the host firewall could not be read (nft exited "
            f"{nft_exit}{detail})"])
    try:
        data = json.loads(nft_output)
        objects = data["nftables"]
        if not isinstance(objects, list):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        return result("unknown", ["the host firewall listing is not nft "
                                  "JSON"])

    reasons: list[str] = []
    table_found = False
    chains: dict[str, dict] = {}
    set_found = False
    members = None
    rules: dict[str, list] = {name: [] for name in _REQUIRED}
    for obj in objects:
        if not isinstance(obj, dict) or len(obj) != 1:
            return result("unknown", ["the host firewall listing has an "
                                      "entry that is not readable"])
        (kind, body), = obj.items()
        if kind == "metainfo":
            continue
        if not isinstance(body, dict):
            return result("unknown", ["the host firewall listing has an "
                                      "entry that is not readable"])
        if body.get("family") != FIREWALL_FAMILY or \
                body.get("table", body.get("name")) != FIREWALL_TABLE:
            continue
        if kind == "table":
            table_found = True
        elif kind == "chain" and body.get("name") in _REQUIRED:
            chains[body["name"]] = body
        elif kind == "set" and body.get("name") == MEMBER_SET:
            set_found = True
            if body.get("type") != "ipv4_addr":
                reasons.append(f"the {MEMBER_SET} set is not an IPv4 "
                               f"address set")
            members = _set_elements(body.get("elem"))
            if members is None:
                reasons.append(f"the {MEMBER_SET} set holds entries that "
                               f"are not single addresses")
        elif kind == "rule" and body.get("chain") in _REQUIRED:
            rules[body["chain"]].append(body)

    if not table_found:
        return result("failed", [f"the host firewall table "
                                 f"{FIREWALL_FAMILY} {FIREWALL_TABLE} is "
                                 f"not loaded"])
    admitted: list[str] = []
    for name, required in _REQUIRED.items():
        chain = chains.get(name)
        if chain is None:
            reasons.append(f"the {name} chain is missing" + (
                "" if name == INPUT_CHAIN else
                ": a port that Docker publishes on every address would be "
                "open to the public network"))
            continue
        if chain.get("hook") != name or chain.get("type") != "filter":
            reasons.append(f"the {name} chain is not a filter chain on the "
                           f"{name} hook")
        if chain.get("policy") != "drop":
            reasons.append(f"the {name} chain's policy is "
                           f"{chain.get('policy')!s}, not drop")
        allowance = _allowance if name == INPUT_CHAIN else _forward_allowance
        seen: set[str] = set()
        for rule in rules[name]:
            sig = _rule_signature(rule.get("expr"))
            if sig is None:
                reasons.append(f"a rule Manifold did not write is in the {name} "
                               f"chain (it could admit anything)")
                continue
            verdict, matches = sig
            if verdict != "accept":
                continue          # dropping more never opens anything
            kind = allowance(matches, interface=interface, port=port)
            if kind is None:
                shown = ", ".join(f"{k} {'/'.join(v)}"
                                  for k, v in sorted(matches.items())) or "all"
                reasons.append(f"an accept rule admits traffic Manifold never "
                               f"admits ({shown[:120]})")
                continue
            seen.add(kind)
            if kind in ("ssh", "mesh_port", "dhcp", "dhcpv6"):
                admitted.append(kind)
        for kind in required:
            if kind not in seen:
                reasons.append({
                    "loopback": "loopback traffic is not accepted",
                    "established": "replies to this node's own connections "
                                   "are not accepted",
                    "ssh": f"sshd (TCP {SSH_PORT}) is not admitted",
                    "mesh_port": f"the mesh's UDP port {port} is not admitted",
                    "mesh_members": f"the member rule on {interface} is "
                                    f"missing",
                    "containers": "what containers send out is not accepted",
                }[kind] + ("" if name == INPUT_CHAIN else f" in the {name} chain"))

    have = None
    if members is not None:
        try:
            have = set(_member_ips(members))
        except ValueError:
            reasons.append(f"the {MEMBER_SET} set holds an address that is "
                           f"not a mesh address")
        if have is not None and have != want:
            missing = sorted(want - have)
            extra = sorted(have - want)
            parts = []
            if missing:
                parts.append("missing " + ", ".join(missing))
            if extra:
                parts.append("not members: " + ", ".join(extra))
            reasons.append(f"the {MEMBER_SET} set is not this cluster's "
                           f"members ({'; '.join(parts)})")
    elif not set_found:
        reasons.append(f"the {MEMBER_SET} set is missing")

    # What could not be read is kept apart from what was read and is
    # wrong: a table that is right in every respect, beside a unit state
    # nobody could read, is "unknown" (cannot tell whether it survives a
    # reboot), not "failed". Either way it is not "ok", so readiness still
    # fails closed.
    unread: list[str] = []
    if unit is None:
        unread.append(f"whether {FIREWALL_UNIT} is enabled could not be "
                      f"read")
    elif unit != "enabled":
        reasons.append(f"{FIREWALL_UNIT} is {unit}, not enabled: the "
                       f"firewall would not come back after a reboot")
    if nftables_service is None:
        unread.append("whether nftables.service is masked could not be "
                      "read")
    elif nftables_service != "masked":
        reasons.append(f"nftables.service is {nftables_service}, not "
                       f"masked: a start, reload or upgrade of it flushes "
                       f"every table, this one included")

    shown_members = tuple(sorted(have, key=ipaddress.IPv4Address)) \
        if have is not None else None
    state = "failed" if reasons else "unknown" if unread else "ok"
    return result(state, reasons + unread, shown_members,
                  sorted(set(admitted)))


# ---------------------------------------------------------------------------
# Listeners, read against the firewall
# ---------------------------------------------------------------------------

def admitted_from_public(protocol: str, port: int, *, mesh_port: int) -> bool:
    """Would the host firewall admit a NEW connection to this port from the
    public network? (Replies are a different matter: conntrack.)"""
    if protocol == "tcp":
        return port == SSH_PORT
    if protocol == "udp":
        return port in (mesh_port, DHCP_REPLY[1], DHCPV6_REPLY[1])
    return False


def listener_summary(audit: ListenerAudit | None, *,
                     mesh_port: int) -> dict:
    """What a node listens on, and which of those sockets the public
    network can reach through the firewall. Facts only: the audit being
    READ is what readiness needs; the firewall check is what confines."""
    if audit is None:
        return {"state": "unknown", "reason": "the listener audit did not "
                                              "run", "counts": None,
                "exposed": None, "reachable_from_public": None}
    if audit.state != "ok":
        return {"state": audit.state, "reason": audit.reason,
                "counts": None, "exposed": None,
                "reachable_from_public": None}
    counts: dict[str, int] = {}
    for item in audit.listeners:
        counts[item.exposure] = counts.get(item.exposure, 0) + 1
    exposed = []
    reachable = []
    for item in audit.exposed():
        entry = {
            "protocol": item.protocol, "address": item.address,
            "port": item.port, "device": item.device,
            "processes": ([name for name, _pid in item.processes]
                          if item.processes is not None else None),
            "admitted_from_public": admitted_from_public(
                item.protocol, item.port, mesh_port=mesh_port),
        }
        exposed.append(entry)
        if entry["admitted_from_public"]:
            reachable.append(entry)
    return {"state": "ok", "reason": None, "counts": counts,
            "exposed": exposed, "reachable_from_public": reachable}


__all__ = [
    "FIREWALL_FAMILY", "FIREWALL_TABLE", "MEMBER_SET", "FIREWALL_FILE",
    "MEMBERS_FILE", "FIREWALL_UNIT", "TAILSCALE_UDP_PORT", "SSH_PORT",
    "FirewallCheck", "boot_block", "check_firewall", "listener_summary",
    "members_update_command", "mesh_port_for", "render_members_file",
    "render_ruleset", "render_unit", "validate_port", "admitted_from_public",
    "parse_unit_states",
]
