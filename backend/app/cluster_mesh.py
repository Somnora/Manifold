"""Cluster mesh: the pure half of the private network between cluster nodes.

A multi-node cluster (Phase 118) needs its machines to talk to each other
for Ray, NCCL, Gloo and the torch rendezvous store. That traffic must ride
an authenticated, encrypted mesh, never the public internet. There are two
mesh modes:

- ``tailscale``: every node joins the user's tailnet and gets a 100.x
  address on ``tailscale0``.
- ``wireguard``: Manifold makes the keys itself, gives every node an
  address inside a private block reserved for that cluster, and writes a
  wg-quick config to each node naming exactly the other members as peers.

This module holds every DECISION about that mesh and none of the doing.
There is no SSH, no subprocess, no socket, no file and no logging in it:
each function takes data and returns data. The orchestrator owns the
connections: it runs commands on the nodes and hands their output here.
Keeping the decisions pure means the whole mesh logic is tested without a
GPU, a cloud account or a network.

What lives here, in order:

1. WireGuard keys. Private keys and preshared keys live in types whose
   repr and str never show them, which refuse to be pickled or copied, and
   whose errors never quote them.
2. Addressing. One /24 per cluster inside a private supernet chosen to
   miss known cloud, Docker and Tailscale ranges, plus a check of a node's
   own routes and addresses for overlap.
3. Mesh IP validation. A public address is never a mesh address, and
   "starts with 100." is not a test for Tailscale.
4. wg-quick config rendering: peers are the cluster's own members and no
   one else, and the same input always renders the same text.
5. Node hostnames that both Tailscale and Lambda accept.
6. Parsers for what the nodes report. Output that cannot be read is
   "unknown", never a default.
7. ``verify_mesh_connectivity``: the yes/no on "is this mesh proven to
   work", with the reasons when it is not.

What is deliberately NOT here: firewall rules, cloud-init, templates,
bringing a mesh up over SSH. Those depend on decisions about how the
network is confined that this module does not need to know.
"""

from __future__ import annotations

import base64
import binascii
import dataclasses
import hmac
import ipaddress
import json
import re
import secrets
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class MeshError(ValueError):
    """Every refusal in this module.

    A message says WHAT was wrong and, for a key, WHICH node it belonged
    to. It never quotes a key, because the value a caller passed as "a
    public key" may in fact be a private key put in the wrong place.
    """


class MeshKeyError(MeshError):
    """A key is malformed, of the wrong kind, or does not match."""


class MeshAddressRefused(MeshError):
    """An address may not be used as a mesh address."""


class MeshConfigError(MeshError):
    """A mesh plan is inconsistent: ranks, ranges, endpoints, settings."""


# ---------------------------------------------------------------------------
# Names and numbers shared by the whole mesh
# ---------------------------------------------------------------------------

MESH_MODES = ("tailscale", "wireguard")

# The interface each mode puts on a node. "wg-manifold" is 11 characters,
# inside the kernel's 15-character limit that wg-quick also enforces.
WG_INTERFACE = "wg-manifold"
TAILSCALE_INTERFACE = "tailscale0"

WG_CONFIG_DIR = "/etc/wireguard"
# wg-quick warns when its config is readable by others; it holds a key.
WG_CONFIG_FILE_MODE = 0o600

# WireGuard's conventional port. Each member may override its own.
DEFAULT_LISTEN_PORT = 51820
# The interval WireGuard's own docs suggest for keeping a NAT or firewall
# mapping open, so a peer that cannot be dialled can still be reached.
DEFAULT_PERSISTENT_KEEPALIVE = 25

# WireGuard's Reject-After-Time: a session whose last handshake is older
# than this can no longer carry data. A handshake younger than this is the
# protocol's own proof that the tunnel to that peer is live.
WG_REJECT_AFTER_SECONDS = 180


def interface_for_mode(mode: str) -> str:
    """The network interface a mesh mode puts on each node."""
    if mode == "wireguard":
        return WG_INTERFACE
    if mode == "tailscale":
        return TAILSCALE_INTERFACE
    raise MeshConfigError(
        f"unknown mesh mode; expected one of {', '.join(MESH_MODES)}")


def _is_int(value: object) -> bool:
    # bool is a subclass of int; True is not a rank or a port.
    return isinstance(value, int) and not isinstance(value, bool)


def _rank_label(rank: object) -> str:
    # Only a real rank is quoted back: whatever else a caller passed in
    # its place is not echoed into an error.
    return f"rank {rank}" if _is_int(rank) else "the given rank"


# ---------------------------------------------------------------------------
# 1. WireGuard keys
# ---------------------------------------------------------------------------
#
# A WireGuard key is 32 bytes written as standard base64: 44 characters,
# the last one "=". `wg genkey` takes 32 random bytes and "clamps" them
# (clears the low 3 bits of the first byte, clears the top bit and sets the
# next one of the last byte) so they are a valid Curve25519 scalar. A
# preshared key (`wg genpsk`) is 32 random bytes with no clamping. The
# public key is X25519(private key, base point 9).
#
# The `cryptography` library's X25519 already clamps at generation, but
# that is its backend's behaviour, not a promise. Clamping here as well is
# harmless and keeps the keys right whatever the backend does.

WG_KEY_BYTES = 32
WG_KEY_BASE64_LENGTH = 44

PRIVATE_KEY = "private key"
PRESHARED_KEY = "preshared key"


def _decode_wireguard_key(text: object, what: str) -> bytes:
    """32 raw bytes from WireGuard's base64, or MeshKeyError.

    Strict: exactly 44 characters, standard alphabet, and canonical (the
    padding bits are zero), which is what `wg` itself requires. The value
    is never quoted, and no decoding exception is chained onto the error.
    """
    raw = b""
    if isinstance(text, str) and len(text) == WG_KEY_BASE64_LENGTH:
        try:
            raw = base64.b64decode(text.encode("ascii"), validate=True)
        except (binascii.Error, ValueError, UnicodeEncodeError):
            raw = b""
        if (len(raw) != WG_KEY_BYTES
                or base64.standard_b64encode(raw).decode("ascii") != text):
            raw = b""
    if not raw:
        raise MeshKeyError(
            f"{what} is not a WireGuard key (base64 of 32 bytes, "
            f"{WG_KEY_BASE64_LENGTH} characters)")
    return raw


def _encode_wireguard_key(raw: bytes) -> str:
    return base64.standard_b64encode(raw).decode("ascii")


def _clamp(raw: bytes) -> bytes:
    """Curve25519 clamping, exactly as `wg genkey` does it."""
    scalar = bytearray(raw)
    scalar[0] &= 248
    scalar[31] = (scalar[31] & 127) | 64
    return bytes(scalar)


def is_wireguard_key(text: object) -> bool:
    """True when `text` is a well-formed WireGuard key (any kind)."""
    try:
        _decode_wireguard_key(text, "value")
    except MeshKeyError:
        return False
    return True


class WireGuardSecret:
    """One WireGuard secret: a node's private key or a pair's preshared key.

    The value is reachable only through ``reveal()``, which the config
    renderer calls and nothing else needs to. repr, str and format show
    the kind and "redacted"; pickling and copying are refused so a secret
    cannot slip into a cache, a database row or a deep-copied report.
    """

    __slots__ = ("_kind", "_value")

    def __init__(self, value: str, *, kind: str):
        if kind not in (PRIVATE_KEY, PRESHARED_KEY):
            raise MeshKeyError("a WireGuard secret is a private key or a "
                               "preshared key")
        _decode_wireguard_key(value, f"the {kind}")
        object.__setattr__(self, "_kind", kind)
        object.__setattr__(self, "_value", value)

    @property
    def kind(self) -> str:
        return self._kind

    def reveal(self) -> str:
        """The base64 value. For writing it into a config, nothing else."""
        return self._value

    def __setattr__(self, name, value):
        raise AttributeError("a WireGuard secret is read-only")

    def __repr__(self) -> str:
        return f"<WireGuard {self._kind}: redacted>"

    __str__ = __repr__

    def __format__(self, format_spec: str) -> str:
        return repr(self)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WireGuardSecret):
            return NotImplemented
        return (self._kind == other._kind
                and hmac.compare_digest(self._value, other._value))

    __hash__ = None  # type: ignore[assignment]

    def __reduce_ex__(self, protocol):
        raise TypeError("WireGuard secrets cannot be pickled or copied; "
                        "they live in memory only")


def derive_public_key(private_key: WireGuardSecret | str) -> str:
    """The public key for a private key, as `wg pubkey` computes it.

    The private key is clamped first (wg pubkey and RFC 7748 both do), so
    an unclamped scalar yields the same public key as its clamped form.
    """
    if isinstance(private_key, WireGuardSecret):
        if private_key.kind != PRIVATE_KEY:
            raise MeshKeyError("a preshared key has no public key")
        text = private_key.reveal()
    else:
        text = private_key
    raw = _clamp(_decode_wireguard_key(text, "the private key"))
    public = X25519PrivateKey.from_private_bytes(raw).public_key()
    return _encode_wireguard_key(public.public_bytes_raw())


class WireGuardKeyPair:
    """A node's key pair. The public key is shown; the private key is not."""

    __slots__ = ("_public_key", "_private_key")

    def __init__(self, private_key: WireGuardSecret):
        if (not isinstance(private_key, WireGuardSecret)
                or private_key.kind != PRIVATE_KEY):
            raise MeshKeyError("a key pair is built from a private key")
        object.__setattr__(self, "_private_key", private_key)
        object.__setattr__(self, "_public_key",
                           derive_public_key(private_key))

    @property
    def public_key(self) -> str:
        return self._public_key

    @property
    def private_key(self) -> WireGuardSecret:
        return self._private_key

    def __setattr__(self, name, value):
        raise AttributeError("a WireGuard key pair is read-only")

    def __repr__(self) -> str:
        return (f"WireGuardKeyPair(public_key={self._public_key!r}, "
                f"private_key=<redacted>)")

    __str__ = __repr__

    def __format__(self, format_spec: str) -> str:
        return repr(self)

    def __reduce_ex__(self, protocol):
        raise TypeError("WireGuard key pairs cannot be pickled or copied; "
                        "they live in memory only")


def generate_keypair() -> WireGuardKeyPair:
    """A fresh node key pair, the equivalent of `wg genkey | wg pubkey`."""
    raw = X25519PrivateKey.generate().private_bytes_raw()
    secret = WireGuardSecret(_encode_wireguard_key(_clamp(raw)),
                             kind=PRIVATE_KEY)
    return WireGuardKeyPair(secret)


def generate_preshared_key() -> WireGuardSecret:
    """A fresh preshared key, the equivalent of `wg genpsk` (no clamping)."""
    return WireGuardSecret(
        _encode_wireguard_key(secrets.token_bytes(WG_KEY_BYTES)),
        kind=PRESHARED_KEY)


def _pair(rank_a: int, rank_b: int) -> tuple[int, int]:
    return (rank_a, rank_b) if rank_a < rank_b else (rank_b, rank_a)


class ClusterMeshKeys:
    """Every key one cluster's WireGuard mesh needs.

    One key pair per rank, and one preshared key per unordered pair of
    ranks (both ends of a tunnel must hold the same one). The preshared key
    adds a symmetric layer to each tunnel, so traffic recorded today stays
    sealed even if Curve25519 is broken later.

    Made on the backend and held in memory; the repr shows ranks and
    public keys only.
    """

    __slots__ = ("_keypairs", "_preshared")

    def __init__(self, keypairs: Mapping[int, WireGuardKeyPair],
                 preshared: Mapping[tuple[int, int], WireGuardSecret]):
        if not isinstance(keypairs, Mapping) or len(keypairs) < 2:
            raise MeshKeyError("a mesh needs key pairs for at least two "
                               "ranks")
        pairs: dict[int, WireGuardKeyPair] = {}
        for rank, keypair in keypairs.items():
            if not _is_int(rank) or rank < 0:
                raise MeshKeyError("ranks are whole numbers from 0")
            if not isinstance(keypair, WireGuardKeyPair):
                raise MeshKeyError(f"rank {rank} has no key pair")
            pairs[rank] = keypair
        ranks = sorted(pairs)
        seen: dict[str, int] = {}
        for rank in ranks:
            public = pairs[rank].public_key
            if public in seen:
                raise MeshKeyError(
                    f"ranks {seen[public]} and {rank} share a key pair")
            seen[public] = rank

        wanted = {(a, b) for i, a in enumerate(ranks) for b in ranks[i + 1:]}
        if not isinstance(preshared, Mapping):
            raise MeshKeyError("preshared keys are indexed by a pair of ranks")
        psks: dict[tuple[int, int], WireGuardSecret] = {}
        for key, secret in preshared.items():
            if (not isinstance(key, tuple) or len(key) != 2
                    or not all(_is_int(r) for r in key)):
                raise MeshKeyError("preshared keys are indexed by a pair "
                                   "of ranks")
            pair = _pair(*key)
            if pair not in wanted:
                raise MeshKeyError(
                    f"a preshared key names ranks {pair[0]} and {pair[1]}, "
                    f"which are not two different members")
            if (not isinstance(secret, WireGuardSecret)
                    or secret.kind != PRESHARED_KEY):
                raise MeshKeyError(
                    f"ranks {pair[0]} and {pair[1]} have no preshared key")
            if pair in psks:
                raise MeshKeyError(
                    f"ranks {pair[0]} and {pair[1]} have two preshared keys")
            psks[pair] = secret
        missing = sorted(wanted - set(psks))
        if missing:
            a, b = missing[0]
            raise MeshKeyError(f"ranks {a} and {b} have no preshared key")
        object.__setattr__(self, "_keypairs", pairs)
        object.__setattr__(self, "_preshared", psks)

    @classmethod
    def generate(cls, ranks: Iterable[int]) -> "ClusterMeshKeys":
        """Fresh keys for these ranks (at least two, no repeats)."""
        rank_list = list(ranks)
        if not all(_is_int(r) and r >= 0 for r in rank_list):
            raise MeshKeyError("ranks are whole numbers from 0")
        if len(set(rank_list)) != len(rank_list):
            raise MeshKeyError("each rank may appear once")
        ordered = sorted(rank_list)
        keypairs = {rank: generate_keypair() for rank in ordered}
        preshared = {(a, b): generate_preshared_key()
                     for i, a in enumerate(ordered) for b in ordered[i + 1:]}
        return cls(keypairs, preshared)

    @property
    def ranks(self) -> tuple[int, ...]:
        return tuple(sorted(self._keypairs))

    def _keypair(self, rank: int) -> WireGuardKeyPair:
        try:
            return self._keypairs[rank]
        except (KeyError, TypeError):
            raise MeshKeyError(f"{_rank_label(rank)} is not in this "
                               f"mesh") from None

    def public_key(self, rank: int) -> str:
        return self._keypair(rank).public_key

    def public_keys(self) -> dict[int, str]:
        return {rank: self._keypairs[rank].public_key for rank in self.ranks}

    def private_key(self, rank: int) -> WireGuardSecret:
        return self._keypair(rank).private_key

    def preshared_key(self, rank_a: int, rank_b: int) -> WireGuardSecret:
        self._keypair(rank_a)
        self._keypair(rank_b)
        if rank_a == rank_b:
            raise MeshKeyError("a node has no preshared key with itself")
        return self._preshared[_pair(rank_a, rank_b)]

    def peer_preshared_keys(self, rank: int) -> dict[int, WireGuardSecret]:
        """rank's preshared key with every other member, by peer rank."""
        self._keypair(rank)
        return {other: self._preshared[_pair(rank, other)]
                for other in self.ranks if other != rank}

    def __setattr__(self, name, value):
        raise AttributeError("cluster mesh keys are read-only")

    def __repr__(self) -> str:
        return (f"ClusterMeshKeys(ranks={list(self.ranks)}, "
                f"public_keys={self.public_keys()}, secrets=<redacted>)")

    __str__ = __repr__

    def __format__(self, format_spec: str) -> str:
        return repr(self)

    def __reduce_ex__(self, protocol):
        raise TypeError("cluster mesh keys cannot be pickled or copied; "
                        "they live in memory only")


# ---------------------------------------------------------------------------
# 2. Addressing
# ---------------------------------------------------------------------------
#
# Each cluster gets one /24 inside a private "supernet". A node's address is
# the block's network address + rank + 1, so the head (rank 0) is .1.
#
# The brief proposed 10.200.<n>.0/24. That collides with Google Cloud: an
# auto-mode VPC (the default network, where Manifold's GCP nodes land)
# gives each region a /20 inside 10.128.0.0/9, and europe-west9 is
# 10.200.0.0/20. A mesh route over a real subnet would hijack the node's
# own provider traffic. The default below sits in 10.0.0.0/9, away from
# every range we know a node can carry:
#
#   10.128.0.0/9    GCP auto-mode subnets (and default-allow-internal)
#   100.64.0.0/10   Tailscale / carrier-grade NAT
#   172.17.0.0/16   Docker's default bridge (other Docker pools: 172.18-31,
#                   192.168 are caught by the per-node overlap check)
#   169.254.0.0/16  link-local, including the cloud metadata service
#   10.96.0.0/12    Kubernetes' default service range (not refused, just
#                   avoided by the default)
#   10.0.x.x        the low blocks clouds and VPNs reach for first (Lambda's
#                   API example private IP is 10.0.2.100)
#
# No default can be proven safe for every provider network, so the per-node
# overlap check below is the real guard: a later stage reads each node's
# routes and addresses and refuses, truthfully, when they meet the block.

DEFAULT_MESH_SUPERNET = "10.77.0.0/16"
MESH_PREFIXLEN = 24
# A /24 has 256 addresses: .0 is the network, .255 the broadcast address,
# so ranks 0..253 map to .1 .. .254.
MAX_MESH_RANK = 253

TAILSCALE_RANGE = ipaddress.IPv4Network("100.64.0.0/10")

_PRIVATE_RANGES = (
    ipaddress.IPv4Network("10.0.0.0/8"),
    ipaddress.IPv4Network("172.16.0.0/12"),
    ipaddress.IPv4Network("192.168.0.0/16"),
)

# A mesh block may never overlap these, whatever the configuration says.
RESERVED_RANGES = (
    (ipaddress.IPv4Network("10.128.0.0/9"),
     "Google Cloud's auto-mode VPC subnets"),
    (ipaddress.IPv4Network("100.64.0.0/10"),
     "Tailscale and carrier-grade NAT (RFC 6598)"),
    (ipaddress.IPv4Network("172.17.0.0/16"), "Docker's default bridge"),
    (ipaddress.IPv4Network("169.254.0.0/16"),
     "link-local addresses, including cloud metadata"),
)


def _ipv4_network(text: object, what: str) -> ipaddress.IPv4Network:
    if not isinstance(text, str):
        raise MeshConfigError(f"{what} must be an IPv4 CIDR such as "
                              f"10.77.0.0/16")
    try:
        net = ipaddress.ip_network(text, strict=True)
    except ValueError:
        raise MeshConfigError(
            f"{what} must be an IPv4 network in CIDR form with no host "
            f"bits set, such as 10.77.0.0/16") from None
    if not isinstance(net, ipaddress.IPv4Network):
        raise MeshConfigError(f"{what} must be IPv4")
    return net


def _check_private_block(net: ipaddress.IPv4Network, what: str) -> None:
    if not any(net.subnet_of(p) for p in _PRIVATE_RANGES):
        raise MeshConfigError(
            f"{what} {net} is not inside the private ranges 10.0.0.0/8, "
            f"172.16.0.0/12 or 192.168.0.0/16")
    for reserved, label in RESERVED_RANGES:
        if net.overlaps(reserved):
            raise MeshConfigError(
                f"{what} {net} overlaps {reserved} ({label})")


def validate_mesh_supernet(supernet: str) -> ipaddress.IPv4Network:
    """The range clusters take their /24 blocks from, or MeshConfigError."""
    net = _ipv4_network(supernet, "the mesh supernet")
    if not 8 <= net.prefixlen <= MESH_PREFIXLEN:
        raise MeshConfigError(
            f"the mesh supernet must be between /8 and /{MESH_PREFIXLEN} "
            f"so it holds at least one cluster block")
    _check_private_block(net, "the mesh supernet")
    return net


def validate_mesh_cidr(mesh_cidr: str, *,
                       supernet: str | None = None) -> ipaddress.IPv4Network:
    """One cluster's block: a private /24 outside the reserved ranges.

    With `supernet`, the block must also lie inside it.
    """
    net = _ipv4_network(mesh_cidr, "the cluster's mesh range")
    if net.prefixlen != MESH_PREFIXLEN:
        raise MeshConfigError(
            f"a cluster's mesh range is a /{MESH_PREFIXLEN}")
    _check_private_block(net, "the cluster's mesh range")
    if supernet is not None:
        parent = validate_mesh_supernet(supernet)
        if not net.subnet_of(parent):
            raise MeshConfigError(
                f"the cluster's mesh range {net} is outside the mesh "
                f"supernet {parent}")
    return net


def allocate_mesh_cidr(in_use: Iterable[str], *,
                       supernet: str = DEFAULT_MESH_SUPERNET,
                       avoid: Iterable[str] = ()) -> str:
    """The first free /24 in the supernet, scanning upward.

    `in_use` are the blocks other live clusters hold (from the database).
    `avoid` are networks found on the nodes themselves (the overlaps a
    `check_mesh_overlap` report names); a block touching either is
    skipped. Deterministic: the same inputs always give the same block.
    Every input must parse, because a value we cannot read might be the
    very block we are about to hand out twice.
    """
    parent = validate_mesh_supernet(supernet)
    taken: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for label, values in (("a mesh range in use", in_use),
                          ("a network to avoid", avoid)):
        for value in values:
            if not isinstance(value, str):
                raise MeshConfigError(f"{label} is not a CIDR string")
            try:
                taken.append(ipaddress.ip_network(value, strict=False))
            except ValueError:
                raise MeshConfigError(
                    f"{label} could not be read as a network, so the "
                    f"free ranges cannot be known") from None
    taken4 = [n for n in taken if isinstance(n, ipaddress.IPv4Network)]
    for block in parent.subnets(new_prefix=MESH_PREFIXLEN):
        if not any(block.overlaps(t) for t in taken4):
            return str(block)
    raise MeshConfigError(
        f"no free /{MESH_PREFIXLEN} is left in the mesh supernet {parent}")


def mesh_address(mesh_cidr: str, rank: int) -> str:
    """The mesh address of `rank` in the block: network + rank + 1."""
    net = validate_mesh_cidr(mesh_cidr)
    if not _is_int(rank) or not 0 <= rank <= MAX_MESH_RANK:
        raise MeshConfigError(
            f"a rank in a /{MESH_PREFIXLEN} mesh is 0 to {MAX_MESH_RANK}")
    return str(net.network_address + rank + 1)


@dataclass(frozen=True)
class MeshOverlap:
    """One existing route or address on a node that meets the mesh block."""
    source: str                 # "route" | "address"
    network: str                # the existing network, normalised
    device: str | None          # the interface it is on, when reported
    relation: str               # "contains_mesh" | "inside_mesh"


@dataclass(frozen=True)
class MeshOverlapReport:
    """Whether a node's own routes and addresses leave the block free.

    state: "clear"   both listings were read and nothing meets the block;
           "overlap" something on the node already uses part of it;
           "unknown" a listing was missing or could not be read in full.
    """
    state: str
    mesh_cidr: str
    overlaps: tuple[MeshOverlap, ...] = ()
    reason: str | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _json_object_list(text: object) -> list[dict] | None:
    """A JSON array of objects, or None (absent, empty, garbage)."""
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, list) or not all(isinstance(x, dict)
                                             for x in data):
        return None
    return data


def _relation(existing, mesh: ipaddress.IPv4Network) -> str:
    return "inside_mesh" if existing.subnet_of(mesh) else "contains_mesh"


def check_mesh_overlap(mesh_cidr: str, *, ip_route_json: str | None,
                       ip_addr_json: str | None,
                       mesh_interface: str = WG_INTERFACE
                       ) -> MeshOverlapReport:
    """Does anything on this node already use part of the mesh block?

    Inputs are the node's own `ip -j route` and `ip -j addr` output. The
    default route is not an overlap (the mesh's more specific route wins
    for mesh traffic and takes nothing the default route was promised).
    Every other route or address that meets the block is reported, both
    one inside it (two meanings for the same address) and one around it
    (the mesh would steal part of a network the node uses). Routes and
    addresses that are the mesh's own, on the mesh interface inside the
    block, are ignored, so the check can be repeated after bring-up.
    """
    mesh = validate_mesh_cidr(mesh_cidr)
    routes = _json_object_list(ip_route_json)
    links = _json_object_list(ip_addr_json)
    if routes is None:
        return MeshOverlapReport(
            "unknown", str(mesh),
            reason="the node's route table (ip -j route) was not readable")
    if links is None:
        return MeshOverlapReport(
            "unknown", str(mesh),
            reason="the node's addresses (ip -j addr) were not readable")

    found: list[MeshOverlap] = []
    for route in routes:
        dst = route.get("dst")
        dev = route.get("dev")
        if not isinstance(dst, str) or (dev is not None
                                        and not isinstance(dev, str)):
            return MeshOverlapReport(
                "unknown", str(mesh),
                reason="a route on the node had no readable destination")
        if dst == "default":
            continue
        try:
            net = ipaddress.ip_network(dst, strict=False)
        except ValueError:
            return MeshOverlapReport(
                "unknown", str(mesh),
                reason="a route on the node had no readable destination")
        if not isinstance(net, ipaddress.IPv4Network) or net.prefixlen == 0:
            continue
        if not net.overlaps(mesh):
            continue
        if dev == mesh_interface and net.subnet_of(mesh):
            continue  # the mesh's own route
        found.append(MeshOverlap("route", str(net), dev,
                                 _relation(net, mesh)))

    for link in links:
        name = link.get("ifname")
        infos = link.get("addr_info", [])
        if not isinstance(name, str) or not isinstance(infos, list):
            return MeshOverlapReport(
                "unknown", str(mesh),
                reason="an interface on the node could not be read")
        for info in infos:
            if not isinstance(info, dict):
                return MeshOverlapReport(
                    "unknown", str(mesh),
                    reason="an address on the node could not be read")
            if info.get("family") != "inet":
                continue
            local, prefix = info.get("local"), info.get("prefixlen")
            if not isinstance(local, str) or not _is_int(prefix):
                return MeshOverlapReport(
                    "unknown", str(mesh),
                    reason="an address on the node could not be read")
            try:
                net = ipaddress.IPv4Network(f"{local}/{prefix}",
                                            strict=False)
            except ValueError:
                return MeshOverlapReport(
                    "unknown", str(mesh),
                    reason="an address on the node could not be read")
            if not net.overlaps(mesh):
                continue
            if name == mesh_interface and net.subnet_of(mesh):
                continue  # the mesh's own address
            found.append(MeshOverlap("address", str(net), name,
                                     _relation(net, mesh)))

    if found:
        unique = tuple(dict.fromkeys(found))
        return MeshOverlapReport(
            "overlap", str(mesh), unique,
            reason=f"{len(unique)} existing route(s) or address(es) on the "
                   f"node meet {mesh}")
    return MeshOverlapReport("clear", str(mesh))


# ---------------------------------------------------------------------------
# 3. Mesh IP validation
# ---------------------------------------------------------------------------
#
# Every later stage that hands an address to Ray, vLLM, SGLang or torchrun
# as "the head's mesh IP" goes through here. A public address there would
# put the rendezvous on the internet, so the rule is the narrowest one that
# works:
#
# - wireguard: inside THIS cluster's block (and not its network or
#   broadcast address);
# - tailscale: inside 100.64.0.0/10 AND equal to the tailnet IP that node
#   itself reported. "Starts with 100." is wrong: 100.0.0.0-100.63.255.255
#   and 100.128.0.0-100.255.255.255 are ordinary public internet space.
#
# Loopback, unspecified, link-local, multicast, reserved and every global
# address are refused in both modes. Mesh addresses are IPv4 by design.

@dataclass(frozen=True)
class MeshIpCheck:
    accepted: bool
    address: str | None   # normalised, when the input was an address
    reason: str


def _refuse(address: str | None, reason: str) -> MeshIpCheck:
    return MeshIpCheck(False, address, reason)


def check_mesh_ip(address: object, *, mode: str,
                  mesh_cidr: str | None = None,
                  reported_tailnet_ip: str | None = None,
                  rank: int | None = None) -> MeshIpCheck:
    """May `address` be used as a mesh address? Never raises on bad data.

    wireguard needs `mesh_cidr`; with `rank` the address must also be that
    rank's own address. tailscale needs `reported_tailnet_ip`, the
    address the node itself printed for `tailscale ip -4`.
    """
    if mode not in MESH_MODES:
        return _refuse(None, f"unknown mesh mode; expected one of "
                             f"{', '.join(MESH_MODES)}")
    if not isinstance(address, str):
        return _refuse(None, "no address was given")
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return _refuse(None, "not an IP address")
    shown = str(ip)
    if not isinstance(ip, ipaddress.IPv4Address):
        return _refuse(shown, "mesh addresses are IPv4")
    for test, label in ((ip.is_unspecified, "the unspecified address"),
                        (ip.is_loopback, "a loopback address"),
                        (ip.is_link_local, "a link-local address"),
                        (ip.is_multicast, "a multicast address"),
                        (ip.is_reserved, "a reserved address")):
        if test:
            return _refuse(shown, f"{shown} is {label}")

    if mode == "tailscale":
        if ip not in TAILSCALE_RANGE:
            if ip.is_global:
                return _refuse(shown, f"{shown} is a public address, not a "
                                      f"tailnet address (100.64.0.0/10)")
            return _refuse(shown, f"{shown} is not a tailnet address "
                                  f"(100.64.0.0/10)")
        if reported_tailnet_ip is None:
            return _refuse(shown, "the node has not reported its tailnet "
                                  "IP, so this one cannot be confirmed")
        try:
            reported = ipaddress.ip_address(reported_tailnet_ip)
        except ValueError:
            return _refuse(shown, "the node's reported tailnet IP is not "
                                  "an address")
        if reported != ip:
            return _refuse(shown, f"{shown} is not the tailnet IP the node "
                                  f"reported ({reported})")
        return MeshIpCheck(True, shown, "the node's own tailnet IP")

    # wireguard
    if ip.is_global:
        return _refuse(shown, f"{shown} is a public address")
    if mesh_cidr is None:
        return _refuse(shown, "no mesh range was given to check against")
    try:
        net = validate_mesh_cidr(mesh_cidr)
    except MeshConfigError as exc:
        return _refuse(shown, str(exc))
    if ip not in net:
        return _refuse(shown, f"{shown} is outside this cluster's mesh "
                              f"range {net}")
    if ip in (net.network_address, net.broadcast_address):
        return _refuse(shown, f"{shown} is the network or broadcast address "
                              f"of {net}")
    if rank is not None:
        try:
            expected = mesh_address(str(net), rank)
        except MeshConfigError as exc:
            return _refuse(shown, str(exc))
        if shown != expected:
            return _refuse(shown, f"{shown} is not rank {rank}'s mesh "
                                  f"address ({expected})")
    return MeshIpCheck(True, shown, f"inside this cluster's mesh range {net}")


def require_mesh_ip(address: object, **kwargs) -> str:
    """The normalised address when `check_mesh_ip` accepts it; otherwise
    MeshAddressRefused with the reason. Use the RETURNED value."""
    check = check_mesh_ip(address, **kwargs)
    if not check.accepted:
        raise MeshAddressRefused(check.reason)
    return check.address  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 4. wg-quick config rendering
# ---------------------------------------------------------------------------

_IFNAME_RE = re.compile(r"^[A-Za-z0-9_=+.-]{1,15}$")
_DNS_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_DNS_NAME_RE = re.compile(rf"^(?=.{{1,253}}$)(?:{_DNS_LABEL}\.)*{_DNS_LABEL}$")


def validate_interface_name(name: object) -> str:
    if not isinstance(name, str) or not _IFNAME_RE.match(name):
        raise MeshConfigError(
            "an interface name is 1-15 characters of letters, digits and "
            "_=+.-")
    return name


def wg_config_path(interface: str = WG_INTERFACE) -> str:
    """Where wg-quick looks for the interface's config."""
    return f"{WG_CONFIG_DIR}/{validate_interface_name(interface)}.conf"


def _endpoint_host(host: object, mesh: ipaddress.IPv4Network,
                   rank: int) -> str:
    """An endpoint host that wg can dial and that cannot break the file.

    An IP literal or a DNS name. Anything else, including any whitespace
    or a newline that could smuggle an extra [Peer] into the config, is
    refused. An endpoint inside the mesh block would route the tunnel
    through itself.
    """
    if not isinstance(host, str) or not host:
        raise MeshConfigError(f"rank {rank} has no endpoint host")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        ip = None
    if ip is not None:
        if getattr(ip, "scope_id", None):
            raise MeshConfigError(
                f"rank {rank}'s endpoint carries an interface scope")
        if (ip.is_unspecified or ip.is_loopback or ip.is_link_local
                or ip.is_multicast):
            raise MeshConfigError(
                f"rank {rank}'s endpoint {ip} cannot reach another machine")
        if isinstance(ip, ipaddress.IPv4Address) and ip in mesh:
            raise MeshConfigError(
                f"rank {rank}'s endpoint {ip} is inside the mesh range; "
                f"the tunnel would route through itself")
        return str(ip)
    if not _DNS_NAME_RE.match(host) or host.rsplit(".", 1)[-1].isdigit():
        raise MeshConfigError(
            f"rank {rank}'s endpoint host is neither an IP address nor a "
            f"DNS name")
    return host.lower()


@dataclass(frozen=True)
class MeshMember:
    """What every other node needs to know about one member. No secrets.

    endpoint_host is the underlay address peers dial (public or provider
    private, as the caller decides); listen_port is this member's
    WireGuard UDP port and the port peers dial.
    """
    rank: int
    mesh_ip: str
    public_key: str
    endpoint_host: str
    listen_port: int = DEFAULT_LISTEN_PORT

    @property
    def endpoint(self) -> str:
        host = self.endpoint_host
        if ":" in host:  # IPv6 literal
            host = f"[{host}]"
        return f"{host}:{self.listen_port}"


class WgQuickConfig:
    """A rendered wg-quick config for one node.

    The text holds that node's private key and its preshared keys, so it
    is reachable only through ``reveal()`` (to write it, mode 0600, to
    ``wg_config_path()`` on that node). ``summary`` is the same config with
    no secret in it, for audit rows and logs.
    """

    __slots__ = ("_text", "_summary")

    def __init__(self, text: str, summary: dict):
        object.__setattr__(self, "_text", text)
        object.__setattr__(self, "_summary", summary)

    def reveal(self) -> str:
        return self._text

    @property
    def summary(self) -> dict:
        # A fresh copy each time: callers may annotate it freely.
        return json.loads(json.dumps(self._summary))

    @property
    def rank(self) -> int:
        return self._summary["rank"]

    def __setattr__(self, name, value):
        raise AttributeError("a rendered config is read-only")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WgQuickConfig):
            return NotImplemented
        return hmac.compare_digest(self._text.encode(), other._text.encode())

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        s = self._summary
        return (f"<wg-quick config for rank {s['rank']} on {s['interface']}: "
                f"{len(s['peers'])} peer(s), keys redacted>")

    __str__ = __repr__

    def __format__(self, format_spec: str) -> str:
        return repr(self)

    def __reduce_ex__(self, protocol):
        raise TypeError("a rendered WireGuard config holds keys; it cannot "
                        "be pickled or copied")


def _validated_members(members: Sequence[MeshMember],
                       mesh: ipaddress.IPv4Network) -> dict[int, MeshMember]:
    if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
        raise MeshConfigError("members must be a list of MeshMember")
    if len(members) < 2:
        raise MeshConfigError("a mesh needs at least two members")
    by_rank: dict[int, MeshMember] = {}
    keys: dict[str, int] = {}
    for member in members:
        if not isinstance(member, MeshMember):
            raise MeshConfigError("members must be a list of MeshMember")
        rank = member.rank
        if not _is_int(rank) or not 0 <= rank <= MAX_MESH_RANK:
            raise MeshConfigError(
                f"a rank in a /{MESH_PREFIXLEN} mesh is 0 to {MAX_MESH_RANK}")
        if rank in by_rank:
            raise MeshConfigError(f"rank {rank} appears twice")
        expected_ip = mesh_address(str(mesh), rank)
        if member.mesh_ip != expected_ip:
            raise MeshConfigError(
                f"rank {rank}'s mesh address must be {expected_ip}")
        _decode_wireguard_key(member.public_key, f"rank {rank}'s public key")
        if member.public_key in keys:
            raise MeshConfigError(
                f"ranks {keys[member.public_key]} and {rank} have the same "
                f"public key")
        keys[member.public_key] = rank
        if (not _is_int(member.listen_port)
                or not 1 <= member.listen_port <= 65535):
            raise MeshConfigError(f"rank {rank}'s listen port must be 1-65535")
        normalised = _endpoint_host(member.endpoint_host, mesh, rank)
        if normalised != member.endpoint_host:
            member = dataclasses.replace(member, endpoint_host=normalised)
        by_rank[rank] = member
    return by_rank


def render_wg_quick_config(members: Sequence[MeshMember], *, rank: int,
                           private_key: WireGuardSecret,
                           preshared_keys: Mapping[int, WireGuardSecret],
                           mesh_cidr: str,
                           interface: str = WG_INTERFACE,
                           persistent_keepalive: int | None =
                           DEFAULT_PERSISTENT_KEEPALIVE,
                           mtu: int | None = None) -> WgQuickConfig:
    """The wg-quick config for the node at `rank`.

    One [Peer] per OTHER member, in rank order, each allowed exactly that
    member's /32. Peers come from `members` and nowhere else, so the file
    can name no one outside the cluster. `preshared_keys` maps each peer
    rank to the key this node shares with it, and must name exactly the
    other members.

    Choices (see DECISIONS.md, Phase 118 mesh module):
    - Address is this node's address with the block's /24. The kernel then
      routes the whole block into the tunnel, where WireGuard drops any
      packet for an address that is not a member: traffic to a mesh
      address can never fall through to the public route in clear text.
    - Table is left at wg-quick's default (auto); the /24 route above
      already covers every peer, and no AllowedIPs is ever a default route.
    - MTU is left out unless given, so wg-quick sets it from the underlay
      (the route MTU to the peers, minus 80).
    """
    mesh = validate_mesh_cidr(mesh_cidr)
    interface = validate_interface_name(interface)
    by_rank = _validated_members(members, mesh)
    if not _is_int(rank) or rank not in by_rank:
        raise MeshConfigError(f"{_rank_label(rank)} is not a member of this "
                              f"mesh")
    if (not isinstance(private_key, WireGuardSecret)
            or private_key.kind != PRIVATE_KEY):
        raise MeshKeyError(f"rank {rank}'s private key was not given as a "
                           f"WireGuard private key")
    me = by_rank[rank]
    if not hmac.compare_digest(derive_public_key(private_key),
                               me.public_key):
        raise MeshKeyError(
            f"rank {rank}'s private key does not match rank {rank}'s public "
            f"key in the member list")

    peers = [by_rank[r] for r in sorted(by_rank) if r != rank]
    if not isinstance(preshared_keys, Mapping):
        raise MeshKeyError("preshared keys must map peer rank to key")
    given = set(preshared_keys)
    wanted = {p.rank for p in peers}
    if given - wanted:
        # Peers are the members and no one else: a key for anyone outside
        # the list means the caller's idea of the mesh is not this one.
        raise MeshConfigError(
            "a preshared key was given for a rank that is not one of this "
            "node's peers")
    if wanted - given:
        raise MeshKeyError(
            f"rank {rank} has no preshared key for rank(s) "
            f"{', '.join(str(r) for r in sorted(wanted - given))}")
    for peer in peers:
        psk = preshared_keys[peer.rank]
        if not isinstance(psk, WireGuardSecret) or psk.kind != PRESHARED_KEY:
            raise MeshKeyError(
                f"the key for ranks {rank} and {peer.rank} was not given as "
                f"a WireGuard preshared key")

    # A guard against a swapped argument: a secret written where a public
    # key belongs would be copied into every other node's config.
    secret_values = [private_key.reveal()] + [
        preshared_keys[p.rank].reveal() for p in peers]
    for member in by_rank.values():
        for value in secret_values:
            if hmac.compare_digest(member.public_key, value):
                raise MeshKeyError(
                    f"rank {member.rank}'s public key is one of the secret "
                    f"keys; refusing to write a secret into a peer entry")

    if persistent_keepalive is not None and (
            not _is_int(persistent_keepalive)
            or not 1 <= persistent_keepalive <= 65535):
        raise MeshConfigError("PersistentKeepalive must be 1-65535 seconds "
                              "or omitted")
    if mtu is not None and (not _is_int(mtu) or not 1280 <= mtu <= 9000):
        raise MeshConfigError("MTU must be 1280-9000 or omitted")

    lines = [
        f"# Manifold cluster mesh: rank {rank}, {len(by_rank)} members.",
        "# Written by Manifold; local edits are overwritten.",
        "[Interface]",
        f"PrivateKey = {private_key.reveal()}",
        f"Address = {me.mesh_ip}/{mesh.prefixlen}",
        f"ListenPort = {me.listen_port}",
    ]
    if mtu is not None:
        lines.append(f"MTU = {mtu}")
    summary_peers = []
    for peer in peers:
        lines += [
            "",
            f"# rank {peer.rank}",
            "[Peer]",
            f"PublicKey = {peer.public_key}",
            f"PresharedKey = {preshared_keys[peer.rank].reveal()}",
            f"AllowedIPs = {peer.mesh_ip}/32",
            f"Endpoint = {peer.endpoint}",
        ]
        if persistent_keepalive is not None:
            lines.append(f"PersistentKeepalive = {persistent_keepalive}")
        summary_peers.append({
            "rank": peer.rank,
            "public_key": peer.public_key,
            "allowed_ips": [f"{peer.mesh_ip}/32"],
            "endpoint": peer.endpoint,
            "persistent_keepalive": persistent_keepalive,
            "preshared_key": True,
        })
    text = "\n".join(lines) + "\n"
    summary = {
        "rank": rank,
        "interface": interface,
        "path": wg_config_path(interface),
        "file_mode": f"{WG_CONFIG_FILE_MODE:04o}",
        "public_key": me.public_key,
        "address": f"{me.mesh_ip}/{mesh.prefixlen}",
        "listen_port": me.listen_port,
        "mtu": mtu,
        "peers": summary_peers,
    }
    return WgQuickConfig(text, summary)


def render_cluster_configs(members: Sequence[MeshMember],
                           keys: ClusterMeshKeys, *, mesh_cidr: str,
                           interface: str = WG_INTERFACE,
                           persistent_keepalive: int | None =
                           DEFAULT_PERSISTENT_KEEPALIVE,
                           mtu: int | None = None
                           ) -> dict[int, WgQuickConfig]:
    """Every member's config, by rank, from one set of cluster keys.

    The member list and the keys must describe the same ranks and the same
    public keys; a mismatch is refused before anything is rendered.
    """
    if not isinstance(keys, ClusterMeshKeys):
        raise MeshKeyError("keys must be a ClusterMeshKeys")
    mesh = validate_mesh_cidr(mesh_cidr)
    by_rank = _validated_members(members, mesh)
    if set(by_rank) != set(keys.ranks):
        raise MeshConfigError("the member list and the keys name different "
                              "ranks")
    for rank, member in by_rank.items():
        if not hmac.compare_digest(member.public_key, keys.public_key(rank)):
            raise MeshKeyError(f"rank {rank}'s public key in the member list "
                               f"is not the one in the cluster keys")
    return {
        rank: render_wg_quick_config(
            list(by_rank.values()), rank=rank,
            private_key=keys.private_key(rank),
            preshared_keys=keys.peer_preshared_keys(rank),
            mesh_cidr=str(mesh), interface=interface,
            persistent_keepalive=persistent_keepalive, mtu=mtu)
        for rank in sorted(by_rank)
    }


# ---------------------------------------------------------------------------
# 5. Hostnames
# ---------------------------------------------------------------------------
#
# manifold-c-<cluster_short>-n<rank>. It must satisfy two rule sets at once:
# Lambda's launch `hostname` (^[a-z0-9][0-9a-z-]{0,62}$) and Tailscale's
# `--hostname` label rule (1-63 characters, letters, digits and '-', first
# and last a letter or digit). Peers are still found by IP, never by
# MagicDNS name: Tailscale renames a duplicate to "<name>-1" for good.

NODE_HOSTNAME_PREFIX = "manifold-c-"
_LAMBDA_HOSTNAME_RE = re.compile(r"^[a-z0-9][0-9a-z-]{0,62}$")
_TAILSCALE_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}"
                                 r"[A-Za-z0-9])?$")
_CLUSTER_SHORT_RE = re.compile(r"^[a-z0-9]{1,12}$")
CLUSTER_SHORT_LENGTH = 12


def cluster_short_id(cluster_id: object) -> str:
    """The hostname-safe short form of a cluster id.

    Cluster ids are 12 lower-case hex characters today, so this is the id
    itself. Hyphens (a UUID) are dropped and the result is cut to 12; any
    other character is refused rather than silently rewritten.
    """
    if not isinstance(cluster_id, str):
        raise MeshConfigError("a cluster id is a string")
    short = cluster_id.lower().replace("-", "")[:CLUSTER_SHORT_LENGTH]
    if not _CLUSTER_SHORT_RE.match(short):
        raise MeshConfigError(
            "a cluster id must be letters and digits to name its nodes")
    return short


def is_valid_node_hostname(name: object) -> bool:
    """True when both Lambda and Tailscale would accept `name` as is."""
    return (isinstance(name, str)
            and bool(_LAMBDA_HOSTNAME_RE.match(name))
            and bool(_TAILSCALE_LABEL_RE.match(name)))


def node_hostname(cluster_short: object, rank: int) -> str:
    """manifold-c-<cluster_short>-n<rank>, checked against both rules."""
    if not isinstance(cluster_short, str) or not _CLUSTER_SHORT_RE.match(
            cluster_short):
        raise MeshConfigError(
            "a cluster's short id is 1-12 lower-case letters and digits")
    if not _is_int(rank) or rank < 0:
        raise MeshConfigError("a rank is a whole number from 0")
    name = f"{NODE_HOSTNAME_PREFIX}{cluster_short}-n{rank}"
    if not is_valid_node_hostname(name):
        raise MeshConfigError("the node hostname would break Lambda's or "
                              "Tailscale's naming rules")
    return name


# ---------------------------------------------------------------------------
# 6. Parsers for what the nodes report
# ---------------------------------------------------------------------------
#
# Each parser takes the text a command printed (None when the command did
# not run or its connection failed) and returns a report whose `state`
# says whether it could be read. A parser never fills a gap with a
# default: no handshake time is "never", no answer is not "no reply", a
# missing interface is not "eth0".

def _lines(text: object) -> list[str] | None:
    if not isinstance(text, str):
        return None
    return [line.rstrip("\r") for line in text.splitlines()]


# --- tailscale ip -4 -------------------------------------------------------

@dataclass(frozen=True)
class TailnetIpReport:
    state: str            # "known" | "unknown"
    ip: str | None
    reason: str | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def parse_tailscale_ip4(output: str | None) -> TailnetIpReport:
    """A node's `tailscale ip -4`: exactly one address in 100.64.0.0/10."""
    lines = _lines(output)
    if lines is None:
        return TailnetIpReport("unknown", None, "no output")
    values = [line.strip() for line in lines if line.strip()]
    if len(values) != 1:
        return TailnetIpReport(
            "unknown", None,
            "expected exactly one line" if values else "no output")
    try:
        ip = ipaddress.ip_address(values[0])
    except ValueError:
        return TailnetIpReport("unknown", None, "not an IP address")
    if not isinstance(ip, ipaddress.IPv4Address) or ip not in TAILSCALE_RANGE:
        return TailnetIpReport("unknown", None,
                               "not an address in 100.64.0.0/10")
    return TailnetIpReport("known", str(ip))


# --- wg show <iface> dump --------------------------------------------------
#
# `wg show <iface> dump` prints, tab-separated, one interface line:
#   private-key  public-key  listen-port  fwmark
# and then one line per peer:
#   public-key  preshared-key  endpoint  allowed-ips  latest-handshake
#   transfer-rx  transfer-tx  persistent-keepalive
# The interface line carries the PRIVATE key and each peer line carries the
# PRESHARED key. The parser reads past both and keeps neither; the raw
# output must never be logged or stored by the caller either.

@dataclass(frozen=True)
class WireGuardPeerState:
    public_key: str
    has_preshared_key: bool
    endpoint: str | None
    allowed_ips: tuple[str, ...]
    latest_handshake: int | None     # epoch seconds; None = never
    handshake_age_seconds: int | None
    handshake: str                   # "recent" | "stale" | "never" | "unknown"
    transfer_rx: int
    transfer_tx: int
    persistent_keepalive: int | None


@dataclass(frozen=True)
class WireGuardDumpReport:
    state: str                       # "ok" | "unknown"
    public_key: str | None = None
    listen_port: int | None = None
    peers: tuple[WireGuardPeerState, ...] = ()
    reason: str | None = None

    def peer(self, public_key: str) -> WireGuardPeerState | None:
        for p in self.peers:
            if p.public_key == public_key:
                return p
        return None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


_ENDPOINT_RE = re.compile(r"^(?:\[([0-9A-Fa-f:.]+)\]|([0-9.]+)):(\d{1,5})$")


def _parse_endpoint(text: str) -> str | None:
    match = _ENDPOINT_RE.match(text)
    if not match:
        raise ValueError
    host = match.group(1) or match.group(2)
    ipaddress.ip_address(host)
    port = int(match.group(3))
    if not 0 < port <= 65535:
        raise ValueError
    return text


def _unknown_dump(reason: str) -> WireGuardDumpReport:
    return WireGuardDumpReport("unknown", reason=reason)


def parse_wg_show_dump(output: str | None, *,
                       now_epoch: int | None) -> WireGuardDumpReport:
    """Per-peer handshake state from `wg show <iface> dump`.

    `now_epoch` must be the NODE's clock, read in the same command (for
    example `date +%s; wg show wg-manifold dump`): handshake times are the
    node's. A handshake younger than WireGuard's Reject-After-Time (180 s)
    is "recent"; older is "stale"; 0 means "never". Without `now_epoch`, or
    with a handshake time in the node's future, the age is "unknown".
    Any malformed line makes the whole report "unknown": a dump we can
    only half read cannot vouch for the half we skipped.
    """
    lines = _lines(output)
    if lines is None:
        return _unknown_dump("no output")
    lines = [line for line in lines if line.strip()]
    if not lines:
        return _unknown_dump("no output")
    if now_epoch is not None and (not _is_int(now_epoch) or now_epoch < 0):
        return _unknown_dump("the node's clock reading is not a time")

    head = lines[0].split("\t")
    if len(head) != 4:
        return _unknown_dump("the interface line is not a wg dump line")
    private_field, public_key, port_text, fwmark = head
    if private_field != "(none)" and not is_wireguard_key(private_field):
        return _unknown_dump("the interface line is not a wg dump line")
    if not is_wireguard_key(public_key):
        return _unknown_dump("the interface public key is not readable")
    if not port_text.isdigit() or int(port_text) > 65535:
        return _unknown_dump("the listen port is not readable")
    if fwmark != "off" and not re.fullmatch(r"0x[0-9a-fA-F]+|\d+", fwmark):
        return _unknown_dump("the fwmark is not readable")

    peers: list[WireGuardPeerState] = []
    for line in lines[1:]:
        cols = line.split("\t")
        if len(cols) != 8:
            return _unknown_dump("a peer line is not a wg dump line")
        (peer_key, psk_field, endpoint_text, allowed_text, handshake_text,
         rx_text, tx_text, keepalive_text) = cols
        if not is_wireguard_key(peer_key):
            return _unknown_dump("a peer public key is not readable")
        if psk_field != "(none)" and not is_wireguard_key(psk_field):
            return _unknown_dump("a peer line is not a wg dump line")
        try:
            endpoint = (None if endpoint_text == "(none)"
                        else _parse_endpoint(endpoint_text))
            if allowed_text == "(none)":
                allowed: tuple[str, ...] = ()
            else:
                allowed = tuple(
                    str(ipaddress.ip_network(part, strict=False))
                    for part in allowed_text.split(","))
        except ValueError:
            return _unknown_dump("a peer's endpoint or allowed IPs are not "
                                 "readable")
        if not (handshake_text.isdigit() and rx_text.isdigit()
                and tx_text.isdigit()):
            return _unknown_dump("a peer's counters are not readable")
        if keepalive_text == "off":
            keepalive = None
        elif keepalive_text.isdigit() and 0 < int(keepalive_text) <= 65535:
            keepalive = int(keepalive_text)
        else:
            return _unknown_dump("a peer's keepalive is not readable")

        stamp = int(handshake_text)
        if stamp == 0:
            latest, age, state = None, None, "never"
        elif now_epoch is None or stamp > now_epoch:
            latest, age, state = stamp, None, "unknown"
        else:
            age = now_epoch - stamp
            latest = stamp
            state = "recent" if age < WG_REJECT_AFTER_SECONDS else "stale"
        peers.append(WireGuardPeerState(
            public_key=peer_key,
            has_preshared_key=psk_field != "(none)",
            endpoint=endpoint,
            allowed_ips=allowed,
            latest_handshake=latest,
            handshake_age_seconds=age,
            handshake=state,
            transfer_rx=int(rx_text),
            transfer_tx=int(tx_text),
            persistent_keepalive=keepalive,
        ))
    return WireGuardDumpReport("ok", public_key=public_key,
                               listen_port=int(port_text), peers=tuple(peers))


# --- ping -c 1 -W 2 <ip> ---------------------------------------------------

@dataclass(frozen=True)
class PingReport:
    state: str            # "reached" | "not_reached" | "unknown"
    target: str
    transmitted: int | None = None
    received: int | None = None
    reason: str | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


_PING_HEADER_RE = re.compile(r"^PING \S+ \(([^)]+)\)")
_PING_STATS_RE = re.compile(
    r"^(\d+) packets transmitted, (\d+) (?:packets )?received")
_PING_REPLY_RE = re.compile(
    r"^\d+ bytes from (?:\S+ \()?([0-9A-Fa-f:.]+)\)?(?:%\S+)?:")


def parse_ping(output: str | None, *, target: str,
               exit_status: int | None = None) -> PingReport:
    """Did `ping -c N -W T <target>` get an answer from the target?

    "reached" needs the header naming the target, a statistics line with
    at least one reply received, and every reply line coming from the
    target. "not_reached" needs the header and a statistics line showing
    probes sent and none received. Anything else, including a command
    that never ran, an error, or text that merely mentions the address,
    is "unknown". When `exit_status` is given it must agree (0 for
    reached, 1 for not reached), or the answer is "unknown".
    """
    try:
        want = ipaddress.ip_address(target)
    except (TypeError, ValueError):
        raise MeshConfigError(
            "the ping target must be an IP address") from None
    shown = str(want)
    lines = _lines(output)
    if not lines or not any(line.strip() for line in lines):
        return PingReport("unknown", shown, reason="no output")

    header = None
    stats: list[tuple[int, int]] = []
    replies: list[str] = []
    for line in lines:
        line = line.strip()
        if header is None:
            match = _PING_HEADER_RE.match(line)
            if match:
                header = match.group(1)
                continue
        match = _PING_STATS_RE.match(line)
        if match:
            stats.append((int(match.group(1)), int(match.group(2))))
            continue
        match = _PING_REPLY_RE.match(line)
        if match:
            replies.append(match.group(1))

    def unknown(reason: str) -> PingReport:
        return PingReport("unknown", shown, reason=reason)

    if header is None:
        return unknown("the output is not ping's (no PING header)")
    try:
        if ipaddress.ip_address(header) != want:
            return unknown("ping probed a different address")
    except ValueError:
        return unknown("ping's header names no address")
    if len(stats) != 1:
        return unknown("ping printed no statistics line")
    transmitted, received = stats[0]
    for reply in replies:
        try:
            if ipaddress.ip_address(reply) != want:
                return unknown("a reply came from a different address")
        except ValueError:
            return unknown("a reply line is not readable")
    if transmitted < 1 or received > transmitted:
        return unknown("ping's statistics do not add up")
    if received >= 1:
        if not replies:
            return unknown("ping counted a reply but printed none")
        if exit_status is not None and exit_status != 0:
            return unknown("ping's exit status contradicts its output")
        return PingReport("reached", shown, transmitted, received)
    if replies:
        return unknown("ping printed a reply but counted none")
    if exit_status is not None and exit_status != 1:
        return unknown("ping's exit status contradicts its output")
    return PingReport("not_reached", shown, transmitted, 0,
                      reason=f"no reply to {transmitted} probe(s)")


# --- tailscale ping <ip> ---------------------------------------------------
#
# "pong from <name> (<ip>) via <path> in <latency>". The path is
# "DERP(<region>)" when relayed through Tailscale's DERP servers,
# "peer-relay(...)" through another tailnet device, or "<ip>:<port>" when
# direct. A tailnet path starts relayed and upgrades, so the LAST pong is
# the path traffic takes now.

@dataclass(frozen=True)
class TailscalePingReport:
    state: str             # "reached" | "unknown"
    target: str
    path: str | None = None   # "direct" | "derp" | "peer_relay" | None
    reason: str | None = None

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


_PONG_RE = re.compile(r"^pong from \S+ \(([^)]+)\) via (\S+) in \S+$")


def _pong_path(via: str) -> str | None:
    if re.fullmatch(r"DERP\([^()\s]*\)", via):
        return "derp"
    if re.fullmatch(r"peer-relay\([^()\s]*\)", via):
        return "peer_relay"
    try:
        _parse_endpoint(via)
    except ValueError:
        return None
    return "direct"


def parse_tailscale_ping(output: str | None, *,
                         target: str) -> TailscalePingReport:
    """Did `tailscale ping <target>` get a pong, and over which path?

    No pong reads "unknown", not "not reached": the failure wording of
    tailscale ping is not a documented format, and both mean "not proven".
    """
    try:
        want = ipaddress.ip_address(target)
    except (TypeError, ValueError):
        raise MeshConfigError(
            "the tailscale ping target must be an IP address") from None
    shown = str(want)
    lines = _lines(output) or []
    pongs: list[tuple[str, str]] = []
    for line in lines:
        match = _PONG_RE.match(line.strip())
        if match:
            pongs.append((match.group(1), match.group(2)))
    if not pongs:
        return TailscalePingReport("unknown", shown, reason="no pong")
    for ip_text, _ in pongs:
        try:
            if ipaddress.ip_address(ip_text) != want:
                return TailscalePingReport(
                    "unknown", shown, reason="a pong came from a different "
                                             "address")
        except ValueError:
            return TailscalePingReport("unknown", shown,
                                       reason="a pong line is not readable")
    path = _pong_path(pongs[-1][1])
    if path is None:
        return TailscalePingReport("reached", shown, None,
                                   "the path of the last pong is not readable")
    return TailscalePingReport("reached", shown, path)


# --- high-speed fabric and interfaces ---------------------------------------
#
# Input 1: `grep -H . /sys/class/infiniband/*/ports/*/state
#                     /sys/class/infiniband/*/ports/*/link_layer`
#   lines like "/sys/class/infiniband/mlx5_0/ports/1/state:4: ACTIVE" and
#   ".../link_layer:InfiniBand". Pass "" when the glob matched nothing (no
#   RDMA device) and None when the command could not run.
# Input 2: `ip -j link`.
#
# NCCL uses an RDMA port that is ACTIVE with link layer InfiniBand or
# Ethernet (RoCE) unless NCCL_IB_DISABLE=1; then only its bootstrap rides
# the socket interface, and the bulk data skips the encrypted mesh. That is
# reported as a fact; whether to set NCCL_IB_DISABLE is a later decision.
# Soft RoCE/iWARP devices (rxe, siw) are not a fabric, but NCCL may still
# pick them up, so they count toward "NCCL would use RDMA".

_SYSFS_IB_RE = re.compile(
    r"^/sys/class/infiniband/([^/\s]+)/ports/(\d+)/(state|link_layer):(.*)$")
_SOFTWARE_RDMA_PREFIXES = ("rxe", "siw")


@dataclass(frozen=True)
class RdmaPort:
    device: str
    port: int
    state: str | None          # DOWN, INIT, ARMED, ACTIVE, ACTIVE_DEFER
    link_layer: str | None     # InfiniBand | Ethernet
    software: bool             # an rxe/siw software device (by name)

    @property
    def active(self) -> bool:
        return (self.state == "ACTIVE"
                and self.link_layer in ("InfiniBand", "Ethernet"))


@dataclass(frozen=True)
class NetDev:
    name: str
    link_type: str | None      # ether, infiniband, none, loopback, ...
    operstate: str | None
    flags: tuple[str, ...]

    @property
    def up(self) -> bool:
        return "UP" in self.flags and "LOWER_UP" in self.flags


@dataclass(frozen=True)
class FabricReport:
    mesh_interface: str
    mesh_interface_state: str          # "up" | "down" | "absent" | "unknown"
    netdevs: tuple[NetDev, ...] | None  # None: ip -j link not readable
    rdma_state: str                    # "none" | "detected" | "unknown"
    rdma_ports: tuple[RdmaPort, ...]
    fabric_ports: tuple[RdmaPort, ...]  # ACTIVE hardware IB/RoCE ports
    nccl_would_use_rdma: bool | None   # unless NCCL_IB_DISABLE=1
    nccl_socket_ifname: str | None     # exact-match form, "=wg-manifold"
    gloo_socket_ifname: str | None
    notes: tuple[str, ...] = ()

    def socket_env(self) -> dict[str, str] | None:
        """The interface variables for the encrypted path, or None when the
        mesh interface is not up (then there is nothing truthful to set)."""
        if self.nccl_socket_ifname is None or self.gloo_socket_ifname is None:
            return None
        return {
            "NCCL_SOCKET_IFNAME": self.nccl_socket_ifname,
            "GLOO_SOCKET_IFNAME": self.gloo_socket_ifname,
            # Mesh addresses are IPv4; tailscale0 also carries an IPv6
            # address, and NCCL would otherwise pick a family itself.
            "NCCL_SOCKET_FAMILY": "AF_INET",
        }

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _parse_rdma_sysfs(text: str) -> tuple[RdmaPort, ...] | None:
    found: dict[tuple[str, int], dict[str, str]] = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        match = _SYSFS_IB_RE.match(line.strip())
        if not match:
            return None
        device, port, attr, value = (match.group(1), int(match.group(2)),
                                     match.group(3), match.group(4).strip())
        if attr == "state":
            # "4: ACTIVE" in sysfs; accept a bare "ACTIVE" too.
            value = value.split(":", 1)[-1].strip()
        attrs = found.setdefault((device, port), {})
        if not value or attr in attrs:
            return None  # empty, or the same file reported twice
        attrs[attr] = value
    ports = []
    for (device, port), attrs in sorted(found.items()):
        ports.append(RdmaPort(
            device=device, port=port,
            state=attrs.get("state"), link_layer=attrs.get("link_layer"),
            software=device.startswith(_SOFTWARE_RDMA_PREFIXES)))
    return tuple(ports)


def parse_ip_link(text: str | None) -> tuple[NetDev, ...] | None:
    """`ip -j link` as NetDevs, or None when it cannot be read in full."""
    data = _json_object_list(text)
    if data is None:
        return None
    devs = []
    for entry in data:
        name = entry.get("ifname")
        flags = entry.get("flags", [])
        link_type = entry.get("link_type")
        operstate = entry.get("operstate")
        if (not isinstance(name, str) or not name
                or not isinstance(flags, list)
                or not all(isinstance(f, str) for f in flags)
                or (link_type is not None and not isinstance(link_type, str))
                or (operstate is not None and not isinstance(operstate, str))):
            return None
        devs.append(NetDev(name, link_type, operstate, tuple(flags)))
    return tuple(devs)


def assess_fabric(*, rdma_sysfs: str | None, ip_link_json: str | None,
                  mesh_interface: str) -> FabricReport:
    """Which interfaces exist, which RDMA ports are live, and which names
    NCCL and Gloo should be pinned to for the encrypted path."""
    validate_interface_name(mesh_interface)
    notes: list[str] = []

    netdevs = parse_ip_link(ip_link_json)
    if netdevs is None:
        iface_state = "unknown"
        notes.append("the node's interfaces (ip -j link) were not readable")
    else:
        match = [d for d in netdevs if d.name == mesh_interface]
        if not match:
            iface_state = "absent"
            notes.append(f"{mesh_interface} does not exist on the node")
        elif match[0].up:
            iface_state = "up"
        else:
            iface_state = "down"
            notes.append(f"{mesh_interface} exists but is not up")

    ports: tuple[RdmaPort, ...] = ()
    fabric_ports: tuple[RdmaPort, ...] = ()
    rdma_state, would_use = "unknown", None
    if rdma_sysfs is None:
        notes.append("the RDMA probe did not run")
    else:
        parsed = _parse_rdma_sysfs(rdma_sysfs)
        if parsed is None:
            notes.append("the RDMA probe output was not readable")
        elif any(p.state is None or p.link_layer is None for p in parsed):
            ports = parsed
            notes.append("an RDMA port reported its state or link layer "
                         "but not both")
        else:
            ports = parsed
            fabric_ports = tuple(p for p in ports
                                 if p.active and not p.software)
            rdma_state = "detected" if fabric_ports else "none"
            would_use = any(p.active for p in ports)
    if would_use:
        names = ", ".join(f"{p.device}/{p.port} ({p.link_layer})"
                          for p in ports if p.active)
        notes.append(f"NCCL would carry bulk data over {names} unless "
                     f"NCCL_IB_DISABLE=1; that traffic does not ride the "
                     f"encrypted mesh")
    if any(p.software and p.active for p in ports):
        notes.append("a software RDMA device (rxe/siw) is active; it is not "
                     "a high-speed fabric")
    if netdevs is not None:
        ipoib = [d.name for d in netdevs if d.link_type == "infiniband"]
        if ipoib:
            notes.append(f"IPoIB interface(s) present: {', '.join(ipoib)}")

    up = iface_state == "up"
    return FabricReport(
        mesh_interface=mesh_interface,
        mesh_interface_state=iface_state,
        netdevs=netdevs,
        rdma_state=rdma_state,
        rdma_ports=ports,
        fabric_ports=fabric_ports,
        nccl_would_use_rdma=would_use,
        nccl_socket_ifname=f"={mesh_interface}" if up else None,
        gloo_socket_ifname=mesh_interface if up else None,
        notes=tuple(notes),
    )


# --- listener audit: ss -Hltnup / ss -Hlunp --------------------------------

@dataclass(frozen=True)
class Listener:
    protocol: str                  # tcp | udp | ...
    address: str                   # as bound, brackets and scope removed
    port: int
    device: str | None             # "%dev" scope (SO_BINDTODEVICE), if any
    processes: tuple[tuple[str, int], ...] | None  # None: not shown
    exposure: str        # "loopback" | "mesh" | "wildcard" | "public"


@dataclass(frozen=True)
class ListenerAudit:
    """Every listening socket a node reported, classified by who can reach
    it. "public" means a specific non-loopback, non-mesh address: reachable
    off the box (internet or the provider's private network)."""
    state: str                     # "ok" | "unknown"
    listeners: tuple[Listener, ...] = ()
    unparsed_lines: int = 0
    reason: str | None = None

    def exposed(self) -> tuple[Listener, ...]:
        """Listeners reachable from outside the box and the mesh."""
        return tuple(item for item in self.listeners
                     if item.exposure in ("wildcard", "public"))

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


_SS_NETIDS = ("tcp", "udp", "raw", "sctp", "mptcp")
_SS_USERS_RE = re.compile(r'\("((?:[^"\\]|\\.)*)",pid=(\d+),fd=\d+\)')
_WILDCARDS = ("*", "0.0.0.0", "::")


def _split_local(text: str) -> tuple[str, str | None, int] | None:
    """'addr[%dev]:port' or '[v6][%dev]:port' -> (addr, dev, port).

    iproute2's ss brackets a numeric IPv6 address and then appends a bound
    device AFTER the bracket: '[fe80::1]%ens4:546', or tailscaled's peer
    API on its tailnet IPv6, '[fd7a:115c:a1e0::1]%tailscale0:41899'. This
    used to read a device only inside the brackets, a form ss never
    prints, so one such line made the node's audit "unknown" and its mesh
    could never become ready (Phase 118 review, round three). A Linux
    device name holds no ':', so the last ':' starts the port."""
    if text.startswith("["):
        close = text.find("]")
        if close < 0:
            return None
        host = text[1:close]
        scope, sep, port_text = text[close + 1:].rpartition(":")
        if not sep or (scope and not scope.startswith("%")):
            return None
        if scope and "%" in host:
            return None        # a device inside the brackets and after them
        host += scope          # '%dev', split off with the IPv4 form below
    else:
        host, sep, port_text = text.rpartition(":")
        if not sep:
            return None
    device = None
    if "%" in host:
        host, device = host.split("%", 1)
        if not device:
            return None
    if not port_text.isdigit() or int(port_text) > 65535 or not host:
        return None
    return host, device, int(port_text)


def _exposure(host: str, device: str | None, mesh_ips: set[str],
              mesh_interfaces: tuple[str, ...]) -> str | None:
    if device == "lo":
        return "loopback"
    if host in _WILDCARDS:
        if device is None:
            return "wildcard"
        if device in mesh_interfaces:
            return "mesh"
        return "public"
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return None
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    if ip.is_unspecified:
        return "wildcard" if device is None else (
            "mesh" if device in mesh_interfaces else "public")
    if ip.is_loopback:
        return "loopback"
    if device in mesh_interfaces:
        # Bound to the mesh device (SO_BINDTODEVICE, as tailscaled binds
        # its peer API to tailscale0): only traffic that arrived over the
        # mesh reaches it, whatever address it is bound to.
        return "mesh"
    if str(ip) in mesh_ips:
        return "mesh"
    return "public"


def audit_listeners(output: str | None, *,
                    mesh_addresses: Iterable[str] = (),
                    mesh_interfaces: Sequence[str] = (WG_INTERFACE,
                                                      TAILSCALE_INTERFACE),
                    protocol: str | None = None) -> ListenerAudit:
    """Parse `ss -Hltnup` (or `ss -Hlunp`) and classify each listener.

    ss prints a leading Netid column only when it lists more than one
    protocol; for single-protocol output pass `protocol`. A line that
    cannot be read is counted and makes the audit "unknown", because the
    unread line might be exactly the exposed listener. This is the fact
    sheet only: which listeners are acceptable is decided elsewhere.
    """
    lines = _lines(output)
    if lines is None:
        return ListenerAudit("unknown", reason="no output")
    if protocol is not None and protocol not in _SS_NETIDS:
        raise MeshConfigError("unknown socket protocol")
    mesh_ips: set[str] = set()
    for value in mesh_addresses:
        try:
            ip = ipaddress.ip_address(value)
        except (TypeError, ValueError):
            raise MeshConfigError(
                "a mesh address to audit against is not an address") from None
        mesh_ips.add(str(ip))
    interfaces = tuple(mesh_interfaces)

    listeners: list[Listener] = []
    unparsed = 0
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        cols = line.split()
        if cols[0] in ("Netid", "State"):
            continue  # a header line, from ss without -H
        if cols[0] in _SS_NETIDS:
            proto, rest = cols[0], cols[1:]
        elif protocol is not None:
            proto, rest = protocol, cols
        else:
            unparsed += 1
            continue
        # State Recv-Q Send-Q Local Peer [Process...]
        if len(rest) < 5 or not rest[1].isdigit() or not rest[2].isdigit():
            unparsed += 1
            continue
        local = _split_local(rest[3])
        if local is None:
            unparsed += 1
            continue
        host, device, port = local
        exposure = _exposure(host, device, mesh_ips, interfaces)
        if exposure is None:
            unparsed += 1
            continue
        process_text = " ".join(rest[5:])
        if not process_text:
            processes = None
        else:
            found = _SS_USERS_RE.findall(process_text)
            processes = tuple((name, int(pid)) for name, pid in found) \
                if found else None
        listeners.append(Listener(proto, host, port, device, processes,
                                  exposure))

    listeners.sort(key=lambda item: (item.protocol, item.port, item.address,
                                     item.device or ""))
    if unparsed:
        return ListenerAudit("unknown", tuple(listeners), unparsed,
                             f"{unparsed} line(s) could not be read")
    return ListenerAudit("ok", tuple(listeners))


# ---------------------------------------------------------------------------
# 7. verify_mesh_connectivity
# ---------------------------------------------------------------------------
#
# The yes/no the cluster's "ready" state hangs on, decided from what the
# nodes reported (the parsed outputs above) and nothing else.
#
# A direction src -> dst is "reachable" only when ALL of these hold:
#   - src pinged dst's expected mesh address and got a reply from it;
#   - wireguard: src's WireGuard interface carries the planned key, has a
#     peer with dst's planned key, allowed exactly dst's /32, holding a
#     preshared key, and with a handshake inside Reject-After-Time. The
#     handshake is what proves the reply came through the tunnel to the
#     right member and not some other route;
#   - tailscale: dst itself reported that address as its tailnet IP, and
#     (by default) `tailscale ping` shows a direct path, not a relay.
# And a node counts only when its mesh interface is up (so NCCL and Gloo
# have an interface to pin) and its RDMA state is known (so a fabric that
# would carry NCCL traffic outside the mesh is reported, not assumed away).
#
# By default every ordered pair is required, not only head <-> worker:
# NCCL rings and pipeline stages connect workers directly, and in a full
# WireGuard mesh each pair is its own tunnel that can fail on its own.

@dataclass(frozen=True)
class NodeProbe:
    """What one node reported, already parsed. Keys of `pings` and
    `tailscale_pings` are the target mesh addresses."""
    rank: int
    pings: Mapping[str, PingReport] = field(default_factory=dict)
    fabric: FabricReport | None = None
    wg_dump: WireGuardDumpReport | None = None
    tailnet_ip: TailnetIpReport | None = None
    tailscale_pings: Mapping[str, TailscalePingReport] = field(
        default_factory=dict)


@dataclass(frozen=True)
class DirectionVerdict:
    source_rank: int
    target_rank: int
    target_ip: str | None
    # "reachable" | "relayed" | "unreachable" | "misconfigured" | "unknown"
    state: str
    path: str | None = None        # tailscale: direct | derp | peer_relay
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class NodeVerdict:
    rank: int
    mesh_ip: str | None
    ok: bool
    nccl_socket_ifname: str | None = None
    gloo_socket_ifname: str | None = None
    rdma_state: str | None = None
    nccl_would_use_rdma: bool | None = None
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class MeshVerdict:
    ready: bool
    mode: str
    nodes: tuple[NodeVerdict, ...]
    directions: tuple[DirectionVerdict, ...]
    reasons: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)


def _lookup(reports: Mapping[str, object], ip: str):
    if not isinstance(reports, Mapping):
        return None
    for key, value in reports.items():
        try:
            if str(ipaddress.ip_address(key)) == ip:
                return value
        except (TypeError, ValueError):
            continue
    return None


def verify_mesh_connectivity(*, mode: str,
                             expected_mesh_ips: Mapping[int, str],
                             probes: Mapping[int, NodeProbe],
                             mesh_cidr: str | None = None,
                             public_keys: Mapping[int, str] | None = None,
                             require_all_pairs: bool = True,
                             require_direct_path: bool = True) -> MeshVerdict:
    """Is the mesh proven to work between every node that must talk?

    ready is True only when every node is sound and every required
    direction is "reachable". A missing probe, a mock answer or garbage
    is never proof: it reads "unknown", and unknown is not ready.

    Raises MeshError for a call that cannot describe a mesh at all (an
    unknown mode, fewer than two nodes, no head, or for wireguard no
    range or keys); everything about what the nodes reported is answered
    in the verdict instead.
    """
    if mode not in MESH_MODES:
        raise MeshConfigError(
            f"unknown mesh mode; expected one of {', '.join(MESH_MODES)}")
    if (not isinstance(expected_mesh_ips, Mapping)
            or len(expected_mesh_ips) < 2):
        raise MeshConfigError("a mesh to verify has at least two nodes")
    if not all(_is_int(r) and r >= 0 for r in expected_mesh_ips):
        raise MeshConfigError("ranks are whole numbers from 0")
    ranks = sorted(expected_mesh_ips)
    if ranks[0] != 0:
        raise MeshConfigError("rank 0 (the head) must be in the mesh")
    if mode == "wireguard":
        if mesh_cidr is None:
            raise MeshConfigError("verifying a WireGuard mesh needs its range")
        validate_mesh_cidr(mesh_cidr)
        if (not isinstance(public_keys, Mapping)
                or set(public_keys) != set(ranks)
                or not all(is_wireguard_key(k) for k in public_keys.values())):
            raise MeshConfigError("verifying a WireGuard mesh needs every "
                                  "member's planned public key")
    if not isinstance(probes, Mapping):
        probes = {}
    interface = interface_for_mode(mode)

    # Each node: is its expected address acceptable, and is it sound?
    # `addresses` holds only addresses that passed check_mesh_ip in full;
    # `unconfirmed` holds tailnet addresses that are well-formed but that
    # the node has not (readably) reported as its own.
    addresses: dict[int, str | None] = {}
    unconfirmed: set[int] = set()
    node_verdicts: list[NodeVerdict] = []
    notes: list[str] = []
    for rank in ranks:
        reasons: list[str] = []
        probe = probes.get(rank)
        if probe is not None and (not isinstance(probe, NodeProbe)
                                  or probe.rank != rank):
            reasons.append(f"rank {rank}: the probe results are filed under "
                           f"the wrong rank")
            probe = None
        expected = expected_mesh_ips[rank]
        reported = None
        if mode == "tailscale":
            report = probe.tailnet_ip if probe else None
            if isinstance(report, TailnetIpReport) and report.state == "known":
                reported = report.ip
        check = check_mesh_ip(expected, mode=mode, mesh_cidr=mesh_cidr,
                              reported_tailnet_ip=reported,
                              rank=rank if mode == "wireguard" else None)
        addresses[rank] = check.address if check.accepted else None
        if check.accepted:
            pass
        elif mode == "tailscale" and reported is None and check_mesh_ip(
                expected, mode=mode,
                reported_tailnet_ip=expected if isinstance(expected, str)
                else None).accepted:
            unconfirmed.add(rank)
            reasons.append(f"rank {rank}: has not reported its tailnet IP, "
                           f"so {expected} is unconfirmed")
        else:
            reasons.append(f"rank {rank}: mesh address refused: "
                           f"{check.reason}")

        fabric = probe.fabric if probe else None
        nccl = gloo = rdma = None
        would_use = None
        if probe is None:
            reasons.append(f"rank {rank}: no probe results")
        elif not isinstance(fabric, FabricReport):
            reasons.append(f"rank {rank}: interfaces and RDMA were not "
                           f"probed")
        else:
            rdma, would_use = fabric.rdma_state, fabric.nccl_would_use_rdma
            if fabric.mesh_interface != interface:
                reasons.append(f"rank {rank}: the interface probe looked "
                               f"for {fabric.mesh_interface}, not "
                               f"{interface}")
            elif fabric.mesh_interface_state != "up":
                reasons.append(f"rank {rank}: {interface} is "
                               f"{fabric.mesh_interface_state}")
            else:
                nccl, gloo = (fabric.nccl_socket_ifname,
                              fabric.gloo_socket_ifname)
            if fabric.rdma_state == "unknown":
                reasons.append(f"rank {rank}: whether an RDMA fabric is "
                               f"present is unknown")
            if fabric.nccl_would_use_rdma:
                notes.append(f"rank {rank}: NCCL would use an active RDMA "
                             f"port unless NCCL_IB_DISABLE=1")
        if mode == "wireguard" and probe is not None:
            dump = probe.wg_dump
            if not isinstance(dump, WireGuardDumpReport) or dump.state != "ok":
                reasons.append(f"rank {rank}: WireGuard state was not "
                               f"readable")
            elif not hmac.compare_digest(dump.public_key or "",
                                         public_keys[rank]):
                reasons.append(f"rank {rank}: {interface} is not running "
                               f"the planned key")
            else:
                # Peers are the cluster's members and no one else; a key
                # the plan does not name could be anyone's.
                planned = {public_keys[r] for r in ranks if r != rank}
                strangers = sum(1 for p in dump.peers
                                if p.public_key not in planned)
                if strangers:
                    reasons.append(f"rank {rank}: {interface} has "
                                   f"{strangers} peer(s) outside the "
                                   f"cluster")
        node_verdicts.append(NodeVerdict(
            rank=rank, mesh_ip=addresses[rank], ok=not reasons,
            nccl_socket_ifname=nccl, gloo_socket_ifname=gloo,
            rdma_state=rdma, nccl_would_use_rdma=would_use,
            reasons=tuple(reasons)))

    if require_all_pairs:
        pairs = [(a, b) for a in ranks for b in ranks if a != b]
    else:
        pairs = []
        for worker in ranks[1:]:
            pairs += [(0, worker), (worker, 0)]

    directions = [
        _verify_direction(src, dst, mode=mode, addresses=addresses,
                          unconfirmed=unconfirmed, probes=probes,
                          public_keys=public_keys,
                          require_direct_path=require_direct_path)
        for src, dst in pairs
    ]

    reasons: list[str] = []
    for node in node_verdicts:
        reasons.extend(node.reasons)
    for d in directions:
        if d.state != "reachable":
            detail = "; ".join(d.reasons) if d.reasons else d.state
            reasons.append(f"rank {d.source_rank} -> rank {d.target_rank}: "
                           f"{d.state} ({detail})")
    ready = not reasons
    return MeshVerdict(ready=ready, mode=mode, nodes=tuple(node_verdicts),
                       directions=tuple(directions), reasons=tuple(reasons),
                       notes=tuple(notes))


def _verify_direction(src: int, dst: int, *, mode: str,
                      addresses: Mapping[int, str | None],
                      unconfirmed: set[int],
                      probes: Mapping[int, NodeProbe],
                      public_keys: Mapping[int, str] | None,
                      require_direct_path: bool) -> DirectionVerdict:
    dst_ip = addresses.get(dst)
    if dst_ip is None and dst in unconfirmed:
        return DirectionVerdict(src, dst, None, "unknown",
                                reasons=(f"rank {dst} has not reported its "
                                         f"tailnet IP",))
    if dst_ip is None:
        return DirectionVerdict(src, dst, None, "misconfigured",
                                reasons=(f"rank {dst} has no acceptable mesh "
                                         f"address",))
    probe = probes.get(src)
    if not isinstance(probe, NodeProbe) or probe.rank != src:
        return DirectionVerdict(src, dst, dst_ip, "unknown",
                                reasons=(f"no probe results from rank {src}",))

    misconfig: list[str] = []
    unknown: list[str] = []
    ping = _lookup(probe.pings, dst_ip)
    ping_state = None
    if not isinstance(ping, PingReport):
        unknown.append(f"rank {src} did not ping {dst_ip}")
    elif ping.target != dst_ip:
        unknown.append("the ping result is for a different address")
    else:
        ping_state = ping.state
        if ping.state == "unknown":
            unknown.append(f"the ping answer was not readable "
                           f"({ping.reason})")

    path = None
    if mode == "wireguard":
        dump = probe.wg_dump
        if not isinstance(dump, WireGuardDumpReport) or dump.state != "ok":
            unknown.append(f"rank {src}'s WireGuard state was not readable")
        else:
            peer = dump.peer(public_keys[dst])  # type: ignore[index]
            if peer is None:
                misconfig.append(f"rank {src} has no WireGuard peer with "
                                 f"rank {dst}'s key")
            else:
                if peer.allowed_ips != (f"{dst_ip}/32",):
                    misconfig.append(f"rank {src}'s peer for rank {dst} does "
                                     f"not allow exactly {dst_ip}/32")
                if not peer.has_preshared_key:
                    misconfig.append(f"rank {src}'s peer for rank {dst} has "
                                     f"no preshared key")
                if peer.handshake != "recent" and ping_state == "reached":
                    unknown.append(
                        f"a reply came back but rank {src} has no recent "
                        f"handshake with rank {dst} (handshake "
                        f"{peer.handshake}), so the tunnel is not proven")
                elif peer.handshake != "recent":
                    unknown.append(f"no recent handshake with rank {dst} "
                                   f"({peer.handshake})")
    else:  # tailscale
        # dst_ip is set only when dst itself reported this address as its
        # tailnet IP (checked per node above), so what is left to prove is
        # the path.
        ts = _lookup(probe.tailscale_pings, dst_ip)
        if isinstance(ts, TailscalePingReport) and ts.target == dst_ip \
                and ts.state == "reached":
            path = ts.path
        if require_direct_path and path is None:
            unknown.append(f"the tailnet path from rank {src} to rank {dst} "
                           f"is not known")

    if misconfig:
        return DirectionVerdict(src, dst, dst_ip, "misconfigured", path,
                                tuple(misconfig + unknown))
    if ping_state == "not_reached":
        no_reply = ping.reason if isinstance(ping, PingReport) else None
        return DirectionVerdict(src, dst, dst_ip, "unreachable", path,
                                (no_reply or "no reply",) + tuple(unknown))
    if unknown or ping_state != "reached":
        return DirectionVerdict(src, dst, dst_ip, "unknown", path,
                                tuple(unknown) or ("not proven",))
    if mode == "tailscale" and require_direct_path and path != "direct":
        return DirectionVerdict(
            src, dst, dst_ip, "relayed", path,
            (f"rank {src} reaches rank {dst} only through a relay "
             f"({path}), too slow for NCCL",))
    return DirectionVerdict(src, dst, dst_ip, "reachable", path)
