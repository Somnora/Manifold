"""The cluster mesh module (Phase 118). Pure: no SSH, no network, no files.

Every test here feeds data in and reads data out. The outputs the parsers
read are written the way the real tools print them (iputils ping, wg,
ss, ip -j, tailscale), plus the mock SSH connection's canned answer,
which must never read as proof of anything.
"""

import ast
import base64
import copy
import ipaddress
import json
import logging
import pickle
import random
import re
import traceback
from pathlib import Path

import pytest

from app import cluster_mesh as cm
from app.cluster_mesh import (
    ClusterMeshKeys,
    MeshAddressRefused,
    MeshConfigError,
    MeshError,
    MeshKeyError,
    MeshMember,
    NodeProbe,
    WireGuardKeyPair,
    WireGuardSecret,
)

NOW = 1_765_400_000   # a node's `date +%s`, fixed for the tests


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _b64(raw: bytes) -> str:
    return base64.standard_b64encode(raw).decode()


def _secrets_of(keys: ClusterMeshKeys) -> list[str]:
    """Every secret value in a cluster's key set (private and preshared)."""
    values = [keys.private_key(r).reveal() for r in keys.ranks]
    for a in keys.ranks:
        for b in keys.ranks:
            if a < b:
                values.append(keys.preshared_key(a, b).reveal())
    return values


def _assert_no_secret(text: str, secret_values) -> None:
    """Neither a secret nor a large piece of one (a damaged copy of a key
    quoted in an error is still most of the key)."""
    for value in secret_values:
        for piece in (value, value[:16], value[14:30], value[28:43]):
            assert piece not in text


def _members(keys: ClusterMeshKeys, cidr: str, *, host="203.0.113.{}"):
    return [MeshMember(rank=r, mesh_ip=cm.mesh_address(cidr, r),
                       public_key=keys.public_key(r),
                       endpoint_host=host.format(10 + r))
            for r in keys.ranks]


def _parse_ini(text: str) -> list[tuple[str, dict[str, list[str]]]]:
    """A small reader for the wg-quick format, to check structure."""
    sections: list[tuple[str, dict[str, list[str]]]] = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            sections.append((line, {}))
            continue
        key, _, value = line.partition("=")
        sections[-1][1].setdefault(key.strip(), []).append(value.strip())
    return sections


CIDR = "10.77.3.0/24"


@pytest.fixture(scope="module")
def keys3() -> ClusterMeshKeys:
    return ClusterMeshKeys.generate([0, 1, 2])


# --------------------------------------------------------------------------
# 0. The module is pure
# --------------------------------------------------------------------------

MODULE_PATH = Path(cm.__file__)
ALLOWED_IMPORTS = {
    "__future__", "base64", "binascii", "dataclasses", "hmac", "ipaddress",
    "json", "re", "secrets", "typing",
    "cryptography.hazmat.primitives.asymmetric.x25519",
}


def test_module_imports_nothing_that_does_io():
    tree = ast.parse(MODULE_PATH.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module)
    assert imported <= ALLOWED_IMPORTS, imported - ALLOWED_IMPORTS


def test_module_never_prints_logs_or_opens():
    tree = ast.parse(MODULE_PATH.read_text())
    called = {node.func.id for node in ast.walk(tree)
              if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
    assert not called & {"open", "print", "exec", "eval", "__import__",
                         "input", "breakpoint"}
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert "logging" not in names and "logger" not in names


# --------------------------------------------------------------------------
# 1. Keys
# --------------------------------------------------------------------------

def test_rfc7748_known_answer():
    alice_private = bytes.fromhex(
        "77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
    alice_public = bytes.fromhex(
        "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a")
    assert cm.derive_public_key(_b64(alice_private)) == _b64(alice_public)


def test_generated_keys_have_wireguards_shape_and_are_clamped():
    seen = set()
    for _ in range(40):
        pair = cm.generate_keypair()
        private = pair.private_key.reveal()
        for text in (private, pair.public_key):
            assert len(text) == 44 and text.endswith("=")
            assert len(base64.b64decode(text)) == 32
        raw = base64.b64decode(private)
        assert raw[0] & 7 == 0
        assert raw[31] & 0x80 == 0 and raw[31] & 0x40
        assert cm.derive_public_key(pair.private_key) == pair.public_key
        seen.add(pair.public_key)
    assert len(seen) == 40


def test_unclamped_scalar_gives_the_same_public_key_as_wg_pubkey():
    raw = bytearray(random.Random(7).randbytes(32))
    raw[0] |= 7
    raw[31] |= 0x80
    raw[31] &= 0xBF
    clamped = bytearray(raw)
    clamped[0] &= 248
    clamped[31] = (clamped[31] & 127) | 64
    assert (cm.derive_public_key(_b64(bytes(raw)))
            == cm.derive_public_key(_b64(bytes(clamped))))


def test_preshared_keys_are_32_random_bytes():
    psks = {cm.generate_preshared_key().reveal() for _ in range(20)}
    assert len(psks) == 20
    for text in psks:
        assert len(text) == 44 and len(base64.b64decode(text)) == 32


def _non_canonical(valid: str) -> str:
    # Same first 42 characters; the 43rd carries non-zero padding bits.
    alphabet = ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
                "0123456789+/")
    index = alphabet.index(valid[42])
    return valid[:42] + alphabet[(index & ~3) | 1] + "="


@pytest.mark.parametrize("bad", [
    "", "A" * 43, "A" * 45, "A" * 44, "!" * 43 + "=",
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA\n",
    None, 7, b"x" * 32,
])
def test_malformed_keys_are_refused(bad):
    assert not cm.is_wireguard_key(bad)
    with pytest.raises(MeshKeyError):
        cm.derive_public_key(bad)
    with pytest.raises(MeshKeyError):
        WireGuardSecret(bad, kind=cm.PRIVATE_KEY)


def test_non_canonical_base64_is_refused_like_wg_does():
    valid = cm.generate_keypair().public_key
    assert cm.is_wireguard_key(valid)
    assert not cm.is_wireguard_key(_non_canonical(valid))


def test_a_preshared_key_has_no_public_key():
    with pytest.raises(MeshKeyError):
        cm.derive_public_key(cm.generate_preshared_key())


def test_cluster_keys_cover_every_pair(keys3):
    assert keys3.ranks == (0, 1, 2)
    assert len(set(keys3.public_keys().values())) == 3
    assert keys3.preshared_key(0, 2) == keys3.preshared_key(2, 0)
    assert keys3.preshared_key(0, 1) != keys3.preshared_key(1, 2)
    assert set(keys3.peer_preshared_keys(1)) == {0, 2}
    with pytest.raises(MeshKeyError):
        keys3.preshared_key(1, 1)
    with pytest.raises(MeshKeyError):
        keys3.public_key(9)


@pytest.mark.parametrize("ranks", [[0], [], [0, 0, 1], [0, -1], [0, True],
                                   [0, "1"]])
def test_cluster_keys_refuse_bad_ranks(ranks):
    with pytest.raises(MeshKeyError):
        ClusterMeshKeys.generate(ranks)


def test_cluster_keys_refuse_a_missing_or_foreign_preshared_key():
    pairs = {0: cm.generate_keypair(), 1: cm.generate_keypair(),
             2: cm.generate_keypair()}
    psk = cm.generate_preshared_key
    full = {(0, 1): psk(), (0, 2): psk(), (1, 2): psk()}
    ClusterMeshKeys(pairs, full)
    with pytest.raises(MeshKeyError):
        ClusterMeshKeys(pairs, {(0, 1): psk(), (0, 2): psk()})
    with pytest.raises(MeshKeyError):
        ClusterMeshKeys(pairs, {**full, (0, 9): psk()})
    with pytest.raises(MeshKeyError):
        ClusterMeshKeys(pairs, {**full, (1, 0): psk()})       # duplicate
    with pytest.raises(MeshKeyError):
        ClusterMeshKeys(pairs, {(0, 1): psk(), (0, 2): psk(),
                                (1, 2): pairs[1].private_key})  # wrong kind
    with pytest.raises(MeshKeyError):
        ClusterMeshKeys({0: pairs[0], 1: pairs[0]}, {(0, 1): psk()})


# --- key isolation -----------------------------------------------------------

def test_repr_str_and_format_never_show_a_secret(keys3):
    secret_values = _secrets_of(keys3)
    objects = [keys3, keys3.private_key(0), keys3.preshared_key(0, 1),
               WireGuardKeyPair(keys3.private_key(2))]
    configs = cm.render_cluster_configs(_members(keys3, CIDR), keys3,
                                        mesh_cidr=CIDR)
    objects += list(configs.values())
    for obj in objects:
        for text in (repr(obj), str(obj), f"{obj}", f"{obj!r}", f"{obj:>200}",
                     "%s %r" % (obj, obj), "{}".format(obj), repr([obj]),
                     repr({"k": obj})):
            _assert_no_secret(text, secret_values)
    assert "redacted" in repr(keys3.private_key(0))
    # The public key is shown, so a pair stays identifiable in logs.
    assert keys3.public_key(0) in repr(keys3)


def test_secret_holders_refuse_pickle_copy_and_mutation(keys3):
    pair = WireGuardKeyPair(keys3.private_key(0))
    configs = cm.render_cluster_configs(_members(keys3, CIDR), keys3,
                                        mesh_cidr=CIDR)
    for obj in (keys3, keys3.private_key(0), keys3.preshared_key(0, 1), pair,
                configs[0]):
        with pytest.raises(TypeError) as exc:
            pickle.dumps(obj)
        _assert_no_secret(str(exc.value), _secrets_of(keys3))
        with pytest.raises(TypeError):
            copy.copy(obj)
        with pytest.raises(TypeError):
            copy.deepcopy(obj)
        with pytest.raises(TypeError):
            vars(obj)
        with pytest.raises(AttributeError):
            obj._value = "x"


def test_logging_never_carries_a_secret(keys3, caplog):
    log = logging.getLogger("test.cluster_mesh")
    configs = cm.render_cluster_configs(_members(keys3, CIDR), keys3,
                                        mesh_cidr=CIDR)
    with caplog.at_level(logging.DEBUG, logger="test.cluster_mesh"):
        log.info("keys %s %r", keys3, keys3)
        log.info("secret %s", keys3.private_key(1))
        log.info("config %s summary %s", configs[1], configs[1].summary)
        log.info("all %s", configs)
        try:
            cm.derive_public_key(keys3.preshared_key(0, 1))
        except MeshKeyError:
            log.exception("derive failed")
        try:
            cm.render_wg_quick_config(
                _members(keys3, CIDR), rank=0,
                private_key=keys3.private_key(1),
                preshared_keys=keys3.peer_preshared_keys(0), mesh_cidr=CIDR)
        except MeshKeyError:
            log.exception("render failed")
    assert caplog.records
    _assert_no_secret(caplog.text, _secrets_of(keys3))
    for record in caplog.records:
        _assert_no_secret(record.getMessage(), _secrets_of(keys3))


def _failing_calls(keys):
    """Calls that fail while secrets are in play, one per failure path."""
    members = _members(keys, CIDR)
    private0 = keys.private_key(0)
    psk01 = keys.preshared_key(0, 1)
    swapped = [m if m.rank != 1 else
               MeshMember(1, m.mesh_ip, private0.reveal(), m.endpoint_host)
               for m in members]
    psk_as_public = [m if m.rank != 2 else
                     MeshMember(2, m.mesh_ip, psk01.reveal(), m.endpoint_host)
                     for m in members]
    # A secret with one character broken: still mostly the secret.
    damaged = private0.reveal()[:20] + "!" + private0.reveal()[21:]
    return [
        lambda: WireGuardSecret(_non_canonical(private0.reveal()),
                                kind=cm.PRIVATE_KEY),
        lambda: cm.derive_public_key(_non_canonical(private0.reveal())),
        lambda: WireGuardSecret(damaged, kind=cm.PRIVATE_KEY),
        lambda: cm.derive_public_key(damaged),
        lambda: WireGuardSecret(private0.reveal()[:-1], kind=cm.PRIVATE_KEY),
        lambda: WireGuardSecret(private0.reveal() + "\n",
                                kind=cm.PRESHARED_KEY),
        lambda: cm.derive_public_key(psk01),
        lambda: WireGuardKeyPair(psk01),
        lambda: cm.render_wg_quick_config(
            members, rank=0, private_key=keys.private_key(2),
            preshared_keys=keys.peer_preshared_keys(0), mesh_cidr=CIDR),
        lambda: cm.render_wg_quick_config(
            swapped, rank=0, private_key=private0,
            preshared_keys=keys.peer_preshared_keys(0), mesh_cidr=CIDR),
        lambda: cm.render_wg_quick_config(
            psk_as_public, rank=0, private_key=private0,
            preshared_keys=keys.peer_preshared_keys(0), mesh_cidr=CIDR),
        lambda: cm.render_wg_quick_config(
            members, rank=0, private_key=psk01,
            preshared_keys=keys.peer_preshared_keys(0), mesh_cidr=CIDR),
        lambda: cm.render_wg_quick_config(
            members, rank=0, private_key=private0,
            preshared_keys={1: private0, 2: psk01}, mesh_cidr=CIDR),
        lambda: cm.render_cluster_configs(
            swapped, keys, mesh_cidr=CIDR),
        lambda: ClusterMeshKeys({0: WireGuardKeyPair(private0),
                                 1: WireGuardKeyPair(private0)},
                                {(0, 1): psk01}),
        lambda: pickle.dumps(psk01),
    ]


def test_exceptions_never_carry_a_secret(keys3):
    secret_values = _secrets_of(keys3)
    for call in _failing_calls(keys3):
        with pytest.raises((MeshError, TypeError)) as caught:
            call()
        exc = caught.value
        formatted = "".join(traceback.format_exception(exc))
        _assert_no_secret(formatted, secret_values)
        _assert_no_secret(repr(exc), secret_values)
        _assert_no_secret(" ".join(map(str, exc.args)), secret_values)
        # No chained low-level error that might quote the input.
        if isinstance(exc, MeshError):
            assert exc.__cause__ is None
            assert exc.__context__ is None or exc.__suppress_context__


def test_swapped_secret_in_a_public_key_slot_is_refused(keys3):
    members = _members(keys3, CIDR)
    private0 = keys3.private_key(0)
    for rank, value in ((1, private0.reveal()),
                        (2, keys3.preshared_key(0, 1).reveal())):
        swapped = [m if m.rank != rank else
                   MeshMember(rank, m.mesh_ip, value, m.endpoint_host)
                   for m in members]
        with pytest.raises(MeshKeyError, match="secret"):
            cm.render_wg_quick_config(
                swapped, rank=0, private_key=private0,
                preshared_keys=keys3.peer_preshared_keys(0), mesh_cidr=CIDR)


def test_secret_equality_is_by_value_and_kind(keys3):
    value = keys3.private_key(0).reveal()
    assert WireGuardSecret(value, kind=cm.PRIVATE_KEY) == keys3.private_key(0)
    assert (WireGuardSecret(value, kind=cm.PRESHARED_KEY)
            != keys3.private_key(0))
    with pytest.raises(TypeError):
        hash(keys3.private_key(0))


# --------------------------------------------------------------------------
# 2. Addressing
# --------------------------------------------------------------------------

def test_default_supernet_avoids_the_known_ranges():
    net = cm.validate_mesh_supernet(cm.DEFAULT_MESH_SUPERNET)
    for reserved in ("10.128.0.0/9", "100.64.0.0/10", "172.17.0.0/16",
                     "169.254.0.0/16", "10.200.0.0/20", "10.96.0.0/12",
                     "10.0.0.0/16"):
        assert not net.overlaps(ipaddress.ip_network(reserved)), reserved
    assert net.is_private


@pytest.mark.parametrize("supernet", [
    "10.200.0.0/16",      # GCP europe-west9 is 10.200.0.0/20
    "10.0.0.0/8",         # contains GCP's 10.128.0.0/9
    "172.16.0.0/12",      # contains Docker's 172.17.0.0/16
    "172.17.0.0/16",
    "100.64.0.0/16",      # Tailscale / CGNAT, and not RFC 1918
    "169.254.0.0/16",
    "8.8.0.0/16",         # public
    "10.77.0.1/16",       # host bits set
    "10.77.0.0/25",       # smaller than one cluster block
    "10.0.0.0/7",
    "fd00::/64",
    "", None, "10.77.0.0",
])
def test_bad_supernets_are_refused(supernet):
    with pytest.raises(MeshConfigError):
        cm.validate_mesh_supernet(supernet)


def test_allocation_is_deterministic_and_skips_what_is_taken():
    assert cm.allocate_mesh_cidr([]) == "10.77.0.0/24"
    assert cm.allocate_mesh_cidr(["10.77.0.0/24"]) == "10.77.1.0/24"
    assert cm.allocate_mesh_cidr(["10.77.1.0/24", "10.77.0.0/24"]) \
        == "10.77.2.0/24"
    # A block that only partly overlaps an avoided network is skipped too.
    assert cm.allocate_mesh_cidr([], avoid=["10.77.0.128/25",
                                            "10.77.1.7/32"]) == "10.77.2.0/24"
    # Used ranges from another supernet do not block this one.
    assert cm.allocate_mesh_cidr(["192.168.5.0/24"]) == "10.77.0.0/24"
    assert cm.allocate_mesh_cidr([], supernet="192.168.64.0/23") \
        == "192.168.64.0/24"
    assert cm.allocate_mesh_cidr([], avoid=["fe80::/64"]) == "10.77.0.0/24"


def test_allocation_refuses_garbage_and_reports_exhaustion():
    with pytest.raises(MeshConfigError, match="could not be read"):
        cm.allocate_mesh_cidr(["not a cidr"])
    with pytest.raises(MeshConfigError):
        cm.allocate_mesh_cidr([None])
    with pytest.raises(MeshConfigError, match="no free"):
        cm.allocate_mesh_cidr(["192.168.64.0/24", "192.168.65.0/24"],
                              supernet="192.168.64.0/23")
    # A node route covering the whole supernet leaves nothing to hand out.
    with pytest.raises(MeshConfigError, match="no free"):
        cm.allocate_mesh_cidr([], avoid=["10.0.0.0/8"])


def test_node_address_is_network_plus_rank_plus_one():
    assert cm.mesh_address(CIDR, 0) == "10.77.3.1"
    assert cm.mesh_address(CIDR, 7) == "10.77.3.8"
    assert cm.mesh_address(CIDR, 253) == "10.77.3.254"
    for rank in (254, -1, True, 1.0, "1", None):
        with pytest.raises(MeshConfigError):
            cm.mesh_address(CIDR, rank)


@pytest.mark.parametrize("cidr", ["10.77.0.0/16", "10.77.3.0/25",
                                  "10.200.3.0/24", "203.0.113.0/24",
                                  "10.77.3.1/24", "garbage"])
def test_cluster_block_must_be_a_private_slash_24(cidr):
    with pytest.raises(MeshConfigError):
        cm.validate_mesh_cidr(cidr)


def test_cluster_block_must_sit_in_the_supernet_when_asked():
    cm.validate_mesh_cidr("10.77.9.0/24", supernet="10.77.0.0/16")
    with pytest.raises(MeshConfigError, match="outside"):
        cm.validate_mesh_cidr("10.78.9.0/24", supernet="10.77.0.0/16")


# --- overlap with a node's routes and addresses -----------------------------

ROUTES = [
    {"dst": "default", "gateway": "10.0.2.1", "dev": "eth0",
     "protocol": "dhcp", "prefsrc": "10.0.2.100", "metric": 100, "flags": []},
    {"dst": "10.0.2.0/24", "dev": "eth0", "protocol": "kernel",
     "scope": "link", "prefsrc": "10.0.2.100", "metric": 100, "flags": []},
    {"dst": "169.254.169.254", "gateway": "10.0.2.1", "dev": "eth0",
     "protocol": "dhcp", "prefsrc": "10.0.2.100", "metric": 100,
     "flags": []},
    {"dst": "172.17.0.0/16", "dev": "docker0", "protocol": "kernel",
     "scope": "link", "prefsrc": "172.17.0.1", "flags": ["linkdown"]},
]


def _link(index, name, addrs, *, flags=("BROADCAST", "MULTICAST", "UP",
                                       "LOWER_UP"),
          link_type="ether", operstate="UP"):
    return {"ifindex": index, "ifname": name, "flags": list(flags),
            "mtu": 1500, "qdisc": "mq", "operstate": operstate,
            "group": "default", "txqlen": 1000, "link_type": link_type,
            "addr_info": addrs}


def _inet(local, prefix, label):
    return {"family": "inet", "local": local, "prefixlen": prefix,
            "scope": "global", "label": label,
            "valid_life_time": 4294967295, "preferred_life_time": 4294967295}


ADDRS = [
    _link(1, "lo", [_inet("127.0.0.1", 8, "lo"),
                    {"family": "inet6", "local": "::1", "prefixlen": 128,
                     "scope": "host"}],
          flags=("LOOPBACK", "UP", "LOWER_UP"), link_type="loopback",
          operstate="UNKNOWN"),
    _link(2, "eth0", [_inet("10.0.2.100", 24, "eth0"),
                      {"family": "inet6", "local": "fe80::17ff:fe00:aabb",
                       "prefixlen": 64, "scope": "link"}]),
    _link(3, "docker0", [_inet("172.17.0.1", 16, "docker0")],
          flags=("NO-CARRIER", "BROADCAST", "MULTICAST", "UP"),
          operstate="DOWN"),
]


def test_overlap_clear_on_a_typical_node():
    report = cm.check_mesh_overlap(CIDR, ip_route_json=json.dumps(ROUTES),
                                   ip_addr_json=json.dumps(ADDRS))
    assert report.state == "clear" and report.overlaps == ()


def test_overlap_finds_routes_and_addresses_inside_and_around_the_block():
    routes = ROUTES + [
        {"dst": "10.77.3.0/26", "dev": "eth1", "protocol": "kernel",
         "flags": []},
        {"dst": "10.0.0.0/8", "gateway": "10.0.2.1", "dev": "eth0",
         "flags": []},
    ]
    addrs = ADDRS + [_link(4, "eth1", [_inet("10.77.3.9", 26, "eth1")])]
    report = cm.check_mesh_overlap(CIDR, ip_route_json=json.dumps(routes),
                                   ip_addr_json=json.dumps(addrs))
    assert report.state == "overlap"
    found = {(o.source, o.network, o.device, o.relation)
             for o in report.overlaps}
    assert found == {
        ("route", "10.77.3.0/26", "eth1", "inside_mesh"),
        ("route", "10.0.0.0/8", "eth0", "contains_mesh"),
        ("address", "10.77.3.0/26", "eth1", "inside_mesh"),
    }
    # The overlaps feed straight back into allocation as networks to avoid.
    assert cm.allocate_mesh_cidr(
        [], supernet="192.168.0.0/16",
        avoid=[o.network for o in report.overlaps]) == "192.168.0.0/24"


def test_overlap_ignores_the_mesh_own_route_and_address():
    routes = ROUTES + [{"dst": CIDR, "dev": "wg-manifold",
                        "protocol": "kernel", "scope": "link",
                        "prefsrc": "10.77.3.1", "flags": []}]
    addrs = ADDRS + [_link(5, "wg-manifold", [_inet("10.77.3.1", 24,
                                                     "wg-manifold")],
                           flags=("POINTOPOINT", "NOARP", "UP", "LOWER_UP"),
                           link_type="none", operstate="UNKNOWN")]
    report = cm.check_mesh_overlap(CIDR, ip_route_json=json.dumps(routes),
                                   ip_addr_json=json.dumps(addrs))
    assert report.state == "clear"
    # ...but the same range on ANOTHER interface is a real collision.
    routes[-1] = {**routes[-1], "dev": "eth1"}
    report = cm.check_mesh_overlap(CIDR, ip_route_json=json.dumps(routes),
                                   ip_addr_json=json.dumps(addrs))
    assert report.state == "overlap"


@pytest.mark.parametrize("route_text,addr_text", [
    (None, json.dumps(ADDRS)),
    ("", json.dumps(ADDRS)),
    ("mock output of: ip -j route", json.dumps(ADDRS)),
    (json.dumps(ROUTES), "mock output of: ip -j addr"),
    (json.dumps({"dst": "default"}), json.dumps(ADDRS)),
    (json.dumps(ROUTES + [{"dev": "eth9"}]), json.dumps(ADDRS)),
    (json.dumps(ROUTES + [{"dst": "10.77.300.0/24"}]), json.dumps(ADDRS)),
    (json.dumps(ROUTES), json.dumps(ADDRS + [_link(9, "x", [
        {"family": "inet", "local": "10.77.3.5"}])])),
    (json.dumps(ROUTES), json.dumps(ADDRS + [{"addr_info": []}])),
])
def test_overlap_unreadable_input_is_unknown(route_text, addr_text):
    report = cm.check_mesh_overlap(CIDR, ip_route_json=route_text,
                                   ip_addr_json=addr_text)
    assert report.state == "unknown" and report.reason


# --------------------------------------------------------------------------
# 3. Mesh IP validation
# --------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["tailscale", "wireguard"])
@pytest.mark.parametrize("address", ["8.8.8.8", "100.0.0.1", "100.128.0.1",
                                     "100.63.255.255", "1.1.1.1",
                                     "203.0.113.10"])
def test_public_addresses_are_refused(mode, address):
    check = cm.check_mesh_ip(address, mode=mode, mesh_cidr=CIDR,
                             reported_tailnet_ip=address)
    assert not check.accepted
    with pytest.raises(MeshAddressRefused):
        cm.require_mesh_ip(address, mode=mode, mesh_cidr=CIDR,
                           reported_tailnet_ip=address)


def test_a_tailnet_address_needs_the_nodes_own_report():
    assert cm.check_mesh_ip("100.64.0.1", mode="tailscale",
                            reported_tailnet_ip="100.64.0.1").accepted
    assert cm.require_mesh_ip("100.127.255.254", mode="tailscale",
                              reported_tailnet_ip="100.127.255.254") \
        == "100.127.255.254"
    refused = [
        cm.check_mesh_ip("100.64.0.1", mode="tailscale"),
        cm.check_mesh_ip("100.64.0.1", mode="tailscale",
                         reported_tailnet_ip="100.64.0.2"),
        cm.check_mesh_ip("100.64.0.1", mode="tailscale",
                         reported_tailnet_ip="garbage"),
        # In the mesh block is not on the tailnet.
        cm.check_mesh_ip("10.77.3.2", mode="tailscale",
                         reported_tailnet_ip="10.77.3.2"),
    ]
    assert not any(c.accepted for c in refused)


@pytest.mark.parametrize("address", [
    "127.0.0.1", "0.0.0.0", "169.254.169.254", "224.0.0.1",
    "255.255.255.255", "240.0.0.1", "::1", "::ffff:10.77.3.2",
    "fd7a:115c:a1e0::1", "10.77.3.2\n", " 10.77.3.2", "10.77.3.2/32",
    "010.77.3.2", "", None, 167969538, "mock output of: tailscale ip -4",
])
@pytest.mark.parametrize("mode", ["tailscale", "wireguard"])
def test_non_mesh_shapes_are_refused(mode, address):
    reported = address if isinstance(address, str) else None
    assert not cm.check_mesh_ip(address, mode=mode, mesh_cidr=CIDR,
                                reported_tailnet_ip=reported).accepted


def test_wireguard_addresses_must_be_inside_this_clusters_block():
    assert cm.check_mesh_ip("10.77.3.2", mode="wireguard",
                            mesh_cidr=CIDR).accepted
    assert cm.require_mesh_ip("10.77.3.1", mode="wireguard", mesh_cidr=CIDR,
                              rank=0) == "10.77.3.1"
    for address in ("10.77.4.2", "10.77.3.0", "10.77.3.255", "192.168.1.5"):
        assert not cm.check_mesh_ip(address, mode="wireguard",
                                    mesh_cidr=CIDR).accepted
    # Right block, wrong rank.
    assert not cm.check_mesh_ip("10.77.3.3", mode="wireguard",
                                mesh_cidr=CIDR, rank=0).accepted
    assert not cm.check_mesh_ip("10.77.3.2", mode="wireguard").accepted
    assert not cm.check_mesh_ip("10.77.3.2", mode="wireguard",
                                mesh_cidr="8.8.8.0/24").accepted
    assert not cm.check_mesh_ip("10.77.3.2", mode="ray").accepted


# --------------------------------------------------------------------------
# 4. wg-quick config rendering
# --------------------------------------------------------------------------

def test_each_config_names_exactly_the_other_members(keys3):
    configs = cm.render_cluster_configs(_members(keys3, CIDR), keys3,
                                        mesh_cidr=CIDR)
    assert sorted(configs) == [0, 1, 2]
    for rank, config in configs.items():
        sections = _parse_ini(config.reveal())
        assert [name for name, _ in sections] == ["[Interface]", "[Peer]",
                                                  "[Peer]"]
        iface = sections[0][1]
        assert iface["PrivateKey"] == [keys3.private_key(rank).reveal()]
        assert iface["Address"] == [f"{cm.mesh_address(CIDR, rank)}/24"]
        assert iface["ListenPort"] == ["51820"]
        assert "MTU" not in iface and "Table" not in iface
        assert "SaveConfig" not in iface and "PostUp" not in iface
        peers = [fields for name, fields in sections[1:]]
        peer_keys = {p["PublicKey"][0] for p in peers}
        expected = {keys3.public_key(r) for r in keys3.ranks if r != rank}
        assert peer_keys == expected
        for peer in peers:
            other = next(r for r in keys3.ranks
                         if keys3.public_key(r) == peer["PublicKey"][0])
            assert peer["AllowedIPs"] == [f"{cm.mesh_address(CIDR, other)}/32"]
            assert peer["PresharedKey"] == [
                keys3.preshared_key(rank, other).reveal()]
            assert peer["Endpoint"] == [f"203.0.113.{10 + other}:51820"]
            assert peer["PersistentKeepalive"] == ["25"]
        # Its own public key never appears as a peer.
        assert keys3.public_key(rank) not in peer_keys
        # And no other node's PRIVATE key is in this node's file.
        for other in keys3.ranks:
            if other != rank:
                assert keys3.private_key(other).reveal() not in config.reveal()


def test_rendering_is_deterministic(keys3):
    members = _members(keys3, CIDR)
    first = cm.render_cluster_configs(members, keys3, mesh_cidr=CIDR)
    shuffled = list(members)
    random.Random(3).shuffle(shuffled)
    second = cm.render_cluster_configs(shuffled, keys3, mesh_cidr=CIDR)
    for rank in keys3.ranks:
        assert first[rank].reveal() == second[rank].reveal()
        assert first[rank] == second[rank]
        assert first[rank].summary == second[rank].summary
    # Peers in rank order.
    peers = re.findall(r"^# rank (\d+)$", first[1].reveal(), re.M)
    assert peers == ["0", "2"]


def test_summary_carries_no_secret_and_matches_the_text(keys3):
    configs = cm.render_cluster_configs(_members(keys3, CIDR), keys3,
                                        mesh_cidr=CIDR)
    summary = configs[0].summary
    _assert_no_secret(json.dumps(summary), _secrets_of(keys3))
    assert summary["path"] == "/etc/wireguard/wg-manifold.conf"
    assert summary["file_mode"] == "0600"
    assert summary["address"] == "10.77.3.1/24"
    assert [p["rank"] for p in summary["peers"]] == [1, 2]
    assert summary["peers"][0]["allowed_ips"] == ["10.77.3.2/32"]
    summary["peers"].clear()                 # a copy: the config is untouched
    assert len(configs[0].summary["peers"]) == 2


def test_options_mtu_keepalive_ports_and_endpoints(keys3):
    members = _members(keys3, CIDR)
    members[1] = MeshMember(1, members[1].mesh_ip, members[1].public_key,
                            "2001:DB8::7", listen_port=51999)
    members[2] = MeshMember(2, members[2].mesh_ip, members[2].public_key,
                            "Node-2.Example.COM")
    config = cm.render_wg_quick_config(
        members, rank=0, private_key=keys3.private_key(0),
        preshared_keys=keys3.peer_preshared_keys(0), mesh_cidr=CIDR,
        persistent_keepalive=None, mtu=1380, interface="wg-c1")
    sections = _parse_ini(config.reveal())
    assert sections[0][1]["MTU"] == ["1380"]
    assert sections[1][1]["Endpoint"] == ["[2001:db8::7]:51999"]
    assert sections[2][1]["Endpoint"] == ["node-2.example.com:51820"]
    assert all("PersistentKeepalive" not in s for _, s in sections)
    assert config.summary["path"] == "/etc/wireguard/wg-c1.conf"
    # rank 1's own ListenPort follows its member entry.
    config1 = cm.render_wg_quick_config(
        members, rank=1, private_key=keys3.private_key(1),
        preshared_keys=keys3.peer_preshared_keys(1), mesh_cidr=CIDR)
    assert _parse_ini(config1.reveal())[0][1]["ListenPort"] == ["51999"]


@pytest.mark.parametrize("host", [
    "203.0.113.11\n[Peer]", "203.0.113.11 ", "a b", "", None,
    "127.0.0.1", "0.0.0.0", "169.254.1.1", "224.0.0.5", "::1",
    "fe80::1%eth0", "10.77.3.200", "1.2.3", "-bad.example", "bad_host",
    "x" * 254,
])
def test_endpoints_that_could_break_the_file_or_the_route_are_refused(
        keys3, host):
    members = _members(keys3, CIDR)
    members[1] = MeshMember(1, members[1].mesh_ip, members[1].public_key, host)
    with pytest.raises(MeshConfigError):
        cm.render_wg_quick_config(
            members, rank=0, private_key=keys3.private_key(0),
            preshared_keys=keys3.peer_preshared_keys(0), mesh_cidr=CIDR)


def test_member_list_inconsistencies_are_refused(keys3):
    good = _members(keys3, CIDR)
    kwargs = dict(rank=0, private_key=keys3.private_key(0),
                  preshared_keys=keys3.peer_preshared_keys(0),
                  mesh_cidr=CIDR)
    bad_lists = [
        good[:1],                                                 # alone
        good + [good[1]],                                         # dup rank
        [good[0], MeshMember(1, "10.77.3.9", good[1].public_key,
                             "203.0.113.11"), good[2]],           # wrong ip
        [good[0], MeshMember(1, good[1].mesh_ip, good[2].public_key,
                             "203.0.113.11"), good[2]],           # dup key
        [good[0], MeshMember(1, good[1].mesh_ip, "not-a-key",
                             "203.0.113.11"), good[2]],
        [good[0], MeshMember(1, good[1].mesh_ip, good[1].public_key,
                             "203.0.113.11", listen_port=0), good[2]],
        [good[0], MeshMember(300, "10.77.3.45", good[1].public_key,
                             "203.0.113.11"), good[2]],
        "not a list",
        [good[0], {"rank": 1}],
    ]
    for members in bad_lists:
        with pytest.raises(MeshError):
            cm.render_wg_quick_config(members, **kwargs)


def test_preshared_keys_must_match_the_peers_exactly(keys3):
    members = _members(keys3, CIDR)
    psks = keys3.peer_preshared_keys(0)
    base = dict(rank=0, private_key=keys3.private_key(0), mesh_cidr=CIDR)
    with pytest.raises(MeshKeyError):
        cm.render_wg_quick_config(members, preshared_keys={1: psks[1]},
                                  **base)
    with pytest.raises(MeshConfigError, match="not one of this node's peers"):
        cm.render_wg_quick_config(
            members, preshared_keys={**psks, 7: cm.generate_preshared_key()},
            **base)
    with pytest.raises(MeshConfigError):
        cm.render_wg_quick_config(
            members, preshared_keys={**psks, 0: cm.generate_preshared_key()},
            **base)


def test_a_private_key_that_does_not_match_the_member_list_is_refused(keys3):
    members = _members(keys3, CIDR)
    with pytest.raises(MeshKeyError, match="does not match"):
        cm.render_wg_quick_config(
            members, rank=0, private_key=cm.generate_keypair().private_key,
            preshared_keys=keys3.peer_preshared_keys(0), mesh_cidr=CIDR)
    with pytest.raises(MeshConfigError):
        cm.render_wg_quick_config(
            members, rank=5, private_key=keys3.private_key(0),
            preshared_keys=keys3.peer_preshared_keys(0), mesh_cidr=CIDR)


def test_cluster_render_refuses_members_and_keys_that_disagree(keys3):
    other = ClusterMeshKeys.generate([0, 1, 2])
    with pytest.raises(MeshKeyError):
        cm.render_cluster_configs(_members(other, CIDR), keys3,
                                  mesh_cidr=CIDR)
    with pytest.raises(MeshConfigError):
        cm.render_cluster_configs(_members(keys3, CIDR)[:2], keys3,
                                  mesh_cidr=CIDR)
    with pytest.raises(MeshKeyError):
        cm.render_cluster_configs(_members(keys3, CIDR), {"0": "x"},
                                  mesh_cidr=CIDR)


@pytest.mark.parametrize("kwargs", [
    {"interface": "wg-manifold-too-long"}, {"interface": "wg 0"},
    {"interface": ""}, {"persistent_keepalive": 0},
    {"persistent_keepalive": 70000}, {"persistent_keepalive": True},
    {"mtu": 100}, {"mtu": 65536}, {"mtu": "1420"},
    {"mesh_cidr": "10.200.0.0/24"},
])
def test_bad_settings_are_refused(keys3, kwargs):
    args = dict(rank=0, private_key=keys3.private_key(0),
                preshared_keys=keys3.peer_preshared_keys(0), mesh_cidr=CIDR)
    args.update(kwargs)
    with pytest.raises(MeshConfigError):
        cm.render_wg_quick_config(_members(keys3, CIDR), **args)


def test_eight_node_cluster_renders_seven_peers_each():
    keys = ClusterMeshKeys.generate(range(8))
    configs = cm.render_cluster_configs(_members(keys, CIDR), keys,
                                        mesh_cidr=CIDR)
    for rank, config in configs.items():
        assert config.reveal().count("[Peer]") == 7
        assert len(config.summary["peers"]) == 7
    # Both ends of every tunnel hold the same preshared key.
    for a in range(8):
        for b in range(a + 1, 8):
            psk = keys.preshared_key(a, b).reveal()
            assert psk in configs[a].reveal() and psk in configs[b].reveal()


# --------------------------------------------------------------------------
# 5. Hostnames
# --------------------------------------------------------------------------

LAMBDA_RULE = re.compile(r"^[a-z0-9][0-9a-z-]{0,62}$")
TAILSCALE_RULE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")


def test_node_hostnames_satisfy_lambda_and_tailscale():
    short = cm.cluster_short_id("a1b2c3d4e5f6")
    for rank in (0, 1, 7, 253):
        name = cm.node_hostname(short, rank)
        assert name == f"manifold-c-a1b2c3d4e5f6-n{rank}"
        assert LAMBDA_RULE.match(name) and TAILSCALE_RULE.match(name)
        assert cm.is_valid_node_hostname(name)


def test_cluster_short_id_from_real_shapes():
    assert cm.cluster_short_id("A1B2C3D4E5F6") == "a1b2c3d4e5f6"
    assert cm.cluster_short_id("123e4567-e89b-12d3-a456-426614174000") \
        == "123e4567e89b"
    for bad in ("", "--", "a_b", "clu$ter", "naïve", None, 12):
        with pytest.raises(MeshConfigError):
            cm.cluster_short_id(bad)


@pytest.mark.parametrize("short,rank", [
    ("", 0), ("ABC", 0), ("a-b", 0), ("a_b", 0), ("x" * 13, 0),
    (None, 0), ("abc", -1), ("abc", True), ("abc", "1"),
])
def test_bad_hostname_parts_are_refused(short, rank):
    with pytest.raises(MeshConfigError):
        cm.node_hostname(short, rank)


@pytest.mark.parametrize("name,ok", [
    ("manifold-c-abc-n0", True), ("-abc", False), ("abc-", False),
    ("Abc", False), ("a" * 63, True), ("a" * 64, False), ("a.b", False),
    ("", False), (None, False),
])
def test_hostname_rule_is_the_intersection(name, ok):
    assert cm.is_valid_node_hostname(name) is ok


# --------------------------------------------------------------------------
# 6. Parsers
# --------------------------------------------------------------------------

MOCK = "mock output of: {}"   # what MockSSHConnection.run answers


@pytest.mark.parametrize("text,ip", [
    ("100.101.102.103\n", "100.101.102.103"),
    ("  100.64.0.1  \n\n", "100.64.0.1"),
])
def test_tailscale_ip_parsed(text, ip):
    report = cm.parse_tailscale_ip4(text)
    assert report.state == "known" and report.ip == ip


@pytest.mark.parametrize("text", [
    None, "", "\n", "100.0.0.1\n", "100.128.0.1", "8.8.8.8",
    "100.101.102.103\n100.101.102.104\n", "fd7a:115c:a1e0::1",
    MOCK.format("tailscale ip -4"),
    "Logged out.", "failed to connect to local tailscaled",
])
def test_tailscale_ip_unreadable_is_unknown(text):
    report = cm.parse_tailscale_ip4(text)
    assert report.state == "unknown" and report.ip is None


# --- wg show dump -----------------------------------------------------------

def _dump(keys: ClusterMeshKeys, rank: int, *, handshakes: dict,
          endpoints=None, allowed=None, psk=True, keepalive="25",
          iface_key=None) -> str:
    """`wg show wg-manifold dump` as the kernel would print it for rank."""
    lines = ["\t".join([keys.private_key(rank).reveal(),
                        iface_key or keys.public_key(rank), "51820", "off"])]
    for other in keys.ranks:
        if other == rank:
            continue
        endpoint = (endpoints or {}).get(other, f"203.0.113.{10 + other}:51820")
        allowed_ips = (allowed or {}).get(
            other, f"{cm.mesh_address(CIDR, other)}/32")
        lines.append("\t".join([
            keys.public_key(other),
            keys.preshared_key(rank, other).reveal() if psk else "(none)",
            endpoint, allowed_ips, str(handshakes.get(other, 0)),
            "123456", "654321", keepalive]))
    return "\n".join(lines) + "\n"


def test_wg_dump_parsed_into_handshake_states(keys3):
    text = _dump(keys3, 0, handshakes={1: NOW - 30, 2: NOW - 600})
    report = cm.parse_wg_show_dump(text, now_epoch=NOW)
    assert report.state == "ok"
    assert report.public_key == keys3.public_key(0)
    assert report.listen_port == 51820
    peer1 = report.peer(keys3.public_key(1))
    peer2 = report.peer(keys3.public_key(2))
    assert peer1.handshake == "recent" and peer1.handshake_age_seconds == 30
    assert peer2.handshake == "stale" and peer2.handshake_age_seconds == 600
    assert peer1.allowed_ips == ("10.77.3.2/32",)
    assert peer1.endpoint == "203.0.113.11:51820"
    assert peer1.has_preshared_key and peer1.persistent_keepalive == 25
    assert (peer1.transfer_rx, peer1.transfer_tx) == (123456, 654321)
    assert report.peer(keys3.public_key(0)) is None


def test_wg_dump_report_keeps_no_secret(keys3):
    text = _dump(keys3, 1, handshakes={0: NOW - 5, 2: NOW - 5})
    report = cm.parse_wg_show_dump(text, now_epoch=NOW)
    for rendered in (repr(report), str(report), json.dumps(report.to_dict())):
        _assert_no_secret(rendered, _secrets_of(keys3))


def test_wg_dump_handshake_edge_cases(keys3):
    never = cm.parse_wg_show_dump(_dump(keys3, 0, handshakes={}),
                                  now_epoch=NOW)
    assert {p.handshake for p in never.peers} == {"never"}
    assert all(p.latest_handshake is None for p in never.peers)
    # No node clock: an age cannot be computed, so it is not "recent".
    no_clock = cm.parse_wg_show_dump(
        _dump(keys3, 0, handshakes={1: NOW - 5, 2: 0}), now_epoch=None)
    states = {p.public_key: p.handshake for p in no_clock.peers}
    assert states[keys3.public_key(1)] == "unknown"
    assert states[keys3.public_key(2)] == "never"
    # A handshake in the node's future is not trusted either.
    future = cm.parse_wg_show_dump(
        _dump(keys3, 0, handshakes={1: NOW + 60}), now_epoch=NOW)
    assert future.peer(keys3.public_key(1)).handshake == "unknown"
    # Exactly Reject-After-Time old is stale.
    edge = cm.parse_wg_show_dump(
        _dump(keys3, 0, handshakes={1: NOW - 180, 2: NOW - 179}),
        now_epoch=NOW)
    assert edge.peer(keys3.public_key(1)).handshake == "stale"
    assert edge.peer(keys3.public_key(2)).handshake == "recent"


def test_wg_dump_variants_that_are_still_readable(keys3):
    text = _dump(keys3, 0, handshakes={1: NOW - 1},
                 endpoints={1: "[2001:db8::7]:51820", 2: "(none)"},
                 allowed={1: "10.77.3.2/32,10.77.9.0/24", 2: "(none)"},
                 psk=False, keepalive="off")
    report = cm.parse_wg_show_dump(text, now_epoch=NOW)
    assert report.state == "ok"
    p1, p2 = report.peer(keys3.public_key(1)), report.peer(keys3.public_key(2))
    assert p1.endpoint == "[2001:db8::7]:51820" and p2.endpoint is None
    assert p1.allowed_ips == ("10.77.3.2/32", "10.77.9.0/24")
    assert p2.allowed_ips == ()
    assert not p1.has_preshared_key and p1.persistent_keepalive is None
    # An interface with no peers is a readable, empty answer.
    alone = "(none)\t" + keys3.public_key(0) + "\t51820\toff\n"
    report = cm.parse_wg_show_dump(alone, now_epoch=NOW)
    assert report.state == "ok" and report.peers == ()


def test_wg_dump_garbage_is_unknown(keys3):
    good = _dump(keys3, 0, handshakes={1: NOW - 5})
    variants = [
        None, "", MOCK.format("wg show wg-manifold dump"),
        "Unable to access interface: No such device",
        good.replace("\t", " "),                       # spaces, not tabs
        good.replace("51820\toff", "51820"),            # short interface line
        good + "garbage\tline\n",
        good.replace("\t123456\t", "\tlots\t"),
        good.replace("\t25\n", "\tsoon\n"),
        good.replace("203.0.113.11:51820", "203.0.113.11:99999"),
        good.replace("10.77.3.2/32", "10.77.3.2/99"),
        "wg-manifold\t" + good,                         # `wg show all dump`
    ]
    for text in variants:
        report = cm.parse_wg_show_dump(text, now_epoch=NOW)
        assert report.state == "unknown", text
        assert report.peers == () and report.reason
    assert cm.parse_wg_show_dump(good, now_epoch=-1).state == "unknown"
    assert cm.parse_wg_show_dump(good, now_epoch="now").state == "unknown"


# --- ping -------------------------------------------------------------------

PING_OK = """\
PING 10.77.3.2 (10.77.3.2) 56(84) bytes of data.
64 bytes from 10.77.3.2: icmp_seq=1 ttl=64 time=0.512 ms

--- 10.77.3.2 ping statistics ---
1 packets transmitted, 1 received, 0% packet loss, time 0ms
rtt min/avg/max/mdev = 0.512/0.512/0.512/0.000 ms
"""

PING_LOST = """\
PING 10.77.3.2 (10.77.3.2) 56(84) bytes of data.

--- 10.77.3.2 ping statistics ---
1 packets transmitted, 0 received, 100% packet loss, time 0ms

"""

PING_HOST_UNREACHABLE = """\
PING 10.77.3.2 (10.77.3.2) 56(84) bytes of data.
From 10.77.3.1 icmp_seq=1 Destination Host Unreachable

--- 10.77.3.2 ping statistics ---
1 packets transmitted, 0 received, +1 errors, 100% packet loss, time 0ms
"""

PING_BUSYBOX = """\
PING 10.77.3.2 (10.77.3.2): 56 data bytes
64 bytes from 10.77.3.2: seq=0 ttl=64 time=0.123 ms

--- 10.77.3.2 ping statistics ---
1 packets transmitted, 1 packets received, 0% packet loss
round-trip min/avg/max = 0.123/0.123/0.123 ms
"""


def test_ping_reached():
    for text in (PING_OK, PING_BUSYBOX):
        report = cm.parse_ping(text, target="10.77.3.2", exit_status=0)
        assert report.state == "reached"
        assert (report.transmitted, report.received) == (1, 1)
    assert cm.parse_ping(PING_OK, target="10.77.3.2").state == "reached"


def test_ping_not_reached():
    for text in (PING_LOST, PING_HOST_UNREACHABLE):
        report = cm.parse_ping(text, target="10.77.3.2", exit_status=1)
        assert report.state == "not_reached" and report.received == 0


@pytest.mark.parametrize("text,status", [
    (None, None), ("", 0), (MOCK.format("ping -c 1 -W 2 10.77.3.2"), 0),
    ("ping: connect: Network is unreachable\n", 2),
    ("bash: ping: command not found\n", 127),
    ("10.77.3.2 is alive\n", 0),
    (PING_OK.replace("10.77.3.2", "10.77.3.3"), 0),           # other target
    (PING_OK.replace("64 bytes from 10.77.3.2", "64 bytes from 8.8.8.8"), 0),
    (PING_OK, 1),                                              # contradiction
    (PING_LOST, 0),                                            # contradiction
    (PING_OK.replace("1 packets transmitted, 1 received",
                     "1 packets transmitted, 3 received"), 0),
    (PING_OK.split("\n--- ")[0], 0),                          # no statistics
    (PING_OK.replace("64 bytes from 10.77.3.2: icmp_seq=1 ttl=64 "
                     "time=0.512 ms", ""), 0),                 # counted, none shown
    (PING_LOST.replace("\n\n---", "\n64 bytes from 10.77.3.2: x\n\n---"), 1),
])
def test_ping_anything_else_is_unknown(text, status):
    assert cm.parse_ping(text, target="10.77.3.2",
                         exit_status=status).state == "unknown"


def test_ping_target_must_be_an_address():
    with pytest.raises(MeshConfigError):
        cm.parse_ping(PING_OK, target="node-1")


# --- tailscale ping ----------------------------------------------------------

TS_DIRECT = """\
pong from manifold-c-abc-n1 (100.101.0.2) via DERP(nyc) in 130ms
pong from manifold-c-abc-n1 (100.101.0.2) via DERP(nyc) in 37ms
pong from manifold-c-abc-n1 (100.101.0.2) via 140.82.13.138:41641 in 35ms
"""
TS_DERP = """\
pong from manifold-c-abc-n1 (100.101.0.2) via DERP(tor) in 53ms
pong from manifold-c-abc-n1 (100.101.0.2) via DERP(tor) in 196ms
"""
TS_PEER_RELAY = """\
pong from manifold-c-abc-n1 (100.101.0.2) via DERP(lax) in 40ms
pong from manifold-c-abc-n1 (100.101.0.2) via peer-relay(192.168.64.2:7777:vni:1) in 4ms
direct connection not established
"""


@pytest.mark.parametrize("text,path", [
    (TS_DIRECT, "direct"), (TS_DERP, "derp"), (TS_PEER_RELAY, "peer_relay"),
    (TS_DIRECT.replace("140.82.13.138:41641", "[2001:db8::9]:41641"),
     "direct"),
])
def test_tailscale_ping_paths(text, path):
    report = cm.parse_tailscale_ping(text, target="100.101.0.2")
    assert report.state == "reached" and report.path == path


@pytest.mark.parametrize("text", [
    None, "", MOCK.format("tailscale ping 100.101.0.2"),
    "timeout waiting for ping reply\n",
    TS_DIRECT.replace("100.101.0.2", "100.101.0.9"),
])
def test_tailscale_ping_unproven_is_unknown(text):
    report = cm.parse_tailscale_ping(text, target="100.101.0.2")
    assert report.state == "unknown" and report.path is None


def test_tailscale_ping_unreadable_path_is_reached_but_pathless():
    text = "pong from n1 (100.101.0.2) via somewhere-new in 3ms\n"
    report = cm.parse_tailscale_ping(text, target="100.101.0.2")
    assert report.state == "reached" and report.path is None


# --- fabric and interfaces ---------------------------------------------------

def _ip_link(*extra, wg_flags=("POINTOPOINT", "NOARP", "UP", "LOWER_UP"),
             with_wg=True):
    links = [
        {"ifindex": 1, "ifname": "lo", "flags": ["LOOPBACK", "UP",
                                                 "LOWER_UP"],
         "mtu": 65536, "operstate": "UNKNOWN", "link_type": "loopback"},
        {"ifindex": 2, "ifname": "eth0",
         "flags": ["BROADCAST", "MULTICAST", "UP", "LOWER_UP"],
         "mtu": 1500, "operstate": "UP", "link_type": "ether"},
    ]
    if with_wg:
        links.append({"ifindex": 5, "ifname": "wg-manifold",
                      "flags": list(wg_flags), "mtu": 1420,
                      "operstate": "UNKNOWN", "link_type": "none"})
    links.extend(extra)
    return json.dumps(links)


IB_ACTIVE = """\
/sys/class/infiniband/mlx5_0/ports/1/state:4: ACTIVE
/sys/class/infiniband/mlx5_0/ports/1/link_layer:InfiniBand
/sys/class/infiniband/mlx5_1/ports/1/state:1: DOWN
/sys/class/infiniband/mlx5_1/ports/1/link_layer:InfiniBand
"""
ROCE_ACTIVE = """\
/sys/class/infiniband/mlx5_0/ports/1/state:4: ACTIVE
/sys/class/infiniband/mlx5_0/ports/1/link_layer:Ethernet
"""
ALL_DOWN = """\
/sys/class/infiniband/mlx5_0/ports/1/state:1: DOWN
/sys/class/infiniband/mlx5_0/ports/1/link_layer:InfiniBand
/sys/class/infiniband/mlx5_0/ports/2/state:5: ACTIVE_DEFER
/sys/class/infiniband/mlx5_0/ports/2/link_layer:Ethernet
"""
SOFT_ROCE = """\
/sys/class/infiniband/rxe0/ports/1/state:4: ACTIVE
/sys/class/infiniband/rxe0/ports/1/link_layer:Ethernet
"""


def test_fabric_none_pins_nccl_and_gloo_to_the_mesh():
    report = cm.assess_fabric(rdma_sysfs="", ip_link_json=_ip_link(),
                              mesh_interface="wg-manifold")
    assert report.rdma_state == "none"
    assert report.nccl_would_use_rdma is False
    assert report.mesh_interface_state == "up"
    assert report.nccl_socket_ifname == "=wg-manifold"
    assert report.gloo_socket_ifname == "wg-manifold"
    assert report.socket_env() == {"NCCL_SOCKET_IFNAME": "=wg-manifold",
                                   "GLOO_SOCKET_IFNAME": "wg-manifold",
                                   "NCCL_SOCKET_FAMILY": "AF_INET"}
    assert {d.name for d in report.netdevs} == {"lo", "eth0", "wg-manifold"}
    json.dumps(report.to_dict())


@pytest.mark.parametrize("text,link_layer", [(IB_ACTIVE, "InfiniBand"),
                                             (ROCE_ACTIVE, "Ethernet")])
def test_active_fabric_is_reported_as_detected(text, link_layer):
    ib_netdev = {"ifindex": 7, "ifname": "ib0", "flags": ["UP", "LOWER_UP"],
                 "operstate": "UP", "link_type": "infiniband"}
    report = cm.assess_fabric(rdma_sysfs=text,
                              ip_link_json=_ip_link(ib_netdev),
                              mesh_interface="wg-manifold")
    assert report.rdma_state == "detected"
    assert [(p.device, p.port, p.link_layer) for p in report.fabric_ports] \
        == [("mlx5_0", 1, link_layer)]
    assert report.nccl_would_use_rdma is True
    assert any("NCCL_IB_DISABLE=1" in note for note in report.notes)
    # Detected is reported, not acted on: the socket path is still the mesh.
    assert report.nccl_socket_ifname == "=wg-manifold"
    if text == IB_ACTIVE:
        assert any("ib0" in note for note in report.notes)


def test_ports_that_are_not_active_are_not_a_fabric():
    report = cm.assess_fabric(rdma_sysfs=ALL_DOWN, ip_link_json=_ip_link(),
                              mesh_interface="wg-manifold")
    assert report.rdma_state == "none" and report.fabric_ports == ()
    assert report.nccl_would_use_rdma is False
    assert len(report.rdma_ports) == 2


def test_software_roce_is_not_a_fabric_but_nccl_may_use_it():
    report = cm.assess_fabric(rdma_sysfs=SOFT_ROCE, ip_link_json=_ip_link(),
                              mesh_interface="wg-manifold")
    assert report.rdma_state == "none"
    assert report.nccl_would_use_rdma is True
    assert report.rdma_ports[0].software
    assert any("software RDMA" in note for note in report.notes)


@pytest.mark.parametrize("text", [
    None, MOCK.format("grep -H . /sys/class/infiniband/*/ports/*/state"),
    "/sys/class/infiniband/mlx5_0/ports/1/state:4: ACTIVE\n",   # half a port
    IB_ACTIVE + IB_ACTIVE,                                      # repeated
    "/sys/class/infiniband/mlx5_0/ports/1/state:\n"
    "/sys/class/infiniband/mlx5_0/ports/1/link_layer:InfiniBand\n",
])
def test_unreadable_rdma_probe_is_unknown(text):
    report = cm.assess_fabric(rdma_sysfs=text, ip_link_json=_ip_link(),
                              mesh_interface="wg-manifold")
    assert report.rdma_state == "unknown"
    assert report.nccl_would_use_rdma is None
    assert report.fabric_ports == ()


def test_mesh_interface_absent_down_or_unreadable_sets_no_ifname():
    absent = cm.assess_fabric(rdma_sysfs="", mesh_interface="wg-manifold",
                              ip_link_json=_ip_link(with_wg=False))
    down = cm.assess_fabric(rdma_sysfs="", mesh_interface="wg-manifold",
                            ip_link_json=_ip_link(
                                wg_flags=("POINTOPOINT", "NOARP")))
    garbage = cm.assess_fabric(rdma_sysfs="", mesh_interface="wg-manifold",
                               ip_link_json=MOCK.format("ip -j link"))
    for report, state in ((absent, "absent"), (down, "down"),
                          (garbage, "unknown")):
        assert report.mesh_interface_state == state
        assert report.nccl_socket_ifname is None
        assert report.gloo_socket_ifname is None
        assert report.socket_env() is None
    assert garbage.netdevs is None


def test_tailscale_interface_is_used_for_tailscale_mode():
    link = {"ifindex": 9, "ifname": "tailscale0",
            "flags": ["POINTOPOINT", "MULTICAST", "NOARP", "UP", "LOWER_UP"],
            "operstate": "UNKNOWN", "link_type": "none"}
    report = cm.assess_fabric(rdma_sysfs="", mesh_interface="tailscale0",
                              ip_link_json=_ip_link(link, with_wg=False))
    assert report.nccl_socket_ifname == "=tailscale0"
    assert report.gloo_socket_ifname == "tailscale0"


# --- listener audit ----------------------------------------------------------

SS_TCP_UDP = """\
udp   UNCONN 0      0            0.0.0.0:51820      0.0.0.0:*
udp   UNCONN 0      0      127.0.0.53%lo:53         0.0.0.0:*    users:(("systemd-resolve",pid=612,fd=13))
udp   UNCONN 0      0               [::]:41641         [::]:*    users:(("tailscaled",pid=812,fd=17))
tcp   LISTEN 0      4096   127.0.0.53%lo:53         0.0.0.0:*    users:(("systemd-resolve",pid=612,fd=14))
tcp   LISTEN 0      128          0.0.0.0:22         0.0.0.0:*    users:(("sshd",pid=1001,fd=3))
tcp   LISTEN 0      128             [::]:22            [::]:*    users:(("sshd",pid=1001,fd=4))
tcp   LISTEN 0      2048       127.0.0.1:8000       0.0.0.0:*    users:(("python3",pid=2222,fd=7))
tcp   LISTEN 0      4096               *:6379             *:*    users:(("gcs_server",pid=3333,fd=8))
tcp   LISTEN 0      4096       10.77.3.1:52365      0.0.0.0:*    users:(("python",pid=3400,fd=9),("python",pid=3401,fd=9))
tcp   LISTEN 0      128     203.0.113.10:8080       0.0.0.0:*    users:(("nginx: worker",pid=4000,fd=6))
tcp   LISTEN 0      128   0.0.0.0%wg-manifold:7000  0.0.0.0:*
tcp   LISTEN 0      128   [::ffff:127.0.0.1]:9000      [::]:*
tcp   LISTEN 0      128       10.0.2.100:29500      0.0.0.0:*
"""


def test_listener_audit_classifies_every_socket():
    audit = cm.audit_listeners(SS_TCP_UDP, mesh_addresses=["10.77.3.1"])
    assert audit.state == "ok" and audit.unparsed_lines == 0
    by_key = {(l.protocol, l.address, l.port): l for l in audit.listeners}
    expect = {
        ("udp", "0.0.0.0", 51820): "wildcard",
        ("udp", "127.0.0.53", 53): "loopback",
        ("udp", "::", 41641): "wildcard",
        ("tcp", "127.0.0.53", 53): "loopback",
        ("tcp", "0.0.0.0", 22): "wildcard",
        ("tcp", "::", 22): "wildcard",
        ("tcp", "127.0.0.1", 8000): "loopback",
        ("tcp", "*", 6379): "wildcard",
        ("tcp", "10.77.3.1", 52365): "mesh",
        ("tcp", "203.0.113.10", 8080): "public",
        ("tcp", "0.0.0.0", 7000): "mesh",
        ("tcp", "::ffff:127.0.0.1", 9000): "loopback",
        ("tcp", "10.0.2.100", 29500): "public",
    }
    assert {k: l.exposure for k, l in by_key.items()} == expect
    assert by_key[("tcp", "0.0.0.0", 22)].processes == (("sshd", 1001),)
    assert by_key[("tcp", "10.77.3.1", 52365)].processes == (
        ("python", 3400), ("python", 3401))
    assert by_key[("tcp", "203.0.113.10", 8080)].processes == (
        ("nginx: worker", 4000),)
    # The kernel's WireGuard socket has no process: absent, not invented.
    assert by_key[("udp", "0.0.0.0", 51820)].processes is None
    assert by_key[("tcp", "0.0.0.0", 7000)].device == "wg-manifold"
    exposed = {(l.address, l.port) for l in audit.exposed()}
    assert ("10.77.3.1", 52365) not in exposed
    assert ("0.0.0.0", 7000) not in exposed
    assert {("*", 6379), ("203.0.113.10", 8080), ("10.0.2.100", 29500),
            ("0.0.0.0", 22)} <= exposed
    json.dumps(audit.to_dict())


SS_DEVICE_AFTER_BRACKET = """\
udp   UNCONN 0      0    [fe80::4001:aff:fe80:7]%ens4:546          [::]:*    users:(("systemd-network",pid=598,fd=19))
udp   UNCONN 0      0       10.19.66.170%enp5s0:68         0.0.0.0:*    users:(("systemd-network",pid=598,fd=18))
tcp   LISTEN 0      4096   100.101.102.103%tailscale0:41899    0.0.0.0:*    users:(("tailscaled",pid=2301,fd=22))
tcp   LISTEN 0      4096   [fd7a:115c:a1e0::5f01:6667]%tailscale0:41899       [::]:*    users:(("tailscaled",pid=2301,fd=23))
"""


def test_listener_audit_reads_a_device_after_the_ipv6_bracket():
    """Review finding (Phase 118, round three): iproute2's ss prints a
    bound device AFTER an IPv6 address's brackets ('[v6]%dev:port'). The
    parser read it only inside them, a form ss never prints, so these
    lines made every Tailscale node's audit "unknown". A socket bound to
    the mesh device is mesh-only whatever its address."""
    audit = cm.audit_listeners(SS_DEVICE_AFTER_BRACKET,
                               mesh_addresses=["100.101.102.103"])
    assert audit.state == "ok" and audit.unparsed_lines == 0
    found = {(l.protocol, l.address, l.port): (l.device, l.exposure)
             for l in audit.listeners}
    assert found == {
        ("udp", "fe80::4001:aff:fe80:7", 546): ("ens4", "public"),
        ("udp", "10.19.66.170", 68): ("enp5s0", "public"),
        ("tcp", "100.101.102.103", 41899): ("tailscale0", "mesh"),
        ("tcp", "fd7a:115c:a1e0::5f01:6667", 41899): ("tailscale0", "mesh"),
    }
    # Still unreadable: no port, junk after the bracket, two devices.
    for local in ("[fe80::1]%ens4", "[fe80::1]x:546",
                  "[fe80::1%a]%b:546"):
        line = f"udp UNCONN 0 0 {local} [::]:*\n"
        assert cm.audit_listeners(line).unparsed_lines == 1, local


def test_listener_audit_without_netid_column_needs_the_protocol():
    udp_only = """\
UNCONN 0      0            0.0.0.0:51820      0.0.0.0:*
UNCONN 0      0               [::]:41641         [::]:*    users:(("tailscaled",pid=812,fd=17))
"""
    audit = cm.audit_listeners(udp_only, protocol="udp")
    assert audit.state == "ok"
    assert {(l.protocol, l.port) for l in audit.listeners} == {
        ("udp", 51820), ("udp", 41641)}
    unknown = cm.audit_listeners(udp_only)
    assert unknown.state == "unknown" and unknown.unparsed_lines == 2


def test_listener_audit_accepts_a_header_and_reports_bad_lines():
    with_header = ("Netid State  Recv-Q Send-Q Local Address:Port "
                   "Peer Address:Port Process\n" + SS_TCP_UDP)
    assert cm.audit_listeners(with_header).state == "ok"
    broken = SS_TCP_UDP + "tcp LISTEN 0 128 nonsense 0.0.0.0:*\n" \
                          "something else entirely\n"
    audit = cm.audit_listeners(broken)
    assert audit.state == "unknown" and audit.unparsed_lines == 2
    # What could be read is still reported.
    assert len(audit.listeners) == 13


@pytest.mark.parametrize("text", [None, MOCK.format("ss -Hltnup")])
def test_listener_audit_of_nothing_is_unknown(text):
    audit = cm.audit_listeners(text)
    assert audit.state == "unknown"


def test_empty_listener_output_is_a_readable_empty_answer():
    audit = cm.audit_listeners("")
    assert audit.state == "ok" and audit.listeners == ()


# --------------------------------------------------------------------------
# 7. verify_mesh_connectivity
# --------------------------------------------------------------------------

def _ping_text(target: str, reached: bool) -> str:
    text = PING_OK if reached else PING_LOST
    return text.replace("10.77.3.2", target)


def _wg_probes(keys, *, reached=lambda s, d: True, handshake_age=lambda s, d:
               5, fabric_text="", link_json=None, overrides=None):
    probes = {}
    for src in keys.ranks:
        pings = {}
        for dst in keys.ranks:
            if dst == src:
                continue
            ip = cm.mesh_address(CIDR, dst)
            ok = reached(src, dst)
            pings[ip] = cm.parse_ping(_ping_text(ip, ok), target=ip,
                                      exit_status=0 if ok else 1)
        dump_text = _dump(keys, src, handshakes={
            dst: NOW - handshake_age(src, dst) for dst in keys.ranks
            if dst != src})
        probes[src] = NodeProbe(
            rank=src, pings=pings,
            wg_dump=cm.parse_wg_show_dump(dump_text, now_epoch=NOW),
            fabric=cm.assess_fabric(rdma_sysfs=fabric_text,
                                    ip_link_json=link_json or _ip_link(),
                                    mesh_interface="wg-manifold"))
    for rank, probe in (overrides or {}).items():
        probes[rank] = probe
    return probes


def _expected(keys):
    return {r: cm.mesh_address(CIDR, r) for r in keys.ranks}


def _verify_wg(keys, probes, **kwargs):
    return cm.verify_mesh_connectivity(
        mode="wireguard", expected_mesh_ips=kwargs.pop("expected", None)
        or _expected(keys), probes=probes, mesh_cidr=CIDR,
        public_keys=keys.public_keys(), **kwargs)


def test_wireguard_mesh_proven_is_ready(keys3):
    verdict = _verify_wg(keys3, _wg_probes(keys3))
    assert verdict.ready and verdict.reasons == ()
    assert len(verdict.directions) == 6          # every ordered pair
    assert {d.state for d in verdict.directions} == {"reachable"}
    for node in verdict.nodes:
        assert node.ok and node.nccl_socket_ifname == "=wg-manifold"
        assert node.gloo_socket_ifname == "wg-manifold"
        assert node.rdma_state == "none"
    rendered = json.dumps(verdict.to_dict())
    _assert_no_secret(rendered, _secrets_of(keys3))


def test_head_worker_only_checks_four_directions(keys3):
    # Worker-to-worker failing does not matter when only head<->worker is
    # required, and does when every pair is.
    probes = _wg_probes(keys3, reached=lambda s, d: {s, d} != {1, 2})
    narrow = _verify_wg(keys3, probes, require_all_pairs=False)
    assert narrow.ready
    assert {(d.source_rank, d.target_rank) for d in narrow.directions} == {
        (0, 1), (1, 0), (0, 2), (2, 0)}
    full = _verify_wg(keys3, probes)
    assert not full.ready
    states = {(d.source_rank, d.target_rank): d.state
              for d in full.directions}
    assert states[(1, 2)] == states[(2, 1)] == "unreachable"


def test_one_failed_direction_makes_the_mesh_not_ready(keys3):
    verdict = _verify_wg(keys3, _wg_probes(
        keys3, reached=lambda s, d: (s, d) != (2, 0)))
    assert not verdict.ready
    bad = [d for d in verdict.directions if d.state != "reachable"]
    assert [(d.source_rank, d.target_rank, d.state) for d in bad] == [
        (2, 0, "unreachable")]
    assert any("rank 2 -> rank 0" in r for r in verdict.reasons)


def test_a_reply_without_a_fresh_handshake_is_not_proof(keys3):
    verdict = _verify_wg(keys3, _wg_probes(
        keys3, handshake_age=lambda s, d: 600 if (s, d) == (0, 1) else 5))
    assert not verdict.ready
    d01 = next(d for d in verdict.directions
               if (d.source_rank, d.target_rank) == (0, 1))
    assert d01.state == "unknown"
    assert any("handshake" in r for r in d01.reasons)


def test_mock_answers_are_never_ready(keys3):
    # What MockSSHConnection.run returns for every command, fed through the
    # real parsers exactly as a later stage would.
    probes = {}
    for src in keys3.ranks:
        pings = {}
        for dst in keys3.ranks:
            if dst != src:
                ip = cm.mesh_address(CIDR, dst)
                pings[ip] = cm.parse_ping(
                    MOCK.format(f"ping -c 1 -W 2 {ip}"), target=ip,
                    exit_status=0)
        probes[src] = NodeProbe(
            rank=src, pings=pings,
            wg_dump=cm.parse_wg_show_dump(
                MOCK.format("wg show wg-manifold dump"), now_epoch=NOW),
            fabric=cm.assess_fabric(
                rdma_sysfs=MOCK.format("grep"),
                ip_link_json=MOCK.format("ip -j link"),
                mesh_interface="wg-manifold"))
    verdict = _verify_wg(keys3, probes)
    assert not verdict.ready
    assert not any(d.state == "reachable" for d in verdict.directions)
    assert not any(node.ok for node in verdict.nodes)
    ts_probes = {
        r: NodeProbe(rank=r, tailnet_ip=cm.parse_tailscale_ip4(
            MOCK.format("tailscale ip -4")))
        for r in (0, 1)}
    ts = cm.verify_mesh_connectivity(
        mode="tailscale", expected_mesh_ips={0: "100.64.0.1",
                                             1: "100.64.0.2"},
        probes=ts_probes)
    assert not ts.ready
    assert {d.state for d in ts.directions} == {"unknown"}


def test_missing_or_misfiled_probes_are_unknown(keys3):
    probes = _wg_probes(keys3)
    del probes[2]
    verdict = _verify_wg(keys3, probes)
    assert not verdict.ready
    from_2 = [d for d in verdict.directions if d.source_rank == 2]
    assert {d.state for d in from_2} == {"unknown"}
    probes = _wg_probes(keys3)
    probes[1] = dataclass_replace(probes[1], rank=2)
    assert not _verify_wg(keys3, probes).ready
    assert not _verify_wg(keys3, {}).ready
    probes = _wg_probes(keys3)
    probes[0] = dataclass_replace(probes[0], pings={})
    verdict = _verify_wg(keys3, probes)
    assert {d.state for d in verdict.directions if d.source_rank == 0} \
        == {"unknown"}


def dataclass_replace(obj, **changes):
    import dataclasses
    return dataclasses.replace(obj, **changes)


def test_wrong_key_or_wrong_peer_config_is_misconfigured(keys3):
    stranger = cm.generate_keypair().public_key
    probes = _wg_probes(keys3)
    probes[1] = dataclass_replace(probes[1], wg_dump=cm.parse_wg_show_dump(
        _dump(keys3, 1, handshakes={0: NOW - 5, 2: NOW - 5},
              iface_key=stranger), now_epoch=NOW))
    verdict = _verify_wg(keys3, probes)
    node1 = next(n for n in verdict.nodes if n.rank == 1)
    assert not verdict.ready and not node1.ok
    assert any("planned key" in r for r in node1.reasons)

    probes = _wg_probes(keys3)
    probes[0] = dataclass_replace(probes[0], wg_dump=cm.parse_wg_show_dump(
        _dump(keys3, 0, handshakes={1: NOW - 5, 2: NOW - 5},
              allowed={1: "10.77.3.0/24"}), now_epoch=NOW))
    verdict = _verify_wg(keys3, probes)
    d01 = next(d for d in verdict.directions
               if (d.source_rank, d.target_rank) == (0, 1))
    assert d01.state == "misconfigured"

    probes = _wg_probes(keys3)
    probes[0] = dataclass_replace(probes[0], wg_dump=cm.parse_wg_show_dump(
        _dump(keys3, 0, handshakes={1: NOW - 5, 2: NOW - 5}, psk=False),
        now_epoch=NOW))
    assert {d.state for d in _verify_wg(keys3, probes).directions
            if d.source_rank == 0} == {"misconfigured"}


def test_a_peer_outside_the_cluster_blocks_ready(keys3):
    # Every planned tunnel works, but rank 2 also trusts a stranger's key.
    stranger = "\t".join([cm.generate_keypair().public_key, "(none)",
                          "198.51.100.9:51820", "10.77.3.50/32",
                          str(NOW - 5), "1", "1", "25"])
    probes = _wg_probes(keys3)
    probes[2] = dataclass_replace(probes[2], wg_dump=cm.parse_wg_show_dump(
        _dump(keys3, 2, handshakes={0: NOW - 5, 1: NOW - 5}) + stranger + "\n",
        now_epoch=NOW))
    verdict = _verify_wg(keys3, probes)
    assert {d.state for d in verdict.directions} == {"reachable"}
    assert not verdict.ready
    node2 = next(n for n in verdict.nodes if n.rank == 2)
    assert not node2.ok
    assert any("outside the cluster" in r for r in node2.reasons)


def test_a_public_expected_address_is_refused_not_probed(keys3):
    expected = _expected(keys3)
    expected[1] = "8.8.8.8"
    verdict = _verify_wg(keys3, _wg_probes(keys3), expected=expected)
    assert not verdict.ready
    node1 = next(n for n in verdict.nodes if n.rank == 1)
    assert node1.mesh_ip is None and not node1.ok
    assert all(d.state == "misconfigured" for d in verdict.directions
               if d.target_rank == 1)


def test_unknown_fabric_or_downed_interface_blocks_ready(keys3):
    unknown = _verify_wg(keys3, _wg_probes(keys3, fabric_text=None))
    assert not unknown.ready
    assert any("RDMA" in r for r in unknown.reasons)
    down = _verify_wg(keys3, _wg_probes(
        keys3, link_json=_ip_link(wg_flags=("POINTOPOINT", "NOARP"))))
    assert not down.ready
    assert all(n.nccl_socket_ifname is None for n in down.nodes)


def test_detected_fabric_is_reported_but_does_not_block(keys3):
    verdict = _verify_wg(keys3, _wg_probes(keys3, fabric_text=IB_ACTIVE))
    assert verdict.ready
    assert all(n.rdma_state == "detected" and n.nccl_would_use_rdma
               for n in verdict.nodes)
    assert len(verdict.notes) == 3
    assert all("NCCL_IB_DISABLE=1" in note for note in verdict.notes)


# --- tailscale mode ----------------------------------------------------------

TS_IPS = {0: "100.101.0.1", 1: "100.101.0.2"}


def _ts_probes(*, ts_text=lambda src, dst_ip: TS_DIRECT.replace(
        "100.101.0.2", dst_ip), reported=None):
    reported = reported or TS_IPS
    tailscale_link = {"ifindex": 9, "ifname": "tailscale0",
                      "flags": ["POINTOPOINT", "NOARP", "UP", "LOWER_UP"],
                      "operstate": "UNKNOWN", "link_type": "none"}
    probes = {}
    for src, own in TS_IPS.items():
        dst = 1 - src
        dst_ip = TS_IPS[dst]
        text = ts_text(src, dst_ip)
        probes[src] = NodeProbe(
            rank=src,
            tailnet_ip=cm.parse_tailscale_ip4(
                (reported.get(src) or "") + "\n"),
            pings={dst_ip: cm.parse_ping(_ping_text(dst_ip, True),
                                         target=dst_ip, exit_status=0)},
            tailscale_pings={} if text is None else {
                dst_ip: cm.parse_tailscale_ping(text, target=dst_ip)},
            fabric=cm.assess_fabric(
                rdma_sysfs="", mesh_interface="tailscale0",
                ip_link_json=_ip_link(tailscale_link, with_wg=False)))
    return probes


def test_tailscale_mesh_proven_direct_is_ready():
    verdict = cm.verify_mesh_connectivity(mode="tailscale",
                                          expected_mesh_ips=TS_IPS,
                                          probes=_ts_probes())
    assert verdict.ready
    assert {d.path for d in verdict.directions} == {"direct"}
    assert {n.nccl_socket_ifname for n in verdict.nodes} == {"=tailscale0"}


def test_tailscale_relay_is_not_ready_unless_allowed():
    probes = _ts_probes(ts_text=lambda src, dst_ip: TS_DERP.replace(
        "100.101.0.2", dst_ip))
    strict = cm.verify_mesh_connectivity(mode="tailscale",
                                         expected_mesh_ips=TS_IPS,
                                         probes=probes)
    assert not strict.ready
    assert {d.state for d in strict.directions} == {"relayed"}
    lenient = cm.verify_mesh_connectivity(
        mode="tailscale", expected_mesh_ips=TS_IPS, probes=probes,
        require_direct_path=False)
    assert lenient.ready
    assert {d.path for d in lenient.directions} == {"derp"}


def test_tailscale_path_unknown_is_not_ready():
    probes = _ts_probes(ts_text=lambda src, dst_ip: None)
    verdict = cm.verify_mesh_connectivity(mode="tailscale",
                                          expected_mesh_ips=TS_IPS,
                                          probes=probes)
    assert not verdict.ready
    assert {d.state for d in verdict.directions} == {"unknown"}


def test_tailscale_address_must_be_the_nodes_own_report():
    unreported = cm.verify_mesh_connectivity(
        mode="tailscale", expected_mesh_ips=TS_IPS,
        probes=_ts_probes(reported={0: TS_IPS[0], 1: ""}))
    assert not unreported.ready
    to_1 = next(d for d in unreported.directions if d.target_rank == 1)
    assert to_1.state == "unknown"
    differs = cm.verify_mesh_connectivity(
        mode="tailscale", expected_mesh_ips=TS_IPS,
        probes=_ts_probes(reported={0: TS_IPS[0], 1: "100.101.0.77"}))
    assert not differs.ready
    to_1 = next(d for d in differs.directions if d.target_rank == 1)
    assert to_1.state == "misconfigured"
    # A public "100." address never passes, whatever the node says.
    public = cm.verify_mesh_connectivity(
        mode="tailscale",
        expected_mesh_ips={0: TS_IPS[0], 1: "100.128.0.1"},
        probes=_ts_probes(reported={0: TS_IPS[0], 1: "100.128.0.1"}))
    assert not public.ready
    assert any("public" in r for r in public.reasons)


# --- calls that cannot describe a mesh ---------------------------------------

def test_verify_refuses_calls_that_describe_no_mesh(keys3):
    good = dict(probes={}, mesh_cidr=CIDR, public_keys=keys3.public_keys())
    with pytest.raises(MeshConfigError):
        cm.verify_mesh_connectivity(mode="ray",
                                    expected_mesh_ips=_expected(keys3),
                                    **good)
    with pytest.raises(MeshConfigError):
        cm.verify_mesh_connectivity(mode="wireguard",
                                    expected_mesh_ips={0: "10.77.3.1"},
                                    **good)
    with pytest.raises(MeshConfigError):
        cm.verify_mesh_connectivity(
            mode="wireguard",
            expected_mesh_ips={1: "10.77.3.2", 2: "10.77.3.3"}, **good)
    with pytest.raises(MeshConfigError):
        cm.verify_mesh_connectivity(mode="wireguard",
                                    expected_mesh_ips=_expected(keys3),
                                    probes={}, public_keys=keys3.public_keys())
    with pytest.raises(MeshConfigError):
        cm.verify_mesh_connectivity(mode="wireguard",
                                    expected_mesh_ips=_expected(keys3),
                                    probes={}, mesh_cidr=CIDR)
    with pytest.raises(MeshConfigError):
        cm.verify_mesh_connectivity(
            mode="wireguard", expected_mesh_ips=_expected(keys3), probes={},
            mesh_cidr=CIDR, public_keys={0: "x", 1: "y", 2: "z"})
    with pytest.raises(MeshConfigError):
        cm.verify_mesh_connectivity(
            mode="wireguard", expected_mesh_ips={0: "a", "1": "b"}, **good)


def test_interface_for_mode():
    assert cm.interface_for_mode("wireguard") == "wg-manifold"
    assert cm.interface_for_mode("tailscale") == "tailscale0"
    with pytest.raises(MeshConfigError):
        cm.interface_for_mode("ssh")
    assert cm.wg_config_path() == "/etc/wireguard/wg-manifold.conf"
