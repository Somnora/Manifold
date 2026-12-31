"""Phase 117: the Shadeform provider, with no Shadeform anywhere near it.

Three layers, each tested through the seam the real code uses:

- the pure mapping (catalog rows -> specs, instance objects -> infos),
  against a trimmed copy of the REAL catalog (shadeform_fixtures);
- the real adapter's requests and responses, against an httpx
  MockTransport. No socket is ever opened: a request the test did not
  script fails the test;
- the orchestrator and route seams, with the mock provider registered
  where create_app registers the real one.

What cannot be proven here is everything Shadeform itself does: what a
capacity refusal really looks like, whether the startup script runs before
or after 'active', what a delete during 'creating' answers. DECISIONS.md
(Phase 117) lists what the first live launch has to confirm.
"""

from __future__ import annotations

import base64
import json
import re
import logging

import httpx
import pytest
from fastapi.testclient import TestClient

from app.cloud_init import build_user_data
from app.config import Guardrails, Settings
from app.connections import (
    DirectSSHConnectionManager,
    ManagedConnection,
    TailscaleConnectionManager,
    host_key_name,
)
from app.main import create_app
from app.providers import shadeform_fixtures
from app.providers.base import (
    CloudInstanceInfo,
    ProviderAuthRefused,
    ProviderCapacityError,
    ProviderError,
    ProviderTurnedAway,
    ProviderUnavailable,
    ProviderUnreachable,
)
from app.providers.base import ProviderCreateUnconfirmed
from app.providers.shadeform_provider import (
    LOGIN_USER,
    MANIFOLD_TAG,
    MAX_SCRIPT_CHARS,
    MockShadeformProvider,
    RealShadeformProvider,
    _NAME_RE,
    choose_os,
    info_from_instance,
    instance_name,
    on_demand_regions,
    spec_from_row,
    specs_from_catalog,
    split_region_name,
    split_type_name,
)
from tests.conftest import make_settings, mock_connect_fn, wait_for_launch_status

# Not a real key. Long and distinctive so a leak anywhere is unmistakable.
KEY = "sf-test-key-DO-NOT-LEAK-7f3a9c2e41b8d6a05c17e9f2"

A4000 = "hyperstack:A4000"
OSLO = "hyperstack:oslo-norway-1"
PUBLIC_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIManifoldTestKeyBlob me@laptop"
KEY_ID = "78a0dd5a-dbb1-4568-b55c-5e7e0a8b0c40"
INSTANCE_ID = "1dc915dd-8899-4b4f-862a-f63fb2b3dc3d"
OTHER_ID = "2ec026ee-99aa-4c5a-973b-a74ac3c4ed4e"


def row(cloud: str, shade_type: str) -> dict:
    for r in shadeform_fixtures.catalog_response()["instance_types"]:
        if r["cloud"] == cloud and r["shade_instance_type"] == shade_type:
            return r
    raise KeyError((cloud, shade_type))


# -- the catalog mapping (pure) ------------------------------------------------


def test_a_type_name_carries_the_cloud_and_the_shade_type():
    spec = spec_from_row(row("hyperstack", "A100_80G"))
    assert spec.name == "hyperstack:A100_80G"
    assert split_type_name(spec.name) == ("hyperstack", "A100_80G")
    # The separator occurs in neither half, anywhere in the real catalog
    # sample, so the split is unambiguous.
    for r in shadeform_fixtures.CATALOG_ROWS:
        assert ":" not in r["cloud"] and ":" not in r["shade_instance_type"]


def test_spec_fields_come_straight_from_the_row():
    spec = spec_from_row(row("hyperstack", "A100_80G"))
    assert spec.gpus == 1
    assert spec.gpu_type == "A100_80G"
    # VRAM lives only inside `configuration`.
    assert spec.gpu_ram_gb == 80
    # hourly_price is already integer cents: 140, not 14000 and not 1.4.
    assert spec.price_cents_per_hour == 140
    assert spec.vcpus == row("hyperstack", "A100_80G")["vcpus"]
    assert spec.ram_gb == row("hyperstack", "A100_80G")["memory_in_gb"]
    # Both the GPU and whose datacentre it is in.
    assert "A100_80G" in spec.description and "hyperstack" in spec.description
    assert "Shadeform" in spec.description


def test_regions_are_cloud_qualified_and_only_where_capacity_is():
    spec = spec_from_row(row("massedcompute", "A6000_plus"))
    assert spec.regions_available == [
        "massedcompute:desmoines-usa-1", "massedcompute:kansascity-usa-1"]
    assert split_region_name(spec.regions_available[0]) == (
        "massedcompute", "desmoines-usa-1")
    # A capacity reading, so the helpers answer yes/no rather than unknown.
    assert spec.reports_capacity is True
    assert spec.capacity_in("massedcompute:desmoines-usa-1") is True
    assert spec.capacity_in("massedcompute:omaha-usa-1") is False


def test_a_type_with_no_capacity_is_listed_with_no_regions():
    """Sold but out of stock everywhere is a real answer: the type stays in
    the catalog with an empty list, which reports_capacity makes mean
    'nowhere right now', not 'unknown'."""
    spec = spec_from_row(row("massedcompute", "A6000"))
    assert spec is not None
    assert spec.regions_available == []
    assert spec.regions_with_capacity == []


def test_spot_capacity_never_makes_an_on_demand_launch_look_possible():
    r = row("excesssupply", "H200x8")
    assert any(a["rental_type"] == "spot" for a in r["availability"])
    # Make spot the ONLY thing available.
    for a in r["availability"]:
        a["available"] = a["rental_type"] == "spot"
    assert on_demand_regions(r) == []
    assert spec_from_row(r).regions_available == []


def test_a_region_listed_twice_appears_once():
    """The live catalog repeats hyperstack H100_sxm5x8's montreal row."""
    r = row("hyperstack", "H100_sxm5x8")
    regions = [a["region"] for a in r["availability"]]
    assert regions.count("montreal-canada-2") == 2
    for a in r["availability"]:
        a["available"] = True
    assert on_demand_regions(r).count("montreal-canada-2") == 1


def test_duplicate_rows_that_disagree_read_as_not_available():
    r = row("hyperstack", "H100_sxm5x8")
    flags = iter([True, True, False])       # the two montreal rows disagree
    for a in r["availability"]:
        a["available"] = next(flags)
    assert on_demand_regions(r) == ["houston-usa-3"]


@pytest.mark.parametrize("cloud,shade_type,why", [
    ("hyperstack", "cpu_small", "CPU-only"),
    ("boostrun", "RTX4090x8", "bare metal"),
    ("denvr", "Gaudi2x8", "not an NVIDIA GPU"),
    ("lambdalabs", "A10", "Manifold drives Lambda directly"),
])
def test_rows_manifold_does_not_offer_are_left_out(cloud, shade_type, why):
    assert spec_from_row(row(cloud, shade_type)) is None, why


def test_the_fixture_catalog_maps_to_the_offered_rows_only():
    specs = specs_from_catalog(shadeform_fixtures.catalog_response())
    names = {s.name for s in specs}
    assert len(specs) == len(shadeform_fixtures.CATALOG_ROWS) - 4
    assert "hyperstack:A4000" in names
    assert not any(n.startswith("lambdalabs:") for n in names)
    assert all(s.gpus > 0 and s.gpu_ram_gb > 0 for s in specs)
    assert all(s.price_cents_per_hour > 0 for s in specs)


def test_a_row_missing_a_number_is_skipped_not_filled_in():
    r = row("hyperstack", "A4000")
    del r["configuration"]["vram_per_gpu_in_gb"]
    assert spec_from_row(r) is None
    r = row("hyperstack", "A4000")
    r["hourly_price"] = "0.15"          # a dollar string is not cents
    assert spec_from_row(r) is None


def test_a_body_that_is_not_a_catalog_is_unreadable_not_empty():
    for body in ({}, {"instance_types": None}, [], "nope"):
        with pytest.raises(ProviderUnreachable):
            specs_from_catalog(body)
    # A real catalog with no rows IS an empty catalog.
    assert specs_from_catalog({"instance_types": []}) == []


def test_the_image_is_always_a_cuda_shade_os_one():
    assert choose_os(["ubuntu22.04_cuda12.2_shade_os",
                      "ubuntu20.04_cuda12.2_shade_os",
                      "ubuntu22.04", "ubuntu20.04"]) == \
        "ubuntu22.04_cuda12.2_shade_os"
    assert choose_os(["ubuntu22.04_cuda12.2_shade_os",
                      "ubuntu22.04_cuda12.8_shade_os"]) == \
        "ubuntu22.04_cuda12.8_shade_os"
    # Bare images only: nothing Manifold will launch on.
    assert choose_os(["ubuntu22.04", "ubuntu24.04"]) is None
    assert choose_os(None) is None


# -- the instance mapping (pure) -----------------------------------------------


def instance(**overrides) -> dict:
    """An Instance object shaped like Shadeform's own docs example."""
    body = {
        "id": INSTANCE_ID, "cloud": "hyperstack", "region": "oslo-norway-1",
        "shade_instance_type": "A4000", "name": "manifold-abc",
        "configuration": {"num_gpus": 1, "gpu_type": "A4000",
                          "vram_per_gpu_in_gb": 16},
        "ip": "203.0.113.20", "ssh_user": "shadeform", "ssh_port": 22,
        "status": "active", "status_details": "",
        "cost_estimate": "0.42", "hourly_price": 15,
        "created_at": "2026-12-10T20:53:39.459529Z",
        "tags": [MANIFOLD_TAG],
        # Things the adapter must never carry forward.
        "launch_configuration": {"type": "script", "script_configuration": {
            "base64_script": "U0VDUkVUU0NSSVBU"}},
        "envs": [{"name": "TOKEN", "value": "env-secret-value"}],
        "email": "someone@example.com",
    }
    body.update(overrides)
    return body


def test_an_active_instance_maps_cleanly():
    info = info_from_instance(instance())
    assert info.id == INSTANCE_ID
    assert info.provider == "shadeform"
    assert info.instance_type == "hyperstack:A4000"
    assert info.region == "hyperstack:oslo-norway-1"
    assert info.status == "active" and info.is_running
    assert info.ip == "203.0.113.20"
    # Integer cents from hourly_price, never the dollar-string estimate.
    assert info.price_cents_per_hour == 15
    assert info.created_at.year == 2026
    assert info.file_system_names == []
    assert info.ssh_user == "shadeform" and info.ssh_port == 22


def test_nothing_secret_survives_the_mapping():
    dumped = info_from_instance(instance()).model_dump_json()
    assert "U0VDUkVUU0NSSVBU" not in dumped
    assert "env-secret-value" not in dumped
    assert "someone@example.com" not in dumped


@pytest.mark.parametrize("raw,mapped,running", [
    ("creating", "booting", True),
    ("pending_provider", "booting", True),
    ("pending", "booting", True),
    ("active", "active", True),
    ("deleting", "terminating", False),
    ("deleted", "terminated", False),
    ("error", "unhealthy", True),
])
def test_status_mapping(raw, mapped, running):
    info = info_from_instance(instance(status=raw))
    assert info.status == mapped
    assert info.is_running is running


def test_a_failed_creation_says_why_and_that_it_still_exists():
    info = info_from_instance(instance(
        status="error", status_details="provider out of capacity", ip=None))
    # Not gone: the record is still on Shadeform and needs a delete.
    assert info.status == "unhealthy"
    assert "provider out of capacity" in info.status_detail
    assert "terminated" in info.status_detail


def test_an_unrecognised_status_is_unknown_and_still_counted():
    """Never 'active' (nothing proves it is usable) and never 'terminated'
    (nothing proves it stopped billing)."""
    info = info_from_instance(instance(status="migrating"))
    assert info.status == "unknown"
    assert info.is_running is True
    assert "migrating" in info.status_detail


def test_a_login_the_cloud_did_not_report_stays_absent():
    info = info_from_instance(instance(ssh_user=None, ssh_port=None, ip=None))
    assert info.ssh_user is None and info.ssh_port is None
    assert info.ip_address is None
    # A different user is passed through as reported, never overwritten.
    assert info_from_instance(instance(ssh_user="hotaisle")).ssh_user == \
        "hotaisle"
    assert info_from_instance(instance(ssh_port=2222)).ssh_port == 2222
    # Not a login name: not passed on. ssh_user ends up in ~/.ssh/config,
    # where a newline starts a directive of the cloud's choosing.
    hostile = "shadeform\n    ProxyCommand sh -c 'touch /tmp/owned'"
    for bad in (hostile, "two words", "", "-oProxyCommand=x"):
        assert info_from_instance(instance(ssh_user=bad)).ssh_user is None


@pytest.mark.parametrize("broken", [
    {"id": None}, {"status": None}, {"hourly_price": None},
    {"hourly_price": "0.15"},
])
def test_an_instance_that_cannot_be_read_is_not_patched_up(broken):
    with pytest.raises(ProviderUnreachable):
        info_from_instance(instance(**broken))


# -- the mock provider ---------------------------------------------------------


@pytest.mark.asyncio
async def test_mock_catalog_is_the_real_mapping_of_real_rows():
    mock = MockShadeformProvider()
    specs = {s.name: s for s in await mock.list_instance_types()}
    assert specs[A4000].regions_available == [OSLO]
    assert specs[A4000].price_cents_per_hour == 15
    assert mock.unconfigured_reason() is None
    assert mock.filesystem_supported is False
    assert mock.boot_login_user == "shadeform"


@pytest.mark.asyncio
async def test_mock_launch_then_terminate():
    mock = MockShadeformProvider()
    instance_id = await mock.launch_instance(
        OSLO, A4000, ["my-key"], [], name="manifold-t1",
        user_data="#!/bin/bash\necho hi\n")
    info = await mock.get_instance(instance_id)
    assert info.status == "active" and info.ip
    assert info.instance_type == A4000 and info.region == OSLO
    assert info.price_cents_per_hour == 15
    assert info.ssh_user == "shadeform"
    assert [i.id for i in await mock.list_instances()] == [instance_id]

    sent = mock.launch_requests[-1]
    assert sent["cloud"] == "hyperstack"
    assert sent["region"] == "oslo-norway-1"
    assert sent["shade_instance_type"] == "A4000"
    assert sent["tags"] == [MANIFOLD_TAG]
    assert "queue_window" not in sent and "rental_type" not in sent

    assert await mock.terminate_instance(instance_id) is True
    assert await mock.get_instance(instance_id) is None
    assert await mock.list_instances() == []
    # Idempotent: already gone is success.
    assert await mock.terminate_instance(instance_id) is True


@pytest.mark.asyncio
async def test_mock_launch_where_there_is_no_capacity_is_a_capacity_error():
    mock = MockShadeformProvider()
    with pytest.raises(ProviderCapacityError) as err:
        await mock.launch_instance("massedcompute:kansascity-usa-1",
                                   "massedcompute:A6000", ["k"], [])
    assert "no on-demand capacity" in str(err.value)
    assert mock.instances == {}


@pytest.mark.asyncio
async def test_mock_refusals_that_need_no_api():
    mock = MockShadeformProvider()
    # Persistent storage: there is none, said plainly.
    with pytest.raises(ProviderError, match="cannot have a filesystem"):
        await mock.launch_instance(OSLO, A4000, ["k"], ["my-data"])
    # A region of another cloud.
    with pytest.raises(ProviderError, match="belongs to massedcompute"):
        await mock.launch_instance("massedcompute:desmoines-usa-1", A4000,
                                   ["k"], [])
    # Names that are not Shadeform names at all.
    with pytest.raises(ProviderError, match="not a Shadeform instance type"):
        await mock.launch_instance(OSLO, "gpu_1x_a10", ["k"], [])
    with pytest.raises(ProviderError, match="not a Shadeform region"):
        await mock.launch_instance("us-east-1", A4000, ["k"], [])
    # A type Manifold leaves out of the catalog cannot be launched either.
    with pytest.raises(ProviderError, match="does not offer"):
        await mock.launch_instance("lambdalabs:dallas-usa-3",
                                   "lambdalabs:A10", ["k"], [])
    assert mock.instances == {}


@pytest.mark.parametrize("given, starts", [
    ("serve-Llama-3.1-8B-Instruct", "serve-Llama-3-1-8B-Instruct-"),
    ("serve-Qwen2.5-Coder-32B", "serve-Qwen2-5-Coder-32B-"),
    ("has spaces", "has-spaces-"),
    ("", "manifold-"),
    ("serve-" + "a" * 60, "serve-" + "a" * 35 + "-"),
])
def test_every_name_is_made_to_fit_and_unique(given, starts):
    """Review, round two. Manifold names deploys and wakes
    serve-<model>, and most model ids have a dot. The adapter refused
    such a name after the launch was admitted, so every deploy and wake
    of Llama-3.1 or Qwen2.5 on Shadeform failed with "Rename the launch"
    to a caller with no name to change. And one model's deploys all sent
    the same name, so an unconfirmed create could be matched to an older
    machine. Now every create sends a fitting name nobody else has."""
    first, second = instance_name(given), instance_name(given)
    for name in (first, second):
        assert _NAME_RE.match(name), name
        assert name.startswith(starts), name
        assert len(name) <= 50
    assert first != second


@pytest.mark.asyncio
async def test_a_dotted_name_launches_under_a_fitting_unique_name():
    mock = MockShadeformProvider()
    instance_id = await mock.launch_instance(
        OSLO, A4000, ["k"], [], name="serve-Llama-3.1-8B-Instruct")
    sent = mock.launch_requests[-1]["name"]
    assert _NAME_RE.match(sent)
    assert sent.startswith("serve-Llama-3-1-8B-Instruct-")
    assert (await mock.get_instance(instance_id)).name == sent


@pytest.mark.asyncio
async def test_a_region_the_type_is_never_sold_in_is_not_a_capacity_wait():
    """The catalog lists every region a type is sold in, available or
    not. A region it does not list at all (a typo) used to come back as
    "no capacity right now", so the launch backed off through every retry
    and a parked job waited for stock that could never appear."""
    mock = MockShadeformProvider()
    with pytest.raises(ProviderError) as err:
        await mock.launch_instance("hyperstack:no-such-region-9", A4000,
                                   ["k"], [])
    assert not isinstance(err.value, ProviderCapacityError)
    assert "does not offer" in str(err.value)
    assert OSLO in str(err.value)               # where it IS offered
    # Sold there but out of stock is still the transient kind.
    with pytest.raises(ProviderCapacityError):
        await mock.launch_instance("massedcompute:kansascity-usa-1",
                                   "massedcompute:A6000", ["k"], [])
    assert mock.instances == {}


@pytest.mark.asyncio
async def test_an_oversize_boot_script_is_refused_before_anything_is_sent():
    mock = MockShadeformProvider()
    too_big = "#!/bin/bash\n" + "x" * MAX_SCRIPT_CHARS
    with pytest.raises(ProviderError) as err:
        await mock.launch_instance(OSLO, A4000, ["k"], [], user_data=too_big)
    assert not isinstance(err.value, ProviderCapacityError)
    assert str(MAX_SCRIPT_CHARS) in str(err.value)
    assert mock.instances == {} and mock.launch_requests == []


def test_manifolds_real_boot_script_fits_shadeforms_limit():
    """With room to spare, Tailscale block included. If it grows past the
    limit this fails here, not at a launch."""
    script = build_user_data(login_user=LOGIN_USER,
                             tailscale_authkey="tskey-auth-" + "k" * 60,
                             hostname="manifold-" + "a" * 32)
    assert len(base64.b64encode(script.encode())) <= MAX_SCRIPT_CHARS


@pytest.mark.asyncio
async def test_mock_unavailable_raises_on_every_read():
    mock = MockShadeformProvider()
    mock.unavailable = "Shadeform is down for the test"
    for call in (mock.list_instance_types(), mock.list_instances(),
                 mock.get_instance(INSTANCE_ID)):
        with pytest.raises(ProviderUnavailable):
            await call


# -- the real adapter over a MockTransport ---------------------------------------


class FakeShadeform:
    """Shadeform's API as an httpx handler: scripted, recording, offline.

    routes maps "METHOD /path" to a response, or to a list of responses
    used in order (the last one repeats). A request with no route fails the
    test: nothing may reach for an endpoint it was not expected to use.
    """

    def __init__(self, routes: dict | None = None):
        self.routes = dict(routes or {})
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        assert request.url.host == "api.shadeform.ai"
        assert request.url.path.startswith("/v1/")
        key = f"{request.method} {request.url.path[len('/v1'):]}"
        if key not in self.routes:
            raise AssertionError(f"unexpected Shadeform request: {key}")
        answer = self.routes[key]
        if isinstance(answer, list):
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if callable(answer):
            answer = answer(request)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def calls(self, key: str) -> list[httpx.Request]:
        return [r for r in self.requests
                if f"{r.method} {r.url.path[len('/v1'):]}" == key]

    def body(self, key: str, index: int = -1) -> dict:
        return json.loads(self.calls(key)[index].content)


def ok(body) -> httpx.Response:
    return httpx.Response(200, json=body)


def catalog(request: httpx.Request | None = None) -> httpx.Response:
    return ok(shadeform_fixtures.catalog_response())


def keys(*entries) -> httpx.Response:
    return ok({"ssh_keys": list(entries)})


OUR_KEY = {"id": KEY_ID, "name": "manifold", "is_default": False,
           "public_key": PUBLIC_KEY.rsplit(" ", 1)[0] + " other-comment"}
MANAGED_KEY = {"id": "00000000-0000-4000-8000-000000000001",
               "name": "Shadeform Managed Key", "is_default": True,
               "public_key": "ssh-ed25519 AAAAManagedBlob shadeform",
               "private_key": "-----BEGIN OPENSSH PRIVATE KEY-----MANAGED"}


async def no_sleep(_seconds: float) -> None:
    return None


def provider(fake: FakeShadeform, *, key: str = KEY,
             public_key: str = PUBLIC_KEY) -> RealShadeformProvider:
    return RealShadeformProvider(
        key, public_key_fn=lambda: public_key,
        transport=httpx.MockTransport(fake), sleep=no_sleep)


@pytest.mark.asyncio
async def test_without_a_key_nothing_is_sent_and_the_fix_is_named():
    fake = FakeShadeform()             # any request at all fails the test
    p = provider(fake, key="")
    reason = p.unconfigured_reason()
    assert "SHADEFORM_API_KEY" in reason and "Settings" in reason
    assert "platform.shadeform.ai/settings/api" in reason
    for call in (p.list_instance_types(), p.list_instances(fresh=True),
                 p.get_instance(INSTANCE_ID)):
        with pytest.raises(ProviderUnavailable) as err:
            await call
        # Unusable, not merely silent: the sweeps may stop waiting on it.
        assert not isinstance(err.value, ProviderUnreachable)
    with pytest.raises(ProviderError, match="not configured"):
        await p.launch_instance(OSLO, A4000, ["k"], [])
    with pytest.raises(ProviderError, match="not configured"):
        await p.terminate_instance(INSTANCE_ID)
    assert fake.requests == []
    assert provider(fake).unconfigured_reason() is None


@pytest.mark.asyncio
async def test_catalog_request_and_mapping():
    fake = FakeShadeform({"GET /instances/types": catalog})
    specs = await provider(fake).list_instance_types()
    request = fake.requests[0]
    assert request.headers["X-API-KEY"] == KEY
    assert "authorization" not in request.headers
    assert request.headers["accept"] == "application/json"
    assert {s.name: s.regions_available for s in specs}[A4000] == [OSLO]


@pytest.mark.asyncio
@pytest.mark.parametrize("answer,expected", [
    # A REFUSED key is not "no key": the provider is set up, and the boxes
    # the key launched outlive it. So it is a ProviderUnreachable too, and
    # the sweeps keep waiting on it exactly as they do through an outage.
    (httpx.Response(401, json={"title": "Unauthorized", "status": 401},
                    headers={"content-type": "application/problem+json"}),
     ProviderAuthRefused),
    (httpx.Response(403, text="forbidden"), ProviderAuthRefused),
    (httpx.Response(500, text="boom"), ProviderUnreachable),
    (httpx.Response(503, text=""), ProviderUnreachable),
    (httpx.Response(200, text="<html>not json</html>"), ProviderUnreachable),
    (httpx.Response(200, json={"something": "else"}), ProviderUnreachable),
    (httpx.ReadTimeout("slow"), ProviderUnreachable),
    (httpx.ConnectError("no route"), ProviderUnreachable),
])
async def test_a_read_that_cannot_answer_raises_and_never_returns_empty(
        answer, expected):
    for path, call in (
            ("GET /instances/types", lambda p: p.list_instance_types()),
            ("GET /instances", lambda p: p.list_instances(fresh=True))):
        fake = FakeShadeform({path: answer})
        with pytest.raises(ProviderUnavailable) as err:
            await call(provider(fake))
        assert isinstance(err.value, expected)
        # Only "no key at all" may read as unusable (see the test above):
        # a provider that is set up never lets a sweep stop waiting on it.
        assert isinstance(err.value, ProviderUnreachable)
        assert KEY not in str(err.value)


@pytest.mark.asyncio
async def test_a_refused_key_names_the_fix():
    fake = FakeShadeform({"GET /instances": httpx.Response(401, json={})})
    with pytest.raises(ProviderAuthRefused) as err:
        await provider(fake).list_instances()
    assert "refused the API key" in str(err.value)
    assert "platform.shadeform.ai/settings/api" in str(err.value)


@pytest.mark.asyncio
async def test_a_revoked_key_does_not_write_off_an_adopted_box(settings, db,
                                                               mock_client):
    """Revoking a key stops no machine. An adopted Shadeform box (no
    launch row: a lost database, a second install on the account) whose
    key is then refused must keep its connection, and no audit row may
    say it stopped. Before the fix a 401 read as "this provider runs
    nothing of ours", the box was reaped, and the audit said it was gone."""
    from app.orchestrator import Orchestrator
    from app.providers import LambdaProvider, ProviderRegistry

    refuse = {"now": False}

    def answer(request: httpx.Request) -> httpx.Response:
        if refuse["now"]:
            return httpx.Response(401, json={"title": "Unauthorized"})
        return ok({"instances": [instance(name="other-install-box")],
                   "total": 1})

    registry = ProviderRegistry()
    registry.register("lambda", LambdaProvider(mock_client))
    registry.register("shadeform", RealShadeformProvider(
        KEY, transport=httpx.MockTransport(answer), sleep=no_sleep))
    orch = Orchestrator(settings, registry, db, connect_fn=mock_connect_fn)
    try:
        assert await orch.adopt_running_instances(startup=False) == 1
        assert INSTANCE_ID in orch.connections
        assert db.find_launch_by_instance(INSTANCE_ID) is None

        refuse["now"] = True               # rotated on Shadeform's site
        await orch.instances_with_state()

        assert INSTANCE_ID in orch.connections
        assert "shadeform" not in orch._unavailable_providers
        assert orch.instance_known_gone(INSTANCE_ID) is False
        gone = db._execute(
            "SELECT COUNT(*) AS n FROM audit_log WHERE action = "
            "'external_termination_detected'").fetchone()["n"]
        assert gone == 0
    finally:
        await orch.shutdown()


@pytest.mark.asyncio
async def test_a_key_that_straddles_the_cut_leaves_no_fragment():
    """Error text is shortened to 300 characters. The key must be removed
    BEFORE that: a key crossing the cut used to leave its first characters
    in the message, where no later scrub could recognise them."""
    plain = httpx.Response(400, text="x" * 280 + " " + KEY + " refused")
    with pytest.raises(ProviderError) as err:
        await provider(FakeShadeform({"GET /instances": plain})
                       ).list_instances()
    assert KEY[:12] not in str(err.value)
    as_json = httpx.Response(409, json={"error": "y" * 290 + " " + KEY,
                                        "error_code": "BAD"})
    with pytest.raises(ProviderError) as err:
        await provider(FakeShadeform({INFO: ok(instance()),
                                      DELETE: as_json})
                       ).terminate_instance(INSTANCE_ID)
    assert KEY[:6] not in str(err.value)
    assert "NOT terminated" in str(err.value)


@pytest.mark.asyncio
async def test_listing_keeps_only_manifolds_instances_and_drops_the_dying():
    theirs = instance(id=OTHER_ID, name="my-notebook", tags=["research"])
    untagged = instance(id="3fd137ff-aabb-4d6b-a84c-b85bd4d5fe5f", tags=None)
    dying = instance(id="4ae248aa-bbcc-4e7c-b95d-c96ce5e6af6a",
                     status="deleting")
    gone = instance(id="5bf359bb-ccdd-4f8d-8a6e-d07df6f7ba7b",
                    status="deleted")
    fake = FakeShadeform({"GET /instances": ok({
        "instances": [instance(), theirs, untagged, dying, gone],
        "total": 5})})
    listed = await provider(fake).list_instances(fresh=True)
    assert [i.id for i in listed] == [INSTANCE_ID, dying["id"]]
    # The dying row is there, and does not count as running.
    assert [i.is_running for i in listed] == [True, False]
    assert listed[1].status == "terminating"
    params = fake.requests[0].url.params
    assert params["limit"] == "100" and params["offset"] == "0"


@pytest.mark.asyncio
async def test_listing_reads_every_page():
    ids = [f"{n:08x}-0000-4000-8000-000000000000" for n in range(150)]
    pages = [
        ok({"instances": [instance(id=i) for i in ids[:100]], "total": 150}),
        ok({"instances": [instance(id=i) for i in ids[100:]], "total": 150}),
    ]
    fake = FakeShadeform({"GET /instances": pages})
    listed = await provider(fake).list_instances()
    assert [i.id for i in listed] == ids
    assert [r.url.params["offset"] for r in fake.requests] == ["0", "100"]


@pytest.mark.asyncio
async def test_a_page_that_fails_fails_the_whole_listing():
    """A partial list would let the reconcile sweep write off whatever was
    on the page that did not arrive."""
    ids = [f"{n:08x}-0000-4000-8000-000000000000" for n in range(100)]
    fake = FakeShadeform({"GET /instances": [
        ok({"instances": [instance(id=i) for i in ids], "total": 130}),
        httpx.Response(500, text="boom")]})
    with pytest.raises(ProviderUnreachable):
        await provider(fake).list_instances()


@pytest.mark.asyncio
async def test_an_empty_account_is_empty_but_a_missing_field_is_unreadable():
    for body in ({"instances": [], "total": 0}, {"instances": None}):
        fake = FakeShadeform({"GET /instances": ok(body)})
        assert await provider(fake).list_instances() == []
    fake = FakeShadeform({"GET /instances": ok({"total": 0})})
    with pytest.raises(ProviderUnreachable):
        await provider(fake).list_instances()


@pytest.mark.asyncio
async def test_get_instance():
    info_path = f"GET /instances/{INSTANCE_ID}/info"
    fake = FakeShadeform({info_path: ok(instance(status="pending", ip=None))})
    info = await provider(fake).get_instance(INSTANCE_ID)
    assert info.status == "booting" and info.ip is None

    # 404: not on this account.
    fake = FakeShadeform({info_path: httpx.Response(404, text="no such")})
    assert await provider(fake).get_instance(INSTANCE_ID) is None
    # Someone else's instance is invisible here.
    fake = FakeShadeform({info_path: ok(instance(tags=["research"]))})
    assert await provider(fake).get_instance(INSTANCE_ID) is None
    # An id that is not a UUID cannot be a Shadeform instance: no request.
    fake = FakeShadeform()
    assert await provider(fake).get_instance("i-0123/../../sshkeys") is None
    assert fake.requests == []
    # A read that fails is not "gone".
    fake = FakeShadeform({info_path: httpx.Response(502, text="bad gateway")})
    with pytest.raises(ProviderUnreachable):
        await provider(fake).get_instance(INSTANCE_ID)


def launch_routes(**extra) -> dict:
    routes = {
        "GET /instances/types": catalog,
        "GET /sshkeys": keys(MANAGED_KEY, OUR_KEY),
        "POST /instances/create": ok({"id": INSTANCE_ID,
                                      "status": "creating"}),
    }
    routes.update(extra)
    return routes


SCRIPT = "#!/bin/bash\necho manifold boot\n"


@pytest.mark.asyncio
async def test_launch_sends_exactly_the_documented_create_body():
    fake = FakeShadeform(launch_routes())
    p = provider(fake)
    instance_id = await p.launch_instance(
        OSLO, A4000, ["laptop"], [], name="manifold-42", user_data=SCRIPT)
    assert instance_id == INSTANCE_ID

    # The catalog was re-read for THIS type just before the launch.
    types_call = fake.calls("GET /instances/types")[0]
    assert types_call.url.params["cloud"] == "hyperstack"
    assert types_call.url.params["shade_instance_type"] == "A4000"

    body = fake.body("POST /instances/create")
    script = body.pop("launch_configuration")
    assert body == {
        "cloud": "hyperstack",
        "region": "oslo-norway-1",
        "shade_instance_type": "A4000",
        "shade_cloud": True,
        # The launch's name, then 8 hex characters of its own.
        "name": body["name"],
        "os": choose_os(row("hyperstack", "A4000")["configuration"]
                        ["os_options"]),
        "tags": ["manifold"],
        # The key Manifold holds, found by its material: the registered
        # copy has a different comment and a different name.
        "ssh_key_id": KEY_ID,
    }
    assert re.fullmatch(r"manifold-42-[0-9a-f]{8}", body["name"])
    assert body["os"].endswith("_shade_os") and "cuda" in body["os"]
    assert script["type"] == "script"
    assert base64.b64decode(
        script["script_configuration"]["base64_script"]).decode() == SCRIPT
    # Never: a queued launch (billable later, outside the guards), a spot
    # rental, a volume, or a provider-side auto delete.
    sent = json.loads(fake.calls("POST /instances/create")[0].content)
    for forbidden in ("queue_window", "rental_type", "volume_ids",
                      "volume_mount", "auto_delete"):
        assert forbidden not in sent
    # The key was already registered, so nothing was added.
    assert fake.calls("POST /sshkeys/add") == []


@pytest.mark.asyncio
async def test_launch_registers_the_local_key_when_shadeform_lacks_it():
    stale = {"id": "99999999-9999-4999-8999-999999999999", "name": "laptop",
             "is_default": False,
             "public_key": "ssh-ed25519 AAAASomeOtherKeyBlob old@laptop"}
    fake = FakeShadeform(launch_routes(**{
        "GET /sshkeys": keys(MANAGED_KEY, stale),
        "POST /sshkeys/add": ok({"id": KEY_ID})}))
    await provider(fake).launch_instance(OSLO, A4000, ["laptop"], [],
                                         user_data=SCRIPT)
    added = fake.body("POST /sshkeys/add")
    # Never the stale same-named key, and a name nobody holds.
    assert added == {"name": "laptop-2", "public_key": PUBLIC_KEY}
    assert "private_key" not in added
    assert fake.body("POST /instances/create")["ssh_key_id"] == KEY_ID


@pytest.mark.asyncio
async def test_launch_without_a_local_public_key_refuses_before_creating():
    """Omitting ssh_key_id would install Shadeform's own key, which
    Manifold cannot log in with: a paid box nobody can open."""
    fake = FakeShadeform(launch_routes())
    with pytest.raises(ProviderError, match="SSH public key"):
        await provider(fake, public_key="").launch_instance(
            OSLO, A4000, ["k"], [], user_data=SCRIPT)
    assert fake.calls("POST /instances/create") == []


@pytest.mark.asyncio
async def test_launch_refusals_happen_before_the_create_call():
    fake = FakeShadeform(launch_routes())
    p = provider(fake)
    with pytest.raises(ProviderError, match="40000"):
        await p.launch_instance(OSLO, A4000, ["k"], [],
                                user_data="x" * MAX_SCRIPT_CHARS)
    with pytest.raises(ProviderError, match="cannot have a filesystem"):
        await p.launch_instance(OSLO, A4000, ["k"], ["data"])
    # No capacity in the freshly read row: a capacity error, nothing sent.
    with pytest.raises(ProviderCapacityError):
        await p.launch_instance("massedcompute:kansascity-usa-1",
                                "massedcompute:A6000", ["k"], [])
    assert fake.calls("POST /instances/create") == []
    assert fake.calls("POST /sshkeys/add") == []


def refusal(text="The operation was refused", code="SOME_CODE"):
    return httpx.Response(409, json={"error": text, "error_code": code})


@pytest.mark.asyncio
async def test_a_refused_launch_is_capacity_when_the_catalog_now_says_so():
    """No capacity error code is published. The catalog said available a
    moment ago; if it says unavailable right after the refusal, that is the
    evidence."""
    sold_out = shadeform_fixtures.catalog_response()
    for r in sold_out["instance_types"]:
        if (r["cloud"], r["shade_instance_type"]) == ("hyperstack", "A4000"):
            for a in r["availability"]:
                a["available"] = False
    fake = FakeShadeform(launch_routes(**{
        "GET /instances/types": [catalog(), ok(sold_out)],
        "POST /instances/create": refusal("no capacity for A4000")}))
    with pytest.raises(ProviderCapacityError) as err:
        await provider(fake).launch_instance(OSLO, A4000, ["k"], [],
                                             user_data=SCRIPT)
    # Shadeform's own words and code are kept for the first real refusal.
    assert "no capacity for A4000" in str(err.value)
    assert "SOME_CODE" in str(err.value)


@pytest.mark.asyncio
async def test_a_refused_launch_with_capacity_still_listed_is_not_retried():
    """Balance, quota, an account limit: not transient, so NOT a capacity
    error (the retry loop would spin on it). The message says where to
    look."""
    fake = FakeShadeform(launch_routes(**{
        "POST /instances/create": refusal("insufficient account balance",
                                          "BALANCE")}))
    with pytest.raises(ProviderError) as err:
        await provider(fake).launch_instance(OSLO, A4000, ["k"], [],
                                             user_data=SCRIPT)
    assert not isinstance(err.value, ProviderCapacityError)
    message = str(err.value)
    assert "insufficient account balance" in message and "BALANCE" in message
    assert "platform.shadeform.ai/settings/billing" in message
    assert "Nothing was started" in message


@pytest.mark.asyncio
async def test_a_refusal_nobody_could_double_check_is_not_called_capacity():
    fake = FakeShadeform(launch_routes(**{
        "GET /instances/types": [catalog(), httpx.Response(500, text="x")],
        "POST /instances/create": httpx.Response(409)}))   # the empty 409
    with pytest.raises(ProviderError) as err:
        await provider(fake).launch_instance(OSLO, A4000, ["k"], [],
                                             user_data=SCRIPT)
    assert not isinstance(err.value, ProviderCapacityError)
    assert "no explanation given" in str(err.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("status,body", [
    (400, "names a cloud that does not exist"),
    (404, "ssh key is not on this account"),
])
async def test_plain_text_launch_errors_are_quoted(status, body):
    fake = FakeShadeform(launch_routes(**{
        "POST /instances/create": httpx.Response(status, text=body)}))
    with pytest.raises(ProviderError) as err:
        await provider(fake).launch_instance(OSLO, A4000, ["k"], [],
                                             user_data=SCRIPT)
    assert not isinstance(err.value, (ProviderCapacityError,
                                      ProviderUnavailable))
    assert body in str(err.value) and str(status) in str(err.value)


@pytest.mark.asyncio
async def test_too_many_requests_send_a_launch_again_only_when_nothing_was_started():
    """Phase 552. Turned away at the create: nothing was started, and the launch
    waits for its turn. Turned away while a create without a clear answer is
    looked for: a machine may be there, and a second launch would pay twice."""
    busy = httpx.Response(429, text="slow down")
    fake = FakeShadeform(launch_routes(**{"POST /instances/create": busy}))
    with pytest.raises(ProviderTurnedAway, match="^Shadeform takes only so many requests"):
        await provider(fake).launch_instance(OSLO, A4000, ["k"], [], user_data=SCRIPT)
    fake = FakeShadeform(launch_routes(**{
        "POST /instances/create": httpx.Response(500, text="internal"),
        "GET /instances": busy}))
    with pytest.raises(ProviderCreateUnconfirmed):
        await provider(fake).launch_instance(OSLO, A4000, ["k"], [], user_data=SCRIPT)


@pytest.mark.asyncio
@pytest.mark.parametrize("create_answer", [
    httpx.Response(500, text="internal"),
    httpx.ReadTimeout("slow"),
    httpx.Response(200, json={"status": "creating"}),      # no id
    # Accepted, with a body that is not JSON (a proxy's HTML page). Review,
    # round three: it raised ProviderUnreachable straight out of the
    # create, a plain ProviderError the launch pipeline reads as "nothing
    # was started", and never looked at the listing.
    httpx.Response(200, text="<html>upstream proxy</html>"),
])
async def test_an_unconfirmed_create_is_checked_before_anyone_retries(
        create_answer):
    """Create has no idempotency key: a blind retry can start a second
    billable machine. The listing is looked at, and only a machine on it
    decides anything."""
    fake = None

    def sent_name() -> str:
        return fake.body("POST /instances/create")["name"]

    # The instance IS there: continue with it instead of failing. It is
    # found by the exact name this create sent, never by the launch's
    # name alone: an OLDER running box of the same launch name (every
    # deploy of one model has one) is not it (review, round two).
    fake = FakeShadeform(launch_routes(**{
        "POST /instances/create": create_answer,
        "GET /instances": lambda request: ok({"instances": [
            instance(id=OTHER_ID, name="manifold-42", status="active"),
            instance(name=sent_name(), status="creating", ip=None)]})}))
    assert await provider(fake).launch_instance(
        OSLO, A4000, ["k"], [], name="manifold-42",
        user_data=SCRIPT) == INSTANCE_ID

    # It is not there YET. That proves nothing (review, round three): a
    # create the client gave up on may still be running on Shadeform's
    # side, so the listing read a moment later can be too early. It used
    # to say "nothing appears to have been started. Launch again." Now the
    # outcome is unknown, and the reconcile sweep keeps looking for the
    # exact name this create sent.
    fake = FakeShadeform(launch_routes(**{
        "POST /instances/create": create_answer,
        "GET /instances": ok({"instances": [
            instance(name="some-other-launch")]})}))
    with pytest.raises(ProviderCreateUnconfirmed) as err:
        await provider(fake).launch_instance(
            OSLO, A4000, ["k"], [], name="manifold-42", user_data=SCRIPT)
    assert "nothing appears to have been started" not in str(err.value)
    assert "is listed on Shadeform yet" in str(err.value)
    assert err.value.instance_name == sent_name()
    assert len(fake.calls("GET /instances")) == 1

    # Nobody can tell: say THAT, and where to look. Its own class, so
    # the launch is not read as "nothing was started", and it carries
    # the exact name the sweep must look for.
    fake = FakeShadeform(launch_routes(**{
        "POST /instances/create": create_answer,
        "GET /instances": httpx.Response(500, text="x")}))
    with pytest.raises(ProviderCreateUnconfirmed) as err:
        await provider(fake).launch_instance(
            OSLO, A4000, ["k"], [], name="manifold-42", user_data=SCRIPT)
    assert "could not confirm" in str(err.value)
    assert "platform.shadeform.ai/instances" in str(err.value)
    assert err.value.instance_name == sent_name()


INFO = f"GET /instances/{INSTANCE_ID}/info"
DELETE = f"POST /instances/{INSTANCE_ID}/delete"


@pytest.mark.asyncio
async def test_terminate_success_is_a_200_with_an_empty_body():
    fake = FakeShadeform({INFO: ok(instance()),
                          DELETE: httpx.Response(200)})
    assert await provider(fake).terminate_instance(INSTANCE_ID) is True
    delete = fake.calls(DELETE)[0]
    assert delete.method == "POST" and delete.content == b""


@pytest.mark.asyncio
async def test_terminate_is_idempotent_for_an_instance_already_gone():
    for answer in (httpx.Response(404, text="no such instance"),
                   ok(instance(status="deleting")),
                   ok(instance(status="deleted"))):
        fake = FakeShadeform({INFO: answer})
        assert await provider(fake).terminate_instance(INSTANCE_ID) is True
        assert fake.calls(DELETE) == []


@pytest.mark.asyncio
async def test_terminate_waits_out_creating_then_deletes():
    creating = ok(instance(status="creating", ip=None))
    fake = FakeShadeform({
        INFO: [creating, creating, ok(instance(status="pending_provider"))],
        DELETE: httpx.Response(200)})
    assert await provider(fake).terminate_instance(INSTANCE_ID) is True
    assert len(fake.calls(INFO)) == 3 and len(fake.calls(DELETE)) == 1


@pytest.mark.asyncio
async def test_an_instance_stuck_creating_is_never_reported_terminated():
    fake = FakeShadeform({INFO: ok(instance(status="creating", ip=None))})
    with pytest.raises(ProviderError) as err:
        await provider(fake).terminate_instance(INSTANCE_ID)
    assert "NOT terminated" in str(err.value)
    # Bounded: it asked a handful of times and then said so.
    assert 2 <= len(fake.calls(INFO)) <= 20
    assert fake.calls(DELETE) == []


@pytest.mark.asyncio
async def test_a_refused_delete_is_not_success():
    """A 409 is 'the operation was refused', not 'deleted'."""
    fake = FakeShadeform({
        INFO: ok(instance(status="active")),
        DELETE: refusal("instance is not in a state that allows it")})
    with pytest.raises(ProviderError) as err:
        await provider(fake).terminate_instance(INSTANCE_ID)
    assert "NOT terminated" in str(err.value)
    assert "not in a state that allows it" in str(err.value)

    # ...unless a second look shows it went away on its own.
    fake = FakeShadeform({
        INFO: [ok(instance(status="active")),
               ok(instance(status="deleting"))],
        DELETE: refusal()})
    assert await provider(fake).terminate_instance(INSTANCE_ID) is True


@pytest.mark.asyncio
async def test_a_delete_that_got_no_answer_is_not_success():
    for answer in (httpx.Response(500, text="x"), httpx.ReadTimeout("slow")):
        fake = FakeShadeform({INFO: ok(instance()), DELETE: answer})
        with pytest.raises(ProviderUnreachable):
            await provider(fake).terminate_instance(INSTANCE_ID)


@pytest.mark.asyncio
async def test_terminate_cannot_name_an_instance_manifold_did_not_launch():
    fake = FakeShadeform({INFO: ok(instance(tags=["research"]))})
    with pytest.raises(ProviderError, match="will not delete"):
        await provider(fake).terminate_instance(INSTANCE_ID)
    assert fake.calls(DELETE) == []


@pytest.mark.asyncio
async def test_an_instance_this_process_created_is_ours_even_untagged():
    """Tags are not a required field of the Instance object."""
    fake = FakeShadeform(launch_routes(**{
        INFO: ok(instance(tags=None)), DELETE: httpx.Response(200)}))
    p = provider(fake)
    assert await p.launch_instance(OSLO, A4000, ["k"], [],
                                   user_data=SCRIPT) == INSTANCE_ID
    assert (await p.get_instance(INSTANCE_ID)).id == INSTANCE_ID
    assert await p.terminate_instance(INSTANCE_ID) is True


# -- the key stays put -----------------------------------------------------------


def test_the_key_is_in_no_repr():
    p = RealShadeformProvider(KEY)
    assert KEY not in repr(p) and KEY not in str(p)
    assert "configured=True" in repr(p)
    settings = Settings(shadeform_api_key=KEY)
    assert KEY not in repr(settings)
    assert settings.shadeform_api_key == KEY


@pytest.mark.asyncio
async def test_the_key_is_in_no_exception_and_no_log_line(caplog):
    """Even when Shadeform's own error body echoes it back."""
    caplog.set_level(logging.DEBUG)
    echo = httpx.Response(409, json={"error": f"bad request with {KEY}",
                                     "error_code": "X"})
    fake = FakeShadeform(launch_routes(**{"POST /instances/create": echo}))
    p = provider(fake)
    failures = []
    for call in (
            lambda: p.launch_instance(OSLO, A4000, ["k"], [],
                                      user_data=SCRIPT),
            lambda: provider(FakeShadeform({"GET /instances": httpx.Response(
                401, text=f"key {KEY} refused")})).list_instances(),
            lambda: provider(FakeShadeform({"GET /instances/types":
                                            httpx.Response(500, text=KEY)})
                             ).list_instance_types(),
            lambda: provider(FakeShadeform({"GET /instances":
                                            httpx.ConnectError(KEY)})
                             ).list_instances(),
            lambda: provider(FakeShadeform({
                INFO: ok(instance()),
                DELETE: httpx.Response(409, text=KEY)})
            ).terminate_instance(INSTANCE_ID)):
        with pytest.raises(ProviderError) as err:
            await call()
        failures.append(err.value)
    for failure in failures:
        assert KEY not in str(failure) and KEY not in repr(failure)
        # No chained httpx exception either: those hold the request,
        # headers included.
        assert failure.__cause__ is None
    assert KEY not in caplog.text
    # The managed key's private half never reaches a log line either.
    assert "BEGIN OPENSSH PRIVATE KEY" not in caplog.text


# -- the login user: dial target and boot script -----------------------------------


def shadeform_info(**overrides) -> CloudInstanceInfo:
    return info_from_instance(instance(**overrides))


def test_the_dial_target_carries_the_reported_user_and_port():
    direct, tailnet = DirectSSHConnectionManager(), TailscaleConnectionManager()
    info = shadeform_info(ssh_port=2222)
    assert direct.dial_login(info) == ("shadeform", 2222)
    # Over the tailnet the box itself answers, on sshd's own port: the
    # forwarded public port does not apply. The user is still the box's.
    assert tailnet.dial_login(info) == ("shadeform", None)
    # Nothing reported, nothing invented.
    assert direct.dial_login(shadeform_info(ssh_user=None, ssh_port=None)) \
        == (None, None)


def test_a_connection_dials_with_the_given_user_or_the_configured_one():
    ssh = make_settings_ssh()
    default = ManagedConnection("203.0.113.7", ssh)
    assert default.username == "ubuntu" and default.port is None
    assert default.host_key_name == "203.0.113.7"
    shade = ManagedConnection("203.0.113.7", ssh, username="shadeform",
                              port=2222)
    assert shade.username == "shadeform" and shade.port == 2222
    # Its own pin: another machine behind the same address on another
    # forwarded port must not share a host key with it.
    assert shade.host_key_name == "[203.0.113.7]:2222"
    assert host_key_name("203.0.113.7", 22) == "203.0.113.7"


def make_settings_ssh():
    from app.config import SSHSettings
    return SSHSettings(key_name="k")


@pytest.mark.asyncio
async def test_the_real_dial_passes_user_and_port_to_asyncssh(monkeypatch):
    import asyncssh

    seen = []

    class FakeConn:
        def get_server_host_key(self):
            return None

        def connection_lost(self, exc=None):
            pass

    async def fake_connect(host, **kwargs):
        seen.append((host, kwargs))
        return FakeConn()

    monkeypatch.setattr(asyncssh, "connect", fake_connect)
    ssh = make_settings_ssh()
    await ManagedConnection("203.0.113.7", ssh, username="shadeform",
                            port=2222)._default_connect()
    await ManagedConnection("198.51.100.9", ssh)._default_connect()
    (host, shade), (_, default) = seen
    assert host == "203.0.113.7"
    assert shade["username"] == "shadeform" and shade["port"] == 2222
    # A Lambda or GCP dial is what it always was: the configured user, and
    # no port argument at all.
    assert default["username"] == "ubuntu" and "port" not in default


def test_the_boot_script_sets_up_the_login_user_it_is_given():
    ubuntu = build_user_data()
    shade = build_user_data(login_user=LOGIN_USER)
    for line in ("usermod -aG docker shadeform",
                 "setfacl -m u:shadeform:rw /var/run/docker.sock",
                 "chown shadeform:shadeform /workspace/ephemeral",
                 "HOME=/home/shadeform bash",
                 "/home/shadeform/.bashrc"):
        assert line in shade, line
    # The only 'ubuntu' left is the docker image tag.
    for line in shade.splitlines():
        if "ubuntu" in line and not line.lstrip().startswith("#"):
            assert "base-ubuntu22.04" in line, line
    # And the default script is the Shadeform one with the user swapped
    # back: the parameter changed nothing else.
    assert shade.replace("shadeform", "ubuntu") == ubuntu
    assert build_user_data(login_user="ubuntu") == ubuntu


@pytest.mark.parametrize("bad", ["", "root; rm -rf /", "a b", "$(id)",
                                 "Shadeform", "x" * 40])
def test_a_login_user_that_is_not_an_account_name_is_refused(bad):
    with pytest.raises(ValueError):
        build_user_data(login_user=bad)


# -- through the orchestrator and the routes --------------------------------------


class RecordingShadeform(MockShadeformProvider):
    """The mock, remembering the boot script each launch was handed."""

    def __init__(self):
        super().__init__()
        self.scripts: list[str] = []

    async def launch_instance(self, region, instance_type, ssh_key_names,
                              filesystem_names, name="", user_data=""):
        self.scripts.append(user_data)
        return await super().launch_instance(
            region, instance_type, ssh_key_names, filesystem_names,
            name=name, user_data=user_data)


def use_mock_shadeform(client) -> RecordingShadeform:
    """Swap the registered-but-unconfigured real provider for the mock,
    behind the same name (the seam test_provider_toggle uses for GCP)."""
    mock = RecordingShadeform()
    client.app.state.orchestrator.providers.register("shadeform", mock)
    return mock


SHADEFORM_TARGET = {"instance_type": A4000, "region": OSLO,
                    "filesystem": "", "provider": "shadeform"}


def test_create_app_registers_shadeform_unconfigured_and_harmless(client):
    """The real provider with no key: registered, explains itself, and
    never touches the network (a request would raise, there is no
    transport stubbed here)."""
    orchestrator = client.app.state.orchestrator
    real = orchestrator.providers.get_provider("shadeform")
    assert isinstance(real, RealShadeformProvider)
    assert real.unconfigured_reason()
    assert client.get("/settings/status").json()["shadeform_configured"] is False
    resp = client.post("/instances", json=SHADEFORM_TARGET)
    assert resp.status_code == 400
    assert "SHADEFORM_API_KEY" in resp.json()["detail"]
    # The other clouds are untouched by its presence.
    assert client.get("/instances").status_code == 200


def test_a_shadeform_launch_goes_through_the_guards_and_dials_as_shadeform(
        client):
    mock = use_mock_shadeform(client)
    resp = client.post("/instances", json=SHADEFORM_TARGET)
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["status"] == "active", launch
    assert launch["provider"] == "shadeform"
    assert launch["hourly_rate_cents"] == 15

    # The boot script was built for the shadeform account...
    assert len(mock.scripts) == 1
    assert "usermod -aG docker shadeform" in mock.scripts[0]
    assert "User=ubuntu" not in mock.scripts[0]
    # ...and the managed connection logs in as the user the instance
    # reported.
    instance_id = launch["lambda_instance_id"]
    conn = client.app.state.orchestrator.connections[instance_id]
    assert conn.username == "shadeform"

    # It holds the account's one concurrency slot like any other box: the
    # guard that counts it is the orchestrator's, not the provider's.
    second = client.post("/instances", json=SHADEFORM_TARGET)
    assert second.status_code == 409
    assert "Concurrency guard" in second.json()["detail"]

    # And it terminates through the orchestrator.
    done = client.delete(f"/instances/{instance_id}?force=true")
    assert done.status_code == 200, done.text
    assert mock.deleted_ids == [instance_id]


def test_a_delete_shadeform_refuses_reaches_the_caller_in_its_words(client):
    """Shadeform will not delete a box that is still being created, and
    the adapter says so ("It is NOT terminated"). No route translated a
    ProviderError, so DELETE /instances answered a bare 500 and the
    sentence was lost. Now it is a 502 that carries it, and the launch
    row is not marked terminated."""
    mock = use_mock_shadeform(client)
    resp = client.post("/instances", json=SHADEFORM_TARGET)
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["status"] == "active", launch
    instance_id = launch["lambda_instance_id"]

    async def still_creating(iid):
        raise ProviderError(
            f"Instance {iid} is still being created, and Shadeform does "
            f"not delete an instance in that state. It is NOT terminated. "
            f"Try again in a minute.")
    mock.terminate_instance = still_creating
    refused = client.delete(f"/instances/{instance_id}?force=true")
    assert refused.status_code == 502, refused.text
    assert "It is NOT terminated" in refused.json()["detail"]
    after = client.get(f"/launches/{launch['id']}").json()
    assert after["status"] == "active"


def test_a_lambda_launch_still_boots_and_dials_as_ubuntu(client, mock_client):
    """The other half of the login-user change: nothing moved for Lambda."""
    resp = client.post("/instances", json={
        "instance_type": "gpu_1x_a10", "region": "us-east-1",
        "filesystem": "manifold-data"})
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["status"] == "active", launch
    conn = client.app.state.orchestrator.connections[
        launch["lambda_instance_id"]]
    assert conn.username == "ubuntu" and conn.port is None


def test_shadeform_launches_are_scratch_only(client):
    use_mock_shadeform(client)
    resp = client.post("/instances", json={**SHADEFORM_TARGET,
                                           "filesystem": "manifold-data"})
    assert resp.status_code == 400
    assert "Shadeform machine cannot have a filesystem" in resp.json()["detail"]


def test_no_capacity_on_shadeform_fails_the_launch_as_capacity(client):
    """ProviderCapacityError takes the retry path and ends as the same
    'No capacity after N attempts' a Lambda stockout ends as."""
    use_mock_shadeform(client)
    resp = client.post("/instances", json={
        **SHADEFORM_TARGET, "instance_type": "massedcompute:A6000",
        "region": "massedcompute:kansascity-usa-1"})
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["status"] == "failed"
    assert "No capacity after" in launch["error"]


def test_a_failed_creation_reaches_the_launch_error_in_shadeforms_words(client):
    mock = use_mock_shadeform(client)

    async def errored(instance_id):
        return shadeform_info(id=instance_id, status="error", ip=None,
                              status_details="no hosts available")

    mock.get_instance = errored
    resp = client.post("/instances", json=SHADEFORM_TARGET)
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert launch["status"] == "failed"
    assert "no hosts available" in launch["error"]
    # The record still exists on Shadeform, so no stop time was invented.
    assert launch.get("terminated_at") is None


def test_an_unreadable_shadeform_blocks_its_own_launch_not_the_others(client):
    mock = use_mock_shadeform(client)
    mock.unavailable = "Shadeform refused the API key (HTTP 401)."
    resp = client.post("/instances", json=SHADEFORM_TARGET)
    assert resp.status_code == 503
    assert "refused the API key" in resp.json()["detail"]
    # Lambda launches and the instances view carry on.
    assert client.get("/instances").status_code == 200
    assert client.get("/instance-types").status_code == 200


def test_the_catalog_route_serves_shadeform_types(client):
    use_mock_shadeform(client)
    resp = client.get("/instance-types?provider=shadeform")
    assert resp.status_code == 200, resp.text
    assert A4000 in json.dumps(resp.json())


# -- the Settings credential route ---------------------------------------------


def settings_app(tmp_path, factory, **overrides):
    return create_app(
        make_settings(tmp_path, **overrides),
        lambda_client=__import__("app.lambda_api", fromlist=["x"]
                                 ).MockLambdaClient(),
        storage_factory=lambda fs: None,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: None,
        shadeform_provider_factory=factory,
        env_path=tmp_path / ".env",
        research_keys_path=tmp_path / "research-keys.env",
    )


def accepting_factory(seen: list):
    def factory(api_key):
        seen.append(api_key)
        return MockShadeformProvider()
    return factory


def test_a_valid_key_is_saved_applied_and_never_shown(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    seen: list = []
    app = settings_app(tmp_path, accepting_factory(seen))
    with TestClient(app) as client:
        assert client.get("/settings/status").json()[
            "shadeform_configured"] is False
        resp = client.post("/settings/shadeform-key",
                           json={"api_key": f"  {KEY}\n"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        # Presence and length. Nothing else about the key.
        assert body == {"valid": True, "configured": True,
                        "key_length": len(KEY),
                        "manifold_instances_visible": 0,
                        "applied_live": True,
                        "new_default": None}      # Lambda has a key here
        assert KEY not in resp.text
        assert seen == [KEY]

        # Written to .env, and only there.
        assert f"SHADEFORM_API_KEY={KEY}" in (tmp_path / ".env").read_text()
        status = client.get("/settings/status")
        assert status.json()["shadeform_configured"] is True
        assert KEY not in status.text

        # The running provider has it: no restart needed.
        live = client.app.state.orchestrator.providers.get_provider(
            "shadeform")
        assert live.unconfigured_reason() is None
        assert KEY not in repr(live)

        # Audited, without the value.
        audit = client.get("/audit").text
        assert "settings_shadeform_key" in audit
        assert KEY not in audit
        # Nor in any other response that describes configuration.
        for path in ("/preferences", "/health"):
            assert KEY not in client.get(path).text
    assert KEY not in caplog.text
    # Not in the database either.
    db_bytes = (tmp_path / "test.db").read_bytes()
    assert KEY.encode() not in db_bytes


def test_a_rejected_key_is_not_saved_and_not_echoed(tmp_path):
    class Rejecting(MockShadeformProvider):
        async def list_instances(self, *, fresh=False):
            raise ProviderAuthRefused("Shadeform refused the API key (HTTP 401) "
                                      "while listing instances.")

    app = settings_app(tmp_path, lambda key: Rejecting())
    with TestClient(app) as client:
        resp = client.post("/settings/shadeform-key", json={"api_key": KEY})
        assert resp.status_code == 400
        assert "refused the API key" in resp.json()["detail"]
        assert KEY not in resp.text
        env = tmp_path / ".env"
        assert not env.exists() or KEY not in env.read_text()
        assert client.get("/settings/status").json()[
            "shadeform_configured"] is False


def test_a_key_shadeform_refuses_is_a_400_not_an_outage(tmp_path):
    """A refused key raises ProviderAuthRefused, which is also a
    ProviderUnreachable (so the sweeps keep waiting on it). Validating a
    NEW key must still call it what it is: refused, not unreachable."""
    def refused(request):
        return httpx.Response(401, json={"title": "Unauthorized"})

    app = settings_app(tmp_path, lambda key: RealShadeformProvider(
        key, transport=httpx.MockTransport(refused), sleep=no_sleep))
    with TestClient(app) as client:
        resp = client.post("/settings/shadeform-key", json={"api_key": KEY})
        assert resp.status_code == 400, resp.text
        assert "did not accept this key" in resp.json()["detail"]
        assert KEY not in resp.text
        env = tmp_path / ".env"
        assert not env.exists() or KEY not in env.read_text()


def test_too_many_requests_say_nothing_about_the_key(tmp_path):
    """Phase 555. It was "Shadeform did not accept this key"."""
    app = settings_app(tmp_path, lambda key: RealShadeformProvider(
        key, transport=httpx.MockTransport(lambda request: httpx.Response(429)),
        sleep=no_sleep))
    with TestClient(app) as client:
        resp = client.post("/settings/shadeform-key", json={"api_key": KEY})
        assert (resp.status_code, resp.json()["detail"]) == (502, (
            "The key could not be checked, so it was not saved. Shadeform takes only "
            "so many requests a minute from one account."))
        assert not (tmp_path / ".env").exists()


def test_an_unreachable_shadeform_is_a_502_not_a_bad_key(tmp_path):
    class Unreachable(MockShadeformProvider):
        async def list_instances(self, *, fresh=False):
            raise ProviderUnreachable("Shadeform did not answer within 30s.")

    app = settings_app(tmp_path, lambda key: Unreachable())
    with TestClient(app) as client:
        resp = client.post("/settings/shadeform-key", json={"api_key": KEY})
        assert resp.status_code == 502
        assert KEY not in resp.text
        env = tmp_path / ".env"
        assert not env.exists() or KEY not in env.read_text()


def test_an_empty_key_is_refused(tmp_path):
    app = settings_app(tmp_path, accepting_factory([]))
    with TestClient(app) as client:
        assert client.post("/settings/shadeform-key",
                           json={"api_key": "   "}).status_code == 422


def test_the_key_route_is_admin_only(tmp_path):
    from app.auth import ROUTE_ROLES
    assert ROUTE_ROLES[("POST", "/settings/shadeform-key")] == "admin"

    owner_token = "owner-token-for-shadeform-rbac"
    app = settings_app(tmp_path, accepting_factory([]),
                       api_token=owner_token,
                       guardrails=Guardrails(max_concurrent_instances=1,
                                             max_hourly_spend_usd=4.0))
    with TestClient(app, headers={
            "Authorization": f"Bearer {owner_token}"}) as owner:
        def minted(name, role):
            body = owner.post("/principals",
                              json={"name": name, "role": role}).json()
            c = TestClient(owner.app)
            c.headers.update({"Authorization": f"Bearer {body['token']}"})
            return c

        payload = {"api_key": KEY}
        # No token at all, a viewer, an operator: all refused, nothing saved.
        assert TestClient(owner.app).post(
            "/settings/shadeform-key", json=payload).status_code == 401
        assert minted("watcher", "viewer").post(
            "/settings/shadeform-key", json=payload).status_code == 403
        assert minted("worker", "operator").post(
            "/settings/shadeform-key", json=payload).status_code == 403
        env = tmp_path / ".env"
        assert not env.exists() or KEY not in env.read_text()
        # An admin may.
        assert minted("boss", "admin").post(
            "/settings/shadeform-key", json=payload).status_code == 200
        assert f"SHADEFORM_API_KEY={KEY}" in env.read_text()


def test_auto_manage_and_auto_launch_watches_are_refused_on_shadeform(
        client):
    """Review, round two. An auto-managed job needs a filesystem (outputs
    are synced there before the box is terminated) and an auto-launch
    watch attaches one, and Shadeform launches are scratch-only. Both used
    to be accepted, then the job failed at launch or parked "until
    capacity appears" with a promise to launch that could never be kept,
    and the watch announced "Auto-launching" and was always refused.
    Now both are refused when they are submitted, and say why."""
    mock = use_mock_shadeform(client)
    for filesystem in ("anything", ""):
        resp = client.post("/tasks", json={
            "template": "whisper-batch", "parameters": {},
            "auto_manage": True, "gpu_type": A4000, "region": OSLO,
            "filesystem": filesystem, "provider": "shadeform"})
        assert resp.status_code == 422, resp.text
        assert "cannot have a machine of its own on shadeform" in resp.json()["detail"]
    assert client.get("/tasks").json()["tasks"] == []

    resp = client.post("/watches", json={
        "instance_type": A4000, "region": OSLO, "filesystem": "anything",
        "auto_launch": True, "provider": "shadeform"})
    assert resp.status_code == 400, resp.text
    assert "Shadeform machine cannot have one" in resp.json()["detail"]
    # A watch that only tells you still works.
    resp = client.post("/watches", json={
        "instance_type": A4000, "region": OSLO, "provider": "shadeform"})
    assert resp.status_code == 201, resp.text
    assert mock.launch_requests == []


class FlakyReads(RecordingShadeform):
    """get_instance fails once with no answer (a 502), then reads."""

    def __init__(self):
        super().__init__()
        self.failed_reads = 0

    async def get_instance(self, instance_id):
        if self.failed_reads == 0:
            self.failed_reads += 1
            raise ProviderUnreachable(
                "Shadeform failed while reading instance (HTTP 502).")
        return await super().get_instance(instance_id)


def test_one_unanswered_read_during_boot_does_not_fail_the_launch(client):
    """Review, round two. The boot wait reads the instance every few
    seconds for as long as the boot takes, and Shadeform raises
    ProviderUnreachable on any timeout or 5xx: "nothing was read,
    conclude nothing". One such read used to escape the wait and mark the
    launch failed ("internal error") while the box went on booting and
    billing with nobody waiting for it. It is now one more poll."""
    mock = FlakyReads()
    client.app.state.orchestrator.providers.register("shadeform", mock)
    resp = client.post("/instances", json=SHADEFORM_TARGET)
    assert resp.status_code == 202, resp.text
    launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
    assert mock.failed_reads == 1
    assert launch["status"] == "active", launch["error"]
    assert launch["lambda_instance_id"] in \
        client.app.state.orchestrator.connections


def test_an_unconfirmed_shadeform_create_is_recorded_and_settled(client):
    """Review, round two. When Shadeform's create did not confirm AND the
    look for the machine failed too, the adapter raises
    ProviderCreateUnconfirmed carrying the exact name it sent. The launch
    must record that a machine may exist (a plain ProviderError reads as
    "nothing was started", and an autowake alias then launched again on
    top of it). The sweep binds the machine once Shadeform lists it."""
    mock = use_mock_shadeform(client)
    mock.launch_error = ProviderCreateUnconfirmed(
        "Shadeform did not answer within 30s. Manifold could not confirm.",
        instance_name="manifold-x-0123abcd")
    resp = client.post("/instances", json=SHADEFORM_TARGET)
    assert resp.status_code == 202, resp.text
    launch_id = resp.json()["launch"]["id"]
    launch = wait_for_launch_status(client, launch_id)
    assert launch["status"] == "failed"
    assert launch["lambda_instance_id"] is None
    assert launch["create_unconfirmed_name"] == "manifold-x-0123abcd"
    assert "Whether a machine was started is unknown" in launch["error"]

    # Shadeform answers again, and the machine is there after all.
    import asyncio
    box_id = asyncio.run(MockShadeformProvider.launch_instance(
        mock, OSLO, A4000, ["k"], [], name="ignored"))
    mock.instances[box_id] = mock.instances[box_id].model_copy(
        update={"name": "manifold-x-0123abcd"})
    client.get("/instances")
    assert client.get(f"/launches/{launch_id}").json()[
        "lambda_instance_id"] == box_id


# -- review, round three ------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_name_handed_out_before_the_create_is_the_name_sent():
    """The launch pipeline asks for the create's name BEFORE the call
    (create_name), because the boot script and the launch row need it.
    launch_instance then sends exactly that name, once. Any other name is
    still made fitting and unique, so no create ever sends a name another
    create could have sent."""
    mock = MockShadeformProvider()
    name = mock.create_name("serve-Llama-3.1-8B-Instruct")
    assert _NAME_RE.match(name)
    assert name.startswith("serve-Llama-3-1-8B-Instruct-")
    instance_id = await mock.launch_instance(OSLO, A4000, ["k"], [],
                                             name=name)
    assert mock.launch_requests[-1]["name"] == name
    assert (await mock.get_instance(instance_id)).name == name
    # Handed out once. Sent again it is just a caller's name, made unique.
    await mock.launch_instance(OSLO, A4000, ["k"], [], name=name)
    again = mock.launch_requests[-1]["name"]
    assert again != name and again.startswith(name + "-")

    # The real adapter does the same.
    fake = FakeShadeform(launch_routes())
    real = provider(fake)
    name = real.create_name("serve-Qwen2.5-7B")
    await real.launch_instance(OSLO, A4000, ["k"], [], name=name,
                               user_data=SCRIPT)
    assert fake.body("POST /instances/create")["name"] == name


@pytest.mark.asyncio
async def test_an_issued_name_is_forgotten_when_the_create_never_goes_out():
    """Review, round four. create_name remembers every name it hands out,
    and only launch_instance forgot one, after its catalog read. A launch
    that failed before that (the catalog could not be read, no key, a bad
    type name) or was cancelled there left the name in memory for the
    life of the process: one more per autowake retry through an outage."""
    fake = FakeShadeform(launch_routes(**{
        "GET /instances/types": httpx.Response(503, text="down")}))
    real = provider(fake)
    for _ in range(3):
        name = real.create_name("my-box")
        assert real._issued_names == {name}
        with pytest.raises(ProviderError):
            await real.launch_instance(OSLO, A4000, ["k"], [], name=name,
                                       user_data=SCRIPT)
        assert real._issued_names == set()
    assert fake.calls("POST /instances/create") == []    # nothing was sent

    mock = MockShadeformProvider()
    mock.launch_error = ProviderError("refused")
    name = mock.create_name("my-box")
    with pytest.raises(ProviderError):
        await mock.launch_instance(OSLO, A4000, ["k"], [], name=name)
    assert mock._issued_names == set()


def test_a_tailscale_launch_on_shadeform_dials_the_name_its_box_joined_as(
        tmp_path):
    """Review, round three. The boot script runs `tailscale up
    --hostname=<name>`, and in tailscale mode Manifold dials the name the
    cloud reports for the instance. The script was built with the launch's
    name ('my-box') before the adapter made the name it sent
    ('my-box-1cb8a27c'), so every tailscale launch on Shadeform dialed a
    tailnet name that did not exist: no SSH, a failed launch, and a box
    billing with nothing reaping it. The script now carries the name the
    create sends."""
    from pathlib import Path
    from app.image_checker import MockImageChecker
    from app.lambda_api import MockLambdaClient
    from app.storage import MockStorage
    settings = make_settings(tmp_path,
                             tailscale_authkey="tskey-auth-" + "k" * 40)
    app = create_app(
        settings, lambda_client=MockLambdaClient(),
        storage_factory=lambda fs: MockStorage(),
        connect_fn=mock_connect_fn, image_checker=MockImageChecker(),
        notification_sender=lambda title, body: None,
        custom_templates_dir=Path(settings.db_path).parent / "templates",
        research_keys_path=Path(settings.db_path).parent / "rk.env",
        env_path=Path(settings.db_path).parent / ".env")
    with TestClient(app) as client:
        mock = use_mock_shadeform(client)
        resp = client.post("/instances", json={
            **SHADEFORM_TARGET, "connection_mode": "tailscale",
            "name": "my-box"})
        assert resp.status_code == 202, resp.text
        launch = wait_for_launch_status(
            client, resp.json()["launch"]["id"],
            statuses=("active", "failed", "booting"))
        instance_id = launch["lambda_instance_id"]
        sent = mock.instances[instance_id].name
        assert sent.startswith("my-box-") and sent != "my-box"
        hostname = re.search(r"--hostname='([^']*)'",
                             mock.scripts[0]).group(1)
        assert hostname == sent
        conn = client.app.state.orchestrator.connections[instance_id]
        assert conn.host == hostname


@pytest.mark.asyncio
async def test_an_accepted_create_with_an_unreadable_answer_is_unknown(
        tmp_path):
    """Review, round three. Shadeform accepted the create (HTTP 200, so a
    machine is being made) with a body that is not JSON, a proxy's HTML
    page for instance. The adapter raised a plain ProviderError, which the
    launch pipeline records as "nothing was started": the tagged machine
    was adopted as launched outside Manifold and an autowake alias woke a
    second one. End to end over the real adapter, the launch now records
    the exact name that create sent as a create whose outcome is
    unknown."""
    from app import autowake
    from app.db import Database
    from app.lambda_api import MockLambdaClient
    from app.orchestrator import Orchestrator
    from app.providers.lambda_provider import LambdaProvider
    from app.providers.registry import ProviderRegistry
    fake = FakeShadeform(launch_routes(**{
        "POST /instances/create": httpx.Response(200,
                                                 text="<html>ok</html>"),
        "GET /instances": ok({"instances": []})}))
    settings = make_settings(tmp_path, guardrails=Guardrails(
        max_concurrent_instances=3, max_hourly_spend_usd=40.0))
    registry = ProviderRegistry()
    registry.register("lambda", LambdaProvider(MockLambdaClient()))
    registry.register("shadeform", provider(fake))
    orch = Orchestrator(settings, registry, Database(settings.db_path),
                        connect_fn=mock_connect_fn)
    launch = await orch.request_launch(
        instance_type=A4000, region=OSLO, filesystem="",
        provider="shadeform", name="serve-Qwen2.5-7B")
    final = await orch.wait_for_launch(launch["id"])
    assert final["status"] == "failed"
    assert final["lambda_instance_id"] is None
    assert final["create_unconfirmed_at"] is not None
    assert final["create_unconfirmed_name"] == fake.body(
        "POST /instances/create")["name"]
    assert "not JSON" in final["error"]
    assert autowake.machine_may_be_up(final)
    await orch.shutdown()
