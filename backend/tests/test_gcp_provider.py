"""Phase 87: Google, for real - every decision testable without Google.

The SDK never appears here. The pure shelf logic tests directly; the
provider's behaviour tests through the same seams the real code uses
(injected fakes for the aggregated lists and the insert operation), and
the orchestrator/route seams test in mock mode. What CANNOT be proven
here - ADC actually resolving, an operation actually creating a machine,
the driver block actually producing a working nvidia-smi - is the real
gate's job, and the gate ledger in DECISIONS.md records what it found.
"""

from __future__ import annotations

import pytest

from app.providers import gcp_catalog
from app.providers.base import (ProviderCapacityError, ProviderError,
                                ProviderUnreachable)
from app.providers.gcp_provider import RealGCPProvider


# -- the shelf (pure) ---------------------------------------------------------


def test_every_shelf_entry_is_launchable_arithmetic():
    """Internal consistency: fixed-GPU families never attach accelerators
    (GCE rejects that), attach entries always do, and every entry carries
    a dated price and a quota metric."""
    for e in gcp_catalog.SHELF:
        if e.name.startswith(("g2-", "a2-", "a3-")):
            assert e.attach_count == 0, e.name
        if e.machine_type.startswith("n1-"):
            assert e.attach_count >= 1, e.name
        assert e.price_cents_per_hour > 0
        assert gcp_catalog.quota_metric(e)      # raises KeyError if unmapped
    assert gcp_catalog.PRICES_RECORDED in gcp_catalog.PRICE_BASIS


def test_zones_come_from_live_data_never_the_shelf():
    entry = gcp_catalog.BY_NAME["g2-standard-4"]
    live = {"nvidia-l4": ["us-central1-a", "us-east4-c"]}
    assert gcp_catalog.zones_for(entry, live) == ["us-central1-a", "us-east4-c"]
    # No live data for the accelerator = offered nowhere, never guessed.
    assert gcp_catalog.zones_for(entry, {}) == []


def test_gpu_description_matches_the_hardware_guide_families():
    """The ladder's curated notes key on gpu_description patterns; a GCP
    A100 must land on the same family notes as a Lambda A100."""
    from app.gpu_guide import _notes_for

    a100 = gcp_catalog.BY_NAME["a2-highgpu-1g"]
    assert _notes_for(gcp_catalog.gpu_description(a100)).family == "A100 40 GB"
    l4 = gcp_catalog.BY_NAME["g2-standard-4"]
    assert _notes_for(gcp_catalog.gpu_description(l4)).family == "L4"
    t4 = gcp_catalog.BY_NAME["n1-standard-4-t4"]
    assert _notes_for(gcp_catalog.gpu_description(t4)).family == "T4"


def test_zone_to_region():
    assert gcp_catalog.zone_to_region("us-central1-a") == "us-central1"
    assert gcp_catalog.zone_to_region("europe-west4-b") == "europe-west4"
    # Already a region: unchanged. Blind rsplit made this "us", which then
    # travelled as a quota row's scope - a place Google does not have.
    assert gcp_catalog.zone_to_region("us-central1") == "us-central1"


# -- the provider, with the SDK faked ----------------------------------------


def unconfigured():
    return RealGCPProvider("", "us-central1-a")


def configured(**kw):
    return RealGCPProvider("test-project", "us-central1-a", **kw)


@pytest.mark.asyncio
async def test_no_project_means_empty_never_an_error():
    """The registered-but-unconfigured provider must not take down the
    sweeps: empty catalog, empty instances, None instance."""
    p = unconfigured()
    assert await p.list_instance_types() == []
    assert await p.list_instances() == []
    assert await p.get_instance("x") is None


@pytest.mark.asyncio
async def test_catalog_joins_shelf_with_live_zones(monkeypatch):
    p = configured()

    async def fake_zones():
        return {"nvidia-l4": ["us-central1-a"],
                "nvidia-h100-80gb": ["us-east4-a", "us-east4-b"]}

    monkeypatch.setattr(p, "_accelerator_zones", fake_zones)
    specs = {s.name: s for s in await p.list_instance_types()}
    assert specs["g2-standard-4"].regions_available == ["us-central1-a"]
    assert specs["a3-highgpu-8g"].regions_available == ["us-east4-a",
                                                        "us-east4-b"]
    # A100 accelerators absent from live data: entries exist, zones empty.
    assert specs["a2-highgpu-1g"].regions_available == []
    assert specs["g2-standard-4"].price_cents_per_hour == 71


@pytest.mark.asyncio
async def test_a_catalog_that_cannot_be_read_raises_never_returns_empty(
        monkeypatch):
    """Phase 117 reversed Phase 87 here. An empty catalog from a
    configured project read, beside the other clouds, as "Google answered
    and offers nothing", so provider=all hid a GCP outage as an empty
    shelf. A configured project returns the whole shelf or raises."""
    p = configured()

    async def boom():
        raise RuntimeError("503 The service is currently unavailable.")

    monkeypatch.setattr(p, "_accelerator_zones", boom)
    with pytest.raises(ProviderUnreachable) as err:
        await p.list_instance_types()
    assert "503 The service is currently unavailable" in str(err.value)
    assert "unknown, not empty" in str(err.value)


@pytest.mark.asyncio
async def test_launch_refuses_a_second_volume_and_unknown_types():
    """Phase 112 replaced the blanket scratch-only refusal with the rule
    that actually holds: ONE data volume per instance. A Persistent Disk
    attaches to one machine at a time and Manifold mounts one persistent
    home, so a second name is refused here as well as at admission. Both
    refusals land before the SDK is ever touched."""
    p = configured(public_key_fn=lambda: "ssh-ed25519 AAAA test")
    with pytest.raises(ProviderError) as exc:
        await p.launch_instance("us-central1-a", "g2-standard-4",
                                [], ["vol-a", "vol-b"])
    assert "at most one data volume" in str(exc.value)
    with pytest.raises(ProviderError) as exc:
        await p.launch_instance("us-central1-a", "gpu_1x_a10", [], [])
    assert "not on the GCP shelf" in str(exc.value)


@pytest.mark.asyncio
async def test_launch_without_a_public_key_names_the_fix():
    p = configured(public_key_fn=lambda: "")
    with pytest.raises(ProviderError) as exc:
        await p.launch_instance("us-central1-a", "g2-standard-4", [], [])
    assert "public key" in str(exc.value)
    assert "private_key_path" in str(exc.value)


@pytest.mark.asyncio
async def test_capacity_and_quota_errors_map_to_their_own_classes(monkeypatch):
    """RESOURCE_POOL_EXHAUSTED is transient -> ProviderCapacityError (the
    retry loop backs off). QUOTA is not transient -> plain ProviderError
    whose message carries the console link and the metric name."""
    p = configured(public_key_fn=lambda: "ssh-ed25519 AAAA test")

    class FakeCompute:
        def __getattr__(self, name):
            raise RuntimeError("must not be touched in this test")

    async def run_raising(fn, *a, **k):
        raise RuntimeError(FakeCompute._msg)

    monkeypatch.setattr(p, "_compute", lambda: FakeCompute())
    monkeypatch.setattr(p, "_run", run_raising)

    FakeCompute._msg = "ZONE_RESOURCE_POOL_EXHAUSTED: no L4 for you today"
    with pytest.raises(ProviderCapacityError):
        await p.launch_instance("us-central1-a", "g2-standard-4", [], [])

    FakeCompute._msg = "Quota NVIDIA_L4_GPUS exceeded. Limit: 0.0"
    with pytest.raises(ProviderError) as exc:
        await p.launch_instance("us-central1-a", "g2-standard-4", [], [])
    msg = str(exc.value)
    assert "console.cloud.google.com" in msg
    assert "NVIDIA_L4_GPUS" in msg
    assert not isinstance(exc.value, ProviderCapacityError)


@pytest.mark.asyncio
async def test_terminate_of_a_missing_instance_is_idempotent(monkeypatch):
    p = configured()

    async def nothing(instance_id):
        return None

    monkeypatch.setattr(p, "_find", nothing)
    assert await p.terminate_instance("manifold-gone") is True


def test_the_instance_id_is_the_name_and_the_adapter_says_so():
    """Phase 117 review, round four. On GCP the id every caller holds is
    the instance NAME, and GCE takes a name again once its instance is
    deleted, so an ended launch row can carry the id of a later machine.
    The orchestrator's lookup for a lost create's machine reads
    instance_id_is_name to know that (tests/test_launch.py pins what it
    does with it). This pins the flag to the fact it describes, on the
    real adapter, and that no cloud which issues its own ids claims it."""
    from types import SimpleNamespace
    from app.providers import (LambdaProvider, MockGCPProvider,
                               MockShadeformProvider, RealShadeformProvider)
    info = configured()._to_info(SimpleNamespace(
        name="trainbox", status="RUNNING", network_interfaces=[], disks=[],
        machine_type="zones/us-central1-a/machineTypes/g2-standard-4"),
        "us-central1-a")
    assert info.id == info.name == "trainbox"
    assert RealGCPProvider.instance_id_is_name is True
    # Random ids, never handed out twice.
    for issues_its_own_ids in (LambdaProvider, MockGCPProvider,
                               MockShadeformProvider, RealShadeformProvider):
        assert issues_its_own_ids.instance_id_is_name is False


# -- the seams (mock mode / test app) ----------------------------------------


def test_gcp_launch_with_a_volume_is_refused_before_money(client):
    """Phase 112 opened this door for GCP volumes; it did not open it for a
    project nobody has set up. The refusal still lands before a launch row
    exists, and it names the command that fixes it rather than a stack
    trace or a disk error."""
    resp = client.post("/instances", json={
        "provider": "gcp", "instance_type": "g2-standard-4",
        "region": "us-central1-a", "filesystem": "manifold-data",
    })
    assert resp.status_code == 400
    assert "gcloud auth application-default login" in resp.json()["detail"]


def test_regions_are_provider_scoped(client):
    lam = client.get("/regions").json()["regions"]
    gcp = client.get("/regions?provider=gcp").json()["regions"]
    assert len(lam) > 0
    # Real-mode GCP is unconfigured in the test app: empty regions is the
    # truth (no shelf zones), never Lambda's list relabelled.
    assert gcp == []


def test_an_unconfigured_project_refuses_instead_of_answering_none(client):
    """REVERSED from what this test asserted before (it pinned 200 with
    `{"quotas": []}` as correct, which was the bug wearing a test's clothes).

    Phase 111 added a 503 for a provider with no gpu_quota method - but in
    real mode RealGCPProvider is registered unconditionally, always HAS that
    method, and the method returns [] without contacting Google when there
    is no project id. So every Lambda-only install got
    `200 {"quotas": [], "project": ""}`: an empty list standing in for a
    question nobody asked, which the launch form can only render as "Google
    says you hold zero GPUs". The provider already knew the honest sentence
    (unconfigured_reason); the route just never asked it."""
    resp = client.get("/gcp/quota")
    assert resp.status_code == 503
    assert "gcloud auth application-default login" in resp.json()["detail"]
    assert "quotas" not in resp.json()


def test_a_provider_that_cannot_read_quota_says_so_instead_of_zero(client):
    """Phase 111. `{"quotas": []}` is indistinguishable from "Google says
    you hold zero GPUs", and the launch form could only render it as the
    amber blocker - on a project with ample quota. A provider with no quota
    support must refuse to answer, not answer with a number."""
    class QuotalessProvider:
        pass

    client.app.state.orchestrator.providers.register("gcp",
                                                     QuotalessProvider())
    resp = client.get("/gcp/quota")
    assert resp.status_code == 503
    assert "cannot say" in resp.json()["detail"]


def test_catalog_carries_the_price_label_for_gcp_only(client):
    """The money rule: a dated list price must never appear without its
    label, and Lambda's live prices must never grow one."""
    lam = client.get("/instance-types").json()
    assert all("price_basis" not in t for t in lam.values())
    # Same for the two fields the launch form joins quota rows on: they are
    # GCP facts, and Lambda must never grow a hand-written one.
    assert all("quota_metric" not in t for t in lam.values())
    assert all("price_basis_region" not in t for t in lam.values())


# -- mock mode: the zero-credential demo ---------------------------------------


def mock_mode_client(tmp_path, monkeypatch):
    """A TestClient over a mock-mode app - where GCP is MockGCPProvider and
    the catalog is non-empty, which the unconfigured real provider is not."""
    from fastapi.testclient import TestClient
    from app.main import create_app
    from tests.conftest import make_settings

    monkeypatch.delenv("MANIFOLD_MOCK_FORCE", raising=False)
    return TestClient(create_app(make_settings(tmp_path), mock=True))


def test_gcp_catalog_carries_its_quota_metric_and_price_region(tmp_path,
                                                               monkeypatch):
    """Phase 111. The launch form joins quota rows to the selected GPU on
    these two fields. Structured, because the alternative is the client
    parsing "us-central1" out of a prose sentence or keeping a second copy
    of the accelerator -> metric table that drifts from gcp_catalog."""
    with mock_mode_client(tmp_path, monkeypatch) as c:
        # The mock catalog IS the shelf since Phase 114, so the off-shelf
        # case below is planted explicitly rather than relying on the mock
        # carrying a shape the real provider never offers.
        from app.providers.base import CloudInstanceTypeSpec
        gcp = c.app.state.orchestrator.providers.get_provider("gcp")
        gcp._types["g2-standard-12"] = CloudInstanceTypeSpec(
            name="g2-standard-12", description="1x NVIDIA L4 24GB VRAM",
            vcpus=12, ram_gb=48, gpus=1, gpu_type="L4", gpu_ram_gb=24,
            price_cents_per_hour=115, regions_available=["us-central1-a"])
        types = c.get("/instance-types?provider=gcp").json()
        assert types, "mock GCP must offer a catalog"
        shelf = types["n1-standard-8-t4"]
        assert shelf["quota_metric"] == "NVIDIA_T4_GPUS"
        assert shelf["price_basis_region"] == gcp_catalog.PRICE_BASIS_REGION
        assert shelf["price_usd_by_region"][gcp_catalog.PRICE_BASIS_REGION] == \
            shelf["price_usd_per_hour"]
        # A shape the shelf does not carry has NO metric rather than one
        # guessed from its GPU name: the form renders that as "cannot tell".
        assert "quota_metric" not in types["g2-standard-12"]


def test_mock_gcp_catalog_is_the_real_shelf():
    """Phase 114: the mock's fixture types drifted from gcp_catalog.SHELF -
    an off-shelf g2-standard-12, and a T4 at 35c/hr against the recorded
    73c - so every mock-mode estimate and guard test priced machines the
    real provider would price differently."""
    import asyncio
    from app.providers.gcp_provider import MockGCPProvider
    specs = asyncio.run(MockGCPProvider().list_instance_types())
    by_name = {s.name: s for s in specs}
    assert set(by_name) == set(gcp_catalog.BY_NAME)
    for name, entry in gcp_catalog.BY_NAME.items():
        spec = by_name[name]
        assert spec.price_cents_per_hour == entry.price_cents_per_hour, name
        assert spec.gpus == entry.accelerator_count, name
        assert spec.gpu_ram_gb == entry.gpu_ram_gb, name


def test_mock_quota_is_roomy_and_says_it_is_fixture(tmp_path, monkeypatch):
    """Phase 111. Mock mode had no gpu_quota at all, so the flagship
    zero-spend demo opened on "no regional GPU quota here yet" with a dead
    request link. Fixture rows now answer, and say they are fixture."""
    with mock_mode_client(tmp_path, monkeypatch) as c:
        body = c.get("/gcp/quota?region=us-central1-a").json()
        assert body["mock"] is True
        rows = {q["metric"]: q for q in body["quotas"]}
        glob = rows["GPUS_ALL_REGIONS"]
        assert glob["scope"] == "global"
        assert glob["limit"] - glob["usage"] >= 8
        t4 = rows["NVIDIA_T4_GPUS"]
        # Scope is the region asked for, spelled the way Google spells it.
        assert t4["scope"] == "us-central1"
        assert t4["limit"] - t4["usage"] >= 1


@pytest.mark.asyncio
async def test_expired_adc_reads_as_the_command_that_fixes_it():
    """Hit live at the 2026-08-15 gate: a 21-day-old ADC token expired and
    the raw RefreshError traceback leaked through. Auth expiry is a NORMAL
    state; it must surface as the one command that fixes it."""
    from app.providers.base import ProviderUnavailable

    p = configured()

    class RefreshError(Exception):
        pass

    async def bad_auth():
        import asyncio

        def raise_it():
            raise RefreshError(
                "Reauthentication is needed. Please run `gcloud auth "
                "application-default login` to reauthenticate.")
        return await p._run(raise_it)

    with pytest.raises(ProviderUnavailable) as exc:
        await bad_auth()
    assert "gcloud auth application-default login" in str(exc.value)
    assert "expired" in str(exc.value)


def test_instance_cards_carry_their_provider(client):
    """A mixed fleet is ambiguous exactly when it matters - the GCE gate
    had to infer the provider from the id shape. Every card says whose
    cloud it is, launch row first, 'lambda' only as the pre-field
    fallback."""
    from tests.test_reconcile import launch_connected

    _, instance_id = launch_connected(client)
    card = next(i for i in client.get("/instances").json()["instances"]
                if i["id"] == instance_id)
    assert card["provider"] == "lambda"


@pytest.mark.parametrize("says", [
    "404 The resource '{image}' was not found",
    "400 Invalid value for field 'resource.disks[0].initializeParams.sourceImage': "
    "'https://www.googleapis.com/compute/v1/{image}'. The referenced image resource "
    "cannot be found."])
async def test_a_launch_takes_the_next_image_when_google_took_one_away(monkeypatch, says):
    """Google does that with Ubuntu 22.04 in April 2027 (Phase 364). Every launch
    would have failed from that day on."""
    from tests.test_volumes import FakeCompute

    asked = []

    class Google(FakeCompute):
        def InstancesClient(self):
            client = super().InstancesClient()
            insert = client.insert

            def refusing(**kw):
                image = kw["instance_resource"].disks[0].initialize_params.source_image
                asked.append(image.rsplit("/", 1)[1])
                if asked[-1] in gone:
                    raise RuntimeError(says.format(image=image))
                return insert(**kw)
            client.insert = refusing
            return client

    p = RealGCPProvider("test-project", "us-central1-a",
                        public_key_fn=lambda: "ssh-ed25519 AAAA test")
    google = Google()
    monkeypatch.setattr(p, "_compute", lambda: google)

    async def launch(name):
        asked.clear()
        return await p.launch_instance("us-central1-a", "g2-standard-4", ["k"], [], name=name)

    gone = set()
    assert await launch("a") == "a" and asked == ["ubuntu-2204-lts"]
    gone = {"ubuntu-2204-lts"}
    assert await launch("b") == "b" and asked == ["ubuntu-2204-lts", "ubuntu-2404-lts-amd64"]
    assert [i["instance"].name for i in google.inserted] == ["a", "b"]
    gone = {"ubuntu-2204-lts", "ubuntu-2404-lts-amd64"}
    with pytest.raises(ProviderError, match="ubuntu-2404-lts-amd64"):
        await launch("c")
    # Any other refusal is not asked a second time.
    says = "ZONE_RESOURCE_POOL_EXHAUSTED: {image}"
    with pytest.raises(ProviderCapacityError):
        await launch("d")
    assert len(asked) == 1
