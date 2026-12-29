"""A launch that names a Google region without a zone (Phase 447).

"us-east1", or any other word, was taken, and the machine was made in the default
zone, us-central1-a. The launch said "us-east1" all the time, and its price was
that of the place it was not in."""

import pytest

from app.providers import gcp_catalog
from app.providers.base import CloudInstanceTypeSpec, ProviderError
from app.providers.gcp_provider import RealGCPProvider
from tests.conftest import wait_for_launch_status
from tests.test_provider_toggle import use_mock_gcp


@pytest.fixture
def google():
    return RealGCPProvider("p", "us-central1-b", public_key_fn=lambda: "ssh-ed25519 AAAA t")


def offered_in(*zones):
    return CloudInstanceTypeSpec(
        name="g2-standard-4", description="", vcpus=4, ram_gb=16, gpus=1, gpu_type="L4",
        gpu_ram_gb=24, disk_gb=200, price_cents_per_hour=71, regions_available=list(zones),
        reports_capacity=False)


@pytest.mark.parametrize("asked, zone", [
    ("us-central1", "us-central1-b"),           # the default zone lies in it
    ("us-east1", "us-east1-c"),                 # it does not: the first there
    ("us-central1-a", "us-central1-a"),
    ("us-west1-b", "us-west1-b")])              # Google says what is wrong with it
def test_the_zone_of_a_region(google, asked, zone):
    spec = offered_in("us-east1-d", "us-east1-c", "us-central1-a", "us-central1-b")
    assert google.place_for(asked, spec) == zone


@pytest.mark.parametrize("asked", ["europe-west4", "mars", ""])
def test_a_region_that_does_not_have_it(google, asked):
    with pytest.raises(ProviderError) as said:
        google.place_for(asked, offered_in("us-east1-d", "us-central1-a", "us-central1-b"))
    assert str(said.value) == (f"Google does not offer g2-standard-4 in '{asked}'. "
                               f"It does in: us-central1, us-east1.")


async def test_the_default_zone_is_never_a_guess(google):
    with pytest.raises(ProviderError, match="'us-east1' is not a Google zone"):
        await google.launch_instance("us-east1", "g2-standard-4", ["k"], [], name="m")


def test_the_launch_says_where_its_machine_is(client):
    gcp = use_mock_gcp(client)
    zones = gcp._types["g2-standard-4"].regions_available
    region = next(gcp_catalog.zone_to_region(z) for z in zones
                  if not z.startswith("us-central1"))
    ask = {"instance_type": "g2-standard-4", "region": region, "filesystem": "",
           "provider": "gcp"}
    launch = client.post("/instances", json=ask).json()["launch"]
    assert launch["region"] in zones and launch["region"].startswith(f"{region}-")
    launch = wait_for_launch_status(client, launch["id"])
    [machine] = gcp.instances.values()
    assert machine.region == launch["region"]
    refused = client.post("/instances", json={**ask, "region": "mars"})
    assert refused.status_code == 400 and "in 'mars'. It does in: " in refused.json()["detail"]
