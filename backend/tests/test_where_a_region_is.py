"""Phase 566: a region of Google has a name too, and the zone that somebody
gave when they connected Google is the one that the forms propose."""

from app.dispatcher import _places
from app.lambda_api import REGION_NAMES
from app.places import GOOGLE_REGIONS, PLACES, region_place, with_place
from app.providers import MockGCPProvider
from app.providers.gcp_catalog import zone_to_region


def google_regions(client):
    return client.get("/regions?provider=gcp").json()["regions"]


def test_a_zone_is_called_by_its_place():
    assert region_place("us-central1-a") == "Iowa, USA"
    assert region_place("us-central1") == "Iowa, USA"
    assert with_place("asia-east1-a") == "Taiwan (asia-east1-a)"
    # Lambda's keep their names: "us-east-1" is no zone of Google's us-east1.
    assert region_place("us-east-1") == REGION_NAMES["us-east-1"]


def test_an_unknown_region_keeps_its_code():
    for code in ("us-north-9", "mars-north1-a", "hyperstack:montreal-canada-2", ""):
        assert region_place(code) == code
        assert with_place(code) == code


def test_no_region_belongs_to_two_clouds():
    assert not set(REGION_NAMES) & set(GOOGLE_REGIONS)
    assert not set(REGION_NAMES) & {f"{r}-{z}" for r in GOOGLE_REGIONS for z in "abcdf"}


def test_every_zone_on_offer_has_a_name(client):
    client.app.state.orchestrator.providers.register("gcp", MockGCPProvider())
    regions = google_regions(client)
    assert regions
    for region in regions:
        assert region["name"] == GOOGLE_REGIONS[zone_to_region(region["code"])]


def test_the_zone_of_the_settings_is_marked_as_the_usual_one(client):
    google = MockGCPProvider()
    client.app.state.orchestrator.providers.register("gcp", google)
    zone = google_regions(client)[-1]["code"]
    google.default_zone = zone
    assert [r["code"] for r in google_regions(client) if r.get("usual")] == [zone]
    # One that offers no GPU is not proposed.
    google.default_zone = "mars-north1-a"
    assert not any("usual" in r for r in google_regions(client))


def test_lambda_has_no_usual_region(client):
    assert not any("usual" in r for r in client.get("/regions").json()["regions"])


def test_the_pages_get_every_name(client):
    assert client.get("/machine-types").json()["regions"] == PLACES


def test_a_message_names_the_place():
    assert _places(["us-central1-a", "europe-west4-a"]) == (
        "Iowa, USA (us-central1-a) and Netherlands (europe-west4-a)")
