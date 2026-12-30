"""Phase 544: Google takes small letters, digits and dashes for a machine's name. A
deployed model's machine was called "serve-Qwen3-8B", so Google refused every one
of them, and the made-up Google of the tests took any name."""
import re

import pytest

from app.providers import gcp_provider
from app.providers.base import ProviderError
from tests.conftest import wait_for_launch_status

# google.cloud.compute_v1.Instance.name, as Google describes it.
RULE = re.compile(r"(?=.{1,63}$)[a-z]([-a-z0-9]*[a-z0-9])?")


@pytest.mark.parametrize("name, begins", [
    ("serve-Qwen3-8B", "serve-qwen3-8b-"),
    ("serve-Llama-3.1-8B-Instruct", "serve-llama-3-1-8b-instruct-"),
    ("My box (2)", "my-box-2-"),
    ("crops", "crops-"),
    ("4 bit", "bit-"),
    ("実験", "manifold-"),
    ("", "manifold-"),
    ("x" * 64, "x" * 54 + "-"),
    ("a" * 53 + "-" + "b", "a" * 53 + "-"),
])
def test_any_name_fits_and_none_is_sent_twice(name, begins):
    one, other = (gcp_provider.instance_name(name) for _ in range(2))
    assert one != other and one.startswith(begins)
    assert RULE.fullmatch(one) and re.fullmatch(r"[0-9a-f]{8}", one[len(begins):]), one


@pytest.mark.parametrize("name", ["manifold-1cb8a27c55aa", "manifold-c-1cb8a27c55aa-n0"])
def test_manifolds_own_names_stay_as_they_are(name):
    """A launch without an answer is found by them. One that somebody typed with
    "manifold-" in front can come twice; tests/test_launch.py has what follows."""
    assert gcp_provider.instance_name(name) == name


async def test_the_made_up_google_is_as_strict():
    google = gcp_provider.MockGCPProvider()
    [kind] = [t for t in await google.list_instance_types()][:1]
    with pytest.raises(ProviderError, match="resource.name"):
        await google.launch_instance(kind.regions_available[0], kind.name, ["k"], [], name="My-Box")


def test_a_model_is_deployed_at_google(client):
    client.app.state.orchestrator.providers.register("gcp", gcp_provider.MockGCPProvider())
    made = client.post("/models/deploy", json={
        "model_id": "Qwen/Qwen3-8B", "provider": "gcp", "auto_launch": True,
        "instance_type": "g2-standard-4", "region": "us-central1-a",
        "purpose": "a test"})
    assert made.status_code in (200, 201, 202), made.text
    launch = made.json()["launch"]
    ended = wait_for_launch_status(client, launch["id"], ("active", "failed"))
    assert ended["status"] == "active", ended["error"]
    [card] = client.get("/instances").json()["instances"]
    assert card["name"] == "serve-Qwen3-8B" and card["cloud_name"].startswith("serve-qwen3-8b-")
