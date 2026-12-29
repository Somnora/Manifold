"""Phase 458: a Google disk and Manifold's record of it.

Without a record a disk is neither formatted nor mounted. A launch that named
one was admitted all the same: its machine started, cost money, and was refused
the disk when it was up. And a disk that Google had made while its answer was
lost never got a record, so it cost money and could not be used.
"""

import pytest

from app.orchestrator import LaunchRejected
from app.providers import MockGCPProvider
from app.providers.base import ProviderError, ProviderUnreachable
from tests.test_volumes import gcp_orchestrator, launch_gcp

ZONE = "us-central1-a"
LOST = ProviderUnreachable("Google's answer did not arrive.")


class Google(MockGCPProvider):
    """Loses the answer to an order, before or after it made the disk."""

    def __init__(self):
        super().__init__()
        self.volumes.clear()
        self.ordered, self.fails, self.makes = [], None, True

    async def create_volume(self, *, name, zone, size_gb):
        self.ordered.append(name)
        if self.makes:
            disk = await super().create_volume(name=name, zone=zone, size_gb=size_gb)
        if self.fails:
            raise self.fails
        return disk


@pytest.fixture
def google():
    return Google()


@pytest.fixture
def orch(tmp_path, db, google):
    return gcp_orchestrator(tmp_path, db, google)


async def known(orch):
    return {v["name"]: v["known_to_manifold"] for v in (await orch.list_volumes())["volumes"]}


async def loses(orch, google, error=LOST, *, makes=True):
    google.fails, google.makes = error, makes
    with pytest.raises(LaunchRejected):
        await orch.create_volume("crops", ZONE, 200)
    google.fails, google.makes = None, True


async def test_no_machine_is_started_for_a_disk_without_a_record(orch, google, db):
    await google.create_volume(name="somebodys", zone=ZONE, size_gb=100)
    with pytest.raises(LaunchRejected, match="No machine was started") as said:
        await launch_gcp(orch, filesystem="somebodys")
    assert said.value.status_code == 409 and "no record of volume 'somebodys'" in said.value.detail
    assert not db.list_launches()


@pytest.mark.parametrize("error", [LOST, RuntimeError("Manifold was closed")])
async def test_a_disk_whose_making_was_not_seen_is_ours(orch, google, db, error):
    google.fails = error
    with pytest.raises((LaunchRejected, RuntimeError)):
        await orch.create_volume("crops", ZONE, 200)
    assert db.get_volume("crops") is None
    assert await known(orch) == {"crops": True}
    [row] = [r for r in db.list_audit(limit=5) if r["action"] == "volume_created"]
    assert "without seeing it made" in row["detail"]
    assert db.get_volume("crops")["formatted_at"] is None and not db.asked_volumes()


async def test_a_launch_finds_it_too(orch, google, db):
    await loses(orch, google)
    launch = await launch_gcp(orch, filesystem="crops")
    assert launch["filesystem"] == "crops"
    await orch.shutdown()


async def test_asking_again_gives_the_disk_that_is_there(orch, google):
    await loses(orch, google)
    again = await orch.create_volume("crops", ZONE, 200)
    assert again["known_to_manifold"] and google.ordered == ["crops"]


async def test_asking_again_makes_it_when_it_was_not_made(orch, google, db):
    await loses(orch, google, makes=False)
    assert await known(orch) == {}
    await orch.create_volume("crops", ZONE, 300)
    assert google.ordered == ["crops", "crops"] and db.get_volume("crops")["size_gb"] == 300


async def test_a_disk_of_that_name_that_was_there_before_is_not_ours(orch, google, db):
    await google.create_volume(name="crops", zone=ZONE, size_gb=200)
    google.ordered.clear()
    with pytest.raises(LaunchRejected, match="already exists") as said:
        await orch.create_volume("crops", ZONE, 200)
    assert said.value.status_code == 409 and not google.ordered
    assert await known(orch) == {"crops": False}


async def test_what_google_refused_is_not_expected(orch, google, db):
    await loses(orch, google, ProviderError("Quota 'SSD_TOTAL_GB' exceeded."), makes=False)
    assert not db.asked_volumes()
    await google.create_volume(name="crops", zone=ZONE, size_gb=200)
    assert await known(orch) == {"crops": False}


async def test_another_disk_of_the_name_is_not_taken_for_it(orch, google):
    await loses(orch, google, makes=False)
    await google.create_volume(name="crops", zone="us-central1-b", size_gb=200)
    assert await known(orch) == {"crops": False}
