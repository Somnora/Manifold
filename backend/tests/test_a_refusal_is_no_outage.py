"""A cloud that says no to a launch was reached (Phase 550). Google's no about the
project itself (no right to make machines, no billing, no network) was taken for an
outage: it was asked again for minutes, the launch then said that Google could not
be reached, and a job that waited for the machine launched again without an end."""
import re

import pytest

from app import orchestrator as orch_module
from app.db import Database
from app.lambda_api import MockLambdaClient
from app.orchestrator import Orchestrator, nothing_came_of
from app.providers.base import (CLOUD_NAMES, ProviderAuthRefused, ProviderTurnedAway,
                                ProviderUnreachable)
from tests.conftest import make_settings, mock_connect_fn

NO_RIGHT = ("The Google account that Manifold uses has no right to do that in the "
            "project 'p' (compute.instances.create).")


@pytest.fixture
def orch(tmp_path, monkeypatch):
    monkeypatch.setattr(orch_module, "LAUNCH_TURN_SECONDS", 0)
    return Orchestrator(make_settings(tmp_path), MockLambdaClient(),
                        Database(tmp_path / "x.db"), connect_fn=mock_connect_fn)


async def ends(orch, *errors) -> tuple[dict, int]:
    """The launch at its end, and how often the cloud was asked for a machine."""
    left, asked = list(errors), []

    async def refuse(**kwargs):
        asked.append(kwargs)
        raise left.pop(0) if len(left) > 1 else left[0]

    orch.providers.get_provider("lambda").launch_instance = refuse
    launch = await orch.request_launch(instance_type="gpu_1x_a10", region="us-east-1",
                                       filesystem="manifold-data")
    return await orch.wait_for_launch(launch["id"]), len(asked)


async def test_a_no_about_the_project_ends_the_launch_at_once(orch):
    launch, asked = await ends(orch, ProviderAuthRefused(NO_RIGHT))
    assert (launch["status"], launch["error"], asked) == ("failed", NO_RIGHT, 1)
    assert launch["create_unconfirmed_at"] is None
    assert nothing_came_of(launch) is None          # nobody asks again by himself


async def test_a_cloud_that_was_asked_too_often_is_asked_again(orch):
    busy = ProviderTurnedAway("Google takes only so many requests a minute from one project")
    launch, asked = await ends(orch, *[busy] * 4, ProviderAuthRefused(NO_RIGHT))
    assert (launch["error"], asked, launch["attempts"]) == (NO_RIGHT, 5, 1)

    launch, asked = await ends(orch, busy)
    assert asked == orch_module.LAUNCH_TURNS + 1
    assert launch["error"] == (
        f"Google takes only so many requests a minute from one project. It was asked "
        f"{asked} times, and no machine was started. Try again later.")
    assert launch["create_unconfirmed_at"] is None


async def test_an_outage_is_said_with_the_name_that_the_pages_use(orch):
    launch, _ = await ends(orch, ProviderUnreachable("no connection could be made"))
    assert launch["error"] == ("could not reach Lambda AI to create the machine (no "
                               "connection could be made); nothing was sent.")
    assert nothing_came_of(launch) == "the cloud could not be reached"


def test_the_names_are_those_of_the_pages():
    from pathlib import Path
    page = (Path(__file__).parents[2] / "dashboard/lib/format.ts").read_text(encoding="utf-8")
    names = page.split("const CLOUD_NAMES")[1].split("};")[0]
    assert dict(re.findall(r'(\w+): "([^"]+)"', names)) == CLOUD_NAMES
