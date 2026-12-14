"""Review round 19, coordinator: the app wires the idle reaper to the
harness, and HarnessRuntime.instance_in_use answers from live state."""
from __future__ import annotations

import asyncio

from tests.harness_support import build_harness_app


def test_the_app_wires_the_idle_reaper_to_the_harness(tmp_path):
    app = build_harness_app(tmp_path)
    harness = app.state.harness
    dispatcher = harness.dispatcher if hasattr(harness, "dispatcher") else None
    # The dispatcher the app built holds the harness's own method.
    found = [obj for obj in (getattr(app.state, "dispatcher", None), dispatcher)
             if obj is not None]
    assert any(getattr(d, "harness_in_use", None) == harness.instance_in_use for d in found)


async def test_instance_in_use_reads_only_live_runs_and_rollbacks(tmp_path):
    app = build_harness_app(tmp_path)
    harness = app.state.harness

    rows = {"hs_box": {"id": "hs_box", "workspace_kind": "remote_gpu",
                       "instance_id": "i-1", "status": "running"},
            "hs_local": {"id": "hs_local", "workspace_kind": "local",
                         "instance_id": None, "status": "running"}}
    harness.db.get_harness_session = rows.get
    assert harness.instance_in_use("i-1") is None              # nothing running

    blocker = asyncio.Event()
    task = asyncio.ensure_future(blocker.wait())
    harness._tasks["hs_box"] = task
    harness._tasks["hs_local"] = asyncio.ensure_future(blocker.wait())
    try:
        assert "hs_box" in harness.instance_in_use("i-1")
        assert harness.instance_in_use("i-2") is None
    finally:
        blocker.set()
        await asyncio.sleep(0)
        harness._tasks.clear()
    assert harness.instance_in_use("i-1") is None               # task done: not in use
