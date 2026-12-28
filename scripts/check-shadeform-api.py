#!/usr/bin/env python3
"""Does Shadeform still take what we send, and send what we read?

Our client was written from Shadeform's API description; nobody has launched a
machine with it yet, so nothing else would notice a change. This runs the real
client against today's description (see described_api.py), reads the public list
of machines with it, and compares the few numbers and words that stand only in
sentences. No key, and nothing is sent to an account.

    cd backend && uv run python ../scripts/check-shadeform-api.py [folder]

The folder may hold openapi.json, types.json and concepts.md, to read those.
"""

import asyncio
import collections
import json
import re
import sys
import urllib.request
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from described_api import Described  # noqa: E402

from app.providers import shadeform_provider as ours  # noqa: E402

PAGES = {"openapi.json": ours.BASE_URL + "/openapi.json",
         "types.json": ours.BASE_URL + "/instances/types",
         "concepts.md": "https://docs.shadeform.ai/getting-started/concepts.md"}
ID = "0b1f6f0e-6a0b-4b57-9d0e-0a6f3f6f8a11"
KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI" + "A" * 43
# What a client has to find in an answer before it goes on.
KNOWN = {"id": ID, "cloud": "hyperstack", "shade_instance_type": "A4000",
         "region": "oslo-norway-1", "rental_type": "on_demand", "status": "active",
         "deployment_type": "vm", "gpu_manufacturer": "nvidia", "tags": [ours.MANIFOLD_TAG],
         "os_options": ["ubuntu22.04_cuda12.8_shade_os"], "ssh_user": ours.LOGIN_USER,
         "created_at": "2026-12-01T10:00:00Z"}


async def the_types(client):
    (found,) = await client.list_instance_types()
    assert found.regions_available, "no region has it"


async def the_machines(client):
    (found,) = await client.list_instances()
    assert found.status == "active" and found.ssh_user and found.ssh_port, found


async def one_machine(client):
    assert await client.get_instance(ID), "it is not found"


async def a_launch(client):
    made = await client.launch_instance(
        "hyperstack:oslo-norway-1", "hyperstack:A4000", ["k"], [],
        name="n", user_data="#!/bin/bash")
    assert made == ID, made


CALLS = {
    "the machine types": the_types,
    "a launch, with its SSH key": a_launch,
    "the machines": the_machines,
    "one machine": one_machine,
    "restarting a machine": lambda c: c.restart_instance(ID),
    "ending a machine": lambda c: c.terminate_instance(ID),
}


def read(name: str) -> str:
    if len(sys.argv) > 1:
        return (Path(sys.argv[1]) / name).read_text(encoding="utf-8")
    request = urllib.request.Request(PAGES[name], headers={"User-Agent": "check-shadeform-api"})
    with urllib.request.urlopen(request, timeout=30) as answer:
        return answer.read().decode("utf-8")


async def the_calls(description: dict):
    # Every row of the real list has its availability. Without it nothing is
    # offered, which is right.
    shadeform = Described(description, KNOWN, always=("availability",))
    for what, call in CALLS.items():
        shadeform.wrong = []
        for shadeform.every_field in (True, False):
            client = ours.RealShadeformProvider(
                "no-key", public_key_fn=lambda: KEY, transport=httpx.MockTransport(shadeform))
            try:
                await call(client)
            except Exception as exc:  # noqa: BLE001 - whatever it is, it is the finding
                shadeform.wrong.append(f"its answer cannot be used: {exc!r}")
        yield what, list(dict.fromkeys(shadeform.wrong))


def the_sentences(description: dict):
    """Limits and defaults that the description names in words only."""
    parts = description["components"]["schemas"]
    create = parts["CreateInstanceRequest"]["properties"]
    page = next(p for p in description["paths"]["/v1/instances"]["get"]["parameters"]
                if p["name"] == "limit")
    for what, text, words in (
            ("the longest startup script", parts["ScriptConfiguration"]["properties"]
             ["base64_script"], f"up to {ours.MAX_SCRIPT_CHARS} characters"),
            ("the longest name", create["name"], f"up to {ours._NAME_MAX} characters"),
            ("on demand unless we say otherwise", create["rental_type"], "on_demand (default)"),
            ("the price is in cents", parts["InstanceType"]["properties"]["hourly_price"],
             "in cents"),
            ("the longest page", page, f"and {ours.PAGE_SIZE};")):
        said = text.get("description", "")
        yield what, [] if words in said else [f"we count on {words!r}, it says {said!r}"]


def the_states(page: str) -> list[str]:
    theirs = set(re.findall(r"^\| `(\w+)` +\|", page, re.M))
    return [f"{name} is {where}" for names, where in (
        (theirs - set(ours.STATUS_MAP), "new"), (set(ours.STATUS_MAP) - theirs, "gone"))
        for name in sorted(names)]


def the_catalog(catalog: dict) -> tuple[str, list[str]]:
    """Machines we could offer and leave out because their row reads differently."""
    ours_by_choice = ("Manifold reaches", "it has no GPU", "its accelerator is not",
                      "it is not a virtual machine", "it offers no image")
    left_out = collections.Counter(filter(None, map(ours.skip_reason, catalog["instance_types"])))
    offered = ours.specs_from_catalog(catalog)
    wrong = [f"{count} left out: {why}" for why, count in left_out.items()
             if not why.startswith(ours_by_choice)]
    images = left_out["it offers no image with CUDA and Docker installed"]
    if images > len(offered) / 4:
        wrong.append(f"{images} left out for their images, {len(offered)} offered")
    if not any(spec.regions_available for spec in offered):
        wrong.append("nothing can be launched anywhere")
    return f"today's list of machines ({len(offered)} offered)", wrong


async def main() -> int:
    description = json.loads(read("openapi.json"))
    found = [each async for each in the_calls(description)]
    found += the_sentences(description)
    found.append(("the states of a machine", the_states(read("concepts.md"))))
    found.append(the_catalog(json.loads(read("types.json"))))
    for what, wrong in found:
        print(f"{'FAIL' if wrong else 'PASS'}  {what}", *wrong, sep="\n        ")
    failed = sum(bool(wrong) for _, wrong in found)
    print("\nall checks passed" if not failed else f"\n{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
