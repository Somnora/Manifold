#!/usr/bin/env python3
"""Does Lambda's API still take what we send, and send what we read?

Lambda publishes a description of its API. This runs our real client against
it: every request is compared with the description, and answered with what the
description says, once with every field and once with only those that Lambda
promises. No key, and nothing is sent to an account.

    cd backend && uv run python ../scripts/check-lambda-api.py [description.json]
"""

import asyncio
import json
import sys
import urllib.request
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
from described_api import Described  # noqa: E402

from app.lambda_api import (BASE_URL, FILESYSTEM_NAME, INSUFFICIENT_CAPACITY,  # noqa: E402
                            RealLambdaClient)

CALLS = {
    "the machine types": lambda c: c.list_instance_types(),
    "the filesystems": lambda c: c.list_filesystems(),
    "a new filesystem": lambda c: c.create_filesystem(name="a", region="us-east-1"),
    "deleting a filesystem": lambda c: c.delete_filesystem("abc"),
    "the SSH keys": lambda c: c.list_ssh_keys(),
    "a new SSH key": lambda c: c.add_ssh_key("manifold", "ssh-ed25519 AAAA"),
    "the machines": lambda c: c.list_instances(),
    "one machine": lambda c: c.get_instance("abc"),
    "a launch": lambda c: c.launch_instance(
        instance_type="gpu_1x_a10", region="us-east-1", ssh_key_names=["k"],
        filesystem_names=["a"], name="n", user_data="#cloud-config"),
    "ending a machine": lambda c: c.terminate_instance("abc"),
    "restarting a machine": lambda c: c.restart_instance("abc"),
}


async def main() -> int:
    if len(sys.argv) > 1:
        description = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    else:
        request = urllib.request.Request(BASE_URL + "/openapi.json",
                                         headers={"User-Agent": "check-lambda-api"})
        with urllib.request.urlopen(request, timeout=30) as answer:
            description = json.load(answer)
    lambda_ = Described(description)
    client = RealLambdaClient("no-key", transport=httpx.MockTransport(lambda_))
    failed = 0
    for what, call in CALLS.items():
        lambda_.wrong = []
        for lambda_.every_field in (True, False):
            try:
                await call(client)
            except Exception as exc:  # noqa: BLE001 - whatever it is, it is the finding
                lambda_.wrong.append(f"its answer cannot be read: {exc!r}")
        wrong = list(dict.fromkeys(lambda_.wrong))
        failed += bool(wrong)
        print(f"{'FAIL' if wrong else 'PASS'}  {what}", *wrong, sep="\n        ")
    for server in description["servers"]:
        if BASE_URL.startswith(server["url"]) and "deprecated" in server["description"]:
            failed += 1
            print(f"FAIL  Lambda calls the address {server['url']} deprecated")
    if INSUFFICIENT_CAPACITY not in json.dumps(description):
        failed += 1
        print(f"FAIL  {INSUFFICIENT_CAPACITY} is no error of Lambda's any more")
    if json.dumps(FILESYSTEM_NAME) not in json.dumps(description):
        failed += 1
        print("FAIL  Lambda has another rule for the names of filesystems")
    print("\nall checks passed" if not failed else f"\n{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
