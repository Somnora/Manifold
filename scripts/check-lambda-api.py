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
from app.lambda_api import BASE_URL, INSUFFICIENT_CAPACITY, RealLambdaClient  # noqa: E402

CALLS = {
    "the machine types": lambda c: c.list_instance_types(),
    "the filesystems": lambda c: c.list_filesystems(),
    "a new filesystem": lambda c: c.create_filesystem(name="a", region="us-east-1"),
    "deleting a filesystem": lambda c: c.delete_filesystem("abc"),
    "the SSH keys": lambda c: c.list_ssh_keys(),
    "the machines": lambda c: c.list_instances(),
    "one machine": lambda c: c.get_instance("abc"),
    "a launch": lambda c: c.launch_instance(
        instance_type="gpu_1x_a10", region="us-east-1", ssh_key_names=["k"],
        filesystem_names=["a"], name="n", user_data="#cloud-config"),
    "ending a machine": lambda c: c.terminate_instance("abc"),
    "restarting a machine": lambda c: c.restart_instance("abc"),
}


class Described:
    """A Lambda that is nothing but its description."""

    def __init__(self, description: dict):
        self.all, self.every_field, self.wrong = description, True, []

    def schema(self, part: dict) -> dict:
        while "$ref" in part:
            found = self.all
            for name in part["$ref"].removeprefix("#/").split("/"):
                found = found[name]
            part = found
        return part

    def example(self, part: dict):
        part = self.schema(part)
        for some in ("anyOf", "oneOf", "allOf"):
            if some in part:
                return self.example(part[some][-1])     # null, where it may be
        if "const" in part:
            return part["const"]
        if "enum" in part:
            return part["enum"][0]
        kind = part.get("type")
        if kind == "object" or "properties" in part:
            fields, needed = part.get("properties", {}), part.get("required", [])
            made = {name: self.example(field) for name, field in fields.items()
                    if self.every_field or name in needed}
            if isinstance(part.get("additionalProperties"), dict):
                made["some-name"] = self.example(part["additionalProperties"])
            return made
        if kind == "array":
            return [self.example(part["items"])]
        return {"integer": 1, "number": 1.0, "boolean": True, "null": None}.get(kind, "text")

    def __call__(self, request: httpx.Request) -> httpx.Response:
        way, here = request.method.lower(), request.url.path.split("/")
        for path, ways in self.all["paths"].items():
            parts = path.split("/")
            if way in ways and len(parts) == len(here) and all(
                    a == b or a.startswith("{") for a, b in zip(parts, here)):
                break
        else:
            self.wrong.append(f"there is no {request.method} {request.url.path}")
            return httpx.Response(404, json={"error": {"code": "none", "message": ""}})
        call = ways[way]
        if call.get("deprecated"):
            self.wrong.append(f"{request.method} {path} is deprecated")
        sent = json.loads(request.content or b"{}")
        if sent:
            takes = self.schema(call["requestBody"]["content"]["application/json"]["schema"])
            fields = takes["properties"]
            self.wrong += [f"{path} does not take {name}" for name in sent
                           if name not in fields]
            self.wrong += [f"{path}: {name} is deprecated" for name in sent
                           if self.schema(fields.get(name, {})).get("deprecated")
                           or fields.get(name, {}).get("deprecated")]
            self.wrong += [f"{path} wants {name} too" for name in takes.get("required", [])
                           if name not in sent]
        answer = call["responses"]["200"]["content"]["application/json"]["schema"]
        return httpx.Response(200, json=self.example(answer))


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
    print("\nall checks passed" if not failed else f"\n{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
