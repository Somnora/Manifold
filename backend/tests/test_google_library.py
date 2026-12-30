"""Phase 429: the Google provider with Google's own library, against a stand-in
for Google that answers in its words.

The other tests put a recorder in the place of the library. So nothing here had
shown what the provider makes of an operation that fails, of one that takes too
long, or of a connection that breaks while a machine is being made.

The stand-in sits where the library hands a request to the network: nothing can
get out, whatever a test forgets."""

import json
import re

import google.auth
import pytest
import requests
from google.auth.credentials import AnonymousCredentials
from requests.adapters import HTTPAdapter
from urllib3.exceptions import MaxRetryError, NewConnectionError

from app.providers import gcp_provider
from app.providers.base import (
    ProviderCapacityError, ProviderCreateUnconfirmed, ProviderError, ProviderTurnedAway,
    ProviderUnreachable,
)

ZONE = "us-central1-a"
FULL = (f"The zone 'projects/p/zones/{ZONE}' does not have enough resources available "
        f"to fulfill the request.  Try a different zone, or try again later.")
NO_QUOTA = "Quota 'GPUS_ALL_REGIONS' exceeded.  Limit: 0.0 globally."


def running(name="manifold-x", status="RUNNING", labels=None):
    return {"name": name, "status": status, "labels": labels or {"manifold": "true"},
            "machineType": f"https://x/zones/{ZONE}/machineTypes/g2-standard-4",
            "networkInterfaces": [{"accessConfigs": [{"natIP": "203.0.113.7"}]}],
            "disks": [{"boot": True, "diskSizeGb": "200"},
                      {"deviceName": "crops", "diskSizeGb": "500"}]}


def disk(name="crops", users=()):
    return {"name": name, "sizeGb": "500", "status": "READY", "labels": {"manifold": "true"},
            "type": f"https://x/zones/{ZONE}/diskTypes/pd-balanced", "users": list(users)}


def order(status="DONE", **more):
    return {"name": "operation-1", "status": status, **more}


def refused(code, message, http, text):
    return order(httpErrorStatusCode=http, httpErrorMessage=text,
                 error={"errors": [{"code": code, "message": message}]})


def no(code, message):
    return code, {"error": {"code": code, "message": message}}


BROKE = requests.exceptions.ConnectionError("Connection reset by peer")
NO_NETWORK = requests.exceptions.ConnectionError(MaxRetryError(
    None, "/", NewConnectionError(None, "nodename nor servname provided")))


@pytest.fixture
def google_says(monkeypatch):
    """google_says("POST instances", answer, ...): the answers to such requests,
    one after the other; the last one goes on. What was asked is in `.asked`."""
    script: dict[str, list] = {}

    # The project itself, asked before each launch (Phase 546).
    script["GET "] = [{"name": "p"}]

    def send(self, request, **kw):
        path = re.split(r"/projects/[^/]+", re.sub(r"\?.*", "", request.url), maxsplit=1)[1]
        what = f"{request.method} " + re.sub(rf"^/(zones/{ZONE}|aggregated|regions)?/?", "", path)
        what = re.sub(r"operations/.*", "operations", what)
        if what != "GET ":
            says.asked.append((what, request))
        assert what in script, f"nobody expected {what}"
        answer = script[what].pop(0) if len(script[what]) > 1 else script[what][0]
        if isinstance(answer, Exception):
            raise answer
        code, body = answer if isinstance(answer, tuple) else (200, answer)
        reply = requests.Response()
        reply.status_code, reply.request, reply.url = code, request, request.url
        reply.headers["content-type"] = "application/json"
        reply._content = body if isinstance(body, bytes) else json.dumps(body).encode()
        return reply

    def says(what, *answers):
        script[what] = list(answers)

    says.asked = []
    monkeypatch.setattr(HTTPAdapter, "send", send)
    monkeypatch.setattr(google.auth, "default", lambda **kw: (AnonymousCredentials(), "p"))
    return says


@pytest.fixture
def cloud(google_says, monkeypatch):
    monkeypatch.setattr(gcp_provider, "ORDER_SECONDS", 1.5)
    return gcp_provider.RealGCPProvider("p", ZONE, public_key_fn=lambda: "ssh-ed25519 AAAA t")


def listed(kind, *things):
    return {"items": {f"zones/{ZONE}": {kind: list(things)},
                      "zones/us-east1-b": {"warning": {"code": "NO_RESULTS_ON_PAGE"}}}}


def launch(cloud):
    return cloud.launch_instance(ZONE, "g2-standard-4", ["k"], ["crops"], name="manifold-x",
                                  user_data="#cloud-config")


# -- a launch --------------------------------------------------------------------------

async def test_a_launch(cloud, google_says):
    google_says("POST instances", order("RUNNING"))
    google_says("GET operations", order("RUNNING"), order())
    assert await launch(cloud) == "manifold-x"
    sent = json.loads(google_says.asked[0][1].body)
    assert [d.get("autoDelete") for d in sent["disks"]] == [True, False]
    assert sent["metadata"]["items"] == [
        {"key": "ssh-keys", "value": "ubuntu:ssh-ed25519 AAAA t"},
        {"key": "user-data", "value": "#cloud-config"}]


@pytest.mark.parametrize("value, ours", [
    ("TRUE", False), ("yes", False), ("FALSE", True), ("", True), (None, True)])
async def test_a_project_whose_machines_would_not_let_us_in(cloud, google_says, value, ours):
    """OS Login: they ignore the SSH key of a launch. It was paid for forty minutes,
    and then "never answered"."""
    items = [{"key": "enable-oslogin", "value": value}] if value is not None else []
    google_says("GET ", {"name": "p", "commonInstanceMetadata": {"items": [
        {"key": "ssh-keys", "value": "a:b"}, *items]}})
    google_says("POST instances", order("RUNNING"))
    google_says("GET operations", order())
    if ours:
        assert await cloud.no_way_in() is None
        assert await launch(cloud) == "manifold-x"
        return
    with pytest.raises(ProviderError, match="project 'p' has OS Login switched on"):
        await launch(cloud)
    assert google_says.asked == []


def rule(ports=("22",), **more):
    return {"direction": "INGRESS", "sourceRanges": ["0.0.0.0/0"],
            "allowed": [{"IPProtocol": "tcp", **({"ports": list(ports)} if ports else {})}],
            **more}


INSIDE = rule(["0-65535"], sourceRanges=["10.128.0.0/9"])     # default-allow-internal
FIREWALL = "GET global/networks/default/getEffectiveFirewalls"


def policy(action, *ports):
    return {"rules": [{"direction": "INGRESS", "action": action, "match": {
        "srcIpRanges": ["0.0.0.0/0"], "layer4Configs": [
            {"ipProtocol": "tcp", "ports": list(ports)}]}}]}


@pytest.mark.parametrize("said, opens", [
    ({"firewalls": [INSIDE, rule()]}, True),
    ({"firewalls": [rule(["20-25"], sourceRanges=["203.0.113.7/32", "10.0.0.0/8"])]}, False),
    ({"firewalls": [rule(["20-25"], sourceRanges=["8.8.8.8/32"])]}, True),
    ({"firewalls": [rule(())]}, True),
    ({"firewalls": [rule(allowed=[{"IPProtocol": "all"}])]}, True),
    ({"firewalls": [INSIDE]}, False),
    ({"firewalls": [rule(["80", "443"]), rule(targetTags=["web"]), rule(disabled=True),
                    rule(direction="EGRESS"), rule(sourceRanges=["35.235.240.0/20"])]}, False),
    ({}, False),
    ({"firewallPolicys": [policy("allow", "22")]}, True),
    ({"firewallPolicys": [policy("deny", "22"), policy("goto_next", "22"),
                          policy("allow", "443")]}, False)])
async def test_a_closed_firewall_is_named_when_the_project_is_chosen(
        cloud, google_says, said, opens):
    google_says(FIREWALL, said)
    problem = await cloud.what_is_in_the_way()
    assert (problem is None) == opens
    if problem:
        assert "TCP port 22 from your address" in problem and "firewalls/add?project=p" in problem


async def test_a_project_without_a_network(cloud, google_says):
    where = "https://www.googleapis.com/compute/v1/projects/p/global/networks/default"
    google_says(FIREWALL, no(404, "The resource 'projects/p/global/networks/default' "
                                  "was not found"))
    assert "has no network called default" in await cloud.what_is_in_the_way()
    # A closed firewall stops no launch, and a project without a network says why.
    google_says("POST instances", no(400, f"Invalid value for field 'resource."
                                          f"networkInterfaces[0].network': '{where}'. The "
                                          f"referenced network resource cannot be found."))
    with pytest.raises(ProviderError, match="networks/add[?]project=p$"):
        await launch(cloud)


@pytest.mark.parametrize("answer", [
    no(403, "Required 'compute.networks.getEffectiveFirewalls' permission for 'x'"),
    no(503, "Backend Error"), {"firewalls": [rule(sourceRanges=["somewhere"])]}])
async def test_a_firewall_that_cannot_be_read_is_not_called_closed(cloud, google_says, answer):
    google_says(FIREWALL, answer)
    assert await cloud.what_is_in_the_way() is None


@pytest.mark.parametrize("answer", [no(503, "Backend Error"), BROKE, (200, b"<html>")])
async def test_a_project_that_cannot_be_read_is_no_reason_against_a_launch(
        cloud, google_says, answer):
    google_says("GET ", answer)
    google_says("POST instances", order("RUNNING"))
    google_says("GET operations", order())
    assert await launch(cloud) == "manifold-x"


@pytest.mark.parametrize("answer", [
    refused("ZONE_RESOURCE_POOL_EXHAUSTED", FULL, 503, "SERVICE UNAVAILABLE"),
    refused("ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS", "no L4", 503, "SERVICE UNAVAILABLE")])
async def test_a_full_zone_is_no_capacity(cloud, google_says, answer):
    google_says("POST instances", order("RUNNING"))
    google_says("GET operations", answer)
    with pytest.raises(ProviderCapacityError, match="^Google has no L4 machine free in "
                                                    f"{ZONE} right now[.]$"):
        await launch(cloud)
    google_says("POST instances", no(503, FULL))
    with pytest.raises(ProviderCapacityError):
        await launch(cloud)


async def test_the_quota_that_is_used_up_is_named(cloud, google_says):
    """A new project has 0 of GPUS_ALL_REGIONS. The advice named the L4's own."""
    google_says("POST instances", no(403, NO_QUOTA))
    with pytest.raises(ProviderError, match=r"metric GPUS_ALL_REGIONS\)") as refusal:
        await launch(cloud)
    assert str(refusal.value).startswith(
        "The project 'p' has no quota for another L4 machine: \"GPUs (all "
        "regions)\" is 0. New projects")
    google_says("POST instances", no(403, "Quota 'NVIDIA_L4_GPUS' exceeded. Limit: 1.0 in "
                                          "region us-central1."))
    with pytest.raises(ProviderError, match='"NVIDIA L4 GPUs" in us-central1 is 1[.] New'):
        await launch(cloud)
    google_says("POST instances", order("RUNNING"))
    google_says("GET operations", refused("QUOTA_EXCEEDED", NO_QUOTA, 403, "FORBIDDEN"))
    with pytest.raises(ProviderError, match=r"metric GPUS_ALL_REGIONS\)"):
        await launch(cloud)


async def test_another_quota_is_not_called_one_for_gpus(cloud, google_says):
    """Phase 550. "New projects start with 0" is true of GPUs only."""
    google_says("POST instances", no(403, "Quota 'SSD_TOTAL_GB' exceeded.  Limit: 250.0 in "
                                          "region us-central1."))
    with pytest.raises(ProviderError) as told:
        await launch(cloud)
    assert '"SSD TOTAL GB" in us-central1 is 250. Ask Google' in str(told.value)
    google_says("POST disks", no(403, "Quota 'SSD_TOTAL_GB' exceeded.  Limit: 250.0 in "
                                      "region us-central1."))
    with pytest.raises(ProviderError, match='quota for another disk of 500 GB: "SSD TOTAL GB" in '
                                            'us-central1 is 250[.] Ask'):
        await cloud.create_volume(name="crops", zone=ZONE, size_gb=500)
    google_says("POST instances", no(403, "Quota 'CPUS_ALL_REGIONS' exceeded.  Limit: 12.0 "
                                          "globally."))
    with pytest.raises(ProviderError, match=r'"CPUs \(all regions\)" is 12[.] Ask Google'):
        await launch(cloud)


@pytest.mark.parametrize("text", [
    "Rate Limit Exceeded",
    "Quota exceeded for quota metric 'Queries' and limit 'Queries per minute' of service "
    "'compute.googleapis.com' for consumer 'project_number:1'.",
    "Rate Limit Exceeded reason: CONCURRENT_OPERATIONS_QUOTA_EXCEEDED"])
async def test_too_many_requests_are_no_missing_quota_for_gpus(cloud, google_says, text):
    google_says("POST instances", no(403, text))
    with pytest.raises(ProviderTurnedAway, match="^Google takes only so many requests a minute"):
        await launch(cloud)


async def test_a_rule_of_the_organization_is_said_in_words(cloud, google_says):
    """Google's own words of two such rules (412 at the order)."""
    google_says("POST instances", no(412,
        "Constraint constraints/compute.vmExternalIpAccess violated for project 4711. Add "
        "instance projects/p/zones/us-central1-a/instances/manifold-x to the constraint to "
        "use external IP with it."))
    with pytest.raises(ProviderError) as told:
        await launch(cloud)
    assert str(told.value) == (
        "The organization that the project 'p' belongs to forbids this: machines there may "
        "not have a public address, and Manifold gives each one such an address (its rule "
        "compute.vmExternalIpAccess). Whoever looks after the organization can make an "
        "exception for the project: https://console.cloud.google.com/iam-admin/orgpolicies"
        "?project=p")
    google_says("POST disks", no(412, f"{ZONE} violates constraint constraints/"
                                      "gcp.resourceLocations on the resource projects/p."))
    with pytest.raises(ProviderError, match="another region may be allowed [(]its rule gcp"):
        await cloud.create_volume(name="crops", zone=ZONE, size_gb=100)
    google_says("POST instances", no(412, "Constraint constraints/compute.other violated for "
                                          "projects/p."))
    with pytest.raises(ProviderError, match=r"forbids this \(its rule compute.other\)[.] Who"):
        await launch(cloud)


@pytest.mark.parametrize("answer", [
    requests.exceptions.ReadTimeout("read timed out"), BROKE, no(503, "Backend Error"),
    no(500, "Internal error"), (200, b"<html>")])
async def test_a_launch_whose_answer_is_lost_may_have_a_machine(cloud, google_says, answer):
    google_says("POST instances", answer)
    with pytest.raises(ProviderCreateUnconfirmed) as told:
        await launch(cloud)
    assert told.value.instance_name == "manifold-x"
    assert [what for what, _ in google_says.asked] == ["POST instances"]


@pytest.mark.parametrize("wait", [order("RUNNING"), BROKE, no(401, "Reauthentication is needed"),
                                  no(403, "Rate Limit Exceeded")])
async def test_a_launch_that_google_took_goes_on(cloud, google_says, wait):
    """It took longer than we wait, or the connection broke meanwhile. That was
    "GCE launch failed", and the machine ran and cost money."""
    google_says("POST instances", order("RUNNING"))
    google_says("GET operations", wait)
    google_says("GET instances", listed("instances", running(status="STAGING")))
    assert await launch(cloud) == "manifold-x"
    google_says("GET instances", listed("instances"))
    with pytest.raises(ProviderCreateUnconfirmed, match="Google took the launch"):
        await launch(cloud)
    google_says("GET instances", BROKE)
    with pytest.raises(ProviderCreateUnconfirmed):
        await launch(cloud)


async def test_without_a_network_nothing_was_started(cloud, google_says):
    """Said so, a launch is asked for again when the network is back."""
    google_says("POST instances", NO_NETWORK)
    with pytest.raises(ProviderUnreachable):
        await launch(cloud)


async def test_a_wrong_request_is_a_failed_launch(cloud, google_says):
    google_says("POST instances", no(400, "Invalid value for field 'resource.name'"))
    with pytest.raises(ProviderError, match="GCE launch failed: 400") as told:
        await launch(cloud)
    assert type(told.value) is ProviderError


# -- the end of a machine ----------------------------------------------------------------

async def test_a_machine_is_deleted(cloud, google_says):
    google_says("GET instances", listed("instances", running()))
    google_says("DELETE instances/manifold-x", order("RUNNING"))
    google_says("GET operations", order())
    assert await cloud.terminate_instance("manifold-x") is True


@pytest.mark.parametrize("then", [(), (running(status="STOPPING"),)])
async def test_a_deletion_that_takes_long_is_a_deletion(cloud, google_says, then):
    google_says("GET instances", listed("instances", running()), listed("instances", *then))
    google_says("DELETE instances/manifold-x", order("RUNNING"))
    google_says("GET operations", order("RUNNING"))
    assert await cloud.terminate_instance("manifold-x") is True


async def test_a_machine_that_still_runs_is_not_called_deleted(cloud, google_says):
    google_says("GET instances", listed("instances", running()))
    google_says("DELETE instances/manifold-x", order("RUNNING"))
    google_says("GET operations", BROKE)
    with pytest.raises(ProviderUnreachable, match="still lists it as RUNNING"):
        await cloud.terminate_instance("manifold-x")
    google_says("GET operations", refused("RESOURCE_NOT_READY", "busy", 400, "BAD REQUEST"))
    with pytest.raises(ProviderError, match="Google refused to delete manifold-x: .*busy"):
        await cloud.terminate_instance("manifold-x")
    google_says("DELETE instances/manifold-x", no(403, "Required permission"))
    with pytest.raises(ProviderError, match="Required permission"):
        await cloud.terminate_instance("manifold-x")
    google_says("DELETE instances/manifold-x", BROKE)
    with pytest.raises(ProviderUnreachable, match="no usable answer"):
        await cloud.terminate_instance("manifold-x")


async def test_a_restart(cloud, google_says):
    google_says("GET instances", listed("instances", running()))
    google_says("POST instances/manifold-x/reset", order("RUNNING"))
    google_says("GET operations", order("RUNNING"))
    await cloud.restart_instance("manifold-x")
    assert google_says.asked[1][0] == "POST instances/manifold-x/reset"


# -- what there is -----------------------------------------------------------------------

async def test_the_machines(cloud, google_says):
    google_says("GET instances", listed("instances", running(), running("b", "TERMINATED")))
    ours, off = await cloud.list_instances()
    assert (ours.id, ours.region, ours.status, ours.ip_address, ours.turned_off) == (
        "manifold-x", ZONE, "active", "203.0.113.7", False)
    assert ours.file_system_names == ["crops"] and off.turned_off is True
    assert "labels.manifold" in google_says.asked[0][1].url
    # Not one of ours, though it has the name.
    google_says("GET instances", listed("instances", running(labels={"team": "b"})))
    assert await cloud.get_instance("manifold-x") is None


@pytest.mark.parametrize("answer", [BROKE, NO_NETWORK, no(
    403, "Compute Engine API has not been used in project p before or it is disabled.")])
async def test_a_list_that_cannot_be_read_is_not_an_empty_one(cloud, google_says, answer):
    for what in ("GET instances", "GET disks", "GET acceleratorTypes", "GET "):
        google_says(what, answer)
    said = "not switched on" if isinstance(answer, tuple) else "Google|Cloud"
    for ask in (cloud.list_instances, cloud.list_volumes, cloud.list_instance_types,
                lambda: cloud.gpu_quota("us-central1"), lambda: cloud.find_volume("crops")):
        with pytest.raises(ProviderUnreachable, match=said):
            await ask()


async def test_the_types_with_their_zones(cloud, google_says):
    google_says("GET acceleratorTypes", listed(
        "acceleratorTypes", {"name": "nvidia-l4"},
        {"name": "nvidia-tesla-t4", "deprecated": {"state": "DEPRECATED"}}))
    types = {t.name: t for t in await cloud.list_instance_types()}
    assert ZONE in types["g2-standard-4"].regions_available
    assert not any(t.gpu_type == "T4" and t.regions_available for t in types.values())


async def test_the_disks(cloud, google_says):
    google_says("GET disks", listed("disks", disk(users=[f"https://x/zones/{ZONE}/instances/a"])))
    [crops] = await cloud.list_volumes()
    assert crops == {"name": "crops", "zone": ZONE, "size_gb": 500, "users": ["a"],
                     "status": "READY", "disk_type": "pd-balanced"}
    assert await cloud.find_volume("crops") == crops


@pytest.mark.parametrize("end", [order(), order("RUNNING"), BROKE])
async def test_a_disk_is_made(cloud, google_says, end):
    google_says("POST disks", order("RUNNING"))
    google_says("GET operations", end)
    google_says("GET disks", listed("disks", disk()))
    made = await cloud.create_volume(name="crops", zone=ZONE, size_gb=500)
    assert made["name"] == "crops"
    assert json.loads(google_says.asked[0][1].body)["sizeGb"] == "500"


async def test_a_disk_that_is_not_made(cloud, google_says):
    google_says("POST disks", no(409, "The resource 'crops' already exists"))
    with pytest.raises(ProviderError, match="already exists in this project"):
        await cloud.create_volume(name="crops", zone=ZONE, size_gb=500)
    google_says("POST disks", BROKE)
    with pytest.raises(ProviderUnreachable, match="is not known"):
        await cloud.create_volume(name="crops", zone=ZONE, size_gb=500)


async def test_a_disk_is_deleted(cloud, google_says):
    google_says("DELETE disks/crops", order("RUNNING"))
    google_says("GET operations", order())
    assert await cloud.delete_volume("crops", zone=ZONE) is True
    google_says("GET operations", order("RUNNING"))
    google_says("GET disks", listed("disks"))
    assert await cloud.delete_volume("crops", zone=ZONE) is True
    google_says("GET disks", listed("disks", disk()))
    with pytest.raises(ProviderUnreachable, match="still lists it"):
        await cloud.delete_volume("crops", zone=ZONE)


async def test_the_quota(cloud, google_says):
    rows = [{"metric": "CPUS", "limit": 24, "usage": 0},
            {"metric": "NVIDIA_L4_GPUS", "limit": 1, "usage": 0}]
    google_says("GET ", {"quotas": [{"metric": "GPUS_ALL_REGIONS", "limit": 0, "usage": 0}]})
    google_says("GET us-central1", {"quotas": rows})
    assert await cloud.gpu_quota("us-central1") == [
        {"metric": "GPUS_ALL_REGIONS", "limit": 0.0, "usage": 0.0, "scope": "global"},
        {"metric": "NVIDIA_L4_GPUS", "limit": 1.0, "usage": 0.0, "scope": "us-central1"}]
