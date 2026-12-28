"""Shadeform: one REST API in front of many GPU clouds (Phase 117).

Shadeform is an aggregator. One API key launches plain SSH-able VMs on
whichever cloud in its catalog has the GPU, billed per second from a
prepaid Shadeform wallet. Manifold treats it as ONE provider named
'shadeform'; the underlying cloud rides inside the type and region names.

Everything Manifold knows about Shadeform's API lives in this file. The
contract was read from Shadeform's OpenAPI document and docs on 2026-12-10
(scripts/check-shadeform-api.py compares it with today's every Monday)
and has NOT yet been exercised against a real account: every create,
delete and error behaviour below is documented-not-observed, and
DECISIONS.md (Phase 117) lists what the first live launch must confirm.

ENDPOINTS USED (base https://api.shadeform.ai/v1, header X-API-KEY)

  GET  /instances/types             the catalog; filters cloud,
                                    shade_instance_type
  GET  /instances                   list (limit, offset); includes rows
                                    that are still being deleted
  GET  /instances/{id}/info         one instance; 404 = not on this account
  POST /instances/create            asynchronous; answers {id, status}
  POST /instances/{id}/delete       POST, not DELETE; 200 with an EMPTY body
  POST /instances/{id}/restart      200 = issued; the status stays 'active'
  GET  /sshkeys                     the account's keys
  POST /sshkeys/add                 {name, public_key} -> {id}

NAMES

  A Shadeform machine type is the pair (cloud, shade_instance_type): the
  same shade_instance_type string repeats across clouds. Manifold's type
  name is "cloud:shade_instance_type" ("hyperstack:A100_80G"). The colon
  occurs in neither half (cloud names are lowercase letters, shade types
  are letters, digits and underscores). A region is "cloud:region"
  ("hyperstack:montreal-canada-2"): a Shadeform region name only means
  something inside its cloud, and a launch row that says so needs no
  second column to be read. The three parts go back to Shadeform as three
  separate fields, exactly as the catalog spelled them.

  An INSTANCE name is the launch's name made to fit Shadeform's rule plus
  8 random hex characters, different for every create (instance_name).
  The launch pipeline asks for it BEFORE the create (create_name): the
  boot script's tailscale hostname and the name recorded for an
  unconfirmed create must be the name the instance will carry.

QUIRKS THIS ADAPTER ABSORBS

  - hourly_price is integer CENTS. cost_estimate and spot prices are dollar
    STRINGS and are never read.
  - availability lists every region, available or not, once per rental
    type. Only on_demand entries with available=true count. The live
    catalog repeats a region now and then; duplicates that disagree are
    read as "not available".
  - Error bodies come in three shapes (problem+json, {error, error_code},
    plain text) plus one empty 409, and NO error codes are published. So
    failures are classified by HTTP status alone and the body is only ever
    quoted, never matched.
  - Instance and SSH-key bodies carry secrets (the startup script, env
    values, the private key of Shadeform's own managed key). They are
    never logged and never kept: each is reduced to the fields below and
    dropped.
  - Instances log in as their own user (ssh_user, documented as
    "shadeform") and sometimes on a forwarded port (ssh_port). Both are
    passed through as reported, or left None.
  - There is no provider firewall. Manifold's rule that only sshd listens
    off loopback is enforced by Manifold's own binds and by nothing else.

WHAT IS DELIBERATELY NOT SENT

  queue_window   it lets Shadeform start a billable machine later, outside
                 Manifold's budget and concurrency guards
  rental_type    omitted, which Shadeform documents as on_demand; spot is
                 never requested
  volume_ids     Shadeform launches are scratch-only (filesystem_supported
                 is False; see DECISIONS.md)
  auto_delete    Shadeform deleting a box on its own would skip Manifold's
                 save-before-destroy rule
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from app.providers.base import (
    CloudInstanceInfo,
    CloudInstanceTypeSpec,
    CloudProvider,
    ProviderAuthRefused,
    ProviderCapacityError,
    ProviderCreateUnconfirmed,
    ProviderError,
    ProviderUnavailable,
    ProviderUnreachable,
)

logger = logging.getLogger("manifold.providers.shadeform")

PROVIDER_NAME = "shadeform"
BASE_URL = "https://api.shadeform.ai/v1"
API_KEY_URL = "https://platform.shadeform.ai/settings/api"
BILLING_URL = "https://platform.shadeform.ai/settings/billing"
INSTANCES_URL = "https://platform.shadeform.ai/instances"
SSH_KEYS_URL = "https://platform.shadeform.ai/settings/ssh-keys"

# Between the cloud and the rest, in type names and region names alike.
SEPARATOR = ":"

# Documented login user of every Shadeform image. The boot script is built
# for this account BEFORE the instance exists (the instance's own ssh_user
# is only known afterwards), so it is a constant here and a reported value
# on each CloudInstanceInfo.
LOGIN_USER = "shadeform"

# The tag every Manifold launch carries. The account may hold instances
# Manifold never started; only rows with this exact tag are listed,
# adopted, reconciled or deletable here. A plain word on purpose: the
# allowed characters in a tag are not documented, and a plain word is the
# form Shadeform's own guides use.
MANIFOLD_TAG = "manifold"

# "up to 40000 characters encoded" (ScriptConfiguration.base64_script).
# What Shadeform does with a longer one is not documented, so it is never
# sent.
MAX_SCRIPT_CHARS = 40000

# Shadeform's own name rule for an instance. instance_name() always
# produces a name that fits it.
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,50}$")
_NAME_MAX = 50
# How many random hex characters end every name a create sends.
_NAME_SUFFIX_HEX = 8
# A login name as POSIX allows it. ssh_user is written into the user's
# ~/.ssh/config by IDE attach, where a space or a newline would start a new
# directive, so anything else is not passed on as a user name at all.
_LOGIN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9._-]{0,31}$")
# An instance id is a UUID (the API answers 400 "not a valid UUID" to
# anything else). Checked before an id is put in a URL.
_ID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{12}$")

# Clouds in Shadeform's catalog that Manifold does not offer through it.
# lambdalabs: Manifold already drives Lambda directly, with persistent
# filesystems and the user's own account. The same hardware through
# Shadeform is the same capacity pool at the same price, scratch-only and
# on a different bill, so listing it twice only adds a worse way to launch
# the same box.
EXCLUDED_CLOUDS = frozenset({"lambdalabs"})

PAGE_SIZE = 100          # the documented maximum for GET /instances
MAX_PAGES = 50           # 5000 instances; past this something is wrong

# Shadeform status -> Manifold status. Anything else is "unknown".
#   creating          accepted, being placed with the cloud; cannot be
#                     deleted yet
#   pending_provider  the cloud is building the VM; no IP
#   pending           VM reachable, Shadeform's bootstrap is running
#   active            ready; billing is running
#   deleting          teardown in progress; billing has stopped
#   deleted           gone
#   error             creation failed after Shadeform's own retries. The
#                     record still exists and must be deleted explicitly,
#                     so it maps to 'unhealthy': still listed, still
#                     counted by the guards, never usable.
STATUS_MAP = {
    "creating": "booting",
    "pending_provider": "booting",
    "pending": "booting",
    "active": "active",
    "deleting": "terminating",
    "deleted": "terminated",
    "error": "unhealthy",
}


# -- names -----------------------------------------------------------------------


def type_name(cloud: str, shade_instance_type: str) -> str:
    return f"{cloud}{SEPARATOR}{shade_instance_type}"


def region_name(cloud: str, region: str) -> str:
    return f"{cloud}{SEPARATOR}{region}"


def _split(name: str, what: str, example: str) -> Tuple[str, str]:
    cloud, sep, rest = (name or "").partition(SEPARATOR)
    if not sep or not cloud or not rest:
        raise ProviderError(
            f"'{name}' is not a Shadeform {what}. Shadeform {what}s are "
            f"written cloud{SEPARATOR}name, for example '{example}'.")
    return cloud, rest


def split_type_name(name: str) -> Tuple[str, str]:
    """'hyperstack:A100_80G' -> ('hyperstack', 'A100_80G')."""
    return _split(name, "instance type", "hyperstack:A100_80G")


def split_region_name(name: str) -> Tuple[str, str]:
    """'hyperstack:montreal-canada-2' -> ('hyperstack', 'montreal-canada-2')."""
    return _split(name, "region", "hyperstack:montreal-canada-2")


# -- catalog mapping (pure; shared by the real and the mock provider) --------------


def on_demand_regions(row: dict) -> List[str]:
    """Shadeform region names where this row can be launched on demand
    RIGHT NOW, in catalog order, each once.

    Spot entries are ignored: a region that only has spot capacity must
    never make an on-demand launch look possible. A region listed twice
    counts only if every one of its on-demand entries says available.
    """
    verdict: Dict[str, bool] = {}
    for entry in row.get("availability") or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("rental_type") != "on_demand":
            continue
        region = entry.get("region")
        if not isinstance(region, str) or not region:
            continue
        available = entry.get("available") is True
        verdict[region] = verdict.get(region, True) and available
    return [region for region, ok in verdict.items() if ok]


def offered_regions(row: dict) -> List[str]:
    """Every region this row lists for on-demand launch, with capacity
    right now or without, in catalog order, each once.

    The catalog lists every region a type is sold in, available or not
    (the fixture copy of the live catalog has both kinds). A region missing
    from this list is not "out of stock", it is "never sold here".
    """
    regions: List[str] = []
    for entry in row.get("availability") or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("rental_type") != "on_demand":
            continue
        region = entry.get("region")
        if isinstance(region, str) and region and region not in regions:
            regions.append(region)
    return regions


def _image_rank(image: str) -> Tuple[float, float]:
    """(ubuntu version, cuda version) of an image name such as
    ubuntu22.04_cuda12.8_shade_os, for picking the newest."""
    match = re.match(r"^ubuntu(\d+(?:\.\d+)?)_cuda(\d+(?:\.\d+)?)_shade_os$",
                     image)
    if not match:
        return (0.0, 0.0)
    return (float(match.group(1)), float(match.group(2)))


def choose_os(os_options: Any) -> Optional[str]:
    """The image to launch a row on, or None when it offers none Manifold
    will use.

    Only *_cuda*_shade_os images qualify: those are the ones Shadeform
    documents as shipping the NVIDIA driver, Docker and its own bootstrap
    (the thing that runs the startup script). Some clouds also list bare
    images such as "ubuntu22.04"; what those ship is not documented, and
    which image is the default when `os` is omitted is not documented
    either. So the image is always chosen here and always sent: the newest
    Ubuntu, then the newest CUDA.
    """
    candidates = [o for o in (os_options or [])
                  if isinstance(o, str) and _image_rank(o) != (0.0, 0.0)]
    if not candidates:
        return None
    return max(candidates, key=_image_rank)


def skip_reason(row: dict) -> Optional[str]:
    """Why a catalog row is left out of Manifold's catalog, or None when
    it is offered. Each rule is a decision recorded in DECISIONS.md."""
    cloud = row.get("cloud")
    shade_type = row.get("shade_instance_type")
    if not isinstance(cloud, str) or not isinstance(shade_type, str) \
            or not cloud or not shade_type:
        return "the row names no cloud or no instance type"
    if SEPARATOR in cloud or SEPARATOR in shade_type:
        return "its name contains the separator Manifold joins names with"
    if cloud in EXCLUDED_CLOUDS:
        return f"Manifold reaches {cloud} directly"
    config = row.get("configuration")
    if not isinstance(config, dict):
        return "the row has no configuration block"
    gpus = row.get("num_gpus")
    if not isinstance(gpus, int) or isinstance(gpus, bool):
        return "the row does not say how many GPUs it has"
    if gpus <= 0:
        return "it has no GPU"
    if config.get("gpu_manufacturer") != "nvidia":
        # Manifold's boot script, GPU probe and container runtime are all
        # NVIDIA's (nvidia-smi, the NVIDIA container toolkit).
        return "its accelerator is not an NVIDIA GPU"
    if row.get("deployment_type") != "vm":
        # Bare metal: how (or whether) the startup script runs there is not
        # documented, and those rows advertise the longest boots.
        return "it is not a virtual machine"
    for key in ("vcpus", "memory_in_gb", "hourly_price"):
        value = row.get(key)
        if not isinstance(value, int) or isinstance(value, bool):
            return f"the row has no usable {key}"
    vram = config.get("vram_per_gpu_in_gb")
    if not isinstance(vram, int) or isinstance(vram, bool) or vram <= 0:
        return "the row does not say how much memory each GPU has"
    if choose_os(config.get("os_options")) is None:
        return "it offers no image with CUDA and Docker installed"
    return None


def spec_from_row(row: dict) -> Optional[CloudInstanceTypeSpec]:
    """One Shadeform catalog row as a Manifold catalog spec, or None for a
    row Manifold does not offer (see skip_reason)."""
    if not isinstance(row, dict) or skip_reason(row) is not None:
        return None
    cloud = row["cloud"]
    config = row["configuration"]
    gpus = row["num_gpus"]
    gpu_type = row.get("gpu_type") or config.get("gpu_type") or "GPU"
    vram = config["vram_per_gpu_in_gb"]
    disk = config.get("storage_in_gb")
    return CloudInstanceTypeSpec(
        name=type_name(cloud, row["shade_instance_type"]),
        # Both halves of what the user is renting: the card, and whose
        # datacentre it sits in.
        description=(f"{gpus}x NVIDIA {gpu_type} {vram}GB VRAM on {cloud} "
                     f"(via Shadeform)"),
        vcpus=row["vcpus"],
        ram_gb=row["memory_in_gb"],
        gpus=gpus,
        gpu_type=gpu_type,
        gpu_ram_gb=vram,
        disk_gb=disk if type(disk) is int and disk > 0 else None,
        # Already integer cents: no conversion, no rounding.
        price_cents_per_hour=row["hourly_price"],
        regions_available=[region_name(cloud, region)
                           for region in on_demand_regions(row)],
        # `available` is documented as "can be launched in this region
        # right now": a capacity reading, like Lambda's. It moves within
        # minutes, so nothing here caches it.
        reports_capacity=True,
    )


def specs_from_catalog(payload: Any) -> List[CloudInstanceTypeSpec]:
    """GET /instances/types as a list of specs.

    A body that is not {"instance_types": [...]} was not a catalog at all,
    and is reported as unreadable rather than as an empty one.
    """
    rows = payload.get("instance_types") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ProviderUnreachable(
            "Shadeform's catalog answer had no instance_types list, so "
            "nothing could be read from it.")
    specs = []
    for row in rows:
        spec = spec_from_row(row)
        if spec is not None:
            specs.append(spec)
    return specs


def find_row(payload: Any, cloud: str, shade_type: str) -> Optional[dict]:
    """The catalog row for exactly (cloud, shade_type), or None."""
    rows = payload.get("instance_types") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ProviderUnreachable(
            "Shadeform's catalog answer had no instance_types list, so "
            "nothing could be read from it.")
    for row in rows:
        if isinstance(row, dict) and row.get("cloud") == cloud \
                and row.get("shade_instance_type") == shade_type:
            return row
    return None


# -- instance mapping (pure) -------------------------------------------------------


def is_manifold_instance(row: dict) -> bool:
    """Does this instance carry Manifold's tag? Exact match only."""
    tags = row.get("tags") or []
    return isinstance(tags, list) and MANIFOLD_TAG in tags


def _parse_time(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def info_from_instance(row: Any) -> CloudInstanceInfo:
    """One Shadeform Instance object, reduced to what Manifold reads.

    Only the fields below are copied out. The rest of the object (the
    startup script, env values, account email) is never stored or logged.
    A row without an id, a status or a price cannot be reasoned about, and
    is reported as unreadable rather than patched up with guesses.
    """
    if not isinstance(row, dict):
        raise ProviderUnreachable(
            "Shadeform returned an instance that is not an object.")
    instance_id = row.get("id")
    raw_status = row.get("status")
    price = row.get("hourly_price")
    if not isinstance(instance_id, str) or not instance_id \
            or not isinstance(raw_status, str) \
            or not isinstance(price, int) or isinstance(price, bool):
        raise ProviderUnreachable(
            "Shadeform returned an instance without a usable id, status "
            "or hourly_price, so its state and cost cannot be read.")
    cloud = row.get("cloud") or ""
    config = row.get("configuration") if isinstance(
        row.get("configuration"), dict) else {}

    status = STATUS_MAP.get(raw_status, "unknown")
    detail = row.get("status_details")
    detail = detail.strip() if isinstance(detail, str) else ""
    if raw_status == "error":
        detail = (
            "Shadeform could not create this instance"
            + (f": {detail}" if detail else "")
            + ". The failed record still exists on Shadeform and holds a "
              "slot here until it is terminated.")
    elif status == "unknown":
        detail = (f"Shadeform reported status '{raw_status}', which "
                  f"Manifold does not recognise"
                  + (f" ({detail})" if detail else "") + ".")

    gpus = config.get("num_gpus")
    gpu_type = config.get("gpu_type")
    vram = config.get("vram_per_gpu_in_gb")
    gpu_description = ""
    if isinstance(gpus, int) and gpu_type:
        gpu_description = f"{gpus}x {gpu_type}"
        if isinstance(vram, int) and vram > 0:
            gpu_description += f" ({vram} GB)"

    ssh_user = row.get("ssh_user")
    ssh_port = row.get("ssh_port")
    return CloudInstanceInfo(
        id=instance_id,
        provider=PROVIDER_NAME,
        name=row.get("name") or instance_id,
        instance_type=type_name(cloud, row.get("shade_instance_type") or ""),
        region=region_name(cloud, row.get("region") or ""),
        # Null until the VM is up. On some clouds a DNS name, not an IP.
        ip_address=row.get("ip") or None,
        status=status,
        # Shadeform's own timestamp. The same "now" Lambda and GCP use
        # stands in only when the field is missing or unreadable.
        created_at=_parse_time(row.get("created_at"))
        or datetime.now(timezone.utc),
        price_cents_per_hour=price,
        gpu_description=gpu_description,
        gpu_type=gpu_type or None,
        file_system_names=[],          # scratch-only: nothing is attached
        # As reported, or None. Never "shadeform" or 22 by assumption: both
        # fields are nullable, and the docs show a non-shadeform user. A
        # value that is not a login name is not one we pass on (_LOGIN_RE).
        ssh_user=(ssh_user if isinstance(ssh_user, str)
                  and _LOGIN_RE.match(ssh_user) else None),
        ssh_port=(ssh_port if isinstance(ssh_port, int)
                  and not isinstance(ssh_port, bool) and ssh_port > 0
                  else None),
        status_detail=detail or None,
    )


# -- SSH keys (pure) ---------------------------------------------------------------


def key_identity(public_key: Any) -> Optional[Tuple[str, str]]:
    """(key type, base64 blob) of an OpenSSH public key line, or None.

    Keys are matched on this and never on their name or their trailing
    comment: names are not documented as unique, and a same-named stale
    key would launch a paid machine that Manifold's key cannot open.
    """
    if not isinstance(public_key, str):
        return None
    parts = public_key.split()
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


# -- launch planning (pure; shared by the real and the mock provider) --------------


def instance_name(name: str) -> str:
    """The name ONE create call sends: the launch's name made to fit
    Shadeform's rule, then a dash and 8 random hex characters.

    Both halves fix something the Phase 117 review found:

    - Fit. Manifold names its own launches, and those names do not follow
      Shadeform's rule: a deploy or an autowake wake is `serve-<model>`,
      and most model ids have a dot in them (Llama-3.1, Qwen2.5, v0.3).
      Refusing such a name AFTER the launch was admitted failed every
      deploy and every wake of those models, with "Rename the launch"
      said to a caller who had no name to change. Every character the
      rule does not allow becomes a dash, and the name is cut to fit.
    - Uniqueness. A create that does not confirm is looked up by name
      (_after_unconfirmed_create). Every deploy of one model used to send
      the same name, so the lookup could take an OLDER running machine
      for the new one: the launch bound to a box it did not start, and
      the box it did start was left with no launch row. A name no other
      create has ever sent can only match the machine this call started.

    The launch row keeps the name the caller gave; this is only what
    Shadeform is told, and what its dashboard and the instance card show.
    The launch pipeline gets it from ShadeformProvider.create_name before
    the create (review, round three), so the boot script's tailscale
    hostname and the name recorded for a lost create are this one too.
    """
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", name or "").strip("-")
    base = base[:_NAME_MAX - _NAME_SUFFIX_HEX - 1].rstrip("-") or "manifold"
    return f"{base}-{uuid.uuid4().hex[:_NAME_SUFFIX_HEX]}"


def plan_launch(row: Optional[dict], *, region: str, instance_type: str,
                filesystem_names: List[str], name: str,
                user_data: str) -> dict:
    """The POST /instances/create body for one launch, minus ssh_key_id.

    Every refusal that needs no API call happens here, BEFORE anything is
    sent: wrong names, storage Shadeform launches cannot have, no capacity
    in the freshly read catalog row, an oversize script.

    `row` is the catalog row for this type, read moments ago (None when
    Shadeform no longer lists it). `name` is the name this create sends,
    already chosen by ShadeformProvider._name_to_send; one that does not
    fit Shadeform's rule is still made to fit rather than refused.
    """
    if filesystem_names:
        raise ProviderError(
            f"Shadeform launches are scratch-only: Manifold does not attach "
            f"persistent storage there, and this launch names "
            f"{', '.join(filesystem_names)}. Launch without a filesystem.")
    cloud, shade_type = split_type_name(instance_type)
    region_cloud, shade_region = split_region_name(region)
    if region_cloud != cloud:
        raise ProviderError(
            f"Region '{region}' belongs to {region_cloud}, but "
            f"'{instance_type}' runs on {cloud}. Pick one of the regions "
            f"listed for that instance type.")
    # Never refused (see instance_name). The provider has already made it
    # fit and unique; this only covers a caller that did not.
    if not _NAME_RE.match(name or ""):
        name = instance_name(name)
    if row is None or skip_reason(row) is not None:
        why = skip_reason(row) if row is not None else None
        raise ProviderError(
            f"Shadeform does not offer '{instance_type}' to Manifold"
            + (f" ({why})" if why else " (it is not in the catalog)")
            + ". Read the instance types again and pick a listed one.")
    available = on_demand_regions(row)
    if shade_region not in offered_regions(row):
        # Not sold there at all (a typo, or a region this type has never
        # been offered in). Waiting cannot fix that, so it is NOT a
        # capacity error: the retry loop would back off for nothing and a
        # parked job would wait for stock that can never appear.
        offered = [region_name(cloud, r) for r in offered_regions(row)]
        raise ProviderError(
            f"Shadeform does not offer {instance_type} in {region}"
            + (f"; it is offered in {', '.join(offered)}" if offered else "")
            + ". Pick one of those regions.")
    if shade_region not in available:
        # Nothing was sent and nothing was spent. Transient by nature, so
        # the launch retry loop and the capacity queue treat it like any
        # other "no capacity right now".
        raise ProviderCapacityError(
            f"Shadeform reports no on-demand capacity for {instance_type} "
            f"in {region} right now"
            + (f"; it has capacity in "
               f"{', '.join(region_name(cloud, r) for r in available)}"
               if available else "") + ".")
    body: Dict[str, Any] = {
        "cloud": cloud,
        "region": shade_region,
        "shade_instance_type": shade_type,
        # Shade Cloud: Shadeform's own cloud accounts, billed from the
        # Shadeform wallet. Sent explicitly because the default when it is
        # omitted is not documented.
        "shade_cloud": True,
        "name": name,
        "os": choose_os(row["configuration"].get("os_options")),
        "tags": [MANIFOLD_TAG],
    }
    if user_data:
        encoded = base64.b64encode(user_data.encode("utf-8")).decode("ascii")
        if len(encoded) > MAX_SCRIPT_CHARS:
            raise ProviderError(
                f"The boot script is {len(encoded)} characters once "
                f"base64-encoded, and Shadeform accepts at most "
                f"{MAX_SCRIPT_CHARS}. Nothing was launched. This is a "
                f"Manifold limit to fix (the script grew), not something "
                f"to retry.")
        # A bash script, run as root by Shadeform's own bootstrap. Not
        # cloud-config YAML, which nothing documents as accepted.
        body["launch_configuration"] = {
            "type": "script",
            "script_configuration": {"base64_script": encoded},
        }
    return body


class ShadeformProvider(CloudProvider):
    """What the real and the mock Shadeform providers have in common."""

    # The boot script is built for this account (see LOGIN_USER).
    boot_login_user = LOGIN_USER
    # Shadeform has volumes, but not ones Manifold can use the way it uses
    # a Lambda filesystem or a GCP data volume: one volume per instance,
    # only on some clouds (which ones needs an authenticated call nobody
    # has made yet), attached at launch only, and delivered as a raw block
    # device whose documented setup is mkfs, which would erase a volume
    # that already holds data. So: scratch-only, said plainly.
    filesystem_supported = False
    # The script is run by Shadeform's own startup service, not by
    # cloud-init. The image's cloud-init writes its "boot finished" file
    # on its own schedule, which says nothing about Manifold's script, so
    # the provisioning gate waits for Manifold's own marker here.
    boot_script_via_cloud_init = False

    def __init__(self):
        # Names create_name handed out that no create has sent yet. Each
        # is sent once, unchanged; see _name_to_send.
        self._issued_names: set = set()

    def create_name(self, name: str) -> str:
        """A fitting name no other create has sent (instance_name), handed
        out BEFORE the create so the launch pipeline can put it in the boot
        script (the tailscale hostname must be the name Manifold later
        dials, which is the instance's reported name) and on the launch row
        (a lost create is looked up by it). Review, round three: the
        adapter used to derive the name inside launch_instance, after the
        boot script was built, so a tailscale box joined the tailnet as
        'my-box' while Manifold dialed 'my-box-1cb8a27c'."""
        issued = instance_name(name)
        self._issued_names.add(issued)
        return issued

    def _name_to_send(self, name: str) -> str:
        """The name launch_instance sends: one that create_name handed out
        is sent unchanged, once. Anything else (a direct caller, a test) is
        made to fit and unique here, so no create ever sends a name another
        create could have sent.

        Called as the FIRST statement of launch_instance, before anything
        that can raise or be cancelled (review, round four). It is what
        forgets an issued name, and it used to run after the catalog read:
        a missing key, a catalog that could not be read, a bad type name
        or a cancelled launch each left one entry in _issued_names for the
        life of the process, one more per autowake retry in an outage."""
        if name in self._issued_names:
            self._issued_names.discard(name)
            return name
        return instance_name(name)


# -- mock ---------------------------------------------------------------------------


class MockShadeformProvider(ShadeformProvider):
    """Shadeform for mock mode and tests: a trimmed copy of the real
    catalog, parsed by the real mapping, and instances that live in a dict.

    No network, no key, no spend.
    """

    def __init__(self):
        super().__init__()
        from . import shadeform_fixtures
        self._catalog = shadeform_fixtures.catalog_response()
        self.instances: Dict[str, CloudInstanceInfo] = {}
        # The create bodies the real provider would have sent, newest last.
        # The script itself is not kept, only its encoded length.
        self.launch_requests: List[dict] = []
        self.deleted_ids: List[str] = []
        self.restarted: List[str] = []
        # Test switches. unavailable: every read raises this message as
        # ProviderUnavailable. launch_error: the NEXT launch raises this
        # exception, once.
        self.unavailable: Optional[str] = None
        self.launch_error: Optional[Exception] = None
        self._ips = 0

    def _check_readable(self) -> None:
        if self.unavailable:
            raise ProviderUnavailable(self.unavailable)

    async def list_instance_types(self) -> List[CloudInstanceTypeSpec]:
        self._check_readable()
        return specs_from_catalog(self._catalog)

    async def list_instances(self, *, fresh: bool = False) -> List[CloudInstanceInfo]:
        self._check_readable()
        return list(self.instances.values())

    async def get_instance(self, instance_id: str) -> Optional[CloudInstanceInfo]:
        self._check_readable()
        return self.instances.get(instance_id)

    async def launch_instance(self, region: str, instance_type: str,
                              ssh_key_names: List[str],
                              filesystem_names: List[str],
                              name: str = "", user_data: str = "") -> str:
        send_name = self._name_to_send(name)     # first: see the method
        if self.launch_error is not None:
            error, self.launch_error = self.launch_error, None
            raise error
        cloud, shade_type = split_type_name(instance_type)
        row = find_row(self._catalog, cloud, shade_type)
        body = plan_launch(row, region=region, instance_type=instance_type,
                           filesystem_names=filesystem_names,
                           name=send_name,
                           user_data=user_data)
        script = body.pop("launch_configuration", None)
        self.launch_requests.append({
            **body,
            "script_chars": (len(script["script_configuration"]
                                 ["base64_script"]) if script else 0),
        })
        instance_id = str(uuid.uuid4())
        self._ips += 1
        config = row["configuration"]
        self.instances[instance_id] = CloudInstanceInfo(
            id=instance_id,
            provider=PROVIDER_NAME,
            name=body["name"],
            instance_type=instance_type,
            region=region,
            ip_address=f"192.168.117.{self._ips}",
            status="active",
            created_at=datetime.now(timezone.utc),
            price_cents_per_hour=row["hourly_price"],
            ssh_key_name=ssh_key_names[0] if ssh_key_names else None,
            gpu_description=(f"{config['num_gpus']}x {config['gpu_type']} "
                             f"({config['vram_per_gpu_in_gb']} GB)"),
            gpu_type=config["gpu_type"],
            file_system_names=[],
            # What Shadeform's own "active" example shows: the user is
            # named, the port is null.
            ssh_user=LOGIN_USER,
            ssh_port=None,
        )
        return instance_id

    async def terminate_instance(self, instance_id: str) -> bool:
        # Idempotent like the other providers: already gone is success.
        if self.instances.pop(instance_id, None) is not None:
            self.deleted_ids.append(instance_id)
        return True

    async def restart_instance(self, instance_id: str) -> None:
        if instance_id not in self.instances:
            raise ProviderError(f"Shadeform has no machine {instance_id}.")
        self.restarted.append(instance_id)

    async def ensure_ssh_key(self, public_key: str, name: str) -> str:
        return name


# -- real ---------------------------------------------------------------------------


class RealShadeformProvider(ShadeformProvider):
    """Shadeform over its REST API, with the user's own API key.

    THE KEY comes from SHADEFORM_API_KEY in .env and nowhere else. It is
    sent as the X-API-KEY header and appears in no log line, exception
    message or repr: errors are built from the HTTP status and Shadeform's
    own words, with the key scrubbed out in case a body ever echoes it.

    ONLY MANIFOLD'S OWN INSTANCES EXIST HERE. Every launch is tagged
    'manifold'; list, get and terminate see nothing else. The user's other
    Shadeform instances are invisible, cannot be adopted, and cannot be
    named by terminate.

    NOTHING IS CACHED. Availability flips within minutes, and the spend
    guards must never decide on an old listing.
    """

    # How long terminate waits for an instance to leave 'creating' (the one
    # state Shadeform will not delete from) before saying so.
    CREATING_WAIT_SECONDS = 45.0
    CREATING_POLL_SECONDS = 5.0

    def __init__(self, api_key: str = "", *,
                 public_key_fn: Optional[Callable[[], str]] = None,
                 transport: Optional[httpx.AsyncBaseTransport] = None,
                 timeout_seconds: float = 30.0,
                 sleep: Callable[[float], Any] = asyncio.sleep):
        super().__init__()
        self._api_key = (api_key or "").strip()
        # () -> str: the local SSH public key (the pair ManagedConnection
        # dials with). Shadeform takes a registered key's id, so the key is
        # registered on first launch; see ensure_ssh_key.
        self._public_key_fn = public_key_fn
        # Tests pass an httpx.MockTransport; production passes nothing.
        self._transport = transport
        self._timeout = timeout_seconds
        self._sleep = sleep
        # Ids this process created. An instance whose tags did not come
        # back can still be recognised as Manifold's by this.
        self._created_ids: set[str] = set()

    def __repr__(self) -> str:
        return f"RealShadeformProvider(configured={bool(self._api_key)})"

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def set_api_key(self, api_key: str) -> None:
        """Swap the key in place (the Settings route, after validating)."""
        self._api_key = (api_key or "").strip()

    def unconfigured_reason(self) -> Optional[str]:
        if self._api_key:
            return None
        return ("Shadeform is not configured yet: Manifold has no Shadeform "
                f"API key. Create one at {API_KEY_URL} and save it under "
                "Settings -> Shadeform API key (it is written to .env as "
                "SHADEFORM_API_KEY).")

    # -- HTTP plumbing ------------------------------------------------------------

    def _scrub(self, text: str) -> str:
        """Remove the API key from text that is about to leave this class."""
        if self._api_key and self._api_key in text:
            return text.replace(self._api_key, "[key removed]")
        return text

    async def _send(self, method: str, path: str, *,
                    params: Optional[dict] = None,
                    json_body: Optional[dict] = None) -> httpx.Response:
        """One request. Raises only for "no answer at all"; every HTTP
        status, good or bad, is returned for the caller to classify."""
        if not self._api_key:
            raise ProviderUnavailable(self.unconfigured_reason())
        try:
            async with httpx.AsyncClient(
                    base_url=BASE_URL,
                    headers={"X-API-KEY": self._api_key,
                             "Accept": "application/json"},
                    timeout=self._timeout,
                    transport=self._transport) as client:
                return await client.request(
                    method, path, params=params, json=json_body)
        except httpx.TimeoutException:
            # `from None` throughout: an httpx exception holds the request,
            # headers and all, and must not ride along on a traceback.
            raise ProviderUnreachable(
                f"Shadeform did not answer within {self._timeout:.0f}s "
                f"({method} {path}).") from None
        except httpx.HTTPError as exc:
            raise ProviderUnreachable(
                f"Could not reach Shadeform ({type(exc).__name__} on "
                f"{method} {path}).") from None

    def _error_text(self, resp: httpx.Response) -> str:
        """Shadeform's own words for a failure, whatever shape they came
        in: {error, error_code}, problem+json, plain text, or nothing."""
        text = ""
        try:
            data = resp.json()
        except ValueError:
            data = None
        if isinstance(data, dict):
            for key in ("error", "detail", "title", "message"):
                if isinstance(data.get(key), str) and data[key].strip():
                    text = data[key].strip()
                    break
            code = data.get("error_code")
            if isinstance(code, str) and code.strip():
                text = f"{text} [{code.strip()}]".strip()
        if not text:
            text = (resp.text or "").strip()
        # Scrub BEFORE shortening. A key that straddled the 300-character
        # cut would leave its first characters behind, and a fragment is
        # no longer the key, so a scrub run afterwards would let it out.
        text = self._scrub(text)
        text = " ".join(text.split())[:300]
        return text or "no explanation given"

    def _raise_for(self, resp: httpx.Response, what: str) -> None:
        """Turn a non-200 answer into the right exception. By status alone:
        no error code is published, so no body is ever matched."""
        status = resp.status_code
        if status in (401, 403):
            # Not plain ProviderUnavailable, which means "no key at all".
            # A key that WAS set and is now refused (revoked, rotated) says
            # nothing about the machines it launched: they keep running and
            # billing, so the reconcile sweep must keep waiting on this
            # provider instead of writing them off. See ProviderAuthRefused.
            raise ProviderAuthRefused(
                f"Shadeform refused the API key (HTTP {status}) while "
                f"{what}. Create a new key at {API_KEY_URL} and save it "
                f"under Settings -> Shadeform API key.")
        if status >= 500:
            raise ProviderUnreachable(
                f"Shadeform failed while {what} (HTTP {status}: "
                f"{self._error_text(resp)}).")
        raise ProviderError(
            f"Shadeform refused {what} (HTTP {status}: "
            f"{self._error_text(resp)}).")

    def _json(self, resp: httpx.Response, what: str) -> Any:
        try:
            return resp.json()
        except ValueError:
            raise ProviderUnreachable(
                f"Shadeform answered {what} with a body that is not JSON "
                f"(HTTP {resp.status_code}).") from None

    async def _read(self, path: str, what: str, *,
                    params: Optional[dict] = None) -> Any:
        """GET and decode. Anything but a decodable 200 raises."""
        resp = await self._send("GET", path, params=params)
        if resp.status_code != 200:
            self._raise_for(resp, what)
        return self._json(resp, what)

    # -- catalog ------------------------------------------------------------------

    async def list_instance_types(self) -> List[CloudInstanceTypeSpec]:
        # The catalog route is public, but without a key nothing here can
        # be launched, and an install that never asked for Shadeform
        # should not be calling it. _send refuses first.
        payload = await self._read("/instances/types", "reading the catalog")
        return specs_from_catalog(payload)

    async def _catalog_row(self, cloud: str, shade_type: str) -> Optional[dict]:
        """The live catalog row for one type: its images and where it has
        capacity this second."""
        payload = await self._read(
            "/instances/types", "reading the catalog",
            params={"cloud": cloud, "shade_instance_type": shade_type})
        return find_row(payload, cloud, shade_type)

    # -- instances ----------------------------------------------------------------

    def _is_ours(self, row: dict) -> bool:
        return is_manifold_instance(row) or row.get("id") in self._created_ids

    async def _list_rows(self) -> List[dict]:
        """Every non-deleted instance on the account, all pages.

        Paged explicitly: what an unpaged call returns for a large account
        is not documented, and a silently short list would make the
        reconcile sweep write off live machines. A page that cannot be
        read raises; a partial list is never returned.
        """
        rows: List[dict] = []
        for _page in range(MAX_PAGES):
            payload = await self._read(
                "/instances", "listing instances",
                params={"limit": PAGE_SIZE, "offset": len(rows)})
            if not isinstance(payload, dict) or "instances" not in payload:
                raise ProviderUnreachable(
                    "Shadeform's instance listing had no instances field, "
                    "so it cannot be read as an empty account.")
            # The schema allows null for "none".
            page = payload["instances"] or []
            if not isinstance(page, list):
                raise ProviderUnreachable(
                    "Shadeform's instance listing was not a list.")
            rows.extend(page)
            total = payload.get("total")
            more_promised = isinstance(total, int) and len(rows) < total
            if not page or (len(page) < PAGE_SIZE and not more_promised):
                return rows
        raise ProviderUnreachable(
            f"Shadeform's instance listing did not end after "
            f"{MAX_PAGES} pages.")

    async def list_instances(self, *, fresh: bool = False) -> List[CloudInstanceInfo]:
        # Always live, so `fresh` has nothing to bypass.
        instances = []
        for row in await self._list_rows():
            if not isinstance(row, dict) or not self._is_ours(row):
                continue
            if row.get("status") == "deleted":
                continue
            # 'deleting' rows stay in, as 'terminating': not running, not
            # counted by the guards, and not a card in the dashboard.
            instances.append(info_from_instance(row))
        return instances

    async def _info_row(self, instance_id: str) -> Optional[dict]:
        """The raw instance, or None when Shadeform says it is not on this
        account (404)."""
        if not _ID_RE.match(instance_id or ""):
            return None      # cannot be a Shadeform instance id at all
        resp = await self._send("GET", f"/instances/{instance_id}/info")
        if resp.status_code == 404:
            return None
        if resp.status_code != 200:
            self._raise_for(resp, f"reading instance {instance_id}")
        row = self._json(resp, f"reading instance {instance_id}")
        if not isinstance(row, dict):
            raise ProviderUnreachable(
                f"Shadeform's answer for instance {instance_id} was not an "
                f"object.")
        return row

    async def get_instance(self, instance_id: str) -> Optional[CloudInstanceInfo]:
        row = await self._info_row(instance_id)
        if row is None or not self._is_ours(row):
            return None
        return info_from_instance(row)

    # -- writes -------------------------------------------------------------------

    async def launch_instance(self, region: str, instance_type: str,
                              ssh_key_names: List[str],
                              filesystem_names: List[str],
                              name: str = "", user_data: str = "") -> str:
        send_name = self._name_to_send(name)     # first: see the method
        if not self._api_key:
            raise ProviderError(self.unconfigured_reason())
        cloud, shade_type = split_type_name(instance_type)
        # Read the row NOW: it names the images this type boots, and its
        # availability flag is seconds old instead of however old the
        # catalog the caller chose from was.
        row = await self._catalog_row(cloud, shade_type)
        body = plan_launch(row, region=region, instance_type=instance_type,
                           filesystem_names=filesystem_names,
                           name=send_name,
                           user_data=user_data)
        public_key = self._public_key_fn() if self._public_key_fn else ""
        if not public_key:
            raise ProviderError(
                "No local SSH public key available. Shadeform installs a "
                "registered key on the instance, and without one it would "
                "install its own, which Manifold cannot log in with. Check "
                "that ssh.private_key_path in config.yaml points at a "
                "readable key pair.")
        key_name = (ssh_key_names[0] if ssh_key_names else "") or "manifold"
        # ALWAYS sent: omitting it installs Shadeform's managed default key.
        body["ssh_key_id"] = await self.ensure_ssh_key(public_key, key_name)

        try:
            resp = await self._send("POST", "/instances/create",
                                    json_body=body)
        except ProviderUnreachable as exc:
            return await self._after_unconfirmed_create(body["name"], str(exc))
        if resp.status_code == 200:
            # Accepted: a machine is being made, whatever the body says.
            # A body that cannot be decoded (an HTML page from a proxy, a
            # changed format) is one more reply that does not name it, so
            # it is looked up like a missing id. It used to raise straight
            # out of here as ProviderUnreachable, a plain ProviderError,
            # which the launch pipeline reads as "nothing was started"
            # (review, round three).
            try:
                data = self._json(resp, "creating the instance") \
                    if resp.content else None
            except ProviderUnreachable as exc:
                return await self._after_unconfirmed_create(
                    body["name"], f"{exc} It accepted the launch.")
            instance_id = data.get("id") if isinstance(data, dict) else None
            if not isinstance(instance_id, str) or not instance_id:
                return await self._after_unconfirmed_create(
                    body["name"], "Shadeform accepted the launch but "
                                  "returned no instance id.")
            self._created_ids.add(instance_id)
            return instance_id
        if resp.status_code >= 500:
            return await self._after_unconfirmed_create(
                body["name"],
                f"Shadeform failed while creating the instance (HTTP "
                f"{resp.status_code}: {self._error_text(resp)}).")
        if resp.status_code == 409:
            await self._raise_refused_create(resp, cloud, shade_type,
                                             body["region"], instance_type,
                                             region)
        self._raise_for(resp, f"the launch of {instance_type} in {region}")
        raise AssertionError("unreachable")   # _raise_for always raises

    async def _raise_refused_create(self, resp: httpx.Response, cloud: str,
                                    shade_type: str, shade_region: str,
                                    instance_type: str, region: str) -> None:
        """A 409 at create: "the operation was refused", for a reason given
        only in free text with an unpublished code.

        Capacity and money both arrive here and cannot be told apart from
        the body. The one independent signal is the catalog: availability
        was true a moment ago (plan_launch checked), so if it now reads
        false for this type and region, the refusal was capacity. Anything
        else is NOT retried as capacity: it is reported with Shadeform's
        own words and where to look.

        TO CONFIRM AT THE FIRST LIVE LAUNCH: the real status, error text
        and error_code of an out-of-capacity refusal and of a low-balance
        refusal. Then this can match the code instead of inferring.
        """
        reason = self._error_text(resp)
        # Not secret, and the only way the real codes will ever be learned.
        logger.info("shadeform refused a launch of %s in %s: HTTP 409: %s",
                    instance_type, region, reason)
        still_available: Optional[bool] = None
        try:
            row = await self._catalog_row(cloud, shade_type)
            if row is not None:
                still_available = shade_region in on_demand_regions(row)
        except ProviderError:
            still_available = None       # could not look: decide nothing
        if still_available is False:
            raise ProviderCapacityError(
                f"Shadeform has no capacity for {instance_type} in {region} "
                f"right now (it refused the launch and the catalog now "
                f"reports none there): {reason}")
        raise ProviderError(
            f"Shadeform refused to launch {instance_type} in {region}: "
            f"{reason}. Nothing was started. If this is about your balance "
            f"or an account limit, add funds or check your limits at "
            f"{BILLING_URL}; Shadeform launches are paid from a prepaid "
            f"wallet.")

    async def _after_unconfirmed_create(self, name: str, problem: str) -> str:
        """Create did not confirm (a timeout, a 5xx, no id, a body that is
        not JSON): find out whether a machine exists before anyone tries
        again.

        Create has no idempotency key, so a blind retry can start a second
        billable instance. A tagged instance with the exact name this
        create sent is the one it made, and the launch continues with it.

        Its ABSENCE proves nothing (review, round three). A create the
        client gave up on after 30 seconds may still be running on
        Shadeform's side, and a 5xx from a gateway in front of it says
        nothing about the request behind it, so a listing read a moment
        later can simply be too early. Either way the outcome is unknown:
        ProviderCreateUnconfirmed, and the reconcile sweep keeps looking
        for this name for a grace period before it says nothing started.
        """
        try:
            rows = await self._list_rows()
        except ProviderError:
            # Nobody can tell. Its own class, so the launch is recorded as
            # one whose machine may exist, and nothing (an autowake alias
            # included) launches again on top of it until the reconcile
            # sweep has looked for this name. See ProviderCreateUnconfirmed.
            raise ProviderCreateUnconfirmed(
                f"{problem} Manifold could not confirm whether an instance "
                f"named '{name}' was created. It will look for it on "
                f"Shadeform's listing once Shadeform answers again; check "
                f"{INSTANCES_URL} meanwhile, and delete it there if it "
                f"exists and you do not want it.",
                instance_name=name) from None
        for row in rows:
            if isinstance(row, dict) and row.get("name") == name \
                    and is_manifold_instance(row) \
                    and row.get("status") not in ("deleting", "deleted") \
                    and isinstance(row.get("id"), str):
                logger.info("shadeform create of %s did not confirm, but "
                            "the instance is listed; continuing with it",
                            name)
                self._created_ids.add(row["id"])
                return row["id"]
        # Not "nothing was started": it used to say so, with "Launch
        # again", and a create still in progress on Shadeform's side then
        # left a tagged machine with no launch row, adopted as a box
        # launched outside Manifold, while an autowake alias woke a second.
        raise ProviderCreateUnconfirmed(
            f"{problem} No instance named '{name}' is listed on Shadeform "
            f"yet, but a create that did not confirm can still appear, so "
            f"Manifold could not confirm whether one was created. It keeps "
            f"looking for it on Shadeform's listing; check {INSTANCES_URL} "
            f"meanwhile, and delete it there if it appears and you do not "
            f"want it.",
            instance_name=name)

    async def terminate_instance(self, instance_id: str) -> bool:
        """Delete one of Manifold's instances. True means Shadeform accepted
        the delete or the instance is already gone; anything else raises,
        because "terminated" must never be said about a machine that may
        still be billing.

        Shadeform will not delete an instance that is still 'creating'.
        This waits briefly for it to move on, then deletes; if it is still
        creating after that, it says so and the caller tries again.
        """
        if not self._api_key:
            raise ProviderError(self.unconfigured_reason())
        row = await self._info_row(instance_id)
        waited = 0.0
        while row is not None and row.get("status") == "creating" \
                and self._is_ours(row) \
                and waited < self.CREATING_WAIT_SECONDS:
            await self._sleep(self.CREATING_POLL_SECONDS)
            waited += self.CREATING_POLL_SECONDS
            row = await self._info_row(instance_id)
        if row is None:
            return True          # 404: not on this account, nothing to stop
        if not self._is_ours(row):
            raise ProviderError(
                f"Instance {instance_id} is not tagged '{MANIFOLD_TAG}', so "
                f"Manifold did not launch it and will not delete it.")
        if row.get("status") in ("deleting", "deleted"):
            return True
        if row.get("status") == "creating":
            raise ProviderError(
                f"Instance {instance_id} is still being created, and "
                f"Shadeform does not delete an instance in that state. It "
                f"is NOT terminated. Try again in a minute.")

        resp = await self._send("POST", f"/instances/{instance_id}/delete")
        # Success is 200 with an EMPTY body: nothing is parsed.
        if resp.status_code in (200, 404):
            return True
        if resp.status_code in (401, 403) or resp.status_code >= 500:
            self._raise_for(resp, f"deleting instance {instance_id}")
        # Refused (409, 400, ...). It may have moved on by itself; look
        # once, and otherwise say plainly that it is still there.
        reason = self._error_text(resp)
        after = await self._info_row(instance_id)
        if after is None or after.get("status") in ("deleting", "deleted"):
            return True
        raise ProviderError(
            f"Shadeform refused to delete instance {instance_id} (HTTP "
            f"{resp.status_code}: {reason}); it is in status "
            f"'{after.get('status')}' and is NOT terminated. Try again in a "
            f"minute.")

    async def restart_instance(self, instance_id: str) -> None:
        row = await self._info_row(instance_id)
        if row is None:
            raise ProviderError(f"Shadeform has no machine {instance_id}.")
        if not self._is_ours(row):
            raise ProviderError(
                f"Instance {instance_id} is not tagged '{MANIFOLD_TAG}', so "
                f"Manifold did not launch it and will not restart it.")
        resp = await self._send("POST", f"/instances/{instance_id}/restart")
        if resp.status_code != 200:
            self._raise_for(resp, f"restarting instance {instance_id}")

    async def ensure_ssh_key(self, public_key: str, name: str) -> str:
        """The Shadeform id of this public key, registering it if needed.

        The key list is read but never logged or kept: it includes the
        PRIVATE key of Shadeform's own managed key.
        """
        wanted = key_identity(public_key)
        if wanted is None:
            raise ProviderError(
                "The local SSH public key is not in OpenSSH format, so it "
                "cannot be registered with Shadeform.")

        async def registered() -> Tuple[Optional[str], set]:
            payload = await self._read("/sshkeys", "reading SSH keys")
            keys = payload.get("ssh_keys") if isinstance(payload, dict) else None
            if keys is None:
                keys = []
            if not isinstance(keys, list):
                raise ProviderUnreachable(
                    "Shadeform's SSH key listing was not a list.")
            names = set()
            for key in keys:
                if not isinstance(key, dict):
                    continue
                if isinstance(key.get("name"), str):
                    names.add(key["name"])
                if key_identity(key.get("public_key")) == wanted \
                        and isinstance(key.get("id"), str):
                    return key["id"], names
            return None, names

        key_id, taken = await registered()
        if key_id:
            return key_id
        # A name nobody holds: what a duplicate name does is undocumented.
        base = (name or "manifold")[:60]
        candidate, n = base, 1
        while candidate in taken:
            n += 1
            candidate = f"{base}-{n}"
        resp = await self._send(
            "POST", "/sshkeys/add",
            json_body={"name": candidate, "public_key": public_key.strip()})
        if resp.status_code == 200:
            data = self._json(resp, "registering the SSH key")
            if isinstance(data, dict) and isinstance(data.get("id"), str) \
                    and data["id"]:
                return data["id"]
        elif resp.status_code in (401, 403) or resp.status_code >= 500:
            self._raise_for(resp, "registering the SSH key")
        # Refused, or accepted without an id. It may be there all the same.
        key_id, _ = await registered()
        if key_id:
            return key_id
        raise ProviderError(
            f"Shadeform would not register Manifold's SSH public key (HTTP "
            f"{resp.status_code}: {self._error_text(resp)}). Add the key "
            f"yourself at {SSH_KEYS_URL} and launch again.")
