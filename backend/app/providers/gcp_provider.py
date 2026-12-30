import asyncio
import contextlib
import ipaddress
import logging
import re
import threading
import uuid
from typing import List, Optional, Dict
from datetime import datetime, timezone
from app.providers.base import (
    CloudInstanceInfo,
    CloudInstanceTypeSpec,
    CloudProvider,
    ProviderAuthRefused,
    ProviderCreateUnconfirmed,
    ProviderError,
    ProviderTurnedAway,
    ProviderUnavailable,
    ProviderUnreachable,
)

logger = logging.getLogger("manifold.providers.gcp")

# How long a read may take before Google counts as silent.
READ_SECONDS = 20.0


async def _in_own_thread(fn):
    """fn's result, from a thread of its own that nobody has to wait for.

    asyncio.to_thread borrows from one small pool that the whole app shares,
    and a process that quits waits for that pool. A read of Google can hang
    for minutes when the network is gone, so a few of them held up everything
    else that needs a thread, and quitting too."""
    loop = asyncio.get_running_loop()
    answer = loop.create_future()

    def settle(give, value):
        if not answer.done():           # the caller may have given up
            give(value)

    def work():
        try:
            outcome = (answer.set_result, fn())
        except BaseException as exc:   # noqa: BLE001 - handed to the caller
            outcome = (answer.set_exception, exc)
        try:
            loop.call_soon_threadsafe(settle, *outcome)
        except RuntimeError:
            pass                        # the loop is closed: nobody is left

    threading.Thread(target=work, name="google-read", daemon=True).start()
    return await answer


# How long a launch, a deletion or a restart is watched until Google says how it
# ended. Most take less than a minute; a large machine can take longer.
ORDER_SECONDS = 180.0


class _StillAtIt(Exception):
    """Google took the order, and nobody saw how it ended: it took too long, or
    the connection broke while we waited. Google goes on with it all the same."""


def _wait_for(op) -> None:
    """Wait for an operation of Google. One that ended with an error raises it."""
    try:
        op.result(timeout=ORDER_SECONDS)
    except Exception as exc:
        if getattr(op.status, "name", op.status) == "DONE":
            raise
        raise _StillAtIt(str(exc) or type(exc).__name__) from exc


def _never_sent(exc: BaseException) -> bool:
    """Did this error come before Google was asked anything? No connection was
    made, or none to where the login is turned into a token."""
    from google.auth.exceptions import TransportError
    from requests.exceptions import ConnectionError as Broke, ConnectTimeout
    if isinstance(exc, (ConnectTimeout, TransportError)):
        return True
    reason = getattr(exc.args[0], "reason", None) if exc.args else None
    return isinstance(exc, Broke) and type(reason).__name__ in (
        "NewConnectionError", "NameResolutionError", "ConnectTimeoutError")


def _answer_lost(exc: BaseException) -> bool:
    """Was the order sent, and its answer lost? Any other error is Google's no."""
    from google.api_core.exceptions import RetryError, ServerError
    from google.protobuf.json_format import ParseError
    from requests.exceptions import RequestException
    return (isinstance(exc, (RequestException, ServerError, RetryError, ParseError))
            and not _is_full(str(exc)))


def _in_short(exc: BaseException) -> str:
    return " ".join(str(exc).split())[:400] or type(exc).__name__


def _about_the_project(exc: BaseException, project: str) -> str | None:
    """What is wrong with the project somebody named, when Google's no is about
    that: a wrong ID, a new project that cannot run machines yet, or an account
    without a right to it. Google names the address it was asked at instead
    (Phase 536)."""
    code, text, lower = getattr(exc, "code", None), str(exc), str(exc).lower()
    console = "https://console.cloud.google.com"
    if code == 404 and f"'projects/{project}' was not found" in text:
        return (f"Google knows no project '{project}'. Take the ID of the project "
                f"and not its name: both stand in the list at "
                f"{console}/cloud-resource-manager")
    if "networks/default" in text and "found" in lower:
        return (f"The project '{project}' has no network called default, where "
                f"Google puts a machine. Make one with that name, automatic subnets "
                f"and the rule that allows SSH, or use another project: "
                f"{console}/networking/networks/add?project={project}")
    if code != 403:
        return None
    if "billing" in lower and ("enable" in lower or "disabled" in lower):
        return (f"The project '{project}' has no billing account, so it cannot run "
                f"machines. Choose one at {console}/billing/linkedaccount"
                f"?project={project}")
    if "has not been used in project" in lower or "service_disabled" in lower:
        return (f"Compute Engine, which runs Google's machines, is not switched on "
                f"in the project '{project}'. Switch it on, and ask again a few "
                f"minutes later: {console}/apis/library/compute.googleapis.com"
                f"?project={project}")
    if missing := re.search(r"Required '([\w.]+)' permission", text):
        return (f"The Google account that Manifold uses has no right to do that in "
                f"the project '{project}' ({missing[1]}). The owner of the project "
                f"can give it the role Compute Admin at "
                f"{console}/iam-admin/iam?project={project}")
    return None


def _asked_too_often(text: str) -> bool:
    """Google's limit of requests in a minute, or of orders at work at once. Both
    speak of a "quota", which has nothing to do with GPUs (Phase 550)."""
    return bool(re.search(r"rate[ _]?limit[ _]?exceeded|CONCURRENT_OPERATIONS_QUOTA"
                          r"|per minute", text, re.IGNORECASE))


# What such a rule means for a machine of ours, for the ones that are met most.
_RULES = {
    "compute.vmExternalIpAccess": "machines there may not have a public address, "
                                  "and Manifold gives each one such an address",
    "gcp.resourceLocations": "nothing may be made in this place; another region "
                             "may be allowed",
    "compute.trustedImageProjects": "machines there may not start from the images "
                                    "of Ubuntu's maker (ubuntu-os-cloud)",
}


def _forbidden(text: str, project: str) -> str | None:
    """A rule that an organization made for all its projects, and that forbids
    this. Google names it "constraints/..." (Phase 550)."""
    rule = re.search(r"constraints/([\w.]*\w)", text)
    if not rule or "violate" not in text.lower():
        return None
    why = _RULES.get(rule[1])
    return (f"The organization that the project '{project}' belongs to forbids this"
            + (f": {why}" if why else "") + f" (its rule {rule[1]}). Whoever looks "
            f"after the organization can make an exception for the project: "
            f"https://console.cloud.google.com/iam-admin/orgpolicies?project={project}")


# From here Google's console opens SSH in the browser. Nobody else has it.
_GOOGLES_OWN_DOOR = ipaddress.ip_network("35.235.240.0/20")


def _somebody_gets_in(network) -> bool:
    """Whether any rule of a network's firewall lets an address of the internet
    reach port 22 of a new machine. `network`: Google's effective firewalls. When
    in doubt yes: a rule of a firewall policy counts whomever it is for."""
    def port_22(protocol: str, ports) -> bool:
        ranges = [[int(end) for end in p.split("-")] for p in ports]
        return protocol.lower() in ("all", "tcp", "6") and (
            not ranges or any(r[0] <= 22 <= r[-1] for r in ranges))

    def public(address: str) -> bool:
        block = ipaddress.ip_network(address, strict=False)
        return not block.is_private and block != _GOOGLES_OWN_DOOR

    for rule in network.firewalls:
        everywhere = not rule.source_ranges and not (
            rule.source_tags or rule.source_service_accounts)
        if (rule.direction == "INGRESS" and not rule.disabled
                # A machine of ours has no tag and no service account.
                and not rule.target_tags and not rule.target_service_accounts
                and (everywhere or any(map(public, rule.source_ranges)))
                and any(port_22(a.I_p_protocol, a.ports) for a in rule.allowed)):
            return True
    return any(
        rule.direction == "INGRESS" and not rule.disabled
        and rule.action != "deny" and rule.action != "goto_next"
        and any(port_22(c.ip_protocol, c.ports) for c in rule.match.layer4_configs)
        for policy in network.firewall_policys for rule in policy.rules)


def _no_quota(text: str, what: str, zone: str, metric: str, project: str) -> str:
    """Google's refusal for a quota, in words. It names the one that is used up;
    a new project has 0 of the one for all regions together as well."""
    from . import gcp_catalog
    named = re.search(r"Quota '(\w+)' exceeded", text)
    metric = named[1] if named else metric
    # As Google's console and the launch form call it.
    everywhere = metric.endswith("_ALL_REGIONS")
    called = re.sub(r"([GC]PU)S\b", r"\1s", metric.removesuffix("_ALL_REGIONS")
                    .replace("_", " ")) + (" (all regions)" if everywhere else "")
    where = "" if everywhere else f" in {gcp_catalog.zone_to_region(zone)}"
    limit = re.search(r"Limit: (\d+)", text)
    allowed = f"is {limit[1]}" if limit else "is used up"
    return (f"The project '{project}' has no quota for {what}: "
            f"\"{called}\"{where} {allowed}. "
            + ("New projects start with 0. " if "GPU" in metric else "") +
            f"Ask Google for more at https://console.cloud.google.com/iam-admin/quotas"
            f"?project={project} (metric {metric}). A small request is usually "
            f"answered in minutes to hours.")


def _is_full(text: str) -> bool:
    return ("RESOURCE_POOL_EXHAUSTED" in text.upper()
            or "does not have enough resources" in text)


# What Google takes as the name of a machine, which is its id there as well.
_A_NAME = re.compile(r"[a-z]([-a-z0-9]{0,61}[a-z0-9])?")


def instance_name(name: str) -> str:
    """The name ONE create call sends (Phase 544). Manifold's own names, which
    hold the launch's or the workspace's id, are sent as they are. Any other is
    made to fit and gets 8 characters that no other create has: "serve-Qwen3-8B",
    as a deployment calls its machine, has capitals, which Google refuses, and a
    second machine for the same model would have the first one's name."""
    if name.startswith("manifold-") and _A_NAME.fullmatch(name):
        return name
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).lstrip("-0123456789")
    return f"{base[:54].rstrip('-') or 'manifold'}-{uuid.uuid4().hex[:8]}"


class GCPProvider(CloudProvider):
    # This serves as the base for Real/Mock GCP providers
    default_zone = ""

    def create_name(self, name: str) -> str:
        return instance_name(name)

    def place_for(self, region: str, spec: CloudInstanceTypeSpec) -> str:
        """Google makes a machine in a zone. Of a region without one ("us-east1",
        as Google's own pages say it), the default zone when it is there, or the
        first that offers the machine. It was the default zone always, also when
        that is on another continent (Phase 447)."""
        if region in spec.regions_available or region.count("-") >= 2:
            return region       # a zone; Google itself says when it is a wrong one
        from . import gcp_catalog
        zones = sorted(zone for zone in spec.regions_available
                       if gcp_catalog.zone_to_region(zone) == region)
        if not zones:
            offered = sorted({gcp_catalog.zone_to_region(zone)
                              for zone in spec.regions_available})
            raise ProviderError(
                f"Google does not offer {spec.name} in '{region}'. It does in: "
                f"{', '.join(offered) or '(nowhere)'}.")
        return self.default_zone if self.default_zone in zones else zones[0]


BOOT_DISK_GB = 200


def shelf_spec(entry, zones: List[str]) -> CloudInstanceTypeSpec:
    """One gcp_catalog shelf entry as a catalog spec. Shared by the real
    and the mock provider (Phase 114) so the two cannot drift: the mock
    used to carry its own four hand-written types - one (g2-standard-12)
    that the real shelf does not offer, and prices that disagreed with the
    shelf's (a T4 at 35c/hr against the recorded 73c)."""
    from . import gcp_catalog
    return CloudInstanceTypeSpec(
        name=entry.name,
        description=(
            f"{entry.accelerator_count}x NVIDIA {entry.gpu_type} "
            f"{entry.gpu_ram_gb}GB VRAM"),
        vcpus=entry.vcpus,
        ram_gb=entry.ram_gb,
        gpus=entry.accelerator_count,
        gpu_type=entry.gpu_type,
        gpu_ram_gb=entry.gpu_ram_gb,
        disk_gb=BOOT_DISK_GB,
        price_cents_per_hour=entry.price_cents_per_hour,
        prices_by_region={
            zone: cents for zone in zones
            if (cents := gcp_catalog.price_in(
                entry, gcp_catalog.zone_to_region(zone))) is not None},
        # The zones Google OFFERS the accelerator in. Not a capacity
        # reading: a zone on this list can be out of stock, and only a
        # launch finds out.
        regions_available=zones,
        reports_capacity=False,
    )

class MockGCPProvider(GCPProvider):
    default_zone = "us-central1-a"      # as in Settings when nobody named one

    def __init__(self):
        self.instances: Dict[str, CloudInstanceInfo] = {}
        self.restarted: List[str] = []
        # Volume fixtures (Phase 112), keyed by name. One pre-seeded so the
        # zero-credential demo has something to pick in the launch form; the
        # rest arrive through create_volume like they would at Google. `users`
        # is the same field GCE returns - the list of instances holding the
        # disk - because the launch admission check reads exactly that.
        self.volumes: Dict[str, Dict] = {
            "manifold-vol-demo": {
                "name": "manifold-vol-demo", "zone": "us-central1-a",
                "size_gb": 200, "users": [], "status": "READY",
                "disk_type": "pd-balanced",
            },
        }
        # ZONES, not regions, because that is what the real provider yields
        # (gcp_catalog intersects the shelf with Google's acceleratorTypes
        # per zone) and every consumer treats the list as zones: the Volumes
        # panel offers them as the zone dropdown, and create_volume refuses
        # anything without two dashes. Region strings here made creating or
        # attaching a volume impossible in the zero-credential demo - every
        # option the panel offered came back "'asia-east1' is not a GCE
        # zone". The first entry matches the seeded demo disk's zone, so the
        # form opens on a combination that works.
        self._regions = ["us-central1-a", "us-central1-b", "us-east1-c",
                         "us-west1-b", "europe-west4-a"]
        # The real shelf, priced as the real provider prices it, offered in
        # every fixture zone (the mock has no live accelerator map to
        # intersect with). See shelf_spec.
        from . import gcp_catalog
        self._types = {
            entry.name: shelf_spec(entry, list(self._regions))
            for entry in gcp_catalog.SHELF
        }

    async def list_instance_types(self) -> List[CloudInstanceTypeSpec]:
        return list(self._types.values())

    async def list_instances(self, *, fresh: bool = False) -> List[CloudInstanceInfo]:
        # No cache here; the mock's dict is always current, so fresh is moot.
        return [i for i in self.instances.values()
                if i.status != "terminated" or i.turned_off is not False]

    async def get_instance(self, instance_id: str) -> Optional[CloudInstanceInfo]:
        return self.instances.get(instance_id)

    async def launch_instance(self, region: str, instance_type: str, ssh_key_names: List[str], filesystem_names: List[str], name: str = "", user_data: str = "") -> str:
        instance_id = uuid.uuid4().hex
        ts = self._types.get(instance_type)
        if not ts:
            raise ValueError(f"Unknown instance type: {instance_type}")
        if name and not _A_NAME.fullmatch(name):    # as Google does
            raise ProviderError(f"Google refused to launch: Invalid value for field "
                                f"'resource.name': '{name}'.")
        self.instances[instance_id] = CloudInstanceInfo(
            id=instance_id,
            provider="gcp",
            name=name,
            instance_type=instance_type,
            region=region,
            ip_address="192.168.1.100",
            status="active",
            created_at=datetime.now(timezone.utc),
            price_cents_per_hour=ts.price_in(region),
            ssh_key_name=ssh_key_names[0] if ssh_key_names else None,
            file_system_names=list(filesystem_names),
        )
        # The attach the real provider makes, in the one way that matters to
        # every later check: the disk now names a holder, so a second launch
        # against it is refused exactly as GCE would refuse it.
        for volume in filesystem_names:
            disk = self.volumes.get(volume)
            if disk is not None and instance_id not in disk["users"]:
                disk["users"].append(instance_id)
        return instance_id

    async def terminate_instance(self, instance_id: str) -> bool:
        if instance_id in self.instances:
            self.instances[instance_id].status = "terminated"
            self.instances[instance_id].turned_off = False
            # auto_delete=False means GCE PRESERVES and detaches the data
            # disk when the instance goes; only the holder entry clears.
            for disk in self.volumes.values():
                if instance_id in disk["users"]:
                    disk["users"].remove(instance_id)
            return True
        return False

    async def restart_instance(self, instance_id: str) -> None:
        inst = self.instances.get(instance_id)
        if inst is None or not inst.is_running:
            raise ProviderError(f"Google has no running machine {instance_id}.")
        self.restarted.append(instance_id)

    # -- volumes (Phase 112) ---------------------------------------------------

    async def list_volumes(self) -> List[Dict]:
        return [dict(v) for v in self.volumes.values()]

    async def find_volume(self, name: str) -> Optional[Dict]:
        disk = self.volumes.get(name)
        return dict(disk) if disk else None

    async def create_volume(self, *, name: str, zone: str,
                            size_gb: int) -> Dict:
        if name in self.volumes:
            raise ProviderError(f"A disk named '{name}' already exists.")
        self.volumes[name] = {
            "name": name, "zone": zone, "size_gb": size_gb, "users": [],
            "status": "READY", "disk_type": "pd-balanced",
        }
        return dict(self.volumes[name])

    async def delete_volume(self, name: str, *, zone: str) -> bool:
        # Idempotent like terminate_instance: already gone is success.
        self.volumes.pop(name, None)
        return True

    async def ensure_ssh_key(self, public_key: str, name: str) -> str:
        return name

    async def gpu_quota(self, region: str) -> List[Dict]:
        """Fixture quota rows, shaped exactly like Google's.

        Without this the route had no method to call and answered
        `{"quotas": []}` - which the launch form could only read as "Google
        says you hold zero GPUs", so the zero-credential demo opened on a
        blocker that did not exist. An empty list must mean Google said
        none, never that nobody asked.

        The rows are deliberately roomy: mock mode has nothing to block on.
        The COMMITTED_ and PREEMPTIBLE_ rows are here because Google really
        does return them (COMMITTED_ carries int64 max as its "no limit
        configured" sentinel), and anything rendering this payload has to
        cope with that.
        """
        return [
            {"metric": "GPUS_ALL_REGIONS", "limit": 16, "usage": 1,
             "scope": "global"},
            {"metric": "NVIDIA_T4_GPUS", "limit": 8, "usage": 0,
             "scope": region},
            {"metric": "NVIDIA_L4_GPUS", "limit": 8, "usage": 2,
             "scope": region},
            {"metric": "NVIDIA_A100_GPUS", "limit": 4, "usage": 0,
             "scope": region},
            {"metric": "PREEMPTIBLE_NVIDIA_T4_GPUS", "limit": 8, "usage": 0,
             "scope": region},
            {"metric": "COMMITTED_NVIDIA_T4_GPUS", "limit": 9223372036854775807,
             "usage": 0, "scope": region},
        ]

class RealGCPProvider(GCPProvider):
    """GCE over the operator's own Google credentials.

    AUTH IS ADC, NOT A PASTED KEY. google-cloud-compute resolves
    Application Default Credentials on its own: `gcloud auth
    application-default login` (a browser OAuth into the user's Google
    account, cached under ~/.config/gcloud) or GOOGLE_APPLICATION_CREDENTIALS
    pointing at a service-account file for headless installs. Manifold never
    sees, stores or logs a Google credential either way - the same rule the
    CLI brains follow.

    THE SHELF IS CURATED, THE AVAILABILITY IS LIVE. GCE has no Lambda-style
    "GPU types with prices" endpoint, so gcp_catalog.py names a dozen
    machine shapes and this class intersects them with ONE live
    acceleratorTypes.aggregatedList call: a zone appears only if Google says
    that accelerator exists there. Prices are dated list prices and every
    entry says so in price_basis (the money rule: exact or labelled).

    ONLY MANIFOLD'S OWN INSTANCES EXIST. Every launch carries the label
    manifold=true, and every list/get/terminate filters on it. A user's
    unrelated VMs in the same project must be invisible here - the reconcile
    sweep would otherwise adopt-or-close machines Manifold never launched,
    and terminate must never be able to name one.

    The SDK is synchronous; every call rides asyncio.to_thread. Imports are
    lazy so a backend without the package (or without GCP configured) boots
    exactly as before.
    """

    LABEL_KEY = "manifold"
    # Ubuntu because it consumes cloud-init from the `user-data` metadata
    # key, which is the same rider Lambda boots with - one bootstrap, two
    # providers. The driver block in cloud_init.py no-ops where drivers
    # already exist (Lambda) and installs them here.
    # Google takes 22.04 away in April 2027 (Phase 364). It is the one that was
    # tried on a real machine, so it comes first while it is there; a launch
    # that is refused because of its image is sent again with the next.
    # scripts/check-google-machine.py reads Google's dates every Monday.
    IMAGES = tuple(f"projects/ubuntu-os-cloud/global/images/family/{family}"
                   for family in ("ubuntu-2204-lts", "ubuntu-2404-lts-amd64"))
    # GPUs cannot live-migrate; GCE refuses GPU instances without this.
    SCHEDULING = {"on_host_maintenance": "TERMINATE", "automatic_restart": True}
    # The id every caller holds is the instance NAME (_to_info), and GCE
    # accepts a name again once its instance is deleted. See
    # CloudProvider.instance_id_is_name. Not set on MockGCPProvider, whose
    # ids are random and never come back.
    instance_id_is_name = True

    def __init__(self, project_id: str, default_zone: str,
                 credentials_file: Optional[str] = None,
                 public_key_fn=None):
        self.project_id = project_id
        self.default_zone = default_zone
        self.credentials_file = credentials_file
        # () -> str: the local SSH public key, resolved lazily by main.py
        # from the same private key ManagedConnection dials with. GCE takes
        # key MATERIAL in metadata, not a registered name like Lambda.
        self._public_key_fn = public_key_fn
        self._warned = False
        # Whether somebody has to sign in, by Google's last answer. None: it
        # has not answered yet.
        self.login_needed: bool | None = None

    def use_project(self, project_id: str, default_zone: str,
                    credentials_file: str) -> None:
        """Work with this project from now on, without a restart. Nothing here
        is kept for a project. What runs in the one before is the orchestrator's
        to ask about (machines_left)."""
        import os
        self.default_zone = default_zone
        self.credentials_file = credentials_file
        if credentials_file:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = credentials_file
        self.project_id = project_id

    @property
    def uses_a_file(self) -> bool:
        """A service account's file is used and not somebody's login, which
        would change nothing then."""
        import os
        return bool(self.credentials_file
                    or os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"))

    def unconfigured_reason(self) -> Optional[str]:
        """No project id means nothing here can work, and the catalog says
        so by being empty (list_instance_types returns [] rather than
        guessing; with a project id it returns the shelf or raises). Said
        in words instead, so a launch that resolves to GCP
        before anyone has set it up refuses with the two steps that fix it
        rather than with an empty list of valid instance types."""
        if not self.project_id:
            return ("Google Cloud is not configured yet: Manifold has no GCP "
                    "project id, so it cannot list or launch anything there. "
                    "Run `gcloud auth application-default login`, then add "
                    "your project id under Settings -> Google Cloud "
                    "Configuration.")
        return None

    # -- SDK plumbing -------------------------------------------------------------

    def _compute(self):
        """The google.cloud.compute_v1 module, imported on first use.

        Lazy for two reasons: boot cost when GCP is unconfigured, and an
        importable error message when the package is missing rather than a
        backend that cannot start."""
        import os
        if self.credentials_file:
            os.environ.setdefault("GOOGLE_APPLICATION_CREDENTIALS",
                                  self.credentials_file)
        try:
            from google.cloud import compute_v1
        except ImportError as exc:
            raise ProviderUnavailable(
                "google-cloud-compute is not installed; run `uv sync` in "
                "backend/ to add it") from exc
        return compute_v1

    async def _read(self, fn):
        """_run for a call that only reads: it may be given up on. Without
        a network the SDK tries again for minutes before it says so."""
        try:
            async with asyncio.timeout(READ_SECONDS):
                return await self._run(fn, in_thread=_in_own_thread)
        except TimeoutError as exc:
            raise ProviderUnreachable(
                f"Google did not answer within {READ_SECONDS:g} seconds."
            ) from exc
        except (ProviderError, _StillAtIt):
            raise
        except Exception as exc:
            # A 503, a broken connection, an API that is not enabled yet. As
            # the library's own error it was a bare "Internal Server Error".
            raise ProviderUnreachable(
                f"Google gave no usable answer: {_in_short(exc)}") from exc

    async def _order(self, what: str, fn):
        """_run for a call that ends, restarts or deletes something. What Google
        says when it refuses goes to whoever asked."""
        try:
            return await self._run(fn)
        except (ProviderError, _StillAtIt):
            raise
        except Exception as exc:
            if _never_sent(exc) or _answer_lost(exc):
                raise ProviderUnreachable(
                    f"Google was asked to {what} and gave no usable answer: "
                    f"{_in_short(exc)}") from exc
            raise ProviderError(
                _forbidden(str(exc), self.project_id)
                or f"Google refused to {what}: {_in_short(exc)}") from exc

    async def _run(self, fn, *, in_thread=asyncio.to_thread):
        """Run one sync SDK call off the event loop, translating auth
        failures into the sentence that fixes them."""
        try:
            answer = await in_thread(fn)
            self.login_needed = False
            return answer
        except (ProviderError, _StillAtIt):
            raise
        except Exception as exc:
            text = str(exc)
            lower = text.lower()
            # Two distinct auth failures, one fix each. Both are NORMAL
            # states (ADC refresh tokens hit Google's reauth window after
            # weeks), so they must read as the one command that fixes them,
            # not as a traceback - this exact wording was hit live at the
            # 2026-08-15 gate when a 21-day-old ADC token expired.
            # One that Google's library would try again (`retryable`) is an
            # outage of their login service, and says nothing of the login.
            if ("reauthentication" in lower
                    or type(exc).__name__ == "RefreshError"
                    and not getattr(exc, "retryable", False)):
                # Set up, and refused: what it runs goes on running.
                if self.uses_a_file:
                    raise ProviderAuthRefused(
                        "Google no longer accepts the credentials file that "
                        "Manifold uses (GOOGLE_APPLICATION_CREDENTIALS). Its "
                        "key may have been deleted, or its account switched "
                        "off. Make a new key for the service account, or sign "
                        "in without a file."
                    ) from exc
                self.login_needed = True
                raise ProviderAuthRefused(
                    "Your Google login on this computer has expired. Run "
                    "`gcloud auth application-default login` to sign in "
                    "again; nothing else needs changing."
                ) from exc
            if "default credentials" in lower or "ADC" in text:
                self.login_needed = True
                raise ProviderUnavailable(
                    "This computer is not signed in to Google. Run `gcloud "
                    "auth application-default login`, which opens Google's page "
                    "in your browser. A computer without one can use the key "
                    "file of a service account: GOOGLE_APPLICATION_CREDENTIALS "
                    "says where it is.") from exc
            if refused := _about_the_project(exc, self.project_id):
                self.login_needed = False       # Google took the login
                raise ProviderAuthRefused(refused) from exc
            raise

    # -- catalog ------------------------------------------------------------------

    async def _accelerator_zones(self) -> Dict[str, List[str]]:
        """accelerator-type id -> zones Google offers it in. ONE aggregated
        call covers the whole shelf."""
        compute = await asyncio.to_thread(self._compute)

        def fetch():
            client = compute.AcceleratorTypesClient()
            out: Dict[str, List[str]] = {}
            # GAPIC does not promote `filter` (or much else) to keywords on
            # aggregated_list: pass the request object. A bare keyword call
            # raised TypeError, which read as a transient provider outage
            # and vetoed connection reaping - caught by the reconcile suite
            # before the gate could pay to find it.
            request = compute.AggregatedListAcceleratorTypesRequest(
                project=self.project_id)
            for zone_path, scoped in client.aggregated_list(request=request):
                if not scoped.accelerator_types:
                    continue
                zone = zone_path.rsplit("/", 1)[-1]
                for acc in scoped.accelerator_types:
                    if acc.deprecated and acc.deprecated.state:
                        continue
                    out.setdefault(acc.name, []).append(zone)
            return out

        return await self._read(fetch)

    async def list_instance_types(self) -> List[CloudInstanceTypeSpec]:
        if not self.project_id:
            return []
        from . import gcp_catalog
        try:
            zones = await self._accelerator_zones()
        except ProviderUnavailable:
            raise
        except Exception as exc:
            # A catalog that could not be READ raises; it is never returned
            # as an empty one. Phase 87 returned [] here, and once Phase
            # 117 put clouds side by side that [] read as "Google answered
            # and offers nothing": provider=all listed GCP as read, with no
            # targets and no outage named. A configured project always
            # yields one spec per shelf entry, so [] could only ever have
            # meant this failure. ProviderUnreachable: the project is set
            # up, and this call (a Google 5xx, a network error, the
            # Compute API not yet enabled) gave no answer. Every caller
            # already turns that into a named 503 or an "unknown".
            logger.warning("GCP catalog unavailable: %s", exc)
            detail = " ".join(str(exc).split())[:300] or "no detail"
            raise ProviderUnreachable(
                f"Could not read the Google Cloud catalog "
                f"({type(exc).__name__}: {detail}). Its GPU types and "
                f"zones are unknown, not empty.") from exc
        return [shelf_spec(entry, gcp_catalog.zones_for(entry, zones))
                for entry in gcp_catalog.SHELF]

    # -- liveness -----------------------------------------------------------------

    def _to_info(self, inst, zone: str) -> CloudInstanceInfo:
        from . import gcp_catalog
        ip = None
        for nic in inst.network_interfaces:
            for ac in nic.access_configs:
                if ac.nat_i_p:
                    ip = ac.nat_i_p
        status = {
            "PROVISIONING": "booting", "STAGING": "booting",
            "RUNNING": "active", "REPAIRING": "booting",
            "STOPPING": "terminated", "SUSPENDING": "terminated",
            "SUSPENDED": "terminated", "TERMINATED": "terminated",
            "STOPPED": "terminated", "DEPROVISIONING": "terminated",
        }.get(inst.status, "booting")
        machine = inst.machine_type.rsplit("/", 1)[-1]
        shelf = next((e for e in gcp_catalog.SHELF
                      if e.machine_type == machine), None)
        return CloudInstanceInfo(
            id=inst.name,
            provider="gcp",
            name=inst.name,
            instance_type=shelf.name if shelf else machine,
            region=zone,
            ip_address=ip,
            status=status,
            created_at=datetime.now(timezone.utc),
            price_cents_per_hour=(
                gcp_catalog.price_in(shelf, gcp_catalog.zone_to_region(zone))
                or shelf.price_cents_per_hour if shelf else 0),
            gpu_description=(gcp_catalog.gpu_description(shelf)
                             if shelf else ""),
            gpu_type=(shelf.gpu_type if shelf else None),
            # Data volumes ATTACHED to this instance (Phase 112), read from
            # Google rather than from a launch row - same meaning the field
            # has always had on Lambda, and the same limit: attached is not
            # mounted. Nothing acts on this destructively (every write to
            # /lambda/nfs/<name> asserts the mount itself), and a launch is
            # not active until its volume is verifiably mounted.
            file_system_names=[d.device_name for d in inst.disks
                               if not d.boot and d.device_name],
            # Google's TERMINATED is a machine that was shut down. A deleted
            # one is not in the answer at all, but it is STOPPING before that.
            turned_off={"TERMINATED": True, "STOPPED": True, "SUSPENDED": True,
                        "STOPPING": None, "SUSPENDING": None,
                        "DEPROVISIONING": None}.get(inst.status, False),
            disk_gb=sum(int(d.disk_size_gb) for d in inst.disks
                        if d.auto_delete) or None,
        )

    async def _find(self, instance_id: str):
        """(instance, zone) for a manifold-labelled instance, else None.
        Aggregated by name so restarts need no zone memory."""
        compute = await asyncio.to_thread(self._compute)

        def fetch():
            client = compute.InstancesClient()
            request = compute.AggregatedListInstancesRequest(
                project=self.project_id, filter=f'name = "{instance_id}"')
            for zone_path, scoped in client.aggregated_list(request=request):
                for inst in (scoped.instances or []):
                    if inst.labels.get(self.LABEL_KEY) == "true":
                        return inst, zone_path.rsplit("/", 1)[-1]
            return None

        return await self._read(fetch)

    async def list_instances(self, *, fresh: bool = False) -> List[CloudInstanceInfo]:
        if not self.project_id:
            return []
        compute = await asyncio.to_thread(self._compute)

        def fetch():
            client = compute.InstancesClient()
            found = []
            request = compute.AggregatedListInstancesRequest(
                project=self.project_id,
                filter=f'labels.{self.LABEL_KEY} = "true"')
            for zone_path, scoped in client.aggregated_list(request=request):
                zone = zone_path.rsplit("/", 1)[-1]
                for inst in (scoped.instances or []):
                    found.append((inst, zone))
            return found

        pairs = await self._read(fetch)
        return [self._to_info(i, z) for i, z in pairs]

    async def get_instance(self, instance_id: str) -> Optional[CloudInstanceInfo]:
        if not self.project_id:
            return None
        pair = await self._find(instance_id)
        return self._to_info(*pair) if pair else None

    async def no_way_in(self) -> str | None:
        """Why Manifold could not log in to a machine of this project, or None
        when nothing is known to be in the way. With OS Login switched on in a
        project, its machines ignore the SSH key a launch gives them: such a
        machine is paid for and never answers (Phase 546)."""
        def ask():
            said = self._compute().ProjectsClient().get(project=self.project_id)
            return {i.key: i.value for i in said.common_instance_metadata.items}

        try:
            metadata = await self._read(ask)
        except ProviderError as exc:    # the launch itself says what is wrong
            logger.info("whether the project uses OS Login is not known: %s", exc)
            return None
        # What Google takes for "on".
        if metadata.get("enable-oslogin", "").strip().lower() not in (
                "true", "yes", "y", "1"):
            return None
        return (f"The project '{self.project_id}' has OS Login switched on. Its "
                f"machines then ignore the SSH key that Manifold logs in with, so "
                f"Manifold could not use a machine that you pay for. Take the "
                f"entry enable-oslogin out of the project's metadata at "
                f"https://console.cloud.google.com/compute/metadata"
                f"?project={self.project_id} or use another project.")

    async def what_is_in_the_way(self) -> str | None:
        """What a person has to change in this project before a machine there is
        of use, or None. For the moment the project is chosen: a closed firewall
        stops no launch, because a machine on a tailnet needs no open port."""
        if closed := await self.no_way_in():
            return closed

        def ask():
            return self._compute().NetworksClient().get_effective_firewalls(
                project=self.project_id, network="default")

        try:
            if _somebody_gets_in(await self._read(ask)):
                return None
        except ProviderAuthRefused as exc:
            return str(exc) if "network called default" in str(exc) else None
        except (ProviderError, ValueError) as exc:
            logger.info("the project's firewall is not known: %s", exc)
            return None
        return (f"The firewall of the project '{self.project_id}' lets nobody "
                f"from the internet reach its machines over SSH, so Manifold could "
                f"not log in. Add a rule for the network default that allows TCP "
                f"port 22 from your address at https://console.cloud.google.com/"
                f"networking/firewalls/add?project={self.project_id} (not needed "
                f"for machines that join your Tailscale network).")

    # -- writes -------------------------------------------------------------------

    async def launch_instance(self, region: str, instance_type: str,
                              ssh_key_names: List[str],
                              filesystem_names: List[str],
                              name: str = "", user_data: str = "") -> str:
        from . import gcp_catalog
        from .base import ProviderCapacityError
        if not self.project_id:
            raise ProviderError(
                "No GCP project configured. Set GCP_PROJECT_ID in .env (and "
                "authenticate with `gcloud auth application-default login`).")
        if len(filesystem_names) > 1:
            # The orchestrator already refuses extra_filesystems on GCP; this
            # is the provider saying the same thing for any caller that got
            # past it. One data volume per instance in v1.
            raise ProviderError(
                f"A GCP launch attaches at most one data volume, and this "
                f"one names {len(filesystem_names)}: "
                f"{', '.join(filesystem_names)}.")
        volume = filesystem_names[0] if filesystem_names else ""
        entry = gcp_catalog.BY_NAME.get(instance_type)
        if entry is None:
            raise ProviderError(
                f"'{instance_type}' is not on the GCP shelf. Types: "
                f"{', '.join(sorted(gcp_catalog.BY_NAME))}")
        if region.count("-") < 2:       # place_for chose one: never guess here
            raise ProviderError(f"'{region}' is not a Google zone.")
        zone = region
        public_key = (self._public_key_fn() if self._public_key_fn else "")
        if not public_key:
            raise ProviderError(
                "No local SSH public key available. GCE takes key material "
                "in instance metadata (not a registered name); ensure "
                "ssh.private_key_path in config.yaml points at a readable "
                "key pair.")
        if closed := await self.no_way_in():
            raise ProviderError(closed)
        compute = await asyncio.to_thread(self._compute)
        called = name or instance_name("manifold")

        def create(image: str):
            inst = compute.Instance()
            inst.name = called
            inst.machine_type = (
                f"zones/{zone}/machineTypes/{entry.machine_type}")
            inst.labels = {self.LABEL_KEY: "true"}
            disk = compute.AttachedDisk()
            disk.boot = True
            disk.auto_delete = True
            disk.initialize_params = compute.AttachedDiskInitializeParams(
                source_image=image, disk_size_gb=BOOT_DISK_GB,
                disk_type=f"zones/{zone}/diskTypes/pd-balanced")
            inst.disks = [disk]
            if volume:
                # THE DATA-LOSS CELL. auto_delete=False is the single field
                # that makes this disk survive the instance: GCE preserves
                # and DETACHES a non-auto-delete disk when the instance is
                # deleted, which is also why terminate needs no provider
                # change and no explicit detach (an explicit pre-delete
                # detach would only open a window where the instance is
                # alive and half-detached). Set explicitly even though
                # proto3's bool default is already False - a field this
                # load-bearing should not be true-by-omission-of-a-mistake.
                #
                # device_name is the volume's name because that is what
                # /dev/disk/by-id/google-<device_name> is built from, and
                # that link - never /dev/sdb, which is enumeration-ordered -
                # is the only device path the format/mount path will touch.
                data = compute.AttachedDisk()
                data.boot = False
                data.auto_delete = False
                data.device_name = volume
                data.mode = "READ_WRITE"
                data.source = f"zones/{zone}/disks/{volume}"
                inst.disks.append(data)
            nic = compute.NetworkInterface()
            nic.access_configs = [compute.AccessConfig(
                name="External NAT", type_="ONE_TO_ONE_NAT")]
            inst.network_interfaces = [nic]
            inst.scheduling = compute.Scheduling(
                on_host_maintenance="TERMINATE", automatic_restart=True)
            if entry.attach_count:
                inst.guest_accelerators = [compute.AcceleratorConfig(
                    accelerator_type=(
                        f"zones/{zone}/acceleratorTypes/{entry.accelerator}"),
                    accelerator_count=entry.attach_count)]
            items = [compute.Items(key="ssh-keys",
                                   value=f"ubuntu:{public_key}")]
            if user_data:
                items.append(compute.Items(key="user-data", value=user_data))
            inst.metadata = compute.Metadata(items=items)
            try:
                op = compute.InstancesClient().insert(
                    project=self.project_id, zone=zone, instance_resource=inst)
            except Exception as exc:
                if _never_sent(exc):
                    raise ProviderUnreachable(
                        "no connection could be made") from exc
                if _answer_lost(exc):
                    raise ProviderCreateUnconfirmed(
                        "Google's answer to the launch did not arrive.",
                        instance_name=called) from exc
                raise
            # Wait the operation out: quota and capacity failures surface on
            # the OPERATION, not the insert call, and returning an id for a
            # machine that will never exist would leave a launch row polling
            # forever.
            _wait_for(op)
            return called

        try:
            for image in self.IMAGES:
                try:
                    return await self._run(lambda: create(image))
                except Exception as exc:
                    # "The resource ... was not found", "The referenced image
                    # resource cannot be found": nothing was made.
                    if (image == self.IMAGES[-1] or image not in str(exc)
                            or "found" not in str(exc)):
                        raise
                    logger.warning("Google has no image %s any more: %s",
                                   image, str(exc)[:200])
        except ProviderError:
            raise
        except _StillAtIt as exc:
            # The name was free, or Google would have refused it: a machine of
            # that name is this one. Its boot is watched from here on.
            with contextlib.suppress(Exception):
                if await self._find(called) is not None:
                    logger.info("%s is not finished (%s), but Google lists it",
                                called, exc)
                    return called
            raise ProviderCreateUnconfirmed(
                f"Google took the launch, and Manifold did not see how it ended "
                f"({str(exc)[:200].rstrip('.')}).",
                instance_name=called) from exc
        except Exception as exc:
            text = str(exc)
            upper = text.upper()
            if "RESOURCE_IN_USE_BY_ANOTHER_RESOURCE" in upper:
                # The race the admission check cannot close: two launches
                # both read users=[] and both asked for the same disk. Named
                # rather than left to the generic tail below, because the
                # generic message ("GCE launch failed: ...") reads like a
                # broken launch path when it is in fact a second instance
                # holding the volume. A PD attaches to one instance at a
                # time; there is nothing to retry until that one is gone.
                raise ProviderError(
                    f"The data volume '{volume}' is already attached to "
                    f"another machine, so this launch could not take it. Such a "
                    f"disk attaches to one machine at a time: end the other one, "
                    f"then launch again.") from exc
            if _is_full(text):
                logger.info("%s is full: %s", zone, text[:300])
                raise ProviderCapacityError(
                    f"Google has no {entry.gpu_type} machine free in {zone} "
                    f"right now.") from exc
            if forbidden := _forbidden(text, self.project_id):
                raise ProviderError(forbidden) from exc
            if _asked_too_often(text):
                raise ProviderTurnedAway(
                    "Google takes only so many requests a minute from one "
                    "project") from exc
            if "QUOTA" in upper:
                raise ProviderError(_no_quota(
                    text, f"another {entry.gpu_type} machine", zone,
                    gcp_catalog.quota_metric(entry), self.project_id)) from exc
            raise ProviderError(f"GCE launch failed: {text[:300]}") from exc

    async def terminate_instance(self, instance_id: str) -> bool:
        if not self.project_id:
            raise ProviderError("No GCP project configured.")
        pair = await self._find(instance_id)
        if pair is None:
            # Idempotent like Lambda's terminate: already gone is success.
            return True
        _inst, zone = pair
        compute = await asyncio.to_thread(self._compute)

        def delete():
            _wait_for(compute.InstancesClient().delete(
                project=self.project_id, zone=zone, instance=instance_id))
            return True

        try:
            return await self._order(f"delete {instance_id}", delete)
        except _StillAtIt as exc:
            pair = await self._find(instance_id)
            if pair is None or pair[0].status == "STOPPING":
                return True         # it goes, and nothing can keep it any more
            raise ProviderUnreachable(
                f"Google took the order to delete {instance_id}, but still "
                f"lists it as {pair[0].status}. Look again in a few minutes: "
                f"until it is gone it costs money.") from exc

    async def restart_instance(self, instance_id: str) -> None:
        if not self.project_id:
            raise ProviderError("No GCP project configured.")
        pair = await self._find(instance_id)
        if pair is None:
            raise ProviderError(f"Google has no machine {instance_id}.")
        _inst, zone = pair
        compute = await asyncio.to_thread(self._compute)

        def reset():
            _wait_for(compute.InstancesClient().reset(
                project=self.project_id, zone=zone, instance=instance_id))

        with contextlib.suppress(_StillAtIt):
            await self._order(f"restart {instance_id}", reset)

    async def ensure_ssh_key(self, public_key: str, name: str) -> str:
        # GCE has no key registry to ensure anything in: material rides
        # per-instance metadata at launch. Accepting the call keeps the
        # orchestrator provider-agnostic.
        return name

    # -- volumes (Phase 112) --------------------------------------------------------

    @staticmethod
    def _disk_dict(disk, zone: str) -> Dict:
        """One GCE disk, reduced to the facts Manifold reads.

        `users` is the whole attachment story and it comes from Google, not
        from SQLite: a row saying "attached to X" drifts the moment X is
        deleted outside Manifold, and a stale row would refuse a launch that
        is perfectly fine. Instance URLs are reduced to bare names because
        that is the id every other surface here uses.
        """
        return {
            "name": disk.name,
            "zone": zone,
            "size_gb": int(disk.size_gb or 0),
            "users": [u.rsplit("/", 1)[-1] for u in (disk.users or [])],
            "status": disk.status,
            "disk_type": (disk.type_ or "").rsplit("/", 1)[-1],
        }

    async def list_volumes(self) -> List[Dict]:
        """Every manifold-labelled disk in the project, ASKED OF GOOGLE.

        Deliberately not sourced from SQLite: a disk bills for its
        provisioned size whether it is attached to anything or not, so a
        list built from a local database would let a disk bill invisibly
        forever if that database were ever lost. SQLite is the overlay
        (created_at, formatted_at), never the source of truth.
        """
        if not self.project_id:
            return []
        compute = await asyncio.to_thread(self._compute)

        def fetch():
            client = compute.DisksClient()
            found = []
            request = compute.AggregatedListDisksRequest(
                project=self.project_id,
                filter=f'labels.{self.LABEL_KEY} = "true"')
            for zone_path, scoped in client.aggregated_list(request=request):
                zone = zone_path.rsplit("/", 1)[-1]
                for disk in (scoped.disks or []):
                    found.append((disk, zone))
            return found

        pairs = await self._read(fetch)
        return [self._disk_dict(d, z) for d, z in pairs]

    async def find_volume(self, name: str) -> Optional[Dict]:
        """One manifold-labelled disk by name, or None.

        Aggregated by name rather than fetched from a remembered zone, for
        the same reason instances are: the caller then learns the disk's
        REAL zone and can say "that volume lives in us-central1-b" instead
        of "no such volume", which is the difference between a fix and a
        dead end.
        """
        if not self.project_id:
            return None
        compute = await asyncio.to_thread(self._compute)

        def fetch():
            client = compute.DisksClient()
            request = compute.AggregatedListDisksRequest(
                project=self.project_id, filter=f'name = "{name}"')
            for zone_path, scoped in client.aggregated_list(request=request):
                for disk in (scoped.disks or []):
                    if disk.labels.get(self.LABEL_KEY) == "true":
                        return disk, zone_path.rsplit("/", 1)[-1]
            return None

        pair = await self._read(fetch)
        return self._disk_dict(*pair) if pair else None

    async def create_volume(self, *, name: str, zone: str,
                            size_gb: int) -> Dict:
        """Create a labelled pd-balanced disk and wait the operation out.

        Labelled manifold=true for the same reason instances are: Manifold
        must only ever see, list or delete disks it created. A user's own
        unrelated disk in the same project stays invisible here, and DELETE
        can never name one.
        """
        if not self.project_id:
            raise ProviderError("No GCP project configured.")
        compute = await asyncio.to_thread(self._compute)

        def create():
            disk = compute.Disk()
            disk.name = name
            disk.size_gb = size_gb
            disk.type_ = f"zones/{zone}/diskTypes/pd-balanced"
            disk.labels = {self.LABEL_KEY: "true"}
            op = compute.DisksClient().insert(
                project=self.project_id, zone=zone, disk_resource=disk)
            # Same reason the instance insert waits: a name returned for a
            # disk that will never exist would be admitted by the launch
            # path minutes later.
            _wait_for(op)
            return True

        try:
            await self._run(create)
        except ProviderError:
            raise
        except _StillAtIt as exc:       # looked for below
            logger.info("the disk %s was not seen to be finished: %s", name, exc)
        except Exception as exc:
            text = str(exc)
            if _answer_lost(exc) and not _never_sent(exc):
                raise ProviderUnreachable(
                    f"Google's answer did not arrive, so whether the disk "
                    f"'{name}' was made is not known. Look at your volumes "
                    f"before you create it again.") from exc
            if "already exists" in text.lower():
                raise ProviderError(
                    f"A disk named '{name}' already exists in this project. "
                    f"Disk names are unique per zone; pick another name."
                ) from exc
            if "QUOTA" in text.upper() and not _asked_too_often(text):
                raise ProviderError(_no_quota(
                    text, f"another disk of {size_gb} GB", zone, "SSD_TOTAL_GB",
                    self.project_id)) from exc
            raise ProviderError(
                _forbidden(text, self.project_id)
                or f"Creating the volume failed: {text[:300]}") from exc
        created = await self.find_volume(name)
        if created is None:
            # The insert operation succeeded and the disk is not listable:
            # say that, rather than fabricating the record we expected.
            raise ProviderUnreachable(
                f"Google accepted the disk '{name}' but it is not listable "
                f"yet, so Manifold cannot confirm what was created. Check "
                f"the Google Cloud console before creating it again.")
        return created

    async def delete_volume(self, name: str, *, zone: str) -> bool:
        if not self.project_id:
            raise ProviderError("No GCP project configured.")
        compute = await asyncio.to_thread(self._compute)

        def delete():
            _wait_for(compute.DisksClient().delete(
                project=self.project_id, zone=zone, disk=name))
            return True

        try:
            return await self._order(f"delete the disk {name}", delete)
        except _StillAtIt as exc:
            if await self.find_volume(name) is None:
                return True
            raise ProviderUnreachable(
                f"Google took the order to delete the disk {name}, but still "
                f"lists it. Look again in a few minutes.") from exc

    # -- quota --------------------------------------------------------------------

    async def gpu_quota(self, region: str) -> List[Dict]:
        """GPU-relevant quota rows for one region plus the global GPU cap.

        This is the number that actually gates a first launch - fresh
        projects hold zero of every GPU metric - so the launch form shows
        it BEFORE the click instead of letting the operation fail after.
        """
        if not self.project_id:
            return []
        compute = await asyncio.to_thread(self._compute)

        def fetch():
            rows = []
            project = compute.ProjectsClient().get(project=self.project_id)
            for q in project.quotas:
                if "GPU" in q.metric:
                    rows.append({"metric": q.metric, "limit": q.limit,
                                 "usage": q.usage, "scope": "global"})
            reg = compute.RegionsClient().get(
                project=self.project_id, region=region)
            for q in reg.quotas:
                if "GPU" in q.metric:
                    rows.append({"metric": q.metric, "limit": q.limit,
                                 "usage": q.usage, "scope": region})
            return rows

        return await self._read(fetch)
