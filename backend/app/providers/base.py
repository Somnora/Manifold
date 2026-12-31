from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any
from pydantic import BaseModel
from datetime import datetime

class ProviderError(Exception):
    """A cloud provider could not satisfy a request.

    Typed so callers (routes, orchestrator sweeps) can catch it cleanly
    instead of letting a bare NotImplementedError escape and take down an
    unrelated code path. Used for explicit, not-yet-supported user actions
    like launching on a provider whose API isn't wired up yet.
    """
    pass

# The clouds as the pages write them (dashboard/lib/format.ts).
CLOUD_NAMES = {"lambda": "Lambda AI", "gcp": "Google Cloud", "shadeform": "Shadeform"}


def cloud_name(provider: str) -> str:
    """What a sentence for a person calls a cloud (Phase 550)."""
    return CLOUD_NAMES.get(provider, provider)


class ProviderCapacityError(ProviderError):
    """The provider has no capacity for this request RIGHT NOW.

    Transient by definition, so the launch retry loop treats it exactly
    like Lambda's insufficient-capacity error: back off and try again.
    Quota exhaustion is NOT this class - quota does not come back on its
    own, so it raises plain ProviderError with the fix in the message.
    """


class ProviderUnavailable(ProviderError):
    """A provider could not be READ, so its silence proves nothing.

    The distinction this type exists to make: "I listed your account and it
    is empty" and "I could not list your account" are the same empty list,
    and code that cannot tell them apart draws the wrong conclusion from the
    second. The reconcile sweep closes launch rows whose instance is missing
    from the live listing, so an unavailable provider returning [] would
    write off every row it owns as gone.

    Read paths that cannot answer raise this instead. Sweeps catch it per
    provider, log at debug, and mark that provider as NOT listed — its rows
    are left alone while every other provider still reconciles normally.
    """
    pass


class ProviderUnreachable(ProviderUnavailable):
    """A provider that IS set up gave no usable answer to this one call:
    a timeout, a 5xx, a body that could not be decoded (Phase 117).

    A subclass, so every caller that already handles ProviderUnavailable
    (the launch guards, adoption, the catalog routes) treats it the same
    way: nothing was read, so nothing is concluded.

    The one place that tells the two apart is the reconcile sweep. A plain
    ProviderUnavailable there means "this provider is not set up" (no key),
    which the sweep takes as "it runs nothing of ours" and stops waiting
    on it. That is wrong for a provider that IS set up and merely gave no
    answer this time: it may well be running one of our boxes, so it has
    to keep blocking conclusions until it answers. Raise this class
    whenever the provider is set up, and the plain one only when it is not.
    """
    pass


class ProviderAuthRefused(ProviderUnreachable):
    """A provider that IS set up refused its own credentials: a key that
    was revoked, rotated or mistyped (HTTP 401/403).

    A subclass of ProviderUnreachable on purpose. Revoking a key stops no
    machine: a box launched or adopted with the old key keeps running and
    billing, so the reconcile sweep must not read the refusal as "it runs
    nothing of ours" and write that box off as gone. It blocks conclusions
    exactly like an outage until a working key lets the provider answer.

    Its own class only so a caller validating a NEW key can say "this key
    was refused" instead of "could not reach the provider".
    """
    pass

class ProviderTurnedAway(ProviderError):
    """The provider was asked too often and refused this one order for that
    alone. Nothing was started, and the same order can be sent again soon."""
    pass

class ProviderCreateUnconfirmed(ProviderError):
    """A create call whose outcome nobody can tell: it may have started a
    billable machine, or it may not (Phase 117 review).

    Raised only by launch_instance, and only when the adapter could not
    find out itself: the create timed out, failed on the provider's side,
    or was accepted with an answer that cannot be read, and the follow-up
    look for the machine failed or did not show it yet. Every OTHER
    ProviderError from launch_instance means nothing was started.

    instance_name is the name such a machine would carry. The launch
    records it, and the reconcile sweep looks for a machine of that name
    once the provider answers again: found, it becomes this launch's
    machine; still absent after a grace period, nothing was started.
    Until then the launch counts as one whose machine may be up, so an
    autowake alias does not launch a second one on top of it.
    """

    def __init__(self, message: str, *, instance_name: str):
        super().__init__(message)
        self.instance_name = instance_name


class CloudInstanceTypeSpec(BaseModel):
    name: str
    description: str
    vcpus: int
    ram_gb: int
    gpus: int
    gpu_type: Optional[str] = None
    gpu_ram_gb: int
    # The machine's own disk, without a filesystem. None = not known.
    disk_gb: Optional[int] = None
    # The CUDA that the GPU driver of its system image came out with (12.8 is
    # driver 570). None = not known, or Manifold puts the newest driver in.
    driver_cuda: Optional[float] = None
    price_cents_per_hour: int
    # Where the price is known to be another one, or known at all: region (as
    # in regions_available) to cents. Empty: one price for every region.
    prices_by_region: Dict[str, int] = {}
    # Where this cloud's catalog lists the type. What the list MEANS is the
    # cloud's own, and reports_capacity says which:
    #   True   the catalog reports LIVE CAPACITY, so a region in this list
    #          has a machine to give right now and one missing from it does
    #          not (Lambda's regions_with_capacity_available).
    #   False  the list is where the type is SOLD. Whether a region has
    #          stock is unknown until a launch asks (GCP lists the zones an
    #          accelerator exists in, and stockouts there are routine).
    # False is the default on purpose: a provider claims capacity knowledge
    # only by saying so. Reading "sold here" as "in stock here" made GCP
    # capacity watches report a match on their first poll and parked GCP
    # jobs with "no capacity" that nobody had observed.
    regions_available: List[str]
    reports_capacity: bool = False

    def price_in(self, region: str) -> int:
        """Cents an hour in this region. A launch counts this one: for the
        budget, for policy.yaml and in its row (Phase 362)."""
        return self.prices_by_region.get(region, self.price_cents_per_hour)

    @property
    def regions_with_capacity(self) -> Optional[List[str]]:
        """Regions with capacity right now, or None when this cloud does
        not report capacity. None is "unknown", never "nowhere": do not
        turn it into an empty list."""
        if not self.reports_capacity:
            return None
        return list(self.regions_available)

    def capacity_in(self, region: str) -> Optional[bool]:
        """Does the catalog report capacity for this type in `region`?
        True / False only from a cloud that reports capacity; None when it
        does not, and the only way to find out is to launch."""
        if not self.reports_capacity:
            return None
        return region in self.regions_available

def price_note(specs) -> Dict[str, str]:
    """For a list with one price for each type: that some regions ask more."""
    most = max((cents / spec.price_cents_per_hour for spec in specs
                for cents in spec.prices_by_region.values()), default=1)
    return {} if most <= 1 else {"price_note": (
        f"usd_per_hour is the price in this cloud's cheap regions. Others cost up "
        f"to {most:.1f} times as much, and a launch counts the price of its own")}


class CloudInstanceInfo(BaseModel):
    id: str
    provider: str
    name: str
    instance_type: str
    region: str
    ip_address: Optional[str] = None
    status: str
    created_at: datetime
    price_cents_per_hour: int
    ssh_key_name: Optional[str] = None
    gpu_description: str = ""
    gpu_type: Optional[str] = None
    file_system_names: List[str] = []
    # As in lambda_api.InstanceInfo. None: the cloud does not mount by itself.
    filesystem: Optional[str] = None
    # How to log in to THIS instance, when the cloud says (Phase 117).
    # Dial-target data only: the connection layer reads these to choose
    # the SSH user and port, and nothing else may branch on them.
    #   None = the cloud did not say. The dial then uses the configured
    #          default (ssh.username in config.yaml, port 22). Never fill
    #          in a guess here: a provider that does not know leaves None.
    # Lambda and GCP never set them, so their dial is unchanged.
    ssh_user: Optional[str] = None
    ssh_port: Optional[int] = None
    # The cloud's own free-text note on the status above (for example why
    # a creation failed). None when it gave none. For people to read; no
    # code may parse it.
    status_detail: Optional[str] = None
    # Turned off and not deleted, which Google does with a machine that was
    # shut down. `status` is "terminated", because nothing runs there, but its
    # disks are kept with the files on them, and they cost money. None: it is
    # going down now, and the cloud does not say whether to be off or deleted.
    turned_off: Optional[bool] = False
    # GB of the disks that go when the machine is deleted. None: not known.
    disk_gb: Optional[int] = None

    @property
    def filesystem_names(self) -> List[str]:
        return self.file_system_names

    @property
    def ip(self) -> Optional[str]:
        return self.ip_address

    @property
    def hourly_rate_cents(self) -> int:
        return self.price_cents_per_hour

    @property
    def is_running(self) -> bool:
        # "unknown" is a status the cloud reported that this code does not
        # recognise (Phase 117). It counts as running: the spend guards
        # read this property, and "not running" is the one wrong answer
        # that lets a launch through on top of a machine that is billing.
        return self.status in ("booting", "active", "unhealthy", "unknown")

class CloudProvider(ABC):
    # The user this cloud's images log in as, when it is not the configured
    # default (Phase 117). The launch pipeline hands it to
    # cloud_init.build_user_data so the boot script sets up the right
    # account. None = the configured default ("ubuntu"), which is what
    # Lambda and GCP images use.
    boot_login_user: Optional[str] = None

    # Can a launch on this cloud attach persistent storage the way a Lambda
    # filesystem or a GCP data volume attaches? False means scratch-only:
    # everything on the box is ephemeral, and saying otherwise would be
    # faking persistence.
    filesystem_supported: bool = True

    # Does cloud-init run Manifold's boot script on this cloud? True on
    # Lambda and GCP, where the script is user-data. Then cloud-init's own
    # "boot finished" file means the script has stopped, and the
    # provisioning gate may use it as its fallback ("our marker is absent
    # but the script is over": promote with a warning). False where the
    # cloud runs the script some other way (Shadeform's own startup
    # service): there the image's cloud-init finishes on its own schedule,
    # says nothing about the script, and only Manifold's marker counts.
    boot_script_via_cloud_init: bool = True

    # Is an instance's id on this cloud its NAME? False where the cloud
    # issues the id itself and never issues it twice (Lambda, Shadeform):
    # a launch row with that id is that machine's launch for good. True on
    # GCP, where the id Manifold keeps is the instance name and GCE takes
    # a name again once the instance that had it is deleted. There a row
    # that was seen to END still carries the id of whatever is created
    # under that name next, so "a launch row has this id" is not "this
    # machine belongs to that launch" (Phase 117 review, round four: an
    # ended row hid a lost create's running machine from the sweep that
    # looks for it). Read by the orchestrator's unconfirmed-create lookup
    # and by its sweep, which takes no recorded end back there.
    instance_id_is_name: bool = False

    def place_for(self, region: str, spec: CloudInstanceTypeSpec) -> str:
        """Where a machine is made for a launch that says `region`. There, by
        default. Raises ProviderError when this cloud has no such place for
        `spec`, in words for whoever asked."""
        return region

    def create_name(self, name: str) -> str:
        """The instance name ONE create call sends for a launch named
        `name`. Unchanged by default (Lambda).

        The launch pipeline asks once per create, BEFORE the call, and
        uses the answer three ways (Phase 117 review, round three): it is
        the name passed to launch_instance; it is the boot script's
        hostname, which a tailscale box joins the tailnet under while
        Manifold dials the instance's reported name; and it is recorded on
        the launch row before the call, so a create whose answer never
        arrives (a lost reply, a backend restart mid-call) can still be
        looked up by the name its machine would carry.

        A provider that sends a different name than it is given (Shadeform
        and Google: made to fit their rules, and unique per create) overrides
        this and then sends exactly the name it handed out here.
        """
        return name

    def unconfigured_reason(self) -> Optional[str]:
        """Why this provider cannot launch anything yet, in the words that
        fix it - or None when it is ready to be used.

        Not abstract, and None by default: a provider that needs no local
        setup inherits it and says nothing. It exists because an
        unconfigured provider's catalog is legitimately EMPTY, and an empty
        catalog turns "you have not set up Google Cloud yet" into "Unknown
        instance type 'g2-standard-4'. Valid types: " - a message that
        sends the reader looking for a typo that is not there. The launch
        path asks this BEFORE it reads a catalog, so the refusal names the
        real reason and the command that clears it.
        """
        return None

    @abstractmethod
    async def list_instance_types(self) -> List[CloudInstanceTypeSpec]:
        pass

    @abstractmethod
    async def list_instances(self, *, fresh: bool = False) -> List[CloudInstanceInfo]:
        # fresh=True must bypass any client-side cache: spend guards call
        # this and must never decide on a stale snapshot. Providers that
        # always fetch live data may simply ignore the flag.
        pass

    @abstractmethod
    async def get_instance(self, instance_id: str) -> Optional[CloudInstanceInfo]:
        pass

    @abstractmethod
    async def launch_instance(self, region: str, instance_type: str, ssh_key_names: List[str], filesystem_names: List[str], name: str = "", user_data: str = "") -> str:
        pass

    @abstractmethod
    async def terminate_instance(self, instance_id: str) -> bool:
        pass

    @abstractmethod
    async def restart_instance(self, instance_id: str) -> None:
        """Switch a running machine off and on, with its disk. Returns when
        the cloud has taken it, not when the machine is back."""

    @abstractmethod
    async def ensure_ssh_key(self, public_key: str, name: str) -> str:
        pass
