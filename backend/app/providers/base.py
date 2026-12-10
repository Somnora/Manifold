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

class CloudInstanceTypeSpec(BaseModel):
    name: str
    description: str
    vcpus: int
    ram_gb: int
    gpus: int
    gpu_type: Optional[str] = None
    gpu_ram_gb: int
    price_cents_per_hour: int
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
        return self.status in ("booting", "active", "unhealthy")

class CloudProvider(ABC):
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
    async def ensure_ssh_key(self, public_key: str, name: str) -> str:
        pass
