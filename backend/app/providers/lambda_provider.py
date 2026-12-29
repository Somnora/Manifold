from typing import List, Optional
from datetime import datetime, timezone
from app.lambda_api import LambdaAPIError, LambdaClient, UnconfiguredLambdaClient
from app.providers.base import (CloudInstanceInfo, CloudInstanceTypeSpec,
                                CloudProvider, ProviderUnreachable)

class LambdaProvider(CloudProvider):
    def __init__(self, client: LambdaClient):
        self.client = client

    def unconfigured_reason(self) -> Optional[str]:
        """Without a key it answered like a cloud that is down, and every
        launch at Google noted that its spend there could not be counted."""
        client = getattr(self.client, "inner", self.client)
        return client.REASON if isinstance(client, UnconfiguredLambdaClient) else None

    async def list_instance_types(self) -> List[CloudInstanceTypeSpec]:
        types = await self.client.list_instance_types()
        specs = []
        for name, info in types.items():
            specs.append(
                CloudInstanceTypeSpec(
                    name=info.name,
                    description=info.description,
                    vcpus=info.specs.get("vcpus", 0),
                    ram_gb=info.specs.get("memory_gib", 0),
                    gpus=info.specs.get("gpus", 0),
                    gpu_type=info.gpu_description,
                    gpu_ram_gb=0, # Not provided strictly by API
                    disk_gb=info.specs.get("storage_gib") or None,
                    price_cents_per_hour=info.price_cents_per_hour,
                    # Lambda's catalog is a capacity reading: the API field
                    # is regions_with_capacity_available.
                    regions_available=info.regions_with_capacity,
                    reports_capacity=True,
                )
            )
        return specs

    async def list_instances(self, *, fresh: bool = False) -> List[CloudInstanceInfo]:
        instances = await self.client.list_instances(fresh=fresh)
        return [
            CloudInstanceInfo(
                id=i.id,
                provider="lambda",
                name=i.name,
                instance_type=i.instance_type,
                region=i.region,
                ip_address=i.ip,
                status=i.status,
                created_at=datetime.now(timezone.utc), # mock created at for lambda since it's not in InstanceInfo
                price_cents_per_hour=i.hourly_rate_cents,
                gpu_description=i.gpu_description,
                file_system_names=i.file_system_names,
                filesystem=i.filesystem,
            ) for i in instances
        ]

    async def get_instance(self, instance_id: str) -> Optional[CloudInstanceInfo]:
        """None means that Lambda said there is no such machine, and nothing
        else. Whoever waits for a boot writes the machine off on it. Every
        other failure used to be None too, so one lost answer in a boot of up to
        40 minutes closed the launch while the machine went on billing."""
        try:
            i = await self.client.get_instance(instance_id)
        except LambdaAPIError as exc:
            if exc.status == 404:
                return None
            # A 5xx, a rate limit, a key that is refused right now: nothing was
            # said about the machine.
            raise ProviderUnreachable(f"Lambda API: {exc.message}") from exc
        except ProviderUnreachable:
            raise
        except Exception as exc:        # an answer in a shape nobody expected
            raise ProviderUnreachable(
                f"Lambda's answer about the machine could not be used "
                f"({type(exc).__name__}).") from exc
        return CloudInstanceInfo(
            id=i.id,
            provider="lambda",
            name=i.name,
            instance_type=i.instance_type,
            region=i.region,
            ip_address=i.ip,
            status=i.status,
            created_at=datetime.now(timezone.utc),
            price_cents_per_hour=i.hourly_rate_cents,
            gpu_description=i.gpu_description,
            file_system_names=i.file_system_names,
            filesystem=i.filesystem,
        )

    async def launch_instance(self, region: str, instance_type: str, ssh_key_names: List[str], filesystem_names: List[str], name: str = "", user_data: str = "") -> str:
        return await self.client.launch_instance(
            instance_type=instance_type,
            region=region,
            ssh_key_names=ssh_key_names,
            filesystem_names=filesystem_names,
            name=name,
            user_data=user_data,
        )

    async def terminate_instance(self, instance_id: str) -> bool:
        await self.client.terminate_instance(instance_id)
        return True

    async def restart_instance(self, instance_id: str) -> None:
        await self.client.restart_instance(instance_id)

    async def ensure_ssh_key(self, public_key: str, name: str) -> str:
        # Lambda API does not currently support creating SSH keys
        # For Lambda we just require the user to configure an existing one
        keys = await self.client.list_ssh_keys()
        for k in keys:
            if k.name == name:
                return k.name
        if keys:
            return keys[0].name
        return name
