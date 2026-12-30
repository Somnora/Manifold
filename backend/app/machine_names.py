"""Pure: what Manifold calls a machine that nobody gave a name.

Its card said "manifold-a9ee8bdacbe7", the name it has at the cloud, and the
bell "gpu_1x_a10". It is "a10-1" now, and the next one "a10-2" (Phase 539). At
the cloud the name stays: a launch whose answer got lost is found by it.
"""
import re


def gpu_of(kind) -> str:
    """"8x A100" of a type in a cloud's list, Lambda's own or a provider's."""
    count = getattr(kind, "gpus", None) or (getattr(kind, "specs", None) or {}).get("gpus")
    model = getattr(kind, "gpu_type", None) or getattr(kind, "gpu_description", None) or ""
    return f"{count or 1}x {model}" if model else ""


def short_gpu(description: str, instance_type: str) -> str:
    """"A10 (24 GB PCIe)" is a10; eight of them (gpu_8x_a10) are 8xa10."""
    if instance_type.startswith("cpu_"):
        return "cpu"
    count = re.match(r"\s*(\d+)x\s", description) or re.match(r"gpu_(\d+)x_", instance_type)
    model = re.sub(r"^\s*\d+x\s+|\(.*|\b(nvidia|tesla|quadro)\b", "", description, flags=re.I)
    model = re.sub(r"[^a-z0-9]", "", model.lower())
    if not model:
        # Lambda names the GPU in the type: gpu_1x_a100_sxm4.
        named = re.match(r"gpu_\d+x_([a-z0-9]+)", instance_type)
        model = named[1] if named else "machine"
    return f"{count[1]}x{model}" if count and int(count[1]) > 1 else model


def next_name(short: str, taken) -> str:
    """The number after the highest there was: a name in yesterday's bell never
    means today's machine."""
    numbers = [int(found[1]) for name in taken
               if (found := re.fullmatch(re.escape(short) + r"-(\d+)", name or ""))]
    return f"{short}-{max(numbers, default=0) + 1}"
