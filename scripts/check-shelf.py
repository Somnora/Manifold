#!/usr/bin/env python3
"""Does every model on the Jobs page's shelves still start with one click?

app/model_catalog.py promises that: no token, and it fits the card that it is
listed under. Nobody noticed when that stopped being true. This script asks
HuggingFace about each model and lets our own planner judge it, at the context
that the preset fills in. Of the models for this computer it looks whether the file is
there, as large as we say, and leaves room for a conversation (Phase 587).

Reads public model pages, never weights. Costs nothing.

    cd backend && uv run python ../scripts/check-shelf.py
"""

import asyncio
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parent.parent / "backend"))

from app.hf_lookup import inspect_model  # noqa: E402
from app.model_catalog import LOCAL_PRESETS, STUDENT_PRESETS, presets  # noqa: E402
from app.model_compiler import (  # noqa: E402
    HardwareOption, PlanRequest, compile_serving_plan, engine_has)

# Each tier as Lambda sells it: machine, cards, memory a card, generation, RAM.
TIERS = {
    "A10 24GB": ("gpu_1x_a10", 1, 24.0, "ampere", 200),
    "A100 40GB": ("gpu_1x_a100", 1, 40.0, "ampere", 200),
    "H100 80GB": ("gpu_1x_h100_pcie", 1, 80.0, "hopper", 200),
    "8x H100 640GB": ("gpu_8x_h100_sxm5", 8, 80.0, "hopper", 1800),
    "8x B200 1.4TB": ("gpu_8x_b200_sxm6", 8, 180.0, "blackwell", 2900),
}
DEFAULT_CONTEXT = 32768     # vllm-serve's own, and sglang-serve's
LENT = 0.7                  # what a Mac lends to a model of its memory, at most


def what_is_wrong(preset: dict, model: dict, serves: str | None) -> list[str]:
    if model["refused"]:        # gone, private or gated
        return [f"is not given without a token: {model['refused']}"]
    if not model["reachable"]:
        raise OSError(model["error"])
    if not serves:
        return []
    wrong = []
    name, gpus, vram, arch, ram = TIERS[preset["tier"]]
    context = preset["parameters"].get("max_context", DEFAULT_CONTEXT)
    plan = compile_serving_plan(
        model, PlanRequest(model_id=preset["model_id"], engine_preference=serves,
                           target_context=context),
        [HardwareOption(kind="launch", provider="lambda", instance_type=name, gpus=gpus,
                        vram_per_gpu_gb=vram, gpu_arch=arch, price_usd_per_hour=1.0,
                        capacity="available", ram_gb=ram)], require_fit=False)
    card = plan["candidates"][0]
    if card["verdict"] not in ("fits", "tight"):
        wrong.append(f"does not fit {name}: {card['verdict']}")
    elif card["context_lowered_from"]:
        wrong.append(f"holds {card['context']} tokens on {name}, not {context}")
    if serves != "llamacpp" and not engine_has(serves, model["model_type"]):
        wrong.append(f"is not in {serves}")
    if card["blocked"]:
        wrong.append(card["blocked"])
    if serves == "llamacpp" and plan["parameters"]["model"] != preset["model_id"]:
        wrong.append(f"is not in the repo: {plan['parameters']['model']} would be taken")
    if serves != "llamacpp" and plan["requires_remote_code"] is not False:
        wrong.append("may need the code from its repo")
    if preset["parameters"].get("tensor_parallel", 1) != gpus:
        wrong.append(f"does not use the {gpus} cards of its tier")
    return wrong


def what_is_wrong_here(preset: dict, model: dict) -> list[str]:
    """The same for a model that runs on this computer."""
    if model["refused"]:
        return [f"is not given without a token: {model['refused']}"]
    if not model["reachable"]:
        raise OSError(model["error"])
    size = model["weights_gb"]
    if preset["engine"] == "llamacpp":
        tag = preset["model"].split(":")[1]
        file = next((f for f in model["gguf_files"] if f["tag"] == tag), None)
        if file is None:
            return [f"has no file {tag}"]
        size = file["size_gb"] + (file["projector"] or {}).get("size_gb", 0)
    if abs(size - preset["size_gb"]) > 0.1:
        return [f"is {size:.1f} GB, not {preset['size_gb']}"]
    if size * 1.08 > preset["memory_gb"] * 1.0737 * LENT:
        return [f"leaves no room for a conversation in {preset['memory_gb']} GB"]
    return []


async def main() -> int:
    shelf = [(p, engine) for engine in ("vllm", "sglang", "llamacpp") for p in presets(engine)]
    shelf += [(p, None) for p in STUDENT_PRESETS]
    shelf += [({**p, "model_id": p["model"].split(":")[0], "tier": "this computer"}, "here")
              for p in LOCAL_PRESETS]
    failed = unread = 0
    for preset, serves in shelf:
        try:
            model = await inspect_model(preset["model_id"])
            wrong = (what_is_wrong_here(preset, model) if serves == "here"
                     else what_is_wrong(preset, model, serves))
        except OSError as exc:
            unread += 1
            print(f"      {preset['model_id']} could not be read: {exc}")
            continue
        failed += bool(wrong)
        for reason in wrong:
            print(f"FAIL  {preset['model_id']} ({preset['tier']}) {reason}")
    if unread > 3:
        failed += 1
        print("FAIL  too many could not be read to say anything")
    print(f"{len(shelf)} models on the shelves, {unread} could not be read")
    print("all checks passed" if not failed else f"{failed} checks failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
