"""Cross-cloud smart placement (Phase 117): the pure half.

GET /launch-options?provider=all and POST /models/plan with provider "all"
read every configured cloud and answer with one ranked list. This module
holds the parts of that with no I/O: how a target is labelled for storage,
how the merged rows are ordered, and the sentences that explain a label.
The reading (in parallel, one cloud's outage never failing the others)
lives in main.py next to the routes; every guard stays in the orchestrator.
Nothing here launches, queues or writes anything.

Ranking, in this order:
  1. model fit, when a model was named. The verdict comes from Phase 115's
     model_compiler (fit_rank); none of its arithmetic is repeated here.
  2. persistent storage, when the caller asked for it: co-located with a
     filesystem that holds data, then with an empty one, then a cloud whose
     volumes this list cannot see, then scratch-only.
  3. lowest hourly price.
A machine without a GPU (`gpus: 0`) comes after all the others.
A target that policy.yaml or the hourly spend limit would refuse is not in
the ranked list at all. It is returned separately with the reason, so
nothing can pick it by taking the first row.
"""
from __future__ import annotations

from .model_compiler import fit_rank

# The opt-in value of ?provider= that asks for every cloud. Not a provider
# name: launch routes refuse it like any other unregistered name.
ALL_PROVIDERS = "all"

# What a launch of this target can attach.
STORAGE_PERSISTENT = "persistent"   # a named filesystem lives in its region
STORAGE_SCRATCH = "scratch"         # nothing persistent can attach there
STORAGE_UNKNOWN = "unknown"         # the cloud has volumes this list cannot see

_STORAGE_RANK = {STORAGE_PERSISTENT: 0, STORAGE_UNKNOWN: 1, STORAGE_SCRATCH: 2}

# A row the compiler gave no verdict for (a machine with no GPU) sorts
# after every row it did judge.
_NO_VERDICT = (9, 9)


def row_storage(*, filesystem: str | None, lists_filesystems: bool,
                filesystem_supported: bool) -> str:
    """The storage label for one target row.

    lists_filesystems: this cloud's filesystems are in the target list
    (Lambda), so a row with none really has none in its region.
    filesystem_supported: the provider's own attribute (False = the cloud
    has no persistent storage in Manifold at all)."""
    if filesystem:
        return STORAGE_PERSISTENT
    if lists_filesystems or not filesystem_supported:
        return STORAGE_SCRATCH
    return STORAGE_UNKNOWN


def storage_note(provider: str, *, lists_filesystems: bool,
                 filesystem_supported: bool) -> str:
    """One sentence on what this cloud's storage labels mean, or "" when
    the labels need no explaining (a cloud whose filesystems are listed)."""
    if lists_filesystems:
        return ""
    if not filesystem_supported:
        return (f"{provider} has no persistent storage in Manifold: every "
                f"launch there is scratch-only, and files on the instance "
                f"are gone at termination unless they are synced first.")
    return (f"{provider} has persistent volumes, but they are not listed "
            f"in these targets, so each one says storage \"unknown\". Read "
            f"GET /volumes (list_volumes) and pass the volume name on the "
            f"launch yourself.")


def target_rank(row: dict, *, by_fit: bool, persistent: bool) -> tuple:
    """Sort key for one launchable target, lower first. row["_fit"] is the
    compiler's candidate for the row's machine type, when a model was
    named (None when the compiler did not judge that type)."""
    key: list = [row.get("gpus") == 0]
    if by_fit:
        candidate = row.get("_fit")
        key.append(fit_rank(candidate) if candidate else _NO_VERDICT)
    if persistent:
        used = row.get("filesystem_bytes_used")
        key.append((_STORAGE_RANK.get(row["storage"], 2),
                    # Among co-located rows, existing data before empty.
                    0 if used else 1))
    key.append((row["price_usd_per_hour"], row["provider"],
                row["instance_type"], row["region"]))
    return tuple(key)


def rank_targets(rows: list[dict], *, by_fit: bool, persistent: bool
                 ) -> tuple[list[dict], list[dict]]:
    """(launchable targets ranked best first, refused targets).

    A row carrying a non-empty "blocked" reason is refused: it goes in the
    second list, cheapest first, and never in the first. The private
    "_fit" key is removed from every row on the way out."""
    order = sorted(rows, key=lambda r: target_rank(
        r, by_fit=by_fit, persistent=persistent))
    targets, refused = [], []
    for row in order:
        row = {k: v for k, v in row.items() if k != "_fit"}
        if row.get("blocked"):
            refused.append(row)
        else:
            row.pop("blocked", None)
            targets.append(row)
    return targets, refused


def ranking_applied(*, by_fit: bool, persistent: bool) -> list[str]:
    """The ranking rules this answer actually used, in order, so a reader
    does not have to infer them from the arguments it sent."""
    rules = []
    if by_fit:
        rules.append("model_fit")
    if persistent:
        rules.append("persistent_storage")
    rules.append("price")
    return rules
