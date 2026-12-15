"""Verified Trajectory -> Distillation Dataset Bridge (Phase 123).

Converts immutable Agent Run Capsules into clean, secret-redacted training
datasets (`sharegpt_tools`, `openai_messages`, or `dpo_pairs`) for Manifold's
distillation pipeline (`axolotl-finetune -> lora-merge -> gguf-quantize /
multi-LoRA vllm-serve`).

Security & safety invariants:
- Secret redaction runs unconditionally on EVERY row BEFORE writing a single
  byte (catches Bearer tokens, sk-/sk-ant-/hf_/ghp_/AKIA keys, .env secret
  assignments, PEM blocks, and literal loaded env secrets), returning the
  exact redaction count.
- Local exports are confined strictly to `DATA_ROOT/datasets/<name>.jsonl`.
- Remote GPU exports execute `mountpoint -q <persistent_root>` BEFORE writing
  to `{persistent}/datasets/<name>.jsonl` so a dataset is NEVER silently
  written to ephemeral root disk if storage unmounted.
- Returns an advisory, human-reviewable distillation recipe (`auto_enqueued:
  False`) matching `distill.py`'s never-auto-train safety rule.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
from pathlib import Path
from typing import Any, Sequence

from app.agent_capsules import verify_agent_capsule_integrity

SUPPORTED_FORMATS = ("sharegpt_tools", "openai_messages", "dpo_pairs")
_DATASET_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}\.jsonl$")

# Env vars whose live values (when >= 8 chars) are ALWAYS redacted verbatim in
# addition to regex pattern scanning.
_ENV_SECRET_NAMES = (
    "MANIFOLD_API_TOKEN",
    "MANIFOLD_PROXY_KEY",
    "HF_TOKEN",
    "LAMBDA_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "SHADEFORM_API_KEY",
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    # PEM private keys
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    # Authorization / Bearer headers
    re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/=-]{8,}"),
    # Anthropic / OpenAI / HuggingFace / GitHub / AWS prefixes
    re.compile(r"\bsk-ant-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{12,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    # .env-style key=value assignments for secret-named variables
    re.compile(
        r"(?i)(\b[A-Z0-9_]*(?:API_KEY|API_TOKEN|PROXY_KEY|AUTH_TOKEN|ACCESS_TOKEN|"
        r"SECRET_KEY|PRIVATE_KEY|PASSWORD|SECRET|TOKEN)\s*=\s*['\"]?)"
        r"([^\s'\",;]{6,})(['\"]?)"
    ),
)


class DistillExportError(Exception):
    """Actionable refusal for a capsule dataset export."""

    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message
        super().__init__(message)


def validate_export_filename(name: str) -> str:
    val = (name or "").strip()
    if not val or "/" in val or "\\" in val or ".." in val or not _DATASET_NAME_RE.match(val):
        raise DistillExportError(
            422,
            f"invalid dataset filename {name!r}: expected a bare .jsonl filename "
            f"(e.g. coding-trajectories.jsonl)",
        )
    return val


def live_env_secrets() -> tuple[str, ...]:
    vals: list[str] = []
    for k in _ENV_SECRET_NAMES:
        v = os.environ.get(k, "").strip()
        if len(v) >= 8:
            vals.append(v)
    return tuple(vals)


def redact_secrets(
    text: str, *, extra_secrets: Sequence[str] = ()
) -> tuple[str, int]:
    """Redact known secret patterns and literal env secrets from `text`.
    Returns `(redacted_text, exact_redaction_count)`."""
    if not text:
        return text, 0
    total = 0
    out = text

    # Literal secrets first (longest first so substrings don't partially match).
    literals = sorted(
        {s for s in extra_secrets if isinstance(s, str) and len(s) >= 8},
        key=len,
        reverse=True,
    )
    for secret in literals:
        count = out.count(secret)
        if count:
            out = out.replace(secret, "[REDACTED]")
            total += count

    # Pattern-based redaction.
    for idx, pat in enumerate(_SECRET_PATTERNS):
        if idx == 1:  # Bearer <token>
            out, n = pat.subn(r"\1[REDACTED]", out)
        elif idx == 7:  # ENV_VAR=value
            def _count_env(s: str) -> tuple[str, int]:
                hits = 0

                def _cb(m: re.Match) -> str:
                    nonlocal hits
                    if m.group(2) == "[REDACTED]":
                        return m.group(0)
                    hits += 1
                    return f"{m.group(1)}[REDACTED]{m.group(3)}"

                return pat.sub(_cb, s), hits

            out, n = _count_env(out)
        else:
            out, n = pat.subn("[REDACTED]", out)
        total += n
    return out, total


def redact_value(
    value: Any, *, extra_secrets: Sequence[str] = ()
) -> tuple[Any, int]:
    """Recursively redact every string inside a JSON-serializable structure."""
    if isinstance(value, str):
        return redact_secrets(value, extra_secrets=extra_secrets)
    if isinstance(value, list):
        total = 0
        out = []
        for item in value:
            c, n = redact_value(item, extra_secrets=extra_secrets)
            out.append(c)
            total += n
        return out, total
    if isinstance(value, dict):
        total = 0
        out_d = {}
        for k, v in value.items():
            ck, nk = redact_secrets(str(k), extra_secrets=extra_secrets)
            cv, nv = redact_value(v, extra_secrets=extra_secrets)
            out_d[ck] = cv
            total += nk + nv
        return out_d, total
    return value, 0


# -- trajectory formatters -----------------------------------------------------


def _capsule_to_openai_messages(
    capsule: dict[str, Any], *, include_reasoning: bool
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for t in capsule.get("trajectory") or []:
        role = t.get("role")
        if role == "user":
            messages.append({"role": "user", "content": t.get("content") or ""})
        elif role == "assistant":
            msg: dict[str, Any] = {"role": "assistant"}
            content = t.get("content") or ""
            reasoning = t.get("reasoning_content")
            if include_reasoning and reasoning:
                msg["reasoning_content"] = reasoning
                if content:
                    msg["content"] = f"<think>\n{reasoning}\n</think>\n{content}"
                else:
                    msg["content"] = f"<think>\n{reasoning}\n</think>"
            else:
                msg["content"] = content
            if t.get("tool_calls"):
                msg["tool_calls"] = [
                    {
                        "id": tc.get("id"),
                        "type": "function",
                        "function": {
                            "name": tc.get("name"),
                            "arguments": (
                                tc["arguments"]
                                if isinstance(tc.get("arguments"), str)
                                else json.dumps(tc.get("arguments") or {}, sort_keys=True)
                            ),
                        },
                    }
                    for tc in t["tool_calls"]
                ]
            messages.append(msg)
        elif role == "tool":
            messages.append({
                "role": "tool",
                "tool_call_id": t.get("tool_call_id") or "",
                "name": t.get("tool_name") or "",
                "content": t.get("content") or "",
            })
    return messages


def _capsule_to_sharegpt(
    capsule: dict[str, Any], *, include_reasoning: bool
) -> list[dict[str, str]]:
    conv: list[dict[str, str]] = []
    for t in capsule.get("trajectory") or []:
        role = t.get("role")
        if role == "user":
            conv.append({"from": "human", "value": t.get("content") or ""})
        elif role == "assistant":
            text = t.get("content") or ""
            reasoning = t.get("reasoning_content")
            if include_reasoning and reasoning:
                text = f"<think>\n{reasoning}\n</think>\n{text}".strip()
            if text:
                conv.append({"from": "gpt", "value": text})
            for tc in t.get("tool_calls") or []:
                args = tc.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        pass
                conv.append({
                    "from": "function_call",
                    "value": json.dumps(
                        {"name": tc.get("name"), "arguments": args},
                        sort_keys=True,
                        ensure_ascii=False,
                    ),
                })
        elif role == "tool":
            conv.append({"from": "observation", "value": t.get("content") or ""})
    return conv


def build_dataset_rows(
    capsules: list[dict[str, Any]],
    *,
    fmt: str,
    only_verified_passing: bool = True,
    include_reasoning: bool = True,
    extra_secrets: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    """Build redacted JSONL rows from sealed capsules.

    Returns `(rows, redactions_count, stats)`.
    """
    if fmt not in SUPPORTED_FORMATS:
        raise DistillExportError(
            422, f"format must be one of {', '.join(SUPPORTED_FORMATS)}; got {fmt!r}"
        )

    # Verify SHA-256 integrity of every input capsule before training on it!
    for cap in capsules:
        ok, err = verify_agent_capsule_integrity(cap)
        if not ok:
            raise DistillExportError(
                409, f"refusing to export tampered capsule {cap.get('id')}: {err}"
            )

    all_secrets = (*live_env_secrets(), *extra_secrets)
    rows: list[dict[str, Any]] = []
    skipped = 0
    total_redactions = 0

    if fmt == "dpo_pairs":
        # Group by task identity: (eval_id or parent_capsule_id or "", goal_prompt)
        groups: dict[tuple[str, str], dict[str, list[dict]]] = {}
        for cap in capsules:
            key = (
                str(cap.get("eval_id") or cap.get("parent_capsule_id") or ""),
                (cap.get("goal_prompt") or "").strip(),
            )
            bucket = groups.setdefault(key, {"chosen": [], "rejected": []})
            if cap.get("verification_passed") is True:
                bucket["chosen"].append(cap)
            elif cap.get("verification_passed") is False:
                bucket["rejected"].append(cap)
            else:
                skipped += 1

        for (_grp_id, goal), bucket in groups.items():
            for chosen_cap in bucket["chosen"]:
                for rej_cap in bucket["rejected"]:
                    raw_row = {
                        "prompt": goal,
                        "chosen": _capsule_to_openai_messages(
                            chosen_cap, include_reasoning=include_reasoning
                        ),
                        "rejected": _capsule_to_openai_messages(
                            rej_cap, include_reasoning=include_reasoning
                        ),
                        "metadata": {
                            "chosen_capsule_id": chosen_cap["id"],
                            "rejected_capsule_id": rej_cap["id"],
                            "chosen_model": chosen_cap.get("model_ref"),
                            "rejected_model": rej_cap.get("model_ref"),
                            "eval_id": chosen_cap.get("eval_id") or rej_cap.get("eval_id"),
                        },
                    }
                    clean, n = redact_value(raw_row, extra_secrets=all_secrets)
                    rows.append(clean)
                    total_redactions += n
    else:
        for cap in capsules:
            if only_verified_passing and cap.get("verification_passed") is not True:
                skipped += 1
                continue
            meta = {
                "capsule_id": cap["id"],
                "session_id": cap["session_id"],
                "model_ref": cap.get("model_ref"),
                "verification_passed": cap.get("verification_passed"),
                "eval_id": cap.get("eval_id"),
            }
            if fmt == "openai_messages":
                raw_row = {
                    "messages": _capsule_to_openai_messages(
                        cap, include_reasoning=include_reasoning
                    ),
                    "metadata": meta,
                }
            else:  # sharegpt_tools
                raw_row = {
                    "conversations": _capsule_to_sharegpt(
                        cap, include_reasoning=include_reasoning
                    ),
                    "metadata": meta,
                }
            clean, n = redact_value(raw_row, extra_secrets=all_secrets)
            rows.append(clean)
            total_redactions += n

    stats = {
        "input_capsules": len(capsules),
        "exported_rows": len(rows),
        "skipped_capsules": skipped,
        "redactions": total_redactions,
    }
    return rows, total_redactions, stats


def build_distillation_recipe(
    *,
    dataset_name: str,
    fmt: str,
    student_base_model: str = "Qwen/Qwen2.5-7B-Instruct",
) -> dict[str, Any]:
    """Advisory, human-reviewable distillation pipeline recipe (never auto-runs)."""
    stem = dataset_name[:-len(".jsonl")] if dataset_name.endswith(".jsonl") else dataset_name
    slug = re.sub(r"[^a-z0-9-]+", "-", stem.lower()).strip("-") or "agent-specialist"
    is_dpo = fmt == "dpo_pairs"
    ds_type = "chatml.argilla" if is_dpo else ("sharegpt" if fmt == "sharegpt_tools" else "chat_template")
    axolotl_yaml = (
        f"base_model: {student_base_model}\n"
        f"adapter: qlora\n"
        f"load_in_4bit: true\n"
        + ("rl: dpo\n" if is_dpo else "")
        + f"datasets:\n"
        f"  - path: /data/synthesized/{dataset_name}\n"
        f"    type: {ds_type}\n"
        f"sequence_len: 16384\n"
        f"lora_r: 32\n"
        f"lora_alpha: 64\n"
        f"lora_target_linear: true\n"
        f"micro_batch_size: 1\n"
        f"gradient_accumulation_steps: 8\n"
        f"num_epochs: 2\n"
        f"learning_rate: {'5e-5' if is_dpo else '2e-4'}\n"
        f"bf16: true\n"
        f"gradient_checkpointing: true\n"
        f"output_dir: /data/output/{slug}-lora\n"
    )
    return {
        "auto_enqueued": False,
        "note": (
            "Advisory recipe only — review before enqueuing any GPU job "
            "(matching distill.py's human-in-the-loop safety rule)."
        ),
        "student_base_model": student_base_model,
        "stages": [
            {
                "stage": 1,
                "template": "axolotl-finetune",
                "suggested_config_path": f"configs/distill-{slug}.yaml",
                "axolotl_config_yaml": axolotl_yaml,
                "parameters": {
                    "config_file": f"distill-{slug}.yaml",
                },
            },
            {
                "stage": 2,
                "template": "lora-merge",
                "parameters": {
                    "base_model": student_base_model,
                    "adapter_path": f"outputs/{slug}-lora",
                    "output_name": f"{slug}-merged",
                },
            },
            {
                "stage": 3,
                "template": "gguf-quantize",
                "parameters": {
                    "model_path": f"models/{slug}-merged",
                    "output_name": f"{slug}-q4km",
                    "quant_type": "Q4_K_M",
                },
            },
            {
                "stage": 4,
                "template": "vllm-serve",
                "note": "Or hot-load the LoRA directly onto a running multi-LoRA vLLM server via POST /instances/{id}/loras/load",
                "parameters": {
                    "model_id": student_base_model,
                    "enable_lora": True,
                },
                "lora_load_payload": {
                    "lora_name": slug[:48],
                    "lora_path": f"/data/outputs/{slug}-lora",
                },
            },
        ],
    }


def write_local_dataset(
    data_root: Path, dataset_name: str, rows: list[dict[str, Any]]
) -> tuple[Path, int]:
    """Atomically write JSONL rows strictly inside `DATA_ROOT/datasets/`."""
    valid = validate_export_filename(dataset_name)
    datasets_dir = (Path(data_root) / "datasets").resolve()
    datasets_dir.mkdir(parents=True, exist_ok=True)
    target = (datasets_dir / valid).resolve()
    if target.parent != datasets_dir:
        raise DistillExportError(422, "dataset path escapes DATA_ROOT/datasets")
    payload = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows
    ).encode("utf-8")
    tmp = datasets_dir / f".{valid}.tmp"
    tmp.write_bytes(payload)
    tmp.replace(target)
    return target, len(payload)


async def upload_remote_dataset(
    conn: Any,
    *,
    persistent_root: str,
    dataset_name: str,
    rows: list[dict[str, Any]],
) -> tuple[str, int]:
    """Verify `mountpoint -q <persistent_root>` on the connected GPU instance,
    then stream the redacted JSONL to `{persistent_root}/datasets/<name>.jsonl`."""
    valid = validate_export_filename(dataset_name)
    root = persistent_root.rstrip("/")
    if not root or not root.startswith("/"):
        raise DistillExportError(422, f"invalid persistent_root: {persistent_root!r}")

    # Hard storage rule: verify the persistent filesystem is genuinely mounted
    # before writing a single byte so we never spill onto ephemeral root disk.
    check = await conn.run(f"mountpoint -q {shlex.quote(root)}", timeout=15.0)
    if int(getattr(check, "exit_status", 1) or 0) != 0:
        raise DistillExportError(
            409,
            f"persistent filesystem {root} is not mounted on the instance "
            f"(mountpoint -q exited {getattr(check, 'exit_status', '?')}); "
            f"refusing to write dataset onto ephemeral root disk",
        )

    remote_path = posixpath.join(root, "datasets", valid)
    payload = "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows
    ).encode("utf-8")

    async def _chunks():
        step = 65536
        for i in range(0, len(payload), step):
            yield payload[i : i + step]

    written = await conn.sftp_write(remote_path, _chunks())
    return remote_path, written
