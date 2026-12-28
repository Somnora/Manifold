"""Verified Trajectory -> Distillation Dataset Bridge (Phase 123).

Converts immutable Agent Run Capsules into clean, secret-redacted training
datasets (`openai_messages`, `dpo_pairs`, or `sharegpt_tools`) for Manifold's
distillation pipeline (`axolotl-finetune -> lora-merge -> gguf-quantize /
multi-LoRA vllm-serve`).

Security & safety invariants:
- Secret redaction runs unconditionally on EVERY row BEFORE writing a single
  byte (catches Bearer tokens, sk-/sk-ant-/hf_/ghp_/AKIA keys, .env secret
  assignments, PEM blocks, and literal loaded env secrets), returning the
  exact redaction count.
- Local exports are confined strictly to `DATA_ROOT/datasets/<name>.jsonl`.
- An export to an instance goes to `{persistent}/datasets/<name>.jsonl` the
  way every upload goes there (uploads.py): the route refuses while the
  volume is not mounted, and the file gets its name when it is complete.
- Returns an advisory, human-reviewable distillation recipe (`auto_enqueued:
  False`) matching `distill.py`'s never-auto-train safety rule.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from app.agent_capsules import (
    counts_as_verified,
    original_turns,
    verify_agent_capsule_integrity,
)
from app.harness.context_engine import estimate_tokens_text
from app.harness.prompts import without_tool_protocol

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


def _given(session: Mapping[str, Any] | None) -> tuple[str | None, list]:
    """The instructions and the tools that the model had, from the session's
    row. A model that was asked in text, without tool calling of its server, had
    both in one: that part is taken out, because the rows make real calls."""
    if not session:
        return None, []
    tools = json.loads(session.get("tools_json") or "[]")
    prompt = session.get("system_prompt") or None
    if prompt and session.get("tool_mode") == "fallback":
        prompt = without_tool_protocol(prompt, tools)
    return prompt, tools


# What the runtime writes after a reply that it could not use (runtime.py,
# `_answer_without_calls`).
_ASKED_AGAIN = frozenset({"empty_reply", "text_call", "native_repair",
                          "fallback_repair", "cut_answer", "circles"})


def _replies_that_counted(turns: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The turns without the replies that Manifold sent back, the notes that
    sent them back, and the replies that somebody interrupted. A student
    learns every reply of the model in a row, and would learn to break off
    and to write its calls as text."""
    kept: list[dict[str, Any]] = []
    for turn in turns:
        meta = turn.get("meta") or {}
        if turn.get("role") == "user" and meta.get("synthetic") in _ASKED_AGAIN:
            if kept and kept[-1].get("role") == "assistant" \
                    and not kept[-1].get("tool_calls"):
                kept.pop()
            continue
        if meta.get("interrupted") or meta.get("reply_size_limit"):
            continue                    # half a reply, stored without its calls
        kept.append(turn)
    # A cut answer at the end: from before Phase 334, or the run paused there.
    while kept and kept[-1].get("role") == "assistant" \
            and not kept[-1].get("tool_calls") \
            and (kept[-1].get("meta") or {}).get("finish_reason") == "length":
        kept.pop()
    return kept


def _turns_to_train_on(
    capsule: dict[str, Any], *, include_reasoning: bool, extra_secrets: Sequence[str]
) -> tuple[list[dict[str, Any]], int]:
    """A run's turns as the rows need them, redacted, and how often.

    Redacted while a call's arguments are still values. In their JSON text a
    pattern took the backslash before a quote with it, and Axolotl stops at the
    first call that it cannot read. A call that the model itself wrote broken is
    left out together with its answer; it is nothing to learn from.

    A thought goes into the text, where every chat template keeps it. Beside it,
    as `reasoning_content`, some templates wrote it twice and others left it out.

    What a compaction copied stands in it once, and two messages in a row from
    one side are one: Gemma's and Mistral's templates refuse them.
    """
    turns: list[dict[str, Any]] = []
    broken = set()

    def add(role: str, content: str, **more: Any) -> None:
        last = turns[-1] if turns else {}
        if role != "tool" and last.get("role") == role and not last.get("calls"):
            content = "\n\n".join(filter(None, (last["content"], content)))
            turns.pop()
        turns.append({"role": role, "content": content, **more})

    for t in _replies_that_counted(original_turns(capsule.get("trajectory") or [])):
        role, content = t.get("role"), t.get("content") or ""
        if role == "user":
            add(role, content)
        elif role == "tool" and t.get("tool_call_id") not in broken:
            add(role, content, id=t.get("tool_call_id") or "",
                name=t.get("tool_name") or "")
        elif role == "assistant":
            thought = t.get("reasoning_content")
            if include_reasoning and thought:
                content = f"<think>\n{thought}\n</think>\n{content}".strip()
            calls = []
            for tc in t.get("tool_calls") or []:
                args = tc.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except ValueError:
                        pass
                if isinstance(args, dict):
                    calls.append({"id": tc.get("id"), "name": tc.get("name"),
                                  "arguments": args})
                else:
                    broken.add(tc.get("id"))
            if content or calls:
                add(role, content, calls=calls)
    return redact_value(turns, extra_secrets=extra_secrets)


def _to_openai_messages(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for t in turns:
        msg = {"role": t["role"], "content": t["content"]}
        if t["role"] == "tool":
            msg |= {"tool_call_id": t["id"], "name": t["name"]}
        elif t.get("calls"):
            msg["tool_calls"] = [
                {"id": c["id"], "type": "function", "function": {
                    "name": c["name"],
                    "arguments": json.dumps(c["arguments"], sort_keys=True,
                                            ensure_ascii=False)}}
                for c in t["calls"]]
        messages.append(msg)
    return messages


def _to_sharegpt(turns: list[dict[str, Any]]) -> list[dict[str, str]]:
    names = {"user": "human", "assistant": "gpt", "tool": "observation"}
    conv: list[dict[str, str]] = []
    for t in turns:
        if t["content"] or t["role"] != "assistant":
            conv.append({"from": names[t["role"]], "value": t["content"]})
        for c in t.get("calls") or []:
            conv.append({"from": "function_call", "value": json.dumps(
                {"name": c["name"], "arguments": c["arguments"]},
                sort_keys=True, ensure_ascii=False)})
    return conv


def build_dataset_rows(
    capsules: list[dict[str, Any]],
    *,
    fmt: str,
    only_verified_passing: bool = True,
    include_reasoning: bool = True,
    extra_secrets: Sequence[str] = (),
    sessions: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], int, dict[str, int]]:
    """Build redacted JSONL rows from sealed capsules.

    sessions: the rows of the sessions that the capsules were made of, by id.
    With them each row has the instructions and tools the model worked with,
    which a server gives the student too. `tools` is JSON text: in a dataset file
    every tool would otherwise get the parameters of all others, empty.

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

    def clean(value: Any) -> Any:
        nonlocal total_redactions
        out, n = redact_value(value, extra_secrets=all_secrets)
        total_redactions += n
        return out

    def turns_of(cap: dict[str, Any]) -> list[dict[str, Any]]:
        nonlocal total_redactions
        out, n = _turns_to_train_on(
            cap, include_reasoning=include_reasoning, extra_secrets=all_secrets)
        total_redactions += n
        return out

    def given_to(cap: dict[str, Any]) -> tuple[str | None, dict[str, str]]:
        prompt, tools = _given((sessions or {}).get(cap["session_id"]))
        return clean(prompt), (
            {"tools": json.dumps(clean(tools), ensure_ascii=False)} if tools else {})

    def chat(turns: list[dict[str, Any]], prompt: str | None) -> list[dict[str, Any]]:
        first = [{"role": "system", "content": prompt}] if prompt else []
        return first + _to_openai_messages(turns)

    if fmt == "dpo_pairs":
        # Group by task identity: (eval_id or parent_capsule_id or "", goal_prompt)
        groups: dict[tuple[str, str], dict[str, list[tuple[dict, list, dict]]]] = {}
        for cap in capsules:
            key = (
                str(cap.get("eval_id") or cap.get("parent_capsule_id") or ""),
                (cap.get("goal_prompt") or "").strip(),
            )
            bucket = groups.setdefault(key, {"chosen": [], "rejected": []})
            if counts_as_verified(cap):
                side = "chosen"
            elif cap.get("verification_passed") is False:
                side = "rejected"
            else:
                skipped += 1
                continue
            turns = turns_of(cap)
            # What a pair compares is how the two runs ended. One that ran out
            # of steps has no answer: its last turn is a tool's.
            if not turns or turns[-1]["role"] != "assistant" or turns[-1]["calls"]:
                skipped += 1
                continue
            prompt, tools = given_to(cap)
            bucket[side].append((cap, chat(turns, prompt), tools))

        for (_grp_id, goal), bucket in groups.items():
            for chosen_cap, chosen, tools in bucket["chosen"]:
                for rej_cap, rejected, _ in bucket["rejected"]:
                    rows.append({
                        **tools,
                        "prompt": clean(goal),
                        "chosen": chosen,
                        "rejected": rejected,
                        "metadata": clean({
                            "chosen_capsule_id": chosen_cap["id"],
                            "rejected_capsule_id": rej_cap["id"],
                            "chosen_model": chosen_cap.get("model_ref"),
                            "rejected_model": rej_cap.get("model_ref"),
                            "eval_id": chosen_cap.get("eval_id") or rej_cap.get("eval_id"),
                        }),
                    })
    else:
        for cap in capsules:
            if only_verified_passing and not counts_as_verified(cap):
                skipped += 1
                continue
            turns = turns_of(cap)
            if not any(t["role"] == "assistant" for t in turns):
                skipped += 1            # nothing in it to learn from
                continue
            prompt, tools = given_to(cap)
            row: dict[str, Any] = (
                {"messages": chat(turns, prompt)} if fmt == "openai_messages"
                else {"conversations": _to_sharegpt(turns),
                      **({"system": prompt} if prompt else {})})
            row.update(tools)
            row["metadata"] = clean({
                "capsule_id": cap["id"],
                "session_id": cap["session_id"],
                "model_ref": cap.get("model_ref"),
                "verification_passed": cap.get("verification_passed"),
                "eval_id": cap.get("eval_id"),
            })
            rows.append(row)

    stats = {
        "input_capsules": len(capsules),
        "exported_rows": len(rows),
        "skipped_capsules": skipped,
        "redactions": total_redactions,
    }
    return rows, total_redactions, stats


def row_tokens(row: dict[str, Any]) -> int:
    """About how many tokens a row is for the trainer. An estimate."""
    said = row.get("messages") or row.get("chosen") or row.get("conversations")
    return estimate_tokens_text(json.dumps(said, ensure_ascii=False) + row.get("tools", ""))


def build_distillation_recipe(
    *,
    dataset_name: str,
    fmt: str,
    rows: Sequence[dict[str, Any]] = (),
    student_base_model: str = "Qwen/Qwen2.5-7B-Instruct",
) -> dict[str, Any]:
    """Advisory, human-reviewable distillation pipeline recipe (never auto-runs).

    The config and every parameter are what the bundled templates take; a test
    holds them against the templates (Phase 286: none of it had fitted)."""
    given = (
        " The rows start with the instructions that the model had. The project's own "
        "notes for agents, such as AGENTS.md, are part of them."
        if any(row.get("system") or [
            m for m in row.get("messages") or row.get("chosen") or []
            if m["role"] == "system"] for row in rows) else "")
    if fmt == "sharegpt_tools":
        return {
            "auto_enqueued": False,
            "note": (
                "There is no training config for this format: Axolotl no longer "
                "reads it. It is for other trainers, such as LLaMA-Factory. To "
                "train here, export as openai_messages." + given
            ),
            "student_base_model": student_base_model,
            "stages": [],
        }
    stem = dataset_name[:-len(".jsonl")] if dataset_name.endswith(".jsonl") else dataset_name
    slug = re.sub(r"[^a-z0-9-]+", "-", stem.lower()).strip("-") or "agent-specialist"
    is_dpo = fmt == "dpo_pairs"
    ds_type = "chat_template.argilla_chat" if is_dpo else "chat_template"
    note = (
        "Advisory recipe only: review it before you enqueue any GPU job. Save the "
        "config of stage 1 on the instance's filesystem, under the path given with "
        f"it. The job reads the dataset from <filesystem>/datasets/{dataset_name}; "
        "a file that was exported to this computer has to be uploaded there first."
        + given
    )
    # Axolotl leaves out a row that is longer than this and says so in its log
    # only. The instructions and tools alone are several thousand tokens.
    sizes = [row_tokens(row) for row in rows]
    sequence_len = 32768 if any(size > 16384 for size in sizes) else 16384
    too_long = sum(size > sequence_len for size in sizes)
    if too_long:
        note += (
            f" About {too_long} of the {len(sizes)} rows are longer than the config's "
            f"sequence_len of {sequence_len} tokens (an estimate), and Axolotl leaves "
            "those out. A higher number needs more GPU memory and a student that "
            "reads that much. The job stops before it trains when more than a tenth "
            "is too long; excess_length_strategy: drop lets it train without them."
        )
    if is_dpo:
        note += (
            " Axolotl compares only the last answer of each pair, after the steps of "
            "the run that passed. To train on how the work was done, export as "
            "openai_messages."
        )
    axolotl_yaml = (
        f"base_model: {student_base_model}\n"
        f"adapter: qlora\n"
        f"load_in_4bit: true\n"
        + ("rl: dpo\n" if is_dpo else "")
        + f"datasets:\n"
        f"  - path: /data/datasets/{dataset_name}\n"
        f"    type: {ds_type}\n"
        f"sequence_len: {sequence_len}\n"
        f"lora_r: 32\n"
        f"lora_alpha: 64\n"
        f"lora_target_linear: true\n"
        f"micro_batch_size: 1\n"
        f"gradient_accumulation_steps: 8\n"
        f"num_epochs: 2\n"
        f"learning_rate: {'0.00005' if is_dpo else '0.0002'}\n"
        f"bf16: true\n"
        f"gradient_checkpointing: true\n"
        f"output_dir: /data/output/{slug}-lora\n"
    )
    return {
        "auto_enqueued": False,
        "note": note,
        "student_base_model": student_base_model,
        "stages": [
            {
                "stage": 1,
                "template": "axolotl-finetune",
                "suggested_config_path": f"configs/distill-{slug}.yaml",
                "axolotl_config_yaml": axolotl_yaml,
                "parameters": {
                    "config_path": f"distill-{slug}.yaml",
                    "output_dir": f"{slug}-lora",
                },
            },
            {
                "stage": 2,
                "template": "lora-merge",
                "parameters": {
                    "base_model": student_base_model,
                    "adapter_dir": f"{slug}-lora",
                    "output_name": f"{slug}-merged",
                },
            },
            {
                "stage": 3,
                "template": "gguf-quantize",
                "parameters": {
                    "model_dir": f"{slug}-merged",
                    "output_name": f"{slug}-q4km",
                    "quant": "Q4_K_M",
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


def dataset_bytes(rows: list[dict[str, Any]]) -> bytes:
    """The dataset as JSON lines."""
    return "".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows
    ).encode("utf-8")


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
    payload = dataset_bytes(rows)
    tmp = datasets_dir / f".{valid}.tmp"
    tmp.write_bytes(payload)
    tmp.replace(target)
    return target, len(payload)
