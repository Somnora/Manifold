"""One-command external coding-client configuration generator (Phase 122).

Produces copy-paste-ready shell commands, environment variable maps, and
optional config snippets that wire Claude Code, Codex CLI, OpenCode, Aider,
Cursor, or raw curl directly to Manifold's /v1 Universal Gateway.

Security invariant (hard rule):
- NEVER accepts or emits raw secret values. Auth is represented solely by
  an `auth_mode` ("proxy_key" | "api_token" | "open") so responses contain
  only shell env placeholders (`${MANIFOLD_PROXY_KEY}`, `${MANIFOLD_API_TOKEN}`)
  or the harmless `"unused"` literal when the backend is open on localhost.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Sequence
from typing import Any

SUPPORTED_CLIENTS: tuple[str, ...] = (
    "claude-code",
    "codex",
    "opencode",
    "aider",
    "cursor",
    "curl",
)

AUTH_MODES: tuple[str, ...] = ("proxy_key", "api_token", "open")


class ClientConfigError(ValueError):
    """Invalid client name or model identifier."""


def _validate_model(model: str) -> str:
    val = model.strip()
    if not val:
        raise ClientConfigError("model must be non-empty when provided")
    if len(val) > 300:
        raise ClientConfigError("model must be at most 300 characters")
    for ch in val:
        cp = ord(ch)
        if cp < 0x20 or cp == 0x7F or 0xD800 <= cp <= 0xDFFF:
            raise ClientConfigError("model contains invalid control or surrogate characters")
    return val


def _token_info(auth_mode: str) -> tuple[str, str, str]:
    """Return `(shell_expr, config_placeholder, auth_note)` without any secret."""
    if auth_mode == "proxy_key":
        return (
            '"${MANIFOLD_PROXY_KEY}"',
            "{env:MANIFOLD_PROXY_KEY}",
            "Export MANIFOLD_PROXY_KEY from your Manifold .env before running (secret is never printed here).",
        )
    if auth_mode == "api_token":
        return (
            '"${MANIFOLD_API_TOKEN}"',
            "{env:MANIFOLD_API_TOKEN}",
            "Export MANIFOLD_API_TOKEN from your Manifold .env before running (secret is never printed here).",
        )
    if auth_mode == "open":
        return (
            "unused",
            "unused",
            "Backend is open on localhost (no API key required; 'unused' satisfies SDKs that reject empty keys).",
        )
    raise ClientConfigError(f"unknown auth_mode {auth_mode!r}")


def _env_token_value(auth_mode: str) -> str:
    if auth_mode == "proxy_key":
        return "${MANIFOLD_PROXY_KEY}"
    if auth_mode == "api_token":
        return "${MANIFOLD_API_TOKEN}"
    return "unused"


def generate_client_config(
    client: str,
    *,
    base_url: str,
    model: str | None = None,
    auth_mode: str = "open",
    ready_models: Sequence[str] | None = (),
) -> dict[str, Any]:
    """Generate truthful, copy-paste-ready wiring for one external coding client.

    `ready_models` None means that Manifold could not find out."""
    key = (client or "").strip().lower()
    if key not in SUPPORTED_CLIENTS:
        raise ClientConfigError(
            f"unknown client {client!r}; supported: {', '.join(SUPPORTED_CLIENTS)}"
        )

    root_url = base_url.rstrip("/")
    v1_url = f"{root_url}/v1"
    shell_tok, cfg_tok, auth_note = _token_info(auth_mode)
    env_tok = _env_token_value(auth_mode)

    notes: list[str] = [auth_note]
    model_resolved = True
    if model is not None and model.strip():
        chosen = _validate_model(model)
    elif ready_models:
        chosen = _validate_model(ready_models[0])
        notes.append(f"Auto-selected currently ready model '{chosen}'.")
    else:
        chosen = "<your-model-id>"
        model_resolved = False
        notes.append(
            "Manifold could not find out which models are ready: substitute "
            "a served model id or alias."
            if ready_models is None else
            "No model is currently ready on the gateway — start a GPU or local "
            "runner and substitute its served model id or alias."
        )

    q_model = shlex.quote(chosen)
    env: dict[str, str] = {}
    config_snippet: str | None = None
    config_path_hint: str | None = None
    extra_commands: dict[str, str] = {}

    if key == "claude-code":
        protocol = "anthropic_messages"
        env = {
            "ANTHROPIC_BASE_URL": root_url,
            "ANTHROPIC_AUTH_TOKEN": env_tok,
            "ANTHROPIC_MODEL": chosen,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        }
        command = (
            f"ANTHROPIC_BASE_URL={shlex.quote(root_url)} "
            f"ANTHROPIC_AUTH_TOKEN={shell_tok} "
            f"ANTHROPIC_MODEL={q_model} "
            f"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 "
            f"claude"
        )
        notes.append(
            "ANTHROPIC_BASE_URL omits '/v1' because Claude Code appends /v1/messages automatically."
        )
        notes.append(
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 keeps background telemetry/checks off so traffic stays 100% local."
        )
    elif key == "codex":
        protocol = "openai_responses"
        env = {
            "OPENAI_BASE_URL": v1_url,
            "OPENAI_API_KEY": env_tok,
        }
        command = (
            f"OPENAI_BASE_URL={shlex.quote(v1_url)} "
            f"OPENAI_API_KEY={shell_tok} "
            f"codex -m {q_model}"
        )
        env_key_name = (
            "MANIFOLD_PROXY_KEY" if auth_mode == "proxy_key"
            else "MANIFOLD_API_TOKEN" if auth_mode == "api_token"
            else "OPENAI_API_KEY"
        )
        config_path_hint = "~/.codex/config.toml"
        config_snippet = (
            "[model_providers.manifold]\n"
            'name = "Manifold"\n'
            f'base_url = "{v1_url}"\n'
            f'env_key = "{env_key_name}"\n'
            'wire_api = "responses"\n'
        )
    elif key == "opencode":
        protocol = "openai_chat"
        env = {
            "OPENAI_BASE_URL": v1_url,
            "OPENAI_API_KEY": env_tok,
        }
        command = (
            f"OPENAI_BASE_URL={shlex.quote(v1_url)} "
            f"OPENAI_API_KEY={shell_tok} "
            f"opencode -m {q_model}"
        )
        config_path_hint = "opencode.json"
        config_snippet = json.dumps(
            {
                "provider": {
                    "manifold": {
                        "npm": "@ai-sdk/openai-compatible",
                        "options": {
                            "baseURL": v1_url,
                            "apiKey": cfg_tok,
                        },
                        "models": {
                            chosen: {"name": chosen},
                        },
                    }
                }
            },
            indent=2,
        )
    elif key == "aider":
        protocol = "openai_chat"
        env = {
            "OPENAI_API_BASE": v1_url,
            "OPENAI_API_KEY": env_tok,
        }
        command = (
            f"OPENAI_API_BASE={shlex.quote(v1_url)} "
            f"OPENAI_API_KEY={shell_tok} "
            f"aider --model {shlex.quote('openai/' + chosen)}"
        )
        notes.append("Aider uses the 'openai/' prefix to talk to OpenAI-compatible gateways.")
    elif key == "cursor":
        protocol = "openai_chat"
        command = (
            f"Cursor Settings -> Models -> Override OpenAI Base URL: {v1_url} "
            f"(add custom model '{chosen}')"
        )
        config_path_hint = "Cursor Settings -> Models"
        config_snippet = json.dumps(
            {
                "overrideOpenAIBaseUrl": v1_url,
                "apiKey": env_tok,
                "customModel": chosen,
            },
            indent=2,
        )
        notes.append(
            "Cursor's cloud proxy cannot reach 127.0.0.1 unless running locally without cloud relay; "
            "for direct local loopback agent coding, prefer manifold-agent, Claude Code, Codex, or Aider."
        )
    else:  # curl
        protocol = "openai_chat"
        chat_body = json.dumps({
            "model": chosen,
            "messages": [{"role": "user", "content": "Hello from curl"}],
            "max_tokens": 128,
        })
        anth_body = json.dumps({
            "model": chosen,
            "max_tokens": 128,
            "messages": [{"role": "user", "content": "Hello from curl"}],
        })
        command = (
            f"curl -sS {shlex.quote(v1_url + '/chat/completions')} "
            f'-H "Content-Type: application/json" '
            f'-H "Authorization: Bearer {env_tok}" '
            f"-d {shlex.quote(chat_body)}"
        )
        extra_commands["anthropic_messages"] = (
            f"curl -sS {shlex.quote(root_url + '/v1/messages')} "
            f'-H "Content-Type: application/json" '
            f'-H "x-api-key: {env_tok}" '
            f'-H "anthropic-version: 2023-06-01" '
            f"-d {shlex.quote(anth_body)}"
        )

    return {
        "client": key,
        "protocol": protocol,
        "base_url": root_url,
        "openai_base_url": v1_url,
        "anthropic_base_url": root_url,
        "model": chosen,
        "model_resolved": model_resolved,
        "auth_mode": auth_mode,
        "env": env,
        "command": command,
        "config_path_hint": config_path_hint,
        "config_snippet": config_snippet,
        "extra_commands": extra_commands,
        "notes": notes,
        "supported_clients": list(SUPPORTED_CLIENTS),
    }
