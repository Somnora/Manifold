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

from .guides import guide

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


# The variable that holds what /v1 accepts, by auth mode.
KEY_NAMES = {"proxy_key": "MANIFOLD_PROXY_KEY", "api_token": "MANIFOLD_API_TOKEN", "open": ""}


# What a coding agent sends with its first question, its instructions and tools,
# can alone be longer than a window below this. Ollama's own advice for coding
# agents is 64,000.
ROOM_FOR_AN_AGENT = 32_000


def _toml(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)     # the same quoting


def claude_code_env(root_url: str, token: str, model: str,
                    context_tokens: int | None) -> dict[str, str]:
    """What Claude Code needs so that all of it runs on `model`. The address is
    without /v1: it adds /v1/messages itself. An unknown model is taken for one
    with 1M tokens, and the conversation would be cut far too late."""
    env = {"ANTHROPIC_BASE_URL": root_url, "ANTHROPIC_AUTH_TOKEN": token,
           "ANTHROPIC_MODEL": model}
    for size in ("HAIKU", "SONNET", "OPUS"):
        env[f"ANTHROPIC_DEFAULT_{size}_MODEL"] = model
    if context_tokens:
        env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(context_tokens)
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return env


def codex_options(v1_url: str, key_name: str, context_tokens: int | None) -> list[str]:
    """Codex reads an address only from its settings. With OPENAI_BASE_URL alone
    it asked OpenAI, with whatever login it had (Phase 220)."""
    provider = {"name": "Manifold", "base_url": v1_url,
                **({"env_key": key_name} if key_name else {}), "wire_api": "responses"}
    fields = ", ".join(f"{name}={_toml(value)}" for name, value in provider.items())
    options = ["-c", "model_provider=manifold",
               "-c", f"model_providers.manifold={{{fields}}}"]
    if context_tokens:
        options += ["-c", f"model_context_window={context_tokens}"]
    return options


def opencode_config(v1_url: str, key: str, model: str,
                    context_tokens: int | None) -> dict[str, Any]:
    """OpenCode knows a server only as a provider with its models. `key` may be
    {env:NAME}, which it fills in itself."""
    entry: dict[str, Any] = {"name": model}
    if context_tokens:
        # It wants both. A quarter for the answer, and never more than it asks for.
        entry["limit"] = {"context": context_tokens,
                          "output": min(32_000, context_tokens // 4)}
    return {
        "model": f"manifold/{model}",
        "provider": {"manifold": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "Manifold",
            "options": {"baseURL": v1_url, "apiKey": key},
            "models": {model: entry},
        }},
    }


def generate_client_config(
    client: str,
    *,
    base_url: str,
    model: str | None = None,
    auth_mode: str = "open",
    ready_models: Sequence[str] | None = (),
    context_tokens: int | None = None,
    raise_context: str | None = None,
    paid_api: bool = False,
) -> dict[str, Any]:
    """Generate truthful, copy-paste-ready wiring for one external coding client.

    `ready_models` None means that Manifold could not find out, and so does
    `context_tokens`. What comes out was tried with the real programs (Phase
    220, scripts/check-agent-commands.py): they change, and a text that looks
    right says nothing."""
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
        if paid_api:
            notes.append(f"'{chosen}' can send to a paid API, which bills for every "
                         f"request.")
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

    if context_tokens and context_tokens < ROOM_FOR_AN_AGENT and key not in ("curl", "cursor"):
        # First of all notes: with this, nothing else helps.
        notes.insert(0, (
            f"This model reads only {context_tokens:,} tokens there. The instructions and tools "
            f"of a coding agent alone can be longer. "
            + (f"{raise_context}. Then copy this again, the number stands in it."
               if raise_context else "Serve it with a longer context, 32,768 or more.")))

    q_model = shlex.quote(chosen)
    env: dict[str, str] = {}
    config_snippet: str | None = None
    config_path_hint: str | None = None
    extra_commands: dict[str, str] = {}

    if key == "claude-code":
        protocol = "anthropic_messages"
        env = claude_code_env(root_url, env_tok, chosen, context_tokens)
        command = " ".join([
            f"{name}={shell_tok if name == 'ANTHROPIC_AUTH_TOKEN' else shlex.quote(value)}"
            for name, value in env.items()] + ["claude"])
        notes.append(
            "The model stands there four times because Claude Code gives its side "
            "jobs and helpers to the names Haiku, Sonnet and Opus."
        )
        notes.append(
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 switches its telemetry and "
            "update checks off."
        )
        if context_tokens is None:
            notes.append(
                "Manifold does not know this model's context window, and Claude Code "
                "assumes 1M tokens. Add CLAUDE_CODE_MAX_CONTEXT_TOKENS with the real one."
            )
    elif key == "codex":
        protocol = "openai_responses"
        key_name = KEY_NAMES[auth_mode]
        env = {key_name: env_tok} if key_name else {}
        command = shlex.join(
            ["codex", *codex_options(v1_url, key_name, context_tokens), "-m", chosen])
        notes.append(
            "Keep the -c options. Codex does not read OPENAI_BASE_URL any more: "
            "without them the conversation goes to OpenAI."
        )
        notes.append(
            "The command is for one session. The snippet makes Manifold the default "
            "of every Codex session; it has to stand above everything else in the file."
        )
        config_path_hint = "~/.codex/config.toml"
        window = (f"model_context_window = {context_tokens}\n"
                  if context_tokens else "")
        config_snippet = (
            f"model = {_toml(chosen)}\n"
            'model_provider = "manifold"\n'
            f"{window}\n"
            "[model_providers.manifold]\n"
            'name = "Manifold"\n'
            f"base_url = {_toml(v1_url)}\n"
            + (f"env_key = {_toml(key_name)}\n" if key_name else "")
            + 'wire_api = "responses"\n'
        )
    elif key == "opencode":
        protocol = "openai_chat"
        config = opencode_config(v1_url, cfg_tok, chosen, context_tokens)
        env = {"OPENCODE_CONFIG_CONTENT": json.dumps(config)}
        command = f"OPENCODE_CONFIG_CONTENT={shlex.quote(json.dumps(config))} opencode"
        config_path_hint = "opencode.json"
        config_snippet = json.dumps(config, indent=2)
        notes.append(
            "The command is for one session. The snippet, as opencode.json in a "
            "project, does the same for every session there."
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
        # No command: there is none that works.
        protocol = "openai_chat"
        command = ""
        notes = [
            "Cursor cannot use a model behind Manifold. It sends every request through "
            "its own servers, and those cannot reach an address on this computer.",
            "Cursor can use Manifold's tools (launch a GPU, run a job) over MCP: see "
            f"{guide('mcp-setup')} . For a coding agent on your own model, take Claude Code, "
            "Codex, OpenCode, Aider or manifold-agent.",
        ]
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
