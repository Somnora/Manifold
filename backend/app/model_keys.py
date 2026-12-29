"""The keys of the services that have models (Phase 449): Hugging Face, for models
with a license, and the APIs in config.yaml's hub.api_brains. A key is tried with a
question that costs nothing before it is saved. What a service answers is never
passed on, because it can quote the key."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import httpx

from .config import HubSettings
from .hf_lookup import HF_BASE

HF_TOKEN = "HF_TOKEN"
_ANTHROPIC = "api.anthropic.com"
_TITLES = {_ANTHROPIC: "Anthropic", "api.openai.com": "OpenAI",
           "generativelanguage.googleapis.com": "Google"}


@dataclass(frozen=True)
class Service:
    title: str
    url: str        # answers only somebody with a key, and asks no model


class KeyRefused(Exception):
    """The service does not know this key."""


class KeyNotTried(Exception):
    """The service gave no answer."""


def services(hub: HubSettings) -> dict[str, Service]:
    """By the name that the key has in .env."""
    found = {HF_TOKEN: Service("Hugging Face", f"{HF_BASE}/api/whoami-v2")}
    for brain in hub.api_brains:
        if brain.api_key_env:
            found.setdefault(brain.api_key_env, Service(
                _TITLES.get(urlsplit(brain.base_url).hostname or "", brain.name),
                f"{brain.base_url.rstrip('/')}/models"))
    return found


async def _get(url: str, headers: dict) -> tuple[int, Any]:
    # Redirects are not followed: the key would go along.
    async with httpx.AsyncClient(timeout=15.0) as http:
        answer = await http.get(url, headers=headers)
    try:
        return answer.status_code, answer.json()
    except ValueError:
        return answer.status_code, None


async def try_key(service: Service, key: str) -> tuple[bool, str]:
    """Whether it is known to work, and what else the person should know."""
    headers = ({"x-api-key": key, "anthropic-version": "2023-06-01"}
               if urlsplit(service.url).hostname == _ANTHROPIC
               else {"Authorization": f"Bearer {key}"})
    try:
        status, said = await _get(service.url, headers)
    except Exception as exc:    # noqa: BLE001 - its text can quote the key
        raise KeyNotTried(f"{service.title} did not answer ({type(exc).__name__}), "
                          f"so the key was not saved. Try again.") from None
    if status in (400, 401):    # Google says 400
        raise KeyRefused(f"{service.title} does not accept this key (HTTP {status}). "
                         f"Nothing was saved.")
    if status >= 500:
        raise KeyNotTried(f"{service.title} has a problem of its own (HTTP {status}), "
                          f"so the key was not saved. Try again.")
    if status >= 300:           # OpenAI: a key that may not list the models
        return False, (f"{service.title} answered HTTP {status}, so whether the key "
                       f"works shows when it is first used.")
    return True, _about_hf_token(said) if service.url.startswith(HF_BASE) else ""


def _about_hf_token(said: Any) -> str:
    try:
        token = said["auth"]["accessToken"]
        role, fine = token["role"], token.get("fineGrained") or {}
    except (KeyError, TypeError, AttributeError):
        return ""
    if role in ("write", "god"):
        return ("It may also change what is in your account. A token with the role "
                "Read is enough, and safer: it is sent to the GPU machines that "
                "serve a model.")
    if role == "fineGrained" and fine.get("canReadGatedRepos") is not True:
        return ("It does not say that it may read gated repos. Without that, a model "
                "with a license, such as Llama, stays closed to it: allow it at "
                f"{HF_BASE}/settings/tokens.")
    return ""
