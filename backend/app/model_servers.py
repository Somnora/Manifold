"""Model servers of somebody's own, reached at an address (Phase 567): on another
computer, on a virtual machine, on a server they rent elsewhere. Which address is
taken, and what is wrong when nothing usable answers there. Manifold only asks
such a server; it never starts or stops one.

A key stands in .env under key_name(), never in the database."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit, urlunsplit

import httpx

from .model_client import window_of

NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
SECONDS = 8.0
_OWN_NETWORK = (".local", ".lan", ".internal", ".home.arpa", ".ts.net")
_TAILSCALE = ipaddress.ip_network("100.64.0.0/10")
_TUNNEL = ("llama-server, SGLang and Ollama answer only programs on their own computer "
           "unless they are told otherwise. An SSH tunnel reaches them without opening a "
           "port: run `ssh -N -L 8001:127.0.0.1:8000 you@the-server` with the port of "
           "the server in place of 8000, and enter http://127.0.0.1:8001 here.")


class NotAnAddress(ValueError):
    """What was typed cannot be the address of a model server."""


class NoServer(Exception):
    """No usable model server answers there. Says why, never with the key."""


def key_name(name: str) -> str:
    return "MODEL_SERVER_KEY_" + name.upper().replace("-", "_")


def address(text: str) -> str:
    """What stands before /models and /chat/completions: "http://10.0.0.5:8000/v1"
    for "10.0.0.5:8000"."""
    text = text.strip()
    none = NotAnAddress("This is no address of a server. One looks like "
                        "http://192.168.1.20:8000 or https://models.example.com/v1.")
    try:
        parts = urlsplit(text if "://" in text else f"http://{text}")
    except ValueError:                  # "http://[abc", of which only the end is missing
        raise none from None
    try:
        host, _port = parts.hostname, parts.port
    except ValueError:
        raise NotAnAddress("The port in this address is no number up to 65535.") from None
    if parts.scheme not in ("http", "https") or not host or re.search(r"[\s\x00-\x1f]", text):
        raise none
    if parts.username is not None or parts.password is not None:
        raise NotAnAddress("Leave the login out of the address. A key has a field of its own.")
    if parts.query or parts.fragment:
        raise NotAnAddress("Leave out what follows the ? or # in the address. A key has "
                           "a field of its own.")
    ip = _ip(host)
    if ip and (ip.is_link_local or ip.is_multicast or ip.is_unspecified):
        raise NotAnAddress(f"No model server can be reached at {host}.")
    path = parts.path.rstrip("/")
    for end in ("/chat/completions", "/completions", "/models"):
        path = path.removesuffix(end)
    return urlunsplit((parts.scheme, parts.netloc.lower(), path or "/v1", "", ""))


def _ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        return None


def _host(base_url: str) -> str:
    try:
        return (urlsplit(base_url).hostname or "").lower()
    except ValueError:
        return ""


def is_here(base_url: str) -> bool:
    """On this computer, as far as the address says. A tunnel begins here too."""
    host = _host(base_url)
    ip = _ip(host)
    return host == "localhost" or bool(ip and ip.is_loopback)


def read_along(base_url: str) -> str:
    """Why others can read what is sent there, "" when they cannot or when it stays
    in a network of one's own."""
    host = _host(base_url)
    ip = _ip(host)
    own = (ip.is_private or ip in _TAILSCALE) if ip else (
        "." not in host or host.endswith(_OWN_NETWORK))
    if base_url.startswith("https:") or own:
        return ""
    return ("This connection is not encrypted (http), and it leaves your own network: what "
            "you ask, what the model answers and the key can be read on the way. Use "
            "https, or an SSH tunnel.")


def listed(body: object) -> dict[str, int | None] | None:
    """The models in an answer to /models and how many tokens each reads, where the
    server says so. None when it is no such answer. An Ollama without a
    model says {"data": null}."""
    if not isinstance(body, dict) or "data" not in body:
        return None
    rows = body["data"] or []
    if not isinstance(rows, list):
        return None
    found: dict[str, int | None] = {}
    for row in rows:
        if isinstance(row, dict) and row.get("id"):
            found[str(row["id"])] = window_of(row)
    return found


async def look(base_url: str, key: str = "") -> list[str]:
    """The models that answer there. Redirects are not followed: the key would go along."""
    try:
        async with httpx.AsyncClient(timeout=SECONDS) as http:
            answer = await http.get(f"{base_url}/models",
                                    headers={"Authorization": f"Bearer {key}"} if key else {})
    except httpx.TimeoutException:
        raise NoServer(f"{base_url} gave no answer within {SECONDS:.0f} seconds. Is the "
                       f"computer on, and does its firewall let this one in? {_TUNNEL}") from None
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        if "certificate" in str(exc).lower():
            raise NoServer(f"The certificate of {base_url} is not one that this computer "
                           f"trusts, so nothing was sent there.") from None
        raise NoServer(f"Nothing answers at {base_url}. Is the model server running? "
                       f"{_TUNNEL}") from None
    if answer.status_code in (401, 403):
        raise NoServer("The server does not accept this key." if key
                       else "The server wants a key. Enter it below the address.")
    if answer.status_code != 200:
        raise NoServer(f"{base_url}/models answered HTTP {answer.status_code}. The address "
                       f"of most model servers ends in /v1.")
    try:
        models = listed(answer.json())
    except ValueError:
        models = None
    if models is None:
        raise NoServer(f"Something answers at {base_url}, but it is no server with an "
                       f"OpenAI-compatible API: it has no list of models.")
    return list(models)
