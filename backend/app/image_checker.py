"""Pre-launch image preflight: does a template's container image actually
exist in its registry?

Checked from the backend BEFORE booting a GPU, so a typo'd or deleted image
(the whisper-batch ghcr failure that motivated this) fails the job
immediately instead of paying for an instance that then dies on `docker
pull`. It verifies ANONYMOUS pullability via the OCI/Docker Registry v2 API,
which is exactly what an instance does (no docker login is configured on
instances).

Policy: a definitive not-found / denied fails the job; anything we cannot
determine (network error, a registry that is busy) is fail-OPEN — a flaky
check must never become a wall in front of every launch.

Between the two (Phase 428): Docker Hub, ghcr.io, nvcr.io, quay.io and GitLab
do not say "not found" about a repository that they do not have. They ask for a
login, as for a private one (`needs_login`). A machine that Manifold starts for
one job has no login, so there it is as good as missing. On a machine that runs,
somebody may have logged in, or built the image there, so the job is sent.
"""

from __future__ import annotations

import abc
import logging
import re
import time
from dataclasses import dataclass

import httpx

logger = logging.getLogger("manifold.image_checker")

_MANIFEST_ACCEPT = ", ".join([
    "application/vnd.docker.distribution.manifest.v2+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.oci.image.index.v1+json",
])


@dataclass
class ImageCheck:
    image: str
    exists: bool | None      # True=found, False=definitively missing, None=undetermined
    detail: str
    # The manifest digest the registry answered with (its
    # Docker-Content-Digest header), "sha256:<64 hex>", or None when it did
    # not say. Phase 118: a cluster group pins every member to it.
    digest: str | None = None
    # Nobody without a login gets it: a misspelled name, or a private image.
    needs_login: bool = False

    @property
    def definitely_missing(self) -> bool:
        return self.exists is False


def _named(api_host: str) -> str:
    return "Docker Hub" if api_host == "registry-1.docker.io" else api_host


def parse_image_ref(ref: str) -> tuple[str, str, str]:
    """Split a docker image reference into (registry_api_host, repository,
    reference). Handles the docker.io defaults (library/ prefix, the
    registry-1 API host) and bare tags vs digests."""
    if "@" in ref:                       # name@sha256:...
        name, reference = ref.split("@", 1)
        # name:tag@sha256:...: Docker goes by the digest and leaves the tag.
        head, slash, last = name.rpartition("/")
        name = head + slash + last.split(":", 1)[0]
    else:
        last = ref.rsplit("/", 1)[-1]
        if ":" in last:                  # a tag on the final path component
            name, reference = ref.rsplit(":", 1)
        else:
            name, reference = ref, "latest"
    parts = name.split("/", 1)
    if len(parts) == 2 and ("." in parts[0] or ":" in parts[0]
                            or parts[0] == "localhost"):
        registry, repo = parts
    else:
        registry, repo = "docker.io", name
    if registry == "docker.io":
        api_host = "registry-1.docker.io"
        if "/" not in repo:              # official images live under library/
            repo = "library/" + repo
    else:
        api_host = registry
    return api_host, repo, reference


_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def _digest_header(resp: httpx.Response) -> str | None:
    """The manifest digest a registry reported, when it is well formed."""
    value = (resp.headers.get("Docker-Content-Digest") or "").strip().lower()
    return value if _DIGEST_RE.fullmatch(value) else None


class ImageChecker(abc.ABC):
    @abc.abstractmethod
    async def image_exists(self, image: str) -> ImageCheck:
        """Whether `image` (a docker ref) can be pulled anonymously."""


class RealImageChecker(ImageChecker):
    """Queries the Registry v2 API over HTTPS. Results are cached briefly so a
    burst of jobs on the same image does not re-hit the registry."""

    def __init__(self, *, timeout: float = 10.0, cache_ttl: float = 300.0):
        self._timeout = timeout
        self._ttl = cache_ttl
        self._cache: dict[str, tuple[float, ImageCheck]] = {}

    async def image_exists(self, image: str) -> ImageCheck:
        now = time.monotonic()
        cached = self._cache.get(image)
        if cached and now - cached[0] < self._ttl:
            return cached[1]
        result = await self._check(image)
        # Not kept when it cannot be pulled: whoever pushes it, or makes it
        # public, queues the job again right away.
        if not (result.definitely_missing or result.needs_login):
            self._cache[image] = (now, result)
        return result

    async def _check(self, image: str) -> ImageCheck:
        try:
            api_host, repo, ref = parse_image_ref(image)
        except Exception as exc:  # noqa: BLE001 - never raise into the caller
            return ImageCheck(image, None, f"unparseable image ref: {exc}")
        url = f"https://{api_host}/v2/{repo}/manifests/{ref}"
        headers = {"Accept": _MANIFEST_ACCEPT}
        try:
            async with httpx.AsyncClient(timeout=self._timeout,
                                         follow_redirects=True) as client:
                resp = await client.get(url, headers=headers)
                if resp.status_code == 401:
                    token, refused = await self._anon_token(client, resp)
                    if token is not None:
                        resp = await client.get(
                            url, headers={**headers,
                                          "Authorization": f"Bearer {token}"})
                        refused = resp.status_code == 401
                    if refused:
                        return ImageCheck(
                            image, None,
                            f"{_named(api_host)} gives it to nobody without a login: "
                            f"the name is misspelled, or the image is private",
                            needs_login=True)
                    if token is None:
                        return ImageCheck(
                            image, None, f"{_named(api_host)} gave no token to ask with")
                result = self._classify(image, resp.status_code, api_host)
                if result.exists:
                    result.digest = _digest_header(resp)
                return result
        except httpx.HTTPError as exc:
            return ImageCheck(image, None, f"registry check errored: {exc}")

    @staticmethod
    def _classify(image: str, status: int, api_host: str) -> ImageCheck:
        if status == 200:
            return ImageCheck(image, True, "manifest found")
        if status == 404:
            return ImageCheck(image, False,
                              f"tag/repository not found in {_named(api_host)}")
        if status == 403:
            # ghcr and others return 403/denied for a missing OR private image.
            # Instances pull anonymously, so either way it will not pull.
            return ImageCheck(
                image, False,
                f"not pullable anonymously from {_named(api_host)} (missing or private)")
        return ImageCheck(image, None,
                          f"unexpected registry status {status} from {_named(api_host)}")

    @staticmethod
    async def _anon_token(client: httpx.AsyncClient,
                          resp: httpx.Response) -> tuple[str | None, bool]:
        """Follow a Bearer WWW-Authenticate challenge to fetch an anonymous
        pull token (docker.io, ghcr.io, ...). The second value: the registry
        refused one, which is not the same as not getting one."""
        header = resp.headers.get("WWW-Authenticate", "")
        if not header.lower().startswith("bearer "):
            return None, header.lower().startswith("basic ")
        parts: dict[str, str] = {}
        for kv in header[len("bearer "):].split(","):
            if "=" in kv:
                k, v = kv.split("=", 1)
                parts[k.strip()] = v.strip().strip('"')
        realm = parts.get("realm")
        if not realm:
            return None, False
        params = {k: parts[k] for k in ("service", "scope") if parts.get(k)}
        try:
            tr = await client.get(realm, params=params)
            if tr.status_code != 200:
                return None, tr.status_code in (401, 403)
            data = tr.json()
            return data.get("token") or data.get("access_token"), False
        except (httpx.HTTPError, ValueError, AttributeError):
            return None, False


class MockImageChecker(ImageChecker):
    """Offline checker for tests and mock mode. Approves everything except a
    configured set of missing/undetermined/private images. `digests` maps an image
    to the digest the mock registry answers with (none by default: a found
    image whose digest the registry did not report)."""

    def __init__(self, *, missing: set[str] = frozenset(),
                 undetermined: set[str] = frozenset(),
                 private: set[str] = frozenset(),
                 digests: dict[str, str] | None = None):
        self.missing = set(missing)
        self.undetermined = set(undetermined)
        self.private = set(private)
        self.digests = dict(digests or {})
        self.checked: list[str] = []

    async def image_exists(self, image: str) -> ImageCheck:
        self.checked.append(image)
        if image in self.undetermined:
            return ImageCheck(image, None, "undetermined (mock)")
        if image in self.private:
            return ImageCheck(image, None, "needs a login (mock)", needs_login=True)
        if image in self.missing:
            return ImageCheck(image, False, "not found (mock)")
        return ImageCheck(image, True, "found (mock)",
                          digest=self.digests.get(image))
