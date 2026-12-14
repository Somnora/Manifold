"""The research-key vault: third-party API keys, one audited place.

THE PROBLEM (owner's words, 2026-08-17): research keys - YouTube, X, the
congress.gov keys behind Tally's pipeline - live scattered across every
agent's own dotfolder. Each new agent CLI means re-plumbing every key, and
a rotated key means hunting the copies. Manifold is the one thing every
agent on this machine already connects to, so the consolidated bucket
lives behind it: any client that can reach the guarded backend can list,
deposit, and fetch keys, and every fetch is audited with a purpose.

TWO FILES, TWO BLAST RADII - the load-bearing design point. Manifold's own
credentials (.env: the Lambda key, S3 keys, the API token) are never
reachable through this store. The vault reads exactly one file,
research-keys.env, so the handout endpoint STRUCTURALLY cannot leak the
backend's own secrets: a request for "lambda_api_key" is a 404, not a
disclosure, no matter who asks or why.

Values live in the FILE, never in SQLite (preferences.py's "never
secrets" rule) and never in a log or an audit row. SQLite holds only
annotation: note, provenance, last use. The file is deliberately
hand-editable - a human with a text editor is a supported client, so
rewrites preserve their comments and line order.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

from .config import env_line_problem

# Lowercase snake_case, like template parameter names. The name is an
# identifier agents pass around and templates may someday reference; a
# strict shape now beats escaping rules forever.
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")

_HEADER = (
    "# Manifold research keys. One NAME=value per line.\n"
    "# Managed from Settings and the research-key MCP tools; hand edits\n"
    "# (including these comments) are honored and preserved.\n"
)


def validate_name(name: str) -> str | None:
    """The complaint, or None if the name is fine."""
    # fullmatch: with match, "$" also matches before a final newline, so
    # "hf_token\n" passed and was stored under a name no route can read.
    if not NAME_RE.fullmatch(name):
        return (
            f"research-key names are lowercase snake_case, 1-63 chars "
            f"(a-z, 0-9, _), starting with a letter; got {name!r}"
        )
    return None


def validate_value(value: str) -> str | None:
    """The complaint, or None if the value is storable.

    Rejections instead of silent repair: stripping whitespace would MUTATE
    a secret, and a mutated secret fails downstream with an error that
    points at the wrong party. The one thing we refuse to guess about is
    the exact bytes of a credential.
    """
    if not value:
        return "an empty value is not a key; use DELETE to remove one"
    if len(value) > 4096:
        return "value exceeds 4096 chars; that is not an API key"
    if value != value.strip():
        return (
            "value has leading or trailing whitespace - almost always a "
            "paste artifact that would cause mystery auth failures "
            "downstream. Trim it and set again."
        )
    if any(ord(c) < 32 or ord(c) == 127 for c in value) or env_line_problem(value):
        # env_line_problem also refuses NEL and U+2028/U+2029: this file is
        # read back with str.splitlines(), which splits a line at them, so
        # the rest of the value would become another key.
        return ("value contains a line break or another control character "
                "(newline, tab, U+2028?); not storable")
    return None


class VaultFileError(Exception):
    """The vault file exists but cannot be read as text. The routes answer
    409 with this sentence; nothing is guessed or rewritten."""


class ResearchKeyStore:
    """File-backed key store. Synchronous by design: every operation is a
    single read-modify-replace with no awaits inside, so the asyncio
    backend cannot interleave two writers mid-rewrite."""

    def __init__(self, path: Path):
        self.path = Path(path)

    # -- reading ------------------------------------------------------------

    def _lines(self) -> list[str]:
        try:
            # utf-8-sig: an editor that saves with a byte-order mark would
            # otherwise glue it to the first line's name (round 15).
            data = self.path.read_bytes()
        except FileNotFoundError:
            return []
        except OSError as exc:
            raise VaultFileError(
                f"the research-key file {self.path} could not be read "
                f"({exc.strerror or type(exc).__name__}); nothing was changed."
            ) from exc
        bom = b"\xef\xbb\xbf" if data.startswith(b"\xef\xbb\xbf") else b""
        try:
            # A byte-order mark is not part of the first name (round 15).
            return data[len(bom):].decode("utf-8").splitlines()
        except UnicodeDecodeError as exc:
            # A hand edit in another encoding (Notepad's "ANSI"). Nothing is
            # guessed or rewritten: the owner fixes the file (round 19). The
            # offset is counted in the file, BOM included (round 20).
            raise VaultFileError(
                f"the research-key file {self.path} is not valid UTF-8 (byte "
                f"{exc.start + len(bom)}); nothing was read or changed. Save "
                f"it as UTF-8 and try again.") from exc

    def _entries(self) -> dict[str, str]:
        entries: dict[str, str] = {}
        for line in self._lines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            name, _, value = stripped.partition("=")
            entries[name.strip()] = value
        return entries

    def names(self) -> dict[str, int]:
        """name -> value length. Presence and length are the ONLY facts
        this ever exports in bulk; values leave one at a time via get()."""
        return {name: len(value) for name, value in self._entries().items()}

    def get(self, name: str) -> str | None:
        return self._entries().get(name)

    # -- writing ------------------------------------------------------------

    def _write(self, lines: list[str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # A symlinked vault file keeps its link: the file it points to is
        # replaced, as the .env writer does since round 9 (review round 22:
        # the link was replaced by a plain file, and the target kept the
        # old secret after a rotation).
        target = Path(os.path.realpath(self.path))
        text = "\n".join(lines) + ("\n" if lines else "")
        # Atomic replace; the temp file is 0600 from birth so the value
        # never exists on disk world-readable, not even for a moment.
        try:
            fd, tmp = tempfile.mkstemp(dir=str(target.parent),
                                       prefix=".research-keys-")
        except PermissionError:
            # A folder no new file can be made in, holding a writable vault
            # file (a link into a read-only dotfiles folder): write it in
            # place, as the .env writer does (review round 23).
            self._write_in_place(target, text)
            return
        except OSError as exc:
            raise self._unwritable(target, exc) from exc
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
            os.replace(tmp, target)
        except BaseException as exc:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            if isinstance(exc, OSError):
                raise self._unwritable(target, exc) from exc
            raise

    def _write_in_place(self, target: Path, text: str) -> None:
        try:
            fh = open(target, "w", encoding="utf-8")
        except OSError as exc:
            raise self._unwritable(target, exc) from exc
        # The open emptied the file: from here a failure cannot say
        # "nothing was saved" (review round 24).
        try:
            with fh:
                fh.write(text)
        except OSError as exc:
            raise VaultFileError(
                f"writing the research-key file {self.path} in place failed part "
                f"way ({exc.strerror or type(exc).__name__}); the file may now be "
                f"incomplete: check it and set the keys again.") from exc

    def _unwritable(self, target: Path, exc: OSError) -> "VaultFileError":
        # A write error answers 409 with the reason, like a read error
        # (round 19), never a bare 500 (round 23: a dangling link, or a
        # link into a folder that cannot be written).
        where = (f"{self.path} (a link to {target})"
                 if str(target) != str(self.path) else str(self.path))
        return VaultFileError(
            f"the research-key file {where} cannot be written "
            f"({exc.strerror or type(exc).__name__}); nothing was saved.")

    def set(self, name: str, value: str) -> bool:
        """Upsert. Returns True if a value was replaced, False if created.
        Rewrites the first line holding the name and drops any later copy
        (a hand edit can leave two; get() reads the last, so a copy left
        behind would outlive the rotation). Comments and other lines stay
        verbatim."""
        lines = self._lines()
        if not lines:
            lines = _HEADER.splitlines()
        replaced = False
        out = []
        for line in lines:
            stripped = line.strip()
            if (not stripped.startswith("#") and "=" in stripped
                    and stripped.partition("=")[0].strip() == name):
                if not replaced:
                    out.append(f"{name}={value}")
                    replaced = True
                continue                # a later copy of the name is dropped
            out.append(line)
        if not replaced:
            out.append(f"{name}={value}")
        self._write(out)
        return replaced

    def delete(self, name: str) -> bool:
        lines = self._lines()
        kept = [
            line for line in lines
            if not ("=" in line.strip()
                    and not line.strip().startswith("#")
                    and line.strip().partition("=")[0].strip() == name)
        ]
        if len(kept) == len(lines):
            return False
        self._write(kept)
        return True
