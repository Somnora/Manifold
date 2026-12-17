"""The JSON writer for every answer this app sends. It cannot fail.

Lives in its own module so main.py (the app's routes and error handlers)
and gateway_api.py (the /v1 routes, which relay a model server's own JSON)
share one writer; main.py imports gateway_api, so the class cannot live
in main.py and be used by both.
"""

from __future__ import annotations

import json
import logging
import math

from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

logger = logging.getLogger("manifold.safe_json")


class SafeJSONResponse(JSONResponse):
    """The JSON writer for every answer of this app. It cannot fail.

    What Starlette's JSONResponse can write is written exactly as it
    writes it, byte for byte. Three things it cannot write, each of which
    turned an answer into a 500:
    - a lone UTF-16 surrogate (an unpaired escape such as \\ud83d, which a
      refusal quotes back from the request): JSON may carry the escape,
      UTF-8 cannot encode the character;
    - NaN, Infinity and -Infinity (a value echoed from a request, or a row
      an older build stored): they are not JSON;
    - bytes and other objects (the raw body of a request that was not
      JSON, echoed in FastAPI's 422).

    The fallback writes ASCII with \\u escapes, so a surrogate survives the
    trip, and leaves out what JSON has no way to say: absent, never a
    stand-in value (see _writable). It is the app's default response class
    and the only one the error handlers build, so a stored NaN can make
    one field disappear from a shared GET, but cannot take the GET down."""

    # Said once per process at warning level, then at debug: a row an older
    # build stored with NaN is re-read on every poll of its list, and one
    # log line per poll would bury the rest of the log.
    _fallback_logged = False

    def render(self, content) -> bytes:
        try:
            return super().render(content)
        except (ValueError, TypeError, RecursionError) as exc:
            log = logger.debug if SafeJSONResponse._fallback_logged else logger.warning
            SafeJSONResponse._fallback_logged = True
            log("a JSON answer could not be written as it was (%s); sent "
                "with \\u escapes and without the values JSON cannot write "
                "(later ones are logged at debug level)", type(exc).__name__)
            return json.dumps(_writable_answer(content), ensure_ascii=True,
                              allow_nan=False, separators=(",", ":")).encode("ascii")


# Maximum container nesting depth accepted before handing untrusted JSON text
# to json.loads(). Python <=3.13 stops near 1,000 levels with RecursionError;
# Python 3.14 uses an iterative _json stack, so without an explicit depth cap
# deeply nested payloads would parse past every caller's RecursionError guard.
JSON_MAX_READ_DEPTH = 1000


def json_exceeds_depth(text: str, max_depth: int = JSON_MAX_READ_DEPTH) -> bool:
    """True when `text` nests JSON containers (`[` / `{`) deeper than
    `max_depth` outside string literals."""
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "[" or ch == "{":
            depth += 1
            if depth > max_depth:
                return True
        elif ch == "]" or ch == "}":
            if depth > 0:
                depth -= 1
    return False


def safe_json_loads(text: str | bytes | bytearray, *,
                    max_depth: int = JSON_MAX_READ_DEPTH, **kwargs):
    """json.loads with a deterministic nesting ceiling across Python 3.11-3.14+.

    Syntax errors occurring before depth crosses `max_depth` still raise
    JSONDecodeError; container nesting past `max_depth` always raises
    RecursionError so every caller's too-deep handling works identically on
    Python 3.14 (whose _json parser no longer uses C stack recursion)."""
    text_s = (text.decode("utf-8", "replace")
              if isinstance(text, (bytes, bytearray)) else text)
    try:
        value = json.loads(text, **kwargs)
    except json.JSONDecodeError as exc:
        if exc.pos > max_depth and json_exceeds_depth(text_s[:exc.pos], max_depth):
            raise RecursionError(
                f"JSON nesting exceeds {max_depth} levels"
            ) from exc
        raise
    if len(text_s) > max_depth * 2 and json_exceeds_depth(text_s, max_depth):
        raise RecursionError(f"JSON nesting exceeds {max_depth} levels")
    return value


_UNWRITABLE = object()
# json.dumps gives up (RecursionError) near 1,000 levels. Nothing this app
# answers with is nested 100 deep; a deeper value is left out like any
# other that cannot be written.
_WRITABLE_DEPTH = 100
# Python refuses to print an integer of more than 4300 digits (ValueError),
# which is a little over 14,000 bits. No request can carry one (the same
# limit stops it being read); this keeps the writer's promise anyway.
_WRITABLE_INT_BITS = 14000


def _writable_answer(content):
    """`content` without what JSON cannot write."""
    detail = content.get("detail") if isinstance(content, dict) else None
    if isinstance(detail, list):            # FastAPI's validation errors
        content = {**content, "detail": [
            _writable_error(error) if isinstance(error, dict) else error
            for error in detail]}
    cleaned = _writable(content, 0)
    return None if cleaned is _UNWRITABLE else cleaned


def _writable_error(error: dict) -> dict:
    """One validation error, as FastAPI would encode it. When it cannot be
    encoded, its `input` goes (the echo of what was sent: a part of it
    would show something the caller did not send), then its `ctx`."""
    for dropped in ((), ("input",), ("input", "ctx")):
        candidate = {k: v for k, v in error.items() if k not in dropped}
        try:
            encoded = jsonable_encoder(candidate)
            json.dumps(encoded, ensure_ascii=True, allow_nan=False)
            return encoded
        except (ValueError, TypeError, RecursionError):
            continue
    return {k: v for k, v in error.items() if k not in ("input", "ctx")}


def _writable(value, depth: int):
    """`value` with every part JSON cannot write removed. A dict loses the
    key. A list keeps its length (a missing item would shift the others)
    and holds null there instead."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value if value.bit_length() <= _WRITABLE_INT_BITS else _UNWRITABLE
    if isinstance(value, float):
        return value if math.isfinite(value) else _UNWRITABLE
    if depth >= _WRITABLE_DEPTH:
        return _UNWRITABLE
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            item = _writable(item, depth + 1)
            # json.dumps writes a scalar key as text. A key that is not a
            # scalar, or is itself unwritable, takes its entry with it.
            if (item is not _UNWRITABLE and isinstance(key, (str, int, float, bool))
                    and _writable(key, depth) is not _UNWRITABLE):
                cleaned[key] = item
        return cleaned
    if isinstance(value, (list, tuple)):
        items = [_writable(item, depth + 1) for item in value]
        return [None if item is _UNWRITABLE else item for item in items]
    return _UNWRITABLE                        # bytes, sets, any other object
