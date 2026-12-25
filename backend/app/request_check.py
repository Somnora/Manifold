"""A request that asks for something no route reads is refused (Phase 193).

RequestModel does it for the fields of a body. This is the rest of a request:
FastAPI drops a query parameter that the route does not have, and a body that
it does not take. `DELETE /instances/{id}?dry_run=true` ended the instance.
"""

from __future__ import annotations

import json

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from starlette.requests import HTTPConnection

# Read by auth.py before any route: the token of a page that cannot set a
# header, and a download's nonce.
FOR_EVERY_ROUTE = frozenset({"token", "nonce"})


async def nothing_is_dropped(conn: HTTPConnection) -> None:
    """A dependency of the whole app: it runs before the route does.

    Not for /v1: its clients are other people's, and some send parameters that
    only their own servers know (Claude Code: ?beta=true)."""
    route = conn.scope.get("route")
    if (not isinstance(route, APIRoute) or not isinstance(conn, Request)
            or route.path.startswith("/v1/")):
        return
    known = _query_names(route)
    errors = [_error("query", name, "this request has no such parameter"
                     + (f"; it takes {', '.join(sorted(known))}" if known else ""))
              for name in dict.fromkeys(conn.query_params)
              if name not in known | FOR_EVERY_ROUTE]
    # A route that has the request itself reads its body itself (an upload).
    if (conn.method != "GET" and route.body_field is None
            and route.dependant.request_param_name is None
            and conn.headers.get("content-length") != "0"):
        errors += [_error("body", name, "this request takes no body"
                          + (f"; {', '.join(sorted(known))} go in its address, after "
                             f"a question mark" if known else ""))
                   for name in _fields(await conn.body())]
    if errors:
        raise RequestValidationError(errors)


def _error(place: str, name: str, why: str) -> dict:
    # The type of an unknown field in a body, so the answer leaves out the value.
    return {"type": "extra_forbidden", "loc": (place, name[:100]),
            "msg": f"Nothing was done: {why}"}


def _fields(body: bytes) -> list[str]:
    """The names in a JSON body, or what it is. An empty one asks for nothing:
    many clients send {} or null with every POST."""
    if not body.strip():
        return []
    try:
        said = json.loads(body)
    except (ValueError, RecursionError):
        return ["(not JSON)"]
    if isinstance(said, dict):
        return list(said)
    return ["(not an object)"] if said else []


def _query_names(route: APIRoute) -> frozenset[str]:
    def names(dependant) -> set[str]:
        return ({param.alias for param in dependant.query_params}
                | {name for inner in dependant.dependencies for name in names(inner)})
    return frozenset(names(route.dependant))
