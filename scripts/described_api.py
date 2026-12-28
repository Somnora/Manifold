"""An API that is nothing but the description its owner publishes (OpenAPI).

check-lambda-api.py and check-shadeform-api.py run our real clients against it:
a request is compared with the description and answered with what that says.
"""

import json

import httpx


class Described:
    """`known` holds values by the name of their field, where a client wants more
    than "text": they are used if the description has such a field. `always`
    names fields that come with every answer although nobody promises them."""

    def __init__(self, description: dict, known: dict | None = None, always: tuple = ()):
        self.all, self.known = description, known or {}
        self.always = {*self.known, *always}
        self.every_field, self.wrong = True, []

    def schema(self, part: dict) -> dict:
        while "$ref" in part:
            found = self.all
            for name in part["$ref"].removeprefix("#/").split("/"):
                found = found[name]
            part = found
        return part

    def example(self, part: dict):
        part = self.schema(part)
        for some in ("anyOf", "oneOf", "allOf"):
            if some in part:
                return self.example(part[some][-1])     # null, where it may be
        if "const" in part:
            return part["const"]
        if "enum" in part:
            return part["enum"][0]
        kind = part.get("type")
        if isinstance(kind, list):                      # ["array", "null"]
            kind = kind[0]
        if kind == "object" or "properties" in part:
            fields, needed = part.get("properties", {}), part.get("required", [])
            made = {name: self.known[name] if name in self.known else self.example(field)
                    for name, field in fields.items()
                    if self.every_field or name in needed or name in self.always}
            if isinstance(part.get("additionalProperties"), dict):
                made["some-name"] = self.example(part["additionalProperties"])
            return made
        if kind == "array":
            return [self.example(part["items"])]
        return {"integer": 1, "number": 1.0, "boolean": True, "null": None}.get(kind, "text")

    def compare(self, path: str, sent: dict, takes: dict) -> None:
        """What is sent, also inside of it, against what may be sent."""
        takes = self.schema(takes)
        fields = takes.get("properties", {})
        for name, value in sent.items():
            if name not in fields:
                self.wrong.append(f"{path} does not take {name}")
                continue
            field = self.schema(fields[name])
            if field.get("deprecated") or fields[name].get("deprecated") \
                    or field.get("description", "").startswith("Deprecated"):
                self.wrong.append(f"{path}: {name} is deprecated")
            if isinstance(value, dict) and "properties" in field:
                self.compare(f"{path}: {name}", value, field)
        self.wrong += [f"{path} wants {name} too" for name in takes.get("required", [])
                       if name not in sent]

    def __call__(self, request: httpx.Request) -> httpx.Response:
        way, here = request.method.lower(), request.url.path.split("/")
        for path, ways in self.all["paths"].items():
            parts = path.split("/")
            if way in ways and len(parts) == len(here) and all(
                    a == b or a.startswith("{") for a, b in zip(parts, here)):
                break
        else:
            self.wrong.append(f"there is no {request.method} {request.url.path}")
            return httpx.Response(404, json={"error": {"code": "none", "message": ""}})
        call = ways[way]
        if call.get("deprecated"):
            self.wrong.append(f"{request.method} {path} is deprecated")
        asked = {self.schema(p)["name"] for p in call.get("parameters", [])}
        self.wrong += [f"{path} has no parameter {name}" for name in request.url.params
                       if name not in asked]
        sent = json.loads(request.content or b"{}")
        if sent:
            self.compare(path, sent,
                         call["requestBody"]["content"]["application/json"]["schema"])
        answer = call["responses"]["200"].get("content")
        if not answer:
            return httpx.Response(200)                  # an empty body, as described
        return httpx.Response(200, json=self.example(answer["application/json"]["schema"]))
