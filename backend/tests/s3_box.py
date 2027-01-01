"""A stand-in for Lambda's S3 adapter that the real boto3 talks to over HTTP.

It knows what S3AdapterStorage asks for and nothing else. `gone` is for how
many requests it does not answer, `cut_at` breaks the next download off after
so many bytes, and `lose_the_answer` does what it was asked and says nothing.
"""

from __future__ import annotations

import re
import threading
from datetime import UTC, datetime
from email.utils import formatdate
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlsplit

import boto3
from botocore.config import Config

from app.storage import S3AdapterStorage


class S3Box:
    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.versions: dict[str, int] = {}
        self.uploads: dict[str, dict[int, bytes]] = {}
        self.asked: list[str] = []
        self.gone = 0
        self.cut_at: int | None = None
        self.lose_the_answer = ""       # to the first request that begins so
        box = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):
                pass

            def answer(self, status: int, body: bytes = b"", **headers):
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name.replace("_", "-"), value)
                if "Content_Length" not in headers:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def hang_up(self):
                self.close_connection = True

            def handle_one(self):
                box.serve(self)

            do_GET = do_HEAD = do_PUT = do_POST = do_DELETE = handle_one

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    def storage(self) -> S3AdapterStorage:
        """The real one, but for its address and its patience."""
        storage = S3AdapterStorage(region="us-east-2", bucket="fs-1", access_key_id="AKID",
                                   secret_access_key="a-secret-key")
        asks = storage._s3.meta.config
        storage._s3 = boto3.client(
            "s3", endpoint_url=f"http://127.0.0.1:{self.server.server_port}",
            region_name="us-east-2", aws_access_key_id="AKID",
            aws_secret_access_key="a-secret-key",
            config=asks.merge(Config(read_timeout=5, retries={"total_max_attempts": 1})))
        return storage

    def put(self, key: str, data: bytes) -> None:
        self.files[key] = data
        self.versions[key] = self.versions.get(key, 0) + 1

    def _mark(self, key: str) -> str:
        return f'"{key}-{self.versions[key]}"'

    def serve(self, http) -> None:
        address = urlsplit(http.path)
        key = unquote(address.path).removeprefix("/fs-1").removeprefix("/")
        query = {name: values[0] for name, values in
                 parse_qs(address.query, keep_blank_values=True).items()}
        body = http.rfile.read(int(http.headers.get("Content-Length") or 0))
        asked = " ".join([http.command, key, *(
            f"{name}={query[name]}" for name in ("uploads", "partNumber", "uploadId", "prefix")
            if name in query)])
        self.asked.append(asked)
        if self.gone:
            self.gone -= 1
            return http.hang_up()
        lost = bool(self.lose_the_answer) and asked.startswith(self.lose_the_answer)
        if lost:
            self.lose_the_answer = ""
        answer = self._do(http, key, query, body)
        return http.hang_up() if lost else answer()

    def _do(self, http, key, query, body):
        upload = query.get("uploadId")
        if upload is not None and upload not in self.uploads:
            return self._no(http, 404, "NoSuchUpload")
        if http.command == "PUT" and upload:
            self.uploads[upload][int(query["partNumber"])] = body
            return lambda: http.answer(200, ETag=f'"part-{query["partNumber"]}"')
        if http.command == "PUT":
            self.put(key, body)
            return lambda: http.answer(200, ETag=self._mark(key))
        if http.command == "POST" and "uploads" in query:
            name = f"u{len(self.uploads) + 1}"
            self.uploads[name] = {}
            return lambda: http.answer(200, (
                f"<InitiateMultipartUploadResult><UploadId>{name}</UploadId>"
                f"</InitiateMultipartUploadResult>").encode())
        if http.command == "POST":
            named = re.findall(rb"<PartNumber>(\d+)</PartNumber>", body)
            parts = self.uploads.pop(upload)
            self.put(key, b"".join(parts[int(number)] for number in named))
            return lambda: http.answer(200, b"<CompleteMultipartUploadResult/>")
        if http.command == "DELETE" and upload:
            del self.uploads[upload]
            return lambda: http.answer(204)
        if http.command == "DELETE":    # S3 says the same when there was none
            self.files.pop(key, None)
            return lambda: http.answer(204)
        if "list-type" in query:
            return lambda: http.answer(200, self._list(query.get("prefix", ""), query.get("delimiter", "")))
        if key not in self.files:
            return self._no(http, 404, "NoSuchKey")
        return lambda: self._give(http, key)

    @staticmethod
    def _no(http, status, code):
        body = b"" if http.command == "HEAD" else (
            f"<Error><Code>{code}</Code><Message>no</Message></Error>".encode())
        return lambda: http.answer(status, body)

    def _changed(self, key: str) -> float:
        return 1_798_000_000 + self.versions[key]

    def _list(self, prefix: str, delimiter: str) -> bytes:
        keys = [key for key in sorted(self.files) if key.startswith(prefix)]
        folders = []
        if delimiter:
            below = [key for key in keys if delimiter in key[len(prefix):]]
            folders = list(dict.fromkeys(
                prefix + key[len(prefix):].partition(delimiter)[0] + delimiter for key in below))
            keys = [key for key in keys if key not in below]
        return ("<ListBucketResult><EncodingType>url</EncodingType>"
                "<IsTruncated>false</IsTruncated>" + "".join(
                    f"<Contents><Key>{quote(key)}</Key><Size>{len(self.files[key])}</Size>"
                    f"<LastModified>{datetime.fromtimestamp(self._changed(key), UTC):%FT%TZ}"
                    f"</LastModified></Contents>"
                    for key in keys)
                + "".join(f"<CommonPrefixes><Prefix>{quote(folder)}</Prefix></CommonPrefixes>"
                          for folder in folders)
                + "</ListBucketResult>").encode()

    def _give(self, http, key):
        data, first = self.files[key], 0
        wanted = re.fullmatch(r"bytes=(\d+)-", http.headers.get("Range") or "")
        headers = {"ETag": self._mark(key),
                   "Last_Modified": formatdate(self._changed(key), usegmt=True)}
        if wanted:
            first = int(wanted[1])
            headers["Content_Range"] = f"bytes {first}-{len(data) - 1}/{len(data)}"
        rest = data[first:]
        headers["Content_Length"] = str(len(rest))
        if http.command == "HEAD":
            return http.answer(200, **headers)
        if self.cut_at is not None:
            rest, self.cut_at = rest[:self.cut_at], None
            http.close_connection = True
        http.answer(206 if wanted else 200, rest, **headers)
