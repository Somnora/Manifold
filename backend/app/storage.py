"""Persistent-filesystem access via Lambda's Filesystem S3 Adapter.

Lets the dashboard browse, fetch, send and delete files on a persistent
filesystem with NO instance running. What a whole transfer does about a line
that breaks is in storage_transfer.py. Facts from the Lambda docs:
- Regional endpoints: https://files.<region>.lambda.com. Only a few regions have
  one (docs.lambda.com/platform/regions); the address of any other does not exist.
- A key pair is made for one region.
- It works for filesystems made in March 2025 or later.
- Each filesystem's UUID is its bucket name.
- boto3 needs checksum calculation/validation set to "when_required" or the
  adapter returns NotImplemented errors.

boto3 is synchronous; API routes call these methods via a worker thread
(starlette's run_in_threadpool) so the event loop is never blocked.
"""

from __future__ import annotations

import abc
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from botocore.parsers import ResponseParserError
from urllib3.exceptions import NameResolutionError

# A filesystem can hold a million files, and the page shows what it gets.
LIST_LIMIT = 5000

WITHOUT_IT = ("Files are still browsable whenever a machine with this filesystem is "
              "running: use its Files panel, or the agent's list_persistent_files, which "
              "goes over SSH.")


@dataclass
class StoredFile:
    key: str
    size_bytes: int
    last_modified: str  # ISO 8601


class Reading(abc.ABC):
    """A file while it is read, from some byte of it on."""

    total: int      # of the whole file
    mark: str       # another one when the file was changed

    @abc.abstractmethod
    def read(self, size: int) -> bytes: ...

    @abc.abstractmethod
    def close(self) -> None: ...


class StorageError(Exception):
    """Why the storage did not do it. `kind`: "no_address" (Lambda has no file
    access in this region), "keys" (not accepted), "refused" (another no), or
    "silent" (no usable answer: what it did is not known)."""

    STATUS = {"no_address": 503, "keys": 502, "refused": 502, "silent": 504}

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.status = self.STATUS[kind]


class StorageClient(abc.ABC):
    """The files on one persistent filesystem."""

    @abc.abstractmethod
    def list_files(self, prefix: str = "", limit: int | None = None) -> list[StoredFile]: ...

    @abc.abstractmethod
    def list_folder(self, folder: str, limit: int) -> tuple[list[str], list[StoredFile]]:
        """The names of the folders right in `folder` ("" or "a/b/"), and its own
        files. Also where there are too many files below it to list them all."""

    @abc.abstractmethod
    def delete_file(self, key: str) -> None: ...

    @abc.abstractmethod
    def look(self, key: str) -> StoredFile | None:
        """The file, or None when there is none of that name."""

    @abc.abstractmethod
    def read(self, key: str, offset: int = 0) -> Reading:
        """KeyError when there is none of that name."""

    @abc.abstractmethod
    def put(self, key: str, data: bytes) -> None:
        """A whole file at once. It takes the place of one of its name."""

    # A large one in parts. Nothing of it is there before `finish`.

    @abc.abstractmethod
    def begin(self, key: str) -> str:
        """Returns the name of this upload, which the others want."""

    @abc.abstractmethod
    def put_part(self, key: str, upload: str, number: int, data: bytes) -> str:
        """`number` counts from 1. Returns the part's mark, for `finish`."""

    @abc.abstractmethod
    def finish(self, key: str, upload: str, marks: list[str]) -> None: ...

    @abc.abstractmethod
    def give_up(self, key: str, upload: str) -> None: ...


class S3Reading(Reading):
    def __init__(self, storage: S3AdapterStorage, answer: dict, offset: int):
        self._storage, self._body = storage, answer["Body"]
        self.mark = answer.get("ETag", "")
        if not offset:
            self.total = answer["ContentLength"]
            return
        first, _, total = answer.get("ContentRange", "").partition("/")
        if not first.startswith(f"bytes {offset}-") or not total.isdigit():
            self.close()
            raise StorageError("refused", (
                f"Lambda's file access was asked for a file from byte {offset} on "
                f"and sent something else."))
        self.total = int(total)

    def read(self, size: int) -> bytes:
        with self._storage.in_words("read a file of"):
            return self._body.read(size)

    def close(self) -> None:
        self._body.close()


class S3AdapterStorage(StorageClient):
    def __init__(self, *, region: str, bucket: str, access_key_id: str,
                 secret_access_key: str):
        if not access_key_id or not secret_access_key:
            raise ValueError("Lambda's storage credentials (S3 Adapter Keys) are not set")
        self._bucket = bucket
        self._region = region
        self._s3 = boto3.client(
            "s3",
            endpoint_url=f"https://files.{region}.lambda.com",
            region_name=region,
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            config=Config(
                signature_version="s3v4",
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
                # Unset, a server that never answers is waited for five times
                # a minute long, with somebody in front of the page.
                connect_timeout=10,
                read_timeout=30,
                retries={"total_max_attempts": 2, "mode": "standard"},
            ),
        )

    def check(self) -> None:
        """Raises StorageError unless these keys open this filesystem."""
        with self.in_words("open"):
            self._s3.list_objects_v2(Bucket=self._bucket, MaxKeys=1)

    @staticmethod
    def _file(obj: dict) -> StoredFile:
        return StoredFile(key=obj["Key"], size_bytes=obj["Size"],
                          last_modified=obj["LastModified"].isoformat())

    def list_files(self, prefix: str = "", limit: int | None = None) -> list[StoredFile]:
        files: list[StoredFile] = []
        with self.in_words("list the files of"):
            paginator = self._s3.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self._bucket, Prefix=prefix):
                files += [self._file(obj) for obj in page.get("Contents", [])]
                if limit is not None and len(files) >= limit:
                    return files[:limit]
        return files

    def list_folder(self, folder: str, limit: int) -> tuple[list[str], list[StoredFile]]:
        names: list[str] = []
        files: list[StoredFile] = []
        with self.in_words("list a folder of"):
            pages = self._s3.get_paginator("list_objects_v2").paginate(
                Bucket=self._bucket, Prefix=folder, Delimiter="/")
            for page in pages:
                names += [p["Prefix"][len(folder):-1] for p in page.get("CommonPrefixes", [])]
                files += [self._file(obj) for obj in page.get("Contents", []) if obj["Key"] != folder]
                if len(names) + len(files) >= limit:
                    break
        return names, files

    def delete_file(self, key: str) -> None:
        with self.in_words("delete a file of"):
            self._s3.delete_object(Bucket=self._bucket, Key=key)

    def look(self, key: str) -> StoredFile | None:
        with self.in_words("look at a file of"):
            try:
                found = self._s3.head_object(Bucket=self._bucket, Key=key)
            except ClientError as exc:
                if exc.response["ResponseMetadata"]["HTTPStatusCode"] == 404:
                    return None
                raise
        return StoredFile(key=key, size_bytes=found["ContentLength"],
                          last_modified=found["LastModified"].isoformat())

    def read(self, key: str, offset: int = 0) -> Reading:
        part = {"Range": f"bytes={offset}-"} if offset else {}
        with self.in_words("read a file of"):
            try:
                answer = self._s3.get_object(Bucket=self._bucket, Key=key, **part)
            except self._s3.exceptions.NoSuchKey:
                raise KeyError(key) from None
        return S3Reading(self, answer, offset)

    def put(self, key: str, data: bytes) -> None:
        with self.in_words("write to"):
            self._s3.put_object(Bucket=self._bucket, Key=key, Body=data)

    def begin(self, key: str) -> str:
        with self.in_words("write to"):
            return self._s3.create_multipart_upload(
                Bucket=self._bucket, Key=key)["UploadId"]

    def put_part(self, key: str, upload: str, number: int, data: bytes) -> str:
        with self.in_words("write to"):
            return self._s3.upload_part(Bucket=self._bucket, Key=key, UploadId=upload,
                                        PartNumber=number, Body=data)["ETag"]

    def finish(self, key: str, upload: str, marks: list[str]) -> None:
        parts = [{"PartNumber": number, "ETag": mark}
                 for number, mark in enumerate(marks, 1)]
        with self.in_words("write to"):
            self._s3.complete_multipart_upload(Bucket=self._bucket, Key=key, UploadId=upload,
                                               MultipartUpload={"Parts": parts})

    def give_up(self, key: str, upload: str) -> None:
        with self.in_words("write to"):
            self._s3.abort_multipart_upload(Bucket=self._bucket, Key=key, UploadId=upload)

    @contextmanager
    def in_words(self, what: str):
        try:
            yield
        except (ClientError, BotoCoreError, ResponseParserError) as exc:
            raise self._explained(exc, what) from exc

    def _explained(self, exc: Exception, what: str) -> StorageError:
        where = f"Lambda's file access in {self._region}"
        if isinstance(exc, ClientError):
            error = exc.response.get("Error", {})
            status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") or 0
            code = str(error.get("Code") or status)
            said = f"{code}: {str(error.get('Message') or 'no reason given')[:200]}"
            if status in (401, 403):
                return StorageError("keys", (
                    f"{where} did not accept the S3 keys ({said}). Lambda makes each key "
                    f"pair for one region, and this filesystem is in {self._region}."))
            if status < 500 and status != 429:
                old = (" It works for filesystems made in March 2025 or later."
                       if code == "NoSuchBucket" else "")
                return StorageError(
                    "refused", f"{where} refused to {what} this filesystem ({said}).{old}")
            return StorageError("silent", f"{where} could not {what} this filesystem just "
                                          f"now ({said}). Try again in a minute.")
        # A region without the service has no such name in the DNS. That this
        # computer is offline looks the same, but whoever asks has just read
        # Lambda's list of filesystems.
        if isinstance(getattr(exc, "kwargs", {}).get("error"), NameResolutionError):
            return StorageError("no_address", (
                f"Lambda offers file access without a running machine in some regions only "
                f"(docs.lambda.com/platform/regions), and {self._region} is not one of them. "
                f"{WITHOUT_IT}"))
        return StorageError("silent", (
            f"{where} gave no usable answer ({type(exc).__name__}). Lambda may have trouble, "
            f"or this computer may be offline. {WITHOUT_IT}"))


class MockReading(Reading):
    def __init__(self, data: bytes, mark: str, offset: int):
        self.total, self.mark = len(data), mark
        self._rest = data[offset:]

    def read(self, size: int) -> bytes:
        piece, self._rest = self._rest[:size], self._rest[size:]
        return piece

    def close(self) -> None:
        pass


class MockStorage(StorageClient):
    """In-memory stand-in for tests and mock-mode dashboard development."""

    def __init__(self, files: dict[str, int] | None = None):
        # key -> size_bytes
        self.files = files if files is not None else {
            "models/llama-3-8b/model.safetensors": 16_060_522_496,
            "datasets/interviews/day1.wav": 412_318_720,
            "outputs/whisper/day1.srt": 48_211,
        }
        self.modified: dict[str, str] = {}      # key -> when, where it is known
        self.contents: dict[str, bytes] = {}    # of what was really sent here
        self.uploads: dict[str, dict[int, bytes]] = {}      # not finished

    def list_files(self, prefix: str = "", limit: int | None = None) -> list[StoredFile]:
        return [
            StoredFile(key=k, size_bytes=v, last_modified=self.modified.get(
                k, "2026-07-10T00:00:00+00:00"))
            for k, v in sorted(self.files.items())
            if k.startswith(prefix)
        ][:limit]

    def list_folder(self, folder: str, limit: int) -> tuple[list[str], list[StoredFile]]:
        below = self.list_files(folder)
        names = [f.key[len(folder):].partition("/")[0] for f in below if "/" in f.key[len(folder):]]
        return list(dict.fromkeys(names)), [f for f in below if "/" not in f.key[len(folder):]]

    def delete_file(self, key: str) -> None:
        if key not in self.files:
            raise KeyError(key)
        del self.files[key]
        self.contents.pop(key, None)

    def look(self, key: str) -> StoredFile | None:
        return next((f for f in self.list_files(key) if f.key == key), None)

    def read(self, key: str, offset: int = 0) -> Reading:
        if key not in self.files:
            raise KeyError(key)
        if key not in self.contents:
            raise StorageError("refused", (
                "This is the demo: the file is invented, so there is nothing to download."))
        return MockReading(self.contents[key], self.modified.get(key, ""), offset)

    def put(self, key: str, data: bytes) -> None:
        self.files[key], self.contents[key] = len(data), data
        self.modified[key] = datetime.now(timezone.utc).isoformat()

    def begin(self, key: str) -> str:
        upload = f"upload-{len(self.uploads) + 1}"
        self.uploads[upload] = {}
        return upload

    def put_part(self, key: str, upload: str, number: int, data: bytes) -> str:
        self.uploads[upload][number] = data
        return f"part-{number}"

    def finish(self, key: str, upload: str, marks: list[str]) -> None:
        parts = self.uploads.pop(upload)
        self.put(key, b"".join(parts[number] for number in sorted(parts)))

    def give_up(self, key: str, upload: str) -> None:
        self.uploads.pop(upload, None)
