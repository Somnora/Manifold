"""Why Lambda's file storage did not answer reaches the person (Phase 430).

The older tests replace boto3's client. Here boto3 is the real one: what goes
out to the network is answered here instead, in the words that Lambda's own
addresses gave to made-up keys on 2026-12-29.
"""

import io
import socket
from types import SimpleNamespace

import pytest
from botocore.awsrequest import AWSResponse
from botocore.httpsession import URLLib3Session

import app.main
from app.lambda_api import FilesystemInfo, MockLambdaClient
from app.storage import LIST_LIMIT, S3AdapterStorage, StorageError
from tests.conftest import make_settings


def error(code, message=""):
    return f"<Error><Code>{code}</Code><Message>{message}</Message></Error>"


UNKNOWN_KEY = (403, error("InvalidAccessKeyId",
                          "The AWS access key Id you provided does not exist in our records."))
EMPTY = (200, "<ListBucketResult><IsTruncated>false</IsTruncated></ListBucketResult>")


class Raw(io.BytesIO):
    def stream(self, *_args, **_kwargs):
        yield self.read()


@pytest.fixture
def lambda_says(monkeypatch):
    """Answers by region; `asked` holds what was sent."""
    answers, asked = {}, []

    def send(_self, request):
        asked.append((request.method, request.url))
        status, body = answers[request.url.split("/")[2].split(".")[1]]
        return AWSResponse(request.url, status, {}, Raw(body.encode()))
    monkeypatch.setattr(URLLib3Session, "send", send)
    never_waits(monkeypatch)
    answers["asked"] = asked
    return answers


def never_waits(monkeypatch):
    """boto3 between two tries, and nobody else: without its sleep every thread
    that waits for something would run without a pause (Phase 496)."""
    monkeypatch.setattr("botocore.endpoint.time", SimpleNamespace(sleep=lambda _s: None))


def storage(region="us-east-2"):
    return S3AdapterStorage(region=region, bucket="fs-1", access_key_id="AKID",
                            secret_access_key="a-secret-key")


@pytest.mark.parametrize("answer, kind, words", [
    (UNKNOWN_KEY, "keys", "did not accept the S3 keys (InvalidAccessKeyId"),
    ((403, error("SignatureDoesNotMatch", "wrong")), "keys", "this filesystem is in us-east-2"),
    ((404, error("NoSuchBucket", "none")), "refused", "made in March 2025 or later"),
    ((400, error("InvalidArgument", "no")), "refused", "(InvalidArgument: no)"),
    ((503, error("SlowDown", "wait")), "silent", "Try again in a minute"),
    ((500, ""), "silent", "Try again in a minute"),
])
def test_each_no_has_its_reason(lambda_says, answer, kind, words):
    lambda_says["us-east-2"] = answer
    for act in (storage().list_files, storage().check, lambda: storage().delete_file("a")):
        with pytest.raises(StorageError) as said:
            act()
        assert said.value.kind == kind and words in str(said.value)
        assert "a-secret-key" not in str(said.value) and "AKID" not in str(said.value)


def test_a_page_of_somebody_else_is_no_list(lambda_says):
    """A hotel's login page, say. boto3 itself makes an error of it."""
    lambda_says["us-east-2"] = (200, "<html><p>Welcome")
    with pytest.raises(StorageError) as said:
        storage().list_files()
    assert said.value.kind == "silent"


def test_a_region_without_file_access_is_named_as_that(monkeypatch):
    looked_up = []

    def nobody(host, *_args, **_kwargs):
        looked_up.append(host)
        raise socket.gaierror(8, "nodename nor servname provided, or not known")
    monkeypatch.setattr(socket, "getaddrinfo", nobody)
    never_waits(monkeypatch)
    with pytest.raises(StorageError) as said:
        storage("us-east-1").list_files()
    assert said.value.kind == "no_address"
    assert "us-east-1 is not one of them" in str(said.value) and "Files panel" in str(said.value)
    assert set(looked_up) == {"files.us-east-1.lambda.com"} and len(looked_up) <= 2


def test_an_address_where_nobody_answers_is_another_thing(monkeypatch):
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo",
                        lambda _host, _port, *rest, **more: real("127.0.0.1", 9, *rest, **more))
    never_waits(monkeypatch)
    with pytest.raises(StorageError) as said:
        storage("us-south-3").list_files()
    assert said.value.kind == "silent" and "gave no usable answer" in str(said.value)


def test_nobody_waits_for_minutes():
    config = storage()._s3.meta.config
    assert config.connect_timeout * config.retries["total_max_attempts"] <= 20


# -- the routes ----------------------------------------------------------------------


def disk(name, region):
    return FilesystemInfo(id=f"id-{name}", name=name, mount_point=f"/lambda/nfs/{name}",
                          region=region, is_in_use=False)


@pytest.fixture
def real_mode(tmp_path, monkeypatch, lambda_says):
    """The app as it runs for real, with a made-up cloud behind it."""
    from fastapi.testclient import TestClient
    from app.main import create_app
    monkeypatch.setattr(app.main, "update_env_file", lambda *_a, **_k: None)

    def start(*disks):
        cloud = MockLambdaClient(filesystems=list(disks))
        return TestClient(create_app(
            settings=make_settings(tmp_path, s3_access_key_id="AKID",
                                   s3_secret_access_key="a-secret-key"),
            lambda_client=cloud))
    return start


KEYS = {"access_key_id": "AKNEW", "secret_access_key": "another-secret"}


def test_the_storage_page_gets_the_reason(real_mode, lambda_says):
    lambda_says["us-east-2"] = UNKNOWN_KEY
    with real_mode(disk("data", "us-east-2")) as client:
        listed = client.get("/storage/files", params={"filesystem": "data"})
        gone = client.delete("/storage/files/a.txt", params={"filesystem": "data"})
        assert listed.status_code == gone.status_code == 502
        assert "did not accept the S3 keys" in listed.json()["detail"]
        lambda_says["us-east-2"] = (500, "")
        unsure = client.delete("/storage/files/a.txt", params={"filesystem": "data"})
        assert unsure.status_code == 504
        assert "Whether the file was deleted is not known" in unsure.json()["detail"]
        assert not [e for e in client.get("/audit").json()["entries"]
                    if e["action"] == "file_delete"]


def test_keys_are_tried_where_they_belong(real_mode, lambda_says):
    """The first filesystem is in another region than the keys."""
    lambda_says.update({"us-east-3": UNKNOWN_KEY, "us-east-2": EMPTY})
    with real_mode(disk("a", "us-east-3"), disk("b", "us-east-2")) as client:
        answer = client.post("/settings/s3-keys", json=KEYS)
        assert answer.status_code == 200, answer.text
        assert answer.json() == {"saved": True, "validated": True,
                                 "note": "they open the filesystems in us-east-2"}
        assert all("max-keys=1" in url for _method, url in lambda_says["asked"])


def test_keys_that_open_nothing_are_not_saved(real_mode, lambda_says):
    lambda_says.update({"us-east-3": UNKNOWN_KEY, "us-east-2": UNKNOWN_KEY})
    with real_mode(disk("a", "us-east-3"), disk("b", "us-east-2")) as client:
        answer = client.post("/settings/s3-keys", json=KEYS)
        assert answer.status_code == 400
        assert answer.json()["detail"].startswith("Not saved. ")
        assert "in us-east-2." in answer.json()["detail"]
        assert "in us-east-3." in answer.json()["detail"]


@pytest.mark.parametrize("other", [(503, error("SlowDown", "wait")),
                                   (404, error("NoSuchBucket", "none"))])
def test_no_answer_is_no_refusal_of_the_keys(real_mode, lambda_says, other):
    lambda_says.update({"us-east-3": UNKNOWN_KEY, "us-east-2": other})
    with real_mode(disk("a", "us-east-3"), disk("b", "us-east-2")) as client:
        answer = client.post("/settings/s3-keys", json=KEYS).json()
        assert answer["saved"] and not answer["validated"]
        assert "us-east-2" in answer["note"]


def test_keys_can_be_saved_when_no_region_of_ours_has_the_service(real_mode, monkeypatch):
    def nobody(self):
        raise StorageError("no_address", f"{self._region} is not one of them.")
    monkeypatch.setattr(S3AdapterStorage, "check", nobody)
    with real_mode(disk("a", "us-east-1")) as client:
        answer = client.post("/settings/s3-keys", json=KEYS).json()
        assert answer == {"saved": True, "validated": False,
                          "note": "us-east-1 is not one of them."}


# -- names and numbers ---------------------------------------------------------------


@pytest.mark.parametrize("key", ["a#b.txt", "what?.txt", "100%.txt", "a b/c&d=e.txt", "é/ü.txt"])
def test_a_file_is_deleted_by_its_whole_name(client, mock_storage, key):
    """As the page writes it: each piece encoded by itself."""
    from urllib.parse import quote
    mock_storage.files.update({"a": 3, "what": 2, key: 1})
    address = "/".join(quote(piece, safe="") for piece in key.split("/"))
    answer = client.delete(f"/storage/files/{address}", params={"filesystem": "manifold-data"})
    assert answer.json() == {"deleted": key}
    assert key not in mock_storage.files
    assert {"a", "what"} <= mock_storage.files.keys()
    assert client.get("/audit").json()["entries"][0]["detail"] == f"manifold-data:{key}"


def test_a_filesystem_with_very_many_files(client, mock_storage):
    mock_storage.files.clear()
    mock_storage.files.update({f"img/{i:06}.png": 1 for i in range(LIST_LIMIT + 1)})
    ask = lambda prefix: client.get("/storage/files", params={       # noqa: E731
        "filesystem": "manifold-data", "prefix": prefix}).json()
    cut = ask("")
    assert cut["only_first"] == len(cut["files"]) == LIST_LIMIT
    assert "only_first" not in ask("img/0000")


def test_the_reading_ends_at_the_limit(monkeypatch):
    def page(n):
        rows = "".join(f"<Contents><Key>{n}-{i}</Key><Size>1</Size><LastModified>"
                       f"2026-12-29T10:00:00.000Z</LastModified></Contents>" for i in range(3))
        return (f"<ListBucketResult><IsTruncated>true</IsTruncated><NextContinuationToken>"
                f"t{n}</NextContinuationToken>{rows}</ListBucketResult>").encode()
    pages = iter([page(1), page(2)])            # a third question would raise
    monkeypatch.setattr(URLLib3Session, "send", lambda _self, request: AWSResponse(
        request.url, 200, {}, Raw(next(pages))))
    assert [f.key for f in storage().list_files(limit=5)] == ["1-0", "1-1", "1-2", "2-0", "2-1"]


def test_an_agent_reads_that_there_are_more():
    from app.mcp_server import _listing_in_short
    rows = [{"key": str(i)} for i in range(LIST_LIMIT)]
    assert _listing_in_short({"files": list(rows), "only_first": LIST_LIMIT},
                             "files")["left_out"] == "more than 4800"
    assert _listing_in_short({"files": rows[:300]}, "files")["left_out"] == 100
