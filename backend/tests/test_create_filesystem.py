"""Creating persistent filesystems from Manifold (POST /filesystems).

Creation is free (storage bills by GB-month used), so no spend guard
applies; what IS enforced: a sane name, a known region, and an audit row.
"""

import pytest


def test_create_filesystem_appears_in_list(client):
    resp = client.post("/filesystems", json={
        "name": "texas-filebase", "region": "us-south-1",
    })
    assert resp.status_code == 201
    body = resp.json()
    assert body["name"] == "texas-filebase"
    assert body["region"] == "us-south-1"
    assert body["mount_point"] == "/lambda/nfs/texas-filebase"
    assert body["is_in_use"] is False

    names = [fs["name"] for fs in
             client.get("/filesystems").json()["filesystems"]]
    assert "texas-filebase" in names

    audit = client.get("/audit").json()["entries"]
    assert any(e["action"] == "filesystem_created"
               and "texas-filebase" in e["detail"] for e in audit)


def test_create_filesystem_rejects_bad_name_and_region(client):
    bad_name = client.post("/filesystems", json={
        "name": "no spaces allowed", "region": "us-east-1",
    })
    assert bad_name.status_code == 422

    empty = client.post("/filesystems", json={
        "name": "   ", "region": "us-east-1",
    })
    assert empty.status_code == 422

    bad_region = client.post("/filesystems", json={
        "name": "fine-name", "region": "mars-north-1",
    })
    assert bad_region.status_code == 422
    assert "region" in bad_region.json()["detail"].lower()


@pytest.mark.parametrize("name", ["my.files", "my_files", "2026-runs", "-a", "a" * 61, "aé"])
def test_a_name_that_lambda_refuses_is_refused_with_its_rule(client, name):
    """Dots, underscores and a digit in front went through to Lambda (Phase 435)."""
    refused = client.post("/filesystems", json={"name": name, "region": "us-east-1"})
    assert refused.status_code == 422
    assert "letters, digits and dashes, starting with a letter" in refused.json()["detail"]


def test_a_region_that_is_offered_is_taken(client, mock_client):
    """A new region stood in the list and was refused with "Pick one from the region list"."""
    mock_client.instance_types["gpu_1x_a10"].regions_with_capacity.append("us-north-9")
    assert "us-north-9" in [r["code"] for r in client.get("/regions").json()["regions"]]
    made = client.post("/filesystems", json={"name": "files", "region": "us-north-9"})
    assert made.status_code == 201, made.text


def test_the_audit_log_names_who_did_it(client):
    """It said "dashboard", also when an agent did it. Without a login it is "api"."""
    client.post("/filesystems", json={"name": "files", "region": "us-east-1"})
    client.delete("/filesystems/files", params={"confirm_name": "files"})
    who = {e["action"]: e["actor"] for e in client.get("/audit").json()["entries"]}
    assert who["filesystem_created"] == who["filesystem_deleted"] == "api"


def test_create_filesystem_duplicate_name_surfaces_api_error(client):
    first = client.post("/filesystems", json={
        "name": "dupe-check", "region": "us-east-1",
    })
    assert first.status_code == 201
    second = client.post("/filesystems", json={
        "name": "dupe-check", "region": "us-east-1",
    })
    assert second.status_code == 400
    assert "already exists" in second.json()["detail"]


# -- deletion: the data-safety dance for a whole volume ---------------------------


def test_delete_refuses_without_typed_confirmation(client):
    client.post("/filesystems", json={
        "name": "doomed", "region": "us-east-1"})
    resp = client.delete("/filesystems/doomed")
    assert resp.status_code == 428
    detail = resp.json()["detail"]
    assert "permanently destroys" in detail and "confirm_name" in detail
    # Still there.
    names = [f["name"] for f in client.get("/filesystems").json()["filesystems"]]
    assert "doomed" in names


def test_delete_with_confirmation_deletes_and_audits(client):
    client.post("/filesystems", json={
        "name": "doomed", "region": "us-east-1"})
    resp = client.delete("/filesystems/doomed?confirm_name=doomed")
    assert resp.status_code == 200
    assert resp.json()["deleted"] == "doomed"
    names = [f["name"] for f in client.get("/filesystems").json()["filesystems"]]
    assert "doomed" not in names
    actions = [e["action"] for e in client.get("/audit").json()["entries"]]
    assert "filesystem_deleted" in actions


def test_what_saved_copies_take_is_listed_until_the_filesystem_is_gone(client):
    """And one made later under the same name does not inherit it."""
    db = client.app.state.orchestrator.db

    def listed():
        return next(f["saved_copies"] for f in client.get("/filesystems").json()["filesystems"]
                    if f["name"] == "doomed")
    client.post("/filesystems", json={"name": "doomed", "region": "us-east-1"})
    assert listed() is None
    db.record_saved_copies("doomed", 7)
    db.record_saved_copies("doomed", 9)
    assert listed()["size_bytes"] == 9 and listed()["measured_at"]
    client.delete("/filesystems/doomed?confirm_name=doomed")
    client.post("/filesystems", json={"name": "doomed", "region": "us-east-1"})
    assert listed() is None


def test_delete_wrong_confirmation_still_refuses(client):
    client.post("/filesystems", json={
        "name": "doomed", "region": "us-east-1"})
    resp = client.delete("/filesystems/doomed?confirm_name=Doomed")
    assert resp.status_code == 428


def test_delete_in_use_filesystem_is_409(client, mock_client):
    from dataclasses import replace
    client.post("/filesystems", json={
        "name": "attached", "region": "us-east-1"})
    mock_client.filesystems = [
        replace(fs, is_in_use=True) if fs.name == "attached" else fs
        for fs in mock_client.filesystems
    ]
    resp = client.delete("/filesystems/attached?confirm_name=attached")
    assert resp.status_code == 409
    assert "attached" in resp.json()["detail"]


def test_delete_unknown_filesystem_is_404(client):
    assert client.delete("/filesystems/nope?confirm_name=nope").status_code == 404
