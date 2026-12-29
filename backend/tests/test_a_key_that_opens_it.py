"""A machine is only started with an SSH key that this computer has (Phase 431).

The settings that ship with the app named the key file of the person who wrote
it. On every other computer a first launch booted a machine that nobody could
log in to, and that was billed until Manifold gave up on it.
"""

import os
import shutil
import subprocess
import time

import asyncssh
import pytest
from fastapi.testclient import TestClient

from app import ssh_keys
from app.config import RESOURCE_ROOT, ClusterSettings, Guardrails, SSHSettings, load_settings
from app.connections import ConnectionState, ManagedConnection
from app.lambda_api import MockLambdaClient, SSHKeyInfo
from app.main import create_app
from app.ssh_keys import LocalKeys, files_to_try, local_keys, make_key
from tests.conftest import make_settings, mock_connect_fn

LAUNCH = {"instance_type": "gpu_1x_a10", "region": "us-east-1", "filesystem": "manifold-data"}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """~/.ssh of this test."""
    where = tmp_path / "dot-ssh"
    where.mkdir()
    monkeypatch.setattr(ssh_keys, "FOLDER", str(where))
    return where


def put(folder, name, *, pub=True, passphrase=None, kind="ssh-ed25519", form="openssh", **how):
    """A key pair in the folder. Gives its public half, as a cloud holds it."""
    pair = asyncssh.generate_private_key(kind, comment="somebody@their-mac", **how)
    (folder / name).write_bytes(pair.export_private_key(form, passphrase=passphrase))
    public = pair.export_public_key().decode().strip()
    if pub:
        (folder / f"{name}.pub").write_text(public, encoding="utf-8")
    return public


def until(test):
    for _ in range(500):
        if test():
            return True
        time.sleep(0.01)
    return False


def elsewhere():
    """The public half of a key whose private half is on another computer."""
    return asyncssh.generate_private_key("ssh-ed25519").export_public_key().decode()


NOWHERE = "~/.ssh/no-such-key"


def test_the_shipped_settings_name_nobodys_key(tmp_path):
    settings = load_settings(RESOURCE_ROOT / "config.yaml", tmp_path / ".env")
    assert settings.ssh.key_name == ""
    assert settings.ssh.private_key_path == "~/.ssh/id_ed25519"


# -- what is on this computer --------------------------------------------------------


def test_the_files_of_a_real_ssh_folder(folder):
    lambda_pem = put(folder, "lambda.pem", pub=False, kind="ssh-rsa", form="pkcs1-pem",
                     key_size=2048)
    usual = put(folder, "id_ed25519")
    locked = put(folder, "work", form="pkcs8-pem", passphrase="secret")
    put(folder, "locked-without-pub", form="pkcs8-pem", passphrase="secret", pub=False)
    (folder / "config").write_text("Host *\n", encoding="utf-8")
    (folder / "known_hosts").write_bytes(b"\xff\xfe not text")
    (folder / "sub").mkdir()
    (folder / "gone").symlink_to(folder / "nothing")

    keys = LocalKeys(NOWHERE)
    assert [(k.path.name, k.locked) for k in keys.keys] == [
        ("id_ed25519", False), ("lambda.pem", False), ("work", True)]
    assert keys.opens(usual) and keys.opens(lambda_pem)
    assert keys.opens(locked) is False and keys.locked_file(locked) == str(folder / "work")
    assert keys.opens(elsewhere()) is False
    assert keys.opens(None) is None and keys.opens("no-key") is None
    assert keys.file_for(lambda_pem) == str(folder / "lambda.pem")
    assert files_to_try(NOWHERE) == [str(folder / "id_ed25519"), str(folder / "lambda.pem")]


def test_the_configured_key_comes_first_and_few_are_tried(folder, tmp_path):
    for n in range(8):
        put(folder, f"key{n}")
    put(tmp_path, "mine")
    tried = files_to_try(str(tmp_path / "mine"))
    assert tried[0] == str(tmp_path / "mine") and len(tried) == ssh_keys.MOST_TRIED


def test_a_computer_without_an_ssh_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(ssh_keys, "FOLDER", str(tmp_path / "not" / "yet"))
    assert LocalKeys(NOWHERE).own() is None
    made = make_key()
    assert made.path == tmp_path / "not" / "yet" / "manifold_ed25519"
    if os.name != "nt":
        assert made.path.stat().st_mode & 0o777 == 0o600
        assert made.path.parent.stat().st_mode & 0o777 == 0o700
    assert LocalKeys(NOWHERE).own() == made
    with pytest.raises(FileExistsError):
        make_key()
    assert LocalKeys(NOWHERE).own() == made         # and it is still the same


@pytest.mark.skipif(not shutil.which("ssh-agent") or os.name == "nt", reason="no ssh-agent")
def test_a_key_that_the_agent_holds(folder, tmp_path, monkeypatch):
    """The real ssh-agent, with a key of which only the public file is here."""
    import tempfile
    plain = tmp_path / "plain"
    plain.mkdir()
    public = put(plain, "work")
    other = put(folder, "locked", form="pkcs8-pem", passphrase="secret")
    (plain / "work").chmod(0o600)
    with tempfile.TemporaryDirectory(dir="/tmp") as short:      # a socket's path is short
        where = os.path.join(short, "agent")
        agent = subprocess.Popen(["ssh-agent", "-D", "-a", where], stdout=subprocess.DEVNULL,
                                 env={"PATH": os.environ["PATH"]})
        try:
            monkeypatch.setenv("SSH_AUTH_SOCK", where)
            for _ in range(200):
                if os.path.exists(where) and ssh_keys.agent_keys() is not None:
                    break
                time.sleep(0.02)
            assert ssh_keys.agent_keys() == set()
            assert LocalKeys(NOWHERE).opens(public) is False
            subprocess.run(["ssh-add", str(plain / "work")], check=True, capture_output=True,
                           env={"PATH": os.environ["PATH"], "SSH_AUTH_SOCK": where})
            keys = LocalKeys(NOWHERE)
            assert keys.opens(public) and keys.file_for(public) is None
            assert keys.opens(other) is False
        finally:
            agent.terminate()
            agent.wait()
    # Nobody answers there any more: the locked key may be in it or not.
    assert LocalKeys(NOWHERE).opens(other) is None


# -- a launch ------------------------------------------------------------------------


@pytest.fixture
def app_with(tmp_path, folder):
    def start(*keys, key_name="", **more):
        cloud = MockLambdaClient(ssh_keys=[SSHKeyInfo(f"id{i}", name, public)
                                           for i, (name, public) in enumerate(keys)])
        client = TestClient(create_app(
            make_settings(tmp_path, ssh=SSHSettings(key_name=key_name, private_key_path=NOWHERE,
                                                    reconnect_base_seconds=0.01,
                                                    reconnect_max_seconds=0.05), **more),
            lambda_client=cloud, connect_fn=mock_connect_fn,
            env_path=tmp_path / ".env"))
        client.cloud = cloud
        return client
    return start


def test_a_launch_takes_the_key_that_this_computer_has(app_with, folder):
    """No key is named, as in every launch by an agent, a job or a deployment."""
    ours = put(folder, "lambda.pem", pub=False)
    with app_with(("old laptop", elsewhere()), ("this one", ours)) as client:
        listed = client.get("/ssh-keys").json()
        assert listed == {"ssh_keys": ["old laptop", "this one"], "default": "this one",
                          "opens": {"old laptop": False, "this one": True}}
        answer = client.post("/instances", json=LAUNCH)
        assert answer.status_code == 202, answer.text
        assert until(lambda: client.cloud.launch_calls)
        assert client.cloud.launch_calls[0]["ssh_key_names"] == ["this one"]
        launch = client.get(f"/launches/{answer.json()['launch']['id']}").json()
        assert "ssh_key_file" not in launch and str(folder) not in str(launch)
        orchestrator = client.app.state.orchestrator
        assert until(lambda: orchestrator.connections)
        (conn,) = orchestrator.connections.values()
        assert conn.key_file == str(folder / "lambda.pem")


def test_a_key_that_is_not_here_starts_no_machine(app_with, folder):
    ours = put(folder, "id_ed25519")
    with app_with(("old laptop", elsewhere()), ("this one", ours)) as client:
        answer = client.post("/instances", json={**LAUNCH, "ssh_key_name": "old laptop"})
        assert answer.status_code == 400
        assert "its private half is not in ~/.ssh" in answer.json()["detail"]
        assert "This computer has the one for: this one." in answer.json()["detail"]
        assert client.cloud.launch_calls == [] and client.get("/launches").json()["launches"] == []


def test_a_key_with_a_passphrase_is_named_as_that(app_with, folder):
    locked = put(folder, "work", form="pkcs8-pem", passphrase="secret")
    with app_with(("work", locked), key_name="work") as client:
        answer = client.post("/instances", json=LAUNCH)
        assert answer.status_code == 400
        assert f"ssh-add {folder / 'work'}" in answer.json()["detail"]


def test_no_key_of_the_account_is_here(app_with):
    with app_with(("old laptop", elsewhere())) as client:
        answer = client.post("/instances", json=LAUNCH)
        assert answer.status_code == 400
        assert "None of the SSH keys in your Lambda account (old laptop)" in \
            answer.json()["detail"]
        assert "The launch form" in answer.json()["detail"]
    with app_with() as client:
        assert "none registered yet" in client.post("/instances", json=LAUNCH).json()["detail"]


def test_an_update_keeps_the_old_settings_and_works(app_with, folder):
    """config.yaml is copied once and never written over: it still names the
    author's key, which is in nobody else's account."""
    old = "lambda-burst-ed25519"
    with app_with(("mine", elsewhere()), key_name=old) as client:
        answer = client.post("/instances", json=LAUNCH)
        assert answer.status_code == 400 and "The launch form" in answer.json()["detail"]
        assert client.post("/ssh-keys").json()["added"]
        assert client.post("/instances", json=LAUNCH).status_code == 202
        assert until(lambda: client.cloud.launch_calls)
        assert client.cloud.launch_calls[0]["ssh_key_names"] == ["manifold"]


def test_every_machine_of_a_cluster_has_its_key(app_with, folder):
    ours = put(folder, "id_ed25519")
    with app_with(("mine", ours), guardrails=Guardrails(
            max_concurrent_instances=4, max_hourly_spend_usd=50),
            clusters=ClusterSettings(max_nodes=2)) as client:
        answer = client.post("/clusters/launch", json={
            **LAUNCH, "name": "pair", "node_count": 2})
        assert answer.status_code < 300, answer.text
        orchestrator = client.app.state.orchestrator
        assert until(lambda: len(orchestrator.connections) == 2)
        assert {c.key_file for c in orchestrator.connections.values()} == {
            str(folder / "id_ed25519")}


def test_what_nobody_can_tell_stops_no_launch(app_with):
    """A cloud that does not send its keys: as it was before."""
    with app_with(("a", None), key_name="a") as client:
        assert client.get("/ssh-keys").json()["opens"] == {"a": None}
        assert client.post("/instances", json=LAUNCH).status_code == 202


# -- this computer's key, with one click ----------------------------------------------


def test_the_key_of_this_computer_is_added(app_with, folder):
    ours = put(folder, "id_ed25519")
    with app_with(("manifold", elsewhere())) as client:
        assert client.post("/ssh-keys").json() == {"name": "manifold-2", "added": True,
                                                   "made": False}
        sent = client.cloud.ssh_keys[-1].public_key
        assert sent == " ".join(ours.split()[:2])       # without somebody@their-mac
        assert client.get("/ssh-keys").json()["default"] == "manifold-2"
        assert client.post("/ssh-keys").json() == {"name": "manifold-2", "added": False,
                                                   "made": False}
        assert len(client.cloud.ssh_keys) == 2
        assert client.post("/instances", json=LAUNCH).status_code == 202


def test_a_computer_without_a_key_gets_one(app_with, folder):
    with app_with() as client:
        assert client.post("/ssh-keys").json() == {"name": "manifold", "added": True,
                                                   "made": True}
        assert (folder / "manifold_ed25519").exists()
        assert client.post("/instances", json=LAUNCH).status_code == 202


def test_a_key_file_that_cannot_be_used_is_not_written_over(app_with, folder):
    put(folder, "manifold_ed25519", form="pkcs8-pem", passphrase="secret")
    before = (folder / "manifold_ed25519").read_bytes()
    with app_with() as client:
        answer = client.post("/ssh-keys")
        assert answer.status_code == 409 and "manifold_ed25519" in answer.json()["detail"]
        assert client.cloud.ssh_keys == []
    assert (folder / "manifold_ed25519").read_bytes() == before


def test_google_and_shadeform_get_a_key_that_fits(app_with, folder):
    with app_with() as client:
        public_key = client.app.state.orchestrator.providers.get_provider("gcp")._public_key_fn
        made = public_key()
        assert (folder / "manifold_ed25519.pub").read_text(encoding="utf-8").strip() == made
        ours = put(folder, "id_ed25519")
        assert public_key() == ours


# -- the login itself -----------------------------------------------------------------


@pytest.fixture
async def machine():
    """A real SSH server that lets one key in."""
    servers = []

    async def start(public_key):
        servers.append(await asyncssh.listen(
            "127.0.0.1", 0, server_host_keys=[asyncssh.generate_private_key("ssh-ed25519")],
            authorized_client_keys=asyncssh.import_authorized_keys(public_key)))
        return servers[-1].sockets[0].getsockname()[1]
    yield start
    for server in servers:
        server.close()


async def logged_in(port, key_file=None, configured=NOWHERE):
    import asyncio
    conn = ManagedConnection("127.0.0.1", SSHSettings(private_key_path=configured,
                                                      reconnect_base_seconds=0.02),
                             username="ubuntu", port=port, key_file=key_file)
    conn.start()
    try:
        for _ in range(300):
            if conn.state == ConnectionState.CONNECTED or conn.last_error:
                break
            await asyncio.sleep(0.02)
        return conn.state == ConnectionState.CONNECTED, conn.last_error
    finally:
        await conn.close()


async def test_the_key_of_the_launch_opens_the_machine(folder, machine):
    put(folder, "id_ed25519")
    port = await machine(put(folder, "lambda.pem", pub=False))
    assert await logged_in(port, str(folder / "lambda.pem")) == (True, "")
    # And without a note of it, as for a machine from Lambda's own console.
    assert await logged_in(port) == (True, "")
    assert len(local_keys(NOWHERE)) == 2


async def test_a_machine_that_takes_none_of_them_is_said(folder, machine):
    put(folder, "id_ed25519")
    connected, why = await logged_in(await machine(elsewhere()))
    assert not connected and "did not accept an SSH key of this computer" in why
