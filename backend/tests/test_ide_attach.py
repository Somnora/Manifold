import asyncio
import os
import shutil
from unittest.mock import patch

import asyncssh
import pytest

from app.ide_attach import (
    write_ssh_config_block,
    remove_ssh_config_block,
    get_ide_urls,
    SSH_CONFIG_PATH
)
from app.connections import HostKeyStore, host_key_name
from app.dispatcher import Dispatcher

@pytest.fixture
def mock_ssh_config(tmp_path):
    config_file = tmp_path / "config"
    with patch("app.ide_attach.SSH_CONFIG_PATH", str(config_file)):
        yield config_file

def test_get_ide_urls():
    urls = get_ide_urls("inst-123")
    assert urls["vscode_url"] == "vscode://vscode-remote/ssh-remote+manifold-inst-123/workspace/ephemeral"
    assert urls["cursor_url"] == "cursor://vscode-remote/ssh-remote+manifold-inst-123/workspace/ephemeral"
    assert urls["ssh_alias"] == "manifold-inst-123"
    assert urls["ssh_command"] == "ssh manifold-inst-123"

def test_write_ssh_config_block(mock_ssh_config):
    # Test creation
    write_ssh_config_block("inst-1", "1.2.3.4", "/key", "/known_hosts")
    
    assert mock_ssh_config.exists()
    content = mock_ssh_config.read_text()
    assert "Host manifold-inst-1" in content
    assert "HostName 1.2.3.4" in content
    
    # Add custom user content
    mock_ssh_config.write_text("Host custom\n  HostName 8.8.8.8\n" + content)
    
    # Test idempotency and updates
    write_ssh_config_block("inst-1", "5.6.7.8", "/key2", "/known_hosts2")
    
    content2 = mock_ssh_config.read_text()
    assert "Host custom\n  HostName 8.8.8.8" in content2
    assert "HostName 5.6.7.8" in content2
    assert "HostName 1.2.3.4" not in content2
    assert content2.count("Host manifold-inst-1") == 1

def test_ssh_config_block_uses_the_connections_login(mock_ssh_config):
    """Phase 117: an IDE logs in the way Manifold does. The default block
    is what it always was (ubuntu, no Port line); a cloud with its own
    user and a forwarded port gets both."""
    write_ssh_config_block("inst-1", "1.2.3.4", "/key", "/known_hosts")
    content = mock_ssh_config.read_text()
    assert "    User ubuntu\n    IdentityFile \"/key\"\n" in content
    assert "Port" not in content

    write_ssh_config_block("inst-1", "1.2.3.4", "/key", "/known_hosts",
                           ssh_user="shadeform", ssh_port=2222)
    content = mock_ssh_config.read_text()
    assert "    User shadeform\n    Port 2222\n    IdentityFile \"/key\"\n" in content
    assert "User ubuntu" not in content


def test_remove_ssh_config_block(mock_ssh_config):
    mock_ssh_config.write_text("Host custom\n  HostName 8.8.8.8\n")
    write_ssh_config_block("inst-1", "1.2.3.4", "/key", "/known_hosts")
    
    content = mock_ssh_config.read_text()
    assert "Host manifold-inst-1" in content
    
    remove_ssh_config_block("inst-1")
    
    content2 = mock_ssh_config.read_text()
    assert "Host manifold-inst-1" not in content2
    assert "Host custom" in content2

def test_remove_ssh_config_block_nonexistent(mock_ssh_config):
    # Should not raise
    remove_ssh_config_block("inst-1")
    assert not mock_ssh_config.exists()

from unittest.mock import MagicMock, AsyncMock

@pytest.mark.asyncio
async def test_active_ide_session_prevents_idle():
    # Mock sidecar metrics to return active_ide_processes
    mock_sidecar = MagicMock()
    mock_sidecar.metrics = AsyncMock(return_value={"available": True, "gpus": [{"name": "A100", "vram_used_mib": 0, "vram_total_mib": 40000, "utilization_pct": 0}], "active_ide_processes": ["vscode"]})
    
    mock_orchestrator = MagicMock()
    mock_orchestrator.sidecar_for.return_value = mock_sidecar
    mock_orchestrator.gpu_metrics_via_ssh = AsyncMock(return_value=None)
    mock_conn = MagicMock()
    # Dispatcher connection state check uses `conn.state != ConnectionState.CONNECTED`, we should mock the enum
    from app.connections import ConnectionState
    mock_conn.state = ConnectionState.CONNECTED
    mock_orchestrator.connections = {"inst-1": mock_conn}
    
    dispatcher = Dispatcher(
        settings=MagicMock(),
        orchestrator=mock_orchestrator,
        queue=MagicMock(),
        templates={},
        db=MagicMock(),
        lambda_client=MagicMock()
    )
    dispatcher.touch_activity = MagicMock()
    
    await dispatcher._sample_telemetry_once()
    
    dispatcher.touch_activity.assert_called_once_with("inst-1")

def test_attach_on_non_active_instance(tmp_path):
    # Test attach_ide in main.py via TestClient. Harness wiring, NOT
    # create_default_app: since Phase 78 a production-wired app generates
    # an API token into the real DATA_ROOT/.env on construction, and a
    # test must never write the developer's .env (this one did, once).
    from fastapi.testclient import TestClient
    from app.lambda_api import MockLambdaClient
    from app.main import create_app
    from tests.conftest import make_settings, mock_connect_fn
    app = create_app(
        make_settings(tmp_path),
        lambda_client=MockLambdaClient(),
        connect_fn=mock_connect_fn,
        env_path=tmp_path / ".env",
        custom_templates_dir=tmp_path / "custom-templates",
    )
    client = TestClient(app)

    res = client.post("/instances/inst-unknown/ide-attach")
    assert res.status_code == 409
    assert "Manifold has no connection to" in res.text


def test_attach_happy_path_writes_config(tmp_path):
    """A connected instance -> 200 + a well-formed config block. The config is
    written to a patched temp path (NEVER the developer's real ~/.ssh/config),
    and the block must carry the real configured SSH key + host-keys paths."""
    import os
    import time
    from fastapi.testclient import TestClient
    from app.config import IdleSettings, TaskSettings, WatchSettings
    from app.image_checker import MockImageChecker
    from app.main import create_app
    from tests.conftest import (make_settings, mock_connect_fn,
                                wait_for_launch_status)

    settings = make_settings(
        tmp_path,
        tasks=TaskSettings(poll_seconds=0.02),
        idle=IdleSettings(timeout_seconds=60, poll_seconds=10),
        watches=WatchSettings(poll_seconds=60),
    )
    from app.lambda_api import MockLambdaClient
    from app.storage import MockStorage
    from app.sidecar_client import MockSidecarClient
    app = create_app(
        settings,
        lambda_client=MockLambdaClient(),
        storage_factory=lambda fs: MockStorage(),
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: MockSidecarClient(),
        image_checker=MockImageChecker(),
    )

    config_file = tmp_path / "ssh_config"
    with patch("app.ide_attach.SSH_CONFIG_PATH", str(config_file)):
        with TestClient(app) as client:
            resp = client.post("/instances", json={
                "instance_type": "gpu_1x_a10",
                "region": "us-east-1",
                "filesystem": "manifold-data",
            })
            assert resp.status_code == 202
            launch = wait_for_launch_status(client, resp.json()["launch"]["id"])
            instance_id = launch["lambda_instance_id"]

            # Wait for the managed SSH connection to come up.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                inst = next(i for i in client.get("/instances").json()["instances"]
                            if i["id"] == instance_id)
                if inst["connection_state"] == "connected":
                    break
                time.sleep(0.02)

            res = client.post(f"/instances/{instance_id}/ide-attach")
            assert res.status_code == 200, res.text
            urls = res.json()
            assert urls["ssh_alias"] == f"manifold-{instance_id}"

    content = config_file.read_text()
    assert f"Host manifold-{instance_id}" in content
    assert "HostName " in content
    # The block references the REAL configured key and the pinned host keys,
    # not the bogus settings.ssh_key_path/host_keys_path the route used before.
    expected_key = os.path.expanduser(settings.ssh.private_key_path)
    assert f'IdentityFile "{expected_key}"' in content
    assert f'UserKnownHostsFile "{tmp_path / "known_hosts"}"' in content
    assert (tmp_path / "known_hosts").exists()


@pytest.mark.parametrize("field,value", [
    ("ssh_user", "shadeform\n    ProxyCommand sh -c 'touch /tmp/owned'"),
    ("ssh_user", "two words"),
    ("host_ip", "203.0.113.9\n    ProxyCommand evil"),
    ("instance_id", "inst-1\nHost *"),
])
def test_a_value_that_would_add_a_directive_writes_nothing(
        mock_ssh_config, field, value):
    """Phase 117. The host, the login user and the instance id come from
    a cloud's answer. A newline or a space in one would add a directive
    to ~/.ssh/config (ProxyCommand runs a local command on the next ssh),
    so the block is refused whole and the file is not touched."""
    mock_ssh_config.write_text("Host custom\n  HostName 8.8.8.8\n")
    args = {"instance_id": "inst-1", "host_ip": "203.0.113.9",
            "ssh_key_path": "/key", "known_hosts_path": "/known_hosts",
            "ssh_user": "shadeform", field: value}
    with pytest.raises(ValueError):
        write_ssh_config_block(**args)
    assert mock_ssh_config.read_text() == "Host custom\n  HostName 8.8.8.8\n"


@pytest.mark.skipif(shutil.which("ssh") is None, reason="needs the ssh program")
@pytest.mark.parametrize("answers_with_the_pinned_key", [True, False])
async def test_the_real_ssh_gets_in_with_what_was_written(
        tmp_path, answers_with_the_pinned_key):
    """Until Phase 219 it never did: the host key was in a JSON file, which
    ssh does not read, and a path with a space in it stopped every ssh."""
    folder = tmp_path / "Application Support 100%"
    folder.mkdir()
    ours, pinned, other = (asyncssh.generate_private_key("ssh-ed25519")
                           for _ in range(3))
    ours.write_private_key(folder / "id_test")
    (folder / "id_test").chmod(0o600)

    class Login(asyncssh.SSHServer):
        def public_key_auth_supported(self):
            return True

        def validate_public_key(self, username, key):
            return username == "shadeform" and key == ours.convert_to_public()

    def says(process):
        process.stdout.write("inside")
        process.exit(0)

    server = await asyncssh.create_server(
        Login, "127.0.0.1", 0, process_factory=says,
        server_host_keys=[pinned if answers_with_the_pinned_key else other])
    async with server:
        port = server.get_port()
        pins = HostKeyStore(str(folder / "host_keys.json"))
        pins.record(host_key_name("127.0.0.1", port),
                    pinned.export_public_key().decode())
        config = folder / "config"
        with patch("app.ide_attach.SSH_CONFIG_PATH", str(config)):
            write_ssh_config_block("i-1", "127.0.0.1", str(folder / "id_test"),
                                   str(pins.known_hosts()), "shadeform", port)
        ssh = await asyncio.create_subprocess_exec(
            "ssh", "-F", str(config), "-o", "BatchMode=yes", "manifold-i-1", "true",
            env={"PATH": os.environ["PATH"]}, stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        out, err = await asyncio.wait_for(ssh.communicate(), timeout=30)
    if answers_with_the_pinned_key:
        assert (ssh.returncode, out) == (0, b"inside"), err
    else:
        assert ssh.returncode == 255 and b"Host key verification failed" in err


def test_a_path_that_ssh_cannot_be_told_writes_nothing(mock_ssh_config):
    with pytest.raises(ValueError, match="ssh cannot be told the path"):
        write_ssh_config_block("i-1", "192.0.2.1", '/a"b', "/known_hosts")
    assert not mock_ssh_config.exists()


def test_an_invented_machine_never_gets_into_the_users_ssh_config(
        tmp_path, mock_ssh_config):
    from fastapi.testclient import TestClient
    from app.lambda_api import MockLambdaClient
    from app.main import create_app
    from tests.conftest import make_settings, mock_connect_fn
    app = create_app(make_settings(tmp_path), mock=True,
                     lambda_client=MockLambdaClient(),
                     connect_fn=mock_connect_fn, env_path=tmp_path / ".env",
                     custom_templates_dir=tmp_path / "custom-templates")
    answer = TestClient(app).post("/instances/i-mock/ide-attach")
    assert answer.status_code == 409
    assert "This machine is invented" in answer.json()["detail"]
    assert not mock_ssh_config.exists()
