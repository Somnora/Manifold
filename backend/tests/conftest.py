"""Shared fixtures. Everything runs against mocks — zero live spend."""

from __future__ import annotations

import itertools
import time

import pytest
from fastapi.testclient import TestClient

from app import main
from app.brains import BrainRegistry
from app.config import (STARTED_WITH, Guardrails, LaunchPolicy, Settings, SSHSettings,
                        TaskSettings)
from app.connections import MockSSHConnection
from app.db import Database
from app.lambda_api import MockLambdaClient
from app.main import create_app
from app.notifications import NotificationCenter
from app.orchestrator import Orchestrator
from app.storage import MockStorage

# What the Settings page saves in .env.
KEYS = ("LAMBDA_API_KEY", "SHADEFORM_API_KEY", "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY",
        "GCP_PROJECT_ID", "GCP_DEFAULT_ZONE", "GOOGLE_APPLICATION_CREDENTIALS",
        "HF_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")


def make_settings(tmp_path, **overrides) -> Settings:
    """Test settings: instant backoff and polling so retries run in ms."""
    defaults = dict(
        lambda_api_key="test-key-not-real",
        guardrails=Guardrails(max_concurrent_instances=1, max_hourly_spend_usd=4.00),
        launch=LaunchPolicy(
            max_attempts=5,
            backoff_base_seconds=0,
            backoff_max_seconds=0,
            boot_timeout_seconds=5,
            boot_poll_seconds=0,
        ),
        ssh=SSHSettings(
            key_name="test-ssh-key",
            private_key_path=str(tmp_path / "no-such-key"),
            reconnect_base_seconds=0.01,
            reconnect_max_seconds=0.05,
        ),
        db_path=str(tmp_path / "test.db"),
        tasks=TaskSettings(results_dir=str(tmp_path / "results")),
    )
    defaults.update(overrides)
    return Settings(**defaults)


def mock_connect_fn(host: str):
    async def _dial():
        return MockSSHConnection()
    return _dial


NUMBER = itertools.count(1)


@pytest.fixture(autouse=True)
def _programs_work_elsewhere(tmp_path_factory):
    """`claude`, `codex` and `gemini` start in a folder of the person's home.

    With a monkeypatch of its own: the test's would then be the first thing set
    up and the last undone, and a fixture that cleans up after a test would find
    what the test had put in its place."""
    with pytest.MonkeyPatch.context() as ours:
        ours.setattr("app.brains.WORK_FOLDER", tmp_path_factory.getbasetemp() / "scratch")
        # Nor are they looked for: a test that needs one says where it is. One
        # counted on the programs of the Mac it was written on (Phase 455).
        made = BrainRegistry.__init__
        ours.setattr(BrainRegistry, "__init__", lambda self, *args, which=None, **more: made(
            self, *args, which=which or (lambda name: None), **more))
        # A test that presses the button must not open Google's page (Phase 476).
        ours.setattr("app.google_login.installed", lambda: None)

        # The data folder of a source checkout is the checkout itself. A test that
        # names no place for its templates wrote into the ones that somebody has
        # there, or over one of the same name (Phase 672).
        ours.setattr("app.config.DATA_ROOT",
                     tmp_path_factory.getbasetemp() / "data" / str(next(NUMBER)))

        # Nor Finder (Phase 495).
        async def nothing_opens(path):
            raise AssertionError(f"{path} would have been opened")
        ours.setattr("app.show_folder.show", nothing_opens)
        # The SSH keys of whoever runs the tests are none of their business.
        ours.setattr("app.ssh_keys.FOLDER", str(tmp_path_factory.getbasetemp() / "no-keys"))
        ours.delenv("SSH_AUTH_SOCK", raising=False)
        # Nor is their Google login: a test that gives a real-mode app a project
        # asked Google with it (Phase 441). Set first, so that what the app
        # puts there is taken back as well.
        ours.setenv("GOOGLE_APPLICATION_CREDENTIALS", "")
        ours.delenv("GOOGLE_APPLICATION_CREDENTIALS")
        ours.setenv("CLOUDSDK_CONFIG", str(tmp_path_factory.getbasetemp() / "no-google"))
        ours.setenv("NO_GCE_CHECK", "true")
        # Nor are the keys that they exported in their terminal (Phase 524).
        for name in KEYS:
            ours.delitem(STARTED_WITH, name, raising=False)
        yield


@pytest.fixture
def settings(tmp_path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def mock_client() -> MockLambdaClient:
    return MockLambdaClient()


@pytest.fixture
def db(settings):
    database = Database(settings.db_path)
    yield database
    database.close()


@pytest.fixture
def orchestrator(settings, mock_client, db) -> Orchestrator:
    return Orchestrator(settings, mock_client, db, connect_fn=mock_connect_fn)


@pytest.fixture
def mock_storage() -> MockStorage:
    return MockStorage()


@pytest.fixture
def mock_sidecar():
    from app.sidecar_client import MockSidecarClient
    return MockSidecarClient()


@pytest.fixture
def mock_model():
    from app.model_client import MockModelClient
    return MockModelClient()


# A test suite must never spray the developer's Notification Center. Most
# tests that build the app themselves name no sender, so the app's own is
# taken away here for all of them.
main.os_notify = lambda title, body: None


@pytest.fixture
def os_pings() -> list[tuple[str, str]]:
    """Records OS-level notifications instead of raising them."""
    return []


@pytest.fixture
def client(settings, mock_client, mock_storage, mock_sidecar, mock_model,
           os_pings, monkeypatch):
    """TestClient over the real app wiring, with mocks injected."""
    # The app sends from a thread. Here a ping is there when the call that
    # caused it has returned, so a test can count them.
    monkeypatch.setattr(NotificationCenter, "_ping",
                        lambda self, title, body: self._sender(title, body))
    from app.image_checker import MockImageChecker
    app = create_app(
        settings,
        lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage,
        connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar,
        model_client_factory=lambda conn: mock_model,
        image_checker=MockImageChecker(),   # offline: no registry calls in tests
        notification_sender=lambda title, body: os_pings.append((title, body)),
        # Keep custom-template writes inside the test sandbox, never the repo.
        custom_templates_dir=tmp_path_factory_dir(settings),
        # Research-key vault beside the test DB, never the repo or the
        # developer's real data dir.
        research_keys_path=__import__("pathlib").Path(
            settings.db_path).parent / "research-keys.env",
        # Settings routes write secrets to env_path; without this they
        # default to the REPO's real .env (DATA_ROOT is the repo in dev).
        # Found the hard way when gcp-config tests appended junk to it.
        env_path=__import__("pathlib").Path(
            settings.db_path).parent / ".env",
    )
    with TestClient(app) as test_client:
        yield test_client


def tmp_path_factory_dir(settings) -> "Path":
    """A custom-templates dir next to the test database (both are tmp)."""
    from pathlib import Path
    return Path(settings.db_path).parent / "custom-templates"


def local_terminal(client: TestClient, query: str = "", *,
                   caller: str = "127.0.0.1", server: str = "127.0.0.1",
                   origin: str = "http://localhost:3000"):
    """The shell on the backend's computer, opened from that computer unless
    told otherwise. A TestClient has no address of its own."""
    client._transport.client = (caller, 50000)
    return client.websocket_connect(
        f"ws://{server}:8000/local/terminal{query}", headers={"origin": origin})


def set_data_safety(client: TestClient, **policy) -> dict:
    """Set the data-safety policy through the real API (Settings does the
    same PUT). Returns the resulting policy."""
    resp = client.put("/preferences", json={"data_safety": policy})
    assert resp.status_code == 200, resp.text
    return resp.json()["preferences"]["data_safety"]


def cannot_rescue(client: TestClient) -> None:
    """Policy under which NOTHING can be saved off an instance: no sync to the
    persistent volume, no download here. Any valuable file is then, by
    definition, unsaveable — which is how a test exercises the block."""
    set_data_safety(client, to_filesystem=False, to_local=False)


def launch_calls(mock, count: int = 1) -> list:
    """What the cloud was asked for, once that is `count` calls or 5 s are
    over. Whoever asks for a launch does not wait for it: it goes on by itself,
    so on a busy computer the call comes a moment after the answer."""
    for _ in range(500):
        if len(mock.launch_calls) >= count:
            break
        time.sleep(0.01)
    return mock.launch_calls


def wait_for_launch_status(client: TestClient, launch_id: str,
                           statuses=("active", "failed"), timeout=5.0) -> dict:
    """Poll the launch endpoint until the background pipeline settles."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        launch = client.get(f"/launches/{launch_id}").json()
        if launch["status"] in statuses:
            return launch
        time.sleep(0.02)
    raise AssertionError(
        f"launch {launch_id} did not reach {statuses} within {timeout}s; "
        f"last state: {launch}"
    )
