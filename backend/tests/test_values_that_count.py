"""A setting that everybody knows, with a value that makes no sense (Phase 195).
It never stops the start, never turns into its opposite, and is always named."""

import math
from datetime import datetime, timedelta, timezone

import pytest

from app.config import Settings
from app.main import mock_mode
from app.preferences import Preferences, preferences_from_dict, wrong_preferences
from tests.test_nothing_is_dropped import load

D = Settings()


def value_of(settings, path: str):
    for part in path.split("."):
        settings = getattr(settings, part)
    return settings


# -- config.yaml ------------------------------------------------------------------------


@pytest.mark.parametrize("line, counts", [
    # A limit without a meaning leaves the default in force. NaN was a limit
    # that nothing is above; the others stopped the start.
    ("guardrails.max_hourly_spend_usd: four", 4.0),
    ("guardrails.max_hourly_spend_usd: .nan", 4.0),
    ("guardrails.max_hourly_spend_usd: [2]", 4.0),
    ("guardrails.max_hourly_spend_usd: yes", 4.0),
    ("guardrails.max_hourly_spend_usd:", 4.0),
    ("guardrails.max_hourly_spend_usd: 4,50", 4.0),
    ("guardrails.max_concurrent_instances: 2.5", 2),
    ("guardrails.max_concurrent_instances: -1", 0),
    # In quotes these are texts, and every text is true.
    ("server.allow_plaintext_lan: nope", False),
    ("watches.auto_launch_enabled: maybe", False),
    ("watches.auto_launch_enabled:", False),
    ("diagnostics.log_to_file: 5", True),
    # Somebody wrote about this door, so it does not stand open by default.
    ("hub.local_terminal: nope", False),
    ("hub.local_terminal:", False),
    # Unattended launches: a typo must not switch them on.
    ("gateway.autowake_enabled: 'true'", False),
    ("gateway.autowake_enabled: 1", False),
    # A loop that waits 0 seconds never rests.
    ("tasks.poll_seconds: 0", 0.1),
    ("telemetry.sample_seconds: 0", 1.0),
    ("ssh.reconnect_base_seconds: -1", 0.1),
    # 0 is "off" elsewhere in the file. Here it ended every machine at once,
    # gave up one that was starting, and tried no launch at all.
    ("idle.timeout_seconds: 0", 300.0),
    ("launch.boot_timeout_seconds: 0", 60.0),
    ("launch.max_attempts: 0", 1),
    ("gateway.request_log_keep: 0", 100),
    ("ssh.username: [ubuntu]", "ubuntu"),
    ("harness.max_steps_per_run: many", D.harness.max_steps_per_run),
    ("harness.local_sandbox: podman", "auto"),
    ("swarm.max_nesting_depth: 99", 5),
    ("swarm.enabled: 'yes'", D.swarm.enabled),
    ("swarm.roles: [scout]", {}),
    ("preferences.approvals.launch_gpu: maybe", True),
    ("preferences.guardrails.monthly_budget_usd: -5", 0.0),
    ("preferences.data_safety.local_dir: rescued", "~/Manifold/rescued"),
    ("preferences.data_safety.local_dir:", "~/Manifold/rescued"),
    ("preferences.data_safety.scope: everything", "all"),
])
def test_a_value_without_a_meaning_is_named_and_does_no_harm(tmp_path, caplog, line, counts):
    path, _, value = line.partition(":")
    *sections, key = path.split(".")
    text = "".join(f"{'  ' * depth}{name}:\n" for depth, name in enumerate(sections))
    loaded = load(tmp_path, f"{text}{'  ' * len(sections)}{key}:{value}\n")
    assert value_of(loaded, path) == counts
    assert type(value_of(loaded, path)) is type(counts)
    [said] = loaded.config_ignored
    assert said.startswith(f"{path}: ") and path in caplog.text


@pytest.mark.parametrize("written, meant", [
    ("true", True), ("yes", True), ("'on'", True), ("'True'", True), ("1", True),
    ("false", False), ("no", False), ("'false'", False), ("'No'", False), ("0", False)])
def test_a_switch_means_what_it_says(tmp_path, written, meant):
    loaded = load(tmp_path, f"server: {{allow_plaintext_lan: {written}}}\n"
                            f"hub: {{local_terminal: {written}}}\n"
                            f"preferences: {{notifications: {{desktop: {written}}}}}\n")
    assert (loaded.server.allow_plaintext_lan, loaded.hub.local_terminal,
            loaded.preferences.notifications.desktop) == (meant,) * 3
    assert loaded.config_ignored == ()


@pytest.mark.parametrize("key", ["cli_brains", "api_brains", "local_endpoints"])
def test_an_empty_list_offers_none(tmp_path, key):
    """It offered all of them again: "remove a name to hide it" was true for
    every name but the last."""
    none = load(tmp_path, f"hub: {{{key}: []}}\n")
    assert getattr(none.hub, key) == () and none.config_ignored == ()
    missing = load(tmp_path, "hub: {local_terminal: true}\n")
    assert getattr(missing.hub, key) == getattr(D.hub, key) != ()


def test_numbers_in_quotes_and_limits_without_an_end(tmp_path):
    loaded = load(tmp_path, "guardrails: {max_hourly_spend_usd: '2.5', max_concurrent_instances: .inf}\n"
                            "launch: {boot_timeout_seconds: .inf}\n"
                            "autopilot: {approval_timeout_seconds: .inf}\n"
                            "gateway: {response_ttl_hours: 0}\n"
                            "launch_note: x\n")
    assert loaded.config_ignored == ("launch_note: not a setting",)
    assert loaded.guardrails.max_hourly_spend_usd == 2.5
    assert loaded.guardrails.max_concurrent_instances > 10 ** 6
    # The code makes a date and a whole number of these; infinity is neither.
    round(loaded.launch.boot_timeout_seconds)
    datetime.now(timezone.utc) + timedelta(seconds=loaded.autopilot.approval_timeout_seconds)


def test_the_least_idle_time_is_the_one_for_a_launch(tmp_path):
    short = load(tmp_path, "idle: {timeout_seconds: 120, timeout_min_seconds: 60}\n")
    assert short.idle.timeout_seconds == 120 and short.config_ignored == ()


def test_an_unknown_connection_mode_is_named(tmp_path):
    from app.connections import CONNECTION_MODES
    for mode in CONNECTION_MODES:
        assert load(tmp_path, f"connection: {{default_mode: {mode}}}\n").config_ignored == ()
    loaded = load(tmp_path, "connection: {default_mode: tailscal}\n")
    [said] = loaded.config_ignored
    assert said.startswith("connection.default_mode: 'tailscal' ")
    assert loaded.default_connection_mode == "tailscal"      # refused at the launch


def test_lists(tmp_path):
    loaded = load(tmp_path, "launch: {fallback_instance_types: gpu_1x_a10}\n"
                            "hub: {cli_brains: claude, local_endpoints: [ollama, {name: a, base_url: b}]}\n")
    # One name without brackets was a list of its letters.
    assert loaded.launch.fallback_instance_types == ("gpu_1x_a10",)
    assert loaded.hub.cli_brains == ("claude",)
    assert [e.name for e in loaded.hub.local_endpoints] == ["a"]
    [said] = loaded.config_ignored
    assert said.startswith("hub.local_endpoints: 'ollama' ")


@pytest.mark.parametrize("section", ["guardrails", "idle", "preferences", "harness", "swarm"])
@pytest.mark.parametrize("value", ["5", "[a]", "text"])
def test_a_section_that_is_none(tmp_path, section, value):
    loaded = load(tmp_path, f"{section}: {value}\n")
    assert getattr(loaded, section) == getattr(load(tmp_path, ""), section)
    [said] = loaded.config_ignored
    assert said.startswith(f"{section}: ")


@pytest.mark.parametrize("name", ["approvals", "guardrails"])
def test_a_section_of_the_preferences_that_is_none(tmp_path, name):
    loaded = load(tmp_path, f"preferences: {{{name}: true}}\n")
    assert loaded.preferences == Preferences()
    [said] = loaded.config_ignored
    assert said.startswith(f"preferences.{name}: True ")


def test_an_unknown_section_of_the_preferences_is_named_once(tmp_path):
    loaded = load(tmp_path, "preferences: {approvls: {launch_gpu: false}}\n")
    assert loaded.config_ignored == ("preferences.approvls: not a setting",)


@pytest.mark.parametrize("text", ["guardrails: {a: 1", "\tidle: 5\n", "- a\n- b\n", "just words\n",
                                  "idle: 2026-13-45\n"])
def test_a_file_that_nobody_can_read_is_no_reason_for_the_defaults(tmp_path, text):
    """local_terminal: false may stand in it."""
    with pytest.raises(SystemExit, match="config.yaml"):
        load(tmp_path, text)


# -- preferences ------------------------------------------------------------------------


@pytest.mark.parametrize("section, key, value", [
    ("approvals", "launch_gpu", "maybe"), ("approvals", "launch_gpu", None),
    ("approvals", "run_job", 2), ("notifications", "desktop", "sure"),
    ("guardrails", "max_hourly_spend_usd", -1), ("guardrails", "max_hourly_spend_usd", "four"),
    ("guardrails", "max_hourly_spend_usd", True), ("guardrails", "max_concurrent_instances", 1.5),
    ("data_safety", "scope", "everything"), ("data_safety", "if_unsaveable", "yolo"),
    ("data_safety", "max_local_gib", -5), ("data_safety", "local_dir", ""),
    ("data_safety", "local_dir", "rescued"), ("data_safety", "local_dir", None),
    ("worklog", "mirror_dir", "vault/Manifold"), ("providers", "default_provider", 5),
    ("templates", "favorites", "vllm-serve"), ("templates", "favorites", ["vllm-serve", 5])])
def test_a_preference_without_a_meaning_is_not_saved(client, section, key, value):
    before = client.get("/preferences").json()["preferences"]
    refused = client.put("/preferences", json={
        section: {key: value}, "onboarding": {"completed": True}})
    assert refused.status_code == 422, refused.text
    assert f"{section}.{key}: " in refused.json()["detail"]
    assert client.get("/preferences").json()["preferences"] == before


def test_a_switch_sent_as_text_is_not_turned_round(client):
    """bool("false") is true: the gate that somebody opened stayed shut, and
    `terminate_instance: "false"` closed one."""
    saved = client.put("/preferences", json={
        "approvals": {"launch_gpu": "false", "terminate_instance": "no"},
        "guardrails": {"max_hourly_spend_usd": "9.5", "max_concurrent_instances": 2.0},
        "worklog": {"mirror_dir": ""}})
    assert saved.status_code == 200, saved.text
    now = saved.json()["preferences"]
    assert now["approvals"]["launch_gpu"] is False
    assert now["approvals"]["terminate_instance"] is False
    assert now["guardrails"]["max_hourly_spend_usd"] == 9.5
    assert now["guardrails"]["max_concurrent_instances"] == 2


def test_what_an_older_version_stored_is_read_without_harm():
    """0.3.3 stored whatever the page sent. An emptied "Save to" field put
    rescued files below the folder that the backend was started in."""
    stored = {"data_safety": {"local_dir": "", "to_local": True},
              "guardrails": {"max_hourly_spend_usd": math.inf, "monthly_budget_usd": 100.0},
              "from_a_newer_version": {"a": 1}}
    prefs = preferences_from_dict(Preferences(), stored)
    assert prefs.data_safety.local_dir == "~/Manifold/rescued"
    assert prefs.data_safety.to_local and prefs.guardrails.monthly_budget_usd == 100
    assert prefs.guardrails.max_hourly_spend_usd == 0
    assert len(wrong_preferences(stored)) == 3


# -- the demo ---------------------------------------------------------------------------


@pytest.mark.parametrize("asked, mock", [
    ("", False), ("0", False), ("false", False), ("1", True), ("true", True), ("Yes ", True)])
def test_who_asks_for_the_demo_gets_it(asked, mock):
    assert mock_mode(asked) is mock


def test_an_unclear_wish_for_the_demo_does_not_start_the_real_mode():
    with pytest.raises(SystemExit, match="MANIFOLD_MOCK"):
        mock_mode("demo")
