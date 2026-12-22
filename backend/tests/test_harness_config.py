"""Phase 119: the `harness:` block of config.yaml is actually readable.

The loader names every key explicitly, so a key it forgets is silently
stuck at its default (busy_util_pct shipped that way once). These tests
write real config files and go through load_settings(), and they pin the
clamps and the fall-backs that keep a bad harness value from stopping the
backend.
"""

from __future__ import annotations

import logging
from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from app.config import (REPO_ROOT, HarnessSettings, Settings,
                        harness_settings_from_dict, load_settings)


def load_with(tmp_path: Path, harness_yaml: str):
    """load_settings() over a config.yaml holding only this harness block."""
    path = tmp_path / "config.yaml"
    path.write_text(harness_yaml)
    return load_settings(config_path=path, env_path=tmp_path / ".env").harness


def test_defaults_match_the_design():
    h = HarnessSettings()
    assert h.local_roots == ()
    assert h.local_sandbox == "auto"
    assert h.sandbox_image == "python:3.12-slim"
    assert h.max_output_tokens == 16384
    assert h.default_context_window == 32768
    assert h.compact_threshold == 0.78
    assert h.keep_recent_turns == 8
    assert h.spill_threshold_bytes == 16384
    assert h.spill_threshold_tokens == 4096
    assert h.spill_head_lines == 40
    assert h.spill_tail_lines == 40
    assert h.max_steps_per_run == 100
    assert h.max_repeated_failures == 6
    assert h.shell_timeout_seconds == 120.0
    assert h.max_shell_timeout_seconds == 1800.0
    assert h.approval_timeout_seconds == 600.0
    assert h.gated_classes == ("gpu_spend", "shell_mutating",
                               "shell_destructive", "external_mcp_write")
    assert h.pinned_files == ("AGENTS.md", "CLAUDE.md")
    assert h.pinned_max_bytes == 24576
    assert h.mcp_servers_file == "mcp_servers.json"
    assert h.mcp_call_timeout_seconds == 60.0
    assert h.checkpoint_max_file_bytes == 52_428_800
    assert h.read_max_bytes == 24576
    assert Settings().harness == HarnessSettings()


# Every field, each set to a value that is NOT its default.
CUSTOM = """
harness:
  local_roots: ["~/code", /srv/repos]
  local_sandbox: host
  sandbox_image: ghcr.io/me/toolchain:1
  max_output_tokens: 8192
  default_context_window: 131072
  compact_threshold: 0.6
  keep_recent_turns: 4
  spill_threshold_bytes: 8000
  spill_threshold_tokens: 2000
  spill_head_lines: 10
  spill_tail_lines: 20
  max_steps_per_run: 50
  max_repeated_failures: 9
  shell_timeout_seconds: 60
  max_shell_timeout_seconds: 900
  approval_timeout_seconds: 120
  gated_classes: [gpu_spend, file_write]
  pinned_files: [AGENTS.md]
  pinned_max_bytes: 1000
  mcp_servers_file: my-mcp.json
  mcp_call_timeout_seconds: 30
  checkpoint_max_file_bytes: 1000000
  read_max_bytes: 4096
"""


def test_every_key_is_readable_from_config_yaml(tmp_path):
    h = load_with(tmp_path, CUSTOM)
    expected = HarnessSettings(
        local_roots=("~/code", "/srv/repos"),
        local_sandbox="host",
        sandbox_image="ghcr.io/me/toolchain:1",
        max_output_tokens=8192,
        default_context_window=131072,
        compact_threshold=0.6,
        keep_recent_turns=4,
        spill_threshold_bytes=8000,
        spill_threshold_tokens=2000,
        spill_head_lines=10,
        spill_tail_lines=20,
        max_steps_per_run=50,
        max_repeated_failures=9,
        shell_timeout_seconds=60.0,
        max_shell_timeout_seconds=900.0,
        approval_timeout_seconds=120.0,
        gated_classes=("gpu_spend", "file_write"),
        pinned_files=("AGENTS.md",),
        pinned_max_bytes=1000,
        mcp_servers_file="my-mcp.json",
        mcp_call_timeout_seconds=30.0,
        checkpoint_max_file_bytes=1_000_000,
        read_max_bytes=4096,
    )
    assert h == expected
    # Guard for the next key someone adds: it must be in CUSTOM (and so in
    # the loader) with a non-default value, or this fails.
    defaults = HarnessSettings()
    unchanged = [f.name for f in fields(HarnessSettings)
                 if getattr(h, f.name) == getattr(defaults, f.name)]
    assert unchanged == []
    assert isinstance(h.max_output_tokens, int)
    assert isinstance(h.shell_timeout_seconds, float)


@pytest.mark.parametrize("text", ["", "harness:\n", "harness: null\n",
                                  "gateway:\n  shed_waiting: 2\n"])
def test_a_missing_or_empty_block_is_the_defaults(tmp_path, text):
    assert load_with(tmp_path, text) == HarnessSettings()


def test_a_block_that_is_not_a_mapping_is_the_defaults(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="manifold.config"):
        assert load_with(tmp_path, "harness: [1, 2]\n") == HarnessSettings()
    assert "expected a mapping" in caplog.text


@pytest.mark.parametrize("key,value,expected", [
    ("compact_threshold", 0.1, 0.3),
    ("compact_threshold", 1.5, 0.95),
    ("compact_threshold", 0.3, 0.3),
    ("max_steps_per_run", 0, 1),
    ("max_steps_per_run", -5, 1),
    ("max_repeated_failures", -1, 0),
    ("shell_timeout_seconds", 0, 1.0),
    ("max_shell_timeout_seconds", 0, 1.0),
    ("approval_timeout_seconds", 0, 1.0),
    ("approval_timeout_seconds", -60, 1.0),
    ("mcp_call_timeout_seconds", 0, 1.0),
    ("max_output_tokens", 0, 1),
    ("default_context_window", 10, 1024),
    ("keep_recent_turns", 0, 1),
    ("spill_threshold_bytes", 0, 1),
    ("spill_threshold_tokens", -1, 1),
    ("spill_head_lines", -3, 0),
    ("spill_tail_lines", -3, 0),
    ("pinned_max_bytes", -1, 0),
    ("checkpoint_max_file_bytes", -1, 0),
    ("read_max_bytes", 10, 1024),
])
def test_clamps(tmp_path, caplog, key, value, expected):
    with caplog.at_level(logging.WARNING, logger="manifold.config"):
        h = load_with(tmp_path, f"harness:\n  {key}: {value}\n")
    assert getattr(h, key) == expected
    if value != expected:
        assert f"harness.{key}" in caplog.text


def test_the_default_shell_timeout_never_exceeds_the_cap(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="manifold.config"):
        h = load_with(tmp_path, "harness:\n  shell_timeout_seconds: 3000\n"
                                "  max_shell_timeout_seconds: 600\n")
    assert (h.shell_timeout_seconds, h.max_shell_timeout_seconds) == \
        (600.0, 600.0)
    assert "shell_timeout_seconds" in caplog.text


@pytest.mark.parametrize("value", ['"lots"', "yes", "true", "[1]", "{a: 1}",
                                   ".inf", "-.inf", ".nan", "1.0e+400"])
def test_a_value_that_is_not_a_number_keeps_the_default(tmp_path, caplog,
                                                        value):
    with caplog.at_level(logging.WARNING, logger="manifold.config"):
        h = load_with(tmp_path, f"harness:\n  max_steps_per_run: {value}\n"
                                f"  approval_timeout_seconds: {value}\n")
    assert h.max_steps_per_run == 100
    assert h.approval_timeout_seconds == 600.0
    assert "is not a number" in caplog.text


@pytest.mark.parametrize("value,expected", [
    ("auto", "auto"), ("docker", "docker"), ("host", "host"),
    ("podman", "auto"), ("Docker", "auto"), ("null", "auto"), ("1", "auto")])
def test_local_sandbox_falls_back_to_auto(tmp_path, caplog, value, expected):
    with caplog.at_level(logging.WARNING, logger="manifold.config"):
        h = load_with(tmp_path, f"harness:\n  local_sandbox: {value}\n")
    assert h.local_sandbox == expected
    if expected != value:
        assert "local_sandbox" in caplog.text


def test_unknown_gated_classes_are_dropped_with_a_warning(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="manifold.config"):
        h = load_with(tmp_path, "harness:\n  gated_classes: [gpu_spend, "
                                "teleport, file_write, gpu_spend, 7]\n")
    assert h.gated_classes == ("gpu_spend", "file_write")
    assert "teleport" in caplog.text
    assert "dropping entry 7" in caplog.text


def test_an_empty_gated_list_is_honoured(tmp_path):
    # The floors (host commands, MCP tools) live in code, not in this list.
    assert load_with(tmp_path, "harness:\n  gated_classes: []\n") \
        .gated_classes == ()


def test_a_gated_value_that_is_not_a_list_keeps_every_default_gate(
        tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="manifold.config"):
        h = load_with(tmp_path, "harness:\n  gated_classes: file_write\n")
    assert h.gated_classes == HarnessSettings().gated_classes
    assert "must be a list" in caplog.text


def test_local_roots_keep_only_absolute_paths(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="manifold.config"):
        h = load_with(tmp_path, 'harness:\n  local_roots: ["~/code", '
                                '"/srv/repos", "relative/dir", "", "  ", 5, '
                                'null]\n')
    assert h.local_roots == ("~/code", "/srv/repos")
    assert "relative/dir" in caplog.text


def test_local_roots_that_are_not_a_list_turn_local_sessions_off(
        tmp_path, caplog):
    # A security allowlist fails closed: a bare string is not guessed at.
    with caplog.at_level(logging.WARNING, logger="manifold.config"):
        h = load_with(tmp_path, "harness:\n  local_roots: ~/code\n")
    assert h.local_roots == ()
    assert "must be a list" in caplog.text


def test_string_settings_fall_back_when_blank(tmp_path):
    h = load_with(tmp_path, 'harness:\n  sandbox_image: ""\n'
                            '  mcp_servers_file: "  "\n  pinned_files: []\n')
    assert h.sandbox_image == "python:3.12-slim"
    assert h.mcp_servers_file == "mcp_servers.json"
    assert h.pinned_files == ()


def test_the_parser_never_raises_on_junk():
    junk = {"local_roots": {"a": 1}, "local_sandbox": ["x"],
            "sandbox_image": 3, "compact_threshold": "high",
            "gated_classes": 5, "pinned_files": "AGENTS.md",
            "mcp_servers_file": None, "read_max_bytes": object()}
    h = harness_settings_from_dict(junk)
    assert h.local_roots == ()
    assert h.local_sandbox == "auto"
    assert h.gated_classes == HarnessSettings().gated_classes
    assert h.pinned_files == HarnessSettings().pinned_files
    assert h.read_max_bytes == 24576
    assert harness_settings_from_dict(None) == HarnessSettings()


def test_the_shipped_config_yaml_loads_and_documents_every_key(tmp_path):
    shipped = REPO_ROOT / "config.yaml"
    settings = load_settings(config_path=shipped, env_path=tmp_path / ".env")
    # The block ships with every value at its default, and local sessions
    # off until someone lists a folder.
    assert settings.harness == HarnessSettings()
    block = yaml.safe_load(shipped.read_text())["harness"]
    assert block["local_roots"] == []
    assert set(block) == {f.name for f in fields(HarnessSettings)}
