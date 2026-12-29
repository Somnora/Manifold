"""What leaves a text before it goes further: into the bell and the worklog as the error
of a job, or into a dataset made from agent sessions (Phase 410). All keys are made up."""

import json
import re
import time
from pathlib import Path

import pytest

from app.harness.distill_export import _ENV_SECRET_NAMES, redact_value
from app.job_errors import what_the_log_says
from app.redact import GONE, redact_secrets

KEY = "Ab3dE6gH9jK2mN5pQ8sT1vW4xY7zA0cD3fG6"
HEX = "0123456789abcdef" * 2


@pytest.mark.parametrize("text", [
    f"fatal: unable to access 'https://bot:{KEY}@gitlab.com/x/y.git/': 403",
    f"fatal: Authentication failed for 'https://{KEY}@github.com/x/y.git/'",
    f"OperationalError: postgresql://me:{KEY}@db:5432/x refused",
    f"HTTPError: 403 for url: https://s3.x/y?X-Amz-Signature={KEY}&x=1",
    f"HTTPError: 403 for url: https://x.y/z?a=1&token={KEY}",
    f"error: github_pat_11{KEY}_{KEY}", f"error: glpat-{KEY[:20]}", f"error: AIza{KEY[:35]}",
    f"error: ya29.{KEY}", f"error: xoxb-123456789012-{KEY}", f"error: npm_{KEY}",
    f"error: nvapi-{KEY}{KEY}", f"error: tskey-auth-{KEY}", f"error: dckr_pat_{KEY}",
    f"error: secret_box_{HEX}.{KEY}", f"error: eyJhbGciOiJI.eyJzdWIiOiIx.{KEY}",
    f"error: sent Authorization: Basic {KEY}", f"error: hf_{KEY}", f"error: sk-proj-{KEY}",
    f"error: wandb login --api-key {KEY}", f"error: --hf-token={KEY}",
    f"error: {{'password': '{KEY}'}}",
])
def test_a_key_is_not_in_the_error_of_a_job(text):
    said = what_the_log_says([text], 1)
    assert GONE in said and KEY[:20] not in said


@pytest.mark.parametrize("text", [
    "error: git@github.com:Somnora/Manifold.git not found",
    "error: ssh://git@github.com/Somnora/Manifold.git not found",
    "error: http://127.0.0.1:8080/v1/models@main refused",
    "error: --max-tokens 163840 is more than the model reads",
    "error: --tokenizer Qwen/Qwen3-8B has no chat template",
    "error: Basic information about secret_files is missing",
    f"error: commit {HEX} is not on branch token-count",
    "ValueError: max_tokens=163840 is larger than max_model_len: 32768",
])
def test_what_is_no_key_stays(text):
    assert redact_secrets(text) == (text, 0)


@pytest.mark.parametrize("command", [
    f'bash -c "export HF_TOKEN={KEY}"', f'HF_TOKEN="{KEY}"\nls', f'password: "{KEY}"',
    f"client = X(api_key='{KEY}')", f'git clone "https://me:{KEY}@x.y/z"',
    f'curl --token "{KEY}"', f"TOKEN={KEY}\nls -la", json.dumps({"api_key": KEY, "n": 1}),
    json.dumps({"a": json.dumps({"api_key": KEY})}),
])
def test_json_text_loses_the_key_and_stays_json(command):
    """The keys in it stand between quotes with backslashes. They were not found, or a
    backslash went with them and left text that nobody can read as JSON."""
    said, count = redact_secrets(json.dumps({"command": command}))
    assert count == 1 and KEY not in said
    assert GONE in json.loads(said)["command"]


def test_a_value_goes_by_its_name():
    given = {"env": {"WANDB_API_KEY": KEY, "PORT": "163840"}, "max_tokens": "163840", "token": "a"}
    assert redact_value(given) == (
        {"env": {"WANDB_API_KEY": GONE, "PORT": "163840"}, "max_tokens": "163840", "token": "a"}, 1)


def test_every_secret_of_our_own_is_looked_for_word_for_word():
    """Two of S3 and Tailscale's were missing, and those of S3 have no form of their own."""
    example = Path(__file__).parents[2] / ".env.example"
    names = re.findall(r"^#? ?(\w*(?:KEY|TOKEN|SECRET)\w*)=", example.read_text(encoding="utf-8"), re.M)
    assert len(names) > 5 and not set(names) - set(_ENV_SECRET_NAMES)


def test_each_key_counts_once():
    text = f"API_KEY=hf_{KEY} https://me:hf_{KEY}@x.y --token hf_{KEY}"
    assert redact_secrets(text)[1] == 3
    assert redact_secrets(redact_secrets(text)[0])[1] == 0


@pytest.mark.parametrize("piece", ["a", "\\", "://", "a-", "token", "x.", "token=\\", "secret_a"])
def test_a_long_line_takes_no_time(piece):
    began = time.perf_counter()
    redact_secrets("--token=" + piece * (200_000 // len(piece)))
    assert time.perf_counter() - began < 3
