"""What leaves a text before it goes further: into the bell and the worklog as the error
of a job, or into a dataset made from agent sessions (Phase 410). All keys are made up."""

import json
import re
import time
from pathlib import Path

import pytest

from app.db import Database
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


REFERENCES = [
    'docker run -e HF_TOKEN="$HF_TOKEN" x', "export HF_TOKEN=${HF_TOKEN}", "TOKEN=%HF_TOKEN%",
    "HF_TOKEN=$(gcloud auth print-access-token)", "$env:HF_TOKEN=$env:OTHER_NAME",
    'token = os.environ["HF_TOKEN"]', 'token = os.environ.get("HF_TOKEN", "")',
    'token = os.getenv(\n    "HF_TOKEN")', "password = getpass.getpass()",
    'api_key = load(str(Path.home() / "x"))', "login(token=hf_token, api_key=settings.api_key)",
    "ACCESS_KEY=process.env.ACCESS_KEY", "self.token = args.hub_login",
    "https://${USER}:${PASS}@host/x", "https://oauth2:$GITLAB_TOKEN@gitlab.com/x",
    'key = X(password=password, token=None)', "def f(self, token=None): pass",
    'api_key = (os.environ.get("X_API_KEY") or "").strip()', "`x/?token=${TOKEN}`",
    'token = line.split("=")[1]', "curl x?token=$TOKEN&n=1", "TOKEN=$TOKEN; ls",
    "if x: f(api_key=os.environ.get('A_KEY', '').strip())",
    '--api-key "$OPENAI_KEY"', 'token: "your-token-here"', "API_KEY=<your-key>",
    'api_key="not-needed"', "tokenizer.pad_token = tokenizer.eos_token",
    '{"pad_token": "<|endoftext|>"}', 'mask_token = "[MASK_ME]"', 'eos_token="im_end_of_it"',
    "next_token = logits.argmax(-1)", "uses Bearer authentication for it",
]


@pytest.mark.parametrize("text", REFERENCES)
def test_what_only_says_where_a_key_is_stays(text):
    """`token = os.environ["HF_TOKEN"]` lost its middle, and a model learned from it."""
    for form in (text, json.dumps({"c": text}), json.dumps({"a": json.dumps({"c": text})})):
        assert redact_secrets(form) == (form, 0)


@pytest.mark.parametrize("text", [
    "HF_TOKEN=realvalue123abc", 'password: "correcthorse"', "PASSWORD=abX9(kk2vv",
    "PASSWORD=topsecret", "PASSWORD=abc[def]ghi", 'password="$2b$12$KIXabcdefgh"', 'password: "$ecret99x"',
    "PASSWORD=my_password", "TOKEN=${HF_TOKEN:-realone1}", "token=abc.def.ghi12",
    "PASSWORD={abc123!}", "PASSWORD=password1",
    "PASSWORD=$O(hXyG?", 'password: "$B)($MudpMnx|y:r"', "PASSWORD=amp[DBJut])4n95B",
    'password: "hXuN[UsMZx]"', "TOKEN='c(cbbY)'", "login --api-key Xa([XXZ])",
    "token='<b{})9>]a.$c.a>a('", "export X_TOKEN=D().HaOHs_L$Ks*ol7g",
    "Authorization: Bearer authentic8ed77", 'password=make(api_key="abc123456")',
    "SECRET=<abc>def123",
    "TOKEN=$ABCdef12", "https://me:$Abc12x@h/", "HF_TOKEN=a.b(c)d9e8f7", "access_token=tokenXk29",
])
def test_what_looks_a_little_like_a_reference_goes(text):
    for form in (text, json.dumps({"c": text})):
        said, count = redact_secrets(form)
        assert count == 1 and GONE in said


def test_a_reference_under_a_name_stays_too():
    given = {"HF_TOKEN": "$HF_TOKEN", "pad_token": "[PAD_ME]", "password": "$2b$12$KIXab"}
    assert redact_value(given) == ({**given, "password": GONE}, 1)


def test_no_key_enters_the_audit_log(tmp_path):
    """Every viewer reads it, and nothing is ever deleted from it. What only might be a
    secret stays: the log says what was done (Phase 100)."""
    db = Database(tmp_path / "a.db")
    db.record_audit("mcp", "run_command", json.dumps({"command": f'x --login "hf_{KEY}"', "n": 1}))
    db.record_audit("owner", "instance_command", "i-1: 'PASSWORD=correcthorse x' -> exit 0")
    said = [row["detail"] for row in db.list_audit()]
    assert json.loads(said[1]) == {"command": f'x --login "{GONE}"', "n": 1}
    assert said[0] == "i-1: 'PASSWORD=correcthorse x' -> exit 0"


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


@pytest.mark.parametrize("piece", ["a", "\\", "://", "a-", "token", "x.", "token=\\", "secret_a",
                                   "token=a(", "token=a()", "token=a((()", "a.", "token=$(", "token={a "])
def test_a_long_line_takes_no_time(piece):
    began = time.perf_counter()
    redact_secrets("--token=" + piece * (200_000 // len(piece)))
    assert time.perf_counter() - began < 3
