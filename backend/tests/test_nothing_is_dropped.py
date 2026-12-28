"""What somebody asks for is done or refused, never left out without a word
(Phase 193; Phase 191 did it for the fields of a request)."""

import dataclasses
import re

import pytest
import yaml

from app import agent, chat_tools
from app.config import Settings, load_settings
from app.policy import PolicyError, load_policy
from app.preferences import wrong_preferences
from app.strict_yaml import read_yaml
from app.templates import TemplateError, parse_template
from tests.test_autopilot import (ScriptedBrain, build_app, make_brain_instance,
                                  wait_run)
from tests.test_harness_config import REPO_ROOT
from tests.test_safety_hook import launch_and_wait, wait_connected

# -- the address and the body of a request -------------------------------------------


def said(answer) -> list[tuple]:
    assert answer.status_code == 422, answer.text
    return [tuple(error["loc"]) for error in answer.json()["detail"]]


@pytest.mark.parametrize("ask", [
    dict(params={"dry_run": "true"}), dict(params={"force": "false", "Force": "true"}),
    dict(json={"force": True}), dict(json=["force"]), dict(content=b"force=true")])
def test_a_termination_that_asks_for_more_does_not_happen(client, mock_client, ask):
    iid = launch_and_wait(client)
    wait_connected(client, iid)
    refused = client.request("DELETE", f"/instances/{iid}", **ask)
    assert said(refused) and mock_client.instances[iid].status == "active"
    assert "force" in refused.text and "Nothing was done" in refused.text
    assert '"input"' not in refused.text         # what was sent is not repeated


@pytest.mark.parametrize("ask", [{}, dict(json={}), dict(json=None), dict(content=b""),
                                 dict(params={"force": "false", "token": "t"})])
def test_an_ordinary_termination_happens(client, mock_client, ask):
    iid = launch_and_wait(client)
    wait_connected(client, iid)
    assert client.request("DELETE", f"/instances/{iid}", **ask).status_code == 200
    assert mock_client.instances[iid].status != "active"


def test_a_question_with_a_wrong_name_is_not_answered(client):
    assert said(client.get("/audit", params={"limt": 5})) == [("query", "limt")]
    assert client.get("/audit", params={"limit": 5}).status_code == 200


def test_the_clients_of_the_gateway_may_send_what_they_like(client):
    assert client.get("/v1/models", params={"beta": "true"}).status_code == 200


# -- jobs ------------------------------------------------------------------------------


@pytest.mark.parametrize("more, named", [
    ({"gpu_type": "gpu_1x_a10", "region": "us-east-1"}, "gpu_type, region"),
    ({"provider": "gcp"}, "provider"),
    ({"auto_manage": True, "gpu_type": "gpu_1x_a10", "region": "us-east-1",
      "filesystem": "manifold-data", "target_instance_id": "i-1"}, "target_instance_id")])
def test_a_job_is_not_queued_when_part_of_it_would_not_count(client, more, named):
    refused = client.post("/tasks", json={"template": "gpu-smoke", **more})
    assert refused.status_code == 422 and named in refused.json()["detail"]
    assert client.get("/tasks").json()["tasks"] == []


def test_fields_that_are_empty_ask_for_nothing(client):
    queued = client.post("/tasks", json={"template": "gpu-smoke", "gpu_type": None,
                                         "region": "", "target_instance_id": None})
    assert queued.status_code == 202


# -- what a model writes ----------------------------------------------------------------


@pytest.mark.parametrize("prompt, table", [
    (agent.SYSTEM_PROMPT, agent.ACTION_ARGS), (chat_tools.TOOLS_PROMPT, chat_tools.TOOL_ARGS)])
def test_the_prompt_and_the_check_name_the_same_arguments(prompt, table):
    told: dict[str, set] = {}       # run_job stands there in two forms
    for name, args in re.findall(r"^- (\w+) (\{.*?\})(?: ->|$)", prompt, re.M):
        told.setdefault(name, set()).update(
            re.findall(r'"(\w+)"\??: ', args.replace("{...}", "")))
    assert told == {name: set(args) for name, args in table.items()}


def test_every_action_has_a_handler():
    assert all(hasattr(agent.Autopilot, f"_act_{name}")
               for name in agent.ACTION_ARGS if name != "done")
    assert all(hasattr(chat_tools.ChatToolExecutor, f"_act_{name}")
               for name in chat_tools.TOOL_ARGS)


def autopilot(tmp_path, clouds, storage, sidecar, *actions, gated=()):
    """The steps of a run whose model says these actions, in a new app."""
    from fastapi.testclient import TestClient
    brain = ScriptedBrain([])
    with TestClient(build_app(tmp_path, clouds, storage, sidecar, brain)) as client:
        iid = make_brain_instance(client)
        brain.replies = [action.replace("$ID", iid) for action in actions]
        run = client.post("/autopilot/runs", json={
            "brain_instance_id": iid, "goal": "the goal",
            "approve_actions": list(gated)}).json()["run"]
        steps = wait_run(client, run["id"])["steps"]
        return iid, steps, client.get("/tasks").json()["tasks"], client.get("/audit").text


def test_autopilot_refuses_before_it_asks_a_person(tmp_path, mock_client, mock_storage,
                                                   mock_sidecar):
    iid, steps, _, audit = autopilot(
        tmp_path, mock_client, mock_storage, mock_sidecar,
        '{"action": "terminate_instance", "args": {"instance_id": "$ID", "dry_run": true}}',
        gated=["terminate_instance"])
    refused = steps[0]["result"]["error"]
    assert "no argument dry_run" in refused and "lose_home_files" in refused
    assert mock_client.instances[iid].status == "active"
    assert "approval_requested" not in audit


def test_autopilot_says_where_a_job_runs(tmp_path, mock_client, mock_storage, mock_sidecar):
    iid, steps, tasks, _ = autopilot(
        tmp_path, mock_client, mock_storage, mock_sidecar,
        '{"action": "run_job", "args": {"template": "gpu-smoke", "instance_id": "$ID"}}',
        '{"action": "run_job", "args": {"template": "gpu-smoke", "instance_id": "gone"}}')
    assert steps[0]["result"]["task"]["status"] == "queued"
    assert "gone" in steps[1]["result"]["error"]
    assert [t["target_instance_id"] for t in tasks if t["template"] == "gpu-smoke"] == [iid]


# -- settings ---------------------------------------------------------------------------


def load(tmp_path, text: str) -> Settings:
    (tmp_path / "config.yaml").write_text(text)
    (tmp_path / ".env").write_text("")
    return load_settings(tmp_path / "config.yaml", tmp_path / ".env")


def test_the_shipped_settings_all_count(tmp_path):
    assert load(tmp_path, (REPO_ROOT / "config.yaml").read_text()).config_ignored == ()


def test_every_setting_can_be_set(tmp_path):
    """A field that the loader does not read keeps its default whatever the
    file says. busy_util_pct was one."""
    values = {field.name: dataclasses.asdict(getattr(Settings(), field.name))
              for field in dataclasses.fields(Settings)
              if dataclasses.is_dataclass(getattr(Settings(), field.name))}
    loaded = load(tmp_path, yaml.safe_dump(yaml.safe_load(
        yaml.dump(values, Dumper=_Plain))))
    assert loaded.config_ignored == ()


class _Plain(yaml.SafeDumper):
    pass


_Plain.add_representer(tuple, lambda dumper, value: dumper.represent_list(list(value)))


@pytest.mark.parametrize("text, named", [
    ("guardrails: {max_hourly_spend: 2}", "guardrails.max_hourly_spend"),
    ("guardrail: {max_hourly_spend_usd: 2}", "guardrail"),
    ("harness: {local_root: [/a]}", "harness.local_root"),
    ("swarm: {roles: {scout: {max_step: 3}}}", "swarm.roles.scout.max_step"),
    ("hub: {local_endpoints: [{name: a, url: b}]}", "hub.local_endpoints.url"),
    ("preferences: {approvals: {lauch_gpu: false}}", "preferences.approvals.lauch_gpu"),
    ("guardrails:\n  max_hourly_spend_usd: 2\n  max_hourly_spend_usd: 9",
     "max_hourly_spend_usd (line 2)"),
    ("idle: {poll_seconds: 5}\nidle: {timeout_seconds: 600}", "idle (line 1)")])
def test_a_line_without_effect_is_named(tmp_path, caplog, text, named):
    [ignored] = load(tmp_path, text).config_ignored
    assert ignored.startswith(f"{named}: ") and named in caplog.text


@pytest.mark.parametrize("text", ["", "guardrails:\n", "idle:\nlaunch:\nssh:\n",
                                  "idle: {poll_seconds: 5}\nidle: {poll_seconds: 5}"])
def test_an_empty_section_or_the_same_twice_is_no_mistake(tmp_path, text):
    assert load(tmp_path, text).config_ignored == ()


def test_the_bell_says_it_once(tmp_path, mock_client, mock_storage, mock_sidecar):
    from fastapi.testclient import TestClient
    for _ in range(2):
        with TestClient(build_app(tmp_path, mock_client, mock_storage, mock_sidecar, None,
                                  config_ignored=("idel: not a setting",))) as client:
            told = [n for n in client.get("/notifications").json()["notifications"]
                    if n["kind"] == "setting_ignored"]
            assert len(told) == 1 and "idel" in told[0]["body"]


def test_a_misspelled_preference_is_not_saved(client):
    before = client.get("/preferences").json()["preferences"]
    refused = client.put("/preferences", json={
        "approvals": {"run_job": True, "lauch_gpu": True}})
    assert refused.status_code == 422 and "approvals.lauch_gpu" in refused.json()["detail"]
    assert client.get("/preferences").json()["preferences"] == before
    assert client.put("/preferences", json=before).status_code == 200


def test_which_preferences_are_unknown():
    assert wrong_preferences(None) == [] == wrong_preferences({"approvals": None})
    assert wrong_preferences({"approvals": {"gated_actions": 1, "run_job": 1}}) == [
        "approvals.gated_actions: not a setting"]


def test_a_policy_that_says_two_things_is_refused(tmp_path):
    path = tmp_path / "policy.yaml"
    path.write_text("launch: {max_hourly_rate_usd: 2}\nlaunch: {allowed_regions: [a]}\n")
    with pytest.raises(PolicyError, match=r"launch \(line 1\)"):
        load_policy(path)


def test_a_template_with_a_key_twice(tmp_path):
    text = ('name: z\ndescription: d\nimage: "python:3.12"\ncommand: x\n'
            'env: {A: 1}\nenv: {B: 2}\n')
    with pytest.raises(TemplateError, match=r"env \(line 5\)"):
        parse_template(text, source="custom", author_role="admin")
    assert any("env (line 5)" in w for w in parse_template(text, source="z.yaml").warnings)


def test_references_and_merges_are_no_doubles():
    said, lost = read_yaml("a: &a {x: 1, y: 2}\nb: {<<: *a, x: 3}\nc: *a\n")
    assert said["b"] == {"x": 3, "y": 2} and lost == []
    many = "l0: &l0 [1]\n" + "".join(
        f"l{n}: &l{n} [{', '.join([f'*l{n - 1}'] * 9)}]\n" for n in range(1, 9))
    assert read_yaml(many + "l8: 1\n")[1] == ["l8 (line 9)"]


def test_autopilot_does_not_end_somebody_elses_machine(
        tmp_path, mock_client, mock_storage, mock_sidecar, monkeypatch):
    """It did, with force and without a word: it never said who was asking."""
    from app import agent
    monkeypatch.setattr(agent, "current_principal", lambda: "bob")
    iid, steps, _, _ = autopilot(
        tmp_path, mock_client, mock_storage, mock_sidecar,
        '{"action": "terminate_instance", "args": {"instance_id": "$ID", "force": true}}')
    refused = steps[0]["result"]["error"]
    assert "launched by 'api', not by 'bob'" in refused
    assert "confirm_owner" not in refused
    assert mock_client.instances[iid].status == "active"
