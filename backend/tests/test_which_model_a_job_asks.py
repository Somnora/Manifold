"""A job that writes training data asks a model on its own machine, at a port. The
template says 8080, and a second model has another port: the job asked 8080, where
nobody was, waited five minutes and failed (Phase 621)."""

import pytest

from app import serving
from app.templates import ParameterError, load_templates
from tests.harness_support import REPO_TEMPLATES_DIR
from tests.test_safety_hook import launch_and_wait

TEMPLATES, _ = load_templates(REPO_TEMPLATES_DIR)
SYNTHESIZE = TEMPLATES["llm-synthesize"]
ASKED = {"input_path": "datasets/mails.csv", "instruction": "Say what it is about."}


def serve(db, port, name="support-8b", on="i-1", running=True, template="vllm-serve"):
    task = db.create_task(template=template, target_instance_id=on, parameters={
        "model_id": "Qwen/Qwen3-8B", "served_model_name": name, "port": port})
    if running:
        db.update_task(task, status="running", instance_id=on)
    return task


def given(db, on=None, template=SYNTHESIZE, **parameters):
    return serving.with_port_to_ask(template, {**ASKED, **parameters}, TEMPLATES, db, on)


def test_the_only_model_is_asked_whatever_its_port(db):
    assert given(db) == ASKED                       # nobody knows of one
    serve(db, 8081)
    assert given(db) == {**ASKED, "port": 8081}
    assert given(db, "i-1") == {**ASKED, "port": 8081}
    assert given(db, "i-2") == ASKED                # none there


def test_a_port_that_was_given_stays(db):
    serve(db, 8081)
    assert given(db, port=8080) == {**ASKED, "port": 8080}


def test_the_model_at_the_usual_port_is_asked_as_before(db):
    serve(db, 8081)
    serve(db, 8080, "teacher")
    assert given(db) == ASKED


def test_an_address_elsewhere_needs_no_port(db):
    serve(db, 8081)
    elsewhere = {**ASKED, "teacher_base_url": "https://models.example/v1"}
    assert given(db, teacher_base_url="https://models.example/v1") == elsewhere


def test_several_models_and_none_at_the_usual_port(db):
    serve(db, 8081)
    serve(db, 8082, "other", on="i-2")
    with pytest.raises(ParameterError) as refused:
        given(db)
    said = str(refused.value)
    assert said.startswith("Nothing was queued: llm-synthesize asks a model")
    assert "port 8081 (support-8b on " in said and "port 8082 (other on " in said
    assert given(db, "i-2") == {**ASKED, "port": 8082}


def test_a_server_in_the_queue_counts_and_one_somebody_registered(db):
    serve(db, 8083, running=False)
    assert given(db) == {**ASKED, "port": 8083}
    assert given(db, "i-2") == ASKED                # it is for another machine
    db.register_endpoint(instance_id="i-2", port=8090, model_id="by-hand",
                         note="", created_by=None)
    assert given(db, "i-2") == {**ASKED, "port": 8090}
    assert [(m.model_id, m.port, m.instance_id, m.running)
            for m in serving.askable_models(TEMPLATES, db)] == [
        ("by-hand", 8090, "i-2", True), ("support-8b", 8083, "i-1", False)]


def test_other_jobs_are_left_alone(db):
    serve(db, 8081)
    script = {"script": "train.py"}
    assert serving.with_port_to_ask(TEMPLATES["script-run"], script, TEMPLATES, db) is script


def test_over_http(client):
    machine = launch_and_wait(client)
    db = client.app.state.orchestrator.db
    task = serve(db, 8081, on=machine)
    assert client.get("/models/askable").json() == {"models": [{
        "model_id": "support-8b", "port": 8081, "task_id": task, "instance_id": machine,
        "running": True, "machine": db.machine_name(machine), "gives_embeddings": None}]}
    sent = client.post("/tasks", json={"template": "llm-synthesize", "parameters": ASKED})
    assert sent.status_code == 202, sent.text
    assert sent.json()["task"]["parameters"]["port"] == 8081
    needs = {t["name"]: t.get("needs_model") for t in client.get("/templates").json()["templates"]}
    assert needs["llm-synthesize"] == {"port": "port", "unless": "teacher_base_url"}
    assert needs["vllm-serve"] is None
