"""A parameter says which values it takes (Phase 311). The templates' scripts
asked themselves, so a wrong value was found on a machine that had been launched
for the job."""

import re

import pytest
from fastapi.testclient import TestClient

from app.dispatcher import ParameterError, coerce_parameters
from app.main import create_app
from app.run_capsules import template_spec_yaml
from app.templates import TemplateError, load_templates, parse_template
from tests.conftest import make_settings, mock_connect_fn
from tests.test_premerge_templates import bootstrap_with
from tests.test_template_values import COMMAND, HEAD, PARAMETER, REPO, coerced, whole

TEMPLATES = load_templates(REPO / "templates")[0]

WRONG = {
    "choices: small": "choices of parameter 'p' must be a list: [small, large]",
    "choices: []": "choices of parameter 'p' must be a list",
    "choices: [{a: 1}]": "choices of parameter 'p' must be string",
    # YAML reads these two as true and false, and nobody could choose "on".
    "choices: [on, off]": "on in the choices of parameter 'p' would arrive as 'True'",
    "choices: [1.10]": "1.10 in the choices of parameter 'p' would arrive as '1.1'",
    "type: integer, choices: [1, x]": "choices of parameter 'p' must be integer",
    "type: boolean, choices: [true]": "choices of parameter 'p' does nothing: its type is boolean",
    "min: 1": "min of parameter 'p' does nothing: its type is string",
    "type: integer, min: one": "min of parameter 'p' must be integer, got 'one'",
    "type: integer, max: 1.5": "max of parameter 'p' must be integer",
    "type: number, max: .nan": "max of parameter 'p' must be number",
    "type: integer, min: 5, max: 2": "min of parameter 'p' is above its max",
    "type: integer, min: 1, default: 0":
        "the default of parameter 'p' is not one of its own values: it takes 1 or more, not 0",
    "choices: [a, b], default: c": "it takes one of a, b, not 'c'",
    "choices: [a, b], or_repo: maybe": "or_repo of parameter 'p' must be true or false",
    "or_repo: true": "or_repo of parameter 'p' does nothing without the choices of a string",
}


@pytest.mark.parametrize("part", WRONG)
def test_a_limit_that_makes_no_sense_is_not_saved(part):
    with pytest.raises(TemplateError) as refused:
        parse_template(whole(PARAMETER % part), author_role="admin")
    assert WRONG[part] in str(refused.value)


@pytest.mark.parametrize("part", WRONG)
def test_in_a_file_it_is_a_warning_and_limits_nothing(part):
    """The file ran until now, when `choices` and `min` did nothing."""
    template = parse_template(whole(PARAMETER % part))
    assert any(WRONG[part] in w for w in template.warnings)
    assert template.parameters[0].limits() == {}


@pytest.mark.parametrize("declared, right, wrong, said", [
    ("choices: [a, b]", "b", "B", "parameter 'p' takes one of a, b, not 'B'"),
    ('choices: ["", a]', "", "c", "takes one of \"\", a, not 'c'"),
    ("choices: [a, b], or_repo: true", "org/m", "m",
     "takes one of a, b or a HuggingFace repo (owner/name), not 'm'"),
    ('choices: ["on", "off"]', "on", "yes", "takes one of on, off"),
    ("type: integer, choices: [2, 4]", "4", 3, "takes one of 2, 4, not 3"),
    ("type: integer, min: 1", 1, 0, "parameter 'p' takes 1 or more, not 0"),
    ("type: integer, max: 9", "-3", 10, "takes 9 or less, not 10"),
    ("type: integer, min: 0, max: 50", 0, "60", "takes 0 to 50, not 60"),
    ("type: number, min: 0.1, max: 1", 0.1, 0.05, "takes 0.1 to 1.0, not 0.05"),
])
def test_only_what_a_parameter_takes_is_queued(declared, right, wrong, said):
    coerced(declared, p=right)
    with pytest.raises(ParameterError, match=re.escape(said)):
        coerced(declared, p=wrong)


def test_a_limit_is_shown_and_goes_into_the_capsule():
    """A job is sent from the copy in its capsule, and a replay is too."""
    template = parse_template(
        HEAD + COMMAND + PARAMETER % "type: integer, default: 3, min: 0, max: 5")
    [shown] = template.to_api()["parameters"]
    assert (shown["min"], shown["max"]) == (0, 5) and "choices" not in shown
    copy = parse_template(template_spec_yaml(template), author_role="admin")
    assert copy.parameters == template.parameters
    [plain] = parse_template(whole("")).to_api()["parameters"]
    assert not {"min", "max", "choices", "or_repo"} & set(plain)
    either = parse_template(whole(PARAMETER % "choices: [a, b], or_repo: true"))
    assert either.to_api()["parameters"][0]["or_repo"] is True
    copy = parse_template(template_spec_yaml(either), author_role="admin")
    assert copy.parameters == either.parameters


@pytest.mark.parametrize("name, values, said", [
    ("gguf-quantize", {"model_dir": "m", "quant": "q4"}, "one of Q4_K_M, Q5_K_M, Q8_0, F16"),
    ("llm-synthesize", {"input_path": "a.csv", "instruction": "x", "output_format": "json"},
     "one of records, alpaca"),
    ("llm-synthesize", {"input_path": "a.csv", "instruction": "x", "holdout_pct": 60}, "0 to 50"),
    ("llm-judge", {"input_name": "a", "criteria": "x", "threshold": 70}, "1 to 10"),
    ("llm-eval", {"eval_name": "a", "student_path": "b", "student_device": "gpu"},
     "one of auto, cpu, cuda"),
    ("whisper-batch", {"language": "english"}, "one of auto, af, .*, en, .*, no, .*, yue, not"),
    ("whisper-batch", {"model_size": "large-v4"}, "large-v3-turbo, .* or a HuggingFace repo"),
    ("sdxl-generate", {"prompt": "x", "count": 0}, "1 or more"),
    ("lerobot-act", {"dataset": "d", "steps": 0}, "1 or more"),
    ("vllm-serve", {"model_id": "org/m", "tensor_parallel": 0}, "1 or more"),
])
def test_what_a_script_would_end_with_is_refused_before(name, values, said):
    with pytest.raises(ParameterError, match=said):
        coerce_parameters(TEMPLATES[name], values)


def test_the_scripts_ask_for_the_same():
    """A choice that only one of the two knows could never be used."""
    def declared(name, parameter):
        return next(p for p in TEMPLATES[name].parameters if p.name == parameter)

    quants = re.search(r'case "\$q" in ([\w|]+)\)', TEMPLATES["gguf-quantize"].command)[1]
    assert declared("gguf-quantize", "quant").choices == tuple(quants.split("|"))
    for name, parameter, line in (
            ("llm-synthesize", "output_format", r"out_format not in \((.*?)\)"),
            ("llm-eval", "student_device", r"student_device not in \((.*?)\)")):
        asked = re.search(line, " ".join(TEMPLATES[name].env.values()))[1]
        assert declared(name, parameter).choices == tuple(re.findall(r'"(\w+)"', asked))
    for name, parameter in (("llm-synthesize", "holdout_pct"), ("llm-judge", "threshold")):
        low, high = re.search(rf"not (\d+) <= {parameter} <= (\d+)",
                              " ".join(TEMPLATES[name].env.values())).groups()
        assert (declared(name, parameter).min, declared(name, parameter).max) == (
            int(low), int(high))


def test_nothing_is_launched_for_a_value_that_is_not_taken(
        tmp_path, mock_client, mock_storage, mock_sidecar):
    app = create_app(
        make_settings(tmp_path), lambda_client=mock_client,
        storage_factory=lambda fs: mock_storage, connect_fn=mock_connect_fn,
        sidecar_factory=lambda conn: mock_sidecar)
    with TestClient(app) as client:
        answer = client.post("/tasks", json={
            "template": "llm-judge", "auto_manage": True, "gpu_type": "gpu_1x_a10",
            "parameters": {"input_name": "a.jsonl", "criteria": "x", "threshold": 70}})
        assert answer.status_code == 422 and "takes 1 to 10, not 70" in answer.text
        assert client.get("/tasks").json()["tasks"] == []


@pytest.mark.parametrize("asked, passed", [(24, "32"), (64, "64"), (2, "8"), (600, "600")])
def test_a_lora_rank_that_vllm_does_not_know_becomes_the_next_one(asked, passed):
    """It takes no others, and a server with rank 24 ended at its start."""
    argv = bootstrap_with(TEMPLATES["vllm-serve"], {
        "model_id": "org/m", "enable_lora": True, "max_lora_rank": asked})["args"]
    assert argv[argv.index("--max-lora-rank") + 1] == passed


@pytest.mark.parametrize("on_gpu, in_memory, passed", [(12, 8, "12"), (4, 8, "8"), (4, 0, None)])
def test_as_many_loras_are_cached_as_are_served(on_gpu, in_memory, passed):
    """With fewer the server ended, and 8 is what the template says for whoever
    raises only max_loras."""
    argv = bootstrap_with(TEMPLATES["vllm-serve"], {
        "model_id": "org/m", "enable_lora": True, "max_loras": on_gpu,
        "max_cpu_loras": in_memory})["args"]
    assert ("--max-cpu-loras" in argv) == bool(passed)
    if passed:
        assert argv[argv.index("--max-cpu-loras") + 1] == passed
