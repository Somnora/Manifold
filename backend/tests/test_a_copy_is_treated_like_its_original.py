"""What Manifold knows about a bundled job goes for a copy of it (Phase 658). The rules go
by the job's name, and a copy has another one."""

from types import SimpleNamespace

import pytest

from app import engine_options
from app.estimates import estimate_job
from app.gateway_router import Endpoint
from app.model_catalog import models_to_start_with
from app.model_compiler import parser_advice
from app.needs_models import named
from app.run_capsules import template_spec_yaml
from app.serving import list_serving_endpoints
from app.template_copy import own_copy
from app.templates import (TemplateError, effective_parameters, names_model,
                           parameter_value_problems, parse_template)
from tests.test_a_copy_that_can_be_saved import saved, text_of
from tests.test_no_machine_without_the_files import TEMPLATES


def copy_of(name: str):
    return saved(own_copy(TEMPLATES[name], text_of(name), TEMPLATES, TEMPLATES, {})[1])


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_the_rules_say_the_same(name):
    template, copy = TEMPLATES[name], copy_of(name)
    values = effective_parameters(template, {"model_id": "Qwen/Qwen3-0.6B", "model": "org/m",
                                             "base_model": "org/b", "tensor_parallel": 4})
    values |= {"extra_args": "--gpu-memory-utilization 7"} if "extra_args" in values else {}
    for of in (engine_options.gpus, engine_options.takes_all_memory, engine_options.loads_less):
        assert of(copy.original, values) == of(template.original, values), of
    assert parameter_value_problems(copy, values) == parameter_value_problems(template, values)
    assert [names_model(copy, p) for p in copy.parameters] == [
        names_model(template, p) for p in template.parameters]
    assert named(copy, values) == named(template, values)
    assert parser_advice(copy, values) == parser_advice(template, values)
    assert models_to_start_with(copy.original) == models_to_start_with(name)
    guess = estimate_job(copy.name, "gpu_1x_a10", [], 100, copy.original)
    assert guess.minutes == estimate_job(name, "gpu_1x_a10", [], 100).minutes


def test_it_stays_so_in_the_record_of_a_run():
    """A job is sent from there, and the live template may be gone."""
    frozen = parse_template(template_spec_yaml(copy_of("vllm-serve")))
    assert (frozen.name, frozen.original) == ("my-vllm-serve", "vllm-serve")
    assert "based_on" not in template_spec_yaml(TEMPLATES["vllm-serve"])


@pytest.mark.parametrize("name, engine", [
    ("vllm-serve", "vllm"), ("sglang-serve", "sglang"), ("llamacpp-serve", None)])
def test_the_gateway_knows_its_engine(name, engine):
    copy = copy_of(name)
    task = {"id": "t1", "status": "running", "instance_id": "i-1", "template": copy.name,
            "parameters": {"model_id": "org/m", "model": "org/m"}, "started_at": None}
    db = SimpleNamespace(get_run_capsule_for_task=lambda _: None,
                         list_registered_endpoints=lambda _=None: [])
    [served] = list_serving_endpoints({copy.name: copy}, db, running_tasks=[task])
    assert (served.template, served.original) == (copy.name, name)
    assert "original" not in served.to_dict()
    endpoint = Endpoint(instance_id="i-1", port=8080, task_id="t1", model_id="org/m",
                        template=served.template, original=served.original)
    assert endpoint.engine == engine


def test_only_a_bundled_job_can_be_named(client):
    text = text_of("gpu-smoke").replace("name: gpu-smoke", "name: mine\nbased_on: other", 1)
    refused = client.post("/templates/custom", json={"yaml": text})
    assert refused.status_code == 422
    assert "based_on names no bundled job: 'other'" in refused.json()["detail"]
    with pytest.raises(TemplateError, match="based_on must be the name of a bundled job"):
        saved(text.replace("based_on: other", "based_on: [a]"))
