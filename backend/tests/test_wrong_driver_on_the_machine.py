"""A job is not sent to a machine whose GPU driver its image refuses (Phase 607).

The first job on a machine asks `nvidia-smi -q` whether the GPU is ready, and that also
says which driver it has. Docker looked at it as well, but only after it had downloaded
the image, many gigabytes, and then the job had failed.
"""

import pytest

from app.dispatcher import gpu_driver
from app.model_compiler import IMAGE_DRIVER
from app.templates import load_templates
from tests import test_premerge_dispatcher as whole
from tests.harness_support import REPO_TEMPLATES_DIR


def smi(driver, cuda, card="NVIDIA A100-SXM4-80GB", cuda_is="CUDA Version"):
    return f"""\
==============NVSMI LOG==============

Timestamp                                 : Thu Dec 31 08:12:45 2026
Driver Version                            : {driver}
{cuda_is:<42}: {cuda}

Attached GPUs                             : 1
GPU 00000000:06:00.0
    Product Name                          : {card}
    Product Brand                         : NVIDIA
"""


TEMPLATES, _ = load_templates(REPO_TEMPLATES_DIR)
OLD, NEW = smi("560.35.05", "12.6"), smi("580.95.05", "13.0")


@pytest.mark.parametrize("output, driver", [
    (OLD, (560, 12.6, "NVIDIA A100-SXM4-80GB")),
    (smi("595.12", "13.2", cuda_is="CUDA UMD Version"), (595, 13.2, "NVIDIA A100-SXM4-80GB")),
    (smi("550.54.14", "N/A"), None),
    ("nvidia-smi: command not found", None),
    ("", None),
])
def test_what_the_machine_says_about_its_driver(output, driver):
    assert gpu_driver(output) == driver


def test_an_image_in_the_table_is_one_of_a_template():
    assert set(IMAGE_DRIVER) <= {template.image for template in TEMPLATES.values()}


@pytest.fixture
def rig(tmp_path, db, monkeypatch):
    rig = whole.Rig(tmp_path, db, TEMPLATES)
    rig.sent = []

    async def stream(conn, command, task_id):
        rig.sent.append(command)
        return 0, "", ""

    async def nothing(*_args, **_kwargs):
        return None
    monkeypatch.setattr(rig.dispatcher, "_stream_run", stream)
    monkeypatch.setattr(rig.dispatcher, "_what_is_missing", nothing)

    async def run(job, iid):
        await rig.dispatcher._run_task(rig.queue.get(job), iid, rig.orch.connections[iid])
        return rig.queue.get(job)
    rig.run = run
    for iid, says in (("i-old", OLD), ("i-new", NEW)):
        rig.launch(iid, filesystem="fs")
        rig.connect(iid, [(0, says, "")])
    return rig


def server(rig, **where):
    return rig.queue.enqueue(template="vllm-serve", parameters={"model_id": "org/m"}, **where)


async def test_a_job_for_any_machine_goes_on_to_the_next_one(rig):
    job = server(rig)
    back = await rig.run(job, "i-old")
    assert back["status"] == "queued" and not rig.sent
    said = " ".join(row["line"] for row in rig.queue.get_logs(job))
    assert ("has GPU driver 560, and the image vllm/vllm-openai:latest does not start with "
            "that one") in said and "it is queued again" in said

    rig.dispatcher._not_taken.clear()                       # its pause is over
    [(task, iid, _)] = rig.dispatcher._pick_dispatchable()
    assert (task["id"], iid) == (job, "i-new")
    await rig.run(job, "i-new")
    assert rig.sent


async def test_it_waits_and_says_why_while_there_is_no_other_machine(rig):
    del rig.orch.connections["i-new"]
    job = server(rig)
    await rig.run(job, "i-old")
    rig.dispatcher._not_taken.clear()
    assert rig.dispatcher._pick_dispatchable() == []
    assert "GPU driver 560" in rig.dispatcher.waiting_reason(rig.queue.get(job))
    # A job whose image takes that driver is not held up.
    other = rig.queue.enqueue(template="llamacpp-serve", parameters={"model": "org/m-GGUF"})
    assert [task["id"] for task, _, _ in rig.dispatcher._pick_dispatchable()] == [other]


async def test_a_job_for_that_machine_ends_and_says_what_to_do(rig):
    job = server(rig, target_instance_id="i-old")
    ended = await rig.run(job, "i-old")
    assert ended["status"] == "failed" and not rig.sent
    assert ended["error"] == (
        f"The job did not run: {rig.db.machine_name('i-old')} has GPU driver 560, and the "
        f"image vllm/vllm-openai:latest does not start with that one. Run it on another "
        f"machine.")
    # The next one is sent there too, and hears it as well: it would wait for ever.
    again = server(rig, target_instance_id="i-old")
    assert [task["id"] for task, _, _ in rig.dispatcher._pick_dispatchable()] == [again]


async def test_a_machine_that_does_not_say_its_driver_gets_the_job(rig):
    rig.connect("i-old", [(0, "", "")])
    await rig.run(server(rig), "i-old")
    assert rig.sent
