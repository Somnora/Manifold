"""Autopilot: an agent loop driven by a model served ON an instance.

The brain is any OpenAI-compatible model server Manifold itself launched
(vllm-serve). Each turn, the loop sends the conversation to the brain over
the managed SSH connection, expects EXACTLY ONE JSON action back, executes
it against Manifold's own guarded operations, and feeds the observation to
the next turn. GPU A literally manages GPU B.

Safety model — same philosophy as the MCP bridge, one level deeper:
- The action surface is a fixed allowlist below. There is no shell action,
  no arbitrary HTTP, no self-modification.
- Every launch goes through orchestrator.request_launch: budget,
  concurrency, and region guards bind the autopilot exactly as they bind
  the dashboard. A rejection comes back as an observation the model can
  read and adapt to.
- Hard step cap per run (config: autopilot.max_steps_cap), a wait cap so
  the loop cannot sleep forever, and a per-turn chat timeout.
- Every step is persisted (agent_steps) and audited (actor "autopilot"),
  so the dashboard shows the loop as it happens. Runs are cancellable, and one
  that stopped before it was done can go on from its steps (Phase 585).
- A protocol that small open-weight models can actually follow: one JSON
  object per turn, errors returned as data. Malformed output is bounced
  back with a correction hint; three consecutive failures end the run.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import logging

from . import own_machine, serving
from .auth import bind_principal, current_principal
from .chat_templates import NO_ANSWER
from .config import Settings
from .counted import counted
from .db import LIVE_LAUNCH_STATUSES, Database, utcnow
from .dispatcher import ParameterError, coerce_parameters
from .lambda_api import LambdaAPIError
from .gateway_middleware import estimate_tokens
from .gateway_router import (RouteError, ShortAnswer, route_error_from_upstream,
                             short_answer)
from .model_catalog import models_to_start_with
from .model_client import ModelClientError
from .model_compiler import parser_advice
from .patience import ON_ITS_WAY_SECONDS, Patience
from .orchestrator import (LaunchRejected, Orchestrator, TerminationBlocked,
                           TerminationRefused)
from .preferences import GATEABLE_ACTIONS
from .providers.base import ProviderError, price_note
from .run_capsules import manual_job_snapshot
from .storage import StorageError
from .stored_files import CannotLook
from .task_queue import TaskQueue
from .templates import JobTemplate

logger = logging.getLogger("manifold.autopilot")

MAX_CONSECUTIVE_FAILURES = 3
MAX_HISTORY_MESSAGES = 40      # system prompt + trailing window
# What stands in place of an old result when the conversation grew too long.
LEFT_OUT = json.dumps({"left_out": "This result was removed because the conversation became "
                                   "too long. Repeat the action if you need it again."})
REST_REMOVED = (" ... (Manifold removed the rest: this result was too long for you. "
                "Ask for less of it.)")
SHORT_RESULT = 1000            # characters; cutting one of these makes no room
# What a person can be asked for, in the words of the bell.
_ASKS_TO = {"launch_gpu": "launch a GPU machine", "run_job": "start a job",
            "terminate_instance": "end a machine"}


def _in_short(card: dict) -> str:
    """The fields of a card for the bell; the price stands before them."""
    said = [f"{field.replace('_', ' ')} {value if isinstance(value, str) else json.dumps(value)}"
            for field, value in card.items() if field != "hourly_rate_usd"]
    return ", ".join(said)[:160]


def make_room(conversation: list[dict]) -> bool:
    """For a conversation that is too long for its model: takes out the older
    half (by length) of what the actions returned, and with none left the second
    half of the newest one. What the model wrote stays. False when nothing is
    left to take. The chat with tools does the same (Phase 349)."""
    results = [m for m in conversation if m["role"] == "user"]
    if not results:
        return False
    *earlier, newest = results
    old = [m for m in earlier if len(m["content"]) > len(LEFT_OUT)]
    if old:
        half, taken = sum(len(m["content"]) for m in old) / 2, 0
        for m in old:
            if taken >= half:
                break
            taken += len(m["content"])
            m["content"] = LEFT_OUT
        return True
    if len(newest["content"]) < SHORT_RESULT:
        return False
    newest["content"] = newest["content"][:len(newest["content"]) // 2] + REST_REMOVED
    return True


# Actions that CHANGE something: they spend money, queue work, write a
# template, move files, or stop billing. Everything else the loop can call
# (list_*, get_*, wait) only reads. The split is what lets a finished run
# be judged by what it DID rather than by whether it managed to say "done".
EFFECTFUL_ACTIONS = frozenset({
    "launch_gpu", "run_job", "save_template", "sync_outputs",
    "terminate_instance", "cancel_launch", "cancel_job",
})


# Every action and the arguments that it reads. One that is not here is
# refused: `run_job` with an `instance_id` used to run on whatever machine was
# free, and the model was told that it had worked (Phase 193).
ACTION_ARGS = {
    "list_instance_types": ("provider",),
    "list_instances": (),
    "list_files": ("filesystem", "folder"),
    "launch_gpu": ("instance_type", "region", "filesystem", "provider"),
    "get_launch_status": ("launch_id",),
    "cancel_launch": ("launch_id",),
    "list_templates": (),
    "run_job": ("template", "parameters", "instance_id", "auto_manage",
                *own_machine.MACHINE_ARGS),
    "save_template": ("yaml",),
    "get_job_status": ("task_id",),
    "get_job_logs": ("task_id", "tail"),
    "cancel_job": ("task_id",),
    "sync_outputs": ("instance_id",),
    "terminate_instance": ("instance_id", "force", "lose_home_files", "save_here"),
    "wait": ("seconds",),
    "done": ("summary",),
}


def refuse_args(action: str, args: dict, actions: dict[str, tuple]) -> str | None:
    """Why this call cannot run as it was written, or None. For the model."""
    if action not in actions:
        return f"unknown action '{action}'. Valid: {', '.join(actions)}"
    unknown = [name for name in args if name not in actions[action]]
    if not unknown:
        return None
    takes = ", ".join(actions[action]) or "no arguments"
    return (f"{action} has no argument {', '.join(unknown)}. Nothing was done. "
            f"It takes: {takes}")


def _succeeded(step: dict) -> bool:
    """An action that came back with an "error" key changed nothing - the
    guards refused it, or the arguments were wrong. Only results without
    one count as having happened."""
    result = step.get("result")
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except (TypeError, ValueError):
            return False
    return isinstance(result, dict) and "error" not in result


def run_effect(steps: list[dict]) -> dict:
    """What a run actually DID, derived from its own recorded steps.

    Pure, and computed at READ time on purpose: it costs nothing, it needs
    no migration, and it reclassifies runs that finished before this
    existed - which is the point, because the runs that motivated it are
    already in the database.

    Why it exists: `done` was the only thing separating "succeeded" from
    everything else, so a brain that opened with a fabricated summary and
    called `done` scored the same green badge as a run that launched a
    GPU, ran a job, and cleaned up. Two real runs on the owner's machine
    ended `succeeded` having done nothing at all, while the one that did
    the whole job was labelled `exhausted` for running out of turns. The
    labels were exactly backwards, and the fix is to stop inferring
    accomplishment from the last word the model said.

    Returns:
      effect     "acted" if any effectful action actually went through,
                 else "no_effect"
      launched   this run started an instance
      terminated this run stopped one, or gave its launch up in time
    """
    launched = terminated = acted = False
    for step in steps or []:
        action = step.get("action")
        if action not in EFFECTFUL_ACTIONS or not _succeeded(step):
            continue
        acted = True
        if action == "launch_gpu":
            launched = True
        elif action in ("terminate_instance", "cancel_launch"):
            terminated = True
    return {
        "effect": "acted" if acted else "no_effect",
        "launched": launched,
        "terminated": terminated,
    }


def still_on(db, steps: list[dict]) -> list[dict]:
    """The machines that a run launched and that have not ended. From the
    launches and not from what the run did: a launch can fail after it was asked
    for, and somebody else, or the idle timer, can end a machine (Phase 352)."""
    return on_now(db.get_launch(str((step["result"].get("launch") or {}).get("id")))
                  for step in steps or []
                  if step.get("action") == "launch_gpu" and _succeeded(step))


def on_now(launches) -> list[dict]:
    """The ones of these launches whose machines have not ended."""
    on = []
    for launch in launches:
        if (launch is None or launch["status"] not in LIVE_LAUNCH_STATUSES
                or launch["resolved_at"]):
            continue
        cents = launch["hourly_rate_cents"]
        on.append({
            "launch_id": launch["id"], "instance_id": launch["lambda_instance_id"],
            "instance_type": launch["launched_type"] or launch["requested_type"],
            "hourly_rate_usd": None if cents is None else cents / 100})
    return on


def named(machines: list[dict]) -> str:
    return "; ".join(
        m["instance_type"] + ("" if m["hourly_rate_usd"] is None
                              else f", ${m['hourly_rate_usd']:.2f} an hour")
        for m in machines)


def machines_on(on: list[dict]) -> str:
    """For the title of a notification about whoever launched them."""
    return ("" if not on else ", its machine is still on" if len(on) == 1
            else f", {len(on)} of its machines are still on")


def parse_action(text: str) -> tuple[dict | None, str | None]:
    """Extract the first JSON object with an "action" key from model text.

    Tolerates code fences and prose around the JSON — small models add
    both. Returns (parsed, None) or (None, error_for_the_model)."""
    cleaned = text.replace("```json", "```").replace("```", " ")
    decoder = json.JSONDecoder()
    idx = cleaned.find("{")
    while idx != -1:
        try:
            obj, _ = decoder.raw_decode(cleaned, idx)
        except json.JSONDecodeError:
            idx = cleaned.find("{", idx + 1)
            continue
        if isinstance(obj, dict) and isinstance(obj.get("action"), str):
            args = obj.get("args")
            if args is None:
                obj["args"] = {}
            elif not isinstance(args, dict):
                return None, '"args" must be a JSON object'
            return obj, None
        idx = cleaned.find("{", idx + 1)
    return None, (
        "Your reply contained no JSON action. Respond with exactly one "
        'JSON object: {"thought": "...", "action": "<name>", "args": {...}}'
    )


CUT_OFF = (
    "Your reply was cut off at its token limit before it held a whole JSON "
    "action, so nothing was done. Keep the thought to one sentence and send "
    "exactly one JSON object."
)


SYSTEM_PROMPT = """You are Manifold Autopilot, an agent operating a Lambda Cloud GPU \
orchestrator to accomplish the user's goal.

Respond with EXACTLY ONE JSON object per turn, nothing else:
{"thought": "<brief reasoning>", "action": "<name>", "args": {...}}

Actions:
- list_instance_types {"provider"?: str} -> the cloud it read ("provider") and its GPU types with $/hr and regions_with_capacity (regions that have capacity right now). A cloud that does not report capacity gives regions_offered and capacity "unknown" instead: the type is sold there, and only a launch finds out if it is in stock. "filesystems" are the storage that a launch there can name. Omit provider for the account default
- list_instances {} -> running instances with connection state
- list_files {"filesystem": str, "folder"?: str} -> what is in one folder of a filesystem, "" being its root. Look here for the name of a file that a job reads, never guess it, and for what a job wrote
- launch_gpu {"instance_type": str, "region": str, "filesystem"?: str, "provider"?: str} -> start a GPU (async; poll get_launch_status). "filesystem" is one of those list_instance_types gave, and it must be in "region"; without one nothing on the machine outlives it and most jobs refuse to run there. Pass the "provider" list_instance_types reported, so the launch goes to the cloud whose catalog you chose from
- get_launch_status {"launch_id": str} -> launching|retrying|booting|active|failed
- cancel_launch {"launch_id": str} -> give up a launch that still waits for a GPU (launching or retrying); later, terminate_instance ends its machine
- list_templates {} -> runnable job templates and their parameters; those that serve a model name good current ones, newer than those you know
- run_job {"template": str, "parameters": {...}, "instance_id"?: str} -> queue a job on that instance; without instance_id on the first free one, which may be a machine you did not start
- run_job {"template": str, "parameters": {...}, "auto_manage": true, "instance_type": str, "region": str, "filesystem": str, "provider"?: str} -> better for a single job: Manifold launches a GPU only for it, saves its files and terminates it when the job ends. Do neither yourself then
- save_template {"yaml": str} -> create a custom job template (image, command with {{param}} placeholders, parameter schema; mounts only under {persistent} or /workspace/ephemeral). Use when the goal needs a job no existing template covers - then run it with run_job. The template stays for the user afterwards, so parameterize it well.
- get_job_status {"task_id": str} -> queued|running|succeeded|failed|skipped + outputs
- get_job_logs {"task_id": str, "tail": int} -> recent log lines
- cancel_job {"task_id": str} -> stop a job, queued or running; the instance goes on and bills, unless it was launched only for this job
- sync_outputs {"instance_id": str} -> save ephemeral scratch to persistent storage
- terminate_instance {"instance_id": str, "force": bool, "lose_home_files"?: bool, "save_here"?: bool} -> stop billing; force=false first RESCUES ephemeral files (saving them to persistent storage, with save_here=true also to the user's computer: for an instance without a filesystem), and is blocked only if some file still could not be saved, or if the home folder holds files: those are never saved, so move what matters to /workspace/ephemeral or pass lose_home_files=true
- wait {"seconds": number} -> pause before polling again
- done {"summary": str} -> finish the run; ALWAYS end with this

Rules:
- Results arrive as JSON in the next user message. An "error" key means the
  action was refused (budget, concurrency, region guards) - read it and adapt;
  do not repeat a refused action unchanged.
- GPUs cost real money. Prefer the cheapest type that fits. Terminate
  instances you started once the work is finished (sync first if needed).
- One action per turn. Be decisive; you have a limited number of steps.
- Some runs gate certain actions (launch_gpu / run_job / terminate_instance)
  behind HUMAN approval: such an action may take a while to answer, and a
  denial comes back as an error - respect it, adapt or finish instead of
  retrying it.

Goal: {goal}"""


CLOSED = "Manifold was closed while it ran"
# The result of an action that was under way when its run was stopped.
_NOT_ASKED = "The run was stopped before anybody answered whether it may do this. Nothing was done."
_NOT_KNOWN = ("The run was stopped while this was under way, so it may have happened or "
              "not. Look before you do it again.")
_NOT_READ = "The run was stopped before this had an answer."


def as_said(steps: list[dict]) -> list[dict]:
    """The conversation that a run had with its model, from its steps."""
    messages = []
    for step in steps:
        if step["action"] == "__brain_error__":
            continue                        # the model never saw it
        said = ((step["thought"] or NO_ANSWER) if step["action"] == "__invalid__" else
                json.dumps({k: step[k] for k in ("thought", "action", "args")}))
        messages += [{"role": "assistant", "content": said},
                     {"role": "user", "content": json.dumps(step["result"])}]
    return messages


def goes_on(run: dict, now: str) -> str:
    """What the model reads first when its run goes on."""
    return (f"\n\nThe run stopped here at {run['finished_at']} "
            f"({run['error'] or run['status']}). It is {now} now, and the run goes on. "
            f"Machines, launches and jobs may have changed since: look before you act "
            f"on them.")


def limits_to_go_on(run: dict, more_steps: int | None,
                    more_tokens: int | None) -> tuple[int, int | None]:
    """(max_steps, token_budget) for a run that goes on: what it had left, and what
    a person adds. ValueError when nothing is left, or a limit is raised that the
    run does not have."""
    steps, tokens, used = run["max_steps"], run["token_budget"], run["tokens_used"] or 0
    if more_steps and not steps:
        raise ValueError("this run has no step limit")
    if more_tokens and tokens is None:
        raise ValueError("this run has no token limit")
    if more_steps:
        steps = max(steps, run["steps_taken"]) + more_steps
    if more_tokens:
        tokens = max(tokens, used) + more_tokens
    if steps and run["steps_taken"] >= steps:
        raise ValueError(f"the run has taken all of its {steps} steps: say with "
                         f"more_steps how many more it may take")
    if tokens is not None and used >= tokens:
        raise ValueError(f"the run has used up its {tokens:,} tokens: say with "
                         f"more_tokens how many more it may use")
    return steps, tokens


class Autopilot:
    """Owns agent runs: starts the loop task, executes actions, records
    every step, and enforces the caps."""

    def __init__(self, settings: Settings, orchestrator: Orchestrator,
                 queue: TaskQueue, templates: dict[str, JobTemplate],
                 db: Database, *, sleep=asyncio.sleep, notifier=None,
                 template_saver=None, worklog=None,
                 waiting_reason=lambda task: None, cancel_task=None):
        self.settings = settings
        self.orchestrator = orchestrator
        self.queue = queue
        self.templates = templates
        self.db = db
        self._sleep = sleep
        # NotificationCenter (optional): pings when an action pauses for
        # approval and when a run ends. An approval nobody hears about is a
        # stall, not a safety feature.
        self.notifier = notifier
        # Worklog (optional): every finished run becomes one markdown entry
        # other agents can read (see worklog.py).
        self.worklog = worklog
        # template_saver(yaml_text) -> JobTemplate: the same validated save
        # path the Jobs page and MCP use. Lets a run author the job it needs
        # (save_template action) instead of dead-ending when no bundled
        # template fits; what it saves persists for the user.
        self._template_saver = template_saver
        self._waiting_reason = waiting_reason     # Dispatcher.waiting_reason
        self._cancel_task = cancel_task           # Dispatcher.cancel_task
        self.still_coming = None                  # BrainRegistry.still_coming
        self.tasks: dict[str, asyncio.Task] = {}
        self._closing = False           # Manifold ends, nobody cancelled anything
        self._own_jobs: dict[str, set[str]] = {}    # run id -> the jobs it queued

    # -- lifecycle ------------------------------------------------------------------

    def start_run(self, *, goal: str, brain_ref: str,
                  brain_model: str, brain_port: int, max_steps: int,
                  client_fn=None,
                  gated_actions: frozenset[str] = frozenset(),
                  created_by: str | None = None,
                  token_budget: int | None = None) -> str:
        """client_fn() -> chat client for the brain, resolved per turn (an
        instance brain's connection can be replaced mid-run). None keeps
        the legacy instance resolution via the orchestrator.

        gated_actions names the actions that pause for a human Approve/Deny
        (a subset of GATEABLE_ACTIONS). Empty = the run is fully autonomous
        within the guards. The policy is frozen at start: changing the
        default in Settings mid-run does not move the goalposts under a run
        that is already going."""
        gated = frozenset(gated_actions) & set(GATEABLE_ACTIONS)
        run_id = self.db.create_agent_run(
            goal=goal, brain_instance_id=brain_ref,
            brain_model=brain_model, max_steps=max_steps,
            gated_actions=tuple(gated),
            created_by=created_by,
            token_budget=token_budget,
        )
        self.db.record_audit(
            "autopilot", "run_start",
            f"{run_id}: goal={goal[:120]!r} brain={brain_model} "
            f"via {brain_ref} "
            + ("(UNLIMITED steps" if max_steps == 0
               else f"(max {max_steps} steps")
            + ("" if token_budget is None else f", max {token_budget} tokens")
            + (f", approval required for: {', '.join(sorted(gated))}"
               if gated else ", no approval gates") + ")",
        )
        if client_fn is None:
            instance_id = brain_ref.partition(":")[2] or brain_ref
            client_fn = lambda: self.orchestrator.model_client_for(instance_id)  # noqa: E731
        self._begin(run_id, self._run_loop(
            run_id, goal, client_fn, brain_model, brain_port, max_steps, gated,
            created_by=created_by))
        return run_id

    def go_on(self, run_id: str, *, client_fn, brain_ref: str, brain_model: str,
              brain_port: int, more_steps: int | None = None,
              more_tokens: int | None = None) -> None:
        """A run that stopped before it was done goes on from its last step, with
        the approvals that it began with and in the name of who started it. Nothing
        here starts one by itself: it may launch machines. ValueError: it cannot."""
        run = self.db.get_agent_run(run_id)
        if run_id in self.tasks or run["status"] == "running":
            raise ValueError("the run has not ended yet")
        if run["status"] == "succeeded":
            raise ValueError("the run is done. Start another one for what is left to do")
        max_steps, token_budget = limits_to_go_on(
            run, more_steps and min(more_steps, self.settings.autopilot.max_steps_cap),
            more_tokens)
        steps, now = self.db.get_agent_steps(run_id), utcnow()
        self.db.update_agent_run(
            run_id, status="running", finished_at=None, error=None, summary=None,
            resumed_at=now, max_steps=max_steps, token_budget=token_budget,
            brain_instance_id=brain_ref, brain_model=brain_model)
        self.db.record_audit(
            current_principal(), "run_goes_on",
            f"{run_id} after {counted(run['steps_taken'], 'step')}, brain={brain_model} via "
            f"{brain_ref}. It had stopped: {(run['error'] or run['status'])[:150]}")
        # It may cancel the jobs that it queued before (Phase 325).
        self._own_jobs[run_id] = {
            step["result"]["task"]["id"] for step in steps
            if step["action"] == "run_job" and _succeeded(step)}
        if client_fn is None:
            instance_id = brain_ref.partition(":")[2]
            client_fn = lambda: self.orchestrator.model_client_for(instance_id)  # noqa: E731
        self._begin(run_id, self._run_loop(
            run_id, run["goal"], client_fn, brain_model, brain_port, max_steps,
            frozenset(run["approval_policy"]), created_by=run["created_by"],
            earlier=steps, note=goes_on(run, now)))

    def _begin(self, run_id: str, loop) -> None:
        task = asyncio.create_task(loop)
        self.tasks[run_id] = task
        # Settled runs drop out of the registry; without this, a long-lived
        # backend accumulates every finished task object forever and stop()
        # re-cancels hundreds of already-done runs.
        task.add_done_callback(lambda _t: (self.tasks.pop(run_id, None),
                                           self._own_jobs.pop(run_id, None)))

    def close_left_running(self, until: str) -> int:
        """The runs that a backend which was killed left 'running'. They ended with
        it, and nobody was told, also not that their machines are still on."""
        left = self.db.agent_runs_left_running(until)
        for run_id in left:
            self._cut_short(run_id, "failed", CLOSED)
        return len(left)

    def cancel_run(self, run_id: str) -> bool:
        task = self.tasks.get(run_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def stop(self) -> None:
        self._closing = True
        # Snapshot: done-callbacks pop entries from the dict as tasks settle.
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except asyncio.CancelledError:
                pass
        self.tasks.clear()

    # -- the loop ---------------------------------------------------------------------

    async def _run_loop(self, run_id: str, goal: str, client_fn,
                        brain_model: str, brain_port: int,
                        max_steps: int, gated: frozenset[str],
                        created_by: str | None = None,
                        earlier: list[dict] = (), note: str = "") -> None:
        # Phase 79: everything this run creates (launches, jobs) is
        # attributed to whoever STARTED it. Rebound explicitly rather than
        # inherited from the request context, so attribution does not
        # depend on where the task object happened to be created. The
        # audit actor for run events stays "autopilot" - what acted vs.
        # who it acted for.
        bind_principal(created_by)
        # The project brief (Autopilot page) frames every run: the goal
        # reads as one step in the user's project, not an isolated command.
        # Read at run start, so editing the brief never shifts a live run.
        brief = ""
        try:
            content = self.db.get_project_brief()["content"].strip()
            if content:
                brief = (
                    "\nProject context (set by the user; the goal below is "
                    "one step in this project):\n" + content + "\n"
                )
        except Exception:
            logger.exception("project brief read failed; run continues")
        template = SYSTEM_PROMPT
        if brief:
            template = template.replace("Goal: {goal}", brief + "\nGoal: {goal}")
        messages: list[dict] = [
            # .replace, not .format: the prompt is full of literal JSON braces.
            {"role": "system", "content": template.replace("{goal}", goal)},
            {"role": "user", "content": "Begin. What is your first action?"},
            *as_said(earlier),
        ]
        messages[-1]["content"] += note
        messages = self._trim(messages)
        failures = 0
        patience = Patience()
        # max_steps == 0 means UNLIMITED (an explicit user choice): the run
        # ends only via done/cancel/failure. The money for machines is behind
        # approval gates and the launch guards, each wait is capped, and
        # consecutive failures kill the loop. What a paid API bills for the
        # turns is bounded by token_budget alone (Phase 453).
        first = earlier[-1]["seq"] + 1 if earlier else 1
        steps = (itertools.count(first) if max_steps == 0
                 else range(first, max_steps + 1))
        try:
            await self._wait_for_a_download(run_id)
            for seq in steps:
                used_up = self._tokens_used_up(run_id)
                if used_up:
                    self._finish(run_id, seq - 1, "exhausted", error=used_up)
                    return
                try:
                    reply = await self._reply(run_id, patience, client_fn, brain_model,
                                              brain_port, messages)
                except (ModelClientError, asyncio.TimeoutError) as exc:
                    failures += 1
                    said = str(exc) or "no answer in time"
                    self._record(run_id, seq, thought="",
                                 action="__brain_error__", args={},
                                 result={"error": said})
                    too_long = (isinstance(exc, ModelClientError) and
                                route_error_from_upstream(exc).code == "context_length_exceeded")
                    if too_long or patience.tries or failures >= MAX_CONSECUTIVE_FAILURES:
                        what = ("the model reads too little for this run" if too_long
                                else "the model gave no answer")
                        self._finish(run_id, seq, "failed", error=f"{what}: {said}")
                        return
                    await self._sleep(2)
                    continue
                patience = Patience()

                messages.append({"role": "assistant", "content": reply.text or NO_ANSWER})
                parsed, parse_err = parse_action(reply.text)
                if reply.cut and not reply.text.lstrip().startswith(("{", "`")):
                    # Perhaps the first half of a thought, and the action in it
                    # one that was only considered (Phase 372).
                    parsed = None
                if parsed is None:
                    failures += 1
                    observation = {"error": CUT_OFF if reply.cut else parse_err}
                    self._record(run_id, seq, thought=reply.text[:300],
                                 action="__invalid__", args={},
                                 result=observation)
                    if failures >= MAX_CONSECUTIVE_FAILURES:
                        self._finish(run_id, seq, "failed",
                                     error="the model's replies kept reaching "
                                           "their token limit before an action"
                                           if reply.cut else
                                           "the model kept giving answers without "
                                           "an action that can be read")
                        return
                    messages.append({"role": "user",
                                     "content": json.dumps(observation)})
                    continue

                failures = 0
                thought = str(parsed.get("thought", ""))[:500]
                action, args = parsed["action"], parsed["args"]

                if action == "done":
                    summary = str(args.get("summary", ""))[:2000]
                    self._record(run_id, seq, thought=thought, action="done",
                                 args=args, result={"ok": True})
                    self._finish(run_id, seq, "succeeded", summary=summary)
                    return

                # Written down first: the step only comes with the result.
                self.db.update_agent_run(run_id, doing=json.dumps({
                    "seq": seq, "at": utcnow(), "thought": thought,
                    "action": action, "args": args}))
                observation = await self._execute(
                    run_id, seq, action, args, gated)
                self._record(run_id, seq, thought=thought, action=action,
                             args=args, result=observation)
                messages.append({"role": "user",
                                 "content": json.dumps(observation)})
                messages = self._trim(messages)

            # Only a finite range falls through to here; an unlimited run
            # exits solely via done/cancel/failure returns above.
            self._finish(run_id, max_steps, "exhausted",
                         error=f"step limit ({max_steps}) reached before done")
        except asyncio.CancelledError:
            status, why = (("failed", CLOSED) if self._closing
                           else ("cancelled", "cancelled by user"))
            self._cut_short(run_id, status, why, at=utcnow())
            raise
        except Exception as exc:   # never leave a run stuck 'running'
            logger.exception("autopilot run %s crashed", run_id)
            steps = (self.db.get_agent_run(run_id) or {}).get("steps_taken") or 0
            self._finish(run_id, steps, "failed", error=f"internal error: {exc}")

    @staticmethod
    def _trim(messages: list[dict]) -> list[dict]:
        if len(messages) <= MAX_HISTORY_MESSAGES:
            return messages
        # Keep the system prompt and the most recent window.
        return [messages[0]] + messages[-(MAX_HISTORY_MESSAGES - 1):]

    def _record(self, run_id: str, seq: int, *, thought: str, action: str,
                args: dict, result: dict) -> None:
        self.db.add_agent_step(run_id, seq, thought=thought, action=action,
                               args=args, result=result)
        self.db.update_agent_run(run_id, steps_taken=seq, doing=None)
        outcome = "error" if result.get("error") else "ok"
        self.db.record_audit(
            "autopilot", action,
            f"run {run_id} step {seq}: {json.dumps(args)[:150]} -> {outcome}",
        )

    def _cut_short(self, run_id: str, status: str, why: str,
                   at: str | None = None) -> None:
        """A run that ended in the middle: by Cancel, or with Manifold. `at`: when.
        After a kill nobody knows, and the last sign of it is the nearest."""
        self.db.expire_approvals(run_id)
        run = self.db.get_agent_run(run_id)
        steps, doing = self.db.get_agent_steps(run_id), run["doing"]
        at = at or (doing or (steps[-1] if steps else {"at": run["resumed_at"]
                                                       or run["created_at"]}))["at"]
        if doing and all(step["seq"] != doing["seq"] for step in steps):
            asked = self.db.approval_of_step(run_id, doing["seq"])
            self._record(
                run_id, doing["seq"], thought=doing["thought"], action=doing["action"],
                args=doing["args"], result={"cut_short": True, "error": (
                    _NOT_ASKED if asked not in (None, "approved")
                    else _NOT_KNOWN if doing["action"] in EFFECTFUL_ACTIONS
                    else _NOT_READ)})
        self.db.update_agent_run(run_id, status=status, finished_at=at, error=why)
        self.db.record_audit("autopilot", f"run_{status}", f"{run_id}: {why}")
        if why == CLOSED:       # who cancels a run is looking at it
            on = still_on(self.db, steps)
            self._notify(
                "run_finished", "Autopilot run cut short" + machines_on(on),
                (f"{named(on)}. " if on else "") + f"{why}. Resume on the "
                f"Autopilot page lets it go on where it stopped.", ref=run_id)
        self._worklog_run(run_id, status, error=why)

    def _finish(self, run_id: str, steps: int, status: str, *,
                summary: str = "", error: str = "") -> None:
        self.db.update_agent_run(
            run_id, status=status, steps_taken=steps, finished_at=utcnow(),
            summary=summary or None, error=error or None,
        )
        self.db.record_audit(
            "autopilot", f"run_{status}",
            f"{run_id} after {counted(steps, 'step')}"
            + (f": {summary[:150]}" if summary else "")
            + (f": {error[:150]}" if error else ""),
        )
        on = still_on(self.db, self.db.get_agent_steps(run_id))
        said = (summary or error or f"{counted(steps, 'step')}")[:200]
        self._notify(
            "run_finished",
            f"Autopilot run {status}" + machines_on(on),
            f"{named(on)}. {said}" if on else said,
            ref=run_id,
        )
        self._worklog_run(run_id, status, steps=steps, summary=summary,
                          error=error)

    def _worklog_run(self, run_id: str, status: str, *,
                     steps: int | None = None, summary: str = "",
                     error: str = "") -> None:
        """One worklog entry per settled run - including cancelled and
        crashed ones, which are exactly the outcomes the next agent session
        most needs to know about."""
        if self.worklog is None:
            return
        try:
            run = self.db.get_agent_run(run_id) or {}
            if steps is None:
                steps = run.get("steps_taken") or 0
            lines = [f"run {run_id}, {counted(steps, 'step')}"]
            if run.get("goal"):
                lines.append(f"goal: {run['goal'][:300]}")
            if summary:
                lines.append(f"summary: {summary[:500]}")
            if error:
                lines.append(f"error: {error[:300]}")
            on = still_on(self.db, self.db.get_agent_steps(run_id))
            if on:
                lines.append(f"still on when it ended: {named(on)}")
            self.worklog.record(f"autopilot run {status}", lines)
        except Exception:
            logger.exception("worklog entry for run %s failed", run_id)

    def _notify(self, kind: str, title: str, body: str,
                ref: str | None = None) -> None:
        if self.notifier is not None:
            self.notifier.notify(kind, title, body, ref=ref)

    # -- talking to the brain ------------------------------------------------------------

    async def _wait_for_a_download(self, run_id: str) -> None:
        """Before the first step: the model may still be on its way to this computer.
        That ends by itself, and its card says meanwhile how far it is."""
        if self.still_coming is None:
            return
        waited, brain = False, self.db.get_agent_run(run_id)["brain_instance_id"]
        while why := await self.still_coming([brain]):
            waited = True
            self.db.update_agent_run(run_id, error=f"the run waits for its model: {why}")
            await self._sleep(ON_ITS_WAY_SECONDS)
        if waited:
            self.db.update_agent_run(run_id, error=None)

    async def _reply(self, run_id: str, patience: Patience, client_fn, model: str,
                     port: int, messages: list[dict]) -> ShortAnswer:
        """The next reply. A model that gives no answer for a moment is asked again,
        which takes no step of the run; its card says so meanwhile (Phase 277).
        A conversation that is too long for it loses its older results first."""
        while True:
            try:
                reply = await self._chat(run_id, client_fn, model, port, messages)
            except (ModelClientError, asyncio.TimeoutError) as exc:
                error = (route_error_from_upstream(exc) if isinstance(exc, ModelClientError)
                         else RouteError(504, "", "timeout", lost=True))
                if error.code == "context_length_exceeded" and make_room(messages[1:]):
                    continue
                wait = patience.wait_after(error)
                if wait is None:
                    raise
                self.db.update_agent_run(run_id, error=(
                    f"the model gives no answer, and is asked again: "
                    f"{str(exc) or 'no answer in time'}"))
                await self._sleep(wait)
                continue
            if patience.tries:
                self.db.update_agent_run(run_id, error=None)
            if reply.window_full and make_room(messages[1:]):
                continue
            return reply

    def _tokens_used_up(self, run_id: str) -> str:
        run = self.db.get_agent_run(run_id) or {}
        budget, used = run.get("token_budget"), run.get("tokens_used") or 0
        if budget is None or used < budget:
            return ""
        return f"token limit ({budget:,}) reached before done: {used:,} used"

    async def _chat(self, run_id: str, client_fn, model: str, port: int,
                    messages: list[dict]) -> ShortAnswer:
        client = client_fn()
        if client is None:
            raise ModelClientError("no connection to the model",
                                   unreachable=True)
        try:
            reply = await short_answer(client, port, {
                "model": model,
                "messages": messages,
                "temperature": 0.0,   # agent turns want determinism, not flair
            }, tokens=2048, silence=self.settings.autopilot.chat_timeout_seconds)
        except BaseException as exc:
            # An answer that broke off, or that a person did, was begun and is
            # billed. One that the server refused is not.
            if getattr(exc, "status", None) is None and not getattr(exc, "unreachable", False):
                self.db.add_agent_run_tokens(
                    run_id, estimate_tokens({"messages": messages}), estimated=True)
            raise
        self.db.add_agent_run_tokens(run_id, reply.tokens, estimated=reply.estimated)
        return reply

    # -- the action surface ---------------------------------------------------------------

    async def _await_approval(self, approval_id: str) -> str:
        """Poll until the human decides or the timeout auto-denies.

        Cancellation (run cancelled while waiting) expires the approval so
        no stale pending card lingers in the UI."""
        timeout = self.settings.autopilot.approval_timeout_seconds
        deadline = asyncio.get_event_loop().time() + timeout
        try:
            while asyncio.get_event_loop().time() < deadline:
                approval = self.db.get_approval(approval_id)
                if approval and approval["status"] != "pending":
                    return approval["status"]
                await self._sleep(0.5)
        except asyncio.CancelledError:
            self.db.decide_approval(approval_id, "expired")
            raise
        self.db.decide_approval(approval_id, "expired")
        return "expired"

    async def _card(self, action: str, args: dict) -> dict:
        """What the person reads who is asked: the arguments, and for a machine
        also its cloud and its price (Phase 326), or its name and the jobs that
        end with it (Phase 646). What would be refused after the yes raises here,
        before anybody is asked."""
        if action == "terminate_instance":
            machine = str(args["instance_id"])
            stops = [job["template"] for job in self.db.jobs_by_machine().get(machine, [])
                     if job["status"] == "running"]
            return {**args, "name": self.db.machine_name(machine),
                    **({"stops_jobs": stops} if stops else {})}
        template, _, coerced = self._job(args) if action == "run_job" else (None, {}, {})
        if action != "launch_gpu" and not args.get("auto_manage"):
            return args
        provider = self.orchestrator.resolve_provider(
            args.get("provider") or None, args.get("instance_type"))
        if template is not None:
            rate = await own_machine.check(
                self.orchestrator, template, coerced, provider=args.get("provider"),
                gpu_type=args.get("instance_type"), region=args.get("region"),
                filesystem=args.get("filesystem"), created_by=current_principal())
            return {**args, "provider": provider, "hourly_rate_usd": rate,
                    "machine": own_machine.ON_THE_CARD}
        launch = await self.orchestrator.check_launch(
            instance_type=str(args["instance_type"]), region=str(args["region"]),
            filesystem=str(args.get("filesystem") or ""),
            provider=args.get("provider") or None,
            created_by=current_principal(), allow_fallback_types=False)
        return {**args, "provider": provider, "hourly_rate_usd": launch.price_cents / 100}

    async def _ask(self, run_id: str, seq: int, action: str, card: dict) -> str | None:
        """Ask a person and wait. None: yes; otherwise why not, for the model."""
        approval_id = self.db.create_approval(run_id, seq, action, card)
        self.db.record_audit(
            "autopilot", "approval_requested",
            f"run {run_id} step {seq}: {action} "
            f"{json.dumps(card)[:150]} (id {approval_id})")
        rate = card.get("hourly_rate_usd")
        price = f"${rate:.2f} per hour. " if rate is not None else ""
        self._notify(
            "approval_requested",
            f"Autopilot wants to {_ASKS_TO[action]}",
            f"{price}{_in_short(card)}\nThe run is paused until you "
            f"decide, and auto-denies after "
            f"{self.settings.autopilot.approval_timeout_seconds / 60:.0f} "
            f"minutes.",
            ref=approval_id,
        )
        decision = await self._await_approval(approval_id)
        if decision == "denied":
            return (f"{action} was DENIED by the user. Do not "
                    f"retry it unchanged; adapt or finish.")
        if decision == "expired":
            return (f"{action} approval timed out with no "
                    f"human decision - treat as denied.")
        return None

    async def _execute(self, run_id: str, seq: int, action: str, args: dict,
                       gated: frozenset[str]) -> dict:
        """Run one action; ALL failures come back as {"error": ...} data so
        the model can read them. Nothing raises across this boundary except
        cancellation."""
        refused = refuse_args(action, args, ACTION_ARGS)
        if refused:             # before a person is asked to approve it
            return {"error": refused}
        misplaced = own_machine.misplaced(args) if action == "run_job" else None
        if misplaced:
            return {"error": f"{misplaced}. Nothing was queued."}
        own_jobs = self._own_jobs.setdefault(run_id, set())
        task_id = str(args.get("task_id"))
        if (action == "cancel_job" and task_id not in own_jobs
                and (self.queue.get(task_id) or {}).get("auto_manage")):
            # Its machine would end with it, also in a run where ending a
            # machine needs a person's yes. That of a job which this run
            # started was rented until the job ends (Phase 325).
            return {"error": f"job {task_id} has a machine of its own, which would "
                             f"end with it, and this run did not start it. Only the "
                             f"user cancels it, on the page."}
        starts_a_gpu = action == "run_job" and args.get("auto_manage")
        try:
            if action in gated or (starts_a_gpu and "launch_gpu" in gated):
                card = await self._card(action, args)
                refused = await self._ask(run_id, seq, action, card)
                if refused:
                    return {"error": refused}
                if "provider" in card:      # the cloud that the card named
                    args = {**args, "provider": card["provider"]}
            if action == "launch_gpu":
                # What others read before they end the machine (Phase 327).
                goal = (self.db.get_agent_run(run_id) or {}).get("goal") or ""
                args = {**args, "purpose": " ".join(f"Autopilot: {goal}".split())[:150]}
            result = await getattr(self, f"_act_{action}")(args)
            if action == "run_job" and "task" in result:
                own_jobs.add(result["task"]["id"])
            return result
        except asyncio.CancelledError:
            raise
        except LaunchRejected as exc:
            return {"error": exc.detail}
        except TerminationBlocked as exc:
            return {"blocked": True, "error": str(exc),
                    "unpersisted_files": exc.files}
        except TerminationRefused as exc:
            return {"error": exc.for_a_model}
        except LambdaAPIError as exc:
            return {"error": exc.said}
        except ProviderError as exc:
            return {"error": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return {"error": f"bad arguments for {action}: {exc}"}
        except Exception as exc:
            logger.exception("autopilot action %s failed", action)
            return {"error": f"{action} failed internally: {exc}"}

    async def _act_list_instance_types(self, args: dict) -> dict:
        # Through the provider registry (Phase 114), not the Lambda client:
        # the observation names the cloud it read, and launch_gpu is told
        # to pass that name back, so a choice made from one cloud's catalog
        # is never spent on another (the Phase 102 concern, kept).
        named = args.get("provider") or None
        provider = self.orchestrator.resolve_provider(named)
        specs = await self.orchestrator.machine_types(provider, named=bool(named))

        def where(t) -> dict:
            # Capacity is only stated for a cloud whose catalog reports it
            # (Lambda). GCP's catalog lists the zones a type is SOLD in;
            # handing those to the brain as "regions_with_capacity" told it
            # a zone had stock that nobody had checked. Those go out under
            # their own name, with capacity "unknown" beside them.
            with_capacity = t.regions_with_capacity
            if with_capacity is None:
                return {"regions_offered": list(t.regions_available),
                        "capacity": "unknown"}
            return {"regions_with_capacity": with_capacity}

        return {"provider": provider, "instance_types": {
            t.name: {"usd_per_hour": t.price_cents_per_hour / 100,
                     **where(t)}
            for t in sorted(specs, key=lambda t: t.name)
        }, **price_note(specs), **await self.orchestrator.storage_for_launch(provider)}

    async def _act_list_instances(self, args: dict) -> dict:
        fleet = await self.orchestrator.fleet()
        return {**fleet, "instances": [
            {k: i[k] for k in ("id", "name", "status", "region",
                               "instance_type", "hourly_rate_usd",
                               "connection_state", "as_of", "jobs") if k in i}
            for i in fleet["instances"]
        ]}

    async def _act_list_files(self, args: dict) -> dict:
        if self.orchestrator.stored_files is None:
            return {"error": "looking at files is not available in this run"}
        try:
            return await self.orchestrator.stored_files.list(
                str(args["filesystem"]), str(args.get("folder") or ""))
        except (CannotLook, StorageError) as exc:
            return {"error": str(exc)}

    async def _act_launch_gpu(self, args: dict) -> dict:
        launch = await self.orchestrator.request_launch(
            instance_type=str(args["instance_type"]),
            region=str(args["region"]),
            filesystem=str(args.get("filesystem") or ""),
            # The brain's named provider (the one list_instance_types
            # reported), else the account default - resolved here, at the
            # guarded path, like every launch (Phase 114). Lambda used to be
            # hardcoded, so Autopilot could never launch on GCP.
            provider=self.orchestrator.resolve_provider(
                args.get("provider") or None, str(args["instance_type"])),
            created_by=current_principal(),   # the run starter (see _run_loop)
            purpose=args["purpose"],
            # The type that was asked for, and whose price the card named.
            allow_fallback_types=False,
        )
        launch = await self.orchestrator.first_answer(launch["id"]) or launch
        return {"launch": {k: launch[k] for k in ("id", "status", "error")
                           if k != "error" or launch["status"] == "failed"}}

    async def _act_get_launch_status(self, args: dict) -> dict:
        launch = self.db.get_launch(str(args["launch_id"]))
        if launch is None:
            return {"error": f"launch {args['launch_id']} not found"}
        return {k: launch[k] for k in ("id", "status", "lambda_instance_id",
                                       "launched_type", "attempts", "error")}

    async def _act_cancel_launch(self, args: dict) -> dict:
        return await self.orchestrator.cancel_launch(
            str(args["launch_id"]), caller=current_principal())

    async def _act_list_templates(self, args: dict) -> dict:
        return {"templates": [
            {
                "name": t.name,
                "description": t.description,
                **models_to_start_with(t.original),
                "parameters": [
                    {"name": p.name, "type": p.type,
                     "required": p.required, "default": p.default, **p.limits()}
                    for p in t.parameters
                ],
            }
            for t in self.templates.values()
        ]}

    def _job(self, args: dict) -> tuple[JobTemplate, dict, dict]:
        """The template that run_job names, its parameters, and those with the defaults."""
        name = str(args["template"])
        template = self.templates.get(name)
        if template is None:
            raise LaunchRejected(404, f"unknown template '{name}'. Available: "
                                      f"{', '.join(sorted(self.templates))}")
        given = args.get("parameters") or {}
        try:
            if not args.get("auto_manage"):
                given = serving.with_port_to_ask(
                    template, given, self.templates, self.db,
                    str(args.get("instance_id") or "") or None)
            return template, given, coerce_parameters(template, given)
        except ParameterError as exc:
            raise LaunchRejected(422, str(exc)) from exc

    async def _act_run_job(self, args: dict) -> dict:
        template, parameters, coerced = self._job(args)
        name = template.name
        instance_id = str(args.get("instance_id") or "") or None
        if instance_id:         # as POST /tasks does
            self.orchestrator.guard_job_target(instance_id, template, coerced)
            collisions = serving.port_collisions(
                template, coerced, self.templates, self.db, instance_id)
            if collisions:
                return {"error": "; ".join(collisions)}
        # Remote code needs policy.yaml's say-so (Phase 115); refused here,
        # audited, rather than after the image pull.
        try:
            self.orchestrator.guard_remote_code(
                template_name=name, parameters=coerced,
                created_by=current_principal(), stage="autopilot")
            # Phase 118: a network: mesh template queued on its own runs on
            # one machine; across nodes only as a cluster group.
            self.orchestrator.guard_mesh_task(
                template=template, parameters=coerced,
                target_instance_id=instance_id, group=None, stage="autopilot",
                created_by=current_principal())
            if args.get("auto_manage"):
                task_id = await own_machine.queue_for_an_agent(
                    self.orchestrator, self.queue, template, parameters, coerced, args,
                    created_by=current_principal())
                return {"task": {"id": task_id, "status": "queued"}}
        except LaunchRejected as exc:
            return {"error": exc.detail}
        # Every submitted job gets a run capsule (Phase 113b), whoever
        # submits it: the frozen spec is what dispatch runs, so editing or
        # deleting the template while this job waits cannot change it.
        snapshot = manual_job_snapshot(
            template=template, parameters=coerced,
            launch=(self.db.find_launch_by_instance(instance_id)
                    if instance_id else None),
            target_instance_id=instance_id, created_by=current_principal())
        task_id = self.queue.enqueue(template=name, parameters=parameters,
                                     target_instance_id=instance_id,
                                     created_by=current_principal(),
                                     capsule_snapshot=snapshot)
        return {"task": {"id": task_id, "status": "queued"},
                **parser_advice(template, coerced)}

    async def _act_save_template(self, args: dict) -> dict:
        """Author a custom template mid-run. Same validated path as the Jobs
        page and MCP - the mount jail and parameter rules bind identically,
        and the template persists for the user after the run ends."""
        if self._template_saver is None:
            return {"error": "template saving is not available in this run"}
        yaml_text = str(args.get("yaml") or "")
        if not yaml_text.strip():
            return {"error": 'save_template needs {"yaml": "<template>"}'}
        try:
            template = self._template_saver(yaml_text)
        except Exception as exc:   # loader errors come back as data
            return {"error": f"template rejected: {exc}"}
        return {
            "saved": template.name,
            "parameters": [p.name for p in template.parameters],
            "hint": "run it with run_job now if the goal needs it",
        }

    async def _act_get_job_status(self, args: dict) -> dict:
        task = self.queue.get(str(args["task_id"]))
        if task is None:
            return {"error": f"task {args['task_id']} not found"}
        return {**{k: task[k] for k in ("id", "status", "exit_code", "error",
                                        "output_paths", "instance_id", "lifecycle")},
                "waiting_reason": self._waiting_reason(task)}

    async def _act_get_job_logs(self, args: dict) -> dict:
        task_id = str(args["task_id"])
        if self.queue.get(task_id) is None:
            return {"error": f"task {task_id} not found"}
        tail = max(1, min(int(args.get("tail", 30)), 200))
        lines = self.queue.get_logs(task_id, tail=tail)
        return {"lines": [l["line"] for l in lines]}

    async def _act_cancel_job(self, args: dict) -> dict:
        task_id = str(args["task_id"])
        if self._cancel_task is None:
            return {"error": "cancelling a job is not available in this run"}
        return await self._cancel_task(task_id, caller=current_principal())

    async def _act_sync_outputs(self, args: dict) -> dict:
        return await self.orchestrator.sync_ephemeral(str(args["instance_id"]))

    async def _act_terminate_instance(self, args: dict) -> dict:
        # Only a real true: a model that writes "false" in quotes means no, and
        # both of these delete files.
        # As the person who started the run: somebody else's machine is refused.
        return await self.orchestrator.terminate(
            str(args["instance_id"]), force=args.get("force") is True,
            caller=current_principal(),
            lose_home_files=args.get("lose_home_files") is True,
            save_here=args.get("save_here") is True,
        )

    async def _act_wait(self, args: dict) -> dict:
        seconds = min(float(args.get("seconds", 5)),
                      self.settings.autopilot.wait_cap_seconds)
        seconds = max(seconds, 0.0)
        await self._sleep(seconds)
        return {"waited_seconds": seconds}
