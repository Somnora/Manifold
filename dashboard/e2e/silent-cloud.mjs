// Does the Fleet page stay honest while a cloud does not answer?
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/silent-cloud.mjs
//
// A real box is started in mock mode, and the check then changes only what
// GET /instances says about its cloud. In a real outage that answer took up to
// three minutes and left the cloud out without a word, so the page said "No
// instances running. Nothing is billing." while a GPU was.
import { chromium } from "playwright";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// One running box, exactly as this backend describes it.
const started = await fetch(`${BASE}/instances`, {
  method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({
    instance_type: "gpu_1x_a10",
    region: "us-east-1",
    filesystem: "manifold-data",
  }),
});
if (!started.ok) throw new Error(`launch: ${started.status} ${await started.text()}`);
let box;
for (let i = 0; i < 120 && !box; i++) {
  const fleet = await (await fetch(`${BASE}/instances`)).json();
  box = fleet.instances.find((x) => x.connection_state === "connected");
  if (!box) await sleep(500);
}
if (!box) throw new Error("the mock box never came up");
const rate = `$${box.hourly_rate_usd.toFixed(2)}/hr`;

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));

let answer = null; // null: the backend takes its time
await page.route(`${BASE}/instances`, async (route) => {
  if (route.request().method() !== "GET") return route.continue();
  while (!answer) await sleep(50);
  return route.fulfill({ json: { mock: true, ...answer } }).catch(() => {});
});

const body = page.locator("body");
const chip = page.getByTestId("burn-chip");
const notes = page.getByTestId("silent-cloud");
const NOTHING = "Nothing is billing";
const open = async () => {
  await page.goto(BASE, { waitUntil: "domcontentloaded" });
  await page.getByRole("heading", { name: "Running machines" }).waitFor({ timeout: 30000 });
};
const shot = async (name) => {
  if (!process.env.SHOTS) return;
  await sleep(1000); // the card fades in
  await page.screenshot({ path: `${process.env.SHOTS}/${name}.png`, fullPage: true });
};

// 1. Before the first answer the page knows nothing, and says so.
await open();
await page.getByText(new RegExp(`Asking the clouds|${NOTHING}`)).first()
  .waitFor({ timeout: 30000 });
ok(!(await body.innerText()).includes(NOTHING),
   `"${NOTHING}" is not said before there is an answer`);
ok((await chip.count()) === 0, "no cost in the header before there is an answer");

// 2. The box's cloud is silent. The box stays, with the time it was last seen.
const seen = "2026-12-21T14:41:07+00:00";
answer = {
  instances: [{ ...box, as_of: seen }],
  turned_off: [],
  clouds_not_answering: [{
    provider: box.provider,
    problem: "no answer after 8 seconds",
    last_answer_at: seen,
    on_record: [{ id: "another", instance_type: "gpu_1x_h100_sxm5",
                  region: "us-west-1", hourly_rate_usd: 4.29, launch_id: "l" }],
  }],
};
await notes.first().waitFor({ timeout: 30000 });
await chip.waitFor({ timeout: 30000 });
// The names of the regions come with an answer of their own.
await notes.first().getByText("California, USA").waitFor({ timeout: 10000 }).catch(() => {});
const note = await notes.first().innerText();
ok(note.includes("Lambda AI did not say what is running there"), "the silent cloud is named");
ok(note.includes("no answer after 8 seconds"), "and what went wrong");
ok(note.includes("1x H100 (80 GB SXM5) in California, USA (us-west-1) at $4.29/hr"),
   "a launch that no list has shown yet is named with its price");
ok(/as of /.test(await body.innerText()), "the box's card says how old it is");
const total = `$${(box.hourly_rate_usd + 4.29).toFixed(2)}/hr`;
ok((await chip.innerText()).trim() === `${total} + ?`,
   `the header counts both and says that it may not be all (${await chip.innerText()})`);
ok((await chip.getAttribute("title")).startsWith("Lambda AI did not say what is running there."),
   "and why, on hover");
ok((await body.innerText()).includes(`Known cost now: ${total}`), "so does the page");
ok(!(await body.innerText()).includes(NOTHING), `"${NOTHING}" is not said`);
await shot("silent-with-box");

// 3. Another cloud is silent, and nothing is known to run there.
answer = {
  instances: [],
  turned_off: [],
  clouds_not_answering: [{
    provider: "gcp",
    problem: "Your Google login has expired. Run `gcloud auth application-default login`.",
    last_answer_at: null,
    on_record: [],
  }],
};
// Somebody has to sign in, and can do that from here (Phase 476).
const login = { state: "idle", problem: null, needed: true, why_not: null };
let pages = 0;
await page.route((url) => url.pathname === "/google-login", (route) => {
  if (route.request().method() === "POST") { pages += 1; login.state = "waiting"; }
  return route.fulfill({ json: login });
});
await open();
await page.getByText("Google Cloud did not say what is running there").waitFor({ timeout: 30000 });
await chip.waitFor({ timeout: 30000 });
const text = await body.innerText();
ok(text.includes("gcloud auth application-default login"), "the way to fix it is shown");
ok(text.includes("Nothing else is known to be running."), "the empty list says what is known");
ok(!text.includes(NOTHING), `"${NOTHING}" is not said`);
ok((await chip.innerText()).trim() === "$0.00/hr + ?", "the header does not claim $0");
await shot("silent-nothing-known");
// It is the default cloud, and another one is set up (Phase 574).
const elsewhere = page.getByRole("link", { name: "Choose another default cloud" });
ok((await elsewhere.count()) === 0, "a silent cloud that is not the default one is only named");
const prefs = await (await fetch(`${BASE}/preferences`)).json();
prefs.preferences.providers.default_provider = "gcp";
await page.route(`${BASE}/preferences`, (route) => route.fulfill({ json: prefs }));
await open();
await elsewhere.waitFor({ timeout: 30000 });
await elsewhere.click();
const choice = page.locator("#default-cloud");
await choice.getByText("Until Google Cloud answers").waitFor({ timeout: 30000 });
const offered = await choice.innerText();
ok(/Google Cloud\s+does not answer now/.test(offered) && !/Lambda AI\s+does not/.test(offered),
   "where another one is chosen, the one that does not answer is marked");
await shot("silent-default");
await page.unroute(`${BASE}/preferences`);
await open();
await notes.first().waitFor({ timeout: 30000 });
const seenOn = (what) => notes.first().getByText(what).waitFor({ timeout: 30000 })
  .then(() => true, () => false);
await notes.first().getByRole("button", { name: "Sign in to Google" }).click();
ok(await seenOn("Finish signing in on Google") && pages === 1,
   "one click opens Google's page, and says where to go on");
Object.assign(login, { state: "failed", problem: "Nobody signed in within 10 minutes." });
ok(await seenOn("Nobody signed in within 10 minutes."), "a page that nobody used is said");
await notes.first().getByRole("button", { name: "Sign in to Google" }).click();
await seenOn("Finish signing in on Google");
Object.assign(login, { state: "done", problem: null, needed: false });
ok(await seenOn("You are signed in to Google."), "and so is a login that worked");

// 4. Everybody answered: now it may be said.
answer = { instances: [], clouds_not_answering: [], turned_off: [] };
await open();
await page.getByText(`No machines running. ${NOTHING}.`).waitFor({ timeout: 30000 });
await chip.waitFor({ timeout: 30000 });
ok((await chip.innerText()).trim() === "$0.00/hr", "and the header says $0.00/hr");
ok((await notes.count()) === 0, "no cloud is named");

answer = { instances: [box], clouds_not_answering: [], turned_off: [] };
await open();
await page.getByText(`Cost now: ${rate}`).waitFor({ timeout: 30000 });
ok(!/as of /.test(await body.innerText()), "a box that was just listed carries no date");
ok(!(await body.innerText()).includes("Disk nearly full"), "no disk is named");
await shot("all-answered");

// 5. A disk of the box is nearly full (Phase 173).
answer = {
  instances: [{ ...box, low_disks: [{ path: "/workspace/ephemeral",
    free_bytes: 8.1 * 2 ** 30, total_bytes: 194 * 2 ** 30 }] }],
  clouds_not_answering: [],
  turned_off: [],
};
await open();
await page.getByText("Disk nearly full: 8.1 GB of 194 GB free (/workspace/ephemeral)")
  .waitFor({ timeout: 30000 });
ok(true, "a disk that is nearly full is on the card");
await shot("disk-nearly-full");

// 6. A machine was turned off and not deleted (Phase 262). Its disk still
// costs money, so the page may not say that nothing does.
const off = { id: "trainbox", provider: "gcp", name: "trainbox",
  instance_type: "g2-standard-4", region: "us-central1-a", disk_gb: 200,
  disk_usd_per_month: 20, created_by: "local", purpose: "a fine-tune" };
answer = { instances: [], clouds_not_answering: [], turned_off: [off] };
await open();
const card = page.locator("[data-testid=turned-off]");
await card.waitFor({ timeout: 30000 });
const says = await card.innerText();
ok(says.includes("trainbox is turned off, not deleted."), "the machine is named");
ok(says.includes("its 200 GB disk still does, about $20.00 a month"), "with the cost of its disk");
ok(says.includes("start it in the Google Cloud console"), "and how to get its files");
ok(!(await body.innerText()).includes(NOTHING), `"${NOTHING}" is not said`);
ok((await chip.innerText()).trim() === "$0.00/hr", "no GPU is counted");
await shot("turned-off");

// Deleting it asks first, because nothing can be saved, and says so.
let deleted = null;
await page.route((url) => url.pathname === "/instances/trainbox", (route) => {
  deleted = new URL(route.request().url()).searchParams.get("force");
  answer = { instances: [], clouds_not_answering: [], turned_off: [] };
  return route.fulfill({ json: { terminated: true } });
});
const button = card.getByRole("button", { name: "Delete it with its files" });
await button.click();
await page.getByText("Everything on its own disk is lost.").waitFor({ timeout: 10000 });
await shot("turned-off-question");
await page.getByRole("button", { name: "Keep it" }).click();
await sleep(300);
ok(deleted === null, "Keep it deletes nothing");
await button.click();
await page.getByRole("button", { name: "Delete it", exact: true }).click();
await card.waitFor({ state: "detached", timeout: 30000 });
ok(deleted === "true", "Delete it deletes it, and its card goes");

// 7. A running machine cannot be reached (Phase 263). The page said "Save
// files & terminate" there, and nothing was saved.
answer = {
  instances: [{ ...box, connection_state: "reconnecting", connection_error: "no answer",
    activity: { state: "unreachable", busy: null, reason: "", age_seconds: 1 } }],
  clouds_not_answering: [],
  turned_off: [],
};
await open();
await page.getByText("Connection: no answer. It costs money meanwhile, and the idle " +
  "timeout does not end it.").waitFor({ timeout: 30000 });
ok(true, "the card says that it costs money and that nothing ends it");
await page.getByRole("button", { name: "Terminate", exact: true }).click();
await page.getByText("No connection, so no files can be saved first.").waitFor({ timeout: 10000 });
ok((await page.getByRole("button", { name: "Terminate without saving" }).count()) === 1 &&
   (await page.getByRole("button", { name: "Save files & terminate" }).count()) === 0,
   "and does not promise to save its files");
await shot("cannot-be-reached");
await page.getByRole("button", { name: "Cancel", exact: true }).click();

// 8. Restart (Phase 264), which somebody else's agent started.
const restarts = [];
await page.route(`${BASE}/instances/${box.id}/restart*`, (route) => {
  const owner = new URL(route.request().url()).searchParams.get("confirm_owner");
  restarts.push(owner);
  if (owner !== "night-agent")
    return route.fulfill({ status: 409, json: { detail: "no", refused: true, owner: "night-agent" } });
  answer.instances[0].restart_asked_at = new Date().toISOString();
  return route.fulfill({ status: 202, json: { restarting: true } });
});
await page.getByRole("button", { name: "Restart", exact: true }).click();
const sure = page.getByRole("dialog").filter({ hasText: "Whatever still runs on it stops" });
await sure.waitFor();
ok(restarts.length === 0, "nothing is restarted before the question is answered");
await shot("restart");
await sure.getByRole("button", { name: "Restart", exact: true }).click();
await page.getByRole("dialog").filter({ hasText: "Restart what night-agent started?" })
  .getByRole("button", { name: "Restart it anyway" }).click();
await page.getByText("Its cloud was asked to restart it at").waitFor({ timeout: 10000 });
ok(restarts.join() === ",night-agent", "a yes restarts it, and the card says so");
await shot("restarted");

// 8a. One that has never answered is ended by the idle timeout (Phase 270).
const never = "it has never answered over SSH, so nothing was put on it; " +
  "the idle timeout ends it in 25 min unless it answers";
answer = { ...answer, instances: [{ ...box, connection_state: "reconnecting",
  connection_error: "no answer",
  idle: { idle_seconds: 300, timeout_seconds: 1800, keep_alive: false },
  activity: { state: "never_answered", busy: null, reason: never, age_seconds: 1 } }] };
await open();
await page.getByText(`Connection: no answer. It costs money meanwhile: ${never}.`)
  .waitFor({ timeout: 10000 });
ok(!(await body.innerText()).includes("does not end it"),
   "a machine that never answered says when it is ended");
ok((await body.innerText()).includes("Idle timeout: 30m") &&
   await page.getByRole("button", { name: "Keep alive", exact: true }).isVisible(),
   "and can be kept, as the notification says");
await shot("never-answered");
// And one that Manifold never connected to, because its cloud never called it
// active (Phase 271). Without a reason the line said nothing at all.
for (const [status, error, says] of [
  ["unhealthy", "its cloud calls it unhealthy", "its cloud calls it unhealthy"],
  ["active", "", "none"]]) {
  answer.instances = [{ ...answer.instances[0], status, ip: null,
    connection_state: "disconnected", connection_error: error }];
  await open();
  await page.getByText(`Connection: ${says}. It costs money meanwhile: ${never}.`)
    .waitFor({ timeout: 10000 });
  ok(await page.getByRole("button", { name: "Restart", exact: true }).isVisible(),
     `a machine without a connection (${status}) says what happens to it, and can be restarted`);
}
await shot("no-connection");

// 8b. A machine that runs and whose setup did not finish (Phase 267).
const problem = "Manifold's setup of this machine did not complete. It stopped at: docker (E: Could not get lock).";
answer = { ...answer, instances: [{ ...box, setup_problem: problem }] };
await open();
await page.getByText(problem, { exact: true }).waitFor({ timeout: 10000 });
ok(true, "a machine whose setup did not finish says so on its card, and where it stopped");
await shot("setup-stopped");

// 8c. A capacity watch says what came of its launch (Phase 274).
const watch = { id: "w-1", created_at: "2026-12-27T01:00:00+00:00", instance_type: "gpu_1x_a10",
  region: "us-east-1", filesystem: "manifold-data", provider: "lambda", auto_launch: 1,
  last_checked: "2026-12-27T02:00:00+00:00", triggered_at: "2026-12-27T02:00:00+00:00" };
let removed = "";
await page.route(`${BASE}/watches**`, (route) => {
  if (route.request().method() === "DELETE") {
    removed = route.request().url().split("/").pop();
    return route.fulfill({ json: { watch } });
  }
  return route.fulfill({ json: { auto_launch_enabled: true, watches: [
    { ...watch, status: "watching", detail: "somebody else was faster" },
    { ...watch, id: "w-2", status: "available", detail: "One instance runs already." },
    { ...watch, id: "w-3", status: "available", detail: null, auto_launch: 0, region: null,
      free_in: ["us-east-1", "us-west-1"] }] } });
});
await open();
await page.getByText("Still watching: somebody else was faster", { exact: true }).waitFor({ timeout: 10000 });
ok(true, "a watch whose launch got no machine says that it goes on");
await page.getByText("Not launched: One instance runs already.", { exact: true }).waitFor();
ok(true, "one whose launch was refused says why");
// The names of the regions come with an answer of their own.
await page.getByText(/free on .* in Virginia, USA/).waitFor();
const anywhere = await page.locator("li", { hasText: "in any region" }).innerText();
ok(/free on .* in Virginia, USA \(us-east-1\), California, USA \(us-west-1\)/.test(anywhere.replace(/\s+/g, " ")),
   `one for any region says where it was free (${anywhere.replace(/\s+/g, " ")})`);
await shot("watches");
await page.getByRole("button", { name: "Remove", exact: true }).first().click();
for (let i = 0; i < 100 && !removed; i++) await sleep(100);
ok(removed === "w-2", "and can be removed from the list");
await page.unroute(`${BASE}/watches**`);

// 8d. What runs comes first, and its card says whose it is, what for and what it
// does (Phase 459).
const reason = "42 % of the GPU in use";
answer = { instances: [{ ...box, purpose: "crop set", created_by: "alice",
  activity: { state: "gpu_busy", busy: true, reason, age_seconds: 3 } }],
  clouds_not_answering: [], turned_off: [] };
await open();
await page.getByText("for: crop set · launched by alice").waitFor({ timeout: 10000 });
ok(await page.getByTitle(reason).innerText() === "working", "the card says whose it is and what it does");
const top = async (name) => (await page.getByRole("heading", { name, exact: true }).boundingBox()).y;
ok(await top("Running machines") < await top("Launch a machine"), "what runs is above the launch form");
const lists = page.locator("form", { hasText: "Which GPU do I need?" });
await lists.locator("option", { hasText: "manifold-data" }).first().waitFor({ state: "attached" });
ok(!await lists.getByText("Time limit from the launch").isVisible(), "what most launches leave alone is folded away");
await lists.getByText("More options").click();
await lists.locator("label", { hasText: /^Time limit from the launch/ }).locator("select").selectOption("7200");
await lists.getByText("More options").click();
ok(await lists.getByText("1 set").isVisible(), "and what is set in there is counted while it is folded");

// When it ends (Phase 488). An hour and a half was called "2h", and a machine
// that is kept alive "bills until it is idle".
const limits = { max_lifetime_seconds: null, ceiling_seconds_remaining: null, ceiling_deferred_by: null,
  max_active_seconds: null, active_seconds_remaining: null };
const idle = { idle_seconds: 720, timeout_seconds: 1800, keep_alive: false };
for (const [now, says, never] of [
  [{ idle }, ["Idle for 12m, ends after 30m (18m left)", "No time limit: it costs money until it is idle or you end it."], "Time limit:"],
  [{ idle: { ...idle, idle_seconds: 0 }, max_lifetime_seconds: 5400, ceiling_seconds_remaining: 3570 },
   ["Ends when it is idle for 30m", "Time limit: 1h 30m from its launch (1h left)."], "No time limit"],
  [{ idle: { ...idle, keep_alive: true } }, ["Kept alive: it does not end when it is idle, only when you end it.",
   "No time limit: it costs money until you end it."], "idle or"],
  [{ idle, max_active_seconds: 14400 }, ["Time limit: 4h from when it is ready."], "No time limit"]]) {
  answer = { instances: [{ ...box, ...limits, ...now }], clouds_not_answering: [], turned_off: [] };
  await open();
  await page.getByText(says[0]).waitFor({ timeout: 10000 });
  const card = (await body.innerText()).replace(/\s+/g, " ");
  ok(says.every((text) => card.includes(text)) && !card.includes(never), `the card says when it ends: ${says.at(-1)}`);
}

// Nobody has looked yet, or nobody could tell: only the second is worth a word.
const cannot = "the instance did not answer";
for (const age of [null, 3]) {
  answer = { instances: [{ ...box, purpose: `aged ${age}`, activity: { state: "unknown", busy: null, reason: cannot, age_seconds: age } }],
    clouds_not_answering: [], turned_off: [] };
  await open();
  await page.getByText(`for: aged ${age}`).waitFor({ timeout: 10000 });
  ok(await page.getByText(`cannot tell what it is doing (${cannot})`).count() === (age === null ? 0 : 1),
     age === null ? "a machine that nobody has looked at yet is not called anything" : "and one that nobody could judge is, with the reason");
}

// 8e. A launch that found no GPU offers to wait for one. Six did, and nobody knew
// that Manifold can.
let asked = null;
await page.route(`${BASE}/watches`, (route) => {
  if (route.request().method() !== "POST") return route.fulfill({ json: { auto_launch_enabled: true, watches: [] } });
  asked = route.request().postDataJSON();
  return route.fulfill({ status: 201, json: { watch } });
});
const gone = { id: "l-1", created_at: new Date().toISOString(), requested_type: "gpu_1x_a100_pcie", region: "us-west-2",
  provider: "lambda", status: "failed", attempts: 3, error: "No capacity after 3 attempts", lambda_instance_id: null };
let launches = [{ ...gone, found_no_gpu: true }, { ...gone, id: "l-2", error: "Your key was refused." }];
await page.route(`${BASE}/launches`, (route) => route.request().method() === "GET"
  ? route.fulfill({ json: { launches } }) : route.continue());
await open();
await page.getByText("Your key was refused.").waitFor({ timeout: 10000 });
ok(await page.getByText("GPU to watch for").isHidden(), "nobody has asked for a watch yet");
await page.getByRole("button", { name: "Tell me when one is free" }).click();
await page.getByRole("button", { name: "Watch", exact: true }).click();
for (let i = 0; i < 40 && !asked; i++) await sleep(100);
ok(asked?.instance_type === "gpu_1x_a100_pcie" && asked?.region === "us-west-2" && asked?.provider === "lambda",
   `a launch that found no GPU can be waited for (${JSON.stringify(asked)})`);
await shot("no-gpu");
launches = [{ ...gone, provider: "gcp", status: "booting", error: null, phase: "waiting_for_active",
  boot_elapsed_seconds: 60, boot_timeout_seconds: 2400 }];
await open();
ok(await page.getByText("Booting on Google Cloud").waitFor({ timeout: 10000 }).then(() => true, () => false),
   "a machine that starts names its own cloud");
// Its machine is there and answers, and its setup still runs. It stood on the
// page twice, "active" above and "booting" below (Phase 531).
const setup = "It answers. Its setup runs (the GPU driver and Docker): 3 min of at most 20 min";
answer = { instances: [box], clouds_not_answering: [], turned_off: [] };
launches = [{ ...gone, status: "booting", error: null, phase: "waiting_for_active",
  phase_detail: setup, lambda_instance_id: box.id }];
await open();
await page.getByText(setup).waitFor({ timeout: 10000 });
ok(await page.getByText(setup).count() === 1 && await page.getByText("setting up", { exact: true }).count() === 1
   && await page.getByText(/^(Pending|Failed) launches$/).count() === 0,
   "a machine that is set up is one card, which says how far it is");
await shot("setting-up");
await page.unroute(`${BASE}/launches`);
await page.unroute(`${BASE}/watches`);
answer = { instances: [box], clouds_not_answering: [], turned_off: [] };

// 9. A job on such a machine (Phase 265). It only said "running".
const { task } = await (await fetch(`${BASE}/tasks`, { method: "POST",
  headers: { "content-type": "application/json" },
  body: JSON.stringify({ template: "gpu-smoke", parameters: {} }) })).json();
const unseen = "box has not answered for 14 min (no answer). Whether the job still runs is not known until it answers";
await page.route(`${BASE}/tasks`, (route) =>
  route.request().resourceType() === "document" ? route.continue() : route.fulfill({ json: { tasks: [
    { ...task, deps: [], runtime_seconds: null, actual_cost_cents: null,
      status: "running", instance_id: box.id, waiting_reason: unseen }] } }));
await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
await page.getByText(unseen, { exact: true }).first().waitFor({ timeout: 10000 });
ok(true, "a job whose machine does not answer says that nobody can see it");
await shot("job-out-of-reach");

// 9b. A job that brings its own GPU, and what it waits for (Phases 275 and 276).
const waiting = [
  ["its cloud cannot be asked for a GPU right now: Lambda could not be reached.", "Waiting for the cloud"],
  ["waiting for a free machine slot (one runs already)", "Waiting for a slot"],
  ["no 1x GH200 (96 GB) is free in Virginia, USA (us-east-1); it launches as soon as one is", "Waiting for capacity"]];
await page.unroute(`${BASE}/tasks`);
await page.route(`${BASE}/tasks`, (route) =>
  route.request().resourceType() === "document" ? route.continue() : route.fulfill({ json: { tasks:
    waiting.map(([detail], i) => ({ ...task, id: `job-w${i}`, deps: [], status: "queued", auto_manage: true,
      gpu_type: "gpu_1x_a10", region: "us-east-1", lifecycle: "waiting", lifecycle_detail: detail,
      lifecycle_events: {}, waiting_reason: detail })) } }));
await page.reload({ waitUntil: "domcontentloaded" });
for (const [detail, label] of waiting) {
  await page.getByText(detail, { exact: true }).first().waitFor({ timeout: 10000 });
  ok(await page.getByText(label, { exact: true }).count() === 1, `a job that waits says: ${label}`);
}
await shot("job-waits");

// 9c. Why a job waits names the other job as its card does (Phase 548).
await page.unroute(`${BASE}/tasks`);
await page.route(`${BASE}/tasks`, (route) =>
  route.request().resourceType() === "document" ? route.continue() : route.fulfill({ json: { tasks: [
    { ...task, id: "job-w9", deps: [], status: "queued",
      waiting_reason: "a10-1 runs job 4f1c (vllm-serve), which needs GPU memory, and job 77 (my-own) too" }] } }));
await page.reload({ waitUntil: "domcontentloaded" });
await page.getByText("a10-1 runs “Run a model on a GPU (vLLM)” (4f1c), which needs GPU memory, and “my-own” (77) too")
  .waitFor({ timeout: 10000 });
ok(true, "why a job waits names the other job by its title");

await browser.close();
console.log(fail.length ? `\n${fail.length} FAILED` : "\nall passed");
process.exit(fail.length ? 1 : 0);
