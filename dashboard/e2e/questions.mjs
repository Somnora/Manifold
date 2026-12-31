// Is there a question before something is destroyed, also in the desktop app?
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/questions.mjs
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own.
//
// The app's window on a Mac has no confirm() and no alert(): the first says
// "no" at once, the second shows nothing. Every button behind confirm() did
// nothing there, "Terminate" on a GPU workspace included. The check takes both
// away, as that window does, and presses each of those buttons.
import { chromium } from "playwright";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const until = async (test, ms = 10000) => {
  for (const end = Date.now() + ms; Date.now() < end; await sleep(50))
    if (await test()) return true;
  return false;
};

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const newPage = async () => {
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  page.setDefaultTimeout(10000);
  page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
  await page.addInitScript(() => {
    window.confirm = () => false;
    window.alert = () => {};
  });
  return page;
};
const answer = (page, path, json) => page.route(`${BASE}${path}`, (route) =>
  route.request().method() === "GET" && route.request().resourceType() !== "document"
    ? route.fulfill({ json }) : route.fallback());
// Keeps what is asked of `match` with that method, and answers it; without a
// reply the backend does.
const record = async (page, match, method, reply) => {
  const sent = [];
  await page.route(match, (route) => {
    if (route.request().method() !== method) return route.fallback();
    sent.push(new URL(route.request().url()).pathname);
    return reply ? route.fulfill(reply) : route.fallback();
  });
  return sent;
};
// Presses `button`, says no in two ways, then yes.
const asks = async (page, what, button, yes, sent) => {
  const question = page.getByRole("dialog");
  const open = async () => {
    await button.click();
    return question.waitFor().then(() => true, () => false);
  };
  if (!(await open())) return ok(false, `${what}: nothing happens`);
  const text = await question.innerText();
  await page.keyboard.press("Enter");
  const enter = await until(async () => !(await question.count()), 2000);
  await open();
  await page.keyboard.press("Escape");
  const escape = await until(async () => !(await question.count()), 2000);
  await sleep(200);
  ok(enter && escape && sent.length === 0, `${what}: Enter and Escape destroy nothing (${sent.length} sent)`);
  await open();
  await question.getByRole("button", { name: yes, exact: true }).click();
  ok(await until(() => sent.length === 1), `${what}: a yes does it (${sent})`);
  return text;
};
const names = (text, name) => ok(!!text?.includes(name), `and the question names it (${text?.split("\n")[0]})`);

async function jobs() {
  const page = await newPage();
  const { task } = await (await page.request.post(`${BASE}/tasks`, {
    data: { template: "gpu-smoke", parameters: {} } })).json();
  await page.request.post(`${BASE}/tasks/${task.id}/cancel`);
  const templates = await (await page.request.get(`${BASE}/templates`)).json();
  templates.templates.push({ ...templates.templates[0], name: "my-recipe", custom: true, yaml: "" });
  await answer(page, "/templates", templates);
  const cleared = await record(page, `${BASE}/tasks/finished`, "DELETE", { json: { cleared: 1 } });
  const removed = await record(page, `${BASE}/tasks/${task.id}`, "DELETE", { json: {} });
  const deleted = await record(page, `${BASE}/templates/custom/my-recipe`, "DELETE", { json: {} });
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  const card = page.getByRole("button", { name: "Remove", exact: true }).first();
  await card.waitFor();
  names(await asks(page, "a job", card, "Remove", removed), "Remove job ");
  await asks(page, "the history", page.getByRole("button", { name: "Clear history" }), "Clear", cleared);
  const recipe = page.getByRole("listitem").filter({ hasText: "my-recipe" });
  names(await asks(page, "a template", recipe.getByRole("button", { name: "Delete" }), "Delete", deleted), "my-recipe");
  await page.close();
  await deployed(task);
}

// One click on another template took away what somebody had written.
async function writtenTemplate() {
  const page = await newPage();
  const templates = await (await page.request.get(`${BASE}/templates`)).json();
  templates.templates.push({ ...templates.templates[0], name: "my-recipe", custom: true,
                             yaml: "name: my-recipe" });
  await answer(page, "/templates", templates);
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  const edit = page.getByRole("listitem").filter({ hasText: "my-recipe" })
    .getByRole("button", { name: "Edit" });
  const text = page.getByLabel("YAML Template Editor");
  await page.getByRole("button", { name: "New template" }).click();
  await edit.click();
  ok(await until(async () => await text.inputValue() === "name: my-recipe"),
     "a template that nobody changed is replaced without a question");
  await text.fill("name: hours-of-work");
  await edit.click();
  const question = page.getByRole("dialog");
  ok(await question.waitFor().then(() => true, () => false),
     "what was written is asked about first");
  await page.keyboard.press("Escape");
  ok(await until(async () => !(await question.count())) && await text.inputValue() === "name: hours-of-work",
     "and a no keeps it");
  await edit.click();
  await question.getByRole("button", { name: "Drop it" }).click();
  ok(await until(async () => await text.inputValue() === "name: my-recipe"), "a yes drops it");
  await page.close();
}

// The x on a tab of the terminal ended an agent that had worked there for hours.
async function terminalTab() {
  const page = await newPage();
  // No real shell, and none that is there before the question is.
  let open;
  const held = new Promise((r) => (open = r));
  await page.routeWebSocket(/\/local\/terminal/, async (ws) => {
    await held;
    ws.send("$ ");
  });
  const inTerminal = () => page.evaluate(() => !!document.activeElement?.closest(".xterm"));
  let runs = { running: true, program: "claude" };
  const asked = [];
  await page.route((url) => url.pathname === "/local/terminal/running", (route) => {
    asked.push(new URL(route.request().url()).searchParams.get("session"));
    return runs ? route.fulfill({ json: runs }) : route.fulfill({ status: 503, json: { detail: "no" } });
  });
  await page.addInitScript(() => sessionStorage.setItem("manifold-dock", JSON.stringify({
    sessions: [1, 2, 3].map((n) => ({ id: `s${n}`, kind: "local", label: `Shell ${n}` })),
    active: "s1", open: true })));
  await page.goto(`${BASE}/storage`, { waitUntil: "domcontentloaded" });
  const close = page.getByTitle("Close this shell (ends the session)");
  const question = page.getByRole("dialog");
  const comes = () => question.waitFor().then(() => true, () => false);
  await close.first().waitFor();
  await close.first().click();
  ok(await comes() && /claude is running in .Shell 1/.test(await question.innerText()),
     "closing a terminal names what runs in it");
  open();
  ok(!(await until(inTerminal, 1500)), "a terminal that is there now leaves the keyboard to the question");
  await page.keyboard.press("Escape");
  ok(await until(async () => !(await question.count())) && await close.count() === 3, "and a no keeps it");
  await close.first().click();
  await question.getByRole("button", { name: "End it" }).click();
  ok(await until(async () => await close.count() === 2) && asked.join() === "s1,s1", `a yes ends that one (${asked})`);
  runs = null;
  await close.first().click();
  ok(await comes() && /cannot tell whether something still runs/.test(await question.innerText()),
     "without an answer it says that it cannot tell");
  await question.getByRole("button", { name: "Close it" }).click();
  await until(async () => await close.count() === 1);
  runs = { running: false, program: null };
  await close.first().click();
  ok(await until(async () => await close.count() === 0) && await question.count() === 0,
     "a terminal in which nothing runs is closed without a question");
  await page.close();

  const other = await newPage();
  let there;
  const later = new Promise((r) => (there = r));
  await other.routeWebSocket(/\/local\/terminal/, async (ws) => {
    await later;
    ws.send("$ ");
  });
  await other.addInitScript(() => sessionStorage.setItem("manifold-dock", JSON.stringify({
    sessions: [{ id: "s4", kind: "local", label: "Shell 4" }], active: "s4", open: true })));
  await other.goto(`${BASE}/storage`, { waitUntil: "domcontentloaded" });
  const name = other.getByPlaceholder("e.g. training-data");
  await name.fill("my-");
  there();
  await sleep(1500);
  await other.keyboard.type("rows");
  ok(await name.inputValue() === "my-rows", "nor does it take what somebody types in a field");
  await other.reload({ waitUntil: "domcontentloaded" });
  ok(await until(() => other.evaluate(() => !!document.activeElement?.closest(".xterm"))),
     "with nothing else in use the terminal has the keyboard");
  await other.close();
}

// Cancelling the job of a deploy left its launch running without a word.
async function deployed(task) {
  const page = await newPage();
  await answer(page, "/tasks", { tasks: [{ ...task, status: "queued" }] });
  await record(page, (url) => url.pathname === `/tasks/${task.id}/cancel`, "POST", { json: {
    cancelled: task.id, launch: { id: "l-1", status: "retrying", instance_id: null } } });
  const stopped = await record(page, (url) => url.pathname === "/launches/l-1/cancel", "POST",
                               { json: { cancelled: "l-1" } });
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  const cancel = page.getByRole("button", { name: "Cancel", exact: true }).first();
  await cancel.waitFor();
  ok(await page.getByRole("button", { name: "Remove", exact: true }).count() === 0,
     "a queued job is cancelled, not removed");
  const text = await asks(page, "the launch of a cancelled job", cancel, "Stop launch", stopped);
  names(text, "Stop its launch too?");
  ok(/Let it go on/.test(text) && !/^Cancel$/m.test(text), "and no button of it is just called Cancel");
  ok(await until(async () => await page.getByText("and its launch is stopped.").count() === 1),
     "and the page says what was stopped");
  await page.close();
}

async function settings() {
  const page = await newPage();
  await answer(page, "/research-keys", { keys: [{
    name: "YOUTUBE_KEY", present: true, length: 9, note: "", created_by: null, created_at: null,
    updated_at: null, last_used_at: null, last_used_by: null,
  }] });
  await answer(page, "/principals", { auth_enabled: true, principals: [{
    id: "p1", name: "night-agent", role: "operator", created_at: "2026-12-01T00:00:00+00:00",
    created_by: "owner", last_used_at: null, revoked_at: null, max_hourly_spend_usd: null,
  }] });
  const key = await record(page, `${BASE}/research-keys/YOUTUBE_KEY`, "DELETE", { json: {} });
  const token = await record(page, `${BASE}/principals/night-agent`, "DELETE", { json: {} });
  await page.goto(`${BASE}/settings?tab=all`, { waitUntil: "domcontentloaded" });
  const row = (name) => page.getByRole("listitem").filter({ hasText: name });
  await row("YOUTUBE_KEY").waitFor();
  names(await asks(page, "a research key",
                   row("YOUTUBE_KEY").getByRole("button", { name: "Delete" }), "Delete", key), "YOUTUBE_KEY");
  names(await asks(page, "a token",
                   row("night-agent").getByRole("button", { name: "Revoke" }), "Revoke", token), "night-agent");
  await page.close();
}

// A key of another account: what runs in the one before is out of sight.
async function anotherAccount() {
  const page = await newPage();
  const sent = [];
  const left = "night-box (gpu_1x_a10, $1.29 an hour): running in the Lambda account of the key before this one.";
  await page.route(`${BASE}/settings/lambda-key`, (route) => {
    sent.push(route.request().postDataJSON());
    return sent.at(-1).leave_running
      ? route.fulfill({ json: { valid: true, applied_live: true, new_default: null, instance_types_visible: 3 } })
      : route.fulfill({ status: 409, json: { detail: left, left_running: true } });
  });
  await page.goto(`${BASE}/settings`, { waitUntil: "domcontentloaded" });
  const key = page.getByPlaceholder("paste your Lambda Cloud API key");
  await key.fill("a-key-of-another-account");
  const save = page.locator("form", { has: key }).getByRole("button", { name: "Validate and save" });
  const question = page.getByRole("dialog");
  await save.click();
  names(await question.innerText(), left);
  await question.getByRole("button", { name: "Do not save" }).click();
  await sleep(200);
  ok(sent.length === 1 && (await key.inputValue()) !== "", "a no saves nothing, and the key is still there");
  await save.click();
  await question.getByRole("button", { name: "Save, and leave them running" }).click();
  ok(await page.getByText("The key works and is in use.").waitFor().then(() => true, () => false)
     && sent.length === 3 && sent[2].leave_running === true, "a yes saves it");
  await page.close();
}

// Three pages said "add a key in Settings", and Settings had no place for one.
// Saved for real, in the mock backend's own folder.
async function modelKeys() {
  const page = await newPage();
  const removed = await record(page, (url) => url.pathname === "/settings/model-key/HF_TOKEN",
                               "DELETE", null);
  await page.goto(`${BASE}/settings?tab=models#model-keys`, { waitUntil: "domcontentloaded" });
  const row = page.locator("#model-keys li", { hasText: "Hugging Face" });
  await row.getByText("not set").waitFor();
  await sleep(300);
  const seen = await row.evaluate((e) => {
    const { top, bottom } = e.getBoundingClientRect();
    return top >= 0 && bottom <= window.innerHeight;
  });
  ok(seen, "a link to the keys for models ends there");
  await row.getByRole("button", { name: "Add key" }).click();
  await row.getByLabel("Hugging Face key").fill("hf_not_a_real_one");
  await row.getByRole("button", { name: "Try and save" }).click();
  ok(await row.getByText("In mock mode nobody was asked").waitFor().then(() => true, () => false)
     && await row.getByText("saved", { exact: true }).waitFor().then(() => true, () => false),
     "a Hugging Face token is saved, and the page says what is known about it");
  ok(!(await page.content()).includes("hf_not_a_real_one"), "the page does not show it again");
  names(await asks(page, "the key of a model service",
                   row.getByRole("button", { name: "Remove" }), "Remove it", removed),
        "stays valid until you delete it");
  ok(await row.getByText("not set").waitFor().then(() => true, () => false),
     "a yes takes it away");

  // A paid API answers sessions through an alias only, which one click makes.
  const openai = page.locator("#model-keys li", { hasText: "OpenAI" });
  await openai.getByRole("button", { name: "Add key" }).click();
  await openai.getByLabel("OpenAI key").fill("sk-not-a-real-one");
  await openai.getByRole("button", { name: "Try and save" }).click();
  const others = openai.getByRole("checkbox", { name: /may use .* too, as the model openai/ });
  ok(!(await others.isChecked()), "a saved key alone lets no session spend with it");
  await others.click();
  ok(await until(() => others.isChecked()), "a click lets them");
  const workbench = await newPage();
  await workbench.goto(`${BASE}/workbench?action=new`, { waitUntil: "domcontentloaded" });
  const pick = workbench.getByRole("dialog").getByRole("button", { name: "openai (api:openai)" });
  ok(await pick.click().then(() => true, () => false)
     && await workbench.getByLabel("Model", { exact: true }).inputValue() === "openai",
     "and a new session offers it");
  await workbench.close();
  // Somebody else saves an alias. The page has not read it yet when it saves its own.
  const change = (spec) => fetch(`${BASE}/gateway/aliases`, {
    method: "PATCH",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ aliases: { "from-elsewhere": spec } }),
  });
  await change({ targets: ["org/model"] });
  await others.click();
  ok(await until(async () => !(await others.isChecked())), "another click takes that back");
  const kept = Object.keys((await (await fetch(`${BASE}/gateway/aliases`)).json()).aliases);
  ok(kept.join() === "from-elsewhere", "and keeps an alias saved elsewhere meanwhile");
  await change(null);
  await openai.getByRole("button", { name: "Remove" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Remove it" }).click();
  await openai.getByText("not set").waitFor();
  await page.close();
}

async function workspace() {
  const page = await newPage();
  await answer(page, "/clusters", { clusters: [{
    id: "c1", name: "team-box", gpu_type: "gpu_1x_a10", region: "us-east-1", filesystem: "",
    node_count: 1, status: "active", created_at: "2026-12-01T00:00:00+00:00", nodes: [],
  }] });
  const ended = await record(page, (url) => url.pathname === "/clusters/c1/terminate", "POST",
                             { status: 502, json: { detail: "Lambda did not answer." } });
  await page.goto(BASE, { waitUntil: "domcontentloaded" });
  await page.getByText("team-box").first().waitFor();
  const button = page.locator("div", { hasText: "team-box" })
    .getByRole("button", { name: "Terminate", exact: true }).last();
  names(await asks(page, "a GPU workspace", button, "Terminate", ended), "team-box");
  if (ended.length)
    ok(await page.getByText("The termination is not confirmed: Lambda did not answer.").waitFor()
      .then(() => true, () => false), "and the page says when it failed");
  if (process.env.SHOTS) {
    await button.click();
    await page.getByRole("dialog").waitFor();
    await page.screenshot({ path: `${process.env.SHOTS}/question.png` });
  }
  await page.close();
}

// What an agent with a token of its own launched: the refusal was shown, and no
// button answered it.
async function somebodyElses() {
  const page = await newPage();
  // The machine that an earlier check left, or one of its own: only one may run.
  const get = async (path) => (await page.request.get(`${BASE}${path}`)).json();
  const before = (await get("/instances")).instances.length;
  if (!before)
    await page.request.post(`${BASE}/instances`, { data: {
      instance_type: "gpu_1x_a10", region: "us-east-1", filesystem: "manifold-data" } });
  let fleet, box;
  await until(async () => {
    fleet = await get("/instances");
    box = fleet.instances.find((x) => x.connection_state === "connected");
    return box;
  }, 60000);
  try {
    await endedByName(page, box, fleet, (await get("/launches")).launches[0]);
  } finally {
    if (!before) await page.request.delete(`${BASE}/instances/${box.id}?force=true`);
    await page.close();
  }
}
async function endedByName(page, box, fleet, launched) {
  await answer(page, "/instances", { ...fleet, instances: [box] });
  // Without a machine yet: one that has it is shown on the machine's card (Phase 531).
  await answer(page, "/launches", { launches: [{ ...launched, id: "l-2", status: "retrying",
    lambda_instance_id: null }] });
  await answer(page, "/clusters", { clusters: [{
    id: "c2", name: "night-box", gpu_type: "gpu_1x_a10", region: "us-east-1", filesystem: "",
    node_count: 1, status: "active", created_at: "2026-12-01T00:00:00+00:00", nodes: [],
  }] });
  // The backend's own answer (tests/test_instance_attribution.py), until it is
  // told whose it is.
  const guard = async (path, method, done) => {
    const named = [];
    await page.route((url) => url.pathname === path, (route) => {
      if (route.request().method() !== method) return route.fallback();
      named.push(new URL(route.request().url()).searchParams.get("confirm_owner"));
      return named.at(-1) === "night-agent" ? route.fulfill({ json: done }) : route.fulfill({
        status: 409, json: { detail: "launched by 'night-agent'", refused: true,
          owner: "night-agent", caller: "owner",
          // A job's is the name of its template, which nobody calls it by.
          purpose: path.startsWith("/tasks/") ? "llm-eval" : "nightly evaluation",
          override: { confirm_owner: "night-agent" } } });
    });
    return named;
  };
  const question = page.getByRole("dialog").filter({ hasText: "End what night-agent started?" });
  const only = async (what, press, named) => {
    await press();
    await question.waitFor();
    const text = await question.innerText();
    ok(/nightly evaluation|as: Compare a trained model with its teacher\./.test(text),
       `${what}: the page asks, and says what it is for`);
    await question.getByRole("button", { name: "Leave it" }).click();
    await sleep(300);
    ok(named.join() === "" && named.length === 1 && await page.getByText("launched by 'night-agent'").count() === 0,
       `${what}: "Leave it" ends nothing (${named.length} sent)`);
    await press();
    await question.getByRole("button", { name: "End it anyway" }).click();
    ok(await until(() => named.at(-1) === "night-agent") && named.length === 3,
       `${what}: a yes names the owner`);
  };
  const instance = await guard(`/instances/${box.id}`, "DELETE", { terminated: true, rescue: null });
  const launch = await guard("/launches/l-2/cancel", "POST", { cancelled: "l-2" });
  const cluster = await guard("/clusters/c2/terminate", "POST",
                              { cluster_id: "c2", terminated: true, reports: [] });
  await page.goto(BASE, { waitUntil: "domcontentloaded" });
  // The machine's card and the workspace. While one is missing, the first button is the
  // other one's.
  await page.getByRole("button", { name: "Terminate", exact: true }).nth(1).waitFor();
  await only("a machine", async () => {
    await page.getByRole("button", { name: "Terminate", exact: true }).first().click();
    await page.getByRole("button", { name: "Save files & terminate" }).click();
  }, instance);
  await only("a launch", () => page.getByRole("button", { name: "Cancel launch" }).click(), launch);
  await only("a workspace", async () => {
    await page.locator("div", { hasText: "night-box" })
      .getByRole("button", { name: "Terminate", exact: true }).last().click();
    await page.getByRole("dialog").getByRole("button", { name: "Terminate", exact: true }).click();
  }, cluster);

  await answer(page, "/tasks", { tasks: [{
    id: "t-2", template: "gpu-smoke", parameters: {}, status: "queued", depends_on: [], output_paths: [],
    lifecycle_events: {}, created_at: "2026-12-01T00:00:00+00:00", created_by: "night-agent" }] });
  const job = await guard("/tasks/t-2/cancel", "POST", { cancelled: "t-2" });
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  await only("a job", () => page.getByRole("button", { name: "Cancel", exact: true }).first().click(), job);
}

// Nobody can look into a filesystem or a volume that no machine has. What is
// known of it was not said: "deletion of 0 B" for 50 GB written an hour ago.
async function storage() {
  const page = await newPage();
  const crops = { name: "crops", region: "us-east-1", mount_point: "/lambda/nfs/crops", is_in_use: false,
                  bytes_used: 0, saved_copies: { size_bytes: 3 * 2 ** 30, measured_at: "2026-12-01T00:00:00+00:00" } };
  await answer(page, "/filesystems", { filesystems: [
    crops, { ...crops, name: "silent", bytes_used: null, saved_copies: null }] });
  const volume = { name: "seeds", zone: "us-x1-a", size_gb: 200, status: "READY", attached_to: [], used_by: [],
                   mount_point: "/lambda/nfs/seeds", list_price_usd_per_month: 20, known_to_manifold: true,
                   formatted_at: "2026-12-01T00:00:00+00:00", fstype: "ext4",
                   last_known_contents: "12.0 GB were in use when a machine last looked (2026-12-01)." };
  await answer(page, "/volumes", { price_basis: "", volumes: [
    volume, { ...volume, name: "blank", last_known_contents: null }] });
  await page.goto(`${BASE}/storage`, { waitUntil: "domcontentloaded" });
  const question = async (name, open) => {
    await open();
    const text = await page.locator("label", { hasText: `Type ${name} to confirm.` }).innerText();
    await page.getByRole("button", { name: "Cancel", exact: true }).last().click();
    return text.replace(/\s+/g, " ");
  };
  const filesystem = (name) => question(name, async () => {
    await page.locator("select", { has: page.locator(`option[value="${name}"]`) }).first().selectOption(name);
    await page.getByRole("button", { name: `Delete ${name}...` }).click();
  });
  const said = await filesystem("crops");
  ok(/Lambda counts 0 B, and updates that only every few hours\. Files saved from ended machines took 3\.0 GB here on /
       .test(said), `a filesystem: whose count it is, and what was saved there (${said})`);
  const silent = await filesystem("silent");
  ok(/Lambda does not say how much that is\./.test(silent) && !/ended machines|0 B/.test(silent),
     `a filesystem without a count is not called empty (${silent})`);
  const disk = (name) => question(name, () => page.getByRole("row", { name: new RegExp(`^${name}`) })
    .getByRole("button", { name: "Delete" }).click());
  const known = await disk("seeds");
  ok(known.includes(volume.last_known_contents), `a volume: what a machine last saw on it (${known})`);
  const unknown = await disk("blank");
  ok(/What is on it is not known\./.test(unknown), `and a volume that nobody looked at (${unknown})`);
}

const checks = [jobs, writtenTemplate, terminalTab, settings, anotherAccount, modelKeys, workspace, somebodyElses, storage];
await Promise.all(checks.map((check) =>
  check().catch((e) => ok(false, `${check.name}: ${e.message.split("\n")[0]}`))));
await browser.close();
if (fail.length) {
  console.error(`\n${fail.length} check(s) failed`);
  process.exit(1);
}
console.log("\nall good");
