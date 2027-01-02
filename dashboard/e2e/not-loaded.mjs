// What does a page do with what it could not load?
//
// Same setup as harness-workbench.mjs (a mock backend that serves the static
// export, zero spend):
//   BASE=http://127.0.0.1:8123 node e2e/not-loaded.mjs
// PW_CHANNEL=chrome uses the installed Chrome instead of Playwright's own.
//
// A request that was made once and failed, or was still on its way, left a
// guess on the page: an Autopilot run that asks nobody, an empty project brief
// that was saved over the real one, a filesystem that does not exist. The page
// has to say that it does not know, ask again, and send no guess.
import { chromium } from "playwright";
import { visit } from "./support/visit.mjs";

const BASE = (process.env.BASE || "http://127.0.0.1:8123").replace(/\/+$/, "");
const fail = [];
const ok = (cond, msg) => {
  console.log(`${cond ? "PASS" : "FAIL"}  ${msg}`);
  if (!cond) fail.push(msg);
};
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// Long, because ten pages share one browser: beside other work it stood still for
// more than three seconds once, and three of them failed. Only a fault waits so long.
const until = async (test, ms = 15000) => {
  for (const end = Date.now() + ms; Date.now() < end; await sleep(50))
    if (await test()) return true;
  return false;
};

const browser = await chromium.launch({ channel: process.env.PW_CHANNEL });
const newPage = async () => {
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
  page.setDefaultTimeout(10000);
  page.on("pageerror", (e) => ok(false, `page error: ${e.message}`));
  await page.clock.install();         // so that ten seconds need not be waited for
  return page;
};
// Refuses requests of one method to `path` until open() is called.
const refuse = async (page, path, { method = "GET", detail = "The cloud did not answer." } = {}) => {
  let open = false;
  let asked = 0;
  await page.route((url) => url.pathname === path, (route) => {
    if (route.request().method() !== method || route.request().resourceType() === "document")
      return route.fallback();
    asked += 1;
    return open
      ? route.fallback()
      : route.fulfill({ status: 503, json: { detail } });
  });
  return { open: () => (open = true), asked: () => asked };
};
// Answers `path` itself and keeps what was sent there.
const record = async (page, path, method, json) => {
  const sent = [];
  await page.route((url) => url.pathname === path, (route) => {
    if (route.request().method() !== method) return route.fallback();
    sent.push(route.request().postDataJSON());
    return route.fulfill({ json });
  });
  return sent;
};
const says = (page, text) => page.getByText(text).first().waitFor().then(() => true, () => false);

const autopilot = async (page) => {
  await page.route(`${BASE}/brains`, (route) => route.fulfill({ json: { brains: [
    { ref: "api:test", kind: "api", label: "Test brain", model: "test", ready: true },
  ] } }));
  const runs = await record(page, "/autopilot/runs", "POST", { run: { id: "r1" } });
  return { runs, start: async () => {
    const before = runs.length;
    await page.locator("form textarea").first().fill("Do something");
    await page.getByRole("button", { name: "Start run" }).click();
    await until(() => runs.length > before);
    return runs.at(-1);
  } };
};

async function approvals() {
  const page = await newPage();
  const { start } = await autopilot(page);
  const settings = await refuse(page, "/preferences");
  await page.goto(`${BASE}/autopilot`, { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Start run" }).waitFor();
  await until(() => settings.asked() > 0);
  const boxes = page.getByText("Ask me before the agent").locator("..").getByRole("checkbox");
  await sleep(300);
  const unknown = await start();
  ok(unknown && !("approve_actions" in unknown),
     `without Settings a run names no gates, so that Settings decide (${JSON.stringify(unknown?.approve_actions)})`);
  ok(await boxes.first().isDisabled(), "and the page does not show gates that it does not know");

  settings.open();
  await page.clock.fastForward(11000);
  ok(await until(() => boxes.first().isEnabled()), "Settings are asked for again without a reload");
  const saved = await page.evaluate(() => fetch("/preferences").then((r) => r.json()));
  const gated = saved.gateable_actions.filter((a) => saved.preferences.approvals[a]);
  const known = await start();
  ok(gated.length > 0 && JSON.stringify(known?.approve_actions) === JSON.stringify(gated),
     `then a run asks as they say (${JSON.stringify(known?.approve_actions)})`);
  await boxes.last().click();
  ok((await start()).approve_actions.length !== gated.length, "and a choice for this run counts");
  // The brain is a paid API: the page says so, and a run can have a limit.
  await page.getByLabel("Token limit").fill("50000");
  ok(!("token_budget" in known) && (await start()).token_budget === 50000 &&
     await says(page, /billed there. A token limit ends the run/),
     "a run on a paid API can have a token limit");
  await page.close();
}

// The goal box is emptied when a run has started. A next goal that was written before the
// answer went with it, and the button stayed grey (Phase 460; seen on GitHub).
async function nextGoal() {
  const page = await newPage();
  await autopilot(page);
  let answer;
  await page.route((url) => url.pathname === "/autopilot/runs", async (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    await new Promise((resolve) => (answer = resolve));
    return route.fulfill({ json: { run: { id: "r1" } } });
  });
  await page.goto(`${BASE}/autopilot`, { waitUntil: "domcontentloaded" });
  const goal = page.locator("form textarea").first();
  await goal.fill("Do something");
  await page.getByRole("button", { name: "Start run" }).click();
  ok(await until(() => answer) && !(await goal.isEditable()), "no next goal is taken while a run starts");
  answer();
  await goal.fill("The next one");
  await sleep(300);
  ok(await goal.inputValue() === "The next one" && await page.getByRole("button", { name: "Start run" }).isEnabled(),
     "and one written after it stays");
  await page.close();
}

// A run that stopped before it was done goes on from its last step (Phase 585).
async function resumed() {
  const page = await newPage();
  await autopilot(page);
  const run = (id, more) => ({ id, created_at: "2026-12-31T00:00:00+00:00", goal: `Goal ${id}`,
    brain_instance_id: "api:test", brain_model: "test", status: "failed", max_steps: 20, steps_taken: 4,
    token_budget: null, tokens_used: 10, tokens_estimated: false, summary: null, finished_at: null,
    error: "Manifold was closed while it ran", approval_policy: [], effect: "no_effect", still_on: [], ...more });
  const runs = [run("one"), run("two", { brain_instance_id: "local:llamacpp-lr_1/org/gone", brain_model: "org/gone" }),
    run("three", { status: "exhausted", steps_taken: 20 }), run("four", { status: "succeeded", error: null })];
  await page.route((url) => url.pathname === "/autopilot/runs", (route) =>
    route.request().method() === "GET" ? route.fulfill({ json: { runs, total: runs.length } }) : route.fallback());
  const sent = [];
  let refusal = "";
  await page.route(/\/autopilot\/runs\/\w+\/resume$/, (route) => {
    sent.push([route.request().url().split("/").at(-2), route.request().postDataJSON()]);
    return refusal ? route.fulfill({ status: 409, json: { detail: refusal } })
                   : route.fulfill({ json: { run: runs[0] } });
  });
  await page.goto(`${BASE}/autopilot`, { waitUntil: "domcontentloaded" });
  const card = (id) => page.getByText(`Goal ${id}`, { exact: true }).locator("xpath=ancestor::div[contains(@class,'p-4')][1]");
  const button = (id) => card(id).getByRole("button", { name: "Resume", exact: true });
  await button("one").click();
  ok(await until(() => sent.length === 1) && JSON.stringify(sent[0]) === '["one",{"brain":"api:test"}]',
     `a run whose model is there goes on with one click (${JSON.stringify(sent[0])})`);
  ok(await button("four").count() === 0, "one that is done does not");

  await button("two").click();
  ok(await says(page, "The model that it had does not run now.") && await button("two").isDisabled() && sent.length === 1,
     "without its model it asks which one, and proposes none");
  refusal = "The model is still loading.";
  await card("two").getByLabel("Model").selectOption("api:test");
  await button("two").click();
  ok(await says(page, "Not resumed: The model is still loading.") && sent[1][1].brain === "api:test", "a refusal is said");

  refusal = "";
  await button("three").click();
  await card("three").getByLabel("More steps").fill("5");
  await button("three").click();
  ok(await until(() => sent.length === 3) && sent[2][1].more_steps === 5, "one that used up its steps gets as many as it is given");
  await page.close();
}

async function brief() {
  const page = await newPage();
  await autopilot(page);
  let content = "Written last week.";
  let answers = false;
  const saves = [];
  await page.route(`${BASE}/project-brief`, (route) => {
    if (route.request().method() === "PUT") {
      saves.push(route.request().postDataJSON().content);
      if (saves.at(-1).includes("too much"))
        return route.fulfill({ status: 503, json: { detail: "The disk is full." } });
      content = saves.at(-1);
    } else if (!answers) {
      return route.fulfill({ status: 503, json: { detail: "Not now." } });
    }
    return route.fulfill({ json: { content, updated_at: null } });
  });
  await page.goto(`${BASE}/autopilot`, { waitUntil: "domcontentloaded" });
  const field = page.locator("form textarea").nth(1);
  await field.waitFor();
  await sleep(300);
  for (const at of [0, 1, 0]) await page.locator("form textarea").nth(at).focus({ timeout: 500 }).catch(() => {});
  await sleep(300);
  ok(saves.length === 0, `a brief that is not loaded is not saved over (${JSON.stringify(saves)})`);
  answers = true;
  await page.clock.fastForward(11000);
  ok(await until(async () => (await field.inputValue()) === "Written last week."),
     "it is asked for again");
  await field.focus();
  await page.locator("form textarea").first().focus();
  await sleep(300);
  ok(saves.length === 0, "leaving it unchanged saves nothing");
  await field.fill("New words.");
  await page.locator("form textarea").first().focus();
  ok(await until(() => saves.at(-1) === "New words."), "a change is saved");
  await field.fill("too much");
  await page.locator("form textarea").first().focus();
  ok(await says(page, "not saved: The disk is full."), "and the page says when it was not");
  await page.close();
}

async function cluster() {
  const page = await newPage();
  const sent = await record(page, "/clusters/launch", "POST", {});
  const storage = await refuse(page, "/filesystems");
  await visit(page, `${BASE}/`, "/clusters");
  await page.getByRole("button", { name: "+ Launch Workspace" }).click();
  const form = page.locator("form", { has: page.getByPlaceholder("e.g. inference-workspace-01") });
  const launch = form.getByRole("button", { name: "Launch Workspace" });
  await until(() => storage.asked() > 0);
  await sleep(300);
  const values = await form.locator("option").evaluateAll((all) => all.map((o) => o.value));
  ok(!values.some((v) => /manifold-data|gpu_|us-/.test(v)),
     `nothing is offered that nobody said (${values.filter(Boolean).join(", ")})`);
  ok(await launch.isDisabled(), "and nothing can be launched");
  ok(await says(page, /could not be loaded: The cloud did not answer/), "the reason is there");

  storage.open();
  await page.clock.fastForward(11000);
  ok(await until(() => launch.isEnabled()), "Lambda is asked again without a reload");
  const [gpu, region, disk] = [0, 1, 3].map((i) => form.locator("select").nth(i));
  const types = await (await fetch(`${BASE}/instance-types?provider=lambda`)).json();
  const free = Object.values(types).filter((t) => t.regions_with_capacity.length > 0);
  const proposed = types[await gpu.inputValue()];
  ok(free.includes(proposed) && free.every((t) => t.price_usd_per_hour >= proposed.price_usd_per_hour),
     `the cheapest machine that is free is proposed ($${proposed?.price_usd_per_hour})`);
  const here = await disk.locator("option:checked").innerText();
  ok(here.includes(await region.inputValue()), `the filesystem is one of the region (${here})`);
  const asked = storage.asked();
  // The launch form on the same page does so once a minute (Phase 559).
  await page.clock.fastForward(60000);
  await sleep(300);
  ok(storage.asked() <= asked + 1, "what is loaded is not asked for over and over");
  await disk.selectOption("");
  await launch.click();
  await until(() => sent.length > 0);
  ok(sent[0]?.filesystem === "" && sent[0]?.region === (await region.inputValue().catch(() => sent[0]?.region)),
     `"None" is sent as none (${JSON.stringify(sent[0])})`);
  await page.close();
}

async function spendHistory() {
  const page = await newPage();
  const refused = (url) => url.pathname === "/spend/breakdown" && url.searchParams.get("days") === "90";
  await page.route(refused, (route) => route.fulfill({ status: 503, json: { detail: "Busy." } }));
  await page.goto(`${BASE}/history`, { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "90 days" }).click();
  ok(await says(page, /Could not load the spend history: Busy/), "a period that cannot be loaded says why");
  const other = page.getByRole("button", { name: "7 days" });
  const there = await other.count();
  ok(there === 1, "another one can still be chosen");
  if (there) {
    await other.click();
    ok(await until(async () => !(await page.getByText(/Could not load the spend history/).count())),
       "and is shown");
  }
  await page.close();
}

async function estimate() {
  const page = await newPage();
  const answer = await refuse(page, "/estimate", { detail: "No prices." });
  await page.goto(`${BASE}/jobs`, { waitUntil: "domcontentloaded" });
  await page.getByRole("button", { name: "Check that the GPU works", exact: true }).click();
  ok(await says(page, "No estimate: No prices."), "an estimate that failed is not \"estimating\" for ever");
  answer.open();
  await page.clock.fastForward(11000);
  ok(await until(async () => !(await page.getByText(/No estimate|estimating/).count())), "it is asked for again");
  await page.close();
}

async function deployment() {
  const page = await newPage();
  const storage = await refuse(page, "/filesystems");
  // silent-cloud.mjs leaves a machine running. A plan prefers one that runs,
  // and it has its disk already: only a new machine is asked for one.
  await page.route((url) => url.pathname === "/models/plan", async (route) => {
    const plan = await (await route.fetch()).json();
    plan.candidates = plan.candidates.filter((c) => c.kind === "launch");
    plan.hardware = plan.candidates[0];
    return route.fulfill({ json: plan });
  });
  await visit(page, `${BASE}/models`, "/local-runners");
  await page.getByRole("button", { name: "+ Deploy Any Model" }).click();
  const cloud = page.getByRole("dialog").locator('select:has(option[value="shadeform"])');
  await cloud.selectOption("lambda");
  await page.getByTestId("compile-plan-btn").click();
  const disk = page.getByRole("dialog").getByLabel(/^Filesystem \(optional\)/);
  await disk.waitFor();
  ok(await says(page, /Your filesystems could not be loaded: The cloud did not answer/),
     "a model is not deployed to the scratch disk without a word");
  storage.open();
  await page.clock.fastForward(11000);
  ok(await until(async () => (await disk.inputValue()) !== ""),
     `then one of the region is proposed (${await disk.inputValue()})`);
  await page.close();
}

async function workspaces() {
  const page = await newPage();
  const list = await refuse(page, "/clusters");
  await visit(page, `${BASE}/`, "/clusters");
  ok(await says(page, "Not known: the workspaces could not be loaded.")
     && await page.getByText("No GPU workspaces yet").count() === 0,
     "workspaces that could not be loaded are not \"none yet\"");
  const box = (id, status, burn) => ({ id, name: id, status, gpu_type: "gpu_1x_a10",
    region: "us-east-1", filesystem: "disk", node_count: 1, created_at: "2026-12-25T10:00:00Z",
    burn_usd_per_hour: burn, nodes: [] });
  await page.route((url) => url.pathname === "/clusters", (route) => route.fulfill({ json: {
    clusters: [box("runs", "active", 1.29), box("broken", "failed", 0), box("adopted", "active", null),
      { ...box("over", "terminated", 0), terminated_at: "2026-12-25T12:00:00Z" }] } }));
  list.open();
  await page.clock.fastForward(11000);
  const card = (name) => page.getByText(name, { exact: true })
    .locator("xpath=ancestor::div[contains(@class, 'rounded-xl')][1]").innerText();
  await says(page, "Not billing");
  ok(/\$1\.29\/hr/.test(await card("runs")) && /Not billing/.test(await card("broken"))
     && !/\/hr/.test(await card("broken")) && /rate unavailable/.test(await card("adopted")),
     "a workspace without machines costs nothing, and a price nobody knows is not a number");
  const over = page.locator("details", { hasText: "ended workspace" }).getByRole("listitem");
  const folded = await over.count() === 0;
  await page.getByText("1 ended workspace", { exact: true }).click();
  ok(folded && /1 machine (gpu_1x_a10|1x A10 \(24 GB PCIe\)) in Virginia, USA \(us-east-1\) · ended /.test(await over.innerText()),
     "a workspace that has ended is one line, folded away");
  await page.close();
}

async function pendingLaunch() {
  const page = await newPage();
  const launch = (id, status, machine) => ({ id, status, lambda_instance_id: machine,
    requested_type: "gpu_1x_a10", launched_type: null, region: "us-east-1", filesystem: "disk",
    connection_mode: "direct-ssh", hourly_rate_cents: null, attempts: 1, error: null,
    created_at: "2026-12-26T10:00:00Z", launched_at: null, active_at: null, terminated_at: null });
  await page.route((url) => url.pathname === "/launches", (route) => route.fulfill({ json: {
    launches: [launch("asks", "retrying", null), launch("boots", "booting", "i-1")] } }));
  const cancel = await refuse(page, "/launches/asks/cancel",
    { method: "POST", detail: "The cloud has not answered yet." });
  await visit(page, `${BASE}/`, "/launches");
  const button = page.getByRole("button", { name: "Cancel launch" });
  await button.first().waitFor();
  ok(await button.count() === 1, "a launch can be cancelled as long as it has no machine");
  await button.click();
  ok(await says(page, "The cloud has not answered yet.") && cancel.asked() === 1
     && await button.isEnabled(), "and the page says why it was not");
  await page.close();
}

async function trainingConfig() {
  const page = await newPage();
  const brains = await refuse(page, "/brains");
  await visit(page, `${BASE}/jobs`, "/templates");
  await page.getByRole("button", { name: "Draft a config" }).click();
  ok(await says(page, /The models could not be loaded: The cloud did not answer/)
     && await page.getByText("No model available").count() === 0,
     "brains that could not be loaded are not \"none\"");
  await page.route((url) => url.pathname === "/brains", (route) => route.fulfill({ json: { brains: [
    { ref: "api:test", kind: "api", label: "Test brain", model: "test", ready: true }] } }));
  brains.open();
  await page.clock.fastForward(11000);
  const brain = page.locator('select:has(option[value="api:test"])');
  ok(await until(async () => await brain.count() === 1 && await brain.inputValue() === "api:test"),
     "they are asked for again, and the first is chosen");
  await page.route((url) => url.pathname === "/brains", (route) => route.fulfill({ json: { brains: [
    { ref: "api:paid", kind: "api", label: "Paid brain", model: "paid", ready: true }] } }));
  await page.getByLabel("What should this model learn to do").fill("Tag film shots by their size");
  await page.getByPlaceholder("kept-tags.jsonl", { exact: true }).fill("tags.jsonl");
  await page.clock.fastForward(11000);
  ok(await until(() => page.locator('option[value="api:paid"]').count())
     && await brain.inputValue() === "api:test"
     && await page.getByRole("button", { name: "Draft config" }).isDisabled(),
     "when it stops, no other one takes its place");
  await page.close();
}

async function storage() {
  const page = await newPage();
  const regions = await refuse(page, "/regions");
  const files = await refuse(page, "/storage/folder", { detail: "The storage did not answer." });
  await visit(page, `${BASE}/storage`, "/regions");
  const create = page.getByRole("button", { name: "Create", exact: true }).first();
  await page.getByPlaceholder("e.g. training-data").fill("new-disk");
  ok(await says(page, /regions could not be loaded: The cloud did not answer/) && await create.isDisabled(),
     "without Lambda's regions no filesystem is created, and the page says why");
  regions.open();
  await page.clock.fastForward(11000);
  ok(await until(() => create.isEnabled()), "they are asked for again");

  await says(page, "The storage did not answer.");
  const again = page.getByRole("button", { name: "Try again" });
  const there = await again.count();
  ok(there === 1, "files that could not be read can be asked for again");
  if (there) {
    files.open();
    await again.click();
    ok(await until(async () => !(await page.getByText("The storage did not answer.").count()))
       && await says(page, /\d+ files?, .* total/), "and are shown");
  }

  // A name with characters that end an address, and a filesystem with more
  // files than the backend reads.
  const deleted = [], at = "2026-12-29T10:00:00+00:00";
  await page.route((url) => url.pathname.startsWith("/storage/f"), (route) => {
    const asked = new URL(route.request().url());
    if (route.request().method() === "DELETE") {
      deleted.push(asked.href);
      return asked.pathname === "/storage/folder"
        ? route.fulfill({ status: 409, json: { detail: "Nothing was deleted: logs/ has 3 files now." } })
        : route.fulfill({ json: { deleted: "" } });
    }
    const [folder, text] = ["folder", "text"].map((name) => asked.searchParams.get(name));
    return route.fulfill({ json: folder || text
      ? { folder, folders: [], only_first: 5000, files: text ? [] : [{ key: "runs/loss #1?.png", size_bytes: 3, last_modified: at }] }
      : { folder, files: [], folders: [{ name: "logs", files: 2, size_bytes: 9, last_modified: at },
                                       { name: "runs", files: null, size_bytes: null, last_modified: null }] } });
  });
  await page.reload({ waitUntil: "domcontentloaded" });
  const row = (name) => page.locator("tr", { has: page.getByRole("button", { name, exact: true }) });
  ok(await says(page, /How much this is in all was not counted/) && /too many files to count/.test(await row("runs/").innerText())
     && !await row("runs/").getByRole("button", { name: "Delete" }).count(),
     "a folder that was not counted says so, and is not deleted as a whole");
  await row("logs/").getByRole("button", { name: "Delete" }).click();
  await page.getByRole("dialog").getByRole("button", { name: "Delete the folder" }).click();
  const why = "Nothing was deleted: logs/ has 3 files now.";    // it stays when the list is read again
  ok(await says(page, why) && !(await sleep(700)) && await says(page, why) && /folder=logs%2F&files=2$/.test(deleted.shift()),
     "nor is one that has changed since");
  await page.getByRole("button", { name: "runs/", exact: true }).click();
  ok(await says(page, /These are only the first 5,000: there are more/), "a list that was cut says so");
  await page.getByRole("button", { name: "Delete", exact: true }).first().click();
  await page.getByRole("button", { name: "Yes", exact: true }).click();
  ok(await says(page, "No files in this folder."), "the last one leaves an empty folder");
  await page.getByLabel("Find a file in runs/").fill("best");
  ok(await says(page, "No file here has “best” in its name.") && await says(page, /Only the first 5,000 files here were looked through/),
     "and an empty list says what was looked for, and how far");
  ok(await until(() => deleted.length === 1)
     && deleted[0].includes("/storage/files/runs/loss%20%231%3F.png?filesystem="),
     "a file is deleted by its whole name");
  await page.close();
}

// The last filesystem took the sentence about its own deletion with it, and a name
// that was typed while one was being created was gone.
async function lastFilesystem() {
  const page = await newPage();
  const disk = (name) => ({ id: name, name, region: "us-east-1", mount_point: `/lambda/nfs/${name}`,
    is_in_use: false, bytes_used: 0, saved_copies: null });
  let create;
  const slow = new Promise((r) => (create = r));
  await page.route((url) => url.pathname === "/filesystems", async (route) => {
    if (route.request().resourceType() === "document") return route.fallback();
    if (route.request().method() === "GET") return route.fulfill({ json: { filesystems: [disk("only")] } });
    await slow;
    return route.fulfill({ status: 201, json: disk("made") });
  });
  await page.route((url) => url.pathname === "/filesystems/only", (route) =>
    route.fulfill({ json: { deleted: "only", region: "us-east-1" } }));
  await visit(page, `${BASE}/storage`, "/filesystems");
  await page.getByRole("button", { name: "Delete only..." }).click();
  await page.getByLabel(/^Type only to confirm/).fill("only");
  await page.getByRole("button", { name: "Delete forever" }).click();
  ok(await says(page, "Deleted only in Virginia, USA (us-east-1)."), "the last filesystem is gone, and that is said");

  const name = page.getByPlaceholder("e.g. training-data");
  await name.fill("made");
  await page.getByRole("button", { name: "Create", exact: true }).first().click();
  await page.getByRole("button", { name: "Creating..." }).waitFor();
  ok(!(await name.isEditable()), "nothing can be typed into a name that is about to be emptied");
  create();
  ok(await until(async () => await name.isEditable() && await name.inputValue() === ""),
     "then the next one can be typed");
  await page.close();
}

// Asked for once and quiet when that failed: the rules of a launch were missing for good.
async function rulesAndDefaultCloud() {
  const page = await newPage();
  const policy = await refuse(page, "/policy");
  const settings = await refuse(page, "/preferences");
  await visit(page, `${BASE}/settings?tab=limits`, "/policy");
  ok(await says(page, /launch policy could not be loaded: The cloud did not answer/),
     "a launch policy that could not be loaded is not left out");
  policy.open();
  await page.clock.fastForward(11000);
  ok(await until(async () => !(await page.getByText("launch policy could not be loaded").count())),
     "and is asked for again");
  await visit(page, `${BASE}/settings?tab=cloud`, "/preferences");
  ok(await says(page, /default cloud could not be loaded: The cloud did not answer/),
     "neither is the default cloud");
  settings.open();
  await page.clock.fastForward(11000);
  ok(await until(async () => !(await page.getByText("default cloud could not be loaded").count())),
     "which comes without a reload");
  await page.close();
}

// A question that failed was answered with "the GPU was not measured", and why a launch
// failed stood only in the tooltip of its row.
async function oneLaunch() {
  const page = await newPage();
  const cost = (state, usd, usd_low = usd, usd_high = usd) => ({ state, usd, usd_low, usd_high });
  const row = (id, more) => ({ id, created_at: "2026-12-29T10:00:00+00:00", requested_type: id, region: "r1",
    connection_mode: "direct-ssh", attempts: 1, hourly_rate_cents: 100, launched_at: null, terminated_at: null,
    cost: cost("never_started", 0), ...more });
  await page.route((url) => url.pathname === "/launches", (route) => route.fulfill({ json: { launches: [
    row("ran", { status: "terminated", launched_type: "ran", launched_at: "2026-12-29T10:00:00+00:00",
                 terminated_at: "2026-12-29T11:00:00+00:00", cost: cost("billed", 1), purpose: "night batch" }),
    row("not", { status: "failed", error: "No capacity in any region." }),
    row("runs", { status: "active", launched_at: "2026-12-29T10:00:00+00:00", cost: cost("billing", 4.2) }),
    row("lost", { status: "failed", launched_at: "2026-12-29T10:00:00+00:00", cost: cost("unresolved", null, 0, 1.33) }),
    row("dear", { status: "terminated", launched_at: "2026-12-29T10:00:00+00:00", hourly_rate_cents: null,
                  terminated_at: "2026-12-29T11:00:00+00:00", cost: cost("rate_unknown", null) }),
    ...Array.from({ length: 17 }, (_, i) => row(`old-${i}`, { status: "failed" }))] } }));
  const measured = await refuse(page, "/launches/ran/utilization");
  await visit(page, `${BASE}/history`, "/launches");
  const more = page.getByRole("button", { name: "More about this launch" });
  await more.first().waitFor();
  const last = await page.locator("tr:has(button[aria-label^=More]) td:last-child").allInnerTexts();
  ok(last.slice(0, 5).join("|") === "$1.00|-|$4.20 so far|$0.00 to $1.33|not known", `each machine says what it cost (${last.slice(0, 5).join("|")})`);
  ok(await says(page, "for: night batch"), "and what it was for");
  ok(last.length === 20 && await says(page, "These are the newest 20 of 22 launches."), "the table begins with the newest ones");
  await page.getByRole("button", { name: "Show older" }).click();
  ok(await until(async () => (await more.count()) === 22), "and the others are a click away");
  await more.nth(1).press("Enter");
  ok(await says(page, "No capacity in any region."), "why a launch failed is there to read, by the keyboard too");
  await more.first().click();
  ok(await says(page, /could not be loaded: The cloud did not answer/)
     && await page.getByText("was not measured").count() === 0,
     "a question that failed is not answered with a guess");
  await page.route((url) => url.pathname === "/launches/ran/utilization", (route) =>
    route.fulfill({ json: { available: true, sample_count: 7, verdict: "It was busy." } }));
  measured.open();
  await page.clock.fastForward(11000);
  ok(await says(page, "It was busy."), "and is asked again");
  await page.close();
}

// A box showed what somebody had chosen, although it was not saved.
async function notSaved() {
  const page = await newPage();
  await visit(page, `${BASE}/settings?tab=limits`, "/preferences");
  const box = page.getByLabel(/^starts a GPU machine/);
  await box.waitFor();
  const before = await box.isChecked();
  await refuse(page, "/preferences", { method: "PUT", detail: "The disk is full." });
  await refuse(page, "/preferences");
  await box.click();
  ok(await says(page, "The disk is full.") && await until(async () => await box.isChecked() === before),
     "a choice that was not saved is not shown as one");
  await page.close();
}

// Two changes one after the other: the answer to one said nothing of the other.
async function twoChoices() {
  const page = await newPage();
  await visit(page, `${BASE}/settings?tab=limits`, "/preferences");
  const first = page.getByLabel(/^starts a GPU machine/);
  const second = page.getByLabel(/^runs a job/);
  await first.waitFor();
  const before = [await first.isChecked(), await second.isChecked()];
  let saves = 0;
  let open;
  const opened = new Promise((resolve) => (open = resolve));
  await page.route((url) => url.pathname === "/preferences", async (route) => {
    if (route.request().method() !== "PUT") return route.fallback();
    if (++saves === 1) await opened;
    return route.continue();
  });
  await first.click();
  await until(() => saves === 1);
  const answered = page.waitForResponse((r) => r.request().method() === "PUT");
  await second.click();
  await answered;
  await page.waitForTimeout(300);
  const shown = async () => [await first.isChecked(), await second.isChecked()].join();
  const both = before.map((was) => !was).join();
  ok(await shown() === both, "a second choice does not take the first one back");
  open();
  await until(() => page.getByText("saved", { exact: true }).count());
  await page.waitForTimeout(300);
  ok(await shown() === both, "and both stay when both are saved");
  for (const box of [first, second]) await box.click();
  await until(() => saves === 4);
  await page.close();
}

// "Nothing yet" stood there when nobody had answered.
async function bell() {
  const page = await newPage();
  const list = await refuse(page, "/notifications");
  await visit(page, `${BASE}/storage`, "/notifications");
  await page.getByRole("button", { name: /^Notifications/ }).click();
  ok(await says(page, /The newest could not be loaded: The cloud did not answer/)
     && await page.getByText("Nothing yet. Approvals").count() === 0,
     "notifications that could not be loaded are not told as none");
  list.open();
  await page.clock.fastForward(5000);
  ok(await until(async () => !(await page.getByText("The newest could not be loaded").count())),
     "and are asked for again");
  await page.route((url) => url.pathname === "/notifications", (route) => {
    const limit = Number(new URL(route.request().url()).searchParams.get("limit"));
    return route.fulfill({ json: { total: 36, unread: 0, notifications: Array.from({ length: Math.min(limit, 36) }, (_, i) => (
      { id: `n${i}`, at: "2026-12-31T00:00:00+00:00", kind: "job_failed", title: `Notice ${i}.`, body: "", ref: null, read: true })) } });
  });
  await page.clock.fastForward(5000);
  ok(await says(page, "These are the newest 30 of 36 notifications.") && await page.getByText("Notice 35.").count() === 0,
     "the bell says that there are older ones");
  await page.getByRole("button", { name: "Show older" }).click();
  ok(await says(page, "Notice 35."), "and shows them");
  await page.close();
}

// From a notification to what it is about (Phase 642).
async function whatItIsAbout() {
  await fetch(`${BASE}/instance-types`);   // the backend knows a GPU's words once its cloud was asked
  const page = await newPage();
  const jobs = Array.from({ length: 40 }, (_, i) => ({ id: `t-about-${i}.`, template: "gpu-smoke", parameters: {},
    status: "succeeded", depends_on: [], deps: [], output_paths: [], instance_id: "i-about", machine: i === 2 ? "gpu_1x_a10" : "a10-7",
    created_at: "2026-12-30T10:00:00Z", started_at: "2026-12-30T10:00:00Z", finished_at: "2026-12-30T10:01:00Z",
    exit_code: 0, error: null, auto_manage: false, lifecycle: null, lifecycle_events: {}, serves: null }));
  await page.route((url) => url.pathname === "/tasks", (route) =>
    route.request().method() === "GET" ? route.fulfill({ json: { tasks: jobs } }) : route.fallback());
  const notice = (title, about) => ({ id: title, at: "2026-12-31T00:00:00+00:00", kind: "job_failed", title, body: "", ref: "x", about, read: true });
  await page.route((url) => url.pathname === "/notifications", (route) => route.fulfill({ json: { total: 5, unread: 0, notifications: [
    notice("A new one", { job: "t-about-9." }), notice("An old one", { job: "t-about-33." }), notice("A machine", { machine: "i-none" }),
    notice("Free", { watch: "w-about" }), notice("Over", null)] } }));
  await page.route((url) => url.pathname === "/watches", (route) => route.fulfill({ json: { auto_launch_enabled: false, watches: [
    { id: "w-about", created_at: "2026-12-30T10:00:00Z", provider: "lambda", instance_type: "gpu_1x_a10", region: null, filesystem: null,
      auto_launch: 0, status: "available", last_checked: null, triggered_at: "2026-12-31T10:00:00Z", launch_id: null, detail: null,
      free_in: ["us-east-1"], launched_since: null }] } }));
  await visit(page, `${BASE}/storage`, "/notifications");
  const bell = page.getByRole("button", { name: /^Notifications/ });
  await bell.click();
  const links = page.getByRole("link", { name: "Show the job" });
  ok(await until(async () => await links.count() === 2) && await page.getByRole("link", { name: "Show the machine" }).count() === 1,
     "a notification leads to its job or machine, and nowhere once that is gone");
  const ringed = page.locator(".ring-teal-400");
  const inView = () => ringed.evaluate((card) => {
    const { top, bottom } = card.getBoundingClientRect();
    return top >= 0 && bottom <= window.innerHeight;
  });
  // The cards to choose from stand above the job, and come after it (Phase 651).
  let templates;
  const late = new Promise((r) => (templates = r));
  await page.route((url) => url.pathname === "/templates", async (route) => { await late; await route.continue(); });
  await links.first().click();
  const found = await until(async () => await ringed.count() === 1 && /t-about-9\./.test(await ringed.innerText()) && await inView());
  const tall = () => page.evaluate(() => document.body.scrollHeight), before = await tall();
  templates();
  ok(found && await until(async () => await tall() > before + 100) && !(await sleep(700)) && await inView(),
     "it opens the Jobs page with that job in the middle, and what loads above does not push it away");
  ok(await says(page, /^on 1x .*A10/) && await page.getByText("on a10-7", { exact: true }).count() === 9,
     "a machine that never had a name is called by its GPU, in words");
  ok(await bell.getAttribute("aria-label") === "Notifications" && await links.count() === 0, "and the bell is closed again");
  await page.evaluate(() => window.scrollTo(0, 0));
  ok(await until(async () => !(await inView())), "somebody scrolls away from it");
  await bell.click();
  await links.first().click();
  ok(await until(inView), "and the same link brings it back");
  // It glides there. What scrolls away from it before it has arrived loses against that.
  const y = () => page.evaluate(() => window.scrollY);
  await until(async () => { const was = await y(); await sleep(200); return was > 0 && await y() === was; });
  await page.evaluate(() => window.scrollTo(0, 0));
  Object.assign(jobs[9], { status: "running", finished_at: null, exit_code: null });
  await page.clock.fastForward(5000);
  ok(await until(async () => /running/.test(await ringed.innerText())) && !(await sleep(700)) && await y() === 0,
     "the page does not jump after it when it moves to another list");
  Object.assign(jobs[9], { status: "succeeded", finished_at: "2026-12-30T10:01:00Z", exit_code: 0 });
  await page.clock.fastForward(5000);
  await bell.click();
  await links.nth(1).click();
  ok(await until(async () => await ringed.count() === 1 && /t-about-33\./.test(await ringed.innerText()) && await inView()),
     "one that the history does not show is looked for");
  ok(await page.getByLabel("Find in the history").inputValue() === "t-about-33." && !new URL(page.url()).search,
     "the search field says so, and the address is clean");
  await bell.click();
  await page.getByRole("link", { name: "Show the watch" }).click();
  ok(await until(async () => await ringed.count() === 1 && /Launch it/.test(await ringed.innerText()) && await inView()),
     "a GPU that a watch found is one click away from its launch");
  await page.close();
}

// A machine's card says what runs on it, and so does the question before its end (Phase 646).
async function jobsOfAMachine() {
  const page = await newPage();
  const box = {
    id: "i-jobs", name: "trainer", status: "active", connection_state: "connected", region: "r1",
    instance_type: "gpu_1x_a10", gpu_description: "A10", ip: null, hourly_rate_cents: 100, hourly_rate_usd: 1, provider: "lambda",
    filesystems: [], connection_mode: "direct-ssh", launch_id: "l1", activity: null, idle: null, max_lifetime_seconds: null,
    ceiling_seconds_remaining: null, ceiling_deferred_by: null, max_active_seconds: null, active_seconds_remaining: null,
    jobs: [["t-1", "axolotl-finetune", "running"], ["t-2", "gpu-smoke", "running"], ["t-3", "lora-merge", "queued"]]
      .map(([id, template, status]) => ({ id, template, status })),
  };
  let boxes = [box, { ...box, id: "i-free", name: "spare", jobs: undefined }];
  await page.route((url) => url.pathname === "/instances", (route) =>
    route.fulfill({ json: { clouds_not_answering: [], turned_off: [], instances: boxes } }));
  const ended = [];
  await page.route(/\/instances\/i-(jobs|free)(\?|$)/, (route) => (ended.push(route.request().url()), route.fulfill({ status: 500, json: { detail: "no" } })));
  await page.route((url) => url.pathname === "/tasks", (route) => route.fulfill({ json: { tasks: [{ id: "t-1", template: "axolotl-finetune", parameters: {},
    status: "running", depends_on: [], deps: [], output_paths: [], instance_id: "i-jobs", machine: "trainer", created_at: "2026-12-30T10:00:00Z",
    started_at: "2026-12-30T10:00:00Z", finished_at: null, exit_code: null, error: null, auto_manage: false, lifecycle: null, lifecycle_events: {}, serves: null }] } }));
  await visit(page, BASE, "/instances");
  const card = (name) => page.locator("div.rounded-xl", { has: page.getByRole("heading", { name, exact: true }) });
  ok(await until(async () => /Running here: Teach a language model with your data \(LoRA\), .+ Waiting for this machine: Join what was learned/s
       .test((await card("trainer").innerText()).replace(/\s+/g, " "))) && !/Running here|Waiting for this/.test(await card("spare").innerText()),
     "a machine says what runs on it and what waits for it");
  await card("trainer").getByRole("button", { name: "Terminate" }).click();
  ok(await says(page, /2 jobs are still running and would be stopped: “Teach a language model with your data \(LoRA\)”, “/) && !ended.length,
     "and that ending it stops them, before it is ended");
  await card("trainer").getByRole("button", { name: "Cancel" }).click();
  await card("spare").getByRole("button", { name: "Terminate" }).click();
  ok(await card("spare").getByText("Terminate?").innerText() === "Terminate?", "where nothing runs there is nothing to add");
  await card("trainer").getByRole("link", { name: "Teach a language model" }).click();
  const back = page.getByRole("link", { name: "on trainer" });
  ok(await until(async () => await page.locator(".ring-teal-400").count() === 1 && await back.count() === 1), "it leads to its job");
  await back.click();
  ok(await until(async () => /trainer/.test(await page.locator(".ring-teal-400").innerText().catch(() => ""))), "and the job to its machine");
  boxes = [];
  await page.goBack();
  ok(await until(async () => await page.getByText("on trainer", { exact: true }).count() === 1 && await back.count() === 0),
     "which it does not once that has ended");
  // Autopilot asks before it ends a machine.
  await page.route((url) => url.pathname === "/approvals/pending", (route) => route.fulfill({ json: { timeout_seconds: 600, approvals: [{
    id: "card", run_id: "r-1", run_goal: "Tidy up", seq: 1, status: "pending", action: "terminate_instance", created_at: new Date().toISOString(),
    args: { instance_id: "i-jobs", force: true, name: "trainer", stops_jobs: ["axolotl-finetune", "gpu-smoke"] } }] } }));
  await visit(page, BASE, "/approvals/pending");
  await page.getByTestId("global-approvals-chip").click();
  const asked = async () => (await page.getByRole("dialog").innerText().catch(() => "")).replace(/\s+/g, " ");
  ok(await until(async () => /Name of the machine:? trainer/i.test(await asked()) && /would be stopped:? Teach a language model/i.test(await asked()) &&
     /without saving its files:? yes/i.test(await asked())), `and its question names the machine, its jobs and that nothing is saved (${(await asked()).slice(0, 400)})`);
  await page.close();
}

// A job in the graph: where it is, and how it is now. Only jobs that run after one another are
// drawn: 300 others made letters of half a pixel out of every name (Phase 641).
async function graph() {
  const page = await newPage();
  const job = { id: "t-graph", template: "gpu-smoke", parameters: {}, status: "queued",
    depends_on: [], deps: [], output_paths: [], instance_id: null, created_at: "2026-12-30T10:00:00Z",
    started_at: null, finished_at: null, exit_code: null, error: null, auto_manage: false,
    lifecycle: null, lifecycle_events: {}, serves: null };
  const done = (id, depends_on = []) => ({ ...job, id, depends_on, status: "succeeded", instance_id: "i-old", machine: "a10-1",
    started_at: "2026-12-30T09:00:00Z", finished_at: "2026-12-30T09:01:00Z", exit_code: 0 });
  const alone = Array.from({ length: 50 }, (_, i) => done(`t-alone-${i}`));
  let now = job;
  let tasks = () => [now, ...alone];
  await page.route((url) => url.pathname === "/tasks", (route) =>
    route.request().method() === "GET" ? route.fulfill({ json: { tasks: tasks() } }) : route.fallback());
  await visit(page, `${BASE}/jobs`, "/tasks");
  const show = page.getByRole("button", { name: "Show as a graph" });
  ok(await says(page, "t-graph") && await show.count() === 0,
     "jobs that do not run after one another have no graph");
  ok(await page.getByText("on a10-1", { exact: true }).count() === 10, "a job says on which machine it ran");
  // Two chains. The one that goes on comes first, whatever its age.
  tasks = () => [done("t-b2", ["t-b1"]), done("t-b1"), ...alone, { ...now, depends_on: ["t-a1"] }, done("t-a1")];
  await page.clock.fastForward(5000);
  await show.click();
  const nodes = page.locator(".react-flow__node");
  ok(await until(async () => await nodes.count() === 4) && await page.locator(".react-flow__edge").count() === 2,
     "the others are left out of it, and each arrow is there");
  const at = (id) => nodes.filter({ hasText: id }).boundingBox();
  const places = [await at("t-a1"), await at("t-graph"), await at("t-b1"), await at("t-b2")];
  ok(places[0].x < places[1].x && places[2].x < places[3].x && places[0].y < places[2].y,
     "what runs later is further right, and a chain that goes on is on top");
  ok(places[0].width > 150, `and the names can be read (a card is ${Math.round(places[0].width)} pixels wide)`);
  const node = nodes.filter({ hasText: "t-graph" });
  ok(await until(async () => /no machine yet/.test(await node.innerText())),
     "a job that waits for a machine is not called local");
  await node.click();
  const drawer = page.getByText("How it went").locator("..");
  ok(await until(async () => /Status: queued/.test(await drawer.innerText())), "a click shows the job");
  now = { ...job, status: "running", instance_id: "i-graph", machine: "h100-2", started_at: "2026-12-30T10:01:00Z" };
  await page.clock.fastForward(5000);
  ok(await until(async () => /Status: running/.test(await drawer.innerText())),
     "and follows it, instead of keeping how it was at the click");
  ok(/Dec 30/.test(await drawer.innerText()) && /Machine: h100-2/.test(await drawer.innerText()),
     "with the day when it started, and its machine");
  await page.close();
}

// A job that waits for a server to be stopped stops it from its own card (Phase 636).
async function inTheWay() {
  const page = await newPage();
  const job = (id, template, more) => ({ id, template, parameters: {}, status: "queued",
    depends_on: [], deps: [], output_paths: [], instance_id: null, created_at: "2026-12-30T10:00:00Z",
    started_at: null, finished_at: null, exit_code: null, error: null, auto_manage: false,
    lifecycle: null, lifecycle_events: {}, serves: null, ...more });
  const server = job("t-server", "vllm-serve", { status: "running", instance_id: "i-1", serves: "m" });
  const waits = { waiting_reason: "no machine is free for it: a10-1 runs job t-server (vllm-serve), which takes all GPU memory there",
    stop_to_start: [{ id: "t-server", template: "vllm-serve", machine: "a10-1" }] };
  let now = [job("t-waits", "image-generate", waits),
             job("t-alone", "lora-merge", { waiting_reason: "no machine is ready: a10-2 is still being set up" }), server];
  await page.route((url) => url.pathname === "/tasks", (route) => route.request().method() !== "POST" ? route.fallback()
    : route.fulfill({ status: 409, json: { detail: "port 8080 on a10-1 is already in use by job t-server (vllm-serve). Stop that first." } }));
  await page.route((url) => url.pathname === "/tasks", (route) =>
    route.request().method() === "GET" ? route.fulfill({ json: { tasks: now } }) : route.fallback());
  let stopped = "";
  await page.route((url) => /^\/tasks\/[^/]+\/cancel$/.test(url.pathname), (route) => {
    stopped = new URL(route.request().url()).pathname;
    now = [job("t-waits", "image-generate", { status: "running", instance_id: "i-1" })];
    return route.fulfill({ json: { task: { ...server, status: "failed", error: "cancelled by user" } } });
  });
  await visit(page, `${BASE}/jobs`, "/tasks");
  const stop = page.getByRole("button", { name: "Stop “Run a model on a GPU (vLLM)” on a10-1", exact: true });
  await stop.waitFor();
  ok(await page.getByRole("button", { name: /^Stop “/ }).count() === 1, "only the job that a person can help has the button");
  await stop.click();
  ok(await until(() => stopped === "/tasks/t-server/cancel"), "it stops the server that is in the way");
  ok(await until(async () => await stop.count() === 0), "and is gone when the job has started");
  await page.getByLabel("Template", { exact: true }).selectOption("gpu-smoke");
  await page.getByRole("button", { name: "Queue job" }).click();
  ok(await says(page, "port 8080 on a10-1 is already in use by “Run a model on a GPU (vLLM)” (t-server). Stop that first."),
     "a refusal names the job in the way by its title");
  await page.close();
}

// A long history starts with its newest jobs, and each of the others can be found (Phase 638).
async function filledAgain() {
  const page = await newPage();
  const job = (id, template, parameters, more) => ({ id, template, parameters, status: "failed",
    depends_on: [], deps: [], output_paths: [], instance_id: "i-1", created_at: "2026-12-30T10:00:00Z",
    started_at: "2026-12-30T10:00:00Z", finished_at: "2026-12-30T10:01:00Z", exit_code: 1, error: "container exited 1",
    auto_manage: false, lifecycle: null, lifecycle_events: {}, serves: null, runtime_seconds: 60, actual_cost_cents: 1, ...more });
  const tasks = [
    job("t-train", "axolotl-finetune", { config_path: "mine.yaml", output_dir: "my-lora", gone: "x" },
        { auto_manage: true, lifecycle: "done", provider: "lambda", gpu_type: "gpu_1x_a100_sxm4", region: "us-east-1", filesystem: "manifold-data" }),
    job("t-serve", "vllm-serve", { model_id: "me/my-model", port: 8085, max_context: 4096, enable_prefix_caching: false }),
    job("t-asked", "axolotl-finetune", { config_path: "here.yaml", output_dir: "a" }, { exit_code: null, started_at: null,
      error: "cancelled by user", files: [{ path: "configs/here.yaml", bytes: 10, sha256: "0" }] }),
    job("t-judge", "llm-judge", { input_name: "raw.jsonl", criteria: "short", judge_base_url: "https://models.example/v1", judge_model: "big" }),
    job("t-nobody", "deleted-since", {}), job("t-member", "deepspeed-cluster", { config_path: "a.yaml", nnodes: 2 }, { group_id: "grp_1" }), job("t-runs", "image-generate", {}, { status: "running", exit_code: null })];
  await page.route((url) => url.pathname === "/tasks", (route) =>
    route.request().method() === "GET" ? route.fulfill({ json: { tasks } }) : route.fallback());
  await page.route((url) => url.pathname === "/models/askable", (route) => route.fulfill({ json: { models: [
    { task_id: "t-other", model_id: "small", instance_id: "i-1", machine: "a10-1", port: 8080, running: true, gives_embeddings: null }] } }));
  await visit(page, `${BASE}/jobs`, "/tasks");
  const again = page.getByRole("button", { name: "Fill in the form again" });
  await again.first().waitFor();
  ok(await again.count() === 4, "a job that is over can be filled in again; one that runs, one of a workspace and one whose template is gone cannot");
  const field = (name) => page.locator(`form [name="${name}"]`);
  const holds = (name, value) => until(async () => await field(name).count() === 1 && await field(name).inputValue() === value);
  await again.nth(0).click();
  ok(await holds("config_path", "mine.yaml") && await holds("output_dir", "my-lora"), "its values stand in the form");
  // By role: a label around a select has the text of its options too. And each of the
  // two has the values to choose from in an answer of its own.
  const machineField = (name) => page.getByRole("combobox", { name, exact: true });
  const chosen = async (label, value) => {
    const select = machineField(label);
    return await select.count() === 1 && await select.inputValue() === value;
  };
  ok(await until(async () => await chosen("GPU", "gpu_1x_a100_sxm4") && await chosen("Filesystem", "manifold-data")),
     "and the machine that it had for itself, to choose a larger one");
  // The config that the job names, from its card and from the form (Phase 663).
  let text = "micro_batch_size: 4\n";
  const asked = [], written = [];
  await page.route((url) => url.pathname === "/storage/text", (route) => {
    const request = route.request();
    if (request.method() === "GET") {
      asked.push(new URL(request.url()).search);
      if (text === null) return route.fulfill({ status: 404, json: { detail: "file not found", missing: "x" } });
      return route.fulfill({ json: { filesystem: "manifold-data", key: new URL(request.url()).searchParams.get("path"),
        text, size_bytes: text.length, mark: "m1", last_modified: "2026-12-30T12:00:00Z" } });
    }
    written.push(request.postDataJSON());
    return route.fulfill({ json: { filesystem: "manifold-data", key: written.at(-1).path, mark: "m2", size_bytes: 20 } });
  });
  await page.getByRole("button", { name: "mine.yaml", exact: true }).click();
  const inside = page.getByLabel("What is in the file");
  await inside.waitFor();
  ok(await inside.inputValue() === text && asked[0] === "?filesystem=manifold-data&path=configs%2Fmine.yaml",
     "a job's card opens the config that the job names");
  ok(await says(page, "The file was changed after this job started, so the job may have had another text."), "and says when it was changed since");
  await page.getByRole("dialog").getByRole("button", { name: "Close" }).click();
  await page.getByRole("button", { name: "Open it" }).click();
  await inside.fill("micro_batch_size: 2\n");
  await page.getByLabel(/^Name\./).fill("smaller.yaml");
  ok(await says(page, "The job looks for it in configs/, so its name has to begin with that.")
     && !(await page.getByText("The file was changed after this job started").count()), "a file for a job has to be where the job looks");
  await page.getByLabel(/^Name\./).fill("configs/smaller.yaml");
  await inside.press("ControlOrMeta+s");
  ok(await says(page, "Saved as configs/smaller.yaml on manifold-data.") && written[0].mark === undefined
     && await holds("config_path", "smaller.yaml"), "and the form does, and has the name that it was saved under");
  await page.getByRole("dialog").getByRole("button", { name: "Close" }).click();
  // One that is not there is written there (Phase 664).
  text = null;
  await field("config_path").fill("later.yaml");
  await page.getByRole("button", { name: "Open it" }).click();
  ok(await says(page, "configs/later.yaml is not there yet. What you write here becomes it."), "a file that is not there can be written");
  await page.getByRole("dialog").getByRole("button", { name: "Close" }).click();
  await field("config_path").fill("");
  await page.getByRole("button", { name: "Write it here" }).click();
  await inside.fill("num_epochs: 1\n");
  const named = page.getByLabel("Name", { exact: true }), keep = page.getByRole("dialog").getByRole("button", { name: "Save", exact: true });
  ok(await named.inputValue() === "configs/" && await keep.isDisabled(), "and where no name stands yet it needs one");
  await named.fill("configs/new.yaml");
  await keep.click();
  ok(await says(page, "Saved as configs/new.yaml on manifold-data.") && written[1].text === "num_epochs: 1\n" && !("mark" in written[1])
     && await holds("config_path", "new.yaml"), "which then stands in the form");
  await page.getByRole("dialog").getByRole("button", { name: "Close" }).click();
  await again.nth(1).click();
  ok(await holds("model_id", "me/my-model") && await holds("port", "8085") && await holds("enable_prefix_caching", "false")
     && await until(async () => await machineField("GPU").count() === 0), "another job takes their place, numbers and switches too");
  await again.nth(2).click();
  ok(await holds("config_path", "here.yaml") && await says(page, /configs\/here\.yaml came from your computer, and the job ended before it started/),
     "a file that came with a job and never arrived is to be chosen again");
  await again.nth(3).click();
  ok(await holds("judge_base_url", "https://models.example/v1") && await page.locator('[name="asked_model"]').inputValue() === "elsewhere",
     "a model at an address is asked again there, not the one that runs now");
  await page.close();
}
async function longHistory() {
  const page = await newPage();
  const job = (i, more) => ({ id: `t-${i}`, template: "script-run", parameters: { script: `run-${i}.py` }, status: "succeeded",
    depends_on: [], deps: [], output_paths: [], instance_id: "i-1", created_at: "2026-12-30T10:00:00Z",
    started_at: "2026-12-30T10:00:00Z", finished_at: "2026-12-30T10:01:00Z", exit_code: 0, error: null, auto_manage: false,
    lifecycle: null, lifecycle_events: {}, serves: null, runtime_seconds: 60, actual_cost_cents: 1, ...more });
  const tasks = Array.from({ length: 35 }, (_, i) => job(i, i === 33 ? { status: "failed", exit_code: 1, error: "no room left" } : {}));
  await page.route((url) => url.pathname === "/tasks", (route) =>
    route.request().method() === "GET" ? route.fulfill({ json: { tasks } }) : route.fallback());
  let logs = 0;
  await page.route((url) => /^\/tasks\/[^/]+\/logs/.test(url.pathname), (route) => {
    logs += 1;
    return route.fulfill({ json: { lines: [] } });
  });
  const record = (i) => ({ id: `cap_${i}`, task_id: `t-${i}`, template_name: "script-run", status: "succeeded",
    created_at: "2026-12-30T10:00:00Z", capsule_sha256: "0", integrity_verified: true, task_present: true });
  await page.route((url) => url.pathname === "/run-capsules", (route) => {
    const limit = Number(new URL(route.request().url()).searchParams.get("limit"));
    return route.fulfill({ json: { capsules: Array.from({ length: Math.min(limit, 15) }, (_, i) => record(i)), total: 15 } });
  });
  await visit(page, `${BASE}/jobs`, "/tasks");
  const shown = () => page.getByText(/^t-\d+$/).count();
  ok(await says(page, "These are the newest 10 of 35 finished jobs.") && await shown() === 10 && logs === 0,
     "a long history starts with the newest jobs, and says how many there are");
  const older = page.getByRole("button", { name: "Show older" });
  await older.first().click();
  ok(await until(async () => await shown() === 30) && await says(page, "These are the newest 30 of 35 finished jobs."),
     "the older ones are one click away");
  const field = page.getByLabel("Find in the history");
  await field.fill("python NO ROOM");
  ok(await until(async () => await shown() === 1) && await says(page, "run-33.py"), "a job is found by what it did and what came of it");
  await field.fill("nothing like it");
  ok(await says(page, "No finished job has “nothing like it” in it."), "a search without a result says so");
  await field.fill("");
  ok(await until(async () => await shown() === 10), "and without words the newest are back");
  ok(await says(page, "Run records (15)") && await says(page, "These are the newest 10 of 15 records."),
     "the run records say how many there are");
  await older.last().click();
  ok(await until(async () => await page.getByText(/^cap_\d+$/).count() === 15), "and the older ones are asked for");
  await page.close();
}

// Each of these lists was cut without a word, and the Workbench called the rest "all" (Phase 639).
async function cutLists() {
  const page = await newPage();
  await autopilot(page);
  const cut = (path, name, total, entry) =>
    page.route((url) => url.pathname === path, (route) => {
      if (route.request().method() !== "GET") return route.fallback();
      const limit = Number(new URL(route.request().url()).searchParams.get("limit"));
      return route.fulfill({ json: { path: "/w/worklog.md", total,
        [name]: Array.from({ length: Math.min(limit, total) }, (_, i) => entry(i)) } });
    });
  await cut("/autopilot/runs", "runs", 60, (i) => ({ id: `r${i}`, created_at: "2026-12-31T00:00:00+00:00",
    goal: `Goal ${i}.`, brain_instance_id: "api:test", brain_model: "test", status: "succeeded", max_steps: 20,
    steps_taken: 4, token_budget: null, tokens_used: 10, tokens_estimated: false, summary: null, finished_at: null,
    error: null, approval_policy: [], effect: "no_effect", still_on: [] }));
  await cut("/worklog", "entries", 45, (i) => `## Entry ${i}.`);
  await cut("/harness/sessions", "sessions", 130, (i) => ({ id: `s${i}`, title: `Session ${i}.`, status: "paused",
    model_ref: "local:test", workspace_kind: "none", workspace_root: null, parent_session_id: null,
    forked_from_step: null, running: false }));
  const notice = (title, run) => ({ id: title, at: "2026-12-31T00:00:00+00:00", kind: "run_finished", title, body: "", ref: run, about: { run }, read: true });
  await page.route((url) => url.pathname === "/notifications", (route) => route.fulfill({ json: { total: 2, unread: 0,
    notifications: [notice("Done", "r7"), notice("Stopped", "r-old")] } }));
  await page.route((url) => url.pathname === "/autopilot/runs/r-old", (route) => route.fulfill({ json: { id: "r-old", created_at: "2026-11-02T00:00:00+00:00",
    goal: "An old goal.", brain_instance_id: "api:test", brain_model: "test", status: "succeeded", max_steps: 20, steps_taken: 4, token_budget: null,
    tokens_used: 10, tokens_estimated: false, summary: null, finished_at: null, error: null, approval_policy: [], effect: "acted", steps: [],
    still_on: [{ launch_id: "l1", instance_id: "i-left", instance_type: "gpu_1x_a10", hourly_rate_usd: 1.29 }] } }));
  await page.route((url) => url.pathname === "/autopilot/runs/r0", (route) => route.fulfill({ json: { id: "r0", status: "succeeded",
    steps: [{ seq: 1, at: "2026-12-31T00:00:00+00:00", thought: "", action: "run_command", args: {}, result: { output: `${"x".repeat(900)}the end` } }] } }));
  const older = page.getByRole("button", { name: "Show older" });
  const all = async (words, last) => {
    const first = await says(page, words) && await page.getByText(last, { exact: true }).count() === 0;
    await older.click();
    return first && await says(page, last) && await until(async () => await older.count() === 0);
  };
  await visit(page, `${BASE}/autopilot`, "/autopilot/runs");
  ok(await all("These are the newest 50 of 60 runs.", "Goal 59."), "the list of runs says what is missing, and gets it");
  await page.getByText("Goal 0.", { exact: true }).locator("xpath=ancestor::div[contains(@class,'p-4')][1]")
    .getByRole("button", { name: /steps/i }).click();
  const rest = page.getByRole("button", { name: /^Show the other \d+ characters$/ });
  const short = await until(() => rest.count()) && await page.getByText(/the end/).count() === 0;
  await rest.click();
  ok(short && await says(page, /the end/), "a long result of a step says that it is cut, and is shown whole");
  // A notification of a run leads to that run, also to one that the list does not show (Phase 651).
  const bell = page.getByRole("button", { name: /^Notifications/ }), ringed = page.locator(".ring-teal-400");
  const shows = (goal) => until(async () => await ringed.count() === 1 && (await ringed.innerText()).includes(goal)
    && await ringed.evaluate((card) => card.getBoundingClientRect().top >= 0 && card.getBoundingClientRect().bottom <= window.innerHeight));
  await visit(page, `${BASE}/storage`, "/notifications");
  await bell.click();
  // The form above the runs comes when the models are known.
  let models;
  const late = new Promise((r) => (models = r));
  await page.route((url) => url.pathname === "/brains", async (route) => { await late; await route.fallback(); });
  await page.getByRole("link", { name: "Show the run" }).first().click();
  const before = await shows("Goal 7.");
  models();
  ok(before && await until(() => page.getByLabel("Goal", { exact: true }).count()) && !(await sleep(700)) && await shows("Goal 7."),
     "a run's notification opens that run, and the form above does not push it away");
  await bell.click();
  await page.getByRole("link", { name: "Show the run" }).nth(1).click();
  ok(await shows("An old goal.") && !new URL(page.url()).search, "also one that is older than the list");
  ok(await ringed.getByRole("link", { name: /^still on: .*\$1\.29\/h$/ }).getAttribute("href") === "/?machine=i-left",
     "the machine it left on is one click away");
  await visit(page, `${BASE}/history?tab=worklog`, "/worklog");
  ok(await all("These are the newest 40 of 45 entries.", "## Entry 44."), "so does the worklog");
  await visit(page, `${BASE}/workbench`, "/harness/sessions");
  ok(await says(page, "Sessions (130)"), "the Workbench counts all sessions");
  ok(await all("These are the newest 100 of 130 sessions.", "Session 129."), "and gets the older ones");
  await page.close();
}

// Which key opens a machine is known before one is paid for.
async function sshKey() {
  const page = await newPage();
  let keys = { ssh_keys: ["old laptop"], default: "", opens: { "old laptop": false } };
  let added = 0;
  await page.route((url) => url.pathname === "/ssh-keys", (route) => {
    if (route.request().method() === "POST") {
      added += 1;
      keys = { ssh_keys: ["old laptop", "manifold"], default: "manifold",
               opens: { "old laptop": false, manifold: true } };
      return route.fulfill({ status: 201, json: { name: "manifold", added: true, made: true } });
    }
    return route.fulfill({ json: keys });
  });
  await visit(page, BASE, "/ssh-keys");
  const choice = page.locator('select:has(option[value="old laptop"])');
  ok(await says(page, /None of the SSH keys in your Lambda account belongs to this computer/)
     && (await choice.textContent()).includes("old laptop (not on this computer)"),
     "the launch form says when no key fits this computer");
  await page.getByRole("button", { name: "Add this computer\u2019s key" }).click();
  ok(await says(page, /Added to your Lambda account as "manifold"/)
     && await until(async () => await choice.inputValue() === "manifold") && added === 1
     && !(await page.getByText(/None of the SSH keys/).count()),
     "one click adds it, and the launch takes it");
  ok(await until(async () => /connection, time limits, setup script$/.test(
       (await page.locator("summary", { hasText: "More options" }).innerText()).trim())),
     "and it does not count as something that somebody set");
  await page.close();
}

// A machine without a filesystem runs few jobs, and none can be attached later.
async function noFilesystem() {
  const page = await newPage();
  const asked = [];
  await page.route((url) => url.pathname === "/filesystems", (route) => {
    if (route.request().method() === "POST") {
      const { name, region } = route.request().postDataJSON();
      asked.push([name, region]);
      return asked.length === 1
        ? route.fulfill({ status: 400, json: { detail: "Lambda has no filesystems there" } })
        : route.fulfill({ status: 201, json: { id: "1", name, region, mount_point: `/lambda/nfs/${name}`,
                                               is_in_use: false, bytes_used: 0 } });
    }
    return route.fulfill({ json: { filesystems: [], mock: false } });
  });
  await visit(page, BASE, "/filesystems");
  const make = page.getByRole("button", { name: /^Create a filesystem in / });
  ok(await says(page, /most other jobs keep their files on a filesystem and do not run there/)
     && await make.isVisible(), "a machine without a filesystem: the form says what does not run there");
  const region = (await make.innerText()).split(" ").pop();
  await make.click();
  ok(await says(page, /Lambda has no filesystems there/), "why none could be made");
  await make.click();
  const choice = page.locator(`select:has(option[value="manifold-${region}"])`);
  ok(await until(async () => await choice.count() === 1
                 && await choice.inputValue() === `manifold-${region}`)
     && asked.every(([name, where]) => name === `manifold-${region}` && where === region)
     && !(await page.getByText(/Without a filesystem, everything/).count()),
     "one click makes a filesystem, and the launch takes it");
  await page.close();
}

// The form asked Google once, and said that it could not until the cloud was changed.
async function volumes() {
  const page = await newPage();
  await page.route((url) => url.pathname === "/volumes", (route) => route.fulfill({ json: {
    price_basis: "", volumes: [{ name: "kept", zone: "us-central1-a", size_gb: 10, status: "READY",
      attached_to: [], used_by: [], mount_point: "/data", list_price_usd_per_month: 1, known_to_manifold: true }] } }));
  const google = await refuse(page, "/volumes");
  await visit(page, BASE, "/filesystems");
  await page.getByRole("button", { name: "Google Cloud", exact: true }).click();
  const kept = page.locator('option[value="kept"]');
  ok(await says(page, /so you may have some/) && await kept.count() === 0,
     "volumes that could not be read are not told as none");
  google.open();
  await page.clock.fastForward(11000);
  ok(await until(async () => await kept.count() === 1
                 && !(await page.getByText(/so you may have some/).count())),
     "and are asked for again");
  await page.close();
}

// A cloud can take seconds to say no. The button looked as if it did nothing.
async function askedAgain() {
  const page = await newPage();
  let answer;
  // The form is not the only one that asks: slow is what comes after the click.
  let slow = null;
  await page.route((url) => url.pathname === "/instance-types", async (route) => {
    await slow;
    return route.fulfill({ status: 503, json: { detail: "The cloud did not answer." } });
  });
  await visit(page, BASE, "/instance-types");
  const again = page.getByRole("button", { name: "Try again" });
  await again.waitFor();
  slow = new Promise((r) => (answer = r));
  await again.click();
  const asking = page.getByRole("button", { name: "Asking\u2026" });
  ok(await until(() => asking.count()) && await asking.isDisabled(),
     "the launch form shows that it asks the cloud again");
  answer();
  ok(await until(() => again.isEnabled()), "and can be asked once more after another no");
  await page.close();
}

// Only the newest 200 entries of the audit trail were ever shown, and nothing
// said so: an evening of an agent's work is four times as many.
async function auditTrail() {
  const page = await newPage();
  const asked = [];
  let refused = false;
  const entry = (id) => ({ id, at: "2026-12-29T12:00:00+00:00", actor: "owner", who: "owner",
    action: id % 2 ? "file_upload" : "instance_command",
    said: id % 2 ? "file upload" : "command on a machine",
    detail: `entry ${id} of the log`, machines: id % 2 ? [] : ["a10-1"] });
  await page.route((url) => url.pathname === "/audit", (route) => {
    const ask = new URL(route.request().url()).searchParams;
    asked.push(ask.toString());
    if (refused) return route.fulfill({ status: 503, json: { detail: "No answer." } });
    const limit = Number(ask.get("limit"));
    const all = Array.from({ length: ask.get("text") === "nobody did this" ? 0
      : ask.get("kind") ? 3 : 250 }, (_, n) => entry(250 - n));
    return route.fulfill({ json: { entries: all.slice(0, limit), older: all.length > limit } });
  });
  await visit(page, `${BASE}/history?tab=audit`, "/audit");
  ok(await says(page, "These are the newest 200 entries."), "the audit trail says that it goes on");
  const oldest = page.getByText("entry 1 of the log", { exact: true });
  ok(await oldest.count() === 0, "and does not show the oldest entry yet");
  refused = true;
  await page.getByRole("button", { name: "Show older" }).click();
  ok(await says(page, "No answer.") && await page.getByText("entry 250 of the log").count() === 1,
     "what is there stays when the older entries cannot be loaded");
  refused = false;
  await page.clock.fastForward(3000);
  ok(await oldest.waitFor().then(() => true, () => false),
     "and they come as soon as there is an answer");
  ok(await page.getByText("These are the newest").count() === 0, "with all of it here nothing is offered");
  await page.getByRole("button", { name: "System" }).click();
  ok(await until(() => asked.at(-1) === "limit=200&kind=system"),
     "a filter asks the whole log, not what is on the page");
  ok(await until(async () =>
       await page.getByRole("cell", { name: "command on a machine" }).count() === 2 &&
       await page.getByRole("cell", { name: "a10-1 entry 250 of the log" }).count() === 1),
     "an entry says in words what was done, and on which machine");
  // Entries come and go every 3 seconds: what is typed is asked for once.
  const before = asked.length;
  // The page's clock stands still meanwhile: on a busy computer there was more
  // time between two letters than the page waits for the next one.
  await page.clock.pauseAt(await page.evaluate(() => Date.now()) + 1000);
  await page.getByLabel("Find in the audit trail").pressSequentially("nobody did this");
  await page.clock.fastForward(400);
  await page.clock.resume();
  const found = await says(page, "Nothing in this part of the log has “nobody did this” in it.");
  const texts = asked.slice(before).filter((a) => a.includes("text="));
  ok(found && texts.every((a) => a === "limit=200&kind=system&text=nobody+did+this"),
     `a search goes through the whole log too, once somebody has typed (${[...new Set(texts)].join(" ")})`);
  await page.close();
}

// In January most of the log is from last year, and did not say so (Phase 634).
async function whichYear() {
  const page = await newPage();
  await page.clock.setSystemTime(new Date("2027-01-01T09:00:00"));
  const entry = (id, at, action) => ({ id, at: new Date(at).toISOString(), actor: "system", action,
    who: "Manifold", said: action, detail: `entry ${id}`, machines: [] });
  await page.route((url) => url.pathname === "/audit", (route) => route.fulfill({ json: { older: false, entries: [
    entry(5, "2027-01-01T08:30:00", "this morning"),
    entry(4, "2026-12-31T17:59:00", "last evening"), entry(3, "2026-12-31T17:46:00", "last evening"),
    entry(1, "2026-08-14T15:10:00", "last summer")] } }));
  await visit(page, `${BASE}/history?tab=audit`, "/audit");
  const row = (name) => page.getByRole("row").filter({ hasText: name });
  for (const [name, date] of [["this morning", /^Jan 1, 08:30\sAM$/], ["last summer", /^Aug 14, 2026, 03:10\sPM$/],
                              ["last evening", /^Dec 31, 2026, 0?5:46\s–\s0?5:59\sPM$/]]) {
    const said = (await row(name).getByRole("cell").first().innerText()).trim();
    ok(date.test(said), `a date of another year says which: "${said}"`);
  }
  await page.close();
}

// Which GPUs are free changes while the form is open, for days in the app. A
// newer list must not change what somebody has in front of them (Phase 559).
async function whatIsFree() {
  const page = await newPage();
  await page.route((url) => url.pathname === "/preferences", (route) => route.abort());
  let free = { cheap: ["r1"], dear: [] };
  let refused = false;
  let asked = 0;
  const type = (price, capacity) => ({
    description: `${price} dollar GPU`, gpu_description: "", price_usd_per_hour: price,
    specs: { gpus: 1, vcpus: 8, memory_gib: 64 }, regions_with_capacity: capacity });
  const answer = (path, json) => page.route((url) => url.pathname === path, (route) =>
    route.request().method() === "GET" ? route.fulfill({ json: json() }) : route.fallback());
  await page.route((url) => url.pathname === "/instance-types", (route) => {
    asked += 1;
    return refused ? route.fulfill({ status: 503, json: { detail: "No answer." } })
      : route.fulfill({ json: { cheap: type(1, free.cheap), dear: type(2, free.dear) } });
  });
  await answer("/regions", () => ({ regions: ["r1", "r2", "r3"].map((code) => ({ code, name: code })) }));
  await answer("/filesystems", () => ({ filesystems: ["r1", "r2"].map((region) => ({ name: `files-${region}`,
    id: region, region, mount_point: `/lambda/nfs/files-${region}`, is_in_use: false, bytes_used: 0 })) }));
  let used = false;
  await answer("/watches", () => ({ auto_launch_enabled: false, watches: [{ id: "w-1", status: "available",
    ...(used && { launched_since: "l-9" }),
    created_at: "2026-12-29T12:00:00+00:00", last_checked: "2026-12-29T13:00:00+00:00",
    triggered_at: "2026-12-29T13:00:00+00:00", instance_type: "dear", region: "r2", provider: "lambda",
    filesystem: null, auto_launch: 0, detail: null }] }));
  // One that failed, and wanted no filesystem.
  // One was asked for 40 minutes ago and failed now. After another the same was launched.
  const refusals = ["l-0"];
  const minutesAgo = (n) => new Date(Date.now() - n * 60000).toISOString();
  await answer("/launches", () => ({ launches: [...refusals, "l-late", "l-over"].map((id) => ({ id, provider: "lambda", status: "failed",
    created_at: minutesAgo(id === "l-late" ? 40 : 0), failed_at: minutesAgo(0), requested_type: "dear",
    ...(id === "l-over" && { launched_since: "l-9" }), launched_type: null, region: "r3", filesystem: "", connection_mode: "direct-ssh",
    hourly_rate_cents: 200, attempts: 5, found_no_gpu: true, settled: true,
    error: id === "l-late" ? "It never came up." : id === "l-over" ? "Nobody needs to read this."
      : "No capacity after 5 attempts: no dear is free in r3. Free in r3: cheap (2 GPUs) in r1.",
    lambda_instance_id: null, launched_at: null, active_at: null, terminated_at: null })) }));
  await answer("/machine-types", () => ({ machine_types: { lambda: { dear: "2 dollar GPU", cheap: "1 dollar GPU (8 GB)" } }, regions: {} }));
  const sent = [];
  await page.route((url) => url.pathname === "/instances", (route) => {
    if (route.request().method() !== "POST") return route.fallback();
    sent.push(route.request().postDataJSON());
    return route.fulfill({ status: 202, json: { id: "l-1", status: "launching" } });
  });
  await visit(page, BASE, "/instance-types");
  const form = page.locator("form", { has: page.getByText("1. GPU") });
  const [gpu, region, storage] = [0, 1, 2].map((i) => form.locator("select").nth(i));
  const launch = form.getByRole("button", { name: "Launch", exact: true });
  const stands = async () =>
    (await Promise.all([gpu, region, storage].map((x) => x.inputValue()))).join(" ");
  // A minute that passes while an answer is on its way ends the wait for it: the
  // page gives up after 30 seconds.
  const underWay = new Set();
  page.on("request", (r) =>
    /\/(instance-types|regions|filesystems)$/.test(new URL(r.url()).pathname) && underWay.add(r));
  for (const end of ["requestfinished", "requestfailed"]) page.on(end, (r) => underWay.delete(r));
  const allThere = () => until(async () => !underWay.size && (await sleep(100), !underWay.size), 10000);
  const newList = async (now) => {
    free = now;
    await allThere();
    const before = asked;
    await page.clock.fastForward(61000);
    await until(() => asked > before);
    await allThere();
    await sleep(300);
  };
  await until(async () => (await stands()) === "cheap r1 files-r1");
  ok((await stands()) === "cheap r1 files-r1", `the form proposes what is free (${await stands()})`);
  await form.getByPlaceholder(/git clone/).evaluate((box) => (box.closest("details").open = true));
  await form.getByPlaceholder(/git clone/).fill("echo mine");

  await newList({ cheap: ["r2"], dear: [] });
  ok((await stands()) === "cheap r1 files-r1" && await launch.isDisabled() &&
     await says(page, "1 dollar GPU is not free in r1 any more. Pick another region or another GPU."),
     `a GPU that is gone in its region is not launched in another one (${await stands()})`);
  await region.selectOption("r2");
  ok((await stands()) === "cheap r2 files-r2" && await launch.isEnabled(), "that one can be chosen");
  await newList({ cheap: ["r1", "r2"], dear: [] });
  ok((await stands()) === "cheap r2 files-r2", "and stays when the first is free again");

  refused = true;
  await newList(free);
  ok(await says(page, "Lambda AI has not answered since.") && (await stands()) === "cheap r2 files-r2",
     "a list that is old says from when it is");
  refused = false;
  await newList(free);
  ok(await page.getByText("has not answered since").count() === 0, "until there is a new one");

  // What the watch found is not in the list of a moment ago.
  free = { cheap: ["r1", "r2"], dear: ["r2", "r3"] };
  await page.getByRole("button", { name: "Launch it" }).click();
  await until(async () => (await stands()) === "dear r2 files-r2" && await launch.isEnabled());
  ok((await stands()) === "dear r2 files-r2" && await launch.isEnabled(),
     `"Launch it" on a watch fills the form in (${await stands()})`);
  ok(await says(page, "Failed launches") && await says(page, "2 dollar GPU in r3") &&
     await says(page, "no 2 dollar GPU is free in r3. Free in r3: 1 dollar GPU (2 GPUs) in r1."),
     "a launch that failed names its GPU in words, and so does the reason");
  ok(await says(page, "It never came up."), "one that was asked for long ago and failed now is shown");
  ok(await page.getByText("Nobody needs to read this.").count() === 0,
     "one is not, when the same was launched after all");
  await page.getByRole("button", { name: "Fill in the form again" }).first().click();
  // The button waits for the new list, as after "Launch it".
  await until(async () => (await stands()).startsWith("dear r3") && await launch.isEnabled());
  ok((await stands()) === "dear r3 __scratch_only__" && await launch.isEnabled(),
     `and fills the form in, without a filesystem as before (${await stands()})`);
  await page.getByRole("button", { name: "Launch it" }).click();
  await until(async () => (await stands()) === "dear r2 files-r2" && await launch.isEnabled());
  await launch.click();
  await until(() => sent.length);
  ok(sent[0]?.instance_type === "dear" && sent[0]?.region === "r2" && sent[0]?.filesystem === "files-r2" &&
     sent[0]?.bootstrap === "echo mine", `and what was typed is still there (${JSON.stringify(sent[0])})`);
  // Nothing about this in the list of up to a minute ago.
  const before = asked;
  refusals.push("l-1");
  await page.clock.runFor(4000);
  await until(() => asked > before);
  ok(asked > before, "a launch that found none free makes the form ask again");

  free = { cheap: ["r1"], dear: ["r3"] };
  await page.getByRole("button", { name: "Launch it" }).click();
  ok(await says(page, "2 dollar GPU is not free in r2 any more.") && await launch.isDisabled(),
     "one that is gone meanwhile says so");
  used = true;
  await page.clock.fastForward(6000);
  const watch = page.locator("li", { hasText: "2 dollar GPU" });
  ok(await until(() => watch.getByText("launched", { exact: true }).isVisible()) && await page.getByRole("button", { name: "Launch it" }).count() === 0,
     "a watch whose GPU was launched does not offer it again");
  await page.close();
}

const checks = [whatIsFree, auditTrail, whatItIsAbout, jobsOfAMachine, whichYear, askedAgain, volumes, noFilesystem, sshKey, approvals, nextGoal, resumed, brief, cluster, workspaces, pendingLaunch, trainingConfig, spendHistory, estimate, deployment, storage, lastFilesystem, rulesAndDefaultCloud, oneLaunch, notSaved, bell, graph, inTheWay, filledAgain, longHistory, cutLists];
const run = (check) =>
  check().catch((e) => ok(false, `${check.name}: ${e.message.split("\n")[0]}`));
// Ten at a time: each has a page of its own, and with 28 of them the pages took more than
// ten seconds to start when something else was at work (Phase 640).
const waiting = [...checks];
await Promise.all(Array.from({ length: 10 }, async () => {
  while (waiting.length) await run(waiting.shift());
}));
// By itself: it changes settings that the others read.
await run(twoChoices);
await browser.close();
if (fail.length) {
  console.error(`\n${fail.length} check(s) failed`);
  process.exit(1);
}
console.log("\nall good");
